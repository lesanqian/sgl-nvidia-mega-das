# SPDX-License-Identifier: Apache-2.0
"""Run on gfx936 with pytest, or directly with --bench for graph replay timings."""

import argparse
import json
import statistics
from pathlib import Path

import pytest
import torch

from sgl_nvidia_mega.deepseek_v41.gfx936.mega_gate import static_mega_gate

ROWS = (*range(6, 49, 6), 96)


def _target():
    if torch.version.hip is None or not torch.cuda.is_available():
        return False
    p = torch.cuda.get_device_properties(torch.cuda.current_device())
    return p.gcnArchName.split(":")[0] == "gfx936" and p.multi_processor_count == 80


pytestmark = pytest.mark.skipif(not _target(), reason="needs gfx936, 80 CUs")


def _inputs(m, norm=True, apply=True):
    torch.manual_seed(936 + m)
    x = torch.randn(m, 5120, device="cuda", dtype=torch.bfloat16)
    w = torch.randn(384, 5120, device="cuda", dtype=torch.bfloat16) * 0.03
    b = torch.randn(384, device="cuda", dtype=torch.float32) * 0.05
    mask = torch.arange(m, device="cuda") % 3 != 2
    physical = torch.randperm(384, device="cuda")
    return x, w, b, 6, norm, 1.5, apply, mask, physical


def _lightop(x, w, b, k, norm, scale, apply, mask, physical):
    from lightop.moe import bf16_mega_gate_hcu

    ids, weights, logits = bf16_mega_gate_hcu(
        x,
        w,
        num_topk=k,
        use_shared_as_routed=False,
        num_shared_experts=0,
        routed_scaling_factor=scale,
        ep_rank=0,
        scoring_func="sqrtsoftplus",
        mask=mask,
        bias=b,
        to_physical_map=physical,
        return_logits=True,
        renormalize=norm,
        apply_scale=apply,
        logits_dtype=torch.bfloat16,
    )
    return weights, ids, logits


def _compare(actual, expected):
    weights, ids, logits = actual
    torch.testing.assert_close(ids, expected[1], rtol=0, atol=0)
    torch.testing.assert_close(logits, expected[2], rtol=0, atol=0, equal_nan=True)
    torch.testing.assert_close(
        weights, expected[0], rtol=1e-5, atol=2e-6, equal_nan=True
    )


def _capture(fn, args):
    # Warm up on the capture stream, including LightOp's per-stream counter.
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            fn(*args)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        outputs = fn(*args)
    return graph, outputs


@pytest.mark.parametrize("m", ROWS)
def test_eager_and_graph(m):
    args = _inputs(m)
    _compare(static_mega_gate(*args), _lightop(*args))
    graph, outputs = _capture(static_mega_gate, args)
    for _ in range(3):
        args[0].normal_()
        args[7].logical_not_()
        graph.replay()
        _compare(outputs, _lightop(*args))


@pytest.mark.parametrize(
    "norm,apply", [(False, False), (True, False), (False, True), (True, True)]
)
def test_ties_mask_and_physical_ids(norm, apply):
    args = _inputs(6, norm, apply)
    x, _, bias, _, _, _, _, mask, physical = args
    x.zero_()
    bias.zero_()
    result = static_mega_gate(*args)
    _compare(result, _lightop(*args))
    weights, ids, logits = result
    assert torch.equal(ids, torch.where(mask[:, None], physical[:6], -1))
    assert torch.count_nonzero(weights[~mask]) == 0
    assert torch.count_nonzero(logits) == 0
    bias[381] = float("nan")
    bias[228] = float("inf")
    result = static_mega_gate(*args)
    _compare(result, _lightop(*args))
    assert torch.equal(result[1][0, :2], physical[[228, 381]])
    mask.fill_(False)
    weights, ids, _ = static_mega_gate(*args)
    assert torch.all(ids == -1) and torch.all(weights == 0)


def _stress(m, cases):
    # Change tensors in place so both graphs have to read the latest contents.
    max_weights = max_logits = different_ids = 0
    for flags in range(4):
        args = _inputs(m, bool(flags & 1), bool(flags & 2))
        base, expected = _capture(_lightop, args)
        gate, actual = _capture(static_mega_gate, args)
        x, w, bias, _, _, _, _, mask, mapping = args
        for i in range(cases):
            torch.manual_seed(936000 + m * 10000 + flags * cases + i)
            x.normal_()
            w.normal_(std=0.03)
            bias.normal_(std=0.05)
            mask.copy_(torch.rand(m, device=x.device) >= (i % 5) * 0.2)
            mapping.copy_(torch.randperm(384, device=x.device))
            base.replay()
            gate.replay()
            _compare(actual, expected)
            different_ids += (actual[1] != expected[1]).sum().item()
            max_logits = max(max_logits, (actual[2] - expected[2]).abs().max().item())
            max_weights = max(max_weights, (actual[0] - expected[0]).abs().max().item())
    print(
        f"M={m} stress: cases={4 * cases}, id_diff={different_ids}, "
        f"max_abs_logits={max_logits}, max_abs_weights={max_weights}"
    )


def _benchmark(m, weight_count):
    # Keep all weights alive at distinct addresses. One replay cycles through
    # them in order; normalize the duration back to a single gate call.
    args = _inputs(m)
    inputs = [args]
    for _ in range(1, weight_count):
        weight = torch.empty_like(args[1]).normal_(std=0.03)
        inputs.append((args[0], weight, *args[2:]))

    def run(fn):
        return [fn(*a) for a in inputs]

    base, expected = _capture(run, (_lightop,))
    gate, actual = _capture(run, (static_mega_gate,))
    base.replay()
    gate.replay()
    for got, ref in zip(actual, expected):
        _compare(got, ref)
    return _paired_times(base, gate, weight_count)


def _paired_times(base, gate, weight_count, pairs=20, iterations=300):
    # Balance the order to limit clock/cache bias. Results are per gate call, not
    # per individual kernel; compilation, allocation and graph capture are excluded.
    for _ in range(50):
        base.replay()
        gate.replay()
    torch.cuda.synchronize()
    samples = []
    for i in range(pairs):
        graphs = [("lightop_us", base), ("plugin_us", gate)]
        if i % 2:
            graphs.reverse()
        sample = {}
        for name, graph in graphs:
            begin = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            begin.record()
            for _ in range(iterations):
                graph.replay()
            end.record()
            end.synchronize()
            sample[name] = begin.elapsed_time(end) * 1000 / (iterations * weight_count)
        samples.append(sample)
    return samples


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bench", action="store_true")
    parser.add_argument(
        "--stress",
        type=int,
        default=0,
        metavar="N",
        help="random graph replays for each M and each of four scale/norm modes",
    )
    parser.add_argument(
        "--samples", type=Path, help="write raw paired --bench timings as JSON"
    )
    parser.add_argument(
        "--weights",
        type=int,
        default=1,
        choices=(1, 8),
        help="distinct router matrices per graph (1 = 3.75 MiB, 8 = 30 MiB)",
    )
    options = parser.parse_args()
    if options.stress < 0 or (options.samples and not options.bench):
        parser.error("--stress must be nonnegative and --samples requires --bench")
    results = {}
    if not _target():
        raise SystemExit("Requires gfx936 / 80 CUs and a HIP build of torch")
    print(torch.cuda.get_device_properties(0), torch.__version__, torch.version.hip)
    if options.bench:
        print(
            f"weights per graph={options.weights}, times per gate, 20 pairs x 300 replays"
        )
    for norm in (False, True):
        for apply in (False, True):
            test_ties_mask_and_physical_ids(norm, apply)
    for m in ROWS:
        test_eager_and_graph(m)
        print(f"PASS M={m} eager and graph replay")
        if options.stress:
            _stress(m, options.stress)
        if options.bench:
            samples = results[m] = _benchmark(m, options.weights)
            ref_us = statistics.median(t["lightop_us"] for t in samples)
            gate_us = statistics.median(t["plugin_us"] for t in samples)
            wins = sum(t["plugin_us"] < t["lightop_us"] for t in samples)
            print(
                f"M={m} graph median: LightOp={ref_us:.3f} us, plugin={gate_us:.3f} us, "
                f"latency_change={100 * (gate_us / ref_us - 1):+.2f}%, wins={wins}/{len(samples)}"
            )
    if options.samples:
        options.samples.write_text(json.dumps(results, indent=2) + "\n")
