# SPDX-License-Identifier: Apache-2.0
"""gfx936 M=6/12/24/48/96 WoA projection and WoB input quantization for target verify."""

import os

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

# Only the opt-in DAS binding imports this module. The generic plugin does not
# require a HIP build or the DSV4.1 projection backend.
SGLANG_OPTIONAL_READS = {
    "srt/environ.py": ("envs",),
    "srt/layers/fused_rms_quant.py": (
        "Int8QuantizedInput",
        "opt_into_int8_operand",
        "opt_into_int8_operand(quantized_only)",
    ),
    "kernels/ops/attention/deepseek_v4_rope.py": ("apply_rotary_emb_triton",),
    "kernels/ops/gemm/dsv41_int8.py": (
        "backend",
        "quantize",
        "is_prepacked_wo_a",
        "prepack_wo_a_weight",
        "gemm_out",
        "scale_out",
        "prepare",
        "gemm",
    ),
}


@triton.jit
def _wo6_inverse_quant(X, F, P, Q, S):
    row = tl.program_id(0)
    pos = tl.load(P + row // 8)
    j = tl.arange(0, 2048)
    offset = row * 4096 + 2 * j
    a = tl.load(X + offset).to(tl.float32)
    b = tl.load(X + offset + 1).to(tl.float32)
    f = pos * 64 + 2 * (j % 32)
    c = tl.load(F + f)
    s = tl.load(F + f + 1)
    rope = (j % 256) >= 224
    u = tl.where(rope, a * c + b * s, a).to(tl.bfloat16).to(tl.float32)
    v = tl.where(rope, b * c - a * s, b).to(tl.bfloat16).to(tl.float32)
    peak = tl.maximum(tl.max(tl.maximum(tl.abs(u), tl.abs(v)), 0), 1e-10)
    inv = tl.div_rn(tl.full((), 127.0, tl.float32), peak)
    tl.store(Q + offset, libdevice.round(u * inv).to(tl.int8))
    tl.store(Q + offset + 1, libdevice.round(v * inv).to(tl.int8))
    tl.store(S + row, tl.div_rn(peak, tl.full((), 127.0, tl.float32)))


@triton.jit
def _wo6_scale_quant(R, XS, WS, Q, S):
    row = tl.program_id(0)
    j = tl.arange(0, 8192)
    offset = row * 8192 + j
    a = tl.load(R + offset).to(tl.float32)
    xs = tl.load(XS + row * 8 + j // 1024)
    ws = tl.load(WS + j)
    # Preserve the BF16 rounding point, but don't materialize an 8192-wide tensor.
    y = ((a * xs) * ws).to(tl.bfloat16).to(tl.float32)
    peak = tl.maximum(tl.max(tl.abs(y), 0), 1e-10)
    tl.store(Q + offset, libdevice.nearbyint(y * (127 / peak)).to(tl.int8))
    tl.store(S + row, peak / 127)


def inverse_quant(x, freq, pos, warps=8):
    m = x.shape[0]
    q = torch.empty((m, 8, 4096), dtype=torch.int8, device=x.device)
    s = torch.empty((m, 8, 1), dtype=torch.float32, device=x.device)
    _wo6_inverse_quant[(m * 8,)](
        x, torch.view_as_real(freq), pos, q, s, num_warps=warps, num_stages=1
    )
    return q, s


def scale_quant(raw, xs, ws, warps=16):
    m = raw.shape[0]
    q = torch.empty((m, 8192), dtype=torch.int8, device=raw.device)
    s = torch.empty((m, 1), dtype=torch.float32, device=raw.device)
    _wo6_scale_quant[(m,)](raw, xs, ws, q, s, num_warps=warps, num_stages=1)
    return q, s


def setup(attn, mode, rank):
    """Admit only gfx936's validated unsharded WoA layout. Never tune on capture."""
    from sglang.srt.environ import envs
    from sglang.srt.layers.fused_rms_quant import opt_into_int8_operand

    if mode not in ("gemm", "A", "B", "AB") or not 0 <= rank < 64:
        raise ValueError(
            "Expected gemm/A/B/AB and a validated hipBLASLt heuristic rank"
        )
    props = torch.cuda.get_device_properties(torch.cuda.current_device())
    if (
        props.gcnArchName.split(":")[0] != "gfx936"
        or props.multi_processor_count != 80
        or not attn.is_dsv41
        or not attn.wo_a_int8
        or attn.wo_a_fp8
        or attn.attn_tp_size != 1
        or attn.n_local_groups != 8
        or attn.n_local_heads != 64
        or attn.head_dim != 512
        or attn.qk_rope_head_dim != 64
        or attn.o_lora_rank != 1024
        # Service owns the fallback. Only the complete, canonical AB path
        # may replace it; never silently allocate a second packed weight.
        or (
            (envs.SGLANG_DSV41_INT8_SERVICE_OPT.get() or attn.fuse_int8_small_ops)
            and (
                mode != "AB"
                or os.getenv("SGLANG_MAGE_GFX936_WO6_PACK") != "1"
                or os.getenv("SGLANG_MAGE_GFX936_WO6_SINGLE") != "1"
            )
        )
    ):
        return None
    b = (
        "B" in mode
        and attn.wo_b.input_is_parallel
        and (
            getattr(attn, "fuse_wo_b_int8", False)
            or opt_into_int8_operand(attn.wo_b, quantized_only=True)
        )
    )
    if envs.SGLANG_DSV41_INT8_SERVICE_OPT.get() and not b:
        return None
    return ("A" in mode, b, rank)


def project(attn, x, pos, config):
    from sglang.kernels.ops.attention.deepseek_v4_rope import apply_rotary_emb_triton
    from sglang.kernels.ops.gemm.dsv41_int8 import backend, is_prepacked_wo_a, quantize
    from sglang.srt.layers.fused_rms_quant import Int8QuantizedInput

    # Check every fallback condition before touching the MLA output in-place.
    w, ws = attn.wo_a.weight, attn.wo_a.weight_scale
    freq = attn.freqs_cis
    canonical = is_prepacked_wo_a(w)
    cache = getattr(attn, "_wo6_pack", None)
    valid = (
        cache is not None
        and cache[0] == w.data_ptr()
        and cache[1].device == w.device
        and (cache[3] is None or cache[3] == w._version)
    )
    if canonical and not valid:
        return None
    m = x.shape[0]
    if (
        m not in _ALGOS
        or (m != 6 and (not valid or m not in cache[2]))
        or x.shape != (m, 64, 512)
        or not x.is_cuda
        or x.dtype != torch.bfloat16
        or not x.is_contiguous()
        or pos.shape != (m,)
        or not pos.is_contiguous()
        or pos.dtype not in (torch.int32, torch.int64)
        or freq.dtype != torch.complex64
        or freq.ndim != 2
        or freq.shape[1] != 32
        or not freq.is_contiguous()
        or (not canonical and w.shape != (8192, 4096))
        or w.dtype != torch.int8
        or not w.is_contiguous()
        or ws.shape != (8192, 1)
        or ws.dtype != torch.float32
        or not ws.is_contiguous()
        or any(t.device != x.device for t in (pos, freq, w, ws))
    ):
        return None
    a, b, rank = config
    if a:
        q, xs = inverse_quant(x, freq, pos)
    else:
        apply_rotary_emb_triton(x[:, :, -64:], freq, positions=pos, inverse=True)
        q, xs = quantize(x.view(m, 8, 4096))
    raw = torch.empty((m, 8, 1024), dtype=torch.int32, device=x.device)
    ops = backend()
    if valid:
        ops.gemm(q, cache[1], raw, cache[2][m])
    else:
        ops.gemm_out(q, w, raw, 8, 0, False, rank)
    if b:
        qb, sb = scale_quant(raw, xs, ws)
        return Int8QuantizedInput(qb, sb, x.dtype)
    out = torch.empty_like(raw, dtype=x.dtype)
    ops.scale_out(raw, xs, ws, out, 8, False)
    return out


# Zero-workspace plans shared across layers, never across M or devices.
# Measured on 80-CU gfx936 with the 4325376 group stride.
_ALGOS = {6: "9d22", 12: "9d22", 24: "9d22", 48: "7922", 96: "7922"}
_plans = {}


@torch.no_grad()
def prepare_weight(attn):
    """Frozen weights only. Run after each load, before graph capture, never per step."""
    from sglang.kernels.ops.gemm.dsv41_int8 import (
        backend,
        is_prepacked_wo_a,
        prepack_wo_a_weight,
    )

    w = attn.wo_a.weight
    canonical = is_prepacked_wo_a(w)
    if (
        not w.is_cuda
        or (not canonical and w.shape != (8192, 4096))
        or w.dtype != torch.int8
        or not w.is_contiguous()
    ):
        return
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError("Prepare WoA weights before graph capture")
    if os.getenv("SGLANG_MAGE_GFX936_WO6_SINGLE") == "1" and not canonical:
        raise RuntimeError(
            "WO6_SINGLE needs canonical WoA at load time; check cache/load format"
        )
    old = getattr(attn, "_wo6_pack", None)
    if canonical:
        packed = w  # Same storage as the parameter, including the reload path.
    elif (
        old is not None
        and old[1].device == w.device
        and old[1].data_ptr() != w.data_ptr()
    ):
        packed = old[1]
        packed.as_strided((8, 4096, 1024), (4325376, 1024, 1)).copy_(
            w.view(8, 1024, 4096).transpose(1, 2)
        )
    else:
        packed = prepack_wo_a_weight(w)
    plans = {}
    multi = os.getenv("SGLANG_MAGE_GFX936_VERIFY_MULTI") == "1"
    for m, algo in _ALGOS.items():
        if m != 6 and not multi:
            continue
        key = (w.device, m, algo)
        if key not in _plans:
            _plans[key] = backend().prepare(
                packed, m, 8, 1024, 4096, 8, 1024, 4325376, 4096, False,
                algo + "00" * 14,
            )
            print(
                f"MAGE_WO6_PLAN device={w.device} m={m} pitch=4096 "
                f"stride=4325376 algo={algo} alias={packed is w}",
                flush=True,
            )
        plans[m] = _plans[key]
    version = None if w.is_inference() else w._version
    attn._wo6_pack = (w.data_ptr(), packed, plans, version)
