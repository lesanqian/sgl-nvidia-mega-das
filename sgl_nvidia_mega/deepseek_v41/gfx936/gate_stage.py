# SPDX-License-Identifier: Apache-2.0
"""Optional Top6 + native payload producer. Caller MUST complete the split plan."""

import ctypes
import hashlib
from functools import cache
from pathlib import Path

import torch
from sgl_nvidia_mega.common import jit
from .mega_gate import _tile_m, _unsupported


@cache
def _load(device):
    import humming
    from humming._version import __version__

    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError("Warm native gate before capture")
    header = (
        Path(humming.__file__).parent / "include/humming/megamoe/ipc_protocol.cuh"
    ).read_bytes()
    if (
        __version__ != "0.0.0+g02996be.gfx936"
        or hashlib.sha256(header).hexdigest()
        != "620a8586f03e5eba1357033616de22209943a63760e4a5844825d548d2e5c7db"
    ):
        raise RuntimeError("Unvalidated Humming IPC ABI")
    # Export the wheel's signal kernel by C name, without changing the protocol.
    key = "__global__ __launch_bounds__(64) void hm_ipc_v2_signal_phase0_kernel"
    if header.count(key.encode()) != 1:
        raise RuntimeError("Missing or ambiguous IPC phase0 kernel")
    src = header.decode().replace(key, 'extern "C" ' + key)
    root = Path(__file__).parent
    src += (
        "\n"
        + (root / "mega_gate.cu").read_text()
        + "\n"
        + (root / "gate_stage.cu").read_text()
    )
    route_name = "gfx936_top6_native_stage"
    code = jit.compile_source(src, route_name, "gfx936", ("-std=c++17",))
    return tuple(
        jit.load(code, name, (n, 1, 1), 0)
        for name, n in (
            ("gfx936_gate_scores", 256),
            (route_name, 320),
            ("hm_ipc_v2_signal_phase0_kernel", 64),
        )
    )


def stage(plan, x, weight, bias, topk, renormalize, scale, apply, mask, physical):
    """Publish one target layer. No host readback of the dynamic IPC epoch.

    The caller must prepare the split plan before this call and enqueue exactly
    one dispatch_compute_combine on the same stream before reusing its arena.
    Unsupported layouts fail before publishing any token.
    """
    from humming.ops.hip_megamoe import MoESpec

    ar = plan.arena
    m = x.shape[0]
    if (
        ar._closed
        or x.device != plan.device
        or x.device.index != torch.cuda.current_device()
        or plan.spec != MoESpec(8, 384, 6, 5120, 2304, 192)
        or m not in (6, 12, 24, 48, 96)
    ):
        raise ValueError("Unsupported native stage")
    reason = _unsupported(x, weight, bias, topk, scale, mask, physical)
    if reason:
        raise ValueError(reason)
    produce, route, signal = _load(x.device)
    logits = x.new_empty((m, 384), dtype=torch.float32)
    scores = torch.empty_like(logits)
    weights = logits.new_empty((m, 6))
    ids = x.new_empty((m, 6), dtype=torch.int64)
    ptr, i = jit.pointer, ctypes.c_int
    base = ctypes.c_void_p(ar.local_base)
    stream = torch.cuda.current_stream().cuda_stream
    bm = _tile_m(m)
    jit.launch(
        produce,
        (24, (m + bm - 1) // bm, 1),
        [ptr(x), ptr(weight), ptr(logits), ptr(scores), i(1), i(m), i(bm)],
        stream,
    )
    jit.launch(
        route,
        (m, 1, 1),
        [
            ptr(scores),
            ptr(bias),
            ptr(mask),
            ptr(physical),
            ptr(weights),
            ptr(ids),
            i(renormalize),
            ctypes.c_float(scale),
            i(apply),
            ptr(x),
            base,
            ptr(ar.d_local_weights),
            ctypes.c_int64(ar.slot_stride),
        ],
        stream,
    )
    jit.launch(signal, (1, 1, 1), [ptr(ar.peer_bases), base, i(ar.rank), i(8)], stream)
    return weights, ids, logits
