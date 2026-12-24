# SPDX-License-Identifier: Apache-2.0
"""Small-M DSV4.1 gate. No CUDA model imports or device work at registration."""

from __future__ import annotations

import ctypes
import logging
import math
import os
from functools import cache
from pathlib import Path

logger = logging.getLogger(__name__)
STATIC_MIN_M_ENV = "SGLANG_NVIDIA_MEGAKERNEL_GFX936_STATIC_MIN_M"
TOP6_W64_ENV = "SGLANG_NVIDIA_MEGAKERNEL_GFX936_TOP6_W64"


def _static_min_m() -> int:
    raw = os.environ.get(STATIC_MIN_M_ENV, "").strip()
    if not raw:
        return 6
    value = int(raw)
    if not (6 <= value <= 48 and value % 6 == 0):
        raise ValueError(
            f"{STATIC_MIN_M_ENV} must be a multiple of 6 in [6, 48], got {raw!r}"
        )
    return value


def _use_top6_w64(m: int, packed: bool) -> bool:
    if packed:
        return True
    return m <= 18 and os.environ.get(TOP6_W64_ENV) == "1"


def _tile_m(m: int) -> int:
    if m in (96, 192):
        return 16
    if not 6 <= m <= 48 or m % 6:
        return 0
    return 4 if m <= 12 else 8 if m <= 24 else 16


@cache
def _kernels(device, packed=False, top6_w64=None):
    # This cache is per device, not per M. Warm one supported shape before capture.
    import torch

    from sgl_nvidia_mega.common import jit

    if top6_w64 is None:
        top6_w64 = packed
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError("Warm gfx936 Mega Gate before graph capture")
    code = jit.compile_source(
        Path(__file__).with_suffix(".cu").read_text(),
        "gfx936_mega_gate",
        "gfx936",
        ("-std=c++17",),
    )
    scores_sym = "gfx936_gate_scores_packed6" if packed else "gfx936_gate_scores"
    top6_sym = "gfx936_gate_top6_packed6" if top6_w64 else "gfx936_gate_top6"
    scores = jit.load(code, scores_sym, (256, 1, 1), 0)
    top6 = jit.load(code, top6_sym, (64, 1, 1), 0)
    logger.info("Loaded gfx936 Mega Gate (%s, %s) on %s", scores_sym, top6_sym, device)
    return scores, top6


def _unsupported(x, weight, bias, topk, scale, mask, physical_map, *, logical=False):
    import torch

    if torch.version.hip is None or not x.is_cuda:
        return "requires HIP"
    if x.ndim != 2 or not _tile_m(x.shape[0]) or x.shape[1] != 5120 or topk != 6:
        return "unsupported M, hidden size or top-k"
    if not math.isfinite(scale):
        return "non-finite scale"
    props = torch.cuda.get_device_properties(x.device)
    if props.gcnArchName.split(":")[0] != "gfx936" or props.multi_processor_count != 80:
        return "requires gfx936 with 80 CUs"
    inputs = (
        (x, x.shape, torch.bfloat16, 16),
        (weight, (384, 5120), torch.bfloat16, 16),
        (bias, (384,), torch.float32, 32),
        (mask, (x.shape[0],), torch.bool, 1),
    )
    if not logical:
        inputs += ((physical_map, (384,), torch.int64, 8),)
    for tensor, shape, dtype, alignment in inputs:
        if (
            tensor is None
            or tensor.shape != shape
            or tensor.dtype != dtype
            or tensor.device != x.device
            or not tensor.is_contiguous()
            or tensor.data_ptr() % alignment
        ):
            return "unsupported tensor shape, dtype, device, stride or alignment"
    return None


def prepare_packed6(original, weight):
    """Post-load only. Frozen inference weights; refresh in place for captured graphs."""
    import torch

    original(weight)
    if not (
        weight.is_cuda
        and weight.dtype == torch.bfloat16
        and weight.shape == (384, 5120)
        and weight.is_contiguous()
    ):
        return
    props = torch.cuda.get_device_properties(weight.device)
    if props.gcnArchName.split(":")[0] != "gfx936" or props.multi_processor_count != 80:
        return
    # Warm even when the server only does eager warmup with M > 6.
    with torch.cuda.device(weight.device):
        _kernels(weight.device, True)
    with torch.no_grad():
        src = weight.detach().view(24, 16, 640, 8).transpose(1, 2)
        old = getattr(weight, "_mage_packed6", None)
        if old is not None and old[1].device == weight.device:
            packed = old[1].copy_(src)
        else:
            packed = src.contiguous()
        version = None if weight.is_inference() else weight._version
        weight._mage_packed6 = (weight.data_ptr(), packed, version)


def _launch(x, weight, bias, topk, renormalize, scale, apply_scale, mask, physical_map):
    import torch

    from sgl_nvidia_mega.common import jit

    m = x.shape[0]
    cache = (
        getattr(weight, "_mage_packed6", None)
        if m == 6 and physical_map is None
        else None
    )
    packed = (
        cache is not None
        and cache[0] == weight.data_ptr()
        and (cache[2] is None or cache[2] == weight._version)
    )
    if packed:
        weight = cache[1]
    bm = 2 if packed else _tile_m(m)
    top6_w64 = _use_top6_w64(m, packed)
    with torch.cuda.device(x.device):
        if packed:
            producer, consumer = _kernels(x.device, True)
        elif top6_w64:
            producer, consumer = _kernels(x.device, False, True)
        else:
            producer, consumer = _kernels(x.device)
        stream = torch.cuda.current_stream(x.device).cuda_stream
        logits = torch.empty((m, 384), device=x.device, dtype=torch.float32)
        scores = torch.empty_like(logits)
        weights = torch.empty((m, topk), device=x.device, dtype=torch.float32)
        ids = torch.empty((m, topk), device=x.device, dtype=torch.int64)
        ptr = jit.pointer
        jit.launch(
            producer,
            (24, (m + bm - 1) // bm, 1),
            [
                ptr(x),
                ptr(weight),
                ptr(logits),
                ptr(scores),
                ctypes.c_int(physical_map is not None),  # static logits round to BF16
                ctypes.c_int(m),
                ctypes.c_int(bm),
            ],
            stream,
        )
        jit.launch(
            consumer,
            (m if top6_w64 else m // 2, 1, 1),
            [
                ptr(scores),
                ptr(bias),
                ptr(mask),
                jit.null_or_pointer(physical_map),
                ptr(weights),
                ptr(ids),
                ctypes.c_int(renormalize),
                ctypes.c_float(scale),
                ctypes.c_int(apply_scale),
            ],
            stream,
        )
        return weights, ids, logits


def static_mega_gate(
    x, weight, bias, topk, renormalize, scale, apply_scale, mask, physical_map
):
    """Direct inference call. The caller supplies a validated int64 expert permutation.

    Returns (FP32 weights, int64 physical IDs, BF16-rounded FP32 logits), in DAS order.
    Unsupported inputs raise before either kernel launches.
    """
    reason = _unsupported(x, weight, bias, topk, scale, mask, physical_map)
    if reason:
        raise ValueError(reason)
    return _launch(
        x, weight, bias, topk, renormalize, scale, apply_scale, mask, physical_map
    )


@cache
def _log_fallback(reason):
    logger.info("gfx936 Mega Gate: using LightOp (%s)", reason)


def around_static_gate(
    original,
    op,
    x,
    weight,
    bias,
    topk,
    renormalize,
    scale,
    apply_scale,
    mask,
    physical_map,
):
    """DAS has already checked routing policy and cached the static permutation."""
    reason = _unsupported(x, weight, bias, topk, scale, mask, physical_map)
    if not reason and x.shape[0] < _static_min_m():
        reason = f"static M={x.shape[0]} below {STATIC_MIN_M_ENV}={_static_min_m()}"
    args = (x, weight, bias, topk, renormalize, scale, apply_scale, mask, physical_map)
    if reason:
        _log_fallback(reason)
        return original(op, *args)
    return _launch(*args)


def around_logical_gate(
    original, op, x, weight, bias, topk, renormalize, scale, apply_scale, mask
):
    """Unmapped DAS gate: preserve FP32 logits and return logical expert IDs."""
    reason = _unsupported(x, weight, bias, topk, scale, mask, None, logical=True)
    args = (x, weight, bias, topk, renormalize, scale, apply_scale, mask)
    if reason:
        _log_fallback(reason)
        return original(op, *args)
    return _launch(*args, None)
