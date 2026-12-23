# SPDX-License-Identifier: Apache-2.0
"""gfx936 Shared Expert: one BF16 product rounding before dynamic INT8."""

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice


@triton.jit
def _shared6_clamp_quant(X, Q, S, D: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    j = tl.arange(0, BLOCK)
    g = tl.load(X + row * (2 * D) + j, j < D, 0.0).to(tl.float32)
    u = tl.load(X + row * (2 * D) + D + j, j < D, 0.0).to(tl.float32)
    g = tl.minimum(g, 10.0)
    u = tl.maximum(-10.0, tl.minimum(u, 10.0))
    v = ((g / (1.0 + tl.exp(-g))) * u).to(tl.bfloat16).to(tl.float32)
    peak = tl.maximum(tl.max(tl.abs(v), 0), 1.0e-10)
    tl.store(
        Q + row * D + j, libdevice.nearbyint(v * (127.0 / peak)).to(tl.int8), j < D
    )
    tl.store(S + row, peak / 127.0)


def shared_quant(x, warps=8):
    m, dim = x.shape
    d = dim // 2
    q = torch.empty((m, d), device=x.device, dtype=torch.int8)
    s = torch.empty((m, 1), device=x.device, dtype=torch.float32)
    _shared6_clamp_quant[(m,)](
        x, q, s, d, triton.next_power_of_2(d), num_warps=warps, num_stages=1
    )
    return q, s
