// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0
// Adapted from LightOp b2091893: bf16_mega_gate_hcu.cu and moe_gate_utils.cuh.
// Split the grid-wide handoff into two launches;
// select by repeated packed-key maximum instead of a four-way sorting network.
#include <hip/hip_runtime.h>
#include <stdint.h>

#if defined(__HIP_DEVICE_COMPILE__) && !defined(__gfx936__)
#error "This MMAC layout is for gfx936 only"
#endif

namespace {
constexpr int H = 5120, E = 384, K = 6;
using B4 = short __attribute__((vector_size(8)));
using F4 = float __attribute__((vector_size(16)));
struct alignas(16) B8 { B4 lo, hi; };

// Round to nearest even before scoring. Quiet NaNs instead of rounding to Inf.
__device__ __forceinline__ float round_bf16(float x) {
  unsigned u = __float_as_uint(x);
  if ((u & 0x7fffffffu) > 0x7f800000u) return __uint_as_float(0x7fc00000u);
  return __uint_as_float((u + 0x7fffu + ((u >> 16) & 1u)) & 0xffff0000u);
}

// Rank by (score + bias, -logical_id). Zero is a sentinel below even -Inf.
__device__ __forceinline__ unsigned long long rank_key(float score, int id) {
  if (score != score) score = INFINITY;
  const unsigned bits = __float_as_uint(score == 0.f ? 0.f : score);
  const unsigned ordered = bits & 0x80000000u ? ~bits : bits ^ 0x80000000u;
  return (static_cast<unsigned long long>(ordered) << 32) | (0xffffffffu - id);
}
}  // namespace

struct GateTile { B8 a, b; };

template<bool Packed>
__device__ __forceinline__ GateTile read_gate_tile(
    const B8* __restrict__ x_row, const B8* __restrict__ w,
    int tile_x, int row, int expert, int offset, bool valid) {
  GateTile t;
  t.a = valid ? x_row[offset] : B8{};
  t.b = w[Packed ? (tile_x * (H / 8) + offset) * 16 + row
                 : expert * (H / 8) + offset];
  return t;
}

// Each block computes BM tokens x 16 experts. BM <= 16; lanes outside the
// input tile still participate in both MMACs and every workgroup barrier.
template<bool Packed = false>
__device__ __forceinline__ void gate_tile(int tile_x, int tile_y,
    const B8* __restrict__ x, const B8* __restrict__ w,
    float* __restrict__ logits, float* __restrict__ scores, int m, int bm, bool round_logits = true) {
  const int wave = threadIdx.x / 64, lane = threadIdx.x % 64;
  const int row = lane % 16, group = lane / 16;
  const int first = tile_y * bm, expert = tile_x * 16 + row;
  const bool valid = row < bm && first + row < m;
  const B8* x_row = x + (valid ? (first + row) : 0) * (H / 8);
  const int base0 = wave * 4 + group;
  F4 acc = {};
  // 2-stage software pipeline: overlap the next K128 vector load with the two
  // BF16 MMACs while keeping the exact per-wave K reduction order.
  GateTile cur = read_gate_tile<Packed>(x_row, w, tile_x, row, expert, base0, valid);
#pragma clang loop unroll(disable)
  for (int step = 1; step < H / 128; ++step) {
    GateTile next = read_gate_tile<Packed>(
        x_row, w, tile_x, row, expert, base0 + step * 16, valid);
    // W first: the four FP32 registers span tokens, not experts.
#if defined(__gfx936__)
    acc = __builtin_amdgcn_mmac_f32_16x16x16bf16(cur.b.lo, cur.a.lo, acc);
    acc = __builtin_amdgcn_mmac_f32_16x16x16bf16(cur.b.hi, cur.a.hi, acc);
#endif
    cur = next;
  }
#if defined(__gfx936__)
  acc = __builtin_amdgcn_mmac_f32_16x16x16bf16(cur.b.lo, cur.a.lo, acc);
  acc = __builtin_amdgcn_mmac_f32_16x16x16bf16(cur.b.hi, cur.a.hi, acc);
#endif
  // Separate wave slots (3 KiB LDS) save two workgroup barriers on every path
  // while preserving LightOp's exact FP32 order: (wave0 + wave2) + (wave1 + wave3).
  __shared__ F4 parts[192];
  if (wave) parts[(wave - 1) * 64 + lane] = acc;
  __syncthreads();
  if (wave) return;
  acc = (acc + parts[64 + lane]) + (parts[lane] + parts[128 + lane]);
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const int token = group + 4 * j;
    if (token < bm && first + token < m) {
      const int index = (first + token) * E + expert;
      const float v = round_logits ? round_bf16(acc[j]) : acc[j];
      logits[index] = v;
      scores[index] = sqrtf(v > 20.f ? v : log1pf(__expf(v)));
    }
  }
}

// One wave64 handles two rows by default, one row for packed M=6.
template<int Width = 32>
__device__ __forceinline__ void top6_tile(
    const float* __restrict__ scores, const float* __restrict__ bias,
    const bool* __restrict__ mask, const int64_t* __restrict__ physical,
    float* __restrict__ weights, int64_t* __restrict__ ids,
    int renormalize, float scale, int apply_scale) {
  const int row = blockIdx.x * (64 / Width) + threadIdx.x / Width, lane = threadIdx.x % Width;
  using Key = unsigned long long;
  Key candidates[E / Width];
#pragma unroll
  for (int i = 0; i < E / Width; ++i) {
    const int id = i * Width + lane;
    candidates[i] = rank_key(scores[row * E + id] + bias[id], id);
  }
  int selected = 0;
#pragma unroll
  for (int rank = 0; rank < K; ++rank) {
    Key best = 0;
#pragma unroll
    for (int i = 0; i < E / Width; ++i)
      best = best > candidates[i] ? best : candidates[i];
#pragma unroll
    for (int d = Width / 2; d; d >>= 1) {
      const Key other = __shfl_xor(best, d, Width);
      best = best > other ? best : other;
    }
    if (lane == rank) selected = int(0xffffffffu - static_cast<unsigned>(best));
#pragma unroll
    for (int i = 0; i < E / Width; ++i)
      if (candidates[i] == best) candidates[i] = 0;
  }
  const float value = lane < K ? scores[row * E + selected] : 0.f;
  float sum = 0.f;
#pragma unroll
  for (int i = 0; i < K; ++i) sum += __shfl(value, i, Width);
  if (lane < K) {
    const float norm = renormalize && sum > 0.f ? sum : 1.f;
    const int at = row * K + lane;
    weights[at] = mask[row] ? value / norm * (apply_scale ? scale : 1.f) : 0.f;
    ids[at] = mask[row] ? (physical ? physical[selected] : selected) : -1;
  }
}

extern "C" __global__ __launch_bounds__(256) void gfx936_gate_scores(
    const B8* x, const B8* w, float* logits, float* scores, int round_logits, int m, int bm) {
  gate_tile(blockIdx.x, blockIdx.y, x, w, logits, scores, m, bm, round_logits);
}

extern "C" __global__ __launch_bounds__(64) void gfx936_gate_top6(
    const float* scores, const float* bias, const bool* mask, const int64_t* physical,
    float* weights, int64_t* ids, int renormalize, float scale, int apply_scale) {
  top6_tile(scores, bias, mask, physical, weights, ids, renormalize, scale, apply_scale);
}

extern "C" __global__ __launch_bounds__(256) void gfx936_gate_scores_packed6(
    const B8* x, const B8* w, float* logits, float* scores, int, int, int) {
  gate_tile<true>(blockIdx.x, blockIdx.y, x, w, logits, scores, 6, 2, false);
}

extern "C" __global__ __launch_bounds__(64) void gfx936_gate_top6_packed6(
    const float* scores, const float* bias, const bool* mask, const int64_t* physical,
    float* weights, int64_t* ids, int renormalize, float scale, int apply_scale) {
  top6_tile<64>(scores, bias, mask, physical, weights, ids, renormalize, scale, apply_scale);
}
