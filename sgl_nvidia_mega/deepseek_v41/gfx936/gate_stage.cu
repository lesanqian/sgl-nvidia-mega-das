// SPDX-License-Identifier: Apache-2.0
// Humming IPC v2, g02996be only. Compiled after mega_gate.cu and ipc_protocol.cuh.
using namespace humming::megamoe;
static_assert(kProtocolVersion == 2u);
extern "C" __global__ __launch_bounds__(320) void gfx936_top6_native_stage(
    const float* scores, const float* bias, const bool* mask, const int64_t* physical,
    float* weights, int64_t* ids, int norm, float scale, int apply,
    const uint16_t* x, uint8_t* base, float* local_w, int64_t stride,
    int8_t* shared_q, float* shared_s) {
  constexpr int T = 320;
  const int row = blockIdx.x, t = threadIdx.x, lane = t % 64;
  const auto layout = IpcLayout::make_decode(8, 384, 6, 5120, 2304, 192, stride);
  const unsigned slot_id = reinterpret_cast<uint32_t*>(base)[kEpochWordIdx] & 1u;
  auto* slot = layout.slot_ptr(base, slot_id);
  if (t < 64) {
    top6_tile<64>(scores, bias, mask, physical, weights, ids, norm, scale, apply);
    if (t < 6) {
      const int i = row * 6 + t;
      const int64_t id = ids[i];
      reinterpret_cast<uint16_t*>(slot + layout.off_ids)[i] =
          id >= 0 && id < 384 ? uint16_t(id) : kInvalidExpert;
      local_w[slot_id * 192 * 6 + i] = weights[i];
    }
    if (!row && !t) *reinterpret_cast<int32_t*>(slot + layout.off_n_valid) = gridDim.x;
  }
  __shared__ float maxima[5];
  float values[16], peak = 0.f;
#pragma unroll
  for (int i=0; i<16; ++i) {
    values[i] = __uint_as_float(unsigned(x[row * H + i*T+t]) << 16);
    peak = fmaxf(peak, fabsf(values[i]));
  }
  for (int d=32; d; d>>=1) peak = fmaxf(peak, __shfl_down(peak, d, 64));
  if (!lane) maxima[t/64] = peak;
  __syncthreads();
  peak = 0.f;
#pragma unroll
  for (int i=0; i<5; ++i) peak = fmaxf(peak, maxima[i]);
  // IPC and LightOp have different tiny-row floors. Never expose an IPC slot
  // as a fixed graph operand: the epoch swaps slots on every replay.
  const float sp = fmaxf(peak, 1.e-10f);
  peak = fmaxf(peak, 1.e-6f);
  if (!t) {
    reinterpret_cast<float*>(slot + layout.off_scales)[row] = peak * (1.f/127.f);
    if (shared_s) shared_s[row] = sp / 127.f;
  }
  const float inv = 127.f / peak;
  auto* dst = reinterpret_cast<int8_t*>(slot + layout.off_payload) + row*H;
#pragma unroll
  for (int i=0; i<16; ++i) {
    const int8_t q = int8_t(nearbyintf(values[i]*inv));
    dst[i*T+t] = q;
    if (shared_q) shared_q[row*H+i*T+t] = sp == peak ? q : int8_t(nearbyintf(values[i]*(127.f/sp)));
  }
}
