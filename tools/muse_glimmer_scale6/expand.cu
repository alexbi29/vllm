// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#include <cuda_runtime.h>
#include <stdint.h>

// One warp per 128 x 128 tile. Both output scales are preswizzled for CUTLASS.
__global__ void expand_pair(uint32_t const* __restrict__ first,
                            uint32_t const* __restrict__ second,
                            uint4* __restrict__ out1, uint4* __restrict__ out2,
                            int count1, int count2) {
  int warp = (int(blockIdx.x) * blockDim.x + int(threadIdx.x)) / 32;
  if (warp >= count1 + count2) return;
  int lane = threadIdx.x % 32;
  int tile = warp < count1 ? warp : (warp - count1);
  auto src = (warp < count1 ? first : second) + tile * 192 + lane;
  auto dst = (warp < count1 ? out1 : out2) + tile * 64 + lane;
  uint32_t a0 = src[0], a1 = src[32], b0 = src[64], b1 = src[96], c0 = src[128],
           c1 = src[160];
  auto high = [](uint32_t a, uint32_t b, uint32_t c) {
    return 0x40404040u | ((a >> 6) & 0x03030303u) | ((b >> 4) & 0x0c0c0c0cu) |
           ((c >> 2) & 0x30303030u);
  };
  auto low = [](uint32_t v) { return (v & 0x3f3f3f3fu) | 0x40404040u; };
  dst[0] = make_uint4(low(a0), low(a1), low(b0), low(b1));
  dst[32] = make_uint4(low(c0), low(c1), high(a0, b0, c0), high(a1, b1, c1));
}
extern "C" __attribute__((visibility("default"))) int expand(void const* a,
                                                             void const* b,
                                                             void* x, void* y,
                                                             int n1, int n2,
                                                             cudaStream_t s) {
  if (n1 < 0 || n2 < 0 || n1 > 16224 || n2 > 8112 || (!a && n1) || (!b && n2) ||
      !x || !y || n1 + n2 == 0)
    return -1;
  constexpr int W = 4;
  expand_pair<<<(n1 + n2 + W - 1) / W, 32 * W, 0, s>>>(
      static_cast<uint32_t const*>(a), static_cast<uint32_t const*>(b),
      static_cast<uint4*>(x), static_cast<uint4*>(y), n1, n2);
  return int(cudaPeekAtLastError());
}
