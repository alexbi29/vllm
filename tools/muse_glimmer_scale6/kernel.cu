// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

#include <flashinfer/gemm/fp4_gemm_cutlass_template_sm120.h>

namespace flashinfer::gemm {
// Use the SM120 schedules and epilogue of FlashInfer with weights as operand A.
#define MUSE_TILE(N, K)                                                   \
  INSTANTIATE_FP4_GEMM_KERNEL_LAUNCHER(__nv_bfloat16, 128, N, K, 1, 1, 1, \
                                       _1SM, true)                        \
  using DP = Fp4Gemm___nv_bfloat16_128_##N##_##K##true;                   \
  using SK = Fp4Gemm___nv_bfloat16_128_##N##_##K##true_StreamK;

#if TILE == 0
MUSE_TILE(32, 128)
#elif TILE == 1
MUSE_TILE(32, 256)
#elif TILE == 3
MUSE_TILE(64, 256)
#elif TILE == 4
MUSE_TILE(128, 128)
#else
  #error invalid tile
#endif
#undef MUSE_TILE

extern "C" __attribute__((visibility("default"))) int ENTRY(
    void* y, void const* x, void const* w, void const* xs, void const* ws,
    float const* alpha, int m, int n, int k, void* scratch, size_t bytes,
    cudaStream_t stream, int stream_k) {
  if (!y || !x || !w || !xs || !ws || !alpha || !scratch || m < 1 || m > 256 ||
      !((k == 6656 && n == 39936) || (k == 19968 && n == 6656)))
    return -1;
  try {
    if (stream_k) {
      runFp4GemmImpl<SK>(y, w, x, ws, xs, alpha, n, m, k, 1,
                         static_cast<char*>(scratch), bytes, stream, " scale6");
    } else {
      runFp4GemmImpl<DP>(y, w, x, ws, xs, alpha, n, m, k, 1,
                         static_cast<char*>(scratch), bytes, stream, " scale6");
    }
  } catch (std::exception const& e) {
    std::fprintf(stderr, "Muse scale6: %s\n", e.what());
    return -2;
  }
  return int(cudaPeekAtLastError());
}
}  // namespace flashinfer::gemm
