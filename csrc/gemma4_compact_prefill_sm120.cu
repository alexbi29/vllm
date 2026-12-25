// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//
// Causal prefill attention over Gemma4's raw compact global KV (SM120).
//
// A cache row is 640 BF16 words (vllm/v1/attention/ops/gemma4_raw_cache.py):
//   [0, 124)   rotated K dims 0-63 and 256-315 (normalized, BF16)
//   [124, 126) FP32 1/rms of the raw projection
//   [126, 128) INT32 token position
//   [128, 640) raw shared K/V projection
// The other K dims are raw * 1/rms * k_norm, so one copy of a row serves both
// Q@K and P@V. It is a drop-in for the 2D Triton reader of
// kernel_unified_attention with the same arithmetic, except that K dims
// 316-319 are rounded to BF16 like the other rotated dims (up to about 2% more
// squared error against an FP64 reference on random data).
//
// A CTA owns kRows query rows (kQ tokens x 8 heads of one KV head). Eight
// compute warps split them as (16 rows) x (128 of the 512 dims): each keeps its
// part of Q and of the output in registers, computes a partial Q@K, and the
// four partial scores of a row group are summed through shared memory. A ninth
// warp issues TMA copies into a ring of 16-token tiles and finishes each tile
// (last four rotated dims, norms, rows past the visible prefix). Tiles use the
// 128-byte swizzle: rows are 1280 bytes apart, so an unswizzled ldmatrix would
// hit the same shared-memory banks for all eight rows.

#include "torch_utils.h"

#include <torch/csrc/stable/library.h>
#include <torch/csrc/stable/tensor.h>
#include <torch/headeronly/core/ScalarType.h>

#include <cuda.h>
#include <cudaTypedefs.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cstdint>

namespace {

using torch::headeronly::ScalarType;

constexpr int kGroups = 2;           // groups of 16 query rows
constexpr int kRows = kGroups * 16;  // query rows per CTA
constexpr int kHeads = 8;            // query heads per KV head
constexpr int kQ = kRows / kHeads;   // query tokens per CTA
constexpr int kWarps = kGroups * 4;  // compute warps
constexpr int kThreads = kWarps * 32 + 32;
constexpr int kTile = 16;   // KV tokens per tile
constexpr int kStages = 4;  // tiles in the ring, used in pairs
constexpr int kRowBytes = 1280;
constexpr int kTileBytes = kTile * kRowBytes;
constexpr int kPartial = kStages * kTileBytes;       // partial scores
constexpr int kNorms = kPartial + kWarps * 2048;     // FP32 1/rms
constexpr int kBars = kNorms + kStages * kTile * 4;  // mbarriers
constexpr int kSmem = kBars + kStages * 3 * 8;
constexpr int kInvByte = 248, kPosByte = 252, kRawByte = 256;
static_assert(kSmem <= 101376, "exceeds the SM120 per-block opt-in limit");

struct Args {
  const uint32_t* q;  // BF16 pairs
  uint32_t* out;      // BF16 pairs
  const int *block_table, *seq_lens, *query_start;
  const char* rope;
  const uint16_t* k_norm;
  int64_t q_stride, out_stride;  // BF16 words per token
  int64_t bt_stride, rope_stride;
  int rows_per_head, words_per_head, block_size;
  int rope_rows, num_seqs;
  bool rope_fp32;
  float scale;
};

extern __shared__ char smem[];

__device__ __forceinline__ uint32_t shared_addr(const void* p) {
  uint64_t v;
  asm("cvta.to.shared.u64 %0, %1;\n" : "=l"(v) : "l"(p));
  return (uint32_t)v;
}
__device__ __forceinline__ void mbar_init(uint32_t a, int count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(a),
               "r"(count));
}
__device__ __forceinline__ void mbar_expect(uint32_t a, uint32_t bytes) {
  asm volatile(
      "mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(a),
      "r"(bytes)
      : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint32_t a) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" ::"r"(a)
               : "memory");
}
__device__ __forceinline__ bool mbar_test(uint32_t a, uint32_t phase) {
  int done;
  asm volatile(
      "{\n .reg .pred p;\n"
      " mbarrier.test_wait.parity.shared::cta.b64 p, [%1], %2;\n"
      " selp.s32 %0, 1, 0, p;\n}\n"
      : "=r"(done)
      : "r"(a), "r"(phase)
      : "memory");
  return done;
}
__device__ __forceinline__ void mbar_wait(uint32_t a, uint32_t phase) {
  asm volatile(
      "{\n .reg .pred p;\n"
      " L%=:\n"
      " mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n"
      " @!p bra.uni L%=;\n}\n" ::"r"(a),
      "r"(phase)
      : "memory");
}
__device__ __forceinline__ void bar_sync(int id, int threads) {
  asm volatile("bar.sync %0, %1;\n" ::"r"(id), "r"(threads) : "memory");
}
__device__ __forceinline__ void tma3d(uint32_t dst, const CUtensorMap* map,
                                      int x, int y, int z, uint32_t mbar) {
  asm volatile(
      "cp.async.bulk.tensor.3d.shared::cta.global.mbarrier::complete_tx::"
      "bytes [%0], [%1, {%2, %3, %4}], [%5];\n" ::"r"(dst),
      "l"(map), "r"(x), "r"(y), "r"(z), "r"(mbar)
      : "memory");
}
__device__ __forceinline__ void ldmatrix(uint32_t* r, uint32_t a) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(a)
               : "memory");
}
__device__ __forceinline__ void ldmatrix_trans(uint32_t* r, uint32_t a) {
  asm volatile(
      "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
      : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
      : "r"(a)
      : "memory");
}
__device__ __forceinline__ void mma(float* c, const uint32_t* a, uint32_t b0,
                                    uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, "
      "{%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t pack(float lo, float hi) {
  uint32_t r;
  asm("cvt.rn.bf16x2.f32 %0, %1, %2;\n" : "=r"(r) : "f"(hi), "f"(lo));
  return r;
}
__device__ __forceinline__ float lo16(uint32_t x) {
  return __uint_as_float(x << 16);
}
__device__ __forceinline__ float hi16(uint32_t x) {
  return __uint_as_float(x & 0xffff0000u);
}
// Offset of a byte of a cache row in a tile: ten 128-byte columns of 16 rows,
// 16-byte unit u of row r stored at slot u ^ (r & 7).
__device__ __forceinline__ uint32_t tile_offset(int row, int byte) {
  return ((byte >> 7) << 11) + (row << 7) +
         ((((byte >> 4) & 7) ^ (row & 7)) << 4) + (byte & 15);
}
template <typename T>
__device__ __forceinline__ T& at(int byte) {
  return *reinterpret_cast<T*>(smem + byte);
}
// Four consecutive RoPE table values; zeros outside the table, like the writer.
__device__ __forceinline__ void rope4(const Args& a, int pos, int dim,
                                      float* o) {
  o[0] = o[1] = o[2] = o[3] = 0.f;
  if (pos < 0 || pos >= a.rope_rows) return;
  const int64_t i = (int64_t)pos * a.rope_stride + dim;
  if (a.rope_fp32) {
    const float* p = reinterpret_cast<const float*>(a.rope) + i;
    for (int k = 0; k < 4; ++k) o[k] = p[k];
  } else {
    const uint32_t* p = reinterpret_cast<const uint32_t*>(
        reinterpret_cast<const uint16_t*>(a.rope) + i);
    o[0] = lo16(p[0]), o[1] = hi16(p[0]), o[2] = lo16(p[1]), o[3] = hi16(p[1]);
  }
}

// Copies tiles and finishes them in pairs, ahead of the compute warps.
__device__ __forceinline__ void feed_tiles(const Args& a,
                                           const CUtensorMap* map, int seq,
                                           int kv_head, int visible, int tiles,
                                           float k_norm, uint32_t base) {
  const uint32_t full = base + kBars, ready = full + kStages * 8,
                 empty = ready + kStages * 8;
  const int lane = threadIdx.x & 31, row = lane & 15;
  const int* bt = a.block_table + (int64_t)seq * a.bt_stride;
  int issued = 0, finished = 0;
  while (finished < tiles) {
    int go = 0;
    if (issued < tiles) {
      if (lane == 0)
        go = issued < kStages || mbar_test(empty + (issued % kStages) * 8,
                                           (issued / kStages - 1) & 1);
      go = __shfl_sync(~0u, go, 0);
    }
    if (go) {
      if (lane == 0) {
        // The padding tile of an odd count re-reads a valid page.
        const int s = issued % kStages, t0 = issued * kTile,
                  t = t0 < visible ? t0 : t0 - kTile;
        const int y = kv_head * a.rows_per_head + t % a.block_size,
                  z = bt[t / a.block_size];
        mbar_expect(full + s * 8, kTileBytes);
        for (int c = 0; c < kRowBytes / 128; ++c)
          tma3d(base + s * kTileBytes + c * 2048, map,
                kv_head * a.words_per_head + c * 64, y, z, full + s * 8);
      }
      ++issued;
      continue;
    }
    if (finished + 1 >= issued) continue;
    const int s = finished % kStages;
    const uint32_t phase = (finished / kStages) & 1;
    if (lane == 0)
      go = mbar_test(full + s * 8, phase) && mbar_test(full + s * 8 + 8, phase);
    go = __shfl_sync(~0u, go, 0);
    if (!go) continue;
    mbar_wait(full + s * 8, phase);
    mbar_wait(full + s * 8 + 8, phase);
    if ((finished + 2) * kTile > visible) {
      // Stale rows may hold inf/NaN, which P = 0 would not cancel.
      for (int t = max(visible - finished * kTile, 0); t < 2 * kTile; ++t)
        for (int o = lane * 4; o < kRowBytes; o += 128)
          at<uint32_t>((s + t / kTile) * kTileBytes +
                       tile_offset(t % kTile, o)) = 0u;
      __syncwarp();
    }
    const int tile = (s + (lane >> 4)) * kTileBytes;
    const float inv = at<float>(tile + tile_offset(row, kInvByte));
    const int pos = at<int>(tile + tile_offset(row, kPosByte));
    __syncwarp();
    float c[4], n[4];
    rope4(a, pos, 60, c);
    rope4(a, pos, 316, n);
    const uint2 x = at<uint2>(tile + tile_offset(row, kRawByte + 60 * 2));
    const uint2 y = at<uint2>(tile + tile_offset(row, kRawByte + 316 * 2));
    const float g = inv * k_norm;
    uint2 k;
    k.x = pack((lo16(y.x) * c[0] + lo16(x.x) * n[0]) * g,
               (hi16(y.x) * c[1] + hi16(x.x) * n[1]) * g);
    k.y = pack((lo16(y.y) * c[2] + lo16(x.y) * n[2]) * g,
               (hi16(y.y) * c[3] + hi16(x.y) * n[3]) * g);
    // K dims 316-319 take the place of the metadata words.
    at<uint2>(tile + tile_offset(row, kInvByte)) = k;
    at<float>(kNorms + (s * kTile + lane) * 4) = inv;
    __syncwarp();
    if (lane == 0) {
      mbar_arrive(ready + s * 8);
      mbar_arrive(ready + s * 8 + 8);
    }
    finished += 2;
  }
}

__global__ void __launch_bounds__(kThreads, 1)
    gemma4_compact_prefill_kernel(const __grid_constant__ Args a,
                                  const __grid_constant__ CUtensorMap map) {
  const int block = blockIdx.x, kv_head = blockIdx.y;
  int seq = 0;
  for (int hi = a.num_seqs; hi - seq > 1;) {
    const int mid = (seq + hi) / 2;
    if (a.query_start[mid] / kQ + mid <= block)
      seq = mid;
    else
      hi = mid;
  }
  const int first = a.query_start[seq];
  const int query_len = a.query_start[seq + 1] - first;
  const int local = (block - (first / kQ + seq)) * kQ;
  if (local >= query_len) return;
  const int seq_len = a.seq_lens[seq], context = seq_len - query_len;
  const int visible = context + min(local + kQ, query_len);
  const int tiles = (visible + 2 * kTile - 1) / (2 * kTile) * 2;

  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const uint32_t base = shared_addr(smem);
  const uint32_t full = base + kBars, ready = full + kStages * 8,
                 empty = ready + kStages * 8;
  if (threadIdx.x == 0) {
    for (int s = 0; s < kStages; ++s) {
      mbar_init(full + s * 8, 1);
      mbar_init(ready + s * 8, 1);
      mbar_init(empty + s * 8, kWarps);
    }
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  }
  __syncthreads();
  const float k_norm = lo16(*a.k_norm);
  if (warp == kWarps) {
    feed_tiles(a, &map, seq, kv_head, visible, tiles, k_norm, base);
    return;
  }

  // mma lanes hold rows g and g + 8 of a 16-row group: head g of two tokens.
  const int group = warp >> 2, part = warp & 3, g = lane >> 2, l = lane & 3;
  const int token = local + group * 2;
  const bool valid0 = token < query_len, valid1 = token + 1 < query_len;
  const int64_t word = (int64_t)(kv_head * kHeads + g) * 256 + part * 64 + l;
  uint32_t q[8][4];
  {
    const uint32_t* p = a.q + (first + token) * (a.q_stride / 2) + word;
    const uint32_t* p1 = p + a.q_stride / 2;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      q[k][0] = valid0 ? p[k * 8] : 0;
      q[k][1] = valid1 ? p1[k * 8] : 0;
      q[k][2] = valid0 ? p[k * 8 + 4] : 0;
      q[k][3] = valid1 ? p1[k * 8 + 4] : 0;
    }
  }
  float acc[16][4];
#pragma unroll
  for (int i = 0; i < 64; ++i) acc[i >> 2][i & 3] = 0.f;
  float max0 = -INFINITY, max1 = -INFINITY, sum0 = 0.f, sum1 = 0.f;
  // Verification rows batched with a prefill keep the two-term P@V.
  const bool split_p = query_len <= 4;
  // Parts 0 and 2 start with 64 rotated dims, stored apart from the raw ones.
  const bool rotated = !(part & 1);
  const int raw_byte = kRawByte + part * 256;
  const int head_byte = rotated ? part * 64 : raw_byte;
  const int row8 = lane & 7, unit = (lane >> 3) * 16;

  for (int j = 0; j < tiles; j += 2) {
    const int s = j % kStages;
    const uint32_t tile = base + s * kTileBytes;
    mbar_wait(ready + s * 8, (j / kStages) & 1);
    mbar_wait(ready + s * 8 + 8, (j / kStages) & 1);
    float inv[8];
#pragma unroll
    for (int i = 0; i < 8; ++i)
      inv[i] =
          at<float>(kNorms + (s * kTile + (i >> 1) * 8 + l * 2 + (i & 1)) * 4);

    // Partial Q@K over this warp's dims, 32 KV tokens in blocks of 8.
    {
      float c[4][2][4];
#pragma unroll
      for (int i = 0; i < 32; ++i) c[i >> 3][(i >> 2) & 1][i & 3] = 0.f;
#pragma unroll
      for (int k = 0; k < 2; ++k) {
        uint32_t b[4][2][4];
#pragma unroll
        for (int n = 0; n < 4; ++n) {
          const uint32_t t = tile + (n >> 1) * kTileBytes;
          const int row = (n & 1) * 8 + row8;
          ldmatrix(b[n][0], t + tile_offset(row, head_byte + k * 64 + unit));
          ldmatrix(b[n][1],
                   t + tile_offset(row, raw_byte + k * 64 + 128 + unit));
        }
#pragma unroll
        for (int z = 0; z < 2; ++z)
#pragma unroll
          for (int n = 0; n < 4; ++n)
#pragma unroll
            for (int h = 0; h < 2; ++h)
              mma(c[n][h], q[2 * (k + 2 * h) + z], b[n][h][2 * z],
                  b[n][h][2 * z + 1]);
      }
#pragma unroll
      for (int n = 0; n < 4; ++n) {
        float r[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const float scale = inv[n * 2 + (i & 1)] * k_norm;
          r[i] = rotated ? c[n][1][i] * scale + c[n][0][i]
                         : (c[n][0][i] + c[n][1][i]) * scale;
        }
        at<float4>(kPartial + warp * 2048 + n * 512 + lane * 16) =
            make_float4(r[0], r[1], r[2], r[3]);
      }
    }
    bar_sync(1 + group, 128);

    // Every warp of the group sums the same scores and updates its softmax.
    float score[4][4], top0 = -INFINITY, top1 = -INFINITY;
#pragma unroll
    for (int n = 0; n < 4; ++n) {
      float4 x[4];
#pragma unroll
      for (int d = 0; d < 4; ++d)
        x[d] =
            at<float4>(kPartial + (group * 4 + d) * 2048 + n * 512 + lane * 16);
      const int k = j * kTile + n * 8 + l * 2, last = context + token;
      score[n][0] = x[0].x + x[1].x + x[2].x + x[3].x;
      score[n][1] = x[0].y + x[1].y + x[2].y + x[3].y;
      score[n][2] = x[0].z + x[1].z + x[2].z + x[3].z;
      score[n][3] = x[0].w + x[1].w + x[2].w + x[3].w;
#pragma unroll
      for (int i = 0; i < 4; ++i)
        score[n][i] =
            k + (i & 1) <= last + (i >> 1) ? a.scale * score[n][i] : -INFINITY;
      top0 = fmaxf(top0, fmaxf(score[n][0], score[n][1]));
      top1 = fmaxf(top1, fmaxf(score[n][2], score[n][3]));
    }
#pragma unroll
    for (int o = 1; o < 4; o <<= 1) {
      top0 = fmaxf(top0, __shfl_xor_sync(~0u, top0, o));
      top1 = fmaxf(top1, __shfl_xor_sync(~0u, top1, o));
    }
    top0 = fmaxf(top0, max0);
    top1 = fmaxf(top1, max1);
    if (__any_sync(~0u, (top0 != max0) | (top1 != max1))) {
      const float r0 = max0 == top0 ? 1.f : __expf(max0 - top0);
      const float r1 = max1 == top1 ? 1.f : __expf(max1 - top1);
      sum0 *= r0;
      sum1 *= r1;
#pragma unroll
      for (int i = 0; i < 16; ++i) {
        acc[i][0] *= r0;
        acc[i][1] *= r0;
        acc[i][2] *= r1;
        acc[i][3] *= r1;
      }
      max0 = top0;
      max1 = top1;
    }
    uint32_t p_hi[2][4], p_lo[2][4];
#pragma unroll
    for (int n = 0; n < 4; ++n) {
      float p[4];
#pragma unroll
      for (int i = 0; i < 4; ++i)
        p[i] = score[n][i] == -INFINITY
                   ? 0.f
                   : __expf(score[n][i] - (i < 2 ? max0 : max1));
      sum0 += p[0] + p[1];  // this lane's columns; reduced after the loop
      sum1 += p[2] + p[3];
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        const float x = p[2 * i] * inv[n * 2],
                    y = p[2 * i + 1] * inv[n * 2 + 1];
        const uint32_t hi = pack(x, y);
        p_hi[n >> 1][(n & 1) * 2 + i] = hi;
        p_lo[n >> 1][(n & 1) * 2 + i] =
            split_p ? pack(x - lo16(hi), y - hi16(hi)) : 0;
      }
    }

    const int row16 = lane & 15, unit2 = (lane >> 4) * 16;
#pragma unroll
    for (int t = 0; t < 2; ++t) {
#pragma unroll
      for (int i = 0; i < 8; i += 4) {
        uint32_t b[4][4];
#pragma unroll
        for (int h = 0; h < 4; ++h)
          ldmatrix_trans(
              b[h], tile + t * kTileBytes +
                        tile_offset(row16, raw_byte + (i + h) * 32 + unit2));
#pragma unroll
        for (int h = 0; h < 8; ++h)
          mma(acc[2 * i + h], p_hi[t], b[h >> 1][(h & 1) * 2],
              b[h >> 1][(h & 1) * 2 + 1]);
        if (split_p)
#pragma unroll
          for (int h = 0; h < 8; ++h)
            mma(acc[2 * i + h], p_lo[t], b[h >> 1][(h & 1) * 2],
                b[h >> 1][(h & 1) * 2 + 1]);
      }
      __syncwarp();
      if (lane == 0) mbar_arrive(empty + (s + t) * 8);
    }
    bar_sync(1 + group, 128);  // the partial-score buffer is free again
  }

#pragma unroll
  for (int o = 1; o < 4; o <<= 1) {
    sum0 += __shfl_xor_sync(~0u, sum0, o);
    sum1 += __shfl_xor_sync(~0u, sum1, o);
  }
  float r0 = 1.f / sum0, r1 = 1.f / sum1;
  if (seq_len == 1) {
    // One visible token: normalize it in FP32 instead of through BF16 P.
    r0 = r1 = at<float>(kNorms);
#pragma unroll
    for (int i = 0; i < 64; ++i)
      acc[i >> 2][i & 3] = lo16(at<uint16_t>(
          tile_offset(0, raw_byte + ((i >> 2) * 8 + l * 2 + (i & 1)) * 2)));
  }
  uint32_t* o = a.out + (first + token) * (a.out_stride / 2) + word;
  uint32_t* o1 = o + a.out_stride / 2;
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    if (valid0) o[i * 4] = pack(acc[i][0] * r0, acc[i][1] * r0);
    if (valid1) o1[i * 4] = pack(acc[i][2] * r1, acc[i][3] * r1);
  }
}

void check_cuda(cudaError_t err, const char* what) {
  STD_TORCH_CHECK(err == cudaSuccess, "gemma4_compact_prefill ", what, ": ",
                  cudaGetErrorString(err));
}

PFN_cuTensorMapEncodeTiled_v12000 encode_tiled() {
  static const PFN_cuTensorMapEncodeTiled_v12000 fn = [] {
    void* ptr = nullptr;
    cudaDriverEntryPointQueryResult status;
    const cudaError_t err = cudaGetDriverEntryPointByVersion(
        "cuTensorMapEncodeTiled", &ptr, 12000, cudaEnableDefault, &status);
    STD_TORCH_CHECK(
        err == cudaSuccess && status == cudaDriverEntryPointSuccess,
        "gemma4_compact_prefill: failed to resolve cuTensorMapEncodeTiled");
    return reinterpret_cast<PFN_cuTensorMapEncodeTiled_v12000>(ptr);
  }();
  return fn;
}

}  // namespace

// `cache` is [blocks, block size, KV heads, 640] in either memory order.
void gemma4_compact_prefill(torch::stable::Tensor const& q,
                            torch::stable::Tensor const& cache,
                            torch::stable::Tensor& out,
                            torch::stable::Tensor const& block_table,
                            torch::stable::Tensor const& seq_lens,
                            torch::stable::Tensor const& query_start,
                            torch::stable::Tensor const& rope,
                            torch::stable::Tensor const& k_norm, double scale) {
  STD_TORCH_CHECK(cache.scalar_type() == ScalarType::BFloat16 &&
                      cache.dim() == 4 && cache.size(3) == 640 &&
                      cache.stride(3) == 1 && cache.size(1) % kTile == 0 &&
                      reinterpret_cast<uintptr_t>(cache.data_ptr()) % 16 == 0,
                  "cache must be bf16 [blocks, 16n tokens, KV heads, 640]");
  const int64_t block = cache.size(1), heads = cache.size(2);
  // Rows of one head are adjacent, or the heads of one token are.
  const bool head_major =
      cache.stride(1) == 640 && cache.stride(2) == 640 * block;
  STD_TORCH_CHECK(
      cache.stride(0) >= 640 * block * heads && cache.stride(0) % 8 == 0 &&
          (head_major ||
           (cache.stride(2) == 640 && cache.stride(1) == 640 * heads)),
      "cache rows must be dense within a block, tokens or heads outermost");
  const int64_t words = head_major ? 640 : 640 * heads;
  for (const auto* t : {&q, static_cast<const torch::stable::Tensor*>(&out)})
    STD_TORCH_CHECK(t->scalar_type() == ScalarType::BFloat16 && t->dim() == 3 &&
                        t->size(0) == q.size(0) &&
                        t->size(1) == heads * kHeads && t->size(2) == 512 &&
                        t->stride(2) == 1 && t->stride(1) == 512 &&
                        t->stride(0) % 2 == 0 &&
                        reinterpret_cast<uintptr_t>(t->data_ptr()) % 4 == 0,
                    "q and out must be bf16 [tokens, 8 * KV heads, 512]");
  STD_TORCH_CHECK(block_table.scalar_type() == ScalarType::Int &&
                      block_table.dim() == 2 && block_table.stride(1) == 1 &&
                      seq_lens.scalar_type() == ScalarType::Int &&
                      seq_lens.is_contiguous() &&
                      query_start.scalar_type() == ScalarType::Int &&
                      query_start.is_contiguous(),
                  "block_table, seq_lens and query_start must be int32");
  const int64_t seqs = seq_lens.numel();
  STD_TORCH_CHECK(block_table.size(0) >= seqs && query_start.numel() > seqs,
                  "block_table or query_start is too short");
  const bool rope_fp32 = rope.scalar_type() == ScalarType::Float;
  STD_TORCH_CHECK((rope_fp32 || rope.scalar_type() == ScalarType::BFloat16) &&
                      rope.dim() == 2 && rope.size(1) == 512 &&
                      rope.stride(1) == 1 && rope.stride(0) % 2 == 0 &&
                      reinterpret_cast<uintptr_t>(rope.data_ptr()) % 4 == 0,
                  "rope must be a bf16 or fp32 [positions, 512] table");
  STD_TORCH_CHECK(
      k_norm.scalar_type() == ScalarType::BFloat16 && k_norm.numel() == 1,
      "k_norm must be one bf16 value");
  const int device = q.get_device_index();
  for (const auto* t : {&cache, static_cast<const torch::stable::Tensor*>(&out),
                        &block_table, &seq_lens, &query_start, &rope, &k_norm})
    STD_TORCH_CHECK(t->is_cuda() && t->get_device_index() == device,
                    "all tensors must be on the device of q");
  if (q.size(0) == 0 || seqs == 0) return;
  const torch::stable::accelerator::DeviceGuard device_guard(device);

  CUtensorMap map;
  const cuuint64_t dims[3] = {(cuuint64_t)words,
                              (cuuint64_t)(head_major ? heads * block : block),
                              (cuuint64_t)cache.size(0)};
  // Blocks may be padded to the page size of the shared KV pool.
  const cuuint64_t strides[2] = {(cuuint64_t)words * 2,
                                 (cuuint64_t)cache.stride(0) * 2};
  const cuuint32_t box[3] = {64, kTile, 1}, step[3] = {1, 1, 1};
  const CUresult r = encode_tiled()(
      &map, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 3,
      const_cast<void*>(cache.data_ptr()), dims, strides, box, step,
      CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
      CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  STD_TORCH_CHECK(r == CUDA_SUCCESS,
                  "gemma4_compact_prefill: tensor map encode failed ", (int)r);

  Args a{};
  a.q = reinterpret_cast<const uint32_t*>(q.data_ptr());
  a.out = reinterpret_cast<uint32_t*>(out.mutable_data_ptr());
  a.block_table = reinterpret_cast<const int*>(block_table.data_ptr());
  a.seq_lens = reinterpret_cast<const int*>(seq_lens.data_ptr());
  a.query_start = reinterpret_cast<const int*>(query_start.data_ptr());
  a.rope = reinterpret_cast<const char*>(rope.data_ptr());
  a.k_norm = reinterpret_cast<const uint16_t*>(k_norm.data_ptr());
  a.q_stride = q.stride(0);
  a.out_stride = out.stride(0);
  a.bt_stride = block_table.stride(0);
  a.rope_stride = rope.stride(0);
  a.rows_per_head = head_major ? (int)block : 0;
  a.words_per_head = head_major ? 0 : 640;
  a.block_size = (int)block;
  a.rope_rows = (int)rope.size(0);
  a.num_seqs = (int)seqs;
  a.rope_fp32 = rope_fp32;
  a.scale = (float)scale;

  static std::atomic<uint64_t> smem_set{0};
  const uint64_t bit = uint64_t{1} << (device & 63);
  if (!(smem_set.load(std::memory_order_relaxed) & bit)) {
    check_cuda(cudaFuncSetAttribute(gemma4_compact_prefill_kernel,
                                    cudaFuncAttributeMaxDynamicSharedMemorySize,
                                    kSmem),
               "shared memory");
    smem_set.fetch_or(bit, std::memory_order_relaxed);
  }
  const dim3 grid((unsigned)(q.size(0) / kQ + seqs), (unsigned)heads);
  gemma4_compact_prefill_kernel<<<grid, kThreads, kSmem,
                                  get_current_cuda_stream(device)>>>(a, map);
  check_cuda(cudaGetLastError(), "launch");
}

STABLE_TORCH_LIBRARY_IMPL(_C, CUDA, m) {
  m.impl("gemma4_compact_prefill", TORCH_BOX(&gemma4_compact_prefill));
}
