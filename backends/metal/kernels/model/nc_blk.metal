// NemoChonk's bf16 matrices in blocks (NC_BLK): Model::blk_init converts them at start, blk_mm runs them.
//
// Layout: the weights of 32 outputs x 64 columns are one run of 4,096 bytes. Weight (n, k) of an [N][K] matrix is number
//   (n / 32) 32 K + (k / 64) 2048 + (n % 32) 64 + k % 64;  N is padded to 32 with zero rows, K % 64 == 0.
// Why: a step should read a matrix once for all its rows, at the memory's speed. nc_mv16 reads the output head again for
// every 8 rows: 14.4 ms at 64 rows on a Mac Studio M5 Ultra (64 GPU cores). matmul2d over the checkpoint's rows reads it
// once, but takes a short piece of each of 16-128 of them at a time, which stops near 740 GB/s (2.1 ms). A block is one
// run: 1.4 ms at 1-16 rows, 1.7 ms at 64 (940-1,180 GB/s).
// fp32 sums as in nc_mv16, in another order.
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
#include "models/nemochonk/args.h"

// at start: rows [N][K] -> blocks. grid (K / 32, N padded to 32): a thread moves 32 weights
kernel void nc_blk_pack(device const bfloat4* W [[buffer(0)]], device bfloat4* Q [[buffer(1)]], constant NcBlk& a [[buffer(2)]],
                        uint2 id [[thread_position_in_grid]]) {
  const size_t n = id.y, b = id.x, o = (n / 32 * 32 * a.K + b / 2 * 2048 + n % 32 * 64 + b % 2 * 32) / 4;
  for (int i = 0; i < 8; i++) Q[o + i] = (int)n < a.N ? W[(n * (a.K / 32) + b) * 8 + i] : bfloat4(0);
}

// OUT, what a product is stored as: 0 bf16, 1 fp32, 2 bf16 through the squared ReLU (nc_relu2_f's bits: the rounded sum first)
template <int OUT>
inline void blk_store(device void* C, size_t at, float v, float clamp) {
  if (OUT == 1) { ((device float*)C)[at] = v; return; }
  if (OUT == 2) { const float r = max(clamp * precise::tanh(float(bfloat(v)) / clamp), 0.f); v = r * r; }
  ((device bfloat*)C)[at] = bfloat(v);
}

// C [M][N] = A [M][K] W^T for up to R rows. A threadgroup makes 8 outputs, its 8 simdgroups split K, a lane has 16
// columns of one output: a simdgroup's load is 8 rows of a block. A row's bits do not depend on R. grid ceil(N / 8), 256
// threads
struct BlkRun { bfloat4 v[4]; };
template <int R, int OUT>
kernel void nc_blk_mv(device const bfloat* A [[buffer(0)]], device const bfloat* W [[buffer(1)]], device void* C [[buffer(2)]],
                      constant NcBlk& a [[buffer(3)]], uint tg [[threadgroup_position_in_grid]],
                      uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float red[8][8][R];  // simdgroup, output, row
  device const bfloat* w = W + (size_t)(tg / 4) * 32 * a.K + (tg % 4) * 512 + lane * 16;
  float acc[R];
#pragma unroll
  for (int r = 0; r < R; r++) acc[r] = 0;
  for (int g = sg; g < a.K / 64; g += 8) {
    const BlkRun u = *(device const BlkRun*)(w + g * 2048);
    BlkRun x[R];
#pragma unroll
    for (int r = 0; r < R; r++) x[r] = *(device const BlkRun*)(A + (size_t)min(r, a.M - 1) * a.K + g * 64 + lane % 4 * 16);
    const float4 w0 = float4(u.v[0]), w1 = float4(u.v[1]), w2 = float4(u.v[2]), w3 = float4(u.v[3]);  // once: at 8 rows twice as fast
#pragma unroll
    for (int r = 0; r < R; r++)
      acc[r] += dot(w0, float4(x[r].v[0])) + dot(w1, float4(x[r].v[1])) + dot(w2, float4(x[r].v[2])) + dot(w3, float4(x[r].v[3]));
  }
#pragma unroll
  for (int r = 0; r < R; r++) {
    float t = acc[r] + quad_shuffle_xor(acc[r], 1);
    t += quad_shuffle_xor(t, 2);
    if (lane % 4 == 0) red[sg][lane / 4][r] = t;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const int e = sg * 32 + lane, r = e / 8, n = tg * 8 + e % 8;
  if (r >= min(R, a.M) || n >= a.N) return;
  float v = 0;
  for (int q = 0; q < 8; q++) v += red[q][e % 8][r];
  blk_store<OUT>(C, (size_t)r * a.N + n, v, a.clamp);
}
#define NC_BLK_MV(R, O, OUT) \
  template [[host_name("nc_blk_mv_" #R O)]] kernel void nc_blk_mv<R, OUT>(device const bfloat*, device const bfloat*, device void*, constant NcBlk&, uint, uint, uint);
NC_BLK_MV(4, "_b", 0) NC_BLK_MV(4, "_f", 1) NC_BLK_MV(4, "_a", 2) NC_BLK_MV(8, "_b", 0) NC_BLK_MV(8, "_f", 1) NC_BLK_MV(8, "_a", 2)

// The same on the tensor units, BM rows x 32 outputs a threadgroup: matmul2d takes its rows of A and one block after the
// other straight from memory. The threadgroup's KS simdgroups split K and are added up at the end, which keeps more loads
// in flight. Small matrices need that (the router, 512 outputs, 64 rows, 28 layers: 0.25 ms with 8, 1.4 ms with one).
// grid (ceil(M / BM), ceil(N / 32)), 32 KS threads
template <int BM, int KS, int OUT>
kernel void nc_blk_mm(device bfloat* A [[buffer(0)]], device bfloat* W [[buffer(1)]], device void* C [[buffer(2)]],
                      constant NcBlk& a [[buffer(3)]], uint2 tg [[threadgroup_position_in_grid]],
                      uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  using namespace mpp::tensor_ops;
  using T2 = dextents<int32_t, 2>;
  using Mem = tensor<device bfloat, T2, tensor_inline>;
  constexpr auto desc = matmul2d_descriptor(BM, 32, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroup> op;
  threadgroup float red[KS > 1 ? KS * BM * 32 : 1];
  const int m0 = tg.x * BM, n0 = tg.y * 32;
  device bfloat* wb = W + (size_t)n0 * a.K;
  Mem x(A, T2(a.K, a.M)), w0(wb, T2(64, 32));
  auto x0 = x.slice(0, m0);
  auto d = op.template get_destination_cooperative_tensor<decltype(x0), decltype(w0), float>();
  for (ushort i = 0; i < d.get_capacity(); i++) d[i] = 0;
  for (int g = sg; g < a.K / 64; g += KS) {
    auto xg = x.slice(g * 64, m0);
    Mem wg(wb + (size_t)g * 2048, T2(64, 32));
    op.run(xg, wg, d);
  }
  if (KS > 1) {  // element i of a lane is the same (row, output) in every simdgroup
    for (ushort i = 0; i < d.get_capacity(); i++) red[(sg * BM + i) * 32 + lane] = d[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  for (ushort i = sg * (BM / KS); i < (sg + 1) * (BM / KS); i++) {  // each simdgroup stores its part of them
    if (!d.is_valid_element(i)) continue;
    const auto ix = d.get_multidimensional_index(i);
    const int n = n0 + int(ix[0]), m = m0 + int(ix[1]);
    if (m >= a.M || n >= a.N) continue;
    float v = KS > 1 ? 0.f : float(d[i]);
    if (KS > 1) for (int q = 0; q < KS; q++) v += red[(q * BM + i) * 32 + lane];
    blk_store<OUT>(C, (size_t)m * a.N + n, v, a.clamp);
  }
}
#define NC_BLK_MM1(BM, KS, O, OUT) \
  template [[host_name("nc_blk_mm_" #BM O)]] kernel void nc_blk_mm<BM, KS, OUT>(device bfloat*, device bfloat*, device void*, constant NcBlk&, uint2, uint, uint);
#define NC_BLK_MM(BM, KS) NC_BLK_MM1(BM, KS, "_b", 0) NC_BLK_MM1(BM, KS, "_f", 1) NC_BLK_MM1(BM, KS, "_a", 2)
NC_BLK_MM(16, 8) NC_BLK_MM(32, 4) NC_BLK_MM(64, 1)
