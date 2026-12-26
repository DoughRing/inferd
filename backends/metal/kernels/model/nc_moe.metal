// NemoChonk-Nano's routed experts (512 a layer: 768 -> 4096, squared ReLU, -> 768; MXFP4: e2m1 values and an e8m0 scale per
// 32 columns) with their matrices in the order a step reads them (NC_MOE_LAYOUT; Model::moe_init converts them at start in
// place of the checkpoint's rows: the same values and the same size).
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
#include "models/nemochonk/args.h"

// The 8 values of a word in order, x 2^-14: their bits go into the exponent and mantissa of halves, two values an operation
// (MLX's decoder takes a branch and a multiplication a value). moe_scale: 2^(s - 127) x 2^14
inline void moe_dec(uint w, thread float4& lo, thread float4& hi) {
  const uint4 t = uint4(w, w >> 4, w >> 8, w >> 12), v = ((t & 0x00070007u) << 9) | ((t & 0x00080008u) << 12);
  const half4 a = as_type<half4>(v.xy), b = as_type<half4>(v.zw);
  lo = float4(a.x, a.z, b.x, b.z);
  hi = float4(a.y, a.w, b.y, b.w);
}
template <typename U4> inline float4 moe_scale(U4 s) { return as_type<float4>((uint4(s) + 14u) << 23); }

// matmul2d fed from registers: d [16 rows][32 outputs] += a [16][16] b [32][16]^T, fp32 sums. For tiles of up to 16 rows, where
// the threadgroup memory that weights pass through on their way to matmul2d is what takes the time.
// Apple leaves open which lane holds what of a cooperative tensor. This is the layout that MLX's NAX kernels are written for
// (BaseNAXFrag::get_coord and mma in third_party/mlx steel/gemm/nax.h), so every bf16 GEMM of this engine counts on it too;
// nc_moe_mma_ok asks the tensors for it at start. A lane has rows (or outputs) fr + 8 i and columns 4 c .. 4 c + 3
struct MmaLane {
  int fr, c;
  MmaLane(uint lane) thread : fr(((lane >> 2) & 4) | ((lane >> 1) & 3)), c(((lane >> 2) & 2) | (lane & 1)) {}
  int row(int i) thread const { return fr + ((i >> 2) & 1) * 8; }          // of result i < 16
  int out(int i) thread const { return (i >> 3) * 16 + c * 4 + (i & 3); }  // of result i
};
using MmaDesc = mpp::tensor_ops::matmul2d_descriptor;
constant constexpr auto kMma = MmaDesc(16, 32, 16, false, true, false, MmaDesc::mode::multiply_accumulate);
// a: this lane's four columns of rows fr + 8 i, i < 2; b: of outputs fr + 8 i, i < 4; d: results MmaLane::row, out
inline void mma(const thread bfloat4* a, const thread bfloat4* b, thread float* d) {
  using namespace mpp::tensor_ops;
  matmul2d<kMma, execution_simdgroup> op;
  auto ta = op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
  auto tb = op.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
  auto td = op.template get_destination_cooperative_tensor<remove_addrspace_t<decltype(ta)>, remove_addrspace_t<decltype(tb)>, float>();
#pragma unroll
  for (ushort i = 0; i < 8; i++) ta[i] = a[i / 4][i % 4];
#pragma unroll
  for (ushort i = 0; i < 16; i++) { tb[i] = b[i / 4][i % 4]; td[i] = d[i]; }
  op.run(ta, tb, td);
#pragma unroll
  for (ushort i = 0; i < 16; i++) d[i] = td[i];
}
// 1 if the cooperative tensors are laid out as MmaLane says. grid 1, 32 threads
kernel void nc_moe_mma_ok(device int* ok [[buffer(0)]], uint lane [[thread_index_in_simdgroup]]) {
  using namespace mpp::tensor_ops;
  matmul2d<kMma, execution_simdgroup> op;
  auto ta = op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
  auto tb = op.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
  auto td = op.template get_destination_cooperative_tensor<remove_addrspace_t<decltype(ta)>, remove_addrspace_t<decltype(tb)>, float>();
  const MmaLane at(lane);
  bool same = ta.get_capacity() == 8 && tb.get_capacity() == 16 && td.get_capacity() == 16;
  const auto is = [](auto ix, int x, int y) { return int(ix[0]) == x && int(ix[1]) == y; };  // x: along a row
  for (ushort i = 0; i < 8 && same; i++) same = is(ta.get_multidimensional_index(i), at.c * 4 + i % 4, at.fr + i / 4 * 8);
  for (ushort i = 0; i < 16 && same; i++) same = is(tb.get_multidimensional_index(i), at.c * 4 + i % 4, at.fr + i / 4 * 8);
  for (ushort i = 0; i < 16 && same; i++) same = is(td.get_multidimensional_index(i), at.out(i), at.row(i));
  same = simd_all(same);
  if (lane == 0) *ok = same;
}

// ---- the second matrix by column: values [E][4096 columns][768 outputs], scales [E][128 runs of 32 columns][768]
// grid (96 words of 8 outputs, 4096, E)
kernel void nc_moe_e2_pack(device const uchar* w [[buffer(0)]], device uint* o [[buffer(1)]], uint3 id [[thread_position_in_grid]]) {
  device const uchar* r = w + ((size_t)id.z * 768 + id.x * 8) * 2048 + id.y / 2;
  uint v = 0;
  for (uint i = 0; i < 8; i++) v |= uint((r[i * 2048] >> (id.y % 2 * 4)) & 15) << (4 * i);
  o[((size_t)id.z * 4096 + id.y) * 96 + id.x] = v;
}
// grid (768, 128, E)
kernel void nc_moe_e2_pack_s(device const uchar* s [[buffer(0)]], device uchar* o [[buffer(1)]], uint3 id [[thread_position_in_grid]]) {
  o[((size_t)id.z * 128 + id.y) * 768 + id.x] = s[((size_t)id.z * 768 + id.x) * 128 + id.y];
}

// Decode steps: part [t][S][768] adds up to sum_j wt[j] W2_j h_j over row t's K experts. The squared ReLU leaves about 90% of
// h zero, and only the other columns are read. A row's K x 128 runs of 32 columns are dealt out to S threadgroups of 8
// simdgroups, so that a one-row step keeps every core busy. fp32 all the way (by rows, each expert's output is rounded to
// bf16 before the sum). h: pairs in the router's order, or by expert (a.sorted), at inv [pair]. grid (S, T), 256 threads
kernel void nc_moe_e2_rows(device const uint* w [[buffer(0)]], device const uchar* s [[buffer(1)]], device const bfloat* h [[buffer(2)]],
                           device const int* idx [[buffer(3)]], device const float* wt [[buffer(4)]], device const int* inv [[buffer(5)]],
                           device float* part [[buffer(6)]], constant NcMoe& a [[buffer(7)]], uint2 tg [[threadgroup_position_in_grid]],
                           uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                           uint tid [[thread_index_in_threadgroup]]) {
  threadgroup float4 red[8][192];
  float4 acc[6];  // a lane has outputs 256 i + 8 lane .. + 7, i < 3
  for (int i = 0; i < 6; i++) acc[i] = 0;
  for (int q = tg.x * 8 + sg; q < a.K * 128; q += a.S * 8) {
    const int b = q / a.K, r = tg.y * a.K + q % a.K;
    const float hv = float(h[(size_t)(a.sorted ? inv[r] : r) * 4096 + b * 32 + lane]);
    uint m = uint(ulong(simd_vote::vote_t(simd_ballot(hv != 0.f))));
    if (!m) continue;
    device const uint* wb = w + ((size_t)idx[r] * 4096 + b * 32) * 96 + lane;
    device const packed_uchar4* sb = (device const packed_uchar4*)(s + ((size_t)idx[r] * 128 + b) * 768 + lane * 8);
    uchar4 sc[6];
#pragma unroll
    for (int i = 0; i < 3; i++) { sc[2 * i] = sb[i * 64]; sc[2 * i + 1] = sb[i * 64 + 1]; }
    float4 sum[6];
    for (int i = 0; i < 6; i++) sum[i] = 0;
    while (m) {  // four columns' loads on their way before any is used
      uint c[4][3];
      float v[4];
#pragma unroll
      for (int u = 0; u < 4; u++) {
        const bool any = m != 0;
        const uint k = any ? ctz(m) : 0;
        m &= m - 1;  // 0 stays 0
        v[u] = any ? simd_shuffle(hv, ushort(k)) : 0.f;
#pragma unroll
        for (int i = 0; i < 3; i++) c[u][i] = any ? wb[k * 96 + i * 32] : 0u;
      }
#pragma unroll
      for (int u = 0; u < 4; u++)
#pragma unroll
        for (int i = 0; i < 3; i++) {
          float4 lo, hi;
          moe_dec(c[u][i], lo, hi);
          sum[2 * i] = fma(float4(v[u]), lo, sum[2 * i]);
          sum[2 * i + 1] = fma(float4(v[u]), hi, sum[2 * i + 1]);
        }
    }
#pragma unroll
    for (int i = 0; i < 6; i++) acc[i] = fma(sum[i] * wt[r], moe_scale(sc[i]), acc[i]);
  }
#pragma unroll
  for (int i = 0; i < 6; i++) red[sg][i / 2 * 64 + lane * 2 + i % 2] = acc[i];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid >= 192) return;
  float4 v = 0;
  for (int q = 0; q < 8; q++) v += red[q][tid];
  ((device float4*)(part + ((size_t)tg.y * a.S + tg.x) * 768))[tid] = v;
}
// lat2 [t] = w x rmsnorm(r), r = bf16(the sum of the row's S parts), as nc_moe_comb ends. grid T, 768 threads
kernel void nc_moe_e2_norm(device const float* part [[buffer(0)]], device const bfloat* w [[buffer(1)]], device bfloat* Y [[buffer(2)]],
                           constant NcMoe& a [[buffer(3)]], uint t [[threadgroup_position_in_grid]], uint d [[thread_index_in_threadgroup]],
                           uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float red[24];
  device const float* p = part + (size_t)t * a.S * 768 + d;
  float v = 0;
  for (int i = 0; i < a.S; i += 8) {  // S is a multiple of 8: eight loads on their way at once
    float x[8];
#pragma unroll
    for (int j = 0; j < 8; j++) x[j] = p[(i + j) * 768];
#pragma unroll
    for (int j = 0; j < 8; j++) v += x[j];
  }
  v = float(bfloat(v));
  const float q = simd_sum(v * v);
  if (lane == 0) red[sg] = q;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float ss = 0;
  for (int i = 0; i < 24; i++) ss += red[i];
  Y[(size_t)t * 768 + d] = bfloat(float(w[d]) * (v * precise::rsqrt(ss / 768 + a.eps)));
}

// ---- prompt chunks: the pairs are in expert order (moe_sort). Each expert's rows are cut into tiles of 64 and a rest:
// grp [g] = {expert, first pair, rows, 0}, args = {a.y, tiles, 1}, the grid of the kernel that computes them
// (a.y threadgroups a tile). a: pairs, threadgroups a tile. grid 1, 512 threads
kernel void nc_moe_tiles(device const int* off [[buffer(0)]], device int4* grp [[buffer(1)]], device uint* args [[buffer(2)]],
                         constant int2& a [[buffer(3)]], uint e [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                         uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup int tot[16];
  const int r0 = off[e], n = (e < 511 ? off[e + 1] : a.x) - r0, k = (n + 63) / 64;
  int g = simd_prefix_exclusive_sum(k), all = 0;
  const int sum = simd_sum(k);
  if (lane == 0) tot[sg] = sum;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint q = 0; q < 16; q++) { if (q < sg) g += tot[q]; all += tot[q]; }
  for (int q = 0; q < k; q++) grp[g + q] = int4(e, r0 + q * 64, min(64, n - q * 64), 0);
  if (e == 0) { args[0] = a.y; args[1] = all; args[2] = 1; }
}

// y [pair][768] = W2 h for a tile, on the tensor units, 32 outputs a simdgroup (block nb). An expert's weights are read once for
// up to 64 rows; how depends on the rows. More than 16: 64 columns at a time are decoded into the simdgroup's threadgroup
// memory W, scale included (exact in bf16), and matmul2d multiplies them for 32 or 64 rows (BM), whichever holds the tile
template <int BM>
inline void moe_e2_tile(device bfloat* h, device const uint* w, device const uchar* s, int4 g, device bfloat* y,
                        threadgroup bfloat* W, int nb, uint lane) {
  using namespace mpp::tensor_ops;
  using T2 = dextents<int32_t, 2>;
  const int j = lane % 4, c = lane / 4;  // a lane decodes outputs 8 j .. 8 j + 7 of columns c + 8 i
  device const uint* we = w + (size_t)g.x * (4096 * 96) + nb * 4 + j;
  device const packed_uchar4* se = (device const packed_uchar4*)(s + (size_t)g.x * (128 * 768) + nb * 32 + j * 8);
  tensor<device bfloat, T2, tensor_inline> th(h + (size_t)g.y * 4096, T2(4096, g.z));  // matmul2d keeps to the rows there are
  tensor<threadgroup bfloat, T2, tensor_inline> tw(W, T2(32, 64));
  constexpr auto desc = matmul2d_descriptor(BM, 32, 64, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroup> op;
  auto h0 = th.slice(0, 0);
  auto d = op.template get_destination_cooperative_tensor<decltype(h0), decltype(tw), float>();
#pragma unroll
  for (ushort i = 0; i < BM; i++) d[i] = 0;
  for (int k = 0; k < 64; k++) {
    float4 sc[2][2];
    uint u[8];
#pragma unroll
    for (int b = 0; b < 2; b++) { device const packed_uchar4* sb = se + (size_t)(k * 2 + b) * 192; sc[b][0] = moe_scale(uchar4(sb[0])); sc[b][1] = moe_scale(uchar4(sb[1])); }
#pragma unroll
    for (int i = 0; i < 8; i++) u[i] = we[(size_t)(k * 64 + c + 8 * i) * 96];
#pragma unroll
    for (int i = 0; i < 8; i++) {
      float4 lo, hi;
      moe_dec(u[i], lo, hi);
      threadgroup bfloat4* o = (threadgroup bfloat4*)(W + (c + 8 * i) * 32 + j * 8);
      o[0] = bfloat4(lo * sc[i / 4][0]);
      o[1] = bfloat4(hi * sc[i / 4][1]);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    auto hk = th.slice(k * 64, 0);
    op.run(hk, tw, d);
    simdgroup_barrier(mem_flags::mem_threadgroup);
  }
#pragma unroll
  for (ushort i = 0; i < BM; i++) {
    if (!d.is_valid_element(i)) continue;
    const auto ix = d.get_multidimensional_index(i);
    if (int(ix[1]) < g.z) y[(size_t)(g.y + int(ix[1])) * 768 + nb * 32 + int(ix[0])] = bfloat(d[i]);
  }
}
// Up to 16 rows: matmul2d is fed from registers, 16 columns at a time, a lane decodes the weights that it holds. The larger
// tiles come to the same bits (matmul2d takes 64 columns as four times 16): moe_sort leaves the order of an expert's rows to
// chance, so a row must not depend on the tile it is in
inline void moe_e2_regs(device const bfloat* h, device const uint* w, device const uchar* s, int4 g, device bfloat* y, int nb, uint lane) {
  const MmaLane at(lane);
  device const uint* we = w + (size_t)g.x * (4096 * 96) + nb * 4;
  device const uchar* se = s + (size_t)g.x * (128 * 768) + nb * 32;
  device const bfloat4* xb = (device const bfloat4*)(h + (size_t)g.y * 4096) + at.c;
  float d[16];
#pragma unroll
  for (int i = 0; i < 16; i++) d[i] = 0;
  for (int k = 0; k < 64; k++) {
    uint u[4][4];
    uchar4 sb[2];
    bfloat4 xv[2][4];
    // output fr + 8 i of the tile is output 4 fr + i of the block, so that a lane's four outputs are four values in a row
#pragma unroll
    for (int v = 0; v < 4; v++)
#pragma unroll
      for (int e = 0; e < 4; e++) u[v][e] = ((device const ushort*)(we + (size_t)(k * 64 + v * 16 + at.c * 4 + e) * 96))[at.fr];
#pragma unroll
    for (int b = 0; b < 2; b++) sb[b] = *(device const packed_uchar4*)(se + (size_t)(k * 2 + b) * 768 + at.fr * 4);
#pragma unroll
    for (int j = 0; j < 2; j++)
#pragma unroll
      for (int v = 0; v < 4; v++) xv[j][v] = xb[(size_t)min(at.fr + 8 * j, g.z - 1) * 1024 + k * 16 + v * 4];
    const float4 sc[2] = {moe_scale(sb[0]), moe_scale(sb[1])};
#pragma unroll
    for (int v = 0; v < 4; v++) {
      bfloat4 b[4];
#pragma unroll
      for (int e = 0; e < 4; e++) {
        const ushort q = u[v][e];
        const ushort4 t = ushort4(q, q >> 4, q >> 8, q >> 12);
        const bfloat4 z = bfloat4(float4(as_type<half4>(((t & ushort4(7)) << 9) | ((t & ushort4(8)) << 12))) * sc[v / 2]);
        b[0][e] = z.x; b[1][e] = z.y; b[2][e] = z.z; b[3][e] = z.w;
      }
      const bfloat4 a[2] = {xv[0][v], xv[1][v]};
      mma(a, b, d);
    }
  }
#pragma unroll
  for (int i = 0; i < 16; i++) {
    const int r = at.row(i), o = at.out(i);
    if (r < g.z) y[(size_t)(g.y + r) * 768 + nb * 32 + o % 8 * 4 + o / 8] = bfloat(d[i]);
  }
}
// grid (768 / 128, tiles), 128 threads
kernel void nc_moe_e2_tile(device bfloat* h [[buffer(0)]], device const uint* w [[buffer(1)]], device const uchar* s [[buffer(2)]],
                           device const int4* grp [[buffer(3)]], device bfloat* y [[buffer(4)]], uint2 tg [[threadgroup_position_in_grid]],
                           uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup bfloat W[4][64 * 32];
  const int4 g = grp[tg.y];
  const int nb = tg.x * 4 + sg;
  if (g.z <= 16) moe_e2_regs(h, w, s, g, y, nb, lane);
  else if (g.z <= 32) moe_e2_tile<32>(h, w, s, g, y, W[sg], nb, lane);
  else moe_e2_tile<64>(h, w, s, g, y, W[sg], nb, lane);
}
