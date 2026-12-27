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
// 1 if the cooperative tensors are laid out as MmaLane says, with bf16 on the right and with halves (nc_blk.metal). grid 1, 32 threads
template <typename R>
inline bool mma_same(uint lane) {
  using namespace mpp::tensor_ops;
  matmul2d<kMma, execution_simdgroup> op;
  auto ta = op.template get_left_input_cooperative_tensor<bfloat, R, float>();
  auto tb = op.template get_right_input_cooperative_tensor<bfloat, R, float>();
  auto td = op.template get_destination_cooperative_tensor<remove_addrspace_t<decltype(ta)>, remove_addrspace_t<decltype(tb)>, float>();
  const MmaLane at(lane);
  bool same = ta.get_capacity() == 8 && tb.get_capacity() == 16 && td.get_capacity() == 16;
  const auto is = [](auto ix, int x, int y) { return int(ix[0]) == x && int(ix[1]) == y; };  // x: along a row
  for (ushort i = 0; i < 8 && same; i++) same = is(ta.get_multidimensional_index(i), at.c * 4 + i % 4, at.fr + i / 4 * 8);
  for (ushort i = 0; i < 16 && same; i++) same = is(tb.get_multidimensional_index(i), at.c * 4 + i % 4, at.fr + i / 4 * 8);
  for (ushort i = 0; i < 16 && same; i++) same = is(td.get_multidimensional_index(i), at.out(i), at.row(i));
  return simd_all(same);
}
kernel void nc_moe_mma_ok(device int* ok [[buffer(0)]], uint lane [[thread_index_in_simdgroup]]) {
  const bool same = mma_same<bfloat>(lane) & mma_same<half>(lane);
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
// grp [g] = {expert, first pair, rows, 0}, args = {a.y, tiles, 1, a.z, tiles, 1}, the grids of the kernels that compute the
// two halves (a.y and a.z threadgroups a tile). a: pairs, a.y, a.z. grid 1, 512 threads
kernel void nc_moe_tiles(device const int* off [[buffer(0)]], device int4* grp [[buffer(1)]], device uint* args [[buffer(2)]],
                         constant packed_int3& a [[buffer(3)]], uint e [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                         uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup int tot[16];
  const int r0 = off[e], n = (e < 511 ? off[e + 1] : a.x) - r0, k = (n + 63) / 64;
  int g = simd_prefix_exclusive_sum(k), all = 0;
  const int sum = simd_sum(k);
  if (lane == 0) tot[sg] = sum;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint q = 0; q < 16; q++) { if (q < sg) g += tot[q]; all += tot[q]; }
  for (int q = 0; q < k; q++) grp[g + q] = int4(e, r0 + q * 64, min(64, n - q * 64), 0);
  if (e == 0) { args[0] = a.y; args[1] = all; args[2] = 1; args[3] = a.z; args[4] = all; args[5] = 1; }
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

// ---- the first matrix in blocks of 32 outputs x 64 columns, 1,024 bytes (nc_blk.metal says why). An output's 64 columns are 16
// groups of four, a ushort each; group 4 v + c is stored at 4 c + v, so that a lane which has columns 4 c .. 4 c + 3 of each
// 16 (MmaLane) reads its four groups as one uint2. The scale of (output n, k / 32) is byte (n / 32) 768 + (k / 64) 64 + (n % 8) 8
// + (k / 32) % 2 4 + (n % 32) / 8 of its expert: the eight that such a lane needs are in a row.
// grid (192 groups, 4096, E)
kernel void nc_moe_e1_pack(device const ushort* w [[buffer(0)]], device ushort* o [[buffer(1)]], uint3 id [[thread_position_in_grid]]) {
  const uint j = id.x, n = id.y;
  o[(size_t)id.z * (4096 * 192) + n / 32 * 6144 + j / 16 * 512 + n % 32 * 16 + j % 4 * 4 + j / 4 % 4] = w[((size_t)id.z * 4096 + n) * 192 + j];
}
// grid (24, 4096, E)
kernel void nc_moe_e1_pack_s(device const uchar* s [[buffer(0)]], device uchar* o [[buffer(1)]], uint3 id [[thread_position_in_grid]]) {
  const uint b = id.x, n = id.y;
  o[(size_t)id.z * (4096 * 24) + n / 32 * 768 + b / 2 * 64 + (n % 8 * 2 + b % 2) * 4 + n % 32 / 8] = s[((size_t)id.z * 4096 + n) * 24 + b];
}
struct NcMoeUp { int K; float clamp; };
// nc_relu2_r's squared ReLU of the rounded sum
inline bfloat moe_act(float h, float clamp) {
  const float v = max(float(bfloat(clamp * precise::tanh(float(bfloat(h)) / clamp))), 0.f);
  return bfloat(v * v);
}

// The pairs of a decode step (up to 4,096) by expert, in one pass: perm [i] = the pair at place i, inv its inverse. An expert
// goes by its rows in the step: up to a.few are tiles of two for the simdgroups (nc_moe_e1_rows_2), which are faster while an expert has
// one or two, more are tiles of up to 64 for the tensor units (nc_moe_e1_tile). The two add up in different orders, and which row comes
// last to an expert is chance (threads race for the places, as in moe_sort), so all rows of an expert go the same way.
// grp and args as nc_moe_tiles: the tensor units' tiles first, the simdgroups' from grp [kMoeFew] and args [3] on, wide and
// wide_few threadgroups each. moe_sort counts on one thread and takes 24 us a layer. grid 1, 512 threads
constant constexpr int kMoeFew = 1024;
struct NcMoePlan { int R, few, wide, wide_few; };
kernel void nc_moe_plan(device const int* idx [[buffer(0)]], device int* perm [[buffer(1)]], device int* inv [[buffer(2)]],
                        device int4* grp [[buffer(3)]], device uint* args [[buffer(4)]], constant NcMoePlan& a [[buffer(5)]],
                        uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                        uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup atomic_int cnt[512];
  threadgroup int start[512];
  threadgroup int3 tot[16];
  atomic_store_explicit(&cnt[tid], 0, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  int q[8];
  for (int i = 0; i < 8; i++) if ((int)tid + i * 512 < a.R) q[i] = atomic_fetch_add_explicit(&cnt[idx[tid + i * 512]], 1, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const int n = atomic_load_explicit(&cnt[tid], memory_order_relaxed), k = n > a.few ? (n + 63) / 64 : 0, f = k ? 0 : (n + 1) / 2;
  int3 at = int3(simd_prefix_exclusive_sum(n), simd_prefix_exclusive_sum(k), simd_prefix_exclusive_sum(f));
  const int3 sum = int3(simd_sum(n), simd_sum(k), simd_sum(f));
  if (lane == 0) tot[sg] = sum;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  int2 all = 0;
  for (uint i = 0; i < 16; i++) { if (i < sg) at += tot[i]; all += tot[i].yz; }
  start[tid] = at.x;
  for (int i = 0; i < k; i++) grp[at.y + i] = int4(tid, at.x + i * 64, min(64, n - i * 64), 0);
  for (int i = 0; i < f; i++) grp[kMoeFew + at.z + i] = int4(tid, at.x + i * 2, min(2, n - i * 2), 0);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (int i = 0; i < 8; i++) {
    const int p = tid + i * 512;
    if (p >= a.R) break;
    const int o = start[idx[p]] + q[i];
    perm[o] = p; inv[p] = o;
  }
  if (tid == 0) { args[0] = a.wide; args[1] = all.x; args[2] = 1; args[3] = a.wide_few; args[4] = all.y; args[5] = 1; }
}

// Decode steps: y = act(W1 x) on simdgroups. A simdgroup makes 8 outputs, a lane has a quarter of one's columns. R = 1: pair by pair in
// the router's order, grp = the picks; R = 2: two rows of one expert share the weights read, grp from nc_moe_plan. x: the
// step's rows. A row's bits do not depend on R or on the row beside it. grid (64, pairs or tiles), 256 threads
template <int R>
kernel void nc_moe_e1_rows(device const bfloat* x [[buffer(0)]], device const uint2* w [[buffer(1)]], device const uchar* s [[buffer(2)]],
                           device const int* grp [[buffer(3)]], device bfloat* y [[buffer(4)]], constant NcMoeUp& a [[buffer(5)]],
                           device const int* perm [[buffer(6)]], uint2 tg [[threadgroup_position_in_grid]],
                           uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  constexpr int Z = R == 1 ? 4 : 2;  // blocks loaded before any is used
  const int4 g = R == 1 ? int4(grp[tg.y], tg.y, 1, 0) : *(device const int4*)(grp + tg.y * 4);
  const int n8 = tg.x * 8 + sg, nb = n8 >> 2, i8 = n8 & 3, fr = lane >> 2, c = lane & 3;
  device const uint2* wr = w + (size_t)g.x * (4096 * 48) + nb * 1536 + i8 * 32 + lane;
  device const uchar* sr = s + (size_t)g.x * (4096 * 24) + nb * 768 + fr * 8 + i8;
  device const bfloat4* xr[R];
  float acc[R];
#pragma unroll
  for (int r = 0; r < R; r++) {
    const int p = g.y + min(r, g.z - 1);
    xr[r] = (device const bfloat4*)(x + (size_t)((R == 1 ? p : perm[p]) / a.K) * 768) + c;
    acc[r] = 0;
  }
  for (int k = 0; k < 12; k += Z) {
    uint2 u[Z];
    uchar2 sb[Z];
    bfloat4 xv[Z][R][4];
#pragma unroll
    for (int z = 0; z < Z; z++) {
      u[z] = wr[(k + z) * 128];
      sb[z] = uchar2(sr[(k + z) * 64], sr[(k + z) * 64 + 4]);
#pragma unroll
      for (int r = 0; r < R; r++)
        if (r < g.z)
#pragma unroll
          for (int v = 0; v < 4; v++) xv[z][r][v] = xr[r][(k + z) * 16 + v * 4];
    }
#pragma unroll
    for (int z = 0; z < Z; z++) {
      float4 d[4];
      moe_dec(u[z].x, d[0], d[1]);
      moe_dec(u[z].y, d[2], d[3]);
      const float2 sc = moe_scale(sb[z].xyxy).xy;
#pragma unroll
      for (int r = 0; r < R; r++)
        if (r < g.z) {
          acc[r] = fma(sc.x, dot(d[0], float4(xv[z][r][0])) + dot(d[1], float4(xv[z][r][1])), acc[r]);
          acc[r] = fma(sc.y, dot(d[2], float4(xv[z][r][2])) + dot(d[3], float4(xv[z][r][3])), acc[r]);
        }
    }
  }
#pragma unroll
  for (int r = 0; r < R; r++) {
    if (r >= g.z) continue;
    float v = acc[r] + quad_shuffle_xor(acc[r], 1);
    v += quad_shuffle_xor(v, 2);
    if (c == 0) y[(size_t)(g.y + r) * 4096 + n8 * 8 + fr] = moe_act(v, a.clamp);
  }
}
#define NC_MOE_E1R(R) \
  template [[host_name("nc_moe_e1_rows_" #R)]] kernel void nc_moe_e1_rows<R>(device const bfloat*, device const uint2*, device const uchar*, device const int*, device bfloat*, constant NcMoeUp&, device const int*, uint2, uint, uint);
NC_MOE_E1R(1) NC_MOE_E1R(2)

// Prompt chunks, and the experts of a decode step that have more rows: y [pair][4096] = act(W1 x) for a tile, as nc_moe_e2_tile. A lane decodes the 64
// columns of output n of block nb
template <int BM>
inline void moe_e1_tile(device bfloat* x, device const uint4* w, device const uchar* s, int4 g, device bfloat* y,
                        threadgroup bfloat* W, int nb, uint n, float clamp) {
  using namespace mpp::tensor_ops;
  using T2 = dextents<int32_t, 2>;
  device const uint4* we = w + (size_t)g.x * (4096 * 24) + nb * 768 + n * 2;
  device const uchar* se = s + (size_t)g.x * (4096 * 24) + nb * 768 + n % 8 * 8 + n / 8;
  tensor<device bfloat, T2, tensor_inline> tx(x + (size_t)g.y * 768, T2(768, g.z));
  tensor<threadgroup bfloat, T2, tensor_inline> tw(W, T2(64, 32));
  constexpr auto desc = matmul2d_descriptor(BM, 32, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroup> op;
  auto x0 = tx.slice(0, 0);
  auto d = op.template get_destination_cooperative_tensor<decltype(x0), decltype(tw), float>();
#pragma unroll
  for (ushort i = 0; i < BM; i++) d[i] = 0;
  for (int k = 0; k < 12; k++) {
    const uint4 u[2] = {we[k * 64], we[k * 64 + 1]};
    const float sc[2] = {moe_scale(uchar4(se[k * 64])).x, moe_scale(uchar4(se[k * 64 + 4])).x};
    threadgroup bfloat4* o = (threadgroup bfloat4*)(W + n * 64);
#pragma unroll
    for (int j = 0; j < 8; j++) {  // groups 2 j and 2 j + 1 as stored: c = j / 2, v = j % 2 * 2 and the next
      const int c = j / 2, b = j % 2;
      float4 lo, hi;
      moe_dec(u[j / 4][j % 4], lo, hi);
      o[b * 8 + c] = bfloat4(lo * sc[b]);
      o[b * 8 + 4 + c] = bfloat4(hi * sc[b]);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    auto xk = tx.slice(k * 64, 0);
    op.run(xk, tw, d);
    simdgroup_barrier(mem_flags::mem_threadgroup);
  }
#pragma unroll
  for (ushort i = 0; i < BM; i++) {
    if (!d.is_valid_element(i)) continue;
    const auto ix = d.get_multidimensional_index(i);
    if (int(ix[1]) < g.z) y[(size_t)(g.y + int(ix[1])) * 4096 + nb * 32 + int(ix[0])] = moe_act(d[i], clamp);
  }
}
// up to 16 rows, as moe_e2_regs
inline void moe_e1_regs(device const bfloat* x, device const uint2* w, device const uchar4* s, int4 g, device bfloat* y, int nb, uint lane, float clamp) {
  const MmaLane at(lane);
  device const uint2* wr = w + (size_t)g.x * (4096 * 48) + nb * 1536 + at.fr * 4 + at.c;
  device const uchar4* sr = s + (size_t)g.x * (4096 * 6) + nb * 192 + at.fr * 2;
  device const bfloat4* xr = (device const bfloat4*)(x + (size_t)g.y * 768) + at.c;
  float d[16];
#pragma unroll
  for (int i = 0; i < 16; i++) d[i] = 0;
  for (int k = 0; k < 12; k += 2) {  // two blocks loaded before either is used
    uint2 u[2][4];
    uchar4 sb[2][2];
    bfloat4 xv[2][2][4];
#pragma unroll
    for (int z = 0; z < 2; z++) {
#pragma unroll
      for (int i = 0; i < 4; i++) u[z][i] = wr[(k + z) * 128 + i * 32];
#pragma unroll
      for (int j = 0; j < 2; j++) {
        sb[z][j] = sr[(k + z) * 16 + j];
#pragma unroll
        for (int v = 0; v < 4; v++) xv[z][j][v] = xr[(size_t)min(at.fr + 8 * j, g.z - 1) * 192 + (k + z) * 16 + v * 4];
      }
    }
#pragma unroll
    for (int z = 0; z < 2; z++) {
      const float4 sc[2] = {moe_scale(sb[z][0]), moe_scale(sb[z][1])};
#pragma unroll
      for (int v = 0; v < 4; v++) {
        bfloat4 b[4];
#pragma unroll
        for (int i = 0; i < 4; i++) {
          const ushort q = as_type<ushort2>(u[z][i][v >> 1])[v & 1];
          const ushort4 t = ushort4(q, q >> 4, q >> 8, q >> 12);
          b[i] = bfloat4(float4(as_type<half4>(((t & ushort4(7)) << 9) | ((t & ushort4(8)) << 12))) * sc[v / 2][i]);
        }
        const bfloat4 a[2] = {xv[z][0][v], xv[z][1][v]};
        mma(a, b, d);
      }
    }
  }
#pragma unroll
  for (int i = 0; i < 16; i++) {
    const int r = at.row(i);
    if (r < g.z) y[(size_t)(g.y + r) * 4096 + nb * 32 + at.out(i)] = moe_act(d[i], clamp);
  }
}
// grid (4096 / 128, tiles), 128 threads
kernel void nc_moe_e1_tile(device bfloat* x [[buffer(0)]], device const uint4* w [[buffer(1)]], device const uchar* s [[buffer(2)]],
                           device const int4* grp [[buffer(3)]], device bfloat* y [[buffer(4)]], constant NcMoeUp& a [[buffer(5)]],
                           uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                           uint n [[thread_index_in_simdgroup]]) {
  threadgroup bfloat W[4][32 * 64];
  const int4 g = grp[tg.y];
  const int nb = tg.x * 4 + sg;
  if (g.z <= 16) moe_e1_regs(x, (device const uint2*)w, (device const uchar4*)s, g, y, nb, n, a.clamp);
  else if (g.z <= 32) moe_e1_tile<32>(x, w, s, g, y, W[sg], nb, n, a.clamp);
  else moe_e1_tile<64>(x, w, s, g, y, W[sg], nb, n, a.clamp);
}
