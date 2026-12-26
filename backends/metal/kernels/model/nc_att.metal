// NemoChonk-Nano's attention with a row's keys side by side (NC_ATT_CHUNK). nc_attn_sel_hg4 takes a row's 2,048 selected
// keys one after the other on the simdgroups of its four head groups, so that a one-row step has work for 4 of 64 cores:
// 0.29 ms a layer (Mac Studio M5 Ultra). Here a threadgroup takes 128 keys for all 16 heads, from one read of their K and
// V rows, on the tensor units: 0.03 ms a layer at one row. nc_att_join adds a row's chunks up.
// fp32 sums in another order. Softmax weights are taken relative to their chunk's largest score and enter the sum as
// halves; nc_att_join weighs the chunks against the row's largest score.
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
#include "models/nemochonk/args.h"

constant constexpr int kAttKeys = 128, kAttPart = 16 * 256 + 32;  // a chunk leaves sums [16][256], largest scores [16], masses [16]

// SEL: the keys are the indexer's picks (idx, cnt), else every key up to the row's position. KT: bf16 K and V, or int8 with a
// scale a position (NC_KV8). A simdgroup copies the K rows of 32 keys (then 32 dimensions of the V rows of 64 keys) into its
// own threadgroup memory, 64 dimensions at a time, and matmul2d multiplies them for all heads. grid (chunks, T), 128 threads
template <int SEL, typename KT>
kernel void nc_att_chunk(device bfloat* Xq [[buffer(0)]], device const vec<KT, 4>* kc [[buffer(1)]], device const vec<KT, 4>* vc [[buffer(2)]],
                         device float* part [[buffer(3)]], constant NcAtt& a [[buffer(4)]], device const int* idx [[buffer(5)]],
                         device const int* cnt [[buffer(6)]], device const int4* rt [[buffer(7)]], device const float* ks [[buffer(8)]],
                         device const float* vs [[buffer(9)]], device const int* blk [[buffer(12)]], uint2 tg [[threadgroup_position_in_grid]],
                         uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                         uint sg [[simdgroup_index_in_threadgroup]]) {
  using namespace mpp::tensor_ops;
  using T2 = dextents<int32_t, 2>;
  using KT4 = vec<KT, 4>;
  using Add = matmul2d_descriptor;
  constexpr bool Q8 = is_same_v<KT, int8_t>;
  threadgroup float ts[16][kAttKeys], top[4][16], mass[4][16];
  threadgroup half tp[16 * kAttKeys];
  threadgroup KT Ws[4][32 * 64];
  threadgroup KT4* W = (threadgroup KT4*)Ws[sg];
  threadgroup int row[kAttKeys];  // the chunk's keys as cache rows
  const int t = tg.y, k0 = tg.x * kAttKeys, n = min(kAttKeys, (SEL ? cnt[t] : rt[t].y + 1) - k0);
  device float* out = part + ((size_t)t * a.chunks + tg.x) * kAttPart;
  if (n <= 0) {
    if (tid < 16) { out[4096 + tid] = -INFINITY; out[4112 + tid] = 0; }
    return;
  }
  const int i0 = k0 + min((int)tid, n - 1), kr = SEL ? idx[(size_t)t * a.topk + i0] : (int)nc_row(blk, a.ctx, rt[t].x, i0);
  row[tid] = kr;
  // scores: heads x keys, a lane copies its key
  {
    constexpr auto desc = matmul2d_descriptor(16, 32, 64, false, true, false, Add::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    tensor<device bfloat, T2, tensor_inline> q(Xq + (size_t)t * a.ldq, T2(256, 16));
    tensor<threadgroup KT, T2, tensor_inline> k(Ws[sg], T2(64, 32));
    auto q0 = q.slice(0, 0);
    auto d = op.template get_destination_cooperative_tensor<decltype(q0), decltype(k), float>();
#pragma unroll
    for (ushort i = 0; i < 16; i++) d[i] = 0;
    for (int g = 0; g < 4; g++) {
      KT4 u[16];
#pragma unroll
      for (int v = 0; v < 16; v++) u[v] = kc[(size_t)kr * 64 + g * 16 + v];
#pragma unroll
      for (int v = 0; v < 16; v++) W[lane * 16 + v] = u[v];
      simdgroup_barrier(mem_flags::mem_threadgroup);
      auto qg = q.slice(g * 64, 0);
      op.run(qg, k, d);
      simdgroup_barrier(mem_flags::mem_threadgroup);
    }
#pragma unroll
    for (ushort i = 0; i < 16; i++) { const auto ix = d.get_multidimensional_index(i); ts[int(ix[1])][sg * 32 + int(ix[0])] = d[i] * a.scale; }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  // softmax over the chunk: a thread is a key
  const float ksc = Q8 ? ks[kr] : 1.f, vsc = Q8 ? vs[kr] : 1.f;
  float s[16];
#pragma unroll
  for (int h = 0; h < 16; h++) {
    s[h] = (int)tid < n ? ts[h][tid] * ksc : -INFINITY;
    const float m = simd_max(s[h]);
    if (lane == 0) top[sg][h] = m;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma unroll
  for (int h = 0; h < 16; h++) {
    const float m = max(max(top[0][h], top[1][h]), max(top[2][h], top[3][h])), p = (int)tid < n ? precise::exp(s[h] - m) : 0.f;
    tp[h * kAttKeys + tid] = half(p * vsc);
    const float l = simd_sum(p);
    if (lane == 0) mass[sg][h] = l;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid < 16) {
    out[4096 + tid] = max(max(top[0][tid], top[1][tid]), max(top[2][tid], top[3][tid]));
    out[4112 + tid] = mass[0][tid] + mass[1][tid] + mass[2][tid] + mass[3][tid];
  }
  // sums: heads x dimensions, 32 dimensions a simdgroup and turn; a lane copies two keys' values
  constexpr auto desc = matmul2d_descriptor(16, 32, 64, false, false, false, Add::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroup> op;
  tensor<threadgroup half, T2, tensor_inline> p(tp, T2(kAttKeys, 16));
  tensor<threadgroup KT, T2, tensor_inline> v(Ws[sg], T2(32, 64));
  auto p0 = p.slice(0, 0);
  for (int b = sg; b < 8; b += 4) {
    auto d = op.template get_destination_cooperative_tensor<decltype(p0), decltype(v), float>();
#pragma unroll
    for (ushort i = 0; i < 16; i++) d[i] = 0;
    for (int g = 0; g * 64 < n; g++) {
      KT4 u[2][8];
#pragma unroll
      for (int e = 0; e < 2; e++)
#pragma unroll
        for (int i = 0; i < 8; i++) u[e][i] = vc[(size_t)row[g * 64 + lane * 2 + e] * 64 + b * 8 + i];
#pragma unroll
      for (int e = 0; e < 2; e++)
#pragma unroll
        for (int i = 0; i < 8; i++) W[(lane * 2 + e) * 8 + i] = u[e][i];
      simdgroup_barrier(mem_flags::mem_threadgroup);
      auto pg = p.slice(g * 64, 0);
      op.run(pg, v, d);
      simdgroup_barrier(mem_flags::mem_threadgroup);
    }
#pragma unroll
    for (ushort i = 0; i < 16; i++) { const auto ix = d.get_multidimensional_index(i); out[int(ix[1]) * 256 + b * 32 + int(ix[0])] = d[i]; }
  }
}
#define NC_ATTC(N, S, KT) \
  template [[host_name(N)]] kernel void nc_att_chunk<S, KT>(device bfloat*, device const vec<KT, 4>*, device const vec<KT, 4>*, device float*, constant NcAtt&, device const int*, device const int*, device const int4*, device const float*, device const float*, device const int*, uint2, uint, uint, uint);
NC_ATTC("nc_att_chunk", 0, bfloat) NC_ATTC("nc_att_chunk_q8", 0, int8_t) NC_ATTC("nc_att_chunk_sel", 1, bfloat) NC_ATTC("nc_att_chunk_sel_q8", 1, int8_t)

// a row's chunks joined: Y [T][16][256] bf16. grid (4, T), 256 threads: a thread is a head and four dimensions
kernel void nc_att_join(device const float* part [[buffer(0)]], device bfloat* Y [[buffer(1)]], constant NcAtt& a [[buffer(2)]],
                        uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
  const int t = tg.y, h = tg.x * 4 + tid / 64, d = tid % 64 * 4;
  device const float* p = part + (size_t)t * a.chunks * kAttPart;
  float m[16], M = -INFINITY, L = 0;  // up to 16 chunks a row
#pragma unroll
  for (int c = 0; c < 16; c++) { m[c] = c < a.chunks ? p[(size_t)c * kAttPart + 4096 + h] : -INFINITY; M = max(M, m[c]); }
  float4 o = 0;
  for (int c0 = 0; c0 < a.chunks; c0 += 8) {
    float4 x[8];
    float l[8];
#pragma unroll
    for (int i = 0; i < 8; i++) {  // eight chunks' loads on their way at once
      device const float* q = p + (size_t)min(c0 + i, a.chunks - 1) * kAttPart;
      l[i] = q[4112 + h];
      x[i] = *(device const float4*)(q + h * 256 + d);
    }
#pragma unroll
    for (int i = 0; i < 8; i++) {
      if (m[c0 + i] == -INFINITY) continue;  // an empty chunk's sums were not written
      const float e = precise::exp(m[c0 + i] - M);
      L += e * l[i];
      o = fma(e, x[i], o);
    }
  }
  *(device bfloat4*)(Y + ((size_t)t * 16 + h) * 256 + d) = bfloat4(o / L);
}

// ---- the indexer's scores for the rows of a prompt chunk (NC_IX_MMA): score = sum_h w_h relu(q_h . k) as nc_ix_score, 16 rows
// against 32 keys a simdgroup, a head a matmul2d that reads both straight from memory. All rows are one sequence's: its keys
// are read once for 16 of them. fp32 sums in another order. grid (ceil(keys / 128), ceil(rows / 16)), 128 threads
template <typename KT>
kernel void nc_ix_score_mma(device bfloat* Q [[buffer(0)]], device const bfloat* KW [[buffer(1)]], device KT* K [[buffer(2)]],
                            device float* Sc [[buffer(3)]], constant NcIx& a [[buffer(4)]], device const int4* rt [[buffer(5)]],
                            device const float* KS [[buffer(6)]], constant int& keys [[buffer(7)]], device const int* blk [[buffer(12)]],
                            uint2 tg [[threadgroup_position_in_grid]],
                            uint sg [[simdgroup_index_in_threadgroup]]) {
  using namespace mpp::tensor_ops;
  using T2 = dextents<int32_t, 2>;
  using Rows = tensor<device bfloat, T2, tensor_inline>;
  constexpr auto desc = matmul2d_descriptor(16, 32, 128, false, true, false);
  matmul2d<desc, execution_simdgroup> op;
  const int t0 = tg.y * 16, s0 = (tg.x * 4 + sg) * 32;
  if (s0 >= keys) return;
  const size_t base = nc_row(blk, a.ctx, rt[0].x, s0);
  const array<int32_t, 2> stride = {1, a.ldq};
  tensor<device KT, T2, tensor_inline> k(K + base * 128, T2(128, min(32, keys - s0)));  // matmul2d keeps to the keys there are
  Rows q0(Q, T2(128, 16), stride);
  auto d = op.template get_destination_cooperative_tensor<decltype(q0), decltype(k), float>();
  float v[16];
#pragma unroll
  for (ushort i = 0; i < 16; i++) v[i] = 0;
  for (int h = 0; h < a.nh; h++) {
    Rows q(Q + (size_t)t0 * a.ldq + h * 128, T2(128, min(16, a.T - t0)), stride);
    op.run(q, k, d);
#pragma unroll
    for (ushort i = 0; i < 16; i++) {
      const int t = min(t0 + int(d.get_multidimensional_index(i)[1]), a.T - 1);
      v[i] = fma(float(KW[(size_t)t * a.ldk + 128 + h]) * a.wscale, max(d[i], 0.f), v[i]);
    }
  }
#pragma unroll
  for (ushort i = 0; i < 16; i++) {
    const auto ix = d.get_multidimensional_index(i);
    const int t = t0 + int(ix[1]), s = s0 + int(ix[0]);
    if (t >= a.T || s > rt[t].y) continue;
    Sc[(size_t)t * a.ctx + s] = is_same_v<KT, int8_t> ? v[i] * KS[base + int(ix[0])] : v[i];
  }
}
#define NC_IXM(N, KT) \
  template [[host_name(N)]] kernel void nc_ix_score_mma<KT>(device bfloat*, device const bfloat*, device KT*, device float*, constant NcIx&, device const int4*, device const float*, constant int&, device const int*, uint2, uint);
NC_IXM("nc_ix_score_mma", float) NC_IXM("nc_ix_score_mma_b16", bfloat) NC_IXM("nc_ix_score_mma_q8", int8_t)
