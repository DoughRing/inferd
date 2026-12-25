// Attention of decode and verify steps over up to 2,048 keys a row (NemoChonk on the Mac; measured on a Mac Studio M5 Ultra, 64 GPU cores, 256 GB, 24 Dec 2026).
// nc_attn_sel walks a row's keys one after the other on four simdgroups a head group, so one row took 0.4 ms a layer with
// 60 of 64 cores idle. Here the keys are split into chunks of 128, each its own threadgroup that makes all 16 heads'
// scores and partial sums (one read of K and V for all heads); a second kernel joins the chunks. fp32 throughout, softmax
// relative to the chunk's largest score, then to the row's: another order of the same sums.
struct NxAtt { int T, ctx, ldq, chunks, topk; float scale; };
constant constexpr int kAtK = 128, kAtP = 16 * 256 + 32;  // keys a chunk; floats a chunk leaves: sums [16][256], max [16], mass [16]

template <int Q8> struct NxRaw { typedef bfloat4 t4; typedef bfloat2 t2; };
template <> struct NxRaw<1> { typedef char4 t4; typedef char2 t2; };
template <int Q8> using nx_raw4 = typename NxRaw<Q8>::t4;
template <int Q8> using nx_raw2 = typename NxRaw<Q8>::t2;
template <int Q8> inline nx_raw4<Q8> nx_rd4(device const void* b, size_t at) { return *((device const nx_raw4<Q8>*)b + at / 4); }
template <int Q8> inline nx_raw2<Q8> nx_rd2(device const void* b, size_t at) { return *((device const nx_raw2<Q8>*)b + at / 2); }
// grid (chunks, T), 128 threads
template <int SEL, int Q8>
kernel void nx_att_part(device const bfloat* Xq [[buffer(0)]], device const void* kc [[buffer(1)]], device const void* vc [[buffer(2)]],
                        device float* part [[buffer(3)]], constant NxAtt& a [[buffer(4)]], device const int* idx [[buffer(5)]],
                        device const int* cnt [[buffer(6)]], device const int4* rt [[buffer(7)]], device const float* ks [[buffer(8)]],
                        device const float* vs [[buffer(9)]], device const int* blk [[buffer(12)]], uint2 tg [[threadgroup_position_in_grid]],
                        uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                        uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float4 tq[16][64], tp[kAtK][4];
  threadgroup float tm[4][16], tl[4][16];
  threadgroup int tr[kAtK];
  const int t = tg.y, k0 = tg.x * kAtK, n = min(kAtK, (SEL ? cnt[t] : rt[t].y + 1) - k0);
  device float* out = part + ((size_t)t * a.chunks + tg.x) * kAtP;
  if (n <= 0) {
    if (tid < 16) { out[4096 + tid] = -INFINITY; out[4112 + tid] = 0; }
    return;
  }
  const bool on = (int)tid < n;
  const int i0 = k0 + min((int)tid, n - 1), row = SEL ? idx[(size_t)t * a.topk + i0] : nc_row(nc_blocks(blk, a.ctx, rt[t].x), i0);
  tr[tid] = row;
  {
    device const bfloat4* q = (device const bfloat4*)(Xq + (size_t)t * a.ldq);
    for (int i = tid; i < 16 * 64; i += 128) tq[i / 64][i % 64] = float4(q[i]) * a.scale;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  // scores: a lane is a key
  float s[16];
  for (int h = 0; h < 16; h++) s[h] = 0;
  const size_t kr = row;
  const float ksc = Q8 ? ks[kr] : 1.f;
  for (int d = 0; d < 64; d += 16) {
    nx_raw4<Q8> k[16];
#pragma unroll
    for (int j = 0; j < 16; j++) k[j] = nx_rd4<Q8>(kc, kr * 256 + 4 * (d + j));
#pragma unroll
    for (int h = 0; h < 16; h++) {
      float x = 0;
#pragma unroll
      for (int j = 0; j < 16; j++) x += dot(tq[h][d + j], float4(k[j]));
      s[h] += x * ksc;
    }
  }
#pragma unroll
  for (int h = 0; h < 16; h++) {
    if (!on) s[h] = -INFINITY;
    const float m = simd_max(s[h]);
    if (lane == 0) tm[sg][h] = m;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma unroll
  for (int h = 0; h < 16; h++) {
    const float M = max(max(tm[0][h], tm[1][h]), max(tm[2][h], tm[3][h]));
    s[h] = on ? precise::exp(s[h] - M) : 0.f;
    const float l = simd_sum(s[h]);
    if (lane == 0) tl[sg][h] = l;
  }
#pragma unroll
  for (int g = 0; g < 4; g++) tp[tid][g] = float4(s[4 * g], s[4 * g + 1], s[4 * g + 2], s[4 * g + 3]);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid < 16) {
    out[4096 + tid] = max(max(tm[0][tid], tm[1][tid]), max(tm[2][tid], tm[3][tid]));
    out[4112 + tid] = tl[0][tid] + tl[1][tid] + tl[2][tid] + tl[3][tid];
  }
  // values: a thread is two dimensions
  float2 o[16];
  for (int h = 0; h < 16; h++) o[h] = 0;
  for (int i = 0; i < n; i += 16) {
    nx_raw2<Q8> v[16];
    float vsc[16];
#pragma unroll
    for (int j = 0; j < 16; j++) {
      const size_t r = tr[min(i + j, n - 1)];
      v[j] = nx_rd2<Q8>(vc, r * 256 + 2 * tid);
      vsc[j] = Q8 ? vs[r] : 1.f;
    }
#pragma unroll
    for (int j = 0; j < 16; j++) {
      const float2 w = Q8 ? float2(v[j]) * vsc[j] : float2(v[j]);
#pragma unroll
      for (int g = 0; g < 4; g++) {
        const float4 p = i + j < n ? tp[i + j][g] : float4(0);
        o[4 * g] = fma(p.x, w, o[4 * g]);
        o[4 * g + 1] = fma(p.y, w, o[4 * g + 1]);
        o[4 * g + 2] = fma(p.z, w, o[4 * g + 2]);
        o[4 * g + 3] = fma(p.w, w, o[4 * g + 3]);
      }
    }
  }
#pragma unroll
  for (int h = 0; h < 16; h++) *(device float2*)(out + h * 256 + 2 * tid) = o[h];
}
#define NX_ATP(N, S, Q) template [[host_name(N)]] kernel void nx_att_part<S, Q>(device const bfloat*, device const void*, device const void*, device float*, constant NxAtt&, device const int*, device const int*, device const int4*, device const float*, device const float*, device const int*, uint2, uint, uint, uint);
NX_ATP("nx_att_part", 0, 0) NX_ATP("nx_att_part_q8", 0, 1) NX_ATP("nx_att_part_sel", 1, 0) NX_ATP("nx_att_part_sel_q8", 1, 1)
// the chunks of a row joined. grid (4, T), 256 threads: a thread is a head and four dimensions
kernel void nx_att_join(device const float* part [[buffer(0)]], device bfloat* Y [[buffer(1)]], constant NxAtt& a [[buffer(2)]],
                        uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
  const int t = tg.y, h = tg.x * 4 + tid / 64, d = (tid % 64) * 4;
  device const float* p = part + (size_t)t * a.chunks * kAtP;
  float M = -INFINITY, L = 0, m[16];
#pragma unroll
  for (int c = 0; c < 16; c++) m[c] = c < a.chunks ? p[(size_t)c * kAtP + 4096 + h] : -INFINITY;
#pragma unroll
  for (int c = 0; c < 16; c++) M = max(M, m[c]);
  float4 o = 0;
  for (int c0 = 0; c0 < a.chunks; c0 += 8) {
    float4 x[8];
    float l[8];
#pragma unroll
    for (int i = 0; i < 8; i++) {
      device const float* q = p + (size_t)min(c0 + i, a.chunks - 1) * kAtP;
      l[i] = q[4112 + h];
      x[i] = *(device const float4*)(q + h * 256 + d);
    }
#pragma unroll
    for (int i = 0; i < 8; i++) {
      const float mc = m[c0 + i], e = mc == -INFINITY ? 0.f : precise::exp(mc - M);
      if (e == 0.f) continue;  // an empty chunk's sums were not written
      L += e * l[i];
      o = fma(e, x[i], o);
    }
  }
  *(device bfloat4*)(Y + ((size_t)t * 16 + h) * 256 + d) = bfloat4(o / L);
}

// nc_ix_topk_radix with its serial parts done by all threads: the digit of the topk-th largest score comes from a parallel
// prefix sum over the 256 bins, a selected key's place from one over the threads. Same list. grid T, 1024 threads
kernel void nx_ix_topk(device const float* Sc [[buffer(0)]], device int* idx [[buffer(1)]], device int* cnt [[buffer(2)]],
                       constant NcSel& a [[buffer(3)]], device const int4* rt [[buffer(4)]], device const int* blk [[buffer(12)]], uint t [[threadgroup_position_in_grid]],
                       uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                       uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup atomic_uint hist[8][256];
  threadgroup uint rg[32], re[32], sel[2];
  const int n = rt[t].y + 1;
  device int* out = idx + (size_t)t * a.topk;
  device const int* bl = nc_blocks(blk, a.ctx, rt[t].x);
  if (n <= a.topk) {
    for (int s = tid; s < n; s += 1024) out[s] = nc_row(bl, s);
    if (tid == 0) cnt[t] = n;
    return;
  }
  device const float* sc = Sc + (size_t)t * a.sw;
  uint prefix = 0, mask = 0, need = (uint)a.topk;
  for (int shift = 24; shift >= 0; shift -= 8) {
    for (int i = tid; i < 8 * 256; i += 1024) atomic_store_explicit(&hist[i / 256][i % 256], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int s = tid; s < n; s += 1024) {
      const uint k = ord_key(sc[s]);
      if ((k & mask) == prefix) atomic_fetch_add_explicit(&hist[sg & 7][(k >> shift) & 255], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint c = 0;  // threads 0..255: the bins from the top
    if (tid < 256) for (int i = 0; i < 8; i++) c += atomic_load_explicit(&hist[i][255 - tid], memory_order_relaxed);
    uint upto = simd_prefix_inclusive_sum(c);
    const uint tot = simd_sum(c);
    if (lane == 0) rg[sg] = tot;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 256) {
      for (uint i = 0; i < sg; i++) upto += rg[i];
      if (upto >= need && upto - c < need) { sel[0] = 255 - tid; sel[1] = need - (upto - c); }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    prefix |= sel[0] << shift; mask |= 255u << shift; need = sel[1];
  }
  const uint th = prefix;
  const int chunk = (n + 1023) / 1024, s0 = tid * chunk, s1 = min(n, s0 + chunk);
  uint gt = 0, eq = 0;
  for (int s = s0; s < s1; s++) { const uint k = ord_key(sc[s]); gt += k > th; eq += k == th; }
  uint g = simd_prefix_exclusive_sum(gt), e = simd_prefix_exclusive_sum(eq);
  const uint gs = simd_sum(gt), es = simd_sum(eq);
  if (lane == 0) { rg[sg] = gs; re[sg] = es; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint total = 0;
  for (uint i = 0; i < 32; i++) { const uint x = rg[i]; total += x; if (i < sg) { g += x; e += re[i]; } }
  const uint need_eq = (uint)a.topk - total;
  for (int s = s0; s < s1; s++) {
    const uint k = ord_key(sc[s]);
    if (k > th) { out[g + min(e, need_eq)] = nc_row(bl, s); g++; }
    else if (k == th) { if (e < need_eq) out[g + e] = nc_row(bl, s); e++; }
  }
  if (tid == 0) cnt[t] = a.topk;
}

// nx_att_part on the matrix units: scores = heads x keys, sums = heads x dimensions, both as 16 x 32 x 16 half tiles held in
// registers (so K and V rows come straight from the cache rows the list names), fp32 sums. A lane has rows (or outputs)
// fr + 8 i and four of the 16 inner columns at a time; inside a group of 64 it takes 16 in a row, the same on both sides.
// grid (chunks, T), 128 threads
template <int SEL, int Q8>
kernel void nx_att_nax(device const bfloat* Xq [[buffer(0)]], device const void* kc [[buffer(1)]], device const void* vc [[buffer(2)]],
                       device float* part [[buffer(3)]], constant NxAtt& a [[buffer(4)]], device const int* idx [[buffer(5)]],
                       device const int* cnt [[buffer(6)]], device const int4* rt [[buffer(7)]], device const float* ks [[buffer(8)]],
                       device const float* vs [[buffer(9)]], device const int* blk [[buffer(12)]], uint2 tg [[threadgroup_position_in_grid]],
                       uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                       uint sg [[simdgroup_index_in_threadgroup]]) {
  using namespace mpp::tensor_ops;
  constexpr auto desc = matmul2d_descriptor(16, 32, 16, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroup> op;
  auto ta = op.template get_left_input_cooperative_tensor<half, half, float>();
  auto tb = op.template get_right_input_cooperative_tensor<half, half, float>();
  auto td = op.template get_destination_cooperative_tensor<remove_addrspace_t<decltype(ta)>, remove_addrspace_t<decltype(tb)>, float>();
  threadgroup float ts[16][kAtK];
  threadgroup float tm[4][16], tl[4][16];
  threadgroup int tr[kAtK];
  const int t = tg.y, k0 = tg.x * kAtK, n = min(kAtK, (SEL ? cnt[t] : rt[t].y + 1) - k0);
  device float* out = part + ((size_t)t * a.chunks + tg.x) * kAtP;
  if (n <= 0) {
    if (tid < 16) { out[4096 + tid] = -INFINITY; out[4112 + tid] = 0; }
    return;
  }
  const int i0 = k0 + min((int)tid, n - 1);
  tr[tid] = SEL ? idx[(size_t)t * a.topk + i0] : nc_row(nc_blocks(blk, a.ctx, rt[t].x), i0);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const int q4 = lane >> 2, fr = (q4 & 4) | ((lane >> 1) & 3), c = (q4 & 2) | (lane & 1);
  device const bfloat* xq = Xq + (size_t)t * a.ldq;
  float acc[16];
  for (ushort i = 0; i < 16; i++) acc[i] = 0;
  {
    size_t kr[4];
    float sc[4];
#pragma unroll
    for (int i = 0; i < 4; i++) { kr[i] = tr[sg * 32 + fr + 8 * i]; sc[i] = Q8 ? ks[kr[i]] : 1.f; }
    for (int g = 0; g < 4; g++) {
      nx_raw4<Q8> k[4][4];
      bfloat4 q[2][4];
#pragma unroll
      for (int i = 0; i < 4; i++)
#pragma unroll
        for (int v = 0; v < 4; v++) k[i][v] = nx_rd4<Q8>(kc, kr[i] * 256 + g * 64 + c * 16 + v * 4);
#pragma unroll
      for (int j = 0; j < 2; j++)
#pragma unroll
        for (int v = 0; v < 4; v++) q[j][v] = *(device const bfloat4*)(xq + (fr + 8 * j) * 256 + g * 64 + c * 16 + v * 4);
#pragma clang loop unroll(full)
      for (int v = 0; v < 4; v++) {
#pragma clang loop unroll(full)
        for (ushort i = 0; i < 4; i++) { const half4 z = half4(float4(k[i][v]) * sc[i]); tb[4 * i] = z.x; tb[4 * i + 1] = z.y; tb[4 * i + 2] = z.z; tb[4 * i + 3] = z.w; }
#pragma clang loop unroll(full)
        for (ushort j = 0; j < 2; j++) { const half4 z = half4(float4(q[j][v]) * a.scale); ta[4 * j] = z.x; ta[4 * j + 1] = z.y; ta[4 * j + 2] = z.z; ta[4 * j + 3] = z.w; }
#pragma clang loop unroll(full)
        for (ushort i = 0; i < 16; i++) td[i] = acc[i];
        op.run(ta, tb, td);
#pragma clang loop unroll(full)
        for (ushort i = 0; i < 16; i++) acc[i] = td[i];
      }
    }
#pragma clang loop unroll(full)
    for (ushort i = 0; i < 16; i++) {
      const auto ix = td.get_multidimensional_index(i);
      ts[int(ix[1])][sg * 32 + int(ix[0])] = acc[i];
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float s[16];
#pragma unroll
  for (int h = 0; h < 16; h++) {
    s[h] = (int)tid < n ? ts[h][tid] : -INFINITY;
    const float m = simd_max(s[h]);
    if (lane == 0) tm[sg][h] = m;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma unroll
  for (int h = 0; h < 16; h++) {
    const float M = max(max(tm[0][h], tm[1][h]), max(tm[2][h], tm[3][h])), p = (int)tid < n ? precise::exp(s[h] - M) : 0.f;
    ts[h][tid] = p;
    const float l = simd_sum(p);
    if (lane == 0) tl[sg][h] = l;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid < 16) {
    out[4096 + tid] = max(max(tm[0][tid], tm[1][tid]), max(tm[2][tid], tm[3][tid]));
    out[4112 + tid] = tl[0][tid] + tl[1][tid] + tl[2][tid] + tl[3][tid];
  }
  for (int b = sg; b < 8; b += 4) {  // 32 dimensions a block; output fr + 8 i is dimension 4 fr + i
#pragma clang loop unroll(full)
    for (ushort i = 0; i < 16; i++) acc[i] = 0;
    for (int g = 0; g * 64 < n; g++) {
      nx_raw4<Q8> w[4][4];
      float sc[4][4];
#pragma unroll
      for (int v = 0; v < 4; v++)
#pragma unroll
        for (int e = 0; e < 4; e++) {
          const size_t r = tr[min(g * 64 + c * 16 + v * 4 + e, n - 1)];
          w[v][e] = nx_rd4<Q8>(vc, r * 256 + b * 32 + fr * 4);
          sc[v][e] = Q8 ? vs[r] : 1.f;
        }
#pragma clang loop unroll(full)
      for (int v = 0; v < 4; v++) {
#pragma clang loop unroll(full)
        for (ushort e = 0; e < 4; e++) { const half4 z = half4(float4(w[v][e]) * sc[v][e]); tb[e] = z.x; tb[4 + e] = z.y; tb[8 + e] = z.z; tb[12 + e] = z.w; }
#pragma clang loop unroll(full)
        for (ushort j = 0; j < 2; j++)
#pragma clang loop unroll(full)
          for (ushort e = 0; e < 4; e++) ta[4 * j + e] = half(ts[fr + 8 * j][g * 64 + c * 16 + v * 4 + e]);
#pragma clang loop unroll(full)
        for (ushort i = 0; i < 16; i++) td[i] = acc[i];
        op.run(ta, tb, td);
#pragma clang loop unroll(full)
        for (ushort i = 0; i < 16; i++) acc[i] = td[i];
      }
    }
#pragma clang loop unroll(full)
    for (ushort i = 0; i < 16; i++) {
      const auto ix = td.get_multidimensional_index(i);
      const int o = int(ix[0]);
      out[int(ix[1]) * 256 + b * 32 + (o % 8) * 4 + o / 8] = acc[i];
    }
  }
}
#define NX_ATN(N, S, Q) template [[host_name(N)]] kernel void nx_att_nax<S, Q>(device const bfloat*, device const void*, device const void*, device float*, constant NxAtt&, device const int*, device const int*, device const int4*, device const float*, device const float*, device const int*, uint2, uint, uint, uint);
NX_ATN("nx_att_nax", 0, 0) NX_ATN("nx_att_nax_q8", 0, 1) NX_ATN("nx_att_nax_sel", 1, 0) NX_ATN("nx_att_nax_sel_q8", 1, 1)

// ---- the mixer's scan for prompt chunks (nc_gdp_scan_blk's recurrence: per token the state decays, takes NH = 3 updates
// S += beta (v - S k) k^T, then o = S q). The chain over tokens is serial, the 64 value rows are not: RS threadgroups a head
// share them (the shipped scan keeps 24 cores busy). The inputs of the next TB tokens load
// into registers while a block is computed, and a dot product is four running sums, not one chain of 32: another order of the same fp32 sums.
// grid (H, S, RS), 256 / RS threads: thread = (value row, quarter of the 128 key columns)
template <int RS, int TB>
kernel void nx_gdp_scan(device const float* CV [[buffer(0)]], device const float* Q [[buffer(1)]], device const float* Kn [[buffer(2)]],
                        device const float* B [[buffer(3)]], device const float* G [[buffer(4)]], device float* state [[buffer(5)]],
                        device float* O [[buffer(6)]], constant NcGdp& a [[buffer(7)]], device const int4* sq [[buffer(8)]],
                        uint3 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
  constexpr int NH = 3, dk = 128, dv = 64, R = dv / RS, NT = R * 4, KW = (NH + 1) * dk / 4;
  constexpr int LK = (TB * KW + NT - 1) / NT, LV = (TB * NH * R + NT - 1) / NT;  // loads a thread, keys and values
  threadgroup float4 tk[TB * KW];  // [token][k0 k1 k2 q][32]
  threadgroup float tv[TB * NH * R];
  threadgroup float4 tb[TB];  // beta [3], decay
  const int h = tg.x, il = tid / 4, c = tid % 4, i = tg.z * R + il, H = a.H;
  const int C = H * dk + H * NH * dk + H * NH * dv;
  const int4 q = sq[tg.y];
  device float4* st = (device float4*)(state + (((size_t)q.z * H + h) * dv + i) * dk + c * 32);
  float4 S[8], lk[LK], lb = 0;
  float lv[LV];
#pragma unroll
  for (int j = 0; j < 8; j++) S[j] = st[j];
#pragma unroll
  for (int j = 0; j < LK; j++) lk[j] = 0;
#pragma unroll
  for (int j = 0; j < LV; j++) lv[j] = 0;
  const int blocks = (q.y + TB - 1) / TB;
  for (int b = -1; b < blocks; b++) {
    // the next block's inputs are on their way into registers while this block is computed
    const int t1 = q.x + (b + 1) * TB, n1 = min(TB, q.y - (b + 1) * TB);
#pragma unroll
    for (int j = 0; j < LK; j++) {
      const int u = tid + j * NT, tt = u / KW, r = u % KW;
      if (u < TB * KW && tt < n1) {
        const size_t row = (size_t)(t1 + tt) * H + h;
        lk[j] = *(device const float4*)(r < NH * dk / 4 ? Kn + row * NH * dk + r * 4 : Q + row * dk + (r - NH * dk / 4) * 4);
      }
    }
#pragma unroll
    for (int j = 0; j < LV; j++) {
      const int u = tid + j * NT, tt = u / (NH * R), r = u % (NH * R);
      if (u < TB * NH * R && tt < n1) lv[j] = CV[(size_t)(t1 + tt) * C + H * dk + H * NH * dk + (h * NH + r / R) * dv + tg.z * R + r % R];
    }
    if ((int)tid < n1) { const size_t row = (size_t)(t1 + tid) * H + h; lb = float4(B[row * NH], B[row * NH + 1], B[row * NH + 2], G[row]); }
    if (b >= 0) {
      const int t0 = q.x + b * TB, nb = min(TB, q.y - b * TB);
      for (int tt = 0; tt < nb; tt++) {
        const float4 be = tb[tt];
        threadgroup const float4* k = tk + tt * KW + c * 8;
#pragma unroll
        for (int j = 0; j < 8; j++) S[j] *= be.w;
#pragma unroll
        for (int u = 0; u < NH; u++) {
          float4 kk[8], s4 = 0;
#pragma unroll
          for (int j = 0; j < 8; j++) { kk[j] = k[u * dk / 4 + j]; s4 = fma(S[j], kk[j], s4); }
          float kv = s4.x + s4.y + s4.z + s4.w;
          kv += quad_shuffle_xor(kv, 1);
          kv += quad_shuffle_xor(kv, 2);
          const float delta = (tv[(tt * NH + u) * R + il] - kv) * be[u];
#pragma unroll
          for (int j = 0; j < 8; j++) S[j] = fma(delta, kk[j], S[j]);
        }
        float4 s4 = 0;
#pragma unroll
        for (int j = 0; j < 8; j++) s4 = fma(S[j], k[NH * dk / 4 + j], s4);
        float z = s4.x + s4.y + s4.z + s4.w;
        z += quad_shuffle_xor(z, 1);
        z += quad_shuffle_xor(z, 2);
        if (c == 0) O[((size_t)(t0 + tt) * H + h) * dv + i] = z;
      }
    }
    if (n1 <= 0) break;
    threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma unroll
    for (int j = 0; j < LK; j++) { const int u = tid + j * NT; if (u < TB * KW) tk[u] = lk[j]; }
#pragma unroll
    for (int j = 0; j < LV; j++) { const int u = tid + j * NT; if (u < TB * NH * R) tv[u] = lv[j]; }
    if ((int)tid < n1) tb[tid] = float4(lb.xyz, precise::exp(lb.w));
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
#pragma unroll
  for (int j = 0; j < 8; j++) st[j] = S[j];
}
#define NX_GSC(RS, TB) template [[host_name("nx_gdp_scan_" #RS "_" #TB)]] kernel void nx_gdp_scan<RS, TB>(device const float*, device const float*, device const float*, device const float*, device const float*, device float*, device float*, constant NcGdp&, device const int4*, uint3, uint);
NX_GSC(1, 8) NX_GSC(2, 8) NX_GSC(4, 8) NX_GSC(2, 4) NX_GSC(4, 4)

// ---- the indexer's scores for a prompt's rows (nc_ix_score_t: sum over 4 heads of w_h relu(q_h . k)) on the matrix units:
// 4 rows x 4 heads against 32 keys a simdgroup, 16 of the 128 dimensions a step. All rows are one sequence. fp32 sums;
// queries and keys go in as half (the queries are bf16, the keys layer-normed). grid (ceil(keys / 128), ceil(rows / 4)),
// 128 threads: their 128 keys lie in one block
struct NxIxs { int T, ldq, ldk, ctx; float wscale; int keys, sw, slot; };
template <int QK>
kernel void nx_ix_score(device const bfloat* Q [[buffer(0)]], device const bfloat* KW [[buffer(1)]], device const void* K [[buffer(2)]],
                        device float* Sc [[buffer(3)]], constant NxIxs& a [[buffer(4)]], device const int4* rt [[buffer(5)]],
                        device const float* KS [[buffer(6)]], device const int* blk [[buffer(12)]], uint2 tg [[threadgroup_position_in_grid]],
                        uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  using namespace mpp::tensor_ops;
  constexpr auto desc = matmul2d_descriptor(16, 32, 16, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroup> op;
  auto ta = op.template get_left_input_cooperative_tensor<half, half, float>();
  auto tb = op.template get_right_input_cooperative_tensor<half, half, float>();
  auto td = op.template get_destination_cooperative_tensor<remove_addrspace_t<decltype(ta)>, remove_addrspace_t<decltype(tb)>, float>();
  threadgroup float tx[4][16][32];
  const int s0 = (tg.x * 4 + sg) * 32, t0 = tg.y * 4, q4 = lane >> 2, fr = (q4 & 4) | ((lane >> 1) & 3), c = (q4 & 2) | (lane & 1);
  if (s0 >= a.keys) return;
  const size_t base = (size_t)nc_blocks(blk, a.ctx, a.slot)[s0 / kBlk] * kBlk;
  size_t kr[4];
  device const bfloat4* qr[2];
#pragma clang loop unroll(full)
  for (int i = 0; i < 4; i++) kr[i] = base + min(s0 + fr + 8 * i, a.keys - 1) % kBlk;
#pragma clang loop unroll(full)
  for (int j = 0; j < 2; j++) { const int m = fr + 8 * j; qr[j] = (device const bfloat4*)(Q + (size_t)min(t0 + m / 4, a.T - 1) * a.ldq + (m % 4) * 128 + c * 16); }
  float acc[16];
#pragma clang loop unroll(full)
  for (ushort i = 0; i < 16; i++) acc[i] = 0;
  half4 k[2][4][4], q[2][2][4];
#pragma clang loop unroll(full)
  for (int g = 0; g < 2; g++) {
#pragma clang loop unroll(full)
    for (int i = 0; i < 4; i++)
#pragma clang loop unroll(full)
      for (int v = 0; v < 4; v++) {
        const size_t at = kr[i] * 32 + g * 16 + c * 4 + v;
        k[g][i][v] = QK == 0 ? half4(((device const float4*)K)[at]) : QK == 1 ? half4(float4(((device const bfloat4*)K)[at]))
                                                                             : half4(float4(((device const char4*)K)[at]) * KS[kr[i]]);
      }
#pragma clang loop unroll(full)
    for (int j = 0; j < 2; j++)
#pragma clang loop unroll(full)
      for (int v = 0; v < 4; v++) q[g][j][v] = half4(float4(qr[j][g * 16 + v]));
  }
#pragma clang loop unroll(full)
  for (int g = 0; g < 2; g++)
#pragma clang loop unroll(full)
    for (int v = 0; v < 4; v++) {
#pragma clang loop unroll(full)
      for (ushort i = 0; i < 4; i++) { const half4 z = k[g][i][v]; tb[4 * i] = z.x; tb[4 * i + 1] = z.y; tb[4 * i + 2] = z.z; tb[4 * i + 3] = z.w; }
#pragma clang loop unroll(full)
      for (ushort j = 0; j < 2; j++) { const half4 z = q[g][j][v]; ta[4 * j] = z.x; ta[4 * j + 1] = z.y; ta[4 * j + 2] = z.z; ta[4 * j + 3] = z.w; }
#pragma clang loop unroll(full)
      for (ushort i = 0; i < 16; i++) td[i] = acc[i];
      op.run(ta, tb, td);
#pragma clang loop unroll(full)
      for (ushort i = 0; i < 16; i++) acc[i] = td[i];
    }
#pragma clang loop unroll(full)
  for (ushort i = 0; i < 16; i++) { const auto ix = td.get_multidimensional_index(i); tx[sg][int(ix[1])][int(ix[0])] = acc[i]; }
  simdgroup_barrier(mem_flags::mem_threadgroup);
  const int s = s0 + lane;
#pragma clang loop unroll(full)
  for (int r = 0; r < 4; r++) {
    const int t = t0 + r;
    if (t >= a.T || s > rt[min(t, a.T - 1)].y) continue;
    float v = 0;
#pragma clang loop unroll(full)
    for (int h = 0; h < 4; h++) v = fma(float(KW[(size_t)t * a.ldk + 128 + h]) * a.wscale, max(tx[sg][r * 4 + h][lane], 0.f), v);
    Sc[(size_t)t * a.sw + s] = v;
  }
}
#define NX_IXN(N, Q) template [[host_name(N)]] kernel void nx_ix_score<Q>(device const bfloat*, device const bfloat*, device const void*, device float*, constant NxIxs&, device const int4*, device const float*, device const int*, uint2, uint, uint);
NX_IXN("nx_ix_score", 0) NX_IXN("nx_ix_score_b16", 1) NX_IXN("nx_ix_score_q8", 2)
