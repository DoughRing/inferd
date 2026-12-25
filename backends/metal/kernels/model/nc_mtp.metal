// Drafting for many requests at once (NemoChonk on the Mac; measured on a Mac Studio M5 Ultra, 64 GPU cores, 256 GB, 24 Dec 2026).
//
// A verify step must be able to take rejected drafts back. The K/V and indexer caches are addressed by position, so there
// a rollback costs nothing. The GDP layers now work the same way, without a copy of their state (989 KB a layer) per row:
//  - conv inputs: a ring of each slot's last 8 or 16, addressed by position;
//  - delta state: a step writes back the state after its last certain row and keeps only the scan inputs of its draft rows
//    (k, v and their factors: 56 KB a layer). The slot's next step first replays the accepted ones: the same expressions on
//    the same numbers, so the state is bit for bit the one plain decoding has.
constant constexpr int kNxPend = 584;                     // floats a head keeps per draft row: k [3][128], v [3][64], and 7 factors

// nc_conv with the ring for the inputs before the step (positions before 0 are zero). grid (C, T)
kernel void nx_conv(device const bfloat* X [[buffer(0)]], device const bfloat* ring [[buffer(1)]],
                    device const float* w [[buffer(2)]], device float* Y [[buffer(3)]], constant NcConv& a [[buffer(4)]],
                    device const int4* rt [[buffer(5)]], constant int& keep [[buffer(6)]], uint2 id [[thread_position_in_grid]]) {
  const int c = id.x, t = id.y;
  if (c >= a.C || t >= a.T) return;
  device const bfloat* r = ring + (size_t)rt[t].x * keep * a.C + c;
  float acc = 0;
  for (int j = 0; j < 4; j++) {
    const int back = 3 - j, p = rt[t].y - back;
    const float x = rt[t].z >= back ? float(X[(size_t)(t - back) * a.ld + c]) : p >= 0 ? float(r[(size_t)(p & (keep - 1)) * a.C]) : 0.f;
    acc = fma(w[c * 4 + j], x, acc);
  }
  Y[(size_t)t * a.C + c] = silu(acc);
}
// the last 4 rows of every sequence into its slot's ring. grid (C, 4, S), after nx_conv
kernel void nx_conv_ring(device const bfloat* X [[buffer(0)]], device bfloat* ring [[buffer(1)]], constant NcConv& a [[buffer(2)]],
                         device const int4* sq [[buffer(3)]], device const int4* rt [[buffer(4)]], constant int& keep [[buffer(5)]],
                         uint3 id [[thread_position_in_grid]]) {
  const int c = id.x;
  const int4 q = sq[id.z];
  const int t = q.x + q.y - 1 - (int)id.y;
  if (c >= a.C || t < q.x) return;
  ring[((size_t)q.z * keep + (rt[t].y & (keep - 1))) * a.C + c] = X[(size_t)t * a.ld + c];
}

// one Householder step on a thread's (value row, quarter of the key columns): nx_gdp_step's expressions
template <typename KP>
inline void nx_gdp_upd(thread float* S, KP k, float v, float rk, float beta) {
  float kv = 0;
  for (int j = 0; j < 32; j++) kv = fma(S[j], k[j], kv);
  kv += simd_shuffle_xor(kv, 1);
  kv += simd_shuffle_xor(kv, 2);
  const float delta = (v - kv * rk) * beta * rk;
  for (int j = 0; j < 32; j++) S[j] = fma(delta, k[j], S[j]);
}
// nx_gdp_step (nc_fast.metal) for steps that carry drafts: the same arithmetic per row, conv inputs from the ring, the
// accepted drafts of the slot's last step first, the state stored after the last certain row, and the scan inputs of the
// draft rows kept in pend [slot][head][a.tape rows][kNxPend]. sq = {first row, rows (0..8), slot, rows to replay | certain
// rows << 8}; 0 rows: only replay. grid (H, S), 256 threads: thread = (value row tid / 4, key quarter tid % 4).
kernel void nx_gdp_draft(device const bfloat* P [[buffer(0)]], device bfloat* ring [[buffer(1)]], device const float* cw [[buffer(2)]],
                         device const float* alog [[buffer(3)]], device const float* dtb [[buffer(4)]], device float* state [[buffer(5)]],
                         device const bfloat* on [[buffer(6)]], device bfloat* Y [[buffer(7)]], constant NcGdp& a [[buffer(8)]],
                         device const int4* sq [[buffer(9)]], device const int4* rt [[buffer(10)]], device float* pend [[buffer(11)]],
                         constant int& keep [[buffer(12)]], uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                         uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
  constexpr int NH = 3, dk = 128, dv = 64, CH = dk + NH * dk + NH * dv;
  threadgroup float tc[CH], r0[8], r1[8];
  const int h = tg.x, H = a.H, i = tid / 4, c = tid % 4;
  const int C = H * dk + H * NH * dk + H * NH * dv, qo = h * dk, ko = H * dk + h * NH * dk, vo = H * dk + H * NH * dk + h * NH * dv;
  const int4 q = sq[tg.y];
  const int replay = q.w & 255, sure = q.w >> 8, pos0 = q.y ? rt[q.x].y : 0, R = keep - 1;
  device bfloat* cs = ring + (size_t)q.z * keep * C;
  device float* st = state + (((size_t)q.z * H + h) * dv + i) * dk + c * 32;
  device float* pe = pend + ((size_t)q.z * H + h) * a.tape * kNxPend;
  float S[32];
  for (int j = 0; j < 32; j++) S[j] = st[j];
  for (int r = 0; r < replay; r++) {
    device const float* p = pe + r * kNxPend;
    device const float* f = p + NH * dk + NH * dv;  // the l2 factors [3], beta [3], the decay
    const float decay = f[2 * NH];
    for (int j = 0; j < 32; j++) S[j] *= decay;
    for (int u = 0; u < NH; u++) nx_gdp_upd(S, p + u * dk + c * 32, p[NH * dk + u * dv + i], f[u], f[NH + u]);
  }
  if (sure == 0) {
    for (int j = 0; j < 32; j++) st[j] = S[j];
    return;
  }
  if (replay > 0 && q.y > sure) threadgroup_barrier(mem_flags::mem_device);  // the new draft rows go where the old ones were
  for (int t = q.x; t < q.x + q.y; t++) {
    const int loc = t - q.x;
    device const bfloat* p = P + (size_t)t * a.ld;
    for (int j = tid; j < CH; j += 256) {
      const int ch = j < dk ? qo + j : j < dk + NH * dk ? ko + j - dk : vo + j - dk - NH * dk;
      float acc = 0;
      for (int u = 0; u < 4; u++) {
        const int tl = loc - 3 + u, ps = pos0 + tl;
        const float x = tl >= 0 ? float(P[(size_t)(t - 3 + u) * a.ld + ch]) : ps >= 0 ? float(cs[(ps & R) * C + ch]) : 0.f;
        acc = fma(cw[ch * 4 + u], x, acc);
      }
      tc[j] = silu(acc);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float n0 = simd_sum(tc[tid] * tc[tid]), n1 = simd_sum(tc[tid + 256] * tc[tid + 256]);  // q, k0 | k1, k2
    if (lane == 0) { r0[sg] = n0; r1[sg] = n1; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float rq = precise::rsqrt(r0[0] + r0[1] + r0[2] + r0[3] + 1e-6f) * a.scale;
    const float3 rk = precise::rsqrt(float3(r0[4] + r0[5] + r0[6] + r0[7], r1[0] + r1[1] + r1[2] + r1[3], r1[4] + r1[5] + r1[6] + r1[7]) + 1e-6f);
    float g = -precise::exp(alog[h]) * softplus(float(p[a.doff + h]) + dtb[h]);
    if (a.glo < 0) g = clamp(g, a.glo, 0.f);
    const float decay = precise::exp(g);
    float3 beta;
    for (int u = 0; u < NH; u++) beta[u] = sigm(float(p[a.boff + h * NH + u]));
    for (int j = 0; j < 32; j++) S[j] *= decay;
    for (int u = 0; u < NH; u++) nx_gdp_upd(S, (threadgroup const float*)tc + dk + u * dk + c * 32, tc[dk + NH * dk + u * dv + i], rk[u], beta[u]);
    threadgroup const float* qq = tc + c * 32;
    float o = 0;
    for (int j = 0; j < 32; j++) o = fma(S[j], qq[j], o);
    o += simd_shuffle_xor(o, 1);
    o += simd_shuffle_xor(o, 2);
    if (loc >= sure) {
      device float* d = pe + (loc - sure) * kNxPend;
      for (int j = tid; j < NH * dk + NH * dv; j += 256) d[j] = tc[dk + j];
      d += NH * dk + NH * dv;
      if (tid < 3) { d[tid] = rk[tid]; d[NH + tid] = beta[tid]; }
      if (tid == 0) d[2 * NH] = decay;
    }
    const float y = o * rq * silu(float(p[a.zoff + h * dv + i]));
    const float ys = simd_sum(c == 0 ? y * y : 0.f);
    threadgroup_barrier(mem_flags::mem_threadgroup);  // tc is rewritten by the next row
    if (lane == 0) r0[sg] = ys;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float ss = 0;
    for (int u = 0; u < 8; u++) ss += r0[u];
    if (c == 0) Y[((size_t)t * H + h) * dv + i] = bfloat(float(on[h * dv + i]) * (y * precise::rsqrt(ss / dv + a.eps)));
    if (loc + 1 == sure) for (int j = 0; j < 32; j++) st[j] = S[j];
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  for (int j = tid; j < CH; j += 256) {  // each thread writes the channels it read
    const int ch = j < dk ? qo + j : j < dk + NH * dk ? ko + j - dk : vo + j - dk - NH * dk;
    for (int l = 0; l < q.y; l++) cs[((pos0 + l) & R) * C + ch] = P[(size_t)(q.x + l) * a.ld + ch];
  }
}

// ---- the drafter
struct NxDr { int D, terms, outs; float eps; };
// its two inputs normalised side by side: Y [t] = {RMS norm of tok[t]'s embedding x we, RMS norm of the hidden H[t] x wh}.
// grid T, 256 threads; D <= 6144
kernel void nx_dr_in(device const bfloat* E [[buffer(0)]], device const bfloat* H [[buffer(1)]], device const bfloat* we [[buffer(2)]],
                     device const bfloat* wh [[buffer(3)]], device const int* tok [[buffer(4)]], device bfloat* Y [[buffer(5)]],
                     constant NxDr& a [[buffer(6)]], uint t [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                     uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float2 r[8];
  float4 v[6], w[6];
  float2 ss = 0;
  device const bfloat* e = E + (size_t)tok[t] * a.D;
  device const bfloat* h = H + (size_t)t * a.D;
  int n = 0;
  for (int d = tid * 4; d < a.D; d += 1024, n++) {
    v[n] = float4(*(device const bfloat4*)(e + d));
    w[n] = float4(*(device const bfloat4*)(h + d));
    ss += float2(dot(v[n], v[n]), dot(w[n], w[n]));
  }
  ss = simd_sum(ss);
  if (lane == 0) r[sg] = ss;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  ss = 0;
  for (int g = 0; g < 8; g++) ss += r[g];
  const float2 rs = precise::rsqrt(ss / a.D + a.eps);
  n = 0;
  device bfloat* y = Y + (size_t)t * 2 * a.D;
  for (int d = tid * 4; d < a.D; d += 1024, n++) {
    *(device bfloat4*)(y + d) = bfloat4(float4(*(device const bfloat4*)(we + d)) * (v[n] * rs.x));
    *(device bfloat4*)(y + a.D + d) = bfloat4(float4(*(device const bfloat4*)(wh + d)) * (w[n] * rs.y));
  }
}
// its residual where it is read: x = R, + A (terms 2), + (F + M) (terms 4); Y1 = RMS norm of x, x W1, and Y2 x W2 (outs 2)
kernel void nx_dr_norm(device const bfloat* R [[buffer(0)]], device const bfloat* A [[buffer(1)]], device const bfloat* F [[buffer(2)]],
                       device const bfloat* M [[buffer(3)]], device const bfloat* W1 [[buffer(4)]], device bfloat* Y1 [[buffer(5)]],
                       device const bfloat* W2 [[buffer(6)]], device bfloat* Y2 [[buffer(7)]], constant NxDr& a [[buffer(8)]],
                       uint t [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                       uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float r[8];
  float4 v[6];
  float ss = 0;
  const size_t o = (size_t)t * a.D;
  int n = 0;
  for (int d = tid * 4; d < a.D; d += 1024, n++) {
    float4 x = float4(*(device const bfloat4*)(R + o + d));
    if (a.terms > 1) x += float4(*(device const bfloat4*)(A + o + d));
    if (a.terms > 2) x += float4(*(device const bfloat4*)(F + o + d)) + float4(*(device const bfloat4*)(M + o + d));
    v[n] = x;
    ss += dot(x, x);
  }
  ss = simd_sum(ss);
  if (lane == 0) r[sg] = ss;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  ss = 0;
  for (int g = 0; g < 8; g++) ss += r[g];
  const float rs = precise::rsqrt(ss / a.D + a.eps);
  n = 0;
  for (int d = tid * 4; d < a.D; d += 1024, n++) {
    *(device bfloat4*)(Y1 + o + d) = bfloat4(float4(*(device const bfloat4*)(W1 + d)) * (v[n] * rs));
    if (a.outs > 1) *(device bfloat4*)(Y2 + o + d) = bfloat4(float4(*(device const bfloat4*)(W2 + d)) * (v[n] * rs));
  }
}
// per row of X [n][V]: the first index of the largest value, as fpick::argmax_first, and its softmax probability.
// grid n, 1024 threads
kernel void nx_argmax(device const float* X [[buffer(0)]], device int* out [[buffer(1)]], constant int& V [[buffer(2)]],
                      device float* conf [[buffer(3)]], uint r [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                      uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float tv[32], ts[32];
  threadgroup int ti[32];
  device const float* x = X + (size_t)r * V;
  float m = -INFINITY;
  int at = INT_MAX;
  for (int i = tid; i < V; i += 1024) if (x[i] > m) { m = x[i]; at = i; }
  const float mg = simd_max(m);
  at = simd_min(m == mg ? at : INT_MAX);
  if (lane == 0) { tv[sg] = mg; ti[sg] = at; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float best = -INFINITY;
  int bi = INT_MAX;
  for (int g = 0; g < 32; g++) if (tv[g] > best || (tv[g] == best && ti[g] < bi)) { best = tv[g]; bi = ti[g]; }
  float s = 0;
  for (int i = tid; i < V; i += 1024) s += fast::exp(x[i] - best);
  s = simd_sum(s);
  if (lane == 0) ts[sg] = s;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid != 0) return;
  s = 0;
  for (int g = 0; g < 32; g++) s += ts[g];
  out[r] = x[0] != x[0] || bi == INT_MAX ? 0 : bi;
  conf[r] = 1.f / s;
}
