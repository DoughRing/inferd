// A cheap output head for drafts (NemoChonk on the Mac; measured on a Mac Studio M5 Ultra, 64 GPU cores, 256 GB, 24 Dec 2026).
// A draft is a guess that the verify step checks, so it need not read the whole 1.6 GB head: a copy with one bit a weight
// (101 MB) ranks the vocabulary, and the real rows re-score the best row of each bucket. Rows (less their mean row, which
// shifts every score alike) and hidden states go through one rotation first, random signs and a Walsh-Hadamard transform
// over blocks of 1024: it spreads every row evenly, so its signs keep the same share of it. The estimate is RaBitQ's
// (Gao and Long, 2024); Sushi's Mistral 5 drafter ranks its head with sign bits too.
constant constexpr int kHcW = 96;             // code words a row: 3072 dims / 32
constant constexpr int kHcQ = 3 * kHcW + 1;   // words a query: signs (inverted), two magnitude planes, their sum
struct NxHc { int n, V, D, keep, blocks; };   // queries, rows, dims, rows a threadgroup re-scores for a query, 32-row blocks it scans

inline float nx_hc_wscale(uchar s) { return float(as_type<half>(ushort(ushort(s) << 7))) * 0x1p-16f; }  // W8Int8::scale
inline float nx_hc_flip(uint i) {
  uint h = i * 2654435761u;
  h ^= h >> 15; h *= 0x85ebca6bu; h ^= h >> 13;
  return (h & 1) ? -1.f : 1.f;
}
// 1024 numbers, number j * 32 + lane in S[j]
inline void nx_hc_wht(thread float* S, uint lane) {
  for (int b = 16; b; b >>= 1)
    for (int j = 0; j < 32; j++)
      if (!(j & b)) { const float x = S[j], y = S[j | b]; S[j] = x + y; S[j | b] = x - y; }
  for (ushort b = 1; b < 32; b <<= 1)
    for (int j = 0; j < 32; j++) { const float o = simd_shuffle_xor(S[j], b); S[j] = (lane & b) ? o - S[j] : S[j] + o; }
}
inline uint nx_hc_bits(bool x) { return uint((simd_vote::vote_t)simd_ballot(x)); }

// at load: the mean of every 16th head row. grid (3072 / 32, 1), 32 threads
kernel void nx_hc_mean(device const bfloat* W [[buffer(0)]], device float* mean [[buffer(1)]], constant int& V [[buffer(2)]],
                       uint d [[thread_position_in_grid]]) {
  float s = 0;
  int n = 0;
  for (int v = 0; v < V; v += 16, n++) s += float(W[(size_t)v * 3072 + d]);
  mean[d] = s / n;
}
// at load: code [V / 32][24][32 rows][4 words], scale [V] = |row|^2 / sum |row|. grid V, 96 threads (a SIMD group a block)
kernel void nx_hc_build(device const bfloat* W [[buffer(0)]], device const float* mean [[buffer(1)]], device uint* code [[buffer(2)]],
                        device float* scale [[buffer(3)]], uint v [[threadgroup_position_in_grid]],
                        uint b [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float ta[3], ts[3];
  device const bfloat* w = W + (size_t)v * 3072;
  float S[32];
  for (int j = 0; j < 32; j++) { const uint d = b * 1024 + j * 32 + lane; S[j] = (float(w[d]) - mean[d]) * nx_hc_flip(d); }
  nx_hc_wht(S, lane);
  float a = 0, s = 0;
  device uint* c = code + ((size_t)(v / 32) * kHcW + b * 32) * 32 + (v % 32) * 4;
  for (int j = 0; j < 32; j++) {
    a += abs(S[j]); s += S[j] * S[j];
    const uint word = nx_hc_bits(S[j] >= 0);
    if (lane == 0) c[(j / 4) * 128 + j % 4] = word;
  }
  a = simd_sum(a); s = simd_sum(s);
  if (lane == 0) { ta[b] = a; ts[b] = s; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (b == 0 && lane == 0) { const float A = ta[0] + ta[1] + ta[2]; scale[v] = A > 0 ? (ts[0] + ts[1] + ts[2]) / A : 0.f; }
}
// hidden states X [n][3072] -> Q [n][kHcQ], magnitudes 0..3. grid n, 96 threads
kernel void nx_hc_query(device const bfloat* X [[buffer(0)]], device uint* Q [[buffer(1)]], uint r [[threadgroup_position_in_grid]],
                        uint b [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float ta[3];
  threadgroup int tm[3];
  device const bfloat* x = X + (size_t)r * 3072;
  device uint* q = Q + (size_t)r * kHcQ;
  float S[32];
  for (int j = 0; j < 32; j++) { const uint d = b * 1024 + j * 32 + lane; S[j] = float(x[d]) * nx_hc_flip(d); }
  nx_hc_wht(S, lane);
  float a = 0;
  for (int j = 0; j < 32; j++) a += abs(S[j]);
  a = simd_sum(a);
  if (lane == 0) ta[b] = a;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float inv = 3072.f / max((ta[0] + ta[1] + ta[2]) * (1.2533f * 0.65f), 1e-20f);  // the best step for 7 levels of a normal
  int sum = 0;
  for (int j = 0; j < 32; j++) {
    const int m = min(3, int(rint(abs(S[j]) * inv)));
    const uint s = nx_hc_bits(S[j] < 0), h0 = nx_hc_bits(m & 1), h1 = nx_hc_bits(m & 2);
    if (lane == 0) { q[b * 32 + j] = s; q[kHcW + b * 32 + j] = h0; q[2 * kHcW + b * 32 + j] = h1; }
    sum += m;
  }
  sum = simd_sum(sum);
  if (lane == 0) tm[b] = sum;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (b == 0 && lane == 0) q[3 * kHcW] = tm[0] + tm[1] + tm[2];
}
// candidates of NQ queries at a time: a lane scans every (threadgroups)th block's row, the best of `32 / keep` lanes are
// re-scored with the real head row. out [n][groups * keep]. grid (groups, ceil(n / NQ)), 64 threads
template <int NQ, int HF>
kernel void nx_hc_score(device const uint* code [[buffer(0)]], device const float* scale [[buffer(1)]], constant uint* Q [[buffer(2)]],
                        device const bfloat* X [[buffer(3)]], device const void* W [[buffer(4)]], device int* cid [[buffer(5)]],
                        device float* csc [[buffer(6)]], constant NxHc& a [[buffer(7)]], device const uchar* WS [[buffer(8)]], uint2 tg [[threadgroup_position_in_grid]],
                        uint2 ng [[threadgroups_per_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                        uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float ts[2][NQ][32];
  threadgroup int ti[2][NQ][32];
  const int q0 = tg.y * NQ, nq = min(NQ, a.n - q0), fold = 32 / a.keep;
  float best[NQ];
  int at[NQ];
  for (int q = 0; q < NQ; q++) { best[q] = -INFINITY; at[q] = 0; }
  threadgroup uint4 P[NQ][3 * kHcW / 4];
  int sum[NQ];
  for (int q = 0; q < NQ; q++) {
    constant uint* p = Q + (size_t)(q0 + min(q, nq - 1)) * kHcQ;
    for (int i = sg * 32 + lane; i < 3 * kHcW / 4; i += 64) P[q][i] = uint4(p[4 * i], p[4 * i + 1], p[4 * i + 2], p[4 * i + 3]);
    sum[q] = int(p[3 * kHcW]);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (int j = sg; j < a.blocks; j += 2) {
    const int blk = tg.x + j * ng.x;
    device const uint4* c = (device const uint4*)(code + (size_t)blk * kHcW * 32) + lane;
    uint4 acc[NQ];
    for (int q = 0; q < NQ; q++) acc[q] = 0;
    for (int w = 0; w < kHcW / 4; w += 4) {
      uint4 x[4];
#pragma unroll
      for (int u = 0; u < 4; u++) x[u] = c[(w + u) * 32];
#pragma unroll
      for (int q = 0; q < NQ; q++)
#pragma unroll
        for (int u = 0; u < 4; u++) {
          const uint4 y = x[u] ^ P[q][w + u];  // 1 where the signs agree
          acc[q] += popcount(y & P[q][kHcW / 4 + w + u]) + 2 * popcount(y & P[q][kHcW / 2 + w + u]);
        }
    }
    const int v = blk * 32 + lane;
    const float s = scale[v];
    for (int q = 0; q < NQ; q++) {
      const float f = float(2 * int(acc[q].x + acc[q].y + acc[q].z + acc[q].w) - sum[q]) * s;
      if (f > best[q]) { best[q] = f; at[q] = v; }
    }
  }
  for (int q = 0; q < NQ; q++) { ts[sg][q][lane] = best[q]; ti[sg][q][lane] = at[q]; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (int q = sg; q < nq; q += 2) {
    const bool o = ts[1][q][lane] > ts[0][q][lane];
    float f = ts[o][q][lane];
    int i = ti[o][q][lane];
    for (ushort b = 1; b < fold; b <<= 1) {
      const float of = simd_shuffle_xor(f, b);
      const int oi = simd_shuffle_xor(i, b);
      if (of > f || (of == f && oi < i)) { f = of; i = oi; }
    }
    ti[0][q][lane] = i;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (int c = sg; c < nq * a.keep; c += 2) {
    const int q = c / a.keep, k = c % a.keep, v = ti[0][q][k * fold];
    device const bfloat* x = X + (size_t)(q0 + q) * a.D + lane;
    float s = 0;
    if (HF == 0) {  // rows [V][D] bf16
      device const bfloat* w = (device const bfloat*)W + (size_t)v * a.D + lane;
      for (int d = 0; d < a.D; d += 32) s = fma(float(w[d]), float(x[d]), s);
    } else {        // nc_w8's blocks of 32 outputs x 64 columns: 1 bf16, 3 int8 with a scale byte per 32 columns
      const size_t blk = (size_t)(v >> 5) * 32 * a.D, r = v & 31;
      for (int d = 0; d < a.D; d += 32) {
        const size_t at = blk + (d >> 6) * 2048 + r * 64 + (d & 32) + lane;
        const float z = HF == 1 ? float(((device const bfloat*)W)[at])
                                : float(((device const char*)W)[at]) * nx_hc_wscale(WS[(size_t)(v >> 5) * a.D + (d >> 6) * 64 + ((r & 7) * 2 + ((d >> 5) & 1)) * 4 + (r >> 3)]);
        s = fma(z, float(x[d]), s);
      }
    }
    s = simd_sum(s);
    if (lane == 0) { const size_t o = ((size_t)(q0 + q) * ng.x + tg.x) * a.keep + k; cid[o] = v; csc[o] = s; }
  }
}
#define NX_HCS(NQ, HF) template [[host_name("nx_hc_score_" #NQ "_" #HF)]] kernel void nx_hc_score<NQ, HF>(device const uint*, device const float*, constant uint*, device const bfloat*, device const void*, device int*, device float*, constant NxHc&, device const uchar*, uint2, uint2, uint, uint);
NX_HCS(1, 0) NX_HCS(2, 0) NX_HCS(4, 0) NX_HCS(8, 0) NX_HCS(1, 1) NX_HCS(2, 1) NX_HCS(4, 1) NX_HCS(8, 1) NX_HCS(1, 3) NX_HCS(2, 3) NX_HCS(4, 3) NX_HCS(8, 3)
// the best candidate of each query (lowest id on a tie) and its softmax probability among the candidates. grid n, 256 threads
kernel void nx_hc_pick(device const float* S [[buffer(0)]], device const int* I [[buffer(1)]], device int* out [[buffer(2)]],
                       device float* conf [[buffer(3)]], constant int& C [[buffer(4)]], uint r [[threadgroup_position_in_grid]],
                       uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                       uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float tv[8], ts[8];
  threadgroup int ti[8];
  device const float* s = S + (size_t)r * C;
  device const int* id = I + (size_t)r * C;
  float m = -INFINITY;
  int at = INT_MAX;
  for (int i = tid; i < C; i += 256) if (s[i] > m || (s[i] == m && id[i] < at)) { m = s[i]; at = id[i]; }
  const float mg = simd_max(m);
  at = simd_min(m == mg ? at : INT_MAX);
  if (lane == 0) { tv[sg] = mg; ti[sg] = at; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float best = -INFINITY;
  int bi = INT_MAX;
  for (int g = 0; g < 8; g++) if (tv[g] > best || (tv[g] == best && ti[g] < bi)) { best = tv[g]; bi = ti[g]; }
  float z = 0;
  for (int i = tid; i < C; i += 256) z += fast::exp(s[i] - best);
  z = simd_sum(z);
  if (lane == 0) ts[sg] = z;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid) return;
  z = 0;
  for (int g = 0; g < 8; g++) z += ts[g];
  out[r] = bi == INT_MAX ? 0 : bi;
  conf[r] = 1.f / z;
}
