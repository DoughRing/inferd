// NemoChonk: a cheap output head for the MTP head's drafts (NC_DRAFT_HEAD=1; drafts only, never the output). A draft is a guess that
// the verify step checks, so it need not read the whole 1.6 GB head, which nc_mv16 reads once for every 8 rows. A copy with one
// bit a weight (101 MB) ranks the vocabulary, and the real rows re-score the best of each bucket: 1,024 candidates for up to 8
// drafts a pass, 256 above. Rows (less their mean row, which shifts every score alike) and hidden states first go through one
// rotation, random signs and a Walsh-Hadamard transform over blocks of 1,024: it spreads every row evenly, so that its signs keep
// the same share of it. The estimate is RaBitQ's (Gao and Long, 2024). D = 3072, V a multiple of 8,192.
#include <metal_stdlib>
using namespace metal;

constant constexpr int kHcW = 96;            // code words a row: 3072 dims / 32
constant constexpr int kHcQ = 3 * kHcW + 1;  // words a query: signs (inverted), two magnitude planes, the magnitudes' sum
struct NcHc { int n, V, D, keep, blocks, blk; };  // queries, rows, dims, rows a threadgroup re-scores for a query, 32-row blocks it scans; the head: 0 in rows, 1 in nc_blk.metal's blocks, 2 in its 8-bit ones

inline float nc_hc_flip(uint i) {
  uint h = i * 2654435761u;
  h ^= h >> 15; h *= 0x85ebca6bu; h ^= h >> 13;
  return (h & 1) ? -1.f : 1.f;
}
// 1024 numbers, number j * 32 + lane in S[j]
inline void nc_hc_wht(thread float* S, uint lane) {
  for (int b = 16; b; b >>= 1)
    for (int j = 0; j < 32; j++)
      if (!(j & b)) { const float x = S[j], y = S[j | b]; S[j] = x + y; S[j | b] = x - y; }
  for (ushort b = 1; b < 32; b <<= 1)
    for (int j = 0; j < 32; j++) { const float o = simd_shuffle_xor(S[j], b); S[j] = (lane & b) ? o - S[j] : S[j] + o; }
}
inline uint nc_hc_bits(bool x) { return uint((simd_vote::vote_t)simd_ballot(x)); }

// at load: the mean of every 16th head row. grid D, 32 threads
kernel void nc_hc_mean(device const bfloat* W [[buffer(0)]], device float* mean [[buffer(1)]], constant int& V [[buffer(2)]],
                       uint d [[thread_position_in_grid]]) {
  float s = 0;
  int n = 0;
  for (int v = 0; v < V; v += 16, n++) s += float(W[(size_t)v * 3072 + d]);
  mean[d] = s / n;
}
// at load: code [V / 32][24][32 rows][4 words], scale [V] = |row|^2 / sum |row|. grid V, 96 threads (a SIMD group a block)
kernel void nc_hc_build(device const bfloat* W [[buffer(0)]], device const float* mean [[buffer(1)]], device uint* code [[buffer(2)]],
                        device float* scale [[buffer(3)]], uint v [[threadgroup_position_in_grid]],
                        uint b [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float ta[3], ts[3];
  device const bfloat* w = W + (size_t)v * 3072;
  float S[32];
  for (int j = 0; j < 32; j++) { const uint d = b * 1024 + j * 32 + lane; S[j] = (float(w[d]) - mean[d]) * nc_hc_flip(d); }
  nc_hc_wht(S, lane);
  float a = 0, s = 0;
  device uint* c = code + ((size_t)(v / 32) * kHcW + b * 32) * 32 + (v % 32) * 4;
  for (int j = 0; j < 32; j++) {
    a += abs(S[j]); s += S[j] * S[j];
    const uint word = nc_hc_bits(S[j] >= 0);
    if (lane == 0) c[(j / 4) * 128 + j % 4] = word;
  }
  a = simd_sum(a); s = simd_sum(s);
  if (lane == 0) { ta[b] = a; ts[b] = s; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (b == 0 && lane == 0) { const float A = ta[0] + ta[1] + ta[2]; scale[v] = A > 0 ? (ts[0] + ts[1] + ts[2]) / A : 0.f; }
}
// hidden states X [n][3072] -> Q [n][kHcQ], magnitudes 0..3. grid n, 96 threads
kernel void nc_hc_query(device const bfloat* X [[buffer(0)]], device uint* Q [[buffer(1)]], uint r [[threadgroup_position_in_grid]],
                        uint b [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float ta[3];
  threadgroup int tm[3];
  device const bfloat* x = X + (size_t)r * 3072;
  device uint* q = Q + (size_t)r * kHcQ;
  float S[32];
  for (int j = 0; j < 32; j++) { const uint d = b * 1024 + j * 32 + lane; S[j] = float(x[d]) * nc_hc_flip(d); }
  nc_hc_wht(S, lane);
  float a = 0;
  for (int j = 0; j < 32; j++) a += abs(S[j]);
  a = simd_sum(a);
  if (lane == 0) ta[b] = a;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float inv = 3072.f / max((ta[0] + ta[1] + ta[2]) * (1.2533f * 0.65f), 1e-20f);  // the best step for 7 levels of a normal
  int sum = 0;
  for (int j = 0; j < 32; j++) {
    const int m = min(3, int(rint(abs(S[j]) * inv)));
    const uint s = nc_hc_bits(S[j] < 0), h0 = nc_hc_bits(m & 1), h1 = nc_hc_bits(m & 2);
    if (lane == 0) { q[b * 32 + j] = s; q[kHcW + b * 32 + j] = h0; q[2 * kHcW + b * 32 + j] = h1; }
    sum += m;
  }
  sum = simd_sum(sum);
  if (lane == 0) tm[b] = sum;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (b == 0 && lane == 0) q[3 * kHcW] = tm[0] + tm[1] + tm[2];
}
// candidates of NQ queries at a time: a lane scans every (threadgroups)th block's row, and the best of `32 / keep` lanes are re-scored
// with the real head row. out [n][groups * keep]. grid (groups, ceil(n / NQ)), 64 threads
template <int NQ>
kernel void nc_hc_score(device const uint* code [[buffer(0)]], device const float* scale [[buffer(1)]], constant uint* Q [[buffer(2)]],
                        device const bfloat* X [[buffer(3)]], device const bfloat* W [[buffer(4)]], device int* cid [[buffer(5)]],
                        device float* csc [[buffer(6)]], constant NcHc& a [[buffer(7)]], uint2 tg [[threadgroup_position_in_grid]],
                        uint2 ng [[threadgroups_per_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                        uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float ts[2][NQ][32];
  threadgroup int ti[2][NQ][32];
  threadgroup uint4 P[NQ][3 * kHcW / 4];
  const int q0 = tg.y * NQ, nq = min(NQ, a.n - q0), fold = 32 / a.keep;
  float best[NQ];
  int at[NQ], sum[NQ];
  for (int q = 0; q < NQ; q++) {
    best[q] = -INFINITY; at[q] = 0;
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
    device const bfloat* w = W + (a.blk ? (size_t)(v / 32) * 32 * a.D + v % 32 * 64 : (size_t)v * a.D) + lane;
    device const uchar* w8 = (device const uchar*)W + (size_t)(v / 32) * (a.D / 64) * 2112;
    float s = 0;
    if (a.blk == 2) for (int d = 0; d < a.D; d += 32) {
      device const uchar* b = w8 + d / 64 * 2112;
      const float q = as_type<half>(ushort(b[2048 + (v % 8 * 2 + d / 32 % 2) * 4 + v / 8 % 4] << 7)) * 0x1p-16f;
      s = fma(q * as_type<char>(b[v % 32 * 64 + d % 64 + lane]), float(x[d]), s);
    } else for (int d = 0; d < a.D; d += 32) s = fma(float(w[a.blk ? d / 64 * 2048 + d % 64 : d]), float(x[d]), s);
    s = simd_sum(s);
    if (lane == 0) { const size_t o = ((size_t)(q0 + q) * ng.x + tg.x) * a.keep + k; cid[o] = v; csc[o] = s; }
  }
}
#define NC_HCS(NQ) template [[host_name("nc_hc_score_" #NQ)]] kernel void nc_hc_score<NQ>(device const uint*, device const float*, constant uint*, device const bfloat*, device const bfloat*, device int*, device float*, constant NcHc&, uint2, uint2, uint, uint);
NC_HCS(1) NC_HCS(2) NC_HCS(4) NC_HCS(8)
// the best candidate of each query (lowest id on a tie) and its softmax probability among the candidates. grid n, 256 threads
kernel void nc_hc_pick(device const float* S [[buffer(0)]], device const int* I [[buffer(1)]], device int* out [[buffer(2)]],
                       device float* prob [[buffer(3)]], constant int& C [[buffer(4)]], uint r [[threadgroup_position_in_grid]],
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
  prob[r] = 1.f / z;
}
