// Decode-step kernels for NemoChonk on the Mac (Mac Studio M5 Ultra, 64 GPU cores, 256 GB, 24 Dec 2026). Same checkpoint bytes and fp32 sums as
// nemochonk.metal, in another order (a D16-style reorder: check with KL, not bytes).
//
// Why: at 64 decode rows a routed expert gets 1-2 rows, but the sorted path multiplies 32-row tiles on the matrix units,
// and the per-pair GEMV decodes each 4-bit weight with a branch and a multiply, once per row. Here:
//  - two 4-bit weights decode with four 32-bit integer operations: the e2m1 bits are placed in a half's exponent and
//    mantissa (value x 2^-14; the 2^14 goes into the block scale's exponent);
//  - the second matrix is stored by column, so columns whose squared-ReLU activation is zero are never read.
struct NxExp { int R, K; float clamp; };  // expert pairs, picks a row

// the 8 weights of a word, in k order, x 2^-14
inline void nx_nib8(uint w, thread float4& lo, thread float4& hi) {
  const uint t1 = w >> 4, t2 = w >> 8, t3 = w >> 12;
  const half2 a = as_type<half2>(((w & 0x00070007u) << 9) | ((w & 0x00080008u) << 12));
  const half2 b = as_type<half2>(((t1 & 0x00070007u) << 9) | ((t1 & 0x00080008u) << 12));
  const half2 c = as_type<half2>(((t2 & 0x00070007u) << 9) | ((t2 & 0x00080008u) << 12));
  const half2 d = as_type<half2>(((t3 & 0x00070007u) << 9) | ((t3 & 0x00080008u) << 12));
  lo = float4(a.x, b.x, c.x, d.x);
  hi = float4(a.y, b.y, c.y, d.y);
}
inline float nx_scale(uchar s) { return as_type<float>((uint(s) + 14u) << 23); }  // e8m0 2^(s - 127), x 2^14
inline bfloat nx_act(float h, float clamp) {  // nc_relu2_r on the bf16-rounded sum
  float v = clamp * precise::tanh(float(bfloat(h)) / clamp);
  v = max(float(bfloat(v)), 0.f);
  return bfloat(v * v);
}

// ---- W2 by column: w2t [E][4096][96] uint (column k: 768 nibbles, output n in nibble n), s2t [E][128][768] u8.
// grid (4096 columns, E), 96 threads a column
kernel void nx_w2_transpose(device const uchar* w [[buffer(0)]], device uint* wt [[buffer(1)]],
                            uint3 id [[thread_position_in_grid]]) {
  const uint q = id.x, k = id.y, e = id.z;  // word q holds outputs 8q .. 8q + 7
  device const uchar* we = w + (size_t)e * 768 * 2048 + k / 2;
  uint v = 0;
  for (uint i = 0; i < 8; i++) v |= uint((we[(size_t)(8 * q + i) * 2048] >> ((k & 1) * 4)) & 15) << (4 * i);
  wt[((size_t)e * 4096 + k) * 96 + q] = v;
}
kernel void nx_s2_transpose(device const uchar* s [[buffer(0)]], device uchar* st [[buffer(1)]], uint3 id [[thread_position_in_grid]]) {
  const uint n = id.x, b = id.y, e = id.z;
  st[((size_t)e * 128 + b) * 768 + n] = s[((size_t)e * 768 + n) * 128 + b];
}

// ---- expert half 1: h[r] = act(W1[e] x), pairs in expert order (r = sorted position). M rows of one expert share a
// weight read: grp [g] = {expert, first sorted pair, rows}. grid (64, groups), 256 threads: 8 outputs a simdgroup.
template <int M>
kernel void nx_w1(device const uint* w [[buffer(0)]], device const uchar* s [[buffer(1)]], device const bfloat* x [[buffer(2)]],
                  device const int* perm [[buffer(3)]], device const int4* grp [[buffer(4)]], device bfloat* y [[buffer(5)]],
                  constant NxExp& a [[buffer(6)]], uint2 tg [[threadgroup_position_in_grid]],
                  uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  const int4 g = grp[tg.y];
  const int n0 = (tg.x * 8 + sg) * 8;
  device const uint* wr = w + (size_t)g.x * (4096 * 96) + n0 * 96 + lane;
  device const uchar* sr = s + (size_t)g.x * (4096 * 24) + n0 * 24 + lane / 4;
  device const bfloat* xr[M];
  for (int j = 0; j < M; j++) xr[j] = x + (size_t)(perm[g.y + min(j, g.z - 1)] / a.K) * 768 + lane * 8;
  float acc[M][8];
  for (int j = 0; j < M; j++) for (int i = 0; i < 8; i++) acc[j][i] = 0;
  for (int c = 0; c < 3; c++) {
    float4 x0[M], x1[M];
    for (int j = 0; j < M; j++) {
      x0[j] = float4(*(device const bfloat4*)(xr[j] + c * 256));
      x1[j] = float4(*(device const bfloat4*)(xr[j] + c * 256 + 4));
    }
    for (int i = 0; i < 8; i++) {
      float4 lo, hi;
      nx_nib8(wr[i * 96 + c * 32], lo, hi);
      const float sc = nx_scale(sr[i * 24 + c * 8]);
      for (int j = 0; j < M; j++) acc[j][i] = fma(sc, dot(lo, x0[j]) + dot(hi, x1[j]), acc[j][i]);
    }
  }
  for (int j = 0; j < M; j++) {
    if (j >= g.z) break;
    for (int i = 0; i < 8; i++) {
      const float v = simd_sum(acc[j][i]);
      if (lane == 0) y[(size_t)(g.y + j) * 4096 + n0 + i] = nx_act(v, a.clamp);
    }
  }
}
template [[host_name("nx_w1_m1")]] kernel void nx_w1<1>(device const uint*, device const uchar*, device const bfloat*, device const int*, device const int4*, device bfloat*, constant NxExp&, uint2, uint, uint);
template [[host_name("nx_w1_m2")]] kernel void nx_w1<2>(device const uint*, device const uchar*, device const bfloat*, device const int*, device const int4*, device bfloat*, constant NxExp&, uint2, uint, uint);
template [[host_name("nx_w1_m4")]] kernel void nx_w1<4>(device const uint*, device const uchar*, device const bfloat*, device const int*, device const int4*, device bfloat*, constant NxExp&, uint2, uint, uint);
template [[host_name("nx_w1_m8")]] kernel void nx_w1<8>(device const uint*, device const uchar*, device const bfloat*, device const int*, device const int4*, device bfloat*, constant NxExp&, uint2, uint, uint);

// ---- expert half 2, by column, zeros skipped: y[r] = sum over active k of h[r][k] W2[e][:, k]. One threadgroup a pair,
// 8 simdgroups x 16 blocks of 32 columns; a lane holds 24 of the 768 outputs. grid (R), 256 threads.
kernel void nx_w2s(device const uint* wt [[buffer(0)]], device const uchar* st [[buffer(1)]], device const bfloat* h [[buffer(2)]],
                   device const int* pe [[buffer(3)]], device bfloat* y [[buffer(4)]], uint r [[threadgroup_position_in_grid]],
                   uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                   uint tid [[thread_index_in_threadgroup]]) {
  threadgroup float part[8 * 768];
  const size_t e = pe[r];
  device const uint* we = wt + e * (4096 * 96) + lane;
  device const uchar* se = st + e * (128 * 768) + lane * 8;
  device const bfloat* hr = h + (size_t)r * 4096;
  float4 acc[6];
  for (int i = 0; i < 6; i++) acc[i] = 0;
  for (uint b = sg * 16; b < sg * 16 + 16; b++) {
    const float hv = float(hr[b * 32 + lane]);
    uint m = uint(ulong(simd_vote::vote_t(simd_ballot(hv != 0.f))));
    if (!m) continue;
    float4 blk[6];
    for (int i = 0; i < 6; i++) blk[i] = 0;
    while (m) {
      const uint k = ctz(m);
      m &= m - 1;
      const float v = simd_shuffle(hv, ushort(k));
      device const uint* wc = we + (b * 32 + k) * 96;
      for (int j = 0; j < 3; j++) {
        float4 lo, hi;
        nx_nib8(wc[j * 32], lo, hi);
        blk[2 * j] = fma(float4(v), lo, blk[2 * j]);
        blk[2 * j + 1] = fma(float4(v), hi, blk[2 * j + 1]);
      }
    }
    device const uchar* sb = se + b * 768;
    for (int j = 0; j < 3; j++) {
      const uint4 s0 = uint4(*(device const packed_uchar4*)(sb + j * 256)), s1 = uint4(*(device const packed_uchar4*)(sb + j * 256 + 4));
      acc[2 * j] = fma(blk[2 * j], as_type<float4>((s0 + 14u) << 23), acc[2 * j]);
      acc[2 * j + 1] = fma(blk[2 * j + 1], as_type<float4>((s1 + 14u) << 23), acc[2 * j + 1]);
    }
  }
  for (int j = 0; j < 3; j++) {
    *(threadgroup float4*)(part + sg * 768 + j * 256 + lane * 8) = acc[2 * j];
    *(threadgroup float4*)(part + sg * 768 + j * 256 + lane * 8 + 4) = acc[2 * j + 1];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint n = tid; n < 768; n += 256) {
    float v = 0;
    for (int q = 0; q < 8; q++) v += part[q * 768 + n];
    y[(size_t)r * 768 + n] = bfloat(v);
  }
}

// ---- the output head and the router: C[M][N] (f32) = A[M][K] W[N][K]^T, both bf16, on the matrix units with fp32 sums;
// the weights are read once for all M rows. grid (ceil(M / BM), ceil(N / BN)), 4 simdgroups.
struct NxMm { int M, N, K; };
template <int BM, int BN>
kernel void nx_mm_f32(device bfloat* A [[buffer(0)]], device bfloat* W [[buffer(1)]], device float* C [[buffer(2)]],
                      constant NxMm& p [[buffer(3)]], uint2 tg [[threadgroup_position_in_grid]]) {
  using T2 = dextents<int32_t, 2>;
  using namespace mpp::tensor_ops;
  tensor<device bfloat, T2, tensor_inline> a(A, T2(p.K, p.M)), w(W, T2(p.K, p.N));
  tensor<device float, T2, tensor_inline> c(C, T2(p.N, p.M));
  constexpr auto d = matmul2d_descriptor(BM, BN, static_cast<int>(dynamic_extent), false, true, false);
  matmul2d<d, execution_simdgroups<4>> op;
  auto sa = a.slice(0, tg.x * BM);
  auto sw = w.slice(0, tg.y * BN);
  auto sc = c.slice(tg.y * BN, tg.x * BM);
  op.run(sa, sw, sc);
}
#define NX_MM(BM, BN) template [[host_name("nx_mm_f32_" #BM "_" #BN)]] kernel void nx_mm_f32<BM, BN>(device bfloat*, device bfloat*, device float*, constant NxMm&, uint2);
NX_MM(16, 64) NX_MM(32, 64) NX_MM(64, 32) NX_MM(64, 64) NX_MM(64, 128) NX_MM(128, 64)
// the same product stored as bf16 (rounded once from the fp32 sums): the dense projections of steps over 8 rows.
// MODE 0: the op writes bf16 itself; 1: fp32 cooperative result, rounded here.
template <int BM, int BN, int MODE>
kernel void nx_mm_b16(device bfloat* A [[buffer(0)]], device bfloat* W [[buffer(1)]], device bfloat* C [[buffer(2)]],
                      constant NxMm& p [[buffer(3)]], uint2 tg [[threadgroup_position_in_grid]]) {
  using T2 = dextents<int32_t, 2>;
  using namespace mpp::tensor_ops;
  tensor<device bfloat, T2, tensor_inline> a(A, T2(p.K, p.M)), w(W, T2(p.K, p.N));
  constexpr auto d = matmul2d_descriptor(BM, BN, static_cast<int>(dynamic_extent), false, true, false);
  matmul2d<d, execution_simdgroups<4>> op;
  auto sa = a.slice(0, tg.x * BM);
  auto sw = w.slice(0, tg.y * BN);
  if (MODE == 0) {
    tensor<device bfloat, T2, tensor_inline> c(C, T2(p.N, p.M));
    auto sc = c.slice(tg.y * BN, tg.x * BM);
    op.run(sa, sw, sc);
  } else {
    auto ct = op.template get_destination_cooperative_tensor<decltype(sa), decltype(sw), float>();
    op.run(sa, sw, ct);
    const int m0 = tg.x * BM, n0 = tg.y * BN;
    for (uint16_t i = 0; i < ct.get_capacity(); i++) {
      const auto ix = ct.get_multidimensional_index(i);
      const int n = n0 + int(ix[0]), m = m0 + int(ix[1]);
      if (n < p.N && m < p.M) C[(size_t)m * p.N + n] = bfloat(float(ct[i]));
    }
  }
}
#define NX_MB(BM, BN, MODE) template [[host_name("nx_mm_b16_" #BM "_" #BN "_" #MODE)]] kernel void nx_mm_b16<BM, BN, MODE>(device bfloat*, device bfloat*, device bfloat*, constant NxMm&, uint2);
NX_MB(16, 64, 0) NX_MB(32, 64, 0) NX_MB(64, 64, 0) NX_MB(64, 128, 0) NX_MB(128, 64, 0)
NX_MB(16, 64, 1) NX_MB(32, 64, 1) NX_MB(64, 64, 1) NX_MB(64, 128, 1) NX_MB(128, 64, 1)

// ---- expert half 1 on the matrix units, with the checkpoint's own 4-bit codes as a native e2m1 tensor (no decoding in
// the shader). The pattern of ds_mm8 (dsv41_mma.metal): per block of 32 columns the unit gives fp32 partial sums, and
// each output's e8m0 scale is applied to them. The unit takes half x e2m1: xs holds the latent rows as half in sorted
// pair order (exact for |x| in 2^-14 .. 65504). grp [g] = {expert, first sorted pair, rows <= TM}; rows past g.z are
// computed and dropped (xs is padded). grid (4096 / TN, groups), 32 x KSG threads.
kernel void nx_gather_h(device const bfloat* x [[buffer(0)]], device const int* perm [[buffer(1)]], device half* xs [[buffer(2)]],
                        constant NxExp& a [[buffer(3)]], uint2 id [[thread_position_in_grid]]) {
  xs[(size_t)id.y * 768 + id.x] = half(float(x[(size_t)(perm[id.y] / a.K) * 768 + id.x]));
}
template <int TM, int TN, int KSG, typename O = bfloat>
kernel void nx_w1_nax(device half* xs [[buffer(0)]], device uchar* w [[buffer(1)]], device const uchar* s [[buffer(2)]],
                      device const int4* grp [[buffer(3)]], device O* y [[buffer(4)]], constant NxExp& a [[buffer(5)]],
                      uint2 tg [[threadgroup_position_in_grid]]) {
  using T2 = dextents<int32_t, 2>;
  using namespace mpp::tensor_ops;
  const int4 g = grp[tg.y];
  const int n0 = tg.x * TN;
  tensor<device half, T2, tensor_inline> tx(xs + (size_t)g.y * 768, T2(768, TM));
  tensor<device metal_fp4_e2m1_format, T2, tensor_inline> tw(w + ((size_t)g.x * 4096 + n0) * 384, T2(768, TN));
  device const uchar* sr = s + ((size_t)g.x * 4096 + n0) * 24;
  constexpr auto d = matmul2d_descriptor(TM, TN, 32, false, true, false);
  matmul2d<d, execution_simdgroups<KSG>> op;
  auto part = op.template get_destination_cooperative_tensor<decltype(tx.slice(0, 0)), decltype(tw.slice(0, 0)), float>();
  auto acc = op.template get_destination_cooperative_tensor<decltype(tx.slice(0, 0)), decltype(tw.slice(0, 0)), float>();
  const uint16_t cap = acc.get_capacity();
  for (uint16_t i = 0; i < cap; i++) acc[i] = 0;
  for (int b = 0; b < 24; b++) {
    auto sx = tx.slice(b * 32, 0);
    auto sw = tw.slice(b * 32, 0);
    op.run(sx, sw, part);
    for (uint16_t i = 0; i < cap; i++) {
      const int n = acc.get_multidimensional_index(i)[0];
      acc[i] = fma(part[i], as_type<float>(uint(sr[n * 24 + b]) << 23), acc[i]);
    }
  }
  for (uint16_t i = 0; i < cap; i++) {
    const auto ix = acc.get_multidimensional_index(i);
    if (acc.is_valid_element(i) && int(ix[1]) < g.z) y[(size_t)(g.y + int(ix[1])) * 4096 + n0 + int(ix[0])] = O(float(nx_act(acc[i], a.clamp)));
  }
}
#define NX_W1N(TM, TN, KSG) template [[host_name("nx_w1_nax_" #TM "_" #TN "_" #KSG)]] kernel void nx_w1_nax<TM, TN, KSG>(device half*, device uchar*, device const uchar*, device const int4*, device bfloat*, constant NxExp&, uint2);
NX_W1N(8, 32, 1) NX_W1N(8, 64, 1) NX_W1N(8, 64, 2) NX_W1N(16, 32, 1) NX_W1N(16, 64, 2) NX_W1N(16, 64, 4) NX_W1N(16, 128, 4) NX_W1N(32, 64, 4)

// ---- plan for half 1: groups of up to `cap` pairs of one expert, from moe_sort's offsets. grp [g] = {expert, first sorted
// pair, rows, 0}; args = the indirect grid {tiles, groups, 1}; pe [r] = expert of sorted pair r. One group of 512 threads.
struct NxPlan { int R, E, cap, tiles; };
kernel void nx_groups(device const int* off [[buffer(0)]], device int* pe [[buffer(1)]], device int4* grp [[buffer(2)]],
                      device uint* args [[buffer(3)]], constant NxPlan& a [[buffer(4)]], uint tid [[thread_index_in_threadgroup]],
                      uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup int tot[16];
  const int e = tid, r0 = off[e], r1 = e + 1 < a.E ? off[e + 1] : a.R, n = r1 - r0, k = (n + a.cap - 1) / a.cap;
  int g0 = simd_prefix_exclusive_sum(k);
  const int sm = simd_sum(k);
  if (lane == 0) tot[sg] = sm;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  int all = 0;
  for (uint q = 0; q < 16; q++) { if (q < sg) g0 += tot[q]; all += tot[q]; }
  for (int q = 0; q < k; q++) grp[g0 + q] = int4(e, r0 + q * a.cap, min(a.cap, n - q * a.cap), 0);
  for (int r = r0; r < r1; r++) pe[r] = e;
  if (tid == 0) { args[0] = a.tiles; args[1] = all; args[2] = 1; args[3] = a.tiles * 768 / 4096; args[4] = all; args[5] = 1; }  // halves 1 and 2
}
// ---- half 2 by row (few pairs: one read of the whole matrix is cheaper than one threadgroup a pair):
// y[r][n] = sum_k h[r][k] W2[e][n][k]. grid (24, R), 256 threads: 4 outputs a simdgroup.
kernel void nx_w2r(device const uint* w [[buffer(0)]], device const uchar* s [[buffer(1)]], device const bfloat* h [[buffer(2)]],
                   device const int* pe [[buffer(3)]], device bfloat* y [[buffer(4)]], uint2 tg [[threadgroup_position_in_grid]],
                   uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  const size_t e = pe[tg.y];
  const int n0 = (tg.x * 8 + sg) * 4;
  device const uint* wr = w + e * (768 * 512) + n0 * 512 + lane;
  device const uchar* sr = s + e * (768 * 128) + n0 * 128 + lane / 4;
  device const bfloat* hr = h + (size_t)tg.y * 4096 + lane * 8;
  float4 acc = 0;
  for (int c = 0; c < 16; c++) {
    const float4 x0 = float4(*(device const bfloat4*)(hr + c * 256)), x1 = float4(*(device const bfloat4*)(hr + c * 256 + 4));
    for (int i = 0; i < 4; i++) {
      float4 lo, hi;
      nx_nib8(wr[i * 512 + c * 32], lo, hi);
      acc[i] = fma(nx_scale(sr[i * 128 + c * 8]), dot(lo, x0) + dot(hi, x1), acc[i]);
    }
  }
  acc = simd_sum(acc);
  if (lane == 0) for (int i = 0; i < 4; i++) y[(size_t)tg.y * 768 + n0 + i] = bfloat(acc[i]);
}

// ---- the GDP mixer of a decode / verify step in one kernel (was: conv, conv state, prep, scan, output: five dependent
// dispatches a layer). One threadgroup a head and sequence, up to a few rows each; the arithmetic of nc_conv, nc_gdp_prep,
// nc_gdp_scan and nc_gdp_out, with the l2 norms applied as factors instead of stored. NH = 3, dk = 128, dv = 64.
// tape: the state and conv tail after every row, as nc_gdp_scan / nc_conv_tape write them. grid (H, S), 256 threads.
kernel void nx_gdp_step(device const bfloat* P [[buffer(0)]], device float* cst [[buffer(1)]], device const float* cw [[buffer(2)]],
                        device const float* alog [[buffer(3)]], device const float* dtb [[buffer(4)]], device float* state [[buffer(5)]],
                        device const bfloat* on [[buffer(6)]], device bfloat* Y [[buffer(7)]], constant NcGdp& a [[buffer(8)]],
                        device const int4* sq [[buffer(9)]], device float* tape [[buffer(10)]], device float* tapec [[buffer(11)]],
                        uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                        uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
  constexpr int NH = 3, dk = 128, dv = 64, CH = dk + NH * dk + NH * dv;
  threadgroup float tc[CH], r0[8], r1[8];
  const int h = tg.x, H = a.H, i = tid / 4, c = tid % 4;
  const int C = H * dk + H * NH * dk + H * NH * dv, qo = h * dk, ko = H * dk + h * NH * dk, vo = H * dk + H * NH * dk + h * NH * dv;
  const int4 q = sq[tg.y];
  device float* cs = cst + (size_t)q.z * 3 * C;
  device float* st = state + (((size_t)q.z * H + h) * dv + i) * dk + c * 32;
  float S[32];
  for (int j = 0; j < 32; j++) S[j] = st[j];
  for (int t = q.x; t < q.x + q.y; t++) {
    const int loc = t - q.x;
    device const bfloat* p = P + (size_t)t * a.ld;
    for (int j = tid; j < CH; j += 256) {
      const int ch = j < dk ? qo + j : j < dk + NH * dk ? ko + j - dk : vo + j - dk - NH * dk;
      float acc = 0;
      for (int u = 0; u < 4; u++) {
        const int tl = loc - 3 + u;
        const float x = tl >= 0 ? float(P[(size_t)(t - 3 + u) * a.ld + ch]) : cs[(3 + tl) * C + ch];
        acc = fma(cw[ch * 4 + u], x, acc);
      }
      tc[j] = silu(acc);
      if (a.tape) for (int u = 0; u < 3; u++) {
        const int m = loc + 1 + u;
        tapec[((size_t)t * 3 + u) * C + ch] = m < 3 ? cs[m * C + ch] : float(P[(size_t)(q.x + m - 3) * a.ld + ch]);
      }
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
    for (int j = 0; j < 32; j++) S[j] *= decay;
    for (int u = 0; u < NH; u++) {
      threadgroup const float* k = tc + dk + u * dk + c * 32;
      float kv = 0;
      for (int j = 0; j < 32; j++) kv = fma(S[j], k[j], kv);
      kv += simd_shuffle_xor(kv, 1);
      kv += simd_shuffle_xor(kv, 2);
      const float delta = (tc[dk + NH * dk + u * dv + i] - kv * rk[u]) * sigm(float(p[a.boff + h * NH + u])) * rk[u];
      for (int j = 0; j < 32; j++) S[j] = fma(delta, k[j], S[j]);
    }
    threadgroup const float* qq = tc + c * 32;
    float o = 0;
    for (int j = 0; j < 32; j++) o = fma(S[j], qq[j], o);
    o += simd_shuffle_xor(o, 1);
    o += simd_shuffle_xor(o, 2);
    const float y = o * rq * silu(float(p[a.zoff + h * dv + i]));
    const float ys = simd_sum(c == 0 ? y * y : 0.f);
    threadgroup_barrier(mem_flags::mem_threadgroup);  // tc is rewritten by the next row
    if (lane == 0) r0[sg] = ys;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float ss = 0;
    for (int u = 0; u < 8; u++) ss += r0[u];
    if (c == 0) Y[((size_t)t * H + h) * dv + i] = bfloat(float(on[h * dv + i]) * (y * precise::rsqrt(ss / dv + a.eps)));
    if (a.tape) {
      device float* tp = tape + ((((size_t)t * H + h) * dv + i) * dk + c * 32);
      for (int j = 0; j < 32; j++) tp[j] = S[j];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  for (int j = 0; j < 32; j++) st[j] = S[j];
  for (int j = tid; j < CH; j += 256) {
    const int ch = j < dk ? qo + j : j < dk + NH * dk ? ko + j - dk : vo + j - dk - NH * dk;
    float n[3];
    for (int u = 0; u < 3; u++) { const int m = q.y + u; n[u] = m < 3 ? cs[m * C + ch] : float(P[(size_t)(q.x + m - 3) * a.ld + ch]); }
    for (int u = 0; u < 3; u++) cs[u * C + ch] = n[u];
  }
}

// ---- small steps: half 1 per pair straight from the router's picks (no sort, no plan). grid (64, R), 256 threads
kernel void nx_w1_p(device const uint* w [[buffer(0)]], device const uchar* s [[buffer(1)]], device const bfloat* x [[buffer(2)]],
                    device const int* idx [[buffer(3)]], device bfloat* y [[buffer(4)]], constant NxExp& a [[buffer(5)]],
                    uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                    uint lane [[thread_index_in_simdgroup]]) {
  const size_t e = idx[tg.y];
  const int n0 = (tg.x * 8 + sg) * 8;
  device const uint* wr = w + e * (4096 * 96) + n0 * 96 + lane;
  device const uchar* sr = s + e * (4096 * 24) + n0 * 24 + lane / 4;
  device const bfloat* xr = x + (size_t)(tg.y / a.K) * 768 + lane * 8;
  float4 acc0 = 0, acc1 = 0;
  for (int c = 0; c < 3; c++) {
    const float4 x0 = float4(*(device const bfloat4*)(xr + c * 256)), x1 = float4(*(device const bfloat4*)(xr + c * 256 + 4));
    for (int i = 0; i < 4; i++) {
      float4 lo, hi;
      nx_nib8(wr[i * 96 + c * 32], lo, hi);
      acc0[i] = fma(nx_scale(sr[i * 24 + c * 8]), dot(lo, x0) + dot(hi, x1), acc0[i]);
      nx_nib8(wr[(i + 4) * 96 + c * 32], lo, hi);
      acc1[i] = fma(nx_scale(sr[(i + 4) * 24 + c * 8]), dot(lo, x0) + dot(hi, x1), acc1[i]);
    }
  }
  acc0 = simd_sum(acc0);
  acc1 = simd_sum(acc1);
  if (lane < 8) y[(size_t)tg.y * 4096 + n0 + lane] = nx_act(lane < 4 ? acc0[lane] : acc1[lane - 4], a.clamp);
}
// ---- the shared expert's / dense FFN's first matrix with its activation (nc_mv16, then nc_relu2_f): R rows a threadgroup
struct NxMvA { int M, N, K; float clamp; };
template <int R>
kernel void nx_mv_act(device const bfloat* A [[buffer(0)]], device const bfloat* W [[buffer(1)]], device bfloat* C [[buffer(2)]],
                      constant NxMvA& p [[buffer(3)]], uint2 tg [[threadgroup_position_in_grid]],
                      uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  const int n = tg.y * 8 + sg, m0 = tg.x * R;
  if (n >= p.N) return;
  device const bfloat* w = W + (size_t)n * p.K;
  float acc[R];
  for (int i = 0; i < R; i++) acc[i] = 0;
  for (int k = lane * 8; k < p.K; k += 256) {
    const float4 w0 = float4(*(device const bfloat4*)(w + k)), w1 = float4(*(device const bfloat4*)(w + k + 4));
    for (int i = 0; i < R; i++) {
      if (m0 + i >= p.M) break;
      device const bfloat* x = A + (size_t)(m0 + i) * p.K + k;
      acc[i] += dot(w0, float4(*(device const bfloat4*)x)) + dot(w1, float4(*(device const bfloat4*)(x + 4)));
    }
  }
  for (int i = 0; i < R; i++) {
    if (m0 + i >= p.M) break;
    const float v = simd_sum(acc[i]);
    if (lane != 0) continue;
    const float r = max(p.clamp * precise::tanh(float(bfloat(v)) / p.clamp), 0.f);
    C[(size_t)(m0 + i) * p.N + n] = bfloat(r * r);
  }
}
template [[host_name("nx_mv_act_4")]] kernel void nx_mv_act<4>(device const bfloat*, device const bfloat*, device bfloat*, constant NxMvA&, uint2, uint, uint);
template [[host_name("nx_mv_act_8")]] kernel void nx_mv_act<8>(device const bfloat*, device const bfloat*, device bfloat*, constant NxMvA&, uint2, uint, uint);
// the same first matrix with its activation for more than 8 rows, on the matrix units
template <int BM, int BN>
kernel void nx_mm_act(device bfloat* A [[buffer(0)]], device bfloat* W [[buffer(1)]], device bfloat* C [[buffer(2)]],
                      constant NxMvA& p [[buffer(3)]], uint2 tg [[threadgroup_position_in_grid]]) {
  using T2 = dextents<int32_t, 2>;
  using namespace mpp::tensor_ops;
  tensor<device bfloat, T2, tensor_inline> a(A, T2(p.K, p.M)), w(W, T2(p.K, p.N));
  constexpr auto d = matmul2d_descriptor(BM, BN, static_cast<int>(dynamic_extent), false, true, false);
  matmul2d<d, execution_simdgroups<4>> op;
  auto sa = a.slice(0, tg.x * BM);
  auto sw = w.slice(0, tg.y * BN);
  auto ct = op.template get_destination_cooperative_tensor<decltype(sa), decltype(sw), float>();
  op.run(sa, sw, ct);
  const int m0 = tg.x * BM, n0 = tg.y * BN;
  for (uint16_t i = 0; i < ct.get_capacity(); i++) {
    if (!ct.is_valid_element(i)) continue;
    const auto ix = ct.get_multidimensional_index(i);
    const int n = n0 + int(ix[0]), m = m0 + int(ix[1]);
    if (n >= p.N || m >= p.M) continue;
    const float r = max(p.clamp * precise::tanh(float(bfloat(float(ct[i]))) / p.clamp), 0.f);
    C[(size_t)m * p.N + n] = bfloat(r * r);
  }
}
template [[host_name("nx_mm_act_16_64")]] kernel void nx_mm_act<16, 64>(device bfloat*, device bfloat*, device bfloat*, constant NxMvA&, uint2);
template [[host_name("nx_mm_act_64_64")]] kernel void nx_mm_act<64, 64>(device bfloat*, device bfloat*, device bfloat*, constant NxMvA&, uint2);

// ---- half 2 by column for few pairs: one pair's 128 blocks split over SEG threadgroups, so ten pairs still keep every
// core busy. part [r][seg][768] f32; nx_moe_comb adds the segments. grid (SEG, R), 256 threads: 8 simdgroups x (16 / SEG).
template <int SEG>
kernel void nx_w2s_seg(device const uint* wt [[buffer(0)]], device const uchar* st [[buffer(1)]], device const bfloat* h [[buffer(2)]],
                       device const int* pe [[buffer(3)]], device float* y [[buffer(4)]], uint2 tg [[threadgroup_position_in_grid]],
                       uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                       uint tid [[thread_index_in_threadgroup]]) {
  constexpr int BPS = 16 / SEG;  // blocks a simdgroup
  threadgroup float part[8 * 768];
  const uint r = tg.y;
  const size_t e = pe[r];
  device const uint* we = wt + e * (4096 * 96) + lane;
  device const uchar* se = st + e * (128 * 768) + lane * 8;
  device const bfloat* hr = h + (size_t)r * 4096;
  float4 acc[6];
  for (int i = 0; i < 6; i++) acc[i] = 0;
  const uint b0 = (tg.x * 8 + sg) * BPS;
  for (uint b = b0; b < b0 + BPS; b++) {
    const float hv = float(hr[b * 32 + lane]);
    uint m = uint(ulong(simd_vote::vote_t(simd_ballot(hv != 0.f))));
    if (!m) continue;
    float4 blk[6];
    for (int i = 0; i < 6; i++) blk[i] = 0;
    while (m) {
      const uint k = ctz(m);
      m &= m - 1;
      const float v = simd_shuffle(hv, ushort(k));
      device const uint* wc = we + (b * 32 + k) * 96;
      for (int j = 0; j < 3; j++) {
        float4 lo, hi;
        nx_nib8(wc[j * 32], lo, hi);
        blk[2 * j] = fma(float4(v), lo, blk[2 * j]);
        blk[2 * j + 1] = fma(float4(v), hi, blk[2 * j + 1]);
      }
    }
    device const uchar* sb = se + b * 768;
    for (int j = 0; j < 3; j++) {
      const uint4 s0 = uint4(*(device const packed_uchar4*)(sb + j * 256)), s1 = uint4(*(device const packed_uchar4*)(sb + j * 256 + 4));
      acc[2 * j] = fma(blk[2 * j], as_type<float4>((s0 + 14u) << 23), acc[2 * j]);
      acc[2 * j + 1] = fma(blk[2 * j + 1], as_type<float4>((s1 + 14u) << 23), acc[2 * j + 1]);
    }
  }
  for (int j = 0; j < 3; j++) {
    *(threadgroup float4*)(part + sg * 768 + j * 256 + lane * 8) = acc[2 * j];
    *(threadgroup float4*)(part + sg * 768 + j * 256 + lane * 8 + 4) = acc[2 * j + 1];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint n = tid; n < 768; n += 256) {
    float v = 0;
    for (int q = 0; q < 8; q++) v += part[q * 768 + n];
    y[((size_t)r * SEG + tg.x) * 768 + n] = v;
  }
}
#define NX_W2SEG(S) template [[host_name("nx_w2s_seg" #S)]] kernel void nx_w2s_seg<S>(device const uint*, device const uchar*, device const bfloat*, device const int*, device float*, uint2, uint, uint, uint);
NX_W2SEG(4) NX_W2SEG(8) NX_W2SEG(16)
// nc_moe_comb over f32 segments in pair order: r = bf16(sum_j wt[j] bf16(sum_seg part)); out = w * rmsnorm(r)
kernel void nx_moe_comb(device const float* Ye [[buffer(0)]], device const float* wt [[buffer(1)]],
                        device const bfloat* w [[buffer(2)]], device bfloat* Y [[buffer(3)]], constant NcComb& a [[buffer(4)]],
                        constant int& seg [[buffer(5)]], uint t [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                        uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float red[24];
  float v[1];
  float ss = 0;
  int n = 0;
  for (int d = tid; d < a.L; d += 768, n++) {
    float acc = 0;
    for (int j = 0; j < a.K; j++) {
      float p = 0;
      for (int q = 0; q < seg; q++) p += Ye[(((size_t)t * a.K + j) * seg + q) * a.L + d];
      acc = fma(wt[(size_t)t * a.K + j], float(bfloat(p)), acc);
    }
    acc = float(bfloat(acc));
    v[n] = acc;
    ss = fma(acc, acc, ss);
  }
  const float rs = precise::rsqrt(tg_sum<24>(ss, red, lane, sg) / a.L + a.eps);
  n = 0;
  for (int d = tid; d < a.L; d += 768, n++) Y[(size_t)t * a.L + d] = bfloat(float(w[d]) * (v[n] * rs));
}

// ---- half 2 for prompt chunks (tens of rows an expert: hardly a column is zero for all of them) on the same column layout,
// so the checkpoint's row layout need not stay in memory: y = h W2t with native e2m1 codes, 32 columns a pass, then the
// 768 scales of that block. h as half (squared ReLU <= 256: exact but for tiny values). grid (768 / TN, groups).
template <int TM, int TN, int KSG>
kernel void nx_w2_nax(device half* h [[buffer(0)]], device uchar* wt [[buffer(1)]], device const uchar* st [[buffer(2)]],
                      device const int4* grp [[buffer(3)]], device bfloat* y [[buffer(4)]], uint2 tg [[threadgroup_position_in_grid]]) {
  using T2 = dextents<int32_t, 2>;
  using namespace mpp::tensor_ops;
  const int4 g = grp[tg.y];
  const int n0 = tg.x * TN;
  tensor<device half, T2, tensor_inline> th(h + (size_t)g.y * 4096, T2(4096, TM));
  tensor<device metal_fp4_e2m1_format, T2, tensor_inline> tw(wt + (size_t)g.x * (4096 * 384), T2(768, 4096));
  device const uchar* sb = st + (size_t)g.x * (128 * 768) + n0;
  constexpr auto d = matmul2d_descriptor(TM, TN, 32, false, false, false);
  matmul2d<d, execution_simdgroups<KSG>> op;
  auto part = op.template get_destination_cooperative_tensor<decltype(th.slice(0, 0)), decltype(tw.slice(0, 0)), float>();
  auto acc = op.template get_destination_cooperative_tensor<decltype(th.slice(0, 0)), decltype(tw.slice(0, 0)), float>();
  const uint16_t cap = acc.get_capacity();
  for (uint16_t i = 0; i < cap; i++) acc[i] = 0;
  for (int b = 0; b < 128; b++) {
    auto sh = th.slice(b * 32, 0);
    auto sw = tw.slice(n0, b * 32);
    op.run(sh, sw, part);
    for (uint16_t i = 0; i < cap; i++) acc[i] = fma(part[i], as_type<float>(uint(sb[b * 768 + acc.get_multidimensional_index(i)[0]]) << 23), acc[i]);
  }
  for (uint16_t i = 0; i < cap; i++) {
    const auto ix = acc.get_multidimensional_index(i);
    if (acc.is_valid_element(i) && int(ix[1]) < g.z) y[(size_t)(g.y + int(ix[1])) * 768 + n0 + int(ix[0])] = bfloat(acc[i]);
  }
}
#define NX_W2N(TM, TN, KSG) template [[host_name("nx_w2_nax_" #TM "_" #TN "_" #KSG)]] kernel void nx_w2_nax<TM, TN, KSG>(device half*, device uchar*, device const uchar*, device const int4*, device bfloat*, uint2);
NX_W2N(16, 64, 2) NX_W2N(32, 64, 2) NX_W2N(32, 64, 4) NX_W2N(64, 64, 4) NX_W2N(32, 128, 4) NX_W2N(64, 128, 4)
NX_W1N(32, 64, 2) NX_W1N(64, 64, 4) NX_W1N(64, 128, 4) NX_W1N(32, 128, 4)

// half 1 for prompt chunks writes half, the input type of nx_w2_nax
#define NX_W1H(TM, TN, KSG) template [[host_name("nx_w1h_nax_" #TM "_" #TN "_" #KSG)]] kernel void nx_w1_nax<TM, TN, KSG, half>(device half*, device uchar*, device const uchar*, device const int4*, device half*, constant NxExp&, uint2);
NX_W1H(16, 64, 2) NX_W1H(32, 64, 2) NX_W1H(32, 64, 4) NX_W1H(64, 64, 4) NX_W1H(64, 128, 4) NX_W1H(32, 128, 4)

// ---- prompt chunks (tens of rows an expert): each 64 x 64 tile of weights is decoded once into threadgroup memory, block
// scale included (exact in bf16), then multiplied for all rows of the group. xs / h: bf16 rows in expert order, padded.
// grid (4096 / 64 or 768 / 64, groups), 128 threads.
template <int BM, int BLK>
kernel void nx_pf1(device bfloat* xs [[buffer(0)]], device const uint* w [[buffer(1)]], device const uchar* s [[buffer(2)]],
                   device const int4* grp [[buffer(3)]], device bfloat* y [[buffer(4)]], constant NxExp& a [[buffer(5)]],
                   uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
  using T2 = dextents<int32_t, 2>;
  using namespace mpp::tensor_ops;
  constexpr int PK = 72;
  threadgroup bfloat Ws[64 * PK];
  const int4 g = grp[tg.y];
  const int n0 = tg.x * 64;
  device const uint* we = w + (size_t)g.x * (4096 * 96) + n0 * 96;
  device const uchar* se = s + (size_t)g.x * (4096 * 24) + n0 * 24;
  tensor<device bfloat, T2, tensor_inline> tx(xs + (size_t)g.y * 768, T2(768, BM));
  tensor<threadgroup bfloat, T2, tensor_inline> tw(Ws, T2(64, 64), array<int32_t, 2>{1, PK});
  constexpr auto d = matmul2d_descriptor(BM, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<d, execution_simdgroups<4>> op;
  auto acc = op.template get_destination_cooperative_tensor<decltype(tx.slice(0, 0)), decltype(tw), float>();
  const uint16_t cap = acc.get_capacity();
  for (uint16_t i = 0; i < cap; i++) acc[i] = 0;
  for (int c = 0; c < 12; c++) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    {  // a thread decodes one scale block: 32 weights of one output, one 16-byte load
      const uint n = tid >> 1, b = tid & 1;
      const uint r = n & 31;  // BLK: blocks of 32 outputs x 64 columns (nx_w1_block)
      const uint4 wv = *(device const uint4*)(we + (BLK ? (n >> 5) * 3072 + c * 256 + r * 8 : n * 96 + c * 8) + b * 4);
      const float sc = nx_scale(se[BLK ? (n >> 5) * 768 + c * 64 + ((r & 7) * 2 + b) * 4 + (r >> 3) : n * 24 + c * 2 + b]);
      threadgroup bfloat4* o = (threadgroup bfloat4*)(Ws + n * PK + b * 32);
      for (int j = 0; j < 4; j++) {
        float4 lo, hi;
        nx_nib8(wv[j], lo, hi);
        o[2 * j] = bfloat4(lo * sc);
        o[2 * j + 1] = bfloat4(hi * sc);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    auto sx = tx.slice(c * 64, 0);
    op.run(sx, tw, acc);
  }
  for (uint16_t i = 0; i < cap; i++) {
    const auto ix = acc.get_multidimensional_index(i);
    if (acc.is_valid_element(i) && int(ix[1]) < g.z) y[(size_t)(g.y + int(ix[1])) * 4096 + n0 + int(ix[0])] = nx_act(acc[i], a.clamp);
  }
}
template <int BM>
kernel void nx_pf2(device bfloat* h [[buffer(0)]], device const uint* wt [[buffer(1)]], device const uchar* st [[buffer(2)]],
                   device const int4* grp [[buffer(3)]], device bfloat* y [[buffer(4)]],
                   uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
  using T2 = dextents<int32_t, 2>;
  using namespace mpp::tensor_ops;
  constexpr int PK = 72;
  threadgroup bfloat Ws[64 * PK];
  const int4 g = grp[tg.y];
  const int n0 = tg.x * 64;
  device const uint* we = wt + (size_t)g.x * (4096 * 96) + n0 / 8;
  device const uchar* se = st + (size_t)g.x * (128 * 768) + n0;
  tensor<device bfloat, T2, tensor_inline> th(h + (size_t)g.y * 4096, T2(4096, BM));
  tensor<threadgroup bfloat, T2, tensor_inline> tw(Ws, T2(64, 64), array<int32_t, 2>{1, PK});
  constexpr auto d = matmul2d_descriptor(BM, 64, 64, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<d, execution_simdgroups<4>> op;
  auto acc = op.template get_destination_cooperative_tensor<decltype(th.slice(0, 0)), decltype(tw), float>();
  const uint16_t cap = acc.get_capacity();
  for (uint16_t i = 0; i < cap; i++) acc[i] = 0;
  for (int c = 0; c < 64; c++) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    {  // a thread decodes four columns' words for the same 8 outputs of one scale block, so it reads their scales once
      const uint j = tid & 7, b = (tid >> 3) & 1, k0 = b * 32 + (tid >> 4);
      device const uchar* sb = se + (c * 2 + b) * 768 + j * 8;
      const float4 s0 = as_type<float4>((uint4(*(device const packed_uchar4*)sb) + 14u) << 23), s1 = as_type<float4>((uint4(*(device const packed_uchar4*)(sb + 4)) + 14u) << 23);
      for (uint i = 0; i < 4; i++) {
        const uint k = k0 + i * 8;
        float4 lo, hi;
        nx_nib8(we[(size_t)(c * 64 + k) * 96 + j], lo, hi);
        threadgroup bfloat4* o = (threadgroup bfloat4*)(Ws + k * PK + j * 8);
        o[0] = bfloat4(lo * s0);
        o[1] = bfloat4(hi * s1);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    auto sh = th.slice(c * 64, 0);
    op.run(sh, tw, acc);
  }
  for (uint16_t i = 0; i < cap; i++) {
    const auto ix = acc.get_multidimensional_index(i);
    if (acc.is_valid_element(i) && int(ix[1]) < g.z) y[(size_t)(g.y + int(ix[1])) * 768 + n0 + int(ix[0])] = bfloat(acc[i]);
  }
}
#define NX_PF(BM) template [[host_name("nx_pf1_" #BM)]] kernel void nx_pf1<BM, 0>(device bfloat*, device const uint*, device const uchar*, device const int4*, device bfloat*, constant NxExp&, uint2, uint); \
  template [[host_name("nx_pf1b_" #BM)]] kernel void nx_pf1<BM, 1>(device bfloat*, device const uint*, device const uchar*, device const int4*, device bfloat*, constant NxExp&, uint2, uint); \
  template [[host_name("nx_pf2_" #BM)]] kernel void nx_pf2<BM>(device bfloat*, device const uint*, device const uchar*, device const int4*, device bfloat*, uint2, uint);
NX_PF(16) NX_PF(32) NX_PF(48) NX_PF(64) NX_PF(128)

// ---- attention over all keys (SEL 0: nc_attn) or the indexer's picks (SEL 1: nc_attn_sel_hg), 4 heads a K / V read. The
// same sums in the same order as those kernels, so the same bits: their running softmax multiplies every total by
// exp(m - max(m, s)) for each key, which is exactly 1 unless the key is a new maximum. Only then is it computed here.
template <int SEL, int Q8, int HG>
kernel void nx_attn(device const bfloat* Xq [[buffer(0)]], device const void* kc0 [[buffer(1)]], device const void* vc0 [[buffer(2)]],
                    device bfloat* Y [[buffer(3)]], constant NcAttn& a [[buffer(4)]], device const int* idx [[buffer(5)]],
                    device const int* cnt [[buffer(6)]], constant int& topk [[buffer(7)]], device const int4* rt [[buffer(8)]],
                    device const float* ks0 [[buffer(9)]], device const float* vs0 [[buffer(10)]], device const int* blk [[buffer(12)]],
                    uint2 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
                    uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float sm[8], sl[8], sacc[8][256];
  const int t = tg.x, h0 = tg.y * HG, Dh = 256, d0 = lane * 8;
  device const int* bl = nc_blocks(blk, a.ctx, rt[t].x);
  size_t base = 0;
  const int n = SEL ? cnt[t] : rt[t].y + 1;
  device const int* list = idx + (size_t)t * topk;
  float q[HG][8], m[HG], l[HG], acc[HG][8];
  for (int hh = 0; hh < HG; hh++) {
    device const bfloat* qp = Xq + (size_t)t * a.ldq + (h0 + hh) * Dh + d0;
    for (int j = 0; j < 8; j++) { q[hh][j] = float(qp[j]) * a.scale; acc[hh][j] = 0; }
    m[hh] = -INFINITY;
    l[hh] = 0;
  }
  for (int i = sg; i < n; i += 8) {
    if (!SEL && i % kBlk < 8) base = (size_t)bl[i / kBlk] * kBlk;  // the first of the simdgroup's keys in a block
    const size_t kr = SEL ? list[i] : base + i % kBlk;
    float kv[8], p[HG];
    for (int j = 0; j < 8; j++) kv[j] = kvld<Q8>(kc0, kr * Dh + d0 + j, ks0, kr);
    for (int hh = 0; hh < HG; hh++) {
      float s = 0;
      for (int j = 0; j < 8; j++) s = fma(q[hh][j], kv[j], s);
      s = simd_sum(s);
      if (s > m[hh]) {
        const float c = precise::exp(m[hh] - s);
        for (int j = 0; j < 8; j++) acc[hh][j] *= c;
        l[hh] = l[hh] * c + 1.f;
        m[hh] = s;
        p[hh] = 1.f;
      } else {
        p[hh] = precise::exp(s - m[hh]);
        l[hh] += p[hh];
      }
    }
    for (int j = 0; j < 8; j++) kv[j] = kvld<Q8>(vc0, kr * Dh + d0 + j, vs0, kr);
    for (int hh = 0; hh < HG; hh++)
      for (int j = 0; j < 8; j++) acc[hh][j] = fma(p[hh], kv[j], acc[hh][j]);
  }
  for (int hh = 0; hh < HG; hh++) {
    if (hh) threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0) { sm[sg] = m[hh]; sl[sg] = l[hh]; }
    for (int j = 0; j < 8; j++) sacc[sg][d0 + j] = acc[hh][j];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
      float M = -INFINITY;
      for (int g = 0; g < 8; g++) M = max(M, sm[g]);
      float L = 0, o[8];
      for (int j = 0; j < 8; j++) o[j] = 0;
      for (int g = 0; g < 8; g++) {
        if (sm[g] == -INFINITY) continue;
        const float cc = precise::exp(sm[g] - M);
        L += sl[g] * cc;
        for (int j = 0; j < 8; j++) o[j] = fma(cc, sacc[g][d0 + j], o[j]);
      }
      for (int j = 0; j < 8; j++) Y[(size_t)t * a.H * Dh + (h0 + hh) * Dh + d0 + j] = bfloat(o[j] / L);
    }
  }
}
#define NX_ATTN(N, S, Q) template [[host_name(N)]] kernel void nx_attn<S, Q, 4>(device const bfloat*, device const void*, device const void*, device bfloat*, constant NcAttn&, device const int*, device const int*, constant int&, device const int4*, device const float*, device const float*, device const int*, uint2, uint, uint);
NX_ATTN("nx_attn", 0, 0) NX_ATTN("nx_attn_q8", 0, 1) NX_ATTN("nx_attn_sel", 1, 0) NX_ATTN("nx_attn_sel_q8", 1, 1)

// ---- the wide-residual write and the next reads (nc_wread) for D = 3072: four elements a load and a fixed count of three,
// so a row's loads are all in flight at once (one row was twelve dependent round trips on one core). Same per-element sums.
kernel void nx_wread(device float* S [[buffer(0)]], device const bfloat* U0 [[buffer(1)]], device const bfloat* U1 [[buffer(2)]],
                     device const bfloat* W1 [[buffer(3)]], device bfloat* Y1 [[buffer(4)]], device const bfloat* W2 [[buffer(5)]],
                     device bfloat* Y2 [[buffer(6)]], constant NcWR& a [[buffer(7)]],
                     uint t [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                     uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
  constexpr int D = 3072;
  threadgroup float r1[8], r2[8];
  float4 v1[3], v2[3];
  float ss1 = 0, ss2 = 0;
  device float* s0 = S + (size_t)t * 3 * D + tid * 4;
  device const bfloat* u0 = U0 + (size_t)t * D + tid * 4;
  device const bfloat* u1 = U1 + (size_t)t * D + tid * 4;
  for (int i = 0; i < 3; i++) {
    const int d = i * 1024;
    float4 u = float4(*(device const bfloat4*)(u0 + d));
    if (a.n_upd > 1) u += float4(*(device const bfloat4*)(u1 + d));
    device float4* p0 = (device float4*)(s0 + d);
    device float4* p1 = (device float4*)(s0 + D + d);
    device float4* p2 = (device float4*)(s0 + 2 * D + d);
    const float4 n0 = fma(float4(a.w0), u, *p0 * a.k0), n1 = fma(float4(a.w1), u, *p1 * a.k1), n2 = fma(float4(a.w2), u, *p2 * a.k2);
    *p0 = n0;
    *p1 = n1;
    *p2 = n2;
    v1[i] = a.a0 * n0 + a.a1 * n1 + a.a2 * n2;
    v2[i] = a.b0 * n0 + a.b1 * n1 + a.b2 * n2;
    ss1 += dot(v1[i], v1[i]);
    ss2 += dot(v2[i], v2[i]);
  }
  ss1 = simd_sum(ss1);
  ss2 = simd_sum(ss2);
  if (lane == 0) { r1[sg] = ss1; r2[sg] = ss2; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float t1 = 0, t2 = 0;
  for (int i = 0; i < 8; i++) { t1 += r1[i]; t2 += r2[i]; }
  const float rs1 = precise::rsqrt(t1 / D + a.eps), rs2 = precise::rsqrt(t2 / D + a.eps);
  for (int i = 0; i < 3; i++) {
    const int d = i * 1024 + tid * 4;
    *(device bfloat4*)(Y1 + (size_t)t * D + d) = bfloat4(float4(*(device const bfloat4*)(W1 + d)) * (v1[i] * rs1));
    if (a.nread > 1) *(device bfloat4*)(Y2 + (size_t)t * D + d) = bfloat4(float4(*(device const bfloat4*)(W2 + d)) * (v2[i] * rs2));
  }
}

// ---- the router's top 10 of 512 (nc_topk: ten rounds of three barriers). Each simdgroup ranks its 32 keys, its best ten go
// to a shared list, and a key's place is the number of better keys there. Same selection, order and tie rule (lower index).
kernel void nx_topk(device const float* L [[buffer(0)]], device const float* bias [[buffer(1)]], device int* idx [[buffer(2)]],
                    device float* wt [[buffer(3)]], constant NcRoute& a [[buffer(4)]], uint t [[threadgroup_position_in_grid]],
                    uint e [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                    uint sg [[simdgroup_index_in_threadgroup]]) {
  constexpr int K = 10, NS = 16;
  threadgroup float ck[NS * K], sel_s[K];
  threadgroup int ci[NS * K], sel[K];
  const float lg = L[(size_t)t * 512 + e], score = sigm(lg);
  const float key = a.logit ? lg + bias[e] : score + bias[e];
  int rank = 0;
  for (uint o = 1; o < 32; o++) {
    const uint q = (lane + o) & 31;
    const float k2 = simd_shuffle(key, ushort(q));
    rank += int(k2 > key || (k2 == key && q < lane));
  }
  if (rank < K) { ck[sg * K + rank] = key; ci[sg * K + rank] = e; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (rank < K) {
    int g = rank;
    for (int q = 0; q < NS * K; q++) g += int(q / K != int(sg) && (ck[q] > key || (ck[q] == key && ci[q] < int(e))));
    if (g < K) { sel[g] = e; sel_s[g] = score; }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (e < uint(K)) {
    float sum = 0;
    for (int j = 0; j < K; j++) sum += sel_s[j];
    idx[(size_t)t * K + e] = sel[e];
    wt[(size_t)t * K + e] = sel_s[e] / sum * a.scale;
  }
}

// ---- half 2 and the weighted sum of a row's ten experts for small steps. A row's 10 x 128 column blocks are dealt out to
// S threadgroups of 8 simdgroups, each adding wt[j] W2_j h_j over its blocks, so the sum over experts is made on the way and
// nx_moe_sum has S vectors to add instead of 160. Up to four nonzero columns are loaded before any is used. fp32 sums, no
// bf16 rounding of an expert's own output. part [t][S][768] f32. grid (S, T), 256 threads
struct NxW2X { int T, K, S; float eps; int sorted; };  // sorted: h is in expert order, inv says where a pair's row is
kernel void nx_w2x(device const uint* wt [[buffer(0)]], device const uchar* st [[buffer(1)]], device const bfloat* h [[buffer(2)]],
                   device const int* pe [[buffer(3)]], device const float* mix [[buffer(4)]], device float* y [[buffer(5)]],
                   constant NxW2X& a [[buffer(6)]], device const int* inv [[buffer(7)]], uint2 tg [[threadgroup_position_in_grid]],
                   uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                   uint tid [[thread_index_in_threadgroup]]) {
  threadgroup float part[8 * 768];
  float4 acc[6];
  for (int i = 0; i < 6; i++) acc[i] = 0;
  const int tasks = a.K * 128;
  for (int q = tg.x * 8 + sg; q < tasks; q += a.S * 8) {
    const int j = q % a.K, b = q / a.K, r = tg.y * a.K + j;
    const float hv = float(h[(size_t)(a.sorted ? inv[r] : r) * 4096 + b * 32 + lane]);
    uint m = uint(ulong(simd_vote::vote_t(simd_ballot(hv != 0.f))));
    if (!m) continue;
    const size_t e = pe[r];
    device const uint* wb = wt + e * (4096 * 96) + b * (32 * 96) + lane;
    device const packed_uchar4* sb = (device const packed_uchar4*)(st + e * (128 * 768) + b * 768 + lane * 8);
    const float g = mix[r];
    uint4 s0[3], s1[3];
#pragma unroll
    for (int i = 0; i < 3; i++) { s0[i] = uint4(uchar4(sb[i * 64])); s1[i] = uint4(uchar4(sb[i * 64 + 1])); }
    float4 blk[6];
    for (int i = 0; i < 6; i++) blk[i] = 0;
    while (m) {
      uint w[4][3];
      float v[4];
#pragma unroll
      for (int u = 0; u < 4; u++) {
        const bool any = m != 0;
        const uint k = any ? ctz(m) : 0;
        m &= m - 1;  // 0 stays 0
        v[u] = any ? simd_shuffle(hv, ushort(k)) : 0.f;
#pragma unroll
        for (int i = 0; i < 3; i++) w[u][i] = any ? wb[k * 96 + i * 32] : 0u;
      }
#pragma unroll
      for (int u = 0; u < 4; u++)
#pragma unroll
        for (int i = 0; i < 3; i++) {
          float4 lo, hi;
          nx_nib8(w[u][i], lo, hi);
          blk[2 * i] = fma(float4(v[u]), lo, blk[2 * i]);
          blk[2 * i + 1] = fma(float4(v[u]), hi, blk[2 * i + 1]);
        }
    }
#pragma unroll
    for (int i = 0; i < 3; i++) {
      acc[2 * i] = fma(blk[2 * i] * g, as_type<float4>((s0[i] + 14u) << 23), acc[2 * i]);
      acc[2 * i + 1] = fma(blk[2 * i + 1] * g, as_type<float4>((s1[i] + 14u) << 23), acc[2 * i + 1]);
    }
  }
  for (int j = 0; j < 3; j++) {
    *(threadgroup float4*)(part + sg * 768 + j * 256 + lane * 8) = acc[2 * j];
    *(threadgroup float4*)(part + sg * 768 + j * 256 + lane * 8 + 4) = acc[2 * j + 1];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  device float* o = y + ((size_t)tg.y * a.S + tg.x) * 768;
  for (uint n = tid; n < 768; n += 256) {
    float v = 0;
    for (int q = 0; q < 8; q++) v += part[q * 768 + n];
    o[n] = v;
  }
}
// r = bf16(sum of the S parts), out = w * rmsnorm(r). grid T, 768 threads
kernel void nx_moe_sum(device const float* y [[buffer(0)]], device const bfloat* w [[buffer(1)]], device bfloat* Y [[buffer(2)]],
                       constant NxW2X& a [[buffer(3)]], uint t [[threadgroup_position_in_grid]], uint d [[thread_index_in_threadgroup]],
                       uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float red[24];
  device const float* p = y + (size_t)t * a.S * 768 + d;
  float v = 0;
  for (int s = 0; s < a.S; s += 8) {
    float x[8];
#pragma unroll
    for (int i = 0; i < 8; i++) x[i] = p[(s + i) * 768];
#pragma unroll
    for (int i = 0; i < 8; i++) v += x[i];
  }
  v = float(bfloat(v));
  Y[(size_t)t * 768 + d] = bfloat(float(w[d]) * (v * precise::rsqrt(tg_sum<24>(v * v, red, lane, sg) / 768 + a.eps)));
}

// ---- the router's top 10 of 512 on one simdgroup a row: 16 keys a lane, ten rounds of simd_max. No barrier, no shared
// memory. Same picks, order and tie rule (lower index) as nc_topk. grid T, 32 threads
kernel void nx_topk1(device const float* L [[buffer(0)]], device const float* bias [[buffer(1)]], device int* idx [[buffer(2)]],
                     device float* wt [[buffer(3)]], constant NcRoute& a [[buffer(4)]], uint t [[threadgroup_position_in_grid]],
                     uint lane [[thread_index_in_simdgroup]]) {
  float k[16], s[16];
#pragma unroll
  for (int j = 0; j < 16; j++) {
    const float lg = L[(size_t)t * 512 + j * 32 + lane];
    s[j] = sigm(lg);
    k[j] = (a.logit ? lg : s[j]) + bias[j * 32 + lane];
  }
  float total = 0, mine = 0;
  int id_mine = 0;
  for (int r = 0; r < 10; r++) {
    float m = -INFINITY, sm = 0;
    int at = 0;
#pragma unroll
    for (int j = 0; j < 16; j++) { const bool b = k[j] > m; m = b ? k[j] : m; sm = b ? s[j] : sm; at = b ? j : at; }
    const float M = simd_max(m);
    const int e = at * 32 + lane, id = simd_min(m == M ? e : INT_MAX);
    const bool me = id == e;
    const float sc = simd_max(me ? sm : -INFINITY);
#pragma unroll
    for (int j = 0; j < 16; j++) k[j] = me && j == at ? -INFINITY : k[j];
    total += sc;
    if ((int)lane == r) { mine = sc; id_mine = id; }
  }
  if (lane < 10) {
    idx[(size_t)t * 10 + lane] = id_mine;
    wt[(size_t)t * 10 + lane] = mine / total * a.scale;
  }
}

// ---- moe_sort and nx_groups in one dispatch: the pairs in expert order, each expert's first row and its tiles of up to
// `cap` rows, by parallel prefix sums (moe_sort adds the 512 counts up on one thread). grid 1, 512 threads
struct NxSort { int R, cap, tiles; };
kernel void nx_sortg(device const int* idx [[buffer(0)]], device int* perm [[buffer(1)]], device int* inv [[buffer(2)]],
                     device int* pe [[buffer(3)]], device int4* grp [[buffer(4)]], device uint* args [[buffer(5)]],
                     constant NxSort& a [[buffer(6)]], uint tid [[thread_index_in_threadgroup]],
                     uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup atomic_int cnt[512];
  threadgroup int start[512];
  threadgroup int2 tot[16];
  atomic_store_explicit(&cnt[tid], 0, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  int e[8], q[8];
  const int np = min((a.R - (int)tid + 511) / 512, 8);  // R <= 4,096 pairs
  for (int i = 0; i < np; i++) { e[i] = idx[tid + i * 512]; q[i] = atomic_fetch_add_explicit(&cnt[e[i]], 1, memory_order_relaxed); }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const int n = atomic_load_explicit(&cnt[tid], memory_order_relaxed), k = (n + a.cap - 1) / a.cap;
  int2 at = int2(simd_prefix_exclusive_sum(n), simd_prefix_exclusive_sum(k));
  const int2 sm = int2(simd_sum(n), simd_sum(k));
  if (lane == 0) tot[sg] = sm;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  int all = 0;
  for (uint i = 0; i < 16; i++) { if (i < sg) at += tot[i]; all += tot[i].y; }
  start[tid] = at.x;
  for (int i = 0; i < k; i++) grp[at.y + i] = int4(tid, at.x + i * a.cap, min(a.cap, n - i * a.cap), 0);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (int i = 0; i < np; i++) { const int o = start[e[i]] + q[i]; perm[o] = tid + i * 512; inv[tid + i * 512] = o; pe[o] = e[i]; }
  if (tid == 0) { args[0] = a.tiles; args[1] = all; args[2] = 1; args[3] = a.tiles * 768 / 4096; args[4] = all; args[5] = 1; }
}

// ==== the experts' first matrix in blocks of 32 outputs x 64 columns: output n, column k at byte
// (n / 32) 12,288 + (k / 64) 1,024 + (n % 32) 32 + (k % 64) / 2, so what a simdgroup loads at once is one run of 256 bytes
// (64 bytes from each of many rows stops near 740 GB/s, runs reach 1,060). The scale of (n, k / 32) is byte
// (n / 32) 768 + (k / 64) 64 + ((n % 8) 2 + (k / 32) % 2) 4 + (n % 32) / 8: the four a lane needs are one load.
// grid (96 words, 4096 outputs, E)
kernel void nx_w1_block(device const uint* w [[buffer(0)]], device uint* o [[buffer(1)]], uint3 id [[thread_position_in_grid]]) {
  const uint j = id.x, n = id.y;
  const size_t e = (size_t)id.z * (4096 * 96);
  o[e + (n / 32) * 3072 + (j / 8) * 256 + (n % 32) * 8 + j % 8] = w[e + n * 96 + j];
}
// grid (24 scales, 4096, E)
kernel void nx_s1_block(device const uchar* s [[buffer(0)]], device uchar* o [[buffer(1)]], uint3 id [[thread_position_in_grid]]) {
  const uint b = id.x, n = id.y;
  const size_t e = (size_t)id.z * (4096 * 24);
  o[e + (n / 32) * 768 + (b / 2) * 64 + ((n % 8) * 2 + b % 2) * 4 + (n % 32) / 8] = s[e + n * 24 + b];
}
inline half4 nx_nib4(ushort v) {  // 4 weights x 2^-14
  const ushort4 t = ushort4(v, v >> 4, v >> 8, v >> 12);
  return as_type<half4>(((t & ushort4(7)) << 9) | ((t & ushort4(8)) << 12));
}
// 2^(s - 127) x 2^16. The checkpoint's largest expert scales are 2^-3 (first matrix) and 2^-1 (second): 2^15 here, the last
// power of two a half holds. Under 2^-30 (a few dead blocks) it is 0.
inline half nx_hscale(uchar s) { return as_type<half>(ushort(clamp(int(s) - 96, 0, 30) << 10)); }
constant constexpr float kNxOut = 0x1p-2f;  // undoes nx_nib4's 2^-14 and nx_hscale's 2^16

// half 1 for tiles of up to 16 rows of one expert: a simdgroup decodes the weights of 32 outputs and feeds the matrix unit
// 16 x 32 x 16 half tiles from registers, fp32 sums (nc_w8_bx's scheme). grp as nx_w1_nax. grid (32, groups), 128 threads
kernel void nx_w1_bx(device const half* xs [[buffer(0)]], device const uint2* w [[buffer(1)]], device const uchar4* s [[buffer(2)]],
                     device const int4* grp [[buffer(3)]], device bfloat* y [[buffer(4)]], constant NxExp& a [[buffer(5)]],
                     uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                     uint lane [[thread_index_in_simdgroup]]) {
  using namespace mpp::tensor_ops;
  constexpr auto desc = matmul2d_descriptor(16, 32, 16, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroup> op;
  auto ta = op.template get_left_input_cooperative_tensor<half, half, float>();
  auto tb = op.template get_right_input_cooperative_tensor<half, half, float>();
  auto td = op.template get_destination_cooperative_tensor<remove_addrspace_t<decltype(ta)>, remove_addrspace_t<decltype(tb)>, float>();
  const int4 g = grp[tg.y];
  const int nb = tg.x * 4 + sg, q = lane >> 2, fr = (q & 4) | ((lane >> 1) & 3), c = (q & 2) | (lane & 1);
  device const uint2* wr = w + (size_t)g.x * (4096 * 48) + nb * 1536 + fr * 4 + c;
  device const uchar4* sr = s + (size_t)g.x * (4096 * 6) + nb * 192 + fr * 2 + (c >> 1);
  device const half4* xr[2];
  for (int j = 0; j < 2; j++) xr[j] = (device const half4*)(xs + (size_t)(g.y + min(fr + 8 * j, g.z - 1)) * 768 + c * 16);
  float acc[16];
#pragma clang loop unroll(full)
  for (ushort i = 0; i < 16; i++) acc[i] = 0;
  for (int k = 0; k < 12; k += 2) {
    uint2 u[2][4];
    uchar4 sb[2];
    half4 x[2][2][4];
#pragma clang loop unroll(full)
    for (int z = 0; z < 2; z++) {
#pragma clang loop unroll(full)
      for (int i = 0; i < 4; i++) u[z][i] = wr[(k + z) * 128 + i * 32];
      sb[z] = sr[(k + z) * 16];
#pragma clang loop unroll(full)
      for (int j = 0; j < 2; j++)
#pragma clang loop unroll(full)
        for (int v = 0; v < 4; v++) x[z][j][v] = xr[j][(k + z) * 16 + v];
    }
#pragma clang loop unroll(full)
    for (int z = 0; z < 2; z++) {
      half hs[4];
#pragma clang loop unroll(full)
      for (int i = 0; i < 4; i++) hs[i] = nx_hscale(sb[z][i]);
#pragma clang loop unroll(full)
      for (int v = 0; v < 4; v++) {
#pragma clang loop unroll(full)
        for (ushort i = 0; i < 4; i++) {
          const half4 t = nx_nib4(as_type<ushort2>(u[z][i][v >> 1])[v & 1]) * hs[i];
          tb[4 * i] = t.x; tb[4 * i + 1] = t.y; tb[4 * i + 2] = t.z; tb[4 * i + 3] = t.w;
        }
#pragma clang loop unroll(full)
        for (ushort j = 0; j < 2; j++) { const half4 t = x[z][j][v]; ta[4 * j] = t.x; ta[4 * j + 1] = t.y; ta[4 * j + 2] = t.z; ta[4 * j + 3] = t.w; }
#pragma clang loop unroll(full)
        for (ushort i = 0; i < 16; i++) td[i] = acc[i];
        op.run(ta, tb, td);
#pragma clang loop unroll(full)
        for (ushort i = 0; i < 16; i++) acc[i] = td[i];
      }
    }
  }
#pragma clang loop unroll(full)
  for (ushort i = 0; i < 16; i++) {
    const auto ix = td.get_multidimensional_index(i);
    if (int(ix[1]) < g.z) y[(size_t)(g.y + int(ix[1])) * 4096 + nb * 32 + int(ix[0])] = nx_act(acc[i] * kNxOut, a.clamp);
  }
}
// half 1 for small steps, pair by pair (nx_w1_p): a simdgroup makes 8 outputs, a lane has 16 columns of one. grid (64, R),
// 256 threads
kernel void nx_w1_bp(device const uint2* w [[buffer(0)]], device const uchar* s [[buffer(1)]], device const bfloat* x [[buffer(2)]],
                     device const int* idx [[buffer(3)]], device bfloat* y [[buffer(4)]], constant NxExp& a [[buffer(5)]],
                     uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                     uint lane [[thread_index_in_simdgroup]]) {
  const size_t e = idx[tg.y];
  const int n8 = tg.x * 8 + sg, nb = n8 >> 2, i8 = n8 & 3, fr = lane >> 2, c = lane & 3;
  device const uint2* wr = w + e * (4096 * 48) + nb * 1536 + i8 * 32 + lane;
  device const uchar* sr = s + e * (4096 * 24) + nb * 768 + (fr * 2 + (c >> 1)) * 4 + i8;
  device const bfloat4* xr = (device const bfloat4*)(x + (size_t)(tg.y / a.K) * 768 + c * 16);
  float acc = 0;
  for (int k = 0; k < 12; k += 4) {
    uint2 u[4];
    float sc[4];
    bfloat4 xv[4][4];
#pragma unroll
    for (int z = 0; z < 4; z++) {
      u[z] = wr[(k + z) * 128];
      sc[z] = nx_scale(sr[(k + z) * 64]);
#pragma unroll
      for (int v = 0; v < 4; v++) xv[z][v] = xr[(k + z) * 16 + v];
    }
#pragma unroll
    for (int z = 0; z < 4; z++) {
      float4 l0, h0, l1, h1;
      nx_nib8(u[z].x, l0, h0);
      nx_nib8(u[z].y, l1, h1);
      acc = fma(sc[z], dot(l0, float4(xv[z][0])) + dot(h0, float4(xv[z][1])) + dot(l1, float4(xv[z][2])) + dot(h1, float4(xv[z][3])), acc);
    }
  }
  acc += quad_shuffle_xor(acc, 1);
  acc += quad_shuffle_xor(acc, 2);
  if (c == 0) y[(size_t)tg.y * 4096 + n8 * 8 + fr] = nx_act(acc, a.clamp);
}

// ---- the prompt chunks' experts fed from registers: a simdgroup decodes the weights of 32 outputs once for up to MT tiles of
// 16 rows (nx_pf1 / nx_pf2 decode into threadgroup memory and wait twice per 64 columns). fp32 sums. grp = {expert, first
// row, rows <= 16 MT, 0}. grid (32, groups), 128 threads: x as bf16 rows [r][768]
template <int MT>
kernel void nx_pg1(device const bfloat* xs [[buffer(0)]], device const uint2* w [[buffer(1)]], device const uchar4* s [[buffer(2)]],
                   device const int4* grp [[buffer(3)]], device bfloat* y [[buffer(4)]], constant NxExp& a [[buffer(5)]],
                   uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                   uint lane [[thread_index_in_simdgroup]]) {
  using namespace mpp::tensor_ops;
  constexpr auto desc = matmul2d_descriptor(16, 32, 16, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroup> op;
  auto ta = op.template get_left_input_cooperative_tensor<half, half, float>();
  auto tb = op.template get_right_input_cooperative_tensor<half, half, float>();
  auto td = op.template get_destination_cooperative_tensor<remove_addrspace_t<decltype(ta)>, remove_addrspace_t<decltype(tb)>, float>();
  const int4 g = grp[tg.y];
  const int nb = tg.x * 4 + sg, q = lane >> 2, fr = (q & 4) | ((lane >> 1) & 3), c = (q & 2) | (lane & 1), nt = (g.z + 15) / 16;
  device const uint2* wr = w + (size_t)g.x * (4096 * 48) + nb * 1536 + fr * 4 + c;
  device const uchar4* sr = s + (size_t)g.x * (4096 * 6) + nb * 192 + fr * 2 + (c >> 1);
  device const bfloat4* xb = (device const bfloat4*)(xs + (size_t)g.y * 768 + c * 16);
  float acc[MT][16];
  for (int t = 0; t < MT; t++) for (ushort i = 0; i < 16; i++) acc[t][i] = 0;
  for (int k = 0; k < 12; k++) {
    uint2 u[4];
#pragma clang loop unroll(full)
    for (int i = 0; i < 4; i++) u[i] = wr[k * 128 + i * 32];
    const uchar4 sb = sr[k * 16];
    half hs[4];
#pragma clang loop unroll(full)
    for (int i = 0; i < 4; i++) hs[i] = nx_hscale(sb[i]);
#pragma clang loop unroll(full)
    for (int v = 0; v < 4; v++) {
#pragma clang loop unroll(full)
      for (ushort i = 0; i < 4; i++) {
        const half4 t = nx_nib4(as_type<ushort2>(u[i][v >> 1])[v & 1]) * hs[i];
        tb[4 * i] = t.x; tb[4 * i + 1] = t.y; tb[4 * i + 2] = t.z; tb[4 * i + 3] = t.w;
      }
      for (int t = 0; t < nt; t++) {
#pragma clang loop unroll(full)
        for (ushort j = 0; j < 2; j++) {
          const half4 z = half4(float4(xb[(size_t)min(t * 16 + fr + 8 * j, g.z - 1) * 192 + k * 16 + v]));
          ta[4 * j] = z.x; ta[4 * j + 1] = z.y; ta[4 * j + 2] = z.z; ta[4 * j + 3] = z.w;
        }
#pragma clang loop unroll(full)
        for (ushort i = 0; i < 16; i++) td[i] = acc[t][i];
        op.run(ta, tb, td);
#pragma clang loop unroll(full)
        for (ushort i = 0; i < 16; i++) acc[t][i] = td[i];
      }
    }
  }
  for (int t = 0; t < nt; t++)
#pragma clang loop unroll(full)
    for (ushort i = 0; i < 16; i++) {
      const auto ix = td.get_multidimensional_index(i);
      const int m = t * 16 + int(ix[1]);
      if (m < g.z) y[(size_t)(g.y + m) * 4096 + nb * 32 + int(ix[0])] = nx_act(acc[t][i] * kNxOut, a.clamp);
    }
}
// half 2: outputs fr + 8 i are the block's outputs 4 fr + i (a run of 4 nibbles of a column), h as half. grid (6, groups),
// 128 threads: 4 simdgroups x 32 outputs
template <int MT>
kernel void nx_pg2(device const bfloat* h [[buffer(0)]], device const ushort* w [[buffer(1)]], device const uchar4* s [[buffer(2)]],
                   device const int4* grp [[buffer(3)]], device bfloat* y [[buffer(4)]], uint2 tg [[threadgroup_position_in_grid]],
                   uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  using namespace mpp::tensor_ops;
  constexpr auto desc = matmul2d_descriptor(16, 32, 16, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroup> op;
  auto ta = op.template get_left_input_cooperative_tensor<half, half, float>();
  auto tb = op.template get_right_input_cooperative_tensor<half, half, float>();
  auto td = op.template get_destination_cooperative_tensor<remove_addrspace_t<decltype(ta)>, remove_addrspace_t<decltype(tb)>, float>();
  const int4 g = grp[tg.y];
  const int nb = tg.x * 4 + sg, q = lane >> 2, fr = (q & 4) | ((lane >> 1) & 3), c = (q & 2) | (lane & 1), nt = (g.z + 15) / 16;
  device const ushort* wr = w + (size_t)g.x * (4096 * 192) + nb * 8 + fr;                   // column k: + k * 192
  device const uchar4* sr = s + (size_t)g.x * (128 * 192) + nb * 8 + fr;                    // column block b: + b * 192
  device const bfloat4* xb = (device const bfloat4*)(h + (size_t)g.y * 4096 + c * 16);
  float acc[MT][16];
  for (int t = 0; t < MT; t++) for (ushort i = 0; i < 16; i++) acc[t][i] = 0;
  for (int k = 0; k < 64; k++) {
    ushort u[16];
#pragma clang loop unroll(full)
    for (int e = 0; e < 16; e++) u[e] = wr[(k * 64 + c * 16 + e) * 192];
    const uchar4 sb = sr[(k * 2 + (c >> 1)) * 192];
    const half4 hs = half4(nx_hscale(sb.x), nx_hscale(sb.y), nx_hscale(sb.z), nx_hscale(sb.w));
#pragma clang loop unroll(full)
    for (int v = 0; v < 4; v++) {
#pragma clang loop unroll(full)
      for (ushort e = 0; e < 4; e++) {
        const half4 t = nx_nib4(u[v * 4 + e]) * hs;
        tb[e] = t.x; tb[4 + e] = t.y; tb[8 + e] = t.z; tb[12 + e] = t.w;
      }
      for (int t = 0; t < nt; t++) {
#pragma clang loop unroll(full)
        for (ushort j = 0; j < 2; j++) {
          const half4 z = half4(float4(xb[(size_t)min(t * 16 + fr + 8 * j, g.z - 1) * 1024 + k * 16 + v]));
          ta[4 * j] = z.x; ta[4 * j + 1] = z.y; ta[4 * j + 2] = z.z; ta[4 * j + 3] = z.w;
        }
#pragma clang loop unroll(full)
        for (ushort i = 0; i < 16; i++) td[i] = acc[t][i];
        op.run(ta, tb, td);
#pragma clang loop unroll(full)
        for (ushort i = 0; i < 16; i++) acc[t][i] = td[i];
      }
    }
  }
  for (int t = 0; t < nt; t++)
#pragma clang loop unroll(full)
    for (ushort i = 0; i < 16; i++) {
      const auto ix = td.get_multidimensional_index(i);
      const int m = t * 16 + int(ix[1]), o = int(ix[0]);
      if (m < g.z) y[(size_t)(g.y + m) * 768 + nb * 32 + (o % 8) * 4 + o / 8] = bfloat(acc[t][i] * kNxOut);
    }
}
#define NX_PG(MT) template [[host_name("nx_pg1_" #MT)]] kernel void nx_pg1<MT>(device const bfloat*, device const uint2*, device const uchar4*, device const int4*, device bfloat*, constant NxExp&, uint2, uint, uint); \
  template [[host_name("nx_pg2_" #MT)]] kernel void nx_pg2<MT>(device const bfloat*, device const ushort*, device const uchar4*, device const int4*, device bfloat*, uint2, uint, uint);
NX_PG(1) NX_PG(2) NX_PG(4)

// half 1 for tiles of one to four rows: nx_w1_bp with the weights shared by the rows. Decoding costs less here than feeding a
// 16-row tile to the matrix units, so an expert with few rows runs at memory speed. grid (64, groups), 256 threads
kernel void nx_w1_br(device const half* xs [[buffer(0)]], device const uint2* w [[buffer(1)]], device const uchar* s [[buffer(2)]],
                     device const int4* grp [[buffer(3)]], device bfloat* y [[buffer(4)]], constant NxExp& a [[buffer(5)]],
                     uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                     uint lane [[thread_index_in_simdgroup]]) {
  const int4 g = grp[tg.y];
  const int n8 = tg.x * 8 + sg, nb = n8 >> 2, i8 = n8 & 3, fr = lane >> 2, c = lane & 3, R = g.z;
  device const uint2* wr = w + (size_t)g.x * (4096 * 48) + nb * 1536 + i8 * 32 + lane;
  device const uchar* sr = s + (size_t)g.x * (4096 * 24) + nb * 768 + (fr * 2 + (c >> 1)) * 4 + i8;
  device const half4* xr = (device const half4*)(xs + (size_t)g.y * 768 + c * 16);
  float acc[4] = {0, 0, 0, 0};
  for (int k = 0; k < 12; k += 2) {
    uint2 u[2];
    float sc[2];
    half4 xv[2][4][4];
#pragma unroll
    for (int z = 0; z < 2; z++) {
      u[z] = wr[(k + z) * 128];
      sc[z] = nx_scale(sr[(k + z) * 64]);
#pragma unroll
      for (int r = 0; r < 4; r++)
        if (r < R)
#pragma unroll
          for (int v = 0; v < 4; v++) xv[z][r][v] = xr[r * 192 + (k + z) * 16 + v];
    }
#pragma unroll
    for (int z = 0; z < 2; z++) {
      float4 l0, h0, l1, h1;
      nx_nib8(u[z].x, l0, h0);
      nx_nib8(u[z].y, l1, h1);
#pragma unroll
      for (int r = 0; r < 4; r++)
        if (r < R) acc[r] = fma(sc[z], dot(l0, float4(xv[z][r][0])) + dot(h0, float4(xv[z][r][1])) + dot(l1, float4(xv[z][r][2])) + dot(h1, float4(xv[z][r][3])), acc[r]);
    }
  }
#pragma unroll
  for (int r = 0; r < 4; r++) {
    if (r >= R) continue;
    float v = acc[r] + quad_shuffle_xor(acc[r], 1);
    v += quad_shuffle_xor(v, 2);
    if (c == 0) y[(size_t)(g.y + r) * 4096 + n8 * 8 + fr] = nx_act(v, a.clamp);
  }
}
// nx_sortg with two lists of tiles: up to `cap` rows for the matrix units at grp [0..], and what is left over of an expert's
// rows, when that is `few` or less, at grp [kNxFew..]. args: {32, large, 1, 64, small, 1}. grid 1, 512 threads
constant constexpr int kNxFew = 4096;
struct NxSort2 { int R, cap, few; };
kernel void nx_sortg2(device const int* idx [[buffer(0)]], device int* perm [[buffer(1)]], device int* inv [[buffer(2)]],
                      device int* pe [[buffer(3)]], device int4* grp [[buffer(4)]], device uint* args [[buffer(5)]],
                      constant NxSort2& a [[buffer(6)]], uint tid [[thread_index_in_threadgroup]],
                      uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup atomic_int cnt[512];
  threadgroup int start[512];
  threadgroup int3 tot[16];
  atomic_store_explicit(&cnt[tid], 0, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  int e[8], q[8];
  const int np = min((a.R - (int)tid + 511) / 512, 8);  // R <= 4,096 pairs
  for (int i = 0; i < np; i++) { e[i] = idx[tid + i * 512]; q[i] = atomic_fetch_add_explicit(&cnt[e[i]], 1, memory_order_relaxed); }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const int n = atomic_load_explicit(&cnt[tid], memory_order_relaxed), rest = n % a.cap;
  const int3 k = int3(n, n / a.cap + (rest > a.few), rest > 0 && rest <= a.few);  // rows, large tiles, small tile
  int3 at = int3(simd_prefix_exclusive_sum(k.x), simd_prefix_exclusive_sum(k.y), simd_prefix_exclusive_sum(k.z));
  const int3 sm = int3(simd_sum(k.x), simd_sum(k.y), simd_sum(k.z));
  if (lane == 0) tot[sg] = sm;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  int2 all = 0;
  for (uint i = 0; i < 16; i++) { if (i < sg) at += tot[i]; all += tot[i].yz; }
  start[tid] = at.x;
  for (int i = 0; i < k.y; i++) grp[at.y + i] = int4(tid, at.x + i * a.cap, min(a.cap, n - i * a.cap), 0);
  if (k.z) grp[kNxFew + at.z] = int4(tid, at.x + n - rest, rest, 0);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (int i = 0; i < np; i++) { const int o = start[e[i]] + q[i]; perm[o] = tid + i * 512; inv[tid + i * 512] = o; pe[o] = e[i]; }
  if (tid == 0) { args[0] = 32; args[1] = all.x; args[2] = 1; args[3] = 64; args[4] = all.y; args[5] = 1; }
}
