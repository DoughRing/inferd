// nc_w8: the dense weights in one block layout for every step size, as BF16 or INT8 (Mac Studio M5 Ultra, 64 GPU cores, 256 GB, 25 Dec 2026; NX_DENSE).
//
// Layout. The weights of 32 outputs x 64 columns are one contiguous run (a block: 4,096 bytes of BF16, 2,048 of INT8):
//   value (n, k) is number (n / 32) 32 K + (k / 64) 2048 + (n % 32) 64 + k % 64.  N is padded to 32, K % 64 == 0.
// Why: every simdgroup load is then one run (8 outputs x 64 columns), for the row kernels and the matrix units alike.
// matmul2d over [N][K] weights stops near 740 GB/s whatever its tile, because a tile takes small pieces of 32-128 rows;
// loads alone in that pattern reach 785 GB/s, runs 1,130. Fed from registers with these blocks it reaches ~1,070.
//
// INT8: a scale byte per 32 columns of an output, e5m3 (8 steps an octave, 2^-16 folded out): weight error 0.58% rms (FP8
// e4m3 has 2.6%). The scale of (n, k / 32) is byte ((n % 8) 2 + (k / 32) % 2) 4 + (n % 32) / 8 of its block's 64: a lane's
// four in one load. Never give matmul2d int8 weights with tensor_blockwise scales: that op does not finish on macOS 27.2.1.
struct W8Bk { int M, N, K; float clamp; };  // C[M][N] = A[M][K] W^T, rows packed; clamp: nc_relu2's

inline float w8_act(float v, float clamp) { const float r = max(clamp * precise::tanh(float(bfloat(v)) / clamp), 0.f); return r * r; }  // nc_relu2_f

struct W8Int8 {
  typedef half E;
  typedef uint4 Run;
  static constant constexpr int B = 1;
  static inline half4 dec(thread const Run& r, int v) { return half4(as_type<char4>(r[v])); }
  static inline float scale(uchar s) { return float(as_type<half>(ushort(ushort(s) << 7))) * 0x1p-16f; }
  static inline half mscale(uchar s) { return half(float(as_type<half>(ushort(ushort(s) << 7))) * 0x1p-6f); }  // x 2^10: |w| < 64 fits a half
  static inline half4 mul(half4 w, half s) { return w * s; }  // 7 + 4 bits: exact
  static constant constexpr float out = 0x1p-10f;
};
struct W8Bf16 {
  typedef bfloat E;
  struct Run { bfloat4 v[4]; };
  static constant constexpr int B = 2;
  static inline bfloat4 dec(thread const Run& r, int v) { return r.v[v]; }
  static inline float scale(uchar) { return 1.f; }
  static inline half mscale(uchar) { return 1.h; }
  static inline bfloat4 mul(bfloat4 w, half) { return w; }
  static constant constexpr float out = 1.f;
};

// ---- 1-4 rows of a small matrix: a threadgroup makes 8 outputs, its 8 simdgroups split K; a lane has 16 columns of one
// output. grid (N8 = ceil(N / 8)), 256 threads. OUT 0 bf16, 1 fp32, 2 bf16 with the squared ReLU
template <class F, int R, int OUT>
kernel void nc_w8_bv(device const bfloat* A [[buffer(0)]], device const uchar* W [[buffer(1)]], device const uchar* S [[buffer(2)]],
                     device void* Cv [[buffer(3)]], constant W8Bk& p [[buffer(4)]], uint tg [[threadgroup_position_in_grid]],
                     uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float red[8 * 8 * R];
  const int fr = lane >> 2, c = lane & 3, K = p.K, ng = K / 64, i = tg & 3;
  device const uchar* w = W + ((size_t)(tg >> 2) * 32 * K + i * 512 + lane * 16) * F::B;
  device const uchar* s = S + (size_t)(tg >> 2) * K + (fr * 2 + (c >> 1)) * 4 + i;
  float acc[R];
  for (int r = 0; r < R; r++) acc[r] = 0;
  for (int g = sg; g < ng; g += 8) {
    const typename F::Run u = *(device const typename F::Run*)(w + (size_t)g * 2048 * F::B);
    const float sc = F::B == 1 ? F::scale(s[g * 64]) : 1.f;
    vec<typename F::E, 4> x[R][4];
    for (int r = 0; r < R; r++) {
      device const bfloat4* a = (device const bfloat4*)(A + (size_t)min(r, p.M - 1) * K + g * 64 + c * 16);
      for (int v = 0; v < 4; v++) x[r][v] = vec<typename F::E, 4>(float4(a[v]));
    }
    float4 d[4];
    for (int v = 0; v < 4; v++) d[v] = float4(F::dec(u, v));
    for (int r = 0; r < R; r++) {
      float t = 0;
      for (int v = 0; v < 4; v++) {
        t = fma(d[v].x, float(x[r][v].x), t); t = fma(d[v].y, float(x[r][v].y), t);
        t = fma(d[v].z, float(x[r][v].z), t); t = fma(d[v].w, float(x[r][v].w), t);
      }
      acc[r] = fma(sc, t, acc[r]);
    }
  }
  for (int r = 0; r < R; r++) {
    float t = acc[r] + quad_shuffle_xor(acc[r], 1);
    t += quad_shuffle_xor(t, 2);
    if (c == 0) red[(sg * 8 + fr) * R + r] = t;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const int e = sg * 32 + lane, n = tg * 8 + (e & 7);  // row e / 8
  if (e >= 8 * min(R, p.M) || n >= p.N) return;
  float v = 0;
  for (int q = 0; q < 8; q++) v += red[(q * 8 + (e & 7)) * R + (e >> 3)];
  const size_t o = (size_t)(e >> 3) * p.N + n;
  if (OUT == 1) ((device float*)Cv)[o] = v;
  else ((device bfloat*)Cv)[o] = bfloat(OUT == 2 ? w8_act(v, p.clamp) : v);
}
#define NC_W8_SIG(EXTRA) (device const bfloat*, device const uchar*, device const uchar*, device void*, constant W8Bk&, EXTRA, uint, uint)
#define NC_W8_BV1(NAME, F, R, O, OUT) template [[host_name("nc_w8_bv_" NAME "_" #R "_" O)]] kernel void nc_w8_bv<F, R, OUT>NC_W8_SIG(uint);
#define NC_W8_BV2(NAME, F, R) NC_W8_BV1(NAME, F, R, "b", 0) NC_W8_BV1(NAME, F, R, "f", 1) NC_W8_BV1(NAME, F, R, "a", 2)
#define NC_W8_BV(R) NC_W8_BV2("bf16", W8Bf16, R) NC_W8_BV2("i8", W8Int8, R)
NC_W8_BV(1) NC_W8_BV(2) NC_W8_BV(4)

// ---- decode steps on the matrix units, fed from registers. A simdgroup loads the weights of 32 outputs (16 a lane and
// output), decodes and scales them, and gives the unit 16 MO rows x 32 outputs x 32 columns at a time; fp32 sums. In a group
// of 64 columns a lane takes 16 in a row, the same ones on both sides: a permutation of k. A threadgroup's simdgroups split K
// (KS: keeps more cores busy on small matrices), or take MS row tiles x NS output blocks of the same weights.
// grid (ceil(M / (16 MO MS)), ceil(N / (32 NS))), 32 KS MS NS threads.
// A cooperative tensor is made of 16 x 16 pieces of 8 elements a lane: columns 4 c .. 4 c + 3 of rows fr and fr + 8. Order of
// the pieces: left (rows, columns), right (columns, outputs), result (rows, outputs).
template <class F, int MO, int KS, int MS, int NS, int OUT>
kernel void nc_w8_by(device const bfloat* A [[buffer(0)]], device const uchar* W [[buffer(1)]], device const uchar* S [[buffer(2)]],
                     device void* Cv [[buffer(3)]], constant W8Bk& p [[buffer(4)]], uint2 tg [[threadgroup_position_in_grid]],
                     uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  using namespace mpp::tensor_ops;
  using E = typename F::E;
  constexpr auto desc = matmul2d_descriptor(16 * MO, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroup> op;
  auto d = op.template get_destination_cooperative_tensor<remove_addrspace_t<decltype(op.template get_left_input_cooperative_tensor<bfloat, E, float>())>, remove_addrspace_t<decltype(op.template get_right_input_cooperative_tensor<bfloat, E, float>())>, float>();
  threadgroup float red[KS > 1 ? KS * MO * 512 : 1];
  const int q = lane >> 2, fr = (q & 4) | ((lane >> 1) & 3), c = (q & 2) | (lane & 1), K = p.K;
  const int nb = tg.y * NS + (KS > 1 ? 0 : sg / MS), n0 = nb * 32, m0 = (tg.x * MS + (KS > 1 ? 0 : sg % MS)) * 16 * MO;
  if (n0 >= p.N || m0 >= p.M) return;  // (never with KS > 1)
  device const uchar* w = W + ((size_t)nb * 32 * K + fr * 64 + c * 16) * F::B;
  device const uchar4* s = (device const uchar4*)S + (size_t)nb * (K / 4) + fr * 2 + (c >> 1);
  device const bfloat4* ar[MO * 2];
#pragma clang loop unroll(full)
  for (int j = 0; j < MO * 2; j++) ar[j] = (device const bfloat4*)(A + (size_t)min(m0 + fr + 8 * j, p.M - 1) * K + c * 16);
#pragma clang loop unroll(full)
  for (ushort i = 0; i < 16 * MO; i++) d[i] = 0;
  for (int g = KS > 1 ? sg : 0; g < K / 64; g += KS) {
    typename F::Run u[4];
    half hs[4];
    const uchar4 sb = F::B == 1 ? s[g * 16] : uchar4(0);
#pragma clang loop unroll(full)
    for (int i = 0; i < 4; i++) { u[i] = *(device const typename F::Run*)(w + ((size_t)g * 2048 + i * 512) * F::B); hs[i] = F::mscale(sb[i]); }
#pragma clang loop unroll(full)
    for (int h = 0; h < 2; h++) {
      auto a = op.template get_left_input_cooperative_tensor<bfloat, E, float>();
      auto b = op.template get_right_input_cooperative_tensor<bfloat, E, float>();
#pragma clang loop unroll(full)
      for (int v = 0; v < 2; v++) {
#pragma clang loop unroll(full)
        for (ushort i = 0; i < 4; i++) {
          const auto z = F::mul(F::dec(u[i], 2 * h + v), hs[i]);
          const ushort o = (v * 2 + (i >> 1)) * 8 + (i & 1) * 4;
          b[o] = z.x; b[o + 1] = z.y; b[o + 2] = z.z; b[o + 3] = z.w;
        }
#pragma clang loop unroll(full)
        for (ushort j = 0; j < MO * 2; j++) {
          const bfloat4 z = ar[j][g * 16 + 2 * h + v];
          const ushort o = ((j >> 1) * 2 + v) * 8 + (j & 1) * 4;
          a[o] = z.x; a[o + 1] = z.y; a[o + 2] = z.z; a[o + 3] = z.w;
        }
      }
      op.run(a, b, d);
    }
  }
  if (KS > 1) {
#pragma clang loop unroll(full)
    for (ushort i = 0; i < 16 * MO; i++) red[(sg * MO * 16 + i) * 32 + lane] = d[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg >= (uint)MO) return;
  }
#pragma clang loop unroll(full)
  for (ushort i = 0; i < (KS > 1 ? 16 : 16 * MO); i++) {
    const ushort e = KS > 1 ? sg * 16 + i : i;  // piece e / 8 = (rows, outputs), then row fr / fr + 8, then output
    const int n = n0 + ((e >> 3) & 1) * 16 + c * 4 + (e & 3), m = m0 + (e >> 4) * 16 + fr + ((e >> 2) & 1) * 8;
    if (m >= p.M || n >= p.N) continue;
    float v = 0;
    if (KS > 1) for (int z = 0; z < KS; z++) v += red[(z * MO * 16 + e) * 32 + lane]; else v = d[i];
    v *= F::out;
    const size_t o = (size_t)m * p.N + n;
    if (OUT == 1) ((device float*)Cv)[o] = v; else ((device bfloat*)Cv)[o] = bfloat(OUT == 2 ? w8_act(v, p.clamp) : v);
  }
}
#define NC_W8_BY1(NAME, F, MO, KS, MS, NS, O, OUT) template [[host_name("nc_w8_by_" NAME "_" #MO #KS #MS #NS "_" O)]] kernel void nc_w8_by<F, MO, KS, MS, NS, OUT>NC_W8_SIG(uint2);
#define NC_W8_BY2(NAME, F, MO, KS, MS, NS) NC_W8_BY1(NAME, F, MO, KS, MS, NS, "b", 0) NC_W8_BY1(NAME, F, MO, KS, MS, NS, "f", 1) NC_W8_BY1(NAME, F, MO, KS, MS, NS, "a", 2)
#define NC_W8_BY(MO, KS, MS, NS) NC_W8_BY2("bf16", W8Bf16, MO, KS, MS, NS) NC_W8_BY2("i8", W8Int8, MO, KS, MS, NS)
NC_W8_BY(1, 8, 1, 1) NC_W8_BY(1, 4, 1, 1) NC_W8_BY(2, 4, 1, 1) NC_W8_BY(2, 1, 2, 1) NC_W8_BY(2, 1, 4, 2)

// ---- prompt chunks (hundreds of rows): there the matrix unit's own speed is the limit (47 T multiply-adds a second for
// bf16 x bf16 and half x int8), so the op gets long runs and feeds itself.
// BF16: a block is a contiguous 64-column tensor, so the op reads it from memory itself. BM rows x 32 outputs, SG
// simdgroups. grid (ceil(M / BM), N / 32)
template <int BM, int SG, int OUT>
kernel void nc_w8_bd(device bfloat* A [[buffer(0)]], device bfloat* W [[buffer(1)]], device const uchar* S [[buffer(2)]],
                     device void* Cv [[buffer(3)]], constant W8Bk& p [[buffer(4)]], uint2 tg [[threadgroup_position_in_grid]]) {
  using namespace mpp::tensor_ops;
  using T2 = dextents<int32_t, 2>;
  constexpr auto desc = matmul2d_descriptor(BM, 32, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroups<SG>> op;
  const int K = p.K, m0 = tg.x * BM, n0 = tg.y * 32;
  tensor<device bfloat, T2, tensor_inline> a(A, T2(K, p.M));
  device bfloat* wb = W + (size_t)n0 * K;
  tensor<device bfloat, T2, tensor_inline> w0(wb, T2(64, 32));
  auto s0 = a.slice(0, m0);
  auto d = op.template get_destination_cooperative_tensor<decltype(s0), decltype(w0), float>();
  for (uint16_t i = 0; i < d.get_capacity(); i++) d[i] = 0;
  for (int g = 0; g < K / 64; g++) {
    auto sa = a.slice(g * 64, m0);
    tensor<device bfloat, T2, tensor_inline> w(wb + (size_t)g * 2048, T2(64, 32));
    op.run(sa, w, d);
  }
  for (uint16_t i = 0; i < d.get_capacity(); i++) {
    if (!d.is_valid_element(i)) continue;
    const auto ix = d.get_multidimensional_index(i);
    const int n = n0 + int(ix[0]), m = m0 + int(ix[1]);
    if (m >= p.M || n >= p.N) continue;
    const float v = d[i];
    const size_t o = (size_t)m * p.N + n;
    if (OUT == 1) ((device float*)Cv)[o] = v; else ((device bfloat*)Cv)[o] = bfloat(OUT == 2 ? w8_act(v, p.clamp) : v);
  }
}
#define NC_W8_BD1(BM, SG, O, OUT) template [[host_name("nc_w8_bd_bf16_" #BM "_" #SG "_" O)]] kernel void nc_w8_bd<BM, SG, OUT>(device bfloat*, device bfloat*, device const uchar*, device void*, constant W8Bk&, uint2);
#define NC_W8_BD(BM, SG) NC_W8_BD1(BM, SG, "b", 0) NC_W8_BD1(BM, SG, "f", 1) NC_W8_BD1(BM, SG, "a", 2)
NC_W8_BD(128, 4) NC_W8_BD(64, 1)

// INT8: two groups of 64 columns x 32 outputs are decoded into threadgroup memory once for all BM rows, then multiplied by
// the op's four simdgroups. (half x int8 straight from memory needs a partial result per 32 columns, scaled by the shader:
// no faster.) grid (ceil(M / BM), N / 32), 128 threads
template <int BM, int OUT>
kernel void nc_w8_bt(device bfloat* A [[buffer(0)]], device const uchar* W [[buffer(1)]], device const uchar* S [[buffer(2)]],
                     device void* Cv [[buffer(3)]], constant W8Bk& p [[buffer(4)]], uint2 tg [[threadgroup_position_in_grid]],
                     uint tid [[thread_index_in_threadgroup]]) {
  using namespace mpp::tensor_ops;
  using T2 = dextents<int32_t, 2>;
  using F = W8Int8;
  constexpr auto desc = matmul2d_descriptor(BM, 32, 128, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroups<4>> op;
  threadgroup half tw[32 * 128];
  const int K = p.K, m0 = tg.x * BM, n0 = tg.y * 32;
  tensor<device bfloat, T2, tensor_inline> a(A, T2(K, p.M));
  tensor<threadgroup half, T2, tensor_inline> w(tw, T2(128, 32));
  device const uchar* wb = W + (size_t)n0 * K;
  device const uchar* sb = S + (size_t)tg.y * K;
  auto s0 = a.slice(0, m0);
  auto d = op.template get_destination_cooperative_tensor<decltype(s0), decltype(w), float>();
  for (uint16_t i = 0; i < d.get_capacity(); i++) d[i] = 0;
  for (int g = 0; g < K / 64; g += 2) {
    for (int e = tid; e < 32 * 8; e += 128) {  // 16 columns of output n, from column 16 r of the pair of blocks
      const int n = e >> 3, r = e & 7, h = r >> 2;
      half4 z[4];
      if (g + h < K / 64) {
        const uint4 u = *(device const uint4*)(wb + (size_t)(g + h) * 2048 + n * 64 + (r & 3) * 16);
        const half hs = F::mscale(sb[(g + h) * 64 + ((n & 7) * 2 + ((r >> 1) & 1)) * 4 + (n >> 3)]);
        for (int v = 0; v < 4; v++) z[v] = F::mul(F::dec(u, v), hs);
      } else for (int v = 0; v < 4; v++) z[v] = 0;
      for (int v = 0; v < 4; v++) *(threadgroup half4*)(tw + n * 128 + r * 16 + v * 4) = z[v];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    auto sa = a.slice(g * 64, m0);
    op.run(sa, w, d);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  for (uint16_t i = 0; i < d.get_capacity(); i++) {
    if (!d.is_valid_element(i)) continue;
    const auto ix = d.get_multidimensional_index(i);
    const int n = n0 + int(ix[0]), m = m0 + int(ix[1]);
    if (m >= p.M || n >= p.N) continue;
    const float v = float(d[i]) * F::out;
    const size_t o = (size_t)m * p.N + n;
    if (OUT == 1) ((device float*)Cv)[o] = v; else ((device bfloat*)Cv)[o] = bfloat(OUT == 2 ? w8_act(v, p.clamp) : v);
  }
}
#define NC_W8_BT1(BM, O, OUT) template [[host_name("nc_w8_bt_i8_" #BM "_" O)]] kernel void nc_w8_bt<BM, OUT>(device bfloat*, device const uchar*, device const uchar*, device void*, constant W8Bk&, uint2, uint);
#define NC_W8_BT(BM) NC_W8_BT1(BM, "b", 0) NC_W8_BT1(BM, "f", 1) NC_W8_BT1(BM, "a", 2)
NC_W8_BT(128) NC_W8_BT(256)

// ---- at load: BF16 [N][K] -> blocks. grid (K / 32, ceil(N / 32) 32) threads, one a scale block; rows past N are zero.
template <bool I8>
kernel void nc_w8_pack(device const bfloat4* W [[buffer(0)]], device uchar* Q [[buffer(1)]], device uchar* S [[buffer(2)]],
                       constant W8Bk& p [[buffer(4)]], uint2 id [[thread_position_in_grid]]) {
  const size_t kb = p.K / 32, n = id.y, b = id.x;
  const size_t tile = n / 32, g = b / 2, nn = n % 32, o = (tile * p.K * 32 + g * 2048 + nn * 64 + (b & 1) * 32) / 4;
  bfloat4 v[8];
  float mx = 0;
  for (int i = 0; i < 8; i++) {
    v[i] = n < (size_t)p.N ? W[(n * kb + b) * 8 + i] : bfloat4(0);
    const float4 a = fabs(float4(v[i]));
    mx = max(mx, max(max(a.x, a.y), max(a.z, a.w)));
  }
  if (!I8) {
    for (int i = 0; i < 8; i++) ((device bfloat4*)Q)[o + i] = v[i];
    return;
  }
  // the scale: the smallest e5m3 value (x 2^-16) at or above mx / 127
  const uint h = as_type<ushort>(half(mx / 127.f * 0x1p16f));
  uint c = min((h + 0x7fu) >> 7, 0xf7u);
  if (float(as_type<half>(ushort(c << 7))) * 0x1p-16f * 127.5f < mx) c++;  // the half may have been rounded down
  c = max(c, 1u);
  S[tile * p.K + g * 64 + ((nn & 7) * 2 + (b & 1)) * 4 + (nn >> 3)] = uchar(c);
  const float is = 1.f / W8Int8::scale(uchar(c));
  for (int i = 0; i < 8; i++) ((device char4*)Q)[o + i] = char4(clamp(rint(float4(v[i]) * is), -127.f, 127.f));
}
template [[host_name("nc_w8_pack_bf16")]] kernel void nc_w8_pack<false>(device const bfloat4*, device uchar*, device uchar*, constant W8Bk&, uint2);
template [[host_name("nc_w8_pack_i8")]] kernel void nc_w8_pack<true>(device const bfloat4*, device uchar*, device uchar*, constant W8Bk&, uint2);
