// nc_share: the indexer's scan by entries that name the cache block of their keys (NemoChonk on the Mac; measured on a Mac Studio M5 Ultra, 64 GPU cores, 256 GB, 25 Dec 2026).
// Rows of one slot have its keys in common, and with KvPool many slots begin with the same blocks: each stretch of keys is
// read once for all the rows that have it (Model::scan_rows makes the entries). The score of nc_ix_score, sum_h w_h relu(q_h .
// k_s), to the bit (nx_ix_shared_r, nx_ix_own), or with its fp32 sums in another order (nx_ix_shared, on the matrix units).

// Stretches that 2..16 rows have, on the matrix units: 16 rows x 4 heads against 64 keys, all 128 dimensions in one op.
// grp [tg] = {place in `rows`, rows | the cache block that holds the keys << 8, first key, end}, up to 256 keys from a multiple of 256.
// A thread of a four-simdgroup 64 x 64 result has rows 32 mf + 16 (sg >> 1) + 8 r + fr and keys 32 nf + 16 (sg & 1) + 4 c
// + 0..3, in the order (mf, nf, r). The queries are laid out so that a thread's four rows are the four heads of one step
// row: head h of row r sits at (r & 7) + 16 (r >> 3) + 8 (h & 1) + 32 (h >> 1). grid (entries), 128 threads
// Which thread holds which result is the system's choice, not a promise. For f32 keys it is another one (macOS 27.2.1): they
// go to nx_ix_shared_r, and so do the others if the trial at start (nx_op_try, below) finds that it has changed for them.
struct NxShr { int ldq, ldk; float wscale; int sw; };
template <int QK> struct ShKey { typedef bfloat T; };
template <> struct ShKey<2> { typedef int8_t T; };
template <int QK>
kernel void nx_ix_shared(device const bfloat* Q [[buffer(0)]], device const bfloat* KW [[buffer(1)]], device void* Kv [[buffer(2)]],
                         device float* Sc [[buffer(3)]], constant NxShr& a [[buffer(4)]], device const int4* rt [[buffer(5)]],
                         device const float* KS [[buffer(6)]], device const int4* grp [[buffer(7)]], device const int* rows [[buffer(8)]],
                         uint tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                         uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  using namespace mpp::tensor_ops;
  using T2 = dextents<int32_t, 2>;
  using KT = typename ShKey<QK>::T;
  constexpr auto desc = matmul2d_descriptor(64, 64, 128, false, true, false);
  matmul2d<desc, execution_simdgroups<4>> op;
  threadgroup bfloat tq[64 * 128];
  const int4 g = grp[tg];
  const int n = g.y & 255;
  for (int e = tid; e < 64 * 32; e += 128) {  // four values each; rows past the last are zero
    const int m = e >> 5, r = (m & 7) | ((m >> 1) & 8), h = ((m >> 3) & 1) | ((m >> 4) & 2);
    *(threadgroup bfloat4*)(tq + e * 4) = r < n ? *(device const bfloat4*)(Q + (size_t)rows[g.x + r] * a.ldq + h * 128 + (e & 31) * 4) : bfloat4(0);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  tensor<threadgroup bfloat, T2, tensor_inline> ta(tq, T2(128, 64));
  const size_t base = (size_t)(g.y >> 8) * kBlk;
  device KT* K = (device KT*)Kv + base * 128;
  const int q4 = lane >> 2, fr = (q4 & 4) | ((lane >> 1) & 3), c = ((q4 & 2) | (lane & 1)) * 4;
  const int r = fr + 8 * (sg >> 1), n0 = (sg & 1) * 16 + c;  // this thread's row and first key
  const int t = rows[g.x + min(r, n - 1)], lim = r < n ? min(g.w, rt[t].y + 1) : 0;
  float w[4];
  for (int h = 0; h < 4; h++) w[h] = float(KW[(size_t)t * a.ldk + 128 + h]) * a.wscale;
  device float* out = Sc + (size_t)t * a.sw;
  for (int s1 = g.z; s1 < g.w; s1 += 64) {
    tensor<device KT, T2, tensor_inline> tk(K + (s1 - g.z) * 128, T2(128, 64), array<int, 2>{1, 128});
    auto d = op.template get_destination_cooperative_tensor<decltype(ta), decltype(tk), float>();
    op.run(ta, tk, d);
#pragma clang loop unroll(full)
    for (int nf = 0; nf < 2; nf++) {
      float4 v = 0;
#pragma clang loop unroll(full)
      for (int h = 0; h < 4; h++) {
        const int i = (h >> 1) * 16 + nf * 8 + (h & 1) * 4;
        v = fma(w[h], max(float4(d[i], d[i + 1], d[i + 2], d[i + 3]), 0.f), v);
      }
      const int s = s1 + nf * 32 + n0;
#pragma clang loop unroll(full)
      for (int e = 0; e < 4; e++) if (s + e < lim) out[s + e] = QK == 2 ? v[e] * KS[base + s - g.z + e] : v[e];
    }
  }
}
#define NX_SHR(N, Q) template [[host_name(N)]] kernel void nx_ix_shared<Q>(device const bfloat*, device const bfloat*, device void*, device float*, constant NxShr&, device const int4*, device const float*, device const int4*, device const int*, uint, uint, uint, uint);
NX_SHR("nx_ix_shared_b16", 1) NX_SHR("nx_ix_shared_q8", 2)

// The same stretches without the matrix units: nc_ix_score_t's arithmetic, a key read once for the (up to 16) rows, so the plain
// scan's bits. grid (entries), 256 threads: a simdgroup a key
template <int QK>
kernel void nx_ix_shared_r(device const bfloat* Q [[buffer(0)]], device const bfloat* KW [[buffer(1)]], device const void* Kv [[buffer(2)]],
                           device float* Sc [[buffer(3)]], constant NxShr& a [[buffer(4)]], device const int4* rt [[buffer(5)]],
                           device const float* KS [[buffer(6)]], device const int4* grp [[buffer(7)]], device const int* rows [[buffer(8)]],
                           uint tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
                           uint sg [[simdgroup_index_in_threadgroup]]) {
  const int4 g = grp[tg];
  const int n = g.y & 255;
  for (int s = g.z + sg; s < g.w; s += 8) {
    const size_t kr = (size_t)(g.y >> 8) * kBlk + s - g.z;
    float4 kv;
    if (QK == 0) kv = *(device const float4*)((device const float*)Kv + kr * 128 + lane * 4);
    else if (QK == 1) kv = float4(*(device const bfloat4*)((device const bfloat*)Kv + kr * 128 + lane * 4));
    else kv = float4(*(device const char4*)((device const char*)Kv + kr * 128 + lane * 4)) * KS[kr];
    for (int r = 0; r < n; r++) {
      const int t = rows[g.x + r];
      if (s > rt[t].y) continue;
      float score = 0;
#pragma clang loop unroll(full)
      for (int h = 0; h < 4; h++) {
        const float d = simd_sum(dot(float4(*(device const bfloat4*)(Q + (size_t)t * a.ldq + h * 128 + lane * 4)), kv));
        score = fma(float(KW[(size_t)t * a.ldk + 128 + h]) * a.wscale, max(d, 0.f), score);
      }
      if (lane == 0) Sc[(size_t)t * a.sw + s] = score;
    }
  }
}
#define NX_SHD(N, Q) template [[host_name(N)]] kernel void nx_ix_shared_r<Q>(device const bfloat*, device const bfloat*, device const void*, device float*, constant NxShr&, device const int4*, device const float*, device const int4*, device const int*, uint, uint, uint);
NX_SHD("nx_ix_shared_r", 0) NX_SHD("nx_ix_shared_r_b16", 1) NX_SHD("nx_ix_shared_r_q8", 2)

// Keys that one row has to itself. A simdgroup takes two keys at a time, so that its load is 512 bytes in a row (bf16
// keys): the memory's full speed, where one key a simdgroup (nc_ix_score_t) reaches about 60%. The same bits: a thread adds the
// two halves that two neighbours add there first.
// own [tg] = {row, first key, end, the cache block that holds them}, up to 128 keys from a multiple of 128. grid (entries), 256 threads
template <int QK>
kernel void nx_ix_own(device const bfloat* Q [[buffer(0)]], device const bfloat* KW [[buffer(1)]], device const void* Kv [[buffer(2)]],
                      device float* Sc [[buffer(3)]], constant NxShr& a [[buffer(4)]], device const int4* rt [[buffer(5)]],
                      device const float* KS [[buffer(6)]], device const int4* own [[buffer(7)]],
                      uint tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
                      uint sg [[simdgroup_index_in_threadgroup]]) {
  const int4 g = own[tg];
  const int t = g.x, half_ = lane >> 4, at = (lane & 15) * 8;
  const size_t base = (size_t)g.w * kBlk;
  float4 q[4][2];
  float w[4];
#pragma clang loop unroll(full)
  for (int h = 0; h < 4; h++) {
    device const bfloat4* p = (device const bfloat4*)(Q + (size_t)t * a.ldq + h * 128 + at);
    q[h][0] = float4(p[0]); q[h][1] = float4(p[1]);
    w[h] = float(KW[(size_t)t * a.ldk + 128 + h]) * a.wscale;
  }
  for (int s1 = g.y + sg * 2; s1 < g.z; s1 += 16) {
    const size_t kr = base + s1 % kBlk + half_;
    float4 k0, k1;
    if (QK == 0) { device const float4* p = (device const float4*)((device const float*)Kv + kr * 128 + at); k0 = p[0]; k1 = p[1]; }
    else if (QK == 1) { const uint4 z = *(device const uint4*)((device const bfloat*)Kv + kr * 128 + at); k0 = float4(as_type<bfloat4>(z.xy)); k1 = float4(as_type<bfloat4>(z.zw)); }
    else { device const char4* p = (device const char4*)((device const char*)Kv + kr * 128 + at); k0 = float4(p[0]) * KS[kr]; k1 = float4(p[1]) * KS[kr]; }
    float v = 0;
#pragma clang loop unroll(full)
    for (int h = 0; h < 4; h++) {
      const float d = dot(q[h][0], k0) + dot(q[h][1], k1);
      const float2 z = simd_sum(half_ ? float2(0, d) : float2(d, 0));
      v = fma(w[h], max(half_ ? z.y : z.x, 0.f), v);
    }
    if ((lane & 15) == 0 && s1 + half_ < g.z) Sc[(size_t)t * a.sw + s1 + half_] = v;
  }
}
#define NX_OWN(N, Q) template [[host_name(N)]] kernel void nx_ix_own<Q>(device const bfloat*, device const bfloat*, device const void*, device float*, constant NxShr&, device const int4*, device const float*, device const int4*, uint, uint, uint);
NX_OWN("nx_ix_own", 0) NX_OWN("nx_ix_own_b16", 1) NX_OWN("nx_ix_own_q8", 2)

// ---- nx_sortg2 (nc_fast.metal) with each expert's rows in the order of the step. There the order is the one in which threads
// reach an atomic counter: it changes from run to run, and with it the tile a row lands in (matrix units or row kernel), so its
// rounding. Here a pair's place is the number of the expert's pairs before it. grid 1, 512 threads
kernel void nx_sortg2s(device const int* idx [[buffer(0)]], device int* perm [[buffer(1)]], device int* inv [[buffer(2)]],
                       device int* pe [[buffer(3)]], device int4* grp [[buffer(4)]], device uint* args [[buffer(5)]],
                       constant NxSort2& a [[buffer(6)]], uint tid [[thread_index_in_threadgroup]],
                       uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup atomic_int cnt[512];
  threadgroup int start[512];
  threadgroup int3 tot[16];
  threadgroup ushort by[4096];
  atomic_store_explicit(&cnt[tid], 0, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  int e[8], q[8];
  const int np = min((a.R - (int)tid + 511) / 512, 8);  // R <= 4,096 pairs
  for (int i = 0; i < np; i++) { e[i] = idx[tid + i * 512]; q[i] = atomic_fetch_add_explicit(&cnt[e[i]], 1, memory_order_relaxed); }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const int n = atomic_load_explicit(&cnt[tid], memory_order_relaxed), rest = n % a.cap;
  const int3 k = int3(n, n / a.cap + (rest > a.few), rest > 0 && rest <= a.few);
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
  for (int i = 0; i < np; i++) by[start[e[i]] + q[i]] = tid + i * 512;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (int i = 0; i < np; i++) {
    const int p = tid + i * 512, s = start[e[i]], m = atomic_load_explicit(&cnt[e[i]], memory_order_relaxed);
    int o = s;
    for (int j = 0; j < m; j++) o += by[s + j] < p;
    perm[o] = p; inv[p] = o; pe[o] = e[i];
  }
  if (tid == 0) { args[0] = 32; args[1] = all.x; args[2] = 1; args[3] = 64; args[4] = all.y; args[5] = 1; }
}

// ---- does the matrix op treat registers the way our kernels take it to? (Model::try_ops, at start)
// matmul2d spreads a cooperative operand or result over the threads as it likes. Kernels that take tensors from memory and ask
// for a result's index are safe. These build on the way macOS 27.2 does it for their types and shapes:
//   a  16 x 32 x 16, half x half, one simdgroup: operands fed by thread index, results read by index
//      nx_att_nax*, nx_ix_score*, nx_w1_bx, nx_pg1_*, nx_pg2_*
//   b  16 or 32 x 32 x 32, bf16 x bf16 or half, one simdgroup: operands fed and results read by thread index      nc_w8_by_*
//   c  64 x 64 x 128, bf16 x bf16 or int8 tensors, four simdgroups: results read by thread index                  nx_ix_shared_*
// Each is tried here on a product of small whole numbers, whose sums are exact, used as those kernels use it. A thread adds 65536
// to its sum and 1 for each wrong result.
inline int nx_tv(uint r, uint k) {  // -15 .. 15; no two rows, outputs or columns alike, so none can trade places unseen
  uint x = (r * 2654435761u) ^ (k * 2246822519u);
  x ^= x >> 15;
  x *= 3266489917u;
  return int((x >> 16) % 31) - 15;
}
template <int M, int K, typename L, typename R, bool INDEX>
kernel void nx_op_try(device atomic_int* sum [[buffer(0)]], uint lane [[thread_index_in_simdgroup]]) {
  using namespace mpp::tensor_ops;
  constexpr auto desc = matmul2d_descriptor(M, 32, K, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroup> op;
  auto a = op.template get_left_input_cooperative_tensor<L, R, float>();
  auto b = op.template get_right_input_cooperative_tensor<L, R, float>();
  auto d = op.template get_destination_cooperative_tensor<remove_addrspace_t<decltype(a)>, remove_addrspace_t<decltype(b)>, float>();
  const int q = lane >> 2, fr = (q & 4) | ((lane >> 1) & 3), c = (q & 2) | (lane & 1), kp = K / 16;
  // 16 x 16 pieces of 8 elements a thread: rows (outputs) fr and fr + 8, columns 4 c .. 4 c + 3; left (rows, columns), right
  // (columns, outputs), result (rows, outputs)
  for (ushort i = 0; i < M * K / 32; i++) a[i] = L(nx_tv((i >> 3) / kp * 16 + ((i >> 2) & 1) * 8 + fr, (i >> 3) % kp * 16 + c * 4 + (i & 3)));
  for (ushort i = 0; i < K; i++) b[i] = R(nx_tv(((i >> 3) & 1) * 16 + ((i >> 2) & 1) * 8 + fr + 64, (i >> 4) * 16 + c * 4 + (i & 3)));
  for (ushort i = 0; i < M; i++) d[i] = 1;
  op.run(a, b, d);
  int bad = a.get_capacity() != M * K / 32 || b.get_capacity() != K || d.get_capacity() != M;
  for (ushort i = 0; i < M; i++) {
    int m = (i >> 4) * 16 + ((i >> 2) & 1) * 8 + fr, n = ((i >> 3) & 1) * 16 + c * 4 + (i & 3);
    if (INDEX) { const auto ix = d.get_multidimensional_index(i); m = ix[1]; n = ix[0]; }
    int want = 1;
    for (int k = 0; k < K; k++) want += nx_tv(m, k) * nx_tv(n + 64, k);
    bad += d[i] != float(want);
  }
  atomic_fetch_add_explicit(sum, 65536 + bad, memory_order_relaxed);
}
template <typename KT>
kernel void nx_op_try4(device atomic_int* sum [[buffer(0)]], device KT* keys [[buffer(1)]], uint tid [[thread_index_in_threadgroup]],
                       uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  using namespace mpp::tensor_ops;
  using T2 = dextents<int32_t, 2>;
  constexpr auto desc = matmul2d_descriptor(64, 64, 128, false, true, false);
  matmul2d<desc, execution_simdgroups<4>> op;
  threadgroup bfloat tq[64 * 128];
  for (int e = tid; e < 64 * 128; e += 128) { tq[e] = bfloat(nx_tv(e >> 7, e & 127)); keys[e] = KT(nx_tv((e >> 7) + 64, e & 127)); }
  threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
  tensor<threadgroup bfloat, T2, tensor_inline> ta(tq, T2(128, 64));
  tensor<device KT, T2, tensor_inline> tk(keys, T2(128, 64), array<int, 2>{1, 128});
  auto d = op.template get_destination_cooperative_tensor<decltype(ta), decltype(tk), float>();
  op.run(ta, tk, d);
  const int q = lane >> 2, fr = (q & 4) | ((lane >> 1) & 3), c = (q & 2) | (lane & 1);
  int bad = d.get_capacity() != 32;
  for (ushort i = 0; i < 32; i++) {
    const int m = 32 * (i >> 4) + 16 * int(sg >> 1) + 8 * ((i >> 2) & 1) + fr, n = 32 * ((i >> 3) & 1) + 16 * int(sg & 1) + c * 4 + (i & 3);
    int want = 0;
    for (int k = 0; k < 128; k++) want += nx_tv(m, k) * nx_tv(n + 64, k);
    bad += d[i] != float(want);
  }
  atomic_fetch_add_explicit(sum, 65536 + bad, memory_order_relaxed);
}
#define NX_TRY(N, M, K, L, R, X) template [[host_name(N)]] kernel void nx_op_try<M, K, L, R, X>(device atomic_int*, uint);
#define NX_TRY4(N, T) template [[host_name(N)]] kernel void nx_op_try4<T>(device atomic_int*, device T*, uint, uint, uint);
NX_TRY("nx_op_try_a", 16, 16, half, half, true)
NX_TRY("nx_op_try_b_bf16_1", 16, 32, bfloat, bfloat, false) NX_TRY("nx_op_try_b_bf16_2", 32, 32, bfloat, bfloat, false)
NX_TRY("nx_op_try_b_i8_1", 16, 32, bfloat, half, false) NX_TRY("nx_op_try_b_i8_2", 32, 32, bfloat, half, false)
NX_TRY4("nx_op_try_c_b16", bfloat) NX_TRY4("nx_op_try_c_q8", int8_t)
