// The CPU side (Mac Studio M5 Ultra, 64 GPU cores, 256 GB, 24 Dec 2026) of a decode round with many rows. nc_server scanned 262,144 logits a row
// with scalar loops, one row after another, while the GPU idled: 0.39 ms a row, 25 ms of a 125 ms round at 64 rows.
// These give the same picks as the loops they replace, with NEON, and par_rows runs a round's rows side by side.
#pragma once
#include <arm_neon.h>
#include <dispatch/dispatch.h>
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <utility>
#include <vector>

namespace fpick {

// f(i) for i in [0, n), in parallel. f must touch only row i's own state.
template <class F>
inline void par_rows(size_t n, F&& f) {
  if (n <= 1) { if (n) f((size_t)0); return; }
  auto* fp = &f;
  dispatch_apply(n, DISPATCH_APPLY_AUTO, ^(size_t i) { (*fp)(i); });
}

// The first index of the largest value, as `if (x[i] > x[best]) best = i` from index 0 finds it: a NaN never wins, and
// x[0] = NaN keeps index 0.
inline int argmax_first(const float* x, int n) {
  if (n <= 0 || x[0] != x[0]) return 0;
  float mx = x[0];
  int i = 0;
  if (n >= 32) {
    float32x4_t m[8];
    for (auto& v : m) v = vdupq_n_f32(x[0]);
    for (; i + 32 <= n; i += 32)
      for (int j = 0; j < 8; j++) m[j] = vmaxnmq_f32(m[j], vld1q_f32(x + i + 4 * j));
    for (int j = 1; j < 8; j++) m[0] = vmaxnmq_f32(m[0], m[j]);
    mx = vmaxnmvq_f32(m[0]);
  }
  for (; i < n; i++) if (x[i] > mx) mx = x[i];
  const float32x4_t q = vdupq_n_f32(mx);
  for (i = 0; i + 16 <= n; i += 16) {
    const uint32x4_t a = vorrq_u32(vceqq_f32(vld1q_f32(x + i), q), vceqq_f32(vld1q_f32(x + i + 4), q));
    const uint32x4_t b = vorrq_u32(vceqq_f32(vld1q_f32(x + i + 8), q), vceqq_f32(vld1q_f32(x + i + 12), q));
    if (vmaxvq_u32(vorrq_u32(a, b))) break;
  }
  for (; i < n; i++) if (x[i] == mx) return i;
  return 0;
}

// The k largest values as (value, index), descending, ties by lower index; NaN counts as -inf. A min-heap of the best k
// so far: once it has warmed up, almost every block of 16 is skipped by one comparison.
inline void top_k(const float* x, int n, int k, std::vector<std::pair<float, int>>& out) {
  k = std::min(k, n);
  out.clear();
  if (k <= 0) return;
  auto better = [](const std::pair<float, int>& a, const std::pair<float, int>& b) {
    return a.first > b.first || (a.first == b.first && a.second < b.second);
  };
  for (int i = 0; i < k; i++) out.push_back({x[i] == x[i] ? x[i] : -INFINITY, i});
  std::make_heap(out.begin(), out.end(), better);  // out[0] = the worst kept
  auto offer = [&](int i) {
    if (!(x[i] > out[0].first)) return;  // equal: the kept one has the lower index
    std::pop_heap(out.begin(), out.end(), better);
    out.back() = {x[i], i};
    std::push_heap(out.begin(), out.end(), better);
  };
  int i = k;
  for (; i < n && (i & 15); i++) offer(i);
  for (; i + 16 <= n; i += 16) {
    const float32x4_t t = vdupq_n_f32(out[0].first);
    const uint32x4_t a = vorrq_u32(vcgtq_f32(vld1q_f32(x + i), t), vcgtq_f32(vld1q_f32(x + i + 4), t));
    const uint32x4_t b = vorrq_u32(vcgtq_f32(vld1q_f32(x + i + 8), t), vcgtq_f32(vld1q_f32(x + i + 12), t));
    if (!vmaxvq_u32(vorrq_u32(a, b))) continue;
    for (int j = i; j < i + 16; j++) offer(j);
  }
  for (; i < n; i++) offer(i);
  std::sort_heap(out.begin(), out.end(), better);
}

// c gets every (x[i], i) with x[i] >= lo, in index order.
inline void at_least(const float* x, int n, float lo, std::vector<std::pair<float, int>>& c) {
  c.clear();
  const float32x4_t t = vdupq_n_f32(lo);
  int i = 0;
  for (; i + 16 <= n; i += 16) {
    const uint32x4_t a = vorrq_u32(vcgeq_f32(vld1q_f32(x + i), t), vcgeq_f32(vld1q_f32(x + i + 4), t));
    const uint32x4_t b = vorrq_u32(vcgeq_f32(vld1q_f32(x + i + 8), t), vcgeq_f32(vld1q_f32(x + i + 12), t));
    if (!vmaxvq_u32(vorrq_u32(a, b))) continue;
    for (int j = i; j < i + 16; j++) if (x[j] >= lo) c.push_back({x[j], j});
  }
  for (; i < n; i++) if (x[i] >= lo) c.push_back({x[i], i});
}

}  // namespace fpick
