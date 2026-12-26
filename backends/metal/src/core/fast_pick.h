// Picking the next token from a row of logits without a scalar loop or a sort over the vocabulary (NEON), and rows side by side.
// Each function returns what the loop it replaces returned (tools/fast_pick_test.cc), so replies and seeds don't change
// (argmax_prob replaced none: it rates a drafter's guesses).
// Without NEON (an x86 build, or FPICK_SCALAR=1 at compile time) the public functions are the scalar loops in fpick::scalar,
// which are also compiled on every platform so tools/fast_pick_test.cc can check them against the NEON scans.
#pragma once
#if defined(__ARM_NEON) && !defined(FPICK_SCALAR)
#include <arm_neon.h>
#define FPICK_NEON 1
#else
#define FPICK_NEON 0
#endif
#ifdef __APPLE__
#include <dispatch/dispatch.h>
#endif
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <utility>
#include <vector>

namespace fpick {

struct Pick { int id; float p; };  // argmax_prob: a token and its softmax probability

// The scalar versions: the loops the NEON scans replaced (argmax, at_least) and the same heap without the block skip.
namespace scalar {
inline int argmax_first(const float* x, int n) {
  int best = 0;
  for (int i = 1; i < n; i++) if (x[i] > x[best]) best = i;
  return best;
}
inline void top_k(const float* x, int n, int k, std::vector<std::pair<float, int>>& out) {
  k = std::min(k, n);
  out.clear();
  if (k <= 0) return;
  auto better = [](const std::pair<float, int>& a, const std::pair<float, int>& b) {
    return a.first > b.first || (a.first == b.first && a.second < b.second);
  };
  for (int i = 0; i < k; i++) out.push_back({x[i] == x[i] ? x[i] : -INFINITY, i});
  std::make_heap(out.begin(), out.end(), better);
  for (int i = k; i < n; i++) {
    if (!(x[i] > out[0].first)) continue;
    std::pop_heap(out.begin(), out.end(), better);
    out.back() = {x[i], i};
    std::push_heap(out.begin(), out.end(), better);
  }
  std::sort_heap(out.begin(), out.end(), better);
}
inline void at_least(const float* x, int n, float lo, std::vector<std::pair<float, int>>& c) {
  c.clear();
  for (int i = 0; i < n; i++) if (x[i] >= lo) c.push_back({x[i], i});
}
inline Pick argmax_prob(const float* x, int n) {
  const int id = argmax_first(x, n);
  float sum = 0;
  for (int i = 0; i < n; i++) if (x[i] == x[i]) sum += std::exp(x[i] - x[id]);
  return {id, sum >= 1 ? 1 / sum : 0};  // 0 also where x[id] is not finite: the sum is a NaN then
}
}  // namespace scalar

#if FPICK_NEON
// A compare mask the compiler must keep as it is. Without it clang -O2 turns (a > t) | (b > t) into max(a, b) > t
// (FMAXNM), and FMAXNM returns NaN for a signalling NaN, so one in a block of 16 hid every other value of the block from
// the block test (at_least dropped candidates, top_k skipped blocks; found by tools/fast_pick_test.cc).
inline uint32x4_t mask_(uint32x4_t v) {
  __asm__("" : "+w"(v));
  return v;
}
#endif

// f(i) for i in [0, n), side by side on a Mac, one after another elsewhere. f may touch only what belongs to i.
template <class F>
inline void par_rows(size_t n, F&& f) {
#ifdef __APPLE__
  if (n > 1) {
    auto* fp = &f;
    dispatch_apply(n, DISPATCH_APPLY_AUTO, ^(size_t i) { (*fp)(i); });
    return;
  }
#endif
  for (size_t i = 0; i < n; i++) f(i);
}

// The first index of the largest value, as `if (x[i] > x[best]) best = i` from index 0 finds it: a NaN never wins, and
// x[0] = NaN keeps index 0.
#if FPICK_NEON
inline int argmax_first(const float* x, int n) {
  if (n <= 0 || x[0] != x[0]) return 0;
  int i = 0;
  float32x4_t a0 = vdupq_n_f32(x[0]), a1 = a0, a2 = a0, a3 = a0;
  for (; i + 16 <= n; i += 16) {
    a0 = vmaxq_f32(a0, vld1q_f32(x + i)), a1 = vmaxq_f32(a1, vld1q_f32(x + i + 4));
    a2 = vmaxq_f32(a2, vld1q_f32(x + i + 8)), a3 = vmaxq_f32(a3, vld1q_f32(x + i + 12));
  }
  float mx = vmaxvq_f32(vmaxq_f32(vmaxq_f32(a0, a1), vmaxq_f32(a2, a3)));
  // FMAX keeps any NaN, and a row with one is taken the scalar way (a NaN never wins there). FMAXNM, which skips a quiet
  // NaN, is wrong for a signalling one: it returns a quiet NaN, which the next FMAXNM drops together with the lane's
  // maximum so far (pr60 review: fast_pick_test's signalling-NaN rows). Logits with a NaN are not a fast path.
  if (mx != mx) return scalar::argmax_first(x, n);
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

// argmax_first and that value's softmax probability, to about 1e-3: how sure a drafter is of its token. A NaN counts as nothing.
inline Pick argmax_prob(const float* x, int n) {
  const int id = argmax_first(x, n);
  const float32x4_t mx = vdupq_n_f32(x[id]);
  // exp(v) for v <= 0: 2^(v / ln 2), the fraction by a polynomial; below 2^-64 it counts as nothing. FMAX hands a NaN on
  const auto ex = [](float32x4_t v) {
    const float32x4_t t = vmaxq_f32(vmulq_n_f32(v, 1.44269504f), vdupq_n_f32(-64.f)), fl = vrndmq_f32(t), f = vsubq_f32(t, fl);
    float32x4_t q = vfmaq_f32(vdupq_n_f32(0.0558f), vdupq_n_f32(0.0096f), f);
    q = vfmaq_f32(vdupq_n_f32(0.24015f), q, f);
    q = vfmaq_f32(vdupq_n_f32(0.69315f), q, f);
    q = vfmaq_f32(vdupq_n_f32(1.f), q, f);
    return vreinterpretq_f32_s32(vaddq_s32(vreinterpretq_s32_f32(q), vshlq_n_s32(vcvtq_s32_f32(fl), 23)));
  };
  float32x4_t s[4] = {vdupq_n_f32(0), vdupq_n_f32(0), vdupq_n_f32(0), vdupq_n_f32(0)};
  int i = 0;
  for (; i + 16 <= n; i += 16)
    for (int j = 0; j < 4; j++) s[j] = vaddq_f32(s[j], ex(vsubq_f32(vld1q_f32(x + i + 4 * j), mx)));
  float sum = vaddvq_f32(vaddq_f32(vaddq_f32(s[0], s[1]), vaddq_f32(s[2], s[3])));
  if (sum != sum) return scalar::argmax_prob(x, n);  // a NaN in the row, or a maximum that is not finite
  for (; i < n; i++) if (x[i] == x[i]) sum += std::exp(x[i] - x[id]);
  return {id, sum >= 1 ? 1 / sum : 0};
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
    const uint32x4_t a = vorrq_u32(mask_(vcgtq_f32(vld1q_f32(x + i), t)), mask_(vcgtq_f32(vld1q_f32(x + i + 4), t)));
    const uint32x4_t b = vorrq_u32(mask_(vcgtq_f32(vld1q_f32(x + i + 8), t)), mask_(vcgtq_f32(vld1q_f32(x + i + 12), t)));
    if (!vmaxvq_u32(vorrq_u32(a, b))) continue;
    for (int j = i; j < i + 16; j++) offer(j);
  }
  for (; i < n; i++) offer(i);
  std::sort_heap(out.begin(), out.end(), better);
}

// c gets every (x[i], i) with x[i] >= lo, in index order. One push_back in the code, for blocks and tail alike: GCC inlines it
// then even at -O1. As a call it costs 2 us a candidate under ASan on Linux, and lproc_test ran past its ten minutes in CI.
inline void at_least(const float* x, int n, float lo, std::vector<std::pair<float, int>>& c) {
  c.clear();
  const float32x4_t t = vdupq_n_f32(lo);
  for (int i = 0; i < n; i += 16) {
    const int end = std::min(i + 16, n);
    if (end - i == 16) {
      const uint32x4_t a = vorrq_u32(mask_(vcgeq_f32(vld1q_f32(x + i), t)), mask_(vcgeq_f32(vld1q_f32(x + i + 4), t)));
      const uint32x4_t b = vorrq_u32(mask_(vcgeq_f32(vld1q_f32(x + i + 8), t)), mask_(vcgeq_f32(vld1q_f32(x + i + 12), t)));
      if (!vmaxvq_u32(vorrq_u32(a, b))) continue;
    }
    for (int j = i; j < end; j++) if (x[j] >= lo) c.push_back({x[j], j});
  }
}
#else
inline int argmax_first(const float* x, int n) { return scalar::argmax_first(x, n); }
inline Pick argmax_prob(const float* x, int n) { return scalar::argmax_prob(x, n); }
inline void top_k(const float* x, int n, int k, std::vector<std::pair<float, int>>& out) { scalar::top_k(x, n, k, out); }
inline void at_least(const float* x, int n, float lo, std::vector<std::pair<float, int>>& c) { scalar::at_least(x, n, lo, c); }
#endif

}  // namespace fpick
