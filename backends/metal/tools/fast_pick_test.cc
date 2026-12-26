// fast_pick_test: fast_pick.h against the loops and the sort it replaced: ties, NaN, infinities, short rows. Host-only.
// Also (pr60 review, 26 Dec): the scalar fallback (fpick::scalar, what a build without NEON uses) against the same loops;
// edge rows (+0 / -0 at the maximum, quiet and signalling NaN in every block position and the tail, all-equal rows,
// top_k >= the row length); and srv::sample / lproc::pick against VERBATIM copies of the code they replaced (9d0ea4e),
// seeded, with ties at and next to the k-th place, values that become equal only after the division by the temperature,
// and rows sampled side by side through fpick::par_rows (each with its own request) against one after another.
#include "core/json.h"
#include "core/logits_proc.h"
#include "core/srv_proto.h"
#include "core/fast_pick.h"
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>

static int bad = 0, n = 0;
static void check(bool ok, const char* what, int rep) {
  n++;
  if (!ok && ++bad <= 20) printf("%s differs, case %d\n", what, rep);
}

namespace old {  // verbatim from 9d0ea4e (src/core/logits_proc.h lproc::pick, src/core/srv_proto.h srv::sample, non-ds)
inline int pick(const float* x, int V, float temp, float top_p, int top_k, float min_p, std::mt19937_64& rng) {
  int best = 0;
  for (int i = 1; i < V; i++) if (x[i] > x[best]) best = i;
  if (temp <= 0 || !std::isfinite(x[best])) return best;
  float lo = x[best] - sampling::kSpan * temp;
  if (min_p > 0) lo = std::max(lo, x[best] + temp * std::log(min_p));
  static thread_local std::vector<std::pair<float, int>> c;
  c.clear();
  for (int i = 0; i < V; i++) if (x[i] >= lo) c.push_back({x[i], i});
  const int t = sampling::draw(c, temp, top_p, top_k, rng);
  return t < 0 ? best : t;
}
inline int sample(const float* lg, int V, srv::Stream& r) {
  if (r.temperature > 0.f && (r.top_k <= 0 || r.top_k > 1024))
    return old::pick(lg, V, r.temperature, r.top_p, r.top_k, 0, r.rng);
  int best = 0;
  for (int i = 1; i < V; i++) if (lg[i] > lg[best]) best = i;
  if (r.temperature <= 0.f) return best;
  std::vector<std::pair<float, int>> c(V);
  for (int i = 0; i < V; i++) c[i] = {lg[i] / r.temperature, i};
  const int k = std::min(std::min(r.top_k, V), 1024);  // top_k is 1..1024 here
  std::partial_sort(c.begin(), c.begin() + k, c.end(), [](auto& a, auto& b) { return a.first > b.first; });
  double mx = c[0].first, sum = 0;
  std::vector<double> p(k);
  for (int i = 0; i < k; i++) sum += p[i] = std::exp(c[i].first - mx);
  double cum = 0;
  int kk = k;
  for (int i = 0; i < k; i++) { cum += p[i] / sum; if (cum >= r.top_p) { kk = i + 1; break; } }
  double tot = 0;
  for (int i = 0; i < kk; i++) tot += p[i];
  double u = std::uniform_real_distribution<double>(0, tot)(r.rng);
  for (int i = 0; i < kk; i++) { u -= p[i]; if (u <= 0) return c[i].second; }
  return c[kk - 1].second;
}
}  // namespace old

static int ref_argmax(const float* x, int len) {
  int best = 0;
  for (int i = 1; i < len; i++) if (x[i] > x[best]) best = i;
  return best;
}

// Every scan (NEON and scalar) against the loops, on x[0, len).
static void scans(const std::vector<float>& x, int len, int rep, std::vector<std::pair<float, int>>& a,
                  std::vector<std::pair<float, int>>& b) {
  const int best = ref_argmax(x.data(), len);
  check(fpick::argmax_first(x.data(), len) == best, "argmax_first", rep);
  check(fpick::scalar::argmax_first(x.data(), len) == best, "scalar::argmax_first", rep);
  // the maximum's softmax probability, NaNs left out; 0 where the maximum is not finite (z is a NaN then, or nothing)
  double z = 0;
  for (int i = 0; i < len; i++) if (x[i] == x[i]) z += std::exp((double)x[i] - x[best]);
  const float p1 = z >= 1 ? (float)(1 / z) : 0;
  const fpick::Pick pv = fpick::argmax_prob(x.data(), len), ps = fpick::scalar::argmax_prob(x.data(), len);
  check(pv.id == best && std::fabs(pv.p - p1) < 1e-3f, "argmax_prob", rep);
  check(ps.id == best && std::fabs(ps.p - p1) < 1e-3f, "scalar::argmax_prob", rep);
  // the index must also be the same bits: +0 / -0 at the maximum are equal, the first one wins
  for (float lo : {x[best] == x[best] ? x[best] - 3 : 0.f, x[best], -INFINITY}) {
    a.clear();
    for (int i = 0; i < len; i++) if (x[i] >= lo) a.push_back({x[i], i});
    fpick::at_least(x.data(), len, lo, b);
    check(a.size() == b.size() && std::equal(a.begin(), a.end(), b.begin(), [](auto& p, auto& q) {
            return p.second == q.second && memcmp(&p.first, &q.first, 4) == 0; }), "at_least", rep);
    fpick::scalar::at_least(x.data(), len, lo, b);
    check(a == b, "scalar::at_least", rep);
  }
  a.clear();
  for (int i = 0; i < len; i++) a.push_back({x[i] == x[i] ? x[i] : -INFINITY, i});
  std::sort(a.begin(), a.end(), [](auto& p, auto& q) { return p.first > q.first || (p.first == q.first && p.second < q.second); });
  for (int k : {1, 2, 16, 17, 20, 65, 1024, 1025, len - 1, len, len + 1, 2 * len}) {
    if (k <= 0) continue;
    const size_t want = (size_t)std::min(k, len);
    fpick::top_k(x.data(), len, k, b);
    check(b.size() == want && std::equal(b.begin(), b.end(), a.begin(), [](auto& p, auto& q) { return p.second == q.second; }), "top_k", rep);
    fpick::scalar::top_k(x.data(), len, k, b);
    check(b.size() == want && std::equal(b.begin(), b.end(), a.begin(), [](auto& p, auto& q) { return p.second == q.second; }), "scalar::top_k", rep);
  }
}

// srv::sample (as nc / ink / hy4 / glm5f call it) and lproc::pick against old::, `draws` seeded draws on one row: the
// same token every time and the generators in the same state afterwards.
static void samplers(const std::vector<float>& x, int rep, float T, float top_p, int top_k, uint64_t seed, int draws = 6) {
  srv::Stream r1, r2;
  r1.temperature = r2.temperature = T;
  r1.top_p = r2.top_p = top_p;
  r1.top_k = r2.top_k = top_k;
  r1.rng.seed(seed);
  r2.rng.seed(seed);
  bool same = true;
  for (int d = 0; d < draws; d++) same &= srv::sample(srv::kInk, x.data(), (int)x.size(), r1) == old::sample(x.data(), (int)x.size(), r2);
  check(same && r1.rng == r2.rng, "srv::sample", rep);
  std::mt19937_64 g1(seed), g2(seed);
  same = true;
  for (float min_p : {0.f, 0.05f})
    for (int d = 0; d < 3; d++)
      same &= lproc::pick(x.data(), (int)x.size(), T, top_p, top_k, min_p, g1) == old::pick(x.data(), (int)x.size(), T, top_p, top_k, min_p, g2);
  check(same && g1 == g2, "lproc::pick", rep);
}

int main() {
  const int V = 262144;
  std::mt19937_64 g(7);
  std::normal_distribution<float> nd(0, 3);
  std::vector<float> x(V);
  std::vector<std::pair<float, int>> a, b;
  const float qnan = std::numeric_limits<float>::quiet_NaN(), snan = std::numeric_limits<float>::signaling_NaN();
  // 1. the contributor's random rows (60 kinds), now also through the scalar versions and more k
  for (int rep = 0; rep < 60; rep++) {
    for (auto& v : x) v = nd(g);
    if (rep % 3 == 1) for (auto& v : x) v = std::round(v);  // many ties
    if (rep % 7 == 2) for (int j = 0; j < 50; j++) x[g() % V] = NAN;
    if (rep % 7 == 3) for (int j = 0; j < 50; j++) x[g() % V] = -INFINITY;
    if (rep % 11 == 4) x[g() % V] = INFINITY;
    if (rep % 13 == 5) x[0] = NAN;
    if (rep % 17 == 6) for (auto& v : x) v = -INFINITY;
    if (rep % 19 == 7) for (auto& v : x) v = rep & 1 ? 0.f : -0.f;
    for (int len : {rep % 6 ? 4096 + (int)(g() % 64) : V, 1 + (int)(g() % 100), 1000 + (int)(g() % 1000)}) scans(x, len, rep, a, b);
  }
  // 2. edge rows, on a short row (every block / tail position reachable) and a full one
  int rep = 1000;
  for (int len : {37, 100, 4099, 70001}) {
    std::vector<float> y(len);
    auto fill = [&] { for (auto& v : y) v = nd(g) - 20.f; };  // all < 0
    // +0 / -0 as the maximum, in both orders, at every pair of positions in the first 40 (both scans, the tail too)
    const bool full = len > 5000;  // longer rows: fewer positions (each scan sorts the whole row for its reference)
    const int edge = full ? 3 : len > 1000 ? 17 : 40;  // 17: one block of 16 and the next value
    for (int p = 0; p < std::min(len, edge); p++)
      for (int q2 : {p + 1, p + 5, p + 17, len - 1}) {
        if (q2 >= len || q2 <= p) continue;
        for (int o = 0; o < 2; o++) { fill(); y[p] = o ? 0.f : -0.f; y[q2] = o ? -0.f : 0.f; scans(y, len, rep++, a, b); }
      }
    // a quiet / signalling NaN at each position of the first 40, the last 40, and right after the maximum
    for (float nanv : {qnan, snan})
      for (int p = 0; p < len; p += (p < edge || p >= len - edge) ? 1 : std::max(1, len / (full ? 4 : 16))) {
        fill();
        y[p] = nanv;
        scans(y, len, rep++, a, b);
        const int m = (p + 1) % len;
        y[m] = 5.f;  // the maximum just after (or, at the end, at 0)
        scans(y, len, rep++, a, b);
      }
    // all-equal rows
    for (float c : {0.f, -0.f, 1.5f, -7.25f, -INFINITY, INFINITY}) { std::fill(y.begin(), y.end(), c); scans(y, len, rep++, a, b); }
    // only NaN (quiet / signalling), and -inf with one NaN at 0
    std::fill(y.begin(), y.end(), qnan); scans(y, len, rep++, a, b);
    std::fill(y.begin(), y.end(), snan); scans(y, len, rep++, a, b);
    std::fill(y.begin(), y.end(), -INFINITY); y[0] = qnan; scans(y, len, rep++, a, b);
  }
  // 3. the samplers against the code they replaced
  rep = 5000;
  const int Vs = 16384;
  std::vector<float> s(Vs);
  for (int it = 0; it < 12; it++) {
    for (auto& v : s) v = nd(g);
    for (int top_k : {1, 2, 20, 64, 1024}) {
      std::vector<float> t = s;
      std::vector<std::pair<float, int>> ord;
      fpick::scalar::top_k(t.data(), Vs, top_k + 2, ord);
      const int ik = ord[top_k - 1].second, ik1 = ord[top_k].second;   // the k-th and the (k+1)-th
      const int kind = it % 6;
      if (kind == 1) t[ik1] = t[ik];                                  // tie between the k-th and the (k+1)-th
      if (kind == 2 && top_k > 1) t[ord[top_k - 2].second] = t[ik];   // tie inside the k
      if (kind == 3) { t[ik] = 0.f; t[ik1] = -0.f; for (auto& v : t) if (v > 0.f && &v != &t[ik]) v = -v - 1.f; for (int j = 0; j < top_k - 1; j++) t[ord[j].second] = 10.f + j; }  // +0 / -0 at the k-th place
      if (kind == 4) t[ik1] = std::nextafter(t[ik], -INFINITY);       // distinct logits, equal or not after / T
      if (kind == 5) t[(g() % Vs)] = qnan;                            // a NaN somewhere in the row
      for (float T : {0.f, 0.3f, 0.7f, 1.0f, 3.0f, 1e-30f, 1e30f})
        for (float top_p : {1.f, 0.95f, 0.5f})
          samplers(t, rep++, T, top_p, top_k, 1000 + it);
    }
    for (int top_k : {0, 1025}) samplers(s, rep++, 0.8f, 0.95f, top_k, 77 + it);  // lproc::pick's route
  }
  // 4. rows side by side (nc_server's plain round): per-row requests through par_rows == one after another
  {
    const int R = 64, Vr = 8192;
    std::vector<float> rows((size_t)R * Vr);
    for (auto& v : rows) v = nd(g);
    for (int j = 0; j < R; j += 5) rows[(size_t)j * Vr + 3] = rows[(size_t)j * Vr + 4];  // some rows with ties (the sort route)
    std::vector<srv::Stream> p(R), q(R);
    for (int j = 0; j < R; j++) {
      for (auto* r : {&p[j], &q[j]}) {
        r->temperature = j % 4 == 0 ? 0.f : 0.8f;
        static const int ks[] = {0, 20, 1024, 1025};
        r->top_k = ks[j % 4];
        r->top_p = 0.95f;
        r->rng.seed(100 + j);
      }
      if (j % 8 == 3)  // processed requests too (lproc::sample_active, each with its own state)
        for (auto* r : {&p[j], &q[j]}) {
          lproc::parse(json::parse(R"({"presence_penalty":1.5,"min_p":0.05})"), r->proc, Vr);
          r->prompt = {1, 2, 3};
          r->pst.init(r->proc, r->prompt, Vr);
        }
    }
    bool same = true;
    for (int step = 0; step < 20; step++) {
      std::vector<int> par(R, -1), ser(R, -1);
      fpick::par_rows(R, [&](size_t j) { par[j] = srv::sample(srv::kInk, rows.data() + j * Vr, Vr, p[j]); });
      for (int j = 0; j < R; j++) ser[j] = srv::sample(srv::kInk, rows.data() + (size_t)j * Vr, Vr, q[j]);
      same &= par == ser;
      for (int j = 0; j < R; j++) {
        same &= p[j].rng == q[j].rng;
        for (auto* r : {&p[j], &q[j]}) { r->gen.push_back(par[j]); r->pst.note(r->proc, par[j]); }
      }
    }
    check(same, "par_rows srv::sample", 0);
  }
  std::vector<int> hit(1000);
  fpick::par_rows(hit.size(), [&](size_t i) { hit[i]++; });
  check(std::count(hit.begin(), hit.end(), 1) == 1000, "par_rows", 0);
  printf("fast_pick_test: %d checks, %d failed (NEON scans: %s)\n", n, bad, FPICK_NEON ? "yes" : "no, scalar");
  return bad != 0;
}
