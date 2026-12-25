// How much to draft in a round (Mac Studio M5 Ultra, 64 GPU cores, 256 GB, 24 Dec 2026). Host only: tools/nx_policy_sim.cc runs it on recorded drafts.
//
// The drafter gives each draft a probability. It is a little sure of itself (of the drafts it gives 0.8, 0.64 stay), so what
// it says is translated into how often such drafts did stay. Then a draft row's worth is known before it is verified: the
// product of the probabilities up to it. A row is worth verifying while that exceeds what its GPU time could earn elsewhere,
//     (tokens a ms this load runs at) x (ms the row adds to the step),
// and another drafter pass is worth running while the drafts it gives exceed that by more than the pass costs. All prices are
// measured while serving. A step's time by rows has cliffs (kernels change with the row count) and depends on text, context
// and machine, so the table is not trusted where nothing was measured: now and then a round runs plain, or at the row count
// that was looked at longest ago.
#pragma once
#include <algorithm>
#include <vector>

namespace nc {

struct DraftPolicy {
  static constexpr int kMax = 7;
  static constexpr double kHost = 0.5;  // ms of a round outside the step and the drafter
  struct Point { int rows; double ms; long last = -1; };  // last: the round that measured it (-1: a start value)
  // step time by rows, on both sides of the counts where kernels change (start: nc_test costs, build-h, int8 dense weights,
  // mixed text, 2,200 keys)
  std::vector<Point> t{{1, 6.7}, {2, 7.3}, {3, 8.1}, {4, 8.9}, {6, 9.8}, {8, 11}, {9, 11.6}, {12, 13.3}, {16, 16}, {17, 16.4}, {24, 19.6}, {32, 23},
                       {33, 23.5}, {48, 31}, {64, 37}, {65, 37.3}, {96, 46.6}, {128, 57}, {192, 76}, {256, 91}};
  // by load (1, 2-3, 4-7, .. decoding requests): a drafter pass's ms, tokens a ms over plain decoding, the same as the last
  // plans expected it, and what pass j adds to the value of the best plan, tokens a request
  struct Load { double pass_ms, speedup = 1.3, edge = 1.2, gain[kMax]; long n = 0, plain = -1; };
  Load loads[12];
  int max_depth, max_rows, probe = 0;  // probe: the row count this round is to measure (0: none; B: no drafts of any kind)
  long now = 0;

  DraftPolicy(int max_depth, int max_rows) : max_depth(std::min(max_depth, kMax)), max_rows(max_rows) {
    const double stay[kBins] = {0.03, 0.14, 0.22, 0.28, 0.34, 0.42, 0.49, 0.62, 0.65, 0.83, 0.86, 0.93, 0.97};
    for (int i = 0; i < kBins; i++) { tried[i] = 50; kept[i] = 50 * stay[i]; }
    const double pass[7] = {0.41, 0.5, 0.7, 1.2, 1.5, 2.4, 4};
    for (int i = 0; i < 12; i++) {
      loads[i].pass_ms = pass[std::min(i, 6)];
      for (int j = 0; j < kMax; j++) loads[i].gain[j] = 0.5 / (1 + j);
    }
  }
  Load& load(int B) { int i = 0; while (B >> (i + 1)) i++; return loads[std::min(i, 11)]; }
  size_t seg(int rows) const { size_t i = 1; while (i + 1 < t.size() && t[i].rows < rows) i++; return i; }  // rows in (t[i - 1], t[i]]
  double step_ms(int rows) const {
    const size_t i = seg(rows);
    const Point &a = t[i - 1], &b = t[i];
    return a.ms + (b.ms - a.ms) * (rows - a.rows) / (b.rows - a.rows);
  }
  double plain(int B) const { return B / (step_ms(B) + kHost); }  // tokens a ms without drafts
  double rate(int B) { return load(B).speedup * plain(B); }       // and as it runs

  // how often drafts of each probability stayed (start: 3,300 rounds of code and mixed text), and the translation
  static constexpr int kBins = 13;
  double kept[kBins], tried[kBins];
  static int bin(float p) {
    static const float edge[kBins - 1] = {0.1f, 0.2f, 0.3f, 0.4f, 0.5f, 0.6f, 0.7f, 0.8f, 0.9f, 0.95f, 0.98f, 0.995f};
    return (int)(std::upper_bound(edge, edge + kBins - 1, p) - edge);
  }
  // after a round: k of the drafts p were verified, the first n of them stayed
  void seen(const std::vector<float>& p, int k, int n) {
    for (int d = 0; d < k && d <= n; d++) {
      const int i = bin(p[d]);
      if (++tried[i] > 1000) { tried[i] /= 2; kept[i] /= 2; }  // the text changes
      kept[i] += d < n;
    }
  }

  // drafter passes for a round with B decoding requests; 0: decode plainly
  int passes(int B) {
    Load& l = load(B);
    now++;
    l.n++;
    probe = 0;
    // the row counts drafting could use at this load; the plain round is one of them
    const int hi = std::min({max_rows, B * (1 + max_depth), std::max(8, 4 * B)});
    int at = B;
    long old = l.plain;
    for (const Point& q : t) if (q.rows > B && q.rows <= hi && q.last < old) { old = q.last; at = q.rows; }
    if (l.n % (old < 0 ? 3 : 24) == 0) {
      probe = at;
      return at == B ? 0 : std::min((at - 1) / B, max_depth);
    }
    const bool look = l.n % 24 == 12;
    if (l.edge < 1 && !look) return 0;  // drafting would be slower than plain decoding: look again every 24 rounds
    const double price = 1.3 * l.pass_ms * rate(B);  // a little dear: what a pass gives is only an estimate
    int d = 0;
    double v = 0, best = 0;
    for (int j = 0; j < max_depth; j++) if ((v += l.gain[j] * B - price) > best) { best = v; d = j + 1; }
    return d ? d : look;
  }

  // A request whose last tokens occurred earlier in it can verify the n tokens that followed them there, each right with
  // probability a, and leave the drafter out. Is that worth more than the drafter's `passes` drafts?
  bool copy_beats(double a, int n, int B, int passes) {
    const Load& l = load(B);
    const double r = rate(B), row = r * (step_ms(2 * B) - step_ms(B)) / B;
    double v = 0, q = 1;
    for (int j = 0; j < n; j++) v += std::max(0., (q *= a) - row);
    for (int j = 0; j < passes; j++) v -= l.gain[j] - l.pass_ms * r / B;
    return v > 0;
  }

  // p[b]: the drafter's probabilities of request b's drafts (copied[b]: a copy's, true ones). Returns how many to verify.
  std::vector<int> rows(const std::vector<std::vector<float>>& p, const std::vector<char>& copied) {
    const int B = (int)p.size();
    struct Row { double worth; int b, j; };
    std::vector<Row> c;
    int depth = 0, own = 0;  // the drafter's passes, and the requests it drafted for
    for (int b = 0; b < B; b++) {
      double q = 1;
      for (int j = 0; j < (int)p[b].size(); j++) c.push_back({q *= copied[b] ? p[b][j] : kept[bin(p[b][j])] / tried[bin(p[b][j])], b, j});
      if (copied[b] || p[b].empty()) continue;
      depth = std::max(depth, (int)p[b].size());
      own++;
    }
    std::stable_sort(c.begin(), c.end(), [](const Row& x, const Row& y) { return x.worth > y.worth; });  // a request's stay in order
    std::vector<int> k(B, 0);
    if (c.empty()) return k;
    Load& l = load(B);
    const double r = rate(B), t0 = step_ms(B);
    const int room = std::min(max_rows - B, (int)c.size());
    std::vector<double> price(room + 1);  // of n rows
    for (int n = 0; n <= room; n++) price[n] = r * (step_ms(B + n) - t0);
    // the best plan from the first `d` passes and the copies: the n worthiest rows, for the n that gains most over its price
    struct Plan { double value = 0, tokens = 0; int n = 0; };
    const auto plan = [&](int d) {
      Plan best;
      double sum = 0;
      int n = 0;
      for (const Row& x : c) {
        if (n == room) break;
        if (x.j >= d && !copied[x.b]) continue;
        sum += x.worth;
        const double v = sum - price[++n];
        if (v > best.value) best = {v, sum, n};
      }
      return best;
    };
    const Plan all = plan(depth);
    if (!probe) l.edge += 0.1 * ((B + all.tokens) / (depth * l.pass_ms + step_ms(B + all.n) + kHost) / plain(B) - l.edge);
    const int used = std::min(probe > B ? probe - B : all.n, room);
    for (int i = 0; i < used; i++) k[c[i].b] = c[i].j + 1;
    if (!own) return k;
    double last = plan(0).value;
    for (int j = 0; j < kMax; j++) {
      const double v = j < depth ? plan(j + 1).value : last;
      l.gain[j] = j < depth ? 0.9 * l.gain[j] + 0.1 * (v - last) / own : 0.75 * l.gain[j - 1];  // not run: from the one before
      last = v;
    }
    return k;
  }

  // after a decode round: what it took and gave. catchup: the drafter also read a prompt, so its time says nothing about a pass
  void learn(int B, int nrows, int npass, double draft_ms, double ms, int tokens, bool catchup) {
    Load& l = load(B);
    if (catchup) draft_ms = npass * l.pass_ms;
    else if (npass) l.pass_ms += 0.1 * (std::min(draft_ms / npass, 2 * l.pass_ms) - l.pass_ms);  // one slow round (a pipeline built) is no trend
    if (nrows == B) l.plain = now;
    const double e = std::min(std::max(ms / step_ms(nrows), 0.4), 2.5) - 1;
    const size_t i = seg(nrows);
    const double f = std::min(std::max((nrows - t[i - 1].rows) / (double)(t[i].rows - t[i - 1].rows), 0.), 1.);
    for (size_t j = 0; j < t.size(); j++) {  // the two points around, and a little the others that nobody measured
      const double w = j == i ? f : j == i - 1 ? 1 - f : 0;
      if (w > 0.6) { t[j].ms *= 1 + (t[j].last < 0 ? 0.7 : 0.2) * w * e; t[j].last = now; }
      else if (w > 0) t[j].ms *= 1 + 0.1 * w * e;
      else if (t[j].last < 0) t[j].ms *= 1 + 0.05 * e;
    }
    if (!probe) l.speedup += 0.05 * (std::max(tokens / (draft_ms + ms + kHost) / plain(B), 1.0) - l.speedup);
  }
};

}  // namespace nc
