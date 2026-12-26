// How much the MTP head drafts in a round (nc_server: NC_DRAFT_SEQS, NC_DRAFT_DEPTH). A draft row costs time in the verify step and
// gives a token only if it stays. The drafter says how likely each draft is, so a row's worth is known before it is verified: the
// product of the probabilities up to it. A row is verified, and a request drafted for once more, while that is worth more than
// the same time earns at the rate the server runs at. What a step costs by rows has cliffs where the kernels change and a stair after
// every 8th row, where they read a matrix once more (Mac Studio M5 Ultra, 64 GPU cores: 8 rows 31 ms, 16 rows 52, 32 rows 64, 33
// rows 68). It differs by machine, context and text, so nc_server times its own rounds: the tables here are where it starts, and
// every round corrects them. Host only (tools/draft_policy_test.cc).
#pragma once
#include <algorithm>
#include <cstddef>
#include <iterator>
#include <vector>
#include "../../core/copydraft.h"

namespace nc {

// ms by rows: straight lines between points. A size's first step takes longer (the GPU builds pipelines, memory is used for the first
// time), so it counts only if it is no higher than expected. Later times err upwards too (another program on the GPU), and what seems
// slow is seldom tried again: a lower one counts for more, and a higher one as half as much again at most
struct RowCost {
  struct Point { int rows; double start, ms = 0; bool seen = false; long last = -1; };  // ms: as measured here, last in round `last`; -1: not yet, or it still falls
  std::vector<Point> t;
  // a point nobody measured yet: its start value, off by as much as the nearest measured one (another machine, the same shape)
  double value(size_t j) const {
    if (t[j].ms > 0) return t[j].ms;
    for (size_t d = 1; d < t.size(); d++)
      for (size_t k : {j - d, j + d})  // (below 0 wraps: not in the table)
        if (k < t.size() && t[k].ms > 0) return t[j].start * t[k].ms / t[k].start;
    return t[j].start;
  }
  size_t above(int n) const { size_t i = 1; while (i + 1 < t.size() && t[i].rows < n) i++; return i; }  // n in (t[i - 1], t[i]]
  double part(size_t i, int n) const { return std::clamp((n - t[i - 1].rows) / double(t[i].rows - t[i - 1].rows), 0., 1.); }
  double at(int n) const {
    const size_t i = above(n);
    return value(i - 1) + (value(i) - value(i - 1)) * part(i, n);
  }
  const Point& near(int n) const { const size_t i = above(n); return t[part(i, n) >= 0.5 ? i : i - 1]; }
  void learn(int n, double ms, long now) {
    const size_t i = above(n);
    const double e = std::clamp(ms / at(n), 0.25, 1.5), g = e < 1 ? 0.5 : 0.2, f = part(i, n);
    const double v[2] = {value(i - 1), value(i)}, w[2] = {1 - f, f};
    for (int j = 0; j < 2; j++) {
      Point& p = t[i - 1 + j];
      const bool near = w[j] >= 0.5, first = near && !p.seen;
      if (near) p.seen = true;
      if (first && e > 1.1) continue;
      if (near) p.last = e > 0.9 ? now : -1;
      if (p.ms > 0) p.ms = v[j] * (1 + g * w[j] * (e - 1));
      else if (near) p.ms = v[j] * e;
    }
  }
};

struct DraftPolicy {
  static constexpr int kMax = 7;        // drafts a request and round
  static constexpr double kHost = 0.5;  // ms of a round without drafts beside its step
  static constexpr int kBins = 13;
  const int seqs, depth, max_rows, fixed;  // so many requests draft; fixed > 0: that many drafts each while the step has <= max_rows rows (0.8.2)
  // a step; and what each pass of the drafter adds to a round, by the requests it drafts for
  RowCost step{{{1, 16.7}, {2, 18.7}, {4, 21.2}, {8, 31}, {9, 36}, {16, 52}, {17, 55}, {24, 60.5}, {25, 63.5}, {32, 64.5}, {33, 68.5}, {40, 73},
                {41, 75}, {48, 79}, {49, 82}, {56, 85.5}, {57, 88}, {64, 90}, {80, 101}, {96, 110}, {128, 124}, {256, 200}}};
  RowCost pass{{{1, 2.8}, {4, 3.4}, {8, 4.6}, {16, 7.2}, {32, 12}, {64, 20}, {128, 38}}};
  double rest = 1;                      // ms of a round with drafts beside its step and passes (rejected drafts are taken back)
  // how often drafts stayed that the drafter gave a probability in this bin (it is a little sure of itself: of those it gives
  // 0.7-0.8, two thirds stay), and in how many it was seen
  double stay[kBins] = {0.1, 0.19, 0.25, 0.34, 0.42, 0.51, 0.59, 0.66, 0.76, 0.82, 0.88, 0.93, 0.98}, tried[kBins];
  double next[kMax], cum[kMax];         // a draft of this depth: how often it stays if those before it did; and of all requests
  long now = 0;
  // Looks: loads, contexts and texts change, so now and then a round is made at the row count that was measured longest ago (plain
  // decoding is one of them). The first round with drafts after some without is slow, because the system maps memory back in that the GPU
  // has not used for a while (Mac Studio M5 Ultra: 77 ms instead of 52 for 16 rows, 30 instead of 3 for the drafter's pass), so it is not
  // timed, and a look after such a pause takes two rounds. Looks come after 64 rounds (8 while a time is not known, or when the last one
  // paid) and take about 1% of the time: a look that lost x ms is followed by 100 x, at most 10 s, without one
  long looked = 0;                      // the round of the last
  int look = 0, target = 0;             // rounds left of this one, at so many rows
  bool looking = false, paid = false;   // is this round one; did the last one pay
  bool drafted = false, timed = true;   // did the drafter run in the last round; does this round's time count
  double lost = 0, wait = 0;            // ms: what the last look cost, and how long until the next
  // the round: requests, the rate that time is worth (tokens a ms), the row count to measure (0: none), drafts so far, their worth
  int B = 0, aim = 0;
  double rate = 0, spent = 0;           // ms of its passes so far
  bool go = false;                      // does the drafter run
  std::vector<int> room;
  std::vector<std::vector<float>> p;
  std::vector<std::vector<double>> w;
  // Copied drafts (NC_DRAFT_COPY): how often they stay, by the length of the match; > 0: this request's are copied, after so many equal tokens
  CopyPolicy copies;
  std::vector<int> match;

  DraftPolicy(int seqs, int depth, int max_rows, int fixed) : seqs(seqs), depth(std::min(depth, kMax)), max_rows(max_rows), fixed(fixed) {
    for (double& n : tried) n = 30;
    for (int i = 0; i < kMax; i++) cum[i] = (i ? cum[i - 1] : 1) * (next[i] = i ? 0.62 : 0.75);
  }
  static int bin(float p) {
    static const float edge[kBins - 1] = {0.1f, 0.2f, 0.3f, 0.4f, 0.5f, 0.6f, 0.7f, 0.8f, 0.9f, 0.95f, 0.98f, 0.995f};
    return int(std::upper_bound(std::begin(edge), std::end(edge), p) - std::begin(edge));
  }
  double plain() const { return B / (step.at(B) + kHost); }
  double drafting() const {  // tokens a ms with the best number of drafts for all; choosing among them does a little better
    double best = 0, got = 1;
    for (int d = 1; d <= depth && B * (d + 1) <= std::max(max_rows, 2 * B); d++) {
      got += cum[d - 1];
      best = std::max(best, B * got / (step.at(std::min(B * (d + 1), max_rows)) + d * pass.at(B) + rest));
    }
    return best;
  }

  // A round of room.size() requests; room: the most drafts each can use. True: the drafter runs
  bool begin(std::vector<int> r) {
    room = std::move(r);
    B = (int)room.size();
    p.assign(B, {}); w.assign(B, {}); match.assign(B, 0);
    aim = 0, spent = 0;
    looking = go = false, timed = true;
    if (B > seqs || B >= max_rows) return false;
    if (fixed) return B * (fixed + 1) <= max_rows;
    now++;
    const double a = plain(), b = drafting();
    rate = std::max(a, b);
    if (!look && wait <= 0) {
      int at = B;
      long old = step.near(B).last;
      for (const auto& q : step.t)
        if (q.rows > B && (q.rows < 8 || q.rows % 8 == 0) && q.rows <= std::min({max_rows, B * (depth + 1), std::max(8, 4 * B)}) && q.last < old)
          old = q.last, at = q.rows;
      if (now - looked >= (old < 0 || paid ? 8 : 64)) target = at, look = at > B && !drafted ? 2 : 1, lost = 0;
    }
    looking = look > 0;
    look -= looking;
    if (looking) looked = now, aim = std::max(target, B);
    go = looking ? aim > B : b > a;
    timed = !go || drafted;
    return go;
  }
  // what a draft row adds to the step, about: with as many drafts each as make it cheapest (8 requests: 2.6 ms with one each, 1.0 with seven)
  double row_ms() const {
    double ms = 1e9;
    for (int d = 1; d <= kMax && B * d < max_rows; d++) {
      const int n = std::min(B * (d + 1), max_rows);
      ms = std::min(ms, (step.at(n) - step.at(B)) / (n - B));
    }
    return ms;
  }
  // the tokens that followed request b's last `len` ones where they occurred before in it: n drafts that cost no pass. True: they are
  // taken, because they are worth more than what the drafter gives a request
  bool copy(int b, int n, int len) {
    if (fixed || B > seqs || B >= max_rows || (looking && aim == B)) return false;
    const int i = CopyPolicy::bucket(len);
    // what a pass costs one request: with others in it, only what one more adds
    const double a = copies.succ[i] / copies.tried[i], row = rate * row_ms(), share = rate * (B > 1 ? (pass.at(B) - pass.at(B - B / 2)) / (B / 2) : pass.at(1));
    double v = 0, own = 0, best = 0, q = 1;
    for (int j = 0; j < n; j++) v += std::max(0., (q *= a) - row);
    for (int j = 0; go && j < depth; j++) best = std::max(best, own += cum[j] - row - share);
    if (v <= best) return false;
    q = 1;
    for (int j = 0; j < n; j++) w[b].push_back(q *= a);
    match[b] = len;
    return true;
  }
  // the first pass, when some requests copy: does it pay for the n others alone
  bool pays(int n) const { return looking || n * (cum[0] - rate * row_ms()) > rate * pass.at(n); }
  // the drafter gave request b another draft, with this probability
  void add(int b, float prob) {
    p[b].push_back(prob);
    w[b].push_back((w[b].empty() ? 1 : w[b].back()) * stay[bin(prob)]);
  }
  // the requests that get a draft at depth d + 1 after a pass at depth d (none: the round has its drafts)
  std::vector<int> deeper(int d) const {
    std::vector<int> s;
    if (d >= (fixed ? fixed : depth)) return s;
    int rows = B;
    for (auto& x : w) rows += (int)x.size();
    const int far = std::min(rows + B, max_rows);
    const double price = far > rows ? rate * (step.at(far) - step.at(rows)) / (far - rows) : 1;  // of a row, tokens
    double gain = 0;
    for (int b = 0; b < B; b++) {
      if ((int)p[b].size() != d || room[b] <= d) continue;
      const double v = w[b].back() * next[d] - price;
      if (fixed || aim ? fixed || aim > B * (d + 1) : v > 0) { s.push_back(b); gain += v; }
    }
    if (!fixed && !aim && !s.empty() && gain <= rate * pass.at((int)s.size())) s.clear();
    return s;
  }
  // how many of its drafts each request verifies: the worthiest rows, as many as gain most over what they add to the step
  std::vector<int> rows() const {
    std::vector<int> k(B, 0);
    if (fixed) { for (int b = 0; b < B; b++) k[b] = (int)p[b].size(); return k; }
    struct Row { double worth; int b, j; };
    std::vector<Row> c;
    for (int b = 0; b < B; b++) for (int j = 0; j < (int)w[b].size(); j++) c.push_back({w[b][j], b, j});
    std::stable_sort(c.begin(), c.end(), [](const Row& x, const Row& y) { return x.worth > y.worth; });  // a request's stay in order
    const int most = std::min(max_rows - B, (int)c.size());
    double sum = 0, best = 0;
    int n = 0;
    for (int i = 0; i < most; i++) {
      sum += c[i].worth;
      const double v = sum - rate * (step.at(B + i + 1) - step.at(B));
      if (v > best) best = v, n = i + 1;
    }
    if (aim) n = std::min(aim - B, most);
    for (int i = 0; i < n; i++) k[c[i].b] = c[i].j + 1;
    return k;
  }
  // after the round: its step (rows, ms), for each request how many of its k drafts stayed, and the whole round's ms
  void learn(int rows, double ms, const std::vector<int>& k, const std::vector<int>& kept, double whole) {
    if (fixed) return;
    double tokens = B;
    for (int x : kept) tokens += x;
    if (looking) lost += whole - tokens / rate;
    if (!looking) wait -= whole;
    else if (!look) paid = timed && whole < tokens / rate, wait = paid ? 0 : std::min(100 * lost, 10000.);
    if (timed) step.learn(rows, ms, now);
    if (timed && rows > B) rest += 0.05 * (std::clamp(whole - ms - spent, 0., 10.) - rest);
    drafted = spent > 0;
    const double r = looking ? 0.05 : 0.01;  // what it knew before a look is old
    for (int b = 0; b < B; b++) {
      if (match[b] && k[b]) copies.copy_done(match[b], k[b], kept[b] + 1);
      if (p[b].empty()) continue;
      for (int d = 0; d < k[b] && d <= kept[b]; d++) {
        const int i = bin(p[b][d]);
        tried[i] = std::min(tried[i] + 1, 500.);
        stay[i] += ((d < kept[b]) - stay[i]) / tried[i];
      }
      double q = 1;  // of the drafts it did not get: what they would have been worth
      for (int d = 0; d < kMax; d++) {
        const bool had = d < (int)w[b].size();
        const double x = had ? w[b][d] : q * next[d];
        if (had && q > 0) next[d] += r * (w[b][d] / q - next[d]);
        cum[d] += r * (x - cum[d]);
        q = x;
      }
    }
  }
  // a pass of the drafter took this long; usual: it had no older rows to read
  void passed(int requests, double ms, bool usual) {
    spent += ms;
    if (!fixed && timed && usual) pass.learn(requests, ms, now);
  }
};

}  // namespace nc
