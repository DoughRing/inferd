// When the MTP head's drafts pay (nc_server, NC_DRAFT_SEQS). A round without drafts gives B tokens for a step of B rows. With K
// drafts a request it gives B (1 + kept) tokens for a step of B (K + 1) rows and the drafter's passes. Which is faster depends
// on the step's time by rows, and that has cliffs where the kernels change: on a Mac Studio M5 Ultra (64 GPU cores) 8 rows take
// 31 ms, 16 take 52 and 32 take 65, so one draft each gains nothing at 8 requests and a third at 16. So nc_server times its own
// rounds: the tables here are where it starts, and every round corrects them. Host only (tools/draft_policy_test.cc).
#pragma once
#include <algorithm>
#include <vector>

namespace nc {

// ms by rows: straight lines between points. A size's first step takes longer (the GPU builds pipelines, memory is used for the first
// time), so it counts only if it is no higher than expected. Later times err upwards too (another program on the GPU), and what seems
// slow is seldom tried again: a lower one counts for more, and a higher one as half as much again at most
struct RowCost {
  struct Point { int rows; double start, ms = 0; bool seen = false, known = false; };  // ms: as measured here, 0 = not yet; known: it is, and does not fall any more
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
  void learn(int n, double ms) {
    const size_t i = above(n);
    const double e = std::clamp(ms / at(n), 0.25, 1.5), g = e < 1 ? 0.5 : 0.2, f = part(i, n);
    const double v[2] = {value(i - 1), value(i)}, w[2] = {1 - f, f};
    for (int j = 0; j < 2; j++) {
      Point& p = t[i - 1 + j];
      const bool near = w[j] >= 0.5, first = near && !p.seen;
      if (near) p.seen = true;
      if (first && e > 1.1) continue;
      if (near) p.known = e > 0.9;
      if (p.ms > 0) p.ms = v[j] * (1 + g * w[j] * (e - 1));
      else if (near) p.ms = v[j] * e;
    }
  }
};

struct DraftPolicy {
  // a step, and what a round with drafts takes beside its step, a draft a request (the drafter's pass, rejected rows taken back)
  RowCost step{{{1, 16.7}, {2, 18.7}, {4, 21.2}, {8, 31}, {9, 35.4}, {16, 52}, {17, 54.3}, {32, 65}, {64, 91}, {128, 127}, {256, 200}}};
  RowCost pass{{{1, 2.8}, {4, 3.4}, {8, 4.8}, {16, 7.6}, {32, 13}, {64, 22}, {128, 42}}};
  static constexpr double kHost = 0.5;  // ms of a round without drafts beside its step
  double kept = 0.7;                    // drafts that stay, a request and round
  int since[2] = {0, 0};                // rounds since one without / with drafts
  int look = 0;                         // rounds left of a look at the slower kind: texts and loads change
  bool other = false, looking = false;  // that kind; is this round one of the look
  bool timed = true;                    // does this round's time count
  double lost = 0, wait = 0;            // ms: what the last look cost, and how long until the next

  double rate(int B, int K) const {  // tokens a ms
    return K ? B * (1 + kept) / (step.at(B * (K + 1)) + K * pass.at(B)) : B / (step.at(B) + kHost);
  }
  // Drafts a request for a round of B requests: K or none. The first round with drafts after some without is slow, because the system maps
  // memory back in that the GPU has not used for a while (Mac Studio M5 Ultra: 77 ms instead of 52 for 16 rows, 30 instead of 3 for the
  // drafter's pass). So a look at drafting takes two rounds, and only the second is timed. Looks come after 64 rounds (8 while a
  // time is not known) and take about 1% of the time: a look that lost x ms is followed by 100 x, at most 10 s, without one
  int drafts(int B, int K) {
    const bool best = rate(B, K) > rate(B, 0), known = step.near(B).known && step.near(B * (K + 1)).known;
    if (!look && wait <= 0 && since[!best] >= (known ? 64 : 8)) other = !best, look = other ? 2 : 1, lost = 0;
    looking = look > 0;
    look -= looking;
    const bool go = looking ? other : best;
    timed = !go || !since[1];
    since[go] = 0;
    since[!go]++;
    return go ? K : 0;
  }
  void took(int B, int K, double ms, int tokens) {  // a round's whole time
    if (looking) lost += ms - tokens / rate(B, other ? 0 : K);
    if (!looking) wait -= ms;
    else if (!look) wait = std::min(100 * lost, 10000.);
  }
  // after a round: rows and ms of its step; with drafts: the requests that had K each, the drafts that stayed, the ms beside the step, and
  // whether those are a usual round's (the drafter had no older rows to read)
  void plain(int rows, double ms, int K) {
    took(rows, K, ms + kHost, rows);
    step.learn(rows, ms);
  }
  void drafted(int rows, double ms, int B, int K, int stayed, double beside, bool usual) {
    took(B, K, ms + beside, B + stayed);
    kept += (double(stayed) / B - kept) * B / (B + (looking ? 15. : 60.));  // what it knew before a look is old
    if (!timed) return;
    step.learn(rows, ms);
    if (usual) pass.learn(B, beside / K);
  }
};

}  // namespace nc
