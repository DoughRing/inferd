// draft_policy_test (host-only): nc::DraftPolicy on made-up machines and drafts. It starts from one table of step times whatever the
// machine, times its own rounds, and must come close to the best fixed number of drafts (0..7 each) at every number of requests, or
// beat it. Drafts as recorded from the MTP head: a request's text is easy or hard for a while, the drafter says a little too much.
// Two things a GPU does are in the times it sees: the first step at 1, 2, 3, 5, 9, 17 and 32 rows and above takes 100 ms more
// (pipelines), and the first round with drafts after a pause 25 ms more in the step and in the drafter's pass (memory mapped back in).
#include <cmath>
#include <cstdio>
#include <random>
#include <utility>
#include <vector>
#include "models/nemochonk/draft_policy.h"

using Line = std::vector<std::pair<double, double>>;
static double at(const Line& t, double x) {
  size_t i = 1;
  while (i + 1 < t.size() && t[i].first < x) i++;
  return t[i - 1].second + (t[i].second - t[i - 1].second) * (x - t[i - 1].first) / (t[i].first - t[i - 1].first);
}
struct Machine { const char* name; Line step, pass; };
struct Text {  // one request's drafts
  double easy = 0.5;
  std::vector<float> p;
  int stay = 0;  // the first so many are right
  void next(std::mt19937& g, double lo, double hi) {
    std::uniform_real_distribution<double> u(0, 1);
    easy = std::min(hi, std::max(lo, easy + 0.3 * (u(g) - 0.5)));
    p.clear();
    stay = 0;
    bool ok = true;
    for (int d = 0; d < nc::DraftPolicy::kMax; d++) {
      const double q = std::pow(u(g), 1.6 - 1.45 * easy);  // near 1 in easy text
      p.push_back((float)std::min(0.999, 0.03 + 0.97 * q));
      ok = ok && u(g) < 0.9 * p[d];  // it is a little sure of itself
      stay += ok;
    }
  }
};

int main() {
  const Machine M[] = {
      {"a stair every 8 rows", {{1, 16.7}, {2, 18.7}, {4, 21}, {8, 31}, {9, 36}, {16, 52}, {17, 55}, {24, 60.5}, {25, 63.5}, {32, 64.5}, {33, 68.5}, {40, 73}, {41, 75}, {48, 79}, {49, 82}, {56, 85.5}, {57, 88}, {64, 90}, {96, 110}, {128, 124}, {256, 200}}, {{1, 2.3}, {4, 2.6}, {8, 3.6}, {16, 6.2}, {32, 10.8}, {64, 18.4}}},
      {"cliffs at 8 and 16 rows", {{1, 16.7}, {2, 18.7}, {4, 21}, {8, 31}, {16, 52}, {32, 65}, {64, 91}, {128, 127}, {256, 200}}, {{1, 2.6}, {4, 3}, {8, 4}, {16, 7}, {32, 12}, {64, 19}}},
      {"half the time, no cliffs", {{1, 9}, {8, 13}, {16, 15}, {32, 20}, {64, 29}, {128, 50}, {256, 88}}, {{1, 0.8}, {8, 1.3}, {64, 4}}},
      {"cheap to 16 rows, then dear", {{1, 5}, {4, 6}, {16, 8}, {17, 16}, {32, 24}, {64, 40}, {128, 70}, {256, 130}}, {{1, 0.6}, {64, 5}}},
      {"flat steps, dear passes", {{1, 12}, {8, 13}, {16, 14}, {32, 16}, {64, 20}, {128, 28}, {256, 44}}, {{1, 3}, {64, 6}}}};
  const struct { const char* name; double lo[2], hi[2]; } X[] = {  // how easy the texts are, in the first 800 rounds and after
      {"mixed", {0, 0}, {1, 1}}, {"hard, then easy", {0, 0.75}, {0.15, 1}}, {"easy, then hard", {0.75, 0}, {1, 0.15}}};
  int bad = 0;
  for (const Machine& m : M)
    for (const auto& x : X)
      for (int cap : {8, 256})
        for (int B : {1, 2, 4, 8, 16, 32, 64}) {
          if (2 * B > cap || (&x != X && B != 1 && B != 4 && B != 16 && B != 64)) continue;
          double best = 0, got = 0;
          for (int mode = 0; mode <= 8; mode++) {  // that many drafts each; 8: the policy
            if (mode < 8 && mode && B * (mode + 1) > cap) continue;
            std::mt19937 g(11);
            std::vector<Text> r(B);
            nc::DraftPolicy pol(64, 7, cap, 0);
            bool built[7] = {};
            int idle = 99;  // rounds since one with drafts
            double tok = 0, ms = 0;
            for (int t = 0; t < 2200; t++) {
              for (Text& q : r) q.next(g, x.lo[t >= 800], x.hi[t >= 800]);
              std::vector<int> k(B, mode < 8 ? mode : 0), kept(B);
              double pass = mode < 8 ? mode * at(m.pass, B) : 0, cold = 0;
              if (mode == 8 && pol.begin(std::vector<int>(B, 7))) {
                if (idle > 8) cold = 25;
                std::vector<int> who(B);
                for (int b = 0; b < B; b++) who[b] = b;
                for (int d = 0; !who.empty(); who = pol.deeper(++d)) {
                  const double c = at(m.pass, (double)who.size()) + (d ? 0 : cold);
                  pass += c;
                  pol.passed((int)who.size(), c, true);
                  for (int b : who) pol.add(b, r[b].p[d]);
                }
                k = pol.rows();
              }
              int rows = B, tokens = B;
              for (int b = 0; b < B; b++) {
                rows += k[b];
                kept[b] = std::min(k[b], r[b].stay);
                tokens += kept[b];
              }
              if (rows > cap) { printf("%s: %d rows, at most %d\n", m.name, rows, cap); return 1; }
              idle = rows > B ? 0 : idle + 1;
              const double step = at(m.step, rows) * (0.97 + 0.06 * (g() % 1000) / 1000) + (rows > B ? cold : 0);
              bool& b = built[(rows > 1) + (rows > 2) + (rows > 4) + (rows > 8) + (rows > 16) + (rows > 31)];
              const double seen = step + (b ? 0 : 100);
              b = true;
              if (mode == 8) pol.learn(rows, seen, k, kept, seen + pass + 0.5);
              if (t >= 1300) tok += tokens, ms += step + pass + 0.5;  // 500 rounds to follow a change
            }
            (mode < 8 ? best : got) = std::max(mode < 8 ? best : got, tok / ms);
          }
          const bool ok = got >= 0.95 * best;
          bad += !ok;
          printf("%-28s %-15s <= %3d rows, %2d requests: %3.0f%% of the best fixed number of drafts%s\n", m.name, x.name, cap, B, 100 * got / best, ok ? "" : "  FAILED");
        }
  printf("draft_policy_test: %d failed\n", bad);
  return bad != 0;
}
