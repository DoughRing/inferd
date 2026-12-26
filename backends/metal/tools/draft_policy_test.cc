// draft_policy_test (host-only): nc::DraftPolicy on made-up machines. It starts from one table of step times whatever the machine,
// times its own rounds, and must do about as well as the better of always and never drafting, at every number of requests. Two things a
// GPU does are in the times it sees: the first step at a size takes 100 ms more (pipelines), and the first round with drafts after a
// pause 25 ms more in the step and in the drafter's pass (memory mapped back in).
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
struct Text { const char* name; double stay[2]; };  // drafts that stay, in the first and second half of the rounds

int main() {
  const Machine M[] = {
      {"cliffs at 8 and 16 rows", {{1, 16.7}, {2, 18.7}, {4, 21}, {8, 31}, {16, 52}, {32, 65}, {64, 91}, {128, 127}}, {{1, 2.6}, {4, 3}, {8, 4}, {16, 7}, {32, 12}, {64, 19}}},
      {"half the time, no cliffs", {{1, 9}, {8, 13}, {16, 15}, {32, 20}, {64, 29}, {128, 50}}, {{1, 0.8}, {8, 1.3}, {64, 4}}},
      {"cheap to 16 rows, then dear", {{1, 5}, {4, 6}, {16, 8}, {17, 16}, {32, 24}, {64, 40}, {128, 70}}, {{1, 0.6}, {64, 5}}},
      {"every row as dear", {{1, 10}, {2, 19}, {128, 1200}}, {{1, 1}, {64, 20}}}};
  const Text X[] = {{"half stay", {0.5, 0.5}}, {"most stay", {0.85, 0.85}}, {"few stay, then most", {0.2, 0.85}}, {"most stay, then few", {0.85, 0.2}}};
  int bad = 0;
  for (const Machine& m : M)
    for (const Text& x : X)
      for (int B : {1, 2, 4, 8, 16, 32, 64}) {
        double rate[3];  // never, always, by the policy: over the second half
        for (int mode = 0; mode < 3; mode++) {
          std::mt19937 g(11);
          nc::DraftPolicy pol;
          bool built[2] = {};
          double tok = 0, ms = 0;
          int idle = 99;  // rounds since one with drafts
          for (int t = 0; t < 4000; t++) {
            const int k = mode < 2 ? mode : pol.drafts(B, 1), rows = B * (1 + k);
            int kept = 0;
            for (int b = 0; b < B && k; b++) kept += g() % 1000 < 1000 * x.stay[t >= 2000];
            const double cold = k && idle > 8 ? 25 : 0, pass = k ? at(m.pass, B) + cold : 0;
            const double step = at(m.step, rows) * (0.97 + 0.06 * (g() % 1000) / 1000) + cold;
            idle = k ? 0 : idle + 1;
            const double seen = step + (built[k] ? 0 : 100);
            built[k] = true;
            if (mode == 2 && k) pol.drafted(rows, seen, B, 1, kept, pass, !cold);
            if (mode == 2 && !k) pol.plain(rows, seen, 1);
            if (t >= 2300) tok += B + kept, ms += step + pass + 0.5;  // 300 rounds to follow a change
          }
          rate[mode] = tok / ms;
        }
        const double best = std::max(rate[0], rate[1]);
        const bool ok = rate[2] >= 0.95 * best;
        bad += !ok;
        printf("%-28s %-19s %2d requests: drafting x %.2f, the policy %3.0f%% of the better%s\n", m.name, x.name, B, rate[1] / rate[0], 100 * rate[2] / best, ok ? "" : "  FAILED");
      }
  printf("draft_policy_test: %d failed\n", bad);
  return bad != 0;
}
