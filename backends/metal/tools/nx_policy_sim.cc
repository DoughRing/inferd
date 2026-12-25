// nx_policy_sim: DraftPolicy on recorded drafts, no GPU. A record is one round of one request at depth 7:
//   id B 7 kept p1 .. p7        (nc_server built with -DNX_TUNE, NX_TRACE=FILE, NX_DEPTH_FILE holding 7)
//   nx_policy_sim TRACE...      tok/s by requests: every fixed depth, and the policy, when a step costs what three different
//                               machines take; the policy starts from the same table in all of them
#include <cstdio>
#include <fstream>
#include <map>
#include <random>
#include <sstream>
#include <string>
#include "../src/models/nemochonk/draft_policy.h"
struct Rec { int kept; std::vector<float> p; };

int main(int argc, char** argv) {
  struct Machine { const char* name; std::vector<nc::DraftPolicy::Point> t; double pass, pass_b; };
  const Machine M[] = {
      {"build-h (the start table)", {{1, 6.7}, {2, 7.3}, {3, 8.1}, {4, 8.9}, {6, 9.8}, {8, 11}, {12, 13.3}, {16, 16}, {24, 19.6}, {32, 23}, {48, 31}, {64, 37}, {96, 46.6}, {128, 57}, {192, 76}, {256, 91}}, 0.6, 0.055},
      {"the kernels of 23:00", {{1, 10.4}, {2, 11.5}, {3, 13}, {4, 14.4}, {6, 18.5}, {8, 22.4}, {12, 23.6}, {16, 25.7}, {24, 28.8}, {32, 32}, {48, 36.5}, {64, 42}, {96, 51}, {128, 60}, {192, 80}, {256, 100}}, 0.5, 0.08},
      {"cheap to 16 rows, then dear", {{1, 5}, {4, 6}, {16, 8}, {17, 16}, {32, 24}, {64, 40}, {128, 70}, {256, 130}}, 0.3, 0.1},
      {"flat steps, dear passes", {{1, 12}, {8, 13}, {16, 14}, {32, 16}, {64, 20}, {128, 28}, {256, 44}}, 2.0, 0.05}};
  for (int f = 1; f < argc; f++) {
    std::map<long, std::vector<Rec>> by;
    std::ifstream in(argv[f]);
    for (std::string l; std::getline(in, l);) {
      std::istringstream s(l);
      long id; int B, k; Rec r;
      s >> id >> B >> k >> r.kept;
      for (float x; s >> x;) r.p.push_back(x);
      if (k == 7 && r.p.size() == 7) by[id].push_back(r);
    }
    std::vector<std::vector<Rec>> S;
    for (auto& [id, v] : by) if (v.size() > 40) S.push_back(v);
    for (const Machine& mc : M) {
      printf("%s, %s\n", argv[f], mc.name);
      nc::DraftPolicy truth(7, 256);
      truth.t = mc.t;
      for (int B : {1, 2, 4, 8, 16, 32, 64}) {
        const double pass = mc.pass + mc.pass_b * B;
        printf("  %2d requests: fixed 0..7", B);
        double top = 0;
        for (int mode = 0; mode <= 8; mode++) {
          std::mt19937 rng(5);
          double tok[2] = {0}, ms[2] = {0};  // the first 100 rounds, the rest
          long rowsum = 0, rounds = 0, plain = 0;
          nc::DraftPolicy pol(7, 256);
          for (int rep = 0; rep < (B < 8 ? 24 : 8); rep++) {
            std::vector<std::pair<const std::vector<Rec>*, size_t>> g;
            for (int b = 0; b < B; b++) { const auto& s = S[rng() % S.size()]; g.push_back({&s, rng() % s.size()}); }
            for (int t = 0; t < 150; t++) {
              std::vector<const Rec*> L;
              for (auto& [s, o] : g) L.push_back(&(*s)[(o + t) % s->size()]);
              int D = mode < 8 ? mode : pol.passes(B);
              std::vector<int> k(B, B * (D + 1) <= 256 ? D : 256 / B - 1);
              if (mode == 8 && D) {
                std::vector<std::vector<float>> p;
                for (auto* r : L) p.emplace_back(r->p.begin(), r->p.begin() + D);
                k = pol.rows(p, std::vector<char>(B, 0));
              }
              int rows = B, got = B;
              for (int b = 0; b < B; b++) {
                rows += k[b]; got += std::min(k[b], L[b]->kept);
                if (mode == 8) pol.seen(L[b]->p, k[b], std::min(k[b], L[b]->kept));
              }
              const double st = truth.step_ms(rows) * (0.97 + 0.06 * (rng() % 1000) / 1000), dr = pass * D + (D ? 0.12 : 0);
              if (mode == 8) pol.learn(B, rows, D, dr, st, got, false);
              const int late = rep || t >= 100;
              tok[late] += got; ms[late] += st + dr + 0.5;
              if (late) { rowsum += rows; rounds++; plain += rows == B; }
            }
          }
          const double v = tok[1] / ms[1] * 1e3;
          if (mode < 8) { printf(" %5.0f", v); top = std::max(top, v); }
          else printf(" | policy %5.0f = %3.0f%% of the best (first 100 rounds %5.0f; %.1f rows a request, %.0f%% plain)\n", v, 100 * v / top, tok[0] / ms[0] * 1e3,
                      (double)rowsum / rounds / B, 100. * plain / rounds);
        }
      }
    }
  }
}
