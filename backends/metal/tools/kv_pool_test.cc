// kv_pool_test (host-only): nc::KvPool against a plain model. Slots grow and shrink at random within a budget that is often
// used up. After every call each block is held once or spare, a slot's blocks are where they were, and only what is too much
// is refused.
#include <algorithm>
#include <cstdio>
#include <random>
#include <vector>
#include "models/nemochonk/kv_pool.h"

#define CHECK(x) do { if (!(x)) { printf("FAILED line %d: %s (round %d, call %d)\n", __LINE__, #x, round, i); return 1; } } while (0)

int main() {
  using P = nc::KvPool;
  std::mt19937 g(7);
  long calls = 0, refused = 0;
  for (int round = 0; round < 300; round++) {
    const int slots = 1 + g() % 12, per = 1 + g() % 24, budget = 1 + g() % (slots * per + 8);
    std::vector<int> tab(slots * per, -1);
    P p;
    p.init(slots, per * P::kPos, budget, tab.data());
    int i = 0;
    CHECK(p.blocks == std::min(budget, slots * per) && p.rows() == (size_t)p.blocks * P::kPos);
    for (; i < 500; i++, calls++) {
      const int s = g() % slots, npos = g() % 4 ? g() % (per * P::kPos + 1) : 0, had = p.size[s];
      const bool grow = g() % 2;
      const std::vector<int> was(tab.begin() + s * per, tab.begin() + s * per + had);
      const int want = std::max((npos + P::kPos - 1) / P::kPos, grow ? had : 0), most = had + (int)p.spare.size();
      const bool ok = grow ? p.grow(s, npos) : p.hold(s, npos);
      CHECK(ok == (want <= most) && p.size[s] == std::min(want, most));
      CHECK(std::equal(was.begin(), was.begin() + std::min(had, p.size[s]), tab.begin() + s * per));
      std::vector<int> n(p.blocks);
      for (int b : p.spare) n.at(b)++;
      for (int t = 0; t < slots; t++) for (int k = 0; k < p.size[t]; k++) n.at(tab[t * per + k])++;
      CHECK(std::all_of(n.begin(), n.end(), [](int x) { return x == 1; }));
      refused += !ok;
    }
    for (int s = 0; s < slots; s++) p.hold(s, 0);
    CHECK((int)p.spare.size() == p.blocks);
    p.init(slots, per * P::kPos, 0, tab.data());  // without a budget: whole contexts, in order
    for (i = 0; i < slots * per; i++) CHECK(tab[i] == i);
    CHECK(p.hold(slots - 1, per * P::kPos) && p.grow(0, 1) && p.rows() == tab.size() * P::kPos);
  }
  printf("kv_pool_test: ok (%ld calls, %ld refused)\n", calls, refused);
  return 0;
}
