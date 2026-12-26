// kv_pool_test (host-only): nc::KvPool against a plain model. Slots grow, shrink and go on from one another's text at random,
// within a budget that is often used up. After every call each slot still reads the text it should, each block is spare or held
// as often as it says, only what is too much is refused, and what a slot writes is nobody else's.
#include <algorithm>
#include <cstdio>
#include <random>
#include <vector>
#include "models/nemochonk/kv_pool.h"

#define CHECK(x) do { if (!(x)) { printf("FAILED line %d: %s (round %d, call %d)\n", __LINE__, #x, round, i); return 1; } } while (0)

int main() {
  using P = nc::KvPool;
  constexpr int B = P::kPos;
  std::mt19937 g(7);
  long calls = 0, refused = 0, shares = 0, copies = 0;
  for (int round = 0; round < 150; round++) {
    const int slots = 1 + g() % 10, per = 1 + g() % 12, budget = 1 + g() % (slots * per + 8);
    std::vector<int> tab(slots * per, -1);
    P p;
    p.init(slots, per * B, budget, tab.data());
    std::vector<int> cache(p.rows());
    std::vector<std::vector<int>> text(slots);
    auto row = [&](int s, int pos) -> int& { return cache.at((size_t)tab[s * per + pos / B] * B + pos % B); };
    int i = 0;
    CHECK(p.blocks == std::min(budget, slots * per));
    for (; i < 400; i++, calls++) {
      const int s = g() % slots, o = g() % slots, len = (int)text[s].size(), had = p.size[s], free = (int)p.spare.size();
      bool ok = true;
      if (const int what = g() % 8; what < 4) {  // s goes on writing
        const int to = std::min(per * B, len + (int)(g() % (3 * B)));
        ok = p.grow(s, to);
        CHECK(ok == (P::need(to) - had <= free) && p.size[s] == (ok ? std::max(had, P::need(to)) : had + free));
        for (int k = len; ok && k < to; k++) { CHECK(p.ref[tab[s * per + k / B]] == 1); text[s].push_back(row(s, k) = (int)g()); }
      } else if (what < 6 && !text[o].empty()) {  // s goes on from the text of o, which may be its own
        const int n = 1 + g() % text[o].size();
        std::pair<int, int> c;
        ok = p.share(o, s, n, c);
        shares++;
        text[s] = std::vector<int>(text[o].begin(), text[o].begin() + (ok ? n : n / B * B));
        CHECK(ok || (n % B && p.spare.empty()));
        if (c.first >= 0 && ok) {
          copies++;
          for (int k = 0; k < n % B; k++) cache.at(c.second * B + k) = cache.at(c.first * B + k);
        }
        CHECK(!ok || n % B == 0 || p.ref[tab[s * per + n / B]] == 1);
      } else {  // s is cut back
        const int n = what == 6 ? 0 : g() % (len + 1);
        CHECK(p.hold(s, n) && p.size[s] == P::need(n));
        text[s].resize(n);
        // it cannot write on in a block it holds with others (share its own text would give it one)
        if (n % B && p.ref[tab[s * per + n / B]] > 1) { p.hold(s, 0); text[s].clear(); }
      }
      refused += !ok;
      std::vector<int> n(p.blocks);
      for (int b : p.spare) n.at(b) += 1000;
      for (int t = 0; t < slots; t++) for (int k = 0; k < p.size[t]; k++) n.at(tab[t * per + k])++;
      for (int b = 0; b < p.blocks; b++) CHECK(n[b] == (p.ref[b] ? p.ref[b] : 1000));
      for (int t = 0; t < slots; t++) for (size_t k = 0; k < text[t].size(); k += 1 + g() % 50) CHECK(row(t, (int)k) == text[t][k]);
    }
    for (int s = 0; s < slots; s++) p.hold(s, 0);
    CHECK((int)p.spare.size() == p.blocks);
    p.init(slots, per * B, 0, tab.data());  // without a budget: whole contexts, in order
    for (i = 0; i < slots * per; i++) CHECK(tab[i] == i);
    CHECK(p.hold(slots - 1, per * B) && p.grow(0, 1) && p.rows() == tab.size() * B);
  }
  printf("kv_pool_test: ok (%ld calls, %ld refused, %ld shares, %ld with a copy)\n", calls, refused, shares, copies);
  return 0;
}
