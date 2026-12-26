// prefix_test (host-only): nc::find_prefix on random slots against plain searches. Texts branch off one another at random
// places, some slots are idle, some requests read, some write. The prefix must be the longest there is, with a state that
// belongs to it; a request that is waited for must still have the same text ahead of it, and nobody waits, or saves a snapshot,
// for little.
#include <cstdio>
#include <random>
#include "models/nemochonk/prefix.h"

#define CHECK(x) do { if (!(x)) { printf("FAILED line %d: %s (case %ld)\n", __LINE__, #x, n); return 1; } } while (0)

using Toks = std::vector<int>;
struct Req { Toks prompt, fed; bool decoding = false; int hint = 0; };
struct Slot { Req* req = nullptr; Toks toks; std::vector<nc::Snap> snaps; };

int main() {
  std::mt19937 g(5);
  auto upto = [&](int n) { return (int)(g() % (n + 1)); };
  auto begins = [](const Toks& a, const Toks& b, int n) {  // both with the same n tokens
    return n <= (int)a.size() && n <= (int)b.size() && std::equal(a.begin(), a.begin() + n, b.begin());
  };
  long waits = 0, stops = 0, found = 0;
  for (long n = 0; n < 40000; n++) {
    std::vector<Toks> texts;
    auto text = [&] {  // a new one, or one that leaves an earlier one somewhere
      Toks t;
      if (!texts.empty() && g() % 6) {
        const Toks& o = texts[g() % texts.size()];
        t.assign(o.begin(), o.begin() + upto((int)o.size()));
      }
      for (int k = 1 + upto(g() % 3 ? 40 : 3000); k-- > 0;) t.push_back(40 + g() % 5);
      if (g() % 4 == 0) { t.push_back(34); t.push_back(35); }
      texts.push_back(t);
      return t;
    };
    std::vector<Slot> slots(1 + g() % 6);
    std::vector<Req> reqs(slots.size());
    for (size_t s = 0; s < slots.size(); s++) {
      Slot& q = slots[s];
      const Toks t = text();
      const int held = upto((int)t.size());
      if (g() % 3 == 0) q.toks.assign(t.begin(), t.begin() + held);
      else {
        q.req = &reqs[s];
        q.req->prompt = t;
        q.req->decoding = g() % 2;
        q.req->fed.assign(t.begin(), t.begin() + (q.req->decoding ? (int)t.size() : std::min(held, (int)t.size() - 1)));
        for (int k = q.req->decoding ? upto(50) : 0; k-- > 0;) q.req->fed.push_back(40 + g() % 5);
        if (g() % 2) q.req->hint = upto(nc::prompt_end(t));
      }
      const int h = (int)(q.req ? q.req->fed : q.toks).size();
      for (int at = 0; g() % 3 && (at += 1 + upto(h)) <= h;) q.snaps.push_back({at, nullptr, nc::SnapKind(g() % 3)});
    }
    const Toks p = text();
    const int P = (int)p.size();
    const bool shared = g() % 4;
    const int fanout_min = std::vector<int>{0, 100, 512, 1024}[g() % 4], branch_min = std::vector<int>{0, 100, 512}[g() % 3];
    const nc::Prefix a = nc::find_prefix(slots, p, shared, fanout_min, branch_min);
    int best = 0, ahead = 0, past = 0;
    for (const Slot& q : slots) {
      if (q.req && !shared) continue;
      const Toks& h = q.req ? q.req->fed : q.toks;
      if (!q.req && (int)h.size() < P && begins(h, p, (int)h.size())) best = std::max(best, (int)h.size());
      for (const auto& x : q.snaps) if (x.len < P && begins(h, p, x.len)) best = std::max(best, x.len);
      for (int k = 1; k < P && begins(h, p, k); k += 97) past = std::max(past, k);
      if (!q.req || q.req->decoding) continue;
      for (int k = (int)h.size() + 100; k < P - 100 && begins(q.req->prompt, p, k); k += 97) ahead = std::max(ahead, k);
    }
    CHECK(a.len == best && (a.slot >= 0) == (best > 0));
    if (a.slot >= 0) {
      const Slot& q = slots[a.slot];
      CHECK(a.snap < 0 ? !q.req && (int)q.toks.size() == a.len : q.snaps[a.snap].len == a.len);
      CHECK(begins(q.req ? q.req->fed : q.toks, p, a.len));
    }
    found += a.slot >= 0;
    CHECK(shared || (a.lead < 0 && !a.stop));
    if (a.lead >= 0) {
      const Req& q = *slots[a.lead].req;
      const int left = nc::prompt_end(q.prompt) - a.stop, fed = (int)q.fed.size();
      CHECK(fanout_min && !q.decoding && begins(q.prompt, p, a.stop) && a.stop > fed && P - a.stop >= nc::kSnapMinRows);
      const bool hint = q.hint > fed && begins(q.prompt, p, q.hint) && P - q.hint >= nc::kSnapMinRows;  // it stops there first
      if (hint) CHECK(a.stop == q.hint);
      else CHECK(a.stop >= fed + nc::kSnapMinRows && a.stop >= a.len + fanout_min - 48 && (!left || left >= nc::kSnapMinRows));
      waits++;
    } else if (a.stop) {
      bool there = false;
      for (const Slot& q : slots) there |= begins(q.req ? q.req->fed : q.toks, p, a.stop);
      CHECK(there && branch_min && a.stop >= a.len + branch_min && nc::prompt_end(p) - a.stop >= nc::kSnapMinRows);
      stops++;
    }
    if (shared && a.lead < 0) {
      CHECK(!fanout_min || ahead < a.len + fanout_min + 200);
      CHECK(!branch_min || a.stop || past < a.len + branch_min + 200);
    }
  }
  printf("prefix_test: ok (of 40000 %ld found a prefix, %ld wait for a longer one, %ld save a snapshot for the next)\n",
         found, waits, stops);
  return 0;
}
