// Where nc_server starts a prompt (host only): the longest prefix of it that is in memory, and whether it pays to wait for a
// longer one that another request is reading (the core scheduler's fan-out). The recurrent state cannot be taken back by a token,
// so a prefix counts only where a snapshot of the state was saved, or where an idle slot stands at its very end.
#pragma once
#include <algorithm>
#include <cstring>
#include <memory>
#include <vector>

namespace nc {

// A snapshot after the first len tokens of a slot, held once however many slots go on from it. kText: the end of a long system
// prompt or of a text that several prompts begin with. The slot's next one replaces the others: kEnd, a prompt's end, and kMark,
// some way before the end of a long one.
enum SnapKind { kEnd, kMark, kText };
struct Snap { int len; std::shared_ptr<std::vector<char>> state; SnapKind kind; };

constexpr int kSnapMinRows = 17;  // the smallest chunk that ends or starts at a snapshot inside a text (nc_server, stop_at)

inline int common_prefix(const std::vector<int>& a, const std::vector<int>& b) {
  const int n = (int)std::min(a.size(), b.size());
  int i = 0;
  while (i + 256 <= n && !memcmp(&a[i], &b[i], 1024)) i += 256;
  while (i < n && a[i] == b[i]) i++;
  return i;
}
inline int prompt_end(const std::vector<int>& p) {  // for a snapshot: before a trailing [THINK][/THINK] (the front end's
  const int P = (int)p.size();                      // thinking-off suffix, which the next turn's template does not repeat)
  return P >= 2 && p[P - 2] == 34 && p[P - 1] == 35 ? P - 2 : P;
}

struct Prefix {
  int len = 0, slot = -1, snap = -1;  // the first len tokens from this slot's snapshot (-1: from where the idle slot stands)
  int lead = -1;                      // the request in this slot reads more of the same text: wait until it is at `stop`
  int stop = 0;                       // lead -1: save a snapshot there, where the prompt leaves a text in memory (0: nowhere)
};

// slots[s]: req (null: idle; else prompt, fed: the tokens it has read, decoding, hint: where it saves a snapshot next), toks
// (idle: the tokens it holds), snaps by length. shared: a prefix may be in a busy slot too, and be waited for (NC_KV_GIB).
// fanout_min, branch_min: how many tokens are worth waiting for, how many a snapshot where prompts part (0: never)
template <class Slot>
Prefix find_prefix(const std::vector<Slot>& slots, const std::vector<int>& p, bool shared, int fanout_min, int branch_min) {
  Prefix a;
  const int P = (int)p.size();
  int ahead = 0, past = 0;  // the most text in common: with what a request is still to read, with what is held
  for (int s = 0; s < (int)slots.size(); s++) {
    const Slot& q = slots[s];
    if (q.req && !shared) continue;
    const std::vector<int>& held = q.req ? q.req->fed : q.toks;
    const int c = std::min(common_prefix(held, p), P - 1);
    if (!q.req && c == (int)held.size() && c > a.len) a.len = c, a.slot = s, a.snap = -1;
    for (int i = (int)q.snaps.size(); i-- > 0;)
      if (q.snaps[i].len <= c && q.snaps[i].len > a.len) a.len = q.snaps[i].len, a.slot = s, a.snap = i;
    if (!shared) continue;
    past = std::max(past, c);
    if (!q.req || q.req->decoding) continue;
    const int more = std::min(common_prefix(q.req->prompt, p), P - kSnapMinRows);
    if (more >= (int)held.size() + kSnapMinRows && more > ahead) ahead = more, a.lead = s;
  }
  // a stop is a multiple of 32, so that prompts that part a few tokens apart use one, and leaves no chunk of a few rows beside it
  if (a.lead >= 0 && fanout_min > 0 && ahead >= a.len + fanout_min) {
    const auto& q = *slots[a.lead].req;
    const int fed = (int)q.fed.size(), end = prompt_end(q.prompt);  // it saves a snapshot there anyway
    const bool set = q.hint > fed && q.hint <= ahead;  // one at a time: from there the next one is looked for
    a.stop = set ? q.hint : ahead >= end ? end : std::min(ahead, end - kSnapMinRows) / 32 * 32;
    if (set || a.stop >= fed + kSnapMinRows) return a;
  }
  a.lead = -1;
  a.stop = std::min(past, prompt_end(p) - kSnapMinRows) / 32 * 32;
  if (branch_min <= 0 || a.stop < a.len + branch_min) a.stop = 0;
  return a;
}

}  // namespace nc
