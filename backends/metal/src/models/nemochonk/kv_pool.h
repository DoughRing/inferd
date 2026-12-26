// NemoChonk's K / V memory in blocks of kPos positions, and which slot holds them (host only). Block b is the rows b kPos ..
// (b + 1) kPos - 1 of every cache: K, V, indexer keys, their scales. The kernels find a slot's rows through tab [slot][position /
// kPos] (nc_row, args.h), which is written between steps, while nothing on the GPU reads it.
// With a budget (NC_KV_GIB) the slots take blocks as they grow and give them back, and slots that begin with the same text hold
// the same blocks (share); without one each has a whole context of its own, in order, and there is nothing to do here.
#pragma once
#include <algorithm>
#include <numeric>
#include <utility>
#include <vector>
#include "args.h"

namespace nc {

struct KvPool {
  static constexpr int kPos = kNcBlk;
  int slots = 0, per = 0, blocks = 0;  // per: blocks of a whole context; blocks: the budget (0: none)
  int* tab = nullptr;
  std::vector<int> size, spare, ref;  // how many blocks a slot holds; the blocks nobody holds; how many slots hold a block
  static int need(int npos) { return (npos + kPos - 1) / kPos; }
  size_t rows() const { return (size_t)(blocks ? blocks : slots * per) * kPos; }  // of a cache

  void init(int n_slots, int ctx, int budget, int* table) {
    slots = n_slots; per = ctx / kPos; blocks = std::min(budget, slots * per); tab = table;
    size.assign(slots, 0); ref.assign(blocks, 0);
    spare.resize(blocks);
    std::iota(spare.begin(), spare.end(), 0);
    if (!blocks) std::iota(tab, tab + (size_t)slots * per, 0);
  }
  // The slot holds the blocks of its first npos positions and no others. false: the budget is used up (what it got stays)
  bool hold(int s, int npos) {
    if (!blocks) return true;
    int* t = tab + (size_t)s * per;
    while (size[s] > need(npos)) if (const int b = t[--size[s]]; !--ref[b]) spare.push_back(b);
    for (; size[s] < need(npos); spare.pop_back()) {
      if (spare.empty()) return false;
      ref[t[size[s]++] = spare.back()] = 1;
    }
    return true;
  }
  bool grow(int s, int npos) { return !blocks || size[s] >= need(npos) || hold(s, npos); }  // at least those
  int common(int a, int b, int most) const {  // how many blocks slots a and b both begin with, up to most
    int n = 0;
    while (n < most && tab[(size_t)a * per + n] == tab[(size_t)b * per + n]) n++;
    return n;
  }
  // Slot dst goes on after the first npos positions of slot src, or of its own (src == dst), and holds no more than those. Whole
  // blocks are held in common. A last partial one is written on, so it is dst's own: the caller copies its rows from block
  // copy.first to copy.second, unless both are -1. false: no block left for it
  bool share(int src, int dst, int npos, std::pair<int, int>& copy) {
    copy = {-1, -1};
    if (!blocks) return true;
    const int whole = npos / kPos, *from = tab + (size_t)src * per;
    int* to = tab + (size_t)dst * per;
    hold(dst, src == dst ? npos : 0);
    if (src != dst) for (; size[dst] < whole; size[dst]++) ref[to[size[dst]] = from[size[dst]]]++;
    if (npos % kPos == 0 || (src == dst && ref[to[whole]] == 1)) return true;
    copy.first = from[whole];
    hold(dst, whole * kPos);
    if (!hold(dst, npos)) return false;
    copy.second = to[whole];
    return true;
  }
};

}  // namespace nc
