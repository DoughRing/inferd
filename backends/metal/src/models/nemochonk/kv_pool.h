// NemoChonk's K / V memory in blocks of kPos positions, and which slot holds them (host only). Block b is the rows b kPos ..
// (b + 1) kPos - 1 of every cache: K, V, indexer keys, their scales. The kernels find a slot's rows through tab [slot][position /
// kPos] (nc_row, args.h), which is written between steps, while nothing on the GPU reads it.
// With a budget (NC_KV_GIB) the slots take blocks as they grow and give them back; without one each has a whole context of its
// own, in order, and hold() has nothing to do.
#pragma once
#include <algorithm>
#include <numeric>
#include <vector>
#include "args.h"

namespace nc {

struct KvPool {
  static constexpr int kPos = kNcBlk;
  int slots = 0, per = 0, blocks = 0;  // per: blocks of a whole context; blocks: the budget (0: none)
  int* tab = nullptr;
  std::vector<int> size, spare;  // how many blocks a slot holds; the blocks nobody holds
  static int need(int npos) { return (npos + kPos - 1) / kPos; }
  size_t rows() const { return (size_t)(blocks ? blocks : slots * per) * kPos; }  // of a cache

  void init(int n_slots, int ctx, int budget, int* table) {
    slots = n_slots; per = ctx / kPos; blocks = std::min(budget, slots * per); tab = table;
    size.assign(slots, 0);
    spare.resize(blocks);
    std::iota(spare.begin(), spare.end(), 0);
    if (!blocks) std::iota(tab, tab + (size_t)slots * per, 0);
  }
  // The slot holds the blocks of its first npos positions and no others. false: the budget is used up (what it got stays)
  bool hold(int s, int npos) {
    if (!blocks) return true;
    int* t = tab + (size_t)s * per;
    while (size[s] > need(npos)) spare.push_back(t[--size[s]]);
    for (; size[s] < need(npos); spare.pop_back()) {
      if (spare.empty()) return false;
      t[size[s]++] = spare.back();
    }
    return true;
  }
  bool grow(int s, int npos) { return !blocks || size[s] >= need(npos) || hold(s, npos); }  // at least those
};

}  // namespace nc
