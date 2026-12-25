// KV memory in blocks, shared between slots (Mac Studio M5 Ultra, 64 GPU cores, 256 GB, 25 Dec 2026).
//
// Every cache (K, V, indexer keys, the scales of 8-bit ones) is one buffer of `budget` blocks of kPos positions: block b is
// the rows b kPos .. b kPos + kPos - 1 of each. A slot's positions i kPos .. are in block tab [slot][i], and the kernels look it
// up there (nemochonk.metal, nc_row). Slots whose prompts start with the same text name the same blocks. A block is written
// only by the slot that took it, at positions no other slot shares: sharing `len` positions shares the full blocks and copies
// the rows of a last partial one.
//
// The table is written by the CPU, a store a block, while nothing on the GPU uses it. (At first a slot had a contiguous range
// that Metal 4 sparse mappings pointed at shared pages. On macOS 27.2.1 updateBufferMappings got slower the more it had been
// used, stalled for seconds at a time and in the end left the driver hanging.)
#pragma once
#import <Metal/Metal.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <set>
#include <vector>
#include "../../backend/metal/gpu.h"

namespace nc {

struct KvPool {
  static constexpr int kPos = 256;           // positions a block (kBlk in nemochonk.metal)
  static constexpr int kNone = 0x7fffff;     // a place without memory: a row far outside every cache, so its use is a GPU error
  struct Cache { id<MTLBuffer> buf; size_t row; };  // bytes a position
  std::vector<Cache> caches;                 // all of the model's, with a pool or without
  bool on = false;
  int n_slots = 0, ctx = 0, budget = 0;      // budget: blocks
  int* tab = nullptr;                        // [slot][ctx / kPos]: what the kernels read
  std::vector<int> ref;                      // per block
  std::set<int> spare;                       // blocks nobody holds, lowest first (a prompt's blocks lie side by side)
  std::vector<std::vector<int>> pt;          // slot -> its blocks, in position order
  struct Copy { int src, dst, from, to; };   // rows [from, to) of block src to block dst
  std::vector<Copy> copies;
  Gpu* g = nullptr;
  const bool scatter = getenv("NX_KV_SCATTER") && atoi(getenv("NX_KV_SCATTER"));  // tests: take any spare block, not the lowest
  std::mt19937 rng{1};

  static int blocks(int npos) { return (npos + kPos - 1) / kPos; }
  size_t block_bytes() const { size_t b = 0; for (auto& c : caches) b += c.row * kPos; return b; }
  int spare_blocks() const { return (int)spare.size(); }
  int used_blocks() const { return budget - spare_blocks(); }

  void init(Gpu& gpu, int slots, int context, int blocks, int* table) {
    g = &gpu; n_slots = slots; ctx = context; budget = blocks; tab = table;
    std::fill(tab, tab + (size_t)slots * (ctx / kPos), kNone);
    ref.assign(budget, 0);
    for (int b = 0; b < budget; b++) spare.insert(spare.end(), b);
    pt.resize(slots);
    on = true;
  }

  // One row of every cache. The system hands out a buffer's memory, all of it, when the GPU first uses it (70 GiB: 1.7 s): at start,
  // not while the first request waits.
  void touch() {
    @autoreleasepool {
      id<MTLCommandBuffer> cb = [g->queue commandBuffer];
      id<MTLBlitCommandEncoder> e = [cb blitCommandEncoder];
      for (const Cache& c : caches) [e fillBuffer:c.buf range:NSMakeRange(0, c.row) value:0];
      [e endEncoding];
      [cb commit];
      [cb waitUntilCompleted];
      if (cb.error) { fprintf(stderr, "nemochonk: no room for the KV memory: %s\n", cb.error.localizedDescription.UTF8String); exit(1); }
    }
  }
  int take() {  // a free block, or -1 when the budget is used up
    if (spare.empty()) return -1;
    auto it = spare.begin();
    if (scatter) std::advance(it, rng() % spare.size());
    const int b = *it;
    spare.erase(it);
    ref[b] = 1;
    return b;
  }
  void put(int b) { if (--ref[b] == 0) spare.insert(b); }
  void add(int slot, int b) { tab[(size_t)slot * (ctx / kPos) + pt[slot].size()] = b; pt[slot].push_back(b); }
  // Memory for the slot's first npos positions; false: the budget is used up (what it got stays).
  bool ensure(int slot, int npos) {
    while ((int)pt[slot].size() * kPos < npos) {
      const int b = take();
      if (b < 0) return false;
      add(slot, b);
    }
    return true;
  }
  // The slot keeps the blocks of its first npos positions.
  void trim(int slot, int npos) {
    auto& p = pt[slot];
    for (size_t i = blocks(npos); i < p.size(); i++)  // a queued copy that still reads or fills one of them goes first
      if (std::any_of(copies.begin(), copies.end(), [&](const Copy& c) { return c.src == p[i] || c.dst == p[i]; })) { flush(); break; }
    while ((int)p.size() > blocks(npos)) {
      put(p.back());
      p.pop_back();
      tab[(size_t)slot * (ctx / kPos) + p.size()] = kNone;
    }
  }
  // Slot dst (empty) starts with the first npos positions of slot src. False: no block for the partial one.
  bool share(int src, int dst, int npos) {
    const int full = npos / kPos;
    for (int i = 0; i < full; i++) { ref[pt[src][i]]++; add(dst, pt[src][i]); }
    if (npos % kPos == 0) return true;
    if (!ensure(dst, npos)) return false;
    copies.push_back({pt[src][full], pt[dst][full], 0, npos % kPos});
    return true;
  }
  // The slot goes on writing at npos: if others share the block that holds it, it gets its own copy of the rows before.
  bool own(int slot, int npos) {
    trim(slot, npos);
    const int i = npos / kPos;
    if (npos % kPos == 0 || ref[pt[slot][i]] == 1) return true;
    const int old = pt[slot][i], b = take();
    if (b < 0) return false;
    copies.push_back({old, b, 0, npos % kPos});
    put(old);  // the others still hold it
    pt[slot][i] = tab[(size_t)slot * (ctx / kPos) + i] = b;
    return true;
  }
  // Copies the queued rows. Nothing on the GPU may be using them.
  void flush() {
    if (copies.empty()) return;
    @autoreleasepool {
      id<MTLCommandBuffer> cb = [g->queue commandBuffer];
      id<MTLBlitCommandEncoder> e = [cb blitCommandEncoder];
      for (const Copy& c : copies)
        for (const Cache& k : caches)
          [e copyFromBuffer:k.buf sourceOffset:((size_t)c.src * kPos + c.from) * k.row toBuffer:k.buf destinationOffset:((size_t)c.dst * kPos + c.from) * k.row
                       size:(size_t)(c.to - c.from) * k.row];
      [e endEncoding];
      [cb commit];
      [cb waitUntilCompleted];
      if (cb.error) { fprintf(stderr, "nemochonk: GPU error (KV copy): %s\n", cb.error.localizedDescription.UTF8String); exit(1); }
    }
    copies.clear();
  }
};

}  // namespace nc
