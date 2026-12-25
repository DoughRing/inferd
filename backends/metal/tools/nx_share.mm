// nx_share MODEL TOKENS CTX B,B,.. [TAIL=100] [REPS=6]: decode steps of B slots that begin with the same CTX tokens (read once,
// then given to every slot) and have TAIL tokens of their own after them. Steps with and without the shared scan (NX_SHARE)
// alternate on the same slots; ms on the GPU, best / median. PROF_KERNELS=1: the split by kernel.
//   NX_KV_GIB=g   the slots share memory (KvPool); without it every slot has a copy, and Seq::ksrc / kshared say so
//   NX_DOCS=d     d texts behind one start of NX_SYS=1024 tokens; slot b has text b % d
//   NX_ROWS=r     rows a slot in each step (a verify step has 1 + its drafts)
//   NX_DRAFT=k    the drafter too: k drafts for every slot before each step
//   NX_PICKS=1    first, at every B: each attention block's picks against the plain scan's on the same queries, the logits,
//                 and with NX_DRAFT the drafts themselves; with NX_EXP_MAX over 256 also the two expert routes on the same step
//   NX_PROMPT=p   in that check the last slot reads p rows of prompt while the others decode
//   NX_HASH=1     a fingerprint of the timed steps' logits and drafts: the same number from two builds or layouts means the same bits
//   NX_EXPERTS=1  how many different experts a step's rows pick, a layer
#include <algorithm>
#include <array>
#include <chrono>
#include <map>
#include <sstream>
#include <thread>
#include "../src/models/nemochonk/model.h"
static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
static std::vector<int> ints(const char* s) { std::vector<int> v; std::stringstream ss(s); std::string x; while (std::getline(ss, x, ',')) v.push_back(atoi(x.c_str())); return v; }
static int opt(const char* n, int d) { const char* v = getenv(n); return v && *v ? atoi(v) : d; }
template <class F> static void par(int n, F&& f) { std::vector<std::thread> th; for (int k = 0; k < 16; k++) th.emplace_back([&, k] { for (int i = k; i < n; i += 16) f(i); }); for (auto& t : th) t.join(); }
static uint64_t mark(uint64_t h, const void* p, size_t n) { const uint32_t* w = (const uint32_t*)p; for (size_t i = 0; i < n / 4; i++) h = (h ^ w[i]) * 0x100000001b3ull + (h >> 29); return h; }
int main(int argc, char** argv) {
  knob::init(argc, argv, "nx_share");
  if (argc < 5) { fprintf(stderr, "usage: nx_share MODEL TOKENS CTX B,.. [TAIL] [REPS]\n"); return 1; }
  const std::string dir = argv[1];
  std::ifstream pf(dir + "/params.json"); std::stringstream ps; ps << pf.rdbuf();
  const json::Value params = json::parse(ps.str());
  std::string bdir = [[[[NSBundle mainBundle] executablePath] stringByDeletingLastPathComponent] UTF8String];
  Gpu g(bdir + "/nemochonk.metallib");
  g.add_source(bdir + "/nc_kernels.metal");
  std::vector<std::vector<int>> tx;
  { std::ifstream in(argv[2]); std::string l; while (std::getline(in, l)) { std::istringstream ss(l); std::vector<int> v; int x; while (ss >> x) v.push_back(x); if (v.size() > 400) tx.push_back(v); } }
  const int ctx = atoi(argv[3]), tail = argc > 5 ? atoi(argv[5]) : 100, reps = argc > 6 ? atoi(argv[6]) : 6;
  auto Bs = ints(argv[4]);
  std::sort(Bs.rbegin(), Bs.rend());  // most slots first: every slot of a later run has been in every step
  const int Bm = Bs[0], docs = std::max(1, opt("NX_DOCS", 1)), sys = docs > 1 ? opt("NX_SYS", 1024) : 0, R = opt("NX_ROWS", 1), K = opt("NX_DRAFT", 0);
  const int used = tail + R * (int)Bs.size() * (2 * reps + 6) + 16 + opt("NX_PROMPT", 0);
  auto fill = [&](std::vector<int>& v, size_t l, int n) { for (; (int)v.size() < n; l++) { const auto& t = tx[l % tx.size()]; v.insert(v.end(), t.begin(), t.end()); } v.resize(n); };
  std::vector<std::vector<int>> text(docs), own(Bm);  // the shared texts; what each slot goes on with
  for (int d = 0; d < docs; d++) { fill(text[d], 0, sys); fill(text[d], 1 + d * 29 % tx.size(), ctx); }
  for (int b = 0; b < Bm; b++) { const auto& t = tx[(b * 7 + 3) % tx.size()]; for (int i = 0; i < used; i++) own[b].push_back(t[(b * 13 + 1 + i) % t.size()]); }
  auto at = [&](int b, int p) { return p < ctx ? text[b % docs][p] : own[b][p - ctx]; };
  nc::Model m(g, dir, params, 4096, Bm, ctx + used, Bm * R + 1, K);
  fprintf(stderr, "matrix op trials: a %s, b %s, c %s in %.1f ms\n", m.ops.a ? "ok" : "off", m.ops.b ? "ok" : "off", m.ops.c ? "ok" : "off", m.ops.ms);
  auto run = [&](std::vector<nc::Model::Seq>& sq) {  // one step; the drafter still has to read its rows
    int T = 0;
    for (auto& q : sq) T += q.n;
    m.no_draft(T);
    const double t = m.step(sq);
    int row = 0;
    for (auto& q : sq) { for (int i = 0; i < q.n; i++) m.miss(q.slot, q.pos0 + i, at(q.slot, q.pos0 + i + 1), row + i); row += q.n; }
    return t;
  };
  auto read = [&](int slot, int from, int to) {
    for (int p = from; p < to; p += 2048) { std::vector<nc::Model::Seq> sq{{slot, p, std::min(2048, to - p), text[slot].data() + p, 0}}; run(sq); }
  };
  const double t0 = now();
  m.zero_slot(0);
  if (docs > 1) { read(0, 0, sys); for (int d = 1; d < docs; d++) m.copy_slot(0, d, sys); }
  for (int d = 0; d < docs; d++) read(d, sys, ctx);
  const double t1 = now();
  if (m.pool.on) for (int b = docs; b < Bm; b++) m.copy_slot(b % docs, b, ctx);
  else { m.no_draft(4096); par(std::max(0, Bm - docs), [&](int i) { m.copy_slot((docs + i) % docs, docs + i, ctx); }); }
  const double t2 = now();
  for (int b = 0; b < Bm;) {
    std::vector<nc::Model::Seq> sq;
    for (int rows = 0; b < Bm && rows + tail <= 4096; b++, rows += tail) sq.push_back({b, ctx, tail, own[b].data(), 0});
    run(sq);
  }
  fprintf(stderr, "ready: %d shared (%d texts, %d in all of them) + %d own tokens a slot, %d slots%s; prompts %.1f s, copies %.1f s, tails %.1f s; GPU allocated %.1f GiB\n",
          ctx, docs, docs > 1 ? sys : ctx, tail, Bm, m.pool.on ? " on shared memory" : "", t1 - t0, t2 - t1, now() - t2, g.dev.currentAllocatedSize / 1073741824.0);
  int pos = ctx + tail;
  auto seqs = [&](int B) {
    std::vector<nc::Model::Seq> sq;
    for (int b = 0; b < B; b++) {
      sq.push_back({b, pos, R, &own[b][pos - ctx], R});
      if (!m.pool.on) { sq.back().ksrc = b % docs; sq.back().kshared = ctx; }
    }
    return sq;
  };
  auto kernels = [](const char* what, int n, std::map<std::string, double>& sum) {
    std::vector<std::pair<double, std::string>> v; double tot = 0;
    for (auto& [k, ms] : sum) { v.push_back({ms / n, k}); tot += ms / n; }
    std::sort(v.rbegin(), v.rend());
    printf("    %s, kernels one at a time (%.2f ms):", what, tot);
    for (auto& [ms, k] : v) if (ms > 0.006 * tot) printf(" %s %.2f", k.c_str(), ms);
    printf("\n");
  };
  const auto md = [](std::vector<double> v) { std::sort(v.begin(), v.end()); return v.empty() ? 0. : v[v.size() / 2]; };
  const auto lo = [](const std::vector<double>& v) { return v.empty() ? 0. : *std::min_element(v.begin(), v.end()); };
  const bool shared0 = m.nx_share;
  for (int B : Bs) {
    const int T = B * R;
    if (K) { m.draft({}); auto sq = seqs(B); run(sq); pos += R; }  // every slot has rows for the drafter: it is asked for all of them
    if (opt("NX_PICKS", 0)) {
      // the step that is checked: with NX_PROMPT=p the last slot reads p rows of prompt in it while the others decode
      const int P = opt("NX_PROMPT", 0), tk = m.cfg.topk, V = m.cfg.V;
      const auto psq = [&] { auto sq = seqs(B); if (P) { sq.back().n = P; sq.back().out = 1; } return sq; };
      int T = 0, nout = 0;
      for (auto& q : psq()) { T += q.n; nout += q.out; }
      struct Cmp { size_t lists = 0, diff = 0, keys = 0, order = 0; double worst = 0, rel[2] = {0, 0}; };
      size_t picked = 0, once = 0;
      std::vector<std::vector<char>> st(B);
      if (K) {  // every slot has rows for the drafter: it is asked for all of them
        std::vector<char> has(B, 0);
        for (auto& x : m.missed) if (x.slot < B) has[x.slot] = 1;
        if (std::count(has.begin(), has.end(), 1) != B) { printf("the test is wrong: a slot has no rows for the drafter\n"); return 1; }
      }
      par(B, [&](int b) { m.save_state(b, st[b]); });
      const auto back = [&] { par(B, [&](int b) { m.load_state(b, st[b]); }); };
      // the picks of the n rows of table rt as positions in their slots (the kernels give cache rows)
      const auto positions = [&](const int* p, const int* rt, int n) {
        constexpr int B = nc::KvPool::kPos;
        const int nb = m.max_ctx / B;
        std::map<int, std::map<int, int>> at;  // slot -> cache block -> its place in the slot
        std::vector<int> out((size_t)n * tk);
        for (int t = 0; t < n; t++) {
          const int* tab = (const int*)m.kvblk.contents + (size_t)rt[4 * t] * nb;
          auto& w = at[rt[4 * t]];
          if (w.empty()) for (int i = 0; i < nb && tab[i] != nc::KvPool::kNone; i++) w[tab[i]] = i;
          for (int k = 0; k < tk; k++) {
            const int r = p[(size_t)t * tk + k];
            const auto it = w.find(r / B);
            out[(size_t)t * tk + k] = it == w.end() ? -1 : it->second * B + r % B;
          }
        }
        return out;
      };
      // m.ixidx / ixsc hold the picks and scores for the n rows of table rt: against the plain scan of the same queries.
      // c[0]: rows of short sequences, c[1]: of long ones (nx_ix_score, which sharing does not change)
      const auto compare = [&](id<MTLBuffer> rtb, int n, int aidx, Cmp (&c)[2]) {
        const int* rt = (const int*)rtb.contents;
        const int* p = (const int*)m.ixidx.contents; const float* q = (const float*)m.ixsc.contents;
        int maxn = 0;
        std::vector<char> isl(n, 0);
        for (int t = 0; t < n;) { int u = t; while (u < n && rt[4 * u] == rt[4 * t]) u++; for (int k = t; k < u; k++) isl[k] = u - t >= 8; t = u; }
        for (int t = 0; t < n; t++) maxn = std::max(maxn, rt[4 * t + 1] + 1);
        const std::vector<int> a = positions(p, rt, n);
        if (std::count(a.begin(), a.end(), -1)) { printf("A PICK IS NOT IN ITS SLOT\\n"); return false; }
        std::vector<float> sa((size_t)n * maxn);
        for (int t = 0; t < n; t++) memcpy(&sa[(size_t)t * maxn], q + (size_t)t * m.score_w(maxn), (size_t)maxn * 4);
        @autoreleasepool {  // every row reads its own slot's keys
          id<MTLCommandBuffer> cb = [g.queue commandBuffer]; Enc e(g, cb);
          memset(m.ixsc.contents, 0xff, (size_t)n * m.score_w(maxn) * 4);
          NcIx ix{n, m.cfg.ixH * 128, 128 + m.cfg.ixH, m.max_ctx, 1.f / std::sqrt(128.f) / std::sqrt((float)m.cfg.ixH), m.cfg.ixH, m.score_w(maxn)};
          e.k(m.ixq == 0 ? "nc_ix_score_t" : m.ixq == 1 ? "nc_ix_score_t_b16" : "nc_ix_score_t_q8").buf(0, m.ixqo).buf(1, m.ixkwo).buf(2, m.ixk[aidx])
              .buf(3, m.ixsc).args(4, ix).buf(5, rtb).buf(6, m.ixs[aidx]).buf(12, m.kvblk);
          e.groups(MTLSizeMake((maxn + 7) / 8, (n + 15) / 16, 1), MTLSizeMake(256, 1, 1));
          NcSel sl{n, tk, m.score_w(maxn), m.max_ctx};
          e.k("nx_ix_topk").buf(0, m.ixsc).buf(1, m.ixidx).buf(2, m.ixcnt).args(3, sl).buf(4, rtb).buf(12, m.kvblk);
          e.groups(MTLSizeMake(n, 1, 1), MTLSizeMake(1024, 1, 1));
          e.end(); [cb commit]; [cb waitUntilCompleted];
          if (cb.error) { printf("GPU error: %s\n", cb.error.localizedDescription.UTF8String); return false; }
        }
        const std::vector<int> plain_ = positions(p, rt, n);
        for (int t = 0; t < n; t++) {
          Cmp& z = c[(int)isl[t]];
          z.lists++;
          const int keys_ = rt[4 * t + 1] + 1;
          const float *s1 = q + (size_t)t * m.score_w(maxn), *s0 = &sa[(size_t)t * maxn];
          float mx = 1e-30f;
          for (int k = 0; k < keys_; k++) mx = std::max(mx, std::fabs(s1[k]));
          for (int k = 0; k < keys_; k++) { const double d = std::fabs((double)s1[k] - s0[k]) / mx; double& r = z.rel[k >= ctx / 256 * 256]; r = std::max(r, d == d ? d : 1e9); }
          const int *x = a.data() + (size_t)t * tk, *w = plain_.data() + (size_t)t * tk;
          std::vector<int> only;
          std::set_symmetric_difference(x, x + tk, w, w + tk, std::back_inserter(only));
          if (only.empty()) { z.order += memcmp(x, w, (size_t)tk * 4) != 0; continue; }
          z.diff++; z.keys += only.size() / 2;
          float l = 1e30f, h = -1e30f;
          for (int k : only) { l = std::min(l, s1[k]); h = std::max(h, s1[k]); }
          z.worst = std::max(z.worst, (double)(h - l) / mx);
        }
        return true;
      };
      const auto tell = [&](const char* what, const Cmp& z) {
        if (z.lists) printf("  %s: %zu of %zu pick lists differ from the plain scan's (%zu keys in all, within %.1e of each other; %zu lists in another order); scores differ by up to %.1e among the shared keys, %.1e among the row's own\n",
                            what, z.diff, z.lists, z.keys, z.worst, z.order, z.rel[0], z.rel[1]);
      };
      const auto klt = [&](const std::vector<float>& a, const std::vector<float>& b) {  // KL(a | b): mean, worst; rows with the same top token
        std::vector<double> kl(nout); std::vector<char> top(nout);
        par(nout, [&](int t) {
          const float *x = &a[(size_t)t * V], *z = &b[(size_t)t * V];
          const float mx = *std::max_element(x, x + V), mz = *std::max_element(z, z + V);
          double sx = 0, sz = 0, k = 0;
          for (int i = 0; i < V; i++) { sx += std::exp((double)x[i] - mx); sz += std::exp((double)z[i] - mz); }
          for (int i = 0; i < V; i++) { const double p = std::exp((double)x[i] - mx) / sx; if (p > 1e-12) k += p * (std::log(p) - ((double)z[i] - mz - std::log(sz))); }
          kl[t] = k; top[t] = std::max_element(x, x + V) - x == std::max_element(z, z + V) - z;
        });
        double sum = 0, big = 0; int eq = 0;
        for (int t = 0; t < nout; t++) { sum += kl[t]; big = std::max(big, kl[t]); eq += top[t]; }
        return std::array<double, 3>{sum / nout, big, (double)eq};
      };
      const auto whole = [&](bool sh) { m.nx_share = sh; m.step(psq()); back(); const float* l = (const float*)m.logits.contents; return std::vector<float>(l, l + (size_t)nout * V); };
      printf("check: %d slots, %d rows%s, index keys %s\n", B, T, P ? (" (" + std::to_string(P) + " of them one slot's prompt)").c_str() : "", m.ixq == 0 ? "f32" : m.ixq == 1 ? "bf16" : "int8");
      const std::vector<float> plain = whole(false);
      if (const char* f = getenv("NX_LOGITS")) {  // the first run writes this step's logits there, the next ones compare theirs
        const std::string fn = std::string(f) + "." + std::to_string(B);
        if (FILE* h = fopen(fn.c_str(), "rb")) {
          std::vector<float> was(plain.size());
          const bool full = fread(was.data(), 4, was.size(), h) == was.size();
          fclose(h);
          const auto r = klt(was, plain);
          if (full) printf("  against the logits in %s: KL mean %.2e, worst %.2e; same top token in %.0f of %d\n", fn.c_str(), r[0], r[1], r[2], nout);
        } else if (FILE* w = fopen(fn.c_str(), "wb")) { fwrite(plain.data(), 4, plain.size(), w); fclose(w); printf("  logits written to %s\n", fn.c_str()); }
      }
      const bool op = m.nx_ixop && m.ixq;
      for (int v = 0; v < 1 + op; v++) {
        m.nx_ixop = op && !v;
        printf(" shared keys on the %s\n", m.nx_ixop ? "matrix units" : "row kernel");
        Cmp c[2];
        for (size_t li = 0; li < m.Ls.size(); li++) {
          const auto& y = m.Ls[li];
          if (y.b.mixer != '*') continue;  // these all have a MoE FFN, after which dbg_stop ends the step
          m.nx_share = true; m.dbg_stop = (int)li; m.step(psq()); m.dbg_stop = -1;
          const bool on = m.scans[0].shared;
          back();
          if (!on) { printf("  NOTHING IS SHARED (keys of this format, or these rows, keep the plain scan)\n"); break; }
          if (!compare(m.rtab, T, y.aidx, c)) return 1;
          const int* rt = (const int*)m.rtab.contents;
          const std::vector<int> p = positions((const int*)m.ixidx.contents, rt, T);
          if (!v) for (int d = 0; d < docs; d++) {  // how often the shared rows are picked, and how many of them at all
            std::vector<char> seen(ctx, 0);
            for (int t = 0; t < T; t++) if (rt[4 * t] % docs == d) for (int k = 0; k < tk; k++) { const int z = p[(size_t)t * tk + k]; if (z >= 0 && z < ctx) { picked++; once += !seen[z]; seen[z] = 1; } }
          }
        }
        tell("the step's rows", c[0]);
        tell("the prompt's rows (nx_ix_score, the same with and without sharing)", c[1]);
        const std::vector<float> shared = whole(true);
        const auto r = klt(plain, shared);
        printf("  whole step, shared against plain: KL mean %.2e, worst %.2e; same top token in %.0f of %d\n", r[0], r[1], r[2], nout);
        double best[2] = {1e9, 1e9};
        for (int q = 0; q < 8; q++) { m.nx_share = q & 1; best[q & 1] = std::min(best[q & 1], m.step(psq()) * 1e3); back(); }
        printf("  this step: plain %.2f ms, shared %.2f ms\n", best[0], best[1]);
      }
      m.nx_ixop = op;
      if (once) printf("  %.0f picks a layer fall on shared keys, on %.0f different ones (%.1f rows a key)\n", picked / 8., once / 8., (double)picked / once);
      if (K) {  // the drafter's own layer, pass by pass, and then the drafts: the same rows to read and the same asks, both ways
        Cmp c[2];
        const auto missed = m.missed; const int nhold = m.nhold;
        const auto draft = [&](bool sh, int depth) {
          std::vector<nc::Model::Ask> ask;
          for (int b = 0; b < B; b++) ask.push_back({b, depth});
          m.missed = missed; m.nhold = nhold; m.nx_share = sh;
          m.draft(ask);
        };
        int shared = 0;
        for (int d = 0; d < K; d++) {
          draft(true, d + 1);  // its last pass is pass d
          shared += m.scans[1 + d].shared;
          if (!compare(m.row_t[d], d ? B : (int)missed.size(), m.nA, c)) return 1;
        }
        printf("  the drafter: %d of %d passes shared, %zu rows in the first\n", shared, K, missed.size());
        tell("its short sequences", c[0]);
        tell("its long ones", c[1]);
        std::vector<int> id[2]; std::vector<float> pr[2];
        for (int w = 0; w < 2; w++) { draft(w, K); for (int b = 0; b < B; b++) for (int d = 0; d < K; d++) { id[w].push_back(m.pick(b, d)); pr[w].push_back(m.prob(b, d)); } }
        int any = 0; double dp = 0;
        for (int b = 0; b < B; b++) for (int d = 0; d < K; d++) {
          const int i = b * K + d;
          if (id[0][i] != id[1][i]) { any++; break; }  // the later ones answer another question
          dp = std::max(dp, std::fabs((double)pr[0][i] - pr[1][i]));
        }
        printf("  %d of %d lines of %d drafts differ; probabilities within %.1e\n", any, B, K, dp);
        m.missed = missed; m.nhold = nhold;
      }
      const bool stable = m.nx_stable;
      for (int w = 0; w < 2; w++) {  // does the same step repeat itself to the bit? with the experts' rows in any order, then in the step's
        m.nx_stable = w;
        const std::vector<float> first = whole(true);
        int moved = 0; double best = 1e9;
        for (int r = 0; r < 6; r++) {
          const std::vector<float> again = whole(true);
          std::vector<char> df(nout, 0);
          par(nout, [&](int t) { df[t] = memcmp(&first[(size_t)t * V], &again[(size_t)t * V], (size_t)V * 4) != 0; });
          moved += (int)std::count(df.begin(), df.end(), 1);
        }
        for (int q = 0; q < 6; q++) { best = std::min(best, m.step(psq()) * 1e3); back(); }
        const auto r = klt(plain, first);
        printf("  experts' rows in %s order: %d of %d rows change when the step is repeated 6 times; %.2f ms; against the first plain step KL mean %.2e, worst %.2e\n", w ? "the step's" : "any       ", moved, 6 * nout, best, r[0], r[1]);
      }
      m.nx_stable = stable;
      if (m.nx_exp_max > 256 && T > 256 && T <= m.nx_exp_max) {  // the same step with the experts on the prompt route, as by default
        const std::vector<float> decode = whole(true);
        int &a = const_cast<int&>(m.nx_exp_max), &b = const_cast<int&>(m.nx_sum_max); const int a0 = a, b0 = b;
        a = b = 256;
        const std::vector<float> prompt = whole(true);
        a = a0; b = b0;
        const auto r = klt(prompt, decode);
        printf("  experts on the decode route (NX_EXP_MAX=%d) against the prompt route: KL mean %.2e, worst %.2e; same top token in %.0f of %d\n", a0, r[0], r[1], r[2], nout);
      }
      m.nx_share = shared0;
      fflush(stdout);
    }
    if (opt("NX_EXPERTS", 0)) {
      std::vector<std::vector<char>> st(B);
      if (K) m.draft({});
      par(B, [&](int b) { m.save_state(b, st[b]); });
      double sum = 0; int layers = 0, lo_ = 1 << 30, hi_ = 0;
      for (size_t li = 0; li < m.Ls.size(); li++) {
        if (m.Ls[li].b.ffn != 'E') continue;
        m.dbg_stop = (int)li; m.step(seqs(B)); m.dbg_stop = -1;
        par(B, [&](int b) { m.load_state(b, st[b]); });
        const int* x = (const int*)m.idx.contents;
        std::vector<char> seen(m.cfg.E, 0); int n = 0;
        for (int i = 0; i < T * m.cfg.K; i++) if (!seen[x[i]]) { seen[x[i]] = 1; n++; }
        sum += n; layers++; lo_ = std::min(lo_, n); hi_ = std::max(hi_, n);
      }
      const double mb = 2 * (768. * 4096 / 2 + 768. * 4096 / 32) / 1e6;  // both halves of an expert, scales included
      printf("%3d rows: %.0f different experts a layer (%d to %d of %d, %d layers): %.1f GB of expert weights a step\n", T, sum / layers, lo_, hi_, m.cfg.E, layers, sum * mb / 1e3);
    }
    std::vector<double> ts[2], tw[2], td[2];
    std::map<std::string, double> sum[2][2];  // [shared][draft, step]
    uint64_t print[2] = {14695981039346656037ull, 14695981039346656037ull}, drawn[2] = {1, 1};  // logits, drafts
    const bool both = opt("NX_SHARE", -1) < 0;  // set: that way only
    for (int r = -2; r < (both ? 2 * reps : reps); r++) {
      const int w = both ? r & 1 : (int)shared0;
      m.nx_share = w;
      if (Enc::prof) Enc::prof->clear();
      const double a = now();
      double d = 0;
      if (K) { std::vector<nc::Model::Ask> ask; for (int b = 0; b < B; b++) ask.push_back({b, K}); d = m.draft(ask); }
      if (Enc::prof && r >= 0) for (auto& [k, ms] : *Enc::prof) sum[w][0][k] += ms;
      if (Enc::prof) Enc::prof->clear();
      auto sq = seqs(B);
      const double t = run(sq);
      if (Enc::prof && r >= 0) for (auto& [k, ms] : *Enc::prof) sum[w][1][k] += ms;
      if (r >= 0) { ts[w].push_back(t * 1e3); td[w].push_back(d * 1e3); tw[w].push_back((now() - a) * 1e3); }
      if (opt("NX_HASH", 0) && r >= 0) {
        std::vector<uint64_t> h(T, 1);
        par(T, [&](int i) { h[i] = mark(1, (const float*)m.logits.contents + (size_t)i * m.cfg.V, (size_t)m.cfg.V * 4); });
        print[w] = mark(print[w], h.data(), h.size() * 8);
        for (int b = 0; K && b < B; b++) for (int j = 0; j < K; j++) { const int id = m.pick(b, j); const float pr = m.prob(b, j); drawn[w] = mark(mark(drawn[w], &id, 4), &pr, 4); }
      }
      pos += R;
    }
    for (int w = 0; w < 2; w++) if (!ts[w].empty()) {
      if (!Enc::prof) {
        printf("%d keys, %3d slots x %d rows, %s: step %.2f / %.2f ms", ctx + tail, B, R, w ? "shared scan" : "plain scan ", lo(ts[w]), md(ts[w]));
        if (K) printf(", %d drafts %.2f / %.2f ms", K, lo(td[w]), md(td[w]));
        printf(", wall %.2f ms\n", md(tw[w]));
      } else {
        printf("%d keys, %3d slots x %d rows, %s:\n", ctx + tail, B, R, w ? "shared scan" : "plain scan");
        kernels("step", (int)ts[w].size(), sum[w][1]);
        if (K) kernels("drafts", (int)ts[w].size(), sum[w][0]);
      }
    }
    if (opt("NX_HASH", 0)) for (int w = 0; w < 2; w++) if (!ts[w].empty())
      printf("BITS %d keys, %d slots x %d rows, %d drafts, %s: logits %016llx, drafts %016llx (%zu steps)\n", ctx + tail, B, R, K, w ? "shared scan" : "plain scan", (unsigned long long)print[w], (unsigned long long)drawn[w], ts[w].size());
    m.nx_share = shared0;
    fflush(stdout);
  }
  if (Enc::hist) { printf("kernels used:"); for (auto& [k, n] : *Enc::hist) printf(" %s", k.c_str()); printf("\n"); }
  return 0;
}
