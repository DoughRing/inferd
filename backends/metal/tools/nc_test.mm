// nc_test: Mistral NemoChonk in inferd, test driver (lane nemochonk, 17 Dec 2026).
//   nc_test logits MODEL_DIR TOKENS OUT_PREFIX [chunk=256]   every position's logits -> OUT_PREFIX.<seq>.f32 [n][V]
//   nc_test gen MODEL_DIR TOKENS N [chunk=256]               greedy continuation of each line (ids)
//   nc_test bench MODEL_DIR PROMPT_LEN GEN [chunk=512]       single-stream prefill and decode tok/s, memory
//   nc_test spec MODEL_DIR TOKENS N DEPTHS [chunk=512]       MTP drafter vs plain greedy (equality, acceptance, timing)
//   nc_test rollback MODEL_DIR TOKENS N [DEPTH=3]            verify steps with accepted and rejected drafts against one-row
//                                                            steps on the same tokens: every logit and state bit
//   nc_test costs MODEL_DIR TOKENS CTX B,B,.. K,K,.. [REPS]  GPU time of a drafter pass and of a verify step of B requests x K
//                                                            drafts, on real text with CTX tokens in every cache
//   nc_test pfprof MODEL_DIR TOKENS CHUNK [REPS] [MAXLEN]   prefill timing on real text (PROF_KERNELS=1: kernel table)
// TOKENS: one sequence per line, space-separated token ids (the reference driver's tokens.txt).
#include <algorithm>
#include <chrono>
#include <thread>
#include <cstdio>
#include <fstream>
#include <random>
#include <sstream>
#include <string>
#include <vector>
#include "../src/models/nemochonk/model.h"

static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
static std::vector<std::vector<int>> read_toks(const std::string& f) {
  std::vector<std::vector<int>> r;
  std::ifstream in(f);
  std::string line;
  while (std::getline(in, line)) {
    std::istringstream ss(line);
    std::vector<int> v;
    int x;
    while (ss >> x) v.push_back(x);
    if (!v.empty()) r.push_back(v);
  }
  return r;
}
static int argmax(const float* x, int n) {
  int a = 0;
  for (int i = 1; i < n; i++) if (x[i] > x[a]) a = i;
  return a;
}
static void top5(const float* x, int n, int* id) {
  for (int k = 0; k < 5; k++) {
    int a = -1;
    for (int i = 0; i < n; i++) {
      bool used = false;
      for (int j = 0; j < k; j++) used |= id[j] == i;
      if (!used && (a < 0 || x[i] > x[a])) a = i;
    }
    id[k] = a;
  }
}

int main(int argc, char** argv) {
  knob::init(argc, argv, "nc_test");
  if (argc < 4) { fprintf(stderr, "usage: nc_test logits|gen|bench MODEL_DIR ...\n"); return 1; }
  const std::string cmd = argv[1], dir = argv[2];
  std::ifstream pf(dir + "/params.json");
  if (!pf) { fprintf(stderr, "no params.json in %s\n", dir.c_str()); return 1; }
  std::stringstream ps; ps << pf.rdbuf();
  const json::Value params = json::parse(ps.str());
  NSString* exe = [[NSBundle mainBundle] executablePath];
  std::string bdir = [[exe stringByDeletingLastPathComponent] UTF8String];
  Gpu g(bdir + "/nemochonk.metallib");
  g.add_source(bdir + "/nc_kernels.metal");
  const double t0 = now();
  if (cmd == "logits" || cmd == "gen") {
    auto seqs = read_toks(argv[3]);
    const int chunk = argc > 5 ? atoi(argv[5]) : 256;
    // logits only: argv[6] = a raw bf16 embeds file, one [D] row per prompt id >= V in order (image rows)
    std::vector<uint16_t> emb;
    if (cmd == "logits" && argc > 6) {
      FILE* ef = fopen(argv[6], "rb");
      if (!ef) { fprintf(stderr, "no embeds file %s\n", argv[6]); return 1; }
      fseek(ef, 0, SEEK_END); emb.resize(ftell(ef) / 2); fseek(ef, 0, SEEK_SET);
      if (fread(emb.data(), 2, emb.size(), ef) != emb.size()) return 1;
      fclose(ef);
    }
    int maxlen = 0;
    for (auto& s : seqs) maxlen = std::max<int>(maxlen, s.size());
    const int ngen = cmd == "gen" ? atoi(argv[4]) : 0;
    nc::Model m(g, dir, params, chunk, 1, maxlen + ngen + 8, cmd == "logits" ? chunk : 1);
    fprintf(stderr, "loaded %.1f GiB in %.1f s; GPU allocated %.1f GiB\n", m.weight_bytes / 1073741824.0, now() - t0,
            g.dev.currentAllocatedSize / 1073741824.0);
    const int V = m.cfg.V;
    for (size_t si = 0; si < seqs.size(); si++) {
      auto& s = seqs[si];
      m.zero_slot(0);
      FILE* f = nullptr;
      if (cmd == "logits") f = fopen((std::string(argv[4]) + "." + std::to_string(si) + ".f32").c_str(), "wb");
      const double t1 = now();
      double gpu = 0;
      std::vector<float> last(V);
      std::vector<int> eix;
      { int k = 0; for (int t : s) eix.push_back(t >= V ? k++ : -1); }
      // NC_STRIDE=k: write only positions p with p % k == k - 1 (long KL panels); NC_DECODE_TAIL=n: the last n
      // positions run as 1-row decode steps (the decode cache form) after the chunked prefill
      const int stride = std::max(1, knob::i(KN::NC_STRIDE));
      const int tail = knob::i(KN::NC_DECODE_TAIL);
      const int split = knob::i(KN::NC_SPLIT_AT);
      const int n = (int)s.size();
      uint64_t bits = 14695981039346656037ull;  // NX_HASH=1: a fingerprint of all logits, to compare builds to the bit
      for (int p = 0; p < n;) {
        int T = p >= n - tail ? 1 : std::min<int>(chunk, std::max(1, n - tail) - p);
        if (p < split && p + T > split && split - p >= 17) T = split - p;  // NC_SPLIT_AT: nc_server's NC_SNAP_SYS chunk boundary (none when it would leave a chunk under 17 rows, as nc_server)
        const int nout = cmd == "logits" ? T : 1;
        gpu += m.step(0, s.data() + p, p, T, nout, emb.empty() ? nullptr : emb.data(), emb.empty() ? nullptr : eix.data() + p);
        if (getenv("NX_HASH")) { const uint32_t* w = (const uint32_t*)m.logit_rows(); for (size_t i = 0; i < (size_t)nout * V; i++) bits = (bits ^ w[i]) * 0x100000001b3ull + (bits >> 29); }
        if (f)
          for (int i = 0; i < nout; i++) {
            const int pos = p + T - nout + i;
            if (pos % stride == stride - 1) fwrite(m.logit_rows() + (size_t)i * V, 4, V, f);
          }
        memcpy(last.data(), m.logit_rows() + (size_t)(nout - 1) * V, V * 4);
        p += T;
      }
      if (f) fclose(f);
      if (getenv("NX_HASH")) printf("BITS text %zu: %d tokens in %d-row steps, the last %d one by one: %016llx\n", si, n, chunk, std::min(tail, n), (unsigned long long)bits);
      int id[5];
      top5(last.data(), V, id);
      fprintf(stderr, "seq %zu: %zu tokens, %.2f s (GPU %.2f s); last top-5:", si, s.size(), now() - t1, gpu);
      for (int k = 0; k < 5; k++) fprintf(stderr, " %d (%.3f)", id[k], last[id[k]]);
      fprintf(stderr, "\n");
      if (cmd == "gen") {
        std::vector<int> out;
        int tok = argmax(last.data(), V), pos = s.size();
        const double t2 = now();
        for (int i = 0; i < ngen; i++) {
          out.push_back(tok);
          m.step(0, &tok, pos++, 1, 1);
          tok = argmax(m.logit_rows(), V);
        }
        printf("seq %zu gen:", si);
        for (int x : out) printf(" %d", x);
        printf("\n");
        fprintf(stderr, "decode %.2f tok/s\n", ngen / (now() - t2));
      }
    }
    return 0;
  }
  if (cmd == "spec") {
    // nc_test spec MODEL TOKENS N DEPTHS [chunk=512]: per sequence, greedy N tokens plain, then with the MTP drafter at
    // each depth in DEPTHS (comma list, e.g. 1,2,3); checks drafted == plain token for token, prints acceptance per
    // draft position, tokens per cycle, decode tok/s and the GPU time split (draft / verify / commit). Unix times of
    // each phase go to stdout (PHASE lines) for the wall-power log.
    auto seqs = read_toks(argv[3]);
    const int N = atoi(argv[4]);
    std::vector<int> depths;
    { std::string d = argv[5]; size_t a = 0; while (a < d.size()) { size_t b = d.find(',', a); if (b == std::string::npos) b = d.size(); depths.push_back(atoi(d.substr(a, b - a).c_str())); a = b + 1; } }
    const int chunk = argc > 6 ? atoi(argv[6]) : 512;
    int maxlen = 0;
    for (auto& q : seqs) maxlen = std::max<int>(maxlen, q.size());
    nc::Model m(g, dir, params, chunk, 1, maxlen + N + 16, 8, *std::max_element(depths.begin(), depths.end()));
    fprintf(stderr, "loaded %.1f GiB in %.1f s; GPU allocated %.1f GiB\n", m.weight_bytes / 1073741824.0, now() - t0,
            g.dev.currentAllocatedSize / 1073741824.0);
    const int V = m.cfg.V;
    auto unix_now = [] { return std::chrono::duration<double>(std::chrono::system_clock::now().time_since_epoch()).count(); };
    for (size_t si = 0; si < seqs.size(); si++) {
      const auto& P = seqs[si];
      const int n = (int)P.size();
      // plain
      m.zero_slot(0);
      int t = 0;
      const double tpf = now(), upf = unix_now();
      for (int p = 0; p < n; p += chunk) { const int T = std::min(chunk, n - p); m.step(0, P.data() + p, p, T, 1); }
      t = argmax(m.logit_rows(), V);
      const double pf_s = now() - tpf;
      printf("PHASE seq%zu prefill %.3f %.3f\n", si, upf, unix_now());
      printf("seq %zu prefill: %d tokens in %.2f s = %.1f tok/s (time to first token, engine-side)\n", si, n, pf_s, n / pf_s);
      std::vector<int> plain;
      std::vector<float> margin;
      double tp0 = now(), up0 = unix_now(), gplain = 0;
      for (int i = 0; i < N; i++) {
        plain.push_back(t);
        gplain += m.step(0, &t, n + i, 1, 1);
        const float* L = m.logit_rows();
        int a0 = 0, a1 = -1;  // top-1 and top-2 in one pass (the margin for the tie check)
        for (int v = 1; v < V; v++) {
          if (L[v] > L[a0]) { a1 = a0; a0 = v; }
          else if (a1 < 0 || L[v] > L[a1]) a1 = v;
        }
        margin.push_back(L[a0] - L[a1]);
        t = a0;
      }
      const double plain_s = now() - tp0;
      printf("PHASE seq%zu plain %.3f %.3f\n", si, up0, unix_now());
      printf("seq %zu (%d prompt tokens): plain %d tokens %.2f tok/s (GPU %.2f ms/token)\n", si, n, N, N / plain_s, gplain / N * 1e3);
      for (int K : depths) {
        m.zero_slot(0);
        m.forget(0, 0);
        int first = -1;
        for (int p = 0; p < n; p += chunk) {
          const int T = std::min(chunk, n - p);
          m.no_draft(T);
          m.step(0, P.data() + p, p, T, 1);
          if (p + T == n) first = argmax(m.logit_rows(), V);
          for (int i = 0; i < T; i++) m.miss(0, p + i, p + i + 1 < n ? P[p + i + 1] : first, i);
        }
        std::vector<int> out;
        int cur = first, pos = n, cycles = 0;
        std::vector<int> reach(K + 1, 0), acc(K + 1, 0);
        double gd = 0, gv = 0;
        const double ts0 = now(), us0 = unix_now();
        while ((int)out.size() < N) {
          gd += m.draft({{0, K}});
          int row[8] = {cur}, y[8], k = 0;
          for (int j = 0; j < K; j++) row[j + 1] = m.pick(0, j);
          gv += m.step({nc::Model::Seq{0, pos, K + 1, row, K + 1, nullptr, nullptr, K}});
          for (int i = 0; i <= K; i++) y[i] = argmax(m.logit_rows() + (size_t)i * V, V);
          while (k < K && row[k + 1] == y[k]) k++;
          for (int j = 0; j < K; j++) { if (j <= k) reach[j]++; if (j < k) acc[j]++; }
          cycles++;
          m.accept(0, k);
          for (int i = 0; i <= k; i++) {
            m.miss(0, pos + i, y[i], i);
            if ((int)out.size() < N) out.push_back(row[i]);  // the current token, then the accepted drafts; y[k] is the next one
          }
          cur = y[k];
          pos += k + 1;
        }
        const double spec_s = now() - ts0;
        printf("PHASE seq%zu depth%d %.3f %.3f\n", si, K, us0, unix_now());
        int same = 0;
        while (same < N && out[same] == plain[same]) same++;
        printf("seq %zu depth %d: %s (%d/%d tokens equal); %d cycles, %.2f tokens/cycle, %.2f tok/s (plain %.2f, x%.2f); "
               "GPU per cycle: draft %.2f ms, verify %.2f ms; acceptance per position:",
               si, K, same == N ? "SAME as plain" : "DIFFERENT", same, N, cycles, (double)N / cycles, N / spec_s, N / plain_s,
               plain_s / spec_s, gd / cycles * 1e3, gv / cycles * 1e3);
        for (int j = 0; j < K; j++) printf(" d%d=%d/%d (%.0f%%)", j + 1, acc[j], reach[j], reach[j] ? 100.0 * acc[j] / reach[j] : 0.);
        printf("\n");
        if (same < N) printf("  first difference at token %d: plain %d (top-1 margin %.4f), drafted %d\n", same, plain[same], margin[same], out[same]);
        fflush(stdout);
      }
    }
    return 0;
  }
  if (cmd == "rollback") {
    // Slot 0 takes N tokens of line 0 one row a step. The other slots take the same tokens in verify steps, side by side,
    // each with its own random number of drafts of which some are wrong. Every row that stays must give slot 0's logits bit
    // for bit. Then all slots read one more prompt chunk (some with accepted drafts still to replay) and must end in the
    // same state. Run it with NX_FAST=0: there a row's bits do not depend on how many rows (up to 16) share its step.
    const auto seqs = read_toks(argv[3]);
    const auto& tk = seqs[0];
    const int N = atoi(argv[4]), depth = argc > 5 ? atoi(argv[5]) : 3, S = 1 + std::min(3, 16 / (depth + 1)), C = 40, P = (int)tk.size() - N - C;
    if (P < 32) { fprintf(stderr, "line 0 is too short\n"); return 1; }
    nc::Model m(g, dir, params, 512, S, (int)tk.size() + 32, 16, depth);
    const int V = m.cfg.V;
    std::vector<std::vector<uint64_t>> h(S);
    auto hash = [&](int row) {
      const uint64_t* x = (const uint64_t*)(m.logit_rows() + (size_t)row * V);
      uint64_t z = 1469598103934665603ull;
      for (int i = 0; i < V / 2; i++) z = (z ^ x[i]) * 1099511628211ull;
      return z;
    };
    for (int s = 0; s < S; s++) { m.zero_slot(s); for (int p = 0; p < P; p += 512) m.step(s, tk.data() + p, p, std::min(512, P - p), 1); }
    for (int i = 0; i < N; i++) { m.step(0, &tk[P + i], P + i, 1, 1); h[0].push_back(hash(0)); }
    std::mt19937 rng(7);
    int pos[4] = {P, P, P, P}, steps = 0, ahead = 0, drafts = 0, wrong = 0, bad = 0;
    for (bool more = true; more;) {
      std::vector<nc::Model::Seq> sq;
      int row[4][8], r0[4], T = 0;
      for (int s = 1; s < S; s++) {
        const int left = P + N - pos[s];
        if (!left) continue;
        const int k = std::min<int>(rng() % (depth + 1), left - 1);
        const int ok = left <= depth + 1 ? k : rng() % (k + 1);  // the first `ok` drafts are right
        for (int i = 0; i <= k; i++) row[s][i] = tk[pos[s] + i];
        if (ok < k) { row[s][ok + 1] = 1000 + rng() % 50000; wrong++; }
        sq.push_back({s, pos[s], k + 1, row[s], k + 1, nullptr, nullptr, k});
        r0[s] = T; T += k + 1; drafts += k;
      }
      if (!(more = !sq.empty())) break;
      m.step(sq);
      steps++;
      for (auto& q : sq) {
        int ok = 0;
        while (ok < q.drafts && q.tok[ok + 1] == tk[q.pos0 + ok + 1]) ok++;
        for (int i = 0; i <= ok; i++) h[q.slot].push_back(hash(r0[q.slot] + i));
        m.accept(q.slot, ok);
        pos[q.slot] += ok + 1;
      }
    }
    for (int s = 1; s < S; s++) ahead += m.npend[s] > 0;
    printf("rollback: depth %d, %d verify steps, %d drafts, %d wrong; %d slots with drafts left to replay before the last chunk\n", depth, steps, drafts, wrong, ahead);
    std::vector<nc::Model::Seq> sq;
    for (int s = 0; s < S; s++) sq.push_back({s, P + N, C, tk.data() + P + N, 1});
    m.step(sq);
    std::vector<std::vector<char>> st(S);
    for (int s = 0; s < S; s++) { h[s].push_back(hash(s)); m.save_state(s, st[s]); }
    const size_t cb = (size_t)m.ring * m.cfg.convC() * 2, one = m.gdp_slot_bytes();
    for (int s = 1; s < S; s++) {
      int d = 0, first = -1;
      for (int i = 0; i <= N; i++) if (h[s][i] != h[0][i]) { d++; if (first < 0) first = i; }
      size_t ds = 0, dc = 0;
      for (size_t i = 0; i < st[0].size(); i++) if (st[s][i] != st[0][i]) {
        const int at = (int)(i % one / (cb / m.ring)), back = ((P + N + C - 1 - at) % m.ring + m.ring) % m.ring;
        if (i % one >= cb) ds++;
        else if (back < 3) dc++;  // the ring's last 3 positions count
      }
      bad += d + (ds + dc > 0);
      printf("rollback slot %d: %d of %d rows with other logits (first %d); state bytes that differ %zu, conv inputs %zu\n", s, d, N + 1, first, ds, dc);
    }
    printf("rollback: %s\n", bad ? "DIFFERENT" : "SAME BITS");
    return bad != 0;
  }
  if (cmd == "costs") {
    const auto seqs = read_toks(argv[3]);
    auto ints = [](const char* s) { std::vector<int> v; std::stringstream ss(s); std::string x; while (std::getline(ss, x, ',')) v.push_back(atoi(x.c_str())); return v; };
    const int ctx = atoi(argv[4]), reps = argc > 7 ? atoi(argv[7]) : 8;
    const auto Bs = ints(argv[5]), Ks = ints(argv[6]);
    const int Bm = *std::max_element(Bs.begin(), Bs.end()), Km = *std::max_element(Ks.begin(), Ks.end());
    int used = 0;
    for (int B : Bs) for (int K : Ks) if (B * (K + 1) <= 256) used += (K + 1) * (reps + 2);
    const int L = ctx + used + 8;
    std::vector<std::vector<int>> tx(Bm);  // each slot's text: whole lines, other ones for every slot
    for (int b = 0, l = 0; b < Bm; b++) while ((int)tx[b].size() < L) { const auto& q = seqs[l++ % seqs.size()]; tx[b].insert(tx[b].end(), q.begin(), q.end()); }
    nc::Model m(g, dir, params, 4096, Bm, L, 256, std::max(Km, 1));
    std::vector<int> pos(Bm, 0);
    auto fin = [&](std::vector<nc::Model::Seq>& sq) {  // all rows stay; the drafter still has to read them
      int row = 0;
      for (auto& q : sq) {
        for (int i = 0; i < q.n; i++) m.miss(q.slot, q.pos0 + i, tx[q.slot][q.pos0 + i + 1], row + i);
        row += q.n;
        pos[q.slot] += q.n;
      }
    };
    for (int b = 0; b < Bm;) {  // prompt rows, up to 4096 a step
      std::vector<nc::Model::Seq> sq;
      for (int left = 4096; b < Bm && left > 0;) {
        if (!pos[b] && (sq.empty() || sq.back().slot != b)) m.zero_slot(b);
        const int n = std::min(left, ctx - pos[b]);
        sq.push_back({b, pos[b], n, tx[b].data() + pos[b], 0});
        left -= n;
        if (pos[b] + n == ctx) b++; else break;
      }
      m.no_draft(4096);
      m.step(sq);
      fin(sq);
    }
    printf("costs: %d tokens in every cache; ms on the GPU (best / median of %d)\n", ctx, reps);
    auto kernels = [](int n) {  // PROF_KERNELS=1: every dispatch alone in its command buffer
      if (!Enc::prof) return;
      std::vector<std::pair<double, std::string>> v;
      double tot = 0;
      for (auto& [k, ms] : *Enc::prof) { v.push_back({ms / n, k}); tot += ms / n; }
      std::sort(v.rbegin(), v.rend());
      printf("    by kernel, one at a time (%.3f ms):", tot);
      for (auto& [ms, k] : v) if (ms > 0.01 * tot) printf(" %s %.3f", k.c_str(), ms);
      printf("\n");
      Enc::prof->clear();
    };
    for (int B : Bs) {  // the drafter's layer without the output head: ten passes in one submission
      if (Enc::prof) Enc::prof->clear();
      double best = 1e9;
      for (int r = 0; r < 4; r++) @autoreleasepool {
        id<MTLCommandBuffer> cb = [g.queue commandBuffer];
        Enc e(g, cb, m.nx && m.nx_phase);
        for (int i = 0; i < B; i++) { int row[4] = {i, pos[i], i, 0}; memcpy((int*)m.rtab.contents + 4 * i, row, 16); ((int*)m.toks.contents)[i] = tx[i][pos[i] + 1]; }
        for (int i = 0; i < 10; i++) m.draft_pass(e, B, pos[0] + 1, m.toks, m.fin);
        e.end(); [cb commit]; [cb waitUntilCompleted];
        best = std::min(best, (cb.GPUEndTime - cb.GPUStartTime) * 1e2);
      }
      printf("  drafter layer alone, %d rows: %.3f ms a pass\n", B, best);
      kernels(40);
    }
    for (int B : Bs) for (int K : Ks) {
      if (B * (K + 1) > 256) continue;
      std::vector<double> td, ts, tw;
      for (int r = -2; r < reps; r++) {
        std::vector<nc::Model::Seq> sq;
        for (int b = 0; b < B; b++) sq.push_back({b, pos[b], K + 1, tx[b].data() + pos[b], K + 1, nullptr, nullptr, K});
        std::vector<nc::Model::Ask> ask;
        if (K) for (int b = 0; b < B; b++) ask.push_back({b, K});
        const double t1 = now();
        double d = 0;
        if (K) d = m.draft(ask); else m.no_draft(B);
        const double t = m.step(sq);
        if (r >= 0) { tw.push_back((now() - t1) * 1e3); ts.push_back(t * 1e3); td.push_back(d * 1e3); }
        fin(sq);
      }
      auto md = [](std::vector<double> v) { std::sort(v.begin(), v.end()); return v[v.size() / 2]; };
      auto lo = [](std::vector<double> v) { return *std::min_element(v.begin(), v.end()); };
      printf("  B=%-3d K=%d rows=%-3d  step %6.2f / %6.2f   draft %5.2f / %5.2f (%.2f a pass)   wall %6.2f\n", B, K, B * (K + 1), lo(ts), md(ts), lo(td), md(td),
             K ? lo(td) / K : 0., md(tw));
      kernels(reps + 2);
      fflush(stdout);
    }
    return 0;
  }
  // NC_HEAT=n (experiment): a second command queue keeps one small spinning kernel (n iterations) running in the
  // background, so the GPU never idles between steps (does the one-row slowdown follow the GPU's clock state?)
  if (knob::present(KN::NC_HEAT)) {  // nc_test: opt-in (nc_server: on by default)
    const int n = knob::i(KN::NC_HEAT);
    id<MTLCommandQueue> q2 = [g.dev newCommandQueue];
    id<MTLBuffer> hb = g.alloc(64 * 4);
    std::thread([&g, q2, hb, n] {
      for (;;) @autoreleasepool {
        id<MTLCommandBuffer> cb = [q2 commandBuffer];
        Enc e(g, cb);
        e.k("nc_spin").buf(0, hb).args(1, n);
        e.threads(MTLSizeMake(64, 1, 1), MTLSizeMake(64, 1, 1));
        e.end();
        [cb commit];
        [cb waitUntilCompleted];
      }
    }).detach();
    fprintf(stderr, "NC_HEAT=%d: background spinner on a second queue\n", n);
  }
  if (cmd == "pfprof") {  // nc_test pfprof MODEL_DIR TOKENS CHUNK [REPS=2] [MAXLEN=0]: prefill timing on real text
    // (lane pf082m, 21 Dec): the first line of TOKENS prefilled in CHUNK-row steps, REPS times from a zeroed slot;
    // wall and GPU tok/s per rep; PROF_KERNELS=1 profiles the last rep's steps (each dispatch its own command buffer)
    if (argc < 5) { fprintf(stderr, "usage: nc_test pfprof MODEL_DIR TOKENS CHUNK [REPS] [MAXLEN]\n"); return 1; }
    auto seqs = read_toks(argv[3]);
    const int chunk = atoi(argv[4]), reps = argc > 5 ? atoi(argv[5]) : 2, maxlen = argc > 6 ? atoi(argv[6]) : 0;
    if (seqs.empty() || chunk < 1) { fprintf(stderr, "pfprof: no tokens or bad chunk\n"); return 1; }
    std::vector<int> toks = seqs[0];
    if (maxlen > 0 && (int)toks.size() > maxlen) toks.resize(maxlen);
    const int L = (int)toks.size();
    nc::Model m(g, dir, params, chunk, 1, (L + 8 + 31) / 32 * 32, 1);
    fprintf(stderr, "loaded %.1f GiB in %.1f s; GPU allocated %.1f GiB\n", m.weight_bytes / 1073741824.0, now() - t0,
            g.dev.currentAllocatedSize / 1073741824.0);
    for (int rep = 0; rep < reps; rep++) {
      if (Enc::prof && rep == reps - 1) Enc::prof->clear();
      m.zero_slot(0);
      double t1 = now(), gpu = 0;
      // PFPROF_DUMP=FILE (lane pf082m): every step's last-row logits (fp32, V each) appended to FILE on the last rep, for
      // comparing two builds or knobs offline (a few positions; timing includes the copies)
      static const char* dump = knob::raw(KN::PFPROF_DUMP);
      FILE* df = dump && rep == reps - 1 ? fopen(dump, "wb") : nullptr;
      for (int p = 0; p < L; p += chunk) {
        gpu += m.step(0, toks.data() + p, p, std::min(chunk, L - p), 1);
        if (df) fwrite(m.logit_rows(), 4, (size_t)m.cfg.V, df);
      }
      if (df) fclose(df);
      const double pf = now() - t1;
      uint64_t hsh = 1469598103934665603ull;  // FNV-1a over the last row's logits bytes (a same-bits check)
      const unsigned char* lb = (const unsigned char*)m.logit_rows();
      for (size_t i = 0; i < (size_t)m.cfg.V * 4; i++) hsh = (hsh ^ lb[i]) * 1099511628211ull;
      printf("pfprof rep %d: %d tokens chunk %d: wall %.3f s = %.1f tok/s; GPU %.3f s = %.1f tok/s; top-1 %d; logits fnv %016llx\n", rep, L,
             chunk, pf, L / pf, gpu, L / gpu, argmax(m.logit_rows(), m.cfg.V), (unsigned long long)hsh);
    }
    if (Enc::prof) {
      std::vector<std::pair<double, std::string>> v;
      double tot = 0;
      for (auto& [k, ms] : *Enc::prof) { v.push_back({ms, k}); tot += ms; }
      std::sort(v.rbegin(), v.rend());
      printf("kernel profile (last rep, ms): total %.1f\n", tot);
      for (size_t i = 0; i < v.size() && i < 40; i++) printf("  %9.1f  %5.1f%%  %s\n", v[i].first, 100 * v[i].first / tot, v[i].second.c_str());
    }
    return 0;
  }
  if (cmd == "bench") {
    const int L = atoi(argv[3]), N = argc > 4 ? atoi(argv[4]) : 64, chunk = argc > 5 ? atoi(argv[5]) : 512;
    nc::Model m(g, dir, params, chunk, 1, L + N + 8, 1);
    fprintf(stderr, "loaded %.1f GiB in %.1f s; GPU allocated %.1f GiB\n", m.weight_bytes / 1073741824.0, now() - t0,
            g.dev.currentAllocatedSize / 1073741824.0);
    std::vector<int> toks(L);
    for (int i = 0; i < L; i++) toks[i] = 1000 + (i * 7919) % 100000;
    for (int rep = 0; rep < 2; rep++) {
      m.zero_slot(0);
      double t1 = now(), gpu = 0;
      for (int p = 0; p < L; p += chunk) gpu += m.step(0, toks.data() + p, p, std::min(chunk, L - p), 1);
      const double pf = now() - t1;
      int tok = argmax(m.logit_rows(), m.cfg.V), pos = L;
      if (Enc::prof) Enc::prof->clear();  // the profile covers the decode steps of the last rep
      t1 = now();
      double gd = 0;
      for (int i = 0; i < N; i++) { gd += m.step(0, &tok, pos++, 1, 1); tok = argmax(m.logit_rows(), m.cfg.V); }
      const double dt = now() - t1;
      printf("bench rep %d: prefill %d tokens %.2f s = %.1f tok/s (GPU %.2f s); decode %d tokens = %.2f tok/s (GPU %.1f ms/token)\n",
             rep, L, pf, L / pf, gpu, N, N / dt, gd / N * 1e3);
    }
    printf("GPU allocated %.1f GiB\n", g.dev.currentAllocatedSize / 1073741824.0);
    if (Enc::prof) {  // PROF_KERNELS=1: GPU ms per kernel over the whole run (each dispatch its own command buffer)
      std::vector<std::pair<double, std::string>> v;
      double tot = 0;
      for (auto& [k, ms] : *Enc::prof) { v.push_back({ms, k}); tot += ms; }
      std::sort(v.rbegin(), v.rend());
      printf("kernel profile (all steps, ms): total %.1f\n", tot);
      for (size_t i = 0; i < v.size() && i < 25; i++) printf("  %8.1f  %5.1f%%  %s\n", v[i].first, 100 * v[i].first / tot, v[i].second.c_str());
    }
    return 0;
  }
  if (cmd == "moecheck") {
    nc::Model m(g, dir, params, 512, 1, 64, 1);
    for (int T : {1, 4, 33, 128, 512}) {
      auto [d1, d2] = m.moe_check(T);
      printf("moecheck T=%d: max |eh per-pair - eh sorted| %.4g, max |ye| diff %.4g\n", T, d1, d2);
    }
    return 0;
  }
  if (cmd == "benchb") {
    // nc_test benchb MODEL_DIR B PROMPT_LEN GEN: B sequences prefilled one by one, then GEN decode steps of B rows
    // (one per sequence): aggregate decode tok/s; PROF_KERNELS=1 profiles the decode steps
    const int B = atoi(argv[3]), L = atoi(argv[4]), N = argc > 5 ? atoi(argv[5]) : 64;
    nc::Model m(g, dir, params, 512 + B, B, L + N + 8, B);
    std::vector<int> toks(L);
    // NC_BENCH_NOFILL=1: skip the prefill (decode timing at context L does not depend on the cached values: attention
    // reads all L keys, the indexer scores all L and selects 2,048); the KV / state hold zeros
    const bool nofill = knob::on(KN::NC_BENCH_NOFILL);
    for (int b = 0; b < B && !nofill; b++) {
      for (int i = 0; i < L; i++) toks[i] = 1000 + (i * 7919 + b * 104729) % 100000;
      m.zero_slot(b);
      for (int p = 0; p < L; p += 512) m.step(b, toks.data() + p, p, std::min(512, L - p), 1);
    }
    std::vector<int> cur(B, 1046);
    if (Enc::prof) Enc::prof->clear();
    const double t1 = now();
    double gd = 0;
    for (int i = 0; i < N; i++) {
      std::vector<nc::Model::Seq> sq;
      for (int b = 0; b < B; b++) sq.push_back({b, L + i, 1, &cur[b], 1});
      gd += m.step(sq);
      for (int b = 0; b < B; b++) cur[b] = argmax(m.logit_rows() + (size_t)b * m.cfg.V, m.cfg.V);
    }
    const double dt = now() - t1;
    printf("benchb B=%d ctx %d: %d steps, %.1f ms/step (GPU %.1f), %.1f tok/s aggregate\n", B, L, N, dt / N * 1e3, gd / N * 1e3, B * N / dt);
    if (Enc::prof) {
      std::vector<std::pair<double, std::string>> v;
      double tot = 0;
      for (auto& [k, ms] : *Enc::prof) { v.push_back({ms, k}); tot += ms; }
      std::sort(v.rbegin(), v.rend());
      printf("kernel profile (ms over %d steps): total %.1f\n", N, tot);
      for (size_t i = 0; i < v.size() && i < 20; i++) printf("  %8.1f  %5.1f%%  %s\n", v[i].first, 100 * v[i].first / tot, v[i].second.c_str());
    }
    return 0;
  }
  fprintf(stderr, "unknown command %s\n", cmd.c_str());
  return 1;
}
