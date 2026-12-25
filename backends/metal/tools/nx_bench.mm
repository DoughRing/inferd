// nx_bench: time and check single kernels of nc_*.metal on the checkpoint's own weights and on real activations.
//   nx_bench head MODEL ROWS,ROWS,..            output head (f32 logits)
//   nx_bench exp MODEL TOKENS B,B,.. [LAYER]    routed experts of one decode step of B rows (TOKENS: one sequence a line)
// Times loop over all 28 MoE layers' weights, so nothing is served from the last-level cache.
#include <algorithm>
#include <chrono>
#include <functional>
#include <sstream>
#include "../src/models/nemochonk/model.h"
static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
static double gpu_ms(Gpu& g, const std::function<void(Enc&)>& f, int rounds = 5) {
  double best = 1e30;
  for (int i = 0; i < rounds; i++) @autoreleasepool {
    id<MTLCommandBuffer> cb = [g.queue commandBuffer];
    Enc e(g, cb);
    f(e);
    e.end(); [cb commit]; [cb waitUntilCompleted];
    if (cb.error) { fprintf(stderr, "GPU error: %s\n", cb.error.localizedDescription.UTF8String); exit(1); }
    best = std::min(best, (cb.GPUEndTime - cb.GPUStartTime) * 1e3);
  }
  return best;
}
static std::vector<int> ints(const char* s) { std::vector<int> v; std::stringstream ss(s); std::string x; while (std::getline(ss, x, ',')) v.push_back(atoi(x.c_str())); return v; }
struct NxExp { int R, K; float clamp; };
struct NxMm { int M, N, K; };

int main(int argc, char** argv) {
  knob::init(argc, argv, "nx_bench");
  if (argc < 4) { fprintf(stderr, "usage: nx_bench head|exp MODEL ...\n"); return 1; }
  const std::string cmd = argv[1], dir = argv[2];
  std::ifstream pf(dir + "/params.json");
  std::stringstream ps; ps << pf.rdbuf();
  const json::Value params = json::parse(ps.str());
  std::string bdir = [[[[NSBundle mainBundle] executablePath] stringByDeletingLastPathComponent] UTF8String];
  Gpu g(bdir + "/nemochonk.metallib");
  g.add_source(bdir + "/nc_kernels.metal");
  std::mt19937 rng(1);
  if (cmd == "head") {
    nc::Tensors ts(dir);
    const int V = 262144, D = 3072;
    id<MTLBuffer> W = g.alloc((size_t)V * D * 2);
    ts.read("output.weight", W.contents);
    for (int M : ints(argv[3])) {
      id<MTLBuffer> A = g.alloc((size_t)M * D * 2), C0 = g.alloc((size_t)M * V * 4), C1 = g.alloc((size_t)M * V * 4);
      std::normal_distribution<float> nd(0, 1);
      for (int i = 0; i < M * D; i++) { float f = nd(rng); uint32_t u; memcpy(&u, &f, 4); ((uint16_t*)A.contents)[i] = u >> 16; }
      NcMv p{M, V, D, D, V};
      const double t0 = gpu_ms(g, [&](Enc& e) {
        e.k("nc_mv16_r8_m2").buf(0, A).buf(1, W).buf(2, C0).args(3, p);
        e.groups(MTLSizeMake((M + 7) / 8, V / 8, 1), MTLSizeMake(256, 1, 1)); });
      printf("head %3d rows: now (8-row passes) %7.2f ms\n", M, t0);
      for (auto [bm, bn] : std::vector<std::pair<int, int>>{{32, 64}, {64, 32}, {64, 64}, {64, 128}, {128, 64}}) {
        char nm[64]; snprintf(nm, sizeof nm, "nx_mm_f32_%d_%d", bm, bn);
        memset(C1.contents, 0, C1.length);
        NxMm a{M, V, D};
        const double t = gpu_ms(g, [&](Enc& e) {
          e.k(nm).buf(0, A).buf(1, W).buf(2, C1).args(3, a);
          e.groups(MTLSizeMake((M + bm - 1) / bm, (V + bn - 1) / bn, 1), MTLSizeMake(128, 1, 1)); });
        double mx = 0, se = 0, sr = 0;
        const float *x = (float*)C0.contents, *y = (float*)C1.contents;
        for (size_t i = 0; i < (size_t)M * V; i++) { const double d = x[i] - y[i]; mx = std::max(mx, std::fabs(d)); se += d * d; sr += (double)x[i] * x[i]; }
        printf("  %-18s %7.2f ms   rel rms error %.2e, max |diff| %.2e\n", nm, t, std::sqrt(se / sr), mx);
      }
    }
    return 0;
  }
  if (cmd == "lin") {  // nx_bench lin MODEL ROWS,..: a dense matrix of every kind over all its layers, bf16 in and out
    nc::Tensors ts(dir);
    const auto Ms = ints(argv[3]);
    struct Mat { const char* what; int N, K; std::vector<id<MTLBuffer>> w; };
    std::vector<Mat> mats{{"gdp in 18528x3072", 18528, 3072, {}}, {"shared up 4096x3072", 4096, 3072, {}}, {"shared down 3072x4096", 3072, 4096, {}}, {"latent up 3072x768", 3072, 768, {}}};
    auto cat = [&](const std::vector<std::string>& n) { size_t b = 0; for (auto& x : n) b += ts.info(x).nbytes; id<MTLBuffer> u = g.alloc(b); size_t o = 0; for (auto& x : n) { ts.read(x, (char*)u.contents + o); o += ts.info(x).nbytes; } return u; };
    for (int l = 0; l < 72; l++) {
      const std::string M = "layers." + std::to_string(l) + ".", A = M + "attention.";
      if (ts.has(A + "wo_gate.weight") && mats[0].w.size() < 16) mats[0].w.push_back(cat({A + "wq.weight", A + "wk.weight", A + "wv.weight", A + "wo_gate.weight", A + "w_beta.weight", A + "w_decay.weight"}));
      if (ts.has(M + "shared_experts.w1.weight")) { mats[1].w.push_back(cat({M + "shared_experts.w1.weight"})); mats[2].w.push_back(cat({M + "shared_experts.w2.weight"})); mats[3].w.push_back(cat({M + "routed_expert_up_proj.weight"})); }
    }
    std::normal_distribution<float> nd(0, 1);
    const int Mx = *std::max_element(Ms.begin(), Ms.end());
    id<MTLBuffer> A = g.alloc((size_t)Mx * 4096 * 2), C0 = g.alloc((size_t)Mx * 18528 * 2), C1 = g.alloc((size_t)Mx * 18528 * 2);
    for (int i = 0; i < Mx * 4096; i++) { float f = nd(rng); uint32_t u; memcpy(&u, &f, 4); ((uint16_t*)A.contents)[i] = u >> 16; }
    for (auto& q : mats) {
      const double gb = q.w.size() * (double)q.N * q.K * 2 / 1e9;
      for (int M : Ms) {
        NcMv p{M, q.N, q.K, q.K, q.N};
        const int R = M <= 4 ? 4 : M <= 8 ? 8 : M <= 16 ? 16 : 0;
        const char* rn = R == 4 ? "nc_mv16_m0" : R == 8 ? "nc_mv16_r8_m0" : "nc_mv16_r16_m0";
        auto now_k = [&](Enc& e, id<MTLBuffer> w, id<MTLBuffer> c) {
          if (R) { e.k(rn).buf(0, A).buf(1, w).buf(2, c).args(3, p); e.groups(MTLSizeMake((M + R - 1) / R, (q.N + 7) / 8, 1), MTLSizeMake(256, 1, 1)); return; }
          MlxGemmParams gp{M, q.N, q.K, q.K, q.K, q.N, (q.N + 127) / 128, (M + 63) / 64, 0, 0, 0, 0, q.K / 256, 0};
          e.k(g.pso_fc("mlx_gemm_bf16_nt_bm64_bn128_bk256", {{10, false}, {100, false}, {110, false}, {200, M % 64 == 0}, {201, q.N % 128 == 0}, {202, q.K % 256 == 0}})).buf(0, A).buf(1, w).buf(3, c).args(4, gp);
          e.groups(MTLSizeMake(gp.tiles_n, gp.tiles_m, 1), MTLSizeMake(256, 1, 1)); };
        const double t0 = gpu_ms(g, [&](Enc& e) { for (auto w : q.w) now_k(e, w, C0); });
        printf("%-22s %3d rows: now %6.2f ms (%4.0f GB/s) |", q.what, M, t0, gb / t0 * 1e3);
        for (int mode : {0, 1}) for (auto [bm, bn] : std::vector<std::pair<int, int>>{{16, 64}, {32, 64}, {64, 64}, {64, 128}, {128, 64}}) {
          if (bm >= 4 * M || M > 4 * bm) continue;
          char nm[64]; snprintf(nm, sizeof nm, "nx_mm_b16_%d_%d_%d", bm, bn, mode);
          NxMm a{M, q.N, q.K};
          const double t = gpu_ms(g, [&](Enc& e) { for (auto w : q.w) { e.k(nm).buf(0, A).buf(1, w).buf(2, C1).args(3, a); e.groups(MTLSizeMake((M + bm - 1) / bm, (q.N + bn - 1) / bn, 1), MTLSizeMake(128, 1, 1)); } });
          double se = 0, sr = 0; const uint16_t *x = (uint16_t*)C0.contents, *y = (uint16_t*)C1.contents; size_t diff = 0;
          for (size_t i = 0; i < (size_t)M * q.N; i++) { const double u = nc::bf2f(x[i]), v = nc::bf2f(y[i]); se += (u - v) * (u - v); sr += u * u; diff += x[i] != y[i]; }
          printf(" %d/%dx%d %.2f (%.1e, %.2f%% differ)", mode, bm, bn, t, std::sqrt(se / sr), 100.0 * diff / ((double)M * q.N));
        }
        printf("\n"); fflush(stdout);
      }
    }
    return 0;
  }
  if (cmd == "cap") {  // nx_bench cap MODEL TOKENS OUT [MAXLEN]: latent rows and picks of every MoE layer, one 64-row decode step
    std::vector<std::vector<int>> seqs;
    const int mxl = argc > 5 ? atoi(argv[5]) : 1100;
    { std::ifstream in(argv[3]); std::string l; while (std::getline(in, l)) { std::istringstream ss(l); std::vector<int> v; int x; while (ss >> x) v.push_back(x); if ((int)v.size() > mxl) v.resize(mxl); if (v.size() > 8) seqs.push_back(v); } }
    const int B = 64;
    nc::Model m(g, dir, params, 4096 + B, B, mxl + 64, B);
    std::vector<nc::Model::Seq> pf;  // prefill: 4 sequences a step
    for (int b = 0; b < B; b += 4) { std::vector<nc::Model::Seq> q; for (int j = b; j < b + 4; j++) { m.zero_slot(j); q.push_back({j, 0, (int)seqs[j].size() - 1, seqs[j].data(), 1}); } m.step(q); }
    FILE* f = fopen(argv[4], "wb");
    for (size_t li = 0; li < m.Ls.size(); li++) {
      if (m.Ls[li].b.ffn != 'E') continue;
      std::vector<nc::Model::Seq> sq;
      for (int b = 0; b < B; b++) sq.push_back({b, (int)seqs[b].size() - 1, 1, &seqs[b].back(), 1});
      m.dbg_stop = (int)li; m.step(sq);
      fwrite(m.lat.contents, 2, B * 768, f); fwrite(m.idx.contents, 4, B * 10, f);
    }
    fclose(f);
    printf("captured\n");
    return 0;
  }
  if (cmd == "ab") {  // nx_bench ab MODEL TOKENS LEN ROWS: one decode step with each small-step kernel set on and off, from the same state
    std::vector<int> all;
    { std::ifstream in(argv[3]); int x; while (in >> x) all.push_back(x); }
    const int L = atoi(argv[4]), B = atoi(argv[5]);
    nc::Model m(g, dir, params, 2048 + B, B, L + 64, B);
    std::vector<std::vector<int>> sq(B);
    for (int b = 0; b < B; b++) for (int i = 0; i <= L; i++) sq[b].push_back(all[((size_t)b * 1777 + i) % all.size()]);
    for (int b = 0; b < B; b++) { m.zero_slot(b); for (int p = 0; p < L; p += 2048) { std::vector<nc::Model::Seq> q{{b, p, std::min(2048, L - p), sq[b].data() + p, 1}}; m.step(q); } }
    std::vector<std::vector<char>> keep;
    auto save = [&] { keep.clear(); for (auto* v : {&m.sst, &m.cst}) for (auto& x : *v) keep.emplace_back((char*)x.contents, (char*)x.contents + x.length); };
    auto load = [&] { size_t i = 0; for (auto* v : {&m.sst, &m.cst}) for (auto& x : *v) { memcpy(x.contents, keep[i].data(), x.length); i++; } };
    save();
    const int V = 262144;
    struct R { std::vector<float> l; std::vector<int> ix; double ms; };
    auto run = [&](int att2, bool small) {
      m.nx_att2 = att2; m.nx_att_mu = att2 == 2; m.nx_small = small;
      R r; r.ms = 1e9;
      for (int k = 0; k < 8; k++) {
        load();
        std::vector<nc::Model::Seq> q;
        for (int b = 0; b < B; b++) q.push_back({b, L, 1, &sq[b][L], 1});
        r.ms = std::min(r.ms, m.step(q) * 1e3);
      }
      r.l.assign((const float*)m.logits.contents, (const float*)m.logits.contents + (size_t)B * V);
      if (m.dsa) r.ix.assign((const int*)m.ixidx.contents, (const int*)m.ixidx.contents + (size_t)B * 2048);
      return r; };
    const R a = run(0, false);
    for (auto [x, y, nm] : std::vector<std::tuple<int, bool, const char*>>{{1, false, "attention in chunks"}, {2, false, "the same on matrix units"}, {0, true, "top 10, top 2,048, expert sum"}, {2, true, "all"}}) {
      const R r = run(x, y);
      double mx = 0, kl = 0; int same = 0;
      for (int b = 0; b < B; b++) {
        const float *p = a.l.data() + (size_t)b * V, *q = r.l.data() + (size_t)b * V;
        double zp = 0, zq = 0; int ip = 0, iq = 0;
        for (int i = 0; i < V; i++) { mx = std::max(mx, (double)std::fabs(p[i] - q[i])); if (p[i] > p[ip]) ip = i; if (q[i] > q[iq]) iq = i; }
        for (int i = 0; i < V; i++) { zp += std::exp((double)p[i] - p[ip]); zq += std::exp((double)q[i] - q[iq]); }
        for (int i = 0; i < V; i++) { const double lp = p[i] - p[ip] - std::log(zp), lq = q[i] - q[iq] - std::log(zq); kl += std::exp(lp) * (lp - lq); }
        same += ip == iq;
      }
      printf("%d rows at %d keys, %s: best step %.2f ms (before %.2f), largest logit difference %.4f, KL %.6f, same pick %d/%d, key lists %s\n", B, L, nm, r.ms, a.ms, mx, kl / B, same, B,
             a.ix == r.ix ? "identical" : "differ (rounding upstream)");
    }
    // the selection kernels on the same inputs: the last step's scores and router logits
    id<MTLBuffer> I[2], C[2], X[2], W[2];
    for (int i = 0; i < 2; i++) { I[i] = g.alloc((size_t)B * 2048 * 4); C[i] = g.alloc(B * 4); X[i] = g.alloc(B * 40); W[i] = g.alloc(B * 40); }
    const nc::Model::Layer* y = nullptr;
    for (auto& l : m.Ls) if (l.b.ffn == 'E') y = &l;
    int bad_list = 0, bad_top = 0; double dw = 0;
    std::normal_distribution<float> nd(0, 3);
    for (int k = 0; k < 40; k++) {
      if (k) {  // then made-up ones: router logits with ties, scores with many zeros and ties
        float* r = (float*)m.rl.contents; for (int i = 0; i < B * 512; i++) { r[i] = nd(rng); if (k & 1) r[i] = std::round(r[i] * 4) / 4; }
        float* q = (float*)m.ixsc.contents; if (m.dsa) for (int b = 0; b < B; b++) for (int i = 0; i <= L; i++) { float z = nd(rng); q[(size_t)b * m.max_ctx + i] = k % 3 == 0 ? std::round(std::max(z, 0.f) * 8) / 8 : std::max(z, 0.f); }
      }
      gpu_ms(g, [&](Enc& e) {
        NcSel sl{B, 2048, m.max_ctx, m.max_ctx}; NcRoute ra{B, 512, 10, m.cfg.rscale, m.cfg.bias_logit ? 1 : 0};
        for (int i = 0; i < 2; i++) {
          if (m.dsa) { e.k(i ? "nx_ix_topk" : "nc_ix_topk_radix").buf(0, m.ixsc).buf(1, I[i]).buf(2, C[i]).args(3, sl).buf(4, m.rtab).buf(12, m.kvblk); e.groups(MTLSizeMake(B, 1, 1), MTLSizeMake(1024, 1, 1)); }
          e.k(i ? "nx_topk1" : "nc_topk").buf(0, m.rl).buf(1, y->rbias).buf(2, X[i]).buf(3, W[i]).args(4, ra); e.groups(MTLSizeMake(B, 1, 1), MTLSizeMake(i ? 32 : 512, 1, 1));
        } }, 1);
      if (m.dsa) bad_list += memcmp(I[0].contents, I[1].contents, (size_t)B * 2048 * 4) != 0 || memcmp(C[0].contents, C[1].contents, B * 4) != 0;
      bad_top += memcmp(X[0].contents, X[1].contents, B * 40) != 0;
      for (int i = 0; i < B * 10; i++) dw = std::max(dw, (double)std::fabs(((float*)W[0].contents)[i] - ((float*)W[1].contents)[i]));
    }
    printf("same inputs, 40 cases: %d with another top-2,048 list, %d with another top 10, largest weight difference %.1e\n", bad_list, bad_top, dw);
    return 0;
  }
  if (cmd == "mix") {  // nx_bench mix MODEL TOKENS LEN DECODERS ROWS [N]: a prompt chunk of ROWS at position LEN beside DECODERS decoding at LEN keys
    std::vector<int> all;
    { std::ifstream in(argv[3]); int x; while (in >> x) all.push_back(x); }
    const int L = atoi(argv[4]), B = atoi(argv[5]), T = atoi(argv[6]), N = argc > 7 ? atoi(argv[7]) : 5;
    nc::Model m(g, dir, params, std::max(2048, T) + B, B + 1, L + T * N + 64, B + 1);
    std::vector<std::vector<int>> sq(B + 1);
    for (int b = 0; b <= B; b++) for (int i = 0; i <= L + T * N + 32; i++) sq[b].push_back(all[((size_t)b * 1777 + i) % all.size()]);
    for (int b = 0; b <= B; b++) { m.zero_slot(b); for (int p = 0; p < L; p += 2048) { std::vector<nc::Model::Seq> q{{b, p, std::min(2048, L - p), sq[b].data() + p, 1}}; m.step(q); } }
    if (Enc::prof) Enc::prof->clear();
    double best = 1e9, sum = 0;
    for (int k = 0; k < N; k++) {
      std::vector<nc::Model::Seq> q;
      for (int b = 0; b < B; b++) q.push_back({b, L + k, 1, &sq[b][L + k], 1});
      if (T) q.push_back({B, L + k * T, T, &sq[B][L + k * T], 0 + 1});
      const double t = m.step(q) * 1e3;
      best = std::min(best, t); sum += t;
    }
    printf("%d prompt rows at %d keys beside %d decoding: %.1f ms best, %.1f ms mean\n", T, L, B, best, sum / N);
    if (Enc::prof) {
      std::vector<std::pair<double, std::string>> v; double tot = 0;
      for (auto& [n, t] : *Enc::prof) { v.push_back({t, n}); tot += t; }
      std::sort(v.rbegin(), v.rend());
      printf("kernels, ms a step (sum %.1f):\n", tot / N);
      for (auto& [t, n] : v) if (t / N > 0.3) printf("  %7.2f  %s\n", t / N, n.c_str());
    }
    return 0;
  }
  if (cmd == "expc") {  // nx_bench expc MODEL ROWS,.. CAP..: routed experts, every layer on its own captured rows and picks
    nc::Model m(g, dir, params, 256, 1, 64, 1);
    const int K = 10, Lat = 768, Fe = 4096, E = 512;
    std::vector<nc::Model::Layer*> L; for (auto& y : m.Ls) if (y.b.ffn == 'E') L.push_back(&y);
    const int nL = (int)L.size();
    std::vector<id<MTLBuffer>> wt, st;
    for (auto* y : L) @autoreleasepool {
      wt.push_back(g.alloc((size_t)E * 4096 * 384)); st.push_back(g.alloc((size_t)E * 128 * 768));
      id<MTLCommandBuffer> cb = [g.queue commandBuffer]; Enc e(g, cb);
      e.k("nx_w2_transpose").buf(0, y->e2w).buf(1, wt.back()); e.threads(MTLSizeMake(96, 4096, E), MTLSizeMake(96, 4, 1));
      e.k("nx_s2_transpose").buf(0, y->e2s).buf(1, st.back()); e.threads(MTLSizeMake(768, 128, E), MTLSizeMake(256, 2, 1));
      e.end(); [cb commit]; [cb waitUntilCompleted];
    }
    for (int ai = 4; ai < argc; ai++) for (int B : ints(argv[3])) {
      const int R = B * K;
      FILE* f = fopen(argv[ai], "rb"); if (!f) { fprintf(stderr, "no %s\n", argv[ai]); return 1; }
      struct Cap { id<MTLBuffer> lat, idx, perm, pe, xs, one, h, y, h0, y0; std::map<int, id<MTLBuffer>> grp; std::map<int, int> ng; int distinct = 0; };
      std::vector<Cap> C(nL);
      size_t distinct = 0, nz = 0;
      const int stepb = 64 / B;  // rows spread over the captured agents
      for (auto& c : C) {
        std::vector<uint16_t> la(64 * Lat); std::vector<int> ix(64 * K);
        if (fread(la.data(), 2, la.size(), f) != la.size() || fread(ix.data(), 4, ix.size(), f) != ix.size()) { fprintf(stderr, "short capture\n"); return 1; }
        c.lat = g.alloc(B * Lat * 2); c.idx = g.alloc(R * 4); c.perm = g.alloc(R * 4); c.pe = g.alloc(R * 4); c.xs = g.alloc((size_t)(R + 32) * Lat * 2); c.one = g.alloc(R * 16);
        c.h = g.alloc((size_t)R * Fe * 2); c.y = g.alloc((size_t)R * Lat * 2); c.h0 = g.alloc((size_t)R * Fe * 2); c.y0 = g.alloc((size_t)R * Lat * 2);
        for (int b = 0; b < B; b++) { memcpy((uint16_t*)c.lat.contents + b * Lat, &la[(size_t)b * stepb * Lat], Lat * 2); memcpy((int*)c.idx.contents + b * K, &ix[b * stepb * K], K * 4); }
        const int* pk = (int*)c.idx.contents; std::vector<int> pm(R); for (int i = 0; i < R; i++) pm[i] = i;
        std::stable_sort(pm.begin(), pm.end(), [&](int a, int b) { return pk[a] < pk[b]; });
        for (int i = 0; i < R; i++) { ((int*)c.perm.contents)[i] = pm[i]; ((int*)c.pe.contents)[i] = pk[pm[i]]; int* o = (int*)c.one.contents + 4 * i; o[0] = pk[pm[i]]; o[1] = i; o[2] = 1; o[3] = 0; }
        for (int cap : {8, 16, 32}) {
          std::vector<std::array<int, 4>> gv;
          for (int i = 0; i < R;) { int j = i; while (j < R && pk[pm[j]] == pk[pm[i]]) j++; if (cap == 8) distinct++; for (int q = i; q < j; q += cap) gv.push_back({pk[pm[i]], q, std::min(cap, j - q), 0}); i = j; }
          c.grp[cap] = g.alloc(gv.size() * 16); memcpy(c.grp[cap].contents, gv.data(), gv.size() * 16); c.ng[cap] = (int)gv.size();
        }
      }
      fclose(f);
      NxExp a{R, K, m.cfg.clamp};
      auto all = [&](const std::function<void(Enc&, int)>& fn, int rounds = 4) { return gpu_ms(g, [&](Enc& e) { for (int l = 0; l < nL; l++) fn(e, l); }, rounds); };
      auto ref = [&](Enc& e, int l) { auto& c = C[l]; m.gqmv(e, c.lat, Lat, m.lhs, c.idx, L[l]->e1w, L[l]->e1s, c.h0, R, Fe, Lat); m.relu2(e, c.h0, R, Fe, true); m.gqmv(e, c.h0, Fe, m.iota, c.idx, L[l]->e2w, L[l]->e2s, c.y0, R, Lat, Fe); };
      const double tref = all(ref);
      for (auto& c : C) for (size_t i = 0; i < (size_t)R * Fe; i++) nz += (((uint16_t*)c.h0.contents)[i] & 0x7fff) != 0;
      const double tsort = all([&](Enc& e, int l) { auto& c = C[l]; auto sl = m.lat, si = m.idx; m.lat = c.lat; m.idx = c.idx; m.experts_sorted(e, *L[l], B); m.lat = sl; m.idx = si; });
      const char* bn = strrchr(argv[ai], '/');
      printf("%s B=%d: %.0f distinct experts a layer, %.2f rows each, %.1f%% zero | now: per pair %.2f ms, sorted %.2f ms\n", bn ? bn + 1 : argv[ai], B, (double)distinct / nL, (double)R * nL / distinct, 100.0 - 100.0 * nz / ((double)nL * R * Fe), tref, tsort);
      auto err = [&](bool out) { double se = 0, sr = 0; for (auto& c : C) for (int r = 0; r < R; r++) { const int p = ((int*)c.perm.contents)[r], W = out ? Lat : Fe; const uint16_t *q = (uint16_t*)(out ? c.y0 : c.h0).contents + (size_t)p * W, *v = (uint16_t*)(out ? c.y : c.h).contents + (size_t)r * W; for (int n = 0; n < W; n++) { const double u = nc::bf2f(q[n]), d = u - nc::bf2f(v[n]); se += d * d; sr += u * u; } } return std::sqrt(se / sr); };
      auto half1 = [&](const char* nm, const std::function<void(Enc&, int)>& fn) { for (auto& c : C) memset(c.h.contents, 0, c.h.length); const double t = all(fn); printf("  half 1 %-20s %6.2f ms  err %.1e\n", nm, t, err(false)); };
      half1("simd, per pair", [&](Enc& e, int l) { auto& c = C[l]; e.k("nx_w1_m1").buf(0, L[l]->e1w).buf(1, L[l]->e1s).buf(2, c.lat).buf(3, c.perm).buf(4, c.one).buf(5, c.h).args(6, a); e.groups(MTLSizeMake(64, R, 1), MTLSizeMake(256, 1, 1)); });
      for (auto [tm, tn, ksg] : std::vector<std::array<int, 3>>{{8, 32, 1}, {8, 64, 1}, {8, 64, 2}, {16, 32, 1}, {16, 64, 2}, {16, 64, 4}, {16, 128, 4}, {32, 64, 4}}) {
        char nm[40]; snprintf(nm, sizeof nm, "nx_w1_nax_%d_%d_%d", tm, tn, ksg);
        half1(nm + 6, [&](Enc& e, int l) { auto& c = C[l];
          e.k("nx_gather_h").buf(0, c.lat).buf(1, c.perm).buf(2, c.xs).args(3, a); e.threads(MTLSizeMake(Lat, R, 1), MTLSizeMake(256, 1, 1));
          e.k(nm).buf(0, c.xs).buf(1, L[l]->e1w).buf(2, L[l]->e1s).buf(3, c.grp[tm]).buf(4, c.h).args(5, a); e.groups(MTLSizeMake(4096 / tn, c.ng[tm], 1), MTLSizeMake(32 * ksg, 1, 1)); });
      }
      if (B <= 8) {  // small steps: pair by pair in the router's order
        half1("simd, router order", [&](Enc& e, int l) { auto& c = C[l]; e.k("nx_w1_p").buf(0, L[l]->e1w).buf(1, L[l]->e1s).buf(2, c.lat).buf(3, c.idx).buf(4, c.h).args(5, a); e.groups(MTLSizeMake(64, R, 1), MTLSizeMake(256, 1, 1)); });
        half1("simd, per pair", [&](Enc& e, int l) { auto& c = C[l]; e.k("nx_w1_m1").buf(0, L[l]->e1w).buf(1, L[l]->e1s).buf(2, c.lat).buf(3, c.perm).buf(4, c.one).buf(5, c.h).args(6, a); e.groups(MTLSizeMake(64, R, 1), MTLSizeMake(256, 1, 1)); });
        printf("  half 2: by row %.2f ms", all([&](Enc& e, int l) { auto& c = C[l]; e.k("nx_w2r").buf(0, L[l]->e2w).buf(1, L[l]->e2s).buf(2, c.h).buf(3, c.pe).buf(4, c.y); e.groups(MTLSizeMake(24, R, 1), MTLSizeMake(256, 1, 1)); }));
        id<MTLBuffer> part = g.alloc((size_t)R * 16 * Lat * 4);
        for (int sg : {4, 8, 16}) { char nm[24]; snprintf(nm, sizeof nm, "nx_w2s_seg%d", sg); printf(", by column in %d parts %.2f", sg, all([&](Enc& e, int l) { auto& c = C[l]; e.k(nm).buf(0, wt[l]).buf(1, st[l]).buf(2, c.h).buf(3, c.pe).buf(4, part); e.groups(MTLSizeMake(sg, R, 1), MTLSizeMake(256, 1, 1)); })); }
        printf("\n");
      }
      const double t2 = all([&](Enc& e, int l) { auto& c = C[l]; e.k("nx_w2s").buf(0, wt[l]).buf(1, st[l]).buf(2, c.h).buf(3, c.pe).buf(4, c.y); e.groups(MTLSizeMake(R, 1, 1), MTLSizeMake(256, 1, 1)); });
      printf("  half 2 by column           %6.2f ms  err %.1e (both halves)\n", t2, err(true));
      fflush(stdout);
    }
    return 0;
  }
  if (cmd == "expp") {  // nx_bench expp MODEL REPEAT CAP: a prompt chunk of 64 x REPEAT rows (captured rows and picks, repeated, picks shifted per copy)
    const int rep = atoi(argv[3]), T = 64 * rep, K = 10, Lat = 768, Fe = 4096, E = 512, R = T * K, nL = 8;
    nc::Model m(g, dir, params, T, 1, 64, 1);
    std::vector<nc::Model::Layer*> L; for (auto& y : m.Ls) if (y.b.ffn == 'E' && (int)L.size() < nL) L.push_back(&y);
    FILE* f = fopen(argv[4], "rb"); if (!f) return 1;
    std::vector<id<MTLBuffer>> wt, st, lat, idx;
    for (auto* y : L) { wt.push_back(g.alloc((size_t)E * 4096 * 384)); st.push_back(g.alloc((size_t)E * 128 * 768)); lat.push_back(g.alloc((size_t)T * Lat * 2)); idx.push_back(g.alloc(R * 4));
      std::vector<uint16_t> la(64 * Lat); std::vector<int> ix(64 * K); if (fread(la.data(), 2, la.size(), f) != la.size() || fread(ix.data(), 4, ix.size(), f) != ix.size()) return 1;
      for (int t = 0; t < T; t++) { memcpy((uint16_t*)lat.back().contents + (size_t)t * Lat, &la[(size_t)(t % 64) * Lat], Lat * 2); for (int j = 0; j < K; j++) ((int*)idx.back().contents)[t * K + j] = (ix[(t % 64) * K + j] + (t / 64) * 37) % E; }
      gpu_ms(g, [&](Enc& e) { e.k("nx_w2_transpose").buf(0, y->e2w).buf(1, wt.back()); e.threads(MTLSizeMake(96, 4096, E), MTLSizeMake(96, 4, 1)); e.k("nx_s2_transpose").buf(0, y->e2s).buf(1, st.back()); e.threads(MTLSizeMake(768, 128, E), MTLSizeMake(256, 2, 1)); }, 1); }
    fclose(f);
    auto all = [&](const std::function<void(Enc&, int)>& fn) { return gpu_ms(g, [&](Enc& e) { for (int l = 0; l < nL; l++) fn(e, l); }, 3) / nL * 28; };
    m.lat = lat[0]; m.idx = idx[0];
    const double now_all = all([&](Enc& e, int l) { m.lat = lat[l]; m.idx = idx[l]; m.experts_sorted(e, *L[l], T); });
    printf("%d-row chunk, 28 layers: now %.1f ms (both halves, sort, gather)\n", T, now_all);
    m.lat = lat[0]; m.idx = idx[0]; gpu_ms(g, [&](Enc& e) { m.experts_sorted(e, *L[0], T); }, 1);
    std::vector<uint16_t> h0((uint16_t*)m.eh.contents, (uint16_t*)m.eh.contents + (size_t)R * Fe), y0((uint16_t*)m.ye.contents, (uint16_t*)m.ye.contents + (size_t)R * Lat);
    const int* off = (int*)m.moffs.contents; NxExp a{R, K, m.cfg.clamp};
    id<MTLBuffer> perm = g.alloc(R * 4), xs = g.alloc((size_t)(R + 128) * Lat * 2), h1 = g.alloc((size_t)(R + 128) * Fe * 2), hh = g.alloc((size_t)(R + 128) * Fe * 2), y1 = g.alloc((size_t)R * Lat * 2);
    memcpy(perm.contents, m.mperm.contents, R * 4);
    for (size_t i = 0; i < h0.size(); i++) ((__fp16*)hh.contents)[i] = (__fp16)nc::bf2f(h0[i]);
    auto rel = [&](const std::vector<uint16_t>& q, id<MTLBuffer> b) { double se = 0, sr = 0; for (size_t i = 0; i < q.size(); i++) { const double u = nc::bf2f(q[i]), d = u - nc::bf2f(((uint16_t*)b.contents)[i]); se += d * d; sr += u * u; } return std::sqrt(se / sr); };
    { // decoded once into threadgroup memory
      id<MTLBuffer> xb = g.alloc((size_t)(R + 128) * Lat * 2), hb = g.alloc((size_t)(R + 128) * Fe * 2); memcpy(xb.contents, m.mxs.contents, (size_t)R * Lat * 2); memcpy(hb.contents, h0.data(), h0.size() * 2);
      for (int bm : {16, 32, 48, 64}) {
        std::vector<std::array<int, 4>> gv; for (int e = 0; e < E; e++) { const int r0 = off[e], r1 = e + 1 < E ? off[e + 1] : R; for (int q = r0; q < r1; q += bm) gv.push_back({e, q, std::min(bm, r1 - q), 0}); }
        id<MTLBuffer> gn = g.alloc(gv.size() * 16); memcpy(gn.contents, gv.data(), gv.size() * 16);
        char n1[24], n2[24]; snprintf(n1, 24, "nx_pf1_%d", bm); snprintf(n2, 24, "nx_pf2_%d", bm);
        auto w1 = [&](Enc& e, int l) { e.k(n1).buf(0, xb).buf(1, L[l]->e1w).buf(2, L[l]->e1s).buf(3, gn).buf(4, h1).args(5, a); e.groups(MTLSizeMake(64, gv.size(), 1), MTLSizeMake(128, 1, 1)); };
        auto w2 = [&](Enc& e, int l) { e.k(n2).buf(0, hb).buf(1, wt[l]).buf(2, st[l]).buf(3, gn).buf(4, y1); e.groups(MTLSizeMake(12, gv.size(), 1), MTLSizeMake(128, 1, 1)); };
        gpu_ms(g, [&](Enc& e) { w1(e, 0); w2(e, 0); }, 1); const double e1 = rel(h0, h1), e2 = rel(y0, y1);
        printf("  decoded once, %3d-row tiles (%zu groups): half 1 %.1f ms (err %.1e), half 2 by column %.1f ms (err %.1e)\n", bm, gv.size(), all(w1), e1, all(w2), e2); fflush(stdout);
      }
    }
    if (getenv("NX_NATIVE")) for (int tm : {16, 32, 64}) {
      std::vector<std::array<int, 4>> gv; for (int e = 0; e < E; e++) { const int r0 = off[e], r1 = e + 1 < E ? off[e + 1] : R; for (int q = r0; q < r1; q += tm) gv.push_back({e, q, std::min(tm, r1 - q), 0}); }
      id<MTLBuffer> gn = g.alloc(gv.size() * 16); memcpy(gn.contents, gv.data(), gv.size() * 16);
      for (auto [tn, ksg] : std::vector<std::pair<int, int>>{{64, 2}, {64, 4}, {128, 4}}) {
        if ((tm == 64 && ksg == 2) || (tm == 16 && tn == 128 && ksg != 4)) continue;
        char n1[40], n2[40]; snprintf(n1, 40, "nx_w1_nax_%d_%d_%d", tm, tn, ksg); snprintf(n2, 40, "nx_w2_nax_%d_%d_%d", tm, tn, ksg);
        gpu_ms(g, [&](Enc& e) { e.k("nx_gather_h").buf(0, lat[0]).buf(1, perm).buf(2, xs).args(3, a); e.threads(MTLSizeMake(Lat, R, 1), MTLSizeMake(256, 1, 1)); }, 1);
        auto w1 = [&](Enc& e, int l) { e.k(n1).buf(0, xs).buf(1, L[l]->e1w).buf(2, L[l]->e1s).buf(3, gn).buf(4, h1).args(5, a); e.groups(MTLSizeMake(4096 / tn, gv.size(), 1), MTLSizeMake(32 * ksg, 1, 1)); };
        gpu_ms(g, [&](Enc& e) { w1(e, 0); }, 1); const double e1 = rel(h0, h1);
        printf("  %dx%d, %d simdgroups: half 1 %.1f ms (err %.1e)", tm, tn, ksg, all(w1), e1);
        if (!(tm == 16 && ksg == 4)) { auto w2 = [&](Enc& e, int l) { e.k(n2).buf(0, hh).buf(1, wt[l]).buf(2, st[l]).buf(3, gn).buf(4, y1); e.groups(MTLSizeMake(768 / tn, gv.size(), 1), MTLSizeMake(32 * ksg, 1, 1)); };
          gpu_ms(g, [&](Enc& e) { w2(e, 0); }, 1); const double e2 = rel(y0, y1); printf(", half 2 by column %.1f ms (err %.1e)", all(w2), e2); }
        printf("\n"); fflush(stdout);
      }
    }
    return 0;
  }
  if (cmd == "gdp") {  // nx_bench gdp MODEL TOKENS: the fused GDP kernel against the five it replaces, same inputs: one text in two slots
    std::ifstream in(argv[3]); std::string l; std::getline(in, l); std::istringstream ss(l); std::vector<int> v; int x; while (ss >> x) v.push_back(x);
    nc::Model m(g, dir, params, 1024, 2, 1100, 8);
    const size_t C = m.cfg.convC(), sn = (size_t)m.cfg.gH * m.cfg.dv * m.cfg.dk;
    for (int n : {1, 2, 4}) for (int warm : {3, 200, 600}) {
      for (int s = 0; s < 2; s++) { m.zero_slot(s); m.step(s, v.data(), 0, warm, 1); }
      std::vector<float> out[2];
      for (int s = 0; s < 2; s++) { m.nx_fuse = s == 0; m.step(s, v.data() + warm, warm, n, 1); out[s].assign(m.logit_rows(), m.logit_rows() + m.cfg.V); }
      auto rel = [&](const float* a, const float* b, size_t k) { double e = 0, r = 0; for (size_t i = 0; i < k; i++) { e += ((double)a[i] - b[i]) * ((double)a[i] - b[i]); r += (double)b[i] * b[i]; } return std::sqrt(e / std::max(r, 1e-300)); };
      printf("%d rows after %3d: first layer (same inputs) state %.1e, conv %.1e; last layer state %.1e; logits %.1e\n", n, warm,
             rel((float*)m.sst[0].contents, (float*)m.sst[0].contents + sn, sn), rel((float*)m.cst[0].contents, (float*)m.cst[0].contents + 3 * C, 3 * C),
             rel((float*)m.sst.back().contents, (float*)m.sst.back().contents + sn, sn), rel(out[0].data(), out[1].data(), m.cfg.V));
    }
    return 0;
  }
  if (cmd == "exp") {
    std::vector<std::vector<int>> seqs;
    { std::ifstream in(argv[3]); std::string l; while (std::getline(in, l)) { std::istringstream ss(l); std::vector<int> v; int x; while (ss >> x) v.push_back(x); if (v.size() > 8) seqs.push_back(v); } }
    const auto Bs = ints(argv[4]);
    const int li = argc > 5 ? atoi(argv[5]) : 20, Bmax = *std::max_element(Bs.begin(), Bs.end());
    if ((int)seqs.size() < Bmax) { fprintf(stderr, "%zu sequences < %d\n", seqs.size(), Bmax); return 1; }
    size_t mxl = 0; for (auto& s : seqs) mxl = std::max(mxl, s.size());
    nc::Model m(g, dir, params, 1024 + Bmax, Bmax, (int)mxl + 40, Bmax);
    const int K = m.cfg.K, E = m.cfg.E, Lat = m.cfg.Lat, Fe = m.cfg.Fe;
    std::vector<nc::Model::Layer*> L;
    for (auto& y : m.Ls) if (y.b.ffn == 'E') L.push_back(&y);
    // the second matrices by column, every layer
    std::vector<id<MTLBuffer>> wt, st;
    double t = now();
    for (auto* y : L) {
      wt.push_back(g.alloc((size_t)E * 4096 * 384)); st.push_back(g.alloc((size_t)E * 128 * 768));
      @autoreleasepool {
        id<MTLCommandBuffer> cb = [g.queue commandBuffer]; Enc e(g, cb);
        e.k("nx_w2_transpose").buf(0, y->e2w).buf(1, wt.back()); e.threads(MTLSizeMake(96, 4096, E), MTLSizeMake(96, 4, 1));
        e.k("nx_s2_transpose").buf(0, y->e2s).buf(1, st.back()); e.threads(MTLSizeMake(768, 128, E), MTLSizeMake(256, 2, 1));
        e.end(); [cb commit]; [cb waitUntilCompleted];
      }
    }
    printf("W2 by column: %.1f GiB more, made in %.2f s\n", L.size() * ((double)E * 4096 * 384 + (double)E * 128 * 768) / 1073741824.0, now() - t);
    for (int b = 0; b < Bmax; b++) { m.zero_slot(b); const int n = (int)seqs[b].size() - 1; for (int p = 0; p < n; p += 1024) m.step(b, seqs[b].data() + p, p, std::min(1024, n - p), 1); }
    for (int B : Bs) {
      const int R = B * K;
      std::vector<nc::Model::Seq> sq;
      for (int b = 0; b < B; b++) sq.push_back({b, (int)seqs[b].size() - 1, 1, &seqs[b].back(), 1});
      m.dbg_stop = li; m.step(sq); m.dbg_stop = -1;
      // reference in pair order: the per-pair path
      const auto& y = m.Ls[li];
      auto perpair = [&](Enc& e, const nc::Model::Layer& z) {
        m.gqmv(e, m.lat, Lat, m.lhs, m.idx, z.e1w, z.e1s, m.eh, R, Fe, Lat);
        m.relu2(e, m.eh, R, Fe, true);
        m.gqmv(e, m.eh, Fe, m.iota, m.idx, z.e2w, z.e2s, m.ye, R, Lat, Fe);
      };
      gpu_ms(g, [&](Enc& e) { perpair(e, y); }, 1);
      std::vector<uint16_t> h0((uint16_t*)m.eh.contents, (uint16_t*)m.eh.contents + (size_t)R * Fe), y0((uint16_t*)m.ye.contents, (uint16_t*)m.ye.contents + (size_t)R * Lat);
      size_t nz = 0; for (auto v : h0) nz += (v & 0x7fff) != 0;
      // plan (on the CPU here)
      const int* pick = (const int*)m.idx.contents;
      std::vector<int> perm(R); for (int i = 0; i < R; i++) perm[i] = i;
      std::stable_sort(perm.begin(), perm.end(), [&](int a, int b) { return pick[a] < pick[b]; });
      std::map<int, std::vector<std::array<int, 4>>> cls; int distinct = 0;
      for (int i = 0; i < R;) {
        int j = i; while (j < R && pick[perm[j]] == pick[perm[i]]) j++;
        distinct++;
        for (int q = i; q < j; q += 8) { const int n = std::min(8, j - q), M = n == 1 ? 1 : n == 2 ? 2 : n <= 4 ? 4 : 8; cls[M].push_back({pick[perm[i]], q, n, 0}); }
        i = j;
      }
      id<MTLBuffer> pb = g.alloc(R * 4), pe = g.alloc(R * 4), one = g.alloc(R * 16), h1 = g.alloc((size_t)R * Fe * 2), y1 = g.alloc((size_t)R * Lat * 2);
      for (int i = 0; i < R; i++) { ((int*)pb.contents)[i] = perm[i]; ((int*)pe.contents)[i] = pick[perm[i]]; int* o = (int*)one.contents + 4 * i; o[0] = pick[perm[i]]; o[1] = i; o[2] = 1; o[3] = 0; }
      std::map<int, id<MTLBuffer>> gb; for (auto& [M, v] : cls) { gb[M] = g.alloc(v.size() * 16); memcpy(gb[M].contents, v.data(), v.size() * 16); }
      NxExp a{R, K, m.cfg.clamp};
      auto w1one = [&](Enc& e, const nc::Model::Layer& z) { e.k("nx_w1_m1").buf(0, z.e1w).buf(1, z.e1s).buf(2, m.lat).buf(3, pb).buf(4, one).buf(5, h1).args(6, a); e.groups(MTLSizeMake(64, R, 1), MTLSizeMake(256, 1, 1)); };
      auto w1grp = [&](Enc& e, const nc::Model::Layer& z) { for (auto& [M, v] : cls) { char nm[16]; snprintf(nm, sizeof nm, "nx_w1_m%d", M); e.k(nm).buf(0, z.e1w).buf(1, z.e1s).buf(2, m.lat).buf(3, pb).buf(4, gb[M]).buf(5, h1).args(6, a); e.groups(MTLSizeMake(64, v.size(), 1), MTLSizeMake(256, 1, 1)); } };
      auto w2s = [&](Enc& e, int l) { e.k("nx_w2s").buf(0, wt[l]).buf(1, st[l]).buf(2, h1).buf(3, pe).buf(4, y1); e.groups(MTLSizeMake(R, 1, 1), MTLSizeMake(256, 1, 1)); };
      int lx = 0; for (size_t i = 0; i < L.size(); i++) if (L[i] == &y) lx = (int)i;
      auto check = [&](const char* what) {
        double se = 0, sr = 0, he = 0, hr = 0; size_t flips = 0;
        for (int r = 0; r < R; r++) {
          for (int n = 0; n < Fe; n++) { const double q = nc::bf2f(h0[(size_t)perm[r] * Fe + n]), v = nc::bf2f(((uint16_t*)h1.contents)[(size_t)r * Fe + n]); he += (q - v) * (q - v); hr += q * q; flips += (q == 0) != (v == 0); }
          for (int n = 0; n < Lat; n++) { const double q = nc::bf2f(y0[(size_t)perm[r] * Lat + n]), v = nc::bf2f(((uint16_t*)y1.contents)[(size_t)r * Lat + n]); se += (q - v) * (q - v); sr += q * q; }
        }
        printf("  check %-10s rel rms error: half 1 %.2e, output %.2e; zero/nonzero flips %zu\n", what, std::sqrt(he / hr), std::sqrt(se / sr), flips);
      };
      printf("B=%d (%d pairs): %d distinct experts, %.2f rows each; %.1f%% of activations are zero\n", B, R, distinct, (double)R / distinct, 100.0 - 100.0 * nz / h0.size());
      gpu_ms(g, [&](Enc& e) { w1one(e, y); w2s(e, lx); }, 1); check("per pair");
      memset(h1.contents, 0, h1.length);
      gpu_ms(g, [&](Enc& e) { w1grp(e, y); w2s(e, lx); }, 1); check("grouped");
      auto all = [&](const std::function<void(Enc&, int)>& f) { return gpu_ms(g, [&](Enc& e) { for (size_t l = 0; l < L.size(); l++) f(e, (int)l); }); };
      // half 1 on the matrix units: groups of up to TM rows, the latent rows as half in sorted order
      id<MTLBuffer> xs = g.alloc((size_t)(R + 32) * Lat * 2);
      auto gath = [&](Enc& e) { e.k("nx_gather_h").buf(0, m.lat).buf(1, pb).buf(2, xs).args(3, a); e.threads(MTLSizeMake(Lat, R, 1), MTLSizeMake(256, 1, 1)); };
      for (auto [tm, tn, ksg] : std::vector<std::array<int, 3>>{{8, 32, 1}, {8, 64, 1}, {8, 64, 2}, {16, 32, 1}, {16, 64, 2}, {16, 64, 4}, {16, 128, 4}, {32, 64, 4}}) {
        std::vector<std::array<int, 4>> gv;
        for (int i = 0; i < R;) { int j = i; while (j < R && pick[perm[j]] == pick[perm[i]]) j++; for (int q = i; q < j; q += tm) gv.push_back({pick[perm[i]], q, std::min(tm, j - q), 0}); i = j; }
        id<MTLBuffer> gn = g.alloc(gv.size() * 16); memcpy(gn.contents, gv.data(), gv.size() * 16);
        char nm[40]; snprintf(nm, sizeof nm, "nx_w1_nax_%d_%d_%d", tm, tn, ksg);
        auto w1n = [&](Enc& e, const nc::Model::Layer& z) { e.k(nm).buf(0, xs).buf(1, z.e1w).buf(2, z.e1s).buf(3, gn).buf(4, h1).args(5, a); e.groups(MTLSizeMake(4096 / tn, gv.size(), 1), MTLSizeMake(32 * ksg, 1, 1)); };
        memset(h1.contents, 0, h1.length);
        gpu_ms(g, [&](Enc& e) { gath(e); w1n(e, y); w2s(e, lx); }, 1);
        double he = 0, hr = 0; for (int r = 0; r < R; r++) for (int n = 0; n < Fe; n++) { const double q = nc::bf2f(h0[(size_t)perm[r] * Fe + n]), v = nc::bf2f(((uint16_t*)h1.contents)[(size_t)r * Fe + n]); he += (q - v) * (q - v); hr += q * q; }
        printf("  half 1 on matrix units %2dx%3d, %d simdgroups: %6.2f ms, rel rms error %.1e (%zu groups)\n", tm, tn, ksg, all([&](Enc& e, int l) { gath(e); w1n(e, *L[l]); }), std::sqrt(he / hr), gv.size());
      }
      printf("  28 layers, ms: now per pair %.2f", all([&](Enc& e, int l) { perpair(e, *L[l]); }));
      if (B >= 2) printf(", now sorted on matrix units %.2f", all([&](Enc& e, int l) { m.experts_sorted(e, *L[l], B); }));
      gpu_ms(g, [&](Enc& e) { w1grp(e, y); }, 1);  // h1: this layer's activations, for the timing of half 2
      const double a1 = all([&](Enc& e, int l) { w1one(e, *L[l]); }), a2 = all([&](Enc& e, int l) { w1grp(e, *L[l]); });
      gpu_ms(g, [&](Enc& e) { w1grp(e, y); }, 1);
      const double a3 = all([&](Enc& e, int l) { w2s(e, l); });
      printf(" | new: half 1 per pair %.2f / grouped %.2f, half 2 by column %.2f -> %.2f in all\n", a1, a2, a3, std::min(a1, a2) + a3);
      fflush(stdout);
    }
    return 0;
  }
  return 1;
}
