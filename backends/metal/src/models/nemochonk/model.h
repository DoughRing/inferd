// Mistral NemoChonk (Mistral 5 Nano: mistralai/NemoChonk-Nano-95B-A7B-Preview, Mistral consolidated format) in
// inferd: the model (lane nemochonk, 17 Dec 2026). Text only, correctness first: simple fp32 kernels
// (kernels/model/nemochonk.metal), MLX's NAX bf16 GEMM for the bf16 linears of steps over 8 rows, MLX's mxfp4
// gathered GEMV for the routed experts (the checkpoint's own MXFP4 bytes and E8M0 scales, read natively).
//
// References: vLLM PR #75326 (vllm/models/mistral/mistral_large5/nvidia, Mistral's own implementation) and llama.cpp
// PR #35028 (src/models/nemochonk.cpp). Exact by default: the checkpoint's bf16 weights (the "FP8" linears are stored
// as bf16 with 1x32 block scales; the reference serving path re-quantises them and their activations to FP8 /
// MXFP8, which we do not), fp32 residual streams, GDP states, convolutions, router and softmax.
//
// Architecture (params.json): 72 pattern characters ("M-M-M*EMEM...") = 40 blocks, each a mixer (M = GDP, * = sparse
// MQA attention) plus an optional FFN (- = dense, E = latent MoE); checkpoint tensors keep the character index.
//   Wide residual: 3 f32 streams; a read = RMSnorm(sum_s sigmoid(r_s) S_s) x w; a write S_s = S_s (1 - 0.1
//   sigmoid(-k_s)) + 2 sigmoid(w_s) u. Embedding repeated into the 3 streams; the head reads with its own readout.
//   GDP: gated delta rule with NH = 3 Householder steps per token (decay on the first, q read after the last), 24
//   heads, dk 128, dv 64, short conv 4 + SiLU over q|k|v, L2-normed q / k, then a Mamba2 gated RMS norm per head.
//   Attention: 16 query heads, 1 KV head x 256, NoPE, scale 1/16. DSA top-2048: dense attention up to 2,048 keys
//   (identical to sparse there); past that the lightning indexer (LayerNorm'd q 4 x 128, LayerNorm'd k 128, score
//   sum_h w_h relu(q_h . k) with w = weights_proj x 1/sqrt(128 x 4)) picks each row's top-2048 keys. The reference
//   serves the indexer and the KV cache in FP8; we keep them f32 / bf16.
//   MoE: router (fp32) on a "shortcut" read taken at block start, sigmoid scores, top-10 by score + bias, weights
//   renormalised x 3.16; latent 3072 -> 768, 512 MXFP4 experts 768 -> 4096 -> 768 (tanh-clamped relu^2, clamp 16),
//   RMS norm of the latent sum, 768 -> 3072; shared expert (3072 -> 4096 -> 3072) on the post-mixer FFN read; one
//   write of routed + shared.
// Caches: per slot, per GDP layer a conv state [3][16896] f32 and a state [24][64][128] f32; per attention layer K
// and V [max_ctx][256] bf16. A step runs ONE sequence (slot) of T rows (prefill chunk or decode).
#pragma once
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <random>
#include <cstdio>
#include <fcntl.h>
#include <fstream>
#include <map>
#include <numeric>
#include <sstream>
#include <string>
#include <thread>
#include <unordered_map>
#include "../../core/config.h"  // the knob registry (NC_*: knob::, as knob_lint requires)
#include <unistd.h>
#include <vector>
#include "../../backend/metal/gpu.h"
#include "../../core/json.h"
#include "../../ops/linear.h"  // MlxGemmParams
#include "args.h"
#include "kv_pool.h"

namespace nc {

inline float bf2f(uint16_t h) { uint32_t u = (uint32_t)h << 16; float f; memcpy(&f, &u, 4); return f; }
inline float sigm(float x) { return 1.f / (1.f + std::exp(-x)); }

// Mistral consolidated safetensors: consolidated.safetensors.index.json + shards (or one consolidated.safetensors).
struct Tensors {
  struct T { std::string file, dtype; std::vector<int64_t> shape; size_t off = 0, nbytes = 0; };
  std::map<std::string, T> t;
  std::map<std::string, int> fds;
  std::string dir;
  explicit Tensors(const std::string& d) : dir(d) {
    std::vector<std::string> files;
    std::ifstream ix(d + "/consolidated.safetensors.index.json");
    if (ix) {
      std::stringstream ss; ss << ix.rdbuf();
      json::Value v = json::parse(ss.str());
      std::map<std::string, int> seen;
      for (auto& [k, f] : v["weight_map"].o) if (!seen[f.s]++) files.push_back(f.s);
    } else files.push_back("consolidated.safetensors");
    for (auto& f : files) {
      const int fd = open((d + "/" + f).c_str(), O_RDONLY);
      if (fd < 0) { fprintf(stderr, "nemochonk: cannot open %s/%s\n", d.c_str(), f.c_str()); exit(1); }
      fds[f] = fd;
      uint64_t n = 0;
      if (pread(fd, &n, 8, 0) != 8) { fprintf(stderr, "nemochonk: short read %s\n", f.c_str()); exit(1); }
      std::string h(n, '\0');
      if (pread(fd, h.data(), n, 8) != (ssize_t)n) { fprintf(stderr, "nemochonk: short header %s\n", f.c_str()); exit(1); }
      json::Value hv = json::parse(h);
      for (auto& [k, e] : hv.o) {
        if (k == "__metadata__") continue;
        T x;
        x.file = f;
        x.dtype = e["dtype"].s;
        for (auto& s : e["shape"].a) x.shape.push_back((int64_t)s.n);
        x.off = 8 + n + (size_t)e["data_offsets"][0].n;
        x.nbytes = (size_t)e["data_offsets"][1].n - (size_t)e["data_offsets"][0].n;
        t[k] = x;
      }
    }
  }
  const T& info(const std::string& k) const {
    auto it = t.find(k);
    if (it == t.end()) { fprintf(stderr, "nemochonk: missing tensor %s\n", k.c_str()); exit(1); }
    return it->second;
  }
  bool has(const std::string& k) const { return t.count(k) > 0; }
  void read(const std::string& k, void* dst) const {
    const T& x = info(k);
    const int fd = fds.at(x.file);
    size_t done = 0;
    while (done < x.nbytes) {
      const ssize_t r = pread(fd, (char*)dst + done, std::min<size_t>(x.nbytes - done, 1 << 30), x.off + done);
      if (r <= 0) { fprintf(stderr, "nemochonk: read failed %s\n", k.c_str()); exit(1); }
      done += r;
    }
  }
  std::vector<float> f32(const std::string& k) const {
    const T& x = info(k);
    std::vector<float> v;
    if (x.dtype == "F32") { v.resize(x.nbytes / 4); read(k, v.data()); }
    else if (x.dtype == "BF16") {
      std::vector<uint16_t> h(x.nbytes / 2);
      read(k, h.data());
      v.resize(h.size());
      for (size_t i = 0; i < h.size(); i++) v[i] = bf2f(h[i]);
    } else { fprintf(stderr, "nemochonk: %s: dtype %s\n", k.c_str(), x.dtype.c_str()); exit(1); }
    return v;
  }
};

struct Config {
  int D = 3072, L = 72, H = 16, Dh = 256, V = 262144, Fd = 12288;
  int gH = 24, dk = 128, dv = 64, NH = 3, conv = 4;
  int E = 512, K = 10, Fe = 4096, Lat = 768;
  float eps = 1e-5f, clamp = 16.f, rscale = 3.16f, max_forget = 0.1f;
  int topk = 2048, ixH = 4;  // DSA indexer heads (dsa.n_heads: Nano 4, Flash 8)
  float glo = 0;              // GDP decay lower bound (gdp.decay.lower_bound: Flash -20; 0 = none)
  bool bias_logit = false;    // moe.router_bias_space: "logit" (Flash) or "score" (Nano)
  std::string pattern;
  struct Block { char mixer, ffn; int mi, fi; };  // ffn 0: none; mi / fi = checkpoint layer index
  std::vector<Block> blocks;
  explicit Config(const json::Value& p) {
    auto gi = [&](const json::Value& o, const char* k, int& v) { if (o.has(k)) v = (int)o[k].n; };
    auto gf = [&](const json::Value& o, const char* k, float& v) { if (o.has(k)) v = (float)o[k].n; };
    gi(p, "dim", D); gi(p, "n_layers", L); gi(p, "n_heads", H); gi(p, "head_dim", Dh); gi(p, "vocab_size", V);
    gi(p, "hidden_dim", Fd); gf(p, "norm_eps", eps); gf(p, "squared_relu_tanh_clamp_scale", clamp);
    const auto& g = p["gdp"];
    gi(g, "n_qk_heads", gH); gi(g, "qk_head_dim", dk); gi(g, "v_head_dim", dv); gi(g, "num_householder", NH);
    gi(g, "conv_kernel_size", conv);
    const auto& m = p["moe"];
    gi(m, "num_experts", E); gi(m, "num_experts_per_tok", K); gi(m, "expert_hidden_dim", Fe);
    gi(m, "expert_latent_dim", Lat); gf(m, "routed_scale", rscale);
    gi(p["dsa"], "topk", topk); gi(p["dsa"], "n_heads", ixH);
    if (p["gdp"]["decay"]["lower_bound"].type != json::Value::Null) glo = (float)p["gdp"]["decay"]["lower_bound"].n;
    bias_logit = m["router_bias_space"].s == "logit";
    gf(p["residual"]["wide_residual"]["retention"], "max_forget", max_forget);
    pattern = p["pattern"].s.empty() ? p["hybrid_layer_pattern"].s : p["pattern"].s;
    auto bad = [&](const char* w) { fprintf(stderr, "nemochonk: unsupported config: %s\n", w); exit(1); };
    if ((int)pattern.size() != L) bad("pattern length != n_layers");
    for (int i = 0; i < L;) {
      Block b{pattern[i], 0, i, -1};
      if (b.mixer != 'M' && b.mixer != '*') bad("pattern: a block must start with M or *");
      // the checkpoint keeps a dense FFN under its own character's index, a MoE FFN under the mixer's (the E
      // characters have no tensors)
      if (i + 1 < L && (pattern[i + 1] == '-' || pattern[i + 1] == 'E')) { b.ffn = pattern[i + 1]; b.fi = b.ffn == 'E' ? i : i + 1; i += 2; }
      else i += 1;
      blocks.push_back(b);
    }
    if (dk != 128 || dv != 64 || NH != 3 || conv != 4 || Dh != 256 || p["n_kv_heads"].n != 1 || K > 16 || E != 512)
      bad("shape (dk 128, dv 64, 3 Householder steps, conv 4, Dh 256, 1 KV head, top-k <= 16, 512 experts)");
    if (m["renorm_strategy"].s != "NORMALIZED_SIGMOID" || (m["router_bias_space"].s != "score" && !bias_logit)) bad("routing");
    if (ixH < 1 || ixH > 16 || glo > 0) bad("indexer heads 1..16, decay lower bound <= 0");
    if (p["nope"].s != "nope") bad("RoPE");
    if (p["ffn_type"].s != "squared_relu") bad("ffn_type");
  }
  int convC() const { return gH * dk + gH * NH * dk + gH * NH * dv; }  // 16896
  int gdpN() const { return convC() + gH * dv + gH * NH + gH; }        // + output gate, beta, decay = 18528
};

struct Model {
  Gpu& g;
  Config cfg;
  int max_tokens, n_slots, max_ctx, max_out, max_seqs;

  struct Conn { float r[3], w[3], k[3]; };  // read sigmoid, 2 sigmoid(write), retention
  // `fast` NC_W8 (KL-gated): an MXFP8 copy (e4m3 values + an e8m0 scale per 32, MLX's mxfp8 layout) of a bf16 linear
  // for steps of <= 8 rows; prefill keeps the bf16 GEMM. 1: the linears that carry the checkpoint's own 1x32 block
  // scales (attention, dense FFN, shared experts, indexer wq_b), quantised with those scales (Mistral's serving
  // format); 2: also every other per-layer linear (GDP projections, latent down / up) with computed power-of-two scales.
  struct Q8 { id<MTLBuffer> w = nil, s = nil; };
  struct Layer {
    Config::Block b;
    Conn ac, fc;  // mixer / ffn connections
    float sr[3];  // shortcut read
    id<MTLBuffer> anorm, fnorm, snorm;
    id<MTLBuffer> Wp, Wo;  // GDP: [q k v gate beta decay] x D, o: D x 1536; attention: [q k v] x D, o: D x 4096
    int np = 0, no_k = 0;
    id<MTLBuffer> convw, alog, dtb, onorm;  // GDP
    id<MTLBuffer> W1, W2;                   // dense FFN or shared expert
    int f1 = 0;
    id<MTLBuffer> gate, rbias, down, up, lnorm;  // MoE
    id<MTLBuffer> e1w, e1s, e2w, e2s;            // experts [E][N][K/2] u8, [E][N][K/32] u8
    id<MTLBuffer> e2wt = nil, e2st = nil;        // the second matrix by column [E][4096][384], scales [E][128][768]
    int gidx = -1, aidx = -1;                    // index among GDP / attention layers
    id<MTLBuffer> ixqn_w, ixqn_b, ixq, ixkw, ixkn_w, ixkn_b;  // DSA indexer: q LayerNorm, wq_b, [wk; weights_proj], k LayerNorm
    Q8 qWp, qWo, qW1, qW2, qdown, qup, qixq;
    std::vector<std::string> nWp, nWo, nW1, nW2, nixq;  // checkpoint names (for their qscales)
  };
  // MTP drafter (params.json "mtp": 1 layer, depth up to 3, MoE with shortcut, its own DSA): load_mtp. Its attention
  // caches are attention index nA (kc / vc / ixk), its layer `mtp`.
  bool has_mtp = false;
  Layer mtp;
  id<MTLBuffer> mtp_lin, mtp_ne, mtp_nh, mtp_nf, mcat, mres, mh, dlog, mhin;
  // Drafting for many requests (kernels/model/nc_mtp.metal). A step's draft rows leave no trace in the caches: K/V and
  // the conv ring are addressed by position, and a GDP state holds the slot's certain rows only. pend: per GDP layer the
  // scan inputs of each slot's last draft rows; npend: how many of them were accepted (its next step replays those).
  static constexpr int kDraftMax = 7, kPend = 584;  // kNxPend in nc_mtp.metal
  const int draft_rows;             // drafts a request can carry in a step (0: no drafting)
  const int ring;                   // conv inputs kept per slot: a power of two >= 3 + the rows of a verify step
  std::vector<id<MTLBuffer>> pend;  // [slot][gH][draft_rows][kPend] f32
  std::vector<int> npend;
  // `fast` cache options (each KL-gated separately): NC_KV8=1 int8 K / V + an f32 scale per (slot, position);
  // NC_IXQ=1 bf16 / 2 int8 (+ scale) DSA indexer keys (default 0: f32)
  const bool kv8 = knob::on(KN::NC_KV8);
  const int ixq = knob::i(KN::NC_IXQ);
  std::vector<id<MTLBuffer>> ksc, vsc, ixs;  // scales (KV8 / int8 indexer)
  size_t kv_bytes_per_token() const {
    const int nAc = nA + (has_mtp ? 1 : 0);
    return (size_t)nAc * (2 * (kv8 ? cfg.Dh + 4 : cfg.Dh * 2) + (dsa ? (ixq == 0 ? 512 : ixq == 1 ? 256 : 132) : 0));
  }
  const double nx_kv_gib = getenv("NX_KV_GIB") ? atof(getenv("NX_KV_GIB")) : 0;  // > 0: a budget for all slots instead of max_ctx rows each
  KvPool pool;
  id<MTLBuffer> kvblk;  // [slot][max_ctx / 256] int: the cache block of each stretch of a slot's positions (kv_pool.h); the kernels' only way to a cache row
  bool dsa = false;  // max_ctx > topk: the indexer runs (its key cache is written on every step)
  std::vector<id<MTLBuffer>> ixk;  // per attention layer: [cache row][128] f32
  id<MTLBuffer> ixln, ixqo, ixkwo, ixsc, ixidx, ixcnt;
  // ixsc, the indexer's scores [row][key], is as wide in each step as the step's longest sequence (score_w). It has room for every
  // step's rows up to kScoreCtx keys; past that a step takes fewer prompt rows (rows_at). As [rows][max_ctx] it was 33 GiB at 1M
  static constexpr int kScoreCtx = 262144;
  size_t ixcells = 0;
  int score_w(int keys) const { return std::min(max_ctx, (keys + 1023) / 1024 * 1024); }
  int rows_at(int keys) const { return dsa ? (int)std::min<size_t>(max_tokens, ixcells / score_w(std::max(keys, 1))) : max_tokens; }
  std::vector<Layer> Ls;
  id<MTLBuffer> embed, head, fnorm_w;
  float fr[3];
  int nG = 0, nA = 0;
  // caches
  std::vector<id<MTLBuffer>> cst, sst;  // per GDP layer: conv inputs by position [slot][ring][C] bf16, state [slot][24][64][128] f32
  std::vector<id<MTLBuffer>> kc, vc;    // per attention layer: [cache row][256] bf16
  // scratch
  id<MTLBuffer> S, xn, sc, fn, P, CV, Qn, Kn, Bt, G, O, go, ao, u0, u1, ffh, rl, idx, wt, lat, eh, ye, lat2, lhs, iota,
      fin, logits, toks, dummy, rtab, stab, otab, fout, imap, imgb, xplan, zeros, moffs, mperm, minv, mxs;
  size_t weight_bytes = 0;

  int dbg_stop = -1;  // tests: stop a step after this block's MoE
  id<MTLBuffer> bufb(size_t n) { return g.alloc(std::max<size_t>(n, 16)); }
  id<MTLBuffer> load(const Tensors& ts, const std::vector<std::string>& names, size_t* rows_out = nullptr) {
    size_t bytes = 0, rows = 0;
    for (auto& n : names) { bytes += ts.info(n).nbytes; rows += ts.info(n).shape[0]; }
    id<MTLBuffer> b = bufb(bytes);
    size_t off = 0;
    for (auto& n : names) { ts.read(n, (char*)b.contents + off); off += ts.info(n).nbytes; }
    weight_bytes += bytes;
    if (rows_out) *rows_out = rows;
    return b;
  }
  id<MTLBuffer> loadf(const Tensors& ts, const std::string& n) {
    auto v = ts.f32(n);
    id<MTLBuffer> b = bufb(v.size() * 4);
    memcpy(b.contents, v.data(), v.size() * 4);
    weight_bytes += v.size() * 4;
    return b;
  }
  Conn conn(const Tensors& ts, const std::string& p, bool write) {
    Conn c{};
    auto r = ts.f32(p + ".reader.read_logit");
    for (int s = 0; s < 3; s++) c.r[s] = sigm(r[s]);
    if (write) {
      auto w = ts.f32(p + ".writer.write_logit");
      auto k = ts.f32(p + ".writer.discount.retention_logit");
      for (int s = 0; s < 3; s++) { c.w[s] = 2.f * sigm(w[s]); c.k[s] = 1.f - cfg.max_forget * sigm(-k[s]); }
    }
    return c;
  }

  Model(Gpu& g, const std::string& dir, const json::Value& params, int max_tokens, int n_slots, int max_ctx, int max_out,
        int drafts = 0)  // drafts > 0: the MTP drafter, up to that many drafts a request and step
      : draft_rows(drafts), ring(drafts > 4 ? 16 : 8), g(g), cfg(params), max_tokens(max_tokens), n_slots(n_slots), max_ctx((max_ctx + KvPool::kPos - 1) / KvPool::kPos * KvPool::kPos), max_out(max_out),
        max_seqs(n_slots) {
    Tensors ts(dir);
    load_all(ts);
    if (drafts < 0 || drafts > kDraftMax) { fprintf(stderr, "nemochonk: up to %d drafts a request\n", kDraftMax); exit(1); }
    if (drafts) load_mtp(ts);
    quant_w8(ts);
    if (dense) dense_init();
    alloc_caches();
    alloc_scratch();
    if (drafts) alloc_drafts();
    if (nx) nx_init();
  }

  void load_all(const Tensors& ts) {
    const int D = cfg.D;
    embed = load(ts, {"tok_embeddings.weight"});
    head = load(ts, {"output.weight"});
    fnorm_w = load(ts, {"norm.weight"});
    { auto r = ts.f32("wide_residual_readout.read_logit"); for (int s = 0; s < 3; s++) fr[s] = sigm(r[s]); }
    // experts are the bulk (28 layers x 1.7 GB): read layers on a few threads
    Ls.resize(cfg.blocks.size());
    for (size_t bi = 0; bi < cfg.blocks.size(); bi++) {
      Layer& y = Ls[bi];
      y.b = cfg.blocks[bi];
      const std::string M = "layers." + std::to_string(y.b.mi) + ".";
      y.ac = conn(ts, M + "attention_connection", true);
      y.anorm = load(ts, {M + "attention_norm.weight"});
      if (y.b.mixer == 'M') {
        y.gidx = nG++;
        size_t r = 0;
        y.Wp = load(ts, {M + "attention.wq.weight", M + "attention.wk.weight", M + "attention.wv.weight",
                         M + "attention.wo_gate.weight", M + "attention.w_beta.weight", M + "attention.w_decay.weight"}, &r);
        if ((int)r != cfg.gdpN()) { fprintf(stderr, "nemochonk: GDP projection rows %zu != %d\n", r, cfg.gdpN()); exit(1); }
        y.np = (int)r;
        y.Wo = load(ts, {M + "attention.wo.weight"});
        y.no_k = cfg.gH * cfg.dv;
        std::vector<float> cw;
        for (const char* p : {"q", "k", "v"}) { auto v = ts.f32(M + "attention." + p + "_conv1d.weight"); cw.insert(cw.end(), v.begin(), v.end()); }
        if ((int)cw.size() != cfg.convC() * 4) { fprintf(stderr, "nemochonk: conv taps %zu\n", cw.size()); exit(1); }
        y.convw = bufb(cw.size() * 4);
        memcpy(y.convw.contents, cw.data(), cw.size() * 4);
        y.alog = loadf(ts, M + "attention.decay.A_log");
        y.dtb = loadf(ts, M + "attention.decay.dt_bias");
        y.onorm = load(ts, {M + "attention.o_norm.weight"});
      } else {
        y.aidx = nA++;
        size_t r = 0;
        y.Wp = load(ts, {M + "attention.wq.weight", M + "attention.wk.weight", M + "attention.wv.weight"}, &r);
        y.np = (int)r;  // 4096 + 256 + 256
        y.Wo = load(ts, {M + "attention.wo.weight"});
        y.no_k = cfg.H * cfg.Dh;
        const std::string I = M + "attention.indexer.";
        y.ixqn_w = load(ts, {I + "q_input_norm.weight"});
        y.ixqn_b = load(ts, {I + "q_input_norm.bias"});
        y.ixq = load(ts, {I + "wq_b.weight"});
        y.ixkw = load(ts, {I + "wk.weight", I + "weights_proj.weight"});
        y.ixkn_w = load(ts, {I + "k_norm.weight"});
        y.ixkn_b = load(ts, {I + "k_norm.bias"});
      }
      if (!y.b.ffn) continue;
      const std::string F = "layers." + std::to_string(y.b.fi) + ".";
      y.fc = conn(ts, F + "ffn_connection", true);
      y.fnorm = load(ts, {F + "ffn_norm.weight"});
      if (y.b.ffn == '-') {
        y.W1 = load(ts, {F + "ffn.ffn.w1.weight"});
        y.W2 = load(ts, {F + "ffn.ffn.w2.weight"});
        y.f1 = (int)ts.info(F + "ffn.ffn.w1.weight").shape[0];
      } else {
        { auto r = ts.f32(F + "shortcut_moe_reader.read_logit"); for (int s = 0; s < 3; s++) y.sr[s] = sigm(r[s]); }
        y.snorm = load(ts, {F + "shortcut_moe_pre_norm.weight"});
        y.gate = load(ts, {F + "gate.weight"});
        y.rbias = loadf(ts, F + "router_biases");
        y.down = load(ts, {F + "routed_expert_down_proj.weight"});
        y.up = load(ts, {F + "routed_expert_up_proj.weight"});
        y.lnorm = load(ts, {F + "routed_expert_norm.weight"});
        y.W1 = load(ts, {F + "shared_experts.w1.weight"});
        y.W2 = load(ts, {F + "shared_experts.w2.weight"});
        y.f1 = (int)ts.info(F + "shared_experts.w1.weight").shape[0];
        auto stack = [&](const char* w, const char* suffix) {
          std::vector<std::string> n;
          for (int e = 0; e < cfg.E; e++) n.push_back(F + "experts." + std::to_string(e) + "." + w + ".weight" + suffix);
          return n;
        };
        const auto& i1 = ts.info(F + "experts.0.w1.weight");
        const auto& i2 = ts.info(F + "experts.0.w2.weight");
        if (i1.dtype != "U8" || i1.shape[0] != cfg.Fe || i1.shape[1] * 2 != cfg.Lat || i2.shape[0] != cfg.Lat || i2.shape[1] * 2 != cfg.Fe) {
          fprintf(stderr, "nemochonk: unexpected expert layout\n");
          exit(1);
        }
        // the 4 stacks on 4 threads (the SanDisk reads at ~3 GB/s per stream)
        std::thread t1([&] { y.e1w = load(ts, stack("w1", "")); });
        std::thread t2([&] { y.e1s = load(ts, stack("w1", "_scale")); });
        std::thread t3([&] { y.e2w = load(ts, stack("w2", "")); });
        std::thread t4([&] { y.e2s = load(ts, stack("w2", "_scale")); });
        t1.join(); t2.join(); t3.join(); t4.join();
      }
      fprintf(stderr, "\rnemochonk: loaded block %zu / %zu (%.1f GiB)", bi + 1, cfg.blocks.size(), weight_bytes / 1073741824.0);
    }
    fprintf(stderr, "\n");
  }

  void alloc_caches() {
    const size_t C = cfg.convC();
    dsa = max_ctx > cfg.topk;
    npend.assign(n_slots, 0);
    const int nAc = nA + (has_mtp ? 1 : 0), nb = max_ctx / KvPool::kPos;
    kvblk = bufb((size_t)n_slots * nb * 4);
    int* tab = (int*)kvblk.contents;
    if (nx_kv_gib > 0) pool.init(g, n_slots, max_ctx, std::max(4, (int)(nx_kv_gib * 1073741824.0 / (kv_bytes_per_token() * KvPool::kPos))), tab);
    else std::iota(tab, tab + (size_t)n_slots * nb, 0);  // every slot has max_ctx positions of its own, in order
    const size_t np = pool.on ? (size_t)pool.budget * KvPool::kPos : (size_t)n_slots * max_ctx;
    auto cache = [&](size_t row) -> id<MTLBuffer> {  // row: bytes a position (0: not used)
      if (!row) return bufb(16);
      id<MTLBuffer> b = bufb(np * row);
      pool.caches.push_back({b, row});
      return b;
    };
    for (int i = 0; i < nAc; i++) {
      kc.push_back(cache((size_t)cfg.Dh * (kv8 ? 1 : 2)));
      vc.push_back(cache((size_t)cfg.Dh * (kv8 ? 1 : 2)));
      ksc.push_back(cache(kv8 ? 4 : 0));
      vsc.push_back(cache(kv8 ? 4 : 0));
      if (!dsa) continue;
      ixk.push_back(cache(128 * (ixq == 0 ? 4 : ixq == 1 ? 2 : 1)));
      ixs.push_back(cache(ixq == 2 ? 4 : 0));
    }
    for (int i = 0; i < nG; i++) {
      cst.push_back(bufb((size_t)n_slots * ring * C * 2));
      sst.push_back(bufb((size_t)n_slots * cfg.gH * cfg.dv * cfg.dk * 4));
    }
  }
  size_t gdp_slot_bytes() const { return (size_t)ring * cfg.convC() * 2 + (size_t)cfg.gH * cfg.dv * cfg.dk * 4; }
  // NC_GDP_CHUNK (lane pf082m): TC * 10 + RS, the chunked (WY) GDP scan for prefill steps without a tape: TC tokens a
  // chunk (4 / 8), the 64 value rows over RS threadgroups in phase 2 (1 / 2 / 4); 0 = off. A reorder: D16-gated.
  const int gdp_chunk = [] {
    const int v = knob::i(KN::NC_GDP_CHUNK), tc = v / 10, rs = v % 10;
    if (v && !((tc == 4 || tc == 8) && (rs == 1 || rs == 2 || rs == 4))) {
      fprintf(stderr, "nemochonk: NC_GDP_CHUNK=%d: want TC*10+RS with TC 4/8, RS 1/2/4\n", v);
      exit(1);
    }
    return v;
  }();
  const int nx_gscan = nx_env("NX_FAST", 1) && cfg.NH == 3 && cfg.dk == 128 && cfg.dv == 64 ? nx_env("NX_GSCAN", 28) : 0;  // prompt scan: RS * 10 + TB
  id<MTLBuffer> gcU, gcW, gcKd, gcP, gcGe;  // NC_GDP_CHUNK scratch
  void alloc_scratch() {
    const size_t T = max_tokens, D = cfg.D, R = T * cfg.K;
    S = bufb(T * 3 * D * 4);
    xn = bufb(T * D * 2); sc = bufb(T * D * 2); fn = bufb(T * D * 2);
    P = bufb(T * cfg.gdpN() * 2);
    CV = bufb(T * cfg.convC() * 4);
    Qn = bufb(T * cfg.gH * cfg.dk * 4);
    Kn = bufb(T * cfg.gH * cfg.NH * cfg.dk * 4);
    Bt = bufb(T * cfg.gH * cfg.NH * 4);
    G = bufb(T * cfg.gH * 4);
    O = bufb(T * cfg.gH * cfg.dv * 4);
    if (gdp_chunk) {
      const size_t sub = T * cfg.gH * cfg.NH;
      gcU = bufb(sub * cfg.dv * 4); gcW = bufb(sub * cfg.dk * 4); gcKd = bufb(sub * cfg.dk * 4);
      gcP = bufb(T * cfg.gH * ((gdp_chunk / 10) * 3 + 1) * 4); gcGe = bufb(T * cfg.gH * 4);
    }
    go = bufb(T * cfg.gH * cfg.dv * 2);
    ao = bufb(T * cfg.H * cfg.Dh * 2);
    u0 = bufb(T * D * 2); u1 = bufb(T * D * 2);
    ffh = bufb(T * std::max(cfg.Fd, cfg.Fe) * 2);
    rl = bufb(T * cfg.E * 4);
    idx = bufb(R * 4); wt = bufb(R * 4);
    lat = bufb(T * cfg.Lat * 2); lat2 = bufb(T * cfg.Lat * 2);
    eh = bufb((R + 64) * cfg.Fe * 2); ye = bufb(R * cfg.Lat * 2);
    lhs = bufb(R * 4); iota = bufb(R * 4);
    for (size_t p = 0; p < R; p++) { ((int*)lhs.contents)[p] = (int)(p / cfg.K); ((int*)iota.contents)[p] = (int)p; }
    fin = bufb(T * D * 2);
    logits = bufb((size_t)max_out * cfg.V * 4);
    toks = bufb(T * 4);
    dummy = bufb(64);
    zeros = bufb(T * 4);  // NC_W8: the "expert" index of every row (0)
    moffs = bufb((cfg.E + 1) * 4); mperm = bufb(R * 4); minv = bufb(R * 4); mxs = bufb((R + 64) * cfg.Lat * 2);
    imap = bufb(T * 4); imgb = bufb(T * D * 2);
    xplan = bufb(((T + kChunkRows - 1) / kChunkRows) * xplan_ints(kChunkRows * cfg.K) * 4);
    rtab = bufb(T * 16); stab = bufb((size_t)n_slots * 32); otab = bufb(std::max<size_t>(max_out, T) * 4); fout = bufb(std::max<size_t>(max_out, n_slots) * D * 2);
    if (dsa) {
      ixln = bufb(T * D * 2); ixqo = bufb(T * cfg.ixH * 128 * 2); ixkwo = bufb(T * (128 + cfg.ixH) * 2);
      ixcells = std::max((size_t)T * std::min(max_ctx, kScoreCtx), (size_t)max_out * max_ctx);  // max_out: replies' rows always fit
      ixsc = bufb(ixcells * 4); ixidx = bufb(T * (size_t)cfg.topk * 4); ixcnt = bufb(T * 4);
    }
  }

  // ---- Decode steps (Mac Studio M5 Ultra, 64 GPU cores, 256 GB, 24 Dec 2026) on the kernels of nc_fast.metal. NX_FAST=0: the shipped paths.
  static int nx_env(const char* n, int d) { const char* v = getenv(n); return v && *v ? atoi(v) : d; }
  const bool nx = g.nax && nx_env("NX_FAST", 1) && cfg.Fe == 4096 && cfg.Lat == 768 && cfg.E == 512;
  // The matrix op (matmul2d) spreads register operands and results over the threads in a way Apple does not document, so a macOS
  // update may change it, and a kernel that relies on it would go on with wrong numbers. Each such use (nc_share.metal, nx_op_try:
  // a, b, c) is tried at start on a small product with a known result. If one is off, its kernels are left out, their other
  // routes run and the log says so. NX_OP_FAIL=abc (tests): take these as off
  struct Ops { bool a = true, b = true, c = true; double ms = 0; };
  Ops try_ops() {
    Ops r;
    if (!nx) return r;
    static const struct { const char* k; int threads; bool Ops::*use; } ts[] = {
        {"nx_op_try_a", 32, &Ops::a}, {"nx_op_try_b_bf16_1", 32, &Ops::b}, {"nx_op_try_b_bf16_2", 32, &Ops::b}, {"nx_op_try_b_i8_1", 32, &Ops::b},
        {"nx_op_try_b_i8_2", 32, &Ops::b}, {"nx_op_try_c_b16", 128, &Ops::c}, {"nx_op_try_c_q8", 128, &Ops::c}};
    const auto t0 = std::chrono::steady_clock::now();
    id<MTLBuffer> sum = bufb(16 * std::size(ts)), keys = bufb(64 * 128 * 2);
    memset(sum.contents, 0, sum.length);
    @autoreleasepool {
      id<MTLCommandBuffer> cb = [g.queue commandBuffer];
      Enc e(g, cb);
      size_t i = 0;
      for (const auto& t : ts) { e.k(t.k).buf(0, BufRef(sum, 16 * i++)).buf(1, keys); e.groups(MTLSizeMake(1, 1, 1), MTLSizeMake(t.threads, 1, 1)); }
      e.end(); [cb commit]; [cb waitUntilCompleted];
    }
    const char* off = getenv("NX_OP_FAIL");
    for (size_t i = 0; i < std::size(ts); i++)
      if (((const int*)sum.contents)[4 * i] != ts[i].threads << 16) r.*ts[i].use = false;  // every thread, no wrong result
    if (off && strchr(off, 'a')) r.a = false;
    if (off && strchr(off, 'b')) r.b = false;
    if (off && strchr(off, 'c')) r.c = false;
    const char* const why = "this macOS runs the matrix op another way than these kernels expect, slower ones take over for";
    if (!r.a) fprintf(stderr, "nemochonk: %s attention, the prompts' index scan and the experts (nx_att_nax, nx_ix_score, nx_w1_bx, nx_pg)\n", why);
    if (!r.b) fprintf(stderr, "nemochonk: %s the dense matrices (nc_w8_by)\n", why);
    if (!r.c) fprintf(stderr, "nemochonk: %s the scan of shared index keys (nx_ix_shared)\n", why);
    r.ms = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() * 1e3;
    return r;
  }
  const Ops ops = try_ops();
  const int nx_exp_max = nx_env("NX_EXP_MAX", 256);  // steps of up to this many rows run their routed experts on the new route
  const bool nx_phase = nx_env("NX_PHASE", 1);       // the routed chain beside the mixer and the shared expert
  const int nx_tm = nx_env("NX_TM", 16), nx_tn = nx_env("NX_TN", 64), nx_ksg = nx_env("NX_KSG", 4);
  const int nx_w2r_max = nx_env("NX_W2R_MAX", 2);    // rows up to which half 2 is read by row
  const int nx_pair_max = nx_env("NX_PAIR_MAX", 8);  // rows up to which the experts run pair by pair, without a plan
  bool nx_fuse = nx_env("NX_FUSE", 1);         // one kernel for the GDP mixer; activations inside the first FFN matrix
  const bool nx_misc = nx && nx_env("NX_MISC", 1);   // residual update and router pick without their serial round trips
  const bool nx_att = nx && nx_env("NX_ATTN", 1);    // attention without the needless rescales (same bits)
  // What the indexer has to score for a table of rows {slot, position, ..}, as entries for the kernels of nc_share.metal: each
  // stretch of keys once for all the rows that have it. A slot's rows have its keys in common, and so have slots that hold the
  // same memory (KvPool) or the same rows (Seq::ksrc / kshared). The entries name the cache block of their keys, so these
  // kernels need no look-up. The scores have the plain scan's bits (nc_ix_score), but for what slots share (matrix units: the
  // same sums in another order) and for prompts (nx_ix_score, as before). NX_SHARE=0: slots share nothing.
  struct Scan {
    int T = 0, ng = 0, no = 0;               // rows; entries for 2 .. 16 rows (grp) and for one (own)
    bool on = false, shared = false, mu = false;  // there are entries; slots share some; long sequences go to nx_ix_score instead
    std::vector<std::array<int, 4>> runs;    // rows of one slot in a row: first row, rows, keys of the last, slot
    id<MTLBuffer> grp = nil, own = nil, rows = nil;
  };
  Scan scans[1 + kDraftMax];                 // the step's and the drafter's passes' (one submission holds them all)
  const Scan* scan = nullptr;                // the one for the rows attn() is given
  std::vector<std::vector<int>> kin;         // without a pool: slot -> what pool.pt would say, from ksrc / kshared
  bool nx_share = nx_env("NX_SHARE", 1);
  bool nx_ixop = ops.c;                      // shared keys on the matrix units (bf16, int8); else on the row kernel: the plain scan's bits
  static constexpr int kScanLong = 8;        // sequences of this many rows go to nx_ix_score, which reads their keys once
  // Call it when the rows have their memory (back()): it reads pool.pt and kvblk.
  void scan_rows(Scan& s, const int* rt, int T) {
    s.T = T; s.ng = s.no = 0; s.on = s.shared = s.mu = false; s.runs.clear();
    scan = &s;
    int most = 0;
    for (int t = 0; t < T;) {
      int u = t, keys = 0;
      for (; u < T && rt[u * 4] == rt[t * 4]; u++) keys = std::max(keys, rt[u * 4 + 1] + 1);
      s.runs.push_back({t, u - t, keys, rt[t * 4]});
      most = std::max(most, keys);
      t = u;
    }
    if (!nx || !nx_small || !dsa || cfg.ixH != 4 || most <= cfg.topk) return;
    s.on = true;
    constexpr int B = KvPool::kPos;
    auto path = [&](int slot) -> const std::vector<int>& { return pool.on ? pool.pt[slot] : kin[slot]; };  // what a slot's blocks hold
    if (nx_share && (pool.on || !kin.empty())) {  // slots share from their first block on or not at all
      std::vector<char> seen(n_slots, 0);
      std::vector<int> first;
      for (const auto& r : s.runs) {
        if ((nx_ixmu && r[1] >= kScanLong) || seen[r[3]]++) continue;
        if (path(r[3]).empty()) { first.clear(); break; }
        first.push_back(path(r[3])[0]);
      }
      std::sort(first.begin(), first.end());
      s.shared = std::adjacent_find(first.begin(), first.end()) != first.end();
    }
    s.mu = nx_ixmu && (T >= 32 || s.shared);
    struct Who { int slot, keys; std::vector<int> rows; };
    std::vector<Who> who;
    std::vector<int> place(n_slots, -1);
    for (const auto& r : s.runs) {
      if (s.mu && r[1] >= kScanLong) continue;
      if (place[r[3]] < 0) { place[r[3]] = (int)who.size(); who.push_back({r[3], 0, {}}); }
      Who& w = who[place[r[3]]];
      w.keys = std::max(w.keys, r[2]);
      for (int i = 0; i < r[1]; i++) w.rows.push_back(r[0] + i);
    }
    std::vector<int> grp, own, rows;
    const int* tab = (const int*)kvblk.contents;
    auto emit = [&](const std::vector<int>& S, int from, int to) {  // keys [from, to), from a block's start, for all rows of the slots S
      const int* bl = tab + (size_t)who[S[0]].slot * (max_ctx / B);
      std::vector<int> r;
      for (int x : S) r.insert(r.end(), who[x].rows.begin(), who[x].rows.end());
      if (r.size() == 1) { for (int k = from; k < to; k += 128) own.insert(own.end(), {r[0], k, std::min(to, k + 128), bl[k / B]}); return; }
      for (size_t j = 0; j < r.size(); j += 16) {
        const int n = (int)std::min<size_t>(16, r.size() - j), at = (int)rows.size();
        rows.insert(rows.end(), r.begin() + j, r.begin() + j + n);
        for (int k = from; k < to; k += B) grp.insert(grp.end(), {at, n | bl[k / B] << 8, k, std::min(to, k + B)});
      }
    };
    auto part = [&](auto& self, std::vector<int> S, int i) -> void {  // the slots S have their first i blocks in common, which are done
      if (S.size() == 1) { emit(S, i * B, who[S[0]].keys); return; }
      const auto& p0 = path(who[S[0]].slot);
      int e = (int)p0.size();
      for (size_t j = 1; j < S.size(); j++) {
        const auto& p = path(who[S[j]].slot);
        e = std::min(e, (int)p.size());
        if (memcmp(p0.data() + i, p.data() + i, (size_t)(e - i) * 4)) { int k = i; while (p0[k] == p[k]) k++; e = k; }
      }
      if (e > i) emit(S, i * B, e * B);
      auto next = [&](int x) { const auto& p = path(who[x].slot); return e < (int)p.size() ? p[e] : -1; };  // where they part ways
      std::stable_sort(S.begin(), S.end(), [&](int a, int b) { return next(a) < next(b); });
      for (size_t a = 0, b; a < S.size(); a = b) {
        for (b = a; b < S.size() && next(S[b]) == next(S[a]); b++) {}
        if (next(S[a]) >= 0) self(self, std::vector<int>(S.begin() + a, S.begin() + b), e);
      }
    };
    std::vector<int> all(who.size());
    std::iota(all.begin(), all.end(), 0);
    if (s.shared) part(part, all, 0);
    else for (int x : all) emit({x}, 0, who[x].keys);
    auto put = [&](__strong id<MTLBuffer>& b, const std::vector<int>& v) {
      if (!b || b.length < v.size() * 4) { g.release(b); b = bufb(v.size() * 8); }
      memcpy(b.contents, v.data(), v.size() * 4);
    };
    put(s.grp, grp); put(s.own, own); put(s.rows, rows);
    s.ng = (int)grp.size() / 4; s.no = (int)own.size() / 4;
  }
  bool nx_ixmu = nx_env("NX_IX_MU", 1) && ops.a;
  // prompt chunks on the column layout too (NX_COLS=1, default), so the row layout is freed after start: no extra memory
  bool nx_att_mu = nx_env("NX_ATT_MU", 1) && ops.a;  // its products on the matrix units
  int nx_att_max = nx_env("NX_ATT_ROWS", 1 << 20);  // steps of more rows keep the shipped attention
  // an expert's rows in the step's order, so that a step repeats itself to the bit (0: nx_sortg2, in the order threads arrive)
  bool nx_stable = nx_env("NX_STABLE", 1);
  bool nx_small = nx && nx_env("NX_SMALL", 1);  // steps of a few rows: experts summed on the way, router's top 10 on one simdgroup
  const int nx_few = std::min(nx_env("NX_FEW", 4), 4);  // first expert half: tiles of up to this many rows stay off the matrix units (0: none)
  const int nx_sum_max = nx_env("NX_SUM_MAX", 256);  // steps of up to this many rows sum the experts inside the second half
  const int nx_w2x_s = nx_env("NX_W2X_S", 0) / 8 * 8;  // threadgroups a row in nx_w2x (multiple of 8; 0: by rows)
  int nx_hc_max = nx_env("NX_HC_MAX", 48);  // draft passes of up to this many picks use the one-bit head (0: never)
  const bool nx_cols = nx_env("NX_COLS", 1);
  const bool nx_pg = nx_env("NX_PG", 1) && ops.a;  // prompt experts: weights decoded into registers, not threadgroup memory
  const bool nx_w1b = nx_env("NX_W1B", 1) && nx_cols && ops.a;  // the experts' first matrix in blocks of 32 outputs x 64 columns
  bool nx_att2 = nx_env("NX_ATT2", 1);  // attention in chunks of keys: another order of the same sums
  const int nx_seg = nx_env("NX_SEG", 16);           // small steps: a pair's half 2 in this many threadgroups
  const int nx_ptm = nx_env("NX_PTM", 0);          // prompt chunks: rows a tile (0: by the chunk's size)
  std::string nx_w1name;
  id<MTLBuffer> nx_pe, nx_grp, nx_args, nx_xs, nx_part;
  std::vector<Enc::Cmd> nx_ca, nx_cb;
  void nx_init() {
    const size_t R = (size_t)std::min(max_tokens, nx_exp_max) * cfg.K, Rp = (size_t)max_tokens * cfg.K;
    nx_part = bufb(std::max((size_t)nx_pair_max * cfg.K * nx_seg, (size_t)std::max(nx_exp_max, 16) * 16) * cfg.Lat * 4);
    nx_pe = bufb(Rp * 4); nx_grp = bufb(std::max(Rp, (size_t)8192) * 16); nx_args = bufb(32); nx_xs = bufb((R + 128) * cfg.Lat * 2);
    nx_w1name = "nx_w1_nax_" + std::to_string(nx_tm) + "_" + std::to_string(nx_tn) + "_" + std::to_string(nx_ksg);
    const auto t0 = std::chrono::steady_clock::now();
    auto col = [&](Layer& y) {
      if (!y.e2w) return;
      y.e2wt = bufb((size_t)cfg.E * 4096 * 384);
      y.e2st = bufb((size_t)cfg.E * 128 * 768);
      @autoreleasepool {
        id<MTLCommandBuffer> cb = [g.queue commandBuffer];
        Enc e(g, cb);
        e.k("nx_w2_transpose").buf(0, y.e2w).buf(1, y.e2wt); e.threads(MTLSizeMake(96, 4096, cfg.E), MTLSizeMake(96, 4, 1));
        e.k("nx_s2_transpose").buf(0, y.e2s).buf(1, y.e2st); e.threads(MTLSizeMake(768, 128, cfg.E), MTLSizeMake(256, 2, 1));
        e.end(); [cb commit]; [cb waitUntilCompleted];
        if (cb.error) { fprintf(stderr, "nemochonk: GPU error (transpose): %s\n", cb.error.localizedDescription.UTF8String); exit(1); }
      }
      if (nx_cols) { y.e2w = nil; y.e2s = nil; }  // every fast route reads the column layout
      {  // nx_hscale holds scales up to 2^-1
        const uint8_t* q[2] = {(const uint8_t*)y.e1s.contents, (const uint8_t*)y.e2st.contents};
        const size_t n = (size_t)cfg.E * 4096 * 24;
        for (auto* x : q) if (*std::max_element(x, x + n) > 126) { fprintf(stderr, "nemochonk: an expert's block scale is over 2^-1: run with NX_W1B=0 NX_PG=0\n"); exit(1); }
      }
      if (!nx_w1b) return;
      @autoreleasepool {  // the first matrix in blocks; the original goes too
        id<MTLBuffer> w = bufb((size_t)cfg.E * 4096 * 384), sc1 = bufb((size_t)cfg.E * 4096 * 24);
        id<MTLCommandBuffer> cb = [g.queue commandBuffer];
        Enc e(g, cb);
        e.k("nx_w1_block").buf(0, y.e1w).buf(1, w); e.threads(MTLSizeMake(96, 4096, cfg.E), MTLSizeMake(96, 4, 1));
        e.k("nx_s1_block").buf(0, y.e1s).buf(1, sc1); e.threads(MTLSizeMake(24, 4096, cfg.E), MTLSizeMake(24, 8, 1));
        e.end(); [cb commit]; [cb waitUntilCompleted];
        if (cb.error) { fprintf(stderr, "nemochonk: GPU error (blocks): %s\n", cb.error.localizedDescription.UTF8String); exit(1); }
        y.e1w = w; y.e1s = sc1;
      }
    };
    for (Layer& y : Ls) col(y);
    if (has_mtp) col(mtp);
    fprintf(stderr, "nemochonk: fast decode kernels on (second expert matrices by column in %.2f s)\n",
            std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
  }
  // ---- NX_DENSE: every dense matrix in the block layout of kernels/model/nc_w8.metal, for every step size and as the only
  // copy. 0: [N][K] bf16 on the kernels below; 1: BF16 blocks (the checkpoint's weights); 3: INT8, a scale byte per 32
  // columns (weight error 0.58%; Mistral's own FP8, tried as 2, has 2.6% and a larger KL).
  // NX_DENSE_ONLY=gdp|lat|rt|qs|ix|head (tests): INT8 for one kind of matrix, BF16 blocks for the others.
  const int dense = nx && !knob::i(KN::NC_W8) ? nx_env("NX_DENSE", 1) : 0;
  struct Blk { int fmt; id<MTLBuffer> s; };   // fmt 1 BF16, 3 INT8; its scale bytes
  std::unordered_map<const void*, Blk> blks;  // by weight buffer
  id<MTLBuffer> headb;                        // the head in blocks (`head` stays [V][D] while a drafter needs its rows)
  bool blk(id<MTLBuffer> W) const { return dense && blks.count((__bridge const void*)W); }
  void dense_init() {
    const int D = cfg.D;
    if (dense != 1 && dense != 3) { fprintf(stderr, "nemochonk: NX_DENSE=%d: want 0 (row layout), 1 (BF16 blocks) or 3 (INT8 blocks)\n", dense); exit(1); }
    const char* only = getenv("NX_DENSE_ONLY");
    if (only && !*only) only = nullptr;
    const auto t0 = std::chrono::steady_clock::now();
    const size_t before = weight_bytes;
    int cnt[4] = {0};
    auto conv = [&](id<MTLBuffer> W, int N, int K, const char* kind, bool keep = false) -> id<MTLBuffer> {
      const int fmt = dense == 3 && (!only || !strcmp(only, kind)) ? 3 : 1;
      const size_t n = (size_t)((N + 31) / 32 * 32) * K;
      id<MTLBuffer> q = bufb(fmt == 1 ? n * 2 : n), sc = bufb(fmt == 1 ? 16 : n / 32);
      struct { int M, N, K; float clamp; } a{0, N, K, 0};
      @autoreleasepool {
        id<MTLCommandBuffer> cb = [g.queue commandBuffer];
        Enc e(g, cb);
        e.k(fmt == 1 ? "nc_w8_pack_bf16" : "nc_w8_pack_i8").buf(0, W).buf(1, q).buf(2, sc).args(4, a);
        e.threads(MTLSizeMake(K / 32, (N + 31) / 32 * 32, 1), MTLSizeMake(std::min(K / 32, 32), 8, 1));
        e.end(); [cb commit]; [cb waitUntilCompleted];
        if (cb.error) { fprintf(stderr, "nemochonk: GPU error (blocks): %s\n", cb.error.localizedDescription.UTF8String); exit(1); }
      }
      weight_bytes += q.length + (fmt == 1 ? 0 : sc.length);
      if (!keep) { weight_bytes -= (size_t)N * K * 2; g.release(W); }
      blks[(__bridge const void*)q] = {fmt, sc};
      cnt[fmt]++;
      return q;
    };
    auto layer = [&](Layer& y) {
      const bool gd = y.b.mixer == 'M';
      y.Wp = conv(y.Wp, y.np, D, gd ? "gdp" : "qs");
      y.Wo = conv(y.Wo, D, y.no_k ? y.no_k : cfg.H * cfg.Dh, gd ? "gdp" : "qs");
      if (!gd) { y.ixq = conv(y.ixq, cfg.ixH * 128, D, "qs"); y.ixkw = conv(y.ixkw, 128 + cfg.ixH, D, "ix"); }
      if (!y.b.ffn) return;
      y.W1 = conv(y.W1, y.f1, D, "qs");
      y.W2 = conv(y.W2, D, y.f1, "qs");
      if (y.b.ffn == '-') return;
      y.gate = conv(y.gate, cfg.E, D, "rt");
      y.down = conv(y.down, cfg.Lat, D, "lat");
      y.up = conv(y.up, D, cfg.Lat, "lat");
    };
    for (Layer& y : Ls) layer(y);
    if (has_mtp) { layer(mtp); mtp_lin = conv(mtp_lin, D, 2 * D, "qs"); }
    headb = conv(head, cfg.V, D, "head", has_mtp);
    if (!has_mtp) head = nil;
    fprintf(stderr, "nemochonk: NX_DENSE=%d%s%s: %d BF16, %d INT8 matrices in blocks in %.2f s; weights %.2f -> %.2f GiB\n", dense, only ? " only " : "",
            only ? only : "", cnt[1], cnt[3], std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(),
            before / 1073741824.0, weight_bytes / 1073741824.0);
  }
  // The kernel for M rows of an N x K matrix, from timings of every matrix of the model at 1-2,048 rows (Mac Studio M5 Ultra, 25 Dec
  // 2026). rows = 0: nc_w8_bv, 8 outputs a threadgroup; else a threadgroup makes rows x outs with `tg` threads.
  struct BlkK { const char* v; int rows, outs, tg; };
  static BlkK blk_pick(int M, int N, int K, bool i8, bool by) {  // by: the register-fed kernels work here (ops.b)
    static const BlkK v1{"bv_#_1", 0, 8, 256}, v2{"bv_#_2", 0, 8, 256}, v4{"bv_#_4", 0, 8, 256},
        k8{"by_#_1811", 16, 32, 256}, k4{"by_#_1411", 16, 32, 128}, w4{"by_#_2411", 32, 32, 128}, m2{"by_#_2121", 64, 32, 64},
        m8{"by_#_2142", 128, 64, 256}, d1{"bd_#_64_1", 64, 32, 32}, d4{"bd_#_128_4", 128, 32, 128}, t1{"bt_#_128", 128, 32, 128},
        t2{"bt_#_256", 256, 32, 128};
    if (!by) return M <= 1 ? v1 : M <= 2 ? v2 : M <= 4 ? v4 : i8 ? t1 : d1;
    if (N <= 768) return M <= 1 ? v1 : M <= 2 ? v2 : M <= 4 ? v4 : M <= 128 ? k8 : M <= 512 ? w4 : i8 ? m8 : d1;  // router, latent down
    if (M <= 2 && (!i8 || (size_t)N * K < 10000000)) return M == 1 ? v1 : v2;
    if (M <= 16) return k8;                        // K split over 8 simdgroups: every core has work
    const bool big = N >= 16384;                   // GDP input projection, head
    if (i8) {
      if (M <= 128) return !big ? k4 : M <= 32 ? w4 : m2;
      if (!big && (M <= 512 || N < 4096)) return m8;
      return M < 1024 ? t1 : t2;                   // prompts: a tile's weights decoded once for all its rows
    }
    if (big) return M <= 32 ? w4 : d1;             // d1, d4: the op reads bf16 blocks from memory itself
    return M <= 64 || (M <= 128 && N < 8192) ? w4 : M <= 256 ? d4 : d1;
  }
  // C [M][N] = A [M][K] W^T over blocks; out 0 bf16, 1 fp32, 2 bf16 with the squared ReLU
  void blk_mm(Enc& e, BufRef A, id<MTLBuffer> W, BufRef C, int M, int N, int K, int out) {
    const Blk& b = blks.at((__bridge const void*)W);
    struct { int M, N, K; float clamp; } a{M, N, K, cfg.clamp};
    const BlkK k = blk_pick(M, N, K, b.fmt == 3, ops.b);
    static std::map<std::pair<const char*, int>, std::string> names;  // stable strings: Enc::k caches pipelines by address
    std::string& nm = names[{k.v, b.fmt * 4 + out}];
    if (nm.empty()) {
      nm = std::string("nc_w8_") + k.v + (out == 0 ? "_b" : out == 1 ? "_f" : "_a");
      nm.replace(nm.find('#'), 1, b.fmt == 1 ? "bf16" : "i8");
    }
    e.k(nm.c_str()).buf(0, A).buf(1, W).buf(2, b.s).buf(3, C).args(4, a);
    e.groups(k.rows ? MTLSizeMake((M + k.rows - 1) / k.rows, (N + k.outs - 1) / k.outs, 1) : MTLSizeMake((N + 7) / 8, 1, 1), MTLSizeMake(k.tg, 1, 1));
  }
  // C [M][N] = A [M][K] W^T, W read once for all rows (matrix units, fp32 sums): f32 out, or bf16 with the bits of MLX's GEMM
  void nx_mm(Enc& e, BufRef A, id<MTLBuffer> W, BufRef C, int M, int N, int K, bool f32) {
    struct { int M, N, K; } a{M, N, K};
    const bool big = (size_t)N * K >= 40000000;  // the GDP input projection, the head
    const int i = M <= 16 ? 0 : big ? (M <= 64 ? 1 : 2) : M <= 64 ? 0 : 1, bm = i == 0 ? 16 : i == 1 ? 64 : 128;
    static const char* const nb[3] = {"nx_mm_b16_16_64_0", "nx_mm_b16_64_64_0", "nx_mm_b16_128_64_0"};
    static const char* const nf[3] = {"nx_mm_f32_16_64", "nx_mm_f32_64_64", "nx_mm_f32_128_64"};
    e.k(f32 ? nf[i] : nb[i]).buf(0, A).buf(1, W).buf(2, C).args(3, a);
    e.groups(MTLSizeMake((M + bm - 1) / bm, (N + 63) / 64, 1), MTLSizeMake(128, 1, 1));
  }
  // routed experts of a decode / verify step: outputs in expert order (ye), read back through minv
  // small steps: pair by pair in the router's order
  void experts_pair(Enc& e, const Layer& y, int T) {
    const int R = T * cfg.K;
    struct { int R, K; float clamp; } xa{R, cfg.K, cfg.clamp};
    e.k(nx_w1b ? "nx_w1_bp" : "nx_w1_p").buf(0, y.e1w).buf(1, y.e1s).buf(2, lat).buf(3, idx).buf(4, eh).args(5, xa);
    e.groups(MTLSizeMake(64, R, 1), MTLSizeMake(256, 1, 1));
    static const char* const sn[3] = {"nx_w2s_seg4", "nx_w2s_seg8", "nx_w2s_seg16"};
    e.k(sn[nx_seg == 4 ? 0 : nx_seg == 8 ? 1 : 2]).buf(0, y.e2wt).buf(1, y.e2st).buf(2, eh).buf(3, idx).buf(4, nx_part);
    e.groups(MTLSizeMake(nx_seg, R, 1), MTLSizeMake(256, 1, 1));
  }
  // prompt chunks: expert order, both halves on the matrix units
  void experts_prompt(Enc& e, const Layer& y, int T) {
    const int R = T * cfg.K, Lat = cfg.Lat;
    struct { int R, E; } sa{R, cfg.E};
    const int tm = nx_ptm ? nx_ptm : T <= (nx_pg && nx_w1b && g.nax ? 3072 : 768) ? 16 : T <= 1536 ? 32 : 64, ti = tm == 16 ? 0 : tm == 32 ? 1 : 2;
    const bool pg = nx_pg && nx_w1b && g.nax && tm == 16;  // fed from registers: faster up to one tile an expert or so
    struct { int R, E, cap, tiles; } pa{R, cfg.E, tm, pg ? 32 : 4096 / 64};
    struct { int R, K; float clamp; } xa{R, cfg.K, cfg.clamp};
    e.k("moe_sort").buf(0, idx).buf(1, moffs).buf(2, mperm).buf(3, minv).args(4, sa);
    e.groups(MTLSizeMake(1, 1, 1), MTLSizeMake(1024, 1, 1));
    e.k("nx_groups").buf(0, moffs).buf(1, nx_pe).buf(2, nx_grp).buf(3, nx_args).args(4, pa);
    e.groups(MTLSizeMake(1, 1, 1), MTLSizeMake(512, 1, 1));
    struct { int K, div; } ga{Lat, cfg.K};
    e.par().k("moe_gather").buf(0, lat).buf(1, mperm).buf(2, mxs).args(3, ga);
    e.threads(MTLSizeMake(Lat, R, 1), MTLSizeMake(256, 1, 1));
    if (pg) {
      static const char* const g1[3] = {"nx_pg1_1", "nx_pg1_2", "nx_pg1_4"}, * const g2[3] = {"nx_pg2_1", "nx_pg2_2", "nx_pg2_4"};
      e.k(g1[ti]).buf(0, mxs).buf(1, y.e1w).buf(2, y.e1s).buf(3, nx_grp).buf(4, eh).args(5, xa);
      e.indirect(nx_args, 0, MTLSizeMake(128, 1, 1));
      e.k(g2[ti]).buf(0, eh).buf(1, y.e2wt).buf(2, y.e2st).buf(3, nx_grp).buf(4, ye);
      e.indirect(nx_args, 12, MTLSizeMake(128, 1, 1));
      return;
    }
    static const char* const p1b[3] = {"nx_pf1b_16", "nx_pf1b_32", "nx_pf1b_64"};
    static const char* const p1[3] = {"nx_pf1_16", "nx_pf1_32", "nx_pf1_64"}, * const p2[3] = {"nx_pf2_16", "nx_pf2_32", "nx_pf2_64"};
    e.k(nx_w1b ? p1b[ti] : p1[ti]).buf(0, mxs).buf(1, y.e1w).buf(2, y.e1s).buf(3, nx_grp).buf(4, eh).args(5, xa);
    e.indirect(nx_args, 0, MTLSizeMake(128, 1, 1));
    e.k(p2[ti]).buf(0, eh).buf(1, y.e2wt).buf(2, y.e2st).buf(3, nx_grp).buf(4, ye);
    e.indirect(nx_args, 12, MTLSizeMake(128, 1, 1));
  }
  void half2(Enc& e, const Layer& y, int T, id<MTLBuffer> pe) {
    const int R = T * cfg.K;
    if (T <= nx_w2r_max && y.e2w) {
      e.k("nx_w2r").buf(0, y.e2w).buf(1, y.e2s).buf(2, eh).buf(3, pe).buf(4, ye);
      e.groups(MTLSizeMake(24, R, 1), MTLSizeMake(256, 1, 1));
    } else {
      e.k("nx_w2s").buf(0, y.e2wt).buf(1, y.e2st).buf(2, eh).buf(3, pe).buf(4, ye);
      e.groups(MTLSizeMake(R, 1, 1), MTLSizeMake(256, 1, 1));
    }
  }
  // the first matrix of an FFN with its squared ReLU: X -> ffh
  void ffn_up(Enc& e, id<MTLBuffer> X, const Layer& y, int T) {
    if (blk(y.W1)) { blk_mm(e, X, y.W1, ffh, T, y.f1, cfg.D, 2); return; }
    if (!nx || !nx_fuse || T > 256 || (y.qW1.w && T <= 8)) {
      lin(e, X, y.W1, ffh, T, y.f1, cfg.D, false, 0, &y.qW1);
      relu2(e, ffh, T, y.f1, false);
      return;
    }
    struct { int M, N, K; float clamp; } a{T, y.f1, cfg.D, cfg.clamp};
    if (T <= 8) {
      const int R = T <= 4 ? 4 : 8;
      e.k(R == 4 ? "nx_mv_act_4" : "nx_mv_act_8").buf(0, X).buf(1, y.W1).buf(2, ffh).args(3, a);
      e.groups(MTLSizeMake((T + R - 1) / R, (y.f1 + 7) / 8, 1), MTLSizeMake(256, 1, 1));
    } else {
      const int bm = T <= 64 ? 16 : 64;
      e.k(bm == 16 ? "nx_mm_act_16_64" : "nx_mm_act_64_64").buf(0, X).buf(1, y.W1).buf(2, ffh).args(3, a);
      e.groups(MTLSizeMake((T + bm - 1) / bm, (y.f1 + 63) / 64, 1), MTLSizeMake(128, 1, 1));
    }
  }
  // the second half with the weighted sum over a row's experts, its norm and the up projection. sorted: eh in expert order
  void half2_sum(Enc& e, const Layer& y, int T, bool sorted) {
    const int S = nx_w2x_s ? nx_w2x_s : T <= 2 ? 40 : T <= 4 ? 32 : T <= 8 ? 24 : T <= 16 ? 16 : 8;
    struct { int T, K, S; float eps; int sorted; } xb{T, cfg.K, S, cfg.eps, sorted ? 1 : 0};
    e.k("nx_w2x").buf(0, y.e2wt).buf(1, y.e2st).buf(2, eh).buf(3, idx).buf(4, wt).buf(5, nx_part).args(6, xb).buf(7, sorted ? minv : dummy);
    e.groups(MTLSizeMake(S, T, 1), MTLSizeMake(256, 1, 1));
    e.k("nx_moe_sum").buf(0, nx_part).buf(1, y.lnorm).buf(2, lat2).args(3, xb);
    e.groups(MTLSizeMake(T, 1, 1), MTLSizeMake(768, 1, 1));
    lin(e, lat2, y.up, u1, T, cfg.D, cfg.Lat, false, 0, &y.qup);
  }
  void experts_nx(Enc& e, const Layer& y, int T, bool sum = false) {
    const int R = T * cfg.K, Lat = cfg.Lat;
    struct { int R, K; float clamp; } xa{R, cfg.K, cfg.clamp};
    const bool sort1 = nx_small && cfg.E == 512 && R <= 4096, two = sort1 && nx_w1b && nx_few > 0;
    if (two) {  // tiles of up to `nx_few` rows on the row kernel, larger ones on the matrix units, side by side
      struct { int R, cap, few; } sb{R, 16, nx_few};
      e.k(nx_stable ? "nx_sortg2s" : "nx_sortg2").buf(0, idx).buf(1, mperm).buf(2, minv).buf(3, nx_pe).buf(4, nx_grp).buf(5, nx_args).args(6, sb);
      e.groups(MTLSizeMake(1, 1, 1), MTLSizeMake(512, 1, 1));
    } else if (sort1) {
      struct { int R, cap, tiles; } sb{R, nx_tm, nx_w1b ? 32 : 4096 / nx_tn};
      e.k("nx_sortg").buf(0, idx).buf(1, mperm).buf(2, minv).buf(3, nx_pe).buf(4, nx_grp).buf(5, nx_args).args(6, sb);
      e.groups(MTLSizeMake(1, 1, 1), MTLSizeMake(512, 1, 1));
    } else {
      struct { int R, E; } sa{R, cfg.E};
      struct { int R, E, cap, tiles; } pa{R, cfg.E, nx_tm, nx_w1b ? 32 : 4096 / nx_tn};
      e.k("moe_sort").buf(0, idx).buf(1, moffs).buf(2, mperm).buf(3, minv).args(4, sa);
      e.groups(MTLSizeMake(1, 1, 1), MTLSizeMake(1024, 1, 1));
      e.k("nx_groups").buf(0, moffs).buf(1, nx_pe).buf(2, nx_grp).buf(3, nx_args).args(4, pa);
      e.groups(MTLSizeMake(1, 1, 1), MTLSizeMake(512, 1, 1));
      e.par();
    }
    e.k("nx_gather_h").buf(0, lat).buf(1, mperm).buf(2, nx_xs).args(3, xa);
    e.threads(MTLSizeMake(Lat, R, 1), MTLSizeMake(256, 1, 1));
    e.k(nx_w1b ? "nx_w1_bx" : nx_w1name.c_str()).buf(0, nx_xs).buf(1, y.e1w).buf(2, y.e1s).buf(3, nx_grp).buf(4, eh).args(5, xa);
    e.indirect(nx_args, 0, MTLSizeMake(nx_w1b ? 128 : 32 * nx_ksg, 1, 1));
    if (two) {
      e.par().k("nx_w1_br").buf(0, nx_xs).buf(1, y.e1w).buf(2, y.e1s).buf(3, BufRef(nx_grp, (size_t)4096 * 16)).buf(4, eh).args(5, xa);
      e.indirect(nx_args, 12, MTLSizeMake(256, 1, 1));
    }
    if (sum) { half2_sum(e, y, T, true); return; }
    half2(e, y, T, nx_pe);
  }

  // ---- dispatch helpers
  // C [M][N] = A [M][K] W^T (bf16 W); M <= 8 or f32out: the fixed-order row kernel; else MLX's NAX bf16 GEMM.
  void lin(Enc& e, id<MTLBuffer> A, id<MTLBuffer> W, id<MTLBuffer> C, int M, int N, int K, bool f32out = false, size_t coff = 0,
           const Q8* q = nullptr) {
    if (blk(W)) { blk_mm(e, A, W, BufRef(C, coff), M, N, K, f32out ? 1 : 0); return; }
    if (q && q->w && M <= 8 && !f32out) {  // NC_W8: MXFP8 rows (MLX gather_qmv with one "expert", row i -> x row i)
      const int one = 1, E1 = 1;
      const int xshape[3] = {M, 1, K}, wshape[3] = {E1, N, K}, bshape[1] = {M};
      const int64_t xstr[1] = {K}, wstr[1] = {(int64_t)N * K / 4}, sstr[1] = {(int64_t)N * K / 32}, lstr[1] = {1}, rstr[1] = {1};
      e.k("mxfp8_gather_qmv_bfloat16_t_gs_32_b_8").buf(0, q->w).buf(1, q->s).buf(2, dummy).buf(3, A).buf(4, iota).buf(5, zeros)
          .buf(6, BufRef(C, coff)).args(7, K).args(8, N).args(9, one).args(10, xshape).args(11, xstr).args(12, one).args(13, wshape)
          .args(14, wstr).args(15, sstr).args(16, one).args(17, bshape).args(18, lstr).args(19, rstr);
      e.groups(MTLSizeMake(1, (N + 7) / 8, M), MTLSizeMake(32, 2, 1));
      return;
    }
    if (nx && M > 8 && (M <= 256 || f32out)) { nx_mm(e, A, W, BufRef(C, coff), M, N, K, f32out); return; }
    // the fixed-order row kernel up to row_max rows (NC_ROW_MAX, default 16: 16 rows on MLX's GEMM ran 20 ms a step
    // against ~9 for one weight read): every row then computes what a one-row decode does (D16: the same f32 sums in
    // another order than the GEMM's; 9-32-row steps change bits, 1-8-row and prefill chunks do not)
    if (M <= 8 || f32out || !g.nax || (M <= row_max && !f32out)) {
      NcMv p{M, N, K, K, N};
      // f32 outputs (router) of any M keep the R = 8 kernels with their f32 store: the 16/32-row kernels store bf16
      const int R = M <= 4 ? 4 : (M <= 8 || f32out || M > row_max) ? 8 : M <= 16 ? 16 : 32;
      if (R > 8) {
        e.k(R == 16 ? "nc_mv16_r16_m0" : "nc_mv16_r32_m0").buf(0, A).buf(1, W).buf(2, BufRef(C, coff)).args(3, p);
        e.groups(MTLSizeMake((M + R - 1) / R, (N + 7) / 8, 1), MTLSizeMake(256, 1, 1));
        return;
      }
      e.k(R == 4 ? (f32out ? "nc_mv16_m2" : "nc_mv16_m0") : (f32out ? "nc_mv16_r8_m2" : "nc_mv16_r8_m0"))
          .buf(0, A).buf(1, W).buf(2, BufRef(C, coff)).args(3, p);
      e.groups(MTLSizeMake((M + R - 1) / R, (N + 7) / 8, 1), MTLSizeMake(256, 1, 1));
      return;
    }
    const bool big = M >= 512;
    const int BM = big ? 128 : 64, BN = 128, BK = big ? 512 : 256;
    MlxGemmParams gp{M, N, K, K, K, N, (N + BN - 1) / BN, (M + BM - 1) / BM, 0, 0, 0, 0, K / BK, 0};
    e.k(g.pso_fc(big ? "mlx_gemm_bf16_nt_bm128_bn128_bk512" : "mlx_gemm_bf16_nt_bm64_bn128_bk256",
                 {{10, false}, {100, false}, {110, false}, {200, M % BM == 0}, {201, N % BN == 0}, {202, K % BK == 0}}))
        .buf(0, A).buf(1, W).buf(3, BufRef(C, coff)).args(4, gp);
    e.groups(MTLSizeMake(gp.tiles_n, gp.tiles_m, 1), MTLSizeMake(big ? 512 : 256, 1, 1));
  }
  // MLX mxfp4 gathered GEMV: y[p] = W[rhs[p]] x[lhs[p]] for B pairs (W [E][N][K] packed, E8M0 scales per 32)
  void gqmv(Enc& e, id<MTLBuffer> x, int ldx, BufRef lhs_, BufRef rhs, id<MTLBuffer> w, id<MTLBuffer> s,
            BufRef y, int B, int N, int K) {
    const int one = 1, bits = 4, gsz = 32;
    const int xshape[3] = {B, 1, K}, wshape[3] = {cfg.E, N, K}, bshape[1] = {B};
    const int64_t xstr[1] = {ldx}, wstr[1] = {(int64_t)N * K * bits / 32}, sstr[1] = {(int64_t)N * K / gsz}, lstr[1] = {1}, rstr[1] = {1};
    e.k("mxfp4_gather_qmv_bfloat16_t_gs_32_b_4").buf(0, w).buf(1, s).buf(2, dummy).buf(3, x).buf(4, lhs_).buf(5, rhs).buf(6, y)
        .args(7, K).args(8, N).args(9, one).args(10, xshape).args(11, xstr).args(12, one).args(13, wshape).args(14, wstr)
        .args(15, sstr).args(16, one).args(17, bshape).args(18, lstr).args(19, rstr);
    e.groups(MTLSizeMake(1, (N + 7) / 8, B), MTLSizeMake(32, 2, 1));
  }
  void read(Enc& e, const float* r, id<MTLBuffer> w, id<MTLBuffer> Y, int T) {
    NcRead a{T, cfg.D, cfg.eps, r[0], r[1], r[2]};
    e.k("nc_read").buf(0, S).buf(1, w).buf(2, Y).args(3, a);
    e.groups(MTLSizeMake(T, 1, 1), MTLSizeMake(256, 1, 1));
  }
  void write(Enc& e, const Conn& c, id<MTLBuffer> U0, id<MTLBuffer> U1, int T) {
    NcWrite a{T, cfg.D, U1 ? 2 : 1, c.w[0], c.w[1], c.w[2], c.k[0], c.k[1], c.k[2]};
    e.k("nc_write").buf(0, S).buf(1, U0).buf(2, U1 ? U1 : U0).args(3, a);
    e.threads(MTLSizeMake(cfg.D, T, 1), MTLSizeMake(256, 1, 1));
  }
  // write + the next reads in one dispatch (NC_FUSE=0: the separate kernels; same bits)
  const bool fuse_wr = knob::on(KN::NC_FUSE);
  void write_read(Enc& e, const Conn& c, id<MTLBuffer> U0, id<MTLBuffer> U1, int T, const float* r1, id<MTLBuffer> w1,
                  id<MTLBuffer> Y1, const float* r2 = nullptr, id<MTLBuffer> w2 = nil, id<MTLBuffer> Y2 = nil) {
    if (!fuse_wr) {
      write(e, c, U0, U1, T);
      read(e, r1, w1, Y1, T);
      if (r2) read(e, r2, w2, Y2, T);
      return;
    }
    NcWR a{T, cfg.D, U1 ? 2 : 1, r2 ? 2 : 1, c.w[0], c.w[1], c.w[2], c.k[0], c.k[1], c.k[2], cfg.eps,
           r1[0], r1[1], r1[2], r2 ? r2[0] : 0.f, r2 ? r2[1] : 0.f, r2 ? r2[2] : 0.f};
    e.k(nx_misc && cfg.D == 3072 ? "nx_wread" : "nc_wread").buf(0, S).buf(1, U0).buf(2, U1 ? U1 : U0).buf(3, w1).buf(4, Y1).buf(5, r2 ? w2 : w1).buf(6, r2 ? Y2 : Y1).args(7, a);
    e.groups(MTLSizeMake(T, 1, 1), MTLSizeMake(256, 1, 1));
  }
  void relu2(Enc& e, id<MTLBuffer> X, int n, int cols, bool rnd) {
    NcAct a{n, cols, cols, cfg.clamp};
    e.k(rnd ? "nc_relu2_r" : "nc_relu2_f").buf(0, X).args(1, a);
    e.threads(MTLSizeMake(cols, n, 1), MTLSizeMake(256, 1, 1));
  }

  // NC_GDP_BLK (lane pf082m): RS * 100 + TB, the blocked same-bits scan for prefill steps (0 = nc_gdp_scan)
  const int gdp_blk = [] {
    const int v = knob::i(KN::NC_GDP_BLK), rs = v / 100, tb = v % 100;
    if (v && !((rs == 1 || rs == 2 || rs == 4 || rs == 8) && tb == 8)) {
      fprintf(stderr, "nemochonk: NC_GDP_BLK=%d: want RS*100+8 with RS 1/2/4/8\n", v);
      exit(1);
    }
    return v;
  }();
  // The step's first sh_rows rows are sequences of up to 8 rows (decoding, or verifying drafts) on the one-kernel mixer;
  // prompt chunks behind them take the staged one. nsh, nlg: the sequences of each in stab (nsh counts the slots of
  // prompt chunks whose accepted drafts have to be replayed first).
  int sh_rows = 0, nsh = 0, nlg = 0;
  void gdp(Enc& e, const Layer& y, int T) {
    const int C = cfg.convC(), N = y.np, H = cfg.gH;
    lin(e, xn, y.Wp, P, T, N, cfg.D, false, 0, &y.qWp);
    NcGdp a{T, H, cfg.dk, cfg.dv, cfg.NH, N, C + H * cfg.dv, C + H * cfg.dv + H * cfg.NH, C, 1.f / std::sqrt((float)cfg.dk), cfg.eps,
            draft_rows, cfg.glo};
    if (nsh) {
      e.k("nx_gdp_draft").buf(0, P).buf(1, cst[y.gidx]).buf(2, y.convw).buf(3, y.alog).buf(4, y.dtb).buf(5, sst[y.gidx]).buf(6, y.onorm)
          .buf(7, go).args(8, a).buf(9, stab).buf(10, rtab).buf(11, draft_rows ? pend[y.gidx] : dummy).args(12, ring);
      e.groups(MTLSizeMake(H, nsh, 1), MTLSizeMake(256, 1, 1));
    }
    if (nlg) gdp_long(e, y, BufRef(P, (size_t)sh_rows * N * 2), BufRef(rtab, (size_t)sh_rows * 16), BufRef(stab, (size_t)nsh * 16),
                      BufRef(go, (size_t)sh_rows * H * cfg.dv * 2), T - sh_rows, nlg);
    lin(e, go, y.Wo, u0, T, cfg.D, H * cfg.dv, false, 0, &y.qWo);
  }
  void gdp_long(Enc& e, const Layer& y, BufRef P, BufRef rtab, BufRef stab, BufRef go, int T, int S) {
    const int C = cfg.convC(), N = y.np, H = cfg.gH;
    NcConv cv{T, C, N};
    e.k("nx_conv").buf(0, P).buf(1, cst[y.gidx]).buf(2, y.convw).buf(3, CV).args(4, cv).buf(5, rtab).args(6, ring);
    e.threads(MTLSizeMake(C, T, 1), MTLSizeMake(256, 1, 1));
    e.k("nx_conv_ring").buf(0, P).buf(1, cst[y.gidx]).args(2, cv).buf(3, stab).buf(4, rtab).args(5, ring);
    e.threads(MTLSizeMake(C, 4, S), MTLSizeMake(256, 1, 1));
    NcGdp a{T, H, cfg.dk, cfg.dv, cfg.NH, N, C + H * cfg.dv, C + H * cfg.dv + H * cfg.NH, C, 1.f / std::sqrt((float)cfg.dk), cfg.eps,
            0, cfg.glo};
    e.par().k("nc_gdp_prep").buf(0, CV).buf(1, P).buf(2, y.alog).buf(3, y.dtb).buf(4, Qn).buf(5, Kn).buf(6, Bt).buf(7, G).args(8, a);
    e.groups(MTLSizeMake(T, H, 1), MTLSizeMake(128, 1, 1));
    if (nx_gscan && T >= 32) {
      char nm[32];
      snprintf(nm, sizeof nm, "nx_gdp_scan_%d_%d", nx_gscan / 10, nx_gscan % 10);
      e.k(nm).buf(0, CV).buf(1, Qn).buf(2, Kn).buf(3, Bt).buf(4, G).buf(5, sst[y.gidx]).buf(6, O).args(7, a).buf(8, stab);
      e.groups(MTLSizeMake(H, S, nx_gscan / 10), MTLSizeMake(256 / (nx_gscan / 10), 1, 1));
    } else if (gdp_chunk && T >= 32 && cfg.NH == 3 && cfg.dk == 128 && cfg.dv == 64) {  // NC_GDP_CHUNK: a reorder
      const int tc = gdp_chunk / 10, rs = gdp_chunk % 10;
      char nm[48];
      snprintf(nm, sizeof nm, "nc_gdpc_prep_%d", tc);
      e.k(nm).buf(0, CV).buf(1, Qn).buf(2, Kn).buf(3, Bt).buf(4, G).args(5, a).buf(6, stab).buf(7, gcU).buf(8, gcW).buf(9, gcKd)
          .buf(10, gcP).buf(11, gcGe);
      e.groups(MTLSizeMake(H, (T + tc - 1) / tc, S), MTLSizeMake(256, 1, 1));
      snprintf(nm, sizeof nm, "nc_gdpc_scan_%d_%d", tc, rs);
      e.k(nm).buf(0, gcU).buf(1, gcW).buf(2, gcKd).buf(3, gcP).buf(4, gcGe).buf(5, Qn).buf(6, sst[y.gidx]).buf(7, O).args(8, a)
          .buf(9, stab);
      e.groups(MTLSizeMake(H, S, rs), MTLSizeMake(64 / rs * 4, 1, 1));
    } else if (gdp_blk && T >= 32 && cfg.NH == 3 && cfg.dk == 128 && cfg.dv == 64) {  // NC_GDP_BLK: same bits
      const int rs = gdp_blk / 100, tb = gdp_blk % 100;
      char nm[48];
      snprintf(nm, sizeof nm, "nc_gdp_scan_blk_%d_%d", rs, tb);
      e.k(nm).buf(0, CV).buf(1, Qn).buf(2, Kn).buf(3, Bt).buf(4, G).buf(5, sst[y.gidx]).buf(6, O).args(7, a).buf(8, stab);
      e.groups(MTLSizeMake(H, S, rs), MTLSizeMake(64 / rs * 4, 1, 1));
    } else {
      e.k("nc_gdp_scan").buf(0, CV).buf(1, Qn).buf(2, Kn).buf(3, Bt).buf(4, G).buf(5, sst[y.gidx]).buf(6, O).args(7, a).buf(8, stab).buf(9, dummy);
      e.groups(MTLSizeMake(H, S, 1), MTLSizeMake(256, 1, 1));
    }
    e.k("nc_gdp_out").buf(0, O).buf(1, P).buf(2, y.onorm).buf(3, go).args(4, a);
    e.groups(MTLSizeMake(T, H, 1), MTLSizeMake(cfg.dv, 1, 1));
  }
  // maxn: the most keys a row of the step has (its position + 1)
  BufRef draft_rt;  // set: a drafter pass has its own row table (the step's is already written)
  // a row's keys in chunks side by side (nc_att.metal), kAttRows rows at a time
  id<MTLBuffer> nx_atp;
  static constexpr int kAttRows = 256;
  bool nx_att_ok(int T) const { return nx && nx_att2 && T <= nx_att_max && cfg.H == 16 && cfg.Dh == 256; }
  void attn_chunks(Enc& e, const Layer& y, int T, int keys, bool sel) {
    const BufRef rtab = draft_rt.buf ? draft_rt : BufRef(this->rtab);
    const int C = (keys + 127) / 128;
    if (!nx_atp) nx_atp = bufb((size_t)kAttRows * 16 * (16 * 256 + 32) * 4);
    for (int r0 = 0; r0 < T; r0 += kAttRows) {
      const int n = std::min(kAttRows, T - r0);
      struct { int T, ctx, ldq, chunks, topk; float scale; } a{n, max_ctx, y.np, C, cfg.topk, 1.f / std::sqrt((float)cfg.Dh)};
      static const char* const nm[2][4] = {{"nx_att_part", "nx_att_part_q8", "nx_att_part_sel", "nx_att_part_sel_q8"},
                                           {"nx_att_nax", "nx_att_nax_q8", "nx_att_nax_sel", "nx_att_nax_sel_q8"}};
      e.k(nm[g.nax && nx_att_mu][(sel ? 2 : 0) + (kv8 ? 1 : 0)])
          .buf(0, BufRef(P, (size_t)r0 * y.np * 2)).buf(1, kc[y.aidx]).buf(2, vc[y.aidx]).buf(3, nx_atp).args(4, a)
          .buf(5, sel ? BufRef(ixidx, (size_t)r0 * cfg.topk * 4) : BufRef(dummy)).buf(6, sel ? BufRef(ixcnt, (size_t)r0 * 4) : BufRef(dummy))
          .buf(7, rtab.at((size_t)r0 * 16)).buf(8, ksc[y.aidx]).buf(9, vsc[y.aidx]).buf(12, kvblk);
      e.groups(MTLSizeMake(C, n, 1), MTLSizeMake(128, 1, 1));
      e.k("nx_att_join").buf(0, nx_atp).buf(1, BufRef(ao, (size_t)r0 * cfg.H * cfg.Dh * 2)).args(2, a);
      e.groups(MTLSizeMake(4, n, 1), MTLSizeMake(256, 1, 1));
    }
    lin(e, ao, y.Wo, u0, T, cfg.D, cfg.H * cfg.Dh, false, 0, &y.qWo);
  }
  void attn(Enc& e, const Layer& y, int T, int maxn) {
    const BufRef rtab = draft_rt.buf ? draft_rt : BufRef(this->rtab);
    const int N = y.np, Dh = cfg.Dh;
    lin(e, xn, y.Wp, P, T, N, cfg.D, false, 0, &y.qWp);
    id<MTLBuffer> k = kc[y.aidx], v = vc[y.aidx];
    NcKv kv{T, Dh, max_ctx, N, cfg.H * Dh, cfg.H * Dh + Dh};
    id<MTLBuffer> ks = ksc[y.aidx], vs = vsc[y.aidx];
    NcAttn a{T, cfg.H, Dh, max_ctx, N, 1.f / std::sqrt((float)Dh)};
    const auto store = [&] {
      e.k(kv8 ? "nc_kv_store_q8" : "nc_kv_store").buf(0, P).buf(1, k).buf(2, v).args(3, kv).buf(4, rtab).buf(5, ks).buf(6, vs).buf(12, kvblk);
      e.groups(MTLSizeMake(T, 1, 1), MTLSizeMake(Dh, 1, 1));
    };
    if (!dsa) store();
    if (dsa) {  // the indexer's keys for these rows (every step), then the selection when a row has > topk keys
      NcLn ln{T, cfg.D, cfg.D, 1e-6f};
      const int ixr = 128 + cfg.ixH;  // wk (128) + weights_proj (ixH)
      e.par();  // beside the projection: both read xn only
      lin(e, xn, y.ixkw, ixkwo, T, ixr, cfg.D);
      if (maxn > cfg.topk) {
        e.par().k("nc_layernorm").buf(0, xn).buf(1, y.ixqn_w).buf(2, y.ixqn_b).buf(3, ixln).args(4, ln);
        e.groups(MTLSizeMake(T, 1, 1), MTLSizeMake(256, 1, 1));
      }
      store();
      e.par();
      const int sw = score_w(maxn);
      if (T > rows_at(maxn)) { fprintf(stderr, "nemochonk: step too large for the indexer's scores (T %d, %d keys)\n", T, maxn); exit(1); }
      NcIx ix{T, cfg.ixH * 128, ixr, max_ctx, 1.f / std::sqrt(128.f) / std::sqrt((float)cfg.ixH), cfg.ixH, sw};
      e.k(ixq == 0 ? "nc_ix_k" : ixq == 1 ? "nc_ix_k_b16" : "nc_ix_k_q8").buf(0, ixkwo).buf(1, y.ixkn_w).buf(2, y.ixkn_b)
          .buf(3, ixk[y.aidx]).args(4, ix).buf(5, rtab).buf(6, ixs[y.aidx]).buf(12, kvblk);
      e.groups(MTLSizeMake(T, 1, 1), MTLSizeMake(128, 1, 1));
      if (maxn > cfg.topk) {
        e.par();
        lin(e, ixln, y.ixq, ixqo, T, cfg.ixH * 128, cfg.D, false, 0, &y.qixq);
        if (scan && scan->T == T && scan->on) {  // by entries (scan_rows)
          struct { int ldq, ldk; float wscale; int sw; } xs{ix.ldq, ix.ldk, ix.wscale, sw};
          if (scan->ng) {
            static const char* const sn[2][3] = {{"nx_ix_shared_r", "nx_ix_shared_r_b16", "nx_ix_shared_r_q8"}, {"", "nx_ix_shared_b16", "nx_ix_shared_q8"}};
            const bool op = scan->shared && nx_ixop && ixq;
            e.k(sn[op][ixq]).buf(0, ixqo).buf(1, ixkwo).buf(2, ixk[y.aidx])
                .buf(3, ixsc).args(4, xs).buf(5, rtab).buf(6, ixs[y.aidx]).buf(7, scan->grp).buf(8, scan->rows);
            e.groups(MTLSizeMake(scan->ng, 1, 1), MTLSizeMake(op ? 128 : 256, 1, 1));
          }
          if (scan->no) {
            if (scan->ng) e.par();
            e.k(ixq == 0 ? "nx_ix_own" : ixq == 1 ? "nx_ix_own_b16" : "nx_ix_own_q8").buf(0, ixqo).buf(1, ixkwo).buf(2, ixk[y.aidx])
                .buf(3, ixsc).args(4, xs).buf(5, rtab).buf(6, ixs[y.aidx]).buf(7, scan->own);
            e.groups(MTLSizeMake(scan->no, 1, 1), MTLSizeMake(256, 1, 1));
          }
          if (scan->mu) for (const auto& [t0, n, keys, slot] : scan->runs) {  // prompts on the matrix units: their rows share the keys
            if (n < kScanLong) continue;
            struct { int T, ldq, ldk, ctx; float wscale; int keys, sw, slot; } xa{n, ix.ldq, ix.ldk, ix.ctx, ix.wscale, keys, sw, slot};
            e.k(ixq == 0 ? "nx_ix_score" : ixq == 1 ? "nx_ix_score_b16" : "nx_ix_score_q8");
            e.buf(0, BufRef(ixqo, (size_t)t0 * ix.ldq * 2)).buf(1, BufRef(ixkwo, (size_t)t0 * ix.ldk * 2)).buf(2, ixk[y.aidx])
                .buf(3, BufRef(ixsc, (size_t)t0 * sw * 4)).args(4, xa).buf(5, rtab.at((size_t)t0 * 16)).buf(6, ixs[y.aidx]).buf(12, kvblk);
            e.groups(MTLSizeMake((keys + 127) / 128, (n + 3) / 4, 1), MTLSizeMake(128, 1, 1));
          }
        } else if (ix_tile && T > 1) {  // NC_IX_TILE: each key read once per 16 rows (same per-(row, key) code)
          e.k(ixq == 0 ? "nc_ix_score_t" : ixq == 1 ? "nc_ix_score_t_b16" : "nc_ix_score_t_q8").buf(0, ixqo).buf(1, ixkwo)
              .buf(2, ixk[y.aidx]).buf(3, ixsc).args(4, ix).buf(5, rtab).buf(6, ixs[y.aidx]).buf(12, kvblk);
          e.groups(MTLSizeMake((maxn + 7) / 8, (T + 15) / 16, 1), MTLSizeMake(256, 1, 1));
        } else {
          e.k(ixq == 0 ? "nc_ix_score" : ixq == 1 ? "nc_ix_score_b16" : "nc_ix_score_q8").buf(0, ixqo).buf(1, ixkwo)
              .buf(2, ixk[y.aidx]).buf(3, ixsc).args(4, ix).buf(5, rtab).buf(6, ixs[y.aidx]).buf(12, kvblk);
          e.groups(MTLSizeMake((maxn + 7) / 8, T, 1), MTLSizeMake(256, 1, 1));
        }
        NcSel sl{T, cfg.topk, sw, max_ctx};  // the picks come as cache rows
        e.k(nx && nx_small ? "nx_ix_topk" : ix_radix ? "nc_ix_topk_radix" : "nc_ix_topk").buf(0, ixsc).buf(1, ixidx).buf(2, ixcnt).args(3, sl).buf(4, rtab).buf(12, kvblk);
        e.groups(MTLSizeMake(T, 1, 1), MTLSizeMake(1024, 1, 1));
        const int tk = cfg.topk;
        // NC_SEL_HG (pf082m, same bits): HG heads a threadgroup, each selected K / V row loaded once for all of them
        static const int sel_hg = knob::i(KN::NC_SEL_HG);
        const int hg = (sel_hg == 2 || sel_hg == 4 || sel_hg == 8) && cfg.H % sel_hg == 0 ? sel_hg : 1;
        char sn[32];
        if (hg > 1) snprintf(sn, sizeof sn, "nc_attn_sel_hg%d%s", hg, kv8 ? "_q8" : "");
        else snprintf(sn, sizeof sn, "%s", kv8 ? "nc_attn_sel_q8" : "nc_attn_sel");
        if (nx_att_ok(T)) { attn_chunks(e, y, T, cfg.topk, true); return; }
        if (nx_att && hg == 4) snprintf(sn, sizeof sn, "%s", kv8 ? "nx_attn_sel_q8" : "nx_attn_sel");  // same bits
        e.k(sn).buf(0, P).buf(1, k).buf(2, v).buf(3, ao).args(4, a).buf(5, ixidx).buf(6, ixcnt)
            .args(7, tk).buf(8, rtab).buf(9, ks).buf(10, vs).buf(12, kvblk);
        e.groups(MTLSizeMake(T, cfg.H / hg, 1), MTLSizeMake(256, 1, 1));
        lin(e, ao, y.Wo, u0, T, cfg.D, cfg.H * Dh, false, 0, &y.qWo);
        return;
      }
    }
    if (nx_att_ok(T) && maxn <= 2048) { attn_chunks(e, y, T, maxn, false); return; }
    if (nx_att && cfg.H % 4 == 0) {  // nc_attn's bits, four heads a K / V read
      const int tk0 = 0;
      e.k(kv8 ? "nx_attn_q8" : "nx_attn").buf(0, P).buf(1, k).buf(2, v).buf(3, ao).args(4, a).buf(5, dummy).buf(6, dummy).args(7, tk0)
          .buf(8, rtab).buf(9, ks).buf(10, vs).buf(12, kvblk);
      e.groups(MTLSizeMake(T, cfg.H / 4, 1), MTLSizeMake(256, 1, 1));
      lin(e, ao, y.Wo, u0, T, cfg.D, cfg.H * Dh, false, 0, &y.qWo);
      return;
    }
    e.k(kv8 ? "nc_attn_q8" : "nc_attn").buf(0, P).buf(1, k).buf(2, v).buf(3, ao).args(4, a).buf(5, rtab).buf(6, ks).buf(7, vs).buf(12, kvblk);
    e.groups(MTLSizeMake(T, cfg.H, 1), MTLSizeMake(256, 1, 1));
    lin(e, ao, y.Wo, u0, T, cfg.D, cfg.H * Dh, false, 0, &y.qWo);
  }
  // Routed experts, grouped (default): each expert's MXFP4 weights read once for every (row, pick) pair that chose
  // it (DeepSeek's ds_xplan_par + ds_xqmv_mxfp4 from kernels/linear/mlx_fpq.metal: per pair the arithmetic of
  // mxfp4_gather_qmv line for line, so the outputs are bit-identical to the per-pair path). Steps of more than 102
  // rows run in chunks of <= 102 rows (1,020 pairs: the parallel planner's limit). NC_MOE_PERPAIR=1: the old path.
  const bool moe_grouped = !knob::present(KN::NC_MOE_PERPAIR);
  static constexpr int kXMR = 8, kChunkRows = 102;
  static size_t xplan_ints(int np) { return 1 + 2 * (size_t)np + (size_t)kXMR * np; }
  void xqmv(Enc& e, BufRef x, id<MTLBuffer> w, id<MTLBuffer> s, BufRef plan, BufRef y, int np, int xdiv, int N, int K, int mr) {
    struct { int K, N, xdiv, maxg; long wstr, sstr; } a{K, N, xdiv, np, (long)N * K * 4 / 32, (long)N * K / 32};
    const char* name = mr == 2 ? "ds_xqmv_mxfp4_m2" : mr == 4 ? "ds_xqmv_mxfp4_m4" : "ds_xqmv_mxfp4";
    e.k(name).buf(0, w).buf(1, s).buf(2, x).buf(3, plan).buf(4, y).args(5, a).buf(6, w).buf(7, s).buf(8, y);
    e.groups(MTLSizeMake(np, (N + 7) / 8, 1), MTLSizeMake(32, 2, 1));
  }
  // rows [0, Tg) grouped, rows [Tg, T) per pair (same bits either way: the per-pair arithmetic is identical). Grouping
  // wins for the decode / verify rows (one read of each expert for all its rows), per pair for prefill chunks (a
  // 512-row chunk: 1,125 tok/s per pair vs 814 grouped, 4k prompt).
  int moe_tg = 0;  // set per step: the rows of the leading sequences with <= kGroupRows rows each
  static constexpr int kGroupRows = 8;
  const int group_max = knob::i(KN::NC_GROUP_MAX);
  const bool ix_radix = knob::on(KN::NC_IX_RADIX);
  const bool ix_tile = knob::on(KN::NC_IX_TILE);  // the indexer scores tiled over 16 rows (same per-(row, key) code)  // the indexer top-k threshold by radix select (same keys)
  const int row_max = knob::i(KN::NC_ROW_MAX);  // 32-row tiles lost (B=32 418 -> 308)
  void experts_grouped(Enc& e, const Layer& y, int T) {
    const int K = cfg.K, Fe = cfg.Fe, Lat = cfg.Lat;
    const int Tg = std::min(T, moe_tg), R = T * K, Rg = Tg * K;
    if (Tg < T) {  // the prefill rows, per pair
      gqmv(e, lat, Lat, BufRef(lhs, (size_t)Rg * 4), BufRef(idx, (size_t)Rg * 4), y.e1w, y.e1s, BufRef(eh, (size_t)Rg * Fe * 2), R - Rg, Fe, Lat);
    }
    T = Tg;
    struct Ch { int r0, n, np, mr; size_t poff; };
    std::vector<Ch> ch;
    size_t poff = 0;
    for (int r0 = 0; r0 < T; r0 += kChunkRows) {
      const int n = std::min(kChunkRows, T - r0), np = n * K;
      ch.push_back({r0, n, np, n <= 2 ? 2 : n <= 4 ? 4 : kXMR, poff});
      poff += xplan_ints(np) * 4;
    }
    for (auto& c : ch) {
      const int maxg = c.np, cap = c.mr;
      if (c.n == 1) {  // one row: the trivial plan (each of its K experts a group of one)
        e.k("nc_plan1").buf(0, BufRef(idx, (size_t)c.r0 * K * 4)).buf(1, BufRef(xplan, c.poff)).args(2, K);
        e.threads(MTLSizeMake(K, 1, 1), MTLSizeMake(32, 1, 1));
      } else {
        e.k("ds_xplan_par").buf(0, BufRef(idx, (size_t)c.r0 * K * 4)).buf(1, BufRef(xplan, c.poff)).args(2, c.np).args(3, maxg).args(4, cap);
        e.groups(MTLSizeMake(1, 1, 1), MTLSizeMake(1024, 1, 1));
      }
      xqmv(e, BufRef(lat, (size_t)c.r0 * Lat * 2), y.e1w, y.e1s, BufRef(xplan, c.poff), BufRef(eh, (size_t)c.r0 * K * Fe * 2), c.np, K, Fe, Lat, c.mr);
    }
    relu2(e, eh, R, Fe, true);
    for (auto& c : ch)
      xqmv(e, BufRef(eh, (size_t)c.r0 * K * Fe * 2), y.e2w, y.e2s, BufRef(xplan, c.poff), BufRef(ye, (size_t)c.r0 * K * Lat * 2), c.np, 1, Lat, Fe, c.mr);
    if (Tg * K < R)
      gqmv(e, eh, Fe, BufRef(iota, (size_t)Rg * 4), BufRef(idx, (size_t)Rg * 4), y.e2w, y.e2s, BufRef(ye, (size_t)Rg * Lat * 2), R - Rg, Lat, Fe);
  }
  // Steps of >= NC_SORT_MIN rows (default 17: prefill chunks, decode batches of 17+): the pairs sorted by expert and MLX's
  // NAX gather_qmm over the checkpoint's MXFP4 experts (each expert's weights read once per tile of its rows; tensor
  // units). D16: the same f32-accumulated products in another order than the per-pair GEMV (KL-gated, not same bits).
  const int sort_min = knob::i(KN::NC_SORT_MIN);  // 17: B=32 decode at 8k 400 -> 463 tok/s vs 33
  bool sorted_step = false;
  bool mtp_shortcut = true;
  const bool sort_nax = knob::on(KN::NC_SORT_NAX);
  void gather_mm(Enc& e, BufRef A, id<MTLBuffer> w, id<MTLBuffer> s, id<MTLBuffer> C, int R, int N, int K) {
    const int E = cfg.E;
    char name[160];
    if (!sort_nax) {  // MLX's simdgroup-matrix gather_qmm_rhs (16 x 32 x 32 tiles, 1 x 2 simdgroups)
      const int bm = 16;
      snprintf(name, sizeof name, "mxfp4_gather_qmm_rhs_nt_bfloat16_t_gs_32_b_4_bm_16_bn_32_bk_32_wm_1_wn_2");
      e.k(g.pso_fc(name, {{200, false}, {201, N % 32 == 0}, {202, K % 32 == 0}}))
          .buf(0, A).buf(1, w).buf(2, s).buf(3, dummy).buf(4, moffs).buf(5, C).args(6, R).args(7, N).args(8, K).args(9, E);
      e.groups(MTLSizeMake((N + 31) / 32, std::min(R, (R + bm - 1) / bm + E - 1), 1), MTLSizeMake(32, 2, 1));
      return;
    }
    const int bm = R / cfg.E >= 16 ? 64 : 32;
    snprintf(name, sizeof name, "mxfp4_gather_qmm_rhs_nax_nt_bfloat16_t_gs_32_b_4_bm_%d_bn_64_bk_64_wm_2_wn_2", bm);
    e.k(g.pso_fc(name, {{200, false}, {201, N % 64 == 0}, {202, K % 64 == 0}}))
        .buf(0, A).buf(1, w).buf(2, s).buf(3, dummy).buf(4, moffs).buf(5, C).args(6, R).args(7, N).args(8, K).args(9, E);
    e.groups(MTLSizeMake((N + 63) / 64, std::min(R, (R + bm - 1) / bm + E - 1), 1), MTLSizeMake(32, 2, 2));
  }
  void experts_sorted(Enc& e, const Layer& y, int T) {
    const int R = T * cfg.K, Lat = cfg.Lat, Fe = cfg.Fe;
    struct { int R, E; } sa{R, cfg.E};
    e.k("moe_sort").buf(0, idx).buf(1, moffs).buf(2, mperm).buf(3, minv).args(4, sa);
    e.groups(MTLSizeMake(1, 1, 1), MTLSizeMake(1024, 1, 1));
    struct { int K, div; } ga{Lat, cfg.K};
    e.k("moe_gather").buf(0, lat).buf(1, mperm).buf(2, mxs).args(3, ga);
    e.threads(MTLSizeMake(Lat, R, 1), MTLSizeMake(256, 1, 1));
    gather_mm(e, BufRef(mxs), y.e1w, y.e1s, eh, R, Fe, Lat);   // sorted rows
    relu2(e, eh, R, Fe, true);
    gather_mm(e, BufRef(eh), y.e2w, y.e2s, ye, R, Lat, Fe);    // sorted rows; nc_moe_comb reads them through inv
  }
  // tests (nc_test moecheck): the first MoE layer's routed experts for T random latent rows and random picks, per pair
  // vs sorted; returns the max |diff| of eh (pre-activation) and of ye, both in pair order
  std::pair<float, float> moe_check(int T) {
    const Layer* y = nullptr;
    for (auto& l : Ls) if (l.b.ffn == 'E') { y = &l; break; }
    const int R = T * cfg.K, Lat = cfg.Lat, Fe = cfg.Fe;
    std::mt19937 rng(1);
    uint16_t* lp = (uint16_t*)lat.contents;
    for (int i = 0; i < T * Lat; i++) { float f = std::uniform_real_distribution<float>(-1, 1)(rng); uint32_t u; memcpy(&u, &f, 4); lp[i] = u >> 16; }
    int* ip = (int*)idx.contents;
    for (int t = 0; t < T; t++) for (int j = 0; j < cfg.K; j++) ip[t * cfg.K + j] = (t * 37 + j * 101) % cfg.E;
    std::vector<uint16_t> eh1(R * (size_t)Fe), ye1(R * (size_t)Lat);
    auto run = [&](bool srt) {
      @autoreleasepool {
        id<MTLCommandBuffer> cb = [g.queue commandBuffer];
        Enc e(g, cb);
        if (!srt) {
          gqmv(e, lat, Lat, lhs, idx, y->e1w, y->e1s, eh, R, Fe, Lat);
          gqmv(e, eh, Fe, iota, idx, y->e2w, y->e2s, ye, R, Lat, Fe);
        } else {
          struct { int R, E; } sa{R, cfg.E};
          e.k("moe_sort").buf(0, idx).buf(1, moffs).buf(2, mperm).buf(3, minv).args(4, sa);
          e.groups(MTLSizeMake(1, 1, 1), MTLSizeMake(1024, 1, 1));
          struct { int K, div; } ga{Lat, cfg.K};
          e.k("moe_gather").buf(0, lat).buf(1, mperm).buf(2, mxs).args(3, ga);
          e.threads(MTLSizeMake(Lat, R, 1), MTLSizeMake(256, 1, 1));
          gather_mm(e, BufRef(mxs), y->e1w, y->e1s, eh, R, Fe, Lat);
          gather_mm(e, BufRef(eh), y->e2w, y->e2s, ye, R, Lat, Fe);
        }
        e.end(); [cb commit]; [cb waitUntilCompleted];
      }
    };
    run(false);
    memcpy(eh1.data(), eh.contents, eh1.size() * 2);
    memcpy(ye1.data(), ye.contents, ye1.size() * 2);
    // NOTE: per-pair ye came from per-pair eh; the sorted ye from sorted eh (same eh values, permuted)
    run(true);
    const int* inv = (const int*)minv.contents;
    float d1 = 0, d2 = 0;
    for (int r = 0; r < R; r++) {
      const int q = inv[r];
      for (int n = 0; n < Fe; n++) d1 = std::max(d1, std::fabs(bf2f(eh1[(size_t)r * Fe + n]) - bf2f(((uint16_t*)eh.contents)[(size_t)q * Fe + n])));
      for (int n = 0; n < Lat; n++) d2 = std::max(d2, std::fabs(bf2f(ye1[(size_t)r * Lat + n]) - bf2f(((uint16_t*)ye.contents)[(size_t)q * Lat + n])));
    }
    const int* off = (const int*)moffs.contents;
    fprintf(stderr, "moe_check T=%d: offsets[0..3] %d %d %d %d, inv[0..3] %d %d %d %d\n", T, off[0], off[1], off[2], off[3], inv[0], inv[1], inv[2], inv[3]);
    return {d1, d2};
  }
  void moe(Enc& e, const Layer& y, int T) {
    const int R = T * cfg.K;
    const bool xroute = nx && T <= nx_exp_max;
    lin(e, sc, y.gate, rl, T, cfg.E, cfg.D, true);
    if (xroute) { e.par(); lin(e, sc, y.down, lat, T, cfg.Lat, cfg.D, false, 0, &y.qdown); }
    NcRoute ra{T, cfg.E, cfg.K, cfg.rscale, cfg.bias_logit ? 1 : 0};
    const bool top = nx_misc && cfg.K == 10 && cfg.E == 512;
    e.k(!top ? "nc_topk" : nx_small ? "nx_topk1" : "nx_topk").buf(0, rl).buf(1, y.rbias).buf(2, idx).buf(3, wt).args(4, ra);
    e.groups(MTLSizeMake(T, 1, 1), MTLSizeMake(top && nx_small ? 32 : cfg.E, 1, 1));
    if (!xroute) lin(e, sc, y.down, lat, T, cfg.Lat, cfg.D, false, 0, &y.qdown);
    const bool pairs = xroute && T <= nx_pair_max;
    sorted_step = !pairs && (xroute || (g.nax && T >= sort_min));
    const bool sums = nx_small && nx_cols && cfg.K == 10 && cfg.Lat == 768 && cfg.Fe == 4096;
    if (xroute && !pairs && sums && T <= nx_sum_max) { experts_nx(e, y, T, true); return; }
    if (pairs && sums) {
      struct { int R, K; float clamp; } xa{R, cfg.K, cfg.clamp};
      e.k(nx_w1b ? "nx_w1_bp" : "nx_w1_p").buf(0, y.e1w).buf(1, y.e1s).buf(2, lat).buf(3, idx).buf(4, eh).args(5, xa);
      e.groups(MTLSizeMake(64, R, 1), MTLSizeMake(256, 1, 1));
      half2_sum(e, y, T, false);
      return;
    }
    if (pairs) experts_pair(e, y, T);
    else if (xroute) experts_nx(e, y, T);
    else if (nx && nx_cols) { sorted_step = true; experts_prompt(e, y, T); }
    else if (sorted_step) experts_sorted(e, y, T);
    else if (moe_grouped) experts_grouped(e, y, T);
    else {
      gqmv(e, lat, cfg.Lat, lhs, idx, y.e1w, y.e1s, eh, R, cfg.Fe, cfg.Lat);
      relu2(e, eh, R, cfg.Fe, true);
      gqmv(e, eh, cfg.Fe, iota, idx, y.e2w, y.e2s, ye, R, cfg.Lat, cfg.Fe);
    }
    NcComb cb{T, cfg.Lat, cfg.K, cfg.eps};
    const int srt = sorted_step ? 1 : 0;
    if (pairs) e.k("nx_moe_comb").buf(0, nx_part).buf(1, wt).buf(2, y.lnorm).buf(3, lat2).args(4, cb).args(5, nx_seg);
    else e.k("nc_moe_comb").buf(0, ye).buf(1, wt).buf(2, y.lnorm).buf(3, lat2).args(4, cb).buf(5, minv).args(6, srt);
    e.groups(MTLSizeMake(T, 1, 1), MTLSizeMake(pairs ? 768 : 256, 1, 1));
    lin(e, lat2, y.up, u1, T, cfg.D, cfg.Lat, false, 0, &y.qup);
  }

  // A ragged step: sequences, each n rows of tokens at positions pos0.. in its slot (the caller keeps pos0 + n <=
  // max_ctx; every slot at most once). Logits (f32 [n_out][V]): each sequence's last `out` rows, in sequence order.
  // Returns the GPU time in seconds.
  // emb / eix (images): eix[i] >= 0 makes row i take row eix[i] of emb (bf16 [rows][D]) instead of its token's embedding
  // drafts: the sequence's last `drafts` rows are drafts; accept() says after the step how many of them stay
  // ksrc / kshared: the slot's first kshared positions are the same memory as slot ksrc's (KvPool), so one read of the indexer
  // keys can serve every sequence with that ksrc
  struct Seq { int slot, pos0, n; const int* tok; int out = 1; const uint16_t* emb = nullptr; const int* eix = nullptr; int drafts = 0; int ksrc = -1, kshared = 0; };
  double step(const std::vector<Seq>& seqs) {
    back(seqs.size(), [&](size_t i) { return std::pair<int, int>(seqs[i].slot, seqs[i].pos0 + seqs[i].n); });
    int T = 0, n_out = 0, maxn = 0;
    std::vector<int> rt, st, lg, orow;
    const bool one = draft_rows || (nx && nx_fuse);  // short sequences on nx_gdp_draft
    sh_rows = 0;
    bool lead = one && cfg.NH == 3 && cfg.dk == 128 && cfg.dv == 64;
    for (size_t si = 0; si < seqs.size(); si++) {
      const Seq& q = seqs[si];
      lead = lead && q.n <= 8;
      if (q.slot >= n_slots || q.pos0 + q.n > max_ctx || q.out > q.n || q.n < 1 || q.drafts > (lead ? std::min(draft_rows, q.n - 1) : 0)) {
        fprintf(stderr, "nemochonk: bad step sequence (slot %d, pos0 %d, n %d, drafts %d)\n", q.slot, q.pos0, q.n, q.drafts);
        exit(1);
      }
      int& np = npend[q.slot];
      if (lead) { st.insert(st.end(), {T, q.n, q.slot, np | (q.n - q.drafts) << 8}); sh_rows += q.n; }
      else {
        if (np) st.insert(st.end(), {0, 0, q.slot, np});
        lg.insert(lg.end(), {T - sh_rows, q.n, q.slot, 0});
      }
      np = q.drafts;
      for (int i = 0; i < q.n; i++) rt.insert(rt.end(), {q.slot, q.pos0 + i, i, (int)si});
      for (int i = q.n - q.out; i < q.n; i++) orow.push_back(T + i);
      memcpy((int*)toks.contents + T, q.tok, q.n * 4);
      for (int i = 0; i < q.n; i++) {
        const int k = q.eix ? q.eix[i] : -1;
        ((int*)imap.contents)[T + i] = k;
        if (k >= 0) memcpy((uint16_t*)imgb.contents + (size_t)(T + i) * cfg.D, q.emb + (size_t)k * cfg.D, cfg.D * 2);
      }
      T += q.n;
      maxn = std::max(maxn, q.pos0 + q.n);
    }
    n_out = (int)orow.size();
    const int S = (int)seqs.size();
    nsh = (int)st.size() / 4; nlg = (int)lg.size() / 4;
    st.insert(st.end(), lg.begin(), lg.end());
    if (!pool.on) {
      constexpr int B = KvPool::kPos;
      const int nb = max_ctx / B;
      auto same = [&](const Seq& q) { return q.ksrc < 0 ? 0 : std::min(q.kshared, q.pos0) / B; };
      if (!kin.empty() || std::any_of(seqs.begin(), seqs.end(), same)) {
        kin.resize(n_slots);
        for (const Seq& q : seqs) {
          auto& p = kin[q.slot];
          p.resize(nb);
          for (int i = 0; i < nb; i++) p[i] = (i < same(q) ? q.ksrc : q.slot) * nb + i;
        }
      }
    }
    scan_rows(scans[0], rt.data(), T);
    moe_tg = 0;
    for (const Seq& q : seqs) { if (q.n > kGroupRows) break; moe_tg += q.n; }
    // measured (quick64 4k, 2 runs): grouping wins for 1 row (+6%), loses at 4-32 decoders (-5%), so the default
    // groups steps whose grouped rows are <= NC_GROUP_MAX (2); same bits either way
    if (moe_tg > group_max) moe_tg = 0;
    if (T > max_tokens || n_out > max_out || S > max_seqs) {
      fprintf(stderr, "nemochonk: step too large (T %d, n_out %d, S %d)\n", T, n_out, S);
      exit(1);
    }
    memcpy(rtab.contents, rt.data(), rt.size() * 4);
    memcpy(stab.contents, st.data(), st.size() * 4);
    memcpy(otab.contents, orow.data(), orow.size() * 4);
    double t = 0;
    const bool ph = nx && nx_phase && T <= nx_exp_max;
    @autoreleasepool {
      // every buffer a step binds outlives it, so the command buffer need not retain them
      id<MTLCommandBuffer> cb = nx ? [g.queue commandBufferWithUnretainedReferences] : [g.queue commandBuffer], first = nil;
      Enc e(g, cb, ph);
      NcEmbed em{T, cfg.D};
      e.k("nc_embed").buf(0, embed).buf(1, toks).buf(2, this->S).args(3, em).buf(4, imap).buf(5, imgb);
      e.threads(MTLSizeMake(cfg.D, T, 1), MTLSizeMake(256, 1, 1));
      // reads and writes: block i's write is fused with the next reads (its FFN read, or block i+1's mixer and
      // shortcut reads, or the head's read) when NC_FUSE is on
      {
        const Layer& y0 = Ls[0];
        read(e, y0.ac.r, y0.anorm, xn, T);
        if (y0.b.ffn == 'E') read(e, y0.sr, y0.snorm, sc, T);
      }
      for (size_t li = 0; li < Ls.size(); li++) {
        const Layer& y = Ls[li];
        const bool moe_l = y.b.ffn == 'E';
        if (nx && li == 1 && !Enc::prof && dbg_stop < 0) {  // the GPU starts on the first block while the rest is encoded
          e.end();
          [cb commit];
          first = cb;
          cb = [g.queue commandBufferWithUnretainedReferences];
          e.restart(cb);
        }
        // side by side: the routed experts read the shortcut taken at the block's start, so their chain needs nothing of
        // the mixer or the shared expert until the block's last write
        const bool zip = ph && moe_l && dbg_stop < 0;
        const bool solo = ph && !zip && y.b.mixer != 'M' && dbg_stop < 0;  // an attention block alone: its par()s take effect
        if (zip || solo) e.rec = &nx_ca;
        if (y.b.mixer == 'M') gdp(e, y, T);
        else attn(e, y, T, maxn);
        // the reads after a write: this block's FFN read, else the next block's mixer (+ shortcut) reads, else the head
        auto next_reads = [&](const Conn& c, id<MTLBuffer> U0, id<MTLBuffer> U1) {
          if (li + 1 < Ls.size()) {
            const Layer& z = Ls[li + 1];
            if (z.b.ffn == 'E') write_read(e, c, U0, U1, T, z.ac.r, z.anorm, xn, z.sr, z.snorm, sc);
            else write_read(e, c, U0, U1, T, z.ac.r, z.anorm, xn);
          } else write_read(e, c, U0, U1, T, fr, fnorm_w, fin);
        };
        if (!y.b.ffn) {
          next_reads(y.ac, u0, nil);
          if (solo) { e.rec = nullptr; e.zip({&nx_ca}); }
          continue;
        }
        write_read(e, y.ac, u0, nil, T, y.fc.r, y.fnorm, fn);
        if (zip) e.rec = &nx_cb;
        if (moe_l) moe(e, y, T);  // routed -> u1
        if (zip) e.rec = &nx_ca;
        if ((int)li == dbg_stop) break;  // nx_bench: leave this layer's routing and activations in the scratch buffers
        ffn_up(e, fn, y, T);
        lin(e, ffh, y.W2, u0, T, cfg.D, y.f1, false, 0, &y.qW2);
        if (zip) { e.rec = nullptr; e.zip({&nx_ca, &nx_cb}); }
        if (solo) { e.rec = nullptr; e.zip({&nx_ca}); }
        next_reads(y.fc, u0, moe_l ? u1 : nil);
      }
      if (n_out) {
        const int D = cfg.D;
        e.k("nc_gather_rows").buf(0, fin).buf(1, otab).buf(2, fout).args(3, D);
        e.threads(MTLSizeMake(D, n_out, 1), MTLSizeMake(256, 1, 1));
        head_rows(e, fout, logits, n_out, cfg.V);
      }
      e.end();
      [cb commit];
      wait(cb);
      if (first.error) { fprintf(stderr, "nemochonk: GPU error: %s\n", first.error.localizedDescription.UTF8String); exit(1); }
      if (cb.error) { fprintf(stderr, "nemochonk: GPU error: %s\n", cb.error.localizedDescription.UTF8String); exit(1); }
      t = cb.GPUEndTime - (first ? first : cb).GPUStartTime;
    }
    scan = nullptr;  // it was for this step's rows
    return t;
  }
  // KV_POOL: memory for the rows [0, npos) of every (slot, npos) = f(i), i < n. The caller made room (pool.ensure) or has a budget to spare
  template <class F> void back(size_t n, F&& f) {
    if (!pool.on) return;
    for (size_t i = 0; i < n; i++) {
      const std::pair<int, int> x = f(i);
      if (!pool.ensure(x.first, x.second)) { fprintf(stderr, "nemochonk: out of KV memory (slot %d, %d positions)\n", x.first, x.second); exit(1); }
    }
    pool.flush();
  }
  // one sequence: T tokens at pos0 in slot, logits for the last n_out rows
  double step(int slot, const int* tok, int pos0, int T, int n_out, const uint16_t* emb = nullptr, const int* eix = nullptr) {
    return step({Seq{slot, pos0, T, tok, n_out, emb, eix}});
  }
  const float* logit_rows() const { return (const float*)logits.contents; }

  // slot state: zero (a new sequence) / copy (prefix snapshots)
  void zero_slot(int s) {
    const size_t cb = (size_t)ring * cfg.convC() * 2, ssz = (size_t)cfg.gH * cfg.dv * cfg.dk * 4;
    npend[s] = 0;
    for (int i = 0; i < nG; i++) {
      memset((char*)cst[i].contents + (size_t)s * cb, 0, cb);
      memset((char*)sst[i].contents + (size_t)s * ssz, 0, ssz);
    }
  }
  // ---- NC_W8 (`fast`): MXFP8 copies of the bf16 linears (see Q8)
  const int w8 = knob::i(KN::NC_W8);
  static uint8_t e4m3(float v) {  // round to nearest even, saturating at 448 (e4m3fn)
    static std::vector<float> pos = [] { std::vector<float> t(127); for (int b = 0; b < 127; b++) {
      const int ex = b >> 3, m = b & 7; t[b] = ex == 0 ? m / 8.f * std::ldexp(1.f, -6) : (1 + m / 8.f) * std::ldexp(1.f, ex - 7); } return t; }();
    const uint8_t sgn = v < 0 ? 0x80 : 0;
    float a = std::fabs(v);
    if (!(a < 448.f)) return sgn | 0x7E;
    int lo = int(std::upper_bound(pos.begin(), pos.end(), a) - pos.begin()) - 1;  // pos[lo] <= a < pos[lo + 1]
    if (lo < 0) return sgn;
    if (lo >= 126) return sgn | 126;
    const float d0 = a - pos[lo], d1 = pos[lo + 1] - a;
    const int b = d0 < d1 ? lo : d1 < d0 ? lo + 1 : ((lo & 1) == 0 ? lo : lo + 1);
    return sgn | (uint8_t)b;
  }
  // W bf16 [N][K] (device buffer) -> Q8; qs: the checkpoint's f32 scales [N][K / 32] (powers of two), or computed
  Q8 make_q8(id<MTLBuffer> W, int N, int K, const std::vector<float>* qs) {
    if (qs && qs->empty()) qs = nullptr;  // no checkpoint scales: computed per 1x32 block
    Q8 q;
    q.w = bufb((size_t)N * K);
    q.s = bufb((size_t)N * K / 32);
    const uint16_t* w = (const uint16_t*)W.contents;
    uint8_t* qw = (uint8_t*)q.w.contents;
    uint8_t* sw = (uint8_t*)q.s.contents;
    const int G = K / 32;
    auto job = [&](int n0, int n1) {
      for (int n = n0; n < n1; n++)
        for (int gi = 0; gi < G; gi++) {
          const uint16_t* r = w + (size_t)n * K + gi * 32;
          float sc;
          if (qs) sc = (*qs)[(size_t)n * G + gi];
          else {
            float am = 0;
            for (int j = 0; j < 32; j++) am = std::max(am, std::fabs(bf2f(r[j])));
            sc = am > 0 ? std::ldexp(1.f, (int)std::ceil(std::log2(am / 448.f))) : 1.f;
          }
          int ex = 0;
          const float fr = std::frexp(sc, &ex);  // sc = fr * 2^ex, fr = 0.5 for a power of two
          if (fr != 0.5f) { fprintf(stderr, "nemochonk: NC_W8: a block scale is not a power of two\n"); exit(1); }
          sw[(size_t)n * G + gi] = (uint8_t)(127 + ex - 1);
          for (int j = 0; j < 32; j++) qw[(size_t)n * K + gi * 32 + j] = e4m3(bf2f(r[j]) / sc);
        }
    };
    std::vector<std::thread> th;
    const int nt = 16;
    for (int i = 0; i < nt; i++) th.emplace_back(job, (int)((long)N * i / nt), (int)((long)N * (i + 1) / nt));
    for (auto& t : th) t.join();
    weight_bytes += (size_t)N * K + (size_t)N * K / 32;
    return q;
  }
  std::vector<float> qscales(const Tensors& ts, const std::vector<std::string>& names) {
    std::vector<float> v;
    for (auto& n : names) {
      const std::string k = n.substr(0, n.size() - std::string("weight").size()) + "qscale_weight";
      if (!ts.has(k)) return {};  // no checkpoint scales (Flash: plain bf16 linears): computed scales
      auto x = ts.f32(k);
      v.insert(v.end(), x.begin(), x.end());
    }
    return v;
  }
  void quant_w8(const Tensors& ts) {
    if (!w8) return;
    const int D = cfg.D;
    auto both = [&](Layer& y, const std::string& M, const std::string& F) {
      if (y.b.mixer == '*') {
        auto s1 = qscales(ts, {M + "attention.wq.weight", M + "attention.wk.weight", M + "attention.wv.weight"});
        y.qWp = make_q8(y.Wp, y.np, D, &s1);
        auto s2 = qscales(ts, {M + "attention.wo.weight"});
        y.qWo = make_q8(y.Wo, D, cfg.H * cfg.Dh, &s2);
        auto s3 = qscales(ts, {M + "attention.indexer.wq_b.weight"});
        y.qixq = make_q8(y.ixq, cfg.ixH * 128, D, s3.empty() ? nullptr : &s3);
      } else if (w8 >= 2) {
        y.qWp = make_q8(y.Wp, y.np, D, nullptr);
        y.qWo = make_q8(y.Wo, D, cfg.gH * cfg.dv, nullptr);
      }
      if (y.b.ffn == '-') {
        auto a = qscales(ts, {F + "ffn.ffn.w1.weight"}), b = qscales(ts, {F + "ffn.ffn.w2.weight"});
        y.qW1 = make_q8(y.W1, y.f1, D, &a);
        y.qW2 = make_q8(y.W2, D, y.f1, &b);
      } else if (y.b.ffn == 'E') {
        auto a = qscales(ts, {F + "shared_experts.w1.weight"}), b = qscales(ts, {F + "shared_experts.w2.weight"});
        y.qW1 = make_q8(y.W1, y.f1, D, &a);
        y.qW2 = make_q8(y.W2, D, y.f1, &b);
        if (w8 >= 2) { y.qdown = make_q8(y.down, cfg.Lat, D, nullptr); y.qup = make_q8(y.up, D, cfg.Lat, nullptr); }
      }
    };
    for (Layer& y : Ls) both(y, "layers." + std::to_string(y.b.mi) + ".", "layers." + std::to_string(y.b.fi) + ".");
    if (has_mtp) both(mtp, "mtp_layers.0.", "mtp_layers.0.");
    fprintf(stderr, "nemochonk: NC_W8=%d: MXFP8 copies made (%.1f GiB of weights in all)\n", w8, weight_bytes / 1073741824.0);
  }

  // ---- MTP drafter
  void load_mtp(const Tensors& ts) {
    const std::string M = "mtp_layers.0.";
    if (!ts.has(M + "attention.wq.weight")) { fprintf(stderr, "nemochonk: no MTP head in the checkpoint\n"); exit(1); }
    Layer& y = mtp;
    y.b = {'*', 'E', -1, -1};
    y.aidx = nA;
    y.anorm = load(ts, {M + "attention_norm.weight"});
    size_t r = 0;
    y.Wp = load(ts, {M + "attention.wq.weight", M + "attention.wk.weight", M + "attention.wv.weight"}, &r);
    y.np = (int)r;
    y.Wo = load(ts, {M + "attention.wo.weight"});
    const std::string I = M + "attention.indexer.";
    y.ixqn_w = load(ts, {I + "q_input_norm.weight"});
    y.ixqn_b = load(ts, {I + "q_input_norm.bias"});
    y.ixq = load(ts, {I + "wq_b.weight"});
    y.ixkw = load(ts, {I + "wk.weight", I + "weights_proj.weight"});
    y.ixkn_w = load(ts, {I + "k_norm.weight"});
    y.ixkn_b = load(ts, {I + "k_norm.bias"});
    y.fnorm = load(ts, {M + "ffn_norm.weight"});
    mtp_shortcut = ts.has(M + "shortcut_moe_pre_norm.weight");  // Flash: none (the router reads the FFN norm)
    if (mtp_shortcut) y.snorm = load(ts, {M + "shortcut_moe_pre_norm.weight"});
    y.gate = load(ts, {M + "gate.weight"});
    y.rbias = loadf(ts, M + "router_biases");
    y.down = load(ts, {M + "routed_expert_down_proj.weight"});
    y.up = load(ts, {M + "routed_expert_up_proj.weight"});
    y.lnorm = load(ts, {M + "routed_expert_norm.weight"});
    y.W1 = load(ts, {M + "shared_experts.w1.weight"});
    y.W2 = load(ts, {M + "shared_experts.w2.weight"});
    y.f1 = (int)ts.info(M + "shared_experts.w1.weight").shape[0];
    auto stack = [&](const char* w, const char* suffix) {
      std::vector<std::string> n;
      for (int e = 0; e < cfg.E; e++) n.push_back(M + "experts." + std::to_string(e) + "." + w + ".weight" + suffix);
      return n;
    };
    y.e1w = load(ts, stack("w1", "")); y.e1s = load(ts, stack("w1", "_scale"));
    y.e2w = load(ts, stack("w2", "")); y.e2s = load(ts, stack("w2", "_scale"));
    mtp_lin = load(ts, {"mtp_linear.weight"});
    mtp_ne = load(ts, {"mtp_norm_e.weight"});
    mtp_nh = load(ts, {"mtp_norm_h.weight"});
    mtp_nf = load(ts, {"mtp_norm.weight"});
    has_mtp = true;
    const size_t T = max_tokens, D = cfg.D;
    mcat = bufb(T * 2 * D * 2); mres = bufb(T * D * 2); mh = bufb(T * D * 2); dlog = bufb((size_t)n_slots * cfg.V * 4);
    mhin = bufb(T * D * 2);
    fprintf(stderr, "nemochonk: MTP head loaded (%.1f GiB of weights in all)\n", weight_bytes / 1073741824.0);
  }
  // ---- a cheap head for drafts (kernels/model/nc_head.metal): one bit a weight ranks the vocabulary, the real rows
  // re-score the best of each bucket. `rows`: the most drafts one pass picks
  id<MTLBuffer> hc_code, hc_scale, hc_q, hc_id, hc_sc;
  static constexpr int kHcGroups = 256, kHcWords = 96;
  bool hc_ready() const { return hc_code != nil; }
  void hc_build(int rows) {
    if (cfg.D != 3072 || cfg.V % (32 * kHcGroups)) return;
    hc_code = bufb((size_t)cfg.V * kHcWords * 4); hc_scale = bufb((size_t)cfg.V * 4);
    hc_q = bufb((size_t)rows * (3 * kHcWords + 1) * 4);
    hc_id = bufb((size_t)rows * kHcGroups * 4 * 4); hc_sc = bufb((size_t)rows * kHcGroups * 4 * 4);
    @autoreleasepool {
      id<MTLBuffer> mean = [g.dev newBufferWithLength:(size_t)cfg.D * 4 options:MTLResourceStorageModeShared];
      id<MTLCommandBuffer> cb = [g.queue commandBuffer];
      Enc e(g, cb);
      e.k("nx_hc_mean").buf(0, head).buf(1, mean).args(2, cfg.V);
      e.threads(MTLSizeMake(cfg.D, 1, 1), MTLSizeMake(32, 1, 1));
      e.k("nx_hc_build").buf(0, head).buf(1, mean).buf(2, hc_code).buf(3, hc_scale);
      e.groups(MTLSizeMake(cfg.V, 1, 1), MTLSizeMake(96, 1, 1));
      e.end(); [cb commit]; [cb waitUntilCompleted];
      if (cb.error) { fprintf(stderr, "nemochonk: GPU error (draft head): %s\n", cb.error.localizedDescription.UTF8String); exit(1); }
      fprintf(stderr, "nemochonk: one-bit draft head built in %.0f ms (GPU)\n", (cb.GPUEndTime - cb.GPUStartTime) * 1e3);
    }
  }
  // the drafts for hidden states H [m][D]: token ids (int) and their probabilities among the candidates (float)
  void draft_pick_1b(Enc& e, BufRef H, int m, BufRef tok, BufRef conf, int keep = 0) {
    struct { int n, V, D, keep, blocks; } a{m, cfg.V, cfg.D, keep ? keep : m <= 8 ? 4 : 1, cfg.V / 32 / kHcGroups};
    const int nq = m <= 1 ? 1 : m <= 2 ? 2 : m <= 4 ? 4 : 8, C = kHcGroups * a.keep;
    const Blk* hb = !head && headb ? &blks.at((__bridge const void*)headb) : nullptr;  // the head only in blocks
    static const char* const nm[3][4] = {{"nx_hc_score_1_0", "nx_hc_score_2_0", "nx_hc_score_4_0", "nx_hc_score_8_0"},
                                         {"nx_hc_score_1_1", "nx_hc_score_2_1", "nx_hc_score_4_1", "nx_hc_score_8_1"},
                                         {"nx_hc_score_1_3", "nx_hc_score_2_3", "nx_hc_score_4_3", "nx_hc_score_8_3"}};
    e.k("nx_hc_query").buf(0, H).buf(1, hc_q);
    e.groups(MTLSizeMake(m, 1, 1), MTLSizeMake(96, 1, 1));
    e.k(nm[!hb ? 0 : hb->fmt == 1 ? 1 : 2][nq == 1 ? 0 : nq == 2 ? 1 : nq == 4 ? 2 : 3]).buf(0, hc_code).buf(1, hc_scale).buf(2, hc_q).buf(3, H)
        .buf(4, hb ? headb : head).buf(5, hc_id).buf(6, hc_sc).args(7, a).buf(8, hb ? hb->s : dummy);
    e.groups(MTLSizeMake(kHcGroups, (m + nq - 1) / nq, 1), MTLSizeMake(64, 1, 1));
    e.k("nx_hc_pick").buf(0, hc_sc).buf(1, hc_id).buf(2, tok).buf(3, conf).args(4, C);
    e.groups(MTLSizeMake(m, 1, 1), MTLSizeMake(256, 1, 1));
  }
  // f32 logits [n][N] of the rows A over the first N tokens: one weight read for all rows above 8 (4 / 8 rows a read under)
  void head_rows(Enc& e, BufRef A, id<MTLBuffer> C, int n, int N) {
    if (headb && N == cfg.V) { blk_mm(e, A, headb, C, n, N, cfg.D, 1); return; }
    if (nx && n > 8) { nx_mm(e, A, head, C, n, N, cfg.D, true); return; }
    NcMv p{n, N, cfg.D, cfg.D, N};
    const int R = n <= 4 ? 4 : 8;
    e.k(R == 4 ? "nc_mv16_m2" : "nc_mv16_r8_m2").buf(0, A).buf(1, head).buf(2, C).args(3, p);
    e.groups(MTLSizeMake((n + R - 1) / R, (N + 7) / 8, 1), MTLSizeMake(256, 1, 1));
  }
  // one drafter pass over n rows: rtab (slot, position), tok, H (their hiddens) -> mh, and the drafter's K / V / indexer keys.
  // The layer's input (mres, bf16) and what the attention and the FFN add to it are summed where they are normalised.
  void draft_pass(Enc& e, int n, int maxn, BufRef tok, BufRef H) {
    const int D = cfg.D, tg = moe_tg;
    const Layer& y = mtp;
    moe_tg = n <= kGroupRows ? n : 0;
    struct { int D, terms, outs; float eps; } a{D, 1, 2, cfg.eps};
    auto norm = [&](int terms, id<MTLBuffer> w1, id<MTLBuffer> Y1, id<MTLBuffer> w2 = nil, id<MTLBuffer> Y2 = nil) {
      a.terms = terms; a.outs = w2 ? 2 : 1;
      e.k("nx_dr_norm").buf(0, mres).buf(1, u0).buf(2, mcat).buf(3, u1).buf(4, w1).buf(5, Y1).buf(6, w2 ? w2 : w1).buf(7, w2 ? Y2 : Y1).args(8, a);
      e.groups(MTLSizeMake(n, 1, 1), MTLSizeMake(256, 1, 1));
    };
    e.k("nx_dr_in").buf(0, embed).buf(1, H).buf(2, mtp_ne).buf(3, mtp_nh).buf(4, tok).buf(5, mcat).args(6, a);
    e.groups(MTLSizeMake(n, 1, 1), MTLSizeMake(256, 1, 1));
    lin(e, mcat, mtp_lin, mres, n, D, 2 * D);
    if (mtp_shortcut) norm(1, y.anorm, xn, y.snorm, sc);
    else norm(1, y.anorm, xn);
    // as in step(): the routed experts read the layer's input, so they run beside the attention and the shared expert
    const bool zip = e.conc && mtp_shortcut;
    if (zip) e.rec = &nx_ca;
    attn(e, y, n, maxn);  // -> u0
    if (mtp_shortcut) norm(2, y.fnorm, fn);
    else norm(2, y.fnorm, fn, y.fnorm, sc);  // Flash: the router and latent read the FFN norm (llama.cpp build_mtp)
    if (zip) e.rec = &nx_cb;
    moe(e, y, n);  // routed -> u1
    if (zip) e.rec = &nx_ca;
    ffn_up(e, fn, y, n);
    lin(e, ffh, y.W2, mcat, n, D, y.f1, false, 0, &y.qW2);
    if (zip) { e.rec = nullptr; e.zip({&nx_ca, &nx_cb}); }
    norm(4, mtp_nf, mh);
    moe_tg = tg;
  }
  // the drafter's pick for each of the m hiddens H (bf16 [m][D]): token id (int) and its softmax probability (f32)
  void draft_pick(Enc& e, BufRef H, int m, BufRef tok, BufRef conf) {
    if (hc_ready() && m <= nx_hc_max) { draft_pick_1b(e, H, m, tok, conf); return; }
    head_rows(e, H, dlog, m, dvocab);
    e.k("nx_argmax").buf(0, dlog).buf(1, tok).args(2, dvocab).buf(3, conf);
    e.groups(MTLSizeMake(m, 1, 1), MTLSizeMake(1024, 1, 1));
  }

  // Wait for a command buffer. A blocked thread wakes 0.1-0.2 ms after the GPU is done (NX_SPIN=0), which a round pays once or
  // twice; the last stretch is polled instead.
  const bool nx_spin = nx_env("NX_SPIN", 1);
  void wait(id<MTLCommandBuffer> cb) {
    if (nx_spin) while (cb.status < MTLCommandBufferStatusCompleted) __builtin_arm_yield();
    [cb waitUntilCompleted];
  }
  // ---- drafting for a round
  // missed: rows of the target that the drafter's cache lacks, in order: {slot, position, the token at position + 1} and where
  // the row's hidden is: in fin (the last step's rows), or in hold, when a step without drafts would have written over it. The
  // drafter reads all of them when it next runs, so its cache has no gaps however the load moves.
  struct Miss { int slot, pos, tok, src; };  // src >= 0: row of fin; < 0: row ~src of hold
  std::vector<Miss> missed;
  int nhold = 0;  // rows used in hold
  static constexpr int kHold = 1024;
  id<MTLBuffer> hold, dtok, dconf;           // hiddens put aside; the picks [depth][rank] (int) and their probabilities
  id<MTLBuffer> src_t, tok_t, new_t;         // tables of the first pass: hidden rows, tokens, the asks' newest rows
  id<MTLBuffer> row_t[kDraftMax];            // each pass's rows, as rtab
  int dvocab = 0;                            // the drafter picks among the first dvocab tokens
  std::vector<int> rank;                     // ask -> its place among the asks, deepest first
  void alloc_drafts() {
    for (int i = 0; i < nG; i++) pend.push_back(bufb((size_t)n_slots * cfg.gH * draft_rows * kPend * 4));
    hold = bufb((size_t)kHold * cfg.D * 2);
    src_t = bufb((size_t)max_tokens * 4); tok_t = bufb((size_t)max_tokens * 4); new_t = bufb((size_t)n_slots * 4);
    dtok = bufb((size_t)draft_rows * n_slots * 4); dconf = bufb((size_t)draft_rows * n_slots * 4);
    for (int d = 0; d < draft_rows; d++) row_t[d] = bufb((size_t)(d ? n_slots : max_tokens) * 16);
    dvocab = cfg.V;
    if (nx_hc_max > 0) hc_build(std::min(n_slots, nx_hc_max));
    if (hc_ready() && headb && dvocab == cfg.V && blks.at((__bridge const void*)headb).fmt != 2) {  // every reader of the head has the blocks
      weight_bytes -= head.length;
      g.release(head);
      head = nil;
    }
  }
  // after a step: its row `row` stays, and is at pos in slot, with token tok after it
  void miss(int slot, int pos, int tok, int row) {
    if (draft_rows) missed.push_back({slot, pos, tok >= cfg.V ? 10 : tok, row});  // image rows: the [IMG] embedding
  }
  // the slot goes to a request that keeps only its first `len` rows
  void forget(int slot, int len) {
    missed.erase(std::remove_if(missed.begin(), missed.end(), [&](const Miss& m) { return m.slot == slot && m.pos >= len; }), missed.end());
  }
  // The slot keeps its first npos positions only: their memory, and the drafter's rows still to read (they would be written to
  // places that have no memory any more, so both go together).
  void cut(int slot, int npos) { forget(slot, npos); if (pool.on) pool.trim(slot, npos); }
  // Slot dst (cut to 0) gets the first npos positions of slot src; the recurrent state is the caller's. False: out of memory
  bool share_rows(int src, int dst, int npos) {
    for (auto& m : missed) if (m.slot == src && m.pos < npos) { draft({}); break; }  // the drafter's rows too
    return pool.share(src, dst, npos);
  }
  // drafts for the rows after position pos start from the row before it, the one that holds the newest token
  bool can_draft(int slot, int pos) const {
    for (size_t i = missed.size(); i-- > 0;) if (missed[i].slot == slot) return missed[i].pos == pos - 1;
    return false;
  }
  struct Ask { int slot, depth; };  // up to `depth` drafts for the request in `slot`, after its newest token
  int pick(int ask, int d) const { return ((const int*)dtok.contents)[d * n_slots + rank[ask]]; }
  float prob(int ask, int d) const { return ((const float*)dconf.contents)[d * n_slots + rank[ask]]; }
  // The drafter reads the missed rows and drafts for every ask, one pass a depth; the picks stay on the GPU, so all passes are
  // one submission. Returns its GPU time.
  double draft(const std::vector<Ask>& ask) {
    std::vector<int> ord(ask.size()), newest(n_slots, -1);
    for (size_t i = 0; i < ord.size(); i++) ord[i] = (int)i;
    std::stable_sort(ord.begin(), ord.end(), [&](int a, int b) { return ask[a].depth > ask[b].depth; });
    rank.resize(ask.size());
    for (size_t i = 0; i < ord.size(); i++) rank[ord[i]] = (int)i;
    const int n = (int)missed.size(), D = cfg.D;
    int nh = 0, maxn = 0;  // rows in hold: they come first
    for (int i = 0; i < n; i++) {
      const Miss& m = missed[i];
      ((int*)src_t.contents)[i] = m.src < 0 ? ~m.src : m.src;
      ((int*)tok_t.contents)[i] = m.tok;
      const int row[4] = {m.slot, m.pos, i, 0};
      memcpy((int*)row_t[0].contents + 4 * i, row, 16);
      nh += m.src < 0;
      maxn = std::max(maxn, m.pos + 1);
      newest[m.slot] = i;
    }
    back(ask.size(), [&](size_t i) { return std::pair<int, int>(ask[i].slot, missed[newest[ask[i].slot]].pos + ask[i].depth); });
    double t = 0;
    @autoreleasepool {
      id<MTLCommandBuffer> cb = [g.queue commandBuffer], first = nil;
      Enc e(g, cb, nx && nx_phase && n <= nx_exp_max);
      if (nh) gather(e, hold, src_t, mhin, nh);
      if (n > nh) gather(e, fin, BufRef(src_t, (size_t)nh * 4), BufRef(mhin, (size_t)nh * D * 2), n - nh);
      draft_rt = row_t[0];
      scan_rows(scans[1], (const int*)row_t[0].contents, n);
      draft_pass(e, n, maxn, tok_t, mhin);
      int m = (int)ask.size();  // asks that want another draft
      for (int i = 0; i < m; i++) ((int*)new_t.contents)[i] = newest[ask[ord[i]].slot];
      if (m) gather(e, mh, new_t, fout, m);
      BufRef H = fout;  // the newest hidden of each of them
      for (int d = 0; m; d++) {
        const BufRef tok(dtok, (size_t)d * n_slots * 4);
        draft_pick(e, H, m, tok, BufRef(dconf, (size_t)d * n_slots * 4));
        while (m && ask[ord[m - 1]].depth == d + 1) m--;
        if (!m) break;
        if (!first && !e.prof) {  // the GPU starts on the first pass while the others are encoded
          e.end();
          [cb commit];
          first = cb;
          cb = [g.queue commandBuffer];
          e.restart(cb);
        }
        maxn = 0;
        for (int i = 0; i < m; i++) {
          const Miss& w = missed[newest[ask[ord[i]].slot]];
          const int row[4] = {w.slot, w.pos + d + 1, i, 0};
          memcpy((int*)row_t[d + 1].contents + 4 * i, row, 16);
          maxn = std::max(maxn, row[1] + 1);
        }
        draft_rt = row_t[d + 1];
        scan_rows(scans[d + 2], (const int*)row_t[d + 1].contents, m);
        draft_pass(e, m, maxn, tok, H);
        H = mh;
      }
      draft_rt = BufRef();
      e.end();
      [cb commit];
      wait(cb);
      for (id<MTLCommandBuffer> c : {first, cb})
        if (c.error) { fprintf(stderr, "nemochonk: GPU error (draft): %s\n", c.error.localizedDescription.UTF8String); exit(1); }
      t = cb.GPUEndTime - (first ? first : cb).GPUStartTime;
    }
    missed.clear();
    nhold = 0;
    scan = nullptr;
    return t;
  }
  // The next step, of T rows and up to `wide` positions, goes without drafts: the hiddens it would write over are put aside, or
  // read now when they and its own rows would no longer fit one drafter pass.
  void no_draft(int T, int wide = 0) {
    if (missed.empty()) { nhold = 0; return; }
    const int fresh = (int)std::count_if(missed.begin(), missed.end(), [](const Miss& m) { return m.src >= 0; });
    for (const Miss& m : missed) wide = std::max(wide, m.pos + 1);
    if (nhold + fresh > kHold || nhold + fresh + T > rows_at(wide)) { draft({}); return; }  // rows in hold count, also when none is fresh
    if (!fresh) return;
    int n = 0;
    for (auto& m : missed) if (m.src >= 0) { ((int*)src_t.contents)[n] = m.src; m.src = ~(nhold + n++); }
    @autoreleasepool {
      id<MTLCommandBuffer> cb = [g.queue commandBuffer];
      Enc e(g, cb);
      gather(e, fin, src_t, BufRef(hold, (size_t)nhold * cfg.D * 2), n);
      e.end();
      [cb commit];  // the step that follows waits for it
    }
    nhold += n;
  }
  void gather(Enc& e, id<MTLBuffer> X, BufRef rows, BufRef Y, int n) {
    e.k("nc_gather_rows").buf(0, X).buf(1, rows).buf(2, Y).args(3, cfg.D);
    e.threads(MTLSizeMake(cfg.D, n, 1), MTLSizeMake(256, 1, 1));
  }
  // the slot's last step keeps its first k drafts (all of them if this is not called): its next step replays those
  void accept(int slot, int k) { npend[slot] = std::min(npend[slot], k); }

  // a slot's recurrent state (GDP conv + delta states) to / from host memory: the prefix snapshot at a prompt's end
  // (K/V and indexer keys are position-indexed, so the rows before the snapshot stay valid)
  size_t state_bytes() const { return (size_t)nG * gdp_slot_bytes(); }  // 66 MiB
  void save_state(int s, std::vector<char>& out) const {
    const size_t cb = (size_t)ring * cfg.convC() * 2, sb = (size_t)cfg.gH * cfg.dv * cfg.dk * 4;
    if (npend[s]) { fprintf(stderr, "nemochonk: slot %d saved with drafts to replay\n", s); exit(1); }  // only prompt ends are saved
    out.resize(state_bytes());
    char* o = out.data();
    for (int i = 0; i < nG; i++) {
      memcpy(o, (char*)cst[i].contents + (size_t)s * cb, cb); o += cb;
      memcpy(o, (char*)sst[i].contents + (size_t)s * sb, sb); o += sb;
    }
  }
  void load_state(int s, const std::vector<char>& in) {
    const size_t cb = (size_t)ring * cfg.convC() * 2, sb = (size_t)cfg.gH * cfg.dv * cfg.dk * 4;
    npend[s] = 0;
    const char* o = in.data();
    for (int i = 0; i < nG; i++) {
      memcpy((char*)cst[i].contents + (size_t)s * cb, o, cb); o += cb;
      memcpy((char*)sst[i].contents + (size_t)s * sb, o, sb); o += sb;
    }
  }
  void copy_slot(int src, int dst, int n_pos) {  // GDP states and the first n_pos K/V rows
    const size_t cb = (size_t)ring * cfg.convC() * 2, ssz = (size_t)cfg.gH * cfg.dv * cfg.dk * 4;
    npend[dst] = npend[src];
    const size_t pb = (size_t)draft_rows * cfg.gH * kPend * 4;
    for (int i = 0; i < nG; i++) {
      if (npend[src]) memcpy((char*)pend[i].contents + dst * pb, (char*)pend[i].contents + src * pb, pb);
      memcpy((char*)cst[i].contents + (size_t)dst * cb, (char*)cst[i].contents + (size_t)src * cb, cb);
      memcpy((char*)sst[i].contents + (size_t)dst * ssz, (char*)sst[i].contents + (size_t)src * ssz, ssz);
    }
    if (pool.on) {
      cut(dst, 0);
      if (!share_rows(src, dst, n_pos)) { fprintf(stderr, "nemochonk: out of KV memory (copy_slot)\n"); exit(1); }
      pool.flush();
      return;
    }
    for (const auto& c : pool.caches)  // no pool: a slot's rows are in order, from slot x max_ctx
      memcpy((char*)c.buf.contents + (size_t)dst * max_ctx * c.row, (char*)c.buf.contents + (size_t)src * max_ctx * c.row, (size_t)n_pos * c.row);
  }
};

}  // namespace nc
