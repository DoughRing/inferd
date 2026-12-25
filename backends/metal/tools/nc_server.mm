// nc_server: Mistral NemoChonk behind inferd's engine socket protocol (the subset frontend/serve.py uses, through
// srv::serve as ink_server does), lane nemochonk, 17 Dec 2026. Continuous batching: one ragged step per round with
// every decoding request's next token plus prefill chunks up to prefill_rows rows. Prefix resume when a prompt extends a free slot's fed tokens (the GDP
// states cannot rewind, so only an exact prefix of what the slot holds counts).
//   nc_server <model_dir> <socket> [max_running=4] [max_ctx=2048] [prefill_rows=512] [mtp_depth=0]
// max_ctx above 2048 turns on the DSA indexer (top-2048 keys per row).
#include <array>
#include <atomic>
#include <thread>
#include <unistd.h>
#include <chrono>
#include <deque>
#include <fstream>
#include <functional>
#include <map>
#include <mach/mach.h>
#include <random>
#include <sstream>
#include <sys/socket.h>
#include <sys/un.h>
#include "../src/core/copydraft.h"
#include "../src/core/logits_proc.h"
#include "../src/core/sampling.h"
#include "../src/core/srv_proto.h"
#include "../src/core/server_loop.h"
#include "../src/models/nemochonk/draft_policy.h"
#include "../src/models/nemochonk/model.h"

static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
static int nx_env(const char* n, int d) { const char* v = getenv(n); return v && *v ? atoi(v) : d; }
static const srv::Dialect kNc{"nc_server", false, false, true, 1, true, 256, true};

struct Req : srv::Stream {
  std::vector<int> fed;
  int slot = -1, next = -1;
  bool decoding = false;
  double t_arrive = 0, t_first = 0, t_pf = 0, t_ka = 0;
  int n_dec = 0;
  double t_dec = 0;
  std::vector<int> eix;  // images: eix[pos] = the embeds row of prompt position pos (-1: text); empty without images
  std::vector<int> hints;  // where to save the state on the way through the prompt, ascending: the leading system prompt's end
                           // (NC_SNAP_SYS) and the places where other prompts leave this one
  std::vector<int> ways;  // a long prompt: places on the way where its state is saved too, for a prompt that parts from it near the end
  std::vector<int> re;     // after a preemption: what the slot has to read again (the prompt and all but the newest token of the reply)
  const std::vector<int>& src() const { return re.empty() ? prompt : re; }
  long long lead = 0;      // waits for this request, which is reading the same text, to pass position lead_at (0: does not wait)
  int lead_at = 0;
  int cycles = 0, emitted = 0;  // MTP: rounds with drafts, tokens out of them; drafts tried and kept by depth; GPU seconds
  std::array<int, nc::Model::kDraftMax> reach{}, acc{};
  double t_draft = 0, t_verify = 0;
  CopyIndex copy;  // where the request's own 8-token runs last were (NX_COPY)
  int copy_rounds = 0, copy_tried = 0, copy_kept = 0;
};
// A slot's caches hold the tokens in held(): its request's rows so far or, idle, what the last request left there, its live
// recurrent state included (a next turn that continues it exactly goes on from that). pts: states saved on the way, by
// length: the end of the prompt (a template may re-render the reply), the end of a long system prompt, the end of a text that other
// prompts share. A request starts from the longest saved point that its prompt begins with. With NX_KV_GIB the slots share one
// budget of K/V memory: that point may be in any slot, busy ones too, its rows are shared, not copied, and the state is held
// once; without it, only an idle slot's own points count (inferd 0.8.2).
constexpr int kSnapMinRows = 17;  // the smallest chunk that may end at a saved point inside a prompt
using State = std::shared_ptr<std::vector<char>>;
struct Pt { int len; State st; bool many, way = false; };  // many: other prompts are expected to start from here; way: Req::ways
struct Slot {
  long long owner = -1;
  Req* req = nullptr;
  std::vector<int> toks;
  std::vector<Pt> pts;
  double used = 0;
  bool fresh = false;  // bound in this round: its copies and state are still queued
  const std::vector<int>& held() const { return req ? req->fed : toks; }
};
static int common(const std::vector<int>& a, const std::vector<int>& b) {  // length of the common start
  const int n = (int)std::min(a.size(), b.size());
  int i = 0;
  while (i + 256 <= n && !memcmp(a.data() + i, b.data() + i, 1024)) i += 256;
  while (i < n && a[i] == b[i]) i++;
  return i;
}

int main(int argc, char** argv) {
  knob::init(argc, argv, "nc_server");
  if (argc < 3) { fprintf(stderr, "usage: nc_server <model_dir> <socket> [max_running] [max_ctx] [prefill_rows]\n"); return 1; }
  const int max_running = argc > 3 ? atoi(argv[3]) : 4, max_ctx = argc > 4 ? atoi(argv[4]) : 2048;
  const int pf_rows = argc > 5 ? atoi(argv[5]) : 512;
  // NC_PF_IDLE (lane ncopt, 19 Dec): a round with no request decoding takes up to this many prefill rows (default 2048;
  // 0 = prefill_rows). Rows compute the same in any chunk size (Mac: sorted experts / row kernels per row; Spark: k_xmma
  // and the GEMMs per row), so this only changes how fast a prefill goes when nobody waits for a token: the routed
  // experts' weights are read once per step, so 4x the rows read them a quarter as often (Spark 8k: +43% with
  // NC_XMMA_MT=4). With decoders in the round the budget stays prefill_rows, so their tokens do not wait longer.
  // Auto (-1, lane pf082m): 8192 on Macs with 192 GB or more (Mac Studio class), where its ~5.7 GiB of scratch is noise
  // (Nano served +7-10%); 2048 elsewhere
  const int pf_req = knob::i(KN::NC_PF_IDLE);
  const int pf_idle = std::max(pf_rows, pf_req >= 0 ? pf_req : [NSProcessInfo processInfo].physicalMemory >= 192ull << 30 ? 8192 : 2048);
  // MTP drafting with the checkpoint's drafter, for up to NX_DRAFT_MAX decoding requests at once (more: rounds without
  // drafts; 0: never, the same kernels without drafts). mtp_depth switches it on; NX_DEPTH=1..7 fixes the drafts a request gets in a round, 0 (default): nc::DraftPolicy.
  const int mtp_k = argc > 6 ? atoi(argv[6]) : 0;
  if (mtp_k < 0 || mtp_k > nc::Model::kDraftMax) { fprintf(stderr, "nc_server: MTP depth 1..%d\n", nc::Model::kDraftMax); return 1; }
  const int nx_depth = std::min(std::max(nx_env("NX_DEPTH", 0), 0), nc::Model::kDraftMax), draft_max = std::max(nx_env("NX_DRAFT_MAX", 64), 0);
  const int max_depth = !mtp_k ? 0 : nx_depth ? nx_depth : max_running <= 256 ? nc::Model::kDraftMax : 3;  // a slot holds 12.5 MB at 7
  @autoreleasepool {
    NSString* exe = [[NSBundle mainBundle] executablePath];
    Gpu g(std::string([[exe stringByDeletingLastPathComponent] UTF8String]) + "/nemochonk.metallib");
    g.add_source(std::string([[exe stringByDeletingLastPathComponent] UTF8String]) + "/nc_kernels.metal");
    const double t0 = now();
    std::ifstream pf(std::string(argv[1]) + "/params.json");
    if (!pf) { fprintf(stderr, "nc_server: no params.json in %s\n", argv[1]); return 1; }
    std::stringstream ps; ps << pf.rdbuf();
    const json::Value params = json::parse(ps.str());
    int cap = (max_ctx + nc::KvPool::kPos - 1) / nc::KvPool::kPos * nc::KvPool::kPos;
    const int nslot = max_running;
    const int draft_seqs = std::min(max_running, draft_max);
    const int max_rows = std::max(max_running, std::min(256, draft_seqs * (max_depth + 1)));  // decode and draft rows of a step
    nc::Model m(g, argv[1], params, std::max(pf_idle, nx_env("NX_PF_CHUNK", 2048)) + max_rows, nslot, cap, max_rows, max_depth);
    if (mtp_k) {
      if (const int v = nx_env("NX_DRAFT_VOCAB", 0); v > 0) m.dvocab = std::min(v, m.cfg.V);
      fprintf(stderr, "nc_server: MTP drafter on for up to %d decoding requests, up to %d drafts each (greedy and sampled requests)\n", draft_seqs, max_depth);
    }
    fprintf(stderr, "nc_server: loaded %.1f GiB in %.0f s; %d slots x %d tokens, %d prefill rows a step (%d with nothing decoding); %.1f GiB allocated (budget %.1f)%s\n",
            m.weight_bytes / 1073741824.0, now() - t0, nslot, cap, pf_rows, pf_idle, g.dev.currentAllocatedSize / 1073741824.0,
            g.dev.recommendedMaxWorkingSetSize / 1073741824.0, m.dsa ? "; DSA indexer on" : "");
    std::vector<Slot> slots(nslot);
    const bool fan = m.pool.on;  // slots share K/V memory
    if (fan) {
      const double t1 = now();
      m.pool.touch();
      cap = std::min(cap, m.pool.budget * nc::KvPool::kPos - 2 * nc::KvPool::kPos);
      fprintf(stderr, "nc_server: KV memory: %.1f GiB for all requests, taken in %.1f s; %d blocks of %d tokens (%.1f M tokens); %.0f MiB of state a slot\n",
              m.pool.budget * m.pool.block_bytes() / 1073741824.0, now() - t1, m.pool.budget, nc::KvPool::kPos, m.pool.budget * nc::KvPool::kPos / 1e6, m.state_bytes() / 1048576.0);
    }
    // NC_SNAP_SYS=N (lane nc-spark, 18 Dec; default 4096, 0 = off): a prompt whose leading system prompt (BOS, then
    // [SYSTEM_PROMPT]..[/SYSTEM_PROMPT] blocks) is >= N tokens gets a prefill chunk boundary and a state snapshot at its end,
    // so a later prompt with the same system prompt and a different question resumes there (a document pack's warm
    // ends in a "Ready?" turn no ask repeats). Prompts under N are split and computed as before.
    const int sys_min = knob::i(KN::NC_SNAP_SYS), way_min = nx_env("NX_WAY_MIN", 8192);  // 0: no points on the way
    // the prompt's end for a saved point: before a trailing [THINK][/THINK] (the front end's thinking-off suffix, which the next
    // turn's template does not repeat)
    auto prompt_end = [](const std::vector<int>& p) { const int P = (int)p.size(); return P >= 2 && p[P - 2] == 34 && p[P - 1] == 35 ? P - 2 : P; };
    auto sys_hint = [&](const std::vector<int>& p) {
      int q = !p.empty() && p[0] == 1 ? 1 : 0, h = 0;  // <s>
      while (q < (int)p.size() && p[q] == 17) {  // [SYSTEM_PROMPT]
        const auto it = std::find(p.begin() + q + 1, p.end(), 18);  // [/SYSTEM_PROMPT]
        if (it == p.end()) break;
        q = h = (int)(it - p.begin()) + 1;
      }
      return sys_min > 0 && h >= sys_min && h < prompt_end(p) ? h : 0;
    };
    // The chunk that ends at the system prompt's end must carry >= kSnapMinRows rows: a shorter one runs on the small-row
    // kernels (Mac: per-pair experts under 17 rows; Spark: GEMV <= 8, grouped experts under 16) where 0.8.0 computed those
    // rows in a larger chunk, a reorder that failed the 8k KV8 KL leg (18 Dec). Such a request gets no snapshot.
    auto stop_at = [](Req* r, int pos, int snap_at, int P, int budget) {
      auto& h = r->hints;
      auto& w = r->ways;
      while (!h.empty() && (h[0] <= pos || (h[0] - pos <= budget && h[0] - pos < kSnapMinRows))) h.erase(h.begin());
      const int next = !h.empty() ? h[0] : pos < snap_at ? snap_at : P;
      while (!w.empty() && (w[0] <= pos + 32 || std::abs(w[0] - next) < 32)) w.erase(w.begin());
      return !w.empty() ? std::min(w[0], next) : next;
    };
    // ---- saved states: 32-50 MiB each, at most NX_STATES of them. First to go: the places on the way through long prompts, then a
    // conversation's earlier prompt ends, which its next turn does not need (the last one stays), then what idle slots hold, the
    // oldest first
    static int n_states = 0;
    const int max_states = std::max(nx_env("NX_STATES", std::max(128, nslot + 32)), 1), fan_min = std::max(nx_env("NX_FAN_MIN", 1024), 64), snap_min = fan ? nx_env("NX_SNAP_MIN", 512) : 0;
    auto new_state = [&](bool must, bool way = false) -> State {
      while (n_states >= max_states) {
        int old = -1, at = -1;
        for (int s = 0; s < nslot; s++)
          for (size_t i = 0; i < slots[s].pts.size(); i++)
            if (slots[s].pts[i].way) { if (old < 0 || slots[s].used < slots[old].used) { old = s; at = (int)i; } break; }
        if (old < 0 && way) return nullptr;
        for (int s = 0; s < nslot && at < 0; s++) {
          const auto& p = slots[s].pts;
          for (size_t i = 0; i + 1 < p.size(); i++)
            if (!p[i].many && (old < 0 || slots[s].used < slots[old].used)) { old = s; at = (int)i; break; }
        }
        if (old >= 0) { slots[old].pts.erase(slots[old].pts.begin() + at); continue; }
        for (int s = 0; s < nslot; s++) if (slots[s].owner == -1 && !slots[s].pts.empty() && (old < 0 || slots[s].used < slots[old].used)) old = s;
        if (old < 0 && must) break;
        if (old < 0) return nullptr;
        slots[old].pts.clear();
      }
      n_states++;
      return State(new std::vector<char>, [](std::vector<char>* p) { delete p; n_states--; });
    };
    auto save_point = [&](Req* r, bool many, bool way = false) {
      auto& pts = slots[r->slot].pts;
      const int len = (int)r->fed.size();
      if (!pts.empty() && pts.back().len >= len) return;
      // A batch job's own few tokens after a start that many share are cheap to read again; a conversation's next turn is not:
      // it would also read again what earlier turns added.
      if (!many && len - (pts.empty() ? 0 : pts.back().len) < (pts.empty() || pts.back().many ? snap_min : std::min(snap_min, 64))) return;
      State st = new_state(many, way);
      if (!st) return;
      m.save_state(r->slot, *st);
      pts.push_back({len, std::move(st), many, way});
    };
    // ---- which slot, and where to start
    struct Hit { int slot = -1, len = 0, pt = -1; };  // pt -1: the slot's live state
    auto begins = [](const std::vector<int>& p, const std::vector<int>& h, int n) { return (int)h.size() >= n && (int)p.size() > n && !memcmp(h.data(), p.data(), (size_t)n * 4); };
    auto find = [&](const std::vector<int>& p) {
      Hit b;
      for (int s = 0; s < nslot; s++) {
        const Slot& q = slots[s];
        if (q.fresh || (q.owner != -1 && !fan)) continue;
        const auto& h = q.held();
        if (q.owner == -1 && (int)h.size() > b.len && begins(p, h, (int)h.size())) b = {s, (int)h.size(), -1};
        for (size_t i = q.pts.size(); i-- > 0 && q.pts[i].len > b.len;)
          if (begins(p, h, q.pts[i].len)) { b = {s, q.pts[i].len, (int)i}; break; }
      }
      return b;
    };
    auto clear = [&](int s) { slots[s].toks.clear(); slots[s].pts.clear(); m.cut(s, 0); };
    auto oldest_idle = [&](int not_this, bool with_memory) {  // empty ones first
      int b = -1;
      for (int s = 0; s < nslot; s++) {
        if (slots[s].owner != -1 || s == not_this || (with_memory && m.pool.pt[s].empty())) continue;
        if (b < 0 || slots[s].toks.empty() > slots[b].toks.empty() || (slots[s].toks.empty() == slots[b].toks.empty() && slots[s].used < slots[b].used)) b = s;
      }
      return b;
    };
    // memory for the slot's first npos positions; idle slots give theirs up, the oldest first (not `keep`)
    auto room = [&](int s, int npos, int keep = -1) {
      while (!m.pool.ensure(s, npos)) {
        const int v = oldest_idle(keep, true);
        if (v < 0) return false;
        clear(v);
      }
      return true;
    };
    std::vector<std::pair<int, State>> loads;
    auto settle = [&] {  // the copies and states of the requests bound since the last round
      if (fan) m.pool.flush();
      fpick::par_rows(loads.size(), [&](size_t i) { m.load_state(loads[i].first, *loads[i].second); });
      loads.clear();
      for (Slot& q : slots) q.fresh = false;
    };
    // The request in slot r->slot starts at `hit`. False: no memory (nothing changed).
    auto bind = [&](Req* r, const Hit& hit) {
      const int d = r->slot;
      const auto& p = r->src();
      Slot& q = slots[d];
      if (hit.slot < 0) {
        clear(d);
        m.zero_slot(d);
        r->fed.clear();
      } else if (hit.slot == d) {  // where it is
        if (hit.pt >= 0) { loads.push_back({d, q.pts[hit.pt].st}); q.pts.resize(hit.pt + 1); }
        r->fed.assign(p.begin(), p.begin() + hit.len);
        m.cut(d, hit.len);
        if (fan) while (!m.pool.own(d, hit.len)) { const int v = oldest_idle(d, true); if (v < 0) return false; clear(v); }
      } else {
        clear(d);
        Slot& o = slots[hit.slot];
        int pt = hit.pt;
        if (pt < 0) {  // an idle slot's live state
          if (m.npend[hit.slot]) return false;
          State st = new_state(true);
          m.save_state(hit.slot, *st);
          pt = (int)o.pts.size();
          o.pts.push_back({hit.len, std::move(st), true});
        }
        if (hit.len % nc::KvPool::kPos) {  // the last block is copied: one block of its own
          while (m.pool.spare_blocks() < 1) { const int v = oldest_idle(hit.slot, true); if (v < 0) return false; clear(v); }
        }
        if (!m.share_rows(hit.slot, d, hit.len)) return false;
        loads.push_back({d, o.pts[pt].st});
        q.pts.assign(o.pts.begin(), o.pts.begin() + pt + 1);
        r->fed.assign(p.begin(), p.begin() + hit.len);
      }
      q.toks.clear();
      q.fresh = true;
      r->lead = 0;
      if (r->re.empty()) r->cached = hit.len;
      return true;
    };
    // Prompts that begin alike and arrive together: one reads the common text, the others wait and start from there. True: r
    // waits. Otherwise r reads the text itself and saves a point where the others left it, for the next ones.
    auto wait_for = [&](Req* r, int have) {
      if (!fan) return false;
      const auto& p = r->src();
      Req* who = nullptr;
      int at = 0, own = 0;
      auto hint = [](Req* q, int h) {  // a point at h or just before it, at least 32 rows from its neighbours
        for (int x : q->hints) if (x <= h && x > h - 32) return x;
        for (int x : q->hints) if (x > h && x < h + 32) h -= 32;
        q->hints.insert(std::upper_bound(q->hints.begin(), q->hints.end(), h), h);
        return h;
      };
      for (int s = 0; s < nslot; s++) {
        Req* q = slots[s].req;
        if (q && (q == r || q->lead || q->cancelled || q->ended)) continue;
        const bool reads = q && !q->decoding;
        const auto& t = reads ? q->src() : slots[s].held();
        if ((int)t.size() < have + fan_min) continue;
        const int c = std::min({common(t, p), (int)t.size() - 1, (int)p.size() - 1}) / 32 * 32;
        if (c < have + fan_min) continue;
        if (!reads || c < (int)q->fed.size() + 32) own = std::max(own, c);  // it is past that place
        else if (c > at) { who = q; at = c; }
      }
      if (own > at) hint(r, own);
      if (!who) return false;
      r->lead_at = hint(who, at);
      r->lead = who->id;
      return true;
    };
    // Prefill order (lane ncopt, 19 Dec; host only: a request's rows compute the same whatever else shares its step, and
    // one request alone is never reordered). 0.8.0 handed a round's prefill budget out in arrival order, so a short ask
    // resumed from a pack waited 11.6 s behind another client's 10.9k cold prefill (a production DGX Spark, 18 Dec). Now requests with at
    // most NC_PF_SHORT prompt tokens left go first, fewest left first (ties: arrival); longer ones follow in arrival
    // order. No starvation: while short requests take the budget, the oldest long request still gets NC_PF_FLOOR rows a
    // round (so it runs at >= NC_PF_FLOOR / prefill_rows of its FIFO speed, and at full speed again once the short ones
    // are through, each within NC_PF_SHORT / (prefill_rows - NC_PF_FLOOR) rounds). NC_PF_SHORT=0: arrival order (0.8.0).
    const int pf_short = knob::i(KN::NC_PF_SHORT), pf_floor = std::min(knob::i(KN::NC_PF_FLOOR), pf_rows);
    // chunk_n(seg, avail): rows to prefill now of a segment of seg rows (to the next snapshot point or the prompt's end)
    // with avail rows of budget. A budget above prefill_rows (NC_PF_IDLE) takes whole multiples of prefill_rows and
    // leaves the segment's last seg % prefill_rows rows for a chunk of their own, as prefill_rows-sized steps would: a
    // tail of under 17 rows runs on the small-row kernels (Mac per-pair experts, Spark row GEMV), so merging it into a
    // large chunk moved bits (Mac Studio served --ref, 19 Dec: a 1,039-token prompt, 512 + 512 + 15 vs 1,039). Rows in
    // chunks of >= 17 compute the same in any chunk size, so the bits equal 0.8.0's.
    // NX_FAST: any split will do, as long as no chunk is under 17 rows by choice; a prompt that fits is read in one step.
    auto chunk_n = [&](int seg, int avail) {
      int n = std::min(seg, avail);
      if (m.nx) return n < seg && seg - n < kSnapMinRows && n > 2 * kSnapMinRows ? n - kSnapMinRows : n;
      if (seg > pf_rows && n >= pf_rows) n -= n % pf_rows;
      return n;
    };
    // take_prefill(pre, budget, used, wide, add): pre = the prefilling requests in arrival order; the step already has `used` rows,
    // its longest sequence `wide` tokens (Model::rows_at); add(r, pos, n) for each chunk, in step order; returns the budget left.
    auto take_prefill = [&](const std::vector<Req*>& pre, int budget, int used, int wide, const std::function<void(Req*, int, int)>& add) {
      auto left = [](const Req* r) { return (int)r->src().size() - (int)r->fed.size(); };
      std::vector<Req*> ord, lg;
      for (Req* r : pre) (pf_short > 0 && left(r) <= pf_short ? ord : lg).push_back(r);
      // Fewest left first alone starves: with 128 agents some requests were overtaken for minutes by newer, slightly shorter ones
      // (25 Dec). So by deadline: the arrival plus NX_DUE_MS (5) a token left, at most a minute. 200 tokens fewer are worth a second in
      // the line, and nobody waits longer than a minute behind newer requests. (96 agents with mixed work, 3 minutes: 416 jobs
      // against 374 with 1 ms and no minimum for replies; a tool call 13 s against 20.)
      static const double due_ms = getenv("NX_DUE_MS") ? atof(getenv("NX_DUE_MS")) : 5;
      auto due = [&](const Req* r) { return r->t_arrive + std::min(due_ms * 1e-3 * left(r), 60.0); };
      std::stable_sort(ord.begin(), ord.end(), [&](const Req* a, const Req* b) { return due(a) < due(b); });
      // the oldest long prompt keeps a quarter of the chunk (0.8.x: 128 rows of its 512), or a busy batch would hold it up for an hour.
      // Far into a long context a step takes fewer rows (rows_at), whoever they belong to: the chunk is cut to what fits there
      if (!ord.empty() && !lg.empty()) budget = std::max(kSnapMinRows, std::min(budget, m.rows_at(std::min((int)lg[0]->src().size(), (int)lg[0]->fed.size() + budget / 4)) - used));
      const int reserve = !ord.empty() && !lg.empty() ? std::min(std::max(pf_floor, budget / 4), left(lg[0])) : 0;
      const size_t ns = ord.size();
      ord.insert(ord.end(), lg.begin(), lg.end());
      for (size_t i = 0; i < ord.size() && budget > 0; i++) {
        Req* r = ord[i];
        int avail = budget - (i < ns ? reserve : 0);
        if (avail <= 0) continue;
        const int P = (int)r->src().size(), snap_at = prompt_end(r->src());
        const int pos = (int)r->fed.size();
        if (const int fit = m.rows_at(std::max(wide, std::min(P, pos + avail))) - used; fit < avail) {  // far into a long context
          if (fit < kSnapMinRows) continue;
          avail = fit;
        }
        int n = chunk_n(stop_at(r, pos, snap_at, P, avail) - pos, avail);
        if (fan && !room(r->slot, pos + n)) continue;  // the replies come first; it reads on when memory frees up
        budget -= n; used += n; wide = std::max(wide, pos + n);
        add(r, pos, n);
      }
      return budget;
    };
    const int pf_chunk = std::max(nx_env("NX_PF_CHUNK", 2048), pf_rows);
    const bool pf_mix = nx_env("NX_MIX", 0);
    const int pf_many = std::max(nx_env("NX_PF_MANY", 8), 1), share_pow = std::max(nx_env("NX_SHARE_POW", 4), 0);
    const double dec_share = std::min(std::max(getenv("NX_DEC_SHARE") ? atof(getenv("NX_DEC_SHARE")) : 0.5, 0.0), 0.95);
    const double dec_min = std::min(std::max(getenv("NX_DEC_MIN") ? atof(getenv("NX_DEC_MIN")) : 0.25, 0.0), dec_share);
    nc::DraftPolicy policy(max_depth, max_rows);
    CopyPolicy copy_stats;  // how often copied drafts stay, by the length of the match
    const bool nx_copy = nx_env("NX_COPY", 1);
    double t_chunk = 0, t_replies = 0;  // the last prompt chunk's time with replies waiting, and the decode rounds' since
    // NC_HEAT=n (exact: no bits change): while requests are running, a second command queue keeps one small spinning
    // kernel (n iterations a dispatch) going, so the GPU's clock does not drop between light decode steps (measured
    // on the 512 GB Mac Studio: one-row decode 23.4 -> 17.7 ms GPU a token with n = 200000)
    const double ka_s = knob::i(KN::NC_KEEPALIVE_S);
    const int heat = knob::i(KN::NC_HEAT);  // default on (18 Dec: +26% one-row decode, +4.5% tok/J)
    std::atomic<double> heat_last{0.0};  // the last round's time: heat while a round ran in the last 50 ms
    if (heat > 0) {
      id<MTLCommandQueue> q2 = [g.dev newCommandQueue];
      id<MTLBuffer> hb = g.alloc(64 * 4);
      // looked up here: g's pipeline caches have no lock, and the first request's steps fill them while this thread runs
      // (that race ended the server on a first request, 24 Dec)
      id<MTLComputePipelineState> spin = g.pso("nc_spin");
      std::thread([&g, q2, hb, heat, spin, &heat_last] {
        for (;;) @autoreleasepool {
          if (now() - heat_last.load() > 0.05) { usleep(2000); continue; }
          id<MTLCommandBuffer> cb = [q2 commandBuffer];
          Enc e(g, cb);
          e.k(spin).buf(0, hb).args(1, heat);
          e.threads(MTLSizeMake(64, 1, 1), MTLSizeMake(64, 1, 1));
          e.end();
          [cb commit];
          [cb waitUntilCompleted];
        }
      }).detach();
      fprintf(stderr, "nc_server: NC_HEAT=%d: GPU kept busy while requests run\n", heat);
    }
    const int ls = srv::listen_unix(argv[2], 4, true, "nc_server: socket");  // owner-only (0600), as ds_server (run.sh checks the mode)
    if (ls < 0) return 1;
    fprintf(stderr, "nc_server: listening on %s\n", argv[2]);
    const int V = m.cfg.V;
    for (;;) {
      int fd = accept(ls, nullptr, nullptr);
      if (fd < 0) continue;
      const size_t max_out = (size_t)knob::strict(KN::INFERD_OUT_MIB) << 20;
      const double out_stall = knob::strictf(KN::INFERD_OUT_STALL_S);
      srv::Bounds bounds;
      bounds.name = "nc_server";
      {
        // an image token comes as a row of D bf16 numbers in base64 (8 KB), and a conversation sends all its images every turn: 80 MB,
        // the text's share at a 1M context, was full after five screenshots
        const long long mib = std::max(srv::default_line_mib(cap), srv::default_line_mib(std::min(cap, 131072), m.cfg.D * 8 / 3.0));
        bounds.max_line = (size_t)knob::strict(KN::INFERD_MAX_LINE_MIB, mib) << 20;
        bounds.max_inbox = (size_t)knob::strict(KN::INFERD_INBOX_MIB, std::max<long long>(512, 4 * mib)) << 20;
      }
      srv::Engine e;
      e.d = &kNc, e.name = "nc_server", e.V = V, e.cap = cap, e.reserve = 0, e.max_running = max_running;
      e.hidden = m.cfg.D, e.img_v = V;  // images: one bf16 row of D per prompt id in [V, V + 2^24) (frontend/vision.py)
      e.bounds = bounds;
      e.make = [] { return new Req; };
      e.destroy = [](srv::Stream* s) { delete static_cast<Req*>(s); };
      e.fed = [](const srv::Stream& s) { return (int)static_cast<const Req&>(s).fed.size(); };
      e.next = [](srv::Stream& s, int t) { static_cast<Req&>(s).next = t; };
      e.iter = [&](const std::function<void()>& body) { @autoreleasepool { body(); } };
      e.arrived = [&](srv::Stream& st) {
        Req* r = &static_cast<Req&>(st);
        r->t_arrive = now();
        if (const int h = sys_hint(r->prompt)) r->hints = {h};
        // Another question on the same long text parts from it near the end, but a state cannot be taken back a single token: without
        // a point before that place the whole text was read again (25 Dec: 346,000 tokens, 90 s, for each new question)
        for (int d : {262144, 65536, 8192, 1024}) if (const int at = prompt_end(r->prompt) - d; way_min > 0 && at >= way_min) r->ways.push_back(at);
        if (!r->embeds.empty()) {  // parse_gen checked one row per image id, in order
          int k = 0;
          for (int t : r->prompt) r->eix.push_back(t >= V ? k++ : -1);
        }
      };
      // K/V memory for the request and for what the running ones will still take (their prompts and up to NX_KV_RESERVE tokens
      // of reply), counting what idle slots hold as free. With nothing running it goes ahead.
      auto fits = [&](Req* r, int have) {
        using P = nc::KvPool;
        static const int reserve = std::max(nx_env("NX_KV_RESERVE", 1024), 1);
        auto want = [](const Req* q) { return P::blocks((int)q->src().size() + std::min(std::max(q->max_tokens - (int)q->gen.size(), 1), reserve)); };
        int need = want(r) - have / P::kPos, running = 0;
        std::vector<int> idle(m.pool.ref.size(), 0);
        for (int s = 0; s < nslot; s++) {
          if (Req* q = slots[s].req) { running++; need += std::max(0, want(q) - std::max((int)m.pool.pt[s].size(), q->lead ? q->lead_at / P::kPos : 0)); }
          else for (int b : m.pool.pt[s]) idle[b]++;
        }
        int got = m.pool.spare_blocks() - have / P::kPos;
        for (size_t b = 0; b < idle.size(); b++) got += idle[b] && idle[b] == m.pool.ref[b];
        return !running || need <= got;
      };
      e.admit = [&](srv::Stream& st, const srv::Tok&) {
        Req* r = &static_cast<Req&>(st);
        if (r->re.empty() && !r->gen.empty()) { r->re = r->prompt; r->re.insert(r->re.end(), r->gen.begin(), r->gen.end() - 1); if (!r->eix.empty()) r->eix.resize(r->re.size(), -1); }  // it was preempted
        const Hit hit = find(r->src());
        const bool waits = wait_for(r, hit.len);
        int s = -1;
        if (hit.slot >= 0 && slots[hit.slot].owner == -1 && !waits) {
          const Slot& q = slots[hit.slot];  // the conversation that slot holds goes on; a start that many share stays where it is
          if (!fan || hit.pt < 0 || (hit.pt + 1 == (int)q.pts.size() && !q.pts[hit.pt].many)) s = hit.slot;
        }
        if (s < 0) s = oldest_idle(fan ? hit.slot : -1, false);
        if (s < 0 && hit.slot >= 0 && slots[hit.slot].owner == -1) s = hit.slot;
        if (s < 0) return false;
        if (fan && !fits(r, waits ? r->lead_at : hit.len)) { r->lead = 0; return false; }
        r->slot = s;
        if (waits) clear(s);
        else if (!bind(r, s == hit.slot || fan ? hit : Hit{})) { r->slot = -1; return false; }
        slots[s].owner = r->id;
        slots[s].req = r;
        return true;
      };
      // One round, one step: every decoding request's next token (and its drafts), or prompt chunks.
      // Prompts and replies take turns: a chunk of up to NX_PF_CHUNK prompt rows, then decode rounds until they had NX_DEC_SHARE
      // of the time since that chunk began. In one step for both, every decoding request waits for 512 prompt rows per token
      // and prompts are read in small chunks (24 Dec, 9 decoding: 195 ms a step, 5 tok/s each, 2,600 prompt tok/s; apart, 22 ms a
      // decode step and 12,500 prompt tok/s). NX_MIX=1: the old way. A request alone, prompts alone and replies alone are
      // unaffected.
      // Drafts: the drafter runs first, then nc::DraftPolicy picks the drafts worth a row by their probabilities. Any request
      // drafts (greedy, sampled, with logits processing): verify row i is sampled with the request's own sampler and RNG as
      // plain decoding samples that position, and a draft stays while it equals the sampled token. So the reply is the plain
      // reply; for sampled requests this is speculative sampling with a one-hot draft.
      auto round = [&](std::vector<srv::Stream*>& streams, const srv::Tok& tok) {
        const double t0 = now();
        std::vector<Req*> dec, pre, who;
        for (srv::Stream* x : streams) {
          Req* r = static_cast<Req*>(x);
          if (r->cancelled || r->ended) continue;
          if (r->lead) {  // still waiting for another request to read the common text?
            Req* q = nullptr;
            for (Slot& t : slots) if (t.owner == r->lead) q = t.req;
            if (q && !q->decoding && !q->cancelled && (int)q->fed.size() < r->lead_at) continue;
            r->lead = 0;
            const Hit hit = find(r->src());
            if (wait_for(r, hit.len)) continue;
            if (!bind(r, hit)) bind(r, Hit{});
          }
          (r->decoding ? dec : pre).push_back(r);
        }
        settle();
        auto preempt = [&](Req* v) {
          fprintf(stderr, "nc_server: KV memory is used up: request %lld (%zu tokens) waits and starts again\n", v->id, v->fed.size());
          Slot& t = slots[v->slot];
          clear(v->slot);
          t.owner = -1; t.req = nullptr;
          v->slot = -1; v->decoding = false; v->fed.clear(); v->re.clear(); v->hints.clear();
          tok.requeue(*v);
        };
        // the replies' next rows: when the budget is used up, the newest request gives its memory back and starts again later
        for (size_t b = 0; fan && b < dec.size(); b++)
          while (!room(dec[b]->slot, std::min(cap, (int)dec[b]->fed.size() + 1 + max_depth))) {
            Req* v = nullptr;
            for (Slot& t : slots) if (t.req && !t.req->lead && !t.req->ended && (!v || t.req->t_arrive > v->t_arrive)) v = t.req;
            preempt(v);
            pre.erase(std::remove(pre.begin(), pre.end(), v), pre.end());
            const bool self = v == dec[b];
            const size_t at = std::find(dec.begin(), dec.end(), v) - dec.begin();
            if (at < dec.size()) { dec.erase(dec.begin() + at); if (at <= b) b--; }
            if (self) break;
          }
        const bool both = !dec.empty() && !pre.empty();
        // many prompts waiting: larger chunks (8,192 rows read 19% faster than 2,048: the experts are read once a chunk), and the
        // replies' share shrinks to their part of the requests. With an even share 128 agents with short prompts of their own had
        // 28 replies running and 100 prompts in line (25 Dec), and small decode steps cost more a token
        const int budget = !both ? pf_idle : pf_mix ? pf_rows : (int)pre.size() >= pf_many ? std::max(pf_idle, pf_chunk) : pf_chunk;
        // (at least dec_min: with 96 agents reading long texts of their own, replies had been left 4 tok/s each)
        const double share = std::max(dec_min, std::min(dec_share, std::pow((double)dec.size() / std::max<size_t>(dec.size() + pre.size(), 1), share_pow)));
        if (!both) t_chunk = t_replies = 0;
        else if (!pf_mix) (t_replies * (1 - share) >= t_chunk * share ? dec : pre).clear();
        const int B = (int)dec.size();
        int depth = !B || !mtp_k || B > draft_max ? 0 : nx_depth ? nx_depth : policy.passes(B);
#ifdef NX_TUNE  // tuning builds only: the depth from a file, so one start (and one prefill) measures several
        static int fixed = -1, calls = 0;
        if (const char* f = getenv("NX_DEPTH_FILE"); f && calls++ % 8 == 0) { std::ifstream in(f); if (!(in >> fixed)) fixed = -1; }
        if (B && fixed >= 0) depth = std::min(fixed, max_depth);
#endif
        // a request can use no more drafts than the context and max_tokens leave room for. When its last 8 or more tokens
        // occurred earlier in it, the tokens that followed there are its drafts, if those are worth more than the drafter's
        std::vector<int> lim(B, 0), match(B, 0), aid(B, -1);  // aid: request -> its ask
        std::vector<std::vector<int>> copy(B);
        std::vector<std::vector<float>> p(B);  // the drafts' probabilities
        std::vector<char> copied(B, 0);
        const bool may = mtp_k && B <= draft_max && !(B && policy.probe == B);  // the policy times a plain round now and then
        for (int b = 0; b < B && may; b++) lim[b] = std::min({max_depth, cap - (int)dec[b]->fed.size() - 1, dec[b]->max_tokens - (int)dec[b]->gen.size() - 1});
        if (may && nx_copy) {
          fpick::par_rows((size_t)B, [&](size_t b) {
            Req* r = dec[b];
            if (lim[b] < 1) return;
            r->fed.push_back(r->next);
            r->copy.ng = 8;
            r->copy.propose(r->fed, (int)r->fed.size() - 1, lim[b], copy[b], match[b]);
            r->fed.pop_back();
            // an image's rows have keys of their own (V and up): they are no tokens, so a copy ends before them
            copy[b].erase(std::find_if(copy[b].begin(), copy[b].end(), [&](int t) { return t >= V; }), copy[b].end());
          });
          for (int b = 0; b < B; b++) {
            const double q = copy_stats.succ[CopyPolicy::bucket(match[b])] / copy_stats.tried[CopyPolicy::bucket(match[b])];
            copied[b] = !copy[b].empty() && policy.copy_beats(q, (int)copy[b].size(), B, depth);
            if (copied[b]) p[b].assign(copy[b].size(), (float)q);
          }
        }
        std::vector<nc::Model::Ask> ask;
        int passes = 0;
        for (int b = 0; b < B; b++) {
          const int k = std::min(depth, lim[b]);
          if (k < 1 || copied[b] || !m.can_draft(dec[b]->slot, (int)dec[b]->fed.size())) continue;
          aid[b] = (int)ask.size();
          ask.push_back({dec[b]->slot, k});
          passes = std::max(passes, k);
        }
        const bool catchup = m.missed.size() > (size_t)B * (nc::Model::kDraftMax + 1);
        const double td = now(), gd = passes ? m.draft(ask) : 0, draft_s = now() - td;
        for (int b = 0; b < B; b++) if (aid[b] >= 0) for (int d = 0; d < ask[aid[b]].depth; d++) p[b].push_back(m.prob(aid[b], d));
        std::vector<int> kd = policy.rows(p, copied);  // drafts to verify, per request
        bool by_policy = !nx_depth;
#ifdef NX_TUNE
        by_policy &= fixed < 0;
#endif
        if (!by_policy) for (int b = 0, left = max_rows - B; b < B; b++) { kd[b] = std::min((int)p[b].size(), left); left -= kd[b]; }
        std::vector<nc::Model::Seq> seqs;
        std::vector<std::array<int, nc::Model::kDraftMax + 1>> in(B), y(B);  // a request's rows (its next token, its drafts); its samples
        std::vector<int> r0(B), ny(B, 0);  // its first row in the step (and in the logits); samples drawn ahead
        int T = 0;
        for (int b = 0; b < B; b++) {
          Req* r = dec[b];
          in[b] = {r->next};
          for (int d = 0; d < kd[b]; d++) in[b][d + 1] = copied[b] ? copy[b][d] : m.pick(aid[b], d);
          seqs.push_back({r->slot, (int)r->fed.size(), kd[b] + 1, in[b].data(), kd[b] + 1, nullptr, nullptr, kd[b]});
          r0[b] = T;
          T += kd[b] + 1;
        }
        const int Td = T;
        int wide = 0;
        for (const auto& q : seqs) wide = std::max(wide, q.pos0 + q.n);
        take_prefill(pre, budget, T, wide, [&](Req* r, int pos, int n) {
          seqs.push_back({r->slot, pos, n, r->src().data() + pos, pos + n == (int)r->src().size() && r->re.empty() ? 1 : 0,
                          r->embeds.empty() ? nullptr : r->embeds.data(), r->eix.empty() ? nullptr : r->eix.data() + pos});
          who.push_back(r);
          T += n;
        });
        if (seqs.empty()) {  // prompts only, and none of them gets memory
          // The replies were set aside for this chunk: their turn, or this round would come again for ever. They finish and give memory back
          if (both) { t_chunk = 1; t_replies = 0; return; }
          // nothing else runs: the newest makes room for the others
          Req* v = nullptr;
          for (Req* r : pre) if (!v || r->t_arrive > v->t_arrive) v = r;
          if (fan && pre.size() > 1) preempt(v);
          return;
        }
        if (fan) {  // slots that begin with the same blocks
          std::map<int, std::pair<int, int>> group;  // the first block -> the lowest slot that has it, the most positions another shares with it
          for (auto& q : seqs) if (const auto& p = m.pool.pt[q.slot]; !p.empty()) { auto& g = group.try_emplace(p[0], q.slot, 0).first->second; g.first = std::min(g.first, q.slot); }
          for (auto& q : seqs) {
            const auto& p = m.pool.pt[q.slot];
            if (p.empty()) continue;
            auto& g = group[p[0]];
            const auto& o = m.pool.pt[g.first];
            size_t k = 0;
            while (k < p.size() && k < o.size() && p[k] == o[k]) k++;
            q.ksrc = g.first;
            q.kshared = std::min((int)k * nc::KvPool::kPos, q.pos0 / nc::KvPool::kPos * nc::KvPool::kPos);
            if (q.slot != g.first) g.second = std::max(g.second, q.kshared);
          }
          for (auto& q : seqs) if (q.slot == q.ksrc) q.kshared = std::min(q.kshared, group[m.pool.pt[q.slot][0]].second);
        }
        if (ask.empty()) {
          int last = 0;
          for (const auto& q : seqs) last = std::max(last, q.pos0 + q.n);
          m.no_draft(T, last);
        }
        const double t1 = now();
        const double gpu = m.step(seqs);
        const double t2 = now();
        if (both && B) t_replies += t2 - t0;
        else if (both) { t_chunk = t2 - t0; t_replies = 0; }
        const float* lg = m.logit_rows();
        std::vector<int> first(who.size(), -1), lrow(who.size(), 0);  // prompts that end here: the reply's first token, its logits row
        { int l = Td; for (size_t j = 0; j < who.size(); j++) if (seqs[B + j].out) lrow[j] = l++; }
        fpick::par_rows(B + who.size(), [&](size_t j) {
          if (j >= (size_t)B) {
            j -= B;
            if (seqs[B + j].out) first[j] = tok.draw(*who[j], lg + (size_t)lrow[j] * V, V);
            return;
          }
          Req* r = dec[j];  // logits processing moves its state with every token put: such a request draws one row here
          for (int i = 0; i <= seqs[j].drafts; i++) {
            if (i && (r->proc.active() || in[j][i] != y[j][i - 1])) break;
            y[j][i] = tok.draw(*r, lg + (size_t)(r0[j] + i) * V, V);
            ny[j] = i + 1;
          }
        });
        int out = 0;
        for (int b = 0; b < B; b++) {
          Req* r = dec[b];
          const int k = seqs[b].drafts, pos = seqs[b].pos0;
          if (k) { r->t_draft += gd; r->t_verify += gpu; r->cycles++; }
          r->t_dec += t2 - t1 + draft_s;
          int i = 0;
          for (;; i++) {
            const int row = r0[b] + i;
            const int t = i < ny[b] ? y[b][i] : tok.draw(*r, lg + (size_t)row * V, V);
            r->fed.push_back(in[b][i]);
            m.miss(r->slot, pos + i, t, row);
            r->n_dec++;
            if (k) r->emitted++;
            if (k && !copied[b]) {
              if (i < k) r->reach[i]++;
              if (i) r->acc[i - 1]++;
            }
            out++;
            if (!tok.put(*r, t, lg + (size_t)row * V, V) || i == k || in[b][i + 1] != t) break;
          }
          m.accept(r->slot, i);
          if (!copied[b]) policy.seen(p[b], k, i);
          if (k && copied[b]) {
            copy_stats.copy_done(match[b], k, i + 1);
            r->copy_rounds++; r->copy_tried += k; r->copy_kept += i;
          }
#ifdef NX_TUNE  // the drafts' probabilities and how many stayed: records for tools/nx_policy_sim.cc
          static FILE* trace = getenv("NX_TRACE") ? fopen(getenv("NX_TRACE"), "a") : nullptr;
          if (trace && k && !copied[b] && !r->ended) {
            fprintf(trace, "%lld %d %d %d", r->id, B, k, i);
            for (int d = 0; d < k; d++) fprintf(trace, " %.4f", p[b][d]);
            fprintf(trace, "\n");
            fflush(trace);
          }
#endif
        }
        if (B && Td == T) policy.learn(B, T, passes, draft_s * 1e3, (t2 - t1) * 1e3, out, catchup);
        int row = Td;
        for (size_t j = 0; j < who.size(); j++) {
          Req* r = who[j];
          const auto& q = seqs[B + j];
          const auto& p = r->src();
          const int P = (int)p.size();
          r->fed.insert(r->fed.end(), p.begin() + q.pos0, p.begin() + q.pos0 + q.n);
          r->t_pf += t2 - t1;
          if (!r->hints.empty() && r->hints[0] == (int)r->fed.size()) save_point(r, true);
          else if (!r->ways.empty() && r->ways[0] == (int)r->fed.size()) save_point(r, false, true);
          else if ((int)r->fed.size() == prompt_end(p) && r->re.empty()) save_point(r, false);
          for (int i = 0; i < q.n; i++) m.miss(r->slot, q.pos0 + i, q.pos0 + i + 1 < P ? p[q.pos0 + i + 1] : r->re.empty() ? first[j] : r->next, row + i);
          row += q.n;
          if (!r->re.empty() && (int)r->fed.size() == P) r->decoding = true;  // where it was before it lost its memory
          if (!q.out) continue;
          r->decoding = true;
          r->t_first = now();
          out++;
          tok.put(*r, first[j], lg + (size_t)lrow[j] * V, V);
        }
        // NC_STEP_LOG=N: means over every N decode rounds, and over every N prompt rounds: outside the round (the server loop,
        // socket I/O, the front end's pace), planning, the step (its GPU time, the drafter's in it), and the tokens (logit
        // processing, sampling, detokenising, streaming)
        static const int every = knob::i(KN::NC_STEP_LOG);
        if (!every) return;
        static double last = 0;
        static struct Log { long n = 0; double a[10] = {0}; } logs[2];
        const double t3 = now();
        Log& g = logs[!B];
        const double x[10] = {last ? t0 - last : 0, t1 - t0 - draft_s, t2 - t1 + draft_s, gd + gpu, t3 - t2, gd, (double)(B ? Td : T), (double)B, (double)(T - Td), (double)out};
        last = t3;
        for (int i = 0; i < 10; i++) g.a[i] += x[i] / every * (i < 6 ? 1e3 : 1);
        if (++g.n % every) return;
        fprintf(stderr, "nc_server: %s log: %d rounds, %.1f rows a round; ms a round: outside %.2f, plan %.2f, step %.2f (GPU %.2f, drafter %.2f), tokens %.2f; "
                        "%.1f decoding, %.1f prompt rows, %.1f tokens out\n",
                B ? "step" : "prompt", every, g.a[6], g.a[0], g.a[1], g.a[2], g.a[3], g.a[5], g.a[4], g.a[7], g.a[8], g.a[9]);
        for (double& v : g.a) v = 0;
      };
      e.round = [&](std::vector<srv::Stream*>& streams, const srv::Tok& tok) {
        heat_last.store(now());
        // NC_KEEPALIVE_S (lane ncopt, 19 Dec): a request still prefilling gets {"id", "ka": tokens fed} every N s, so the
        // front end's INFERD_EVENT_TIMEOUT (1,800 s without an engine event) does not abandon a long cold prompt (a 506k
        // prefill took ~3,060 s on a DGX Spark). The front end takes it as an event and passes nothing on.
        if (ka_s > 0) {
          const double tn = now();
          for (srv::Stream* x : streams) {
            Req* r = static_cast<Req*>(x);
            if (r->cancelled || r->ended || r->decoding) continue;
            if (!r->t_ka) r->t_ka = r->t_arrive;
            if (tn - r->t_ka < ka_s) continue;
            r->t_ka = tn;
            tok.write("{\"id\":" + std::to_string(r->id) + ",\"ka\":" + std::to_string(r->fed.size()) + "}\n");
          }
        }
        round(streams, tok);
      };
      e.finished = [&](srv::Stream& st) {
        Req* r = &static_cast<Req&>(st);
        if (mtp_k && r->cycles) {
          fprintf(stderr, "nc_server: req %lld MTP: %d cycles, %.2f tokens/cycle, GPU draft %.1f ms + verify %.1f ms per cycle; acceptance", r->id,
                  r->cycles, (double)r->emitted / r->cycles, r->t_draft / r->cycles * 1e3, r->t_verify / r->cycles * 1e3);
          for (int j = 0; j < max_depth; j++) fprintf(stderr, " d%d=%d/%d", j + 1, r->acc[j], r->reach[j]);
          if (r->copy_rounds) fprintf(stderr, "; copied in %d rounds, %d of %d kept", r->copy_rounds, r->copy_kept, r->copy_tried);
          fprintf(stderr, "\n");
        }
        const int pre = (int)r->prompt.size() - r->cached;
        fprintf(stderr, "nc_server: req %lld: prompt %zu (cached %d) prefill steps %.2f s (%.1f tok/s), first token %.2f s; %d decode steps %.2f tok/s (shared steps)\n",
                r->id, r->prompt.size(), r->cached, r->t_pf, r->t_pf > 0 ? pre / r->t_pf : 0., r->t_first - r->t_arrive,
                r->n_dec, r->t_dec > 0 ? r->n_dec / r->t_dec : 0.);
      };
      auto leave = [&](Req* r, bool keep) {
        if (r->slot < 0) return;
        Slot& q = slots[r->slot];
        q.owner = -1;
        q.req = nullptr;
        q.used = now();
        if (!keep || q.fresh || r->lead) { clear(r->slot); return; }
        q.toks = r->fed;
        if (fan) m.cut(r->slot, (int)q.toks.size());
      };
      e.release = [&](srv::Stream& st) { leave(&static_cast<Req&>(st), true); };
      e.drop = [&](srv::Stream& st) { leave(&static_cast<Req&>(st), false); };
      srv::serve(e, fd, max_out, out_stall);
    }
  }
  return 0;
}
