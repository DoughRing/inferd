// nc_server: Mistral NemoChonk behind inferd's engine socket protocol (the subset frontend/serve.py uses, through
// srv::serve as ink_server does), lane nemochonk, 17 Dec 2026. Continuous batching: one ragged step per round with
// every decoding request's next token plus prefill chunks up to prefill_rows rows. Prefix resume when a prompt extends a free slot's fed tokens (the GDP
// states cannot rewind, so only an exact prefix of what the slot holds counts) or a snapshot (prefix.h; with NC_KV_GIB in any slot).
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
#include <span>
#include <sstream>
#include <sys/socket.h>
#include <sys/un.h>
#include "../src/core/logits_proc.h"
#include "../src/core/sampling.h"
#include "../src/core/srv_proto.h"
#include "../src/core/server_loop.h"
#include "../src/models/nemochonk/draft_policy.h"
#include "../src/models/nemochonk/model.h"
#include "../src/models/nemochonk/prefix.h"

static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
static const srv::Dialect kNc{"nc_server", false, false, true, 1, true, 256, true};

struct Req : srv::Stream {
  std::vector<int> fed;
  int slot = -1, next = -1;
  bool decoding = false;
  double t_arrive = 0, t_first = 0, t_pf = 0, t_ka = 0;
  int n_dec = 0;
  double t_dec = 0;
  std::vector<int> eix;  // images: eix[pos] = the embeds row of prompt position pos (-1: text); empty without images
  int hint = 0;  // a snapshot point: the end of the leading system prompt (NC_SNAP_SYS) or of a text others begin with; 0 = none
  int mark = 0;  // another, some way before the end of a long prompt (NC_SNAP_BACK)
  long long lead = 0; int lead_slot = -1;  // no slot yet: waits for this request there to read a text for both (0: for K/V blocks)
  int waited = 0;  // how many wait for what this one reads
  int cycles = 0, emitted = 0;  // MTP: rounds with drafts and the tokens out of them; by depth: drafts that were verified, that stayed
  std::array<int, nc::DraftPolicy::kMax> reach{}, acc{};
  double t_draft = 0, t_verify = 0;
  CopyIndex copy;  // NC_DRAFT_COPY: where its 8-token runs last stood; drafts copied from there, and how many stayed
  int copied = 0, copy_kept = 0;
};
// A slot's caches: toks = what its KV and its live state hold (the last request's prompt + reply); snaps = the state at that
// request's prompt end (a follow-up turn whose template re-renders the reply differently from the generated tokens resumes
// there) and at the end of its leading system prompt (NC_SNAP_SYS), so a request with the same system prompt and a different
// question (a document pack: the gateway warms it with "Ready?") resumes there. All are prefixes of toks (nc::find_prefix).
using nc::kSnapMinRows;
struct Slot { Req* req = nullptr; std::vector<int> toks; std::vector<nc::Snap> snaps; double used = 0; };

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
  // MTP drafting (lane nemochonk, 17 Dec): depth 1..3 with the checkpoint's MTP head: every decoding request drafts, one verify step
  // for all of them (rejected drafts are taken out of the GDP state: Model::commit_rows); prefill steps run on their own.
  const int mtp_k = argc > 6 ? atoi(argv[6]) : 0;
  if (mtp_k < 0 || mtp_k > 3) { fprintf(stderr, "nc_server: MTP depth 1..3\n"); return 1; }
  @autoreleasepool {
    NSString* exe = [[NSBundle mainBundle] executablePath];
    Gpu g(std::string([[exe stringByDeletingLastPathComponent] UTF8String]) + "/nemochonk.metallib");
    const double t0 = now();
    std::ifstream pf(std::string(argv[1]) + "/params.json");
    if (!pf) { fprintf(stderr, "nc_server: no params.json in %s\n", argv[1]); return 1; }
    std::stringstream ps; ps << pf.rdbuf();
    const json::Value params = json::parse(ps.str());
    int cap = (max_ctx + 31) / 32 * 32;
    const int nslot = max_running;
    // drafting runs while at most NC_DRAFT_SEQS requests decode. Up to 4 (the default) verify steps have at most 8 rows: those stay
    // on the row kernels, so every verify row computes what a one-row decode does and drafted replies equal plain ones. NC_DRAFT_DEPTH=N:
    // up to N drafts each, as many as they are worth (nc::DraftPolicy); 0: mtp_depth each. What a request keeps of a draft takes 2.9 MB
    const int draft_req = std::max(knob::i(KN::NC_DRAFT_SEQS), 1), draft_seqs = std::min(max_running, draft_req);
    const int draft_depth = std::clamp(knob::i(KN::NC_DRAFT_DEPTH), 0, nc::DraftPolicy::kMax), depth = draft_depth ? draft_depth : mtp_k;
    const bool draft_copy = knob::on(KN::NC_DRAFT_COPY);  // drafts copied from earlier in the request, up to kMax
    const int draft_most = draft_copy ? nc::DraftPolicy::kMax : depth;
    const int draft_rows = std::min(draft_seqs * (draft_most + 1), draft_req > 4 ? nc::Model::kVerifyRows : 8);
    nc::Model m(g, argv[1], params, pf_idle + std::max(max_running, draft_rows), nslot, cap, std::max(max_running, draft_rows), mtp_k > 0);
    if (mtp_k) { m.enable_spec(draft_rows, draft_most); fprintf(stderr, "nc_server: MTP drafter on, %s%d drafts each for up to %d decoding requests (greedy and sampled)%s\n", draft_depth ? "up to " : "", depth, draft_seqs, draft_copy ? "; copied drafts on" : ""); }
    fprintf(stderr, "nc_server: loaded %.1f GiB in %.0f s; %d slots x %d tokens, %d prefill rows a step (%d with nothing decoding); %.1f GiB allocated (budget %.1f)%s\n",
            m.weight_bytes / 1073741824.0, now() - t0, nslot, cap, pf_rows, pf_idle, g.dev.currentAllocatedSize / 1073741824.0,
            g.dev.recommendedMaxWorkingSetSize / 1073741824.0, m.dsa ? "; DSA indexer on" : "");
    using Pool = nc::KvPool;
    if (m.pool.blocks) {
      cap = std::min(cap, m.pool.blocks * Pool::kPos);
      fprintf(stderr, "nc_server: K/V memory for all slots together: %d blocks of %d tokens (%.1f GiB)\n", m.pool.blocks, Pool::kPos,
              m.pool.rows() * m.kv_bytes_per_token() / 1073741824.0);
    }
    const bool shared = m.pool.blocks && knob::on(KN::NC_KV_SHARE);  // a prompt's prefix may be in any slot, and be waited for
    const int fanout_min = knob::i(KN::FANOUT_MIN), branch_min = (int)knob::strict(KN::SNAP_BRANCH_MIN);
    const int back = std::max(knob::i(KN::NC_SNAP_BACK), 0);
    std::vector<Slot> slots(nslot);
    // NC_SNAP_SYS=N (lane nc-spark, 18 Dec; default 4096, 0 = off): a prompt whose leading system prompt (BOS, then
    // [SYSTEM_PROMPT]..[/SYSTEM_PROMPT] blocks) is >= N tokens gets a prefill chunk boundary and a state snapshot at its end,
    // so a later prompt with the same system prompt and a different question resumes there (a document pack's warm
    // ends in a "Ready?" turn no ask repeats). Prompts under N are split and computed as before.
    const int sys_min = knob::i(KN::NC_SNAP_SYS);
    auto sys_hint = [&](const std::vector<int>& p) {
      int q = !p.empty() && p[0] == 1 ? 1 : 0, h = 0;  // <s>
      while (q < (int)p.size() && p[q] == 17) {  // [SYSTEM_PROMPT]
        const auto it = std::find(p.begin() + q + 1, p.end(), 18);  // [/SYSTEM_PROMPT]
        if (it == p.end()) break;
        q = h = (int)(it - p.begin()) + 1;
      }
      return sys_min > 0 && h >= sys_min && h < nc::prompt_end(p) ? h : 0;
    };
    // how far a request reads before it decodes: its prompt, and after it gave its K/V blocks back, its reply but the last token
    auto goal = [](const Req* r) { return (int)(r->prompt.size() + std::max<size_t>(r->gen.size(), 1)) - 1; };
    auto part = [](const Req* r, int pos, int n) {  // n of them from pos on, all in the prompt or all in the reply
      const int P = (int)r->prompt.size();
      if (pos >= P) return nc::Model::Seq{r->slot, pos, n, r->gen.data() + pos - P, 1};
      return nc::Model::Seq{r->slot, pos, n, r->prompt.data() + pos, 1, r->embeds.empty() ? nullptr : r->embeds.data(),
                            r->eix.empty() ? nullptr : r->eix.data() + pos};
    };
    // Saves a snapshot where the request has read to, if one is due: at its hint, its mark, or its prompt's end (no reply token is
    // fed yet)
    auto snapshot = [&](const Req* r) {
      const int n = (int)r->fed.size();
      if (n != r->hint && n != r->mark && n != nc::prompt_end(r->prompt)) return;
      const nc::SnapKind kind = n == r->hint ? nc::kText : n == r->mark ? nc::kMark : nc::kEnd;
      auto& v = slots[r->slot].snaps;
      if (kind != nc::kText) std::erase_if(v, [&](const nc::Snap& x) { return x.kind == kind; });  // the last prompt's goes
      if (!v.empty() && v.back().len >= n) return;
      if (v.size() == 4) v.erase(v.begin() + 1);  // 32 MB each
      v.push_back({n, std::make_shared<std::vector<char>>(), kind});
      m.save_state(r->slot, *v.back().state);
    };
    // The chunk that ends at the system prompt's end must carry >= kSnapMinRows rows: a shorter one runs on the small-row
    // kernels (Mac: per-pair experts under 17 rows; Spark: GEMV <= 8, grouped experts under 16) where 0.8.0 computed those
    // rows in a larger chunk, a reorder that failed the 8k KV8 KL leg (18 Dec). Such a request gets no snapshot; if others may
    // wait for it (NC_KV_SHARE), it gets one where it stands.
    auto stop_at = [&](Req* r, int pos, int snap_at, int P, int budget) {
      int stop = pos < snap_at ? snap_at : pos < P ? P : goal(r);
      for (int* h : {&r->hint, &r->mark}) {
        if (pos < *h && *h - pos <= budget && *h - pos < kSnapMinRows) {
          *h = shared ? pos : 0;
          if (shared) snapshot(r);
        }
        if (pos < *h) stop = std::min(stop, *h);
      }
      return stop;
    };
    // Prefill order (lane ncopt, 19 Dec; host only: a request's rows compute the same whatever else shares its step, and
    // one request alone is never reordered). 0.8.0 handed a round's prefill budget out in arrival order, so a short ask
    // resumed from a pack waited 11.6 s behind another client's 10.9k cold prefill (a production DGX Spark, 18 Dec). Now requests with at
    // most NC_PF_SHORT prompt tokens left go first, fewest left first (ties: arrival); longer ones follow in arrival
    // order. No starvation: while short requests take the budget, the oldest long request still gets NC_PF_FLOOR rows a
    // round (so it runs at >= NC_PF_FLOOR / prefill_rows of its FIFO speed, and at full speed again once the short ones
    // are through, each within NC_PF_SHORT / (prefill_rows - NC_PF_FLOOR) rounds). NC_PF_SHORT=0: arrival order (0.8.0).
    // With a K/V budget the limit is 8,192: evicted conversations are read again, whole, and when these too went fewest left first,
    // the longest waited 20 minutes for its turn (simulated, 40 agents whose conversations just fill the budget; now 4).
    // A prompt whose text n others wait for counts as one of 1 / (1 + n) of its tokens (NC_KV_SHARE).
    const int pf_short = m.pool.blocks ? knob::i(KN::NC_PF_SHORT, 8192) : knob::i(KN::NC_PF_SHORT);
    const int pf_floor = std::min(knob::i(KN::NC_PF_FLOOR), pf_rows);
    // NC_PF_TURNS=N (percent; 0 = off: one step for both, as in 0.8.2): while requests decode, prompts are read in steps of their own of
    // up to NC_PF_CHUNK rows, and after each the decode steps get N% of the time before the next. In one step for both, every
    // decoding request waits for 512 prompt rows a token, and prompts are read in small steps (512 rows: 2,550 tok/s, 2,048 rows:
    // 3,410); with drafting on, nobody decoded until the prompts were read. Mac Studio M5 Ultra, N = 15, a 25,600-token prompt beside
    // 8 agents: 4.6 -> 5.2 tok/s each, beside 3 that draft 0.3 -> 8.6, and its first token after 9.8 s instead of 11.7. Decode steps then
    // have the same rows whether a prompt is being read or not, so replies do not depend on that either.
    // A follow-up should not need several turns (48 agents in a closed loop: 2.2 s to its first token, on 0.8.2 0.9). So a prompt that fits is
    // read in one step (chunk_n), and a prompt's last rows (under 17: chunk_n's tail, or the thinking-off suffix behind its snapshot) are
    // the next step, whoever's turn it is: 0.7 s.
    // owed: the seconds of decode steps still to come before the next prompt step.
    const int turns = std::clamp(knob::i(KN::NC_PF_TURNS), 0, 90), pf_chunk = std::clamp(knob::i(KN::NC_PF_CHUNK), pf_rows, pf_idle);
    double owed = 0;
    int share = 0;  // the rows of NC_PF_FLOOR that the oldest long prompt still has to get (take_prefill)
    enum Turn { kBoth, kDecode, kPrompt, kTail };
    auto left = [&](const Req* r) { return goal(r) - (int)r->fed.size(); };
    auto reads = [&](Turn t, const Req* r) { return t == kTail ? left(r) < 17 : t != kDecode; };
    auto whose = [&](const std::vector<srv::Stream*>& streams) {
      bool dec = false, pre = false, tail = false;
      for (srv::Stream* x : streams) {
        const Req* r = static_cast<Req*>(x);
        if (r->cancelled || r->ended) continue;
        (r->decoding ? dec : pre) = true;
        tail |= !r->decoding && reads(kTail, r);
      }
      if (!dec) owed = 0;
      return !turns || !dec || !pre ? kBoth : owed <= 0 ? kPrompt : tail ? kTail : kDecode;
    };
    auto took = [&](Turn t, double s) { owed = std::max(t < kPrompt ? owed - s : owed + s * turns / (100 - turns), 0.); };
    // chunk_n(seg, avail): rows to prefill now of a segment of seg rows (to the next snapshot point or the prompt's end)
    // with avail rows of budget. A budget above prefill_rows (NC_PF_IDLE) takes whole multiples of prefill_rows and
    // leaves the segment's last seg % prefill_rows rows for a chunk of their own, as prefill_rows-sized steps would: a
    // tail of under 17 rows runs on the small-row kernels (Mac per-pair experts, Spark row GEMV), so merging it into a
    // large chunk moved bits (Mac Studio served --ref, 19 Dec: a 1,039-token prompt, 512 + 512 + 15 vs 1,039). Rows in
    // chunks of >= 17 compute the same in any chunk size, so the bits equal 0.8.0's; with NC_PF_TURNS a longer tail stays with the rest.
    auto chunk_n = [&](int seg, int avail) {
      int n = std::min(seg, avail);
      if (seg > pf_rows && n >= pf_rows && !(turns && n == seg && seg % pf_rows >= 17)) n -= n % pf_rows;
      return n;
    };
    // take_prefill(pre, budget, seqs, add): pre = the prefilling requests in arrival order; seqs = what the step has already;
    // add(r, pos, n) for each chunk, in step order; returns the budget left. A step with a very long text has fewer rows.
    auto take_prefill = [&](const std::vector<Req*>& pre, int budget, const std::vector<nc::Model::Seq>& seqs,
                            const std::function<void(Req*, int, int)>& add) {
      int keys = 1;
      for (const auto& q : seqs) keys = std::max(keys, q.pos0 + q.n);
      for (const Req* r : pre) keys = std::max(keys, std::min(goal(r), (int)r->fed.size() + budget));
      if (const int most = m.rows_at(keys) - (int)seqs.size(); most < budget) budget = chunk_n(budget, most);
      auto rank = [&](const Req* r) { return left(r) / (1 + r->waited); };
      std::vector<Req*> ord, lg;
      for (Req* r : pre) (pf_short > 0 && rank(r) <= pf_short ? ord : lg).push_back(r);
      std::stable_sort(ord.begin(), ord.end(), [&](const Req* a, const Req* b) { return rank(a) < rank(b); });
      // With turns the same share of all prompt steps, in whole prefill_rows (a smaller part could leave the prompt a chunk of under 17 rows): 128
      // of 512 is 512 rows of every step of 2,048, of every second one of 1,024
      const bool both = !ord.empty() && !lg.empty();
      if (both) share = turns ? share % pf_rows + pf_floor * (budget / pf_rows) : pf_floor;
      const int reserve = both ? std::min(turns ? share - share % pf_rows : share, left(lg[0])) : 0;
      const size_t ns = ord.size();
      ord.insert(ord.end(), lg.begin(), lg.end());
      for (size_t i = 0; i < ord.size() && budget > 0; i++) {
        Req* r = ord[i];
        const int avail = budget - (i < ns ? reserve : 0);
        if (avail <= 0) continue;
        const int P = (int)r->prompt.size(), snap_at = nc::prompt_end(r->prompt);
        const int pos = (int)r->fed.size();
        const int seg = stop_at(r, pos, snap_at, P, avail) - pos;
        int n = chunk_n(seg, avail);
        if (turns && i && n < std::min(seg, pf_rows)) {
          // what is left of the step takes a part of this prompt, but no chunk of under 17 rows (nor leaves one) that the prompt read alone has
          // not: its bits stay its own
          const int tail = seg % pf_rows, rest = (seg - n) % pf_rows;
          if (rest && rest < 17) n -= 17 - rest;
          if (n < 17 || (tail && tail < 17)) continue;
        }
        budget -= n;
        add(r, pos, n);
      }
      return budget;
    };
    // NC_HEAT=n (exact: no bits change): while requests are running, a second command queue keeps one small spinning
    // kernel (n iterations a dispatch) going, so the GPU's clock does not drop between light decode steps (measured
    // on the 512 GB Mac Studio: one-row decode 23.4 -> 17.7 ms GPU a token with n = 200000)
    const double ka_s = knob::i(KN::NC_KEEPALIVE_S);
    const int heat = knob::i(KN::NC_HEAT);  // default on (18 Dec: +26% one-row decode, +4.5% tok/J)
    std::atomic<double> heat_last{0.0};  // the last round's time: heat while a round ran in the last 50 ms
    if (heat > 0) {
      id<MTLCommandQueue> q2 = [g.dev newCommandQueue];
      id<MTLBuffer> hb = g.alloc(64 * 4);
      // looked up here: Gpu's pipeline maps have no lock, and the first request's steps fill them while this thread runs (seen once on
      // a Mac Studio M5 Ultra, 24 Dec 2026: the server ended on its first request)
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
    // MTP: rows the drafter has not read yet; their hiddens are the first rows of mhin (hold_hidden). It reads them all when it
    // next drafts, so its cache has no gaps after rounds without drafts.
    std::vector<nc::Model::DRow> held;
    const size_t max_held = std::min(1024, m.max_tokens);  // rows
    nc::DraftPolicy policy(draft_seqs, depth, draft_rows, draft_depth || draft_req > 4 || draft_copy ? 0 : mtp_k);
    auto read_held = [&](const std::vector<int>& outs) {  // outs: the rows to draft from
      if (held.empty()) return;
      m.draft(held, m.mhin_buf(), outs.empty() ? std::vector<int>{(int)held.size() - 1} : outs);
      held.clear();
    };
    auto hold = [&](const std::vector<nc::Model::DRow>& rows, const std::vector<int>& src) {  // src: their rows in the last step
      if (rows.empty()) return;
      if (held.size() + rows.size() > max_held) read_held({});
      m.hold_hidden(src, (int)held.size());
      held.insert(held.end(), rows.begin(), rows.end());
    };
    auto settle = [&](int s) {  // before the slot's rows go to other text
      for (const auto& h : held) if (h.slot == s) { read_held({}); break; }
    };
    // ---- NC_KV_GIB: the slots' K/V blocks come from one budget (nc::KvPool), by the core scheduler's rules. A request is admitted
    // when its prompt and up to ADMIT_RESERVE tokens of its reply fit beside what the running ones may still take. Its prompt gets
    // its blocks then, its reply as it grows. They come from idle slots; when those have none left, the newest request is preempted:
    // it goes back to the head of the line and reads its prompt and reply again later. The oldest never is, and cap is no more than
    // the budget, so there is always one that gets on.
    const int reserve = (int)knob::strict(KN::ADMIT_RESERVE);
    const int step_rows = 1 + (mtp_k ? draft_most : 0);  // rows of a request in a decode step
    const Req* first = nullptr;  // has waited for its prefix and now waits for blocks: nobody is admitted before it
    // the idle slot to take: the one unused for longest, those with a snapshot at the end of a system prompt (a warmed pack,
    // NC_SNAP_SYS) or of a text for several last
    auto oldest = [&](bool holds, int but = -1) {
      int b = -1;
      auto key = [&](int s) { return std::pair(std::ranges::count(slots[s].snaps, nc::kText, &nc::Snap::kind) > 0, slots[s].used); };
      for (int s = 0; s < nslot; s++)
        if (!slots[s].req && s != but && (!holds || m.pool.size[s]) && (b < 0 || key(s) < key(b))) b = s;
      return b;
    };
    auto clear = [&](int s) {
      settle(s);
      slots[s].toks.clear(); slots[s].snaps.clear();
      m.pool.hold(s, 0);
    };
    auto make_room = [&](int s, int npos) {
      while (!m.pool.grow(s, npos)) { const int v = oldest(true); if (v < 0) return false; clear(v); }
      return true;
    };
    // blocks for r in slot s, where it goes on from the prefix a: the spare ones and those that only idle slots hold, but not a's
    auto fits = [&](const Req* r, int s, const nc::Prefix& a) {
      if (!m.pool.blocks) return true;
      auto need = [&](const Req* q) {
        return Pool::need(std::min(cap, goal(q) + std::clamp(q->max_tokens - (int)q->gen.size(), 0, reserve) + step_rows));
      };
      int n = need(r) - a.len / Pool::kPos, have = (int)m.pool.spare.size();
      std::vector<int> idle(m.pool.blocks);  // how many idle slots hold a block
      for (int x = 0; x < nslot; x++) {
        if (slots[x].req) { n += std::max(0, need(slots[x].req) - m.pool.size[x]); continue; }
        for (int i = x != a.slot ? 0 : s != x ? m.pool.size[x] : a.len / Pool::kPos; i < m.pool.size[x]; i++)
          idle[m.pool.tab[(size_t)x * m.pool.per + i]]++;
      }
      for (int b = 0; b < m.pool.blocks; b++) have += idle[b] && idle[b] == m.pool.ref[b];
      return n <= have;
    };
    // Puts r into a slot, where it goes on from the longest prefix of its prompt that is in memory; or lets it wait, without a slot,
    // for a longer one that another request is reading. false: no slot or no blocks now
    auto place = [&](Req* r) {
      nc::Prefix a = nc::find_prefix(slots, r->prompt, shared, fanout_min, branch_min);
      r->lead = 0;
      if (a.lead >= 0) {
        r->lead_slot = a.lead; r->lead = slots[a.lead].req->id;
        slots[a.lead].req->hint = a.stop;
        return true;
      }
      // in the prefix's own slot, if that is idle and what else it holds is of no use to others, or if there is no other slot or no
      // memory for one
      const bool idle = a.slot >= 0 && !slots[a.slot].req;
      int s = idle && (!shared || a.snap + 1 == (int)slots[a.slot].snaps.size() || a.snap < 0) ? a.slot : oldest(false, a.slot);
      if (idle && s != a.slot && (s < 0 || !fits(r, s, a))) s = a.slot;
      if (s < 0 || !fits(r, s, a)) return false;
      Slot& q = slots[s];
      if (a.slot != s) clear(s);
      q.req = r;
      r->slot = s;
      if (a.stop) r->hint = a.stop;
      if (r->hint < a.len + kSnapMinRows) r->hint = 0;
      // A long prompt's mark: whole prefill_rows from where it starts, so that a last chunk of under 17 rows stays one and none arises
      const int from = std::max(a.len, r->hint), rows = std::max(nc::prompt_end(r->prompt) - back - from, 0) / pf_rows * pf_rows;
      r->mark = shared && back && rows >= std::min(8 * back, 8192) ? from + rows : 0;  // a shorter text is soon read again
      if (a.slot < 0) m.zero_slot(s);
      else {
        Slot& o = slots[a.slot];
        settle(a.slot);
        if (a.snap >= 0) m.load_state(s, *o.snaps[a.snap].state);
        if (a.slot == s) m.pool.hold(s, a.len);
        // a block for the last rows, if they need one of their own
        for (int v; m.pool.blocks && m.pool.spare.empty() && (v = oldest(true, a.slot)) >= 0;) clear(v);
        m.share(a.slot, s, a.len);
        if (a.slot != s) { q.snaps.assign(o.snaps.begin(), o.snaps.begin() + a.snap + 1); o.used = now(); }
        else if (a.snap >= 0) q.snaps.resize(a.snap + 1);
      }
      r->fed.assign(r->prompt.begin(), r->prompt.begin() + a.len);
      if (r->gen.empty()) r->cached = a.len;
      make_room(s, goal(r));
      return true;
    };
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
        // an image token comes as a row of D bf16 numbers in base64 (8 KB for Nano), and a conversation sends all its images every
        // turn: the text's share alone (64 MiB up to 786k tokens) is full after a few full-HD screenshots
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
        r->hint = sys_hint(r->prompt);
        if (!r->embeds.empty()) {  // parse_gen checked one row per image id, in order
          int k = 0;
          for (int t : r->prompt) r->eix.push_back(t >= V ? k++ : -1);
        }
      };
      e.admit = [&](srv::Stream& st, const srv::Tok&) { return !first && place(&static_cast<Req&>(st)); };
      // MTP: a prefill step for every prompt still prefilling (and the drafter's cache over its rows), else one verify step for
      // every decoding request with its drafts, from batched drafter passes. Any request drafts (greedy, sampled, with logits
      // processing): verify row i is sampled with the request's own sampler and RNG exactly as plain decoding samples that position,
      // and a draft is accepted while it equals the sampled token. So the reply is the plain reply; for sampled requests this is
      // speculative sampling with a one-hot draft (acceptance p(draft)).
      auto mtp_round = [&](std::vector<Req*>& rs, const srv::Tok& tok, Turn turn) {
        std::vector<Req*> pre;
        for (Req* r : rs) if (!r->decoding && reads(turn, r)) pre.push_back(r);
        if (!pre.empty()) {
          std::vector<nc::Model::Seq> seqs;
          std::vector<Req*> who;
          take_prefill(pre, turn > kDecode ? pf_chunk : pre.size() < rs.size() ? pf_rows : pf_idle, seqs, [&](Req* r, int pos, int n) {
            seqs.push_back(part(r, pos, n));
            who.push_back(r);
          });
          const double t1 = now();
          m.step(seqs);
          const double dt = now() - t1;
          std::vector<nc::Model::DRow> drows, ends;
          std::vector<int> src;
          for (size_t j = 0; j < seqs.size(); j++) {
            Req* r = who[j];
            const int pos = seqs[j].pos0, n = seqs[j].n, P = (int)r->prompt.size();
            r->fed.insert(r->fed.end(), seqs[j].tok, seqs[j].tok + n);
            r->t_pf += dt;
            snapshot(r);
            if ((int)r->fed.size() == goal(r)) {
              r->decoding = true;
              bool goes_on = true;
              if (r->gen.empty()) { r->t_first = now(); goes_on = tok(*r, -1, m.logit_rows() + (size_t)j * V, V); }
              if (goes_on) {  // the next round drafts from the last row
                ends.push_back({r->slot, pos + n - 1, r->next});
                src.push_back((int)drows.size() + n - 1);
              }
            }
            auto at = [&](int p) { return p < P ? r->prompt[p] : p - P < (int)r->gen.size() ? r->gen[p - P] : 0; };
            for (int i = 0; i < n; i++) drows.push_back({r->slot, pos + i, at(pos + i + 1)});
          }
          const double t2 = now();
          m.draft(drows, m.fin_rows(0), {(int)drows.size() - 1});  // the drafter's cache over these rows
          hold(ends, src);
          for (Req* r : who) if (r->decoding) r->t_draft += now() - t2;
          return;
        }
        // decode: drafts for every request whose newest row the drafter can read, and that has room
        std::vector<Req*> dec;
        for (Req* r : rs) if (r->decoding && !r->cancelled && !r->ended) dec.push_back(r);
        if (dec.empty()) return;
        const int B = (int)dec.size();
        std::vector<std::array<int, nc::DraftPolicy::kMax>> d(B);  // the drafts
        std::vector<int> kd(B, 0), room(B), hrow(B);  // drafts to verify; the most of use; its place in the drafter's last pass
        for (int b = 0; b < B; b++) room[b] = std::min(cap - (int)dec[b]->fed.size(), dec[b]->max_tokens - (int)dec[b]->gen.size()) - 1;
        const double t1 = now();
        double drafting = 0;
        bool drafter = policy.begin(room);
        if (draft_copy && B <= draft_seqs) {  // a request whose last 8 tokens stood earlier in it: what followed there, if it is worth more
          std::vector<std::vector<int>> copy(B);
          std::vector<int> match(B, 0);
          fpick::par_rows((size_t)B, [&](size_t b) {
            Req* r = dec[b];
            if (room[b] < 1) return;
            r->fed.push_back(r->next);
            r->copy.ng = 8;
            r->copy.propose(r->fed, (int)r->fed.size() - 1, std::min(room[b], nc::DraftPolicy::kMax), copy[b], match[b]);
            r->fed.pop_back();
            // an image's rows have ids of their own (V and up), which are no tokens: a copy ends before them
            copy[b].erase(std::find_if(copy[b].begin(), copy[b].end(), [&](int t) { return t >= V; }), copy[b].end());
          });
          int own = B;
          for (int b = 0; b < B; b++)
            if (!copy[b].empty() && policy.copy(b, (int)copy[b].size(), match[b])) { std::copy(copy[b].begin(), copy[b].end(), d[b].begin()); own--; }
          drafter = drafter && own && (own == B || policy.pays(own));
        }
        if (drafter) {
          // one drafter pass a depth over the requests that go so deep: first over the rows it has not read yet, whose newest give
          // each request's first draft, then each on its own last hidden (mh_buf)
          std::vector<int> bi, outs, newest(nslot, -1);
          for (size_t i = 0; i < held.size(); i++) newest[held[i].slot] = (int)i;
          for (int b = 0; b < B; b++) {
            const int i = newest[dec[b]->slot];
            if (i < 0 || held[i].pos != (int)dec[b]->fed.size() - 1 || room[b] < 1 || policy.match[b]) continue;
            bi.push_back(b); outs.push_back(i);
          }
          const bool even = held.size() <= (size_t)(B + draft_rows);  // no backlog
          for (int j = 0; !bi.empty(); bi = policy.deeper(++j)) {
            const double t = now();
            if (j) {
              std::vector<nc::Model::DRow> rows;
              std::vector<int> src;
              outs.clear();
              for (int b : bi) {
                outs.push_back((int)rows.size());
                rows.push_back({dec[b]->slot, (int)dec[b]->fed.size() + j - 1, d[b][j - 1]});
                src.push_back(hrow[b]);
              }
              bool side = true;  // the hiddens lie side by side there already
              for (size_t i = 1; i < src.size(); i++) side = side && src[i] == src[0] + (int)i;
              m.draft(rows, side ? m.mtp_hidden(src[0]) : m.gather_hidden(m.mh_buf(), src), outs);
            } else read_held(outs);
            std::vector<fpick::Pick> got(bi.size());
            fpick::par_rows(bi.size(), [&](size_t i) { got[i] = m.draft_pick((int)i, !policy.fixed); });
            for (size_t i = 0; i < bi.size(); i++) { d[bi[i]][j] = got[i].id; hrow[bi[i]] = (int)i; policy.add(bi[i], got[i].p); }
            policy.passed((int)bi.size(), (now() - t) * 1e3, j || even);
          }
        }
        kd = policy.rows();
        drafting = now() - t1;
        std::vector<nc::Model::Seq> seqs;
        std::vector<std::array<int, nc::DraftPolicy::kMax + 1>> rowtok(B), y(B);
        std::vector<int> r0(B), ny(B), kept(B);
        int T = 0;
        for (int b = 0; b < B; b++) {
          Req* r = dec[b];
          rowtok[b][0] = r->next;
          std::copy(d[b].begin(), d[b].begin() + kd[b], rowtok[b].begin() + 1);
          seqs.push_back({r->slot, (int)r->fed.size(), kd[b] + 1, rowtok[b].data(), kd[b] + 1});
          r0[b] = T;
          T += kd[b] + 1;
        }
        const double t2 = now();
        m.set_tape(T > B);
        m.step(seqs);
        m.set_tape(false);
        const double t3 = now();
        // the tokens, requests side by side (as in the plain round): a request draws from row after row while its drafts hold.
        // Logits processing counts tokens as they are put, so such a request draws its first here and the others below
        const float* lg = m.logit_rows();
        fpick::par_rows((size_t)B, [&](size_t b) {
          for (int i = 0; i <= kd[b] && (!i || (!dec[b]->proc.active() && d[b][i - 1] == y[b][i - 1])); i++) {
            y[b][i] = tok.draw(*dec[b], lg + (size_t)(r0[b] + i) * V, V);
            ny[b] = i + 1;
          }
        });
        std::vector<nc::Model::DRow> rows;  // the rows that stay, for the drafter
        std::vector<int> src;
        std::vector<std::pair<int, int>> undo;  // slots with rejected drafts, and the row whose state they go back to
        for (int b = 0; b < B; b++) {
          Req* r = dec[b];
          const int pos = (int)r->fed.size();
          int k = 0;
          bool alive = true;
          for (int i = 0; i <= kd[b]; i++) {
            const float* rowl = lg + (size_t)(r0[b] + i) * V;
            if (i >= ny[b]) y[b][i] = tok.draw(*r, rowl, V);
            alive = tok.put(*r, y[b][i], rowl, V);
            k = i;
            if (!alive || i == kd[b] || d[b][i] != y[b][i]) break;
          }
          if (k < kd[b]) undo.push_back({r->slot, r0[b] + k});
          kept[b] = k;
          if (policy.match[b]) { r->copied += kd[b]; r->copy_kept += k; }
          else if (kd[b]) {
            r->cycles++;
            r->emitted += k + 1;
            r->t_draft += drafting;
            r->t_verify += t3 - t2;
            for (int j = 0; j < kd[b]; j++) { if (j <= k) r->reach[j]++; if (j < k) r->acc[j]++; }
          }
          r->fed.insert(r->fed.end(), rowtok[b].begin(), rowtok[b].begin() + k + 1);
          r->n_dec += k + 1;
          for (int i = 0; i <= k && alive; i++) { rows.push_back({r->slot, pos + i, y[b][i]}); src.push_back(r0[b] + i); }
        }
        if (!undo.empty()) m.commit_rows(undo);
        hold(rows, src);  // also while too many decode to draft: they draft later, and gaps in the drafter's cache cost drafts
        policy.learn(T, (t3 - t2) * 1e3, kd, kept, (now() - t1) * 1e3);
      };
      e.round = [&](std::vector<srv::Stream*>& running, const srv::Tok& tok) {
        heat_last.store(now());
        for (srv::Stream* x : running) {  // K/V blocks for the rows of a decode step
          const Req* r = static_cast<Req*>(x);
          while (r->decoding && !r->cancelled && !r->ended && !make_room(r->slot, std::min(cap, (int)r->fed.size() + step_rows))) {
            Req* v = nullptr;  // the newest
            for (const Slot& q : slots) if (q.req && (!v || q.req->t_arrive > v->t_arrive)) v = q.req;
            fprintf(stderr, "nc_server: preempt req %lld at %zu tokens (%zu generated): the K/V budget is used up\n", v->id,
                    v->fed.size(), v->gen.size());
            slots[v->slot].req = nullptr;
            clear(v->slot);
            v->slot = -1; v->decoding = false; v->fed.clear();
            tok.requeue(*v);
          }
        }
        first = nullptr;
        for (const Slot& q : slots) if (q.req) q.req->waited = 0;
        std::vector<srv::Stream*> streams;
        for (srv::Stream* x : running) {
          Req* r = static_cast<Req*>(x);
          if (r->requeued || r->cancelled) continue;
          if (r->slot < 0) {  // it waits: is the one that reads its prefix still on its way to the end of it?
            const Req* q = r->lead ? slots[r->lead_slot].req : nullptr;
            if (!q || q->id != r->lead || q->hint <= (int)q->fed.size()) {
              r->lead = 0;
              if (!first && !place(r)) first = r;
            }
            if (r->lead) slots[r->lead_slot].req->waited++;
            if (r->slot < 0) continue;
          }
          streams.push_back(r);
        }
        if (shared) {  // decoding requests on one text side by side: the indexer scores the keys they share once (NC_IX_MMA)
          auto blocks = [&](const srv::Stream* x) {
            const Req* r = static_cast<const Req*>(x);
            return std::span(m.pool.tab + (size_t)r->slot * m.pool.per, r->decoding ? m.pool.size[r->slot] : 0);
          };
          std::ranges::stable_sort(streams, std::ranges::lexicographical_compare, blocks);
        }
        // NC_KEEPALIVE_S (lane ncopt, 19 Dec): a request still prefilling gets {"id", "ka": tokens fed} every N s, so the
        // front end's INFERD_EVENT_TIMEOUT (1,800 s without an engine event) does not abandon a long cold prompt (a 506k
        // prefill took ~3,060 s on a DGX Spark). The front end takes it as an event and passes nothing on.
        if (ka_s > 0) {
          const double tn = now();
          for (srv::Stream* x : running) {
            Req* r = static_cast<Req*>(x);
            if (r->cancelled || r->ended || r->decoding) continue;
            if (!r->t_ka) r->t_ka = r->t_arrive;
            if (tn - r->t_ka < ka_s) continue;
            r->t_ka = tn;
            tok.write("{\"id\":" + std::to_string(r->id) + ",\"ka\":" + std::to_string(r->fed.size()) + "}\n");
          }
        }
        const Turn turn = whose(streams);
        const double t0 = now();
        if (mtp_k) {
          std::vector<Req*> rs;
          for (srv::Stream* x : streams) { Req* r = static_cast<Req*>(x); if (!r->cancelled && !r->ended) rs.push_back(r); }
          mtp_round(rs, tok, turn);
          took(turn, now() - t0);
          return;
        }
        // One ragged step: every decoding request's next token (1 row each), then prefill chunks within pf_rows (under
        // NC_PF_TURNS one or the other).
        // NC_STEP_LOG=N (same bits): every N rounds, the mean wall time per round split into: outside the round (the
        // server loop, socket I/O, the front end's pace), planning, the step (and its GPU time), and the per-row
        // token handling (logit processing, sampling, detokenising, streaming)
        struct StepLog {
          double t0, t1 = 0, t2 = 0, gpu = 0; int rows = 0;
          ~StepLog() {
            static const int every = knob::i(KN::NC_STEP_LOG);
            static double last = 0, out = 0, plan = 0, st = 0, g = 0, tk = 0; static long n = 0, rw = 0;
            if (!every || !t1) return;
            const double t3 = now();
            if (last) out += t0 - last;
            last = t3; plan += t1 - t0; st += t2 - t1; g += gpu; tk += t3 - t2; rw += rows;
            if (++n % every == 0) {
              fprintf(stderr, "nc_server: step log: %ld rounds, %.1f rows a round; ms a round: outside %.2f, plan %.2f, step %.2f (GPU %.2f), tokens %.2f\n",
                      (long)every, (double)rw / every, out / every * 1e3, plan / every * 1e3, st / every * 1e3, g / every * 1e3, tk / every * 1e3);
              out = plan = st = g = tk = 0; rw = 0;
            }
          }
        } slog{t0};
        std::vector<nc::Model::Seq> seqs;
        std::vector<Req*> who;
        std::vector<int> one(streams.size());
        for (size_t i = 0; i < streams.size(); i++) {
          Req* r = static_cast<Req*>(streams[i]);
          if (r->cancelled || r->ended || !r->decoding || turn > kDecode) continue;
          one[i] = r->next;
          seqs.push_back({r->slot, (int)r->fed.size(), 1, &one[i], 1});
          who.push_back(r);
        }
        std::vector<Req*> pre;
        for (srv::Stream* x : streams) {
          Req* r = static_cast<Req*>(x);
          if (!r->cancelled && !r->ended && !r->decoding && reads(turn, r)) pre.push_back(r);
        }
        take_prefill(pre, turn > kDecode ? pf_chunk : who.empty() ? pf_idle : pf_rows, seqs, [&](Req* r, int pos, int n) {
          seqs.push_back(part(r, pos, n));
          who.push_back(r);
        });
        if (seqs.empty()) return;
        const double t1 = now();
        slog.t1 = t1;
        const double gpu = m.step(seqs);
        const double dt = now() - t1;
        slog.t2 = now(); slog.gpu = gpu; slog.rows = (int)seqs.size();
        // Every row's token first, side by side (a row reads its own logits and changes only its request's sampler state): one
        // after another, 64 rows kept the GPU waiting for 25 ms. They are then handed on in order, as before.
        std::vector<int> pick(seqs.size(), -1);
        fpick::par_rows(seqs.size(), [&](size_t j) {
          Req* r = who[j];
          if (r->decoding || (r->gen.empty() && r->fed.size() + seqs[j].n == r->prompt.size()))
            pick[j] = tok.draw(*r, m.logit_rows() + j * V, V);
        });
        for (size_t j = 0; j < seqs.size(); j++) {
          Req* r = who[j];
          const float* row = m.logit_rows() + (size_t)j * V;
          if (r->decoding) {
            r->fed.push_back(seqs[j].tok[0]);
            r->t_dec += dt;
            r->n_dec++;
            tok(*r, pick[j], row, V);
            continue;
          }
          r->fed.insert(r->fed.end(), seqs[j].tok, seqs[j].tok + seqs[j].n);
          r->t_pf += dt;
          snapshot(r);
          if ((int)r->fed.size() == goal(r)) {
            r->decoding = true;
            if (!r->gen.empty()) continue;  // it goes on where it was
            r->t_first = now();
            tok(*r, pick[j], row, V);
          }
        }
        took(turn, now() - t0);
      };
      e.finished = [&](srv::Stream& st) {
        Req* r = &static_cast<Req&>(st);
        if (mtp_k && r->cycles) {
          fprintf(stderr, "nc_server: req %lld MTP: %d cycles, %.2f tokens/cycle, draft %.1f ms + verify/commit %.1f ms per cycle; acceptance", r->id,
                  r->cycles, (double)r->emitted / r->cycles, r->t_draft / r->cycles * 1e3, r->t_verify / r->cycles * 1e3);
          for (int j = 0; j < depth; j++) fprintf(stderr, " d%d=%d/%d", j + 1, r->acc[j], r->reach[j]);
          fprintf(stderr, "\n");
        }
        if (r->copied) fprintf(stderr, "nc_server: req %lld copied %d drafts, %d stayed\n", r->id, r->copied, r->copy_kept);
        const int pre = (int)r->prompt.size() - r->cached;
        fprintf(stderr, "nc_server: req %lld: prompt %zu (cached %d) prefill steps %.2f s (%.1f tok/s), first token %.2f s; %d decode steps %.2f tok/s (shared steps)\n",
                r->id, r->prompt.size(), r->cached, r->t_pf, r->t_pf > 0 ? pre / r->t_pf : 0., r->t_first - r->t_arrive,
                r->n_dec, r->t_dec > 0 ? r->n_dec / r->t_dec : 0.);
      };
      e.release = [&](srv::Stream& st) {
        Req* r = &static_cast<Req&>(st);
        if (r == first) first = nullptr;
        if (r->slot < 0) return;  // it was waiting
        slots[r->slot].req = nullptr;
        slots[r->slot].toks = r->fed;
        slots[r->slot].used = now();
        m.pool.hold(r->slot, (int)r->fed.size());
      };
      srv::serve(e, fd, max_out, out_stall);
    }
  }
  return 0;
}
