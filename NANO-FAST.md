# NemoChonk-Nano on the Mac: every change on one branch

This is 0.8.3 with the 28 changes of [#61](https://github.com/Incept5-AI/inferd/issues/61) on top, one commit each, in the order in which I'm sending them. It's here to read and to try. Every commit is a pull request of its own, or will be, with its details and numbers there and in `CHANGELOG.md`. The first version of this branch, on 0.8.2 and with other switches (`NX_*`), is still at [`nano-fast-0.8.2`](https://github.com/DoughRing/inferd/tree/nano-fast-0.8.2).

Whatever can change a reply is off by default. Without the switches below, this branch gives the same replies as 0.8.3, bit for bit.

## Trying it

Build it the usual way (`./build.sh`, or `zsh tools/build_nc.sh` for NemoChonk alone). Then, in `backends/metal`:

```bash
export NC_BLK=2 NC_MOE_LAYOUT=2 NC_ATT_CHUNK=1 NC_IX_MMA=1 NC_GDP_SUM4=2              # kernels
export NC_PF_TURNS=15                                                                 # prompts and replies take turns
export MTP=1 NC_DRAFT_SEQS=64 NC_DRAFT_DEPTH=7 NC_DRAFT_HEAD=1 NC_DRAFT_COPY=1        # drafting for up to 64 requests
export INFERD_NC_THINK_HISTORY=1                                                      # a next turn reads only what is new (0.8.3 has this too)
./run.sh start --model nemochonk --agents 128 --context 8192 --kv 16                  # one K/V budget, shared prompt starts
```

- With `--kv` all agents share that many GiB, and `--context` is only the longest one conversation may get. `--agents 128 --context 262144 --kv 40` allocates 114 GiB.
- `NC_BLK8=1` on top keeps the dense weights in 8 bits. That one is an approximation.

## All of it together

On a Mac Studio M5 Ultra with 64 GPU cores and 256 GB, macOS 27.2.1, with `mistralai/NemoChonk-Nano-95B-A7B-Preview` at 9cd610c3. One run each on 28 December, every answer right, everything above on except the 8-bit weights. The MTP head is on in both columns; 0.8.3 drafts while at most 4 requests decode. In tok/s unless it says otherwise:

| | 0.8.3 | this branch |
|:--|--:|--:|
| `bench/quick64.py`, 4k contexts, 256-token replies, round 1 / 2: 1 agent | 84 / 88 | 216 / 425 |
| 4 agents | 205 / 210 | 572 / 946 |
| 16 agents | 293 / 279 | 1,341 / 1,968 |
| 64 agents | 695 / 580 | 1,808 / 2,080 |
| 128 agents | 937 / 734 | 2,089 / 2,044 |
| one 8k prompt | 3,470 | 5,302 |
| one 32k prompt | 3,058 | 5,181 |
| the reply after 8k, prose / code | 68 / 83 | 129 / 183 |
| the reply after 32k, prose / code | 68 / 80 | 124 / 172 |
| 8 agents on one 32k document: all have their first token | 108 s* | 7.0 s |
| 8 agents together while a 25,600-token prompt is read | 2* | 93 |
| that prompt's first token | 11.6 s* | 6.1 s |

\* From 26 December, on main with #60. 0.8.3 has the same NemoChonk code.

In the second round a draft can be copied from the first one, so with few agents it can be up to twice as fast from one run to the next. With `NC_BLK8=1`, one agent without drafting goes from 94 to 135 tok/s.

The mean KL against 0.8.3's kernels is 0.0018 to 0.0024 with all the kernels on (0.8.3 against itself at another step size has 0.0020), and 0.0026 to 0.0029 with `NC_BLK8=1`.

## The changes

"Alone" means that change against the main of its day, on the same machine. 18 to 22 build on each other, so there each row is measured on top of the one before.

| | Change | Switch | Alone | Replies |
|--:|---|---|---|---|
| 1 | a request that ends with its first token no longer spoils the drafts of others ([#63](https://github.com/Incept5-AI/inferd/pull/63)) | | 71% of the drafts kept instead of 61% in that case | same |
| 2 | the drafter computes a row only as far as it's used ([#64](https://github.com/Incept5-AI/inferd/pull/64)) | | prompts +3 to 4% with drafting | same |
| 3 | `nc_wread` loads a row before it writes ([#65](https://github.com/Incept5-AI/inferd/pull/65)) | on, `NC_FUSE_AHEAD` | 1 agent +6% | same bits |
| 4 | both top-k selections without their serial parts ([#66](https://github.com/Incept5-AI/inferd/pull/66)) | on, `NC_TOPK_SG` | 1 agent +4% | same bits |
| 5 | the gated-delta part of a decode step in one kernel ([#67](https://github.com/Incept5-AI/inferd/pull/67)) | on, `NC_GDP_STEP` | 1 agent +3% | same bits |
| 6 | independent kernels run side by side ([#68](https://github.com/Incept5-AI/inferd/pull/68)) | on, `NC_BESIDE` | +5 to 8% | same bits |
| 7 | the GPU starts on a step while it's being encoded ([#69](https://github.com/Incept5-AI/inferd/pull/69)) | on, `NC_EARLY_COMMIT` | 1 agent +3% | same bits |
| 8 | `run.sh` counts the memory of a prompt step ([#70](https://github.com/Incept5-AI/inferd/pull/70)) | | | |
| 9 | `fv51_test` cleans up after itself ([#71](https://github.com/Incept5-AI/inferd/pull/71)) | | | |
| 10 | output head and router read once a step | `NC_BLK=1` | 64 agents 640 -> 751 tok/s | rounding |
| 11 | every bf16 matrix in those blocks | `NC_BLK=2` | 16 agents 287 -> 458 tok/s | rounding |
| 12 | the experts' second matrix by column | `NC_MOE_LAYOUT=1` | 64 agents 640 -> 697 tok/s | rounding |
| 13 | the experts' first matrix in blocks as well | `NC_MOE_LAYOUT=2` | 64 agents 640 -> 830 tok/s | rounding |
| 14 | the keys of a row spread over the cores | `NC_ATT_CHUNK=1` | one stream 60 -> 68 tok/s, prompts +7% | rounding |
| 15 | the indexer scores prompts on the tensor units | `NC_IX_MMA=1` | 32k prompt 3,229 -> 3,713 tok/s | rounding |
| 16 | a faster gated-delta scan for prompts | `NC_GDP_SUM4=2` | 8k prompt 3,627 -> 4,198 tok/s | rounding |
| 17 | prompts and replies take turns | `NC_PF_TURNS=15` | 3 drafting agents beside a 25,600-token prompt 0.3 -> 8.6 tok/s each | rounding |
| 18 | drafts for more than four requests | `NC_DRAFT_SEQS=64` | 16 agents 304 -> 391 tok/s | plain decoding's, up to near-ties |
| 19 | as many drafts as they're worth | `NC_DRAFT_DEPTH=7` | 1 agent 80 -> 91 tok/s | the same |
| 20 | a one-bit output head for drafts | `NC_DRAFT_HEAD=1` | 64 agents 750 -> 824 tok/s | the same |
| 21 | taking drafts back costs no GPU pass | | 64 agents 824 -> 906 tok/s | same bits |
| 22 | drafts copied from earlier in the request | `NC_DRAFT_COPY=1` | 16 agents that send code back 576 -> 864 tok/s | as 18 |
| 23 | one K/V budget for all agents | `--kv GiB` | 128 agents x 262,144 start in 109 GiB instead of being refused | same bits, unless a text had to be read again |
| 24 | a text that several prompts begin with is read and held once | with `--kv` | 8 agents on one 32k document have all answered after 14 s instead of 104 | same bits, except a last chunk of under 17 rows |
| 25 | keys that many agents share are scored once | `NC_IX_MMA=1` with `--kv` | 64 agents on one 30k document +5% | rounding |
| 26 | a second question about a text doesn't read it again | with `--kv` | its first token after 0.6 s instead of 9.3 (30k tokens) | same bits |
| 27 | contexts up to 1M tokens cost no extra memory | with `--kv` | 128 agents x 1M start in 109 GiB instead of 134 | same bits |
| 28 | the dense weights in 8 bits | `NC_BLK8=1` | 1 agent 95 -> 136 tok/s with the kernels above | approximate: KL 0.0026 to 0.0029 |

"Rounding" is the same arithmetic with the sums in another order: KL at most 0.0024 against main's kernels, where main against itself at another step size has 0.0020.

## What I couldn't test

- I don't have Xcode on that Mac. I built with the Command Line Tools and compiled the kernels from source at start, so the four new files (`nc_blk`, `nc_moe`, `nc_att`, `nc_head`) haven't been through `xcrun metal` yet.
- NemoChonk-Flash, other Macs, and 8-bit K/V together with everything else.
- The DGX Spark. Its `nc_server.cpp` is generated from the same source and `nc_port.py --check` passes, but I can't build or run it.
