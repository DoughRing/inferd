# NemoChonk Nano on the Mac: the whole patch

A branch to read and try, not a pull request: it is 6,400 lines on v0.8.2. The parts are meant to come as separate pull requests, in
whatever order suits the maintainers. Measured on a Mac Studio M5 Ultra (64 GPU cores, 256 GB), macOS 27.2.1.

## Build and run

The Command Line Tools are enough: the kernels in `kernels/model/nc_*.metal` and `nemochonk.metal` are compiled at start (0.3 s). The
matrix-unit library comes from the 0.8.1 release, because 0.8.2's `nemochonk.metallib` does not load on macOS 27.2.1.

```bash
cd backends/metal
NC_METALLIB=<0.8.1 release>/build/nemochonk.metallib OUT=build zsh tools/mk_nano.sh nc_server nc_test
NX_DENSE=3 MTP=1 ./run.sh start --model nemochonk --agents 256 --context 1048576 --kv 110
```

| Switch | Meaning |
|---|---|
| `NX_FAST=0` | the shipped kernels |
| `NX_DENSE` | dense weights in memory: 0 as stored, 1 the same bf16 in blocks (default), 3 int8 with a scale per 32 weights |
| `--kv GiB` | one budget of K/V memory for all agents; prompt starts that several requests share are held once |
| `MTP=1` | drafting, up to 7 deep, for up to 64 requests (`NX_DRAFT_MAX`) |
| `NX_DEC_MIN`, `NX_DUE_MS` | least share of the time for running replies (0.25); queue order of prompts (5 ms a token) |
| `INFERD_NC_THINK_HISTORY=0` | the template's own history. This branch shows the empty think block before earlier replies, so a next turn reads only the new messages |

## What is in it

| Part | Files | Output against v0.8.2 |
|---|---|---|
| Token picking in parallel, without a sort | `src/core/fast_pick.h`, `srv_proto.h` | same tokens |
| Experts, attention, recurrent scan and output head for small steps and prompts | `kernels/model/nc_fast.metal`, `nc_att.metal`, `nc_head.metal` | rounding |
| Dense weights in blocks of 32 outputs x 64 columns, bf16 or int8 | `kernels/model/nc_w8.metal` | bf16: rounding; int8: approximate |
| Drafting for up to 64 requests, by what a draft is worth | `draft_policy.h`, `kernels/model/nc_mtp.metal`, `nc_server.mm` | plain decoding's tokens, up to ties |
| K/V blocks behind a table, shared prompt starts, one budget | `kv_pool.h`, `kernels/model/nc_share.metal`, `nc_server.mm` | same bits as separate memory |
| Prompts and replies in turns, order by deadline, saved states on the way through long prompts | `nc_server.mm` | same tokens for a request |
| A trial of the undocumented register layouts of `matmul2d` at start, with slower kernels to fall back on | `nc_share.metal`, `model.h` | |

## Not ready for `main`

- The `NX_*` switches read the environment directly; `tools/knob_lint.py` rejects that. Most would go or be registered.
- `nc_server.mm` has moved far from what `nc_port.py` can turn into the Spark's server.
- Not measured: NemoChonk-Flash (its paths are kept, not run), M5 Max and smaller Macs, `KV8`, your logits reference.
