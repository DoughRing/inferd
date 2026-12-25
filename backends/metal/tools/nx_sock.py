#!/usr/bin/env python3
"""nx_sock.py: drive nc_server over its own socket, token by token (no front end, no tokenizer). Run it through gpu.sh.

  nx_sock.py speed   BIN TOKS --mtp 0,1 -n 16 --gen 192        tok/s of n requests at once, per server configuration
  nx_sock.py depths  BIN TOKS -n 16 --gen 192 --depths 0,1,2   the same, one server: every depth decodes the same replies from the
                                                               same place, after one prefill (a build with -DNX_TUNE)
  nx_sock.py same    BIN TOKS -n 4 --gen 192                   the same requests without and with drafts: equal replies, or the
                                                               first difference with the two logits' margin there
  nx_sock.py cases   BIN TOKS --env NX_FAST=0 --env NX_DEPTH=3 cancels, stop tokens, context end, max_tokens, resumed turns, seeds,
                                                               copied drafts: every reply the same without and with drafts. NX_FAST=0:
                                                               a row's bits do not depend on its step while that has <= 16 rows
  nx_sock.py long    BIN TOKS -n 8 --long 30000                decoding speed of n requests while a long prompt loads
  nx_sock.py cross   BIN TOKS                                  drafts stop while more than NX_DRAFT_MAX=4 requests decode, and must be
                                                               as good after as in a run where they never stopped (-DNX_TUNE build)

BIN: the folder with nc_server. --env NAME=VALUE for the server (several). Every server is started and stopped here.
"""
import argparse, json, os, re, select, shutil, socket, statistics, subprocess, sys, tempfile, time

MODEL = os.environ["NC_MODEL"]  # the checkpoint folder


class Server:
    def __init__(self, bin_dir, mtp, agents, ctx, env, log):
        self.dir = tempfile.mkdtemp(prefix="nx", dir="/tmp")
        self.sock = os.path.join(self.dir, "s")
        self.log = open(log, "a")
        self.log.write(f"\n### nc_server mtp={mtp} agents={agents} ctx={ctx} env={env}\n")
        self.log.flush()
        self.logname, at = log, os.path.getsize(log)
        e = dict(os.environ, **env)
        t = time.time()
        self.p = subprocess.Popen([os.path.join(bin_dir, "nc_server"), MODEL, self.sock, str(agents), str(ctx), "512", str(mtp)], stderr=self.log, env=e)
        while b"listening on" not in open(log, "rb").read()[at:]:
            if self.p.poll() is not None:
                sys.exit(f"nc_server ended at start (rc {self.p.returncode}): see {log}")
            time.sleep(0.1)
        self.start_s = time.time() - t
        self.c = socket.socket(socket.AF_UNIX)
        self.c.connect(self.sock)
        self.buf = b""
        self.r, self.next_id = {}, 1

    def send(self, tokens, gen, **kw):
        i = self.next_id
        self.next_id += 1
        self.r[i] = dict(id=i, t=[], at=[], done=None, sent=time.monotonic(), n=len(tokens), lp=[])
        self.c.sendall((json.dumps(dict(id=i, tokens=tokens, max_tokens=gen, temperature=kw.pop("temperature", 0), **kw)) + "\n").encode())
        return i

    def cancel(self, i):
        self.c.sendall((json.dumps(dict(id=i, op="cancel")) + "\n").encode())

    def pump(self, wait=0.2):
        if not select.select([self.c], [], [], wait)[0]:
            if self.p.poll() is not None:
                sys.exit(f"nc_server ended (rc {self.p.returncode}): see {self.logname}")
            return
        d = self.c.recv(1 << 20)
        if not d:
            sys.exit(f"nc_server closed the connection: see {self.logname}")
        now = time.monotonic()
        self.buf += d
        *lines, self.buf = self.buf.split(b"\n")
        for l in lines:
            if not l:
                continue
            v = json.loads(l)
            r = self.r.get(v.get("id"))
            if r is None or "ka" in v:
                continue
            for t in v.get("t", []):
                r["t"].append(t)
                r["at"].append(now)
            if "lp" in v or "logprobs" in v:
                r["lp"].append(v.get("lp", v.get("logprobs")))
            if "done" in v:
                r["done"] = v["done"]
                r["end"] = v
                r["t_done"] = now

    def wait(self, ids, until=None, timeout=600):
        t = time.monotonic()
        while not (until() if until else all(self.r[i]["done"] for i in ids)):
            self.pump()
            if time.monotonic() - t > timeout:
                sys.exit("timed out")
        return [self.r[i] for i in ids]

    def stop(self):
        self.c.close()
        self.p.terminate()
        self.p.wait()
        self.log.close()
        shutil.rmtree(self.dir, ignore_errors=True)


def rates(rs):
    """tok/s from the first request to the last token, and while all of them decode"""
    n = sum(len(r["t"]) for r in rs)
    t0, t1 = min(r["sent"] for r in rs), max(r["at"][-1] for r in rs)
    a, b = max(r["at"][0] for r in rs), min(r["at"][-1] for r in rs)
    mid = sum(1 for r in rs for x in r["at"] if a < x <= b)
    return n / (t1 - t0), mid / (b - a) if b > a else 0.0


def costs(log, at, n):
    """from the server's log since byte `at`: the mean round with all n requests decoding and no prompt rows"""
    rows = [[float(x) for x in re.findall(r"-?\d+\.\d+", l)] for l in open(log, errors="replace").read()[at:].split("\n") if "step log:" in l]
    rows = [r for r in rows if len(r) == 10 and r[8] == 0 and r[7] == n]
    if not rows:
        return "no full rounds logged"
    m = [sum(c) / len(rows) for c in zip(*rows)]
    wall = m[1] + m[2] + m[3] + m[6]
    return "round %.2f ms (drafter %.2f, step %.2f, host %.2f), %.0f rows, %.2f tokens a request, %.1f tok/s" % (
        wall, m[5], m[4] - m[5], wall - m[4], m[0], m[9] / n, m[9] / wall * 1e3)


def load(f):
    return [list(map(int, l.split())) for l in open(f) if l.strip()]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["speed", "depths", "same", "cases", "long", "cross"])
    ap.add_argument("bin")
    ap.add_argument("toks")
    ap.add_argument("-n", default="16")
    ap.add_argument("--gen", type=int, default=192)
    ap.add_argument("--mtp", default="0,1")
    ap.add_argument("--depths", default="0,1,2,3")
    ap.add_argument("--agents", type=int, default=0)
    ap.add_argument("--ctx", type=int, default=8192)
    ap.add_argument("--env", action="append", default=[])
    ap.add_argument("--log", default="/tmp/nx_sock.log")
    ap.add_argument("--long", type=int, default=30000)
    ap.add_argument("--temp", type=float, default=0.0)
    ap.add_argument("--save", default="")
    a = ap.parse_args()
    env = dict(x.split("=", 1) for x in a.env)
    P = load(a.toks)
    ns = [int(x) for x in a.n.split(",")]
    agents = a.agents or max(ns + [16 if a.cmd == "cases" else 1])
    mk = lambda mtp, agents=agents, ctx=a.ctx, **kw: Server(a.bin, mtp, agents, ctx, dict(env, **kw), a.log)
    sampling = (lambda i: dict(temperature=a.temp, top_p=0.95, top_k=64, seed=1000 + i)) if a.temp else (lambda i: {})

    if a.cmd == "speed":
        for mtp in a.mtp.split(","):
            s = mk(int(mtp))
            for n in ns:
                rs = s.wait([s.send(P[i % len(P)], a.gen, **sampling(i)) for i in range(n)])
                tot, dec = rates(rs)
                print(f"mtp={mtp} n={n:3d}: {tot:7.1f} tok/s with the prompts, {dec:7.1f} tok/s while all decode", flush=True)
                if a.save:
                    json.dump([r["t"] for r in rs], open(f"{a.save}-mtp{mtp}-n{n}.json", "w"))
            s.stop()

    if a.cmd == "depths":
        f = tempfile.mktemp(prefix="nxd", dir="/tmp")
        open(f, "w").write("1")
        s = mk(1, NX_DEPTH_FILE=f)
        for n in ns:
            rs = s.wait([s.send(P[i % len(P)], 40) for i in range(n)])
            ref = [r["t"] for r in rs]
            for k, d in enumerate(a.depths.split(",")):
                open(f, "w").write(d)
                at = os.path.getsize(a.log)
                rs = s.wait([s.send(P[i % len(P)] + ref[i][: k + 1], a.gen, **sampling(i)) for i in range(n)])
                tot, dec = rates(rs)
                cached = sum(r["end"]["cached"] > 0 for r in rs)
                print(f"depth={d} n={n:3d}: {tot:7.1f} tok/s in all, {dec:7.1f} tok/s while all decode; {cached} resumed | " + costs(a.log, at, n), flush=True)
        s.stop()
        os.unlink(f)

    if a.cmd == "same":
        # plain, drafted, and as the yardstick plain again with three more requests beside them: the kernels a row takes depend
        # on how many rows share its step, and activations are bf16, so logits move a little whenever the batch does
        def noise(x, y):
            d = []
            for p, q in zip(x, y):
                for j in range(min(len(p["t"]), len(q["t"]))):
                    if p["t"][j] != q["t"][j]:
                        break
                    d.append(abs(p["lp"][j][0] - q["lp"][j][0]))
            d.sort()
            return f"rms {(sum(v * v for v in d) / len(d)) ** 0.5:.4f}, 99% under {d[int(len(d) * 0.99)]:.4f}, max {d[-1]:.4f} ({len(d)} tokens)" if d else "none"

        def first(x, y):
            out = []
            for i, (p, q) in enumerate(zip(x, y)):
                k = next((j for j in range(min(len(p["t"]), len(q["t"]))) if p["t"][j] != q["t"][j]), None)
                if k is not None:
                    top = p["lp"][k][1]
                    out.append((i, k, top[1] - top[3]))
            return out
        for n in ns:
            got = []
            for mtp, m in ((0, n), (1, n), (0, n + 3)):
                s = mk(mtp, agents=n + 3)
                got.append(s.wait([s.send(P[i % len(P)], a.gen, logprobs=2, **sampling(i)) for i in range(m)])[:n])
                s.stop()
            for what, x in (("drafted", got[1]), (f"plain with {n + 3} requests", got[2])):
                f = first(got[0], x)
                print(f"same n={n}: plain against {what}: {n - len(f)} of {n} replies equal over {a.gen} tokens; chosen token's logprob differs by {noise(got[0], x)}")
                for i, k, m in f:
                    print(f"    request {i} first differs at token {k}, where plain's top two are {m:.4f} apart")
            sys.stdout.flush()

    if a.cmd == "cases":
        ref = {}
        # both with the drafter loaded, so that a row takes the same kernels; the first never drafts
        for mtp, kw in ((0, dict(NX_DRAFT_MAX="0")), (1, {})):
            s = mk(1, **kw)
            out = {}
            # 1. four requests, two cancelled on the way; the others must not notice
            ids = [s.send(P[i], 120) for i in range(4)]
            s.wait(ids, until=lambda: all(len(s.r[i]["t"]) >= 20 for i in ids))
            for i in ids[1::2]:
                s.cancel(i)
            rs = s.wait(ids)
            out["cancel"] = [(r["done"], r["t"] if r["done"] != "cancelled" else None) for r in rs]
            # 2. stop tokens in the middle of a reply (tokens of the first reply, so many fall inside an accepted draft)
            base = ref["cancel"][0][1] if ref else rs[0]["t"]
            for cut in range(30, 60, 3):
                st = base[cut]
                want = base.index(st)
                r = s.wait([s.send(P[0], 120, stop=[st])])[0]
                out[f"stop{cut}"] = (r["done"], r["end"].get("stop_tok"), len(r["t"]) == want, r["end"]["c"], r["t"])
                # 3. the next turn resumes on that slot: the reply so far, its stop token and new text
                nxt = P[0] + r["t"] + [st] + P[8][:23]
                q = s.wait([s.send(nxt, 40)])[0]
                out[f"next{cut}"] = (q["done"], q["end"]["cached"] > len(P[0]) - 40, q["t"])
            # 4. max_tokens of 1 .. 5: the last round may not overshoot
            for g in range(1, 6):
                r = s.wait([s.send(P[1], g)])[0]
                out[f"max{g}"] = (r["done"], len(r["t"]), r["t"])
            # 5. sampled replies with a seed, alone and three at once
            for k in (1, 3):
                rs = s.wait([s.send(P[10 + i], 100, temperature=0.9, top_p=0.95, top_k=40, seed=77 + i) for i in range(k)])
                out[f"seed{k}"] = [r["t"] for r in rs]
            # 6. penalties: a request whose sampler state moves with every token
            r = s.wait([s.send(P[14], 100, temperature=0.7, seed=5, repetition_penalty=1.1, frequency_penalty=0.3)])[0]
            out["penalty"] = (r["done"], r["t"])
            # 7. a text and its beginning again: the reply copies the text, and so do the drafts (NX_COPY)
            for i in (20, 21):
                r = s.wait([s.send(P[i][:500] + P[i][1:80], 200)])[0]
                out[f"copy{i}"] = (r["done"], r["t"])
            s.stop()
            # 8. a context that ends where the reply does (prompt + max_tokens = context), for every length mod 4
            s = mk(1, agents=2, ctx=2048, **kw)
            for d in range(5):
                p = (P[2] * 3)[:1980 + d]
                r = s.wait([s.send(p, 2048 - len(p))])[0]
                out[f"ctx{d}"] = (r["done"], len(r["t"]), r["t"])
            s.stop()
            if mtp == 0:
                ref = out
                continue
            bad = 0
            for k in ref:
                x, y = ref[k], out[k]
                if x == y:
                    continue
                bad += 1
                print(f"  {k}: differs\n    plain   {str(x)[:300]}\n    drafted {str(y)[:300]}")
            print(f"cases: {len(ref) - bad} of {len(ref)} the same without and with drafts")

    if a.cmd == "long":
        n = ns[0]
        for mtp in a.mtp.split(","):
            s = mk(int(mtp), agents=max(n + 1, a.agents), ctx=max(a.ctx, a.long + 1024))
            ids = [s.send(P[i], 7000) for i in range(n)]
            s.wait(ids, until=lambda: all(len(s.r[i]["t"]) >= 40 for i in ids))
            count = lambda lo, hi: sum(1 for i in ids for x in s.r[i]["at"] if lo < x <= hi)
            t0 = time.monotonic()
            while time.monotonic() - t0 < 4:
                s.pump()
            t1 = time.monotonic()
            big = [t for p in P for t in p][: a.long]
            b = s.send(big, 8)
            s.wait([b], until=lambda: s.r[b]["t"], timeout=400)
            t2 = s.r[b]["at"][0]
            gaps = []
            for i in ids:
                x = [t1] + [v for v in s.r[i]["at"] if t1 < v <= t2] + [t2]
                gaps.append(max(q - p for p, q in zip(x, x[1:])))
            print(f"long mtp={mtp} n={n}: before {count(t0, t1) / (t1 - t0):.1f} tok/s; while {len(big)} prompt tokens load ({t2 - t1:.1f} s): "
                  f"{count(t1, t2) / (t2 - t1):.1f} tok/s, longest pause {max(gaps):.2f} s", flush=True)
            for i in ids:
                s.cancel(i)
            s.wait(ids)
            s.stop()


    if a.cmd == "cross":
        res = []
        for crowd in (False, True):
            f = tempfile.mktemp(prefix="nxt", dir="/tmp")
            s = mk(1, agents=8, NX_DRAFT_MAX="4", NX_TRACE=f, NX_DEPTH="2", NX_COPY="0")
            ids = [s.send(P[i], 500) for i in range(3)]
            s.wait(ids, until=lambda: all(len(s.r[i]["t"]) >= 120 for i in ids))
            if crowd:
                s.wait([s.send(P[i], 90) for i in range(3, 7)])
            at = os.path.getsize(f)
            seen = [len(s.r[i]["t"]) for i in ids]
            rs = s.wait(ids)
            t = [l.split() for l in open(f).read()[at:].split("\n") if l and int(l.split()[0]) in ids]
            res.append([r["t"] for r in rs])
            print(f"cross {'with four more for a while' if crowd else 'three alone'}: from token {seen} on, {len(t)} drafted rounds, "
                  f"{sum(int(l[3]) for l in t) / len(t):.3f} drafts kept a round", flush=True)
            s.stop()
            os.unlink(f)
        print(f"  replies equal in both runs: {[x == y for x, y in zip(*res)]}")


if __name__ == "__main__":
    main()
