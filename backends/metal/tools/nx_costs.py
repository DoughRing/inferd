#!/usr/bin/env python3
"""nx_costs.py LOG...: per server start in an nc_server log (NC_STEP_LOG=N), the mean of the rounds where the most requests decode"""
import re, sys
for f in sys.argv[1:]:
    head, rows = "", []
    def show():
        if rows:
            top = max(r[7] for r in rows)
            r = [x for x in rows if x[7] == top and x[8] == 0] or rows
            m = [sum(c) / len(r) for c in zip(*r)]
            wall = m[1] + m[2] + m[3] + m[6]
            print("%-46s %5.1f decoding, %5.1f rows, %6.1f tokens | round %6.2f ms: drafter %5.2f, step %6.2f, host %.2f | %6.1f tok/s (%d logs)" % (
                head, m[7], m[0], m[9], wall, m[5], m[4] - m[5], wall - m[4], m[9] / wall * 1e3, len(r)))
    for l in open(f, errors="replace").read().replace("\r", "\n").split("\n"):
        if l.startswith("### nc_server"):
            show()
            e = eval(l.split("env=")[1])
            head, rows = re.search(r"mtp=\d", l)[0] + " " + " ".join(f"{k}={v}" for k, v in e.items() if k != "NC_STEP_LOG"), []
        elif l.startswith("### end"):
            show()
            head, rows = l[8:], []
        n = [float(x) for x in re.findall(r"-?\d+\.\d+", l)]
        if "step log:" in l and len(n) == 10:
            rows.append(n)
    show()
