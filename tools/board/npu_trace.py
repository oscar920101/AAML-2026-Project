#!/usr/bin/env python3
"""Summarize the NPU launch trace of a -DNPU_TRACE -DOP_PROFILE board run.

    python3 tools/board/npu_trace.py <final_<name>.log> [--top N]

The firmware prints one line per (node, engine, flags, size), for the last
profiled sample:
    [TRACE] <node> <builtin code> <op> <flags> <a> <b> <c> <count> <sum> <min> <max>
op 1 = GEMM (a, b, c = M, K, N), 2 = EWISE (a = rows, c = cols), 3 = ROWOP
(a = rows, c = cols); the cycles are the NPU's own op cycles (WAIT's value).

For each line this prints simple lower bounds and how far the op is from them:
  compute  GEMM : ceil(M/25) * ceil(N/GW) * K cycles (25 x 8 DSP array, one k
                  per cycle; GW = 16 channels per group in packed mode, i.e.
                  w_off == 0 and W not transposed, else 8)
           EWISE: rows * cols / 4 (one quad per cycle), twice that for a chain
           ROWOP: rows * cols / 4 per pass (rough; the engine has 2-3 passes)
  memory   bytes read / 4 (the NPU's AXI read data is 32 bit; reads and writes
           use separate channels, so the larger side counts)
"excess" = sum - count * max(bound): the cycles above the simple bound, the
most a perfect engine could save on that line.
"""
import re
import sys

F_BIAS, F_WTRANS, F_XKEEP = 1, 2, 4
EW_CHAIN_BIT = None  # set from npu.h below if found


def ceil(a, b):
    return -(-a // b)


def load_flags():
    # NPU_EW_CHAIN from npu.h, so the script follows the driver
    import os
    h = os.path.join(os.path.dirname(__file__), "../../Platform/sw/project/npu.h")
    try:
        for line in open(h):
            m = re.match(r"#define NPU_EW_CHAIN\s+\(?(\d+)u?\s*<<\s*(\d+)", line)
            if m:
                return int(m.group(1)) << int(m.group(2))
            m = re.match(r"#define NPU_EW_CHAIN\s+(\d+)u", line)
            if m:
                return int(m.group(1))
    except OSError:
        pass
    return None


def bounds(node, op, fl, a, b, c, chain_bit):
    if op == 1:  # GEMM
        M, K, N = a, b, c
        # packed needs w_off == 0 and W not transposed: FULLY_CONNECTED (int8
        # weights are symmetric); the attention BMMs have a W offset (plain)
        packed = node == "FULLY_CONNECTED" and not (fl & F_WTRANS)
        gw = 16 if packed else 8
        comp = ceil(M, 25) * ceil(N, gw) * K
        rd = (0 if fl & F_XKEEP else M * K) + N * K + (4 * N if fl & F_BIAS else 0)
        wr = M * N
        return comp, max(rd, wr) / 4
    if op == 2:  # EWISE
        n = a * c
        chain = chain_bit is not None and (fl & chain_bit)
        return n / 4 * (2 if chain else 1), 2 * n / 4
    if op == 3:  # ROWOP
        n = a * c
        return n / 4, n / 4
    return 0, 0


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)
    top = 40
    if "--top" in sys.argv:
        top = int(sys.argv[sys.argv.index("--top") + 1])
    chain_bit = load_flags()
    rows = []
    for line in open(sys.argv[1], errors="replace"):
        m = re.match(r"\[TRACE\] (\S+) (-?\d+) (\d+) (\d+) (\d+) (\d+) (\d+) (\d+) (\d+) (\d+) (\d+)", line)
        if not m:
            continue
        node = m.group(1)
        code, op, fl, a, b, c, cnt, s, mn, mx = (int(x) for x in m.groups()[1:])
        if node == "-":
            node = {9: "FULLY_CONNECTED"}.get(code, "builtin%d" % code)
        comp, mem = bounds(node, op, fl, a, b, c, chain_bit)
        lb = max(comp, mem)
        rows.append(dict(node=node, op={1: "GEMM", 2: "EWISE", 3: "ROWOP"}.get(op, str(op)),
                         fl=fl, a=a, b=b, c=c, cnt=cnt, sum=s, mn=mn, mx=mx,
                         comp=comp, mem=mem, excess=s - cnt * lb,
                         eff=(cnt * lb / s) if s else 0))
    if not rows:
        print("no [TRACE] lines (build with DEFS=\"-DOP_PROFILE -DNPU_TRACE\")")
        sys.exit(1)
    total = sum(r["sum"] for r in rows)
    print("NPU op cycles in the trace: %d (%d lines, %d launches)" %
          (total, len(rows), sum(r["cnt"] for r in rows)))

    by_node = {}
    for r in rows:
        k = (r["node"], r["op"])
        t = by_node.setdefault(k, [0, 0, 0])
        t[0] += r["sum"]; t[1] += r["cnt"]; t[2] += r["excess"]
    print("\nby node and engine")
    print("%-20s %-6s %10s %6s %7s %10s" % ("node", "engine", "cycles", "share", "calls", "excess"))
    for (n, o), (s, cnt, ex) in sorted(by_node.items(), key=lambda kv: -kv[1][0]):
        print("%-20s %-6s %10d %5.1f%% %7d %10d" % (n, o, s, 100.0 * s / total, cnt, ex))

    hdr = "%-18s %-5s %5s %5s %5s %5s %6s %9s %8s %8s %8s %5s %9s" % (
        "node", "eng", "flags", "a", "b", "c", "calls", "cycles", "avg", "comp", "mem",
        "eff", "excess")
    for title, key in (("largest excess (cycles above the simple bound)", "excess"),
                       ("largest total cycles", "sum")):
        print("\n" + title)
        print(hdr)
        for r in sorted(rows, key=lambda r: -r[key])[:top]:
            print("%-18s %-5s %5d %5d %5d %5d %6d %9d %8d %8d %8d %4.0f%% %9d" % (
                r["node"][:18], r["op"], r["fl"], r["a"], r["b"], r["c"], r["cnt"], r["sum"],
                r["sum"] // max(r["cnt"], 1), r["comp"], r["mem"], 100 * r["eff"], r["excess"]))


if __name__ == "__main__":
    main()
