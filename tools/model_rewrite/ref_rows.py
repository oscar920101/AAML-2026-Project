#!/usr/bin/env python3
"""Make ref_rows.txt (pass 14) from recorded LayerNorm outputs.

usage: ref_rows.py ln.npy ref_rows.txt

ln.npy: a pickled dict {(sample, n): int8 array [tokens, columns]}, the output
of the n-th LayerNorm in execution order (recorded in the host simulation with
the 5 public samples).

Column k is skipped in a pass (25 tokens) if all its values are ref[k], so
ref[k] is the value for which that happens most often. A LayerNorm where the
skipped columns cannot save time gets "-": the GEMM on it needs 4 cycles per
column and 16-channel group to read W, and one per column of each pass to
compute, so only passes 5 of 125 tokens can win. The row affects only speed.
"""
import sys

import numpy as np

out = np.load(sys.argv[1], allow_pickle=True).item()
samples = sorted({s for s, _ in out})
with open(sys.argv[2], "w") as f:
    for n in sorted({n for _, n in out}):
        X = [out[s, n].astype(int) for s in samples]
        passes = [x[p:p + 25] for x in X for p in range(0, x.shape[0], 25)]
        K = X[0].shape[1]
        cnt = np.zeros((K, 256), int)
        for q in passes:
            k = np.flatnonzero((q == q[0]).all(0))
            cnt[k, q[0, k] + 128] += 1
        ref = cnt.argmax(1) - 128
        cost = [sum((x[p:p + 25] != ref).any(0).sum() for p in range(0, x.shape[0], 25)) for x in X]
        full = K * ((X[0].shape[0] + 24) // 25)
        gain = np.mean([full - max(c, 4 * K) for c in cost]) / full
        f.write(" ".join(map(str, ref)) + "\n" if gain > 0.02 else "-\n")
        print("LayerNorm %2d: columns per pass %s of %d, gain %.1f%%" % (
            n, [round(c / (full / K), 1) for c in cost], K, 100 * gain))
