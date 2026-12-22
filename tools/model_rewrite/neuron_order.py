#!/usr/bin/env python3
"""Make neuron_order.txt (pass 11) from recorded activations.

usage: neuron_order.py act.npy neuron_order.txt

act.npy: a pickled dict {(sample, block): bool array [tokens, hidden]}, true
where the FFN 1 output differs from its zero point (recorded in the host
simulation with the 5 public samples and the original neuron order).

Neurons are sorted by the number of 25-token passes in which they are active
(the unit the sparse GEMM loads columns for), then by the number of active
tokens. Neuron 0 stays first: TFLM uses scale[0] for all channels. The order
affects only speed, never the result.
"""
import sys

import numpy as np

act = np.load(sys.argv[1], allow_pickle=True).item()
samples = sorted({s for s, _ in act})
with open(sys.argv[2], "w") as f:
    for block in sorted({b for _, b in act}):
        A = [act[s, block] for s in samples]
        tokens = sum(a.mean(0) for a in A)
        passes = sum(np.array([a[p:p + 25].any(0) for p in range(0, a.shape[0], 25)]).mean(0)
                     for a in A)
        perm = np.lexsort((-tokens, -passes))
        f.write(" ".join(map(str, np.r_[0, perm[perm != 0]])) + "\n")
