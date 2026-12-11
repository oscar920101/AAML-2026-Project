#!/usr/bin/env python3
"""Write a copy of public_testbench.h with the 5 samples in reverse order.

Inputs, masks and golden outputs are reversed together, so a binary built
from the copy still passes, but has different test data at the same
addresses: a stand-in for a hidden test set (used by rerun_test.sh).

usage: reverse_samples.py <in.h> <out.h>
"""
import sys

ARRAYS = ("public_input_ids", "public_attention_mask", "public_golden_output")
NUM_SAMPLES = 5


def reverse_rows(text, name):
    """Reverse the second-level { ... } rows of the array initializer `name`."""
    start = text.index(name)
    open_brace = text.index("{", start)
    depth, i, rows, row_start, end = 0, open_brace, [], None, None
    while end is None:
        ch = text[i]
        if ch == "{":
            depth += 1
            if depth == 2:
                row_start = i
        elif ch == "}":
            if depth == 2:
                rows.append(text[row_start:i + 1])
            depth -= 1
            if depth == 0:
                end = i
        i += 1
    if len(rows) != NUM_SAMPLES:
        sys.exit("%s: expected %d rows, found %d" % (name, NUM_SAMPLES, len(rows)))
    body = "{\n    " + ",\n    ".join(reversed(rows)) + ",\n}"
    return text[:open_brace] + body + text[end + 1:]


def main():
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    with open(sys.argv[1]) as f:
        src = f.read()
    for name in ARRAYS:
        src = reverse_rows(src, name)
    with open(sys.argv[2], "w") as f:
        f.write(src)


if __name__ == "__main__":
    main()
