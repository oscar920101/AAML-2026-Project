#!/bin/bash
# Bit-exactness check of a rewritten model against the stock model on random
# inputs, plus the 5 golden samples, all in the host simulation.
#
#   usage: tools/host_sim/compare_models.sh [N] [model_b.tflite]
#     N        random inputs (default 200)
#     model_b  absolute path (default: the MODEL_FILE in Platform/sw/project.mk)
#
# Builds host_sim twice (stock model, then model B), runs `host_sim -r N` with
# both (same pseudo-random inputs: random token ids; masks = a leading run of
# 1s of random length, random 0/1 every 4th trial), and diffs the raw output
# bytes. Prints IDENTICAL / DIFFERENT, then model B's golden results.
set -u
N=${1:-200}
MB=${2:-}
HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$HERE/../.." && pwd)
TMP=$(mktemp -d)
cd "$HERE"

build() {  # build host_sim with model $1 (empty = project.mk default)
  rm -f build/host_sim
  if [ -n "$1" ]; then make -j16 MODEL="$1" > "$TMP/build.log" 2>&1
  else make -j16 > "$TMP/build.log" 2>&1; fi
  if [ ! -x build/host_sim ]; then
    echo "host_sim build failed:"; grep -E 'error|Error' "$TMP/build.log" | head -10; exit 1
  fi
  grep -o 'incbin "[^"]*"' build/model_data.S
}

build "$ROOT/Platform/sw/models/bert_medium_int8.tflite"
./build/host_sim -r "$N" | grep '^trial' > "$TMP/a.txt"
build "$MB"
./build/host_sim -r "$N" | grep '^trial' > "$TMP/b.txt"

echo "trials: $(wc -l < "$TMP/a.txt") / $(wc -l < "$TMP/b.txt"), distinct outputs: $(cut -d: -f2 "$TMP/b.txt" | sort -u | wc -l)"
if [ "$(wc -l < "$TMP/a.txt")" -eq "$N" ] && cmp -s "$TMP/a.txt" "$TMP/b.txt"; then
  echo IDENTICAL
else
  echo DIFFERENT; diff "$TMP/a.txt" "$TMP/b.txt" | head -6
fi
./build/host_sim 5 | grep -E 'Total|Invoke failed|LUTs built in Invoke'
rm -rf "$TMP"
