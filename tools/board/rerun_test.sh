#!/bin/bash
# Repeated `make run` check: program the FPGA once, then run 4 times without
# reprogramming, like a grader who runs the public and then hidden tests:
#
#   make prog -> run A -> run A -> run B -> run A      (every run must be 5/5 PASS)
#
# A is the normal build of the working tree; B is the same code built with the
# 5 samples in reverse order (other data at the same addresses, a stand-in for
# a hidden test set). Run it after any CPU, cache or boot change (NOTES.md
# round 28: the course D-cache kept stale lines across the UART reset).
#
#   usage: tools/board/rerun_test.sh [name]          (about 25 minutes)
#
#   env (all optional):
#     BIT       bitstream (default: Platform/build/out.bit, from `make prog`;
#               it must be built from this tree)
#     PORT      UART (default /dev/ttyUSB1)
#     LOG_DIR   where logs go (default: <repo>/../logs/runs)
#     RISCV_BIN, VIVADO_SETTINGS   as in run_eval.sh
#
# Output: one line per run, e.g.
#   == run 1: pass=5 Total PASS: 5 Total FAIL: 0 Time (95000000 Hz): 674 ms
set -u
NAME=${1:-rerun}
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
BIT=${BIT:-$ROOT/Platform/build/out.bit}
PORT=${PORT:-/dev/ttyUSB1}
LOG_DIR=${LOG_DIR:-$(dirname "$ROOT")/logs/runs}
RISCV_BIN=${RISCV_BIN:-$HOME/riscv64-unknown-elf-gcc-10.1.0-2020.08.2-x86_64-linux-ubuntu14/bin}
VIVADO_SETTINGS=${VIVADO_SETTINGS:-$HOME/Xilinx/Vivado/2024.1/settings64.sh}
export PATH=$RISCV_BIN:$PATH
TB=$ROOT/Platform/sw/models/public_testbench.h
WORK=$(mktemp -d)
LOG=$LOG_DIR/$NAME
mkdir -p "$LOG_DIR"
[ -f "$BIT" ] || { echo "no bitstream $BIT (run make prog, or set BIT)"; exit 1; }

# Always put the original testbench back, even on Ctrl-C.
cp "$TB" "$WORK/testbench_orig.h"
trap 'cp "$WORK/testbench_orig.h" "$TB"; rm -rf "$WORK"' EXIT

build() {   # build <tag>: sw_build, copy main.bin to $WORK/<tag>.bin
  make -C "$ROOT/Platform" sw_build -j16 > "$LOG.sw$1.log" 2>&1 \
    || { echo "sw_build $1 failed (log: $LOG.sw$1.log)"; exit 1; }
  cp "$ROOT/Platform/build/sw/main.bin" "$WORK/$1.bin"
}
build A
python3 "$ROOT/tools/board/reverse_samples.py" "$WORK/testbench_orig.h" "$TB" || exit 1
build B
cp "$WORK/testbench_orig.h" "$TB"
cmp -s "$WORK/A.bin" "$WORK/B.bin" && { echo "A and B are identical: reversing failed"; exit 1; }

source "$VIVADO_SETTINGS" > /dev/null
python3 -B "$ROOT/tools/board/rerun_runs.py" --port "$PORT" "$BIT" "$LOG" \
  "$WORK/A.bin" "$WORK/A.bin" "$WORK/B.bin" "$WORK/A.bin" || exit 1

fail=0
for k in 0 1 2 3; do
  f=${LOG}_run$k.log
  pass=$(grep -a -c 'ALL OUTPUTS PASS' "$f")
  [ "$pass" = 5 ] || fail=1
  echo "== run $k: pass=$pass $(grep -a -E 'Total PASS|Total FAIL' "$f" | tr -d '\r' | tr '\n' ' ')$(grep -a 'Time (' "$f" | tr -d '\r' | tail -1)"
done
[ $fail = 0 ] && echo "RERUN_OK" || { echo "RERUN_FAILED (logs: ${LOG}_run*.log)"; exit 1; }
