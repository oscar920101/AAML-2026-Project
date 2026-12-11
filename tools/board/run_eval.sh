#!/bin/bash
# Grading-style evaluation on the board: build the software from the working
# tree with the committed project.mk, then run all 5 samples (menu key 't').
#
#   usage: tools/board/run_eval.sh <name>
#
#   env (all optional):
#     DEFS      extra APP_DEFINES, e.g. "-DOP_PROFILE -DMODEL_SAMPLE_LIMIT=1"
#     BIT       bitstream (default: Platform/build/out.bit, from `make prog`)
#     UNTIL     UART text that ends the run (default "Total for"; a
#               MODEL_SAMPLE_LIMIT build does not print it: use e.g.
#               "npu_ewise calls" with OP_PROFILE)
#     LOG_DIR   where logs go (default: $FINAL/logs/runs)
#     RISCV_BIN RISC-V gcc bin directory (default: the course toolchain in $HOME)
#     VIVADO_SETTINGS  Vivado settings64.sh (default: ~/Xilinx/Vivado/2024.1/...)
#   where $FINAL is the directory that contains the repo.
#
# Output: <LOG_DIR>/final_<name>.log (UART text: PASS lines, cycles, time) and
# final_<name>.log.console (run_board.py output). The last lines printed are
#   <name> pass=<n> cycles: <per sample> <total>
#   Time (75000000 Hz): <ms> ms      <- the number we compare (wall-clock)
set -u
NAME=${1:?usage: run_eval.sh <name>}
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
FINAL=$(dirname "$ROOT")
BIT=${BIT:-$ROOT/Platform/build/out.bit}
LOG_DIR=${LOG_DIR:-$FINAL/logs/runs}
RISCV_BIN=${RISCV_BIN:-$HOME/riscv64-unknown-elf-gcc-10.1.0-2020.08.2-x86_64-linux-ubuntu14/bin}
VIVADO_SETTINGS=${VIVADO_SETTINGS:-$HOME/Xilinx/Vivado/2024.1/settings64.sh}
DEFS=${DEFS:-}
UNTIL=${UNTIL:-Total for}
mkdir -p "$LOG_DIR"
LOG=$LOG_DIR/final_$NAME.log
export PATH=$RISCV_BIN:$PATH

# 1. software build (project.mk as committed; DEFS go in through APP_DEFINES)
BUILD_LOG=$LOG_DIR/final_$NAME.build
if [ -n "$DEFS" ]; then
  make -C "$ROOT/Platform" sw_build -j16 APP_DEFINES="$DEFS" > "$BUILD_LOG" 2>&1
else
  make -C "$ROOT/Platform" sw_build -j16 > "$BUILD_LOG" 2>&1
fi
rc=$?
echo "sw_build exit=$rc (log: $BUILD_LOG)"
if [ $rc -ne 0 ]; then grep -E 'error|Error' "$BUILD_LOG" | head -20; exit 1; fi

# 2. board run (reprograms the FPGA, uploads main.bin, presses 't')
source "$VIVADO_SETTINGS" > /dev/null
python3 "$ROOT/tools/board/run_board.py" --bin "$ROOT/Platform/build/sw/main.bin" \
  --bit "$BIT" --log "$LOG" --keys t --until "$UNTIL" --timeout 7200 --cold \
  > "$LOG.console" 2>&1
echo "BOARD_EXIT=$?" >> "$LOG.console"

# 3. summary
echo "$NAME pass=$(grep -c 'ALL OUTPUTS PASS' "$LOG") cycles: $(grep 'Cycles' "$LOG" | tr -d '\r' | awk '{printf "%s ", $2}')"
grep -E 'Time \(' "$LOG" | tr -d '\r' | tail -1
grep -E 'BOARD_EXIT' "$LOG.console"
