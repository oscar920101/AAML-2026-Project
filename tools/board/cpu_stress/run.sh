#!/bin/bash
# CPU stress test on the board, compared with the same program built on the
# host. Run it after any CPU or cache change (with the matching bitstream).
#
#   usage: tools/board/cpu_stress/run.sh [name]      (about 5 minutes)
#
#   env (all optional):
#     BIT       bitstream (default: Platform/build/out.bit, from `make prog`)
#     PORT      UART (default /dev/ttyUSB1)
#     LOG_DIR   where logs go (default: <repo>/../logs/runs)
#     RISCV_BIN, VIVADO_SETTINGS   as in run_eval.sh
#
# It temporarily copies cpu_stress.cc into Platform/sw/project/ and adds a
# lab-menu item 'z' to proj_menu.cc; both are undone on exit (also on Ctrl-C).
# Prints STRESS_MATCH or STRESS_MISMATCH with a diff.
set -u
NAME=${1:-stress}
HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$HERE/../../.." && pwd)
BIT=${BIT:-$ROOT/Platform/build/out.bit}
PORT=${PORT:-/dev/ttyUSB1}
LOG_DIR=${LOG_DIR:-$(dirname "$ROOT")/logs/runs}
RISCV_BIN=${RISCV_BIN:-$HOME/riscv64-unknown-elf-gcc-10.1.0-2020.08.2-x86_64-linux-ubuntu14/bin}
VIVADO_SETTINGS=${VIVADO_SETTINGS:-$HOME/Xilinx/Vivado/2024.1/settings64.sh}
export PATH=$RISCV_BIN:$PATH
PROJ=$ROOT/Platform/sw/project
MENU=$PROJ/proj_menu.cc
LOG=$LOG_DIR/${NAME}_stress.log
WORK=$(mktemp -d)
mkdir -p "$LOG_DIR"
[ -f "$BIT" ] || { echo "no bitstream $BIT (run make prog, or set BIT)"; exit 1; }
[ -e "$PROJ/cpu_stress.cc" ] && { echo "$PROJ/cpu_stress.cc already exists"; exit 1; }

# 1. expected values from the host build
g++ -O2 -o "$WORK/stress_host" "$HERE/cpu_stress.cc" || exit 1
"$WORK/stress_host" | grep -E '^(FIRST|OP[0-7]|STRESS_|PRINTF)' > "$WORK/expect.txt"

# 2. temporary menu item, undone on exit
cp "$MENU" "$WORK/proj_menu.cc"
trap 'cp "$WORK/proj_menu.cc" "$MENU"; rm -f "$PROJ/cpu_stress.cc"; rm -rf "$WORK"' EXIT
cp "$HERE/cpu_stress.cc" "$PROJ/cpu_stress.cc"
sed -i 's/^namespace {$/void cpu_stress_run(void);\n\nnamespace {/' "$MENU"
sed -i "s/^\(    MENU_ITEM('r', .*warm_reboot),\)$/\1\n    MENU_ITEM('z', \"CPU stress (temp)\", cpu_stress_run),/" "$MENU"
grep -q "cpu_stress_run)" "$MENU" || { echo "could not add the menu item to $MENU"; exit 1; }

make -C "$ROOT/Platform" sw_build -j16 > "$LOG.build" 2>&1 \
  || { echo "sw_build failed (log: $LOG.build)"; exit 1; }

# 3. board run: main menu 'l' (lab menu), then 'z'
source "$VIVADO_SETTINGS" > /dev/null
python3 -B "$ROOT/tools/board/run_board.py" --bin "$ROOT/Platform/build/sw/main.bin" \
  --bit "$BIT" --port "$PORT" --log "$LOG" --keys lz --until STRESS_DONE \
  --timeout 900 --cold > "$LOG.console" 2>&1
echo "board exit=$? (log: $LOG)"

grep -a -E '^(FIRST|OP[0-7]|STRESS_|PRINTF)' "$LOG" | tr -d '\r' | grep -v STRESS_DONE > "$WORK/board.txt"
grep -v STRESS_DONE "$WORK/expect.txt" > "$WORK/expect2.txt"
if [ -s "$WORK/board.txt" ] && diff "$WORK/expect2.txt" "$WORK/board.txt"; then
  echo "STRESS_MATCH ($(wc -l < "$WORK/board.txt") values)"
else
  echo "STRESS_MISMATCH (board vs host above; empty board output = crash or hang)"
  exit 1
fi
