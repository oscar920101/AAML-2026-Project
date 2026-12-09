#!/bin/bash
# Build the bitstream exactly like `make prog` (bootloader, then the unmodified
# build_SoC.tcl), but without programming the board. Useful for timing
# experiments while the board is busy with something else.
#
#   usage: tools/hw_build_only.sh [log file]
#   output: Platform/build/out.bit and Platform/build/reports/ (as make prog)
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
P=$ROOT/Platform
LOG=${1:-$P/build/hw_build_only.log}
VIVADO_SETTINGS=${VIVADO_SETTINGS:-$HOME/Xilinx/Vivado/2024.1/settings64.sh}
RISCV_BIN=${RISCV_BIN:-$HOME/riscv64-unknown-elf-gcc-10.1.0-2020.08.2-x86_64-linux-ubuntu14/bin}
export PATH=$RISCV_BIN:$PATH
source "$VIVADO_SETTINGS" > /dev/null
mkdir -p "$P/build/hw" "$(dirname "$LOG")"
{
  make -C "$P/hw/boot" all BUILD_DIR="$P/build/boot"
  cd "$P/build/hw"
  vivado -mode batch -source "$P/hw/build_SoC.tcl" -notrace -nolog -nojournal
  awk '/WNS\(ns\)/ {getline; getline; print "WNS", $1; exit}' "$P/build/reports/post_route_timing_summary.rpt"
} > "$LOG" 2>&1
tail -1 "$LOG"
