#!/bin/bash
# Lock-step check of dcache_pro.v against an older version: both get the same
# random CPU / MMU / NPU / memory traffic, every output is compared each cycle.
# usage: run.sh [git ref of the reference version] [cycles] [seed]
set -e
cd "$(dirname "$0")"; REF=${1:-ca07dda}; I=Platform/hw/srcs/sources_1/imports; ROOT=$(git rev-parse --show-toplevel)
mkdir -p build; cd build; rm -rf new.v old.v
for f in dcache_pro way_32Bx512 tag_block18b data_block32B lru_1b DistributedRAM SDPBRAMD; do
  sed '/`timescale/d' "$ROOT/$I/$f.v" >> new.v; echo >> new.v
  git show "$REF:$I/$f.v" | sed '/`timescale/d' >> old.v; echo >> old.v
done
for m in $(grep -ohE "^module +\w+" old.v | awk '{print $2}'); do sed -i -E "s/\b$m\b/ref_$m/g" old.v; done
verilator --cc --exe --build -O3 --x-assign fast -Wno-fatal -Wno-lint -CFLAGS -O2 --top-module dcache_eq --Mdir obj \
  ../dcache_eq.v new.v old.v ../tb.cc -o tb > vl.log 2>&1 || { grep -iE "error" vl.log | head; exit 1; }
./obj/tb "${2:-20000000}" "${3:-1}"
