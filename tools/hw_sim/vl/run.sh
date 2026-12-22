#!/bin/bash
# Fast RTL check with Verilator (same vectors as ../run.sh, which stays the
# reference). usage: run.sh [first last]   env: STALL LAT MAXOUT SEED (tb.cc)
set -e
cd "$(dirname "$0")"; mkdir -p build; cd build
S=../../../../Platform/hw/srcs
if [ ../../gen_tests.cc -nt gen_tests ]; then
  g++ -O2 -std=c++17 -I ../../../../Platform/build/sw/src/third_party/gemmlowp -o gen_tests ../../gen_tests.cc
  ./gen_tests > gen.log
fi
verilator --cc --exe --build -O3 --x-assign fast -Wno-fatal -Wno-lint -Wno-TIMESCALEMOD -CFLAGS "-O2" \
  --top-module NPU --Mdir obj ../dsp48e1_stub.v $S/NPU.v $S/npu_*.v ../tb.cc -o tb > vl.log 2>&1 || { grep -E "Error|error" vl.log | head; exit 1; }
./obj/tb "$@"
