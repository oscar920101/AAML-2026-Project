#!/bin/bash
# Build test vectors and run the NPU RTL testbench with Vivado xsim.
#   tools/hw_sim/run.sh [0|1]     argument = STALL: 1 (default) adds random
#                                 AXI stalls, 0 runs without them
# Needs Vivado on PATH (source <Vivado>/settings64.sh) and the TFLM tree
# (Platform/build/sw/src, created by "make sw_build") for the gemmlowp headers.
set -e
cd "$(dirname "$0")"
mkdir -p build
cd build
g++ -O2 -std=c++17 -I ../../../Platform/build/sw/src/third_party/gemmlowp -o gen_tests ../gen_tests.cc
./gen_tests
S=../../../Platform/hw/srcs
# npu_ram.v instantiates DSP48E1: link the unisims library (and glbl)
xvlog -nolog ../tb_npu.v $S/NPU.v $S/npu_gemm.v $S/npu_axi_rd.v $S/npu_axi_wr.v \
      $S/npu_requant.v $S/npu_ram.v $S/npu_ln.v $S/npu_rowop.v $S/npu_sparse.v \
      "$XILINX_VIVADO/data/verilog/src/glbl.v"
xelab -nolog -O3 -L unisims_ver -generic_top "STALL=${1:-1}" -generic_top "NCASES=$(cat ncases.txt)" \
      tb_npu glbl -s tb_snap
time xsim -nolog tb_snap -R
