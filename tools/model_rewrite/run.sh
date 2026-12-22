#!/bin/bash
# Rebuild Platform/sw/models/bert_medium_int8_fold.tflite from the stock model
# (see README.md here). Extra arguments (e.g. --no-cls) go to the tool; OUT=
# writes somewhere else. Needs the TFLM tree from "make sw_build"
# (Platform/build/sw/src) for the flatbuffers and schema headers.
set -e
cd "$(dirname "$0")"
SRC=../../Platform/build/sw/src
M=../../Platform/sw/models
OUT=${OUT:-$M/bert_medium_int8_fold.tflite}
mkdir -p build
g++ -O2 -std=c++17 -I"$SRC" -I"$SRC/third_party/flatbuffers/include" \
    -I"$SRC/third_party/gemmlowp" -I"$SRC/third_party/ruy" \
    -o build/rewrite_model main.cc pass_layout.cc pass_attention.cc pass_cls_row.cc \
    pass_layernorm.cc pass_const.cc pass_slice.cc pass_attnsm.cc pass_order.cc pass_neurons.cc pass_selfattn.cc pass_attnout.cc pass_refrow.cc cleanup.cc \
    "$SRC/tensorflow/lite/kernels/internal/quantization_util.cc"
./build/rewrite_model --order neuron_order.txt --heads head_order.txt --refs ref_rows.txt "$@" "$M/bert_medium_int8.tflite" "$OUT"
