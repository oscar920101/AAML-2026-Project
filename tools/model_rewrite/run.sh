#!/bin/bash
# Rebuild Platform/sw/models/bert_medium_int8_fold.tflite from the original model
# (see rewrite_model.cc). Extra arguments (e.g. --no-bmm) go to the tool.
# Needs the TFLM tree from "make sw_build" (Platform/build/sw/src) for the
# flatbuffers and schema headers.
set -e
cd "$(dirname "$0")"
SRC=../../Platform/build/sw/src
M=../../Platform/sw/models
OUT=${OUT:-$M/bert_medium_int8_fold.tflite}
mkdir -p build
g++ -O2 -std=c++17 -I"$SRC" -I"$SRC/third_party/flatbuffers/include" \
    -o build/rewrite_model rewrite_model.cc
./build/rewrite_model "$@" "$M/bert_medium_int8.tflite" "$OUT"
