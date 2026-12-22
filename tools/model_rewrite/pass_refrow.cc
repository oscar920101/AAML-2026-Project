// Pass 14: reference rows for LayerNorm outputs.
//
// ref_file has one line per AAML_LAYER_NORM in execution order: "-", or one
// int8 per column (made by ref_rows.py from recorded activations). The row is
// appended to the op's custom_options. The kernels compute the products of the
// FULLY_CONNECTEDs on that output with x - ref and a bias that includes ref's
// part (Platform/sw/project/npu.h, "Reference rows"), so for any row the
// output is the same integer sum. It only affects speed.
#include <cstdio>
#include <fstream>
#include <sstream>

#include "passes.h"

namespace rewrite {

int AddReferenceRows(Graph& G, const char* ref_file) {
  std::ifstream f(ref_file);
  if (!f) { fprintf(stderr, "cannot open %s\n", ref_file); return -1; }
  int added = 0;
  for (int k = 0; k < (int)G.g.operators.size(); ++k) {
    if (!G.IsCustom(k, "AAML_LAYER_NORM")) continue;
    std::string line;
    if (!std::getline(f, line)) { fprintf(stderr, "%s: too few lines\n", ref_file); return -1; }
    OperatorT& op = G.Op(k);
    if (line == "-" || op.custom_options[0] != 2) continue;
    std::istringstream is(line);
    std::vector<uint8_t> row;
    for (int v; is >> v;) {
      if (v < -128 || v > 127) { fprintf(stderr, "%s: value %d\n", ref_file, v); return -1; }
      row.push_back((uint8_t)(int8_t)v);
    }
    if ((int)row.size() != G.Tensor(op.outputs[0]).shape.back()) {
      fprintf(stderr, "%s: a row has %zu values\n", ref_file, row.size());
      return -1;
    }
    op.custom_options.insert(op.custom_options.end(), row.begin(), row.end());
    ++added;
  }
  return added;
}

}  // namespace rewrite
