// Pass 9: AAML_ATTN_PRE -> SOFTMAX becomes AAML_ATTN_PRE version 2, which
// returns SOFTMAX(C) itself (Platform/sw/project/attn_pre.cc).
//
// The pattern: an AAML_ATTN_PRE (version 1, from pass 3) whose output C is
// read only by an int8 -> int8 SOFTMAX. The new op keeps the ATTN_PRE inputs
// (S, mask, c1, c2) and writes the SOFTMAX output; its options are the
// version-1 options with the version byte set to 2, followed by C's
// quantization and the softmax beta. The kernel computes the softmax
// parameters from those with TFLM's own CalculateSoftmaxParams, so the
// arithmetic is the stock one; on the NPU the chain table becomes the ROWOP
// input remap and C is never stored.
#include <cstdio>

#include "passes.h"

namespace rewrite {

int FoldAttnSoftmax(Graph& G) {
  int folded = 0;
  for (int k = 0; k < (int)G.g.operators.size(); ++k) {
    if (!G.IsCustom(k, "AAML_ATTN_PRE")) continue;
    OperatorT& pre = G.Op(k);
    if (pre.custom_options.size() < 4 + 16 || pre.custom_options[0] != 1) continue;
    if (pre.outputs.size() != 1) continue;
    const int c = pre.outputs[0];
    if (!G.SingleUse(c)) continue;
    const int s = G.consumers[c][0];
    if (G.Code(s) != BuiltinOperator_SOFTMAX) continue;
    OperatorT& sm = G.Op(s);
    if (sm.inputs.size() != 1 || sm.outputs.size() != 1 || sm.inputs[0] != c) continue;
    const auto* so = sm.builtin_options.AsSoftmaxOptions();
    if (!so) continue;
    const int y = sm.outputs[0];
    Quant qc;
    if (G.Tensor(c).type != TensorType_INT8 || G.Tensor(y).type != TensorType_INT8 ||
        !PerTensorQuant(G.Tensor(c), &qc))
      continue;
    Options o;
    o.bytes.assign(pre.custom_options.begin(), pre.custom_options.begin() + 4 + 16);
    o.bytes[0] = 2;
    o.Q(qc);
    const float beta = so->beta;
    o.Raw4(&beta);
    pre.custom_options = o.bytes;
    pre.outputs = {y};
    G.drop[s] = true;
    printf("pass 9: AAML_ATTN_PRE + SOFTMAX -> %s (beta %g)\n", G.Tensor(y).name.c_str(),
           (double)beta);
    ++folded;
  }
  if (folded) G.Compact();
  return folded;
}

}  // namespace rewrite
