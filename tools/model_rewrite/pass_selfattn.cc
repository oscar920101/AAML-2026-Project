// Pass 12: AAML_HEAD_BMM (Q x K^T) -> AAML_ATTN_PRE version 2 -> AAML_HEAD_BMM
// (P x V) becomes one AAML_SELF_ATTN (Platform/sw/project/self_attn.cc).
//
// The scores and the softmax must have no other reader, Q, K, V and the
// output must be folded ([.., T, H * D]), and the mask must be a constant with
// one value (pass 7). The new op gets the quantization of the tensors that
// disappear, so its kernel computes the parameters of the three ops with
// TFLM's own functions: same arithmetic, same output for any input. Having
// the three in one op lets the kernel skip the softmax and the product of a
// head whose softmax inputs are all equal.
#include <cstdio>

#include "passes.h"

namespace rewrite {

int FoldSelfAttention(Graph& G) {
  int folded = 0;
  for (int k = 0; k < (int)G.g.operators.size(); ++k) {
    if (!G.IsCustom(k, "AAML_ATTN_PRE")) continue;
    OperatorT& pre = G.Op(k);
    const auto& po = pre.custom_options;
    if (po.size() < 4 + 3 * 8 + 4 || po[0] != 2 || pre.inputs.size() != 4) continue;
    const int s = pre.inputs[0], mask = pre.inputs[1], p = pre.outputs[0];
    if (!G.SingleUse(s) || !G.SingleUse(p)) continue;
    const int a = G.ProducerOf(s), b = G.consumers[p][0];
    if (a < 0 || !G.IsCustom(a, "AAML_HEAD_BMM") || !G.IsCustom(b, "AAML_HEAD_BMM")) continue;
    OperatorT &oa = G.Op(a), &ob = G.Op(b);
    const auto &ca = oa.custom_options, &cb = ob.custom_options;   // adj_x, adj_y, H, folds
    if (ca.size() < 4 || cb.size() < 4 || ob.inputs[0] != p) continue;
    if (ca[0] || ca[1] != 1 || ca[3] != 3) continue;   // Q x K^T, both folded, S not
    if (cb[0] || cb[1] != 0 || cb[3] != 6 || cb[2] != ca[2]) continue;   // P x V, V and O folded
    const int q = oa.inputs[0], kk = oa.inputs[1], v = ob.inputs[1], o = ob.outputs[0];
    if (G.Tensor(q).shape.back() != G.Tensor(v).shape.back() ||
        G.Tensor(q).shape != G.Tensor(kk).shape)
      continue;
    if (!G.IsConst(mask)) continue;
    const auto& mb = G.m.buffers[G.Tensor(mask).buffer]->data;
    bool same = true;
    for (uint8_t x : mb) same &= x == mb[0];
    Quant qs, qp;
    if (!same || !PerTensorQuant(G.Tensor(s), &qs) || !PerTensorQuant(G.Tensor(p), &qp)) continue;
    // no op between the three may depend on the order: O is computed at b,
    // where Q and K are still the same tensors (ops never modify inputs)
    Options opt;
    opt.U8(1); opt.U8(ca[2]); opt.U8(0); opt.U8(0);
    opt.Q(qs);
    opt.bytes.insert(opt.bytes.end(), po.begin() + 4, po.begin() + 4 + 3 * 8);   // A, B, C
    opt.Q(qp);
    opt.bytes.insert(opt.bytes.end(), po.begin() + 4 + 3 * 8, po.begin() + 4 + 3 * 8 + 4);  // beta
    const int c1 = pre.inputs[2], c2 = pre.inputs[3];
    MakeCustom(G, b, "AAML_SELF_ATTN", {q, kk, v, mask, c1, c2}, {o}, opt.bytes);
    G.drop[a] = G.drop[k] = true;
    printf("pass 12: self-attention -> %s\n", G.Tensor(o).name.c_str());
    ++folded;
  }
  if (folded) G.Compact();
  return folded;
}

}  // namespace rewrite
