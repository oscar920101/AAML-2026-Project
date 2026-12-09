// Passes 1 and 2: memory-layout rewrites (no arithmetic changes).
#include "passes.h"

namespace rewrite {

// Pass 1, fold RESHAPEs next to a TRANSPOSE:
//   FC -> t_a -> RESHAPE -> t_b -> TRANSPOSE   becomes  FC -> t_a -> TRANSPOSE
//   TRANSPOSE -> t_a -> RESHAPE -> t_b -> FC   becomes  TRANSPOSE -> t_b -> FC
// A RESHAPE only reinterprets the shape of a contiguous buffer. The TRANSPOSE
// kernel (tflm_patches/.../transpose.cc) takes its 4-D shape from whichever
// side has as many dimensions as the permutation.
int FoldReshapes(Graph& G) {
  int n = 0;
  for (int k = 0; k < (int)G.g.operators.size(); ++k) {
    if (G.Code(k) != BuiltinOperator_RESHAPE) continue;
    const int ta = G.Op(k).inputs[0], tb = G.Op(k).outputs[0];
    if (!G.SingleUse(ta) || !G.SingleUse(tb) || G.ProducerOf(ta) < 0) continue;
    const int pk = G.ProducerOf(ta), ck = G.consumers[tb][0];
    OperatorT& p = G.Op(pk);
    OperatorT& c = G.Op(ck);
    const BuiltinOperator pc = G.Code(pk), cc = G.Code(ck);
    if (pc == BuiltinOperator_FULLY_CONNECTED && cc == BuiltinOperator_TRANSPOSE &&
        c.inputs[0] == tb) {
      c.inputs[0] = ta;  // TRANSPOSE reads the FC output directly
    } else if (pc == BuiltinOperator_TRANSPOSE && cc == BuiltinOperator_FULLY_CONNECTED &&
               p.outputs[0] == ta) {
      p.outputs[0] = tb;  // TRANSPOSE writes the FC input directly
    } else {
      continue;
    }
    G.drop[k] = true;
    ++n;
  }
  G.Compact();
  return n;
}

namespace {

// TRANSPOSE with the constant permutation [0, 2, 1, 3] (heads <-> tokens)
bool IsHeadTranspose(Graph& G, int k) {
  if (k < 0 || G.drop[k] || G.Code(k) != BuiltinOperator_TRANSPOSE || G.Op(k).inputs.size() != 2)
    return false;
  std::vector<int32_t> perm;
  return G.ConstI32(G.Op(k).inputs[1], &perm) && perm == std::vector<int32_t>{0, 2, 1, 3};
}

}  // namespace

// Pass 2, fold the [0, 2, 1, 3] TRANSPOSEs around each BATCH_MATMUL into the
// custom op AAML_HEAD_BMM (Platform/sw/project/head_bmm.cc), which reads and
// writes each head's column block in place:
//   [1, T, H*D] -> TRANSPOSE -> [1, H, T, D] -> BATCH_MATMUL   (operand folded)
//   BATCH_MATMUL -> [1, H, T, D] -> TRANSPOSE -> [T, H*D]      (output folded)
// custom_options: {0, adj_y, H, fold}, fold bits: 1 = lhs, 2 = rhs, 4 = output.
int FoldHeadTransposes(Graph& G) {
  int n = 0;
  for (int k = 0; k < (int)G.g.operators.size(); ++k) {
    if (G.Code(k) != BuiltinOperator_BATCH_MATMUL) continue;
    OperatorT& b = G.Op(k);
    const auto* opt = b.builtin_options.AsBatchMatMulOptions();
    if (!opt || opt->adj_x) continue;
    uint8_t fold = 0;
    int heads = 0;
    int new_in[2] = {b.inputs[0], b.inputs[1]}, new_out = b.outputs[0];
    std::vector<int> dead;
    for (int i = 0; i < 2; ++i) {
      const int t = b.inputs[i];
      const int pk = G.ProducerOf(t);
      if (!G.SingleUse(t) || !IsHeadTranspose(G, pk)) continue;
      const auto& shp = G.Tensor(t).shape;  // [1, H, T, D]
      if (shp.size() != 4 || shp[0] != 1) continue;
      heads = shp[1];
      new_in[i] = G.Op(pk).inputs[0];
      fold |= (i == 0) ? 1 : 2;
      dead.push_back(pk);
    }
    const int to = b.outputs[0];
    if (G.SingleUse(to)) {
      const int ck = G.consumers[to][0];
      const auto& shp = G.Tensor(to).shape;
      if (IsHeadTranspose(G, ck) && G.Op(ck).inputs[0] == to && shp.size() == 4 && shp[0] == 1) {
        heads = shp[1];
        new_out = G.Op(ck).outputs[0];
        fold |= 4;
        dead.push_back(ck);
      }
    }
    if (!fold) continue;
    const uint8_t adj_y = opt->adj_y ? 1 : 0;
    MakeCustom(G, k, "AAML_HEAD_BMM", {new_in[0], new_in[1]}, {new_out},
               {0, adj_y, (uint8_t)heads, fold});
    for (int d : dead) G.drop[d] = true;
    ++n;
  }
  G.Compact();
  return n;
}

}  // namespace rewrite
