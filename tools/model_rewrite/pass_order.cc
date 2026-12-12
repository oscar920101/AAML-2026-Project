// Pass 10: FULLY_CONNECTEDs that read the same input run back to back.
//
// In the two non-uniform attention layers the Q, K and V projections read the
// same LayerNorm output, but V's FC comes after Q·Kᵀ and the score chain. This
// pass moves such an FC to right after the earlier FCs on the same input. The
// NPU driver then finds the input still in the GEMM's X banks and skips
// reading it again (X_KEEP, npu.cc).
//
// Only the execution order changes; every op computes the same values from
// the same inputs. The move is valid because the moved FC's inputs (the shared
// input and its constant weights and bias) all exist before its new position,
// and every reader of its output comes after its old position, hence after
// the new one. No op modifies its inputs, so the ops it is moved past see the
// same tensors as before.
#include <algorithm>
#include <cstdio>

#include "passes.h"

namespace rewrite {

int GroupSharedInputFcs(Graph& G) {
  int moved = 0;
  for (int k = 0; k < (int)G.g.operators.size(); ++k) {
    if (G.Code(k) != BuiltinOperator_FULLY_CONNECTED) continue;
    const std::vector<int32_t>& in = G.Op(k).inputs;
    if (in.empty() || in[0] < 0 || G.IsConst(in[0])) continue;
    const int x = in[0];
    // inputs other than x must be constants (weights, bias), so they exist
    // anywhere
    bool const_rest = true;
    for (size_t i = 1; i < in.size(); ++i)
      if (in[i] >= 0 && !G.IsConst(in[i])) const_rest = false;
    if (!const_rest) continue;
    // the first earlier FC on x, then past the run of FCs on x after it
    int p = -1;
    for (int j = 0; j < k; ++j)
      if (G.Code(j) == BuiltinOperator_FULLY_CONNECTED && G.Op(j).inputs[0] == x) {
        p = j + 1;
        break;
      }
    if (p < 0) continue;
    while (p < k && G.Code(p) == BuiltinOperator_FULLY_CONNECTED && G.Op(p).inputs[0] == x) ++p;
    if (p == k) continue;
    // move op k to position p (ops p .. k-1 shift down by one)
    std::rotate(G.g.operators.begin() + p, G.g.operators.begin() + k,
                G.g.operators.begin() + k + 1);
    G.Index();
    ++moved;
  }
  return moved;
}

}  // namespace rewrite
