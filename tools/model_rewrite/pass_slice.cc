// Pass 8: a STRIDED_SLICE that copies its whole input is removed when its
// only readers are FULLY_CONNECTED data inputs.
//
// After pass 4 the last encoder output has one row ([1, 1, 512]), so the
// classifier's STRIDED_SLICE [:, 0, :] keeps every element: begin 0, stride 1,
// as many output elements as input elements. Its output bytes are then the
// input bytes in the same order; only the shape differs ([1, 512]).
// FULLY_CONNECTED does not use its input's shape: TFLM takes the batch count
// from the output shape and the depth from the filter (fully_connected.h),
// so the FC can read the slice's input directly.
#include <cstdio>

#include "passes.h"

namespace rewrite {

namespace {

size_t Elements(const TensorT& t) {
  size_t n = 1;
  for (int d : t.shape) n *= (size_t)d;
  return n;
}

bool SameQuant(const TensorT& a, const TensorT& b) {
  const bool qa = a.quantization && !a.quantization->scale.empty();
  const bool qb = b.quantization && !b.quantization->scale.empty();
  if (qa != qb) return false;
  if (!qa) return true;
  return a.quantization->scale == b.quantization->scale &&
         a.quantization->zero_point == b.quantization->zero_point;
}

// true if op k is a STRIDED_SLICE whose output is its input, byte for byte
bool IdentitySlice(Graph& G, int k) {
  OperatorT& op = G.Op(k);
  if (op.inputs.size() != 4 || op.outputs.size() != 1) return false;
  const auto* so = op.builtin_options.AsStridedSliceOptions();
  if (!so || so->ellipsis_mask != 0 || so->new_axis_mask != 0) return false;
  const int x = op.inputs[0], y = op.outputs[0];
  if (x < 0 || y < 0 || G.IsConst(x)) return false;
  const TensorT& tx = G.Tensor(x);
  const TensorT& ty = G.Tensor(y);
  if (tx.type != ty.type || !SameQuant(tx, ty)) return false;
  if (Elements(tx) != Elements(ty) || Elements(tx) == 0) return false;
  std::vector<int32_t> begin, strides;
  if (!G.ConstI32(op.inputs[1], &begin) || !G.ConstI32(op.inputs[3], &strides)) return false;
  if (begin.size() != tx.shape.size() || strides.size() != tx.shape.size()) return false;
  for (size_t i = 0; i < begin.size(); ++i) {
    // a set begin_mask bit means "from the start" whatever begin holds
    const bool from_start = (so->begin_mask >> i) & 1;
    if (!from_start && begin[i] != 0) return false;
    if (strides[i] != 1) return false;
  }
  // begin 0 and stride 1 on every axis, and no element dropped: the output is
  // the input's first Elements(x) elements, i.e. all of them, in order
  return true;
}

}  // namespace

int RemoveIdentitySlices(Graph& G) {
  int removed = 0;
  for (int k = 0; k < (int)G.g.operators.size(); ++k) {
    if (G.Code(k) != BuiltinOperator_STRIDED_SLICE || !IdentitySlice(G, k)) continue;
    const int x = G.Op(k).inputs[0], y = G.Op(k).outputs[0];
    if (G.IsGraphIo(y) || G.consumers[y].empty()) continue;
    bool ok = true;
    for (int c : G.consumers[y]) {
      OperatorT& co = G.Op(c);
      if (G.Code(c) != BuiltinOperator_FULLY_CONNECTED || co.inputs.empty() || co.inputs[0] != y)
        ok = false;
      for (size_t i = 1; i < co.inputs.size(); ++i)
        if (co.inputs[i] == y) ok = false;
    }
    if (!ok) continue;
    for (int c : G.consumers[y]) G.Op(c).inputs[0] = x;
    G.drop[k] = true;
    printf("pass 8: removed identity STRIDED_SLICE %s -> %s\n", G.Tensor(x).name.c_str(),
           G.Tensor(y).name.c_str());
    ++removed;
  }
  if (removed) G.Compact();
  return removed;
}

}  // namespace rewrite
