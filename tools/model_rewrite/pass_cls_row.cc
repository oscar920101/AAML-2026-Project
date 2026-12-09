// Pass 4: the last layer on the [CLS] row only (allowed by the TAs).
//
// The classifier reads only row 0 of the last encoder output, through
// STRIDED_SLICE [:, 0, :]. The ops in front of that slice (last output
// projection, residual ADD, LayerNorms, FFN) are row-wise: output row i depends
// only on input row i. That region R is grown backwards from the slice. Each
// of its non-constant inputs that carries the token axis ([1, T, *] or [T, *])
// and comes from outside R is replaced by its row 0 (a new STRIDED_SLICE), and
// the tensors produced inside R get a token extent of 1.
#include <cstdio>
#include <set>

#include "passes.h"

namespace rewrite {
namespace {

// ops whose output row i depends only on input row i (constants and
// row-independent operands, e.g. [512] or [1, 512], are broadcast)
bool RowWise(Graph& G, int k) {
  OperatorT& op = G.Op(k);
  switch (G.Code(k)) {
    case BuiltinOperator_ADD:
    case BuiltinOperator_SUB:
    case BuiltinOperator_MUL:
    case BuiltinOperator_SQUARED_DIFFERENCE:
    case BuiltinOperator_RSQRT:
    case BuiltinOperator_TANH:
    case BuiltinOperator_RELU:
      return true;
    case BuiltinOperator_FULLY_CONNECTED:  // one output row per input row
      return op.builtin_options.AsFullyConnectedOptions() != nullptr;
    case BuiltinOperator_MEAN: {  // over the last axis only
      const auto* o = op.builtin_options.AsReducerOptions();
      std::vector<int32_t> axis;
      return o && o->keep_dims && op.inputs.size() == 2 && G.ConstI32(op.inputs[1], &axis) &&
             axis.size() == 1 && (axis[0] == 2 || axis[0] == -1);
    }
    default:
      return false;
  }
}

// STRIDED_SLICE x[:, 0, :] of a [1, T, N] tensor (T > 1) with shrink of axis 1
bool IsClsSlice(Graph& G, int s) {
  if (G.Code(s) != BuiltinOperator_STRIDED_SLICE) return false;
  OperatorT& ss = G.Op(s);
  const auto* so = ss.builtin_options.AsStridedSliceOptions();
  if (!so || ss.inputs.size() != 4 || so->begin_mask != 5 || so->end_mask != 5 ||
      so->shrink_axis_mask != 2 || so->ellipsis_mask || so->new_axis_mask)
    return false;
  std::vector<int32_t> b, e, st;
  if (!G.ConstI32(ss.inputs[1], &b) || !G.ConstI32(ss.inputs[2], &e) ||
      !G.ConstI32(ss.inputs[3], &st) || b.size() != 3 || b[1] != 0 || e[1] != 1 ||
      st != std::vector<int32_t>{1, 1, 1})
    return false;
  const auto& xs = G.Tensor(ss.inputs[0]).shape;
  return xs.size() == 3 && xs[0] == 1 && xs[1] > 1 && G.SingleUse(ss.inputs[0]);
}

}  // namespace

int FoldClsRow(Graph& G) {
  for (int s = 0; s < (int)G.g.operators.size(); ++s) {
    if (!IsClsSlice(G, s)) continue;
    OperatorT& ss = G.Op(s);
    const int X = ss.inputs[0];
    const int T = G.Tensor(X).shape[1];
    const int px = G.ProducerOf(X);
    if (px < 0 || !RowWise(G, px)) continue;

    // token axis of a tensor: 1 for [1, T, *], 0 for [T, *], -1 otherwise
    auto row_axis = [&](int t) {
      const auto& sh = G.Tensor(t).shape;
      if (sh.size() == 3 && sh[0] == 1 && sh[1] == T) return 1;
      if (sh.size() == 2 && sh[0] == T) return 0;
      return -1;
    };

    // grow R backwards: an op joins when it is row-wise, all its outputs have
    // the token axis and every consumer of them is already in R
    std::set<int> R = {px};
    for (bool grew = true; grew;) {
      grew = false;
      for (int k : std::vector<int>(R.begin(), R.end())) {
        for (int t : G.Op(k).inputs) {
          if (t < 0 || G.IsConst(t) || G.IsGraphIo(t)) continue;
          const int p = G.ProducerOf(t);
          if (p < 0 || R.count(p) || !RowWise(G, p)) continue;
          bool ok = true;
          for (int o : G.Op(p).outputs) {
            ok &= row_axis(o) >= 0;
            for (int c : G.consumers[o]) ok &= R.count(c) > 0;
          }
          if (ok) { R.insert(p); grew = true; }
        }
      }
    }

    // inputs from outside R: those with a token axis get sliced to row 0;
    // a constant with a token axis, or an odd shape, stops the pass
    const int first = *R.begin();  // lowest op index in R; slices go before it
    std::vector<int> ext;
    bool ok = true;
    for (int k : R) {
      for (int t : G.Op(k).inputs) {
        if (t < 0) continue;
        const int p = G.ProducerOf(t);
        if (p >= 0 && R.count(p)) continue;
        if (p > first) { ok = false; continue; }
        const auto& sh = G.Tensor(t).shape;
        bool has_t = false;
        for (size_t i = 0; i + 1 < sh.size(); ++i) has_t |= sh[i] == T;
        if (!has_t) continue;
        if (G.IsConst(t) || row_axis(t) < 0) { ok = false; continue; }
        if (std::find(ext.begin(), ext.end(), t) == ext.end()) ext.push_back(t);
      }
    }
    if (!ok || ext.empty()) continue;

    // a STRIDED_SLICE of row 0 for each outside input
    std::vector<std::unique_ptr<OperatorT>> slices;
    std::map<int, int> sliced;  // outside tensor -> its row-0 tensor
    int b2 = -1, e2 = -1, s2 = -1;  // begin / end / strides for [T, N] inputs
    for (int t : ext) {
      const TensorT& src = G.Tensor(t);
      const bool rank2 = src.shape.size() == 2;
      if (rank2 && b2 < 0) {
        b2 = G.AddConstI32({0, 0}, "cls_row/begin");
        e2 = G.AddConstI32({1, 0}, "cls_row/end");
        s2 = G.AddConstI32({1, 1}, "cls_row/strides");
      }
      auto nt = std::make_unique<TensorT>();
      nt->name = src.name + "/cls_row";
      nt->type = src.type;
      nt->shape = rank2 ? std::vector<int32_t>{1, src.shape[1]}
                        : std::vector<int32_t>{1, 1, src.shape[2]};
      nt->buffer = 0;
      if (src.quantization) {
        nt->quantization = std::make_unique<QuantizationParametersT>();
        nt->quantization->scale = src.quantization->scale;
        nt->quantization->zero_point = src.quantization->zero_point;
      }
      const int ti = G.g.tensors.size();
      G.g.tensors.push_back(std::move(nt));
      sliced[t] = ti;
      auto op = std::make_unique<OperatorT>();
      op->opcode_index = ss.opcode_index;
      if (rank2) op->inputs = {t, b2, e2, s2};                             // [0:1, :]
      else op->inputs = {t, ss.inputs[1], ss.inputs[2], ss.inputs[3]};  // [:, 0:1, :]
      op->outputs = {ti};
      StridedSliceOptionsT o;
      o.begin_mask = rank2 ? 2 : 5;
      o.end_mask = rank2 ? 2 : 5;
      op->builtin_options.Set(o);
      slices.push_back(std::move(op));
    }
    for (int k : R) {
      for (auto& t : G.Op(k).inputs)
        if (sliced.count(t)) t = sliced[t];
      for (int o : G.Op(k).outputs) {
        const int ax = row_axis(o);
        TensorT& tt = G.Tensor(o);
        tt.shape[ax] = 1;
        if (tt.shape_signature.size() == tt.shape.size()) tt.shape_signature[ax] = 1;
      }
    }
    const int nr = R.size();
    G.g.operators.insert(G.g.operators.begin() + first, std::make_move_iterator(slices.begin()),
                         std::make_move_iterator(slices.end()));
    G.Index();
    printf("  [CLS] row only: %d ops, %zu inputs sliced\n", nr, ext.size());
    return nr;
  }
  return 0;
}

}  // namespace rewrite
