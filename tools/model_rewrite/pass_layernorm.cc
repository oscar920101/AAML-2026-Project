// Pass 5: each LayerNorm (ten ops) becomes one AAML_LAYER_NORM
// (Platform/sw/project/layer_norm.cc), which runs the same ten steps with the
// stock arithmetic:
//
//   m  = MEAN(x)                 ve = ADD(v, eps)      xs = MUL(x, rg)
//   sq = SQUARED_DIFFERENCE(x, m) r  = RSQRT(ve)        ms = MUL(m, rg)
//   v  = MEAN(sq)                rg = MUL(r, gamma)    t  = SUB(beta, ms)
//                                                      y  = ADD(xs, t)
//
// Matched from each RSQRT. Every intermediate (m ... t) must be used only
// inside the pattern, gamma / beta / eps must be constants, the MEANs reduce
// the last axis with keep_dims, and no op has a fused activation. The op takes
// the place of the final ADD (all its inputs exist by then).
#include <cstdio>

#include "passes.h"

namespace rewrite {
namespace {

struct LayerNorm {
  int mean_x, sqd, mean_sq, add_eps, rsqrt, mul_rg, mul_xs, mul_ms, sub_t, add_y;  // ops
  int x, gamma, beta, eps, y;                                                     // operands
  int m, sq, v, ve, r, rg, xs, ms, t;                                             // intermediates
};

// op k is `code` with inputs[0] == in0 (in0 < 0: any)
bool Is(Graph& G, int k, BuiltinOperator code, int in0 = -1) {
  return k >= 0 && G.Code(k) == code && G.Op(k).inputs.size() >= 1 &&
         (in0 < 0 || G.Op(k).inputs[0] == in0);
}

int Out(Graph& G, int k) { return G.Op(k).outputs[0]; }
int In(Graph& G, int k, int i) { return G.Op(k).inputs[i]; }

// MEAN over the last axis of `in`, keep_dims
bool LastAxisMean(Graph& G, int k, int in) {
  if (!Is(G, k, BuiltinOperator_MEAN, in) || G.Op(k).inputs.size() != 2) return false;
  const auto* o = G.Op(k).builtin_options.AsReducerOptions();
  std::vector<int32_t> axis;
  const int rank = (int)G.Tensor(in).shape.size();
  return o && o->keep_dims && G.ConstI32(In(G, k, 1), &axis) && axis.size() == 1 &&
         (axis[0] == -1 || axis[0] == rank - 1);
}

bool NoActivation(Graph& G, int k) {
  const auto& bo = G.Op(k).builtin_options;
  ActivationFunctionType a = ActivationFunctionType_NONE;
  if (const auto* o = bo.AsAddOptions()) a = o->fused_activation_function;
  else if (const auto* o = bo.AsMulOptions()) a = o->fused_activation_function;
  else if (const auto* o = bo.AsSubOptions()) a = o->fused_activation_function;
  return a == ActivationFunctionType_NONE;
}

// the consumer of t other than op `not_k` (t must have exactly two)
int OtherConsumer(Graph& G, int t, int not_k) {
  const auto& c = G.consumers[t];
  if (G.IsGraphIo(t) || c.size() != 2) return -1;
  return c[0] == not_k ? c[1] : (c[1] == not_k ? c[0] : -1);
}

bool Match(Graph& G, int k, LayerNorm* L) {
  if (!Is(G, k, BuiltinOperator_RSQRT)) return false;
  L->rsqrt = k;
  L->ve = In(G, k, 0);
  L->r = Out(G, k);
  // ve = ADD(v, eps) <- v = MEAN(sq) <- sq = SQD(x, m) <- m = MEAN(x)
  L->add_eps = G.ProducerOf(L->ve);
  if (!Is(G, L->add_eps, BuiltinOperator_ADD) || !G.SingleUse(L->ve)) return false;
  L->v = In(G, L->add_eps, 0);
  L->eps = In(G, L->add_eps, 1);
  L->mean_sq = G.ProducerOf(L->v);
  if (L->mean_sq < 0 || !G.SingleUse(L->v)) return false;
  L->sq = In(G, L->mean_sq, 0);
  if (!LastAxisMean(G, L->mean_sq, L->sq)) return false;
  L->sqd = G.ProducerOf(L->sq);
  if (!Is(G, L->sqd, BuiltinOperator_SQUARED_DIFFERENCE) || !G.SingleUse(L->sq)) return false;
  L->x = In(G, L->sqd, 0);
  L->m = In(G, L->sqd, 1);
  L->mean_x = G.ProducerOf(L->m);
  if (!LastAxisMean(G, L->mean_x, L->x)) return false;
  // r -> rg = MUL(r, gamma) -> {xs = MUL(x, rg), ms = MUL(m, rg)}
  if (!G.SingleUse(L->r)) return false;
  L->mul_rg = G.consumers[L->r][0];
  if (!Is(G, L->mul_rg, BuiltinOperator_MUL, L->r)) return false;
  L->gamma = In(G, L->mul_rg, 1);
  L->rg = Out(G, L->mul_rg);
  const auto& rgc = G.consumers[L->rg];
  if (G.IsGraphIo(L->rg) || rgc.size() != 2) return false;
  L->mul_xs = L->mul_ms = -1;
  for (int c : rgc) {
    if (Is(G, c, BuiltinOperator_MUL, L->x) && In(G, c, 1) == L->rg) L->mul_xs = c;
    else if (Is(G, c, BuiltinOperator_MUL, L->m) && In(G, c, 1) == L->rg) L->mul_ms = c;
    else return false;
  }
  if (L->mul_xs < 0 || L->mul_ms < 0) return false;
  if (OtherConsumer(G, L->m, L->sqd) != L->mul_ms) return false;
  // ms -> t = SUB(beta, ms) -> y = ADD(xs, t)
  L->xs = Out(G, L->mul_xs);
  L->ms = Out(G, L->mul_ms);
  if (!G.SingleUse(L->ms) || !G.SingleUse(L->xs)) return false;
  L->sub_t = G.consumers[L->ms][0];
  if (!Is(G, L->sub_t, BuiltinOperator_SUB) || In(G, L->sub_t, 1) != L->ms) return false;
  L->beta = In(G, L->sub_t, 0);
  L->t = Out(G, L->sub_t);
  if (!G.SingleUse(L->t)) return false;
  L->add_y = G.consumers[L->t][0];
  if (!Is(G, L->add_y, BuiltinOperator_ADD, L->xs) || In(G, L->add_y, 1) != L->t) return false;
  if (G.consumers[L->xs][0] != L->add_y) return false;
  L->y = Out(G, L->add_y);
  // constants and plain arithmetic
  if (!G.IsConst(L->gamma) || !G.IsConst(L->beta) || !G.IsConst(L->eps)) return false;
  for (int op : {L->add_eps, L->mul_rg, L->mul_xs, L->mul_ms, L->sub_t, L->add_y})
    if (!NoActivation(G, op)) return false;
  for (int op : {L->add_eps, L->sqd, L->mul_rg, L->mul_xs, L->mul_ms, L->sub_t, L->add_y})
    if (G.Op(op).inputs.size() != 2) return false;
  return true;
}

// custom_options: {1, 0, 0, 0}, then scale / zero point of m, sq, v, ve, r,
// rg, xs, ms, t.
bool ToLayerNorm(Graph& G, const LayerNorm& L) {
  Options o;
  for (uint8_t b : {1, 0, 0, 0}) o.U8(b);
  for (int t : {L.m, L.sq, L.v, L.ve, L.r, L.rg, L.xs, L.ms, L.t}) {
    Quant q;
    if (!PerTensorQuant(G.Tensor(t), &q)) return false;
    o.Q(q);
  }
  MakeCustom(G, L.add_y, "AAML_LAYER_NORM", {L.x, L.gamma, L.beta, L.eps}, {L.y}, o.bytes);
  for (int k : {L.mean_x, L.sqd, L.mean_sq, L.add_eps, L.rsqrt, L.mul_rg, L.mul_xs,
                L.mul_ms, L.sub_t})
    G.drop[k] = true;
  return true;
}

}  // namespace

int FoldLayerNorms(Graph& G) {
  int n = 0;
  for (int k = 0; k < (int)G.g.operators.size(); ++k) {
    LayerNorm L;
    if (Match(G, k, &L) && ToLayerNorm(G, L)) ++n;
  }
  G.Compact();
  return n;
}

// Pass 6: an AAML_LAYER_NORM whose x = ADD(a, b) (the residual ADD) is read by
// nothing else takes a, b instead of x (custom_options version 2: x's
// quantization appended). The kernel runs the same ADD and gets the row sums
// of x from the NPU while x is written.
int FoldResidualAdds(Graph& G) {
  int n = 0;
  for (int k = 0; k < (int)G.g.operators.size(); ++k) {
    if (!G.IsCustom(k, "AAML_LAYER_NORM")) continue;
    OperatorT& ln = G.Op(k);
    if (ln.inputs.size() != 4 || ln.custom_options.size() < 4 || ln.custom_options[0] != 1)
      continue;
    const int x = ln.inputs[0];
    const int add = G.ProducerOf(x);
    if (!Is(G, add, BuiltinOperator_ADD) || !G.SingleUse(x) || !NoActivation(G, add) ||
        G.Op(add).inputs.size() != 2 || G.Op(add).outputs.size() != 1)
      continue;
    const int a = In(G, add, 0), b = In(G, add, 1);
    if (G.Tensor(a).type != TensorType_INT8 || G.Tensor(b).type != TensorType_INT8 ||
        G.Tensor(x).type != TensorType_INT8)
      continue;
    Quant qx;
    if (!PerTensorQuant(G.Tensor(x), &qx)) continue;
    Options o;
    o.bytes = ln.custom_options;
    o.bytes[0] = 2;
    o.Q(qx);
    ln.custom_options = o.bytes;
    ln.inputs = {a, b, ln.inputs[1], ln.inputs[2], ln.inputs[3]};
    G.drop[add] = true;
    ++n;
  }
  G.Compact();
  return n;
}

}  // namespace rewrite
