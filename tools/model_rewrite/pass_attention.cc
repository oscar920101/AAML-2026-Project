// Pass 3: the attention score chain in front of each SOFTMAX,
//
//   S --MUL(c1)--> A --ADD(mask)--> B --ADD(c2)--> C --SOFTMAX--> P
//
// becomes AAML_ATTN_PRE(S, mask, c1, c2) -> C (Platform/sw/project/
// attn_pre.cc): one table lookup per score when the mask is uniform.
//
// Optional (--uniform), for blocks where the MUL's int8 output is the same for
// all 256 int8 scores (true for 6 of the 8 layers of this model: the scaled
// scores are far below one step of A's scale, which is shared with the -10000
// mask), the whole block
//
//   AAML_HEAD_BMM(Q, K) -> S -> ... -> P -> AAML_HEAD_BMM(P, V) -> O
//     -> FULLY_CONNECTED -> F -> ADD(residual)
//
// becomes AAML_UNIFORM_ATTN(V, mask, c1, c2) -> O [1, H*D]. The softmax input
// then depends only on the mask, so every row of P and O is the same; the
// output projection runs on that one row and the residual ADD broadcasts it.
// Q, K, S and their FCs have no other consumer and are removed. The kernel
// (uniform_attn.cc) re-checks the constant-MUL condition in Prepare with
// TFLM's own arithmetic. Exact for any input.
#include <cmath>
#include <cstdio>
#include <set>

#include "passes.h"
#include "tflm_math.h"

namespace rewrite {
namespace {

// one matched S -> A -> B -> C -> P chain
struct ScoreChain {
  int softmax, mul, add1, add2;    // op indices
  int tS, tA, tB, tC, tP;          // tensors along the chain
  int tmask, tc1, tc2;             // the other operands
  int8_t c1;                       // value of the scalar constant c1
  Quant q[5];                      // quantization of S, A, B, C, P
  Quant qc1;
};

bool NoActivation(Graph& G, const ScoreChain& c) {
  const auto* mo = G.Op(c.mul).builtin_options.AsMulOptions();
  const auto* o1 = G.Op(c.add1).builtin_options.AsAddOptions();
  const auto* o2 = G.Op(c.add2).builtin_options.AsAddOptions();
  return mo && o1 && o2 && mo->fused_activation_function == ActivationFunctionType_NONE &&
         o1->fused_activation_function == ActivationFunctionType_NONE &&
         o2->fused_activation_function == ActivationFunctionType_NONE;
}

// SOFTMAX at op k <- ADD(B, c2) <- ADD(A, mask) <- MUL(S, c1), single-use links
bool MatchScoreChain(Graph& G, int k, ScoreChain* c) {
  if (G.Code(k) != BuiltinOperator_SOFTMAX) return false;
  c->softmax = k;
  c->tC = G.Op(k).inputs[0];
  c->tP = G.Op(k).outputs[0];
  c->add2 = G.ProducerOf(c->tC);
  if (c->add2 < 0 || G.Code(c->add2) != BuiltinOperator_ADD || !G.SingleUse(c->tC)) return false;
  c->tB = G.Op(c->add2).inputs[0];
  c->tc2 = G.Op(c->add2).inputs[1];
  c->add1 = G.ProducerOf(c->tB);
  if (c->add1 < 0 || G.Code(c->add1) != BuiltinOperator_ADD || !G.SingleUse(c->tB)) return false;
  c->tA = G.Op(c->add1).inputs[0];
  c->tmask = G.Op(c->add1).inputs[1];
  c->mul = G.ProducerOf(c->tA);
  if (c->mul < 0 || G.Code(c->mul) != BuiltinOperator_MUL || !G.SingleUse(c->tA)) return false;
  c->tS = G.Op(c->mul).inputs[0];
  c->tc1 = G.Op(c->mul).inputs[1];
  if (!NoActivation(G, *c)) return false;
  int8_t c2;
  if (!G.ScalarConstI8(c->tc1, &c->c1) || !G.ScalarConstI8(c->tc2, &c2)) return false;
  const int qt[5] = {c->tS, c->tA, c->tB, c->tC, c->tP};
  for (int i = 0; i < 5; ++i)
    if (!PerTensorQuant(G.Tensor(qt[i]), &c->q[i])) return false;
  return PerTensorQuant(G.Tensor(c->tc1), &c->qc1);
}

// number of distinct int8 values TFLM's MUL(S, c1) produces over all S
int DistinctMulOutputs(const ScoreChain& c) {
  const Quant &s = c.q[0], &a = c.q[1];
  int32_t qm;
  int sh;
  QuantizeMultiplier((double)s.scale * (double)c.qc1.scale / (double)a.scale, &qm, &sh);
  std::set<int> outs;
  for (int x = -128; x < 128; ++x) {
    const int32_t v = a.zp + MultiplyByQuantizedMultiplier((x - s.zp) * (c.c1 - c.qc1.zp), qm, sh);
    outs.insert(std::max(-128, std::min(127, v)));
  }
  return outs.size();
}

// MUL -> ADD -> ADD becomes AAML_ATTN_PRE(S, mask, c1, c2) -> C.
// custom_options: {1, 0, 0, 0}, then scale / zero point of A and B.
void ToAttnPre(Graph& G, const ScoreChain& c) {
  Options o;
  for (uint8_t b : {1, 0, 0, 0}) o.U8(b);
  o.Q(c.q[1]);
  o.Q(c.q[2]);
  MakeCustom(G, c.mul, "AAML_ATTN_PRE", {c.tS, c.tmask, c.tc1, c.tc2}, {c.tC}, o.bytes);
  G.drop[c.add1] = G.drop[c.add2] = true;
}

// The ops around a chain that AAML_UNIFORM_ATTN also replaces.
struct UniformBlock {
  int qk, pv;   // AAML_HEAD_BMM ops: Q x K^T and P x V
  int tV, tO;   // V and the context (P x V output)
  int tF;       // output projection (FC) result
  int heads;
};

// S <- AAML_HEAD_BMM(Q, K); P -> AAML_HEAD_BMM(P, V) (V and output folded)
// -> FC (keep_num_dims = false) -> ADD, all links single-use.
bool MatchUniformBlock(Graph& G, const ScoreChain& c, UniformBlock* u) {
  u->qk = G.ProducerOf(c.tS);
  if (u->qk < 0 || !G.IsCustom(u->qk, "AAML_HEAD_BMM") || !G.SingleUse(c.tS)) return false;
  if (!G.SingleUse(c.tP)) return false;
  u->pv = G.consumers[c.tP][0];
  if (!G.IsCustom(u->pv, "AAML_HEAD_BMM") || G.Op(u->pv).inputs[0] != c.tP) return false;
  const auto& pvo = G.Op(u->pv).custom_options;  // {0, adj_y, H, fold}
  if (pvo.size() != 4 || pvo[1] != 0 || pvo[3] != (2 | 4)) return false;
  u->heads = pvo[2];
  u->tV = G.Op(u->pv).inputs[1];
  u->tO = G.Op(u->pv).outputs[0];
  if (!G.SingleUse(u->tO)) return false;
  const int fc = G.consumers[u->tO][0];
  if (G.Code(fc) != BuiltinOperator_FULLY_CONNECTED || G.Op(fc).inputs[0] != u->tO) return false;
  const auto* fco = G.Op(fc).builtin_options.AsFullyConnectedOptions();
  if (!fco || fco->keep_num_dims) return false;
  u->tF = G.Op(fc).outputs[0];
  // the projection's consumer must broadcast the single row: an ADD
  if (!G.SingleUse(u->tF) || G.Code(G.consumers[u->tF][0]) != BuiltinOperator_ADD) return false;
  Quant qv, qo;
  if (!PerTensorQuant(G.Tensor(u->tV), &qv) || !PerTensorQuant(G.Tensor(u->tO), &qo)) return false;
  const auto& vs = G.Tensor(u->tV).shape;
  return vs.size() == 3 && vs[0] == 1;
}

// Replaces the block by AAML_UNIFORM_ATTN(V, mask, c1, c2) -> O [1, N], put
// where P x V was (V is computed by then).
// custom_options: {1, H, 0, 0}, scale / zero point of S, A, B, C, P, then beta.
void ToUniformAttn(Graph& G, const ScoreChain& c, const UniformBlock& u) {
  Options o;
  for (uint8_t b : {(uint8_t)1, (uint8_t)u.heads, (uint8_t)0, (uint8_t)0}) o.U8(b);
  for (const Quant& q : c.q) o.Q(q);
  const float beta = G.Op(c.softmax).builtin_options.AsSoftmaxOptions()->beta;
  o.Raw4(&beta);
  OperatorT& pv = G.Op(u.pv);
  pv.opcode_index = G.CustomOpcode("AAML_UNIFORM_ATTN");  // P x V has no builtin options
  pv.custom_options = o.bytes;
  pv.custom_options_format = CustomOptionsFormat_FLEXBUFFERS;
  pv.inputs = {u.tV, c.tmask, c.tc1, c.tc2};
  pv.outputs = {u.tO};
  const int N = G.Tensor(u.tV).shape[2];
  for (int t : {u.tO, u.tF}) {
    G.Tensor(t).shape = {1, N};
    if (!G.Tensor(t).shape_signature.empty()) G.Tensor(t).shape_signature = {1, N};
  }
  // drop the score path and the Q / K projections
  for (int d : {u.qk, c.mul, c.add1, c.add2, c.softmax}) G.drop[d] = true;
  for (int t : G.Op(u.qk).inputs) {
    const int p = G.ProducerOf(t);
    if (p >= 0 && G.SingleUse(t) && G.Code(p) == BuiltinOperator_FULLY_CONNECTED) G.drop[p] = true;
  }
}

}  // namespace

AttentionCounts FoldAttention(Graph& G, bool uniform, bool pre) {
  AttentionCounts n;
  for (int k = 0; k < (int)G.g.operators.size(); ++k) {
    ScoreChain c;
    if (!MatchScoreChain(G, k, &c)) continue;
    const int distinct = DistinctMulOutputs(c);
    UniformBlock u;
    if (uniform && distinct == 1 && MatchUniformBlock(G, c, &u)) {
      ToUniformAttn(G, c, u);
      ++n.uniform;
      continue;
    }
    if (pre) {
      ToAttnPre(G, c);
      ++n.pre;
    }
    printf("  softmax at op %d: MUL has %d distinct outputs, %s\n", k, distinct,
           pre ? "AAML_ATTN_PRE" : "kept");
  }
  G.Compact();
  return n;
}

}  // namespace rewrite
