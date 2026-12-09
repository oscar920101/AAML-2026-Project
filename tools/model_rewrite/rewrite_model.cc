// Offline graph rewrite of the BERT model. Every step keeps the int8 output
// bit-identical for any input: passes 1 and 2 only change how bytes are laid
// out or which op reads them; pass 3 drops ops whose result provably cannot
// reach the output.
//
// Pass 1, fold RESHAPEs next to a TRANSPOSE:
//   FULLY_CONNECTED -> t_a -> RESHAPE -> t_b -> TRANSPOSE   becomes  FC -> t_a -> TRANSPOSE
//   TRANSPOSE -> t_a -> RESHAPE -> t_b -> FULLY_CONNECTED   becomes  TRANSPOSE -> t_b -> FC
//   A RESHAPE only reinterprets the shape of a contiguous buffer. The TRANSPOSE
//   kernel (tflm_patches/.../transpose.cc) takes its 4-D shape from whichever
//   side has as many dimensions as the permutation.
//
// Pass 2 (unless --no-bmm), fold the [0, 2, 1, 3] TRANSPOSEs around each
// BATCH_MATMUL into a custom op AAML_HEAD_BMM (Platform/sw/project/head_bmm.cc),
// which reads/writes each head's column block in place:
//   [1, T, H*D] -> TRANSPOSE -> [1, H, T, D] -> BATCH_MATMUL   (operand folded)
//   BATCH_MATMUL -> [1, H, T, D] -> TRANSPOSE -> [T, H*D]      (output folded)
//
// Pass 3 (unless --no-bmm), attention score chain. Every
//   MUL(c1) -> ADD(mask) -> ADD(c2) in front of a softmax becomes
//   AAML_ATTN_PRE(S, mask, c1, c2) (Platform/sw/project/attn_pre.cc, unless
//   --no-pre): one table lookup per score.
//   Optional (--uniform; its kernel uniform_attn.cc is not in this build), the
//   uniform-attention replacement:
//   AAML_HEAD_BMM(Q, K) -> MUL(c1) -> ADD(mask) -> ADD(c2) -> SOFTMAX
//     -> AAML_HEAD_BMM(P, V) -> FULLY_CONNECTED -> ADD(residual)
//   where the MUL's int8 output is the same for all 256 int8 scores (with this
//   model's quantization the scaled scores are far below one output step).
//   Then the softmax input depends only on the mask, every row of P is the
//   same, and so is every row of the context. The block becomes
//   AAML_UNIFORM_ATTN(V, mask, c1, c2) -> [1, H*D] (Platform/sw/project/
//   uniform_attn.cc, which re-checks the condition in Prepare with TFLM's own
//   arithmetic), the output projection runs on that one row ([1, H*D]) and the
//   residual ADD broadcasts it. The Q / K projections and the score ops have
//   no other consumer and are removed. Exact for any input.
//
// Pass 4 (unless --no-cls), [CLS] row only: the classifier slices row 0 of the
// last encoder output. The row-wise ops in front of that slice (last residual
// ADD, LayerNorms, FFN) run on row 0 only; their [1, T, *] inputs from earlier
// ops are sliced to row 0 first. (The TAs allow computing only the [CLS] row
// in the last layer.)
//
// Only ops whose intermediate tensor has a single consumer are folded. Unused
// tensors and buffers are removed and all indices are remapped.
//
// Build/run: see run.sh next to this file.
#include <algorithm>
#include <climits>
#include <cmath>
#include <set>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <map>
#include <string>
#include <vector>

#include "tensorflow/lite/schema/schema_generated.h"

using namespace tflite;

namespace {

BuiltinOperator OpCode(const ModelT& m, const OperatorT& op) {
  const auto& oc = m.operator_codes[op.opcode_index];
  return std::max(oc->builtin_code,
                  static_cast<BuiltinOperator>(oc->deprecated_builtin_code));
}

struct Graph {
  ModelT& m;
  SubGraphT& g;
  std::map<int, std::vector<int>> consumers;
  std::map<int, int> producer;
  std::vector<bool> drop;

  Graph(ModelT& model) : m(model), g(*model.subgraphs[0]) { Index(); }
  void Index() {
    consumers.clear();
    producer.clear();
    drop.assign(g.operators.size(), false);
    for (int k = 0; k < (int)g.operators.size(); ++k) {
      for (int t : g.operators[k]->inputs) if (t >= 0) consumers[t].push_back(k);
      for (int t : g.operators[k]->outputs) producer[t] = k;
    }
  }
  bool IsGraphIo(int t) const {
    for (int x : g.inputs) if (x == t) return true;
    for (int x : g.outputs) if (x == t) return true;
    return false;
  }
  bool SingleUse(int t) { return !IsGraphIo(t) && consumers[t].size() == 1; }
  OperatorT& Op(int k) { return *g.operators[k]; }
  BuiltinOperator Code(int k) { return OpCode(m, Op(k)); }
  // [0, 2, 1, 3] permutation from a constant int32 tensor
  bool IsHeadPerm(int t) {
    const TensorT& pt = *g.tensors[t];
    const auto& b = m.buffers[pt.buffer]->data;
    if (pt.type != TensorType_INT32 || b.size() != 16) return false;
    int32_t p[4];
    memcpy(p, b.data(), 16);
    return p[0] == 0 && p[1] == 2 && p[2] == 1 && p[3] == 3;
  }
  bool IsHeadTranspose(int k) {
    return k >= 0 && !drop[k] && Code(k) == BuiltinOperator_TRANSPOSE &&
           Op(k).inputs.size() == 2 && IsHeadPerm(Op(k).inputs[1]);
  }
  void Compact() {
    std::vector<std::unique_ptr<OperatorT>> ops;
    for (size_t k = 0; k < g.operators.size(); ++k)
      if (!drop[k]) ops.push_back(std::move(g.operators[k]));
    g.operators = std::move(ops);
    Index();
  }
};

int FoldReshapes(Graph& G) {
  int n = 0;
  for (int k = 0; k < (int)G.g.operators.size(); ++k) {
    OperatorT& r = G.Op(k);
    if (G.Code(k) != BuiltinOperator_RESHAPE) continue;
    const int ta = r.inputs[0], tb = r.outputs[0];
    if (!G.SingleUse(ta) || !G.SingleUse(tb) || !G.producer.count(ta)) continue;
    const int pk = G.producer[ta], ck = G.consumers[tb][0];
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

int CustomOpcode(ModelT& m, const char* name) {
  for (size_t i = 0; i < m.operator_codes.size(); ++i)
    if (m.operator_codes[i]->builtin_code == BuiltinOperator_CUSTOM &&
        m.operator_codes[i]->custom_code == name)
      return i;
  auto oc = std::make_unique<OperatorCodeT>();
  oc->builtin_code = BuiltinOperator_CUSTOM;
  oc->deprecated_builtin_code = BuiltinOperator_CUSTOM;
  oc->custom_code = name;
  oc->version = 1;
  m.operator_codes.push_back(std::move(oc));
  return m.operator_codes.size() - 1;
}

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
      if (!G.SingleUse(t) || !G.producer.count(t)) continue;
      const int pk = G.producer[t];
      if (!G.IsHeadTranspose(pk)) continue;
      const auto& shp = G.g.tensors[t]->shape;  // [1, H, T, D]
      if (shp.size() != 4 || shp[0] != 1) continue;
      heads = shp[1];
      new_in[i] = G.Op(pk).inputs[0];
      fold |= (i == 0) ? 1 : 2;
      dead.push_back(pk);
    }
    const int to = b.outputs[0];
    if (G.SingleUse(to)) {
      const int ck = G.consumers[to][0];
      const auto& shp = G.g.tensors[to]->shape;
      if (G.IsHeadTranspose(ck) && G.Op(ck).inputs[0] == to && shp.size() == 4 &&
          shp[0] == 1) {
        heads = shp[1];
        new_out = G.Op(ck).outputs[0];
        fold |= 4;
        dead.push_back(ck);
      }
    }
    if (!fold) continue;
    const bool adj_y = opt->adj_y;
    b.opcode_index = CustomOpcode(G.m, "AAML_HEAD_BMM");
    b.builtin_options.Reset();
    b.custom_options = {0, (uint8_t)adj_y, (uint8_t)heads, fold};
    b.custom_options_format = CustomOptionsFormat_FLEXBUFFERS;
    b.inputs = {new_in[0], new_in[1]};
    b.outputs = {new_out};
    for (int d : dead) G.drop[d] = true;
    ++n;
  }
  G.Compact();
  return n;
}

// ---- pass 3: uniform attention --------------------------------------------
// TFLM's QuantizeMultiplier / MultiplyByQuantizedMultiplier, used here only
// to pick candidates; the kernel repeats the check with TFLM's own code.
void QuantizeMultiplier(double d, int32_t* qm, int* shift) {
  if (d == 0.0) { *qm = 0; *shift = 0; return; }
  const double q = std::frexp(d, shift);
  int64_t qf = (int64_t)std::round(q * (1ll << 31));
  if (qf == (1ll << 31)) { qf /= 2; ++*shift; }
  if (*shift < -31) { *shift = 0; qf = 0; }
  *qm = (int32_t)qf;
}
int32_t Srdhm(int32_t a, int32_t b) {
  if (a == b && a == INT32_MIN) return INT32_MAX;
  const int64_t ab = (int64_t)a * b;
  const int32_t nudge = ab >= 0 ? (1 << 30) : (1 - (1 << 30));
  return (int32_t)((ab + nudge) / (1ll << 31));
}
int32_t Rdbpot(int32_t x, int e) {
  const int32_t mask = (int32_t)((1ll << e) - 1);
  const int32_t rem = x & mask;
  const int32_t thr = (mask >> 1) + (x < 0 ? 1 : 0);
  return (x >> e) + (rem > thr ? 1 : 0);
}
int32_t Mbqm(int32_t x, int32_t qm, int shift) {
  const int ls = shift > 0 ? shift : 0, rs = shift > 0 ? 0 : -shift;
  return Rdbpot(Srdhm(x * (1 << ls), qm), rs);
}

bool ScalarConst(Graph& G, int t, int8_t* v) {
  const TensorT& tt = *G.g.tensors[t];
  const auto& b = G.m.buffers[tt.buffer]->data;
  if (tt.type != TensorType_INT8 || b.size() != 1) return false;
  *v = (int8_t)b[0];
  return true;
}
bool PerTensorQuant(const TensorT& t, float* s, int32_t* z) {
  if (!t.quantization || t.quantization->scale.size() != 1 ||
      t.quantization->zero_point.size() != 1)
    return false;
  *s = t.quantization->scale[0];
  *z = (int32_t)t.quantization->zero_point[0];
  return true;
}
bool IsCustom(Graph& G, int k, const char* name) {
  const auto& oc = G.m.operator_codes[G.Op(k).opcode_index];
  return oc->builtin_code == BuiltinOperator_CUSTOM && oc->custom_code == name;
}
int ProducerOf(Graph& G, int t) { return G.producer.count(t) ? G.producer[t] : -1; }

int FoldUniformAttention(Graph& G, bool uni, bool pre, int& n_pre) {
  int n = 0;
  n_pre = 0;
  for (int k = 0; k < (int)G.g.operators.size(); ++k) {
    if (G.Code(k) != BuiltinOperator_SOFTMAX) continue;
    OperatorT& sm = G.Op(k);
    const int tC = sm.inputs[0], tP = sm.outputs[0];
    const int a2 = ProducerOf(G, tC);
    if (a2 < 0 || G.Code(a2) != BuiltinOperator_ADD || !G.SingleUse(tC)) continue;
    const int tB = G.Op(a2).inputs[0], tc2 = G.Op(a2).inputs[1];
    const int a1 = ProducerOf(G, tB);
    if (a1 < 0 || G.Code(a1) != BuiltinOperator_ADD || !G.SingleUse(tB)) continue;
    const int tA = G.Op(a1).inputs[0], tmask = G.Op(a1).inputs[1];
    const int mu = ProducerOf(G, tA);
    if (mu < 0 || G.Code(mu) != BuiltinOperator_MUL || !G.SingleUse(tA)) continue;
    const int tS = G.Op(mu).inputs[0], tc1 = G.Op(mu).inputs[1];
    const int qk = ProducerOf(G, tS);
    if (qk < 0 || !IsCustom(G, qk, "AAML_HEAD_BMM") || !G.SingleUse(tS)) continue;
    if (!G.SingleUse(tP)) continue;
    const int pv = G.consumers[tP][0];
    if (!IsCustom(G, pv, "AAML_HEAD_BMM") || G.Op(pv).inputs[0] != tP) continue;
    const auto& pvo = G.Op(pv).custom_options;  // {0, adj_y, H, fold}
    if (pvo.size() != 4 || pvo[1] != 0 || pvo[3] != (2 | 4)) continue;
    const int tV = G.Op(pv).inputs[1], tO = G.Op(pv).outputs[0];
    if (!G.SingleUse(tO)) continue;
    const int fc = G.consumers[tO][0];
    if (G.Code(fc) != BuiltinOperator_FULLY_CONNECTED || G.Op(fc).inputs[0] != tO) continue;
    const auto* fco = G.Op(fc).builtin_options.AsFullyConnectedOptions();
    if (!fco || fco->keep_num_dims) continue;
    const int tF = G.Op(fc).outputs[0];
    if (!G.SingleUse(tF)) continue;
    // the consumer of the projection must broadcast: a binary elementwise op
    const int res = G.consumers[tF][0];
    if (G.Code(res) != BuiltinOperator_ADD) continue;

    // no fused activations
    const auto* mo = G.Op(mu).builtin_options.AsMulOptions();
    const auto* o1 = G.Op(a1).builtin_options.AsAddOptions();
    const auto* o2 = G.Op(a2).builtin_options.AsAddOptions();
    const auto* so = sm.builtin_options.AsSoftmaxOptions();
    if (!mo || !o1 || !o2 || !so) continue;
    if (mo->fused_activation_function != ActivationFunctionType_NONE ||
        o1->fused_activation_function != ActivationFunctionType_NONE ||
        o2->fused_activation_function != ActivationFunctionType_NONE)
      continue;

    int8_t c1, c2;
    if (!ScalarConst(G, tc1, &c1) || !ScalarConst(G, tc2, &c2)) continue;
    float s[5], sc1, sv, so_;
    int32_t z[5], zc1, zv, zo;
    const int qt[5] = {tS, tA, tB, tC, tP};
    bool ok = true;
    for (int i = 0; i < 5; ++i) ok &= PerTensorQuant(*G.g.tensors[qt[i]], &s[i], &z[i]);
    ok &= PerTensorQuant(*G.g.tensors[tc1], &sc1, &zc1);
    ok &= PerTensorQuant(*G.g.tensors[tV], &sv, &zv);
    ok &= PerTensorQuant(*G.g.tensors[tO], &so_, &zo);
    if (!ok) continue;
    const auto& vshape = G.g.tensors[tV]->shape;
    if (vshape.size() != 3 || vshape[0] != 1) continue;
    const int N = vshape[2];

    // MUL output independent of the score?
    int32_t qm;
    int sh;
    QuantizeMultiplier((double)s[0] * (double)sc1 / (double)s[1], &qm, &sh);
    std::set<int> outs;
    for (int x = -128; x < 128; ++x) {
      int32_t v = z[1] + Mbqm((x - z[0]) * (c1 - zc1), qm, sh);
      outs.insert(std::max(-128, std::min(127, v)));
    }
    if (outs.size() != 1 || !uni) {
      // scores matter: fuse MUL -> ADD -> ADD into AAML_ATTN_PRE (one table
      // lookup per score when the mask is uniform, see attn_pre.cc)
      if (pre) {
        std::vector<uint8_t> opt = {1, 0, 0, 0};
        for (int i = 1; i <= 2; ++i) {  // A, B
          const uint8_t* sp = reinterpret_cast<const uint8_t*>(&s[i]);
          const uint8_t* zp = reinterpret_cast<const uint8_t*>(&z[i]);
          opt.insert(opt.end(), sp, sp + 4);
          opt.insert(opt.end(), zp, zp + 4);
        }
        OperatorT& f = G.Op(mu);
        f.opcode_index = CustomOpcode(G.m, "AAML_ATTN_PRE");
        f.builtin_options.Reset();
        f.custom_options = opt;
        f.custom_options_format = CustomOptionsFormat_FLEXBUFFERS;
        f.inputs = {tS, tmask, tc1, tc2};
        f.outputs = {tC};
        G.drop[a1] = G.drop[a2] = true;
        ++n_pre;
      }
      printf("  softmax at op %d: MUL has %zu distinct outputs, %s\n", k, outs.size(),
             pre ? "AAML_ATTN_PRE" : "kept");
      continue;
    }

    // build AAML_UNIFORM_ATTN in place of the P x V op (V is ready there)
    std::vector<uint8_t> opt = {1, pvo[2], 0, 0};
    auto put = [&](const void* p) {
      const uint8_t* b = static_cast<const uint8_t*>(p);
      opt.insert(opt.end(), b, b + 4);
    };
    for (int i = 0; i < 5; ++i) { put(&s[i]); put(&z[i]); }
    const float beta = so->beta;
    put(&beta);
    OperatorT& u = G.Op(pv);
    u.opcode_index = CustomOpcode(G.m, "AAML_UNIFORM_ATTN");
    u.custom_options = opt;
    u.custom_options_format = CustomOptionsFormat_FLEXBUFFERS;
    u.inputs = {tV, tmask, tc1, tc2};
    u.outputs = {tO};
    G.g.tensors[tO]->shape = {1, N};
    G.g.tensors[tF]->shape = {1, N};
    if (!G.g.tensors[tO]->shape_signature.empty()) G.g.tensors[tO]->shape_signature = {1, N};
    if (!G.g.tensors[tF]->shape_signature.empty()) G.g.tensors[tF]->shape_signature = {1, N};

    // drop the scores path: S, A, B, C, P producers and the Q / K projections
    for (int d : {qk, mu, a1, a2, k}) G.drop[d] = true;
    for (int t : G.Op(qk).inputs) {
      const int p = ProducerOf(G, t);
      if (p >= 0 && G.SingleUse(t) && G.Code(p) == BuiltinOperator_FULLY_CONNECTED)
        G.drop[p] = true;
    }
    ++n;
  }
  G.Compact();
  return n;
}

// ---- pass 4: [CLS] row only after the last attention -----------------------
// The classifier reads only row 0 of the last encoder output (STRIDED_SLICE
// [:, 0, :]). Every op between the last attention and that slice is row-wise
// (residual ADD, LayerNorm, FFN): output row i depends only on input row i.
// Such a region R is found backwards from the slice; each of its non-constant
// inputs of shape [1, T, *] coming from outside R is replaced by its row 0
// (a new STRIDED_SLICE), and the tensors produced in R become [1, 1, *].
bool ConstI32(Graph& G, int t, std::vector<int32_t>* v) {
  const TensorT& tt = *G.g.tensors[t];
  const auto& b = G.m.buffers[tt.buffer]->data;
  if (tt.type != TensorType_INT32 || b.empty() || b.size() % 4) return false;
  v->resize(b.size() / 4);
  memcpy(v->data(), b.data(), b.size());
  return true;
}
bool IsConst(Graph& G, int t) { return !G.m.buffers[G.g.tensors[t]->buffer]->data.empty(); }
int AddConstI32(Graph& G, const std::vector<int32_t>& v, const std::string& name) {
  auto buf = std::make_unique<BufferT>();
  buf->data.resize(v.size() * 4);
  memcpy(buf->data.data(), v.data(), v.size() * 4);
  G.m.buffers.push_back(std::move(buf));
  auto t = std::make_unique<TensorT>();
  t->name = name;
  t->type = TensorType_INT32;
  t->shape = {(int32_t)v.size()};
  t->buffer = G.m.buffers.size() - 1;
  G.g.tensors.push_back(std::move(t));
  return G.g.tensors.size() - 1;
}

// row-wise op whose output rows are [1, T, *] when its row input is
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
    case BuiltinOperator_MEAN: {
      const auto* o = op.builtin_options.AsReducerOptions();
      std::vector<int32_t> axis;
      return o && o->keep_dims && op.inputs.size() == 2 && ConstI32(G, op.inputs[1], &axis) &&
             axis.size() == 1 && (axis[0] == 2 || axis[0] == -1);
    }
    default:
      return false;
  }
}

int FoldClsRow(Graph& G) {
  for (int s = 0; s < (int)G.g.operators.size(); ++s) {
    if (G.Code(s) != BuiltinOperator_STRIDED_SLICE) continue;
    OperatorT& ss = G.Op(s);
    const auto* so = ss.builtin_options.AsStridedSliceOptions();
    std::vector<int32_t> b, e, st;
    if (!so || ss.inputs.size() != 4 || so->begin_mask != 5 || so->end_mask != 5 ||
        so->shrink_axis_mask != 2 || so->ellipsis_mask || so->new_axis_mask)
      continue;
    if (!ConstI32(G, ss.inputs[1], &b) || !ConstI32(G, ss.inputs[2], &e) ||
        !ConstI32(G, ss.inputs[3], &st) || b.size() != 3 || b[1] != 0 || e[1] != 1 ||
        st != std::vector<int32_t>{1, 1, 1})
      continue;
    const int X = ss.inputs[0];
    const auto xs = G.g.tensors[X]->shape;
    if (xs.size() != 3 || xs[0] != 1 || xs[1] <= 1 || !G.SingleUse(X)) continue;
    const int T = xs[1];
    const int px = ProducerOf(G, X);
    if (px < 0 || !RowWise(G, px)) continue;

    // grow R backwards: an op joins when it is row-wise, all its outputs are
    // row tensors ([1, T, *] or [T, *]) and every consumer of them is already
    // in R
    std::set<int> R = {px};
    auto row_axis = [&](int t) {
      const auto& sh = G.g.tensors[t]->shape;
      if (sh.size() == 3 && sh[0] == 1 && sh[1] == T) return 1;
      if (sh.size() == 2 && sh[0] == T) return 0;
      return -1;
    };
    auto row_tensor = [&](int t) { return row_axis(t) >= 0; };
    for (bool grew = true; grew;) {
      grew = false;
      for (int k : std::vector<int>(R.begin(), R.end())) {
        for (int t : G.Op(k).inputs) {
          if (t < 0 || IsConst(G, t) || G.IsGraphIo(t)) continue;
          const int p = ProducerOf(G, t);
          if (p < 0 || R.count(p) || !RowWise(G, p)) continue;
          bool ok = true;
          for (int o : G.Op(p).outputs) {
            ok &= row_tensor(o);
            for (int c : G.consumers[o]) ok &= R.count(c) > 0;
          }
          if (ok) { R.insert(p); grew = true; }
        }
      }
    }

    // inputs from outside R: row tensors get sliced; others must be
    // row-independent (no T axis), constants must not carry a T axis either
    const int first = *R.begin();  // lowest op index in R
    std::vector<int> ext;
    bool ok = true;
    for (int k : R) {
      for (int t : G.Op(k).inputs) {
        if (t < 0) continue;
        const int p = ProducerOf(G, t);
        if (p >= 0 && R.count(p)) continue;
        if (p > first) { ok = false; continue; }  // the slice goes before R
        const auto& sh = G.g.tensors[t]->shape;
        bool has_t = false;
        for (size_t i = 0; i + 1 < sh.size(); ++i) has_t |= sh[i] == T;
        if (!has_t) continue;
        if (IsConst(G, t) || !row_tensor(t)) { ok = false; continue; }
        if (std::find(ext.begin(), ext.end(), t) == ext.end()) ext.push_back(t);
      }
    }
    if (!ok || ext.empty()) continue;

    // row 0 of each outside input, inserted before the first op of R
    std::vector<std::unique_ptr<OperatorT>> slices;
    std::map<int, int> sliced;
    int b2 = -1, e2 = -1, s2 = -1;  // begin / end / strides for [T, N] inputs
    for (int t : ext) {
      auto nt = std::make_unique<TensorT>();
      const TensorT& src = *G.g.tensors[t];
      const bool rank2 = src.shape.size() == 2;
      if (rank2 && b2 < 0) {
        b2 = AddConstI32(G, {0, 0}, "cls_row/begin");
        e2 = AddConstI32(G, {1, 0}, "cls_row/end");
        s2 = AddConstI32(G, {1, 1}, "cls_row/strides");
      }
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
      if (rank2) op->inputs = {t, b2, e2, s2};  // [0:1, :]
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
        TensorT& tt = *G.g.tensors[o];
        tt.shape[ax] = 1;
        if (tt.shape_signature.size() == tt.shape.size()) tt.shape_signature[ax] = 1;
      }
    }
    const int nr = R.size();
    G.g.operators.insert(G.g.operators.begin() + first,
                         std::make_move_iterator(slices.begin()),
                         std::make_move_iterator(slices.end()));
    G.Index();
    printf("  [CLS] row only: %d ops, %zu inputs sliced\n", nr, ext.size());
    return nr;
  }
  return 0;
}

size_t RemoveUnusedBuffers(ModelT& m) {
  std::vector<bool> used(m.buffers.size(), false);
  used[0] = true;  // the empty sentinel buffer
  for (auto& sg : m.subgraphs)
    for (auto& t : sg->tensors) used[t->buffer] = true;
  for (auto& md : m.metadata) used[md->buffer] = true;
  std::vector<int> remap(m.buffers.size(), -1);
  std::vector<std::unique_ptr<BufferT>> bufs;
  for (size_t i = 0; i < m.buffers.size(); ++i)
    if (used[i]) { remap[i] = bufs.size(); bufs.push_back(std::move(m.buffers[i])); }
  const size_t removed = m.buffers.size() - bufs.size();
  m.buffers = std::move(bufs);
  for (auto& sg : m.subgraphs)
    for (auto& t : sg->tensors) t->buffer = remap[t->buffer];
  for (auto& md : m.metadata) md->buffer = remap[md->buffer];
  return removed;
}

size_t RemoveUnusedTensors(ModelT& m) {
  SubGraphT& g = *m.subgraphs[0];
  std::vector<bool> used(g.tensors.size(), false);
  for (auto& op : g.operators) {
    for (int t : op->inputs) if (t >= 0) used[t] = true;
    for (int t : op->outputs) if (t >= 0) used[t] = true;
    for (int t : op->intermediates) if (t >= 0) used[t] = true;
  }
  for (int t : g.inputs) used[t] = true;
  for (int t : g.outputs) used[t] = true;
  std::vector<int> remap(g.tensors.size(), -1);
  std::vector<std::unique_ptr<TensorT>> tensors;
  for (size_t t = 0; t < g.tensors.size(); ++t)
    if (used[t]) { remap[t] = tensors.size(); tensors.push_back(std::move(g.tensors[t])); }
  const size_t removed = g.tensors.size() - tensors.size();
  g.tensors = std::move(tensors);
  auto fix = [&](std::vector<int32_t>& v) { for (auto& t : v) if (t >= 0) t = remap[t]; };
  for (auto& op : g.operators) { fix(op->inputs); fix(op->outputs); fix(op->intermediates); }
  fix(g.inputs);
  fix(g.outputs);
  for (auto& sd : m.signature_defs) {
    for (auto& tm : sd->inputs) tm->tensor_index = remap[tm->tensor_index];
    for (auto& tm : sd->outputs) tm->tensor_index = remap[tm->tensor_index];
  }
  return removed;
}

}  // namespace

int main(int argc, char** argv) {
  bool bmm = true, uni = false, cls = true, pre = true;
  std::vector<const char*> files;
  for (int i = 1; i < argc; ++i) {
    if (!strcmp(argv[i], "--no-bmm")) bmm = false;
    else if (!strcmp(argv[i], "--uniform")) uni = true;
    else if (!strcmp(argv[i], "--no-cls")) cls = false;
    else if (!strcmp(argv[i], "--no-pre")) pre = false;
    else files.push_back(argv[i]);
  }
  if (files.size() != 2) {
    fprintf(stderr,
            "usage: %s [--no-bmm] [--uniform] [--no-pre] [--no-cls] in.tflite out.tflite\n",
            argv[0]);
    return 1;
  }
  std::ifstream f(files[0], std::ios::binary);
  std::vector<char> in((std::istreambuf_iterator<char>(f)), {});
  flatbuffers::Verifier v(reinterpret_cast<const uint8_t*>(in.data()), in.size());
  if (!VerifyModelBuffer(v)) { fprintf(stderr, "input does not verify\n"); return 1; }
  std::unique_ptr<ModelT> m(GetModel(in.data())->UnPack());
  if (m->subgraphs.size() != 1) { fprintf(stderr, "expected one subgraph\n"); return 1; }

  Graph G(*m);
  const int reshapes = FoldReshapes(G);
  const int bmms = bmm ? FoldHeadTransposes(G) : 0;
  int n_pre = 0;
  const int uniform = (bmm && (uni || pre)) ? FoldUniformAttention(G, uni, pre, n_pre) : 0;
  const int cls_ops = cls ? FoldClsRow(G) : 0;
  const size_t removed = RemoveUnusedTensors(*m);
  const size_t removed_bufs = RemoveUnusedBuffers(*m);

  // TFLM's flatbuffers copy has no implicit default allocator: pass one.
  flatbuffers::DefaultAllocator alloc;
  flatbuffers::FlatBufferBuilder fbb(64 << 20, &alloc);
  FinishModelBuffer(fbb, Model::Pack(fbb, m.get()));
  flatbuffers::Verifier v2(fbb.GetBufferPointer(), fbb.GetSize());
  if (!VerifyModelBuffer(v2)) { fprintf(stderr, "output does not verify\n"); return 1; }
  std::ofstream o(files[1], std::ios::binary);
  o.write(reinterpret_cast<const char*>(fbb.GetBufferPointer()), fbb.GetSize());
  printf("folded %d RESHAPEs, %d BATCH_MATMULs -> AAML_HEAD_BMM, %d attention blocks -> "
         "AAML_UNIFORM_ATTN, %d -> AAML_ATTN_PRE, %d ops on the [CLS] row only; "
         "removed %zu tensors, %zu buffers; %zu ops, %zu bytes\n",
         reshapes, bmms, uniform, n_pre, cls_ops, removed, removed_bufs,
         m->subgraphs[0]->operators.size(), (size_t)fbb.GetSize());
  return 0;
}
