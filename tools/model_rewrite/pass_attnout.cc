// Pass 13: AAML_SELF_ATTN + the FULLY_CONNECTED on its output (the output
// projection) become AAML_SELF_ATTN version 2, after reordering the heads.
//
// Fusion: the context O must be read only by that FC. The op gets the FC's
// weights and bias as inputs 6 and 7 and O's quantization in its options, so
// the kernel computes the FC with TFLM's own parameters. Knowing which heads
// are the same in every row, it computes their part of the FC once.
//
// Head order (order_file, one line per block in execution order: new position
// -> old head): head h's rows in the Q, K and V weights and biases and its
// columns in the output projection move together. The projection is the same
// integer sum in another order, so its output is unchanged for any input. It
// only affects speed: heads that are rarely uniform lie next to each other.
// As in pass 11 the per-channel scales move with their rows, and head 0 must
// stay first: TFLM uses scale[0] for every channel.
#include <cstdio>
#include <fstream>
#include <sstream>

#include "passes.h"

namespace rewrite {
namespace {

// tensor t is a constant read by op k only, in a buffer of its own
bool Private(Graph& G, int t, std::map<uint32_t, int>& uses) {
  return t >= 0 && G.IsConst(t) && G.consumers[t].size() == 1 && uses[G.Tensor(t).buffer] == 1;
}

bool PermuteHeads(Graph& G, int k, int fc, const std::vector<int>& p, int H) {
  std::map<uint32_t, int> uses;
  for (const auto& t : G.g.tensors) ++uses[t->buffer];
  const int N = G.Tensor(G.Op(k).inputs[0]).shape.back(), D = N / H;
  std::vector<int> fcs;
  for (int i = 0; i < 3; ++i) {
    const int t = G.Op(k).inputs[i], f = G.ProducerOf(t);
    if (f < 0 || !G.SingleUse(t) || G.Code(f) != BuiltinOperator_FULLY_CONNECTED ||
        G.Op(f).inputs.size() != 3)
      return false;
    const TensorT &w = G.Tensor(G.Op(f).inputs[1]), &b = G.Tensor(G.Op(f).inputs[2]);
    if (!Private(G, G.Op(f).inputs[1], uses) || !Private(G, G.Op(f).inputs[2], uses) ||
        w.type != TensorType_INT8 || b.type != TensorType_INT32 || w.shape.size() != 2 ||
        w.shape[0] != N || !w.quantization || !b.quantization)
      return false;
    fcs.push_back(f);
  }
  const int wo = G.Op(fc).inputs[1];
  if (!Private(G, wo, uses) || G.Tensor(wo).shape.size() != 2 || G.Tensor(wo).shape[1] != N)
    return false;
  // rows of W and b (r bytes each), and the scales, by blocks of D
  auto rows = [&](auto& v, size_t r) {
    const auto o = std::vector<typename std::decay<decltype(v[0])>::type>(v.begin(), v.end());
    for (int h = 0; h < H; ++h)
      std::copy_n(o.begin() + p[h] * D * r, D * r, v.begin() + h * D * r);
  };
  for (int f : fcs) {
    TensorT &w = G.Tensor(G.Op(f).inputs[1]), &b = G.Tensor(G.Op(f).inputs[2]);
    rows(G.m.buffers[w.buffer]->data, w.shape[1]);
    rows(G.m.buffers[b.buffer]->data, 4);
    if ((int)w.quantization->scale.size() == N) rows(w.quantization->scale, 1);
    if ((int)b.quantization->scale.size() == N) rows(b.quantization->scale, 1);
  }
  auto& d = G.m.buffers[G.Tensor(wo).buffer]->data;
  const std::vector<uint8_t> o(d.begin(), d.end());
  for (size_t r = 0; r < o.size(); r += N)
    for (int h = 0; h < H; ++h) memcpy(&d[r + h * D], &o[r + p[h] * D], D);
  return true;
}

}  // namespace

int FoldAttentionOutput(Graph& G, const char* order_file) {
  std::ifstream f;
  if (order_file) {
    f.open(order_file);
    if (!f) { fprintf(stderr, "cannot open %s\n", order_file); return -1; }
  }
  int folded = 0;
  for (int k = 0; k < (int)G.g.operators.size(); ++k) {
    if (!G.IsCustom(k, "AAML_SELF_ATTN") || G.Op(k).custom_options[0] != 1) continue;
    const int o = G.Op(k).outputs[0];
    if (!G.SingleUse(o)) continue;
    const int c = G.consumers[o][0];
    if (G.Code(c) != BuiltinOperator_FULLY_CONNECTED || G.Op(c).inputs.size() != 3 ||
        G.Op(c).inputs[0] != o)
      continue;
    const auto* fo = G.Op(c).builtin_options.AsFullyConnectedOptions();
    const int w = G.Op(c).inputs[1], b = G.Op(c).inputs[2], y = G.Op(c).outputs[0];
    Quant qo;
    if (!fo || fo->fused_activation_function != ActivationFunctionType_NONE || !G.IsConst(w) ||
        b < 0 || !G.IsConst(b) || G.Tensor(w).type != TensorType_INT8 ||
        G.Tensor(b).type != TensorType_INT32 || G.Tensor(y).type != TensorType_INT8 ||
        !PerTensorQuant(G.Tensor(o), &qo))
      continue;
    const int H = G.Op(k).custom_options[1];
    std::string line;
    if (order_file && std::getline(f, line)) {
      std::istringstream ls(line);
      std::vector<int> p;
      std::vector<bool> seen(H, false);
      for (int v; ls >> v;) {
        if (v < 0 || v >= H || seen[v]) { fprintf(stderr, "%s: not a permutation\n", order_file); return -1; }
        seen[v] = true;
        p.push_back(v);
      }
      if ((int)p.size() != H || p[0] != 0) { fprintf(stderr, "%s: bad line\n", order_file); return -1; }
      if (!PermuteHeads(G, k, c, p, H)) { fprintf(stderr, "cannot reorder heads\n"); return -1; }
    }
    // run at the FC's place: Q, K, V are never modified, so they still hold
    std::vector<int32_t> in = G.Op(k).inputs;
    in.push_back(w);
    in.push_back(b);
    Options opt;
    opt.bytes = G.Op(k).custom_options;
    opt.bytes[0] = 2;
    opt.Q(qo);
    MakeCustom(G, c, "AAML_SELF_ATTN", in, {y}, opt.bytes);
    G.drop[k] = true;
    printf("pass 13: self-attention + output projection -> %s\n", G.Tensor(y).name.c_str());
    ++folded;
  }
  if (folded) G.Compact();
  return folded;
}

}  // namespace rewrite
