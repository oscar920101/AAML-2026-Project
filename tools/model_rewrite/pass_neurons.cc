// Pass 11: reorder the hidden neurons of each feed-forward block.
//
// FFN 1 (hidden = relu(x * W1^T + b1)) and FFN 2 (y = hidden * W2^T + b2): a
// permutation of the hidden neurons applied to W1's rows, b1 and W2's columns
// leaves y exactly the same for any input (each y is the same integer sum in
// another order, and every hidden value is computed as before).
//
// The NPU's sparse GEMM (npu_sparse.v) skips the W2 columns whose neuron is
// zero for all tokens, and loads the others in runs of neighbouring columns.
// Putting the neurons that are often active next to each other makes those
// runs long. The order comes from a file: one line per feed-forward block (in
// execution order), a permutation of 0 .. K-1 (new position -> old neuron),
// made by neuron_order.py from recorded activations. It only affects speed.
//
// The weights carry one scale per channel, but TFLM's int8 FULLY_CONNECTED
// uses scale[0] for all of them. The scales move with their neurons, and
// neuron 0 stays in place (required of the file), so scale[0] and with it
// TFLM's output multiplier are unchanged.
#include <cstdio>
#include <fstream>
#include <sstream>

#include "passes.h"

namespace rewrite {

int ReorderNeurons(Graph& G, const char* order_file) {
  std::ifstream f(order_file);
  if (!f) { fprintf(stderr, "cannot open %s\n", order_file); return -1; }
  std::map<uint32_t, int> buffer_uses;
  for (const auto& t : G.g.tensors) ++buffer_uses[t->buffer];
  int changed = 0;
  for (int k = 0; k < (int)G.g.operators.size(); ++k) {
    if (G.Code(k) != BuiltinOperator_FULLY_CONNECTED || G.Op(k).inputs.size() != 3) continue;
    const int h = G.Op(k).outputs[0];
    if (!G.SingleUse(h)) continue;
    const int k2 = G.consumers[h][0];
    if (G.Code(k2) != BuiltinOperator_FULLY_CONNECTED || G.Op(k2).inputs[0] != h) continue;
    const int w1 = G.Op(k).inputs[1], b1 = G.Op(k).inputs[2], w2 = G.Op(k2).inputs[1];
    if (w1 < 0 || b1 < 0 || w2 < 0) continue;
    const TensorT &t1 = G.Tensor(w1), &t2 = G.Tensor(w2), &tb = G.Tensor(b1);
    if (t1.type != TensorType_INT8 || t2.type != TensorType_INT8 || tb.type != TensorType_INT32 ||
        t1.shape.size() != 2 || t2.shape.size() != 2 || t1.shape[0] != t2.shape[1])
      continue;
    const size_t H = t1.shape[0], K = t1.shape[1], N = t2.shape[0];
    if (H < 1024) continue;
    // constants used only here, all weight zero points 0
    bool ok = t1.quantization && tb.quantization;
    if (ok)
      for (int64_t z : t1.quantization->zero_point) ok = ok && z == 0;
    for (int t : {w1, b1, w2})
      ok = ok && G.IsConst(t) && G.consumers[t].size() == 1 && buffer_uses[G.Tensor(t).buffer] == 1;
    auto &d1 = G.m.buffers[t1.buffer]->data, &d2 = G.m.buffers[t2.buffer]->data,
         &db = G.m.buffers[tb.buffer]->data;
    if (!ok || d1.size() != H * K || d2.size() != N * H || db.size() != 4 * H) continue;
    std::string line;
    if (!std::getline(f, line)) { fprintf(stderr, "%s: too few lines\n", order_file); return -1; }
    std::istringstream ls(line);
    std::vector<size_t> p;
    std::vector<bool> seen(H, false);
    for (size_t v; ls >> v;) {
      if (v >= H || seen[v]) { fprintf(stderr, "%s: not a permutation\n", order_file); return -1; }
      seen[v] = true;
      p.push_back(v);
    }
    if (p.size() == H && p[0] != 0) { fprintf(stderr, "%s: neuron 0 moved\n", order_file); return -1; }
    if (p.size() != H) { fprintf(stderr, "%s: wrong length\n", order_file); return -1; }
    const std::vector<uint8_t> o1(d1.begin(), d1.end()), o2(d2.begin(), d2.end()),
        ob(db.begin(), db.end());
    for (size_t i = 0; i < H; ++i) {
      memcpy(&d1[i * K], &o1[p[i] * K], K);
      memcpy(&db[i * 4], &ob[p[i] * 4], 4);
      for (size_t n = 0; n < N; ++n) d2[n * H + i] = o2[n * H + p[i]];
    }
    // per-channel scales (weights and bias) follow their neuron
    for (auto* v : {&t1.quantization->scale, &tb.quantization->scale})
      if (v->size() == H) {
        const std::vector<float> o(v->begin(), v->end());
        for (size_t i = 0; i < H; ++i) (*v)[i] = o[p[i]];
      }
    ++changed;
  }
  return changed;
}

}  // namespace rewrite
