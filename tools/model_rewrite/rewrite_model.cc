// Offline graph rewrite of the BERT model. Every step only changes how bytes
// are laid out or which op reads them, never the arithmetic, so the result is
// the same for any input.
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
// Only ops whose intermediate tensor has a single consumer are folded. Unused
// tensors are removed and all tensor indices are remapped.
//
// Build/run: see run.sh next to this file.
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
  bool bmm = true;
  std::vector<const char*> files;
  for (int i = 1; i < argc; ++i) {
    if (!strcmp(argv[i], "--no-bmm")) bmm = false;
    else files.push_back(argv[i]);
  }
  if (files.size() != 2) {
    fprintf(stderr, "usage: %s [--no-bmm] in.tflite out.tflite\n", argv[0]);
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
  const size_t removed = RemoveUnusedTensors(*m);

  // TFLM's flatbuffers copy has no implicit default allocator: pass one.
  flatbuffers::DefaultAllocator alloc;
  flatbuffers::FlatBufferBuilder fbb(64 << 20, &alloc);
  FinishModelBuffer(fbb, Model::Pack(fbb, m.get()));
  flatbuffers::Verifier v2(fbb.GetBufferPointer(), fbb.GetSize());
  if (!VerifyModelBuffer(v2)) { fprintf(stderr, "output does not verify\n"); return 1; }
  std::ofstream o(files[1], std::ios::binary);
  o.write(reinterpret_cast<const char*>(fbb.GetBufferPointer()), fbb.GetSize());
  printf("folded %d RESHAPEs, %d BATCH_MATMULs -> AAML_HEAD_BMM; removed %zu tensors; "
         "%zu ops, %zu bytes\n", reshapes, bmms, removed,
         m->subgraphs[0]->operators.size(), (size_t)fbb.GetSize());
  return 0;
}
