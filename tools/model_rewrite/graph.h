// Graph helpers shared by the rewrite passes: a view of subgraph 0 of a
// tflite::ModelT (object API) with producer / consumer indices, plus small
// accessors for tensors, constants and quantization.
#ifndef TOOLS_MODEL_REWRITE_GRAPH_H_
#define TOOLS_MODEL_REWRITE_GRAPH_H_

#include <algorithm>
#include <cstring>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "tensorflow/lite/schema/schema_generated.h"

namespace rewrite {

using namespace tflite;

inline BuiltinOperator OpCode(const ModelT& m, const OperatorT& op) {
  const auto& oc = m.operator_codes[op.opcode_index];
  return std::max(oc->builtin_code, static_cast<BuiltinOperator>(oc->deprecated_builtin_code));
}

struct Graph {
  ModelT& m;
  SubGraphT& g;
  std::map<int, std::vector<int>> consumers;  // tensor -> op indices
  std::map<int, int> producer;                // tensor -> op index
  std::vector<bool> drop;                     // ops to remove at Compact()

  explicit Graph(ModelT& model) : m(model), g(*model.subgraphs[0]) { Index(); }

  // Rebuilds the indices; call after changing the op list.
  void Index() {
    consumers.clear();
    producer.clear();
    drop.assign(g.operators.size(), false);
    for (int k = 0; k < (int)g.operators.size(); ++k) {
      for (int t : g.operators[k]->inputs) if (t >= 0) consumers[t].push_back(k);
      for (int t : g.operators[k]->outputs) producer[t] = k;
    }
  }
  // Removes the ops marked in drop[] and re-indexes.
  void Compact() {
    std::vector<std::unique_ptr<OperatorT>> ops;
    for (size_t k = 0; k < g.operators.size(); ++k)
      if (!drop[k]) ops.push_back(std::move(g.operators[k]));
    g.operators = std::move(ops);
    Index();
  }

  OperatorT& Op(int k) { return *g.operators[k]; }
  BuiltinOperator Code(int k) { return OpCode(m, Op(k)); }
  TensorT& Tensor(int t) { return *g.tensors[t]; }
  int ProducerOf(int t) const {
    auto it = producer.find(t);
    return it == producer.end() ? -1 : it->second;
  }
  bool IsGraphIo(int t) const {
    for (int x : g.inputs) if (x == t) return true;
    for (int x : g.outputs) if (x == t) return true;
    return false;
  }
  // an intermediate tensor read by exactly one op
  bool SingleUse(int t) { return !IsGraphIo(t) && consumers[t].size() == 1; }
  bool IsCustom(int k, const char* name) {
    const auto& oc = m.operator_codes[Op(k).opcode_index];
    return oc->builtin_code == BuiltinOperator_CUSTOM && oc->custom_code == name;
  }
  bool IsConst(int t) { return !m.buffers[Tensor(t).buffer]->data.empty(); }

  // value of a constant int8 scalar
  bool ScalarConstI8(int t, int8_t* v) {
    const auto& b = m.buffers[Tensor(t).buffer]->data;
    if (Tensor(t).type != TensorType_INT8 || b.size() != 1) return false;
    *v = (int8_t)b[0];
    return true;
  }
  // values of a constant int32 tensor
  bool ConstI32(int t, std::vector<int32_t>* v) {
    const auto& b = m.buffers[Tensor(t).buffer]->data;
    if (Tensor(t).type != TensorType_INT32 || b.empty() || b.size() % 4) return false;
    v->resize(b.size() / 4);
    memcpy(v->data(), b.data(), b.size());
    return true;
  }
  // new constant int32 tensor (with its own buffer); returns its index
  int AddConstI32(const std::vector<int32_t>& v, const std::string& name) {
    auto buf = std::make_unique<BufferT>();
    buf->data.resize(v.size() * 4);
    memcpy(buf->data.data(), v.data(), v.size() * 4);
    m.buffers.push_back(std::move(buf));
    auto t = std::make_unique<TensorT>();
    t->name = name;
    t->type = TensorType_INT32;
    t->shape = {(int32_t)v.size()};
    t->buffer = m.buffers.size() - 1;
    g.tensors.push_back(std::move(t));
    return g.tensors.size() - 1;
  }
  // operator-code index of custom op `name` (added if missing)
  int CustomOpcode(const char* name) {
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
};

struct Quant {
  float scale;
  int32_t zp;
};
// per-tensor quantization of a tensor
inline bool PerTensorQuant(const TensorT& t, Quant* q) {
  if (!t.quantization || t.quantization->scale.size() != 1 ||
      t.quantization->zero_point.size() != 1)
    return false;
  q->scale = t.quantization->scale[0];
  q->zp = (int32_t)t.quantization->zero_point[0];
  return true;
}

// little-endian custom_options builder
struct Options {
  std::vector<uint8_t> bytes;
  void U8(uint8_t v) { bytes.push_back(v); }
  void Raw4(const void* p) {
    const uint8_t* b = static_cast<const uint8_t*>(p);
    bytes.insert(bytes.end(), b, b + 4);
  }
  void Q(const Quant& q) { Raw4(&q.scale); Raw4(&q.zp); }
};
// turns op k into custom op `name` with the given operands and options
inline void MakeCustom(Graph& G, int k, const char* name, std::vector<int32_t> inputs,
                       std::vector<int32_t> outputs, std::vector<uint8_t> options) {
  OperatorT& op = G.Op(k);
  op.opcode_index = G.CustomOpcode(name);
  op.builtin_options.Reset();
  op.custom_options = std::move(options);
  op.custom_options_format = CustomOptionsFormat_FLEXBUFFERS;
  op.inputs = std::move(inputs);
  op.outputs = std::move(outputs);
}

}  // namespace rewrite

#endif  // TOOLS_MODEL_REWRITE_GRAPH_H_
