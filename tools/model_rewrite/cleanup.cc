// Removal of tensors and buffers no op uses any more, with index remapping.
#include "passes.h"

namespace rewrite {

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

}  // namespace rewrite
