// Offline graph rewrite of the BERT model: reads a .tflite, runs the passes
// (passes.h; overview in README.md next to this file) and writes the result.
// Every pass keeps the int8 output bit-identical for any input.
//
// usage: rewrite_model [--no-bmm] [--no-uniform] [--no-pre] [--no-cls] [--no-ln]
//                      [--no-addln] [--no-const] [--no-slice]
//                      [--no-attnsm] [--no-fcorder] [--no-selfattn] [--no-attnout] [--order FILE] [--heads FILE]
//                      [--refs FILE]
//                      in.tflite out.tflite
// --order: neuron order of the feed-forward blocks (pass 11; without it the
// neurons stay as they are).
// --heads: head order of the non-uniform attention blocks (pass 13).
// --refs: reference rows of the LayerNorm outputs (pass 14; none without it).
// Every pass is on by default; each flag turns one off.
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iterator>

#include "passes.h"

using namespace rewrite;

int main(int argc, char** argv) {
  bool bmm = true, uniform = true, cls = true, pre = true, ln = true, addln = true,
       cfold = true, slice = true, attnsm = true, fcorder = true, selfattn = true, attnout = true;
  std::vector<const char*> files;
  const char *order = nullptr, *heads = nullptr, *refs = nullptr;
  for (int i = 1; i < argc; ++i) {
    if (!strcmp(argv[i], "--no-bmm")) bmm = false;
    else if (!strcmp(argv[i], "--no-uniform")) uniform = false;
    else if (!strcmp(argv[i], "--no-cls")) cls = false;
    else if (!strcmp(argv[i], "--no-pre")) pre = false;
    else if (!strcmp(argv[i], "--no-ln")) ln = false;
    else if (!strcmp(argv[i], "--no-addln")) addln = false;
    else if (!strcmp(argv[i], "--no-const")) cfold = false;
    else if (!strcmp(argv[i], "--no-slice")) slice = false;
    else if (!strcmp(argv[i], "--no-attnsm")) attnsm = false;
    else if (!strcmp(argv[i], "--no-fcorder")) fcorder = false;
    else if (!strcmp(argv[i], "--no-selfattn")) selfattn = false;
    else if (!strcmp(argv[i], "--no-attnout")) attnout = false;
    else if (!strcmp(argv[i], "--heads") && i + 1 < argc) heads = argv[++i];
    else if (!strcmp(argv[i], "--refs") && i + 1 < argc) refs = argv[++i];
    else if (!strcmp(argv[i], "--order") && i + 1 < argc) order = argv[++i];
    else files.push_back(argv[i]);
  }
  if (files.size() != 2) {
    fprintf(stderr,
            "usage: %s [--no-bmm] [--no-uniform] [--no-pre] [--no-cls] [--no-ln] "
            "[--no-addln] [--no-const] [--no-slice] [--no-attnsm] [--no-fcorder] [--no-selfattn] [--no-attnout] [--order FILE] [--heads FILE] [--refs FILE] "
            "in.tflite out.tflite\n",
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
  // the attention pass matches the AAML_HEAD_BMM ops made by pass 2
  const AttentionCounts attn = bmm ? FoldAttention(G, uniform, pre) : AttentionCounts();
  const int cls_ops = cls ? FoldClsRow(G) : 0;
  // after pass 4, so the last LayerNorm is matched with its row-0 shapes
  const int lns = ln ? FoldLayerNorms(G) : 0;
  const int addlns = ln && addln ? FoldResidualAdds(G) : 0;
  const int consts = cfold ? FoldConstantMuls(G) : 0;
  const int slices = slice ? RemoveIdentitySlices(G) : 0;
  const int attnsms = bmm && pre && attnsm ? FoldAttnSoftmax(G) : 0;
  const int fcmoves = fcorder ? GroupSharedInputFcs(G) : 0;
  const int ffns = order ? ReorderNeurons(G, order) : 0;
  if (ffns < 0) return 1;
  // after pass 10, which moved V's FC in front of the scores
  const int selfattns = attnsms && selfattn ? FoldSelfAttention(G) : 0;
  const int attnouts = selfattns && attnout ? FoldAttentionOutput(G, heads) : 0;
  if (attnouts < 0) return 1;
  const int refrows = refs ? AddReferenceRows(G, refs) : 0;
  if (refrows < 0) return 1;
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
         "AAML_UNIFORM_ATTN, %d -> AAML_ATTN_PRE, %d ops on the [CLS] row only, "
         "%d LayerNorms -> AAML_LAYER_NORM (%d with their residual ADD), %d constant MULs, %d identity slices, %d ATTN_PRE + SOFTMAX, %d FCs moved next to their input's other FCs, %d FFNs with reordered neurons, %d self-attention blocks -> AAML_SELF_ATTN (%d with their output projection), %d reference rows; "
         "removed %zu tensors, %zu buffers; %zu ops, %zu bytes\n",
         reshapes, bmms, attn.uniform, attn.pre, cls_ops, lns, addlns, consts, slices, attnsms, fcmoves, ffns, selfattns, attnouts, refrows, removed, removed_bufs,
         m->subgraphs[0]->operators.size(), (size_t)fbb.GetSize());
  return 0;
}
