// The rewrite passes, in the order main.cc runs them. Each returns how many
// places it changed. See README.md in this directory for what each does.
#ifndef TOOLS_MODEL_REWRITE_PASSES_H_
#define TOOLS_MODEL_REWRITE_PASSES_H_

#include <cstddef>

#include "graph.h"

namespace rewrite {

// pass_layout.cc
int FoldReshapes(Graph& G);        // pass 1
int FoldHeadTransposes(Graph& G);  // pass 2: BATCH_MATMUL -> AAML_HEAD_BMM

// pass_attention.cc, pass 3. Score chains become AAML_ATTN_PRE (if `pre`);
// with `uniform`, blocks whose scores cannot matter become AAML_UNIFORM_ATTN.
struct AttentionCounts {
  int pre = 0, uniform = 0;
};
AttentionCounts FoldAttention(Graph& G, bool uniform, bool pre);

// pass_cls_row.cc, pass 4: last layer on the [CLS] row only. Returns the
// number of ops limited to row 0.
int FoldClsRow(Graph& G);

// pass_layernorm.cc, pass 5: each ten-op LayerNorm -> AAML_LAYER_NORM.
int FoldLayerNorms(Graph& G);
// pass_layernorm.cc, pass 6: the residual ADD in front of an AAML_LAYER_NORM
// is folded into it (version 2).
int FoldResidualAdds(Graph& G);

// pass_const.cc, pass 7: an int8 MUL whose output is the same for every input
// value becomes a constant tensor; ops left without readers are removed.
int FoldConstantMuls(Graph& G);

// pass_slice.cc, pass 8: a STRIDED_SLICE that copies its whole input is
// removed when only FULLY_CONNECTED data inputs read it.
int RemoveIdentitySlices(Graph& G);

// pass_attnsm.cc, pass 9: AAML_ATTN_PRE -> SOFTMAX becomes AAML_ATTN_PRE
// version 2 (output = the softmax).
int FoldAttnSoftmax(Graph& G);

// pass_order.cc, pass 10: a FULLY_CONNECTED is moved next to the earlier
// FULLY_CONNECTEDs that read the same input (execution order only).
int GroupSharedInputFcs(Graph& G);

// pass_neurons.cc, pass 11: permutes the hidden neurons of each feed-forward
// block in the order given by order_file; -1 = error.
int ReorderNeurons(Graph& G, const char* order_file);

// pass_selfattn.cc, pass 12: scores, softmax and context of a block ->
// AAML_SELF_ATTN.
int FoldSelfAttention(Graph& G);

// pass_attnout.cc, pass 13: the FULLY_CONNECTED on a block's context is
// folded into its AAML_SELF_ATTN (version 2), with the heads reordered by
// order_file (may be nullptr); -1 = error.
int FoldAttentionOutput(Graph& G, const char* order_file);

// pass_refrow.cc, pass 14: appends a reference row (ref_file) to the
// AAML_LAYER_NORM options; -1 = error.
int AddReferenceRows(Graph& G, const char* ref_file);

// cleanup.cc
size_t RemoveUnusedTensors(ModelT& m);
size_t RemoveUnusedBuffers(ModelT& m);

}  // namespace rewrite

#endif  // TOOLS_MODEL_REWRITE_PASSES_H_
