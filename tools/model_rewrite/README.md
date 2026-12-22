# Offline model rewrite

`run.sh` builds the tool and regenerates
`Platform/sw/models/bert_medium_int8_fold.tflite` (the model the board runs,
`MODEL_FILE` in `Platform/sw/project.mk`) from the stock
`bert_medium_int8.tflite`. It needs the TFLM tree from `make sw_build`
(`Platform/build/sw/src`) for the flatbuffers and schema headers.

Every pass keeps the int8 output bit-identical for **any** input. To check it,
run `tools/host_sim/compare_models.sh`, which diffs the stock model and the
rewritten one on random inputs in the host simulation.

| File | Contents |
|---|---|
| `main.cc` | argument parsing, pass order, writing the model |
| `graph.h` | `Graph`: subgraph view with producer / consumer indices, tensor and constant helpers, `MakeCustom` |
| `tflm_math.h` | TFLM's multiplier rounding (used only to pick candidates; the kernels re-check in Prepare) |
| `pass_layout.cc` | passes 1–2 |
| `pass_attention.cc` | pass 3 |
| `pass_cls_row.cc` | pass 4 |
| `pass_layernorm.cc` | passes 5–6 |
| `pass_const.cc` | pass 7 (uses TFLM's `QuantizeMultiplier` and reference MUL, built from the TFLM tree) |
| `pass_slice.cc` | pass 8 |
| `pass_attnsm.cc` | pass 9 |
| `pass_order.cc` | pass 10 |
| `pass_neurons.cc` | pass 11 (`neuron_order.txt`, made by `neuron_order.py`) |
| `pass_selfattn.cc` | pass 12 |
| `pass_attnout.cc` | pass 13 (`head_order.txt`) |
| `pass_refrow.cc` | pass 14 (`ref_rows.txt`, made by `ref_rows.py`) |
| `cleanup.cc` | removes unused tensors and buffers, remaps indices |
| `list_ops.py` | prints a model's ops and tensors (`pip install tflite`) |

## Passes

1. **Fold RESHAPEs** next to the attention TRANSPOSEs. Two patterns are
   folded: `FC → RESHAPE → TRANSPOSE` and `TRANSPOSE → RESHAPE → FC`. A RESHAPE
   only reinterprets a contiguous buffer. The patched `transpose.cc` takes the
   4-D shape from the side that has the permutation's rank.
2. **`AAML_HEAD_BMM`** (`head_bmm.cc`). Each BATCH_MATMUL absorbs the
   `[0, 2, 1, 3]` TRANSPOSEs around it. The custom op reads and writes each
   head's column block `[h*D, (h+1)*D)` of a `[T, H*D]` tensor through row
   strides.
3. **Attention score chain.** In front of each softmax,
   `MUL(S, c1) → ADD(mask) → ADD(c2)` becomes **`AAML_ATTN_PRE`**
   (`attn_pre.cc`). When the mask is uniform, the op is one table lookup per
   score. `--no-pre` turns this off.
   - First, a block whose MUL gives one value for all 256 int8 scores becomes
     **`AAML_UNIFORM_ATTN`** (`uniform_attn.cc`). With this model's
     quantization that is 6 of the 8 layers. `--no-uniform` turns this off.
   - Those blocks run Q/K FC → Q·Kᵀ → MUL/ADD/ADD/SOFTMAX → P·V → output FC.
     In them the softmax input depends only on the mask, so every row is the
     same.
   - The op computes one softmax row and one context row. The output
     projection runs on that row, and the residual ADD broadcasts it.
   - The Q/K projections are removed.
4. **[CLS] row only.** The classifier reads row 0 of the last encoder output
   (STRIDED_SLICE `[:, 0, :]`). The row-wise ops in front of it run on row 0
   only. Their inputs from earlier ops are sliced to row 0 by inserted
   STRIDED_SLICEs. `--no-cls` turns this off.
5. **LayerNorm.** The ten ops of each LayerNorm (MEAN, SQUARED_DIFFERENCE,
   MEAN, ADD(eps), RSQRT, MUL(γ), MUL(x, ·), MUL(m, ·), SUB(β, ·), ADD) become
   **`AAML_LAYER_NORM`** (`layer_norm.cc`), which runs the same steps with
   the stock arithmetic. Runs after pass 4. `--no-ln` turns this off.
6. **Residual ADD.** When the LayerNorm's input x = ADD(a, b) is read by
   nothing else (all 17 in this model), the ADD is folded in too:
   `AAML_LAYER_NORM(a, b, γ, β, eps)`, custom_options version 2 with x's
   quantization appended. The kernel runs the same ADD (stock parameters,
   NPU or reference code) and the NPU writes the row sums of x while it writes
   x, so `MEAN(x)` needs no separate pass. `--no-addln` turns this off (the
   output is then the round-29 model byte for byte).
7. **Constant MULs.** A MUL with a constant int8 scalar operand, per-tensor
   quantization and no fused activation is evaluated with TFLM's own
   arithmetic (`QuantizeMultiplier` for the parameters,
   `reference_integer_ops::MulElementwise`) on all 256 values of its other
   input. If every result is the same, its output becomes a constant tensor
   holding that value and the MUL is removed; then every op whose outputs
   nobody reads (and that are not graph outputs) is removed, repeatedly. In
   this model that is the attention mask's `MUL(·, −10000)` (always 127),
   which also removes the CAST, SUB, QUANTIZE and RESHAPE in front of it.
   The model's mask input stays (unused). `--no-const` turns this off (the
   output is then the round-30 model byte for byte).
8. **Identity STRIDED_SLICEs.** A STRIDED_SLICE with begin 0 and stride 1 on
   every axis and as many output as input elements copies its input byte for
   byte. When only FULLY_CONNECTED data inputs read it (TFLM's FC takes the
   batch count from its output shape and the depth from the filter, never
   the input shape), they read the slice's input instead and the slice is
   removed. Here: the classifier's `[:, 0, :]` on the one-row output of the
   last layer (after pass 4). `--no-slice` turns this off (the output is then
   the round-31 model byte for byte).
9. **ATTN_PRE + SOFTMAX.** An `AAML_ATTN_PRE` (version 1) whose output C is
   read only by an int8 SOFTMAX becomes `AAML_ATTN_PRE` version 2, which
   writes the SOFTMAX output itself. The options are version 1's with the
   version byte set to 2, then C's quantization and the softmax beta; the
   kernel computes the softmax parameters with TFLM's
   `CalculateSoftmaxParams`. Needs the ROWOP input remap (NPU flag 5) for
   its NPU path. `--no-attnsm` turns this off (the output is then the
   round-32 model byte for byte).
10. **FULLY_CONNECTEDs on one input back to back.** An FC whose data input is
    also the data input of an earlier FC, and whose other inputs are
    constants, is moved to right after the run of FCs on that input. Only
    the execution order changes. Here: the V projection of the two
    non-uniform attention layers moves next to Q and K, so the GEMM keeps X
    in its buffers (`X_KEEP`). `--no-fcorder` turns this off (the output is
    then the round-38 model byte for byte).
11. **Neuron order of the feed-forward blocks.** The 2048 hidden neurons of
    each block are permuted: rows of FFN 1's weights and bias, columns of
    FFN 2's weights (`neuron_order.txt`, one line per block, new position →
    old neuron). Every output is the same integer sum in another order. The
    NPU's sparse GEMM skips the FFN 2 columns whose neuron is at its zero
    point; with the often active neurons next to each other it reads them in
    long bursts. The order was made from the 5 public samples and only
    affects speed. Neuron 0 stays first (TFLM uses `scale[0]` for all
    channels). Without `--order FILE` the pass does nothing.
12. **`AAML_SELF_ATTN`** (`self_attn.cc`). In the two non-uniform attention
    blocks, `AAML_HEAD_BMM` (Q·Kᵀ) → `AAML_ATTN_PRE` v2 → `AAML_HEAD_BMM`
    (P·V) becomes one op, with the quantization of the tensors that disappear
    in its options. The kernel looks at each head's scores (the NPU reports
    the smallest and largest): if every softmax input is the same, every row
    of the head is the same, and it needs neither the softmax nor the
    product. `--no-selfattn` turns this off (and pass 13).
13. **Output projection into `AAML_SELF_ATTN`** (version 2). The
    FULLY_CONNECTED on the context joins the op, which computes the part of
    the heads found uniform once instead of once per row. First the heads
    are permuted (`head_order.txt`, one line per block): their rows in the
    Q / K / V weights and biases and their columns in the output projection
    move together, so again the sums only change order. Heads that are rarely
    uniform lie next to each other. Head 0 stays first (`scale[0]`).
    `--no-attnout` turns this off.
14. **Reference rows.** In the last layers many columns of a LayerNorm's
    output hold one value in all tokens. The op gets a row `ref` of such
    values (`ref_rows.txt`, one line per LayerNorm, `-` = none) in its
    options. The FULLY_CONNECTEDs on that output then compute
    Σ (x − ref)·W with a bias that includes Σ (ref + x_off)·W, which is the
    same integer sum for any row, and the NPU skips the columns that equal
    `ref` in a whole 25-token pass. The row was made from the 5 public samples
    and only affects speed. Without `--refs FILE` the pass does nothing.

Only single-consumer intermediates are folded. Unused tensors and buffers are
removed at the end.
