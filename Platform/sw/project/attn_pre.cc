// Custom op AAML_ATTN_PRE: the softmax input of one attention block,
//
//   A = MUL(S, c1)        c1 = 1/sqrt(D), scalar constant
//   B = ADD(A, mask)      mask: T elements, broadcast along the last axis
//   C = ADD(B, c2)        c2 scalar constant
//
// fused into one pass. For a fixed mask value m, C = G_m[S] is a function of
// the int8 score alone: G_m[s] = ADD(ADD(MUL(s, c1), m), c2), tabulated with
// TFLM's own MUL / ADD arithmetic (bit-exact, op_params.h). When all T mask
// values are the same (with this model's quantization the mask tensor is
// constant for any input), C is one table lookup per element: a single NPU
// elementwise pass with LA = G_m, LB = 0 and an identity requantization
// (MBQM(x, 2^30, 1) = x), instead of three passes. Otherwise the CPU evaluates
// the chain per element. When the mask is a constant tensor (model rewrite
// pass 7), Prepare builds the table, so Eval does not check or build it.
//
// Version 2 (model rewrite pass 9) also takes the SOFTMAX that reads C: the
// output is SOFTMAX(C), with the stock softmax parameters for C's
// quantization (CalculateSoftmaxParams). With a uniform mask it is one NPU
// ROWOP softmax whose input bytes go through G_m on the way in (flag
// NPU_RO_REMAP), so C is never stored. Otherwise C goes to a scratch buffer
// (CPU chain) and the stock fast softmax path runs on it.
//
// inputs: S [.., T], mask (T elements), c1, c2 (scalars); output C (shape of S),
//   or SOFTMAX(C) with version 2
// custom_options (little endian): u8 version (1 or 2), u8 0, u16 0,
//   then the quantization (float scale, int32 zero point) of A and of B;
//   version 2 adds the quantization of C and the softmax beta (float).
#include "attn_pre.h"

#include <string.h>

#include "fast_softmax.h"
#include "npu.h"
#include "op_params.h"
#include "tensorflow/lite/c/builtin_op_data.h"
#include "tensorflow/lite/c/common.h"
#include "tensorflow/lite/kernels/internal/reference/integer_ops/add.h"
#include "tensorflow/lite/kernels/internal/reference/integer_ops/mul.h"
#include "tensorflow/lite/kernels/kernel_util.h"
#include "tensorflow/lite/micro/kernels/kernel_util.h"
#include "tensorflow/lite/micro/kernels/softmax.h"

namespace {

struct OpData {
  bool valid;
  bool fused;                      // version 2: output = SOFTMAX(C)
  Quant qa, qb, qc;                // qc: C (version 2; else the output's)
  float beta;                      // version 2: softmax beta
  tflite::SoftmaxParams sm;        // version 2
  int32_t* rtab;                   // version 2: ROWOP table E, S, then G (576 words)
  int scratch_idx;                 // version 2: C for the CPU path
  int T, n;                        // mask length (= last axis), elements
  int8_t c2;
  int8_t t1[256];                  // A for each int8 score
  tflite::ArithmeticParams p1, p2; // the two ADDs
  int32_t* lut;                    // 512 int32: G_m, then 256 zeros
  int lut_mask;                    // m the table holds, -1 = none
  bool mask_fixed;                 // mask is a constant tensor with one value
};

void* Init(TfLiteContext* context, const char* buffer, size_t length) {
  auto* d = static_cast<OpData*>(
      tflite::GetMicroContext(context)->AllocatePersistentBuffer(sizeof(OpData)));
  if (d == nullptr) return nullptr;
  d->valid = false;
  d->fused = false;
  if (buffer != nullptr && length >= 4 + 16 && buffer[0] == 1) {
    d->qa = ReadQuant(buffer + 4);
    d->qb = ReadQuant(buffer + 12);
    d->valid = true;
  } else if (buffer != nullptr && length >= 4 + 16 + 12 && buffer[0] == 2) {
    d->qa = ReadQuant(buffer + 4);
    d->qb = ReadQuant(buffer + 12);
    d->qc = ReadQuant(buffer + 20);
    memcpy(&d->beta, buffer + 28, 4);
    d->fused = true;
    d->valid = true;
  }
  return d;
}

inline int8_t Chain(const OpData& d, int8_t s, int8_t m) {
  const int8_t b = tflite::reference_integer_ops::AddFunc(d.t1[(uint8_t)s], m, d.p1);
  return tflite::reference_integer_ops::AddFunc(b, d.c2, d.p2);
}

// G_m for mask value m: the EWISE table LA (version 1) or the ROWOP remap
// bytes after the softmax tables (version 2), written back for the NPU
void BuildTable(OpData* d, int8_t m) {
  if (d->fused) {
    int8_t* g = reinterpret_cast<int8_t*>(d->rtab + 512);
    for (int v = 0; v < 256; ++v) g[v] = Chain(*d, (int8_t)v, m);
    npu_cache_clean(g, 256);
  } else {
    for (int v = 0; v < 256; ++v) d->lut[v] = Chain(*d, (int8_t)v, m);
    npu_cache_clean(d->lut, 512 * 4);  // LA and the zero LB written in Prepare
  }
}

TfLiteStatus Prepare(TfLiteContext* context, TfLiteNode* node) {
  auto* d = static_cast<OpData*>(node->user_data);
  TF_LITE_ENSURE(context, d != nullptr && d->valid);
  TF_LITE_ENSURE_EQ(context, tflite::NumInputs(node), 4);
  TF_LITE_ENSURE_EQ(context, tflite::NumOutputs(node), 1);
  tflite::MicroContext* mc = tflite::GetMicroContext(context);
  TfLiteTensor* scores = mc->AllocateTempInputTensor(node, 0);
  TfLiteTensor* mask = mc->AllocateTempInputTensor(node, 1);
  TfLiteTensor* c1 = mc->AllocateTempInputTensor(node, 2);
  TfLiteTensor* c2 = mc->AllocateTempInputTensor(node, 3);
  TfLiteTensor* out = mc->AllocateTempOutputTensor(node, 0);
  TF_LITE_ENSURE(context, scores && mask && c1 && c2 && out);
  TF_LITE_ENSURE(context, scores->type == kTfLiteInt8 && mask->type == kTfLiteInt8 &&
                              c1->type == kTfLiteInt8 && c2->type == kTfLiteInt8 &&
                              out->type == kTfLiteInt8);
  TF_LITE_ENSURE(context, tflite::IsConstantTensor(c1) && tflite::IsConstantTensor(c2));
  TF_LITE_ENSURE_EQ(context, tflite::NumElements(c1), 1);
  TF_LITE_ENSURE_EQ(context, tflite::NumElements(c2), 1);
  const int sr = tflite::NumDimensions(scores);
  TF_LITE_ENSURE(context, sr >= 1);
  d->T = scores->dims->data[sr - 1];
  d->n = (int)tflite::NumElements(scores);
  TF_LITE_ENSURE_EQ(context, (int)tflite::NumElements(out), d->n);
  TF_LITE_ENSURE_EQ(context, (int)tflite::NumElements(mask), d->T);
  const int mr = tflite::NumDimensions(mask);
  TF_LITE_ENSURE(context, mr >= 1 && mask->dims->data[mr - 1] == d->T);

  // t1[s] = A = MUL(S, c1) for every int8 score
  tflite::ArithmeticParams mp;
  TF_LITE_ENSURE_STATUS(MulOpParams(context, QuantOf(scores), QuantOf(c1), d->qa, &mp));
  const int8_t c1v = c1->data.int8[0];
  for (int v = -128; v < 128; ++v) {
    const int8_t in = (int8_t)v;
    tflite::reference_integer_ops::MulElementwise(1, mp, &in, &c1v, &d->t1[(uint8_t)in]);
  }
  // the two ADDs: B = A + mask, C = B + c2
  TF_LITE_ENSURE_STATUS(AddOpParams(context, d->qa, QuantOf(mask), d->qb, &d->p1));
  if (!d->fused) d->qc = QuantOf(out);
  TF_LITE_ENSURE_STATUS(AddOpParams(context, d->qb, QuantOf(c2), d->qc, &d->p2));
  d->c2 = c2->data.int8[0];

  if (d->fused) {
    // the stock softmax parameters, for an int8 input with C's quantization
    TfLiteTensor cin = {};
    cin.type = kTfLiteInt8;
    cin.params.scale = d->qc.scale;
    cin.params.zero_point = d->qc.zp;
    d->sm = tflite::SoftmaxParams();
    TfLiteSoftmaxParams sp = {};
    sp.beta = d->beta;
    TF_LITE_ENSURE_STATUS(tflite::CalculateSoftmaxParams(context, &cin, out, &sp, &d->sm));
    fast_softmax_prewarm(d->sm);
    uint8_t* rraw = static_cast<uint8_t*>(mc->AllocatePersistentBuffer(576 * 4 + 32));
    TF_LITE_ENSURE(context, rraw != nullptr);
    d->rtab = reinterpret_cast<int32_t*>(((uintptr_t)rraw + 31) & ~(uintptr_t)31);
    fast_softmax_copy_tables(d->sm, d->rtab);
    memset(d->rtab + 512, 0, 256);
    npu_cache_clean(d->rtab, 576 * 4);
    TF_LITE_ENSURE_STATUS(context->RequestScratchBufferInArena(context, d->n, &d->scratch_idx));
  }

  // NPU table, 32-byte aligned; LB stays zero
  uint8_t* raw = static_cast<uint8_t*>(mc->AllocatePersistentBuffer(512 * 4 + 32));
  TF_LITE_ENSURE(context, raw != nullptr);
  d->lut = reinterpret_cast<int32_t*>(((uintptr_t)raw + 31) & ~(uintptr_t)31);
  memset(d->lut, 0, 512 * 4);
  d->lut_mask = -1;
  // a constant mask with one value (model rewrite pass 7): build the table now
  d->mask_fixed = false;
  if (tflite::IsConstantTensor(mask)) {
    bool same = true;
    for (int j = 1; j < d->T; ++j) same &= mask->data.int8[j] == mask->data.int8[0];
    if (same) {
      const int8_t m0 = mask->data.int8[0];
      BuildTable(d, m0);
      d->lut_mask = (uint8_t)m0;
      d->mask_fixed = true;
    }
  }

  mc->DeallocateTempTfLiteTensor(scores);
  mc->DeallocateTempTfLiteTensor(mask);
  mc->DeallocateTempTfLiteTensor(c1);
  mc->DeallocateTempTfLiteTensor(c2);
  mc->DeallocateTempTfLiteTensor(out);
  return kTfLiteOk;
}

TfLiteStatus Eval(TfLiteContext* context, TfLiteNode* node) {
  OpData& d = *static_cast<OpData*>(node->user_data);
  const int8_t* S = tflite::micro::GetTensorData<int8_t>(tflite::micro::GetEvalInput(context, node, 0));
  const int8_t* mask = tflite::micro::GetTensorData<int8_t>(tflite::micro::GetEvalInput(context, node, 1));
  int8_t* C = tflite::micro::GetTensorData<int8_t>(tflite::micro::GetEvalOutput(context, node, 0));
  const int T = d.T, rows = d.n / T;

  // npu_node_begin does not sync for this node: the NPU paths below only read
  // the mask (a model input) before their launch; the table rebuild and the
  // CPU paths sync first
  bool uniform = d.mask_fixed;
  if (!uniform) {
    npu_sync_if_touches(mask, T);  // a pending op may write the mask's lines
    uniform = true;
    for (int j = 1; j < T; ++j) uniform &= mask[j] == mask[0];
  }

  if (d.fused) {
#ifndef NPU_DISABLE_ROWOP
    if (uniform && T <= NPU_RO_SOFTMAX_MAX_COLS) {
      const int m0 = (uint8_t)mask[0];
      if (d.lut_mask != m0) {
        npu_sync();
        BuildTable(&d, (int8_t)m0);
        d.lut_mask = m0;
      }
      int left = rows;
      const int8_t* in = S;
      int8_t* out = C;
      while (left > 0) {
        const int k = left < NPU_RO_MAX_ROWS ? left : NPU_RO_MAX_ROWS;
        NpuRowop r = {};
        r.x = in; r.x_stride = (uint32_t)T; r.x_const = false;
        r.y = out; r.y_stride = (uint32_t)T;
        r.rows = k; r.cols = T;
        r.mode = NPU_RO_SOFTMAX | NPU_RO_REMAP;
        r.lut = d.rtab;
        if (left <= NPU_RO_MAX_ROWS) npu_defer_next();  // last launch (npu.h)
        npu_rowop(r);
        left -= k;
        in += (size_t)k * T;
        out += (size_t)k * T;
      }
      return kTfLiteOk;
    }
#endif
    // C into scratch on the CPU, then the stock softmax path
    npu_sync();
    int8_t* c = static_cast<int8_t*>(context->GetScratchBuffer(context, d.scratch_idx));
    for (int r = 0; r < rows; ++r)
      for (int j = 0; j < T; ++j) c[r * T + j] = Chain(d, S[r * T + j], mask[j]);
    npu_note_cpu_write(c, d.n);
    fast_softmax_int8(d.sm, rows, T, c, C);
    return kTfLiteOk;
  }

  if (uniform && T <= NPU_EW_MAX_COLS && rows <= NPU_EW_MAX_ROWS) {
    const int m0 = (uint8_t)mask[0];
    if (d.lut_mask != m0) {
      npu_sync();
      BuildTable(&d, (int8_t)m0);
      d.lut_mask = m0;
    }
    NpuEwise e;
    e.a = S; e.a_stride = (uint32_t)T; e.a_bcast = false; e.a_const = false;
    e.b = S; e.b_stride = 0; e.b_bcast = true; e.b_const = true;  // LB is all zero
    e.y = C; e.y_stride = (uint32_t)T;
    e.rows = rows; e.cols = T;
    e.mode = NPU_EW_MODE_ADD;
    e.lut = d.lut;
    e.mult = 1 << 30; e.shift = 1; e.zp = 0; e.act_min = -128; e.act_max = 127;
    npu_defer_next();  // the node's only launch (npu.h)
    npu_ewise(e);
    return kTfLiteOk;
  }
  npu_sync();
  for (int r = 0; r < rows; ++r)
    for (int j = 0; j < T; ++j) C[r * T + j] = Chain(d, S[r * T + j], mask[j]);
  npu_note_cpu_write(C, d.n);
  return kTfLiteOk;
}

}  // namespace

TfLiteRegistration* Register_AAML_ATTN_PRE() {
  static TfLiteRegistration r = tflite::micro::RegisterOp(Init, Prepare, Eval);
  return &r;
}
