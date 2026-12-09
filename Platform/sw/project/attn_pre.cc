// Custom op AAML_ATTN_PRE: the softmax input of one attention block,
//
//   A = MUL(S, c1)        c1 = 1/sqrt(D), scalar constant
//   B = ADD(A, mask)      mask: T elements, broadcast along the last axis
//   C = ADD(B, c2)        c2 scalar constant
//
// fused into one pass. For a fixed mask value m, C = G_m[S] is a function of
// the int8 score alone: G_m[s] = ADD(ADD(MUL(s, c1), m), c2), tabulated with
// TFLM's own MUL / ADD arithmetic (bit-exact). When all T mask values are the
// same (with this model's quantization the mask tensor is constant for any
// input), C is one table lookup per element: a single NPU elementwise pass
// with LA = G_m, LB = 0 and an identity requantization (MBQM(x, 2^30, 1) = x),
// instead of three passes. Otherwise the CPU evaluates the chain per element.
//
// inputs: S [.., T], mask (T elements), c1, c2 (scalars); output C (shape of S)
// custom_options (little endian): u8 version (1), u8 0, u16 0,
//   then float scale / int32 zero point of A and of B.
#include "attn_pre.h"

#include <string.h>

#include "npu.h"
#include "tensorflow/lite/c/builtin_op_data.h"
#include "tensorflow/lite/c/common.h"
#include "tensorflow/lite/kernels/internal/common.h"
#include "tensorflow/lite/kernels/internal/quantization_util.h"
#include "tensorflow/lite/kernels/internal/reference/integer_ops/add.h"
#include "tensorflow/lite/kernels/internal/reference/integer_ops/mul.h"
#include "tensorflow/lite/kernels/kernel_util.h"
#include "tensorflow/lite/micro/kernels/add.h"
#include "tensorflow/lite/micro/kernels/kernel_util.h"
#include "tensorflow/lite/micro/micro_log.h"

namespace {

struct Quant {
  float scale;
  int32_t zp;
};

struct OpData {
  bool valid;
  Quant qa, qb;
  int T, n;                        // mask length (= last axis), elements
  int8_t c2;
  int8_t t1[256];                  // A for each int8 score
  tflite::ArithmeticParams p1, p2; // the two ADDs
  int32_t* lut;                    // 512 int32: G_m, then 256 zeros
  int lut_mask;                    // m the table holds, -1 = none
};

void* Init(TfLiteContext* context, const char* buffer, size_t length) {
  auto* d = static_cast<OpData*>(
      tflite::GetMicroContext(context)->AllocatePersistentBuffer(sizeof(OpData)));
  if (d == nullptr) return nullptr;
  d->valid = false;
  if (buffer != nullptr && length >= 4 + 16 && buffer[0] == 1) {
    memcpy(&d->qa.scale, buffer + 4, 4);
    memcpy(&d->qa.zp, buffer + 8, 4);
    memcpy(&d->qb.scale, buffer + 12, 4);
    memcpy(&d->qb.zp, buffer + 16, 4);
    d->valid = true;
  }
  return d;
}

TfLiteTensor FakeTensor(const Quant& q) {
  TfLiteTensor t;
  memset(&t, 0, sizeof(t));
  t.type = kTfLiteInt8;
  t.params.scale = q.scale;
  t.params.zero_point = q.zp;
  return t;
}

// as TFLM's add.cc builds them (CalculateOpDataAdd + EvalAddQuantized)
TfLiteStatus AddParams(TfLiteContext* context, const Quant& in1, const Quant& in2,
                       const Quant& out, tflite::ArithmeticParams* p) {
  TfLiteTensor t1 = FakeTensor(in1), t2 = FakeTensor(in2), to = FakeTensor(out);
  TfLiteAddParams ap = {};
  ap.activation = kTfLiteActNone;
  tflite::OpDataAdd d = {};
  TF_LITE_ENSURE_STATUS(tflite::CalculateOpDataAdd(context, &ap, &t1, &t2, &to, &d));
  *p = {};
  p->left_shift = d.left_shift;
  p->input1_offset = d.input1_offset;
  p->input1_multiplier = d.input1_multiplier;
  p->input1_shift = d.input1_shift;
  p->input2_offset = d.input2_offset;
  p->input2_multiplier = d.input2_multiplier;
  p->input2_shift = d.input2_shift;
  p->output_offset = d.output_offset;
  p->output_multiplier = d.output_multiplier;
  p->output_shift = d.output_shift;
  p->quantized_activation_min = d.output_activation_min;
  p->quantized_activation_max = d.output_activation_max;
  return kTfLiteOk;
}

inline int8_t Chain(const OpData& d, int8_t s, int8_t m) {
  const int8_t b = tflite::reference_integer_ops::AddFunc(d.t1[(uint8_t)s], m, d.p1);
  return tflite::reference_integer_ops::AddFunc(b, d.c2, d.p2);
}

TfLiteStatus Prepare(TfLiteContext* context, TfLiteNode* node) {
  auto* d = static_cast<OpData*>(node->user_data);
  TF_LITE_ENSURE(context, d != nullptr && d->valid);
  TF_LITE_ENSURE_EQ(context, tflite::NumInputs(node), 4);
  TF_LITE_ENSURE_EQ(context, tflite::NumOutputs(node), 1);
  tflite::MicroContext* mc = tflite::GetMicroContext(context);
  TfLiteTensor* s = mc->AllocateTempInputTensor(node, 0);
  TfLiteTensor* mask = mc->AllocateTempInputTensor(node, 1);
  TfLiteTensor* c1 = mc->AllocateTempInputTensor(node, 2);
  TfLiteTensor* c2 = mc->AllocateTempInputTensor(node, 3);
  TfLiteTensor* out = mc->AllocateTempOutputTensor(node, 0);
  TF_LITE_ENSURE(context, s && mask && c1 && c2 && out);
  TF_LITE_ENSURE(context, s->type == kTfLiteInt8 && mask->type == kTfLiteInt8 &&
                              c1->type == kTfLiteInt8 && c2->type == kTfLiteInt8 &&
                              out->type == kTfLiteInt8);
  TF_LITE_ENSURE(context, tflite::IsConstantTensor(c1) && tflite::IsConstantTensor(c2));
  TF_LITE_ENSURE_EQ(context, tflite::NumElements(c1), 1);
  TF_LITE_ENSURE_EQ(context, tflite::NumElements(c2), 1);
  const int sr = tflite::NumDimensions(s);
  TF_LITE_ENSURE(context, sr >= 1);
  d->T = s->dims->data[sr - 1];
  d->n = (int)tflite::NumElements(s);
  TF_LITE_ENSURE_EQ(context, (int)tflite::NumElements(out), d->n);
  TF_LITE_ENSURE_EQ(context, (int)tflite::NumElements(mask), d->T);
  const int mr = tflite::NumDimensions(mask);
  TF_LITE_ENSURE(context, mr >= 1 && mask->dims->data[mr - 1] == d->T);

  // A = MUL(S, c1), TFLM's MUL arithmetic (mul_common.cc)
  {
    const Quant qs = {s->params.scale, s->params.zero_point};
    int32_t act_min, act_max;
    TfLiteTensor ta = FakeTensor(d->qa);
    TF_LITE_ENSURE_STATUS(tflite::CalculateActivationRangeQuantized(
        context, kTfLiteActNone, &ta, &act_min, &act_max));
    const double real = static_cast<double>(qs.scale) *
                        static_cast<double>(c1->params.scale) /
                        static_cast<double>(d->qa.scale);
    int32_t m;
    int sh;
    tflite::QuantizeMultiplier(real, &m, &sh);
    tflite::ArithmeticParams mp = {};
    mp.quantized_activation_min = act_min;
    mp.quantized_activation_max = act_max;
    mp.input1_offset = -qs.zp;
    mp.input2_offset = -c1->params.zero_point;
    mp.output_offset = d->qa.zp;
    mp.output_multiplier = m;
    mp.output_shift = sh;
    const int8_t c1v = c1->data.int8[0];
    for (int v = -128; v < 128; ++v) {
      const int8_t in = (int8_t)v;
      tflite::reference_integer_ops::MulElementwise(1, mp, &in, &c1v, &d->t1[(uint8_t)in]);
    }
  }
  const Quant qmask = {mask->params.scale, mask->params.zero_point};
  const Quant qc2 = {c2->params.scale, c2->params.zero_point};
  const Quant qc = {out->params.scale, out->params.zero_point};
  TF_LITE_ENSURE_STATUS(AddParams(context, d->qa, qmask, d->qb, &d->p1));
  TF_LITE_ENSURE_STATUS(AddParams(context, d->qb, qc2, qc, &d->p2));
  d->c2 = c2->data.int8[0];

  // NPU table, 32-byte aligned; LB stays zero
  uint8_t* raw = static_cast<uint8_t*>(mc->AllocatePersistentBuffer(512 * 4 + 32));
  TF_LITE_ENSURE(context, raw != nullptr);
  d->lut = reinterpret_cast<int32_t*>(((uintptr_t)raw + 31) & ~(uintptr_t)31);
  memset(d->lut, 0, 512 * 4);
  d->lut_mask = -1;

  mc->DeallocateTempTfLiteTensor(s);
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

  bool uniform = true;
  for (int j = 1; j < T; ++j) uniform &= mask[j] == mask[0];

  if (uniform && T <= NPU_EW_MAX_COLS && rows <= NPU_EW_MAX_ROWS) {
    const int m0 = (uint8_t)mask[0];
    if (d.lut_mask != m0) {
      for (int v = 0; v < 256; ++v) d.lut[v] = Chain(d, (int8_t)v, (int8_t)m0);
      npu_cache_clean(d.lut, 512 * 4);  // LA and the zero LB written in Prepare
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
    npu_ewise(e);
    return kTfLiteOk;
  }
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
