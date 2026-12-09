#include "op_params.h"

#include <string.h>

#include "tensorflow/lite/c/builtin_op_data.h"
#include "tensorflow/lite/kernels/internal/quantization_util.h"
#include "tensorflow/lite/kernels/kernel_util.h"
#include "tensorflow/lite/micro/kernels/add.h"

Quant QuantOf(const TfLiteTensor* t) {
  return Quant{t->params.scale, t->params.zero_point};
}

Quant ReadQuant(const char* bytes) {
  Quant q;
  memcpy(&q.scale, bytes, 4);
  memcpy(&q.zp, bytes + 4, 4);
  return q;
}

TfLiteTensor QuantOnlyTensor(const Quant& q) {
  TfLiteTensor t;
  memset(&t, 0, sizeof(t));
  t.type = kTfLiteInt8;
  t.params.scale = q.scale;
  t.params.zero_point = q.zp;
  return t;
}

TfLiteStatus AddOpParams(TfLiteContext* context, const Quant& in1, const Quant& in2,
                         const Quant& out, tflite::ArithmeticParams* p) {
  TfLiteTensor t1 = QuantOnlyTensor(in1), t2 = QuantOnlyTensor(in2), to = QuantOnlyTensor(out);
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

TfLiteStatus MulOpParams(TfLiteContext* context, const Quant& in1, const Quant& in2,
                         const Quant& out, tflite::ArithmeticParams* p) {
  TfLiteTensor to = QuantOnlyTensor(out);
  int32_t act_min, act_max;
  TF_LITE_ENSURE_STATUS(
      tflite::CalculateActivationRangeQuantized(context, kTfLiteActNone, &to, &act_min, &act_max));
  const double real = static_cast<double>(in1.scale) * static_cast<double>(in2.scale) /
                      static_cast<double>(out.scale);
  int32_t multiplier;
  int shift;
  tflite::QuantizeMultiplier(real, &multiplier, &shift);
  *p = {};
  p->quantized_activation_min = act_min;
  p->quantized_activation_max = act_max;
  p->input1_offset = -in1.zp;
  p->input2_offset = -in2.zp;
  p->output_offset = out.zp;
  p->output_multiplier = multiplier;
  p->output_shift = shift;
  return kTfLiteOk;
}
