#include "op_params.h"

#include <string.h>

#include <algorithm>
#include <limits>

#include "tensorflow/lite/c/builtin_op_data.h"
#include "tensorflow/lite/kernels/internal/common.h"
#include "tensorflow/lite/kernels/internal/quantization_util.h"
#include "tensorflow/lite/kernels/kernel_util.h"
#include "tensorflow/lite/micro/kernels/add.h"
#include "tensorflow/lite/micro/kernels/sub.h"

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

TfLiteStatus SubOpParams(TfLiteContext* context, const Quant& in1, const Quant& in2,
                         const Quant& out, tflite::ArithmeticParams* p) {
  TfLiteTensor t1 = QuantOnlyTensor(in1), t2 = QuantOnlyTensor(in2), to = QuantOnlyTensor(out);
  TfLiteSubParams sp = {};
  sp.activation = kTfLiteActNone;
  tflite::OpDataSub d = {};
  TF_LITE_ENSURE_STATUS(tflite::CalculateOpDataSub(context, &sp, &t1, &t2, &to, &d));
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

// TFLM's squared_difference.cc (int8): both inputs are rescaled to twice the
// larger input scale, shifted left by 7, subtracted and squared.
void SquaredDifferenceOpParams(const Quant& in1, const Quant& in2, const Quant& out,
                               tflite::ArithmeticParams* p) {
  *p = {};
  p->input1_offset = -in1.zp;
  p->input2_offset = -in2.zp;
  p->output_offset = out.zp;
  // 7 keeps the largest shifted result 255^2 * (1 << (7 * 2)) within int32
  p->left_shift = 7;
  const double twice_max_input_scale =
      2.0 * static_cast<double>(std::max(in1.scale, in2.scale));
  const double real_input1_multiplier =
      static_cast<double>(in1.scale) / twice_max_input_scale;
  const double real_input2_multiplier =
      static_cast<double>(in2.scale) / twice_max_input_scale;
  const double real_output_multiplier =
      (twice_max_input_scale * twice_max_input_scale) /
      static_cast<double>((1 << p->left_shift * 2) * out.scale);
  tflite::QuantizeMultiplierSmallerThanOneExp(real_input1_multiplier, &p->input1_multiplier,
                                              &p->input1_shift);
  tflite::QuantizeMultiplierSmallerThanOneExp(real_input2_multiplier, &p->input2_multiplier,
                                              &p->input2_shift);
  tflite::QuantizeMultiplierSmallerThanOneExp(real_output_multiplier, &p->output_multiplier,
                                              &p->output_shift);
  p->quantized_activation_min = std::numeric_limits<int8_t>::min();
  p->quantized_activation_max = std::numeric_limits<int8_t>::max();
}

int8_t SquaredDifferenceInt8(int8_t x, int8_t y, const tflite::ArithmeticParams& p) {
  const int32_t input1_val = p.input1_offset + x;
  const int32_t input2_val = p.input2_offset + y;
  const int32_t shifted_input1_val = input1_val * (1 << p.left_shift);
  const int32_t shifted_input2_val = input2_val * (1 << p.left_shift);
  const int32_t scaled_input1_val = tflite::MultiplyByQuantizedMultiplierSmallerThanOneExp(
      shifted_input1_val, p.input1_multiplier, p.input1_shift);
  const int32_t scaled_input2_val = tflite::MultiplyByQuantizedMultiplierSmallerThanOneExp(
      shifted_input2_val, p.input2_multiplier, p.input2_shift);
  const int32_t raw_diff = scaled_input1_val - scaled_input2_val;
  // at most 255^2 * (1 << 14): no int32 overflow
  const int32_t squared_raw_diff = raw_diff * raw_diff;
  const int32_t raw_output = tflite::MultiplyByQuantizedMultiplierSmallerThanOneExp(
                                 squared_raw_diff, p.output_multiplier, p.output_shift) +
                             p.output_offset;
  const int32_t clamped_output =
      std::min(p.quantized_activation_max, std::max(p.quantized_activation_min, raw_output));
  return static_cast<int8_t>(clamped_output);
}
