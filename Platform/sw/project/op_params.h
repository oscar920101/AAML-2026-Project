// =============================================================================
// op_params.h -- TFLM-exact arithmetic parameters for the fused custom ops
//
// A fused op (attn_pre.cc, uniform_attn.cc) replays stock int8 MUL / ADD ops
// whose intermediate tensors no longer exist in the model. To stay
// bit-identical it must use exactly the parameters the stock kernels would
// compute. These helpers call the same TFLM functions as the stock Prepare /
// Eval code, on tensors that carry only a type and a quantization.
// =============================================================================
#ifndef PLATFORM_SW_PROJECT_OP_PARAMS_H_
#define PLATFORM_SW_PROJECT_OP_PARAMS_H_

#include <stdint.h>

#include "tensorflow/lite/c/common.h"
#include "tensorflow/lite/kernels/internal/types.h"

// Quantization of one int8 tensor.
struct Quant {
  float scale;
  int32_t zp;
};

// The quantization of a real tensor.
Quant QuantOf(const TfLiteTensor* t);

// A quantization stored in custom_options: float scale, then int32 zero point
// (8 bytes, little endian).
Quant ReadQuant(const char* bytes);

// An int8 TfLiteTensor with only the quantization set (no shape, no data), for
// TFLM helpers that read nothing else.
TfLiteTensor QuantOnlyTensor(const Quant& q);

// Parameters of an int8 ADD with no activation, as add.cc builds them
// (CalculateOpDataAdd in Prepare, then EvalAddQuantized). Use with
// tflite::reference_integer_ops::AddFunc().
TfLiteStatus AddOpParams(TfLiteContext* context, const Quant& in1, const Quant& in2,
                         const Quant& out, tflite::ArithmeticParams* p);

// Parameters of an int8 MUL with no activation, as mul_common.cc builds them
// (CalculateOpDataMul in Prepare, then EvalMulQuantizedReference). Use with
// tflite::reference_integer_ops::MulElementwise().
TfLiteStatus MulOpParams(TfLiteContext* context, const Quant& in1, const Quant& in2,
                         const Quant& out, tflite::ArithmeticParams* p);

#endif  // PLATFORM_SW_PROJECT_OP_PARAMS_H_
