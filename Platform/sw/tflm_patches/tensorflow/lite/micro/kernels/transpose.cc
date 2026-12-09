/* Copyright 2020 The TensorFlow Authors. All Rights Reserved.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/
#include "tensorflow/lite/kernels/internal/reference/transpose.h"

#include "tensorflow/lite/c/common.h"
#include "tensorflow/lite/kernels/internal/tensor_ctypes.h"
#include "tensorflow/lite/kernels/internal/types.h"
#include "tensorflow/lite/kernels/kernel_util.h"
#include "tensorflow/lite/micro/kernels/kernel_util.h"
#include "npu_tflm.h"
#include "tensorflow/lite/micro/micro_log.h"

#include <string.h>

namespace tflite {
namespace {

constexpr int kInputTensor = 0;
constexpr int kPermTensor = 1;
constexpr int kOutputTensor = 0;

struct TransposeContext {
  TransposeContext(TfLiteContext* context, TfLiteNode* node) {
    micro_context = GetMicroContext(context);
    input = micro_context->AllocateTempInputTensor(node, kInputTensor);
    perm = micro_context->AllocateTempInputTensor(node, kPermTensor);
    output = micro_context->AllocateTempOutputTensor(node, kOutputTensor);
  }
  ~TransposeContext() {
    micro_context->DeallocateTempTfLiteTensor(input);
    micro_context->DeallocateTempTfLiteTensor(perm);
    micro_context->DeallocateTempTfLiteTensor(output);
  }
  MicroContext* micro_context;
  TfLiteTensor* input;
  TfLiteTensor* perm;
  TfLiteTensor* output;
};

TfLiteStatus Prepare(TfLiteContext* context, TfLiteNode* node) {
  TF_LITE_ENSURE_EQ(context, NumInputs(node), 2);
  TF_LITE_ENSURE_EQ(context, NumOutputs(node), 1);

  TransposeContext op_context(context, node);

  // Ensure validity of input tensor.
  TF_LITE_ENSURE_MSG(context, NumDimensions(op_context.input) <= 6,
                     "Transpose op only supports 1D-5D input arrays.");
  TF_LITE_ENSURE_TYPES_EQ(context, op_context.input->type,
                          op_context.output->type);

  const int32_t* perm_data = GetTensorData<int32_t>(op_context.perm);

  // Ensure validity of the permutations tensor as a 1D tensor.
  TF_LITE_ENSURE_EQ(context, NumDimensions(op_context.perm), 1);
  // The offline rewrite (tools/model_rewrite) folds a RESHAPE into either
  // side of a TRANSPOSE, so only one side needs the permutation's rank; Eval
  // derives the other side's shape from it (same contiguous bytes).
  const int dims = op_context.perm->dims->data[0];
  TF_LITE_ENSURE(context, NumDimensions(op_context.input) == dims ||
                              NumDimensions(op_context.output) == dims);
  TF_LITE_ENSURE_EQ(context, NumElements(op_context.input),
                    NumElements(op_context.output));
  for (int idx = 0; idx < dims; ++idx) {
    TF_LITE_ENSURE_MSG(context, (perm_data[idx] >= 0 && perm_data[idx] < dims),
                       "Transpose op permutations array is out of bounds.");
  }

  return kTfLiteOk;
}

namespace {

// Transpose whose permutation keeps the last axis in place: the output is a
// sequence of contiguous input rows, so copy them with memcpy.
bool TransposeRowsInt8(const TransposeParams& params, const RuntimeShape& in_shape,
                       const int8_t* in, int8_t* out) {
  const int n = params.perm_count;
  if (n < 2 || n > 6 || in_shape.DimensionsCount() != n || params.perm[n - 1] != n - 1)
    return false;
  {
    int perm[6], dims[6];
    for (int i = 0; i < n; ++i) { perm[i] = params.perm[i]; dims[i] = in_shape.Dims(i); }
    if (npu_transpose_rows_int8(perm, n, dims, in, out)) return true;
  }
  int in_stride[6];
  int s = 1;
  for (int i = n - 1; i >= 0; --i) {
    in_stride[i] = s;
    s *= in_shape.Dims(i);
  }
  const int row = in_shape.Dims(n - 1);
  int out_dim[6], src_stride[6], idx[6];
  for (int i = 0; i < n - 1; ++i) {
    out_dim[i] = in_shape.Dims(params.perm[i]);
    src_stride[i] = in_stride[params.perm[i]];
    idx[i] = 0;
  }
  const int rows = s / (row ? row : 1);
  int src = 0;
  for (int r = 0; r < rows; ++r) {
    memcpy(out, in + src, row);
    out += row;
    for (int i = n - 2; i >= 0; --i) {  // odometer over the output dims
      src += src_stride[i];
      if (++idx[i] < out_dim[i]) break;
      src -= src_stride[i] * out_dim[i];
      idx[i] = 0;
    }
  }
  return true;
}

}  // namespace
TfLiteStatus Eval(TfLiteContext* context, TfLiteNode* node) {
  const TfLiteEvalTensor* perm_tensor =
      tflite::micro::GetEvalInput(context, node, kPermTensor);
  const int32_t* perm_data = perm_tensor->data.i32;
  const int size = perm_tensor->dims->data[0];
  TransposeParams params;
  params.perm_count = size;
  for (int i = 0; i < size; ++i) {
    params.perm[i] = perm_data[i];
  }

  // Transpose kernel only does rearranging values not numeric evaluations
  // on each cell. It's safe to implement per size of scalar type and this
  // trick keeps the total code size in a reasonable range.
  const TfLiteEvalTensor* input =
      tflite::micro::GetEvalInput(context, node, kInputTensor);
  TfLiteEvalTensor* output =
      tflite::micro::GetEvalOutput(context, node, kOutputTensor);
  // A folded RESHAPE (see Prepare) leaves one side with a different rank:
  // rebuild it from the other side through the permutation.
  int32_t in_d[6], out_d[6];
  const TfLiteIntArray* ind = input->dims;
  const TfLiteIntArray* outd = output->dims;
  if (ind->size == size) {
    for (int i = 0; i < size; ++i) in_d[i] = ind->data[i];
  } else {
    for (int i = 0; i < size; ++i) in_d[perm_data[i]] = outd->data[i];
  }
  for (int i = 0; i < size; ++i) out_d[i] = in_d[perm_data[i]];
  const RuntimeShape in_shape(size, in_d);
  const RuntimeShape out_shape(size, out_d);
  switch (input->type) {
    case kTfLiteFloat32:
      reference_ops::Transpose(params, in_shape,
                               tflite::micro::GetTensorData<float>(input),
                               out_shape,
                               tflite::micro::GetTensorData<float>(output));
      break;
    case kTfLiteInt8:
      // fast path: innermost dimension unchanged -> copy contiguous rows
      if (TransposeRowsInt8(params, in_shape,
                            tflite::micro::GetTensorData<int8_t>(input),
                            tflite::micro::GetTensorData<int8_t>(output)))
        break;
      reference_ops::Transpose(params, in_shape,
                               tflite::micro::GetTensorData<int8_t>(input),
                               out_shape,
                               tflite::micro::GetTensorData<int8_t>(output));
      break;
    default:
      MicroPrintf(
          "Type %s is currently not supported by Transpose. "
          "Only float32 and int8 is supported",
          TfLiteTypeGetName(input->type));
      return kTfLiteError;
  }

  return kTfLiteOk;
}

}  // namespace

TfLiteRegistration Register_TRANSPOSE() {
  return tflite::micro::RegisterOp(nullptr, Prepare, Eval);
}
}  // namespace tflite
