// Custom op AAML_HEAD_BMM: an int8 BATCH_MATMUL over attention heads with the
// [0, 2, 1, 3] TRANSPOSEs next to it folded in by the offline model rewrite
// (tools/model_rewrite). For every head h:
//   out[h] = (lhs[h] + lhs_off) x (op(rhs[h]) + rhs_off),  op = adj_y ? ^T : id
// requantized exactly like TFLM's BATCH_MATMUL (same multiplier, no
// activation). Each operand is either a plain [.., H, rows, cols] tensor or a
// "folded" one, [.., rows, H * cols], where head h is the column block
// [h * cols, (h + 1) * cols): the memory layout before the removed TRANSPOSE.
// The NPU GEMM reads and writes those column blocks directly through its row
// strides, so the transposes cost nothing.
//
// custom_options (4 bytes): adj_x (must be 0), adj_y, H, fold flags
//   (1 = lhs folded, 2 = rhs folded, 4 = output folded).
#include "head_bmm.h"

#include "npu.h"
#include "perf.h"
#include "tensorflow/lite/c/common.h"
#include "tensorflow/lite/kernels/internal/common.h"
#include "tensorflow/lite/kernels/internal/quantization_util.h"
#include "tensorflow/lite/kernels/kernel_util.h"
#include "tensorflow/lite/micro/kernels/kernel_util.h"
#include "tensorflow/lite/micro/micro_log.h"

namespace {

constexpr uint8_t kFoldLhs = 1, kFoldRhs = 2, kFoldOut = 4;

struct Operand {
  int rows, cols;       // one head's matrix
  uint32_t row_stride;  // bytes between rows
  uint32_t head_step;   // bytes between heads
  uint32_t bytes;       // whole tensor
};

struct OpData {
  bool adj_y;
  int heads;
  uint8_t fold;
  Operand lhs, rhs, out;
  int32_t lhs_off, rhs_off, mult, shift, out_zp;
};

bool Layout(const TfLiteTensor* t, bool folded, int heads, Operand* o) {
  const int r = tflite::NumDimensions(t);
  if (r < 2 || heads < 1) return false;
  const int rows = t->dims->data[r - 2], last = t->dims->data[r - 1];
  int lead = 1;
  for (int i = 0; i < r - 2; ++i) lead *= t->dims->data[i];
  o->rows = rows;
  o->row_stride = last;
  if (folded) {
    if (lead != 1 || last % heads != 0) return false;
    o->cols = last / heads;
    o->head_step = o->cols;
  } else {
    if (lead != heads) return false;
    o->cols = last;
    o->head_step = (uint32_t)rows * last;
  }
  o->bytes = (uint32_t)lead * rows * last;
  return true;
}

void* Init(TfLiteContext* context, const char* buffer, size_t length) {
  auto* d = static_cast<OpData*>(
      tflite::GetMicroContext(context)->AllocatePersistentBuffer(sizeof(OpData)));
  if (d == nullptr) return nullptr;
  d->heads = 0;
  if (buffer != nullptr && length >= 4 && buffer[0] == 0) {
    d->adj_y = buffer[1] != 0;
    d->heads = (uint8_t)buffer[2];
    d->fold = (uint8_t)buffer[3];
  }
  return d;
}

TfLiteStatus Prepare(TfLiteContext* context, TfLiteNode* node) {
  auto* d = static_cast<OpData*>(node->user_data);
  TF_LITE_ENSURE(context, d != nullptr && d->heads > 0);
  TF_LITE_ENSURE_EQ(context, tflite::NumInputs(node), 2);
  TF_LITE_ENSURE_EQ(context, tflite::NumOutputs(node), 1);
  tflite::MicroContext* mc = tflite::GetMicroContext(context);
  TfLiteTensor* lhs = mc->AllocateTempInputTensor(node, 0);
  TfLiteTensor* rhs = mc->AllocateTempInputTensor(node, 1);
  TfLiteTensor* out = mc->AllocateTempOutputTensor(node, 0);
  TF_LITE_ENSURE(context, lhs && rhs && out);
  TF_LITE_ENSURE(context, lhs->type == kTfLiteInt8 && rhs->type == kTfLiteInt8 &&
                              out->type == kTfLiteInt8);
  TF_LITE_ENSURE(context, Layout(lhs, d->fold & kFoldLhs, d->heads, &d->lhs));
  TF_LITE_ENSURE(context, Layout(rhs, d->fold & kFoldRhs, d->heads, &d->rhs));
  TF_LITE_ENSURE(context, Layout(out, d->fold & kFoldOut, d->heads, &d->out));
  const int K = d->lhs.cols;
  const int N = d->adj_y ? d->rhs.rows : d->rhs.cols;
  TF_LITE_ENSURE_EQ(context, d->adj_y ? d->rhs.cols : d->rhs.rows, K);
  TF_LITE_ENSURE_EQ(context, d->out.rows, d->lhs.rows);
  TF_LITE_ENSURE_EQ(context, d->out.cols, N);

  double real_multiplier = 0.0;
  TF_LITE_ENSURE_STATUS(tflite::GetQuantizedConvolutionMultipler(
      context, lhs, rhs, out, &real_multiplier));
  int shift;
  tflite::QuantizeMultiplier(real_multiplier, &d->mult, &shift);
  d->shift = shift;
  d->lhs_off = -lhs->params.zero_point;
  d->rhs_off = -rhs->params.zero_point;
  d->out_zp = out->params.zero_point;

  mc->DeallocateTempTfLiteTensor(lhs);
  mc->DeallocateTempTfLiteTensor(rhs);
  mc->DeallocateTempTfLiteTensor(out);
  return kTfLiteOk;
}

// Same arithmetic as reference_ops::BatchMatMul for int8 (and as the NPU).
void HeadRef(const OpData& d, const int8_t* x, const int8_t* w, int8_t* y) {
  const int M = d.lhs.rows, K = d.lhs.cols, N = d.out.cols;
  for (int m = 0; m < M; ++m) {
    for (int n = 0; n < N; ++n) {
      int32_t acc = 0;
      for (int k = 0; k < K; ++k) {
        const int32_t wv = d.adj_y ? w[n * d.rhs.row_stride + k] : w[k * d.rhs.row_stride + n];
        acc += (x[m * d.lhs.row_stride + k] + d.lhs_off) * (wv + d.rhs_off);
      }
      int32_t v = tflite::MultiplyByQuantizedMultiplier(acc, d.mult, d.shift) + d.out_zp;
      v = v < -128 ? -128 : (v > 127 ? 127 : v);
      y[m * d.out.row_stride + n] = (int8_t)v;
    }
  }
}

TfLiteStatus Eval(TfLiteContext* context, TfLiteNode* node) {
  const OpData& d = *static_cast<const OpData*>(node->user_data);
  const int8_t* L = tflite::micro::GetTensorData<int8_t>(tflite::micro::GetEvalInput(context, node, 0));
  const int8_t* R = tflite::micro::GetTensorData<int8_t>(tflite::micro::GetEvalInput(context, node, 1));
  int8_t* O = tflite::micro::GetTensorData<int8_t>(tflite::micro::GetEvalOutput(context, node, 0));
  const int M = d.lhs.rows, K = d.lhs.cols, N = d.out.cols;

  if (!npu_gemm_supported(M, K, N, !d.adj_y)) {
    npu_sync();  // CPU path (npu_node_begin does not sync for this node)
    for (int h = 0; h < d.heads; ++h)
      HeadRef(d, L + h * d.lhs.head_step, R + h * d.rhs.head_step, O + h * d.out.head_step);
    return kTfLiteOk;
  }

  // Cache maintenance once for the whole tensors: the heads together write
  // every byte of the output, so it is prepared as one contiguous region.
  uint64_t t0 = perf_get_mcycle64();
  npu_prepare_input(L, d.lhs.bytes);
  npu_prepare_input(R, d.rhs.bytes);
  const bool inval_after = npu_prepare_output(O, d.out.bytes, true);
  g_npu_cache_cycles += perf_get_mcycle64() - t0;

  NpuGemm g;
  g.x_stride = d.lhs.row_stride;
  g.w_stride = d.rhs.row_stride;
  g.w_trans = !d.adj_y;
  g.w_const = false;
  g.bias = nullptr;
  g.y_stride = d.out.row_stride;
  g.m = M;
  g.k = K;
  g.n = N;
  g.x_off = d.lhs_off;
  g.w_off = d.rhs_off;
  g.mult = d.mult;
  g.shift = d.shift;
  g.zp = d.out_zp;
  g.act_min = -128;
  g.act_max = 127;
  for (int h = 0; h < d.heads; ++h) {
    g.x = L + h * d.lhs.head_step;
    g.w = R + h * d.rhs.head_step;
    g.y = O + h * d.out.head_step;
    if (h == d.heads - 1 && !inval_after) npu_defer_next();  // last launch (npu.h)
    npu_gemm_launch(g);
  }

  t0 = perf_get_mcycle64();
  npu_finish_output(O, d.out.bytes, inval_after);
  g_npu_cache_cycles += perf_get_mcycle64() - t0;
  return kTfLiteOk;
}

}  // namespace

TfLiteRegistration* Register_AAML_HEAD_BMM() {
  static TfLiteRegistration r = tflite::micro::RegisterOp(Init, Prepare, Eval);
  return &r;
}
