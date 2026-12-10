// Custom op AAML_LAYER_NORM: one int8 LayerNorm of the original model, which
// TFLite expresses as ten ops (x: [R, C], gamma / beta: [C], eps: scalar):
//
//   m  = MEAN(x)                 [R, 1]   (last axis, keep_dims)
//   sq = SQUARED_DIFFERENCE(x, m) [R, C]
//   v  = MEAN(sq)                [R, 1]
//   ve = ADD(v, eps)             [R, 1]
//   r  = RSQRT(ve)               [R, 1]
//   rg = MUL(r, gamma)           [R, C]
//   xs = MUL(x, rg)              [R, C]
//   ms = MUL(m, rg)              [R, C]
//   t  = SUB(beta, ms)           [R, C]
//   y  = ADD(xs, t)              [R, C]
//
// The op runs the same steps with the stock kernels' arithmetic: the
// parameters come from op_params.h, the row sums and MEAN tails from
// fast_reduce.h, the [R, C] steps go through npu_binary_int8() like the stock
// kernels (with the same reference fallback). So the output is bit-identical.
// What it saves: nine interpreter steps and their per-op setup (done once in
// Prepare here), and the two [R]-sized ops ADD / RSQRT, which become one
// 256-entry table r = RSQRT(ADD(v, eps)) on the CPU.
//
// inputs: x, gamma, beta, eps (all but x are constants); output: y
// custom_options (little endian): u8 version (1), 3 x u8 0, then the
// quantization (float scale, int32 zero point) of m, sq, v, ve, r, rg, xs,
// ms, t.
#include "layer_norm.h"

#include "fast_reduce.h"
#include "npu.h"
#include "npu_tflm.h"
#include "op_params.h"
#include "tensorflow/lite/kernels/internal/reference/integer_ops/add.h"
#include "tensorflow/lite/kernels/internal/reference/integer_ops/mul.h"
#include "tensorflow/lite/kernels/internal/reference/sub.h"
#include "tensorflow/lite/kernels/kernel_util.h"
#include "tensorflow/lite/micro/kernels/kernel_util.h"
#include "tensorflow/lite/micro/micro_log.h"

namespace {

using tflite::RuntimeShape;

enum { kX = 0, kGamma, kBeta, kEps };                               // inputs
enum { kM = 0, kSq, kV, kVe, kR, kRg, kXs, kMs, kT, kNumQuant };    // intermediates
enum { kSqd = 0, kMulRg, kMulXs, kMulMs, kSubT, kAddY, kNumSteps };  // [R, C] steps
const NpuBinOp kStepOp[kNumSteps] = {NPU_BIN_SQD, NPU_BIN_MUL, NPU_BIN_MUL,
                                     NPU_BIN_MUL, NPU_BIN_SUB, NPU_BIN_ADD};

struct OpData {
  bool valid;
  Quant q[kNumQuant];
  int rows, cols;
  MeanTailTable* mean_x;    // m from the row sums of x
  MeanTailTable* mean_sq;   // v from the row sums of sq
  int8_t r_of_v[256];       // RSQRT(ADD(v, eps)) for every v
  bool v_ok[256];           // false: ADD(v, eps) is below RSQRT's zero point
  tflite::ArithmeticParams p[kNumSteps];
  int scratch_idx;
  size_t off_m, off_r, off_a, off_b, off_c;  // scratch layout (after the sums)
};

void* Init(TfLiteContext* context, const char* buffer, size_t length) {
  auto* d = static_cast<OpData*>(
      tflite::GetMicroContext(context)->AllocatePersistentBuffer(sizeof(OpData)));
  if (d == nullptr) return nullptr;
  d->valid = false;
  if (buffer != nullptr && length >= 4 + kNumQuant * 8 && buffer[0] == 1) {
    const char* b = buffer + 4;
    for (int i = 0; i < kNumQuant; ++i, b += 8) d->q[i] = ReadQuant(b);
    d->valid = true;
  }
  return d;
}

// TFLM's quantized MEAN tail as a table (reduce_common.cc builds it the same
// way). That code path is only taken when the quantization changes.
TfLiteStatus MeanTable(TfLiteContext* context, int inner, const Quant& in, const Quant& out,
                       MeanTailTable** table) {
  TF_LITE_ENSURE(context, in.zp != out.zp || in.scale != out.scale);
  *table = static_cast<MeanTailTable*>(
      tflite::GetMicroContext(context)->AllocatePersistentBuffer(sizeof(MeanTailTable)));
  TF_LITE_ENSURE(context, *table != nullptr);
  const float scale = in.scale / out.scale;
  const float bias = -in.zp * scale;
  TF_LITE_ENSURE(context, fast_mean_tail_build(inner, scale, bias, out.zp, *table));
  return kTfLiteOk;
}

inline size_t AlignUp(size_t n) { return (n + 31) & ~(size_t)31; }

TfLiteStatus Prepare(TfLiteContext* context, TfLiteNode* node) {
  auto* d = static_cast<OpData*>(node->user_data);
  TF_LITE_ENSURE(context, d != nullptr && d->valid);
  TF_LITE_ENSURE_EQ(context, tflite::NumInputs(node), 4);
  TF_LITE_ENSURE_EQ(context, tflite::NumOutputs(node), 1);
  tflite::MicroContext* mc = tflite::GetMicroContext(context);
  TfLiteTensor* x = mc->AllocateTempInputTensor(node, kX);
  TfLiteTensor* gamma = mc->AllocateTempInputTensor(node, kGamma);
  TfLiteTensor* beta = mc->AllocateTempInputTensor(node, kBeta);
  TfLiteTensor* eps = mc->AllocateTempInputTensor(node, kEps);
  TfLiteTensor* y = mc->AllocateTempOutputTensor(node, 0);
  TF_LITE_ENSURE(context, x && gamma && beta && eps && y);
  for (const TfLiteTensor* t : {x, gamma, beta, eps, y})
    TF_LITE_ENSURE(context, t->type == kTfLiteInt8);
  TF_LITE_ENSURE(context, tflite::IsConstantTensor(gamma) && tflite::IsConstantTensor(beta) &&
                              tflite::IsConstantTensor(eps));

  // x: [..., C] = [R, C]; gamma, beta: [C]; eps: one value
  const int xr = tflite::NumDimensions(x);
  TF_LITE_ENSURE(context, xr >= 1);
  const int C = x->dims->data[xr - 1];
  TF_LITE_ENSURE(context, C > 0);
  const int R = tflite::NumElements(x) / C;
  d->rows = R;
  d->cols = C;
  TF_LITE_ENSURE_EQ(context, tflite::NumElements(gamma), (int64_t)C);
  TF_LITE_ENSURE_EQ(context, tflite::NumElements(beta), (int64_t)C);
  TF_LITE_ENSURE_EQ(context, tflite::NumElements(eps), (int64_t)1);
  TF_LITE_ENSURE_EQ(context, tflite::NumElements(y), (int64_t)R * C);

  const Quant qx = QuantOf(x), qy = QuantOf(y);
  const Quant* q = d->q;
  TF_LITE_ENSURE_STATUS(MeanTable(context, C, qx, q[kM], &d->mean_x));
  TF_LITE_ENSURE_STATUS(MeanTable(context, C, q[kSq], q[kV], &d->mean_sq));

  // r = RSQRT(ADD(v, eps)) for every int8 v
  {
    tflite::ArithmeticParams pe;
    TF_LITE_ENSURE_STATUS(AddOpParams(context, q[kV], QuantOf(eps), q[kVe], &pe));
    int8_t rsqrt[256];
    RsqrtInt8Table(q[kVe], q[kR], rsqrt);
    const int8_t e = eps->data.int8[0];
    for (int v = -128; v < 128; ++v) {
      const int8_t ve = tflite::reference_integer_ops::AddFunc((int8_t)v, e, pe);
      d->v_ok[(uint8_t)v] = ve >= q[kVe].zp;
      d->r_of_v[(uint8_t)v] = rsqrt[(uint8_t)ve];
    }
  }

  SquaredDifferenceOpParams(qx, q[kM], q[kSq], &d->p[kSqd]);
  TF_LITE_ENSURE_STATUS(MulOpParams(context, q[kR], QuantOf(gamma), q[kRg], &d->p[kMulRg]));
  TF_LITE_ENSURE_STATUS(MulOpParams(context, qx, q[kRg], q[kXs], &d->p[kMulXs]));
  TF_LITE_ENSURE_STATUS(MulOpParams(context, q[kM], q[kRg], q[kMs], &d->p[kMulMs]));
  TF_LITE_ENSURE_STATUS(SubOpParams(context, QuantOf(beta), q[kMs], q[kT], &d->p[kSubT]));
  TF_LITE_ENSURE_STATUS(AddOpParams(context, q[kXs], q[kT], qy, &d->p[kAddY]));
  for (int s = 0; s < kNumSteps; ++s) npu_binary_prewarm(kStepOp[s], d->p[s]);
  fast_row_sums_prewarm();

  // scratch: row sums, m and r ([R] each), three [R, C] buffers
  d->off_m = AlignUp(4 * (size_t)R);
  d->off_r = d->off_m + AlignUp(R);
  d->off_a = d->off_r + AlignUp(R);
  d->off_b = d->off_a + AlignUp((size_t)R * C);
  d->off_c = d->off_b + AlignUp((size_t)R * C);
  TF_LITE_ENSURE_STATUS(context->RequestScratchBufferInArena(
      context, d->off_c + (size_t)R * C, &d->scratch_idx));

  mc->DeallocateTempTfLiteTensor(x);
  mc->DeallocateTempTfLiteTensor(gamma);
  mc->DeallocateTempTfLiteTensor(beta);
  mc->DeallocateTempTfLiteTensor(eps);
  mc->DeallocateTempTfLiteTensor(y);
  return kTfLiteOk;
}

// One [R, C] step: the NPU path of the stock kernel, else its reference code.
void Step(const OpData& d, int s, const RuntimeShape& s1, const int8_t* in1,
          const RuntimeShape& s2, const int8_t* in2, const RuntimeShape& so, int8_t* out) {
  const tflite::ArithmeticParams& p = d.p[s];
  if (npu_binary_int8(kStepOp[s], p, s1, in1, s2, in2, so, out)) return;
  namespace ri = tflite::reference_integer_ops;
  switch (kStepOp[s]) {
    case NPU_BIN_ADD: ri::BroadcastAdd4DSlow(p, s1, in1, s2, in2, so, out); break;
    case NPU_BIN_SUB:
      tflite::reference_ops::BroadcastQuantSubSlow(p, s1, in1, s2, in2, so, out);
      break;
    case NPU_BIN_MUL: ri::BroadcastMul4DSlow(p, s1, in1, s2, in2, so, out); break;
    case NPU_BIN_SQD:
      ri::BroadcastBinaryFunction4DSlow(p, s1, in1, s2, in2, so, out,
                                        ri::CheckArithmeticParams, SquaredDifferenceInt8);
      break;
  }
  npu_note_cpu_write(out, so.FlatSize());
}

TfLiteStatus Eval(TfLiteContext* context, TfLiteNode* node) {
  const OpData& d = *static_cast<const OpData*>(node->user_data);
  using tflite::micro::GetEvalInput;
  using tflite::micro::GetTensorData;
  const int8_t* x = GetTensorData<int8_t>(GetEvalInput(context, node, kX));
  const int8_t* gamma = GetTensorData<int8_t>(GetEvalInput(context, node, kGamma));
  const int8_t* beta = GetTensorData<int8_t>(GetEvalInput(context, node, kBeta));
  int8_t* y = GetTensorData<int8_t>(tflite::micro::GetEvalOutput(context, node, 0));

  uint8_t* scratch = static_cast<uint8_t*>(context->GetScratchBuffer(context, d.scratch_idx));
  int32_t* sums = reinterpret_cast<int32_t*>(scratch);
  int8_t* m = reinterpret_cast<int8_t*>(scratch + d.off_m);
  int8_t* r = reinterpret_cast<int8_t*>(scratch + d.off_r);
  int8_t* a = reinterpret_cast<int8_t*>(scratch + d.off_a);
  int8_t* b = reinterpret_cast<int8_t*>(scratch + d.off_b);
  int8_t* c = reinterpret_cast<int8_t*>(scratch + d.off_c);

  const int R = d.rows, C = d.cols;
  const int32_t full_dims[2] = {R, C}, col_dims[2] = {R, 1}, vec_dims[1] = {C};
  const RuntimeShape full(2, full_dims), col(2, col_dims), vec(1, vec_dims);

  // m = MEAN(x)
  fast_row_sums_int8(x, R, C, sums);
  fast_mean_tail_lookup(sums, R, *d.mean_x, m);
  npu_note_cpu_write(m, R);
  // a = sq = SQUARED_DIFFERENCE(x, m)
  Step(d, kSqd, full, x, col, m, full, a);
  // r = RSQRT(ADD(MEAN(sq), eps)), via v in the same buffer
  fast_row_sums_int8(a, R, C, sums);
  fast_mean_tail_lookup(sums, R, *d.mean_sq, r);
  for (int i = 0; i < R; ++i) {
    const uint8_t v = (uint8_t)r[i];
    if (!d.v_ok[v]) {
      MicroPrintf("AAML_LAYER_NORM: Rsqrt is only defined for positive values");
      return kTfLiteError;
    }
    r[i] = d.r_of_v[v];
  }
  npu_note_cpu_write(r, R);
  Step(d, kMulRg, col, r, vec, gamma, full, a);  // a = rg (sq is done)
  Step(d, kMulXs, full, x, full, a, full, b);    // b = xs
  Step(d, kMulMs, col, m, full, a, full, c);     // c = ms
  Step(d, kSubT, vec, beta, full, c, full, a);   // a = t (rg is done)
  Step(d, kAddY, full, b, full, a, full, y);     // y = xs + t
  return kTfLiteOk;
}

}  // namespace

TfLiteRegistration* Register_AAML_LAYER_NORM() {
  static TfLiteRegistration r = tflite::micro::RegisterOp(Init, Prepare, Eval);
  return &r;
}
