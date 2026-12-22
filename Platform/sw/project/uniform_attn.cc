// Custom op AAML_UNIFORM_ATTN: one self-attention block of the original model
//
//   S  = AAML_HEAD_BMM(Q, K^T)          [1, H, T, T]   (scores, s_s / z_s)
//   A  = MUL(S, c1)                      c1 = 1/sqrt(D), scalar constant
//   B  = ADD(A, mask)                    mask [1, 1, 1, T]
//   C  = ADD(B, c2)                      c2 scalar constant
//   P  = SOFTMAX(C)                      along the last axis
//   O  = AAML_HEAD_BMM(P, V)             [T, H*D]   (context)
//
// for the case where MUL's int8 output does not depend on its input: with the
// model's quantization, s_s * c1 / s_A is so small that every int8 score maps
// to the same A value (the offline rewrite checks this and the kernel checks it
// again in Prepare with TFLM's own MUL arithmetic; Prepare fails otherwise).
// Then, for any input,
//   A[h, i, j] = a0                     (constant)
//   C[h, i, j] = F(mask[j])             F = ADD(ADD(a0, .), c2), TFLM arithmetic
//   P[h, i, :] = softmax(F(mask[:]))    one row, the same for every h and i
//   O[i, h*D + d] = requant(sum_j (P[j] - z_P) * (V[j, h*D + d] - z_V))
// so every row of O is the same vector p x V. Q, K and S are never needed (the
// rewrite removes them and the Q / K projections). The op writes that single
// row: its output is [1, H*D], and the following FULLY_CONNECTED (output
// projection) runs on one row; the residual ADD after it broadcasts the row
// (all standard TFLM kernels).
//
// When the mask is a constant tensor (the model rewrite folds the mask chain,
// pass 7), the softmax row P is computed once in Prepare with TFLM's reference
// softmax, and Eval only runs p x V.
//
// inputs: V [1, T, H*D] (folded heads), mask (T elements), c1, c2 (scalars)
// output: [1, H*D]
// custom_options (little endian): u8 version (1), u8 heads, u16 0,
//   then the quantization (float scale, int32 zero point) of S, A, B, C, P,
//   then float beta.
#include "uniform_attn.h"

#include <string.h>

#include "fast_softmax.h"
#include "npu.h"
#include "op_params.h"
#include "tensorflow/lite/c/builtin_op_data.h"
#include "tensorflow/lite/c/common.h"
#include "tensorflow/lite/kernels/internal/common.h"
#include "tensorflow/lite/kernels/internal/quantization_util.h"
#include "tensorflow/lite/kernels/internal/reference/integer_ops/add.h"
#include "tensorflow/lite/kernels/internal/reference/integer_ops/mul.h"
#include "tensorflow/lite/kernels/internal/reference/softmax.h"
#include "tensorflow/lite/kernels/kernel_util.h"
#include "tensorflow/lite/micro/kernels/kernel_util.h"
#include "tensorflow/lite/micro/kernels/softmax.h"
#include "tensorflow/lite/micro/micro_log.h"

namespace {

enum { kS = 0, kA, kB, kC, kP, kNumQuant };

struct OpData {
  bool valid;
  int heads;
  Quant q[kNumQuant];
  float beta;
  int T, N;                       // sequence length, H*D
  int8_t f[256];                  // C value for each mask value
  tflite::SoftmaxParams sm;
  int32_t mult, shift, p_off, v_off, out_zp;
  int8_t* x;                      // softmax input row (T bytes, scratch)
  int8_t* p;                      // softmax output row (T bytes, scratch)
  bool p_fixed;                   // constant mask: p computed in Prepare
  int8_t* ctx;                    // the output row, made by V's FC (Y_SUM, npu.h)
  int ysum;                       // ... its slot, or -1
};

void* Init(TfLiteContext* context, const char* buffer, size_t length) {
  auto* d = static_cast<OpData*>(
      tflite::GetMicroContext(context)->AllocatePersistentBuffer(sizeof(OpData)));
  if (d == nullptr) return nullptr;
  d->valid = false;
  const size_t need = 4 + kNumQuant * 8 + 4;
  if (buffer != nullptr && length >= need && buffer[0] == 1) {
    d->heads = (uint8_t)buffer[1];
    const char* b = buffer + 4;
    for (int i = 0; i < kNumQuant; ++i, b += 8) d->q[i] = ReadQuant(b);
    memcpy(&d->beta, b, 4);
    d->valid = true;
  }
  return d;
}

TfLiteStatus Prepare(TfLiteContext* context, TfLiteNode* node) {
  auto* d = static_cast<OpData*>(node->user_data);
  TF_LITE_ENSURE(context, d != nullptr && d->valid);
  TF_LITE_ENSURE_EQ(context, tflite::NumInputs(node), 4);
  TF_LITE_ENSURE_EQ(context, tflite::NumOutputs(node), 1);
  tflite::MicroContext* mc = tflite::GetMicroContext(context);
  TfLiteTensor* v = mc->AllocateTempInputTensor(node, 0);
  TfLiteTensor* mask = mc->AllocateTempInputTensor(node, 1);
  TfLiteTensor* c1 = mc->AllocateTempInputTensor(node, 2);
  TfLiteTensor* c2 = mc->AllocateTempInputTensor(node, 3);
  TfLiteTensor* out = mc->AllocateTempOutputTensor(node, 0);
  TF_LITE_ENSURE(context, v && mask && c1 && c2 && out);
  TF_LITE_ENSURE(context, v->type == kTfLiteInt8 && mask->type == kTfLiteInt8 &&
                              c1->type == kTfLiteInt8 && c2->type == kTfLiteInt8 &&
                              out->type == kTfLiteInt8);
  TF_LITE_ENSURE(context, tflite::IsConstantTensor(c1) && tflite::IsConstantTensor(c2));
  TF_LITE_ENSURE_EQ(context, tflite::NumElements(c1), 1);
  TF_LITE_ENSURE_EQ(context, tflite::NumElements(c2), 1);

  // V: [1, T, N]; mask: T elements, broadcast along the last axis only
  const int vr = tflite::NumDimensions(v);
  TF_LITE_ENSURE(context, vr >= 2);
  d->T = v->dims->data[vr - 2];
  d->N = v->dims->data[vr - 1];
  TF_LITE_ENSURE_EQ(context, tflite::NumElements(v), (int64_t)d->T * d->N);
  const int mr = tflite::NumDimensions(mask);
  TF_LITE_ENSURE(context, mr >= 1 && mask->dims->data[mr - 1] == d->T);
  TF_LITE_ENSURE_EQ(context, tflite::NumElements(mask), (int64_t)d->T);
  TF_LITE_ENSURE_EQ(context, tflite::NumElements(out), (int64_t)d->N);

  // A = MUL(S, c1) must be the same value a0 for every int8 score
  tflite::ArithmeticParams mp;
  TF_LITE_ENSURE_STATUS(MulOpParams(context, d->q[kS], QuantOf(c1), d->q[kA], &mp));
  const int8_t c1v = c1->data.int8[0];
  int8_t a0 = 0;
  for (int s = -128; s < 128; ++s) {
    const int8_t in = (int8_t)s;
    int8_t r;
    tflite::reference_integer_ops::MulElementwise(1, mp, &in, &c1v, &r);
    if (s == -128) a0 = r;
    if (r != a0) {
      MicroPrintf("AAML_UNIFORM_ATTN: MUL output depends on the score");
      return kTfLiteError;
    }
  }

  // f[m] = C for mask value m: ADD(ADD(a0, m), c2)
  tflite::ArithmeticParams p1, p2;
  TF_LITE_ENSURE_STATUS(AddOpParams(context, d->q[kA], QuantOf(mask), d->q[kB], &p1));
  TF_LITE_ENSURE_STATUS(AddOpParams(context, d->q[kB], QuantOf(c2), d->q[kC], &p2));
  const int8_t c2v = c2->data.int8[0];
  for (int m = 0; m < 256; ++m) {
    const int8_t b = tflite::reference_integer_ops::AddFunc(a0, (int8_t)m, p1);
    d->f[m] = tflite::reference_integer_ops::AddFunc(b, c2v, p2);
  }

  // softmax parameters, as TFLM's SoftmaxPrepare computes them
  {
    TfLiteTensor ti = QuantOnlyTensor(d->q[kC]), to = QuantOnlyTensor(d->q[kP]);
    TfLiteSoftmaxParams sp = {};
    sp.beta = d->beta;
    TF_LITE_ENSURE_STATUS(tflite::CalculateSoftmaxParams(context, &ti, &to, &sp, &d->sm));
    fast_softmax_prewarm(d->sm);
  }

  // context = P x V, requantized like AAML_HEAD_BMM / BATCH_MATMUL
  {
    TfLiteTensor tp = QuantOnlyTensor(d->q[kP]);
    double real = 0.0;
    TF_LITE_ENSURE_STATUS(tflite::GetQuantizedConvolutionMultipler(context, &tp, v, out, &real));
    int s;
    tflite::QuantizeMultiplier(real, &d->mult, &s);
    d->shift = s;
    d->p_off = -d->q[kP].zp;
    d->v_off = -v->params.zero_point;
    d->out_zp = out->params.zero_point;
  }

  d->x = static_cast<int8_t*>(mc->AllocatePersistentBuffer(2 * d->T));
  TF_LITE_ENSURE(context, d->x != nullptr);
  d->p = d->x + d->T;
  d->p_fixed = false;
  if (tflite::IsConstantTensor(mask)) {
    // constant mask: the softmax row is the same for every input
    for (int j = 0; j < d->T; ++j) d->x[j] = d->f[(uint8_t)mask->data.int8[j]];
    const int32_t dims[2] = {1, d->T};
    const tflite::RuntimeShape row(2, dims);
    tflite::reference_ops::Softmax(d->sm, row, d->x, row, d->p);
    d->p_fixed = true;
  }

  // p is one value (constant one-valued mask): the row is a multiple of V's
  // column sums, which the FULLY_CONNECTED that computes V can deliver
  d->ysum = -1;
  bool flat = d->p_fixed;
  for (int j = 1; j < d->T; ++j) flat = flat && d->p[j] == d->p[0];
  for (int s = 0; flat && s < 4; ++s) {
    if (d->p[0] + d->p_off != 1 << s || !npu_ln_supported(1, d->N, true)) continue;
    auto* raw = static_cast<uint8_t*>(mc->AllocatePersistentBuffer(d->N + 64));
    TF_LITE_ENSURE(context, raw != nullptr);
    d->ctx = reinterpret_cast<int8_t*>((reinterpret_cast<uintptr_t>(raw) + 31) & ~(uintptr_t)31);
    NpuYsum y;
    y.m = d->T; y.n = d->N; y.y = d->ctx; y.s = s;
    y.add = (d->T * d->v_off) * (1 << s);
    y.mult = d->mult; y.shift = d->shift; y.zp = d->out_zp;
    d->ysum = npu_ysum_request(node->inputs->data[0], y);
    if (d->ysum >= 0) npu_claim(node->inputs->data[0], NPU_SKIP_SUM);
  }

  mc->DeallocateTempTfLiteTensor(v);
  mc->DeallocateTempTfLiteTensor(mask);
  mc->DeallocateTempTfLiteTensor(c1);
  mc->DeallocateTempTfLiteTensor(c2);
  mc->DeallocateTempTfLiteTensor(out);
  return kTfLiteOk;
}

// O = requant(p x V) on the NPU: one GEMM row per chunk of output columns,
// V read in place as a transposed weight (W(n, k) = V[k*N + n]). The chunks
// keep the transposed-weight buffer within its size limit.
constexpr int kChunk = 256;

bool ContextRowOnNpu(const OpData& d, const int8_t* V, int8_t* O) {
  for (int n0 = 0; n0 < d.N; n0 += kChunk) {
    const int n = d.N - n0 < kChunk ? d.N - n0 : kChunk;
    if (!npu_gemm_supported(1, d.T, n, true)) return false;
  }
  for (int n0 = 0; n0 < d.N; n0 += kChunk) {
    const int n = d.N - n0 < kChunk ? d.N - n0 : kChunk;
    if (n0 + n >= d.N) npu_defer_next();  // last launch (npu.h)
    NpuGemm g;
    g.x = d.p; g.x_stride = (uint32_t)d.T;
    g.w = V + n0; g.w_stride = (uint32_t)d.N; g.w_trans = true; g.w_const = false;
    g.bias = nullptr;
    g.y = O + n0; g.y_stride = (uint32_t)n;
    g.m = 1; g.k = d.T; g.n = n;
    g.x_off = d.p_off; g.w_off = d.v_off;
    g.mult = d.mult; g.shift = d.shift; g.zp = d.out_zp;
    g.act_min = -128; g.act_max = 127;
    npu_gemm(g);
  }
  return true;
}

TfLiteStatus Eval(TfLiteContext* context, TfLiteNode* node) {
  const OpData& d = *static_cast<const OpData*>(node->user_data);
  const int8_t* V = tflite::micro::GetTensorData<int8_t>(tflite::micro::GetEvalInput(context, node, 0));
  const int8_t* mask = tflite::micro::GetTensorData<int8_t>(tflite::micro::GetEvalInput(context, node, 1));
  int8_t* O = tflite::micro::GetTensorData<int8_t>(tflite::micro::GetEvalOutput(context, node, 0));
  const int T = d.T, N = d.N;

  // the row is there already: copy it to the output tensor
  if (npu_ysum_take(d.ysum, V) != nullptr) {
    const bool inval = npu_prepare_output(O, N, true);
    if (!inval) npu_defer_next();
    npu_broadcast_launch(d.ctx, O, (uint32_t)N, 1, N);
    npu_finish_output(O, N, inval);
    return kTfLiteOk;
  }

  if (!d.p_fixed) {
    npu_sync();  // CPU stores below (npu_node_begin does not sync for this node)
    // softmax input row (the same for every head and query row)
    for (int j = 0; j < T; ++j) d.x[j] = d.f[(uint8_t)mask[j]];
    npu_note_cpu_write(d.x, T);  // drop any stale clean record of the scratch row
    fast_softmax_int8(d.sm, 1, T, d.x, d.p);
  }

  if (ContextRowOnNpu(d, V, O)) return kTfLiteOk;
  npu_sync();
  for (int c = 0; c < N; ++c) {
    int32_t acc = 0;
    for (int j = 0; j < T; ++j) acc += (d.p[j] + d.p_off) * (V[j * N + c] + d.v_off);
    int32_t r = tflite::MultiplyByQuantizedMultiplier(acc, d.mult, d.shift) + d.out_zp;
    O[c] = (int8_t)(r < -128 ? -128 : (r > 127 ? 127 : r));
  }
  npu_note_cpu_write(O, N);
  return kTfLiteOk;
}

}  // namespace

TfLiteRegistration* Register_AAML_UNIFORM_ATTN() {
  static TfLiteRegistration r = tflite::micro::RegisterOp(Init, Prepare, Eval);
  return &r;
}
