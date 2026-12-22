// Custom op AAML_SELF_ATTN: one self-attention block, for every head h
//
//   S = Q[h] x K[h]^T                    (AAML_HEAD_BMM, adj_y)
//   P = SOFTMAX(ADD(ADD(MUL(S, c1), mask), c2))       (AAML_ATTN_PRE, version 2)
//   O[h] = P x V[h]                      (AAML_HEAD_BMM)
//
// with the arithmetic of the stock ops (see head_bmm.cc and attn_pre.cc; the
// model rewrite's pass 12 makes this op from those three). The mask is a
// constant with one value, so the chain in front of the softmax is a table
// G of the int8 score.
//
// Heads that attend uniformly are skipped. G is flat over long ranges of
// scores: when it has the same value for the smallest and the largest score of
// a head and for everything between them, all the softmax inputs of the head
// are equal. TFLM's softmax only depends on the differences to the row
// maximum, so every row of P is then the same constant row (its value p0 is
// computed in Prepare with the reference softmax), and every row of the
// context is the same vector
//   requant((p0 - z_P) * sum_t (V[t, d] - z_V)).
// The NPU reports the smallest and largest score of a GEMM, so the test costs
// nothing, and it holds for any input. The vector comes with V itself (Y_SUM
// of the FULLY_CONNECTED that computes V, npu.h) or from a one-row GEMM; the
// NPU then copies it into the T rows of the head.
//
// Version 2 also computes the FULLY_CONNECTED that reads O (the output
// projection; O is then a scratch buffer). A uniform head's columns of O are
// the same in all rows, so
//   sum_k (O[t,k] + z) W[n,k] + bias[n]
//     = (sum over the uniform heads' k, the same for all t, + bias[n])
//       + sum over the other k
// and the NPU computes the first part once, as a one-row product that stays in
// its bias memory (ACC_BIAS), and then the T rows over the columns between
// the first and the last other head.
//
// inputs: Q, K, V [.., T, H*D] (folded heads), mask (T elements), c1, c2;
//   version 2: the FC's weights and bias
// output: [.., T, H*D]; version 2: the FC's output [.., T, n]
// custom_options: as AAML_UNIFORM_ATTN (u8 version 1, u8 heads, u16 0, the
//   quantization of S, A, B, C, P, float beta); version 2: then that of O.
#include "self_attn.h"

#include <string.h>

#include "fast_softmax.h"
#include "npu.h"
#include "op_params.h"
#include "tensorflow/lite/c/builtin_op_data.h"
#include "tensorflow/lite/kernels/internal/common.h"
#include "tensorflow/lite/kernels/internal/quantization_util.h"
#include "tensorflow/lite/kernels/internal/reference/integer_ops/add.h"
#include "tensorflow/lite/kernels/internal/reference/integer_ops/mul.h"
#include "tensorflow/lite/kernels/internal/reference/softmax.h"
#include "tensorflow/lite/kernels/kernel_util.h"
#include "tensorflow/lite/micro/kernels/kernel_util.h"
#include "tensorflow/lite/micro/kernels/softmax.h"
#include "tensorflow/lite/micro/micro_log.h"

uint32_t g_attn_heads_skipped = 0, g_attn_heads = 0;

namespace {

enum { kS = 0, kA, kB, kC, kP, kNumQuant };
constexpr int kMaxHeads = 32;
constexpr int kChunk = 256;   // columns of a one-row context GEMM (transposed W)

struct OpData {
  bool valid;
  int H, T, D;                  // heads, sequence length, head size
  Quant q[kNumQuant];
  float beta;
  int32_t q_off, k_off, v_off, p_off;
  int32_t s_mult, s_shift;      // scores
  int32_t o_mult, o_shift, o_zp;  // context
  int32_t* rtab;                // ROWOP table: E, S, G (576 words)
  int8_t g[256];                // G by (uint8_t)score
  int8_t flat_to[256];          // largest w >= v with G constant on [v, w], by (uint8_t)v
  int8_t* p_row;                // the constant softmax row (T x p0)
  int8_t* ctx;                  // the uniform context row (H*D bytes, own lines)
  int ysum;                     // npu_ysum_request slot, or -1
  int s_idx, p_idx;             // scratch: scores, softmax
  bool fc;                      // version 2
  Quant qo;
  int fc_n;                     // the FC's output size and parameters
  int32_t fc_mult, fc_shift, fc_zp;
  int o_idx;                    // scratch: O
};

int8_t* AllocLines(TfLiteContext* context, size_t bytes) {
  auto* p = static_cast<uint8_t*>(context->AllocatePersistentBuffer(context, bytes + 64));
  if (p == nullptr) return nullptr;
  return reinterpret_cast<int8_t*>((reinterpret_cast<uintptr_t>(p) + 31) & ~(uintptr_t)31);
}

void* Init(TfLiteContext* context, const char* buffer, size_t length) {
  auto* d = static_cast<OpData*>(context->AllocatePersistentBuffer(context, sizeof(OpData)));
  if (d == nullptr) return nullptr;
  d->valid = false;
  if (buffer != nullptr && length >= 4 + kNumQuant * 8 + 4 &&
      (buffer[0] == 1 || (buffer[0] == 2 && length >= 4 + kNumQuant * 8 + 4 + 8))) {
    d->fc = buffer[0] == 2;
    d->H = (uint8_t)buffer[1];
    const char* b = buffer + 4;
    for (int i = 0; i < kNumQuant; ++i, b += 8) d->q[i] = ReadQuant(b);
    memcpy(&d->beta, b, 4);
    if (d->fc) d->qo = ReadQuant(b + 4);
    d->valid = d->H >= 1 && d->H <= kMaxHeads;
  }
  return d;
}

TfLiteStatus BmmParams(TfLiteContext* context, const TfLiteTensor* a, const TfLiteTensor* b,
                       TfLiteTensor* y, int32_t* mult, int32_t* shift) {
  double real = 0.0;
  TF_LITE_ENSURE_STATUS(tflite::GetQuantizedConvolutionMultipler(context, a, b, y, &real));
  int s;
  tflite::QuantizeMultiplier(real, mult, &s);
  *shift = s;
  return kTfLiteOk;
}

TfLiteStatus Prepare(TfLiteContext* context, TfLiteNode* node) {
  auto* d = static_cast<OpData*>(node->user_data);
  TF_LITE_ENSURE(context, d != nullptr && d->valid);
  TF_LITE_ENSURE_EQ(context, tflite::NumInputs(node), d->fc ? 8 : 6);
  TF_LITE_ENSURE_EQ(context, tflite::NumOutputs(node), 1);
  tflite::MicroContext* mc = tflite::GetMicroContext(context);
  TfLiteTensor* in[6];
  for (int i = 0; i < 6; ++i) {
    in[i] = mc->AllocateTempInputTensor(node, i);
    TF_LITE_ENSURE(context, in[i] != nullptr && in[i]->type == kTfLiteInt8);
  }
  TfLiteTensor *q = in[0], *k = in[1], *v = in[2], *mask = in[3], *c1 = in[4], *c2 = in[5];
  TfLiteTensor* out = mc->AllocateTempOutputTensor(node, 0);
  TF_LITE_ENSURE(context, out != nullptr && out->type == kTfLiteInt8);

  // shapes: Q, K, V and the output are T x (H*D)
  const int r = tflite::NumDimensions(q);
  TF_LITE_ENSURE(context, r >= 2);
  d->T = q->dims->data[r - 2];
  const int N = q->dims->data[r - 1];
  TF_LITE_ENSURE_EQ(context, N % d->H, 0);
  d->D = N / d->H;
  for (const TfLiteTensor* t : {q, k, v, d->fc ? q : out}) {
    TF_LITE_ENSURE_EQ(context, t->dims->data[tflite::NumDimensions(t) - 1], N);
    TF_LITE_ENSURE_EQ(context, tflite::NumElements(t), (int64_t)d->T * N);
  }
  const int T = d->T, D = d->D;
  TF_LITE_ENSURE(context, npu_gemm_supported(T, D, T, false) && npu_gemm_supported(T, T, D, true) &&
                              npu_gemm_supported(1, T, kChunk, true) && D % 8 == 0 &&
                              T <= NPU_RO_SOFTMAX_MAX_COLS && T <= NPU_LN_MAX_ROWS &&
                              N <= NPU_LN_MAX_COLS);

  TfLiteTensor to = QuantOnlyTensor(d->qo);
  TfLiteTensor* const o = d->fc ? &to : out;   // the context O
  if (d->fc) {
    TfLiteTensor* w = mc->AllocateTempInputTensor(node, 6);
    TfLiteTensor* bias = mc->AllocateTempInputTensor(node, 7);
    TF_LITE_ENSURE(context, w && bias && w->type == kTfLiteInt8 && bias->type == kTfLiteInt32 &&
                                tflite::IsConstantTensor(w) && tflite::IsConstantTensor(bias) &&
                                tflite::NumDimensions(w) == 2 && w->params.zero_point == 0);
    d->fc_n = w->dims->data[0];
    TF_LITE_ENSURE_EQ(context, w->dims->data[1], N);
    TF_LITE_ENSURE_EQ(context, tflite::NumElements(bias), d->fc_n);
    TF_LITE_ENSURE_EQ(context, tflite::NumElements(out), (int64_t)T * d->fc_n);
    TF_LITE_ENSURE(context, npu_gemm_supported(T, N, d->fc_n, false) && D >= NPU_GEMM_MIN_K);
    // as CalculateOpDataFullyConnected
    double real = 0.0;
    TF_LITE_ENSURE_STATUS(
        tflite::GetQuantizedConvolutionMultipler(context, o, w, bias, out, &real));
    int s;
    tflite::QuantizeMultiplier(real, &d->fc_mult, &s);
    d->fc_shift = s;
    d->fc_zp = out->params.zero_point;
    mc->DeallocateTempTfLiteTensor(w);
    mc->DeallocateTempTfLiteTensor(bias);
    TF_LITE_ENSURE_STATUS(context->RequestScratchBufferInArena(context, (size_t)T * N, &d->o_idx));
  }

  // the mask: a constant with one value
  TF_LITE_ENSURE(context, tflite::IsConstantTensor(mask) && tflite::IsConstantTensor(c1) &&
                              tflite::IsConstantTensor(c2));
  TF_LITE_ENSURE_EQ(context, tflite::NumElements(mask), (int64_t)T);
  TF_LITE_ENSURE_EQ(context, tflite::NumElements(c1), 1);
  TF_LITE_ENSURE_EQ(context, tflite::NumElements(c2), 1);
  const int8_t m0 = mask->data.int8[0];
  for (int j = 1; j < T; ++j) TF_LITE_ENSURE_EQ(context, mask->data.int8[j], m0);

  // the two products, requantized as BATCH_MATMUL does
  TfLiteTensor ts = QuantOnlyTensor(d->q[kS]), tc = QuantOnlyTensor(d->q[kC]),
               tp = QuantOnlyTensor(d->q[kP]);
  TF_LITE_ENSURE_STATUS(BmmParams(context, q, k, &ts, &d->s_mult, &d->s_shift));
  TF_LITE_ENSURE_STATUS(BmmParams(context, &tp, v, o, &d->o_mult, &d->o_shift));
  d->q_off = -q->params.zero_point;
  d->k_off = -k->params.zero_point;
  d->v_off = -v->params.zero_point;
  d->p_off = -d->q[kP].zp;
  d->o_zp = o->params.zero_point;

  // G[s] = ADD(ADD(MUL(s, c1), mask), c2)
  tflite::ArithmeticParams mp, p1, p2;
  TF_LITE_ENSURE_STATUS(MulOpParams(context, d->q[kS], QuantOf(c1), d->q[kA], &mp));
  TF_LITE_ENSURE_STATUS(AddOpParams(context, d->q[kA], QuantOf(mask), d->q[kB], &p1));
  TF_LITE_ENSURE_STATUS(AddOpParams(context, d->q[kB], QuantOf(c2), d->q[kC], &p2));
  const int8_t c1v = c1->data.int8[0], c2v = c2->data.int8[0];
  for (int s = -128; s < 128; ++s) {
    const int8_t sv = (int8_t)s;
    int8_t a;
    tflite::reference_integer_ops::MulElementwise(1, mp, &sv, &c1v, &a);
    const int8_t b = tflite::reference_integer_ops::AddFunc(a, m0, p1);
    d->g[(uint8_t)sv] = tflite::reference_integer_ops::AddFunc(b, c2v, p2);
  }
  d->flat_to[127] = 127;
  for (int s = 126; s >= -128; --s)
    d->flat_to[(uint8_t)s] =
        d->g[(uint8_t)s] == d->g[(uint8_t)(s + 1)] ? d->flat_to[(uint8_t)(s + 1)] : (int8_t)s;

  // softmax: the stock parameters, the NPU's tables with G after them
  tflite::SoftmaxParams sm = tflite::SoftmaxParams();
  TfLiteSoftmaxParams sp = {};
  sp.beta = d->beta;
  TF_LITE_ENSURE_STATUS(tflite::CalculateSoftmaxParams(context, &tc, &tp, &sp, &sm));
  d->rtab = reinterpret_cast<int32_t*>(AllocLines(context, 576 * 4));
  d->p_row = AllocLines(context, T);
  d->ctx = AllocLines(context, N);
  TF_LITE_ENSURE(context, d->rtab && d->p_row && d->ctx);
  fast_softmax_copy_tables(sm, d->rtab);
  memcpy(d->rtab + 512, d->g, 256);
  npu_cache_clean(d->rtab, 576 * 4);

  // the softmax of a row of equal values: equal values (reference kernel)
  {
    const int32_t dims[2] = {1, T};
    const tflite::RuntimeShape row(2, dims);
    memset(d->ctx, 0, T);   // any constant (T <= N is not needed: checked next)
    TF_LITE_ENSURE(context, T <= N);
    tflite::reference_ops::Softmax(sm, row, d->ctx, row, d->p_row);
    for (int j = 1; j < T; ++j) TF_LITE_ENSURE_EQ(context, d->p_row[j], d->p_row[0]);
    npu_cache_clean(d->p_row, T);
  }

  // ask the FC that computes V for the uniform context row, if
  // p0 - z_P is 1, 2, 4 or 8
  d->ysum = -1;
  const int c0 = d->p_row[0] + d->p_off;
  for (int s = 0; s < 4; ++s) {
    if (c0 != 1 << s) continue;
    NpuYsum y;
    y.m = T; y.n = N; y.y = d->ctx; y.s = s;
    y.add = (T * d->v_off) * (1 << s);
    y.mult = d->o_mult; y.shift = d->o_shift; y.zp = d->o_zp;
    d->ysum = npu_ysum_request(node->inputs->data[2], y);
  }
  if (d->ysum < 0) npu_cache_clean(d->ctx, N);

  const size_t sq = (size_t)d->H * T * T;
  TF_LITE_ENSURE_STATUS(context->RequestScratchBufferInArena(context, sq, &d->s_idx));
  TF_LITE_ENSURE_STATUS(context->RequestScratchBufferInArena(context, sq, &d->p_idx));

  for (TfLiteTensor* t : in) mc->DeallocateTempTfLiteTensor(t);
  mc->DeallocateTempTfLiteTensor(out);
  return kTfLiteOk;
}

TfLiteStatus Eval(TfLiteContext* context, TfLiteNode* node) {
  const OpData& d = *static_cast<const OpData*>(node->user_data);
  const int8_t* in[3];
  for (int i = 0; i < 3; ++i)
    in[i] = tflite::micro::GetTensorData<int8_t>(tflite::micro::GetEvalInput(context, node, i));
  const int8_t *Q = in[0], *K = in[1], *V = in[2];
  int8_t* const Y = tflite::micro::GetTensorData<int8_t>(tflite::micro::GetEvalOutput(context, node, 0));
  int8_t* const O = d.fc ? static_cast<int8_t*>(context->GetScratchBuffer(context, d.o_idx)) : Y;
  int8_t* S = static_cast<int8_t*>(context->GetScratchBuffer(context, d.s_idx));
  int8_t* P = static_cast<int8_t*>(context->GetScratchBuffer(context, d.p_idx));
  const int H = d.H, T = d.T, D = d.D, N = H * D;
  const size_t sq = (size_t)H * T * T;

  // No CPU access to tensor or scratch memory in this kernel: a pending op
  // (npu.h) is only waited for by the first launch.
  for (const int8_t* p : in) npu_prepare_input(p, (size_t)T * N);
  bool inval = npu_prepare_output(S, sq, true);
  inval |= npu_prepare_output(P, sq, true);
  inval |= npu_prepare_output(O, (size_t)T * N, true);

  // scores; a head is uniform if G is flat from its smallest to its largest
  NpuGemm g;
  g.w_const = false;
  g.bias = nullptr;
  g.act_min = -128;
  g.act_max = 127;
  g.x_stride = g.w_stride = (uint32_t)N;
  g.w_trans = false;
  g.y_stride = (uint32_t)T;
  g.m = T; g.k = D; g.n = T;
  g.x_off = d.q_off; g.w_off = d.k_off;
  g.mult = d.s_mult; g.shift = d.s_shift; g.zp = d.q[kS].zp;
  bool uni[kMaxHeads];
  int left = 0;   // heads with a softmax
  for (int h = 0; h < H; ++h) {
    g.x = Q + h * D; g.w = K + h * D; g.y = S + (size_t)h * T * T;
    npu_gemm_launch(g);
    int mn, mx;
    npu_gemm_minmax(&mn, &mx);
#ifndef NPU_DISABLE_HEAD_SKIP
    uni[h] = mx <= d.flat_to[(uint8_t)(int8_t)mn];
#else
    uni[h] = false;
#endif
    left += !uni[h];
  }
  g_attn_heads += H;
  g_attn_heads_skipped += H - left;
  const bool any_uni = left < H;

  // version 2: the heads [h0, h1) the T-row FC covers (all others uniform);
  // the split pays off from two heads on
  int h0 = 0, h1 = H;
  if (d.fc) {
    while (h0 < H && uni[h0]) ++h0;
    while (h1 > h0 && uni[h1 - 1]) --h1;
    if (h0 == H) { h0 = 0; h1 = 1; }        // all uniform: head 0 stands in
    if (H - (h1 - h0) < 2) { h0 = 0; h1 = H; }
  }
  const bool last_here = !d.fc;             // the last launch is one of these

  // softmax and context of the other heads
  g.x_stride = (uint32_t)T; g.w_stride = (uint32_t)N; g.w_trans = true;
  g.y_stride = (uint32_t)N;
  g.m = T; g.k = T; g.n = D;
  g.x_off = d.p_off; g.w_off = d.v_off;
  g.mult = d.o_mult; g.shift = d.o_shift; g.zp = d.o_zp;
  for (int h = 0; h < H; ++h) {
    if (uni[h]) continue;
    NpuRowop r = {};
    r.x = S + (size_t)h * T * T; r.x_stride = (uint32_t)T;
    r.x_const = true;   // written by the NPU above: no dirty lines
    r.y = P + (size_t)h * T * T; r.y_stride = (uint32_t)T;
    r.rows = T; r.cols = T;
    r.mode = NPU_RO_SOFTMAX | NPU_RO_REMAP;
    r.lut = d.rtab;
    npu_rowop(r);
    g.x = P + (size_t)h * T * T; g.w = V + h * D; g.y = O + h * D;
    if (--left == 0 && !any_uni && !inval && last_here) npu_defer_next();  // last launch (npu.h)
    npu_gemm_launch(g);
  }

  // the uniform heads: one row, copied into all T
  if (any_uni) {
    if (npu_ysum_take(d.ysum, V) == nullptr) {
      g.x = d.p_row; g.m = 1;
      for (int n0 = 0; n0 < N; n0 += kChunk) {
        g.w = V + n0; g.y = d.ctx + n0;
        g.n = N - n0 < kChunk ? N - n0 : kChunk;
        npu_gemm_launch(g);
      }
    }
    int last = h1 - 1;
    while (last >= h0 && !uni[last]) --last;
    for (int h = h0; h <= last; ++h) {
      if (!uni[h]) continue;
      int e = h + 1;
      while (e < h1 && uni[e]) ++e;
      if (e > last && !inval && last_here) npu_defer_next();   // last launch
      npu_broadcast_launch(d.ctx + h * D, O + h * D, (uint32_t)N, T, (e - h) * D);
      h = e;
    }
  }
  if (inval) {
    npu_finish_output(S, sq, true);
    npu_finish_output(P, sq, true);
  }
  npu_finish_output(O, (size_t)T * N, inval);

  if (d.fc) {
    NpuGemm f;
    f.w_trans = false; f.w_const = true;
    f.bias = tflite::micro::GetTensorData<int32_t>(tflite::micro::GetEvalInput(context, node, 7));
    const int8_t* const W = tflite::micro::GetTensorData<int8_t>(tflite::micro::GetEvalInput(context, node, 6));
    f.w_stride = (uint32_t)N;
    f.n = d.fc_n;
    f.x_off = -d.qo.zp; f.w_off = 0;
    f.mult = d.fc_mult; f.shift = d.fc_shift; f.zp = d.fc_zp;
    f.act_min = -128; f.act_max = 127;
    // the uniform heads on both sides: one row into the bias memory
    npu_mark_clean(d.ctx, N);
    const int side[2][2] = {{0, h0}, {h1, H}};
    for (const auto& r : side) {
      if (r[0] == r[1]) continue;
      f.x = d.ctx + r[0] * D; f.x_stride = (uint32_t)N;
      f.w = W + r[0] * D;
      f.y = nullptr; f.y_stride = (uint32_t)f.n;
      f.m = 1; f.k = (r[1] - r[0]) * D;
      f.acc_bias = true;
      npu_gemm(f);
      f.bias_keep = true;
    }
    f.acc_bias = false;
    f.x = O + h0 * D; f.x_stride = (uint32_t)N;
    f.w = W + h0 * D;
    f.y = Y; f.y_stride = (uint32_t)f.n;
    f.m = T; f.k = (h1 - h0) * D;
    npu_next_y_tensor(node->outputs->data[0]);
    npu_defer_next();   // last launch (npu.h)
    npu_gemm(f);
  }
  return kTfLiteOk;
}

}  // namespace

TfLiteRegistration* Register_AAML_SELF_ATTN() {
  static TfLiteRegistration r = tflite::micro::RegisterOp(Init, Prepare, Eval);
  return &r;
}
