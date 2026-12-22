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
// The op runs the whole chain in one launch of the NPU's LayerNorm engine
// (npu_ln.v), 4 elements per cycle, with nothing stored in between. The engine
// computes each int8 step with a cheap fixed-point form; Prepare builds the
// constants and checks them against the TFLM arithmetic for every input pair
// (ln_params.h), so the output is bit-identical for any input. If a check
// fails, or the shape does not fit the engine, Eval runs the reference code
// below, row by row on the CPU.
//
// Residual ADD (version 2): when x = ADD(a, b) is used only by the LayerNorm,
// the model rewrite folds that ADD in too, and the op computes x itself. The
// engine needs it (version 1 runs on the CPU).
//
// inputs: x, gamma, beta, eps (all but x are constants), or with version 2
// a, b, gamma, beta, eps; output: y
// custom_options (little endian): u8 version (1 or 2), 3 x u8 0, then the
// quantization (float scale, int32 zero point) of m, sq, v, ve, r, rg, xs,
// ms, t, and with version 2 that of x; then, optional, a reference row for y
// (one int8 per column; npu.h). It never changes the result.
#include "layer_norm.h"

#include <string.h>

#include "fast_reduce.h"
#include "ln_params.h"
#include "npu.h"
#include "npu_tflm.h"
#include "npu_util.h"
#include "op_params.h"
#include "tensorflow/lite/kernels/internal/reference/integer_ops/add.h"
#include "tensorflow/lite/kernels/internal/reference/integer_ops/mul.h"
#include "tensorflow/lite/kernels/internal/reference/sub.h"
#include "tensorflow/lite/kernels/kernel_util.h"
#include "tensorflow/lite/micro/kernels/kernel_util.h"
#include "tensorflow/lite/micro/micro_log.h"

namespace {

enum { kX = 0, kGamma, kBeta, kEps };  // inputs (version 2: a, b, gamma, beta, eps)
enum { kM = 0, kSq, kV, kVe, kR, kRg, kXs, kMs, kT, kNumQuant };     // intermediates
enum { kAdd = 0, kSqd, kMulRg, kMulXs, kMulMs, kSubT, kAddY, kNumSteps };  // [R, C] steps

struct OpData {
  bool valid;
  bool add;                 // version 2: x = ADD(a, b) is computed here
  Quant q[kNumQuant];
  Quant qx;                 // version 2: quantization of x
  int rows, cols;
  bool a_once, b_once;      // a / b is one row for all rows
  MeanTailTable* mean_x;    // m from the row sums of x
  MeanTailTable* mean_sq;   // v from the row sums of sq
  int8_t r_of_v[256];       // RSQRT(ADD(v, eps)) for every v
  bool v_ok[256];           // false: ADD(v, eps) is below RSQRT's zero point
  tflite::ArithmeticParams p[kNumSteps];
  const int32_t* hw;        // the engine's parameter block, or nullptr: CPU
  const char* ref_opt;      // the options' reference row (ref_len columns)
  int ref_len;
  const int8_t* ref;        // the same row inside hw, or nullptr
};

// Index of input `i` (kX ... kEps): version 2 has a, b in place of x.
inline int In(const OpData& d, int i) { return (d.add && i > kX) ? i + 1 : i; }

void* Init(TfLiteContext* context, const char* buffer, size_t length) {
  auto* d = static_cast<OpData*>(
      tflite::GetMicroContext(context)->AllocatePersistentBuffer(sizeof(OpData)));
  if (d == nullptr) return nullptr;
  d->valid = false;
  if (buffer == nullptr || length < 4) return d;
  const int version = buffer[0];
  d->add = version == 2;
  if ((version == 1 || version == 2) && length >= 4 + (kNumQuant + d->add) * 8) {
    const char* b = buffer + 4;
    for (int i = 0; i < kNumQuant; ++i, b += 8) d->q[i] = ReadQuant(b);
    if (d->add) { d->qx = ReadQuant(b); b += 8; }
    d->ref_opt = b;
    d->ref_len = (int)(length - (b - buffer));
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

LnBin Bin(const tflite::ArithmeticParams& p) {
  return {p.input1_offset,     p.input2_offset, p.output_offset,    p.output_multiplier,
          p.output_shift,      p.left_shift,    p.input1_multiplier, p.input1_shift,
          p.input2_multiplier, p.input2_shift};
}

// 1 if t is [R, C] like y, 0 if it is one row of C for every row, -1 otherwise
int RowKind(const TfLiteTensor* t, int R, int C) {
  const int n = tflite::NumDimensions(t);
  if (n < 1 || t->dims->data[n - 1] != C) return -1;
  const int64_t e = tflite::NumElements(t);
  return e == (int64_t)R * C ? 1 : (e == C ? 0 : -1);
}

TfLiteStatus Prepare(TfLiteContext* context, TfLiteNode* node) {
  auto* d = static_cast<OpData*>(node->user_data);
  TF_LITE_ENSURE(context, d != nullptr && d->valid);
  TF_LITE_ENSURE_EQ(context, tflite::NumInputs(node), d->add ? 5 : 4);
  TF_LITE_ENSURE_EQ(context, tflite::NumOutputs(node), 1);
  tflite::MicroContext* mc = tflite::GetMicroContext(context);
  // x (version 1), or the ADD's inputs a, b (version 2)
  TfLiteTensor* x = mc->AllocateTempInputTensor(node, kX);
  TfLiteTensor* x2 = d->add ? mc->AllocateTempInputTensor(node, kX + 1) : nullptr;
  TfLiteTensor* gamma = mc->AllocateTempInputTensor(node, In(*d, kGamma));
  TfLiteTensor* beta = mc->AllocateTempInputTensor(node, In(*d, kBeta));
  TfLiteTensor* eps = mc->AllocateTempInputTensor(node, In(*d, kEps));
  TfLiteTensor* y = mc->AllocateTempOutputTensor(node, 0);
  TF_LITE_ENSURE(context, x && gamma && beta && eps && y && (x2 || !d->add));
  for (const TfLiteTensor* t : {x, gamma, beta, eps, y})
    TF_LITE_ENSURE(context, t->type == kTfLiteInt8);
  TF_LITE_ENSURE(context, tflite::IsConstantTensor(gamma) && tflite::IsConstantTensor(beta) &&
                              tflite::IsConstantTensor(eps));

  // y: [..., C] = [R, C]; x, or a and b: the same or one row [C]; gamma, beta:
  // [C]; eps: one value
  const int yr = tflite::NumDimensions(y);
  TF_LITE_ENSURE(context, yr >= 1);
  const int C = y->dims->data[yr - 1];
  TF_LITE_ENSURE(context, C > 0);
  const int R = tflite::NumElements(y) / C;
  d->rows = R;
  d->cols = C;
  TF_LITE_ENSURE_EQ(context, tflite::NumElements(gamma), (int64_t)C);
  TF_LITE_ENSURE_EQ(context, tflite::NumElements(beta), (int64_t)C);
  TF_LITE_ENSURE_EQ(context, tflite::NumElements(eps), (int64_t)1);
  const int ka = RowKind(x, R, C);
  TF_LITE_ENSURE(context, ka >= (d->add ? 0 : 1));
  d->a_once = ka == 0;
  d->b_once = false;
  if (d->add) {
    TF_LITE_ENSURE(context, x2->type == kTfLiteInt8);
    const int kb = RowKind(x2, R, C);
    TF_LITE_ENSURE(context, kb >= 0);
    d->b_once = kb == 0;
    TF_LITE_ENSURE_STATUS(AddOpParams(context, QuantOf(x), QuantOf(x2), d->qx, &d->p[kAdd]));
  }

  const Quant qx = d->add ? d->qx : QuantOf(x), qy = QuantOf(y);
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

  d->hw = nullptr;
  d->ref = nullptr;
#ifndef NPU_DISABLE_LN
  bool full_range = true;
  for (int s = d->add ? kAdd : kSqd; s < kNumSteps; ++s)
    full_range &= d->p[s].quantized_activation_min == -128 && d->p[s].quantized_activation_max == 127;
  if (d->add && full_range && npu_ln_supported(R, C, false)) {
    LnSpec ls;
    ls.cols = C;
    ls.add = Bin(d->p[kAdd]); ls.sqd = Bin(d->p[kSqd]); ls.rg = Bin(d->p[kMulRg]);
    ls.xs = Bin(d->p[kMulXs]); ls.ms = Bin(d->p[kMulMs]); ls.sub = Bin(d->p[kSubT]);
    ls.addy = Bin(d->p[kAddY]);
    ls.m_steps = d->mean_x->steps;
    ls.v_steps = d->mean_sq->steps;
    ls.r_of_v = d->r_of_v;
    ls.v_ok = d->v_ok;
    ls.gamma = gamma->data.int8;
    ls.beta = beta->data.int8;
    uint8_t* raw = static_cast<uint8_t*>(mc->AllocatePersistentBuffer((kLnWords + kLnRefWords) * 4 + 32));
    TF_LITE_ENSURE(context, raw != nullptr);
    int32_t* blk = reinterpret_cast<int32_t*>(((uintptr_t)raw + 31) & ~(uintptr_t)31);
    if (ln_build(ls, blk)) {
      memset(blk + kLnWords, 0, kLnRefWords * 4);
      if (d->ref_len == C && C % 16 == 0) {
        memcpy(blk + kLnWords, d->ref_opt, C);
        d->ref = reinterpret_cast<const int8_t*>(blk + kLnWords);
        npu_ref_note(node->outputs->data[0], d->ref, C);
      }
      npu_cache_clean(blk, (kLnWords + kLnRefWords) * 4);
#ifdef NODE_HASH
      MicroPrintf("[HASH] ln block %x", npu_debug_hash(blk, (kLnWords + kLnRefWords) * 4));
#endif
      d->hw = blk;
      // a (or b) from the GEMM before comes from X bank region B (npu_ln())
      npu_claim(node->inputs->data[kX], NPU_SKIP_B);
      npu_claim(node->inputs->data[kX + 1], NPU_SKIP_B);
    }
  }
#endif

  mc->DeallocateTempTfLiteTensor(x);
  if (x2) mc->DeallocateTempTfLiteTensor(x2);
  mc->DeallocateTempTfLiteTensor(gamma);
  mc->DeallocateTempTfLiteTensor(beta);
  mc->DeallocateTempTfLiteTensor(eps);
  mc->DeallocateTempTfLiteTensor(y);
  return kTfLiteOk;
}

// One row with the reference arithmetic (a: x itself for version 1).
TfLiteStatus RowRef(TfLiteContext* context, const OpData& d, const int8_t* a, const int8_t* b,
                    const int8_t* gamma, const int8_t* beta, int8_t* y) {
  namespace ri = tflite::reference_integer_ops;
  const int C = d.cols;
  auto x_at = [&](int c) { return d.add ? ri::AddFunc(a[c], b[c], d.p[kAdd]) : a[c]; };
  int32_t s = 0;
  for (int c = 0; c < C; ++c) s += x_at(c);
  int8_t m, v;
  fast_mean_tail_lookup(&s, 1, *d.mean_x, &m);
  s = 0;
  for (int c = 0; c < C; ++c) s += SquaredDifferenceInt8(x_at(c), m, d.p[kSqd]);
  fast_mean_tail_lookup(&s, 1, *d.mean_sq, &v);
  if (!d.v_ok[(uint8_t)v]) {  // the stock RSQRT kernel's error
    MicroPrintf("AAML_LAYER_NORM: Rsqrt is only defined for positive values");
    return kTfLiteError;
  }
  const int8_t r = d.r_of_v[(uint8_t)v];
  for (int c = 0; c < C; ++c) {
    const int8_t x = x_at(c);
    int8_t rg, xs, ms, t;
    ri::MulElementwise(1, d.p[kMulRg], &r, &gamma[c], &rg);
    ri::MulElementwise(1, d.p[kMulXs], &x, &rg, &xs);
    ri::MulElementwise(1, d.p[kMulMs], &m, &rg, &ms);
    tflite::reference_ops::SubElementwise(1, d.p[kSubT], &beta[c], &ms, &t);
    y[c] = ri::AddFunc(xs, t, d.p[kAddY]);
  }
  return kTfLiteOk;
}

TfLiteStatus Eval(TfLiteContext* context, TfLiteNode* node) {
  const OpData& d = *static_cast<const OpData*>(node->user_data);
  using tflite::micro::GetEvalInput;
  using tflite::micro::GetTensorData;
  const int8_t* a = GetTensorData<int8_t>(GetEvalInput(context, node, kX));
  const int8_t* b = d.add ? GetTensorData<int8_t>(GetEvalInput(context, node, kX + 1)) : nullptr;
  int8_t* y = GetTensorData<int8_t>(tflite::micro::GetEvalOutput(context, node, 0));
  const int R = d.rows, C = d.cols;

  // npu_node_begin does not sync for this node: the engine path touches no
  // tensor memory with the CPU, the reference path syncs first
  if (d.hw && !(((uintptr_t)a | (uintptr_t)b) & 3) && !((uintptr_t)y & 7)) {
    NpuLn e;
    e.a = a; e.a_stride = (uint32_t)C; e.a_once = d.a_once; e.a_const = npu_is_model_const(a);
    e.b = b; e.b_stride = (uint32_t)C; e.b_once = d.b_once; e.b_const = npu_is_model_const(b);
    e.y = y; e.y_stride = (uint32_t)C;
    e.rows = R; e.cols = C;
    e.params = d.hw;
    e.ref = d.ref;
    // y also into the X banks: the FULLY_CONNECTED that follows (Q, V, FFN 1)
    // skips reading its X, and FFN 1's output goes there for FFN 2 (npu.cc)
    e.y_bank = true;
    npu_defer_next();  // the node's only launch
    npu_ln(e);
    ++g_npu_ln_calls;
    return kTfLiteOk;
  }

  npu_sync();
  ++g_npu_ln_fallbacks;
  const int8_t* gamma = GetTensorData<int8_t>(GetEvalInput(context, node, In(d, kGamma)));
  const int8_t* beta = GetTensorData<int8_t>(GetEvalInput(context, node, In(d, kBeta)));
  for (int i = 0; i < R; ++i)
    TF_LITE_ENSURE_STATUS(RowRef(context, d, a + (d.a_once ? 0 : (size_t)i * C),
                                 d.add ? b + (d.b_once ? 0 : (size_t)i * C) : nullptr, gamma,
                                 beta, y + (size_t)i * C));
  npu_note_cpu_write(y, (size_t)R * C);
  return kTfLiteOk;
}

}  // namespace

TfLiteRegistration* Register_AAML_LAYER_NORM() {
  static TfLiteRegistration r = tflite::micro::RegisterOp(Init, Prepare, Eval);
  return &r;
}
