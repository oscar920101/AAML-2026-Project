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
// 256-entry table r = RSQRT(ADD(v, eps)) on the CPU. sq itself is never
// stored: the NPU sums its int8 values per row as it computes them (EWISE
// row sums), which is all MEAN(sq) needs. When the MEAN tail of sq is a direct
// table whose every output v is valid for RSQRT, Prepare composes the two
// tables (row sum -> r), and the row-sharing loop below looks r up itself.
//
// Row sharing: row i of rg depends only on r[i], and row i of ms and t only on
// (m[i], r[i]). These int8 values repeat a lot (for BERT, 4-22 distinct r
// and 11-81 distinct pairs in 125 rows), so rg / ms / t are computed once per
// distinct value, and x * rg and xs + t read their rows through the NPU's B
// row table. Every element is still the same op on the same operands.
//
// Row sharing on the NPU (LN_DEDUP): with the fused first launch, the NPU
// also finds r from each SQD row sum (a step table U / Vr built here from
// r_direct and checked against it for every row sum), numbers the distinct r
// and (m, r) pairs as the loop below does, and writes the row tables, ur and
// um itself (npu_ewise.v), so the CPU loop and the write-back of its tables
// are gone. -DNPU_DISABLE_LN_HWDEDUP keeps the CPU loop.
//
// Residual ADD (version 2): when x = ADD(a, b) is used only by the LayerNorm,
// the model rewrite folds that ADD in too. The op then computes x itself, and
// the NPU writes the row sums of x while it writes x (EWISE row sums), so the
// separate row-sum pass over x for m = MEAN(x) is gone. Same ADD arithmetic as
// the stock kernel (AddOpParams, npu_binary_int8 or the reference fallback).
//
// inputs: x, gamma, beta, eps (all but x are constants), or with version 2
// a, b, gamma, beta, eps; output: y
// custom_options (little endian): u8 version (1 or 2), 3 x u8 0, then the
// quantization (float scale, int32 zero point) of m, sq, v, ve, r, rg, xs,
// ms, t, and with version 2 that of x.
#include "layer_norm.h"

#include <string.h>

#include <initializer_list>

#include "fast_reduce.h"
#include "npu.h"
#include "npu_tflm.h"
#include "npu_util.h"
#include "op_params.h"
#include "step_profiler.h"
#include "tensorflow/lite/kernels/internal/reference/integer_ops/add.h"
#include "tensorflow/lite/kernels/internal/reference/integer_ops/mul.h"
#include "tensorflow/lite/kernels/internal/reference/sub.h"
#include "tensorflow/lite/kernels/kernel_util.h"
#include "tensorflow/lite/micro/kernels/kernel_util.h"
#include "tensorflow/lite/micro/micro_log.h"

namespace {

using tflite::RuntimeShape;

// STEP_PROFILE builds print one [STEP] LN line per call: steps 1-10 are the
// marks below (x row sums, or x = ADD(a, b) with its row sums when add=1; m,
// SQD row sums, r, dedup, rg, ms, t, xs, y).
STEP_PROFILER(g_ln_steps);

enum { kX = 0, kGamma, kBeta, kEps };  // inputs (version 2: a, b, gamma, beta, eps)
enum { kM = 0, kSq, kV, kVe, kR, kRg, kXs, kMs, kT, kNumQuant };    // intermediates
enum { kSqd = 0, kMulRg, kMulXs, kMulMs, kSubT, kAddY, kNumSteps };  // [R, C] steps
const NpuBinOp kStepOp[kNumSteps] = {NPU_BIN_SQD, NPU_BIN_MUL, NPU_BIN_MUL,
                                     NPU_BIN_MUL, NPU_BIN_SUB, NPU_BIN_ADD};

struct OpData {
  bool valid;
  bool add;                 // version 2: x = ADD(a, b) is computed here
  Quant q[kNumQuant];
  Quant qx;                 // version 2: quantization of x
  tflite::ArithmeticParams p_add;  // version 2: the ADD
  int rows, cols;
  MeanTailTable* mean_x;    // m from the row sums of x
  MeanTailTable* mean_sq;   // v from the row sums of sq
  int8_t r_of_v[256];       // RSQRT(ADD(v, eps)) for every v
  bool v_ok[256];           // false: ADD(v, eps) is below RSQRT's zero point
  // r straight from the row sum of sq: r_direct[s - lo] = r_of_v[mean_sq->direct[s - lo]]
  // (sums clamped to [lo, hi]); only when mean_sq has a direct table and every
  // v in it is valid, so no row can hit the RSQRT error
  const int8_t* r_direct;   // nullptr: use mean_sq, r_of_v and v_ok
  tflite::ArithmeticParams p[kNumSteps];
  bool share_rows;          // row sharing on the NPU (see the header comment)
  // NPU launches set up in Prepare (mode, LUT, requantization; the ADD also
  // its shape folding), so Eval only fills in pointers and sizes
  NpuEwise ew[kNumSteps];
  bool ew_ok[kNumSteps];
  NpuEwise ew_add;
  bool ew_add_ok;
  // Fused first steps (NPU_EW_LN_FUSE): x = ADD(a, b), m, and the SQD row
  // sums in one launch; row sums then hold {m, SQD row sum} words. Needs the
  // ADD and SQD on the NPU, row sharing and r_direct.
  bool fuse;
  NpuEwise ew_fuse;
  // fuse with the row dedup on the NPU (NPU_EW_LN_DEDUP): ew_fuse's lut has
  // U (r thresholds) and Vr (r values) appended
  bool hw_dedup;
  // Chained last steps (NPU_EW_CHAIN): y = ADD(MUL(x, rg), t) in one launch,
  // xs stays on chip. LUT: LA, LB of the MUL; LA2, LB2 of the ADD.
  bool chain;
  NpuEwise ew_chain;
  // Chained middle steps (NPU_EW_CHAIN | NPU_EW_C_ONCE): t = SUB(beta,
  // MUL(m, rg)) in one launch, ms stays on chip and beta is read once. The
  // SUB is an ADD of LB_sub[ms] and LA_sub[beta] (the EWISE SUB form), so
  // LA2 = the SUB's LB (indexed by ms) and LB2 = its LA (indexed by beta).
  bool chain_t;
  NpuEwise ew_chain_t;
  int c_shift;              // log2(C) if C is a power of two, else -1
  int scratch_idx;
  // scratch layout (after the sums): m, r, distinct values, row tables, buffers
  size_t off_m, off_r, off_ur, off_um, off_tabs, off_a, off_b, off_c, off_x;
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
    if (d->add) d->qx = ReadQuant(b);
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

// r of an SQD row sum s as the NPU's LN_DEDUP finds it: an 8-step search for
// pos = #{k : U[k] <= s} (U sorted), then Vr[pos].
inline uint8_t RFromSteps(const int32_t* U, const uint8_t* Vr, int32_t s) {
  int pos = 0;
  for (int i = 7; i >= 0; --i) {
    const int bit = 1 << i;
    if (U[pos | (bit - 1)] <= s) pos |= bit;
  }
  return Vr[pos];
}

// U, Vr for LN_DEDUP from r_direct (r of s = rd[clamp(s, lo, hi) - lo]): U
// holds the sums where r changes (at most 255), Vr the r from each of them
// on. Returns false (no NPU dedup) if r changes more than 255 times or the
// table disagrees with rd for any row sum the NPU can produce (20-bit signed).
bool BuildRSteps(const MeanTailTable& t, const int8_t* rd, int32_t* U, uint8_t* Vr) {
  const int32_t lo = t.lo, hi = t.hi;
  if (t.direct_len != hi - lo + 1) return false;
  int nb = 0;
  Vr[0] = (uint8_t)rd[0];
  for (int32_t s = lo + 1; s <= hi; ++s) {
    if (rd[s - lo] == rd[s - 1 - lo]) continue;
    if (nb == 255) return false;
    U[nb] = s;
    Vr[++nb] = (uint8_t)rd[s - lo];
  }
  for (int k = nb; k < 256; ++k) U[k] = INT32_MAX;
  for (int k = nb + 1; k < 256; ++k) Vr[k] = Vr[nb];
  const int32_t smin = -(1 << 19), smax = (1 << 19) - 1;
  for (int32_t s : {smin, smax, lo - 1, hi + 1})
    if (RFromSteps(U, Vr, s) != (uint8_t)rd[(s < lo ? lo : (s > hi ? hi : s)) - lo]) return false;
  for (int32_t s = lo; s <= hi; ++s)
    if (RFromSteps(U, Vr, s) != (uint8_t)rd[s - lo]) return false;
  return true;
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
  if (d->add) {
    TF_LITE_ENSURE(context, x2->type == kTfLiteInt8);
    // a and b broadcast to y's shape, as the stock ADD allows
    const int yn = tflite::NumDimensions(y);
    TF_LITE_ENSURE(context, yn >= 1 && yn <= 4 && tflite::NumDimensions(x) <= yn &&
                                tflite::NumDimensions(x2) <= yn);
    for (const TfLiteTensor* t : {x, x2}) {
      const int tn = tflite::NumDimensions(t);
      for (int i = 1; i <= tn; ++i) {
        const int dt = t->dims->data[tn - i], dy = y->dims->data[yn - i];
        TF_LITE_ENSURE(context, dt == dy || dt == 1);
      }
    }
    TF_LITE_ENSURE_STATUS(AddOpParams(context, QuantOf(x), QuantOf(x2), d->qx, &d->p_add));
    npu_binary_prewarm(NPU_BIN_ADD, d->p_add);
    d->ew_add_ok = npu_binary_plan(NPU_BIN_ADD, d->p_add, tflite::GetTensorShape(x),
                                   tflite::GetTensorShape(x2), tflite::GetTensorShape(y),
                                   true, &d->ew_add);
  } else {
    d->ew_add_ok = false;
  }
  TF_LITE_ENSURE(context, tflite::IsConstantTensor(gamma) && tflite::IsConstantTensor(beta) &&
                              tflite::IsConstantTensor(eps));

  // x (= y's shape): [..., C] = [R, C]; gamma, beta: [C]; eps: one value
  const TfLiteTensor* xs_shape = d->add ? y : x;
  const int xr = tflite::NumDimensions(xs_shape);
  TF_LITE_ENSURE(context, xr >= 1);
  const int C = xs_shape->dims->data[xr - 1];
  TF_LITE_ENSURE(context, C > 0);
  const int R = tflite::NumElements(xs_shape) / C;
  d->rows = R;
  d->cols = C;
  TF_LITE_ENSURE_EQ(context, tflite::NumElements(gamma), (int64_t)C);
  TF_LITE_ENSURE_EQ(context, tflite::NumElements(beta), (int64_t)C);
  TF_LITE_ENSURE_EQ(context, tflite::NumElements(eps), (int64_t)1);
  TF_LITE_ENSURE_EQ(context, tflite::NumElements(y), (int64_t)R * C);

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
  d->r_direct = nullptr;
  if (d->mean_sq->direct_len > 0) {
    const MeanTailTable& t = *d->mean_sq;
    bool all_ok = true;
    for (int j = 0; j < t.direct_len; ++j) all_ok &= d->v_ok[(uint8_t)t.direct[j]];
    if (all_ok) {
      int8_t* rd = static_cast<int8_t*>(mc->AllocatePersistentBuffer(t.direct_len));
      TF_LITE_ENSURE(context, rd != nullptr);
      for (int j = 0; j < t.direct_len; ++j) rd[j] = d->r_of_v[(uint8_t)t.direct[j]];
      d->r_direct = rd;
    }
  }

  SquaredDifferenceOpParams(qx, q[kM], q[kSq], &d->p[kSqd]);
  TF_LITE_ENSURE_STATUS(MulOpParams(context, q[kR], QuantOf(gamma), q[kRg], &d->p[kMulRg]));
  TF_LITE_ENSURE_STATUS(MulOpParams(context, qx, q[kRg], q[kXs], &d->p[kMulXs]));
  TF_LITE_ENSURE_STATUS(MulOpParams(context, q[kM], q[kRg], q[kMs], &d->p[kMulMs]));
  TF_LITE_ENSURE_STATUS(SubOpParams(context, QuantOf(beta), q[kMs], q[kT], &d->p[kSubT]));
  TF_LITE_ENSURE_STATUS(AddOpParams(context, q[kXs], q[kT], qy, &d->p[kAddY]));
  for (int s = 0; s < kNumSteps; ++s) {
    npu_binary_prewarm(kStepOp[s], d->p[s]);
    d->ew_ok[s] = npu_binary_setup(kStepOp[s], d->p[s], &d->ew[s]);
  }
  d->c_shift = -1;
  for (int k = 0; k < 12; ++k)
    if (C == (1 << k)) d->c_shift = k;
  fast_row_sums_prewarm();
  d->share_rows = R <= NPU_EW_MAX_TABLE_ROWS &&
                  npu_binary_supported(kStepOp[kMulMs], d->p[kMulMs]) &&
                  npu_binary_supported(kStepOp[kMulXs], d->p[kMulXs]) &&
                  npu_binary_supported(kStepOp[kAddY], d->p[kAddY]);

  d->fuse = false;
  d->hw_dedup = false;
#ifndef NPU_DISABLE_LN_FUSE
  if (d->add && d->ew_add_ok && d->ew_ok[kSqd] && d->share_rows && d->r_direct != nullptr &&
      d->ew_add.mode == NPU_EW_MODE_ADD && d->ew_add.b_rows == nullptr &&
      d->ew_add.rows == R && d->ew_add.cols == C && d->ew_add.y_stride == (uint32_t)C &&
      C >= NPU_EW_MIN_COLS_SUMS_AND_Y && C <= NPU_EW_MAX_COLS) {
    // LUT: LA, LB of the ADD; LA2, LB2 of the SQD; T[k] = steps[k + 1] of
    // MEAN(x) (T[255] = INT32_MAX); with the NPU dedup also U and Vr
    uint8_t* raw = static_cast<uint8_t*>(mc->AllocatePersistentBuffer(1600 * 4 + 32));
    TF_LITE_ENSURE(context, raw != nullptr);
    int32_t* lut = reinterpret_cast<int32_t*>(((uintptr_t)raw + 31) & ~(uintptr_t)31);
    memcpy(lut, d->ew_add.lut, 512 * sizeof(int32_t));
    memcpy(lut + 512, d->ew[kSqd].lut, 512 * sizeof(int32_t));
    for (int k = 0; k < 255; ++k) lut[1024 + k] = d->mean_x->steps[k + 1];
    lut[1024 + 255] = INT32_MAX;
#ifndef NPU_DISABLE_LN_HWDEDUP
    d->hw_dedup = R <= NPU_EW_MAX_TABLE_ROWS &&
                  BuildRSteps(*d->mean_sq, d->r_direct, lut + 1280,
                              reinterpret_cast<uint8_t*>(lut + 1536));
#endif
    npu_cache_clean(lut, (d->hw_dedup ? 1600 : 1280) * sizeof(int32_t));
    NpuEwise& e = d->ew_fuse;
    e = d->ew_add;
    e.lut = lut;
    e.ln_fuse = true;
    e.no_y = false;
    e.mult2 = d->ew[kSqd].mult; e.shift2 = d->ew[kSqd].shift; e.zp2 = d->ew[kSqd].zp;
    e.act_min2 = d->ew[kSqd].act_min; e.act_max2 = d->ew[kSqd].act_max;
    d->fuse = true;
  }
#endif

  d->chain = false;
#ifndef NPU_DISABLE_LN_CHAIN
  if (d->share_rows && d->ew_ok[kMulXs] && d->ew_ok[kAddY] &&
      d->ew[kAddY].mode == NPU_EW_MODE_ADD && R <= NPU_EW_MAX_TABLE_ROWS &&
      C <= NPU_EW_MAX_COLS) {
    uint8_t* raw = static_cast<uint8_t*>(mc->AllocatePersistentBuffer(1024 * 4 + 32));
    TF_LITE_ENSURE(context, raw != nullptr);
    int32_t* lut = reinterpret_cast<int32_t*>(((uintptr_t)raw + 31) & ~(uintptr_t)31);
    memcpy(lut, d->ew[kMulXs].lut, 512 * sizeof(int32_t));
    memcpy(lut + 512, d->ew[kAddY].lut, 512 * sizeof(int32_t));
    npu_cache_clean(lut, 1024 * sizeof(int32_t));
    NpuEwise& e = d->ew_chain;
    e = d->ew[kMulXs];
    e.lut = lut;
    e.chain = true;
    e.mult2 = d->ew[kAddY].mult; e.shift2 = d->ew[kAddY].shift; e.zp2 = d->ew[kAddY].zp;
    e.act_min2 = d->ew[kAddY].act_min; e.act_max2 = d->ew[kAddY].act_max;
    d->chain = true;
  }
#endif

  d->chain_t = false;
#ifndef NPU_DISABLE_LN_CHAIN_T
  if (d->share_rows && d->ew_ok[kMulMs] && d->ew_ok[kSubT] &&
      d->ew[kSubT].mode == NPU_EW_MODE_ADD && R <= NPU_EW_MAX_TABLE_ROWS &&
      C <= NPU_EW_MAX_COLS) {
    uint8_t* raw = static_cast<uint8_t*>(mc->AllocatePersistentBuffer(1024 * 4 + 32));
    TF_LITE_ENSURE(context, raw != nullptr);
    int32_t* lut = reinterpret_cast<int32_t*>(((uintptr_t)raw + 31) & ~(uintptr_t)31);
    memcpy(lut, d->ew[kMulMs].lut, 512 * sizeof(int32_t));
    memcpy(lut + 512, d->ew[kSubT].lut + 256, 256 * sizeof(int32_t));  // LB_sub: ms
    memcpy(lut + 768, d->ew[kSubT].lut, 256 * sizeof(int32_t));        // LA_sub: beta
    npu_cache_clean(lut, 1024 * sizeof(int32_t));
    NpuEwise& e = d->ew_chain_t;
    e = d->ew[kMulMs];
    e.lut = lut;
    e.chain = true;
    e.c_once = true;
    e.mult2 = d->ew[kSubT].mult; e.shift2 = d->ew[kSubT].shift; e.zp2 = d->ew[kSubT].zp;
    e.act_min2 = d->ew[kSubT].act_min; e.act_max2 = d->ew[kSubT].act_max;
    d->chain_t = true;
  }
#endif

  // scratch: row sums, m, r, distinct r, distinct-pair m ([R] each), three
  // [R, C] buffers, and x (version 2); the row tables are g_ln_tabs
  d->off_m = AlignUp(4 * (size_t)R);
  d->off_r = d->off_m + AlignUp(R);
  d->off_ur = d->off_r + AlignUp(R);
  d->off_um = d->off_ur + AlignUp(R);
  d->off_tabs = d->off_um + AlignUp(R);
  d->off_a = d->off_tabs;
  d->off_b = d->off_a + AlignUp((size_t)R * C);
  d->off_c = d->off_b + AlignUp((size_t)R * C);
  d->off_x = d->off_c + AlignUp((size_t)R * C);
  TF_LITE_ENSURE_STATUS(context->RequestScratchBufferInArena(
      context, (d->add ? d->off_x : d->off_c) + (size_t)R * C, &d->scratch_idx));

  mc->DeallocateTempTfLiteTensor(x);
  if (x2) mc->DeallocateTempTfLiteTensor(x2);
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

// One NPU launch from a step's Prepare-time setup (the same fields
// npu_binary_int8() / npu_binary_rows_int8() / npu_binary_row_sums_int8() set).
void Launch(const OpData& d, int s, const int8_t* a, uint32_t as, bool abc, const int8_t* b,
            uint32_t bs, bool bbc, int8_t* y, int rows, int cols,
            const uintptr_t* b_rows = nullptr, size_t b_len = 0, int32_t* sums = nullptr) {
  NpuEwise e = d.ew[s];
  e.a = a; e.a_stride = as; e.a_bcast = abc; e.a_const = npu_is_model_const(a);
  e.b = b; e.b_stride = bs; e.b_bcast = bbc; e.b_const = npu_is_model_const(b);
  e.y = y; e.y_stride = (uint32_t)cols; e.no_y = (y == nullptr);
  e.rows = rows; e.cols = cols;
  e.b_rows = b_rows; e.b_len = b_len;
  e.row_sums = sums;
  npu_ewise_counted(e);
}

// Lookup tables for finding the distinct r values and (m, r) pairs. They are
// shared by all LayerNorm calls and kept between them, so no per-call clear is
// needed and they stay in the D-cache: an entry counts only if its top byte
// equals the current call's stamp. A pair entry also holds its key, so one
// load per probe decides hit / empty / collision. (Indices fit in 8 bits:
// R <= NPU_EW_MAX_TABLE_ROWS = 256.)
struct DedupTables {
  uint32_t r_slot[256];     // r value -> (stamp << 24) | index into ur
  uint32_t pair_slot[512];  // open-addressing hash of key = (m, r):
                            //   (stamp << 24) | (key << 8) | pair
  uint8_t stamp;
};
DedupTables g_dedup;
static_assert(NPU_EW_MAX_TABLE_ROWS <= 256, "dedup indices are 8 bits");
// The NPU row tables of the shared-row launches, at a fixed address so they
// tend to stay in the D-cache from one LayerNorm to the next: row -> rg row,
// row -> t row (one table for the chained y launch), and pair -> rg row
// followed by the chained t launch's C entries.
alignas(32) uintptr_t g_ln_tabs[4 * NPU_EW_MAX_TABLE_ROWS];

TfLiteStatus TailFromTables(const OpData& d, const int8_t* x, const int8_t* gamma,
                            const int8_t* beta, const int8_t* ur, const int8_t* um,
                            const uintptr_t* row_rg, const uintptr_t* row_t,
                            const uintptr_t* pair_rg, int k1, int k2, int8_t* a, int8_t* b,
                            int8_t* c, int8_t* y, NpuEwise* rg_pre = nullptr);

// The LN_DEDUP D block of the fused launch (npu.h): written by the NPU,
// read by the CPU (k1, k2) and by the launches after it.
alignas(32) uint8_t g_ln_dd[(npu_ew_dd_bytes(NPU_EW_MAX_TABLE_ROWS) + 31) & ~(size_t)31];

// rg, xs, ms, t and y with row sharing (see the header comment). m, r: [R];
// a, b, c: [R, C] buffers.
// r: [R], or nullptr to compute it here from the row sums of sq (d.r_direct).
// kFused: sums[i] = {m, SQD row sum} words of the fused launch (m unused).
template <bool kFused>
TfLiteStatus SharedRowsTail(const OpData& d, uint8_t* scratch, const int8_t* x,
                            const int8_t* gamma, const int8_t* beta, const int8_t* m,
                            const int8_t* r, const int32_t* sums, int8_t* a, int8_t* b,
                            int8_t* c, int8_t* y) {
  const int R = d.rows, C = d.cols;
  int8_t* ur = reinterpret_cast<int8_t*>(scratch + d.off_ur);  // distinct r
  int8_t* um = reinterpret_cast<int8_t*>(scratch + d.off_um);  // m of each distinct pair
  // row_t right after row_rg: the chained launch reads both as one table
  uintptr_t* row_rg = g_ln_tabs;      // row -> rg row
  uintptr_t* row_t = row_rg + R;      // row -> t row
  uintptr_t* pair_rg = row_t + R;     // pair -> rg row (2R entries: the chained t launch's C rows follow)

  DedupTables& tab = g_dedup;
  if (++tab.stamp == 0) {  // stamp wrapped: forget every old entry
    memset(&tab, 0, sizeof(tab));
    tab.stamp = 1;
  }
  const uint32_t tag = (uint32_t)tab.stamp << 24;
  const int cs = d.c_shift;
  const int8_t* rd = d.r_direct;
  const int32_t lo = d.mean_sq->lo, hi = d.mean_sq->hi;
  int k1 = 0, k2 = 0;
  // The previous row's key and table entries: a row equal to it (about 1 row
  // in 6 for BERT) reuses them, and a row with the same r (about 3 in 4)
  // skips the r lookup. A lookup of an existing entry changes no table, so
  // the tables come out the same as without these shortcuts.
  uint32_t prev_key = 0xffffffffu;  // no 16-bit key equals it
  int prev_rv = -1;
  uintptr_t prev_rg = 0, prev_t = 0;
  for (int i = 0; i < R; ++i) {
    uint8_t rv;
    int8_t mi;
    if (kFused) {
      const uint32_t w = (uint32_t)sums[i];
      mi = (int8_t)(w >> 24);
      int32_t s = (int32_t)(w << 8) >> 8;
      s = s < lo ? lo : (s > hi ? hi : s);
      rv = (uint8_t)rd[s - lo];
    } else if (r) {
      mi = m[i];
      rv = (uint8_t)r[i];
    } else {
      mi = m[i];
      int32_t s = sums[i];
      s = s < lo ? lo : (s > hi ? hi : s);
      rv = (uint8_t)rd[s - lo];
    }
    const uint32_t key = ((uint32_t)(uint8_t)mi << 8) | rv;
    if (key == prev_key) {
      row_rg[i] = prev_rg;
      row_t[i] = prev_t;
      continue;
    }
    uintptr_t rg_row = prev_rg;
    if (rv != prev_rv) {
      uint32_t re = tab.r_slot[rv];
      if ((re & 0xff000000u) != tag) {
        re = tag | (uint32_t)k1;
        tab.r_slot[rv] = re;
        ur[k1++] = (int8_t)rv;
      }
      const size_t ri = re & 0xff;
      rg_row = (uintptr_t)(a + (cs >= 0 ? ri << cs : ri * C));
      prev_rv = rv;
    }
    const uint32_t want = tag | (key << 8);
    unsigned h = (key ^ (key >> 7)) & 511;  // any hash works; this one needs no multiply
    uint32_t pe;
    for (;;) {
      pe = tab.pair_slot[h];
      if ((pe & 0xffffff00u) == want) break;  // this pair
      if ((pe & 0xff000000u) != tag) {        // empty: a new pair
        pe = want | (uint32_t)k2;
        tab.pair_slot[h] = pe;
        um[k2] = mi;
        pair_rg[k2++] = rg_row;
        break;
      }
      h = (h + 1) & 511;
    }
    row_rg[i] = rg_row;
    const size_t pi = pe & 0xff;
    const uintptr_t t_row = (uintptr_t)(b + (cs >= 0 ? pi << cs : pi * C));
    row_t[i] = t_row;
    prev_key = key;
    prev_rg = rg_row;
    prev_t = t_row;
  }
  if (d.chain_t) pair_rg[k2] = (uintptr_t)beta;  // C row of the chained t launch (C once)
  // ur, um and the row tables: drops their known-clean records, so each
  // launch cleans them again
  npu_note_cpu_write(ur, d.off_tabs - d.off_ur);
  npu_note_cpu_write(g_ln_tabs, (size_t)(d.chain_t ? 2 * R + 2 * k2 : 3 * R) * sizeof(uintptr_t));
  STEP_INFO(g_ln_steps, "k1", k1);
  STEP_INFO(g_ln_steps, "k2", k2);
  return TailFromTables(d, x, gamma, beta, ur, um, row_rg, row_t, pair_rg, k1, k2, a, b, c, y);
}

// rg, t and y from the row-sharing tables (ur, um: k1 / k2 values; row_rg,
// row_t: R entries each, row_t right after row_rg; pair_rg: k2 entries, then
// beta at [k2] for the chained t launch).
TfLiteStatus TailFromTables(const OpData& d, const int8_t* x, const int8_t* gamma,
                            const int8_t* beta, const int8_t* ur, const int8_t* um,
                            const uintptr_t* row_rg, const uintptr_t* row_t,
                            const uintptr_t* pair_rg, int k1, int k2, int8_t* a, int8_t* b,
                            int8_t* c, int8_t* y, NpuEwise* rg_pre) {
  const int R = d.rows, C = d.cols;
  const int32_t k1_dims[2] = {k1, C}, k1_col[2] = {k1, 1};
  const int32_t k2_dims[2] = {k2, C}, vec_dims[1] = {C};
  const RuntimeShape rg_shape(2, k1_dims), ur_shape(2, k1_col);
  const RuntimeShape t_shape(2, k2_dims), vec(1, vec_dims);
  STEP_MARK(g_ln_steps);  // 5: dedup
  // a = rg, one row per r: [k1, 1] x [C]
  // Deferred (npu.h) on the chained path: until the last launch the CPU only
  // prepares the next launch (cache maintenance of NPU-written, known-clean
  // ranges) and touches no data, and each launch syncs first.
#ifndef STEP_PROFILE
  if (d.ew_ok[kMulRg] && d.chain_t && d.chain) npu_defer_next();
#endif
  if (rg_pre) {  // built while the fused launch ran (see Eval): the same launch as below
    rg_pre->rows = k1;
    npu_ewise_counted(*rg_pre);
  } else if (d.ew_ok[kMulRg]) {
    Launch(d, kMulRg, ur, 1, true, gamma, 0, false, a, k1, C);
  } else {
    Step(d, kMulRg, ur_shape, ur, vec, gamma, rg_shape, a);
  }
  STEP_MARK(g_ln_steps);  // 6: rg
  if (d.chain_t) {
    // b = t = beta - m * rg, one row per pair, ms on chip, beta read once
    NpuEwise e = d.ew_chain_t;
    e.a = um; e.a_stride = 1; e.a_bcast = true; e.a_const = false;
    e.b = a; e.b_stride = 0; e.b_bcast = false; e.b_const = false;
    e.b_rows = pair_rg; e.b_len = (size_t)k1 * C;
    e.c = beta; e.c_len = (size_t)C; e.c_const = npu_is_model_const(beta);
    e.y = b; e.y_stride = (uint32_t)C; e.no_y = false;
    e.rows = k2; e.cols = C;
    e.row_sums = nullptr;
#ifndef STEP_PROFILE
    if (d.chain) npu_defer_next();
#endif
    npu_ewise_counted(e);
    STEP_MARK(g_ln_steps);  // 7: ms and t
    STEP_MARK(g_ln_steps);  // 8
  } else {
    // c = ms, one row per pair (rg rows through the row table)
    Launch(d, kMulMs, um, 1, true, a, 0, false, c, k2, C, pair_rg, (size_t)k1 * C);
    STEP_MARK(g_ln_steps);  // 7: ms
    // b = t, one row per pair: [C] - [k2, C]
    if (d.ew_ok[kSubT]) Launch(d, kSubT, beta, 0, false, c, C, false, b, k2, C);
    else Step(d, kSubT, vec, beta, t_shape, c, t_shape, b);
    STEP_MARK(g_ln_steps);  // 8: t
  }
  if (d.chain) {  // y = xs + t in one launch, xs on chip
    NpuEwise e = d.ew_chain;
    e.a = x; e.a_stride = C; e.a_bcast = false; e.a_const = npu_is_model_const(x);
    e.b = a; e.b_stride = 0; e.b_bcast = false; e.b_const = false;
    e.b_rows = row_rg; e.b_len = (size_t)k1 * C;
    e.c = b; e.c_len = (size_t)k2 * C; e.c_const = false;
    e.y = y; e.y_stride = (uint32_t)C; e.no_y = false;
    e.rows = R; e.cols = C;
    e.row_sums = nullptr;
#ifndef NPU_DISABLE_LN_XBANK
    // y also into the GEMM X banks (region B): the FULLY_CONNECTED that
    // follows (Q, V, FFN 1) skips reading its X, and FFN 1's output goes into
    // region A for FFN 2 (npu.cc). Not for the [CLS] layer's single row.
    e.x_bank = R > 1;
#endif
#ifndef STEP_PROFILE
    npu_defer_next();  // the node's last launch; nothing follows it here
#endif
    npu_ewise_counted(e);
    STEP_MARK(g_ln_steps);  // 9: xs and y
    STEP_MARK(g_ln_steps);  // 10
    STEP_END(g_ln_steps, "LN");
    return kTfLiteOk;
  }
  Launch(d, kMulXs, x, C, false, a, 0, false, c, R, C, row_rg, (size_t)k1 * C);  // c = xs
  STEP_MARK(g_ln_steps);  // 9: xs
  Launch(d, kAddY, c, C, false, b, 0, false, y, R, C, row_t, (size_t)k2 * C);  // y = xs + t
  STEP_MARK(g_ln_steps);  // 10: y
  STEP_END(g_ln_steps, "LN");
  return kTfLiteOk;
}

TfLiteStatus Eval(TfLiteContext* context, TfLiteNode* node) {
  const OpData& d = *static_cast<const OpData*>(node->user_data);
  using tflite::micro::GetEvalInput;
  using tflite::micro::GetTensorData;
  const TfLiteEvalTensor* x_in = GetEvalInput(context, node, kX);
  const int8_t* gamma = GetTensorData<int8_t>(GetEvalInput(context, node, In(d, kGamma)));
  const int8_t* beta = GetTensorData<int8_t>(GetEvalInput(context, node, In(d, kBeta)));
  TfLiteEvalTensor* y_out = tflite::micro::GetEvalOutput(context, node, 0);
  int8_t* y = GetTensorData<int8_t>(y_out);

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

  STEP_BEGIN(g_ln_steps);
  STEP_INFO(g_ln_steps, "R", R);
  STEP_INFO(g_ln_steps, "add", d.add ? 1 : 0);
  // x and its row sums (for m = MEAN(x))
  const int8_t* x = GetTensorData<int8_t>(x_in);
  // npu_node_begin does not sync for this node: the fused path touches no
  // memory with the CPU before its first launch (which syncs); the others do
  if (!d.fuse) npu_sync();
  if (d.fuse) {
    // x = ADD(a, b) into scratch, m and the SQD row sums, in one launch
    const int8_t* bd = GetTensorData<int8_t>(GetEvalInput(context, node, kX + 1));
    int8_t* xb = reinterpret_cast<int8_t*>(scratch + d.off_x);
    NpuEwise e = d.ew_fuse;
    e.a = x; e.a_const = npu_is_model_const(x);
    e.b = bd; e.b_const = npu_is_model_const(bd);
    e.y = xb; e.row_sums = sums;
    if (d.hw_dedup) {  // the NPU also does the row dedup: D block in g_ln_dd
      e.ln_dedup = true;
      e.dd_out = g_ln_dd; e.dd_a = a; e.dd_b = b; e.dd_beta = beta;
    }
    // Common path (NPU dedup, chained tail): the fused launch is deferred
    // and the rg launch that follows it is built meanwhile (the same NpuEwise
    // Launch() builds; only its row count k1 comes from the D block). The CPU
    // touches only the stack and OpData until npu_sync(), none of the
    // launch's outputs (npu.h). Not in STEP_PROFILE builds, which time the
    // steps one by one.
#ifndef STEP_PROFILE
    const bool rg_early = d.hw_dedup && d.ew_ok[kMulRg] && d.chain_t && d.chain;
#else
    const bool rg_early = false;
#endif
    if (rg_early) npu_defer_next();
    npu_ewise_counted(e);
    NpuEwise rg;
    if (rg_early) {
      const int8_t* ur = reinterpret_cast<const int8_t*>(g_ln_dd + npu_ew_dd_ur(R));
      rg = d.ew[kMulRg];
      rg.a = ur; rg.a_stride = 1; rg.a_bcast = true; rg.a_const = npu_is_model_const(ur);
      rg.b = gamma; rg.b_stride = 0; rg.b_bcast = false; rg.b_const = npu_is_model_const(gamma);
      rg.y = a; rg.y_stride = (uint32_t)C; rg.no_y = false;
      rg.rows = 0; rg.cols = C;
      rg.b_rows = nullptr; rg.b_len = 0;
      rg.row_sums = nullptr;
      npu_sync();
    }
    STEP_INFO(g_ln_steps, "fb", 0);
    STEP_MARK(g_ln_steps);  // 1: x = ADD(a, b), m and the SQD row sums
    STEP_MARK(g_ln_steps);  // 2
    STEP_MARK(g_ln_steps);  // 3
    STEP_MARK(g_ln_steps);  // 4
    STEP_INFO(g_ln_steps, "sh", 1);
    if (d.hw_dedup) {
      uint32_t cnt[2];
      memcpy(cnt, g_ln_dd + npu_ew_dd_cnt(R), sizeof(cnt));
      const int k1 = (int)cnt[0], k2 = (int)cnt[1];
      STEP_INFO(g_ln_steps, "k1", k1);
      STEP_INFO(g_ln_steps, "k2", k2);
      STEP_MARK(g_ln_steps);  // 5: dedup (k1, k2 from the D block)
      const uintptr_t* tabs = reinterpret_cast<const uintptr_t*>(g_ln_dd);
      return TailFromTables(d, xb, gamma, beta,
                            reinterpret_cast<const int8_t*>(g_ln_dd + npu_ew_dd_ur(R)),
                            reinterpret_cast<const int8_t*>(g_ln_dd + npu_ew_dd_um(R)), tabs,
                            tabs + R, tabs + 2 * R, k1, k2, a, b, c, y,
                            rg_early ? &rg : nullptr);
    }
    return SharedRowsTail<true>(d, scratch, xb, gamma, beta, m, nullptr, sums, a, b, c, y);
  }
  if (d.add) {
    // x = ADD(a, b) into scratch; the NPU sums each row of x as it writes it
    const TfLiteEvalTensor* b_in = GetEvalInput(context, node, kX + 1);
    int8_t* xb = reinterpret_cast<int8_t*>(scratch + d.off_x);
    const RuntimeShape sa = tflite::micro::GetTensorShape(x_in);
    const RuntimeShape sb = tflite::micro::GetTensorShape(b_in);
    const RuntimeShape sy = tflite::micro::GetTensorShape(y_out);
    const int8_t* bd = GetTensorData<int8_t>(b_in);
    if (d.ew_add_ok) {
      NpuEwise e = d.ew_add;
      e.a = x; e.a_const = npu_is_model_const(x);
      e.b = bd; e.b_const = npu_is_model_const(bd);
      e.y = xb; e.row_sums = sums;
      npu_ewise_counted(e);
    } else if (!npu_binary_int8_row_sums(NPU_BIN_ADD, d.p_add, sa, x, sb, bd, sy, xb, sums)) {
      tflite::reference_integer_ops::BroadcastAdd4DSlow(d.p_add, sa, x, sb, bd, sy, xb);
      npu_note_cpu_write(xb, (size_t)R * C);
      fast_row_sums_int8(xb, R, C, sums);
    }
    x = xb;
  } else {
    fast_row_sums_int8(x, R, C, sums);
  }
  STEP_MARK(g_ln_steps);  // 1: x row sums (version 2: x = ADD(a, b) and its row sums)
  fast_mean_tail_lookup(sums, R, *d.mean_x, m);
  npu_note_cpu_write(m, R);
  STEP_MARK(g_ln_steps);  // 2: MEAN tail -> m
  // row sums of sq = SQUARED_DIFFERENCE(x, m); the NPU adds up its int8
  // results without storing them (else sq goes to a and is summed from there)
  STEP_INFO(g_ln_steps, "fb", 0);
  if (d.ew_ok[kSqd] && R <= NPU_EW_MAX_ROWS && C <= NPU_EW_MAX_COLS) {
    Launch(d, kSqd, x, C, false, m, 1, true, nullptr, R, C, nullptr, 0, sums);
  } else if (!npu_binary_row_sums_int8(kStepOp[kSqd], d.p[kSqd], x, m, R, C, sums)) {
    STEP_INFO(g_ln_steps, "fb", 1);  // SQD on the CPU path
    Step(d, kSqd, full, x, col, m, full, a);
    fast_row_sums_int8(a, R, C, sums);
  }
  STEP_MARK(g_ln_steps);  // 3: SQD row sums
  // r = RSQRT(ADD(MEAN(sq), eps)), via v in the same buffer; with row sharing
  // and r_direct, the dedup loop computes r itself from the sums
  const bool r_inline = d.share_rows && d.r_direct != nullptr;
  if (!r_inline) {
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
  }
  STEP_MARK(g_ln_steps);  // 4: MEAN tail + RSQRT table -> r (0 when r_inline)
  STEP_INFO(g_ln_steps, "sh", d.share_rows ? 1 : 0);
  if (d.share_rows)
    return SharedRowsTail<false>(d, scratch, x, gamma, beta, m, r_inline ? nullptr : r, sums, a, b,
                          c, y);
  // without row sharing, steps 5-9 are rg, xs, ms, t, y
  Step(d, kMulRg, col, r, vec, gamma, full, a);  // a = rg (sq is done)
  STEP_MARK(g_ln_steps);
  Step(d, kMulXs, full, x, full, a, full, b);    // b = xs
  STEP_MARK(g_ln_steps);
  Step(d, kMulMs, col, m, full, a, full, c);     // c = ms
  STEP_MARK(g_ln_steps);
  Step(d, kSubT, vec, beta, full, c, full, a);   // a = t (rg is done)
  STEP_MARK(g_ln_steps);
  Step(d, kAddY, full, b, full, a, full, y);     // y = xs + t
  STEP_MARK(g_ln_steps);
  STEP_END(g_ln_steps, "LN");
  return kTfLiteOk;
}

}  // namespace

TfLiteRegistration* Register_AAML_LAYER_NORM() {
  static TfLiteRegistration r = tflite::micro::RegisterOp(Init, Prepare, Eval);
  return &r;
}
