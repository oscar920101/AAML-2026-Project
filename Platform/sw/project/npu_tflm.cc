#include "npu_tflm.h"

#include <stdio.h>
#include <string.h>

#include "npu.h"
#include "npu_ref.h"
#include "npu_util.h"
#include "perf.h"

namespace {

// gemmlowp MultiplyByQuantizedMultiplierSmallerThanOneExp (shift <= 0)
inline int32_t mbqm_lt1(int32_t x, int32_t m, int shift) {
  return npu_rdbpot(npu_srdhm(x, m), -shift);
}

// ---------------------------------------------------------------------------
// LUT cache: the two 256-entry input tables only depend on the op and the
// input quantization, so each distinct set is built (and written back to
// memory for the NPU) once.
// ---------------------------------------------------------------------------
struct LutKey {
  int32_t op, left_shift;
  int32_t off1, mult1, shift1;
  int32_t off2, mult2, shift2;
};
struct LutEntry {
  LutKey key;
  bool valid;
  bool ok;            // values fit the hardware operand range
  int32_t lut[512];
};
constexpr int kLutSlots = 256;
alignas(32) LutEntry g_luts[kLutSlots];

bool key_eq(const LutKey& a, const LutKey& b) { return memcmp(&a, &b, sizeof(LutKey)) == 0; }

uint32_t key_hash(const LutKey& k) {
  const uint32_t* w = (const uint32_t*)&k;
  uint32_t h = 2166136261u;
  for (size_t i = 0; i < sizeof(LutKey) / 4; ++i) h = (h ^ w[i]) * 16777619u;
  return h;
}

void build_lut(NpuBinOp op, const tflite::ArithmeticParams& p, LutEntry* e) {
  int32_t* la = e->lut;
  int32_t* lb = e->lut + 256;
  int32_t ma = 0, mb = 0;
  for (int i = 0; i < 256; ++i) {
    const int32_t v = (int8_t)(uint8_t)i;
    if (op == NPU_BIN_MUL) {
      la[i] = p.input1_offset + v;
      lb[i] = p.input2_offset + v;
    } else {
      la[i] = mbqm_lt1((p.input1_offset + v) * (1 << p.left_shift), p.input1_multiplier,
                       p.input1_shift);
      const int32_t s2 = mbqm_lt1((p.input2_offset + v) * (1 << p.left_shift),
                                  p.input2_multiplier, p.input2_shift);
      lb[i] = (op == NPU_BIN_ADD) ? s2 : -s2;
    }
    const int32_t aa = la[i] < 0 ? -la[i] : la[i];
    const int32_t ab = lb[i] < 0 ? -lb[i] : lb[i];
    if (aa > ma) ma = aa;
    if (ab > mb) mb = ab;
  }
  // MUL multiplies the table values, SQD squares their sum: 18-bit operands
  e->ok = true;
  if (op == NPU_BIN_MUL && (ma >= (1 << 17) || mb >= (1 << 17))) e->ok = false;
  if (op == NPU_BIN_SQD && ma + mb >= (1 << 17)) e->ok = false;
  npu_cache_clean(e->lut, sizeof(e->lut));
}

const LutEntry* get_lut(NpuBinOp op, const tflite::ArithmeticParams& p) {
  LutKey k;
  memset(&k, 0, sizeof(k));
  k.op = op;
  if (op == NPU_BIN_MUL) {
    k.off1 = p.input1_offset;
    k.off2 = p.input2_offset;
  } else {
    k.left_shift = p.left_shift;
    k.off1 = p.input1_offset; k.mult1 = p.input1_multiplier; k.shift1 = p.input1_shift;
    k.off2 = p.input2_offset; k.mult2 = p.input2_multiplier; k.shift2 = p.input2_shift;
  }
  const uint32_t h = key_hash(k);
  LutEntry* victim = &g_luts[h % kLutSlots];
  for (int i = 0; i < kLutSlots; ++i) {
    LutEntry* e = &g_luts[(h + i) % kLutSlots];
    if (!e->valid) { victim = e; break; }
    if (key_eq(e->key, k)) return e;
  }
  victim->key = k;
  victim->valid = true;
  build_lut(op, p, victim);
  ++g_npu_lut_builds;
  return victim;
}

// identity LUT + zero byte for the copy / transpose paths, and the GATHER
// LUT (LA = 0, LB = identity: y = b)
alignas(32) int32_t g_copy_lut[512];
alignas(32) int32_t g_gather_lut[512];
bool g_copy_lut_ready = false;
const int8_t g_zero_byte[4] = {0, 0, 0, 0};

void ensure_copy_lut() {
  if (g_copy_lut_ready) return;
  for (int i = 0; i < 256; ++i) {
    g_copy_lut[i] = (int8_t)(uint8_t)i;
    g_copy_lut[256 + i] = 0;
    g_gather_lut[i] = 0;
    g_gather_lut[256 + i] = (int8_t)(uint8_t)i;
  }
  npu_cache_clean(g_copy_lut, sizeof(g_copy_lut));
  npu_cache_clean(g_gather_lut, sizeof(g_gather_lut));
  npu_cache_clean(g_zero_byte, sizeof(g_zero_byte));
  g_copy_lut_ready = true;
  ++g_npu_lut_builds;
}

// Op, LUT and output requantization of an EWISE launch for a TFLM binary op.
// False if the NPU path does not exist for these parameters.
bool set_op(NpuBinOp op, const tflite::ArithmeticParams& p, NpuEwise* e) {
#ifdef NPU_DISABLE_EWISE
  (void)op; (void)p; (void)e;
  return false;  // bitstreams without the elementwise engine
#else
  // input / output shifts must be "smaller than one" where TFLM assumes it
  if (op != NPU_BIN_MUL &&
      (p.input1_shift > 0 || p.input2_shift > 0 || p.output_shift > 0))
    return false;
  const LutEntry* lut = get_lut(op, p);
  if (!lut->ok) return false;
  e->mode = (op == NPU_BIN_MUL) ? NPU_EW_MODE_MUL
          : (op == NPU_BIN_SQD) ? NPU_EW_MODE_SQD : NPU_EW_MODE_ADD;
  e->lut = lut->lut;
  e->mult = p.output_multiplier;
  e->shift = p.output_shift;
  e->zp = p.output_offset;
  e->act_min = p.quantized_activation_min;
  e->act_max = p.quantized_activation_max;
  return true;
#endif
}

}  // namespace

uint32_t g_npu_ew_calls = 0, g_npu_ew_fallbacks = 0, g_npu_lut_builds = 0;

void npu_binary_prewarm(NpuBinOp op, const tflite::ArithmeticParams& p) {
#ifndef NPU_DISABLE_EWISE
  ensure_copy_lut();
  NpuEwise e;
  set_op(op, p, &e);  // builds the LUT if the op can use the NPU
#else
  (void)op; (void)p;
#endif
}

bool npu_binary_supported(NpuBinOp op, const tflite::ArithmeticParams& p) {
  NpuEwise e;
  return set_op(op, p, &e);
}

bool npu_binary_rows_int8(NpuBinOp op, const tflite::ArithmeticParams& p, const int8_t* in1,
                          bool in1_col, const int8_t* in2, size_t in2_len,
                          const uintptr_t* in2_rows, int rows, int cols, int8_t* out) {
  if (rows < 1 || rows > NPU_EW_MAX_TABLE_ROWS || cols < 1 || cols > NPU_EW_MAX_COLS)
    return false;
  NpuEwise e;
  if (!set_op(op, p, &e)) return false;
  e.a = in1; e.a_stride = in1_col ? 1 : cols; e.a_bcast = in1_col;
  e.a_const = npu_is_model_const(in1);
  e.b = in2; e.b_stride = 0; e.b_bcast = false; e.b_const = npu_is_model_const(in2);
  e.b_rows = in2_rows; e.b_len = in2_len;
  e.y = out; e.y_stride = cols;
  e.rows = rows; e.cols = cols;
  npu_ewise(e);
  ++g_npu_ew_calls;
  return true;
}

bool npu_binary_row_sums_int8(NpuBinOp op, const tflite::ArithmeticParams& p,
                              const int8_t* in1, const int8_t* in2_col, int rows, int cols,
                              int32_t* sums) {
  if (rows < 1 || rows > NPU_EW_MAX_ROWS || cols < 1 || cols > NPU_EW_MAX_COLS) return false;
  NpuEwise e;
  if (!set_op(op, p, &e)) return false;
  e.a = in1; e.a_stride = cols; e.a_bcast = false; e.a_const = npu_is_model_const(in1);
  e.b = in2_col; e.b_stride = 1; e.b_bcast = true; e.b_const = npu_is_model_const(in2_col);
  e.y = nullptr; e.y_stride = cols; e.no_y = true;
  e.row_sums = sums;
  e.rows = rows; e.cols = cols;
  npu_ewise(e);
  ++g_npu_ew_calls;
  return true;
}

static bool npu_binary_int8_impl(NpuBinOp op, const tflite::ArithmeticParams& p,
                                 const tflite::RuntimeShape& shape1, const int8_t* in1,
                                 const tflite::RuntimeShape& shape2, const int8_t* in2,
                                 const tflite::RuntimeShape& out_shape, int8_t* out,
                                 int32_t* sums);

bool npu_binary_int8(NpuBinOp op, const tflite::ArithmeticParams& p,
                     const tflite::RuntimeShape& shape1, const int8_t* in1,
                     const tflite::RuntimeShape& shape2, const int8_t* in2,
                     const tflite::RuntimeShape& out_shape, int8_t* out) {
  const bool ok =
      npu_binary_int8_impl(op, p, shape1, in1, shape2, in2, out_shape, out, nullptr);
  if (ok) ++g_npu_ew_calls; else ++g_npu_ew_fallbacks;
#ifdef HOST_SIM
  if (!ok) fprintf(stderr, "npu_binary_int8: fallback op=%d\n", (int)op);
#endif
  return ok;
}

bool npu_binary_int8_row_sums(NpuBinOp op, const tflite::ArithmeticParams& p,
                              const tflite::RuntimeShape& shape1, const int8_t* in1,
                              const tflite::RuntimeShape& shape2, const int8_t* in2,
                              const tflite::RuntimeShape& out_shape, int8_t* out,
                              int32_t* sums) {
  const bool ok = npu_binary_int8_impl(op, p, shape1, in1, shape2, in2, out_shape, out, sums);
  if (ok) ++g_npu_ew_calls; else ++g_npu_ew_fallbacks;
  return ok;
}

// Shape folding for npu_binary_int8(): the three outer dimensions become rows
// with one stride per input. Fills e's strides, broadcast flags and cols;
// *rows = number of output rows (0 = empty tensor). False = not supported.
static bool fold_shapes(const tflite::RuntimeShape& shape1, const tflite::RuntimeShape& shape2,
                        const tflite::RuntimeShape& out_shape, bool sums, NpuEwise* e,
                        int* rows_out) {
  if (shape1.DimensionsCount() > 4 || shape2.DimensionsCount() > 4 ||
      out_shape.DimensionsCount() > 4)
    return false;

  const tflite::RuntimeShape s1 = tflite::RuntimeShape::ExtendedShape(4, shape1);
  const tflite::RuntimeShape s2 = tflite::RuntimeShape::ExtendedShape(4, shape2);
  const tflite::RuntimeShape so = tflite::RuntimeShape::ExtendedShape(4, out_shape);
  int o[4], st1[4], st2[4];
  int c1 = 1, c2 = 1;
  for (int i = 3; i >= 0; --i) {
    o[i] = so.Dims(i);
    const int d1 = s1.Dims(i), d2 = s2.Dims(i);
    if ((d1 != o[i] && d1 != 1) || (d2 != o[i] && d2 != 1)) return false;
    st1[i] = (d1 == 1) ? 0 : c1;
    st2[i] = (d2 == 1) ? 0 : c2;
    c1 *= d1;
    c2 *= d2;
  }
  const int cols = o[3];
  if (cols < 1 || cols > NPU_EW_MAX_COLS) return false;
  if (sums && cols < NPU_EW_MIN_COLS_SUMS_AND_Y) return false;
  int rows = 1, rs1 = 0, rs2 = 0;
  for (int i = 2; i >= 0; --i) {
    if (o[i] == 1) continue;
    if (rows == 1) {
      rs1 = st1[i]; rs2 = st2[i]; rows = o[i];
    } else if (st1[i] == rs1 * rows && st2[i] == rs2 * rows) {
      rows *= o[i];
    } else {
      return false;
    }
  }
  e->a_stride = rs1; e->a_bcast = (st1[3] == 0);
  e->b_stride = rs2; e->b_bcast = (st2[3] == 0);
  e->y_stride = cols;
  e->cols = cols;
  *rows_out = rows;
  return true;
}

// sums == nullptr: plain op. Otherwise also sums[r] = sum of output row r
// (rows of the last dimension), written by the NPU next to Y.
static bool npu_binary_int8_impl(NpuBinOp op, const tflite::ArithmeticParams& p,
                                 const tflite::RuntimeShape& shape1, const int8_t* in1,
                                 const tflite::RuntimeShape& shape2, const int8_t* in2,
                                 const tflite::RuntimeShape& out_shape, int8_t* out,
                                 int32_t* sums) {
  NpuEwise e;
  int rows;
  if (!fold_shapes(shape1, shape2, out_shape, sums != nullptr, &e, &rows)) return false;
  if (rows < 1) return true;  // empty tensor
  if (!set_op(op, p, &e)) return false;
  const uint32_t rs1 = e.a_stride, rs2 = e.b_stride;
  e.a_const = npu_is_model_const(in1);
  e.b_const = npu_is_model_const(in2);
  for (int r0 = 0; r0 < rows; r0 += NPU_EW_MAX_ROWS) {
    const int n = (rows - r0) < NPU_EW_MAX_ROWS ? (rows - r0) : NPU_EW_MAX_ROWS;
    NpuEwise c = e;
    c.a = in1 + (size_t)r0 * rs1;
    c.b = in2 + (size_t)r0 * rs2;
    c.y = out + (size_t)r0 * e.cols;
    c.row_sums = sums ? sums + r0 : nullptr;
    c.rows = n;
    npu_ewise(c);
  }
  return true;
}

bool npu_binary_setup(NpuBinOp op, const tflite::ArithmeticParams& p, NpuEwise* e) {
  return set_op(op, p, e);
}

bool npu_binary_plan(NpuBinOp op, const tflite::ArithmeticParams& p,
                     const tflite::RuntimeShape& shape1, const tflite::RuntimeShape& shape2,
                     const tflite::RuntimeShape& out_shape, bool sums, NpuEwise* e) {
  int rows;
  if (!fold_shapes(shape1, shape2, out_shape, sums, e, &rows)) return false;
  if (rows < 1 || rows > NPU_EW_MAX_ROWS) return false;
  e->rows = rows;
  return set_op(op, p, e);
}

void npu_ewise_counted(const NpuEwise& e) {
  npu_ewise(e);
  ++g_npu_ew_calls;
}

// ---------------------------------------------------------------------------
// Large byte copies through the elementwise engine: LA = identity, B = a
// broadcast zero, and MBQM(x, 2^30, 1) == x for every int8 x. The NPU moves
// data in AXI bursts, which beats the CPU's line-by-line cache misses.
// ---------------------------------------------------------------------------
void npu_copy_bytes(void* dst, const void* src, size_t n) {
#ifndef NPU_DISABLE_EWISE
  const int kCols = NPU_EW_MAX_COLS;
  const size_t rows = n / kCols;
  if (n >= 8192 && rows <= NPU_EW_MAX_ROWS) {  // larger copies: memcpy below
    ensure_copy_lut();
    NpuEwise e;
    e.a = (const int8_t*)src; e.a_stride = kCols; e.a_bcast = false;
    e.a_const = npu_is_model_const(src);
    e.b = g_zero_byte; e.b_stride = 0; e.b_bcast = true; e.b_const = true;
    e.y = (int8_t*)dst; e.y_stride = kCols;
    e.rows = (int)rows; e.cols = kCols;
    e.mode = NPU_EW_MODE_ADD;
    e.lut = g_copy_lut;
    e.mult = 1 << 30; e.shift = 1; e.zp = 0; e.act_min = -128; e.act_max = 127;
    npu_ewise(e);
    const size_t done = rows * kCols;
    memcpy((uint8_t*)dst + done, (const uint8_t*)src + done, n - done);
    npu_cache_clean((uint8_t*)dst + done, n - done);  // keep the node CPU-store free
    return;
  }
#endif
  memcpy(dst, src, n);
}

// ---------------------------------------------------------------------------
// GATHER of whole rows from a constant table. Up to NPU_EW_MAX_TABLE_ROWS rows
// go in one elementwise launch: B reads row i at table + ids[i] * row_len
// through the B row table, A is a broadcast zero byte, LA = 0 and LB is the
// identity, so y = MBQM(0 + b, 2^30, 1) = b. Larger gathers use one identity
// copy per row (the first launch loads the copy LUT, the others keep it).
// ---------------------------------------------------------------------------
namespace {
alignas(32) uintptr_t g_gather_rows[NPU_EW_MAX_TABLE_ROWS];
}  // namespace

bool npu_gather_rows_int8(const int8_t* table, int num_rows, int row_len,
                          const int32_t* ids, int n, int8_t* out) {
#ifdef NPU_DISABLE_EWISE
  return false;
#else
  if (n < 1 || row_len < 1 || row_len > NPU_EW_MAX_COLS) return false;
  if (!npu_is_model_const(table)) return false;  // rows could have dirty lines
  for (int i = 0; i < n; ++i)
    if (ids[i] < 0 || ids[i] >= num_rows) return false;  // leave it to the stock code

  ensure_copy_lut();
  NpuEwise e;
  e.b_stride = 0; e.b_bcast = false; e.b_const = true;
  e.y_stride = row_len;
  e.mult = 1 << 30; e.shift = 1; e.zp = 0; e.act_min = -128; e.act_max = 127;
  e.mode = NPU_EW_MODE_ADD;
  if (n <= NPU_EW_MAX_TABLE_ROWS) {
    for (int i = 0; i < n; ++i) g_gather_rows[i] = (uintptr_t)(table + (size_t)ids[i] * row_len);
    npu_note_cpu_write(g_gather_rows, sizeof(uintptr_t) * n);  // drop stale clean records
    e.a = g_zero_byte; e.a_stride = 0; e.a_bcast = true; e.a_const = true;
    e.b = table; e.b_rows = g_gather_rows; e.b_len = (size_t)num_rows * row_len;
    e.y = out;
    e.rows = n; e.cols = row_len;
    e.lut = g_gather_lut;
    npu_ewise(e);  // cleans the row table, prepares the output
    return true;
  }

  const size_t total = (size_t)n * row_len;
  uint64_t t0 = perf_get_mcycle64();
  const bool inval_after = npu_prepare_output(out, total, true);
  g_npu_cache_cycles += perf_get_mcycle64() - t0;

  e.a_stride = row_len; e.a_bcast = false; e.a_const = true;
  e.b = g_zero_byte; e.b_bcast = true;
  e.rows = 1; e.cols = row_len;
  e.lut = g_copy_lut;
  for (int i = 0; i < n; ++i) {
    e.a = table + (size_t)ids[i] * row_len;
    e.y = out + (size_t)i * row_len;
    e.mode = NPU_EW_MODE_ADD | (i > 0 ? NPU_EW_KEEP_LUT : 0u);
    npu_ewise_launch(e);
  }
  npu_finish_output(out, total, inval_after);
  return true;
#endif
}

// ---------------------------------------------------------------------------
// Transpose that keeps the innermost axis: a set of strided 2-D copies on the
// NPU (identity elementwise op). The output dimension with the largest extent
// becomes the row loop inside the NPU; the others are iterated here.
// ---------------------------------------------------------------------------
bool npu_transpose_rows_int8(const int* perm, int n, const int* in_dims,
                             const int8_t* in, int8_t* out) {
#ifdef NPU_DISABLE_EWISE
  return false;
#else
  if (n < 2 || n > 6 || perm[n - 1] != n - 1) return false;
  int in_stride[6], total = 1;
  for (int i = n - 1; i >= 0; --i) { in_stride[i] = total; total *= in_dims[i]; }
  const int cols = in_dims[n - 1];
  if (total < 8192 || cols < 16 || cols > NPU_EW_MAX_COLS) return false;
  int odim[6], src_st[6], dst_st[6];
  int s = cols;
  for (int i = n - 2; i >= 0; --i) {
    odim[i] = in_dims[perm[i]];
    src_st[i] = in_stride[perm[i]];
    dst_st[i] = s;
    s *= odim[i];
  }
  int rdim = 0;
  for (int i = 1; i < n - 1; ++i) if (odim[i] > odim[rdim]) rdim = i;
  if (odim[rdim] > NPU_EW_MAX_ROWS) return false;

  ensure_copy_lut();
  uint64_t t0 = perf_get_mcycle64();
  if (!npu_is_model_const(in)) npu_prepare_input(in, total);
  const bool inval_after = npu_prepare_output(out, total, true);
  g_npu_cache_cycles += perf_get_mcycle64() - t0;

  NpuEwise e;
  e.a_bcast = false; e.a_const = true;
  e.b = g_zero_byte; e.b_stride = 0; e.b_bcast = true; e.b_const = true;
  e.rows = odim[rdim]; e.cols = cols;
  e.a_stride = src_st[rdim]; e.y_stride = dst_st[rdim];
  e.mode = NPU_EW_MODE_ADD; e.lut = g_copy_lut;
  e.mult = 1 << 30; e.shift = 1; e.zp = 0; e.act_min = -128; e.act_max = 127;
  int idx[6] = {0, 0, 0, 0, 0, 0};
  while (true) {
    int so = 0, dof = 0;
    for (int i = 0; i < n - 1; ++i) if (i != rdim) { so += idx[i] * src_st[i]; dof += idx[i] * dst_st[i]; }
    e.a = in + so;
    e.y = out + dof;
    npu_ewise_launch(e);
    int i = n - 2;
    for (; i >= 0; --i) {
      if (i == rdim) continue;
      if (++idx[i] < odim[i]) break;
      idx[i] = 0;
    }
    if (i < 0) break;
  }
  npu_finish_output(out, total, inval_after);
  return true;
#endif
}