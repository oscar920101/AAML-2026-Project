// =============================================================================
// npu_tflm.h -- glue between TFLM int8 kernels and the NPU elementwise engine
// =============================================================================
#ifndef PLATFORM_SW_PROJECT_NPU_TFLM_H_
#define PLATFORM_SW_PROJECT_NPU_TFLM_H_

#include <stddef.h>
#include <stdint.h>

#include "tensorflow/lite/kernels/internal/types.h"

enum NpuBinOp { NPU_BIN_ADD = 0, NPU_BIN_SUB = 1, NPU_BIN_MUL = 2, NPU_BIN_SQD = 3 };

struct NpuEwise;  // npu.h

// Runs an int8 ADD / SUB / MUL / SQUARED_DIFFERENCE (with 4-D broadcasting)
// on the NPU, bit-exact with the TFLM reference kernels.
// Returns false (and does nothing) if the case is not supported; the caller
// then falls back to the reference implementation.
bool npu_binary_int8(NpuBinOp op, const tflite::ArithmeticParams& p,
                     const tflite::RuntimeShape& shape1, const int8_t* in1,
                     const tflite::RuntimeShape& shape2, const int8_t* in2,
                     const tflite::RuntimeShape& out_shape, int8_t* out);

// npu_binary_int8() that also writes sums[r] = the sum of output row r (the
// int8 results, rows = all but the last dimension). Needs a last dimension of
// at least NPU_EW_MIN_COLS_SUMS_AND_Y; false = not supported (nothing done).
bool npu_binary_int8_row_sums(NpuBinOp op, const tflite::ArithmeticParams& p,
                              const tflite::RuntimeShape& shape1, const int8_t* in1,
                              const tflite::RuntimeShape& shape2, const int8_t* in2,
                              const tflite::RuntimeShape& out_shape, int8_t* out,
                              int32_t* sums);

// True if npu_binary_rows_int8() can run an op with these parameters (the
// NPU path exists; npu_binary_int8() additionally checks the shapes).
bool npu_binary_supported(NpuBinOp op, const tflite::ArithmeticParams& p);

// [rows, cols] int8 binary op whose second input is given per row: row r of
// in2 is the cols bytes at in2_rows[r] (rows <= NPU_EW_MAX_TABLE_ROWS). Those
// rows lie in [in2, in2 + in2_len); in2_rows itself is plain memory the
// caller has written. in1 is [rows, cols], or one value per row if in1_col.
// Same arithmetic as npu_binary_int8(); false = not supported (nothing done).
bool npu_binary_rows_int8(NpuBinOp op, const tflite::ArithmeticParams& p, const int8_t* in1,
                          bool in1_col, const int8_t* in2, size_t in2_len,
                          const uintptr_t* in2_rows, int rows, int cols, int8_t* out);

// Row sums of a [rows, cols] int8 binary op whose second input is one value
// per row (in2_col[r]): sums[r] = sum_c op(in1[r*cols + c], in2_col[r]), the
// int8 results of npu_binary_int8(). The results themselves are not stored.
// False = not supported (nothing done).
bool npu_binary_row_sums_int8(NpuBinOp op, const tflite::ArithmeticParams& p,
                              const int8_t* in1, const int8_t* in2_col, int rows, int cols,
                              int32_t* sums);

// For kernels that set a launch up once in Prepare and only fill in the
// pointers in Eval (then call npu_ewise_counted()):
// npu_binary_setup() fills the op-dependent part of *e (mode, LUT, output
// requantization) exactly as npu_binary_int8() would; false = no NPU path.
bool npu_binary_setup(NpuBinOp op, const tflite::ArithmeticParams& p, NpuEwise* e);
// npu_binary_plan() also does npu_binary_int8()'s shape folding: strides,
// broadcast flags, rows and cols (with_sums: as npu_binary_int8_row_sums()).
// False unless the op is a single NPU launch. a, b, y, a_const, b_const and
// row_sums are left to the caller.
bool npu_binary_plan(NpuBinOp op, const tflite::ArithmeticParams& p,
                     const tflite::RuntimeShape& shape1, const tflite::RuntimeShape& shape2,
                     const tflite::RuntimeShape& out_shape, bool with_sums, NpuEwise* e);
// npu_ewise() plus the call statistics below.
void npu_ewise_counted(const NpuEwise& e);

// Called from the kernels' Prepare: builds and caches the LUTs that an int8
// binary op with these parameters will use (and the shared copy LUT), so
// that this work is not done during the first Invoke. Optional: Eval builds
// any missing LUT itself.
void npu_binary_prewarm(NpuBinOp op, const tflite::ArithmeticParams& p);

// memcpy replacement for large tensor copies (uses the NPU when n >= 8 KB)
void npu_copy_bytes(void* dst, const void* src, size_t n);

// out[i] = table[ids[i]] for rows of row_len bytes from a constant [num_rows,
// row_len] table, on the NPU; false = not handled (no output written)
bool npu_gather_rows_int8(const int8_t* table, int num_rows, int row_len,
                          const int32_t* ids, int n, int8_t* out);

// transpose keeping the last axis (perm[n-1] == n-1) on the NPU; false = not handled
bool npu_transpose_rows_int8(const int* perm, int n, const int* in_dims,
                             const int8_t* in, int8_t* out);

// statistics (calls offloaded / calls that fell back to the reference kernel)
extern uint32_t g_npu_ew_calls, g_npu_ew_fallbacks;
// number of LUTs built so far (binary-op, copy, softmax and row-sum tables)
extern uint32_t g_npu_lut_builds;

#endif  // PLATFORM_SW_PROJECT_NPU_TFLM_H_
