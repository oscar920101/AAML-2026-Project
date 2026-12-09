// =============================================================================
// npu_tflm.h -- glue between TFLM int8 kernels and the NPU elementwise engine
// =============================================================================
#ifndef PLATFORM_SW_PROJECT_NPU_TFLM_H_
#define PLATFORM_SW_PROJECT_NPU_TFLM_H_

#include <stddef.h>
#include <stdint.h>

#include "tensorflow/lite/kernels/internal/types.h"

enum NpuBinOp { NPU_BIN_ADD = 0, NPU_BIN_SUB = 1, NPU_BIN_MUL = 2, NPU_BIN_SQD = 3 };

// Runs an int8 ADD / SUB / MUL / SQUARED_DIFFERENCE (with 4-D broadcasting)
// on the NPU, bit-exact with the TFLM reference kernels.
// Returns false (and does nothing) if the case is not supported; the caller
// then falls back to the reference implementation.
bool npu_binary_int8(NpuBinOp op, const tflite::ArithmeticParams& p,
                     const tflite::RuntimeShape& shape1, const int8_t* in1,
                     const tflite::RuntimeShape& shape2, const int8_t* in2,
                     const tflite::RuntimeShape& out_shape, int8_t* out);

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
