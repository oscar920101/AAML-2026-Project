// =============================================================================
// npu_tflm.h -- glue between TFLM kernels and the NPU's row copy
// =============================================================================
#ifndef PLATFORM_SW_PROJECT_NPU_TFLM_H_
#define PLATFORM_SW_PROJECT_NPU_TFLM_H_

#include <stddef.h>
#include <stdint.h>

// out[i] = table[ids[i]] for rows of row_len bytes from a constant [num_rows,
// row_len] table, on the NPU; false = not handled (no output written)
bool npu_gather_rows_int8(const int8_t* table, int num_rows, int row_len,
                          const int32_t* ids, int n, int8_t* out);

// statistics: LayerNorm engine launches, LayerNorms that ran on the CPU
extern uint32_t g_npu_ln_calls, g_npu_ln_fallbacks;
// number of LUTs built so far (softmax and row-sum tables)
extern uint32_t g_npu_lut_builds;

#endif  // PLATFORM_SW_PROJECT_NPU_TFLM_H_
