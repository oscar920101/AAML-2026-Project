// =============================================================================
// fast_softmax.h -- bit-exact fast path for TFLM int8 -> int8 SOFTMAX
//
// The reference kernel evaluates gemmlowp exp_on_negative_values() twice per
// element. With int8 input, x - max takes only 256 values, so exp() and its
// rescaled accumulation term are tabulated once per (beta multiplier, shift,
// diff_min). Per element we are then left with a table lookup, one 32x32 high
// multiply and a rounding shift -- the same integer operations as the
// reference, in the same order, so the result is identical.
// =============================================================================
#ifndef PLATFORM_SW_PROJECT_FAST_SOFTMAX_H_
#define PLATFORM_SW_PROJECT_FAST_SOFTMAX_H_

#include <stdint.h>

#include "tensorflow/lite/kernels/internal/types.h"

// Called from SOFTMAX Prepare: builds the tables for these parameters ahead
// of the first Invoke (optional; fast_softmax_int8 builds missing ones).
void fast_softmax_prewarm(const tflite::SoftmaxParams& params);

// The NPU ROWOP table for these parameters (E = dst[0..255], S = dst[256..511]),
// the same values fast_softmax_int8 uses; for kernels that extend the table.
void fast_softmax_copy_tables(const tflite::SoftmaxParams& params, int32_t* dst);

// outer rows of 'depth' elements each, int8 in and out
void fast_softmax_int8(const tflite::SoftmaxParams& params, int outer, int depth,
                       const int8_t* in, int8_t* out);

#endif  // PLATFORM_SW_PROJECT_FAST_SOFTMAX_H_
