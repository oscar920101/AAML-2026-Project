// =============================================================================
// fast_reduce.h -- fast row sums for int8 MEAN over the last axis
// =============================================================================
#ifndef PLATFORM_SW_PROJECT_FAST_REDUCE_H_
#define PLATFORM_SW_PROJECT_FAST_REDUCE_H_

#include <stdint.h>

// Called from MEAN Prepare: builds the row-sum table ahead of Invoke.
void fast_row_sums_prewarm();

// sums[r] = sum_{c < inner} in[r*inner + c]   (signed int8 values)
void fast_row_sums_int8(const int8_t* in, int rows, int inner, int32_t* sums);

// TFLM's int8 MEAN tail, bit-exact:
//   out[r] = clamp(round((float)sums[r] / (float)inner * scale + bias) + zp)
// Uses 64-bit fixed point and only evaluates the float expression for rows
// whose value lies within a proven error bound of a rounding boundary.
void fast_mean_tail_int8(const int32_t* sums, int rows, int inner, float scale,
                         float bias, int32_t zp, int8_t* out);

#endif  // PLATFORM_SW_PROJECT_FAST_REDUCE_H_
