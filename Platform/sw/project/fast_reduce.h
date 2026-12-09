// =============================================================================
// fast_reduce.h -- int8 MEAN over the last axis: NPU row sums + table tail
// =============================================================================
#ifndef PLATFORM_SW_PROJECT_FAST_REDUCE_H_
#define PLATFORM_SW_PROJECT_FAST_REDUCE_H_

#include <stdint.h>

// Called from MEAN Prepare: builds the row-sum table ahead of Invoke.
void fast_row_sums_prewarm();

// sums[r] = sum_{c < inner} in[r*inner + c]   (signed int8 values)
void fast_row_sums_int8(const int8_t* in, int rows, int inner, int32_t* sums);

// TFLM's int8 MEAN tail (reference/reduce.h, QuantizedMeanOrSumExtraArgs):
//   out = clamp(round((float)sum / (float)inner * scale + bias) + zp, -128, 127)
// Every step is monotone, so for scale > 0 the output is a non-decreasing step
// function of the row sum and is fully described by where it steps up:
//   table[k] = smallest sum whose output is >= k - 128   (table[0] = INT32_MIN,
//              INT32_MAX if no row sum reaches that output)
// The table is found in Prepare by evaluating the reference expression itself,
// so lookups are bit-exact by construction.
constexpr int kMeanTailTableSize = 256;

// Fills table[kMeanTailTableSize]. Returns false (table unusable) unless
// scale > 0 and inner > 0.
bool fast_mean_tail_table(int inner, float scale, float bias, int32_t zp,
                          int32_t* table);

// out[r] = MEAN tail of sums[r], by binary search in a table from above.
void fast_mean_tail_lookup(const int32_t* sums, int rows, const int32_t* table,
                           int8_t* out);

// Same result without a table: the reference expression, row by row.
void fast_mean_tail_ref(const int32_t* sums, int rows, int inner, float scale,
                        float bias, int32_t zp, int8_t* out);

#endif  // PLATFORM_SW_PROJECT_FAST_REDUCE_H_
