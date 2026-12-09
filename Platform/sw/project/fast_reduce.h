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
// function of the row sum and is fully described by where it steps up. The
// table is found in Prepare by evaluating the reference expression itself, so
// lookups are bit-exact by construction.
constexpr int kMeanTailSteps = 256;
constexpr int kMeanTailMaxDirect = 2048;

struct MeanTailTable {
  // steps[k] = smallest row sum whose output is >= k - 128 (steps[0] =
  // INT32_MIN; INT32_MAX if no row sum reaches that output)
  int32_t steps[kMeanTailSteps];
  // When all steps lie within kMeanTailMaxDirect consecutive sums (large
  // scales, as in this model): direct[s - lo] is the output for lo <= s <= hi,
  // and a sum outside [lo, hi] has the output of the nearer end. Otherwise
  // direct_len = 0 and lookups binary-search steps[].
  int32_t lo, hi, direct_len;
  int8_t direct[kMeanTailMaxDirect];
};

// Fills *t. Returns false (table unusable) unless scale > 0 and inner > 0.
bool fast_mean_tail_build(int inner, float scale, float bias, int32_t zp,
                          MeanTailTable* t);

// out[r] = MEAN tail of sums[r], from a table built above.
void fast_mean_tail_lookup(const int32_t* sums, int rows, const MeanTailTable& t,
                           int8_t* out);

// Same result without a table: the reference expression, row by row.
void fast_mean_tail_ref(const int32_t* sums, int rows, int inner, float scale,
                        float bias, int32_t zp, int8_t* out);

#endif  // PLATFORM_SW_PROJECT_FAST_REDUCE_H_
