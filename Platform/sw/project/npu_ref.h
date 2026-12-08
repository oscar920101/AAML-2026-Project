// Bit-exact integer helpers shared by the NPU C model and software kernels.
// They reproduce gemmlowp / TFLM (non TFLITE_SINGLE_ROUNDING) semantics.
#ifndef PLATFORM_SW_PROJECT_NPU_REF_H_
#define PLATFORM_SW_PROJECT_NPU_REF_H_

#include <stdint.h>

static inline int32_t npu_srdhm(int32_t a, int32_t b) {
  if (a == b && a == INT32_MIN) return INT32_MAX;
  int64_t ab = (int64_t)a * (int64_t)b;
  int32_t nudge = ab >= 0 ? (1 << 30) : (1 - (1 << 30));
  return (int32_t)((ab + nudge) / (1ll << 31));
}

static inline int32_t npu_rdbpot(int32_t x, int e) {
  const int32_t mask = (int32_t)((1ll << e) - 1);
  const int32_t rem = x & mask;
  const int32_t thr = (mask >> 1) + (x < 0 ? 1 : 0);
  return (x >> e) + (rem > thr ? 1 : 0);
}

// TFLM MultiplyByQuantizedMultiplier(int32 x, int32 m, int shift)
static inline int32_t npu_mbqm(int32_t x, int32_t m, int shift) {
  const int ls = shift > 0 ? shift : 0;
  const int rs = shift > 0 ? 0 : -shift;
  return npu_rdbpot(npu_srdhm((int32_t)((uint32_t)x << ls), m), rs);
}

#endif  // PLATFORM_SW_PROJECT_NPU_REF_H_
