// TFLM's QuantizeMultiplier / MultiplyByQuantizedMultiplier (same rounding),
// used by the passes only to pick candidates. The kernels repeat every such
// check in Prepare with TFLM's own code.
#ifndef TOOLS_MODEL_REWRITE_TFLM_MATH_H_
#define TOOLS_MODEL_REWRITE_TFLM_MATH_H_

#include <climits>
#include <cmath>
#include <cstdint>

namespace rewrite {

inline void QuantizeMultiplier(double d, int32_t* qm, int* shift) {
  if (d == 0.0) { *qm = 0; *shift = 0; return; }
  const double q = std::frexp(d, shift);
  int64_t qf = (int64_t)std::round(q * (1ll << 31));
  if (qf == (1ll << 31)) { qf /= 2; ++*shift; }
  if (*shift < -31) { *shift = 0; qf = 0; }
  *qm = (int32_t)qf;
}

// gemmlowp SaturatingRoundingDoublingHighMul
inline int32_t Srdhm(int32_t a, int32_t b) {
  if (a == b && a == INT32_MIN) return INT32_MAX;
  const int64_t ab = (int64_t)a * b;
  const int32_t nudge = ab >= 0 ? (1 << 30) : (1 - (1 << 30));
  return (int32_t)((ab + nudge) / (1ll << 31));
}

// gemmlowp RoundingDivideByPOT
inline int32_t Rdbpot(int32_t x, int e) {
  const int32_t mask = (int32_t)((1ll << e) - 1);
  const int32_t rem = x & mask;
  const int32_t thr = (mask >> 1) + (x < 0 ? 1 : 0);
  return (x >> e) + (rem > thr ? 1 : 0);
}

inline int32_t MultiplyByQuantizedMultiplier(int32_t x, int32_t qm, int shift) {
  const int ls = shift > 0 ? shift : 0, rs = shift > 0 ? 0 : -shift;
  return Rdbpot(Srdhm(x * (1 << ls), qm), rs);
}

}  // namespace rewrite

#endif  // TOOLS_MODEL_REWRITE_TFLM_MATH_H_
