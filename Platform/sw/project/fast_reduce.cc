#include "fast_reduce.h"

#include <stddef.h>
#include <string.h>

#include "tensorflow/lite/kernels/internal/cppmath.h"
#ifdef HOST_SIM
#include <stdio.h>
#include <stdlib.h>
#endif

#include "npu.h"
#include "npu_tflm.h"

// Sum of a row of signed bytes, 4 bytes per load. Each byte is biased by 128
// (x ^ 0x80) so it becomes unsigned; two 16-bit lanes per 32-bit accumulator
// collect them. A lane holds at most 255 * 256 before it must be flushed.
static int32_t row_sum(const int8_t* p, int n) {
  int32_t s = 0;
  while (n > 0 && ((uintptr_t)p & 3)) { s += *p++; --n; }
  int words = n >> 2;
  while (words > 0) {
    const int chunk = words < 256 ? words : 256;
    uint32_t even = 0, odd = 0;
    const uint32_t* w = (const uint32_t*)p;
    for (int i = 0; i < chunk; ++i) {
      const uint32_t v = w[i] ^ 0x80808080u;
      even += v & 0x00FF00FFu;
      odd += (v >> 8) & 0x00FF00FFu;
    }
    s += (int32_t)((even & 0xFFFF) + (even >> 16) + (odd & 0xFFFF) + (odd >> 16)) -
         128 * 4 * chunk;
    p += 4 * chunk;
    words -= chunk;
  }
  for (int i = 0; i < (n & 3); ++i) s += p[i];
  return s;
}

#ifndef NPU_DISABLE_ROWOP
// ROWOP table for plain sums: S[i] = (int8_t)i (E unused)
static int32_t g_sum_lut[512];
static bool g_sum_lut_ready = false;
#endif

void fast_row_sums_prewarm() {
#ifndef NPU_DISABLE_ROWOP
  if (g_sum_lut_ready) return;
  for (int i = 0; i < 256; ++i) g_sum_lut[256 + i] = (int8_t)i;
  npu_cache_clean(g_sum_lut, sizeof(g_sum_lut));
  g_sum_lut_ready = true;
  ++g_npu_lut_builds;
#endif
}

void fast_row_sums_int8(const int8_t* in, int rows, int inner, int32_t* sums) {
#ifndef NPU_DISABLE_ROWOP
  if (inner >= 1 && inner <= NPU_RO_MAX_COLS) {
    fast_row_sums_prewarm();
    while (rows > 0) {
      const int n = rows < NPU_RO_MAX_ROWS ? rows : NPU_RO_MAX_ROWS;
      NpuRowop r = {};
      r.x = in; r.x_stride = (uint32_t)inner; r.x_const = false;
      r.y = sums; r.y_stride = 4;
      r.rows = n; r.cols = inner;
      r.mode = NPU_RO_ROWSUM;
      r.lut = g_sum_lut;
      npu_rowop(r);
      rows -= n;
      in += (size_t)n * inner;
      sums += n;
    }
    // the caller finishes the op on the CPU (stores into tensor memory)
    g_npu_node_npu_only = false;
    return;
  }
#endif
  for (int r = 0; r < rows; ++r) sums[r] = row_sum(in + (size_t)r * inner, inner);
}

// ---------------------------------------------------------------------------
// MEAN tail
// ---------------------------------------------------------------------------
// the reference expression (reduce_common.cc), evaluated in float
static int8_t mean_tail_ref(int32_t sum, int inner, float scale, float bias, int32_t zp) {
  const float float_mean = static_cast<float>(sum) / static_cast<float>(inner);
  float result = tflite::TfLiteRound(float_mean * scale + bias) + zp;
  result = result < 127.0f ? result : 127.0f;
  result = result > -128.0f ? result : -128.0f;
  return static_cast<int8_t>(result);
}

// x = mant * 2^exp2 exactly; false for 0 / denormal / inf / nan
static bool float_parts(float x, int64_t* mant, int* exp2) {
  uint32_t b;
  memcpy(&b, &x, 4);
  const int e = (b >> 23) & 0xFF;
  if (e == 0 || e == 0xFF) return false;
  const int64_t m = (int64_t)((b & 0x7FFFFF) | 0x800000);
  *mant = (b >> 31) ? -m : m;
  *exp2 = e - 127 - 23;
  return true;
}

// round(x * 2^32) for x = mant * 2^exp2, if it fits comfortably in 64 bits
static bool to_q32(int64_t mant, int exp2, int64_t* q) {
  const int sh = 32 + exp2;
  if (sh < 0 || sh > 38) return false;
  *q = mant * ((int64_t)1 << sh);
  return true;
}

void fast_mean_tail_int8(const int32_t* sums, int rows, int inner, float scale,
                         float bias, int32_t zp, int8_t* out) {
  // A = scale / inner and B = bias in Q32 (A truncated: error < 1 unit)
  int64_t sm, bm = 0, A = 0, B = 0;
  int se, be = 0;
  bool ok = inner > 0 && float_parts(scale, &sm, &se);
  if (ok && bias != 0.0f) ok = float_parts(bias, &bm, &be) && to_q32(bm, be, &B);
  int64_t S = 0;
  if (ok) ok = to_q32(sm, se, &S);
  if (ok) A = S / inner;
  // Float error bound: three roundings, each <= 2^-24 relative, of values no
  // larger than 128*|scale| + |bias|, so < 2^-22 * M. Use twice that, plus
  // 2^17 units for the truncation of A (|sum| <= 2^18).
  const int64_t absA = A < 0 ? -A : A, absB = B < 0 ? -B : B;
  const int64_t M = 128 * (int64_t)inner * absA + absB;
  const int64_t margin = (M >> 21) + ((int64_t)1 << 17);
  if (margin >= ((int64_t)1 << 30)) ok = false;

  for (int r = 0; r < rows; ++r) {
    int8_t v;
    bool exact = !ok;
    if (ok) {
      const int64_t y = (int64_t)sums[r] * A + B + ((int64_t)1 << 31);  // + 0.5
      const uint32_t frac = (uint32_t)y;
      if (frac < margin || frac > 0xFFFFFFFFu - (uint32_t)margin) {
        exact = true;  // close to a rounding boundary
      } else {
        int64_t k = (y >> 32) + zp;
        k = k > 127 ? 127 : (k < -128 ? -128 : k);
        v = (int8_t)k;
#ifdef HOST_SIM
        if (v != mean_tail_ref(sums[r], inner, scale, bias, zp)) {
          fprintf(stderr, "fast_mean_tail mismatch: sum=%d\n", (int)sums[r]);
          abort();
        }
#endif
      }
    }
    if (exact) v = mean_tail_ref(sums[r], inner, scale, bias, zp);
    out[r] = v;
  }
}
