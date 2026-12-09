#include "fast_reduce.h"

#include <stddef.h>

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
// the reference expression (reference/reduce.h), evaluated in float
static int8_t mean_tail_ref(int32_t sum, int inner, float scale, float bias, int32_t zp) {
  const float float_mean = static_cast<float>(sum) / static_cast<float>(inner);
  float result = tflite::TfLiteRound(float_mean * scale + bias) + zp;
  result = result < 127.0f ? result : 127.0f;
  result = result > -128.0f ? result : -128.0f;
  return static_cast<int8_t>(result);
}

void fast_mean_tail_ref(const int32_t* sums, int rows, int inner, float scale,
                        float bias, int32_t zp, int8_t* out) {
  for (int r = 0; r < rows; ++r) out[r] = mean_tail_ref(sums[r], inner, scale, bias, zp);
}

namespace {
// The parameters of one MEAN node; at_least(s, v) <=> output(s) >= v.
struct MeanTail {
  int inner;
  float scale, bias;
  int32_t zp;
  bool at_least(int32_t sum, int v) const {
    return mean_tail_ref(sum, inner, scale, bias, zp) >= v;
  }
};

// Smallest sum in [lo, hi] with output >= v, or hi + 1 if there is none.
// The output is non-decreasing in the sum; `guess` only speeds up the search:
// step outwards from it until the answer is bracketed, then bisect.
int32_t first_sum_at_least(const MeanTail& f, int v, int32_t lo, int32_t hi,
                           int32_t guess) {
  guess = guess < lo ? lo : (guess > hi ? hi : guess);
  int32_t below = guess, above = guess;  // want: !at_least(below), at_least(above)
  for (int32_t step = 1; below >= lo && f.at_least(below, v); step *= 2) below -= step;
  if (below < lo) below = lo - 1;  // virtual sum below the range: output too small
  for (int32_t step = 1; above <= hi && !f.at_least(above, v); step *= 2) above += step;
  if (above > hi) above = hi + 1;  // virtual sum above the range: output reached
  while (above - below > 1) {
    const int32_t mid = below + (above - below) / 2;
    if (f.at_least(mid, v)) above = mid;
    else below = mid;
  }
  return above;
}

// output for row sum s: the largest k with steps[k] <= s, minus 128
inline int8_t lookup_steps(const int32_t* steps, int32_t s) {
  int k = 0;  // steps[0] = INT32_MIN <= s
  for (int half = kMeanTailSteps / 2; half > 0; half >>= 1)
    if (steps[k + half] <= s) k += half;
  return (int8_t)(k - 128);
}

// Fill the direct table if all steps lie in a narrow range of sums. Below
// steps[1] the output is -128; from the last finite step on it is constant.
void build_direct(MeanTailTable* t) {
  t->direct_len = 0;
  int kmax = 0;  // last k with a finite step
  for (int k = 1; k < kMeanTailSteps; ++k)
    if (t->steps[k] != INT32_MAX) kmax = k;
  if (kmax == 0) {  // every sum gives -128
    t->lo = t->hi = 0;
  } else {
    t->lo = t->steps[1] - 1;  // output -128 here and below
    t->hi = t->steps[kmax];   // output kmax - 128 here and above
  }
  const int64_t len = (int64_t)t->hi - t->lo + 1;
  if (len > kMeanTailMaxDirect) return;
  for (int32_t i = 0; i < (int32_t)len; ++i) t->direct[i] = lookup_steps(t->steps, t->lo + i);
  t->direct_len = (int32_t)len;
}
}  // namespace

bool fast_mean_tail_build(int inner, float scale, float bias, int32_t zp,
                          MeanTailTable* t) {
  if (inner <= 0 || !(scale > 0.0f)) return false;
  const MeanTail f = {inner, scale, bias, zp};
  const int32_t lo = -128 * inner, hi = 127 * inner;  // all possible row sums
  t->steps[0] = INT32_MIN;
  int32_t from = lo;  // steps are non-decreasing
  for (int k = 1; k < kMeanTailSteps; ++k) {
    const int v = k - 128;
    // where round(sum / inner * scale + bias) + zp crosses v - 0.5
    const double est = ((v - 0.5 - zp) - (double)bias) / (double)scale * inner;
    const int32_t guess = est < lo ? lo : (est > hi ? hi : (int32_t)est);
    const int32_t s = first_sum_at_least(f, v, from, hi, guess);
    t->steps[k] = s > hi ? INT32_MAX : s;
    from = s > hi ? hi : s;
  }
  build_direct(t);
#ifdef HOST_SIM
  // exhaustive check against the reference over every possible row sum
  for (int32_t s = lo; s <= hi; ++s) {
    int8_t got;
    fast_mean_tail_lookup(&s, 1, *t, &got);
    const int8_t want = mean_tail_ref(s, inner, scale, bias, zp);
    if (got != want || lookup_steps(t->steps, s) != want) {
      fprintf(stderr, "fast_mean_tail_build mismatch: sum=%d\n", (int)s);
      abort();
    }
  }
#endif
  return true;
}

void fast_mean_tail_lookup(const int32_t* sums, int rows, const MeanTailTable& t,
                           int8_t* out) {
  if (t.direct_len > 0) {
    const int32_t lo = t.lo, hi = t.hi;
    for (int r = 0; r < rows; ++r) {
      int32_t s = sums[r];
      s = s < lo ? lo : (s > hi ? hi : s);
      out[r] = t.direct[s - lo];
    }
  } else {
    for (int r = 0; r < rows; ++r) out[r] = lookup_steps(t.steps, sums[r]);
  }
}
