#include "fast_softmax.h"

#include "npu.h"
#include "npu_tflm.h"
#include "tensorflow/lite/kernels/internal/common.h"

namespace {

constexpr int kScaledDiffIntegerBits = 5;
constexpr int kAccumulationIntegerBits = 12;

struct SoftmaxTables {
  bool valid;
  int32_t mult, lshift, diff_min;
  int32_t e[256];     // exp(-d) as FixedPoint<0> raw, d = max - x
  int32_t s[256];     // the same, rescaled to the accumulator format
  uint8_t ok[256];    // -d >= diff_min
};
constexpr int kSlots = 16;
SoftmaxTables g_tab[kSlots];

const SoftmaxTables* get_tables(const tflite::SoftmaxParams& p) {
  using FixedPointScaledDiff = gemmlowp::FixedPoint<int32_t, kScaledDiffIntegerBits>;
  SoftmaxTables* free_slot = nullptr;
  for (int i = 0; i < kSlots; ++i) {
    SoftmaxTables* t = &g_tab[i];
    if (!t->valid) {
      if (!free_slot) free_slot = t;
      continue;
    }
    if (t->mult == p.input_multiplier && t->lshift == p.input_left_shift &&
        t->diff_min == p.diff_min)
      return t;
  }
  SoftmaxTables* t = free_slot ? free_slot : &g_tab[0];
  t->valid = true;
  t->mult = p.input_multiplier;
  t->lshift = p.input_left_shift;
  t->diff_min = p.diff_min;
  for (int d = 0; d < 256; ++d) {
    const int32_t input_diff = -d;
    t->ok[d] = input_diff >= p.diff_min;
    if (!t->ok[d]) {
      t->e[d] = 0;
      t->s[d] = 0;
      continue;
    }
    const int32_t rescaled = tflite::MultiplyByQuantizedMultiplierGreaterThanOne(
        input_diff, p.input_multiplier, p.input_left_shift);
    const auto e = gemmlowp::exp_on_negative_values(FixedPointScaledDiff::FromRaw(rescaled));
    t->e[d] = e.raw();
    t->s[d] = gemmlowp::Rescale<kAccumulationIntegerBits>(e).raw();
  }
  // e[] and s[] are contiguous: they are the NPU's 512-word ROWOP table
  npu_cache_clean(t->e, sizeof(t->e) + sizeof(t->s));
  ++g_npu_lut_builds;
  return t;
}

// gemmlowp SaturatingRoundingDoublingHighMul for a, b >= 0
inline int32_t srdhm_pos(int32_t a, int32_t b) {
  const uint64_t ab = (uint64_t)(uint32_t)a * (uint32_t)b;
  return (int32_t)((ab + (1u << 30)) >> 31);
}

// gemmlowp RoundingDivideByPOT for x >= 0
inline int32_t rdbpot_pos(int32_t x, int e) {
  const int32_t mask = (int32_t)((1ll << e) - 1);
  return (x >> e) + ((x & mask) > (mask >> 1) ? 1 : 0);
}

}  // namespace

void fast_softmax_prewarm(const tflite::SoftmaxParams& params) { get_tables(params); }

void fast_softmax_copy_tables(const tflite::SoftmaxParams& params, int32_t* dst) {
  const SoftmaxTables* t = get_tables(params);
  for (int d = 0; d < 256; ++d) {
    dst[d] = t->e[d];
    dst[256 + d] = t->s[d];
  }
}

void fast_softmax_int8(const tflite::SoftmaxParams& params, int outer, int depth,
                       const int8_t* in, int8_t* out) {
  const SoftmaxTables* t = get_tables(params);
#ifndef NPU_DISABLE_ROWOP
  // NPU ROWOP softmax: same tables, same arithmetic (see npu_rowop.v)
  if (depth >= 1 && depth <= NPU_RO_SOFTMAX_MAX_COLS) {
    while (outer > 0) {
      const int rows = outer < NPU_RO_MAX_ROWS ? outer : NPU_RO_MAX_ROWS;
      NpuRowop r = {};
      r.x = in; r.x_stride = (uint32_t)depth; r.x_const = false;
      r.y = out; r.y_stride = (uint32_t)depth;
      r.rows = rows; r.cols = depth;
      r.mode = NPU_RO_SOFTMAX;
      r.lut = t->e;
      npu_rowop(r);
      outer -= rows;
      in += (size_t)rows * depth;
      out += (size_t)rows * depth;
    }
    return;
  }
#endif
  for (int i = 0; i < outer; ++i, in += depth, out += depth) {
    int32_t mx = -128;
    for (int c = 0; c < depth; ++c) mx = in[c] > mx ? in[c] : mx;

    int32_t sum = 0;   // FixedPoint<int32, 12> raw (plain wrapping add)
    for (int c = 0; c < depth; ++c) sum += t->s[mx - in[c]];

    int num_bits_over_unit;
    const int32_t scale = tflite::GetReciprocal(sum, kAccumulationIntegerBits,
                                                &num_bits_over_unit);
    const int sh = num_bits_over_unit + 31 - 8;
    for (int c = 0; c < depth; ++c) {
      const int d = mx - in[c];
      if (!t->ok[d]) {
        out[c] = -128;
        continue;
      }
      int32_t v = rdbpot_pos(srdhm_pos(scale, t->e[d]), sh) - 128;
      out[c] = (int8_t)(v > 127 ? 127 : v);
    }
  }
}
