// =============================================================================
// ln_params.h -- parameter block of the NPU's LayerNorm engine (npu_ln.v)
//
// The engine computes every int8 step of a LayerNorm with a cheap fixed-point
// form (split tables, one multiplier per product). ln_build() derives the
// constants from the ops' TFLM parameters and then CHECKS every step against
// TFLM's own arithmetic (npu_ref.h) for every int8 input pair the step can
// see: all 65536 pairs of ADD, SQUARED_DIFFERENCE, MUL(m, rg), MUL(x, rg),
// SUB and the last ADD, and all (r, gamma) pairs of this LayerNorm. It
// returns false if any result differs, and the kernel then runs the reference
// code. So a block that is used gives TFLM's result for any input.
// No TFLM headers here: tools/hw_sim/gen_tests.cc uses this file too.
// =============================================================================
#ifndef PLATFORM_SW_PROJECT_LN_PARAMS_H_
#define PLATFORM_SW_PROJECT_LN_PARAMS_H_

#include <stdint.h>
#include <string.h>

#include "npu_ref.h"

constexpr int kLnWords = 1739;      // the block (layout: npu_ln.v)
constexpr int kLnRefWords = 128;    // ... a reference row may follow (npu.h)
constexpr int kLnMaxCols = 512;
constexpr int kLnMinCols = 256;

// tflite::ArithmeticParams of an int8 op without activation. ADD, SUB, SQD:
// MBQM(((v + off) << lsh), m, s) per input; MUL uses off1, off2, offo, mult,
// shift only.
struct LnBin {
  int32_t off1, off2, offo, mult, shift, lsh, m1, s1, m2, s2;
};
struct LnSpec {
  int cols;
  LnBin add, sqd, rg, xs, ms, sub, addy;  // x, q, r*gamma, x*rg, m*rg, beta-ms, xs+t
  const int32_t* m_steps;  // [256]: least row sum of x with m >= k - 128
  const int32_t* v_steps;  // [256]: least row sum of q with MEAN(q) >= k - 128
  const int8_t* r_of_v;    // [256], by (uint8_t)v
  const bool* v_ok;        // [256]: false = the stock ops fail for this v
  const int8_t* gamma;
  const int8_t* beta;
};

namespace ln_detail {

inline int32_t clamp8(int32_t v) { return v < -128 ? -128 : (v > 127 ? 127 : v); }
inline bool fits(int64_t v, int bits) {
  return v >= -((int64_t)1 << (bits - 1)) && v < ((int64_t)1 << (bits - 1));
}
inline double pow2(int e) {
  double r = 1.0;
  for (; e > 0; --e) r *= 2.0;
  for (; e < 0; ++e) r *= 0.5;
  return r;
}
inline double real_mult(int32_t m, int s) { return (double)m * pow2(s - 31); }
inline int64_t floor64(double v) {
  const int64_t i = (int64_t)v;
  return (double)i > v ? i - 1 : i;
}
inline int64_t round64(double v) { return floor64(v + 0.5); }

// the engine's ADD / SUB: 4 tables of 16, index h = value[7:4] as unsigned
inline int32_t add_hw(const int32_t* t, uint8_t u, uint8_t v) {
  return clamp8((t[u >> 4] + t[16 + (u & 15)] + t[32 + (v >> 4)] + t[48 + (v & 15)]) >> 18);
}
inline bool build_add(const LnBin& p, bool sub, int32_t* t) {
  if (p.shift > 0 || p.s1 > 0 || p.s2 > 0) return false;
  int32_t la[256], lb[256];
  for (int i = 0; i < 256; ++i) {
    const int32_t v = (int8_t)(uint8_t)i;
    la[i] = npu_mbqm((p.off1 + v) * (1 << p.lsh), p.m1, p.s1);
    const int32_t b = npu_mbqm((p.off2 + v) * (1 << p.lsh), p.m2, p.s2);
    lb[i] = sub ? -b : b;
  }
  const double o = real_mult(p.mult, p.shift) * pow2(18 + p.lsh);
  const double a1 = real_mult(p.m1, p.s1) * o, b1 = real_mult(p.m2, p.s2) * o * (sub ? -1 : 1);
  // all constants (offsets, rounding), half in each high table: small values
  const double k2 = 0.5 * (a1 * p.off1 + b1 * p.off2 + (p.offo + 0.5) * pow2(18));
  for (int i = 0; i < 16; ++i) {
    const int h = (i < 8 ? i : i - 16) * 16;
    t[i] = (int32_t)round64(a1 * h + k2);
    t[16 + i] = (int32_t)round64(a1 * i);
    t[32 + i] = (int32_t)round64(b1 * h + k2);
    t[48 + i] = (int32_t)round64(b1 * i);
  }
  int32_t base[16];
  memcpy(base, t + 32, sizeof(base));
  // a constant offset of a few units, nearest to 0 first
  for (int j = 0; j < 33; ++j) {
    const int d = (j & 1) ? (j + 1) / 2 : -(j / 2);
    for (int i = 0; i < 16; ++i) t[32 + i] = base[i] + d;
    bool ok = true;
    for (int i = 0; i < 64 && ok; ++i) ok = fits(t[i], 27);
    for (int u = 0; u < 256 && ok; ++u)
      for (int v = 0; v < 256; ++v)
        if (add_hw(t, (uint8_t)u, (uint8_t)v) !=
            clamp8(npu_mbqm(la[u] + lb[v], p.mult, p.shift) + p.offo)) {
          ok = false;
          break;
        }
    if (ok) return true;
  }
  return false;
}

// the engine's MUL: b = value + offset of the operand that is not tabulated
inline int32_t mul_hw(int32_t R, int32_t b, int32_t cp, int32_t cn, int S) {
  const bool neg = (R < 0) != (b < 0);
  const int64_t v = ((int64_t)R * b + (int64_t)(neg ? cn : cp) * 256) >> S;
  return v < -128 ? -128 : (v > 127 ? 127 : (int32_t)v);
}
inline bool mul_consts(const LnBin& p, int S, int32_t* cp, int32_t* cn) {
  if (p.shift > 0) return false;
  const double h = 0.5 * pow2(p.shift);
  const int64_t a = floor64((p.offo + 0.5 + h) * pow2(S - 8)), b = floor64((p.offo + 0.5 - h) * pow2(S - 8));
  *cp = (int32_t)a;
  *cn = (int32_t)b;
  return fits(a, 25) && fits(b, 25);
}
// R for the tabulated operand a (value + offset), checked for the n values vals
// of the other operand (offset ob)
inline bool mul_entry(const LnBin& p, int S, int32_t cp, int32_t cn, int32_t a, int32_t ob,
                      const int8_t* vals, int n, int32_t* R) {
  const int64_t r0 = round64(real_mult(p.mult, p.shift) * pow2(S) * a);
  int8_t ref[256];
  for (int i = 0; i < n; ++i)
    ref[i] = (int8_t)clamp8(npu_mbqm(a * (vals[i] + ob), p.mult, p.shift) + p.offo);
  for (int j = 0; j < 81; ++j) {
    int64_t r = r0 + ((j & 1) ? (j + 1) / 2 : -(j / 2));
    if (r > (1 << 24) - 1) r = (1 << 24) - 1;
    if (r < -(1 << 24)) r = -(1 << 24);
    int i = 0;
    while (i < n && mul_hw((int32_t)r, vals[i] + ob, cp, cn, S) == ref[i]) ++i;
    if (i == n) {
      *R = (int32_t)r;
      return true;
    }
  }
  return false;
}

// the engine's SQD
inline int32_t sqd_hw(int32_t X, int32_t M, int32_t Rq, int32_t Kq, int32_t Cq) {
  const int64_t v = ((int64_t)M * (X * X) + (int64_t)Rq * (32 * X) + (int64_t)Kq * 16 +
                     (int64_t)Cq * 256) >> 30;
  return v < -128 ? -128 : (v > 127 ? 127 : (int32_t)v);
}
inline int32_t clamp17(int64_t v) { return v < -65536 ? -65536 : (v > 65535 ? 65535 : (int32_t)v); }

}  // namespace ln_detail

// The r steps: r as a step function of the row sum s of q. U[0 .. n-1] = the
// sums where r changes, r[0 .. n] = its values. -1: some reachable sum gives a
// v the stock ops reject, or there are more than 255 steps.
inline int ln_r_steps(const LnSpec& s, int32_t* U, int8_t* r) {
  const int32_t smin = -128 * s.cols, smax = 127 * s.cols;
  int n = -1;
  for (int k = 0; k < 256; ++k) {
    const int32_t from = s.v_steps[k] < smin ? smin : s.v_steps[k];
    const int32_t next = k == 255 ? INT32_MAX : s.v_steps[k + 1];
    if (from > smax || next <= from) continue;  // v = k - 128 never happens
    const uint8_t v = (uint8_t)(k - 128);
    if (!s.v_ok[v]) return -1;
    if (n >= 0 && r[n] == s.r_of_v[v]) continue;
    if (n == 255) return -1;
    if (n >= 0) U[n] = from;
    r[++n] = s.r_of_v[v];
  }
  return n;
}

inline bool ln_build(const LnSpec& s, int32_t* blk) {
  using namespace ln_detail;
  const int C = s.cols;
  if (C < kLnMinCols || C > kLnMaxCols || C % 8 != 0) return false;
  memset(blk, 0, kLnWords * sizeof(int32_t));
  uint32_t* w = (uint32_t*)blk;
  int8_t all[256];
  for (int i = 0; i < 256; ++i) all[i] = (int8_t)(i - 128);

  // one row of the engine keeps these offsets for two ops each
  if (s.sqd.off1 != s.xs.off1 || s.ms.off2 != s.xs.off2) return false;
  const int32_t og = s.rg.off2, org = s.xs.off2, ox = s.xs.off1;
  if (!fits(og, 9) || !fits(org, 9) || !fits(ox, 9) || !fits(s.ms.off1, 9) || !fits(s.rg.off1, 9))
    return false;

  int32_t* tab = blk + 1536;
  if (!build_add(s.add, false, tab) || !build_add(s.sub, true, tab + 64) ||
      !build_add(s.addy, false, tab + 128))
    return false;

  int32_t c[6];
  if (!mul_consts(s.rg, 23, &c[0], &c[1]) || !mul_consts(s.ms, 23, &c[2], &c[3]) ||
      !mul_consts(s.xs, 19, &c[4], &c[5]))
    return false;

  // SQD: la(x) = 64 * (x + ox) exactly, d = la - lb(m)
  const LnBin& q = s.sqd;
  if (q.shift > 0 || q.s1 > 0 || q.s2 > 0) return false;
  const int64_t M = round64(real_mult(q.mult, q.shift) * pow2(42));
  const int64_t Cq = round64((q.offo + 0.5 + 0.5 * pow2(q.shift)) * pow2(22));
  if (M < 0 || M >= (1 << 24) || !fits(Cq, 32)) return false;
  for (int x = -128; x < 128; ++x)
    if (npu_mbqm((q.off1 + x) * (1 << q.lsh), q.m1, q.s1) != 64 * (x + ox)) return false;

  for (int i = 0; i < 256; ++i) {
    const int32_t m = i - 128;
    const int32_t lb = npu_mbqm((q.off2 + m) * (1 << q.lsh), q.m2, q.s2);
    const int64_t Rq = (-M * lb + 512) >> 10, Kq = (M * (lb * lb) + (1 << 15)) >> 16;
    if (lb > 16000 || lb < -16000 || !fits(Rq, 22) || Kq >= (1 << 22)) return false;
    for (int x = -128; x < 128; ++x) {
      const int32_t d = 64 * (x + ox) - lb;
      if (sqd_hw(x + ox, (int32_t)M, (int32_t)Rq, (int32_t)Kq, (int32_t)Cq) !=
          clamp8(npu_mbqm(d * d, q.mult, q.shift) + q.offo))
        return false;
    }
    int32_t Rms, Rxs;
    if (!mul_entry(s.ms, 23, c[2], c[3], m + s.ms.off1, org, all, 256, &Rms) ||
        !mul_entry(s.xs, 19, c[4], c[5], m + org, ox, all, 256, &Rxs))
      return false;
    const int32_t T = i == 255 ? 65535 : clamp17(s.m_steps[i + 1]);
    w[i] = (((uint32_t)Rq & 0x7FFF) << 17) | ((uint32_t)T & 0x1FFFF);
    w[256 + i] = (((uint32_t)Kq & 0x7FFF) << 17) | 65535u;
    w[512 + i] = ((((uint32_t)Rq >> 15) & 0x7F) << 25) | ((uint32_t)Rms & 0x1FFFFFF);
    w[768 + i] = (((uint32_t)Kq >> 15) & 0x7F) << 25;
    w[1024 + i] = (uint32_t)Rxs & 0x1FFFFFF;
  }

  // r steps; rg is checked for this gamma's values
  int32_t U[256];
  int8_t rv[256];
  const int nr = ln_r_steps(s, U, rv);
  if (nr < 0) return false;
  bool seen[256] = {};
  int8_t gv[256];
  int ng = 0;
  for (int i = 0; i < C; ++i)
    if (!seen[(uint8_t)s.gamma[i]]) {
      seen[(uint8_t)s.gamma[i]] = true;
      gv[ng++] = s.gamma[i];
    }
  for (int k = 0; k <= nr; ++k) {
    int32_t R;
    if (!mul_entry(s.rg, 23, c[0], c[1], rv[k] + s.rg.off1, og, gv, ng, &R)) return false;
    w[768 + k] |= (uint32_t)R & 0x1FFFFFF;
    if (k < nr) w[256 + k] = (w[256 + k] & ~0x1FFFFu) | ((uint32_t)clamp17(U[k]) & 0x1FFFF);
  }
  memcpy(blk + 1280, s.gamma, C);
  memcpy(blk + 1408, s.beta, C);
  blk[1728] = og;
  blk[1729] = org;
  blk[1730] = ox;
  for (int i = 0; i < 6; ++i) blk[1731 + i] = c[i];
  blk[1737] = (int32_t)M;
  blk[1738] = (int32_t)Cq;
  return true;
}

// The engine in software (C model): one row. a, b: C values (b unused with
// copy); y: C results.
inline void ln_row_hw(const int32_t* blk, int C, const int8_t* a, const int8_t* b, int8_t* y) {
  using namespace ln_detail;
  const uint32_t* w = (const uint32_t*)blk;
  auto sx = [](uint32_t v, int bits) { return (int32_t)(v << (32 - bits)) >> (32 - bits); };
  auto find = [&](int base, int32_t s) {
    int pos = 0;
    for (int i = 7; i >= 0; --i)
      if (sx(w[base + (pos | ((1 << i) - 1))], 17) <= s) pos |= 1 << i;
    return pos;
  };
  const int32_t* t = blk + 1536;
  const int32_t* k = blk + 1728;
  int8_t x[kLnMaxCols];
  int32_t s = 0, s2 = 0;
  for (int c = 0; c < C; ++c) s += x[c] = (int8_t)add_hw(t, (uint8_t)a[c], (uint8_t)b[c]);
  const int m = find(0, s);
  const int32_t Rq = sx(((w[512 + m] >> 25) << 15) | (w[m] >> 17), 22);
  const int32_t Kq = (int32_t)(((w[768 + m] >> 25) << 15) | (w[256 + m] >> 17));
  const int32_t Rms = sx(w[512 + m], 25);
  for (int c = 0; c < C; ++c) s2 += sqd_hw(x[c] + k[2], k[9], Rq, Kq, k[10]);
  const int32_t Rrg = sx(w[768 + find(256, s2)], 25);
  const int8_t* gamma = (const int8_t*)(blk + 1280);
  const int8_t* beta = (const int8_t*)(blk + 1408);
  for (int c = 0; c < C; ++c) {
    const int32_t rg = mul_hw(Rrg, gamma[c] + k[0], k[3], k[4], 23);
    const int32_t ms = mul_hw(Rms, rg + k[1], k[5], k[6], 23);
    const int32_t xs = mul_hw(sx(w[1024 + rg + 128], 25), x[c] + k[2], k[7], k[8], 19);
    const int32_t tt = add_hw(t + 64, (uint8_t)beta[c], (uint8_t)ms);
    y[c] = (int8_t)add_hw(t + 128, (uint8_t)xs, (uint8_t)tt);
  }
}

#endif  // PLATFORM_SW_PROJECT_LN_PARAMS_H_
