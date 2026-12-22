// =============================================================================
// gen_tests.cc -- random GEMM test vectors for tb_npu.v
//
// Writes (into the current directory):
//   mem.hex   initial memory image (byte per entry, "@addr" sparse format)
//   cfg.hex   per case: 32 NPU registers + y_region_off + y_region_len + op (32-bit)
//   exp.hex   expected y regions, concatenated (byte per entry)
//   mem32.hex, exp32.hex   the same, 32 bytes per entry (tb_npu.v)
//   ncases.txt number of cases (run.sh hands it to the TB as NCASES)
// Memory offsets are relative to MEM_BASE (0x60000000) in the TB.
// =============================================================================
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#include <algorithm>
#include <climits>
#include <random>
#include <vector>

#include "../../Platform/sw/project/ln_params.h"
#include "../../Platform/sw/project/npu_ref.h"
#include "fixedpoint/fixedpoint.h"  // gemmlowp (from the TFLM tree, see run.sh)

static const uint32_t MEM_BASE = 0x60000000u;
static const uint32_t MEM_SIZE = 1u << 26;  // 64 MB (tb_npu.v MEM_SIZE)

struct Case {
  int m, k, n;
  bool trans, bias;
  uint32_t x_mis, w_mis, y_mis;  // address misalignment
  int x_pad, w_pad, y_pad;       // stride padding (bytes)
  // 0: random data, offsets random (w_off = 0 in even cases).
  // 1: x = -128, x_off = -127, W = -128: every product is +32640 (largest
  //    accumulators). 2: x and W in {-128, 127}, x_off = -127: products of
  //    both signs at full size (many wraps of the packed low field).
  int ext;
  // 1: X_KEEP (flags[2]) after the previous case, which must have the same
  //    m and k. X_ADDR points at fresh random data, but the result must use
  //    the previous case's X (still in the X banks), so a reload is caught.
  int keep;
};

static std::vector<uint8_t> mem(MEM_SIZE, 0);
static std::vector<bool> used(MEM_SIZE, false);
static uint32_t brk_off = 0x1000;
static std::mt19937 rng(12345);

static uint32_t alloc(uint32_t len, uint32_t mis) {
  uint32_t a = ((brk_off + 63) & ~63u) + mis;
  brk_off = a + len + 64;
  if (brk_off > MEM_SIZE) { fprintf(stderr, "out of memory\n"); exit(1); }
  for (uint32_t i = 0; i < len; ++i) used[a + i] = true;
  return a;
}

// ---------------------------------------------------------------------------
// LayerNorm engine (op 2, npu_ln.v). The expected result is TFLM's int8
// arithmetic step by step (LnRef), not the engine's fixed-point form;
// ln_build() must accept the parameters.
// ---------------------------------------------------------------------------
struct LnRef {
  LnSpec s;
  int32_t ms[256], vs[256];
  int8_t rv[256], gamma[512], beta[512];
  bool ok[256];
  std::vector<int32_t> blk;
};

static void quant_lt1(double r, int32_t* m, int32_t* sh) {   // QuantizeMultiplier, r <= 1
  int e;
  const double q = std::frexp(r, &e);
  int64_t v = (int64_t)std::llround(q * (double)(1ll << 31));
  if (v == (1ll << 31)) { v /= 2; ++e; }
  *m = (int32_t)v; *sh = e;
}

// TFLM's parameters from float scales, as the kernels' Prepare computes them
static LnBin ln_addsub(double s1, int z1, double s2, int z2, double so, int zo) {
  LnBin p; p.lsh = 20; p.off1 = -z1; p.off2 = -z2; p.offo = zo;
  const double tw = 2 * std::max(s1, s2);
  quant_lt1(s1 / tw, &p.m1, &p.s1); quant_lt1(s2 / tw, &p.m2, &p.s2);
  quant_lt1(tw / ((1 << 20) * so), &p.mult, &p.shift);
  return p;
}
static LnBin ln_mul(double s1, int z1, double s2, int z2, double so, int zo) {
  LnBin p = {}; p.off1 = -z1; p.off2 = -z2; p.offo = zo;
  quant_lt1(s1 * s2 / so, &p.mult, &p.shift);
  return p;
}

// REF (LN flags[8], GEMM flags[13]): the next emit_ln has gammas at (or next to)
// their zero point, so columns of y are constant (or nearly so), and carries a
// reference row g_ref; the next emit_gemm with flag 8192 uses x - g_ref.
static int g_flat = 0;              // percent of such gammas; 0: no REF
static std::vector<int8_t> g_ref;

// A LayerNorm with BERT-like random quantization that the engine takes
static void ln_random(LnRef* r, int cols) {
  auto u = [&](double lo, double hi) { return std::uniform_real_distribution<double>(lo, hi)(rng); };
  auto z = [&](int lo, int hi) { return std::uniform_int_distribution<int>(lo, hi)(rng); };
  for (int tries = 0; tries < 200; ++tries) {
    const double sa = u(0.02, 0.2), sb = u(0.02, 0.2), sx = u(0.7, 1.3) * std::max(sa, sb);
    const double sm = sx * u(0.002, 0.008), sq = sx * sx * u(80, 400);
    const double sr = u(0.005, 0.05), sg = u(0.005, 0.02), srg = sr * sg * u(100, 260);
    const double sxs = sx * srg * u(60, 200), sms = sm * srg * u(100, 255);
    const double sbe = std::max(sms, 0.001) * u(1.0, 20), st = sbe * u(0.95, 1.1), sy = std::max(sxs, st) * u(0.9, 1.2);
    const int za = z(-40, 40), zb = z(-40, 40), zx = z(-60, 60), zm = z(-128, 127), zg = z(-128, 127),
              zxs = z(-60, 60), zms = z(-128, 127), zbe = z(-60, 60), zt = z(-60, 60), zy = z(-60, 60);
    const int zrg = z(0, 1) ? -128 : z(-128, 127);
    LnSpec& s = r->s;
    s.cols = cols;
    s.add = ln_addsub(sa, za, sb, zb, sx, zx);
    s.sub = ln_addsub(sbe, zbe, sms, zms, st, zt);
    s.addy = ln_addsub(sxs, zxs, st, zt, sy, zy);
    s.rg = ln_mul(sr, -128, sg, zg, srg, zrg);
    s.xs = ln_mul(sx, zx, srg, zrg, sxs, zxs);
    s.ms = ln_mul(sm, zm, srg, zrg, sms, zms);
    s.sqd = ln_addsub(sx, zx, sm, zm, 1, -128);
    s.sqd.lsh = 7;
    const double tw = 2 * std::max(sx, sm);
    quant_lt1(tw * tw / ((1 << 14) * sq), &s.sqd.mult, &s.sqd.shift);
    // step tables (monotone), r falling with v
    r->ms[0] = r->vs[0] = INT32_MIN;
    for (int k = 1; k < 256; ++k) {
      r->ms[k] = (int32_t)std::ceil(((k - 128 - 0.5 - zm) * sm / sx + zx) * cols);
      r->vs[k] = (int32_t)(-128.0 * cols + cols * 60.0 * (k - 0.5) / 255.0);
    }
    for (int k = 0; k < 256; ++k) {
      r->ok[(uint8_t)(k - 128)] = true;
      r->rv[(uint8_t)(k - 128)] = (int8_t)(std::min(255.0, 2000.0 / (k + 4)) - 128);
    }
    for (int c = 0; c < cols; ++c) {
      r->gamma[c] = (int8_t)(rng() % 8 ? z(60, 127) : z(-128, 127));
      r->beta[c] = (int8_t)z(-128, 127);
      if (z(0, 99) < g_flat) r->gamma[c] = (int8_t)std::max(-128, std::min(127, zg + (z(0, 3) ? 0 : z(-6, 6))));
    }
    s.m_steps = r->ms; s.v_steps = r->vs; s.r_of_v = r->rv; s.v_ok = r->ok;
    s.gamma = r->gamma; s.beta = r->beta;
    r->blk.assign(kLnWords, 0);
    if (ln_build(s, r->blk.data())) return;
  }
  fprintf(stderr, "ln_random: no parameters found\n");
  exit(1);
}

static int8_t ref_bin(const LnBin& p, int kind, int a, int b) {   // 0 ADD, 1 SUB, 2 SQD, 3 MUL
  int32_t v;
  if (kind == 3) {
    v = (p.off1 + a) * (p.off2 + b);
  } else {
    const int32_t x = npu_mbqm((p.off1 + a) * (1 << p.lsh), p.m1, p.s1);
    const int32_t y = npu_mbqm((p.off2 + b) * (1 << p.lsh), p.m2, p.s2);
    v = kind == 0 ? x + y : kind == 1 ? x - y : (x - y) * (x - y);
  }
  v = npu_mbqm(v, p.mult, p.shift) + p.offo;
  return (int8_t)(v < -128 ? -128 : v > 127 ? 127 : v);
}

static void ref_ln_row(const LnRef& L, const int8_t* a, const int8_t* b, uint8_t* y) {
  const LnSpec& s = L.s;
  int8_t x[512];
  int32_t sx = 0, sq = 0;
  for (int c = 0; c < s.cols; ++c) sx += x[c] = ref_bin(s.add, 0, a[c], b[c]);
  int m = 0, v = 0;
  for (int k = 1; k < 256; ++k) { m += L.ms[k] <= sx; }
  m -= 128;
  for (int c = 0; c < s.cols; ++c) sq += ref_bin(s.sqd, 2, x[c], m);
  for (int k = 1; k < 256; ++k) v += L.vs[k] <= sq;
  const int r = L.rv[(uint8_t)(v - 128)];
  for (int c = 0; c < s.cols; ++c) {
    const int rg = ref_bin(s.rg, 3, r, L.gamma[c]);
    const int xs = ref_bin(s.xs, 3, x[c], rg), ms = ref_bin(s.ms, 3, m, rg);
    y[c] = (uint8_t)ref_bin(s.addy, 0, xs, ref_bin(s.sub, 1, L.beta[c], ms));
  }
}

struct NCase {
  int rows, cols;
  int a, b;             // 0 memory, 1 one row, 2 X bank region B, 3 row table (a)
  bool copy, ybank, no_y;
  uint32_t amis, bmis;
  int ymis, apad, bpad, ypad;   // ymis, ypad: multiples of 8
};
// bank: contents of X bank region B (rows x cols of the last writer), updated
static void emit_ln(const NCase& c, FILE* fc, FILE* fe, std::uniform_int_distribution<int>& b8,
                    std::vector<uint8_t>* bank) {
  static LnRef L;
  if (!c.copy) ln_random(&L, c.cols);
  const uint32_t as = c.cols + c.apad, bs = c.cols + c.bpad, ys = c.cols + c.ypad;
  const uint32_t a = alloc(c.rows * as, c.amis), b = alloc(c.rows * bs, c.bmis);
  const uint32_t ylen = (c.rows - 1) * ys + c.cols, rlen = ylen + 16;
  const uint32_t yg = alloc(rlen, c.ymis), y = yg + 8;
  const uint32_t blk = alloc(4 * (kLnWords + (g_flat ? kLnRefWords : 0)), 0), tab = alloc(4 * c.rows, 0);
  // rows of different spread and mean; every fourth uniform
  for (int r = 0; r < c.rows; ++r) {
    const int sp = r % 4 == 3 ? 0 : 2 + (int)(rng() % 60), mean = (int)(rng() % 41) - 20;
    std::normal_distribution<double> nd(mean, sp ? sp : 1);
    for (uint32_t i = 0; i < as; ++i)
      mem[a + r * as + i] = (uint8_t)(sp ? (int)std::max(-128.0, std::min(127.0, nd(rng))) : b8(rng));
    for (uint32_t i = 0; i < bs; ++i)
      mem[b + r * bs + i] = (uint8_t)(sp ? (int)std::max(-128.0, std::min(127.0, nd(rng))) : b8(rng));
  }
  for (uint32_t i = 0; i < rlen; ++i) mem[yg + i] = 0x5A;
  auto put32 = [&](uint32_t at, uint32_t v) { for (int j = 0; j < 4; ++j) mem[at + j] = (uint8_t)(v >> (8 * j)); };
  if (!c.copy) for (int i = 0; i < kLnWords; ++i) put32(blk + 4 * i, (uint32_t)L.blk[i]);
  std::vector<int> pick(c.rows);
  for (int r = 0; r < c.rows; ++r) { pick[r] = (int)(rng() % c.rows); put32(tab + 4 * r, MEM_BASE + a + pick[r] * as); }
  std::vector<uint8_t> yr(mem.begin() + yg, mem.begin() + yg + rlen), out((size_t)c.rows * c.cols);
  if ((c.a == 2 || c.b == 2) && bank->size() != out.size()) { fprintf(stderr, "emit_ln: bank size\n"); exit(1); }
  for (int r = 0; r < c.rows; ++r) {
    const uint8_t* ar = c.a == 2 ? &(*bank)[(size_t)r * c.cols] : &mem[a + (c.a == 1 ? 0 : c.a == 3 ? pick[r] : r) * as];
    const uint8_t* br = c.b == 2 ? &(*bank)[(size_t)r * c.cols] : &mem[b + (c.b == 1 ? 0 : r) * bs];
    uint8_t* o = &out[(size_t)r * c.cols];
    if (c.copy) memcpy(o, ar, c.cols); else ref_ln_row(L, (const int8_t*)ar, (const int8_t*)br, o);
    if (!c.no_y) memcpy(&yr[8 + r * ys], o, c.cols);
  }
  if (g_flat) {   // a row of y, some columns off, one of them by the full range
    g_ref.assign(c.cols, 0);
    for (int k = 0; k < c.cols; ++k) {
      g_ref[k] = (int8_t)out[(size_t)(rng() % c.rows) * c.cols + k];
      if (rng() % 16 == 0) g_ref[k] = (int8_t)b8(rng);
      if (rng() % 64 == 0) g_ref[k] = rng() & 1 ? -128 : 127;
      mem[blk + 4 * kLnWords + k] = (uint8_t)g_ref[k];
    }
  }
  const uint32_t flags = (g_flat ? 256u : 0u) | (c.a == 1 ? 1u : c.a == 2 ? 4u : c.a == 3 ? 16u : 0u) | (c.b == 1 ? 2u : c.b == 2 ? 8u : 0u) |
                         (c.copy ? 32u : 0u) | (c.ybank ? 64u : 0u) | (c.no_y ? 128u : 0u);
  uint32_t regs[32] = {MEM_BASE + a, as, MEM_BASE + b, bs, MEM_BASE + y, ys, MEM_BASE + blk, flags,
                       (uint32_t)c.rows, MEM_BASE + tab, (uint32_t)c.cols};
  for (int i = 0; i < 32; ++i) fprintf(fc, "%08x\n", regs[i]);
  fprintf(fc, "%08x\n%08x\n%08x\n", yg, rlen, 2u);
  for (uint8_t v : yr) fprintf(fe, "%02x\n", v);
  printf("ln case: rows=%d cols=%d a=%d b=%d copy=%d ybank=%d no_y=%d\n", c.rows, c.cols, c.a, c.b, c.copy, c.ybank, c.no_y);
  if (c.ybank) *bank = out;
}

static int gen_ln(FILE* fc, FILE* fe, std::uniform_int_distribution<int>& b8) {
  std::vector<uint8_t> bank;
  const std::vector<NCase> cs = {
      //rows cols a b copy  ybank  no_y  amis bmis ymis apad bpad ypad
      {125, 512, 0, 0, false, true,  false, 0, 0, 0, 0, 0, 0},
      {125, 512, 2, 0, false, true,  false, 0, 0, 0, 0, 0, 0},     // FFN LayerNorm
      {125, 512, 1, 2, false, true,  false, 0, 0, 0, 0, 0, 0},     // uniform attention LayerNorm
      {125, 512, 0, 2, false, false, false, 1, 0, 8, 3, 0, 8},     // bank kept ...
      {125, 512, 2, 1, false, true,  true,  0, 2, 0, 0, 0, 0},     // ... and used again; no Y
      {125, 512, 2, 0, false, false, false, 0, 3, 24, 0, 5, 24},
      {1,   512, 0, 0, false, true,  false, 0, 0, 0, 0, 0, 0},     // [CLS] row only
      {1,   512, 2, 1, false, true,  false, 0, 0, 16, 0, 0, 0},
      {37,  256, 0, 0, false, true,  false, 2, 1, 0, 1, 2, 0},     // shortest rows
      {37,  256, 2, 0, false, true,  false, 0, 0, 8, 0, 0, 16},
      {26,  384, 1, 0, false, false, false, 0, 0, 0, 0, 0, 0},
      {4,   264, 0, 0, false, true,  false, 0, 0, 0, 0, 0, 8},
      {125, 512, 3, 0, true,  true,  false, 0, 0, 0, 0, 0, 0},     // embedding lookup
      {125, 512, 2, 0, true,  false, false, 0, 0, 8, 0, 0, 0},     // copy out of the bank
      {60,  8,   0, 0, true,  false, false, 3, 0, 0, 5, 0, 8},     // shortest copies
      {125, 24,  3, 0, true,  false, false, 1, 0, 8, 0, 0, 0},
      {1,   512, 1, 0, true,  false, false, 0, 0, 0, 0, 0, 0},
  };
  for (const NCase& c : cs) emit_ln(c, fc, fe, b8, &bank);
  // more random parameter sets
  for (int i = 0; i < 24; ++i) emit_ln({10, i % 3 ? 512 : 256, 0, 0, false, false, false, 0, 0, 0, 0, 0, 0}, fc, fe, b8, &bank);
  return (int)cs.size() + 24;
}

// X bank region B := random rows x cols data (a COPY launch), returned in *y
static void emit_fill(int rows, int cols, FILE* fc, FILE* fe, std::uniform_int_distribution<int>& b8,
                      std::vector<uint8_t>* y) {
  emit_ln({rows, cols, 0, 0, true, true, false, 0, 0, 0, 0, 0, 0}, fc, fe, b8, y);
}

// ---------------------------------------------------------------------------
// row-op cases (op 3): SOFTMAX (reference = fast_softmax.cc algorithm, which
// is bit-exact with TFLM) and ROWSUM
// ---------------------------------------------------------------------------
struct RCase {
  bool rowsum;
  int rows, cols, xpad, ypad;
  uint32_t xmis, ymis;
  int lshift;        // softmax input_left_shift
  bool flat_row;     // make row 0 constant (largest possible sum)
  int remap = 0;     // 1: input bytes through a random table G (flags[5]);
                     // 2: G = a monotone chain-like table (ATTN_PRE + SOFTMAX)
};

static int32_t get_reciprocal(int32_t x, int x_integer_digits, int* num_bits_over_unit) {
  const int headroom_plus_one = __builtin_clz((uint32_t)x);
  *num_bits_over_unit = x_integer_digits - headroom_plus_one;
  const int32_t shifted_sum_minus_one =
      (int32_t)(((uint32_t)x << headroom_plus_one) - ((uint32_t)1 << 31));
  return gemmlowp::one_over_one_plus_x_for_x_in_0_1(
             gemmlowp::FixedPoint<int32_t, 0>::FromRaw(shifted_sum_minus_one))
      .raw();
}

static const std::vector<RCase> kRowopCases = {
      {false, 1000, 125, 0, 0, 0, 0, 20, false},  // BERT attention softmax
      {false,    7,  13, 4, 6, 3, 1, 23, false},  // odd sizes / alignment
      {false,    3,   1, 0, 0, 0, 2, 18, false},  // single column
      {false,    4, 511, 0, 0, 1, 0, 22, true},   // largest row (sh = 31)
      {false,    6, 300, 5, 3, 2, 3, 16, false},
      {true,   125, 512, 0, 0, 0, 0, 0, false},   // MEAN row sums
      {true,     9,  512, 7, 4, 1, 0, 0, false},  // max cols (NPU_RO_MAX_COLS), padded
      {true,     5,   3, 2, 8, 3, 2, 0, false},
      // input remap
      {false,  250, 125, 0, 0, 0, 0, 20, false, 2},  // BERT ATTN_PRE + softmax
      {false,    7,  13, 4, 6, 3, 1, 23, false, 1},  // odd sizes / alignment
      {false,    3,   1, 0, 0, 0, 2, 18, false, 1},  // single column
      {false,    4, 511, 0, 0, 1, 0, 22, true, 2},   // largest row
      {true,     9, 300, 7, 4, 1, 0, 0, false, 1},   // rowsum through G
};

// round 48 (front / back FSMs overlap two rows): generated after all older
// cases, so their data and cycles stay the same
static const std::vector<RCase> kRowopOverlapCases = {
    {false,    1, 125, 0, 0, 0, 0, 20, false},      // one row: one hand-over
    {false,    2, 125, 0, 0, 0, 0, 20, false},
    {false,    3, 125, 0, 0, 0, 0, 20, false},      // slots not all used
    {false, 4095,   1, 0, 0, 0, 0, 18, false},      // most rows (rows_done + 4), N = 1
    {false,   50,   2, 1, 2, 1, 3, 20, false},      // one OUT pair: RECIP-bound
    {false,   20, 511, 0, 0, 0, 0, 22, true},       // longest rows
    {false,    5,   4, 0, 0, 0, 0, 20, false},      // one word per row
    {true,  4095,   2, 0, 0, 0, 0,  0, false},      // ROWSUM, most rows
    {false,  300, 125, 0, 0, 0, 0, 20, false, 2},   // remap, many rows
    {true,    37,   5, 3, 4, 2, 1,  0, false, 1},   // ROWSUM through G, odd
    {false, 1000, 125, 5, 7, 3, 2, 20, false},      // BERT-like, padded strides
};

static int gen_rowop(FILE* fc, FILE* fe, std::uniform_int_distribution<int>& b8,
                     const std::vector<RCase>& cs) {
  using FixedPointScaledDiff = gemmlowp::FixedPoint<int32_t, 5>;
  for (size_t ci = 0; ci < cs.size(); ++ci) {
    const RCase& c = cs[ci];
    const int xs = c.cols + c.xpad;
    const int ys = c.rowsum ? 4 + c.ypad : c.cols + c.ypad;
    const uint32_t xlen = (c.rows - 1) * xs + c.cols;
    const uint32_t x = alloc(xlen, c.xmis);
    const uint32_t ylen = (c.rows - 1) * ys + (c.rowsum ? 4 : c.cols);
    const uint32_t yg = alloc(ylen + 16, c.ymis), y = yg + 8;
    const uint32_t lut = alloc(2304, 0);
    // softmax inputs cluster near the max (like attention scores)
    std::uniform_int_distribution<int> near(60, 127);
    for (uint32_t i = 0; i < xlen; ++i)
      mem[x + i] = (uint8_t)(c.rowsum || (i % 3) ? b8(rng) : near(rng));
    if (c.flat_row)
      for (int k = 0; k < c.cols; ++k) mem[x + k] = 0x11;
    for (uint32_t i = 0; i < ylen + 16; ++i) mem[yg + i] = 0x3C;

    int32_t E[256], S[256];
    const int32_t mult = std::uniform_int_distribution<int32_t>(1 << 30, 0x7FFFFFFF)(rng);
    const int32_t diff_min = -(int32_t)(31.0 * (double)(1ll << 26) / (double)(1ll << c.lshift));
    for (int d = 0; d < 256; ++d) {
      if (c.rowsum) {
        E[d] = (int32_t)rng();
        S[d] = (ci == 7) ? (int32_t)rng() : (int32_t)(int8_t)d;
        continue;
      }
      if (-d < diff_min) { E[d] = S[d] = 0; continue; }
      const int32_t rescaled = npu_mbqm(-d * (1 << c.lshift), mult, 0);
      const auto e = gemmlowp::exp_on_negative_values(FixedPointScaledDiff::FromRaw(rescaled));
      E[d] = e.raw();
      S[d] = gemmlowp::Rescale<12>(e).raw();
    }
    for (int i = 0; i < 256; ++i)
      for (int j = 0; j < 4; ++j) {
        mem[lut + 4 * i + j] = (uint8_t)(E[i] >> (8 * j));
        mem[lut + 1024 + 4 * i + j] = (uint8_t)(S[i] >> (8 * j));
      }
    // G[v] at lut + 2048 + v (word v/4, byte v%4); identity when not remapping
    uint8_t G[256];
    for (int v = 0; v < 256; ++v) {
      if (c.remap == 1) G[v] = (uint8_t)b8(rng);
      else if (c.remap == 2) {  // non-decreasing in the int8 value, like G_m
        const int sv = (int8_t)v;
        G[v] = (uint8_t)(int8_t)(sv / 3 + 40 > 127 ? 127 : sv / 3 + 40);
      } else G[v] = (uint8_t)v;
      mem[lut + 2048 + v] = c.remap ? G[v] : (uint8_t)b8(rng);  // junk when unused
    }

    std::vector<uint8_t> yr(mem.begin() + yg, mem.begin() + yg + ylen + 16);
    std::vector<uint8_t> row(c.cols);
    for (int r = 0; r < c.rows; ++r) {
      for (int k = 0; k < c.cols; ++k) row[k] = G[mem[x + r * xs + k]];
      const uint8_t* in = row.data();
      if (c.rowsum) {
        uint32_t s = 0;
        for (int k = 0; k < c.cols; ++k) s += (uint32_t)S[in[k]];
        for (int j = 0; j < 4; ++j) yr[8 + r * ys + j] = (uint8_t)(s >> (8 * j));
        continue;
      }
      int mx = -128;
      for (int k = 0; k < c.cols; ++k) mx = (int8_t)in[k] > mx ? (int8_t)in[k] : mx;
      int32_t sum = 0;
      for (int k = 0; k < c.cols; ++k) sum += S[(mx - (int8_t)in[k]) & 255];
      int nbits;
      const int32_t scale = get_reciprocal(sum, 12, &nbits);
      const int sh = nbits + 31 - 8;
      if (sh > 31) { fprintf(stderr, "softmax case %zu: sh=%d too large\n", ci, sh); exit(1); }
      for (int k = 0; k < c.cols; ++k) {
        const int d = (mx - (int8_t)in[k]) & 255;
        const uint64_t ab = (uint64_t)(uint32_t)scale * (uint32_t)E[d];
        const int32_t q = (int32_t)((ab + (1u << 30)) >> 31);
        const int32_t mask = (int32_t)((1ll << sh) - 1);
        int32_t v = (q >> sh) + ((q & mask) > (mask >> 1) ? 1 : 0) - 128;
        yr[8 + r * ys + k] = (uint8_t)(v > 127 ? 127 : v);
      }
    }
    const uint32_t flags = (c.rowsum ? 1u : 0u) | (c.remap ? 32u : 0u);
    uint32_t regs[32] = {MEM_BASE + x, (uint32_t)xs, 0, 0, MEM_BASE + y, (uint32_t)ys,
                         MEM_BASE + lut, flags, (uint32_t)c.rows, 0, (uint32_t)c.cols,
                         0, 0, 0, 0, 0, 0, 0};
    for (int i = 0; i < 32; ++i) fprintf(fc, "%08x\n", regs[i]);
    fprintf(fc, "%08x\n%08x\n%08x\n", yg, ylen + 16, 3u);
    for (uint8_t v : yr) fprintf(fe, "%02x\n", v);
    printf("rowop case %zu: %s%s rows=%d cols=%d\n", ci, c.rowsum ? "rowsum" : "softmax",
           c.remap ? " remap" : "", c.rows, c.cols);
  }
  return (int)cs.size();
}

// SPARSE test options of emit_gemm. relu: y's act_min = zp and each channel is
// always active, sometimes active or always zp (percent dead / rare), zp goes
// to zp_out. sparse: flags[6], W in the [group][k][16] layout, x_off = -zp_in.
struct SpOpt {
  bool relu; int dead, rare; int32_t* zp_out;
  bool sparse; int32_t zp_in; int gap;
};

// Y_SUM (flags[8]) for the next emit_gemm: the shift s (0..3), or -1 = off.
// The sum row lies behind Y in the checked region, with guard bytes around it.
static int g_ysum = -1;
// ACC_BIAS (flags[11]) and BIAS_KEEP (flags[12]) for the next emit_gemm: the
// bias banks' contents by channel. With ACC_BIAS nothing may be written.
static bool g_acc = false, g_bkeep = false;
static std::vector<int32_t> g_bbank;

// one GEMM case. keep: X_KEEP, the result uses the previous X (px, pxs), or
// xext (m x k, packed) when given: X that EWISE wrote into the X banks.
// force_plain: -1 = w_off != 0 by the case index (as before), 0 / 1 = forced.
// xflags: extra GEMM flags (8 X_REGB, 16 Y_XBANK); yout: the result rows
// (m x n, packed).
static void emit_gemm(const Case& c, size_t ci, FILE* fc, FILE* fe,
                      std::uniform_int_distribution<int>& b8, uint32_t& px, uint32_t& pxs,
                      const std::vector<uint8_t>* xext, int force_plain,
                      uint32_t xflags = 0, std::vector<uint8_t>* yout = nullptr,
                      const SpOpt* sp = nullptr) {
    const uint32_t xs = c.k + c.x_pad;
    const bool spw = sp && sp->sparse;
    const uint32_t ws = spw ? 16 * c.k + 4 * c.w_pad : (c.trans ? c.n : c.k) + c.w_pad;
    const uint32_t ys = c.n + c.y_pad;
    const uint32_t x = alloc((c.m - 1) * xs + c.k, c.x_mis);
    const uint32_t w = spw ? alloc(((c.n + 15) / 16) * ws, c.w_mis) : c.trans ? alloc((c.k - 1) * ws + c.n, c.w_mis)
                               : alloc((c.n - 1) * ws + c.k, c.w_mis);
    const uint32_t y_len = (c.m - 1) * ys + c.n;
    // pad the y region with guard bytes on both sides
    const bool ysum = g_ysum >= 0;
    const uint32_t yso = y_len + 16 + 32, r_len = ysum ? yso + c.n + 16 : y_len + 16;
    const uint32_t yg = alloc(r_len, c.y_mis);
    const uint32_t y = yg + 8;
    const uint32_t b = alloc(4 * c.n, 0);
    // ext data: 1 -> always -128, 2 -> -128 or 127
    auto val = [&]() -> uint8_t {
      if (c.ext == 1) return 0x80;
      if (c.ext == 2) return (rng() & 1) ? 0x80 : 0x7F;
      return (uint8_t)b8(rng);
    };
    for (uint32_t i = 0; i < (c.m - 1) * xs + c.k; ++i) mem[x + i] = val();
    // keep: the NPU must use the previous X, not this region
    const uint32_t xr = c.keep ? px : x, xrs = c.keep ? pxs : xs;
    px = xr; pxs = xrs;
    const uint32_t wl = spw ? ((c.n + 15) / 16) * ws : c.trans ? (c.k - 1) * ws + c.n : (c.n - 1) * ws + c.k;
    for (uint32_t i = 0; i < wl; ++i) mem[w + i] = val();
    for (uint32_t i = 0; i < r_len; ++i) mem[yg + i] = 0xA5;
    std::uniform_int_distribution<int32_t> bd(-40000, 40000);
    for (int n = 0; n < c.n; ++n) {
      int32_t v = bd(rng);
      if (sp && sp->relu) {
        const int q = (int)(rng() % 100);
        v += q < sp->dead ? -(1 << 27) : q < sp->dead + sp->rare ? -500000 : 0;
      }
      for (int j = 0; j < 4; ++j) mem[b + 4 * n + j] = (uint8_t)(v >> (8 * j));
    }
    // w_off = 0 (packed mode unless transposed) in the even cases and in all
    // cases from 8 on
    const int32_t xo = spw ? -sp->zp_in : c.ext ? -127 : std::uniform_int_distribution<int>(-127, 128)(rng);
    // case 20: X_KEEP in plain mode (w_off != 0, not transposed); case 21:
    // N = 2048 in plain mode (bias address 4g + j up to 1023)
    const bool plain = force_plain >= 0 ? force_plain != 0
                                        : ((ci % 2 && ci < 8) || ci == 20 || ci == 21);
    const int32_t wo = plain ? std::uniform_int_distribution<int>(-127, 128)(rng) : 0;
    const int32_t mult = std::uniform_int_distribution<int32_t>(1 << 30, 0x7FFFFFFF)(rng);
    // ext 1 sums are ~6.7e7: scale them into the int8 range
    const int32_t shift = sp && sp->relu ? -10 : c.ext == 1 ? -19 : std::uniform_int_distribution<int>(-14, 1)(rng);
    const int32_t zp = std::uniform_int_distribution<int>(-128, 127)(rng);
    const int32_t lo = sp && sp->relu ? zp : (ci == 3) ? 0 : -128, hi = 127;
    if (sp && sp->relu) *sp->zp_out = zp;

    // reference result into a copy of the y region
    std::vector<uint8_t> yr(mem.begin() + yg, mem.begin() + yg + r_len);
    std::vector<uint8_t> yv((size_t)c.m * c.n);
    const bool noy = (xflags & 16384u) && !c.trans && wo == 0;   // NO_Y
    std::vector<int32_t> col(c.n, 0);
    int ymin = 127, ymax = -128;
    for (int t = 0; t < c.m; ++t)
      for (int n = 0; n < c.n; ++n) {
        int32_t acc = 0;
        for (int k = 0; k < c.k; ++k) {
          int32_t xv = xext ? (int8_t)(*xext)[(size_t)t * c.k + k] : (int8_t)mem[xr + t * xrs + k];
          int32_t wv = spw ? (int8_t)mem[w + (n / 16) * ws + 16 * k + n % 16] : c.trans ? (int8_t)mem[w + k * ws + n] : (int8_t)mem[w + n * ws + k];
          acc += (xv + ((xflags & 8192u) ? -g_ref[k] : xo)) * (wv + wo);
        }
        if (c.bias) {
          int32_t bv = 0;
          for (int j = 0; j < 4; ++j) bv |= (int32_t)mem[b + 4 * n + j] << (8 * j);
          if (g_bkeep) bv = g_bbank[n];
          acc += bv;
        }
        if (g_acc) { g_bbank.resize(c.n); g_bbank[n] = acc; continue; }
        int32_t v = npu_mbqm(acc, mult, shift) + zp;
        v = v < lo ? lo : (v > hi ? hi : v);
        if (!noy) yr[8 + t * ys + n] = (uint8_t)v;
        yv[(size_t)t * c.n + n] = (uint8_t)v;
        col[n] += v; ymin = std::min(ymin, v); ymax = std::max(ymax, v);
      }
    uint32_t regs[32] = {MEM_BASE + x, xs, MEM_BASE + w, ws, MEM_BASE + y, ys,
                         MEM_BASE + b,
                         (c.bias ? 1u : 0u) | (c.trans ? 2u : 0u) | (c.keep ? 4u : 0u) | xflags,
                         (uint32_t)c.m, (uint32_t)c.k, (uint32_t)c.n,
                         (uint32_t)xo, (uint32_t)wo, (uint32_t)mult, (uint32_t)shift,
                         (uint32_t)zp, (uint32_t)lo, (uint32_t)hi};
    if (sp) regs[31] = (uint32_t)sp->gap << 8;
    // for the testbench: {max, min, 1} of Y, compared with STATUS (the NPU
    // has no register 30)
    if (!g_acc) regs[30] = (uint32_t)(uint8_t)ymax << 24 | (uint32_t)(uint8_t)ymin << 16 | 1u;
    if (g_acc) regs[7] |= 2048u;
    if (g_bkeep) regs[7] |= 4096u;
    if (ysum) {
      const int32_t voff = std::uniform_int_distribution<int>(-127, 128)(rng);
      const int32_t add = (c.m * voff) * (1 << g_ysum), szp = std::uniform_int_distribution<int>(-128, 127)(rng);
      const int32_t sm = std::uniform_int_distribution<int32_t>(1 << 30, 0x7FFFFFFF)(rng);
      const int32_t ssh = std::uniform_int_distribution<int>(c.m > 50 ? -9 : -4, c.m > 50 ? -4 : 1)(rng);
      const uint32_t sr[5] = {MEM_BASE + yg + yso, (uint32_t)add, (uint32_t)sm, (uint32_t)ssh, (uint32_t)szp};
      for (int i = 0; i < 5; ++i) regs[18 + i] = sr[i];
      regs[7] |= 256u | (uint32_t)g_ysum << 9;
      for (int n = 0; n < c.n; ++n) {
        const int32_t v = npu_mbqm(col[n] * (1 << g_ysum) + add, sm, ssh) + szp;
        yr[yso + n] = (uint8_t)(v < -128 ? -128 : v > 127 ? 127 : v);
      }
    }
    for (int i = 0; i < 32; ++i) fprintf(fc, "%08x\n", regs[i]);
    fprintf(fc, "%08x\n%08x\n%08x\n", yg, r_len, 1u);
    for (uint8_t v : yr) fprintf(fe, "%02x\n", v);
    if (yout) {
      *yout = g_acc ? std::vector<uint8_t>((size_t)c.m * c.n, 0) : yv;
    }
    printf("case %zu: m=%d k=%d n=%d trans=%d bias=%d keep=%d xo=%d wo=%d shift=%d xflags=%u\n",
           ci, c.m, c.k, c.n, c.trans, c.bias, c.keep, xo, wo, shift, xflags);
}

// ---------------------------------------------------------------------------
// X bank region B and Y_XBANK (FFN 1 -> FFN 2): the LN engine writes region
// B; a GEMM with X_KEEP | X_REGB uses it while region
// A holds another X; with Y_XBANK (packed) its Y also goes into region A, and
// a GEMM with X_KEEP (region A, K = N) must use that Y. Y_XBANK must do
// nothing in plain mode or without X_REGB.
// ---------------------------------------------------------------------------
static int gen_xregb(FILE* fc, FILE* fe, std::uniform_int_distribution<int>& b8, int base) {
  int n = 0;
  uint32_t px = 0, pxs = 0;
  std::vector<uint8_t> y, y1;
  auto fill = [&](int rows, int cols) { emit_fill(rows, cols, fc, fe, b8, &y); ++n; };
  auto gemm = [&](const Case& c, const std::vector<uint8_t>* xe, int plain, uint32_t xf,
                  std::vector<uint8_t>* out) {
    emit_gemm(c, base + n, fc, fe, b8, px, pxs, xe, plain, xf, out); ++n;
  };
  const uint32_t XB = 8, YX = 16;
  //       m    k     n   trans  bias  xmis wmis ymis xpad wpad ypad ext keep
  // E2: region A holds another X (a normal load) before the fill
  gemm({125, 512, 16, false, true, 0, 0, 0, 0, 0, 0, 0, 0}, nullptr, 0, 0, nullptr);
  // E1: region B filled, FFN 1 (N = 2048: all 2560 words
  // of region A), then FFN 2-like (K = 2048) on region A
  fill(125, 512);
  gemm({125, 512, 2048, false, true, 0, 0, 0, 0, 0, 0, 0, 1}, &y, 0, XB | YX, &y1);
  gemm({125, 2048, 64, false, true, 0, 0, 0, 0, 0, 0, 0, 1}, &y1, 0, 0, nullptr);
  // E4: region B is untouched by region A writes; a normal load then X_KEEP
  gemm({125, 512, 40, false, true, 0, 0, 0, 0, 0, 0, 0, 1}, &y, 0, XB, nullptr);
  gemm({125, 512, 32, false, true, 0, 0, 0, 0, 0, 0, 0, 0}, nullptr, 0, 0, nullptr);
  gemm({125, 512, 48, false, true, 0, 0, 0, 0, 0, 0, 0, 1}, nullptr, 0, 0, nullptr);
  // E5: Y_XBANK in plain mode (w_off != 0), and without X_REGB: region A
  // keeps the X loaded above (the X_KEEP after each uses it)
  gemm({125, 512, 24, false, true, 0, 0, 0, 0, 0, 0, 0, 1}, &y, 1, XB | YX, nullptr);
  gemm({125, 512, 16, false, true, 0, 0, 0, 0, 0, 0, 0, 1}, nullptr, 0, 0, nullptr);
  gemm({125, 512, 16, false, true, 0, 0, 0, 0, 0, 0, 0, 1}, nullptr, 0, YX, nullptr);
  gemm({125, 512, 24, false, true, 0, 0, 0, 0, 0, 0, 0, 1}, nullptr, 0, 0, nullptr);
  // E3: rows not a multiple of 25, N not a multiple of 16: the last group's
  // second segment has 1 byte (N = 1001: its second word is not written) or
  // 6 bytes (N = 1006), misaligned / padded Y
  fill(37, 512);
  gemm({37, 512, 1001, false, false, 0, 0, 3, 0, 0, 5, 0, 1}, &y, 0, XB | YX, &y1);
  gemm({37, 1001, 24, false, true, 0, 0, 0, 0, 0, 0, 0, 1}, &y1, 0, 0, nullptr);
  fill(50, 512);
  gemm({50, 512, 1006, false, true, 0, 0, 1, 0, 0, 2, 0, 1}, &y, 0, XB | YX, &y1);
  gemm({50, 1006, 21, false, false, 1, 0, 2, 3, 0, 1, 0, 1}, &y1, 0, 0, nullptr);
  return n;
}

// ---------------------------------------------------------------------------
// P_OUTER (flags[5], round 49): pass-outer order, pass buffer, packer. Same
// Y as without the flag; it must be ignored with bias, in packed mode and
// with X_KEEP (those cases run the old path).
// ---------------------------------------------------------------------------
static int gen_pouter(FILE* fc, FILE* fe, std::uniform_int_distribution<int>& b8, int base) {
  int n = 0;
  uint32_t px = 0, pxs = 0;
  const uint32_t PO = 32;
  auto gemm = [&](const Case& c, int plain) {
    emit_gemm(c, base + n, fc, fe, b8, px, pxs, nullptr, plain, PO); ++n;
  };
  //       m    k    n   trans  bias  xmis wmis ymis xpad wpad ypad ext keep
  // E1: Q x K^T (folded Q, K: stride 512; Y contiguous), Y misaligned
  gemm({125,  64, 125, false, false, 0, 0, 1, 448, 448, 0}, 1);
  gemm({125,  64, 125, false, false, 2, 1, 6, 448, 448, 0, 2}, 1);
  // E2: P x V (W transposed, folded V and Y: stride 512)
  gemm({125, 125,  64, true,  false, 0, 0, 0, 0, 448, 448}, 1);
  gemm({125, 125,  64, true,  false, 1, 2, 3, 0, 448, 448, 1}, 1);
  // E3: one pass / one group / one channel
  gemm({  1,  64,   1, false, false, 0, 0, 0, 0, 0, 0}, 1);
  gemm({ 25,  32,   8, false, false, 0, 0, 5, 0, 0, 0}, 1);
  gemm({  1, 125,  64, true,  false, 0, 0, 7, 0, 0, 0}, 1);
  // E4: last pass not full, last group 1..7 channels
  gemm({ 26,  64,   9, false, false, 0, 0, 7, 0, 0, 0}, 1);
  gemm({ 37,  50,  15, true,  false, 1, 3, 2, 3, 1, 0}, 1);
  gemm({101,  40, 127, false, false, 0, 0, 1, 0, 0, 0}, 1);
  gemm({ 76,  25,  50, false, false, 3, 0, 4, 1, 0, 0, 2}, 1);
  // E5: NG = 16 and NG * KW = 1024 (the whole W region)
  gemm({ 50, 256, 128, false, false, 0, 0, 0, 0, 0, 0}, 1);
  gemm({ 50, 256, 128, true,  false, 0, 0, 3, 0, 0, 0}, 1);
  // E7: rows not contiguous (Y stride N + 3), misaligned
  gemm({ 60,  33,  21, false, false, 0, 0, 5, 0, 0, 3}, 1);
  gemm({ 30, 100,  40, true,  false, 2, 1, 3, 2, 3, 1}, 1);
  // E6: flag ignored: bias (plain), packed (w_off = 0), X_KEEP after the
  // case before it (same m, k)
  gemm({ 37,  50,  13, false, true,  1, 3, 2, 3, 1, 5}, 1);
  gemm({ 37,  50,  13, false, false, 1, 3, 2, 3, 1, 5}, 0);
  gemm({ 37,  50,  30, true,  false, 3, 2, 1, 1, 2, 3, 0, 1}, 1);
  return n;
}

// ---------------------------------------------------------------------------
// SPARSE (flags[6]): region B filled, FFN 1 with Y_XBANK and a ReLU-like
// output, then FFN 2 on it with columns that are zp in a whole pass skipped.
// ---------------------------------------------------------------------------
static int gen_sparse(FILE* fc, FILE* fe, std::uniform_int_distribution<int>& b8, int base) {
  int n = 0;
  uint32_t px = 0, pxs = 0;
  std::vector<uint8_t> y, y1;
  struct S { int m, k2, n2, dead, rare, gap; uint32_t y_mis, w_mis; int w_pad; bool bias; };
  const S ss[] = {
      {125, 2048, 512, 60, 30, 0, 0, 0, 0, true},   // FFN 2-like
      {125, 2048, 64, 0, 0, 0, 0, 0, 0, true},      // every column used
      {125, 2048, 40, 100, 0, 0, 1, 0, 0, true},    // none used: Y = bias
      {125, 2048, 64, 97, 3, 0, 0, 0, 0, true},     // passes without a used column
      {125, 2048, 64, 30, 30, 2, 0, 0, 0, true},    // holes loaded
      {1, 2048, 512, 90, 0, 0, 0, 0, 0, true},      // [CLS] row only
      {1, 2048, 64, 98, 0, 1, 3, 4, 0, false},
      {37, 1008, 21, 50, 40, 0, 2, 0, 4, false},    // odd sizes
      {50, 512, 96, 80, 10, 1, 0, 8, 8, true},
      {26, 32, 16, 50, 0, 0, 0, 0, 0, true},        // two mask words
      {76, 256, 48, 95, 5, 15, 0, 0, 0, true},
  };
  for (const S& t : ss) {
    int32_t zp = 0;
    const SpOpt o1 = {true, t.dead, t.rare, &zp, false, 0, t.gap};
    emit_fill(t.m, 512, fc, fe, b8, &y); ++n;
    emit_gemm({t.m, 512, t.k2, false, true, 0, 0, 0, 0, 0, 0, 0, 1}, base + n, fc, fe, b8, px, pxs,
              &y, 0, 8 | 16, &y1, &o1); ++n;
    const SpOpt o2 = {false, 0, 0, nullptr, true, zp, t.gap};
    emit_gemm({t.m, t.k2, t.n2, false, t.bias, 0, t.w_mis, t.y_mis, 0, t.w_pad, 0, 0, 1}, base + n,
              fc, fe, b8, px, pxs, &y1, 0, 64, nullptr, &o2); ++n;
    // region A still holds y1: the same X without SPARSE
    emit_gemm({t.m, t.k2, 24, false, true, 0, 0, 0, 0, 0, 0, 0, 1}, base + n, fc, fe, b8, px, pxs,
              &y1, 0, 0, nullptr); ++n;
  }
  return n;
}

// ---------------------------------------------------------------------------
// Y_XBANK_B (flags[7]): a whole FFN block as the driver runs it: LayerNorm
// into region B, FFN 1 (region B -> A), sparse FFN 2 (region A -> B),
// LayerNorm with a from region B.
// ---------------------------------------------------------------------------
static int gen_ffn(FILE* fc, FILE* fe, std::uniform_int_distribution<int>& b8, int base) {
  int n = 0;
  uint32_t px = 0, pxs = 0;
  std::vector<uint8_t> y, y1, y2;
  for (int m : {125, 37, 1}) {
    const int H = m == 125 ? 2048 : 512;   // FFN size
    int32_t zp = 0;
    emit_ln({m, 512, 0, 0, false, true, false, 0, 0, 0, 0, 0, 0}, fc, fe, b8, &y); ++n;
    const SpOpt o1 = {true, 60, 30, &zp, false, 0, 0};
    emit_gemm({m, 512, H, false, true, 0, 0, 0, 0, 0, 0, 0, 1}, base + n, fc, fe, b8, px, pxs, &y,
              0, 8 | 16, &y1, &o1); ++n;
    const SpOpt o2 = {false, 0, 0, nullptr, true, zp, 0};
    emit_gemm({m, H, 512, false, true, 0, 0, 0, 0, 0, 0, 0, 1}, base + n, fc, fe, b8, px, pxs, &y1,
              0, 64 | 128, &y2, &o2); ++n;
    emit_ln({m, 512, 2, 0, false, true, false, 0, 0, 0, 0, 0, 0}, fc, fe, b8, &y2); ++n;
    // a GEMM that loads X from memory, Y into region B; then region A is
    // still that X, and region B that Y
    emit_gemm({m, 256, 256, false, true, 0, 0, 0, 0, 0, 0, 0, 0}, base + n, fc, fe, b8, px, pxs, nullptr,
              0, 128, &y); ++n;
    emit_gemm({m, 256, 40, false, true, 0, 0, 0, 0, 0, 0, 0, 1}, base + n, fc, fe, b8, px, pxs, nullptr,
              0, 0, nullptr); ++n;
    emit_ln({m, 256, 0, 2, false, false, false, 0, 0, 0, 0, 0, 0}, fc, fe, b8, &y); ++n;
  }
  return n;
}

// ---------------------------------------------------------------------------
// Y_SUM (flags[8]): the extra row next to Y; also with Y_XBANK_B / Y_XBANK
// (the banks must not get the row: the GEMM after it uses them).
// ---------------------------------------------------------------------------
static int gen_ysum(FILE* fc, FILE* fe, std::uniform_int_distribution<int>& b8, int base) {
  int n = 0;
  uint32_t px = 0, pxs = 0;
  std::vector<uint8_t> y, y1;
  auto gemm = [&](const Case& c, int s, const std::vector<uint8_t>* xe, uint32_t xf,
                  std::vector<uint8_t>* out) {
    g_ysum = s;
    emit_gemm(c, base + n, fc, fe, b8, px, pxs, xe, 0, xf, out); ++n;
    g_ysum = -1;
  };
  //       m    k    n   trans  bias  xmis wmis ymis xpad wpad ypad ext keep
  gemm({125, 512,  64, false, true,  0, 0, 0, 0, 0, 0}, 1, nullptr, 0, nullptr);
  gemm({125,  25,  96, false, true,  0, 0, 0, 0, 0, 0}, 0, nullptr, 0, nullptr);   // drain-bound
  gemm({125,  64,  41, false, false, 0, 0, 3, 0, 0, 5}, 2, nullptr, 0, nullptr);
  gemm({ 37,  50,  13, false, true,  1, 3, 2, 3, 1, 5}, 3, nullptr, 0, nullptr);
  gemm({ 26,  40, 129, false, true,  0, 0, 5, 0, 0, 0}, 1, nullptr, 0, nullptr);
  gemm({  1, 100,  48, false, true,  0, 0, 0, 0, 0, 0}, 1, nullptr, 0, nullptr);
  gemm({ 50,  25,   8, false, true,  0, 0, 1, 0, 0, 0}, 0, nullptr, 0, nullptr);
  // Y into region B, then a GEMM on region B whose Y goes into region A
  gemm({ 60, 128, 256, false, true,  0, 0, 0, 0, 0, 0}, 1, nullptr, 128, &y);
  gemm({ 60, 256, 128, false, true,  0, 0, 0, 0, 0, 0, 0, 1}, 1, &y, 8 | 16, &y1);
  gemm({ 60, 128,  40, false, true,  0, 0, 0, 0, 0, 0, 0, 1}, -1, &y1, 0, nullptr);
  // ACC_BIAS once or twice, then all rows with the sums as the bias
  auto acc = [&](int k, int nn, bool keep) {
    g_acc = true; g_bkeep = keep;
    gemm({1, k, nn, false, true, 0, 0, 0, 0, 3, 0}, -1, nullptr, 0, nullptr);
    g_acc = false; g_bkeep = true;
  };
  acc(384, 128, false);
  gemm({125, 128, 128, false, true,  0, 0, 0, 384, 384, 0}, -1, nullptr, 0, nullptr);
  g_bkeep = false;
  acc(64, 41, false);
  acc(100, 41, true);
  gemm({ 37,  64,  41, false, true,  1, 2, 3, 0, 0, 1}, 1, nullptr, 0, nullptr);
  g_bkeep = false;
  gemm({ 37,  64,  41, false, true,  0, 0, 0, 0, 0, 0}, -1, nullptr, 0, nullptr);   // loads it again
  return n;
}

// ---------------------------------------------------------------------------
// REF: LayerNorm with a reference row, then GEMMs on it that skip the columns
// equal to it (also as FFN 1 with Y_XBANK, whose own mask is built meanwhile).
// ---------------------------------------------------------------------------
static int gen_ref(FILE* fc, FILE* fe, std::uniform_int_distribution<int>& b8, int base) {
  int n = 0;
  uint32_t px = 0, pxs = 0;
  std::vector<uint8_t> y, y1;
  struct S { int m, cols, flat, n1; };
  const S ss[] = {{125, 512, 50, 2048}, {125, 512, 100, 512}, {125, 512, 1, 512}, {37, 256, 80, 256},
                  {1, 512, 60, 128}, {26, 384, 95, 64}, {100, 512, 90, 1008}};
  for (const S& t : ss) {
    g_flat = t.flat;
    emit_ln({t.m, t.cols, 0, 0, false, true, false, 0, 0, 0, 0, 0, 0}, fc, fe, b8, &y); ++n;
    g_flat = 0;
    int32_t zp = 0;
    const SpOpt o1 = {true, 60, 30, &zp, false, 0, 2};
    emit_gemm({t.m, t.cols, t.n1, false, true, 0, 0, 0, 0, 0, 0, 0, 1}, base + n, fc, fe, b8, px, pxs, &y,
              0, 8 | 16 | 8192, &y1, &o1); ++n;
    const SpOpt o2 = {false, 0, 0, nullptr, true, zp, 2};
    emit_gemm({t.m, t.n1, 64, false, true, 0, 0, 0, 0, 0, 0, 0, 1}, base + n, fc, fe, b8, px, pxs, &y1,
              0, 64, nullptr, &o2); ++n;
    // the mask and the row are still there; with Y_SUM; then the same X without REF
    g_ysum = 1;
    emit_gemm({t.m, t.cols, 41, false, false, 0, 0, 3, 0, 0, 5, 2, 1}, base + n, fc, fe, b8, px, pxs, &y,
              0, 8 | 8192, nullptr); ++n;
    g_ysum = -1;
    emit_gemm({t.m, t.cols, 24, false, true, 0, 0, 0, 0, 0, 0, 0, 1}, base + n, fc, fe, b8, px, pxs, &y,
              0, 8, nullptr); ++n;
  }
  // a LayerNorm without a row in between: back to x + x_off
  emit_ln({125, 512, 0, 0, false, true, false, 0, 0, 0, 0, 0, 0}, fc, fe, b8, &y); ++n;
  emit_gemm({125, 512, 32, false, true, 0, 0, 0, 0, 0, 0, 0, 1}, base + n, fc, fe, b8, px, pxs, &y, 0, 8,
            nullptr); ++n;
  return n;
}

// ---------------------------------------------------------------------------
// NO_Y: memory keeps its old contents (the testbench compares the whole
// region), while the X banks, the Y_SUM row and STATUS get Y as before.
// ---------------------------------------------------------------------------
static int gen_noy(FILE* fc, FILE* fe, std::uniform_int_distribution<int>& b8, int base) {
  int n = 0;
  uint32_t px = 0, pxs = 0;
  std::vector<uint8_t> y, y1, y2;
  const uint32_t NY = 16384;
  struct S { int m, n1, n2, plain; };
  const S ss[] = {{125, 2048, 512, 0}, {125, 512, 256, 0}, {37, 256, 41, 0}, {1, 128, 64, 0}, {26, 96, 40, 1}};  // (K >= 25)
  for (const S& t : ss) {
    emit_ln({t.m, 512, 0, 0, false, true, false, 0, 0, 0, 0, 0, 0}, fc, fe, b8, &y); ++n;
    // FFN 1-like: Y only in region A
    int32_t zp = 0;
    const SpOpt o1 = {true, 60, 30, &zp, false, 0, 2};
    emit_gemm({t.m, 512, t.n1, false, true, 0, 0, 0, 0, 0, 0, 0, 1}, base + n, fc, fe, b8, px, pxs, &y,
              0, 8 | 16 | NY, &y1, &o1); ++n;
    // FFN 2-like on it: Y only in region B, then used from there
    const SpOpt o2 = {false, 0, 0, nullptr, true, zp, 2};
    emit_gemm({t.m, t.n1, t.n2, false, true, 0, 0, 0, 0, 0, 0, 0, 1}, base + n, fc, fe, b8, px, pxs, &y1,
              0, 64 | 128 | NY, &y2, &o2); ++n;
    emit_gemm({t.m, t.n2, 24, false, true, 0, 0, 0, 0, 0, 0, 0, 1}, base + n, fc, fe, b8, px, pxs, &y2,
              0, 8, nullptr); ++n;
    // only the Y_SUM row goes out (misaligned, odd N); then a normal Y again
    g_ysum = n % 4;
    emit_gemm({t.m, 512, 41, false, false, 0, 0, 3, 0, 0, 5, 0, 0}, base + n, fc, fe, b8, px, pxs, nullptr,
              0, NY, nullptr); ++n;
    g_ysum = -1;
    // plain mode ignores the flag
    emit_gemm({t.m, 64, 40, false, t.plain != 0, 0, 0, 0, 0, 0, 0, 0, 0}, base + n, fc, fe, b8, px, pxs, nullptr,
              t.plain, t.plain ? NY : 0u, nullptr); ++n;
  }
  return n;
}

int main() {
  std::vector<Case> cases = {
      // m    k     n   trans  bias  xmis wmis ymis xpad wpad ypad
      {125, 512,  64, false, true,  0, 0, 0, 0, 0, 0},   // FC-like
      { 37,  50,  13, false, false, 1, 3, 2, 3, 1, 5},   // odd everything
      {125, 125,  64, true,  false, 0, 0, 0, 0, 0, 0},   // attn x V (trans)
      {125,  64, 125, false, false, 0, 0, 0, 0, 0, 0},   // Q x K^T
      {  1, 512,   2, false, true,  0, 0, 0, 0, 0, 0},   // classifier
      { 30, 100,  40, false, true,  2, 1, 3, 2, 3, 1},   // several groups
      { 60,  33,  21, true,  true,  3, 2, 1, 1, 2, 3},   // trans, odd
      {125, 2048, 16, false, true,  0, 0, 0, 0, 0, 0},   // K = 2048 (full W region)
      // packed mode (w_off = 0, not transposed): group = 16 channels
      { 50,  64,  25, false, true,  1, 2, 3, 1, 3, 2},   // last group 9 channels
      { 26,  40,  40, false, false, 0, 1, 0, 0, 2, 0},   // last group 8 channels
      {125, 128, 129, false, true,  0, 0, 1, 0, 0, 3},   // last group 1 channel
      {  1, 512,  48, false, true,  0, 0, 0, 0, 0, 0},   // one token
      {125, 2048, 32, false, true,  0, 0, 0, 0, 0, 0, 1},  // largest sums
      { 77, 2048, 24, false, false, 0, 0, 0, 0, 0, 0, 2},  // full-size products, both signs
      { 25, 300,  17, false, true,  0, 0, 0, 0, 0, 0, 2},
      // X_KEEP: Q / K / V-like chain on one X, then odd sizes and a
      // transposed W after a packed one
      {125, 512, 512, false, true,  0, 0, 0, 0, 0, 0},
      {125, 512, 512, false, true,  2, 0, 0, 3, 0, 0, 0, 1},
      {125, 512,  96, false, false, 0, 1, 3, 0, 2, 5, 0, 1},
      { 37,  50,  13, false, true,  1, 3, 2, 3, 1, 5},
      { 37,  50,  30, true,  true,  3, 2, 1, 1, 2, 3, 0, 1},
      { 37,  50,  21, false, false, 0, 0, 0, 0, 0, 0, 2, 1},
      // N = NPU_GEMM_MAX_N (2048) with bias: last bias address 1023 in both
      // banks, plain (case 21: w_off != 0; a transposed W with N = 2048 would
      // need K <= 16, see npu_gemm_supported) and packed (case 22)
      { 25,  32, 2048, false, true,  1, 2, 3, 0, 0, 0},
      {125,  64, 2048, false, true,  0, 0, 0, 0, 0, 0},
  };
  FILE* fc = fopen("cfg.hex", "w");
  FILE* fe = fopen("exp.hex", "w");
  std::uniform_int_distribution<int> b8(-128, 127);
  uint32_t px = 0, pxs = 0;  // previous case's X (for keep cases)
  for (size_t ci = 0; ci < cases.size(); ++ci) {
    const Case& c = cases[ci];
    if (c.keep && (ci == 0 || cases[ci - 1].m != c.m || cases[ci - 1].k != c.k)) {
      fprintf(stderr, "case %zu: keep needs the previous case's m, k\n", ci);
      return 1;
    }
    emit_gemm(c, ci, fc, fe, b8, px, pxs, nullptr, -1);
  }
  int nc = (int)cases.size();
  nc += gen_ln(fc, fe, b8);
  nc += gen_rowop(fc, fe, b8, kRowopCases);
  nc += gen_xregb(fc, fe, b8, 200);
  nc += gen_rowop(fc, fe, b8, kRowopOverlapCases);
  nc += gen_pouter(fc, fe, b8, 300);
  nc += gen_sparse(fc, fe, b8, 400);
  nc += gen_ffn(fc, fe, b8, 500);
  nc += gen_ysum(fc, fe, b8, 600);
  nc += gen_ref(fc, fe, b8, 700);
  nc += gen_noy(fc, fe, b8, 800);
  fclose(fc);
  fclose(fe);
  FILE* fm = fopen("mem.hex", "w");
  for (uint32_t i = 0; i < brk_off && i < MEM_SIZE; ++i)
    if (used[i]) {
      fprintf(fm, "@%x %02x\n", i, mem[i]);
    }
  fclose(fm);
  // the same two images with 32 bytes per entry for tb_npu.v (byte 0 last;
  // bytes nobody set stay xx)
  fm = fopen("mem32.hex", "w");
  for (uint32_t l = 0; l < brk_off && l < MEM_SIZE; l += 32) {
    bool any = false;
    for (int b = 0; b < 32; ++b) any |= used[l + b];
    if (!any) continue;
    fprintf(fm, "@%x ", l / 32);
    for (int b = 31; b >= 0; --b)
      if (used[l + b]) fprintf(fm, "%02x", mem[l + b]); else fprintf(fm, "xx");
    fprintf(fm, "\n");
  }
  fclose(fm);
  FILE* fi = fopen("exp.hex", "r");
  fm = fopen("exp32.hex", "w");
  for (bool more = true; more;) {
    char h[32][4];
    int k = 0;
    while (k < 32 && fscanf(fi, "%2s", h[k]) == 1) ++k;
    more = k == 32;
    if (!k) break;
    for (int b = 31; b >= 0; --b) fprintf(fm, "%s", b < k ? h[b] : "xx");
    fprintf(fm, "\n");
  }
  fclose(fm);
  fclose(fi);
  printf("ncases=%d mem_used=%u\n", nc, brk_off);
  FILE* fn = fopen("ncases.txt", "w");  // run.sh passes it to the TB
  fprintf(fn, "%d\n", nc);
  fclose(fn);
  return 0;
}
