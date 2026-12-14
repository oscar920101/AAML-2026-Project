// =============================================================================
// gen_tests.cc -- random GEMM test vectors for tb_npu.v
//
// Writes (into the current directory):
//   mem.hex   initial memory image (byte per entry, "@addr" sparse format)
//   cfg.hex   per case: 32 NPU registers + y_region_off + y_region_len + op (32-bit)
//   exp.hex   expected y regions, concatenated (byte per entry)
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

#include "../../Platform/sw/project/npu_ref.h"
#include "fixedpoint/fixedpoint.h"  // gemmlowp (from the TFLM tree, see run.sh)

static const uint32_t MEM_BASE = 0x60000000u;
static const uint32_t MEM_SIZE = 1u << 24;  // 16 MB (tb_npu.v MEM_SIZE)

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
// elementwise cases (op 2)
// ---------------------------------------------------------------------------
struct ECase {
  int mode;           // 0 add, 1 mul, 2 sqd
  int rows, cols;
  bool bca, bcb;      // column broadcast
  int ars, brs;       // row strides (-1 = cols)
  int ys_pad;
  uint32_t amis, bmis, ymis;
  int btab_k;         // > 0: B row table over this many distinct B rows
  int sums;           // 1: also write the int32 row sums, 2: row sums only (no Y)
  int runs;           // > 0 (with btab_k): B row of output row r = (r / runs) % btab_k,
                      // so consecutive rows repeat a B row (reused, not reloaded)
};

static int gen_ewise(FILE* fc, FILE* fe, std::uniform_int_distribution<int>& b8) {
  std::vector<ECase> cs = {
      {0, 125, 512, false, false, -1, -1, 0, 0, 0, 0, 0},   // residual add
      {0, 125, 512, false, false, -1,  0, 0, 0, 0, 0, 0},   // [512] broadcast (sub)
      {1, 125, 512, true,  false,  1, -1, 0, 0, 0, 0, 0},   // [125,1] x [125,512]
      {2, 125, 512, false, true,  -1,  1, 0, 0, 0, 0, 0},   // sqdiff vs mean
      {0, 1000, 125, false, false, -1, 0, 0, 0, 0, 0, 0},   // attention mask add
      {1,   7,  13, false, false, 17, 15, 3, 1, 2, 3, 0},   // odd sizes/alignment
      {0,   3,   5, true,  true,   0,  0, 0, 3, 1, 1, 0},   // scalar op scalar
      {2, 125,   1, false, false,  1,  0, 0, 0, 0, 0, 0},   // [125,1] op scalar
      // B row table (LayerNorm: x * rg[row], xs + t[row], m * rg[row])
      {1, 125, 512, false, false, -1, -1, 0, 0, 0, 0, 22},
      {0, 125, 512, false, false, -1, -1, 0, 0, 0, 0, 81},
      {1,  40, 512, true,  false,  1, -1, 0, 0, 0, 0, 9},
      {2,   7,  13, false, false, 17, 15, 3, 1, 2, 3, 3},   // odd sizes/alignment
      {0, 256,  64, false, true,  -1,  1, 0, 0, 0, 0, 5},   // max rows, B broadcast
      {1,   1, 512, false, false, -1, -1, 0, 0, 0, 0, 1},   // one row
      // row sums (LayerNorm: sum of SQUARED_DIFFERENCE(x, m) per row)
      {2, 125, 512, false, true,  -1,  1, 0, 0, 0, 0, 0, 2},  // sums only
      {0, 125, 512, false, false, -1, -1, 0, 0, 0, 0, 0, 1},  // Y and sums
      {1,   7,  13, false, false, 17, 15, 3, 1, 2, 3, 0, 1},  // odd sizes/alignment
      {0, 300,   5, false, false, -1, -1, 0, 0, 0, 0, 0, 1},  // shortest rows with Y
      {0, 300,   8, false, true,  -1,  1, 0, 1, 0, 0, 0, 1},  // one segment per row
      {2,  30,   3, false, false, -1, -1, 0, 0, 0, 0, 0, 2},  // short rows, sums only
      {1,  40, 512, true,  false,  1, -1, 0, 0, 0, 0, 9, 2},  // with a B row table
      // row stride 0: the input row is loaded once
      {0, 125, 512, false, false,  0, -1, 0, 0, 0, 0, 0, 1},  // row + [125,512], sums
      {0,  50, 512, false, false,  0, -1, 0, 0, 0, 0, 0},     // beta - ms rows
      {1,   9,  13, false, false,  0,  0, 3, 1, 2, 3, 0},     // both, odd sizes
      {0, 256,  64, false, false,  0, -1, 0, 0, 0, 0, 5},     // A once, B row table
      {0, 300,   5, false, false,  0, -1, 0, 0, 0, 0, 0, 1},  // shortest rows, Y and sums
      {2,   7, 300, false, true,   0,  0, 0, 2, 1, 0, 0, 2},  // A once, B scalar, sums only
      // B row table with repeated consecutive entries (loaded once per run)
      {1, 125, 512, false, false, -1, -1, 0, 0, 0, 0, 3, 0, 40},  // x * rg, long runs
      {0, 125, 512, false, false, -1, -1, 0, 0, 0, 0, 50, 1, 2},  // pairs of rows, sums
      {1, 256,  64, true,  false,  1, -1, 0, 0, 0, 0, 1, 0, 1},   // one B row for all
      {2,  37,  13, false, false, 17, 15, 3, 1, 2, 3, 4, 2, 3},   // odd sizes, sums only
      {0, 200,   5, false, false, -1, -1, 0, 0, 1, 0, 7, 1, 1},   // shortest rows, cyclic (no repeats)
  };
  for (size_t ci = 0; ci < cs.size(); ++ci) {
    const ECase& c = cs[ci];
    const int ars = c.ars < 0 ? c.cols : c.ars, brs = c.brs < 0 ? c.cols : c.brs;
    const int ys = c.cols + c.ys_pad;
    const int brows = c.btab_k > 0 ? c.btab_k : c.rows;  // rows stored in B
    const uint32_t alen = (c.rows - 1) * ars + (c.bca ? 1 : c.cols);
    const uint32_t blen = (brows - 1) * brs + (c.bcb ? 1 : c.cols);
    const uint32_t a = alloc(alen, c.amis), b = alloc(blen, c.bmis);
    // B row of output row r: r without a table, else a random stored row
    std::vector<int> brow(c.rows);
    for (int r = 0; r < c.rows; ++r)
      brow[r] = c.btab_k == 0 ? r
                : c.runs > 0 ? (r / c.runs) % c.btab_k
                             : std::uniform_int_distribution<int>(0, c.btab_k - 1)(rng);
    uint32_t tab = 0;
    if (c.btab_k > 0) {
      tab = alloc(4 * c.rows, 0);
      for (int r = 0; r < c.rows; ++r) {
        const uint32_t v = MEM_BASE + b + (uint32_t)(brow[r] * brs);
        for (int j = 0; j < 4; ++j) mem[tab + 4 * r + j] = (uint8_t)(v >> (8 * j));
      }
    }
    const uint32_t ylen = (c.rows - 1) * ys + c.cols;
    // checked region: 8 guard bytes, Y, 8 guard bytes, then (4-aligned) the
    // row sums and 8 more guard bytes
    const uint32_t sum_off = ((16 + ylen + c.ymis + 3) & ~3u) - c.ymis;
    const uint32_t rlen = c.sums ? sum_off + 4 * c.rows + 8 : ylen + 16;
    const uint32_t yg = alloc(rlen, c.ymis), y = yg + 8;
    const uint32_t lut = alloc(2048, 0);
    for (uint32_t i = 0; i < alen; ++i) mem[a + i] = (uint8_t)b8(rng);
    for (uint32_t i = 0; i < blen; ++i) mem[b + i] = (uint8_t)b8(rng);
    for (uint32_t i = 0; i < rlen; ++i) mem[yg + i] = 0x5A;
    int32_t LA[256], LB[256];
    const int32_t range = c.mode == 1 ? 255 : (c.mode == 2 ? 60000 : (1 << 22));
    std::uniform_int_distribution<int32_t> ld(-range, range);
    for (int i = 0; i < 256; ++i) {
      LA[i] = ld(rng); LB[i] = ld(rng);
      for (int j = 0; j < 4; ++j) {
        mem[lut + 4 * i + j] = (uint8_t)(LA[i] >> (8 * j));
        mem[lut + 1024 + 4 * i + j] = (uint8_t)(LB[i] >> (8 * j));
      }
    }
    const int32_t mult = std::uniform_int_distribution<int32_t>(1 << 30, 0x7FFFFFFF)(rng);
    const int32_t shift = c.mode == 1 ? std::uniform_int_distribution<int>(-10, 0)(rng)
                                      : std::uniform_int_distribution<int>(-28, -16)(rng);
    const int32_t zp = std::uniform_int_distribution<int>(-128, 127)(rng);
    const int32_t lo = -128, hi = 127;
    std::vector<uint8_t> yr(mem.begin() + yg, mem.begin() + yg + rlen);
    for (int r = 0; r < c.rows; ++r) {
      int32_t rsum = 0;
      for (int k = 0; k < c.cols; ++k) {
        const uint8_t av = mem[a + r * ars + (c.bca ? 0 : k)];
        const uint8_t bv = mem[b + brow[r] * brs + (c.bcb ? 0 : k)];
        int32_t v;
        if (c.mode == 0) v = (int32_t)((uint32_t)LA[av] + (uint32_t)LB[bv]);
        else if (c.mode == 1) v = LA[av] * LB[bv];
        else { int32_t d = LA[av] + LB[bv]; v = (int32_t)((uint32_t)d * (uint32_t)d); }
        int32_t o = npu_mbqm(v, mult, shift) + zp;
        o = o < lo ? lo : (o > hi ? hi : o);
        if (c.sums != 2) yr[8 + r * ys + k] = (uint8_t)o;
        rsum += (int8_t)o;
      }
      if (c.sums)
        for (int j = 0; j < 4; ++j) yr[sum_off + 4 * r + j] = (uint8_t)((uint32_t)rsum >> (8 * j));
    }
    const uint32_t flags = (c.bca ? 1u : 0u) | (c.bcb ? 2u : 0u) | ((uint32_t)c.mode << 2) |
                           (c.btab_k > 0 ? 32u : 0u) | (c.sums ? 64u : 0u) |
                           (c.sums == 2 ? 128u : 0u);
    uint32_t regs[32] = {MEM_BASE + a, (uint32_t)ars, MEM_BASE + b, (uint32_t)brs,
                         MEM_BASE + y, (uint32_t)ys, MEM_BASE + lut, flags,
                         (uint32_t)c.rows, c.btab_k > 0 ? MEM_BASE + tab : 0u,
                         (uint32_t)c.cols, c.sums ? MEM_BASE + yg + sum_off : 0u, 0,
                         (uint32_t)mult, (uint32_t)shift, (uint32_t)zp, (uint32_t)lo, (uint32_t)hi};
    for (int i = 0; i < 32; ++i) fprintf(fc, "%08x\n", regs[i]);
    fprintf(fc, "%08x\n%08x\n%08x\n", yg, rlen, 2u);
    for (uint8_t v : yr) fprintf(fe, "%02x\n", v);
    printf("ewise case %zu: mode=%d rows=%d cols=%d btab=%d sums=%d\n", ci, c.mode, c.rows,
           c.cols, c.btab_k, c.sums);
  }
  return (int)cs.size();
}

// ---------------------------------------------------------------------------
// fused LayerNorm cases (op 2, flags[8]): x = ADD(a, b) to Y, m from the row
// sum of x by the thresholds T, S[r] = {m, row sum of SQD(x, m)}
// ---------------------------------------------------------------------------
struct LCase {
  int rows, cols;
  int ars;            // A row stride (-1 = cols, 0 = one row for all)
  int ys_pad;
  uint32_t amis, bmis, ymis;
  int tmode;          // T: 0 random sorted over the sum range, 1 mean-like
                      // steps (k - 127) * cols / 3, 2 all INT32_MIN (m = 127),
                      // 3 all INT32_MAX (m = -128), 4 many equal steps
};

static int gen_lnf(FILE* fc, FILE* fe, std::uniform_int_distribution<int>& b8) {
  std::vector<LCase> cs = {
      {125, 512, -1, 0, 0, 0, 0, 1},   // LayerNorm residual add
      {125, 512,  0, 0, 0, 0, 0, 0},   // A row stride 0 (uniform attention)
      {  7,  13, 17, 3, 1, 2, 3, 0},   // odd sizes and alignment
      {  1, 512, -1, 0, 0, 0, 0, 1},   // one row
      {  2,   5, -1, 0, 0, 0, 0, 0},   // shortest rows
      {300,   8, -1, 0, 0, 1, 0, 4},   // many short rows (search back to back)
      {  3,  512, -1, 0, 0, 0, 1, 0},  // longest rows (NPU_EW_MAX_COLS)
      { 40,  64, -1, 0, 0, 0, 0, 2},   // m = 127 everywhere
      { 40,  64, -1, 0, 0, 0, 0, 3},   // m = -128 everywhere
  };
  for (size_t ci = 0; ci < cs.size(); ++ci) {
    const LCase& c = cs[ci];
    const int ars = c.ars < 0 ? c.cols : c.ars, brs = c.cols;
    const int ys = c.cols + c.ys_pad;
    const uint32_t alen = (c.rows - 1) * ars + c.cols;
    const uint32_t blen = (c.rows - 1) * brs + c.cols;
    const uint32_t a = alloc(alen, c.amis), b = alloc(blen, c.bmis);
    const uint32_t ylen = (c.rows - 1) * ys + c.cols;
    const uint32_t sum_off = ((16 + ylen + c.ymis + 3) & ~3u) - c.ymis;
    const uint32_t rlen = sum_off + 4 * c.rows + 8;
    const uint32_t yg = alloc(rlen, c.ymis), y = yg + 8;
    const uint32_t lut = alloc(5120, 0);
    for (uint32_t i = 0; i < alen; ++i) mem[a + i] = (uint8_t)b8(rng);
    for (uint32_t i = 0; i < blen; ++i) mem[b + i] = (uint8_t)b8(rng);
    for (uint32_t i = 0; i < rlen; ++i) mem[yg + i] = 0x5A;
    int32_t L[1280];
    std::uniform_int_distribution<int32_t> l1(-(1 << 22), 1 << 22), l2(-60000, 60000);
    for (int i = 0; i < 512; ++i) L[i] = l1(rng);
    for (int i = 512; i < 1024; ++i) L[i] = l2(rng);
    int32_t* T = L + 1024;
    const int32_t smax = 128 * c.cols;
    std::uniform_int_distribution<int32_t> td(-smax, smax);
    for (int k = 0; k < 255; ++k) {
      if (c.tmode == 0) T[k] = td(rng);
      else if (c.tmode == 1) T[k] = (k - 127) * c.cols / 3;
      else if (c.tmode == 2) T[k] = INT32_MIN;
      else if (c.tmode == 3) T[k] = INT32_MAX;
      else T[k] = ((k - 127) / 16) * 9;
    }
    std::sort(T, T + 255);
    T[255] = INT32_MAX;
    for (int i = 0; i < 1280; ++i)
      for (int j = 0; j < 4; ++j) mem[lut + 4 * i + j] = (uint8_t)(L[i] >> (8 * j));
    const int32_t mult = std::uniform_int_distribution<int32_t>(1 << 30, 0x7FFFFFFF)(rng);
    const int32_t shift = std::uniform_int_distribution<int>(-28, -16)(rng);
    const int32_t zp = std::uniform_int_distribution<int>(-128, 127)(rng);
    const int32_t mult2 = std::uniform_int_distribution<int32_t>(1 << 30, 0x7FFFFFFF)(rng);
    const int32_t shift2 = std::uniform_int_distribution<int>(-30, -20)(rng);
    const int32_t zp2 = std::uniform_int_distribution<int>(-128, 127)(rng);
    const int32_t lo = -128, hi = 127, lo2 = -128 + (int)(ci % 3), hi2 = 127 - (int)(ci % 2);
    std::vector<uint8_t> yr(mem.begin() + yg, mem.begin() + yg + rlen);
    std::vector<uint8_t> xr(c.cols);
    for (int r = 0; r < c.rows; ++r) {
      int32_t sx = 0;
      for (int k = 0; k < c.cols; ++k) {
        const uint8_t av = mem[a + r * ars + k], bv = mem[b + r * brs + k];
        const int32_t v = (int32_t)((uint32_t)L[av] + (uint32_t)L[256 + bv]);
        int32_t o = npu_mbqm(v, mult, shift) + zp;
        o = o < lo ? lo : (o > hi ? hi : o);
        yr[8 + r * ys + k] = xr[k] = (uint8_t)o;
        sx += (int8_t)o;
      }
      int cnt = 0;
      for (int k = 0; k < 255; ++k) cnt += T[k] <= sx;
      const uint8_t m = (uint8_t)(cnt - 128);
      int32_t sq = 0;
      for (int k = 0; k < c.cols; ++k) {
        const int32_t d = L[512 + xr[k]] + L[768 + m];
        const int32_t v = (int32_t)((uint32_t)d * (uint32_t)d);
        int32_t o = npu_mbqm(v, mult2, shift2) + zp2;
        o = o < lo2 ? lo2 : (o > hi2 ? hi2 : o);
        sq += (int8_t)o;
      }
      const uint32_t w = ((uint32_t)m << 24) | ((uint32_t)sq & 0xFFFFFFu);
      for (int j = 0; j < 4; ++j) yr[sum_off + 4 * r + j] = (uint8_t)(w >> (8 * j));
    }
    uint32_t regs[32] = {MEM_BASE + a, (uint32_t)ars, MEM_BASE + b, (uint32_t)brs,
                         MEM_BASE + y, (uint32_t)ys, MEM_BASE + lut, 256u,
                         (uint32_t)c.rows, 0u, (uint32_t)c.cols, MEM_BASE + yg + sum_off, 0,
                         (uint32_t)mult, (uint32_t)shift, (uint32_t)zp, (uint32_t)lo, (uint32_t)hi,
                         (uint32_t)mult2, (uint32_t)shift2, (uint32_t)zp2, (uint32_t)lo2,
                         (uint32_t)hi2, 0u};
    for (int i = 0; i < 32; ++i) fprintf(fc, "%08x\n", regs[i]);
    fprintf(fc, "%08x\n%08x\n%08x\n", yg, rlen, 2u);
    for (uint8_t v : yr) fprintf(fe, "%02x\n", v);
    printf("lnf case %zu: rows=%d cols=%d ars=%d tmode=%d\n", ci, c.rows, c.cols, ars, c.tmode);
  }
  return (int)cs.size();
}

// ---------------------------------------------------------------------------
// fused LayerNorm with the row dedup (op 2, flags[8] | flags[13]): as
// gen_lnf, plus the D block after the row sums (npu_ewise.v LN_DEDUP; the
// table words are 4 bytes on the NPU). The expected region also covers the
// guard bytes around the D block.
// ---------------------------------------------------------------------------
struct DCase {
  int rows, cols;
  int same;     // 1: every row a copy of row 0 (one pair, k1 = k2 = 1)
  int tmode;    // T: 0 random sorted over the sum range, 1 from the ranks of
                // the row sums (distinct sums get distinct m), 2 all INT32_MAX
  int umode;    // U, Vr: 0 U random sorted over the sq range, Vr in [0, 16);
                // 1 U all INT32_MAX (r = Vr[0]); 2 U from the ranks of the sq
                // values (255 breakpoints when they are distinct), Vr[p] = p;
                // 3 as 2, Vr chosen so that every new pair hashes to slot H or
                // H ^ 256 (long probe chains); 4 U random sorted over the middle
                // third of the sq range (s below U[0] and above U[254]), Vr
                // random; 5 U all INT32_MIN (r = Vr[255])
  uint32_t abase;  // A; B = abase ^ 0x5A5A0000, beta = ~abase
  int need_k2;  // 1: new data until k2 == rows
};

static int gen_lnd(FILE* fc, FILE* fe, std::uniform_int_distribution<int>& b8) {
  std::vector<DCase> cs = {
      {125, 512, 1, 0, 0, 0x10000000u, 0},  // E1 one pair
      {256,  64, 0, 1, 2, 0x20000000u, 1},  // E2 256 pairs, r table nearly full
      {256, 512, 0, 1, 2, 0x28000000u, 1},  // E2 largest offsets (255 * 512)
      {  1, 512, 0, 0, 0, 0x30000000u, 0},  // E3 + E8: M = 1 after full tables
      {125, 512, 0, 0, 0, 0x40000000u, 0},  // E4 model-like
      {  7,  13, 0, 0, 4, 0xFFFFFFF0u, 0},  // E4 odd M and N, A + off wraps
      {200,  64, 0, 1, 3, 0x50000000u, 0},  // E5 long probe chains
      {256,   8, 0, 0, 0, 0x60000000u, 0},  // E6 short rows
      {200,   5, 0, 1, 2, 0x68000000u, 0},  // E6 shortest rows, many pairs
      { 40,  64, 0, 0, 1, 0x70000000u, 0},  // E7 U all INT32_MAX
      { 40,  64, 0, 2, 5, 0x78000000u, 0},  // E7 U all INT32_MIN, m = -128
      {125, 512, 0, 0, 4, 0x80000000u, 0},  // E7 s outside the breakpoints
      {  2,   5, 0, 0, 0, 0x88000000u, 0},  // E8 short, after the above
  };
  for (size_t ci = 0; ci < cs.size(); ++ci) {
    const DCase& c = cs[ci];
    const int R = c.rows, N = c.cols, ys = N;
    const uint32_t xlen = (uint32_t)(R * N);
    const uint32_t a = alloc(xlen, 0), b = alloc(xlen, 0);
    const uint32_t ylen = (R - 1) * ys + N;
    const uint32_t sum_off = (16 + ylen + 3) & ~3u;
    const uint32_t d_off = (sum_off + 4 * R + 8 + 7) & ~7u;  // >= 8 guard bytes
    const int W = (3 * R + 2) & ~1, MP = (R + 7) & ~7;
    const uint32_t d_len = 4 * W + 2 * MP + 8;
    const uint32_t rlen = d_off + d_len + 8;
    const uint32_t yg = alloc(rlen, 0), y = yg + 8;  // yg 64-aligned: D 8-aligned
    const uint32_t lut = alloc(6400, 0);
    const uint32_t A = c.abase, B = c.abase ^ 0x5A5A0000u, beta = ~c.abase;
    const int32_t mult = std::uniform_int_distribution<int32_t>(1 << 30, 0x7FFFFFFF)(rng);
    const int32_t shift = std::uniform_int_distribution<int>(-17, -15)(rng);  // x spread over int8
    const int32_t zp = std::uniform_int_distribution<int>(-128, 127)(rng);
    const int32_t mult2 = std::uniform_int_distribution<int32_t>(1 << 30, 0x7FFFFFFF)(rng);
    const int32_t shift2 = std::uniform_int_distribution<int>(-25, -23)(rng);  // SQD spread
    const int32_t zp2 = std::uniform_int_distribution<int>(-128, 127)(rng);
    const int32_t lo = -128, hi = 127, lo2 = -128 + (int)(ci % 3), hi2 = 127 - (int)(ci % 2);
    int32_t L[1600];
    int32_t* T = L + 1024;
    int32_t* U = L + 1280;
    uint8_t* Vr = (uint8_t*)(L + 1536);  // host is little-endian, as the NPU
    std::vector<uint8_t> yr, xr(xlen);
    std::vector<int32_t> sx(R), sq(R);
    std::vector<uint8_t> mm(R);
    std::vector<int> row_ri, row_pi, pair_ri;
    std::vector<uint8_t> ur, um;
    int max_probe = 0, tries = 0;
    for (;;) {
      for (uint32_t i = 0; i < xlen; ++i) mem[a + i] = (uint8_t)b8(rng);
      for (uint32_t i = 0; i < xlen; ++i) mem[b + i] = (uint8_t)b8(rng);
      if (c.same)
        for (int r = 1; r < R; ++r)
          for (int k = 0; k < N; ++k) {
            mem[a + r * N + k] = mem[a + k];
            mem[b + r * N + k] = mem[b + k];
          }
      for (uint32_t i = 0; i < rlen; ++i) mem[yg + i] = 0x5A;
      std::uniform_int_distribution<int32_t> l1(-(1 << 22), 1 << 22), l2(-60000, 60000);
      for (int i = 0; i < 512; ++i) L[i] = l1(rng);
      for (int i = 512; i < 1024; ++i) L[i] = l2(rng);
      yr.assign(mem.begin() + yg, mem.begin() + yg + rlen);
      for (int r = 0; r < R; ++r) {  // x and its row sums
        sx[r] = 0;
        for (int k = 0; k < N; ++k) {
          const uint8_t av = mem[a + r * N + k], bv = mem[b + r * N + k];
          const int32_t v = (int32_t)((uint32_t)L[av] + (uint32_t)L[256 + bv]);
          int32_t o = npu_mbqm(v, mult, shift) + zp;
          o = o < lo ? lo : (o > hi ? hi : o);
          yr[8 + r * ys + k] = xr[r * N + k] = (uint8_t)o;
          sx[r] += (int8_t)o;
        }
      }
      // T, sorted, T[255] = INT32_MAX
      if (c.tmode == 1) {
        std::vector<int32_t> uq(sx);
        std::sort(uq.begin(), uq.end());
        uq.erase(std::unique(uq.begin(), uq.end()), uq.end());
        for (int k = 0; k < 255; ++k) T[k] = k + 1 < (int)uq.size() ? uq[k + 1] : INT32_MAX;
      } else {
        const int32_t smax = 128 * N;
        std::uniform_int_distribution<int32_t> td(-smax, smax);
        for (int k = 0; k < 255; ++k) T[k] = c.tmode == 0 ? td(rng) : INT32_MAX;
        std::sort(T, T + 255);
      }
      T[255] = INT32_MAX;
      for (int r = 0; r < R; ++r) {  // m and the SQD row sum
        int cnt = 0;
        for (int k = 0; k < 255; ++k) cnt += T[k] <= sx[r];
        mm[r] = (uint8_t)(cnt - 128);
        sq[r] = 0;
        for (int k = 0; k < N; ++k) {
          const int32_t d = L[512 + xr[r * N + k]] + L[768 + mm[r]];
          const int32_t v = (int32_t)((uint32_t)d * (uint32_t)d);
          int32_t o = npu_mbqm(v, mult2, shift2) + zp2;
          o = o < lo2 ? lo2 : (o > hi2 ? hi2 : o);
          sq[r] += (int8_t)o;
        }
        const uint32_t w = ((uint32_t)mm[r] << 24) | ((uint32_t)sq[r] & 0xFFFFFFu);
        for (int j = 0; j < 4; ++j) yr[sum_off + 4 * r + j] = (uint8_t)(w >> (8 * j));
      }
      // U (sorted, U[255] = INT32_MAX unless all INT32_MIN) and Vr
      const int32_t qmin = *std::min_element(sq.begin(), sq.end());
      const int32_t qmax = *std::max_element(sq.begin(), sq.end());
      for (int p = 0; p < 256; ++p) Vr[p] = (uint8_t)p;
      if (c.umode == 0 || c.umode == 4) {
        const int32_t third = (qmax - qmin) / 3;
        std::uniform_int_distribution<int32_t> ud(c.umode == 0 ? qmin - 2 : qmin + third,
                                                  c.umode == 0 ? qmax + 2 : qmax - third);
        for (int k = 0; k < 255; ++k) U[k] = ud(rng);
        std::sort(U, U + 255);
        for (int p = 0; p < 256; ++p) Vr[p] = (uint8_t)(c.umode == 0 ? (rng() & 15) : (rng() & 255));
      } else if (c.umode == 2 || c.umode == 3) {
        std::vector<int32_t> uq(sq);
        std::sort(uq.begin(), uq.end());
        uq.erase(std::unique(uq.begin(), uq.end()), uq.end());
        for (int k = 0; k < 255; ++k) U[k] = k + 1 < (int)uq.size() ? uq[k + 1] : INT32_MAX;
      } else {
        for (int k = 0; k < 255; ++k) U[k] = c.umode == 1 ? INT32_MAX : INT32_MIN;
        for (int p = 0; p < 256; ++p) Vr[p] = (uint8_t)(rng() & 255);
      }
      U[255] = c.umode == 5 ? INT32_MIN : INT32_MAX;
      auto pos_of = [&](int32_t s) {  // the hardware's 8-step search
        int pos = 0;
        for (int i = 7; i >= 0; --i)
          if (U[pos | ((1 << i) - 1)] <= s) pos |= 1 << i;
        return pos;
      };
      auto hash = [](int key) { return (key ^ (key >> 7)) & 511; };
      if (c.umode == 3) {  // r of each new pos: the pair hashes to H or H ^ 256
        const int H = 0x0A5;
        std::vector<bool> set(256, false);
        for (int r = 0; r < R; ++r) {
          const int p = pos_of(sq[r]);
          if (set[p]) continue;
          for (int v = 0; v < 256; ++v) {
            const int h = hash((mm[r] << 8) | v);
            if (h == H || h == (H ^ 256)) { Vr[p] = (uint8_t)v; break; }
          }
          set[p] = true;
        }
      }
      // reference dedup, in order of first appearance; the probe count of a
      // linear-probing table with the RTL's hash (coverage only)
      std::vector<int> r_idx(256, -1), p_idx(65536, -1), slot(512, -1);
      row_ri.clear(); row_pi.clear(); pair_ri.clear(); ur.clear(); um.clear();
      max_probe = 0;
      for (int r = 0; r < R; ++r) {
        const uint8_t rv = Vr[pos_of(sq[r])];
        if (r_idx[rv] < 0) { r_idx[rv] = (int)ur.size(); ur.push_back(rv); }
        const int key = (mm[r] << 8) | rv;
        int h = hash(key), probes = 0;
        while (slot[h] >= 0 && slot[h] != key) { h = (h + 1) & 511; ++probes; }
        slot[h] = key;
        max_probe = std::max(max_probe, probes);
        if (p_idx[key] < 0) {
          p_idx[key] = (int)um.size();
          um.push_back(mm[r]);
          pair_ri.push_back(r_idx[rv]);
        }
        row_ri.push_back(r_idx[rv]);
        row_pi.push_back(p_idx[key]);
      }
      if (!c.need_k2 || (int)um.size() == R) break;
      if (++tries == 100) { fprintf(stderr, "lnd case %zu: no data with k2 = rows\n", ci); exit(1); }
    }
    for (int i = 0; i < 1600; ++i)
      for (int j = 0; j < 4; ++j) mem[lut + 4 * i + j] = (uint8_t)(L[i] >> (8 * j));
    // the D block
    const int k1 = (int)ur.size(), k2 = (int)um.size();
    auto put32 = [&](uint32_t off, uint32_t v) {
      for (int j = 0; j < 4; ++j) yr[off + j] = (uint8_t)(v >> (8 * j));
    };
    for (int i = 0; i < R; ++i) {
      put32(d_off + 4 * i, A + (uint32_t)(row_ri[i] * N));
      put32(d_off + 4 * (R + i), B + (uint32_t)(row_pi[i] * N));
    }
    for (int p = 0; p < W - 2 * R; ++p)
      put32(d_off + 4 * (2 * R + p), p < k2 ? A + (uint32_t)(pair_ri[p] * N) : beta);
    for (int j = 0; j < MP; ++j) {
      yr[d_off + 4 * W + j] = j < k1 ? ur[j] : 0;
      yr[d_off + 4 * W + MP + j] = j < k2 ? um[j] : 0;
    }
    put32(d_off + 4 * W + 2 * MP, (uint32_t)k1);
    put32(d_off + 4 * W + 2 * MP + 4, (uint32_t)k2);
    uint32_t regs[32] = {MEM_BASE + a, (uint32_t)N, MEM_BASE + b, (uint32_t)N,
                         MEM_BASE + y, (uint32_t)ys, MEM_BASE + lut, 256u | 8192u,
                         (uint32_t)R, MEM_BASE + yg + d_off, (uint32_t)N, MEM_BASE + yg + sum_off, A,
                         (uint32_t)mult, (uint32_t)shift, (uint32_t)zp, (uint32_t)lo, (uint32_t)hi,
                         (uint32_t)mult2, (uint32_t)shift2, (uint32_t)zp2, (uint32_t)lo2,
                         (uint32_t)hi2, B, beta};
    for (int i = 0; i < 32; ++i) fprintf(fc, "%08x\n", regs[i]);
    fprintf(fc, "%08x\n%08x\n%08x\n", yg, rlen, 2u);
    for (uint8_t v : yr) fprintf(fe, "%02x\n", v);
    printf("lnd case %zu: rows=%d cols=%d tmode=%d umode=%d k1=%d k2=%d max_probe=%d tries=%d\n",
           ci, R, N, c.tmode, c.umode, k1, k2, max_probe, tries);
  }
  return (int)cs.size();
}

// ---------------------------------------------------------------------------
// chain cases (op 2, flags[9], B row table): xs = op(A, B row) with set 1,
// kept on chip; Y = ADD(xs, C row) with LA2, LB2 and set 2. The table holds
// 2 * rows addresses: B rows, then C rows.
// ---------------------------------------------------------------------------
struct CCase {
  int mode;           // first step: 0 add, 1 mul, 2 sqd
  int rows, cols;
  bool bca;           // A column broadcast
  int ars;            // A row stride (-1 = cols, 0 = one row for all)
  int ys_pad;
  uint32_t amis, bmis, cmis, ymis;
  int bk, bruns;      // B: distinct rows; > 0 runs: row r -> (r / runs) % bk, else random
  int ck, cruns;      // C rows, the same way
  // C once (flags[10]): the result uses C row of row 0 for every row; the
  // table's other C entries point at other rows, so using them is caught
  int conce;
};

// one chain case; xb: also write y into the GEMM X banks (flags[11]; 2:
// region B, flags[12]), and return y (rows x cols, packed) in *yout
static void emit_chain(const CCase& c, size_t ci, FILE* fc, FILE* fe,
                       std::uniform_int_distribution<int>& b8, int xb,
                       std::vector<uint8_t>* yout) {
    const int ars = c.ars < 0 ? c.cols : c.ars;
    const int ys = c.cols + c.ys_pad;
    const uint32_t alen = (c.rows - 1) * ars + (c.bca ? 1 : c.cols);
    const uint32_t a = alloc(alen, c.amis);
    const uint32_t b = alloc((uint32_t)c.bk * c.cols, c.bmis);
    const uint32_t cc = alloc((uint32_t)c.ck * c.cols, c.cmis);
    auto pick = [&](int r, int k, int runs) {
      return runs > 0 ? (r / runs) % k : std::uniform_int_distribution<int>(0, k - 1)(rng);
    };
    std::vector<int> brow(c.rows), crow(c.rows);
    for (int r = 0; r < c.rows; ++r) { brow[r] = pick(r, c.bk, c.bruns); crow[r] = pick(r, c.ck, c.cruns); }
    const uint32_t tab = alloc(8 * c.rows, 0);
    for (int r = 0; r < c.rows; ++r) {
      const uint32_t vb = MEM_BASE + b + (uint32_t)(brow[r] * c.cols);
      const uint32_t vc = MEM_BASE + cc + (uint32_t)(crow[r] * c.cols);
      for (int j = 0; j < 4; ++j) {
        mem[tab + 4 * r + j] = (uint8_t)(vb >> (8 * j));
        mem[tab + 4 * (c.rows + r) + j] = (uint8_t)(vc >> (8 * j));
      }
    }
    const uint32_t ylen = (c.rows - 1) * ys + c.cols;
    const uint32_t rlen = ylen + 16;
    const uint32_t yg = alloc(rlen, c.ymis), y = yg + 8;
    const uint32_t lut = alloc(4096, 0);
    for (uint32_t i = 0; i < alen; ++i) mem[a + i] = (uint8_t)b8(rng);
    for (uint32_t i = 0; i < (uint32_t)c.bk * c.cols; ++i) mem[b + i] = (uint8_t)b8(rng);
    for (uint32_t i = 0; i < (uint32_t)c.ck * c.cols; ++i) mem[cc + i] = (uint8_t)b8(rng);
    for (uint32_t i = 0; i < rlen; ++i) mem[yg + i] = 0x5A;
    int32_t L[1024];
    const int32_t range = c.mode == 1 ? 255 : (c.mode == 2 ? 60000 : (1 << 22));
    std::uniform_int_distribution<int32_t> l1(-range, range), l2(-(1 << 22), 1 << 22);
    for (int i = 0; i < 512; ++i) L[i] = l1(rng);
    for (int i = 512; i < 1024; ++i) L[i] = l2(rng);
    for (int i = 0; i < 1024; ++i)
      for (int j = 0; j < 4; ++j) mem[lut + 4 * i + j] = (uint8_t)(L[i] >> (8 * j));
    const int32_t mult = std::uniform_int_distribution<int32_t>(1 << 30, 0x7FFFFFFF)(rng);
    const int32_t shift = c.mode == 1 ? std::uniform_int_distribution<int>(-10, 0)(rng)
                                      : std::uniform_int_distribution<int>(-28, -16)(rng);
    const int32_t zp = std::uniform_int_distribution<int>(-128, 127)(rng);
    const int32_t mult2 = std::uniform_int_distribution<int32_t>(1 << 30, 0x7FFFFFFF)(rng);
    const int32_t shift2 = std::uniform_int_distribution<int>(-28, -16)(rng);
    const int32_t zp2 = std::uniform_int_distribution<int>(-128, 127)(rng);
    const int32_t lo = -128 + (int)(ci % 2) * 5, hi = 127 - (int)(ci % 3) * 3;
    const int32_t lo2 = -128 + (int)(ci % 3), hi2 = 127 - (int)(ci % 2);
    std::vector<uint8_t> yr(mem.begin() + yg, mem.begin() + yg + rlen);
    if (yout) yout->assign((size_t)c.rows * c.cols, 0);
    for (int r = 0; r < c.rows; ++r)
      for (int k = 0; k < c.cols; ++k) {
        const uint8_t av = mem[a + r * ars + (c.bca ? 0 : k)];
        const uint8_t bv = mem[b + brow[r] * c.cols + k];
        const uint8_t cv = mem[cc + (c.conce ? crow[0] : crow[r]) * c.cols + k];
        int32_t v;
        if (c.mode == 0) v = (int32_t)((uint32_t)L[av] + (uint32_t)L[256 + bv]);
        else if (c.mode == 1) v = L[av] * L[256 + bv];
        else { int32_t d = L[av] + L[256 + bv]; v = (int32_t)((uint32_t)d * (uint32_t)d); }
        int32_t o = npu_mbqm(v, mult, shift) + zp;
        o = o < lo ? lo : (o > hi ? hi : o);
        const int32_t s2 = (int32_t)((uint32_t)L[512 + (uint8_t)o] + (uint32_t)L[768 + cv]);
        int32_t o2 = npu_mbqm(s2, mult2, shift2) + zp2;
        o2 = o2 < lo2 ? lo2 : (o2 > hi2 ? hi2 : o2);
        yr[8 + r * ys + k] = (uint8_t)o2;
        if (yout) (*yout)[(size_t)r * c.cols + k] = (uint8_t)o2;
      }
    const uint32_t flags = (c.bca ? 1u : 0u) | ((uint32_t)c.mode << 2) | 32u | 512u |
                           (c.conce ? 1024u : 0u) | (xb ? 2048u : 0u) | (xb == 2 ? 4096u : 0u);
    uint32_t regs[32] = {MEM_BASE + a, (uint32_t)ars, MEM_BASE + b, 0u,
                         MEM_BASE + y, (uint32_t)ys, MEM_BASE + lut, flags,
                         (uint32_t)c.rows, MEM_BASE + tab, (uint32_t)c.cols, 0u, 0,
                         (uint32_t)mult, (uint32_t)shift, (uint32_t)zp, (uint32_t)lo, (uint32_t)hi,
                         (uint32_t)mult2, (uint32_t)shift2, (uint32_t)zp2, (uint32_t)lo2,
                         (uint32_t)hi2, 0u};
    for (int i = 0; i < 32; ++i) fprintf(fc, "%08x\n", regs[i]);
    fprintf(fc, "%08x\n%08x\n%08x\n", yg, rlen, 2u);
    for (uint8_t v : yr) fprintf(fe, "%02x\n", v);
    printf("chain case %zu: mode=%d rows=%d cols=%d bk=%d ck=%d conce=%d xb=%d\n", ci, c.mode,
           c.rows, c.cols, c.bk, c.ck, c.conce, xb);
}

static int gen_chain(FILE* fc, FILE* fe, std::uniform_int_distribution<int>& b8) {
  std::vector<CCase> cs = {
      {1, 125, 512, false, -1, 0, 0, 0, 0, 0, 3, 40, 10, 0},   // LayerNorm xs + t
      {1, 125, 512, false, -1, 0, 0, 0, 0, 0, 1, 1, 125, 1},   // one rg row, distinct t rows
      {1, 125, 512, false,  0, 0, 0, 0, 0, 0, 2, 0, 3, 0},     // A row stride 0
      {0,   7,  13, false, 17, 3, 1, 2, 3, 1, 3, 0, 4, 0},     // odd sizes and alignment
      {2,  37,  13, true,   1, 1, 2, 1, 0, 3, 4, 3, 5, 2},     // A broadcast, sqd
      {1,   1, 512, false, -1, 0, 0, 0, 0, 0, 1, 0, 1, 0},     // one row
      {0, 256,  64, false, -1, 0, 0, 0, 1, 0, 5, 0, 256, 1},   // max rows
      {1, 256,   5, false, -1, 0, 0, 0, 0, 0, 7, 1, 9, 0},   // shortest rows
      {1,   3,  512, false, -1, 0, 0, 1, 2, 0, 2, 0, 3, 1},    // longest rows (NPU_EW_MAX_COLS)
      {1,  40,   1, false, -1, 0, 0, 0, 0, 0, 2, 0, 2, 0},     // one column
      // C once: LayerNorm t = beta - m * rg (A = m per row, broadcast)
      {1,  50, 512, true,   1, 0, 0, 0, 0, 0, 10, 0, 3, 0, 1},
      {0,   7,  13, false, 17, 3, 1, 2, 3, 1, 3, 0, 4, 0, 1},  // odd sizes and alignment
      {1, 256,   5, false, -1, 0, 0, 0, 1, 0, 7, 1, 9, 0, 1},  // shortest rows, most rows
      {2,   1, 512, true,   1, 0, 0, 0, 0, 0, 1, 0, 2, 0, 1},  // one row, sqd
      {1,  30,  512, true,  1, 0, 0, 0, 2, 0, 4, 2, 2, 1, 1},  // longest rows (NPU_EW_MAX_COLS)
  };
  for (size_t ci = 0; ci < cs.size(); ++ci) emit_chain(cs[ci], ci, fc, fe, b8, false, nullptr);
  return (int)cs.size();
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

// one GEMM case. keep: X_KEEP, the result uses the previous X (px, pxs), or
// xext (m x k, packed) when given: X that EWISE wrote into the X banks.
// force_plain: -1 = w_off != 0 by the case index (as before), 0 / 1 = forced.
// xflags: extra GEMM flags (8 X_REGB, 16 Y_XBANK); yout: the result rows
// (m x n, packed).
static void emit_gemm(const Case& c, size_t ci, FILE* fc, FILE* fe,
                      std::uniform_int_distribution<int>& b8, uint32_t& px, uint32_t& pxs,
                      const std::vector<uint8_t>* xext, int force_plain,
                      uint32_t xflags = 0, std::vector<uint8_t>* yout = nullptr) {
    const uint32_t xs = c.k + c.x_pad;
    const uint32_t ws = (c.trans ? c.n : c.k) + c.w_pad;
    const uint32_t ys = c.n + c.y_pad;
    const uint32_t x = alloc((c.m - 1) * xs + c.k, c.x_mis);
    const uint32_t w = c.trans ? alloc((c.k - 1) * ws + c.n, c.w_mis)
                               : alloc((c.n - 1) * ws + c.k, c.w_mis);
    const uint32_t y_len = (c.m - 1) * ys + c.n;
    // pad the y region with guard bytes on both sides
    const uint32_t yg = alloc(y_len + 16, c.y_mis);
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
    const uint32_t wl = c.trans ? (c.k - 1) * ws + c.n : (c.n - 1) * ws + c.k;
    for (uint32_t i = 0; i < wl; ++i) mem[w + i] = val();
    for (uint32_t i = 0; i < y_len + 16; ++i) mem[yg + i] = 0xA5;
    std::uniform_int_distribution<int32_t> bd(-40000, 40000);
    for (int n = 0; n < c.n; ++n) {
      int32_t v = bd(rng);
      for (int j = 0; j < 4; ++j) mem[b + 4 * n + j] = (uint8_t)(v >> (8 * j));
    }
    // w_off = 0 (packed mode unless transposed) in the even cases and in all
    // cases from 8 on
    const int32_t xo = c.ext ? -127 : std::uniform_int_distribution<int>(-127, 128)(rng);
    // case 20: X_KEEP in plain mode (w_off != 0, not transposed); case 21:
    // N = 2048 in plain mode (bias address 4g + j up to 1023)
    const bool plain = force_plain >= 0 ? force_plain != 0
                                        : ((ci % 2 && ci < 8) || ci == 20 || ci == 21);
    const int32_t wo = plain ? std::uniform_int_distribution<int>(-127, 128)(rng) : 0;
    const int32_t mult = std::uniform_int_distribution<int32_t>(1 << 30, 0x7FFFFFFF)(rng);
    // ext 1 sums are ~6.7e7: scale them into the int8 range
    const int32_t shift = c.ext == 1 ? -19 : std::uniform_int_distribution<int>(-14, 1)(rng);
    const int32_t zp = std::uniform_int_distribution<int>(-128, 127)(rng);
    const int32_t lo = (ci == 3) ? 0 : -128, hi = 127;

    // reference result into a copy of the y region
    std::vector<uint8_t> yr(mem.begin() + yg, mem.begin() + yg + y_len + 16);
    for (int t = 0; t < c.m; ++t)
      for (int n = 0; n < c.n; ++n) {
        int32_t acc = 0;
        for (int k = 0; k < c.k; ++k) {
          int32_t xv = xext ? (int8_t)(*xext)[(size_t)t * c.k + k] : (int8_t)mem[xr + t * xrs + k];
          int32_t wv = c.trans ? (int8_t)mem[w + k * ws + n] : (int8_t)mem[w + n * ws + k];
          acc += (xv + xo) * (wv + wo);
        }
        if (c.bias) {
          int32_t bv = 0;
          for (int j = 0; j < 4; ++j) bv |= (int32_t)mem[b + 4 * n + j] << (8 * j);
          acc += bv;
        }
        int32_t v = npu_mbqm(acc, mult, shift) + zp;
        v = v < lo ? lo : (v > hi ? hi : v);
        yr[8 + t * ys + n] = (uint8_t)v;
      }
    uint32_t regs[32] = {MEM_BASE + x, xs, MEM_BASE + w, ws, MEM_BASE + y, ys,
                         MEM_BASE + b,
                         (c.bias ? 1u : 0u) | (c.trans ? 2u : 0u) | (c.keep ? 4u : 0u) | xflags,
                         (uint32_t)c.m, (uint32_t)c.k, (uint32_t)c.n,
                         (uint32_t)xo, (uint32_t)wo, (uint32_t)mult, (uint32_t)shift,
                         (uint32_t)zp, (uint32_t)lo, (uint32_t)hi};
    for (int i = 0; i < 32; ++i) fprintf(fc, "%08x\n", regs[i]);
    fprintf(fc, "%08x\n%08x\n%08x\n", yg, y_len + 16, 1u);
    for (uint8_t v : yr) fprintf(fe, "%02x\n", v);
    if (yout) {
      yout->assign((size_t)c.m * c.n, 0);
      for (int t = 0; t < c.m; ++t)
        for (int n = 0; n < c.n; ++n) (*yout)[(size_t)t * c.n + n] = yr[8 + t * ys + n];
    }
    printf("case %zu: m=%d k=%d n=%d trans=%d bias=%d keep=%d xo=%d wo=%d shift=%d xflags=%u\n",
           ci, c.m, c.k, c.n, c.trans, c.bias, c.keep, xo, wo, shift, xflags);
}

// ---------------------------------------------------------------------------
// X bank write (chain flags[11]) then a GEMM with X_KEEP: the GEMM must use
// the chain's y (X_ADDR points at fresh random data). Also: a GEMM without
// X_KEEP after it (normal load), and a chain without the flag in between
// (must leave the X banks alone).
// ---------------------------------------------------------------------------
static int gen_xbank(FILE* fc, FILE* fe, std::uniform_int_distribution<int>& b8) {
  int n = 0;
  uint32_t px = 0, pxs = 0;
  std::vector<uint8_t> y, y2;
  auto chain = [&](const CCase& c, bool xb, std::vector<uint8_t>* out) {
    emit_chain(c, 100 + n, fc, fe, b8, xb, out); ++n;
  };
  auto gemm = [&](const Case& c, const std::vector<uint8_t>* xe, int plain) {
    emit_gemm(c, 100 + n, fc, fe, b8, px, pxs, xe, plain); ++n;
  };
  //       mode rows cols  bca  ars ys amis bmis cmis ymis bk br  ck  cr conce
  // LayerNorm-like (xs + t), then a packed FC (Q / V / FFN1)
  chain({1, 125, 512, false, -1, 0, 0, 0, 0, 0, 3, 40, 10, 0}, true, &y);
  gemm({125, 512, 64, false, true, 0, 0, 0, 0, 0, 0, 0, 1}, &y, 0);
  // longest rows (NPU_EW_MAX_COLS = 512), misaligned A and B. The last X
  // bank word (2559) is covered by the K = 2048 GEMM cases.
  chain({1, 125, 512, false, -1, 0, 0, 1, 2, 0, 2, 0, 3, 0}, true, &y);
  gemm({125, 512, 16, false, true, 0, 0, 0, 0, 0, 0, 0, 1}, &y, 0);
  // rows not a multiple of 25, padded / misaligned Y, odd output channels
  chain({0, 37, 512, false, -1, 3, 1, 2, 3, 1, 3, 0, 4, 0}, true, &y);
  gemm({37, 512, 21, false, false, 1, 0, 2, 3, 0, 1, 0, 1}, &y, 0);
  // C once (t = beta - m * rg), then plain mode (w_off != 0)
  chain({1, 50, 512, true, 1, 0, 0, 0, 0, 0, 10, 0, 3, 0, 1}, true, &y);
  gemm({50, 512, 40, false, true, 0, 0, 0, 0, 0, 0, 0, 1}, &y, 1);
  // short rows, transposed W
  chain({2, 26, 64, false, -1, 5, 1, 2, 3, 1, 3, 0, 4, 0}, true, &y);
  gemm({26, 64, 30, true, true, 3, 2, 1, 1, 2, 3, 0, 1}, &y, -1);
  // a GEMM without X_KEEP loads X as usual; X_KEEP after it uses that X
  chain({1, 125, 512, false, -1, 0, 0, 0, 0, 0, 3, 40, 10, 0}, true, &y);
  gemm({125, 512, 32, false, true, 0, 0, 0, 0, 0, 0, 0, 0}, nullptr, 0);
  gemm({125, 512, 48, false, true, 0, 0, 0, 0, 0, 0, 0, 1}, nullptr, 0);
  // a chain without the flag in between leaves the X banks alone
  chain({1, 37, 512, false, -1, 0, 0, 0, 0, 0, 3, 0, 4, 0}, true, &y);
  chain({1, 37, 512, false, -1, 0, 0, 0, 0, 0, 3, 0, 4, 0}, false, &y2);
  gemm({37, 512, 24, false, true, 0, 0, 0, 0, 0, 0, 0, 1}, &y, 0);
  return n;
}

// ---------------------------------------------------------------------------
// X bank region B and Y_XBANK (FFN 1 -> FFN 2): a chain writes region B
// (flags[11] | flags[12]); a GEMM with X_KEEP | X_REGB uses it while region
// A holds another X; with Y_XBANK (packed) its Y also goes into region A, and
// a GEMM with X_KEEP (region A, K = N) must use that Y. Y_XBANK must do
// nothing in plain mode or without X_REGB.
// ---------------------------------------------------------------------------
static int gen_xregb(FILE* fc, FILE* fe, std::uniform_int_distribution<int>& b8, int base) {
  int n = 0;
  uint32_t px = 0, pxs = 0;
  std::vector<uint8_t> y, y1;
  auto chain = [&](const CCase& c, int xb, std::vector<uint8_t>* out) {
    emit_chain(c, base + n, fc, fe, b8, xb, out); ++n;
  };
  auto gemm = [&](const Case& c, const std::vector<uint8_t>* xe, int plain, uint32_t xf,
                  std::vector<uint8_t>* out) {
    emit_gemm(c, base + n, fc, fe, b8, px, pxs, xe, plain, xf, out); ++n;
  };
  const uint32_t XB = 8, YX = 16;
  //       m    k     n   trans  bias  xmis wmis ymis xpad wpad ypad ext keep
  // E2: region A holds another X (a normal load) before the chain
  gemm({125, 512, 16, false, true, 0, 0, 0, 0, 0, 0, 0, 0}, nullptr, 0, 0, nullptr);
  // E1: LayerNorm-like chain into region B, FFN 1 (N = 2048: all 2560 words
  // of region A), then FFN 2-like (K = 2048) on region A
  chain({1, 125, 512, false, -1, 0, 0, 0, 0, 0, 3, 40, 10, 0}, 2, &y);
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
  chain({0, 37, 512, false, -1, 3, 1, 2, 3, 1, 3, 0, 4, 0}, 2, &y);
  gemm({37, 512, 1001, false, false, 0, 0, 3, 0, 0, 5, 0, 1}, &y, 0, XB | YX, &y1);
  gemm({37, 1001, 24, false, true, 0, 0, 0, 0, 0, 0, 0, 1}, &y1, 0, 0, nullptr);
  chain({1, 50, 512, true, 1, 0, 0, 0, 0, 0, 10, 0, 3, 0, 1}, 2, &y);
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
  nc += gen_ewise(fc, fe, b8);
  nc += gen_lnf(fc, fe, b8);
  nc += gen_chain(fc, fe, b8);
  nc += gen_rowop(fc, fe, b8, kRowopCases);
  nc += gen_xbank(fc, fe, b8);
  nc += gen_xregb(fc, fe, b8, 200);
  nc += gen_lnd(fc, fe, b8);
  nc += gen_rowop(fc, fe, b8, kRowopOverlapCases);
  nc += gen_pouter(fc, fe, b8, 300);
  fclose(fc);
  fclose(fe);
  FILE* fm = fopen("mem.hex", "w");
  for (uint32_t i = 0; i < brk_off && i < MEM_SIZE; ++i)
    if (used[i]) {
      fprintf(fm, "@%x %02x\n", i, mem[i]);
    }
  fclose(fm);
  printf("ncases=%d mem_used=%u\n", nc, brk_off);
  FILE* fn = fopen("ncases.txt", "w");  // run.sh passes it to the TB
  fprintf(fn, "%d\n", nc);
  fclose(fn);
  return 0;
}
