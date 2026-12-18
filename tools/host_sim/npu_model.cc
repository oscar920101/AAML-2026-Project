// =============================================================================
// npu_model.cc -- functional C model of NPU.v for host simulation.
// Replaces the CUSTOM-0 instruction (software_cfu_raw) on non-RISC-V builds.
// Addresses are host pointers here; on the board they are DDR addresses.
// =============================================================================
#include <vector>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "cfu.h"
#include "npu.h"
#include "npu_ref.h"
#include "tensorflow/lite/kernels/internal/common.h"

namespace {

CfuWord regs[NPU_NUM_REGS + 1];
uint64_t g_ops = 0;
// launch counts, printed at exit when NPU_MODEL_STATS is set
uint64_t g_gemms = 0, g_gemm_keeps = 0, g_chains = 0, g_chain_c_once = 0, g_chain_xbank = 0;
uint64_t g_gemm_keeps_b = 0, g_gemm_yxbank = 0, g_ln_dedup = 0;
struct StatsAtExit {
  ~StatsAtExit() {
    if (getenv("NPU_MODEL_STATS"))
      fprintf(stderr,
              "NPU model: %llu GEMMs (%llu X_KEEP), %llu chains (%llu C once, %llu X bank)"
              ", X_KEEP from region B %llu, Y_XBANK %llu, LN dedup %llu\n",
              (unsigned long long)g_gemms, (unsigned long long)g_gemm_keeps,
              (unsigned long long)g_chains, (unsigned long long)g_chain_c_once,
              (unsigned long long)g_chain_xbank, (unsigned long long)g_gemm_keeps_b,
              (unsigned long long)g_gemm_yxbank, (unsigned long long)g_ln_dedup);
  }
} g_stats_at_exit;

int32_t R32(int i) { return (int32_t)(uint32_t)regs[i]; }

// The GEMM X banks, as the hardware has them: region A holds the X of the
// last GEMM that loaded X, or the Y of a GEMM with Y_XBANK; region B the y of
// an EWISE chain launch with NPU_EW_X_BANK | NPU_EW_X_BANK_B (region A
// without X_BANK_B). X_KEEP reuses region A, or region B with X_REGB, so a
// stale reuse shows up as a wrong result.
struct XRegion {
  std::vector<int8_t> x;
  int m = 0, k = 0;
};
XRegion g_xr[2];
constexpr int kRegionWords[2] = {NPU_XB_A_WORDS, NPU_XB_B_WORDS};

void xregion_put(int r, const int8_t* src, uint32_t stride, int m, int k) {
  if (npu_xb_words(m, k) > kRegionWords[r]) {
    fprintf(stderr, "NPU model: %d x %d does not fit X bank region %d\n", m, k, r);
    abort();
  }
  g_xr[r].x.resize((size_t)m * k);
  for (int t = 0; t < m; ++t) memcpy(&g_xr[r].x[(size_t)t * k], src + (size_t)t * stride, k);
  g_xr[r].m = m;
  g_xr[r].k = k;
}

void run_gemm() {
  const int8_t* x = (const int8_t*)regs[NPU_R_X_ADDR];
  const uint32_t xs = (uint32_t)regs[NPU_R_X_STRIDE];
  const int8_t* w = (const int8_t*)regs[NPU_R_W_ADDR];
  const uint32_t ws = (uint32_t)regs[NPU_R_W_STRIDE];
  int8_t* y = (int8_t*)regs[NPU_R_Y_ADDR];
  const uint32_t ys = (uint32_t)regs[NPU_R_Y_STRIDE];
  const int32_t* bias = (const int32_t*)regs[NPU_R_B_ADDR];
  const uint32_t flags = (uint32_t)regs[NPU_R_FLAGS];
  const int M = R32(NPU_R_M), K = R32(NPU_R_K), N = R32(NPU_R_N);
  const int32_t xo = R32(NPU_R_X_OFF), wo = R32(NPU_R_W_OFF);
  const int32_t mult = R32(NPU_R_MULT), shift = R32(NPU_R_SHIFT);
  const int32_t zp = R32(NPU_R_ZP), lo = R32(NPU_R_ACT_MIN), hi = R32(NPU_R_ACT_MAX);
  const bool wt = flags & NPU_F_WTRANS;
  if (!npu_gemm_supported(M, K, N, wt)) {
    fprintf(stderr, "NPU model: unsupported GEMM M=%d K=%d N=%d wt=%d\n", M, K, N, wt);
    abort();
  }
  ++g_gemms;
  const bool keep = flags & NPU_F_XKEEP;
  const int reg = keep && (flags & NPU_F_XREGB) ? 1 : 0;
  // Y_XBANK only acts with X_REGB in packed mode (as in npu_gemm.v)
  const bool yxb = (flags & NPU_F_YXBANK) && reg == 1 && !wt && (wo & 0x1FF) == 0;
  if (keep) {
    ++g_gemm_keeps;
    if (reg == 1) ++g_gemm_keeps_b;
    if (g_xr[reg].m != M || g_xr[reg].k != K) {
      fprintf(stderr, "NPU model: X_KEEP (region %d) with M=%d K=%d after M=%d K=%d\n", reg, M,
              K, g_xr[reg].m, g_xr[reg].k);
      abort();
    }
  } else {
    xregion_put(0, x, xs, M, K);
  }
  const std::vector<int8_t> xcur = g_xr[reg].x;  // region A may be overwritten by Y
  for (int t = 0; t < M; ++t) {
    const int8_t* xr = &xcur[(size_t)t * K];
    for (int n = 0; n < N; ++n) {
      int32_t acc = 0;
      for (int k = 0; k < K; ++k) {
        const int32_t wv = wt ? w[(size_t)k * ws + n] : w[(size_t)n * ws + k];
        acc += (xr[k] + xo) * (wv + wo);
      }
      if (flags & NPU_F_BIAS) acc += bias[n];
      int32_t v = npu_mbqm(acc, mult, shift) + zp;
      v = v < lo ? lo : (v > hi ? hi : v);
      y[(size_t)t * ys + n] = (int8_t)v;
    }
  }
  if (yxb) {
    ++g_gemm_yxbank;
    xregion_put(0, y, ys, M, N);
  }
  ++g_ops;
}

// The engine's LA/LB copies: loaded from the LUT address unless KEEP_LUT is
// set, in which case the previous op's tables are used.
int32_t g_ew_lut[1600];

void run_ewise() {
  const int8_t* a = (const int8_t*)regs[NPU_R_X_ADDR];
  const uint32_t as = (uint32_t)regs[NPU_R_X_STRIDE];
  const int8_t* b = (const int8_t*)regs[NPU_R_W_ADDR];
  const uint32_t bs = (uint32_t)regs[NPU_R_W_STRIDE];
  int8_t* y = (int8_t*)regs[NPU_R_Y_ADDR];
  const uint32_t ys = (uint32_t)regs[NPU_R_Y_STRIDE];
  const uint32_t flags = (uint32_t)regs[NPU_R_FLAGS];
  const bool lnf = flags & NPU_EW_LN_FUSE;
  const bool lnc = flags & NPU_EW_CHAIN;
  const bool lnd = lnf && (flags & NPU_EW_LN_DEDUP);
  if (!(flags & NPU_EW_KEEP_LUT))
    memcpy(g_ew_lut, (const int32_t*)regs[NPU_R_B_ADDR],
           (lnf ? (lnd ? 1600 : 1280) : (lnc ? 1024 : 512)) * sizeof(int32_t));
  const int32_t* lut = g_ew_lut;
  const int rows = R32(NPU_R_M), cols = R32(NPU_R_N);
  const int32_t mult = R32(NPU_R_MULT), shift = R32(NPU_R_SHIFT);
  const int32_t zp = R32(NPU_R_ZP), lo = R32(NPU_R_ACT_MIN), hi = R32(NPU_R_ACT_MAX);
  const bool bca = flags & NPU_EW_BCAST_A, bcb = flags & NPU_EW_BCAST_B;
  const uint32_t mode = flags & (3u << 2);
  const uintptr_t* b_rows =
      (flags & NPU_EW_B_ROWS) ? (const uintptr_t*)regs[NPU_R_K] : nullptr;
  int32_t* sums = (flags & (NPU_EW_ROW_SUMS | NPU_EW_LN_FUSE)) ? (int32_t*)regs[NPU_R_X_OFF] : nullptr;
  const bool no_y = flags & NPU_EW_NO_Y;
  if (rows < 1 || rows > NPU_EW_MAX_ROWS || cols < 1 || cols > NPU_EW_MAX_COLS ||
      (b_rows && rows > NPU_EW_MAX_TABLE_ROWS) ||
      (sums && !no_y && cols < NPU_EW_MIN_COLS_SUMS_AND_Y) ||
      (lnf && (mode != NPU_EW_MODE_ADD || b_rows || no_y || (flags & NPU_EW_ROW_SUMS))) ||
      (lnc && (lnf || !b_rows || bcb || no_y || (flags & (NPU_EW_ROW_SUMS | NPU_EW_KEEP_LUT)))) ||
      ((flags & NPU_EW_C_ONCE) && !lnc) ||
      ((flags & NPU_EW_LN_DEDUP) && (!lnf || rows > NPU_EW_MAX_TABLE_ROWS ||
                                     (regs[NPU_R_K] & 7) != 0)) ||
      ((flags & NPU_EW_X_BANK) && (!lnc || rows > NPU_GEMM_MAX_M || cols % 8 != 0 ||
                                   cols < NPU_GEMM_MIN_K))) {
    fprintf(stderr, "NPU model: unsupported EWISE rows=%d cols=%d flags=%u\n", rows, cols, flags);
    abort();
  }
  if (lnc) {
    ++g_chains;
    if (flags & NPU_EW_C_ONCE) ++g_chain_c_once;
    if (flags & NPU_EW_X_BANK) ++g_chain_xbank;
  }
  auto s18 = [](int32_t v) {  // the hardware multiplier sees 18-bit operands
    if (v >= (1 << 17) || v < -(1 << 17)) {
      fprintf(stderr, "NPU model: EWISE operand %d out of 18-bit range\n", v);
      abort();
    }
    return v;
  };
  // LN_DEDUP: r index of each r value, pair index of each key (m, r), and the
  // per-row / per-pair results, numbered in order of first appearance
  std::vector<int> r_idx(lnd ? 256 : 0, -1), p_idx(lnd ? 65536 : 0, -1);
  std::vector<int> row_ri, row_pi, pair_ri;
  std::vector<uint8_t> ur, um;
  for (int r = 0; r < rows; ++r) {
    const int8_t* br = b_rows ? (const int8_t*)b_rows[r] : b + (size_t)r * bs;
    int32_t row_sum = 0;
    for (int c = 0; c < cols; ++c) {
      const int32_t A = lut[(uint8_t)a[(size_t)r * as + (bca ? 0 : c)]];
      const int32_t B = lut[256 + (uint8_t)br[bcb ? 0 : c]];
      int32_t v;
      if (mode == NPU_EW_MODE_ADD) {
        v = (int32_t)((uint32_t)A + (uint32_t)B);
      } else if (mode == NPU_EW_MODE_MUL) {
        v = s18(A) * s18(B);
      } else {
        const int32_t d = s18((int32_t)((uint32_t)A + (uint32_t)B));
        v = (int32_t)((uint32_t)d * (uint32_t)d);
      }
      int32_t o = npu_mbqm(v, mult, shift) + zp;
      o = o < lo ? lo : (o > hi ? hi : o);
      if (lnc) {  // chain mode: y = ADD(o, C row) with LA2, LB2 and the second requant
        // C once: row 0's C row for every row
        const int8_t* cr = (const int8_t*)b_rows[rows + ((flags & NPU_EW_C_ONCE) ? 0 : r)];
        const int32_t s = (int32_t)((uint32_t)lut[512 + (uint8_t)o] + (uint32_t)lut[768 + (uint8_t)cr[c]]);
        int32_t o2 = npu_mbqm(s, R32(NPU_R_MULT2), R32(NPU_R_SHIFT2)) + R32(NPU_R_ZP2);
        const int32_t lo2 = R32(NPU_R_ACT_MIN2), hi2 = R32(NPU_R_ACT_MAX2);
        o2 = o2 < lo2 ? lo2 : (o2 > hi2 ? hi2 : o2);
        y[(size_t)r * ys + c] = (int8_t)o2;
        continue;
      }
      if (!no_y) y[(size_t)r * ys + c] = (int8_t)o;
      row_sum += o;
    }
    if (lnf) {  // m from the thresholds, then the SQD row sum (npu_ewise.v)
      const int32_t* T = lut + 1024;
      int cnt = 0;
      for (int k = 0; k < 255; ++k) cnt += T[k] <= row_sum;
      const uint8_t m = (uint8_t)(cnt - 128);
      const int32_t mult2 = R32(NPU_R_MULT2), shift2 = R32(NPU_R_SHIFT2), zp2 = R32(NPU_R_ZP2);
      const int32_t lo2 = R32(NPU_R_ACT_MIN2), hi2 = R32(NPU_R_ACT_MAX2);
      int32_t sq = 0;
      for (int c = 0; c < cols; ++c) {
        const int32_t d = s18((int32_t)((uint32_t)lut[512 + (uint8_t)y[(size_t)r * ys + c]] +
                                        (uint32_t)lut[768 + m]));
        int32_t o = npu_mbqm((int32_t)((uint32_t)d * (uint32_t)d), mult2, shift2) + zp2;
        o = o < lo2 ? lo2 : (o > hi2 ? hi2 : o);
        sq += o;
      }
      sums[r] = (int32_t)(((uint32_t)m << 24) | ((uint32_t)sq & 0xFFFFFFu));
      if (lnd) {  // r: the hardware's 8-step search over U, then Vr
        const int32_t* U = lut + 1280;
        const uint8_t* Vr = (const uint8_t*)(lut + 1536);
        int pos = 0;
        for (int i = 7; i >= 0; --i) {
          const int bit = 1 << i;
          if (U[pos | (bit - 1)] <= sq) pos |= bit;
        }
        const uint8_t rv = Vr[pos];
        if (r_idx[rv] < 0) {
          r_idx[rv] = (int)ur.size();
          ur.push_back(rv);
        }
        const int key = (m << 8) | rv;
        if (p_idx[key] < 0) {
          p_idx[key] = (int)um.size();
          um.push_back(m);
          pair_ri.push_back(r_idx[rv]);
        }
        row_ri.push_back(r_idx[rv]);
        row_pi.push_back(p_idx[key]);
      }
    } else if (sums) {
      sums[r] = row_sum;
    }
  }
  if (lnd) {  // the D block (npu.h, npu_ewise.v)
    uint8_t* d = (uint8_t*)regs[NPU_R_K];
    const uintptr_t A = (uintptr_t)regs[NPU_R_W_OFF], B = (uintptr_t)regs[NPU_R_DD_B];
    const uintptr_t beta = (uintptr_t)regs[NPU_R_DD_BETA];
    uintptr_t* w = (uintptr_t*)d;
    const int wp = npu_ew_dd_words(rows), mp = npu_ew_dd_mp(rows);
    const int k1 = (int)ur.size(), k2 = (int)um.size();
    for (int i = 0; i < rows; ++i) {
      w[i] = A + (uintptr_t)row_ri[i] * cols;
      w[rows + i] = B + (uintptr_t)row_pi[i] * cols;
    }
    for (int p = 0; p < wp - 2 * rows; ++p) w[2 * rows + p] = p < k2 ? A + (uintptr_t)pair_ri[p] * cols : beta;
    for (int j = 0; j < mp; ++j) {
      d[npu_ew_dd_ur(rows) + j] = j < k1 ? ur[j] : 0;
      d[npu_ew_dd_um(rows) + j] = j < k2 ? um[j] : 0;
    }
    const uint32_t cnt[2] = {(uint32_t)k1, (uint32_t)k2};
    memcpy(d + npu_ew_dd_cnt(rows), cnt, 8);
    ++g_ln_dedup;
  }
  if (flags & NPU_EW_X_BANK)  // y also into the GEMM X banks (M = rows, K = cols)
    xregion_put((flags & NPU_EW_X_BANK_B) ? 1 : 0, y, ys, rows, cols);
  ++g_ops;
}

void run_rowop() {
  const int8_t* x = (const int8_t*)regs[NPU_R_X_ADDR];
  const uint32_t xs = (uint32_t)regs[NPU_R_X_STRIDE];
  uint8_t* y = (uint8_t*)regs[NPU_R_Y_ADDR];
  const uint32_t ys = (uint32_t)regs[NPU_R_Y_STRIDE];
  const int32_t* lut = (const int32_t*)regs[NPU_R_B_ADDR];
  const uint32_t flags = (uint32_t)regs[NPU_R_FLAGS];
  const int rows = R32(NPU_R_M), cols = R32(NPU_R_N);
  if (rows < 1 || rows > NPU_RO_MAX_ROWS || cols < 1 || cols > NPU_RO_MAX_COLS) {
    fprintf(stderr, "NPU model: unsupported ROWOP rows=%d cols=%d\n", rows, cols);
    abort();
  }
  const int32_t* E = lut;
  const int32_t* S = lut + 256;
  // NPU_RO_REMAP: every input byte v becomes G[(uint8)v], G = the 256 bytes
  // after the 512 table words (npu_rowop.v)
  const uint8_t* G = (const uint8_t*)(lut + 512);
  std::vector<int8_t> mapped((flags & NPU_RO_REMAP) ? cols : 0);
  for (int r = 0; r < rows; ++r) {
    const int8_t* in = x + (size_t)r * xs;
    if (flags & NPU_RO_REMAP) {
      for (int c = 0; c < cols; ++c) mapped[c] = (int8_t)G[(uint8_t)in[c]];
      in = mapped.data();
    }
    if (flags & NPU_RO_ROWSUM) {
      uint32_t s = 0;
      for (int c = 0; c < cols; ++c) s += (uint32_t)S[(uint8_t)in[c]];
      for (int j = 0; j < 4; ++j) y[(size_t)r * ys + j] = (uint8_t)(s >> (8 * j));
      continue;
    }
    int mx = -128;
    for (int c = 0; c < cols; ++c) mx = in[c] > mx ? in[c] : mx;
    uint32_t sum = 0;
    for (int c = 0; c < cols; ++c) sum += (uint32_t)S[mx - in[c]];
    int nbits;
    const int32_t scale = tflite::GetReciprocal((int32_t)sum, 12, &nbits);
    const int sh = nbits + 23;
    if ((int32_t)sum <= 0 || sh > 31) {
      fprintf(stderr, "NPU model: ROWOP softmax sum %u out of range\n", sum);
      abort();
    }
    for (int c = 0; c < cols; ++c) {
      const int32_t q = npu_mbqm(E[mx - in[c]], scale, 0);  // SRDHM
      int32_t v = gemmlowp::RoundingDivideByPOT(q, sh) - 128;
      y[(size_t)r * ys + c] = (uint8_t)(int8_t)(v > 127 ? 127 : v);
    }
  }
  ++g_ops;
}

}  // namespace

uint32_t software_cfu_raw(uint32_t funct3, uint32_t funct7, CfuWord rs1,
                          CfuWord rs2) {
  switch (funct3) {
    case 0:
      if (funct7 < NPU_NUM_REGS) regs[funct7] = rs1;
      if (funct7 + 1 < NPU_NUM_REGS) regs[funct7 + 1] = rs2;
      return (uint32_t)rs1 + (uint32_t)rs2 + funct7;  // as NPU.v (stub compute)
    case 1:
      if (funct7 == NPU_OP_GEMM) run_gemm();
      if (funct7 == NPU_OP_EWISE) run_ewise();
      if (funct7 == NPU_OP_ROWOP) run_rowop();
      return 0;
    case 2:
      return 0;
    default:
      return 0;
  }
}
