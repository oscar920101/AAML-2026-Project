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
#include "ln_params.h"
#include "tensorflow/lite/kernels/internal/common.h"

namespace {

CfuWord regs[NPU_NUM_REGS + 1];
uint64_t g_ops = 0;
// launch counts, printed at exit when NPU_MODEL_STATS is set
uint64_t g_gemms = 0, g_gemm_keeps = 0, g_gemm_keeps_b = 0, g_gemm_yxbank = 0, g_gemm_yxbankb = 0,
         g_gemm_sparse = 0, g_lns = 0, g_ln_abank = 0, g_ln_bbank = 0, g_gemm_ysum = 0,
         g_gemm_ref = 0, g_gemm_noy = 0;
struct StatsAtExit {
  ~StatsAtExit() {
    if (getenv("NPU_MODEL_STATS"))
      fprintf(stderr,
              "NPU model: %llu GEMMs (%llu X_KEEP, %llu of them from region B; Y_XBANK %llu, "
              "Y_XBANK_B %llu, SPARSE %llu, Y_SUM %llu, REF %llu, NO_Y %llu), %llu LNs (A bank %llu, B bank %llu)\n",
              (unsigned long long)g_gemms, (unsigned long long)g_gemm_keeps,
              (unsigned long long)g_gemm_keeps_b, (unsigned long long)g_gemm_yxbank,
              (unsigned long long)g_gemm_yxbankb, (unsigned long long)g_gemm_sparse,
              (unsigned long long)g_gemm_ysum, (unsigned long long)g_gemm_ref, (unsigned long long)g_gemm_noy,
              (unsigned long long)g_lns, (unsigned long long)g_ln_abank,
              (unsigned long long)g_ln_bbank);
  }
} g_stats_at_exit;

int32_t R32(int i) { return (int32_t)(uint32_t)regs[i]; }

// The GEMM X banks, as the hardware has them: region A holds the X of the
// last GEMM that loaded X, or the Y of a GEMM with Y_XBANK; region B the y of
// an LN launch with NPU_LN_Y_BANK, or the Y of a GEMM with Y_XBANK_B. X_KEEP reuses region A, or region B with X_REGB, so a
// stale reuse shows up as a wrong result.
struct XRegion {
  std::vector<int8_t> x;
  int m = 0, k = 0;
};
XRegion g_xr[2];
bool g_xmask = false;     // region A came from Y_XBANK, zero value g_xmask_zp
int32_t g_xmask_zp = 0;
std::vector<int8_t> g_ref;         // region B's reference row (empty: none)
std::vector<int32_t> g_bias;       // the bias banks (ACC_BIAS, BIAS_KEEP)
int g_ymin = 127, g_ymax = -128;   // of the last GEMM's Y (STATUS)
constexpr int kRegionWords[2] = {NPU_XB_A_WORDS, NPU_XB_B_WORDS};

void xregion_put(int r, const int8_t* src, uint32_t stride, int m, int k) {
  if (r == 0) g_xmask = false;
  else g_ref.clear();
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
  uint32_t ys = (uint32_t)regs[NPU_R_Y_STRIDE];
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
  const bool sparse = (flags & NPU_F_SPARSE) && keep && !wt && (wo & 0x1FF) == 0;
  if (sparse) {
    ++g_gemm_sparse;
    // the hardware skips columns that are g_xmask_zp in a whole pass: only
    // the same as computing them if that is the zero point of this X
    if (reg != 0 || !g_xmask || g_xmask_zp != -xo || K % 16 != 0) {
      fprintf(stderr, "NPU model: SPARSE without a matching Y_XBANK GEMM\n");
      abort();
    }
  }
  // REF: x - ref[k] (region B from an LN launch with its reference row)
  const bool ref = (flags & NPU_F_REF) && reg == 1 && !wt && (wo & 0x1FF) == 0;
  if (ref) {
    ++g_gemm_ref;
    if ((int)g_ref.size() != K || K % 16 != 0) {
      fprintf(stderr, "NPU model: REF without a reference row\n");
      abort();
    }
  }
  const bool ysum = (flags & NPU_F_YSUM) && !wt && (wo & 0x1FF) == 0;
  std::vector<int32_t> col(ysum ? N : 0);
  const bool pk = !wt && (wo & 0x1FF) == 0;
  const bool ab = (flags & NPU_F_ACCBIAS) && pk;
  if (flags & NPU_F_BIAS) {
    if (!(flags & NPU_F_BIASKEEP)) g_bias.assign(bias, bias + N);
    if ((int)g_bias.size() != N || (ab && M != 1)) {
      fprintf(stderr, "NPU model: BIAS_KEEP / ACC_BIAS with N=%d M=%d, bias banks hold %d\n", N, M,
              (int)g_bias.size());
      abort();
    }
  } else {
    if (ab) { fprintf(stderr, "NPU model: ACC_BIAS without bias\n"); abort(); }
    if (flags & NPU_F_POUTER) g_bias.clear();   // the pass buffer
  }
  // NO_Y: Y goes to a buffer; its memory gets a marker value here, so that
  // anything that does read it gives wrong results in the host simulation
  // (with the co-simulation the memory must stay as the RTL leaves it)
  std::vector<int8_t> ybuf;
  if ((flags & NPU_F_NOY) && pk && !ab) {
    ++g_gemm_noy;
#ifndef NPU_COSIM
    for (int t = 0; t < M; ++t) memset(y + (size_t)t * ys, 0x55, N);
#endif
    ybuf.resize((size_t)M * N);
    y = ybuf.data();
    ys = N;
  }
  g_ymin = 127; g_ymax = -128;
  const std::vector<int8_t> refv = g_ref;
  const std::vector<int8_t> xcur = g_xr[reg].x;  // region A may be overwritten by Y
  for (int t = 0; t < M; ++t) {
    const int8_t* xr = &xcur[(size_t)t * K];
    for (int n = 0; n < N; ++n) {
      int32_t acc = 0;
      for (int k = 0; k < K; ++k) {
        const int32_t wv = sparse ? w[(size_t)(n / 16) * ws + 16 * k + n % 16]
                           : wt ? w[(size_t)k * ws + n] : w[(size_t)n * ws + k];
        acc += (xr[k] + (ref ? -refv[k] : xo)) * (wv + wo);
      }
      if (flags & NPU_F_BIAS) acc += g_bias[n];
      if (ab) { g_bias[n] = acc; continue; }
      int32_t v = npu_mbqm(acc, mult, shift) + zp;
      v = v < lo ? lo : (v > hi ? hi : v);
      y[(size_t)t * ys + n] = (int8_t)v;
      g_ymin = v < g_ymin ? v : g_ymin;
      g_ymax = v > g_ymax ? v : g_ymax;
      if (ysum) col[n] += v;
    }
  }
  if (ysum) {
    ++g_gemm_ysum;
    int8_t* const o = (int8_t*)regs[NPU_R_YS_ADDR];
    for (int n = 0; n < N; ++n) {
      const int32_t v = npu_mbqm((col[n] << ((flags >> 9) & 3)) + R32(NPU_R_YS_ADD), R32(NPU_R_YS_MULT),
                                 R32(NPU_R_YS_SHIFT)) + R32(NPU_R_YS_ZP);
      o[n] = (int8_t)(v < -128 ? -128 : (v > 127 ? 127 : v));
    }
  }
  if (yxb) {
    ++g_gemm_yxbank;
    xregion_put(0, y, ys, M, N);
    g_xmask = N % 16 == 0;
    g_xmask_zp = zp;
  } else if ((flags & NPU_F_YXBANKB) && reg == 0 && !wt && (wo & 0x1FF) == 0) {
    ++g_gemm_yxbankb;
    xregion_put(1, y, ys, M, N);
  }
  ++g_ops;
}

void run_ln() {
  const uint32_t flags = (uint32_t)regs[NPU_R_FLAGS];
  const int rows = R32(NPU_R_M), cols = R32(NPU_R_N);
  const bool copy = flags & NPU_LN_COPY;
  const int8_t* a = (const int8_t*)regs[NPU_R_X_ADDR];
  const uint32_t as = (uint32_t)regs[NPU_R_X_STRIDE];
  const int8_t* b = (const int8_t*)regs[NPU_R_W_ADDR];
  const uint32_t bs = (uint32_t)regs[NPU_R_W_STRIDE];
  int8_t* y = (int8_t*)regs[NPU_R_Y_ADDR];
  const uint32_t ys = (uint32_t)regs[NPU_R_Y_STRIDE];
  const int32_t* blk = (const int32_t*)regs[NPU_R_B_ADDR];
  const uintptr_t* tab = (flags & NPU_LN_A_ROWS) ? (const uintptr_t*)regs[NPU_R_K] : nullptr;
  const bool ab = flags & NPU_LN_A_BANK, bb = flags & NPU_LN_B_BANK;
  if (!npu_ln_supported(rows, cols, copy) || (ab && bb) ||
      ((ab || bb) && (g_xr[1].m != rows || g_xr[1].k != cols)) ||
      ((uintptr_t)a & 3) || (!copy && ((uintptr_t)b & 3)) || ((uintptr_t)y & 7)) {
    fprintf(stderr, "NPU model: unsupported LN rows=%d cols=%d flags=%u\n", rows, cols, flags);
    abort();
  }
  ++g_lns;
  if (ab) ++g_ln_abank;
  if (bb) ++g_ln_bbank;
  const std::vector<int8_t> bank = g_xr[1].x;  // y may replace it
  std::vector<int8_t> out((size_t)rows * cols);
  for (int r = 0; r < rows; ++r) {
    const int8_t* ar = ab ? &bank[(size_t)r * cols]
                       : tab ? (const int8_t*)tab[r] : a + ((flags & NPU_LN_A_ONCE) ? 0 : (size_t)r * as);
    const int8_t* br = bb ? &bank[(size_t)r * cols] : b + ((flags & NPU_LN_B_ONCE) ? 0 : (size_t)r * bs);
    if (copy) memcpy(&out[(size_t)r * cols], ar, cols);
    else ln_row_hw(blk, cols, ar, br, &out[(size_t)r * cols]);
  }
  if (flags & NPU_LN_Y_BANK) xregion_put(1, out.data(), cols, rows, cols);
  if (flags & NPU_LN_REF) {
    if (copy || !(flags & NPU_LN_Y_BANK) || cols % 16 != 0) {
      fprintf(stderr, "NPU model: LN with REF needs Y_BANK and a parameter block\n");
      abort();
    }
    const int8_t* r = (const int8_t*)(blk + kLnWords);
    g_ref.assign(r, r + cols);
  }
  if (!(flags & NPU_LN_NO_Y))
    for (int r = 0; r < rows; ++r) memcpy(y + (size_t)r * ys, &out[(size_t)r * cols], cols);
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

#ifdef NPU_COSIM
void rtl_begin(int op, const uintptr_t* regs);
void rtl_end(uint32_t status);
#endif

uint32_t software_cfu_raw(uint32_t funct3, uint32_t funct7, CfuWord rs1,
                          CfuWord rs2) {
  switch (funct3) {
    case 0:
      if (funct7 < NPU_NUM_REGS) regs[funct7] = rs1;
      if (funct7 + 1 < NPU_NUM_REGS) regs[funct7 + 1] = rs2;
      return (uint32_t)rs1 + (uint32_t)rs2 + funct7;  // as NPU.v (stub compute)
    case 1:
#ifdef NPU_COSIM  // the RTL first, on the same memory (rtl_cosim.cc)
      rtl_begin((int)funct7, regs);
#endif
      if (funct7 == NPU_OP_GEMM) run_gemm();
      if (funct7 == NPU_OP_LN) run_ln();
      if (funct7 == NPU_OP_ROWOP) run_rowop();
#ifdef NPU_COSIM
      rtl_end((uint32_t)(uint8_t)g_ymax << 24 | (uint32_t)(uint8_t)g_ymin << 16);
#endif
      return 0;
    case 2:
      return 0;
    default:
      return (uint32_t)(uint8_t)g_ymax << 24 | (uint32_t)(uint8_t)g_ymin << 16;
  }
}
