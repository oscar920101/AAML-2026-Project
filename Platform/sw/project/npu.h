// =============================================================================
// npu.h -- driver for the BERT NPU (see Platform/hw/srcs/NPU.v)
//
// CUSTOM-0 command set
//   funct3 0  REGW   reg[funct7] = rs1, reg[funct7+1] = rs2      (2 cycles);
//                    returns rs1 + rs2 + funct7 (the course stub's scalar
//                    compute, lab menu test `a`; the driver ignores it)
//   funct3 1  START  launch operation funct7 (non-blocking)
//   funct3 2  WAIT   block until idle; returns busy cycles of last op
//   funct3 3  REGR   return status word (bit0 = busy)
//
// GEMM (op 1), int8 x int8 -> int8 with TFLM-exact requantization:
//   for t < M, n < N:
//     acc = sum_{k<K} (X[t*xs + k] + x_off) * (W(n,k) + w_off)   (+ bias[n])
//     W(n,k) = w_trans ? w[k*ws + n] : w[n*ws + k]
//     Y[t*ys + n] = clamp(MBQM(acc, mult, shift) + zp, act_min, act_max)
//   limits: 1 <= M <= 125, 25 <= K <= 2048, 1 <= N <= 4096
//   w_trans additionally needs ceil(N/8) * ceil(K/4) <= 1024
//   X_KEEP (flag 4): X is not read; the X banks still hold the X of the last
//   GEMM that read X, which must have had the same M and K (the driver sets
//   it only when that X is also unchanged in memory, see npu.cc)
//   X banks: region A (2560 words a bank; X loads, Y_XBANK) and region B
//   (1024 words a bank; EWISE X_BANK). Region of M x K: ceil(M/25)*ceil(K/4).
//   X_REGB (flag 8, with X_KEEP): X from region B instead of region A.
//   Y_XBANK (flag 16, with X_REGB, packed: !w_trans and w_off == 0): Y also
//   goes into region A as the X of a GEMM with M = M, K = N.
//   P_OUTER (flag 32, plain: w_trans or w_off != 0; no bias, no X_KEEP,
//   N <= 128, ceil(N/8) * ceil(K/4) <= 1024): same Y; W is loaded first and
//   X pass by pass under the compute, and Y goes out row by row as whole
//   32-byte lines (round 49). Ignored by the hardware outside those cases.
// =============================================================================
#ifndef PLATFORM_SW_PROJECT_NPU_H_
#define PLATFORM_SW_PROJECT_NPU_H_

#include <stddef.h>
#include <stdint.h>

#include "cfu.h"

// ---- register map (numeric literals: they are pasted into .insn) ----
#define NPU_R_X_ADDR 0
#define NPU_R_X_STRIDE 1
#define NPU_R_W_ADDR 2
#define NPU_R_W_STRIDE 3
#define NPU_R_Y_ADDR 4
#define NPU_R_Y_STRIDE 5
#define NPU_R_B_ADDR 6
#define NPU_R_FLAGS 7
#define NPU_R_M 8
#define NPU_R_K 9
#define NPU_R_N 10
#define NPU_R_X_OFF 11
#define NPU_R_W_OFF 12
#define NPU_R_MULT 13
#define NPU_R_SHIFT 14
#define NPU_R_ZP 15
#define NPU_R_ACT_MIN 16
#define NPU_R_ACT_MAX 17
#define NPU_R_MULT2 18     // EWISE LN_FUSE: requant of the SQD rows
#define NPU_R_SHIFT2 19
#define NPU_R_ZP2 20
#define NPU_R_ACT_MIN2 21
#define NPU_R_ACT_MAX2 22
#define NPU_R_DD_B 23       // EWISE LN_DEDUP: base of the t rows (A base: W_OFF, D: K)
#define NPU_R_DD_BETA 24    // EWISE LN_DEDUP: beta row address
#define NPU_NUM_REGS 32

#define NPU_F_BIAS 1u
#define NPU_F_WTRANS 2u
#define NPU_F_XKEEP 4u
#define NPU_F_XREGB 8u
#define NPU_F_YXBANK 16u
#define NPU_F_POUTER 32u  // pass-outer order + packed write-back (see npu_gemm_launch)
#define NPU_XB_A_WORDS 2560   // words per bank in X bank region A
#define NPU_XB_B_WORDS 1024   // ... in region B
// words per bank an M x K X takes in the X banks
inline int npu_xb_words(int m, int k) { return ((m + 24) / 25) * ((k + 3) / 4); }

#define NPU_OP_GEMM 1
#define NPU_OP_EWISE 2

// EWISE (op 2), output [rows][cols] int8:
//   a = A[r*a_stride + (a_bcast ? 0 : c)], b likewise
//   ADD: v = LA[a] + LB[b];  MUL: v = LA[a] * LB[b];  SQD: v = (LA[a] + LB[b])^2
//   Y[r*y_stride + c] = clamp(MBQM(v, mult, shift) + zp, act_min, act_max)
//   LA = lut[0..255], LB = lut[256..511], indexed by (uint8_t)value.
//   MUL / SQD need |operand| < 2^17. Limits: rows <= 4095, cols <= 2048.
//   B_ROWS: row r of B starts at T[r] (T = rows 32-bit addresses at K) instead
//   of B + r*b_stride, so several rows can share one B row. rows <= 256.
//   ROW_SUMS: int32 S[r] (S at X_OFF) = sum_c Y[r][c], the int8 outputs.
//   Together with Y it needs cols >= 5; NO_Y: Y is not written.
//   LN_FUSE (mode ADD, no B_ROWS / ROW_SUMS / NO_Y, cols >= 5): LayerNorm's
//   first steps in one op. Per row: x = the ADD above, written to Y;
//   m = (number of k < 255 with T[k] <= sum_c x[c]) - 128, T = lut[1024..1279]
//   (int32, non-decreasing, T[255] = INT32_MAX); then
//   q[c] = clamp(MBQM((LA2[x[c]] + LB2[m])^2, MULT2, SHIFT2) + ZP2, ACT_MIN2,
//   ACT_MAX2), LA2 = lut[512..767], LB2 = lut[768..1023], |LA2 + LB2| < 2^17;
//   and S[r] = (m << 24) | (sum_c q[c] & 0xFFFFFF) (S at X_OFF). q is not
//   written.
// registers: X_ADDR=A, X_STRIDE, W_ADDR=B, W_STRIDE, Y_ADDR, Y_STRIDE,
//            B_ADDR=lut, FLAGS, M=rows, K=T, N=cols, X_OFF=S, MULT, SHIFT, ZP,
//            ACT_MIN/MAX
#define NPU_EW_BCAST_A 1u
#define NPU_EW_BCAST_B 2u
#define NPU_EW_MODE_ADD (0u << 2)
#define NPU_EW_MODE_MUL (1u << 2)
#define NPU_EW_MODE_SQD (2u << 2)
#define NPU_EW_KEEP_LUT 16u
#define NPU_EW_B_ROWS 32u
#define NPU_EW_ROW_SUMS 64u
#define NPU_EW_NO_Y 128u
#define NPU_EW_LN_FUSE 256u
#define NPU_EW_CHAIN 512u
#define NPU_EW_C_ONCE 1024u  // chain: row 0's C row for every row, read once
#define NPU_EW_X_BANK 2048u  // chain: y also into the GEMM X banks (see NpuEwise::x_bank)
#define NPU_EW_X_BANK_B 4096u  // with X_BANK: into region B (the driver always sets it)
#define NPU_EW_LN_DEDUP 8192u  // with LN_FUSE: also the row dedup (see NpuEwise::ln_dedup)
#define NPU_EW_MIN_COLS_SUMS_AND_Y 5
#define NPU_EW_MAX_ROWS 4095
#define NPU_EW_MAX_COLS 512   // row buffers: 128 words per slot (round 43)
#define NPU_EW_MAX_TABLE_ROWS 256

#define NPU_OP_ROWOP 3

// ROWOP (op 3), rows r < M (<= 4095) of X[r*xs + c], c < N (1..512).
// lut = 512 int32: E = lut[0..255], S = lut[256..511].
//   SOFTMAX (flags 0): mx = max_c x; d = mx - x; sum = sum_c S[d];
//     scale, nbits = GetReciprocal(sum, 12); sh = nbits + 23 (needs sum < 2^28)
//     Y[r*ys + c] = min(RDBPOT(SRDHM(scale, E[d]), sh) - 128, 127)
//     i.e. TFLM int8 softmax with E = exp table, S = E rescaled to Q12.
//   ROWSUM (flags 1): int32 Y[r] (at Y + r*ys) = sum_c S[(uint8_t)x]
// registers: X_ADDR, X_STRIDE, Y_ADDR, Y_STRIDE, B_ADDR=lut, FLAGS, M, N
#define NPU_RO_SOFTMAX 0u
#define NPU_RO_ROWSUM 1u
#define NPU_RO_REMAP 32u  // flag: input bytes through G (256 bytes after the 512 table words)
#define NPU_RO_MAX_ROWS 4095
#define NPU_RO_MAX_COLS 512   // row buffer: 128 words per slot (round 43)
#define NPU_RO_SOFTMAX_MAX_COLS 511  // keeps sum < 2^28 when S <= 2^19

#define NPU_GEMM_MAX_M 125
#define NPU_GEMM_MIN_K 25
#define NPU_GEMM_MAX_K 2048
#define NPU_GEMM_MAX_N 2048   // bias banks: 1024 words each (round 43)

// two registers per instruction: reg[idx] = a, reg[idx+1] = b
#ifndef NPU_TRACE
#define NPU_REGW(idx, a, b) cfu_raw_op(0, idx, (CfuWord)(a), (CfuWord)(b))
#else  // also keep a copy of the registers for the launch trace (npu.cc)
extern uint32_t g_npu_shadow[32];
#define NPU_REGW(idx, a, b)                                   \
  do {                                                        \
    cfu_raw_op(0, idx, (CfuWord)(a), (CfuWord)(b));           \
    g_npu_shadow[(idx) & 31] = (uint32_t)(uintptr_t)(a);      \
    g_npu_shadow[((idx) + 1) & 31] = (uint32_t)(uintptr_t)(b); \
  } while (0)
#endif
#define NPU_START(op) cfu_raw_op(1, op, 0, 0)
#define NPU_WAIT() cfu_raw_op(2, 0, 0, 0)
#define NPU_STATUS() cfu_raw_op(3, 0, 0, 0)

struct NpuGemm {
  const int8_t* x; uint32_t x_stride;
  const int8_t* w; uint32_t w_stride; bool w_trans;
  bool w_const;  // W never written by the CPU (model weights): skip clean
  const int32_t* bias;
  int8_t* y; uint32_t y_stride;
  int m, k, n;
  int32_t x_off, w_off;
  int32_t mult, shift, zp, act_min, act_max;
};

// true if the shape is supported by the hardware
bool npu_gemm_supported(int m, int k, int n, bool w_trans);
// Launch a GEMM and wait for it (handles D-cache maintenance).
void npu_gemm(const NpuGemm& g);

struct NpuEwise {
  const int8_t* a; uint32_t a_stride; bool a_bcast; bool a_const;
  const int8_t* b; uint32_t b_stride; bool b_bcast; bool b_const;
  int8_t* y; uint32_t y_stride;
  int rows, cols;
  uint32_t mode;           // NPU_EW_MODE_*
  const int32_t* lut;      // 512 entries, already written back to memory
  int32_t mult, shift, zp, act_min, act_max;
  // Optional B row table (NPU_EW_B_ROWS): rows entries, b_rows[r] = address
  // of B's row r. b and b_len then give the memory those rows lie in (for
  // cache maintenance); b_stride is unused.
  const uintptr_t* b_rows = nullptr;
  size_t b_len = 0;
  // Optional row sums (NPU_EW_ROW_SUMS): row_sums[r] = sum of output row r.
  // no_y: only the sums are written (y is unused).
  int32_t* row_sums = nullptr;
  bool no_y = false;
  // Optional fused LayerNorm (NPU_EW_LN_FUSE): lut has 1280 entries and
  // row_sums receives the {m, SQD row sum} words; *2 = the SQD requant.
  bool ln_fuse = false;
  int32_t mult2 = 0, shift2 = 0, zp2 = 0, act_min2 = 0, act_max2 = 0;
  // Optional chain (NPU_EW_CHAIN, needs b_rows, rows <= 256): per row, the op
  // of mode with the first requant (kept on chip), then ADD of that and the
  // row's C row with LA2/LB2 (lut has 1024 entries) and the *2 requant, to y.
  // b_rows has 2 * rows entries: B rows, then C rows; c and c_len give the
  // memory the C rows lie in.
  bool chain = false;
  const int8_t* c = nullptr;
  size_t c_len = 0;
  bool c_const = false;
  // chain with NPU_EW_C_ONCE: b_rows[rows] (row 0's C row) is used for every
  // row and read once; the other C entries are not used
  bool c_once = false;
  // chain: y is also written into the GEMM X banks (region B), in the layout
  // a GEMM with M = rows, K = cols loads, so a following GEMM on X = y (same
  // row stride) skips reading X (X_KEEP + X_REGB). Used only when
  // npu_ewise_x_bank_ok().
  bool x_bank = false;
  // fused LayerNorm with NPU_EW_LN_DEDUP (rows <= 256): lut has 1600 entries
  // (+ 256 r thresholds U and 256 r values Vr), and the NPU also numbers the
  // distinct r (ri) and (m, r) pairs (pi) of the rows in order of first
  // appearance and writes the D block (npu_ew_dd_bytes(rows) bytes, 8-byte
  // aligned) to dd_out: row_rg[i] = dd_a + ri(i) * cols, row_t[i] = dd_b +
  // pi(i) * cols, pair_rg[p] = dd_a + ri(pair p) * cols (dd_beta from p =
  // k2 on), ur, um, k1, k2.
  bool ln_dedup = false;
  void* dd_out = nullptr;
  const int8_t* dd_a = nullptr;
  const int8_t* dd_b = nullptr;
  const int8_t* dd_beta = nullptr;
};
// LN_DEDUP's D block for M rows (npu_ewise.v): Wp address words (uintptr_t,
// 32-bit on the board) of row and pair tables (row_rg[M], row_t[M],
// pair_rg[Wp - 2M]), then ur[Mp], um[Mp] bytes and u32 k1, k2.
constexpr int npu_ew_dd_words(int m) { return (3 * m + 2) & ~1; }
constexpr int npu_ew_dd_mp(int m) { return (m + 7) & ~7; }
constexpr size_t npu_ew_dd_ur(int m) { return sizeof(uintptr_t) * (size_t)npu_ew_dd_words(m); }
constexpr size_t npu_ew_dd_um(int m) { return npu_ew_dd_ur(m) + (size_t)npu_ew_dd_mp(m); }
constexpr size_t npu_ew_dd_cnt(int m) { return npu_ew_dd_um(m) + (size_t)npu_ew_dd_mp(m); }
constexpr size_t npu_ew_dd_bytes(int m) { return npu_ew_dd_cnt(m) + 8u; }
// The conditions for NpuEwise::x_bank (chain, Y written, rows <= the GEMM's
// M, cols a multiple of 8 within the GEMM's K range).
inline bool npu_ewise_x_bank_ok(const NpuEwise& e) {
  return e.x_bank && e.chain && !e.no_y && e.rows >= 1 && e.rows <= NPU_GEMM_MAX_M &&
         e.cols % 8 == 0 && e.cols >= NPU_GEMM_MIN_K && e.cols <= NPU_GEMM_MAX_K &&
         npu_xb_words(e.rows, e.cols) <= NPU_XB_B_WORDS;
}
// Launch an elementwise op and wait for it (handles D-cache maintenance,
// including the B row table).
void npu_ewise(const NpuEwise& e);

struct NpuRowop {
  const int8_t* x; uint32_t x_stride; bool x_const;
  void* y; uint32_t y_stride;
  int rows, cols;
  uint32_t mode;           // NPU_RO_SOFTMAX / NPU_RO_ROWSUM, | NPU_RO_REMAP
  const int32_t* lut;      // 512 entries (576 with NPU_RO_REMAP), already written back
};
// Launch a row operation and wait for it (handles D-cache maintenance).
void npu_rowop(const NpuRowop& r);

// Dirty-line tracking. A kernel that only drives the NPU (no CPU stores to
// tensor memory) leaves g_npu_node_npu_only set; npu_note_node_done(), called
// by the interpreter after every node, bumps g_npu_cpu_epoch otherwise. Inputs
// cleaned or produced by the NPU within the same epoch need no cache clean.
extern uint32_t g_npu_cpu_epoch;
extern bool g_npu_node_npu_only;
void npu_note_node_done();

// Deferred WAIT (CPU / NPU overlap). A launch normally waits for the NPU at
// once. npu_defer_next() makes the next launch return right after START,
// leaving the op pending: the CPU goes on (rest of the node, the
// interpreter, the next node's setup) while the NPU runs, writes included:
// the NPU invalidates each D-cache line just before writing it, also while
// the CPU runs. So while an op is pending the CPU must not load or store any
// 32-byte line the op writes (it could cache the line again between the
// invalidation and the NPU's write): not the output, and not the other bytes
// of its partial edge lines either. npu_sync_if_touches() checks a range.
//   npu_sync()        wait for a pending op (no-op if none). Every launch
//                     calls it before writing NPU registers.
//   npu_node_begin()  called by the interpreter before each node: syncs
//                     unless the node's kernel does no CPU access to tensor
//                     or scratch memory before its first launch (which
//                     syncs; AAML_ATTN_PRE reads the mask through
//                     npu_sync_if_touches()) and syncs itself on its CPU
//                     paths: FULLY_CONNECTED and the AAML_* kernels.
// A kernel may defer only its last launch, and only if it touches no tensor
// memory with the CPU after it. -DNPU_NO_DEFER turns deferring off.
void npu_defer_next();
void npu_sync();
void npu_node_begin(int builtin_code, const char* custom_name);
// Syncs if an op is pending and writes any D-cache line of [p, p+len).
void npu_sync_if_touches(const void* p, size_t len);
// -DNPU_TRACE (with -DOP_PROFILE): per-launch NPU trace, aggregated by
// node, engine, flags and size; printed with the op profile (tools/board/npu_trace.py)
void npu_trace_reset();
void npu_trace_print();
// For a CPU kernel whose only stores to live tensor memory are [p, p+len):
// drops just the known-clean records overlapping it, so the node does not
// bump the epoch. Call it on the exact path that made those stores.
void npu_note_cpu_write(const void* p, size_t len);

// Output coherence: by default the NPU invalidates each D-cache line right
// before writing it (hardware coherence port, see npu.cc), so outputs only
// need their partially-written lines cleaned beforehand. Build with
// -DNPU_SW_COHERENCE for a bitstream without that port.
//
// Lower-level pieces for operations made of several NPU calls:
//   npu_prepare_input(p, len)      clean unless known clean
//   npu_prepare_output(p, len, contiguous) -> returns 'inval_after'
//   npu_ewise_launch(e)            run one EWISE op, no cache maintenance
//   npu_finish_output(p, len, inval_after)
void npu_prepare_input(const void* p, size_t len);
bool npu_prepare_output(void* p, size_t len, bool contiguous);
void npu_finish_output(void* p, size_t len, bool inval_after);
void npu_ewise_launch(const NpuEwise& e);
void npu_gemm_launch(const NpuGemm& g);       // one GEMM, no cache maintenance
// Record that [p, p+len) has no dirty D-cache line (e.g. the NPU wrote all of
// it through several launches).
void npu_mark_clean(const void* p, size_t len);

// D-cache maintenance over [p, p+len)
void npu_cache_clean(const void* p, size_t len);
void npu_cache_inval(const void* p, size_t len);

// cycles spent inside NPU ops / cache maintenance (for profiling)
extern uint64_t g_npu_busy_cycles;
extern uint64_t g_npu_cache_cycles;

#endif  // PLATFORM_SW_PROJECT_NPU_H_
