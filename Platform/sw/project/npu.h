// =============================================================================
// npu.h -- driver for the BERT NPU (see Platform/hw/srcs/NPU.v)
//
// CUSTOM-0 command set
//   funct3 0  REGW   reg[funct7] = rs1, reg[funct7+1] = rs2      (2 cycles);
//                    returns rs1 + rs2 + funct7 (the course stub's scalar
//                    compute, lab menu test `a`; the driver ignores it)
//   funct3 1  START  launch operation funct7 (non-blocking)
//   funct3 2  WAIT   block until idle; returns busy cycles of last op
//   funct3 3  REGR   return status word: bit0 = busy; [31:24] / [23:16] = the
//                    largest / smallest int8 of the last GEMM's Y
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
//   (1024 words a bank; the LN engine's Y, Y_XBANK_B). Region of M x K: ceil(M/25)*ceil(K/4).
//   X_REGB (flag 8, with X_KEEP): X from region B instead of region A.
//   Y_XBANK (flag 16, with X_REGB, packed: !w_trans and w_off == 0): Y also
//   goes into region A as the X of a GEMM with M = M, K = N.
//   Y_XBANK_B (flag 128, without X_REGB, packed): the same into region B, where
//   the LN engine can read it.
//   SPARSE (flag 64, with X_KEEP on the region A X that a Y_XBANK GEMM wrote,
//   x_off == -zp of that GEMM, packed): the columns k whose X is the zero
//   point in a whole pass (25 rows) are skipped, and W columns no pass uses are
//   not loaded; Y is the same (each skipped term is 0 * w). W layout:
//   W(n,k) = w[(n / 16) * ws + 16 * k + n % 16] (npu_pack_weights()).
//   Y_SUM (flag 256, packed): one more output row, the product of Y (as int8)
//   with a constant row, e.g. a uniform attention's context:
//     YS[n] = clamp8(MBQM((sum_t Y[t,n] << s) + add, mult, shift) + zp)
//   s = flags[10:9], the rest in registers 18..22.
//   NO_Y (flag 16384, packed): Y is not written to memory, only to the X
//   banks and the Y_SUM row ("Outputs nobody reads from memory" below).
//   STATUS after a GEMM has the smallest / largest Y it wrote.
//   ACC_BIAS (flag 2048, packed, M = 1, with bias): no Y; the bias banks get
//   bias[n] + sum_k instead. BIAS_KEEP (flag 4096, with flag 1): the bias is
//   what the ACC_BIAS launch just before left there.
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
#define NPU_R_YS_ADDR 18  // Y_SUM
#define NPU_R_YS_ADD 19
#define NPU_R_YS_MULT 20
#define NPU_R_YS_SHIFT 21
#define NPU_R_YS_ZP 22
#define NPU_NUM_REGS 32

#define NPU_F_BIAS 1u
#define NPU_F_WTRANS 2u
#define NPU_F_XKEEP 4u
#define NPU_F_XREGB 8u
#define NPU_F_YXBANK 16u
#define NPU_F_SPARSE 64u  // skip X columns that are all zero (see above)
#define NPU_F_YXBANKB 128u  // Y also into X bank region B
#define NPU_F_YSUM 256u     // the sum row (Y_SUM); s in bits 10:9
#define NPU_F_YSUM_SHIFT(s) ((uint32_t)(s) << 9)
#define NPU_F_NOY 16384u
#define NPU_F_ACCBIAS 2048u
#define NPU_F_BIASKEEP 4096u
#define NPU_F_REF 8192u     // x - ref[k] instead of x + x_off (npu_ref_note)
#define NPU_F_POUTER 32u  // pass-outer order + packed write-back (see npu_gemm_launch)
#define NPU_XB_A_WORDS 2560   // words per bank in X bank region A
#define NPU_XB_B_WORDS 1024   // ... in region B
// words per bank an M x K X takes in the X banks
inline int npu_xb_words(int m, int k) { return ((m + 24) / 25) * ((k + 3) / 4); }

#define NPU_OP_GEMM 1
#define NPU_OP_LN 2

// LN (op 2): a whole int8 LayerNorm with its residual ADD, rows x cols, 4
// elements per cycle (npu_ln.v; the arithmetic and the parameter block are
// described there and in ln_params.h):
//   x = ADD(a, b); m = MEAN(x); r = RSQRT(MEAN(SQD(x, m)) + eps);
//   Y = ADD(x * (r * gamma), beta - m * (r * gamma))
// registers: X_ADDR=A, X_STRIDE, W_ADDR=B, W_STRIDE, Y_ADDR, Y_STRIDE,
//            B_ADDR=parameter block, FLAGS, M=rows, K=A row table, N=cols
#define NPU_LN_A_ONCE 1u    // one row of A for all rows
#define NPU_LN_B_ONCE 2u
#define NPU_LN_A_BANK 4u    // A from X bank region B instead of memory
#define NPU_LN_B_BANK 8u    // B from there (not both)
#define NPU_LN_A_ROWS 16u   // row r of A at T[r], T = the addresses at K
#define NPU_LN_COPY 32u     // Y = A (no parameters)
#define NPU_LN_Y_BANK 64u   // Y also into X bank region B
#define NPU_LN_NO_Y 128u    // Y not to memory
#define NPU_LN_REF 256u     // the block has a reference row (with Y_BANK)
#define NPU_LN_MAX_ROWS 125
#define NPU_LN_MIN_COLS 256  // (COPY: 8)
#define NPU_LN_MAX_COLS 512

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
  const int8_t* w_packed = nullptr;  // W in the SPARSE layout too (written back)
  const int32_t* bias;
  int8_t* y; uint32_t y_stride;
  int m, k, n;
  int32_t x_off, w_off;
  int32_t mult, shift, zp, act_min, act_max;
  bool acc_bias = false;    // ACC_BIAS: m = 1, y unused
  bool bias_keep = false;   // BIAS_KEEP: right after an acc_bias launch
};

// true if the shape is supported by the hardware
bool npu_gemm_supported(int m, int k, int n, bool w_trans);
// Weight copies in the SPARSE layout, made in Prepare. npu_pack_weights() fills
// dst (npu_packed_bytes(n, k) bytes) from the [n][k] weights w, writes it back to
// memory and remembers it; npu_packed_weights(w) finds it (nullptr if none).
inline size_t npu_packed_bytes(int n, int k) { return (size_t)((n + 15) / 16) * 16 * k; }
void npu_pack_weights(const int8_t* w, int n, int k, int8_t* dst);
const int8_t* npu_packed_weights(const int8_t* w);
// Launch a GEMM and wait for it (handles D-cache maintenance).
void npu_gemm(const NpuGemm& g);

// Outputs nobody reads from memory. A tensor with exactly one reader, the next
// node, does not have to be in memory if that node takes it from inside the
// NPU. This follows from the graph alone, so it is decided in Prepare:
//   npu_tensor_next_only(t)   MicroGraph, before Prepare: t has one reader, the
//                             node after its producer
//   npu_claim(t, how)         the reader's Prepare: Eval reads t only as
//     NPU_SKIP_A                the SPARSE X in region A (FFN 2)
//     NPU_SKIP_B                the LN engine's A in region B
//     NPU_SKIP_SUM              its Y_SUM row (uniform attention)
//   npu_next_y_tensor(t)      the producer's Eval: the next npu_gemm() makes t
//                             (-1: forget it)
// npu_gemm() then leaves Y out of memory if the launch does put it there.
// host_sim fills such a Y's memory with a marker value (npu_model.cc).
#define NPU_SKIP_A 1u
#define NPU_SKIP_B 2u
#define NPU_SKIP_SUM 4u
void npu_tensor_next_only(int tensor);
void npu_claim(int tensor, uint8_t how);
void npu_next_y_tensor(int tensor);

// Y_SUM requests. An attention kernel whose context is c0 * sum_t (V[t,n] +
// v_off), requantized (a constant softmax row, c0 = 1 << s) asks in Prepare
// for that row to be made by the FULLY_CONNECTED that computes V:
//   npu_fc_note(tensor, w)     FC Prepare: this tensor is the output of the FC
//                              with weights w (Prepare runs in node order)
//   npu_ysum_request(...)      a slot, or -1 if V is not such an output
//   npu_ysum_take(slot, V)     Eval: the row (n bytes, written by the NPU, not
//                              yet read by anyone), or nullptr
// The row goes to a buffer of its own: the FC runs before the consumer, when
// the consumer's output memory may still belong to other tensors.
struct NpuYsum {
  int m, n;                          // V is m x n
  int8_t* y;                         // the row, 32-byte lines of its own, clean
  int s;
  int32_t add, mult, shift, zp;      // add includes the shift: (m * v_off) << s
};
void npu_fc_note(int tensor, const int8_t* w);
int npu_ysum_request(int tensor, const NpuYsum& r);
const int8_t* npu_ysum_take(int slot, const int8_t* v);

// Reference rows (REF). For any row ref[k],
//   sum_k (x[k] + x_off) W[n,k] + bias[n]
//     = sum_k (x[k] - ref[k]) W[n,k] + (bias[n] + sum_k (ref[k] + x_off) W[n,k]),
// so columns k where x = ref[k] need no multiplication. In this model's last
// layers many columns of a LayerNorm's output are the same in all tokens and
// for all inputs. The model rewrite puts such a row into the LayerNorm op
// (chosen from recorded activations; it affects speed only), the LayerNorm
// engine notes per 25-row pass which columns differ from it, and the GEMM on
// that output skips the others.
//   npu_ref_note(tensor, ref, k)   LN Prepare: the tensor's reference row
//   npu_ref_of(tensor, k)          FC Prepare: the row of its input, or nullptr
//   npu_ref_bias(...)              FC Prepare: b2[n] = the new bias, computed
//                                  here for the weights w (b2 is written back)
void npu_ref_note(int tensor, const int8_t* ref, int k);
const int8_t* npu_ref_of(int tensor, int k);
void npu_ref_bias(const int8_t* w, const int32_t* bias, int n, int k, int32_t x_off,
                  const int8_t* ref, int32_t* b2);

struct NpuLn {
  const int8_t* a = nullptr; uint32_t a_stride = 0; bool a_once = false, a_const = false;
  const uintptr_t* a_rows = nullptr;  // A row table (rows entries; A must be constant)
  const int8_t* b = nullptr; uint32_t b_stride = 0; bool b_once = false, b_const = false;
  int8_t* y = nullptr; uint32_t y_stride = 0;
  int rows = 0, cols = 0;
  const int32_t* params = nullptr;    // ln_build() block, written back; nullptr: COPY
  bool y_bank = false;                // Y also into the X banks (the next GEMM's X)
  const int8_t* ref = nullptr;        // reference row: inside params, or nullptr
};
// All addresses and strides must be multiples of 4 (Y: 8, for whole bursts).
inline bool npu_ln_supported(int rows, int cols, bool copy) {
  return rows >= 1 && rows <= NPU_LN_MAX_ROWS && cols % 8 == 0 &&
         cols >= (copy ? 8 : NPU_LN_MIN_COLS) && cols <= NPU_LN_MAX_COLS;
}
// Launch the LN engine and wait for it (handles D-cache maintenance). An input
// that X bank region B holds is read from there.
void npu_ln(const NpuLn& e);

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
//   npu_finish_output(p, len, inval_after)
void npu_prepare_input(const void* p, size_t len);
bool npu_prepare_output(void* p, size_t len, bool contiguous);
void npu_finish_output(void* p, size_t len, bool inval_after);
void npu_gemm_launch(const NpuGemm& g);       // one GEMM, no cache maintenance
// Y[r] = x for r < rows (cols a multiple of 8, addresses too), no cache maintenance
void npu_broadcast_launch(const int8_t* x, int8_t* y, uint32_t y_stride, int rows, int cols);
// waits for the pending op; the smallest / largest value the last GEMM wrote
void npu_gemm_minmax(int* mn, int* mx);
// Record that [p, p+len) has no dirty D-cache line (e.g. the NPU wrote all of
// it through several launches).
void npu_mark_clean(const void* p, size_t len);

// D-cache maintenance over [p, p+len)
void npu_cache_clean(const void* p, size_t len);
void npu_cache_inval(const void* p, size_t len);

// cycles spent inside NPU ops / cache maintenance (for profiling)
extern uint64_t g_npu_busy_cycles;
extern uint64_t g_npu_cache_cycles;

#ifdef NODE_HASH
inline unsigned npu_debug_hash(const void* p, size_t n) {  // FNV-1a
  unsigned h = 2166136261u;
  for (size_t i = 0; i < n; ++i) h = (h ^ ((const uint8_t*)p)[i]) * 16777619u;
  return h;
}
#endif

#endif  // PLATFORM_SW_PROJECT_NPU_H_
