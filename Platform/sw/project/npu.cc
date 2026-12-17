#include "npu.h"

#include <stdio.h>
#include <string.h>

#include "cbo.h"
#include "perf.h"

uint64_t g_npu_busy_cycles = 0;
#ifdef OP_PROFILE
uint64_t g_npu_wait_cycles = 0;  // CPU time spent in WAIT
uint64_t g_npu_op_cycles = 0;    // NPU op durations (WAIT's return values)
#define NPU_WAIT_ACCT()                                        \
  do {                                                         \
    const uint64_t w0_ = perf_get_mcycle64();                  \
    g_npu_op_cycles += (uint32_t)NPU_WAIT();                   \
    g_npu_wait_cycles += perf_get_mcycle64() - w0_;            \
  } while (0)
#else
#define NPU_WAIT_ACCT() NPU_WAIT()
#endif

#ifdef NPU_TRACE
// Launches aggregated by (node, engine, flags/mode, size). The NPU's own
// cycle count of an op is WAIT's return value; a deferred op gets it at
// its npu_sync().
uint32_t g_npu_shadow[32];
namespace {
struct TraceEnt {
  const char* node; int code;
  uint32_t op, flags, a, b, c;     // GEMM: m, k, n; EWISE / ROWOP: rows, 0, cols
  uint32_t count; uint64_t sum; uint32_t mn, mx;
};
constexpr int kTraceEnts = 160;
TraceEnt g_tr[kTraceEnts];
int g_tr_n = 0, g_tr_cur = -1, g_tr_lost = 0;
const char* g_tr_node = nullptr; int g_tr_code = -1;
void trace_start(uint32_t op) {
  const uint32_t fl = g_npu_shadow[7], a = g_npu_shadow[8], c = g_npu_shadow[10];
  const uint32_t b = op == NPU_OP_GEMM ? g_npu_shadow[9] : 0u;
  g_tr_cur = -1;
  for (int i = 0; i < g_tr_n; ++i) {
    const TraceEnt& t = g_tr[i];
    if (t.node == g_tr_node && t.code == g_tr_code && t.op == op && t.flags == fl &&
        t.a == a && t.b == b && t.c == c) { g_tr_cur = i; break; }
  }
  if (g_tr_cur < 0) {
    if (g_tr_n == kTraceEnts) { ++g_tr_lost; return; }
    g_tr_cur = g_tr_n++;
    g_tr[g_tr_cur] = {g_tr_node, g_tr_code, op, fl, a, b, c, 0, 0, 0xFFFFFFFFu, 0};
  }
}
void trace_done(uint32_t cyc) {
  if (g_tr_cur < 0) return;
  TraceEnt& t = g_tr[g_tr_cur];
  ++t.count; t.sum += cyc;
  if (cyc < t.mn) t.mn = cyc;
  if (cyc > t.mx) t.mx = cyc;
  g_tr_cur = -1;
}
}  // namespace
void npu_trace_reset() { g_tr_n = 0; g_tr_cur = -1; g_tr_lost = 0; }
void npu_trace_print() {
  // node op flags a b c count sum min max
  for (int i = 0; i < g_tr_n; ++i) {
    const TraceEnt& t = g_tr[i];
    printf("[TRACE] %s %d %u %u %u %u %u %u %lu %u %u\n", t.node ? t.node : "-", t.code,
           (unsigned)t.op, (unsigned)t.flags, (unsigned)t.a, (unsigned)t.b, (unsigned)t.c,
           (unsigned)t.count, (unsigned long)t.sum, (unsigned)t.mn, (unsigned)t.mx);
  }
  printf("[TRACE] entries=%d lost=%d\n", g_tr_n, g_tr_lost);
}
#undef NPU_WAIT_ACCT
#ifdef OP_PROFILE
#define NPU_WAIT_ACCT()                                        \
  do {                                                         \
    const uint64_t w0_ = perf_get_mcycle64();                  \
    const uint32_t c_ = (uint32_t)NPU_WAIT();                  \
    g_npu_op_cycles += c_;                                     \
    g_npu_wait_cycles += perf_get_mcycle64() - w0_;            \
    trace_done(c_);                                            \
  } while (0)
#else
#define NPU_WAIT_ACCT() trace_done((uint32_t)NPU_WAIT())
#endif
#define NPU_TRACE_START(op) trace_start(op)
#else
#define NPU_TRACE_START(op) ((void)0)
#endif
namespace {
bool g_npu_pending = false;     // an op was started and not waited for
bool g_npu_defer = false;       // the next launch does not wait
uint64_t g_npu_start_t = 0;     // its START time (busy-cycle accounting)
// Bounding box of the outputs of the launch being prepared (npu_prepare_output)
// and of the pending op's outputs (npu_sync_if_touches).
uintptr_t g_next_lo = ~(uintptr_t)0, g_next_hi = 0;
uintptr_t g_pend_lo = ~(uintptr_t)0, g_pend_hi = 0;
}  // namespace

void npu_defer_next() {
#ifndef NPU_NO_DEFER
  g_npu_defer = true;
#endif
}

void npu_sync() {
  if (!g_npu_pending) return;
  NPU_WAIT_ACCT();
  g_npu_busy_cycles += perf_get_mcycle64() - g_npu_start_t;
  g_npu_pending = false;
}

void npu_sync_if_touches(const void* p, size_t len) {
  if (!g_npu_pending || len == 0) return;
  const uintptr_t lo = (uintptr_t)p & ~(uintptr_t)31, hi = (uintptr_t)p + len;
  const uintptr_t plo = g_pend_lo & ~(uintptr_t)31;
  if (lo < g_pend_hi && plo < hi) npu_sync();
}

void npu_node_begin(int builtin_code, const char* custom_name) {
#ifdef NPU_TRACE
  g_tr_node = custom_name;
  g_tr_code = builtin_code;
#endif
  if (!g_npu_pending) return;
  if (builtin_code == 9) return;  // BuiltinOperator_FULLY_CONNECTED
  if (builtin_code == 32 && custom_name &&  // BuiltinOperator_CUSTOM
      (!strcmp(custom_name, "AAML_HEAD_BMM") || !strcmp(custom_name, "AAML_UNIFORM_ATTN") ||
       !strcmp(custom_name, "AAML_LAYER_NORM") || !strcmp(custom_name, "AAML_ATTN_PRE")))
    return;
  npu_sync();
}

namespace {
// START, then wait unless npu_defer_next() was called; evaluates to the START
// time. (A macro: NPU_START pastes the op into the instruction text.)
uint64_t npu_after_start(uint64_t t) {
  if (g_npu_defer) {
    g_npu_defer = false;
    g_npu_pending = true;
    g_npu_start_t = t;
    // every output prepared since the last deferred launch (a kernel may
    // prepare one output for several launches, HEAD_BMM: conservative)
    g_pend_lo = g_next_lo;
    g_pend_hi = g_next_hi;
    g_next_lo = ~(uintptr_t)0;
    g_next_hi = 0;
  } else {
    NPU_WAIT_ACCT();
  }
  return t;
}
#define NPU_GO(op, t) \
  do {                                  \
    t = perf_get_mcycle64();            \
    NPU_TRACE_START(op);                \
    NPU_START(op);                      \
    npu_after_start(t);                 \
  } while (0)
}  // namespace
uint64_t g_npu_cache_cycles = 0;
uint32_t g_npu_cpu_epoch = 0;
bool g_npu_node_npu_only = false;

namespace {
constexpr uintptr_t kLine = 32;  // D-cache line size (bytes)

inline size_t span(uint32_t rows, uint32_t stride, uint32_t row_len) {
  return rows == 0 ? 0 : (size_t)(rows - 1) * stride + row_len;
}

// ---------------------------------------------------------------------------
// Known-clean ranges: memory that has no dirty line in the D-cache. A range
// is recorded after it was cleaned, or after the NPU wrote it (its lines were
// invalidated first). Records are only trusted while g_npu_cpu_epoch is
// unchanged, i.e. no CPU kernel has run since (see npu_note_node_done()).
// ---------------------------------------------------------------------------
struct CleanRange {
  uintptr_t lo, hi;
  uint32_t epoch;
};
constexpr int kRanges = 16;
CleanRange g_ranges[kRanges];
int g_next = 0;

bool known_clean(const void* p, size_t len) {
  const uintptr_t lo = (uintptr_t)p, hi = lo + len;
  for (int i = 0; i < kRanges; ++i) {
    const CleanRange& r = g_ranges[i];
    if (r.epoch == g_npu_cpu_epoch && r.hi > r.lo && lo >= r.lo && hi <= r.hi) return true;
  }
  return false;
}

void add_clean(const void* p, size_t len) {
  g_ranges[g_next].lo = (uintptr_t)p;
  g_ranges[g_next].hi = (uintptr_t)p + len;
  g_ranges[g_next].epoch = g_npu_cpu_epoch;
  g_next = (g_next + 1) % kRanges;
}

// ---------------------------------------------------------------------------
// GEMM X reuse (X_KEEP). The GEMM's X banks have two regions, each with a
// record of the X it holds:
//   A: the X of the last GEMM that read X from memory, or the Y of a GEMM
//      with Y_XBANK (as X of M = m, K = n, stride y_stride; FFN 1 -> FFN 2);
//   B: the y of an EWISE chain launch with NpuEwise::x_bank (as X of
//      M = rows, K = cols, stride y_stride; see npu_ewise()).
// A GEMM may skip reading X when a record has the same X address, row
// stride, M and K and the memory is unchanged since. Records are dropped by
// anything that may have written memory in between: a CPU kernel (epoch
// bump), a declared CPU store, any EWISE / ROWOP launch, a raw GEMM launch,
// and a GEMM whose output overlaps the recorded X. This is the same
// assumption the known-clean records rest on (a node that leaves
// g_npu_node_npu_only set made no undeclared CPU stores).
// ---------------------------------------------------------------------------
struct GemmX {
  const int8_t* x;
  uint32_t stride, epoch;
  int m, k;
  bool valid;
};
constexpr int kXA = 0, kXB = 1;   // X bank regions
GemmX g_gemm_x[2] = {{nullptr, 0, 0, 0, 0, false}, {nullptr, 0, 0, 0, 0, false}};

inline void forget_gemm_x() { g_gemm_x[kXA].valid = g_gemm_x[kXB].valid = false; }

inline bool gemm_x_matches(const GemmX& r, const NpuGemm& g) {
  return r.valid && r.epoch == g_npu_cpu_epoch && r.x == g.x && r.stride == g.x_stride &&
         r.m == g.m && r.k == g.k;
}

}  // namespace

// clean an NPU input unless it is known to have no dirty lines
void npu_prepare_input(const void* p, size_t len) {
  if (len == 0 || known_clean(p, len)) return;
  npu_cache_clean(p, len);
  add_clean(p, len);
}

// Prepare a region the NPU will write. Returns true if an invalidate pass is
// needed after the NPU op.
//
// Default (hardware coherence): the NPU invalidates every D-cache line it
// writes, right before writing it (npu_axi_wr.v -> dcache_pro.v), dropping
// any dirty copy. Software only has to write back lines the NPU does not
// overwrite completely, whose other bytes may hold dirty CPU data: the two
// partial edge lines of a contiguous output, or the whole span of a strided
// one. Nothing is needed afterwards.
//
// -DNPU_SW_COHERENCE (bitstreams without the coherence port): a contiguous
// output's interior lines are invalidated here and its partial edge lines
// written back + invalidated; a strided output is cleaned now and
// invalidated after the op.
bool npu_prepare_output(void* p, size_t len, bool contiguous) {
  if (len == 0) return false;
  if ((uintptr_t)p < g_next_lo) g_next_lo = (uintptr_t)p;
  if ((uintptr_t)p + len > g_next_hi) g_next_hi = (uintptr_t)p + len;
#ifndef NPU_SW_COHERENCE
#if defined(__riscv)
  if (!contiguous) {
    npu_cache_clean(p, len);
    return false;
  }
  const uintptr_t lo = (uintptr_t)p, hi = lo + len;
  if (lo & (kLine - 1)) cbo_clean((const void*)(lo & ~(kLine - 1)));
  if (hi & (kLine - 1)) cbo_clean((const void*)((hi - 1) & ~(kLine - 1)));
#endif
  (void)contiguous;
  return false;
#else   // NPU_SW_COHERENCE
  if (!contiguous) {
    npu_cache_clean(p, len);
    return true;
  }
#if defined(__riscv)
  const uintptr_t lo = (uintptr_t)p, hi = lo + len;
  uintptr_t a = lo & ~(kLine - 1);
  const uintptr_t last = (hi - 1) & ~(kLine - 1);
  if (lo & (kLine - 1)) {  // partial first line: keep the neighbour's data
    cbo_clean((const void*)a);
    cbo_invalidate((const void*)a);
    a += kLine;
  }
  if ((hi & (kLine - 1)) && last >= a) {  // partial last line
    cbo_clean((const void*)last);
    cbo_invalidate((const void*)last);
  }
  const uintptr_t end = (hi & (kLine - 1)) ? last : hi;
  for (; a < end; a += kLine) cbo_invalidate((const void*)a);
#endif
  return false;
#endif  // NPU_SW_COHERENCE
}

void npu_finish_output(void* p, size_t len, bool inval_after) {
  if (inval_after) npu_cache_inval(p, len);
  else add_clean(p, len);
}

void npu_cache_clean(const void* p, size_t len) {
#if defined(__riscv)
  uintptr_t a = (uintptr_t)p & ~(kLine - 1);
  const uintptr_t e = (uintptr_t)p + len;
  for (; a < e; a += kLine) cbo_clean((const void*)a);
#else
  (void)p; (void)len;
#endif
}

void npu_cache_inval(const void* p, size_t len) {
#if defined(__riscv)
  uintptr_t a = (uintptr_t)p & ~(kLine - 1);
  const uintptr_t e = (uintptr_t)p + len;
  for (; a < e; a += kLine) cbo_invalidate((const void*)a);
#else
  (void)p; (void)len;
#endif
}

// A CPU kernel that knows its only stores to live tensor memory were
// [p, p+len) declares them here. Instead of invalidating every known-clean
// record (epoch bump), only records sharing a cache line with that range are
// dropped. Other CPU stores of such a node (scratch buffers) cannot overlap a
// live tensor, and an NPU write to that memory later invalidates the lines.
namespace {
bool g_node_cpu_declared = false;
}

void npu_note_cpu_write(const void* p, size_t len) {
  const uintptr_t lo = (uintptr_t)p & ~(kLine - 1);
  const uintptr_t hi = ((uintptr_t)p + len + kLine - 1) & ~(kLine - 1);
  for (int i = 0; i < kRanges; ++i) {
    CleanRange& r = g_ranges[i];
    if (r.lo < hi && lo < r.hi) r.hi = r.lo;  // overlaps: forget it
  }
  forget_gemm_x();
  g_node_cpu_declared = true;
}

void npu_note_node_done() {
  if (!g_npu_node_npu_only && !g_node_cpu_declared) ++g_npu_cpu_epoch;
  g_npu_node_npu_only = false;
  g_node_cpu_declared = false;
}

bool npu_gemm_supported(int m, int k, int n, bool w_trans) {
  if (m < 1 || m > NPU_GEMM_MAX_M) return false;
  if (k < NPU_GEMM_MIN_K || k > NPU_GEMM_MAX_K) return false;
  if (n < 1 || n > NPU_GEMM_MAX_N) return false;
  if (w_trans && ((n + 7) / 8) * ((k + 3) / 4) > 1024) return false;
  return true;
}

void npu_gemm(const NpuGemm& g) {
  uint64_t t0 = perf_get_mcycle64();
  const size_t x_len = span(g.m, g.x_stride, g.k);
  const size_t w_len = g.w_trans ? span(g.k, g.w_stride, g.n)
                                 : span(g.n, g.w_stride, g.k);
  const size_t y_len = span(g.m, g.y_stride, g.n);
  // Inputs may have been produced by CPU kernels: write dirty lines back.
  npu_prepare_input(g.x, x_len);
  if (!g.w_const) npu_prepare_input(g.w, w_len);
  if (g.bias && !g.w_const) npu_prepare_input(g.bias, 4u * g.n);
  const bool inval_after = npu_prepare_output(g.y, y_len, g.y_stride == (uint32_t)g.n);
  if (inval_after) g_npu_defer = false;  // the invalidate must follow the op
  uint64_t t1 = perf_get_mcycle64();

  // X region to reuse (B first: only then can Y go into region A), or -1
  const int x_keep = gemm_x_matches(g_gemm_x[kXB], g) ? kXB
                     : gemm_x_matches(g_gemm_x[kXA], g) ? kXA : -1;
  // Y_XBANK: Y also into region A as the X of a GEMM with M = m, K = n
  const bool y_xbank =
#ifndef NPU_DISABLE_FFN_XBANK
      x_keep == kXB && !g.w_trans && g.w_off == 0 && g.n >= NPU_GEMM_MIN_K &&
      g.n <= NPU_GEMM_MAX_K && npu_xb_words(g.m, g.n) <= NPU_XB_A_WORDS;
#else
      false;
#endif
  const uint32_t flags = (g.bias ? NPU_F_BIAS : 0u) | (g.w_trans ? NPU_F_WTRANS : 0u) |
                         (x_keep >= 0 ? NPU_F_XKEEP : 0u) |
                         (x_keep == kXB ? NPU_F_XREGB : 0u) | (y_xbank ? NPU_F_YXBANK : 0u);
  npu_sync();
  NPU_REGW(0, g.x, g.x_stride);
  NPU_REGW(2, g.w, g.w_stride);
  NPU_REGW(4, g.y, g.y_stride);
  NPU_REGW(6, g.bias, flags);
  NPU_REGW(8, g.m, g.k);
  NPU_REGW(10, g.n, g.x_off);
  NPU_REGW(12, g.w_off, g.mult);
  NPU_REGW(14, g.shift, g.zp);
  NPU_REGW(16, g.act_min, g.act_max);
  g_npu_node_npu_only = true;
  NPU_GO(NPU_OP_GEMM, t1);
  uint64_t t2 = perf_get_mcycle64();

  // Y may have overwritten the memory of a recorded X: drop that record
  const uintptr_t yl = (uintptr_t)g.y;
  for (GemmX& r : g_gemm_x) {
    const uintptr_t rl = (uintptr_t)r.x;
    if (r.valid && yl < rl + span(r.m, r.stride, r.k) && rl < yl + y_len) r.valid = false;
  }
  // an X read from memory went into region A; it stays valid unless Y
  // overwrote it
  if (x_keep < 0) {
    const uintptr_t xl = (uintptr_t)g.x;
    const bool y_over_x = yl < xl + x_len && xl < yl + y_len;
    g_gemm_x[kXA] = {g.x, g.x_stride, g_npu_cpu_epoch, g.m, g.k, !y_over_x};
  }
  // Y_XBANK: region A now holds Y (in memory too) as an M x N X
  if (y_xbank) g_gemm_x[kXA] = {(const int8_t*)g.y, g.y_stride, g_npu_cpu_epoch, g.m, g.n, true};
  if (inval_after) npu_cache_inval(g.y, y_len);
  else add_clean(g.y, y_len);
  uint64_t t3 = perf_get_mcycle64();
  if (!g_npu_pending) g_npu_busy_cycles += t2 - t1;
  g_npu_cache_cycles += (t1 - t0) + (t3 - t2);
}

void npu_gemm_launch(const NpuGemm& g) {
  forget_gemm_x();
  // P_OUTER (HEAD_BMM): plain mode without bias, W kept whole in the W banks
  const bool p_outer =
#ifndef NPU_DISABLE_GEMM_POUTER
      !g.bias && (g.w_trans || g.w_off != 0) && g.n <= 128 &&
      ((g.n + 7) / 8) * ((g.k + 3) / 4) <= 1024;
#else
      false;
#endif
  const uint32_t flags = (g.bias ? NPU_F_BIAS : 0u) | (g.w_trans ? NPU_F_WTRANS : 0u) |
                         (p_outer ? NPU_F_POUTER : 0u);
  npu_sync();
  NPU_REGW(0, g.x, g.x_stride);
  NPU_REGW(2, g.w, g.w_stride);
  NPU_REGW(4, g.y, g.y_stride);
  NPU_REGW(6, g.bias, flags);
  NPU_REGW(8, g.m, g.k);
  NPU_REGW(10, g.n, g.x_off);
  NPU_REGW(12, g.w_off, g.mult);
  NPU_REGW(14, g.shift, g.zp);
  NPU_REGW(16, g.act_min, g.act_max);
  g_npu_node_npu_only = true;
  uint64_t t1;
  NPU_GO(NPU_OP_GEMM, t1);
  if (!g_npu_pending) g_npu_busy_cycles += perf_get_mcycle64() - t1;
}

void npu_mark_clean(const void* p, size_t len) { add_clean(p, len); }

void npu_rowop(const NpuRowop& r) {
  uint64_t t0 = perf_get_mcycle64();
  const uint32_t out_row = r.mode == NPU_RO_ROWSUM ? 4u : (uint32_t)r.cols;
  const size_t x_len = span(r.rows, r.x_stride, r.cols);
  const size_t y_len = span(r.rows, r.y_stride, out_row);
  if (!r.x_const) npu_prepare_input(r.x, x_len);
  const bool inval_after = npu_prepare_output(r.y, y_len, r.y_stride == out_row);
  if (inval_after) g_npu_defer = false;  // the invalidate must follow the op
  uint64_t t1 = perf_get_mcycle64();

  npu_sync();
  NPU_REGW(0, r.x, r.x_stride);
  NPU_REGW(4, r.y, r.y_stride);
  NPU_REGW(6, r.lut, r.mode);
  NPU_REGW(8, r.rows, 0);
  NPU_REGW(10, r.cols, 0);
  forget_gemm_x();
  g_npu_node_npu_only = true;
  NPU_GO(NPU_OP_ROWOP, t1);
  uint64_t t2 = perf_get_mcycle64();

  if (inval_after) npu_cache_inval(r.y, y_len);
  else add_clean(r.y, y_len);
  uint64_t t3 = perf_get_mcycle64();
  if (!g_npu_pending) g_npu_busy_cycles += t2 - t1;
  g_npu_cache_cycles += (t1 - t0) + (t3 - t2);
}

namespace {
void ewise_write_regs(const NpuEwise& e) {
  const uint32_t flags = (e.a_bcast ? NPU_EW_BCAST_A : 0u) |
                         (e.b_bcast ? NPU_EW_BCAST_B : 0u) |
                         (e.b_rows ? NPU_EW_B_ROWS : 0u) |
                         (e.ln_fuse ? NPU_EW_LN_FUSE : (e.row_sums ? NPU_EW_ROW_SUMS : 0u)) |
                         (e.no_y ? NPU_EW_NO_Y : 0u) | (e.chain ? NPU_EW_CHAIN : 0u) |
                         (e.chain && e.c_once ? NPU_EW_C_ONCE : 0u) |
                         (npu_ewise_x_bank_ok(e) ? NPU_EW_X_BANK | NPU_EW_X_BANK_B : 0u) |
                         (e.ln_fuse && e.ln_dedup ? NPU_EW_LN_DEDUP : 0u) |
                         e.mode;
  npu_sync();
  NPU_REGW(0, e.a, e.a_stride);
  NPU_REGW(2, e.b, e.b_stride);
  NPU_REGW(4, e.y, e.y_stride);
  NPU_REGW(6, e.lut, flags);
  NPU_REGW(8, e.rows, e.b_rows);
  NPU_REGW(10, e.cols, e.row_sums);
  NPU_REGW(13, e.mult, e.shift);
  NPU_REGW(15, e.zp, e.act_min);
  NPU_REGW(17, e.act_max, 0);
  forget_gemm_x();
  if (e.ln_fuse || e.chain) {
    NPU_REGW(NPU_R_MULT2, e.mult2, e.shift2);
    NPU_REGW(NPU_R_ZP2, e.zp2, e.act_min2);
    NPU_REGW(NPU_R_ACT_MAX2, e.act_max2, 0);
  }
  if (e.ln_fuse && e.ln_dedup) {  // after the writes above (they clear 23)
    NPU_REGW(8, e.rows, e.dd_out);
    NPU_REGW(11, e.row_sums, e.dd_a);
    NPU_REGW(NPU_R_DD_B, e.dd_b, e.dd_beta);
  }
  g_npu_node_npu_only = true;
}
}  // namespace

void npu_ewise_launch(const NpuEwise& e) {
  ewise_write_regs(e);
  uint64_t t1;
  NPU_GO(NPU_OP_EWISE, t1);
  if (!g_npu_pending) g_npu_busy_cycles += perf_get_mcycle64() - t1;
}

void npu_ewise(const NpuEwise& e) {
  uint64_t t0 = perf_get_mcycle64();
  const size_t a_len = span(e.rows, e.a_stride, e.a_bcast ? 1 : e.cols);
  const size_t b_len = e.b_rows ? e.b_len : span(e.rows, e.b_stride, e.b_bcast ? 1 : e.cols);
  const size_t y_len = e.no_y ? 0 : span(e.rows, e.y_stride, e.cols);
  const size_t s_len = e.row_sums ? sizeof(int32_t) * e.rows : 0;
  if (!e.a_const) npu_prepare_input(e.a, a_len);
  if (!e.b_const) npu_prepare_input(e.b, b_len);
  if (e.b_rows) npu_prepare_input(e.b_rows, sizeof(uintptr_t) * e.rows * (e.chain ? 2 : 1));
  if (e.chain && !e.c_const) npu_prepare_input(e.c, e.c_len);
  const bool inval_after =
      y_len ? npu_prepare_output(e.y, y_len, e.y_stride == (uint32_t)e.cols) : false;
  const bool s_inval_after = s_len ? npu_prepare_output(e.row_sums, s_len, true) : false;
  const size_t d_len = (e.ln_fuse && e.ln_dedup) ? npu_ew_dd_bytes(e.rows) : 0;
  const bool d_inval_after = d_len ? npu_prepare_output(e.dd_out, d_len, true) : false;
  if (inval_after || s_inval_after || d_inval_after) g_npu_defer = false;  // see npu_gemm
  uint64_t t1 = perf_get_mcycle64();

  ewise_write_regs(e);
  NPU_GO(NPU_OP_EWISE, t1);
  uint64_t t2 = perf_get_mcycle64();

  // x_bank: X bank region B now holds y as a GEMM's X (ewise_write_regs
  // dropped the old records). y is in memory too, unchanged until the record
  // is dropped by the same rules as a GEMM's.
  if (npu_ewise_x_bank_ok(e))
    g_gemm_x[kXB] = {e.y, e.y_stride, g_npu_cpu_epoch, e.rows, e.cols, true};
  if (y_len) {
    if (inval_after) npu_cache_inval(e.y, y_len);
    else add_clean(e.y, y_len);
  }
  if (s_len) {
    if (s_inval_after) npu_cache_inval(e.row_sums, s_len);
    else add_clean(e.row_sums, s_len);
  }
  if (d_len) {
    if (d_inval_after) npu_cache_inval(e.dd_out, d_len);
    else add_clean(e.dd_out, d_len);
  }
  uint64_t t3 = perf_get_mcycle64();
  if (!g_npu_pending) g_npu_busy_cycles += t2 - t1;
  g_npu_cache_cycles += (t1 - t0) + (t3 - t2);
}
