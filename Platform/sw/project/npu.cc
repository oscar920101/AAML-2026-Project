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
  uint32_t op, flags, a, b, c;     // GEMM: m, k, n; LN / ROWOP: rows, 0, cols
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
       !strcmp(custom_name, "AAML_LAYER_NORM") || !strcmp(custom_name, "AAML_SELF_ATTN") || !strcmp(custom_name, "AAML_ATTN_PRE")))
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
//   B: the y of an LN launch with NpuLn::y_bank, or the Y of a GEMM with
//      Y_XBANK_B (as X of M = rows, K = cols, stride y_stride). npu_ln() also
//      reads its a or b there.
// A GEMM may skip reading X when a record has the same X address, row
// stride, M and K and the memory is unchanged since. Records are dropped by
// anything that may have written memory in between: a CPU kernel (epoch
// bump), a declared CPU store, any ROWOP launch, a raw GEMM launch, and a
// GEMM or LN whose output overlaps the recorded X. This is the same
// assumption the known-clean records rest on (a node that leaves
// g_npu_node_npu_only set made no undeclared CPU stores).
// ---------------------------------------------------------------------------
struct GemmX {
  const int8_t* x;
  uint32_t stride, epoch;
  int m, k;
  bool valid;
  // region A, written by a Y_XBANK GEMM: the NPU's column mask (npu_sparse.v)
  // describes it, "zero" being the value zp
  bool mask;
  int32_t zp;
  // region B, written by an LN launch with a reference row: that row, whose
  // mask the NPU has too
  const int8_t* ref;
};
constexpr int kXA = 0, kXB = 1;   // X bank regions
GemmX g_gemm_x[2] = {};

inline void forget_gemm_x() { g_gemm_x[kXA].valid = g_gemm_x[kXB].valid = false; }

inline bool gemm_x_matches(const GemmX& r, const NpuGemm& g) {
  return r.valid && r.epoch == g_npu_cpu_epoch && r.x == g.x && r.stride == g.x_stride &&
         r.m == g.m && r.k == g.k;
}

// the NPU wrote [y, y+len): a recorded X there no longer equals its memory
void drop_overwritten_x(const void* y, size_t len) {
  const uintptr_t yl = (uintptr_t)y;
  for (GemmX& r : g_gemm_x) {
    const uintptr_t rl = (uintptr_t)r.x;
    if (r.valid && yl < rl + span(r.m, r.stride, r.k) && rl < yl + len) r.valid = false;
  }
}

// Y_SUM requests (npu.h) and the FULLY_CONNECTED outputs they can refer to
struct YsumSlot {
  const int8_t* w;   // the FC's weights
  NpuYsum r;
  const int8_t* v;   // Y of the last launch that made the row; nullptr: taken
};
constexpr int kMaxYsum = 16, kMaxFcs = 128;
YsumSlot g_ysum[kMaxYsum];
int g_num_ysum = 0;
struct FcOut {
  int tensor;
  const int8_t* w;
};
FcOut g_fcs[kMaxFcs];
int g_num_fcs = 0;

// Reference rows (npu.h): by LayerNorm output, and the biases made for them
struct RefRow {
  int tensor, k;
  const int8_t* ref;
};
struct RefBias {
  const int8_t* w;
  const int32_t *bias, *b2;
  const int8_t* ref;
  int32_t x_off;
};
constexpr int kMaxRefRows = 24, kMaxRefBias = 32;
RefRow g_refs[kMaxRefRows];
RefBias g_ref_bias[kMaxRefBias];
int g_num_refs = 0, g_num_ref_bias = 0;

const RefBias* ref_bias_of(const NpuGemm& g, const int8_t* ref) {
  for (int i = 0; i < g_num_ref_bias; ++i) {
    const RefBias& r = g_ref_bias[i];
    if (r.w == g.w && r.bias == g.bias && r.ref == ref && r.x_off == g.x_off) return &r;
  }
  return nullptr;
}

YsumSlot* ysum_of(const NpuGemm& g) {
  for (int i = 0; i < g_num_ysum; ++i)
    if (g_ysum[i].w == g.w && g_ysum[i].r.m == g.m && g_ysum[i].r.n == g.n) return &g_ysum[i];
  return nullptr;
}

}  // namespace

// Outputs nobody reads from memory (npu.h): bit 7 = one reader, the next node
namespace {
constexpr int kMaxTensors = 1024;
uint8_t g_skip[kMaxTensors];
uint8_t g_next_skip = 0;
}  // namespace

void npu_tensor_next_only(int tensor) {
  if (tensor >= 0 && tensor < kMaxTensors) g_skip[tensor] |= 0x80;
}
void npu_claim(int tensor, uint8_t how) {
  if (tensor >= 0 && tensor < kMaxTensors) g_skip[tensor] |= how;
}
void npu_next_y_tensor(int tensor) {
  g_next_skip = 0;
#ifndef NPU_DISABLE_NOY
  if (tensor >= 0 && tensor < kMaxTensors && (g_skip[tensor] & 0x80)) g_next_skip = g_skip[tensor] & 0x7F;
#endif
}

void npu_fc_note(int tensor, const int8_t* w) {
  int i = 0;
  while (i < g_num_fcs && g_fcs[i].tensor != tensor) ++i;
  if (i == kMaxFcs) return;
  if (i == g_num_fcs) ++g_num_fcs;
  g_fcs[i] = {tensor, w};
}

void npu_ref_note(int tensor, const int8_t* ref, int k) {
  int i = 0;
  while (i < g_num_refs && g_refs[i].tensor != tensor) ++i;
  if (i == kMaxRefRows) return;
  if (i == g_num_refs) ++g_num_refs;
  g_refs[i] = {tensor, k, ref};
}

const int8_t* npu_ref_of(int tensor, int k) {
#ifndef NPU_DISABLE_REF
  for (int i = 0; i < g_num_refs; ++i)
    if (g_refs[i].tensor == tensor && g_refs[i].k == k) return g_refs[i].ref;
#endif
  (void)tensor; (void)k;
  return nullptr;
}

void npu_ref_bias(const int8_t* w, const int32_t* bias, int n, int k, int32_t x_off,
                  const int8_t* ref, int32_t* b2) {
  int i = 0;
  while (i < g_num_ref_bias && (g_ref_bias[i].w != w || g_ref_bias[i].bias != bias)) ++i;
  if (i == kMaxRefBias) return;
  if (i == g_num_ref_bias) ++g_num_ref_bias;
  for (int r = 0; r < n; ++r) {
    const int8_t* const row = w + (size_t)r * k;
    uint32_t s = (uint32_t)bias[r];
    for (int c = 0; c < k; ++c) s += (uint32_t)((ref[c] + x_off) * row[c]);
    b2[r] = (int32_t)s;
  }
  npu_cache_clean(b2, 4u * n);
  g_ref_bias[i] = {w, bias, b2, ref, x_off};
}

int npu_ysum_request(int tensor, const NpuYsum& r) {
#ifndef NPU_DISABLE_YSUM
  for (int f = 0; f < g_num_fcs; ++f) {
    if (g_fcs[f].tensor != tensor) continue;
    int i = 0;
    while (i < g_num_ysum && g_ysum[i].w != g_fcs[f].w) ++i;
    if (i == kMaxYsum) return -1;
    if (i == g_num_ysum) ++g_num_ysum;
    npu_cache_clean(r.y, r.n);   // no CPU store touches it from here on
    g_ysum[i] = {g_fcs[f].w, r, nullptr};
    return i;
  }
#endif
  (void)tensor; (void)r;
  return -1;
}

const int8_t* npu_ysum_take(int slot, const int8_t* v) {
  if (slot < 0 || v == nullptr || g_ysum[slot].v != v) return nullptr;
  g_ysum[slot].v = nullptr;
  return g_ysum[slot].r.y;
}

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
  const size_t y_len = g.acc_bias ? 0 : span(g.m, g.y_stride, g.n);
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
  // Y_XBANK_B: Y into region B, for the LayerNorm that adds it to its residual.
  // Not when X is there, nor for single rows (region B then usually holds the
  // residual itself).
  const bool y_xbank_b =
#ifndef NPU_DISABLE_LN_XBANK
      x_keep != kXB && g.m > 1 && !g.w_trans && g.w_off == 0 && g.n >= NPU_LN_MIN_COLS &&
      g.n <= NPU_LN_MAX_COLS && npu_xb_words(g.m, g.n) <= NPU_XB_B_WORDS;
#else
      false;
#endif
  // SPARSE: X came from a Y_XBANK GEMM, so the NPU knows its zero columns
  const bool sparse =
#ifndef NPU_DISABLE_SPARSE
      x_keep == kXA && g_gemm_x[kXA].mask && g.x_off == -g_gemm_x[kXA].zp && g.w_packed &&
      !g.w_trans && g.w_off == 0 && g.k % 16 == 0;
#else
      false;
#endif
  // REF: X came from an LN launch with a reference row, and Prepare made the
  // bias for it
  const RefBias* const rb = x_keep == kXB && g_gemm_x[kXB].ref && !g.w_trans && g.w_off == 0 &&
                                    !g.acc_bias && !g.bias_keep && g.k % 16 == 0
                                ? ref_bias_of(g, g_gemm_x[kXB].ref) : nullptr;
  const int32_t* const bias = rb ? rb->b2 : g.bias;
  const int8_t* const w = sparse ? g.w_packed : g.w;
  const uint32_t w_stride = sparse ? 16u * g.k : g.w_stride;
  const uint32_t flags = (g.bias ? NPU_F_BIAS : 0u) | (g.w_trans ? NPU_F_WTRANS : 0u) |
                         (g.acc_bias ? NPU_F_ACCBIAS : 0u) | (g.bias_keep ? NPU_F_BIASKEEP : 0u) |
                         (sparse ? NPU_F_SPARSE : 0u) | (x_keep >= 0 ? NPU_F_XKEEP : 0u) |
                         (x_keep == kXB ? NPU_F_XREGB : 0u) | (y_xbank ? NPU_F_YXBANK : 0u) |
                         (y_xbank_b ? NPU_F_YXBANKB : 0u) | (rb ? NPU_F_REF : 0u);
  // Y_SUM: the row an attention kernel asked for (npu_ysum_request)
  YsumSlot* const ys = !g.w_trans && g.w_off == 0 ? ysum_of(g) : nullptr;
  // NO_Y: its only reader takes Y from where this launch puts it
  const uint8_t y_skip = g_next_skip;
  g_next_skip = 0;
  const bool no_y = !g.acc_bias && !g.w_trans && g.w_off == 0 &&
                    (((y_skip & NPU_SKIP_A) && y_xbank && g.n % 16 == 0) ||
                     ((y_skip & NPU_SKIP_B) && y_xbank_b) || ((y_skip & NPU_SKIP_SUM) && ys));
  const uint32_t ys_flags = (ys ? NPU_F_YSUM | NPU_F_YSUM_SHIFT(ys->r.s) : 0u) |
                            (no_y ? NPU_F_NOY : 0u);
  npu_sync();
  if (ys) {
    NPU_REGW(18, ys->r.y, ys->r.add);
    NPU_REGW(20, ys->r.mult, ys->r.shift);
    NPU_REGW(22, ys->r.zp, 0);
    ys->v = g.y;
  }
  NPU_REGW(0, g.x, g.x_stride);
  NPU_REGW(2, w, w_stride);
  NPU_REGW(4, g.y, g.y_stride);
  NPU_REGW(6, bias, flags | ys_flags);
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
  if (y_len) drop_overwritten_x(g.y, y_len);
  // an X read from memory went into region A; it stays valid unless Y
  // overwrote it
  if (x_keep < 0) {
    const uintptr_t xl = (uintptr_t)g.x;
    const bool y_over_x = yl < xl + x_len && xl < yl + y_len;
    g_gemm_x[kXA] = {g.x, g.x_stride, g_npu_cpu_epoch, g.m, g.k, !y_over_x};
  }
  // Y_XBANK: region A now holds Y (in memory too) as an M x N X
  if (y_xbank)
    g_gemm_x[kXA] = {(const int8_t*)g.y, g.y_stride, g_npu_cpu_epoch, g.m, g.n, true,
                     g.n % 16 == 0, g.zp};
  if (y_xbank_b)
    g_gemm_x[kXB] = {(const int8_t*)g.y, g.y_stride, g_npu_cpu_epoch, g.m, g.n, true};
  if (inval_after) npu_cache_inval(g.y, y_len);
  else if (!no_y) add_clean(g.y, y_len);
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

void npu_gemm_minmax(int* mn, int* mx) {
  npu_sync();
  const uint32_t s = (uint32_t)NPU_STATUS();
  *mx = (int8_t)(s >> 24);
  *mn = (int8_t)(s >> 16);
}

namespace {
struct PackedW {
  const int8_t *w, *packed;
};
constexpr int kMaxPacked = 16;
PackedW g_packed[kMaxPacked];
int g_num_packed = 0;
}  // namespace

void npu_pack_weights(const int8_t* w, int n, int k, int8_t* dst) {
  const int8_t* const out = dst;
  for (int g = 0; g < n; g += 16) {
    const int nc = n - g < 16 ? n - g : 16;
    const int8_t* const row = w + (size_t)g * k;
    for (int i = 0; i < k; ++i, dst += 16)
      for (int c = 0; c < 16; ++c) dst[c] = c < nc ? row[(size_t)c * k + i] : 0;
  }
  npu_cache_clean(out, npu_packed_bytes(n, k));
  int i = 0;
  while (i < g_num_packed && g_packed[i].w != w) ++i;
  if (i == kMaxPacked) return;  // table full: this one stays unused
  if (i == g_num_packed) ++g_num_packed;
  g_packed[i] = {w, out};
}

const int8_t* npu_packed_weights(const int8_t* w) {
  for (int i = 0; i < g_num_packed; ++i)
    if (g_packed[i].w == w) return g_packed[i].packed;
  return nullptr;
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

void npu_ln(const NpuLn& e) {
  uint64_t t0 = perf_get_mcycle64();
  const bool copy = e.params == nullptr;
  const size_t y_len = span(e.rows, e.y_stride, e.cols);
  // an input that is still in X bank region B is read there
  const GemmX& rb = g_gemm_x[kXB];
  auto in_bank = [&](const int8_t* p, uint32_t stride, bool once) {
    return !once && rb.valid && rb.epoch == g_npu_cpu_epoch && rb.x == p && rb.stride == stride &&
           rb.m == e.rows && rb.k == e.cols;
  };
#ifndef NPU_DISABLE_LN_XBANK
  const bool b_bank = !copy && in_bank(e.b, e.b_stride, e.b_once);
  const bool a_bank = !b_bank && !e.a_rows && in_bank(e.a, e.a_stride, e.a_once);
#else
  const bool b_bank = false, a_bank = false;
#endif
  if (!e.a_const && !a_bank) npu_prepare_input(e.a, span(e.a_once ? 1 : e.rows, e.a_stride, e.cols));
  if (!copy && !e.b_const && !b_bank)
    npu_prepare_input(e.b, span(e.b_once ? 1 : e.rows, e.b_stride, e.cols));
  if (e.a_rows) npu_prepare_input(e.a_rows, sizeof(uintptr_t) * e.rows);
  const bool inval_after = npu_prepare_output(e.y, y_len, e.y_stride == (uint32_t)e.cols);
  if (inval_after) g_npu_defer = false;  // see npu_gemm
  uint64_t t1 = perf_get_mcycle64();

  const uint32_t flags = (e.a_once ? NPU_LN_A_ONCE : 0u) | (e.b_once ? NPU_LN_B_ONCE : 0u) |
                         (a_bank ? NPU_LN_A_BANK : 0u) | (b_bank ? NPU_LN_B_BANK : 0u) |
                         (e.a_rows ? NPU_LN_A_ROWS : 0u) | (copy ? NPU_LN_COPY : 0u) |
                         (e.y_bank ? NPU_LN_Y_BANK : 0u) | (e.ref ? NPU_LN_REF : 0u);
  npu_sync();
  NPU_REGW(0, e.a, e.a_stride);
  NPU_REGW(2, e.b, e.b_stride);
  NPU_REGW(4, e.y, e.y_stride);
  NPU_REGW(6, e.params, flags);
  NPU_REGW(8, e.rows, e.a_rows);
  NPU_REGW(10, e.cols, 0);
  g_npu_node_npu_only = true;
  NPU_GO(NPU_OP_LN, t1);
  uint64_t t2 = perf_get_mcycle64();

  drop_overwritten_x(e.y, y_len);
  if (e.y_bank)
    g_gemm_x[kXB] = {e.y, e.y_stride, g_npu_cpu_epoch, e.rows, e.cols, true, false, 0, e.ref};
  if (inval_after) npu_cache_inval(e.y, y_len);
  else add_clean(e.y, y_len);
  uint64_t t3 = perf_get_mcycle64();
  if (!g_npu_pending) g_npu_busy_cycles += t2 - t1;
  g_npu_cache_cycles += (t1 - t0) + (t3 - t2);
}

void npu_broadcast_launch(const int8_t* x, int8_t* y, uint32_t y_stride, int rows, int cols) {
  npu_sync();
  NPU_REGW(0, x, 0);
  NPU_REGW(4, y, y_stride);
  NPU_REGW(6, 0, NPU_LN_A_ONCE | NPU_LN_COPY);
  NPU_REGW(8, rows, 0);
  NPU_REGW(10, cols, 0);
  forget_gemm_x();
  g_npu_node_npu_only = true;
  uint64_t t1;
  NPU_GO(NPU_OP_LN, t1);
  if (!g_npu_pending) g_npu_busy_cycles += perf_get_mcycle64() - t1;
}
