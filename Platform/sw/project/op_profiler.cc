#include "op_profiler.h"

#include <stdio.h>
#include <string.h>

#include "npu.h"
#include "npu_tflm.h"
#include "perf.h"

uint32_t OpCycleProfiler::BeginEvent(const char* tag) {
  int idx = -1;
  for (int i = 0; i < ntags_; ++i) {
    if (tags_[i] == tag || strcmp(tags_[i], tag) == 0) {
      idx = i;
      break;
    }
  }
  if (idx < 0 && ntags_ < kMaxTags) {
    idx = ntags_++;
    tags_[idx] = tag;
  }
  if (depth_ >= kMaxDepth) return 0xFFFFFFFFu;
  stack_tag_[depth_] = idx;
  stack_npu_[depth_] = g_npu_busy_cycles;
  stack_cache_[depth_] = g_npu_cache_cycles;
  stack_start_[depth_] = perf_get_mcycle64();
  return depth_++;
}

void OpCycleProfiler::EndEvent(uint32_t h) {
  uint64_t now = perf_get_mcycle64();
  if (h == 0xFFFFFFFFu || (int)h >= depth_) return;
  int idx = stack_tag_[h];
  if (idx >= 0) {
    const uint64_t cyc = now - stack_start_[h];
    const uint64_t npu = g_npu_busy_cycles - stack_npu_[h];
    const uint64_t cache = g_npu_cache_cycles - stack_cache_[h];
    cycles_[idx] += cyc;
    npu_[idx] += npu;
    cache_[idx] += cache;
    calls_[idx] += 1;
#ifdef OP_PROFILE_TRACE
    if (ntrace_ < kMaxTrace) {
      tr_tag_[ntrace_] = (uint8_t)idx;
      tr_cyc_[ntrace_] = (uint32_t)cyc;
      tr_npu_[ntrace_] = (uint32_t)npu;
      tr_cache_[ntrace_] = (uint32_t)cache;
      ++ntrace_;
    }
#endif
  }
  depth_ = h;
}

extern uint64_t g_npu_wait_cycles, g_npu_op_cycles;
static uint64_t s_wait0 = 0, s_op0 = 0;

void OpCycleProfiler::Reset() {
#ifdef NPU_TRACE
  npu_trace_reset();
#endif
  s_wait0 = g_npu_wait_cycles;
  s_op0 = g_npu_op_cycles;
  for (int i = 0; i < ntags_; ++i) {
    cycles_[i] = 0;
    npu_[i] = 0;
    cache_[i] = 0;
    calls_[i] = 0;
  }
  depth_ = 0;
#ifdef OP_PROFILE_TRACE
  ntrace_ = 0;
#endif
}

static void print_u64(uint64_t v) {
  if (v >= 1000000000ULL) {
    printf("%u%09u", (unsigned)(v / 1000000000ULL),
           (unsigned)(v % 1000000000ULL));
  } else {
    printf("%u", (unsigned)v);
  }
}

void OpCycleProfiler::Print() const {
  uint64_t total = 0;
  for (int i = 0; i < ntags_; ++i) total += cycles_[i];
  printf("\n[PROF] op calls cycles permille npu cache\n");
  for (int i = 0; i < ntags_; ++i) {
    uint32_t permille = total ? (uint32_t)((cycles_[i] * 1000) / total) : 0;
    printf("[PROF] %s %u ", tags_[i], (unsigned)calls_[i]);
    print_u64(cycles_[i]);
    printf(" %u ", (unsigned)permille);
    print_u64(npu_[i]);
    printf(" ");
    print_u64(cache_[i]);
    printf("\n");
  }
  uint64_t npu = 0, cache = 0;
  for (int i = 0; i < ntags_; ++i) { npu += npu_[i]; cache += cache_[i]; }
  printf("[PROF] TOTAL - ");
  print_u64(total);
  printf("\n[PROF] npu_busy - ");
  print_u64(npu);
  printf("\n[PROF] npu_cache - ");
  print_u64(cache);
  // CPU time blocked in WAIT, and the NPU ops' own durations (WAIT's return)
  printf("\n[PROF] npu_wait - ");
  print_u64(g_npu_wait_cycles - s_wait0);
  printf("\n[PROF] npu_op - ");
  print_u64(g_npu_op_cycles - s_op0);
#ifdef NPU_TRACE
  printf("\n");
  npu_trace_print();
#endif
  printf("\n[PROF] npu_ewise calls=%u fallbacks=%u\n", (unsigned)g_npu_ew_calls,
         (unsigned)g_npu_ew_fallbacks);
#ifdef OP_PROFILE_TRACE
  printf("[TRACE] node op cycles npu cache\n");
  for (int i = 0; i < ntrace_; ++i) {
    printf("[TRACE] %d %s %u %u %u\n", i, tags_[tr_tag_[i]], (unsigned)tr_cyc_[i],
           (unsigned)tr_npu_[i], (unsigned)tr_cache_[i]);
  }
#endif
}
