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
  stack_start_[depth_] = perf_get_mcycle64();
  return depth_++;
}

void OpCycleProfiler::EndEvent(uint32_t h) {
  uint64_t now = perf_get_mcycle64();
  if (h == 0xFFFFFFFFu || (int)h >= depth_) return;
  int idx = stack_tag_[h];
  if (idx >= 0) {
    cycles_[idx] += now - stack_start_[h];
    calls_[idx] += 1;
  }
  depth_ = h;
}

void OpCycleProfiler::Reset() {
  for (int i = 0; i < ntags_; ++i) {
    cycles_[i] = 0;
    calls_[i] = 0;
  }
  depth_ = 0;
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
  printf("\n[PROF] op calls cycles permille\n");
  for (int i = 0; i < ntags_; ++i) {
    uint32_t permille = total ? (uint32_t)((cycles_[i] * 1000) / total) : 0;
    printf("[PROF] %s %u ", tags_[i], (unsigned)calls_[i]);
    print_u64(cycles_[i]);
    printf(" %u\n", (unsigned)permille);
  }
  printf("[PROF] TOTAL - ");
  print_u64(total);
  printf("\n[PROF] npu_busy - ");
  print_u64(g_npu_busy_cycles);
  printf("\n[PROF] npu_cache - ");
  print_u64(g_npu_cache_cycles);
  printf("\n[PROF] npu_ewise calls=%u fallbacks=%u\n", (unsigned)g_npu_ew_calls,
         (unsigned)g_npu_ew_fallbacks);
}
