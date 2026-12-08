// Per-op cycle profiler (development only).
// Enabled by building with APP_DEFINES += -DOP_PROFILE; otherwise unused and
// the inference path is exactly the stock one.
//
// For each op type it reports total cycles, the part spent waiting for the
// NPU (npu) and the part spent on D-cache clean/invalidate (cache); the rest
// is CPU time. With -DOP_PROFILE_TRACE it also prints one line per node of
// the first inference.
#ifndef PLATFORM_SW_PROJECT_OP_PROFILER_H_
#define PLATFORM_SW_PROJECT_OP_PROFILER_H_

#include <stdint.h>

#include "tensorflow/lite/micro/micro_profiler_interface.h"

class OpCycleProfiler : public tflite::MicroProfilerInterface {
 public:
  uint32_t BeginEvent(const char* tag) override;
  void EndEvent(uint32_t event_handle) override;
  void Reset();
  void Print() const;

 private:
  static constexpr int kMaxTags = 32;
  static constexpr int kMaxDepth = 4;
  static constexpr int kMaxTrace = 512;
  const char* tags_[kMaxTags] = {};
  uint64_t cycles_[kMaxTags] = {};
  uint64_t npu_[kMaxTags] = {};
  uint64_t cache_[kMaxTags] = {};
  uint32_t calls_[kMaxTags] = {};
  int ntags_ = 0;
  int stack_tag_[kMaxDepth] = {};
  uint64_t stack_start_[kMaxDepth] = {};
  uint64_t stack_npu_[kMaxDepth] = {};
  uint64_t stack_cache_[kMaxDepth] = {};
  int depth_ = 0;
#ifdef OP_PROFILE_TRACE
  uint8_t tr_tag_[kMaxTrace] = {};
  uint32_t tr_cyc_[kMaxTrace] = {};
  uint32_t tr_npu_[kMaxTrace] = {};
  uint32_t tr_cache_[kMaxTrace] = {};
  int ntrace_ = 0;
#endif
};

#endif  // PLATFORM_SW_PROJECT_OP_PROFILER_H_
