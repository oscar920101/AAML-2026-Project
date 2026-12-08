// Per-op cycle profiler (development only).
// Enabled by building with APP_DEFINES += -DOP_PROFILE; otherwise unused and
// the inference path is exactly the stock one.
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
  const char* tags_[kMaxTags] = {};
  uint64_t cycles_[kMaxTags] = {};
  uint32_t calls_[kMaxTags] = {};
  int ntags_ = 0;
  int stack_tag_[kMaxDepth] = {};
  uint64_t stack_start_[kMaxDepth] = {};
  int depth_ = 0;
};

#endif  // PLATFORM_SW_PROJECT_OP_PROFILER_H_
