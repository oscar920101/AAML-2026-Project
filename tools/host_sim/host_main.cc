// =============================================================================
// host_main.cc -- x86 host simulation of the BERT TFLM run.
//
// Builds the exact same TFLM sources (pristine tflite-micro + tflm_patches)
// plus the project NPU driver, but replaces the CUSTOM-0 instruction with the
// C model in npu_model.cc.  Used to check bit-exactness of every kernel change
// in seconds instead of re-running on the board.
//
// usage: host_sim [num_samples] [-p]      (-p prints per-op time profile)
//        host_sim -r N                    N random inputs, prints output bytes
// =============================================================================
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <chrono>
#include <map>
#include <string>

#include "model_data.h"
#include "model_io.h"
#include "npu_tflm.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_profiler_interface.h"
#include "tensorflow/lite/schema/schema_generated.h"
#include "tflm_ops.h"

extern void reset_profile_state();
extern void print_profile_summary();

extern "C" void DebugLog(const char* s) { fputs(s, stdout); }

namespace {

#ifndef TENSOR_ARENA_SIZE
#define TENSOR_ARENA_SIZE (8 * 1024 * 1024)
#endif
alignas(16) uint8_t tensor_arena[TENSOR_ARENA_SIZE];

class HostProfiler : public tflite::MicroProfilerInterface {
 public:
  uint32_t BeginEvent(const char* tag) override {
    tags_[n_] = tag;
    start_[n_] = std::chrono::steady_clock::now();
    return n_++;
  }
  void EndEvent(uint32_t h) override {
    double us = std::chrono::duration<double, std::micro>(
                    std::chrono::steady_clock::now() - start_[h]).count();
    auto& e = stats_[tags_[h]];
    e.first += us;
    e.second += 1;
    n_ = h;  // events are strictly nested (one op at a time)
  }
  void Print() const {
    double total = 0;
    for (auto& kv : stats_) total += kv.second.first;
    printf("\n%-22s %8s %12s %7s\n", "op", "calls", "time(ms)", "share");
    for (auto& kv : stats_) {
      printf("%-22s %8d %12.2f %6.2f%%\n", kv.first.c_str(), kv.second.second,
             kv.second.first / 1000.0, 100.0 * kv.second.first / total);
    }
    printf("%-22s %8s %12.2f\n", "TOTAL", "", total / 1000.0);
  }

 private:
  const char* tags_[16];
  std::chrono::steady_clock::time_point start_[16];
  uint32_t n_ = 0;
  std::map<std::string, std::pair<double, int>> stats_;
};

}  // namespace

int main(int argc, char** argv) {
  int nsamples = -1, random_trials = 0;
  bool prof = false;
  for (int i = 1; i < argc; ++i) {
    if (!strcmp(argv[i], "-p")) prof = true;
    else if (!strcmp(argv[i], "-r") && i + 1 < argc) random_trials = atoi(argv[++i]);
    else nsamples = atoi(argv[i]);
  }
  setvbuf(stdout, nullptr, _IONBF, 0);
  reset_profile_state();
  const tflite::Model* model = tflite::GetModel(g_model);
  ProjectOpResolver resolver;
  tflm_register_project_ops(&resolver);
  HostProfiler profiler;
  tflite::MicroInterpreter interpreter(model, resolver, tensor_arena,
                                       sizeof(tensor_arena), nullptr,
                                       prof ? &profiler : nullptr);
  if (interpreter.AllocateTensors() != kTfLiteOk) {
    printf("AllocateTensors failed.\n");
    return 1;
  }
  printf("arena used: %u bytes\n", (unsigned)interpreter.arena_used_bytes());
  const uint32_t lut_builds_prepare = g_npu_lut_builds;
  printf("LUTs built in Prepare: %u\n", (unsigned)lut_builds_prepare);
  TfLiteTensor* in0 = interpreter.input(0);
  TfLiteTensor* in1 = interpreter.input(1);
  TfLiteTensor* out = interpreter.output(0);
  if (random_trials > 0) {
    // Random inputs: token ids uniform over the vocabulary, attention mask a
    // run of leading 1s (random length) or, every 4th trial, random 0/1. Prints
    // the raw output bytes, to diff two builds (e.g. two models).
    uint32_t seed = 12345;
    auto rnd = [&seed]() { seed = seed * 1664525u + 1013904223u; return seed >> 8; };
    for (int r = 0; r < random_trials; ++r) {
      for (TfLiteTensor* t : {in0, in1}) {
        const bool is_mask = t->name && strstr(t->name, "mask");
        const int n = (int)(t->bytes / 4);
        const int len = 1 + (int)(rnd() % n);
        for (int i = 0; i < n; ++i) {
          int32_t v;
          if (!is_mask) v = (int32_t)(rnd() % 30522);
          else if (r % 4 == 3) v = (int32_t)(rnd() & 1);
          else v = i < len ? 1 : 0;
          if (t->type == kTfLiteInt32) t->data.i32[i] = v;
          else if (t->type == kTfLiteInt8) t->data.int8[i] = (int8_t)v;
        }
      }
      if (interpreter.Invoke() != kTfLiteOk) {
        printf("Invoke failed\n");
        return 1;
      }
      printf("trial %d:", r);
      for (size_t i = 0; i < out->bytes; ++i) printf(" %02x", (unsigned)(uint8_t)out->data.raw[i]);
      printf("\n");
    }
    return 0;
  }
  size_t n = model_io_sample_count();
  if (nsamples >= 0 && (size_t)nsamples < n) n = nsamples;
  for (size_t s = 0; s < n; ++s) {
    const char* only = getenv("HOST_SAMPLE");  // run just this sample
    if (only && (size_t)atoi(only) != s) continue;
    printf("\n== Test Case %u ==\n", (unsigned)s);
    model_io_prepare_input(in0, s);
    model_io_prepare_input(in1, s);
    auto t0 = std::chrono::steady_clock::now();
    if (interpreter.Invoke() != kTfLiteOk) {
      printf("Invoke failed\n");
      return 1;
    }
    double ms = std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - t0).count();
    model_io_verify_output(out, s);
    printf("host time: %.1f ms\n", ms);
  }
  // every table should come from Prepare; one built in Invoke means a
  // kernel's Prepare hook missed it (costs cycles in the first sample)
  printf("LUTs built in Invoke: %u\n",
         (unsigned)(g_npu_lut_builds - lut_builds_prepare));
  print_profile_summary();
  if (prof) profiler.Print();
  return 0;
}
