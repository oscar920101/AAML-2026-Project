// Small helpers for the NPU-offloaded TFLM kernels.
#ifndef PLATFORM_SW_PROJECT_NPU_UTIL_H_
#define PLATFORM_SW_PROJECT_NPU_UTIL_H_

#include <stdint.h>

// Defined by the generated model_data.c (C linkage). Declared here instead of
// including the generated header, which may not exist yet in parallel builds.
extern "C" {
extern const uint8_t g_model[];
extern const int g_model_len;
}

// Tensor data that lives inside the model flatbuffer is read-only, so the CPU
// can never hold a dirty cache line for it (no clean needed before NPU reads).
static inline bool npu_is_model_const(const void* p) {
  const uint8_t* q = (const uint8_t*)p;
  return q >= g_model && q < g_model + g_model_len;
}

#endif  // PLATFORM_SW_PROJECT_NPU_UTIL_H_
