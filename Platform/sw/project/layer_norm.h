// Custom op AAML_LAYER_NORM (see layer_norm.cc).
#ifndef PLATFORM_SW_PROJECT_LAYER_NORM_H_
#define PLATFORM_SW_PROJECT_LAYER_NORM_H_

#include "tensorflow/lite/c/common.h"

#define AAML_LAYER_NORM_NAME "AAML_LAYER_NORM"
TfLiteRegistration* Register_AAML_LAYER_NORM();

#endif  // PLATFORM_SW_PROJECT_LAYER_NORM_H_
