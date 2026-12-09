// Custom op AAML_ATTN_PRE (see attn_pre.cc).
#ifndef PLATFORM_SW_PROJECT_ATTN_PRE_H_
#define PLATFORM_SW_PROJECT_ATTN_PRE_H_

#include "tensorflow/lite/c/common.h"

#define AAML_ATTN_PRE_NAME "AAML_ATTN_PRE"
TfLiteRegistration* Register_AAML_ATTN_PRE();

#endif  // PLATFORM_SW_PROJECT_ATTN_PRE_H_
