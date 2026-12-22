// Custom op AAML_SELF_ATTN: scores, softmax and context of one attention
// block in one op (self_attn.cc).
#ifndef PLATFORM_SW_PROJECT_SELF_ATTN_H_
#define PLATFORM_SW_PROJECT_SELF_ATTN_H_

#include "tensorflow/lite/c/common.h"

#define AAML_SELF_ATTN_NAME "AAML_SELF_ATTN"

TfLiteRegistration* Register_AAML_SELF_ATTN();

// heads whose softmax was skipped (every output equal), of heads computed
extern uint32_t g_attn_heads_skipped, g_attn_heads;

#endif  // PLATFORM_SW_PROJECT_SELF_ATTN_H_
