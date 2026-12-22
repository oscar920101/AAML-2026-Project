#include "tflm_ops.h"

#include "attn_pre.h"
#include "head_bmm.h"
#include "layer_norm.h"
#include "self_attn.h"
#include "uniform_attn.h"

void tflm_register_project_ops(ProjectOpResolver* resolver) {
    resolver->AddAdd();
    resolver->AddBatchMatMul();
    resolver->AddCast();
    resolver->AddDequantize();
    resolver->AddFullyConnected();
    resolver->AddGather();
    resolver->AddMean();
    resolver->AddMul();
    resolver->AddQuantize();
    resolver->AddReshape();
    resolver->AddRsqrt();
    resolver->AddSoftmax();
    resolver->AddSquaredDifference();
    resolver->AddStridedSlice();
    resolver->AddSub();
    resolver->AddTanh();
    resolver->AddTranspose();
    resolver->AddRelu();
    // model rewrite (tools/model_rewrite): BATCH_MATMUL with folded TRANSPOSEs
    resolver->AddCustom(AAML_HEAD_BMM_NAME, Register_AAML_HEAD_BMM());
    // model rewrite: MUL -> ADD(mask) -> ADD in front of each softmax
    resolver->AddCustom(AAML_ATTN_PRE_NAME, Register_AAML_ATTN_PRE());
    // model rewrite: attention blocks whose scores cannot change the softmax
    resolver->AddCustom(AAML_UNIFORM_ATTN_NAME, Register_AAML_UNIFORM_ATTN());
    // model rewrite: scores, softmax and context of the other blocks
    resolver->AddCustom(AAML_SELF_ATTN_NAME, Register_AAML_SELF_ATTN());
    // model rewrite: the ten ops of each LayerNorm
    resolver->AddCustom(AAML_LAYER_NORM_NAME, Register_AAML_LAYER_NORM());
}