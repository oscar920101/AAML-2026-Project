// Pass 7: constant folding of int8 MULs whose output does not depend on their
// input. A MUL(x, c) with a constant scalar c whose int8 result is the same
// value v for all 256 possible x has a constant output, whatever produced x.
// Its output tensor becomes a constant filled with v, the MUL is removed, and
// so is every op that then has no reader left (dead code).
//
// In this model that is the attention-mask chain RESHAPE -> CAST -> QUANTIZE
// -> SUB(1, mask) -> MUL(., -10000): the MUL's output scale (39.2) is so coarse
// that every int8 input gives 127 (real 0), so the mask cannot change anything
// (see NOTES.md, "Padding skip is not exact").
//
// The check uses TFLM's own code: QuantizeMultiplier for the parameters, as
// mul_common.cc computes them, and reference_integer_ops::MulElementwise for
// every input value.
#include <cstdio>

#include "passes.h"
#include "tensorflow/lite/kernels/internal/quantization_util.h"
#include "tensorflow/lite/kernels/internal/reference/integer_ops/mul.h"

namespace rewrite {

namespace {

// The int8 value MUL(x, c) gives for every x, if it is the same for all.
bool ConstantMulOutput(Graph& G, int k, int* x_in, int8_t* value) {
  OperatorT& op = G.Op(k);
  if (op.inputs.size() != 2 || op.outputs.size() != 1) return false;
  const auto* mo = op.builtin_options.AsMulOptions();
  if (mo && mo->fused_activation_function != ActivationFunctionType_NONE) return false;
  int xi = -1;
  int8_t c = 0;
  for (int i = 0; i < 2; ++i) {
    const int t = op.inputs[i];
    if (t >= 0 && G.IsConst(t) && G.ScalarConstI8(t, &c)) {
      if (xi >= 0) return false;  // both constant: not our pattern
      xi = op.inputs[1 - i];
    }
  }
  if (xi < 0 || G.IsConst(xi)) return false;
  const int ci = op.inputs[0] == xi ? op.inputs[1] : op.inputs[0];
  const bool x_first = op.inputs[0] == xi;
  const int y = op.outputs[0];
  Quant qx, qc, qy;
  if (G.Tensor(xi).type != TensorType_INT8 || G.Tensor(y).type != TensorType_INT8 ||
      !PerTensorQuant(G.Tensor(xi), &qx) || !PerTensorQuant(G.Tensor(ci), &qc) ||
      !PerTensorQuant(G.Tensor(y), &qy))
    return false;

  // parameters exactly as TFLM's MulPrepare / EvalMulQuantizedReference set them
  tflite::ArithmeticParams p = {};
  const Quant& q1 = x_first ? qx : qc;
  const Quant& q2 = x_first ? qc : qx;
  const double real = static_cast<double>(q1.scale) * static_cast<double>(q2.scale) /
                      static_cast<double>(qy.scale);
  int32_t mult;
  int shift;
  tflite::QuantizeMultiplier(real, &mult, &shift);
  p.input1_offset = -q1.zp;
  p.input2_offset = -q2.zp;
  p.output_offset = qy.zp;
  p.output_multiplier = mult;
  p.output_shift = shift;
  p.quantized_activation_min = -128;  // kTfLiteActNone on int8
  p.quantized_activation_max = 127;

  int8_t v0 = 0;
  for (int s = -128; s < 128; ++s) {
    const int8_t xv = (int8_t)s;
    int8_t r;
    if (x_first) tflite::reference_integer_ops::MulElementwise(1, p, &xv, &c, &r);
    else tflite::reference_integer_ops::MulElementwise(1, p, &c, &xv, &r);
    if (s == -128) v0 = r;
    if (r != v0) return false;
  }
  *x_in = xi;
  *value = v0;
  return true;
}

}  // namespace

int FoldConstantMuls(Graph& G) {
  int folded = 0;
  for (int k = 0; k < (int)G.g.operators.size(); ++k) {
    if (G.Code(k) != BuiltinOperator_MUL) continue;
    int xi;
    int8_t v;
    if (!ConstantMulOutput(G, k, &xi, &v)) continue;
    const int y = G.Op(k).outputs[0];
    if (G.IsGraphIo(y)) continue;
    size_t n = 1;
    for (int d : G.Tensor(y).shape) n *= (size_t)d;
    auto buf = std::make_unique<BufferT>();
    buf->data.assign(n, (uint8_t)v);
    G.m.buffers.push_back(std::move(buf));
    G.Tensor(y).buffer = G.m.buffers.size() - 1;
    G.drop[k] = true;
    printf("pass 7: MUL output %s is the constant %d for every input (%zu bytes)\n",
           G.Tensor(y).name.c_str(), (int)v, n);
    ++folded;
  }
  if (!folded) return 0;
  G.Compact();
  // remove ops none of whose outputs is read any more (repeat until stable)
  for (bool changed = true; changed;) {
    changed = false;
    for (int k = 0; k < (int)G.g.operators.size(); ++k) {
      bool used = false;
      for (int t : G.Op(k).outputs)
        if (t >= 0 && (G.IsGraphIo(t) || !G.consumers[t].empty())) used = true;
      if (!used) {
        printf("pass 7: removed dead %s\n", EnumNameBuiltinOperator(G.Code(k)));
        G.drop[k] = true;
        changed = true;
      }
    }
    if (changed) G.Compact();
  }
  return folded;
}

}  // namespace rewrite
