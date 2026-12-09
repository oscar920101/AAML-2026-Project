#!/usr/bin/env python3
"""List the operators of a .tflite model with their tensors.

usage: list_ops.py model.tflite [first_op] [last_op]   (needs `pip install tflite`)

One line per op: index, op name, inputs and outputs. A tensor prints as
t<index>[shape], then C if it is a constant (followed by its values when it is
a small int32 tensor), then s=<scale> z=<zero point> for per-tensor quantization.
"""
import sys

import numpy as np
import tflite

OP_NAMES = {v: k for k, v in tflite.BuiltinOperator.__dict__.items() if not k.startswith('_')}


def tensor_str(model, graph, i):
    if i < 0:
        return '-'
    t = graph.Tensors(i)
    shape = list(t.ShapeAsNumpy()) if t.ShapeLength() else []
    buf = model.Buffers(t.Buffer())
    const = buf.DataLength() > 0
    s = 't%d%s' % (i, shape)
    if const:
        s += 'C'
        if t.Type() == tflite.TensorType.INT32 and buf.DataLength() <= 64:
            s += '=' + str(list(np.frombuffer(buf.DataAsNumpy().tobytes(), dtype=np.int32)))
    q = t.Quantization()
    if q is not None and q.ScaleLength() == 1:
        s += ' s=%.3g z=%d' % (q.Scale(0), q.ZeroPoint(0))
    return s


def main():
    model = tflite.Model.GetRootAsModel(open(sys.argv[1], 'rb').read(), 0)
    graph = model.Subgraphs(0)
    n = graph.OperatorsLength()
    lo = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    hi = int(sys.argv[3]) if len(sys.argv) > 3 else n
    for k in range(lo, min(hi, n)):
        op = graph.Operators(k)
        oc = model.OperatorCodes(op.OpcodeIndex())
        code = max(oc.BuiltinCode(), oc.DeprecatedBuiltinCode())
        name = OP_NAMES.get(code, str(code))
        if name == 'CUSTOM':
            name = oc.CustomCode().decode()
        ins = [tensor_str(model, graph, i) for i in op.InputsAsNumpy()]
        outs = [tensor_str(model, graph, i) for i in op.OutputsAsNumpy()]
        print(k, name, 'in', ins, 'out', outs)
    print('%d ops' % n)


if __name__ == '__main__':
    main()
