#!/usr/bin/env python3
"""roofmodels.py - tiny ONNX models that measure the E850-96 CPU's roofs with onnxruntime itself.

    python3 roofmodels.py OUTDIR          (WSL, needs the onnx package)
    /opt/ai/bin/python bench.py OUTDIR/roof-matmul.onnx --threads 6   (board)

roof-matmul.onnx   [1024,1024] x [1024,1024] (weights inside)        2.147 GFLOP  -> compute roof
roof-conv.onnx     3x3 conv 128 -> 128 on 40x40 (like YOLO's backbone) 0.472 GFLOP -> conv roof
roof-add.onnx      x + 1, x 16 Mi floats (64 MiB), result 64 MiB     128 MiB moved -> memory roof

Each has one input, so bench.py can time it.
"""
import os
import sys

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

out = sys.argv[1] if len(sys.argv) > 1 else '.'
os.makedirs(out, exist_ok=True)
rng = np.random.default_rng(0)


def save(name, nodes, inp, outp, inits):
    g = helper.make_graph(nodes, name, [inp], [outp], [numpy_helper.from_array(v, k) for k, v in inits.items()])
    m = helper.make_model(g, opset_imports=[helper.make_opsetid('', 17)])
    m.ir_version = 8
    onnx.checker.check_model(m)
    onnx.save(m, os.path.join(out, name + '.onnx'))
    print(name, 'ok')


N = 1024
save('roof-matmul', [helper.make_node('MatMul', ['x', 'w'], ['y'])],
     helper.make_tensor_value_info('x', TensorProto.FLOAT, [N, N]),
     helper.make_tensor_value_info('y', TensorProto.FLOAT, [N, N]),
     {'w': rng.standard_normal((N, N), np.float32)})

C, HW = 128, 40
save('roof-conv', [helper.make_node('Conv', ['x', 'w', 'b'], ['y'], kernel_shape=[3, 3], pads=[1, 1, 1, 1])],
     helper.make_tensor_value_info('x', TensorProto.FLOAT, [1, C, HW, HW]),
     helper.make_tensor_value_info('y', TensorProto.FLOAT, [1, C, HW, HW]),
     {'w': rng.standard_normal((C, C, 3, 3), np.float32) * 0.05, 'b': np.zeros(C, np.float32)})

M = 16 * 1024 * 1024
save('roof-add', [helper.make_node('Add', ['x', 'c'], ['y'])],
     helper.make_tensor_value_info('x', TensorProto.FLOAT, [M]),
     helper.make_tensor_value_info('y', TensorProto.FLOAT, [M]),
     {'c': np.ones(1, np.float32)})            # scalar: only x is read
