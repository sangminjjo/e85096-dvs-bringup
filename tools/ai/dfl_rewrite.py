#!/usr/bin/env python3
"""dfl_rewrite.py - put the DFL softmax of an ultralytics YOLO ONNX export on the last axis.

    python3 dfl_rewrite.py yolo11n-320.onnx yolo11n-320-dfl.onnx

The export computes the box distances as
    [1,64,A] -Reshape-> [1,4,16,A] -Transpose(0,2,1,3)-> [1,16,4,A] -Softmax(axis=1)-> -Conv 1x1 (16->1, w=0..15)->
so the 16 bins of one distance lie 4*A floats apart and onnxruntime's Softmax works on a non-last axis
(9 ms of a 100 ms inference on the E850-96). Rewritten:
    [1,4,16,A] -Transpose(0,1,3,2)-> [1,4,A,16] -Softmax(axis=-1)-> -MatMul [16,1] (w=0..15)-> [1,4,A,1]
The result is the same up to float rounding; the script checks it with onnxruntime on random input.
"""
import sys

import numpy as np
import onnx
from onnx import helper, numpy_helper

src, dst = sys.argv[1:3]
m = onnx.load(src)
g = m.graph
node = {n.name: n for n in g.node}
init = {t.name: t for t in g.initializer}
tr, sm, cv = node['/model.23/dfl/Transpose'], node['/model.23/dfl/Softmax'], node['/model.23/dfl/conv/Conv']

for a in tr.attribute:
    if a.name == 'perm':
        a.ints[:] = [0, 1, 3, 2]
for a in sm.attribute:
    if a.name == 'axis':
        a.i = -1
w = numpy_helper.to_array(init[cv.input[1]]).reshape(1, 16).T.copy()    # [16, 1]
g.initializer.append(numpy_helper.from_array(w.astype(np.float32), '/model.23/dfl/matmul_w'))
mm = helper.make_node('MatMul', [cv.input[0], '/model.23/dfl/matmul_w'], [cv.output[0]], name='/model.23/dfl/MatMul')
i = list(g.node).index(cv)
g.node.remove(cv)
g.node.insert(i, mm)
g.initializer.remove(init[cv.input[1]])         # the conv weight is now unused
for v in list(g.value_info):                     # stale shapes of the changed tensors
    if v.name in (tr.output[0], sm.output[0], cv.output[0]):
        g.value_info.remove(v)
onnx.checker.check_model(m)
onnx.save(m, dst)

import onnxruntime as ort
x = np.random.rand(1, 3, 320, 320).astype(np.float32)
y0 = ort.InferenceSession(src, providers=['CPUExecutionProvider']).run(None, {'images': x})[0]
y1 = ort.InferenceSession(dst, providers=['CPUExecutionProvider']).run(None, {'images': x})[0]
print('wrote %s, max |difference| %.2e (box values up to %.0f)' % (dst, np.abs(y0 - y1).max(), np.abs(y0[:, :4]).max()))
