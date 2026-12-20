#!/usr/bin/env python3
"""dfl_cut.py - end an ultralytics YOLO ONNX export before its DFL and box decoding.

    python3 dfl_cut.py yolo11n-320.onnx yolo11n-320-cut.onnx

The export decodes all A anchors (A = 2100 at 320x320) inside the model: DFL (softmax over 16 bins and
their expected value) and dist2bbox (anchor -+ distance, x stride). Only the few anchors whose class
score passes the threshold are ever used, so the cut model stops at
    box_dist [1, 64, A]  (4 distances x 16 bins, raw)      = /model.23/Concat_output_0
    scores   [1, nc, A]  (class scores after the sigmoid)  = /model.23/Sigmoid_output_0
and decode() below (also used by ovdetect.py) does the rest for the kept anchors only.
The script checks decode() against the full model on random input.
"""
import sys

import numpy as np

BINS = 16


def anchors(size, strides=(8, 16, 32)):
    """Anchor centres (in grid cells, +0.5) and their stride, in the export's order: 8, 16, 32."""
    pts, st = [], []
    for s in strides:
        n = size // s
        y, x = np.meshgrid(np.arange(n) + 0.5, np.arange(n) + 0.5, indexing='ij')
        pts.append(np.stack([x.ravel(), y.ravel()], 1))
        st.append(np.full(n * n, s))
    return np.concatenate(pts).astype(np.float32), np.concatenate(st).astype(np.float32)


def decode(dist, pts, st):
    """dist [64, k] raw bins of k anchors -> boxes [k, 4] as x0, y0, x1, y1 in model input pixels."""
    d = dist.reshape(4, BINS, -1)
    e = np.exp(d - d.max(1, keepdims=True))
    lt_rb = (e * np.arange(BINS, dtype=np.float32)[:, None]).sum(1) / e.sum(1)   # [4, k]: l, t, r, b
    x0y0 = pts - lt_rb[:2].T
    x1y1 = pts + lt_rb[2:].T
    return np.concatenate([x0y0, x1y1], 1) * st[:, None]


if __name__ == '__main__':
    import onnx
    import onnx.utils
    import onnxruntime as ort

    src, dst = sys.argv[1:3]
    full = onnx.load(src)
    outs = {'/model.23/Concat_output_0': 'box_dist', '/model.23/Sigmoid_output_0': 'scores'}
    onnx.utils.extract_model(src, dst, ['images'], list(outs))
    m = onnx.load(dst)
    for n in m.graph.node:                           # give the outputs short names
        n.output[:] = [outs.get(o, o) for o in n.output]
    for o in m.graph.output:
        o.name = outs[o.name]
    del m.metadata_props[:]
    m.metadata_props.extend(full.metadata_props)     # class names etc.
    onnx.checker.check_model(m)
    onnx.save(m, dst)

    size = full.graph.input[0].type.tensor_type.shape.dim[2].dim_value
    x = np.random.rand(1, 3, size, size).astype(np.float32)
    y = ort.InferenceSession(src, providers=['CPUExecutionProvider']).run(None, {'images': x})[0][0]
    dist, sc = ort.InferenceSession(dst, providers=['CPUExecutionProvider']).run(None, {'images': x})
    pts, st = anchors(size)
    b = decode(dist[0], pts, st)
    xywh = np.concatenate([(b[:, :2] + b[:, 2:]) / 2, b[:, 2:] - b[:, :2]], 1).T
    print('wrote %s: %d nodes (full %d), outputs %s %s; boxes max |difference| %.2e, scores %.2e' % (
        dst, len(m.graph.node), len(full.graph.node), list(dist.shape), list(sc.shape),
        np.abs(xywh - y[:4]).max(), np.abs(sc[0] - y[4:]).max()))
