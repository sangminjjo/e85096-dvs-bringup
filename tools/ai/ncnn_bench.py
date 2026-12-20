#!/usr/bin/env python3
"""ncnn_bench.py - time an ncnn model (ultralytics export: in0 -> out0) and compare it with the ONNX one.

    /opt/ai/bin/python ncnn_bench.py DIR/model.ncnn.param [--onnx yolo11n-320.onnx] [--threads 6] [--n 30]

For each mode (fp32: no fp16 at all; fp16: fp16 storage + arithmetic, the ncnn default on CPUs with
asimdhp such as the Cortex-A55) prints the median and best time, and, with --onnx, the largest
difference between the outputs on one random input: box values are pixels (0..320), scores 0..1.
"""
import argparse
import time

import ncnn
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument('param')
ap.add_argument('--onnx')
ap.add_argument('--threads', type=int, default=6)
ap.add_argument('--n', type=int, default=30)
ap.add_argument('--modes', default='fp32,fp16')
a = ap.parse_args()

S = 320
x = np.random.default_rng(0).random((3, S, S), dtype=np.float32)
ref = None
if a.onnx:
    import onnxruntime as ort
    s = ort.InferenceSession(a.onnx, providers=['CPUExecutionProvider'])
    ref = s.run(None, {s.get_inputs()[0].name: x[None]})[0][0]


def load(fp16):
    net = ncnn.Net()
    net.opt.num_threads = a.threads
    net.opt.use_fp16_packed = fp16
    net.opt.use_fp16_storage = fp16
    net.opt.use_fp16_arithmetic = fp16
    net.opt.use_bf16_storage = False
    net.load_param(a.param)
    net.load_model(a.param[:-len('.param')] + '.bin')
    return net


def run(net):
    with net.create_extractor() as ex:
        ex.input('in0', ncnn.Mat(x).clone())
        return np.array(ex.extract('out0')[1])


for mode in a.modes.split(','):
    net = load(mode == 'fp16')
    for _ in range(3):
        y = run(net)
    ts = []
    for _ in range(a.n):
        t0 = time.perf_counter()
        y = run(net)
        ts.append((time.perf_counter() - t0) * 1000)
    ts.sort()
    msg = 'ncnn %s threads=%d: median %.1f ms, best %.1f ms (%.1f fps)' % (
        mode, a.threads, ts[len(ts) // 2], ts[0], 1000 / ts[len(ts) // 2])
    if ref is not None:
        msg += '; vs onnx: boxes max |diff| %.3f px, scores max |diff| %.4f' % (
            np.abs(y[:4] - ref[:4]).max(), np.abs(y[4:] - ref[4:]).max())
    print(msg, flush=True)
    net.clear()
