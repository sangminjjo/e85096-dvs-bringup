#!/usr/bin/env python3
"""bench.py - time an ONNX model on the E850-96 CPU (onnxruntime, CPUExecutionProvider).

    /opt/ai/bin/python bench.py model.onnx [--threads 1,2,4,8] [--n 20]

Feeds a random image-shaped input (the speed does not depend on the pixel values) and prints the
median and best latency for each thread count.
"""
import argparse
import time

import numpy as np
import onnxruntime as ort

ap = argparse.ArgumentParser()
ap.add_argument('model')
ap.add_argument('--threads', default='1,2,4,8')
ap.add_argument('--n', type=int, default=20)
a = ap.parse_args()

for t in [int(x) for x in a.threads.split(',')]:
    so = ort.SessionOptions()
    so.intra_op_num_threads = t
    s = ort.InferenceSession(a.model, so, providers=['CPUExecutionProvider'])
    i = s.get_inputs()[0]
    shape = [d if isinstance(d, int) else 1 for d in i.shape]
    x = (np.random.rand(*shape).astype(np.uint8 if 'uint8' in i.type else np.float32))
    for _ in range(3):                      # warm-up
        s.run(None, {i.name: x})
    ts = []
    for _ in range(a.n):
        t0 = time.perf_counter()
        s.run(None, {i.name: x})
        ts.append((time.perf_counter() - t0) * 1000)
    ts.sort()
    print('threads=%d  input=%s  median=%.1f ms  best=%.1f ms  (%.1f fps)' %
          (t, shape, ts[len(ts) // 2], ts[0], 1000 / ts[len(ts) // 2]), flush=True)
