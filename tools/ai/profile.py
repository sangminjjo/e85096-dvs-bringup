#!/usr/bin/env python3
"""profile.py - where an ONNX model spends its time on the E850-96 CPU (onnxruntime node profiling).

    /opt/ai/bin/python profile.py model.onnx [--threads 6] [--n 20] [--top 15]

Runs the model --n times with onnxruntime's profiler on, then sums the node events (warm-up runs
dropped) by operator type and by YOLO block (the "/model.N/" part of the node name), and lists the
slowest single nodes. Times are per inference.
"""
import argparse
import collections
import json
import os
import re

import numpy as np
import onnxruntime as ort

ap = argparse.ArgumentParser()
ap.add_argument('model')
ap.add_argument('--threads', type=int, default=6)
ap.add_argument('--n', type=int, default=20)
ap.add_argument('--top', type=int, default=15)
ap.add_argument('--csv', help='also write per-node times (ms per inference): name,op,ms')
a = ap.parse_args()

so = ort.SessionOptions()
so.intra_op_num_threads = a.threads
so.enable_profiling = True
so.profile_file_prefix = '/tmp/ortprof'
s = ort.InferenceSession(a.model, so, providers=['CPUExecutionProvider'])
i = s.get_inputs()[0]
x = np.random.rand(*i.shape).astype(np.float32)
WARM = 3
for _ in range(WARM + a.n):
    s.run(None, {i.name: x})
path = s.end_profiling()
ev = json.load(open(path))
os.remove(path)

runs = [e for e in ev if e.get('name') == 'model_run']
t_run = sorted(e['dur'] for e in runs[WARM:])[len(runs[WARM:]) // 2] / 1000
start = runs[WARM]['ts']                           # drop the warm-up runs
nodes = [e for e in ev if e.get('cat') == 'Node' and e['name'].endswith('_kernel_time') and e['ts'] >= start]

by_op, by_blk, by_node = collections.Counter(), collections.Counter(), collections.Counter()
for e in nodes:
    d = e['dur'] / 1000 / a.n                      # ms per inference
    op = e['args'].get('op_name', '?')
    name = e['name'][:-len('_kernel_time')]
    m = re.match(r'/model\.(\d+)/', name)
    by_op[op] += d
    by_blk[('model.%s' % m.group(1)) if m else '(other)'] += d
    by_node[(name, op)] += d
tot = sum(by_op.values())

if a.csv:
    with open(a.csv, 'w') as f:
        f.write('name,op,ms\n')
        for (k, op), v in by_node.items():
            f.write('%s,%s,%.4f\n' % (k, op, v))

print('model_run median %.1f ms, node sum %.1f ms (threads=%d, n=%d)' % (t_run, tot, a.threads, a.n))
print('\n== by operator type')
for k, v in by_op.most_common():
    print('%-12s %7.2f ms %5.1f%%' % (k, v, 100 * v / tot))
print('\n== by YOLO block (/model.N/)')
for k, v in sorted(by_blk.items(), key=lambda kv: (len(kv[0]), kv[0])):
    print('%-10s %7.2f ms %5.1f%%' % (k, v, 100 * v / tot))
print('\n== slowest %d nodes' % a.top)
for (k, op), v in by_node.most_common(a.top):
    print('%7.2f ms  %-8s %s' % (v, op, k))
