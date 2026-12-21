#!/usr/bin/env python3
"""ncnn_sweep.py - time one ncnn model under several settings, one line per setting.

    /opt/ai/bin/python ncnn_sweep.py MODEL.param --threads 1,2,4,6,8 [--fp32] [--no-winograd] [--no-packing]
                                    [--blocktime MS] [--n 20]

For each thread count prints: median and best wall time per inference, CPU time per inference
(all threads, from getrusage), CPU/wall (how many cores were busy on average), and voluntary /
involuntary context switches per inference. CPU time far above threads x useful work means
threads spent the time spinning while waiting for each other.

Waiting policy: ncnn's OpenMP threads spin for opt.openmp_blocktime ms (default 20) before
sleeping. --blocktime 0 makes them sleep at once. OMP_WAIT_POLICY / GOMP_SPINCOUNT in the
environment act on libgomp itself. Pin cores with taskset from outside.
"""
import argparse
import resource
import time

import ncnn
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument('param')
ap.add_argument('--threads', default='4')
ap.add_argument('--fp32', action='store_true')
ap.add_argument('--no-winograd', action='store_true')
ap.add_argument('--no-packing', action='store_true')
ap.add_argument('--blocktime', type=int)
ap.add_argument('--n', type=int, default=20)
ap.add_argument('--label', default='')
a = ap.parse_args()

x = np.random.default_rng(0).random((3, 320, 320), dtype=np.float32)


def load(nt):
    net = ncnn.Net()
    o = net.opt
    o.num_threads = nt
    fp16 = not a.fp32
    o.use_fp16_packed = o.use_fp16_storage = o.use_fp16_arithmetic = fp16
    o.use_bf16_storage = False
    if a.no_winograd:
        o.use_winograd_convolution = False
    if a.no_packing:
        o.use_packing_layout = False
    if a.blocktime is not None:
        o.openmp_blocktime = a.blocktime
    net.load_param(a.param)
    net.load_model(a.param[:-len('.param')] + '.bin')
    return net


def run(net):
    with net.create_extractor() as ex:
        ex.input('in0', ncnn.Mat(x).clone())
        ex.extract('out0')


for nt in [int(t) for t in a.threads.split(',')]:
    net = load(nt)
    for _ in range(3):
        run(net)
    ts = []
    r0 = resource.getrusage(resource.RUSAGE_SELF)
    for _ in range(a.n):
        t0 = time.perf_counter()
        run(net)
        ts.append((time.perf_counter() - t0) * 1000)
    r1 = resource.getrusage(resource.RUSAGE_SELF)
    ts.sort()
    cpu = ((r1.ru_utime - r0.ru_utime) + (r1.ru_stime - r0.ru_stime)) * 1000 / a.n
    wall = sum(ts) / a.n
    print('%s threads %d  median %.1f ms  best %.1f  cpu %.0f ms/inf  busy %.1f cores  vcs %.0f  ics %.0f'
          % (a.label, nt, ts[len(ts) // 2], ts[0], cpu, cpu / wall,
             (r1.ru_nvcsw - r0.ru_nvcsw) / a.n, (r1.ru_nivcsw - r0.ru_nivcsw) / a.n), flush=True)
    del net
