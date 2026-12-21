#!/usr/bin/env python3
"""ncnn_profile.py - per-layer time, FLOPs and bytes of an ncnn model on the E850-96 (for roofline.py).

    /opt/ai/bin/python ncnn_profile.py model.ncnn.param --shape 3,320,320 [--threads 4] [--fp32] [--csv out.csv]
    /opt/ai/bin/python ncnn_profile.py roof_conv.ncnn.param --shape 128,40,40     (one-layer roof models)

The pip ncnn has no per-layer profiler (NCNN_BENCHMARK is a build option), so this walks the layers in
file order with one extractor (light mode off, so every blob is kept) and times ex.extract() of each
layer's first output: since the layers before it are already done, that call runs just this layer
(and any not-yet-run producers, e.g. Split). extract(..., 1) returns the blob as stored (fp16, packed)
without conversion. The cost of extract() on the then ready blob (it grows with the blob's size) is
measured per layer and subtracted.

Roofs: time roof_matmul (Gemm, the compute roof: no Winograd) and roof_add with --fp32 (the memory roof:
with fp16 storage the add also casts the fp32 input). ncnn runs most 3x3 stride-1 convs with Winograd,
which needs fewer multiplications than the 2 x weights x pixels counted here, so those can plot above
the compute roof.

FLOPs: Convolution / ConvolutionDepthWise 2 x weights x output pixels (+ bias), Gemm and MatMul
2 x M x N x K, Swish 4 / element, Softmax 5 / element, everything else 1 per output element.
Bytes: inputs + output (+ weights), 2 bytes per value with fp16 storage, else 4.
"""
import argparse
import time

import ncnn
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument('param')
ap.add_argument('--shape', default='3,320,320', help='input c,h,w (or one number for a 1-D input)')
ap.add_argument('--threads', type=int, default=4)
ap.add_argument('--fp32', action='store_true')
ap.add_argument('--no-winograd', action='store_true', help='direct/sgemm 3x3 convs only')
ap.add_argument('--n', type=int, default=20)
ap.add_argument('--csv')
a = ap.parse_args()
fp16 = not a.fp32
ESZ = 2 if fp16 else 4

layers = []
for line in open(a.param).read().split('\n')[2:]:
    f = line.split()
    if not f:
        continue
    typ, name, nb, nt = f[0], f[1], int(f[2]), int(f[3])
    bottoms, tops = f[4:4 + nb], f[4 + nb:4 + nb + nt]
    params = dict(p.split('=', 1) for p in f[4 + nb + nt:])
    layers.append(dict(type=typ, name=name, bottoms=bottoms, tops=tops, params=params))

net = ncnn.Net()
net.opt.num_threads = a.threads
net.opt.lightmode = False
if a.no_winograd:
    net.opt.use_winograd_convolution = False
for k in ('use_fp16_packed', 'use_fp16_storage', 'use_fp16_arithmetic'):
    setattr(net.opt, k, fp16)
net.load_param(a.param)
net.load_model(a.param[:-len('.param')] + '.bin')
shape = [int(v) for v in a.shape.split(',')]
x = np.random.default_rng(0).random(shape, dtype=np.float32)
inp = layers[0]['tops'][0]


def elems(m):
    return m.w * m.h * m.d * m.c * m.elempack


def dims(m):
    d = [m.c, m.h, m.w][-m.dims:]
    d[0] *= m.elempack                                   # packing is along the outermost axis
    return 'x'.join(map(str, d))


def walk(record=None):
    with net.create_extractor() as ex:
        ex.input(inp, ncnn.Mat(x).clone())
        t = {}
        for L in layers[1:]:
            t0 = time.perf_counter()
            r, m = ex.extract(L['tops'][0], 1)
            t[L['name']] = time.perf_counter() - t0
            if record is not None:
                record[L['tops'][0]] = m
                for tp in L['tops'][1:]:
                    record[tp] = ex.extract(tp, 1)[1]
        over = {}                                        # cost of extract() on the now ready blob
        for L in layers[1:]:
            t0 = time.perf_counter()
            ex.extract(L['tops'][0], 1)
            over[L['name']] = time.perf_counter() - t0
    return t, over


def full():
    with net.create_extractor() as ex:
        ex.input(inp, ncnn.Mat(x).clone())
        t0 = time.perf_counter()
        ex.extract(layers[-1]['tops'][0], 1)
        return time.perf_counter() - t0


blobs = {}
walk(blobs)
blobs[inp] = ncnn.Mat(x)
for _ in range(2):
    walk()
runs = [walk() for _ in range(a.n)]
over = {L['name']: float(np.median([o[L['name']] for _, o in runs])) for L in layers[1:]}
ms = {L['name']: max(float(np.median([t[L['name']] for t, _ in runs])) - over[L['name']], 0) * 1000
      for L in layers[1:]}
t_full = float(np.median([full() for _ in range(a.n)])) * 1000

rows = []
for L in layers[1:]:
    out = blobs[L['tops'][0]]
    ins = [blobs[b] for b in L['bottoms'] if b in blobs]
    e_out, e_in = elems(out), sum(elems(m) for m in ins)
    p, typ, w = L['params'], L['type'], 0
    if typ in ('Convolution', 'ConvolutionDepthWise'):
        w = int(p.get('6', 0))
        bias = int(p.get('5', 0)) * int(p['0'])
        flops = 2 * w * out.w * out.h + bias * out.w * out.h
        k, s = p.get('1', '1'), p.get('3', '1')
        kind = 'depthwise' if typ == 'ConvolutionDepthWise' else '%sx%s' % (k, p.get('11', k))
        desc = '%s s%s %s->%s %dx%d' % (kind, s, ins[0].c * ins[0].elempack, int(p['0']), out.h, out.w)
        op = 'Conv'
    elif typ in ('Gemm', 'MatMul'):
        kdim = ins[0].w if ins else 0
        if typ == 'Gemm' and '9' in p:                   # constant B: weights
            kdim, w = int(p['9']), int(p['8']) * int(p['9'])
        flops, op, desc = 2 * e_out * kdim, typ, '%s %s -> %s' % (typ.lower(), '/'.join(dims(m) for m in ins), dims(out))
    else:
        flops = {'Swish': 4, 'Softmax': 5}.get(typ, 1) * e_out
        op = {'Swish': 'QuickGelu'}.get(typ, typ)
        desc = '%s %s' % ('SiLU' if typ == 'Swish' else typ, dims(out))
    rows.append(dict(name=L['name'], op=op, ms=ms[L['name']], flops=flops,
                     bytes=ESZ * (e_in + e_out + w), desc=desc))

tot = sum(r['ms'] for r in rows)
print('%s, %s, %d threads: full inference %.1f ms, per-layer sum %.1f ms (extract overhead, %.1f ms in all, removed)'
      % (a.param.split('/')[-1], 'fp16' if fp16 else 'fp32', a.threads, t_full, tot, sum(over.values()) * 1000))
for r in sorted(rows, key=lambda r: -r['ms'])[:12]:
    g = r['flops'] / r['ms'] / 1e6 if r['ms'] else 0
    print('%7.2f ms  %7.1f MFLOP  %6.1f GFLOP/s  %-10s %s  [%s]' % (r['ms'], r['flops'] / 1e6, g, r['op'], r['name'], r['desc']))
if a.csv:
    with open(a.csv, 'w') as f:
        f.write('name,op,ms,flops,bytes,desc\n')
        for r in rows:
            f.write('%s,%s,%.4f,%d,%d,%s\n' % (r['name'], r['op'], r['ms'], r['flops'], r['bytes'], r['desc']))
