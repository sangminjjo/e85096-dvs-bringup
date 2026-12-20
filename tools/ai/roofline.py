#!/usr/bin/env python3
"""roofline.py - per-layer roofline of an ONNX model from a board profile (tools/ai/profile.py --csv).

    python3 roofline.py yolo11n-320.onnx nodes.csv --peak 29.7 --bw 8.3 --out DIR

For every profiled node: FLOPs and bytes from the ONNX shapes (fp32), measured ms, achieved GFLOP/s,
arithmetic intensity (FLOP/byte), the roof at that intensity, and the fraction of it reached.
--peak (GFLOP/s) and --bw (GB/s) are the board's measured roofs (tools/ai/roofmodels.py + bench.py).
Writes DIR/roofline.csv, DIR/roofline.png and DIR/roofline.html (hover for each node), prints a summary.

Nodes onnxruntime added (x86: ReorderInput/ReorderOutput for the NCHWc layout) count in the time but
are not plotted; renamed conv nodes ("..._output_0_nchwc") are matched back to the ONNX node.

Counting (fp32, 4 bytes, each tensor read or written once, no cache reuse between nodes):
  Conv       2 * Cout * Hout * Wout * (Cin / group) * kh * kw, + Cout for the bias
             bytes = input + weights + bias + output
  QuickGelu  onnxruntime's fusion of SiLU x * sigmoid(x): 4 FLOP per element (an estimate), bytes = in + out
  Softmax    5 FLOP per element (an estimate: max, sub, exp, sum, div), bytes = in + out
  other      element-wise / data movement: 1 FLOP per output element, bytes = inputs + output
"""
import argparse
import csv
import os

import numpy as np
import onnx
from onnx import numpy_helper, shape_inference

ap = argparse.ArgumentParser()
ap.add_argument('model', help="the ONNX model, or '-' when NODES already has flops,bytes,desc (ncnn_profile.py)")
ap.add_argument('nodes')
ap.add_argument('--peak', type=float, required=True, help='compute roof, GFLOP/s')
ap.add_argument('--bw', type=float, required=True, help='memory roof, GB/s')
ap.add_argument('--out', default='.')
ap.add_argument('--title', default='YOLO11n 320x320 on E850-96 (Cortex-A55, onnxruntime, 6 threads)')
ap.add_argument('--peak-label', default='MatMul, 6 threads', help='what the compute roof was measured with')
ap.add_argument('--bw-label', default='Add', help='what the memory roof was measured with')
ap.add_argument('--peak2', type=float, help='a second, dashed compute roof (e.g. an fp16 estimate), GFLOP/s')
ap.add_argument('--peak2-label', default='')
ap.add_argument('--dtype', default='fp32', help='bytes per value used in the counts, for the axis label')
a = ap.parse_args()

if a.model != '-':
    m = shape_inference.infer_shapes(onnx.load(a.model))
    g = m.graph
    shape = {}
    for v in list(g.value_info) + list(g.input) + list(g.output):
        shape[v.name] = [d.dim_value for d in v.type.tensor_type.shape.dim]
    for t in g.initializer:
        shape[t.name] = list(t.dims)
    by_name = {n.name: n for n in g.node}
numel = lambda t: int(np.prod(shape.get(t, [0]))) if t else 0


def count(name, op):
    """FLOPs, bytes and a short description of one profiled node."""
    if op == 'QuickGelu':                       # '/model.0/act/Mul/QuickGeluFusion/' -> its Mul
        n = by_name.get(name.split('/QuickGeluFusion')[0])
        e = numel(n.output[0]) if n else 0
        return 4 * e, 8 * e, 'SiLU %d' % e
    n = by_name.get(name)
    if n is None and name.endswith('_nchwc'):   # x86: onnxruntime runs conv etc. in the NCHWc layout
        n = by_name.get(name[:-len('_nchwc')].rsplit('_output_', 1)[0])
    if n is None:
        return None
    if op == 'Conv':
        attr = {x.name: onnx.helper.get_attribute_value(x) for x in n.attribute}
        cout, cin_g, kh, kw = shape[n.input[1]]
        _, _, ho, wo = shape[n.output[0]]
        grp = attr.get('group', 1)
        fl = 2 * cout * ho * wo * cin_g * kh * kw + (cout if len(n.input) > 2 else 0)
        by = 4 * (numel(n.input[0]) + numel(n.input[1]) + (cout if len(n.input) > 2 else 0) + numel(n.output[0]))
        s = attr.get('strides', [1, 1])[0]
        kind = 'depthwise' if grp > 1 and grp == cout else '%dx%d' % (kh, kw)
        return fl, by, '%s s%d %d->%d %dx%d' % (kind, s, cin_g * grp, cout, ho, wo)
    e = numel(n.output[0])
    ins = sum(numel(i) for i in n.input)
    if op == 'Softmax':
        return 5 * e, 4 * (ins + e), 'softmax %s' % shape.get(n.output[0])
    return e, 4 * (ins + e), '%s %s' % (op, shape.get(n.output[0]))


rows = []
for r in csv.DictReader(open(a.nodes)):
    if a.model == '-':                           # precomputed (ncnn_profile.py)
        rows.append(dict(name=r['name'], op=r['op'], ms=float(r['ms']), flops=int(r['flops']),
                         bytes=int(r['bytes']), desc=r['desc']))
        continue
    c = count(r['name'], r['op'])
    ms = float(r['ms'])
    if c is None or ms <= 0:
        why = 'layout change NCHW <-> NCHWc (x86), no FLOPs' if r['op'].startswith('Reorder') else '(not in the ONNX graph)'
        rows.append(dict(name=r['name'], op=r['op'], ms=ms, flops=0, bytes=0, desc=why))
        continue
    fl, by, desc = c
    rows.append(dict(name=r['name'], op=r['op'], ms=ms, flops=fl, bytes=by, desc=desc))

for r in rows:
    r['gflops'] = r['flops'] / (r['ms'] * 1e6) if r['ms'] else 0
    r['ai'] = r['flops'] / r['bytes'] if r['bytes'] else 0
    r['roof'] = min(a.peak, a.bw * r['ai']) if r['ai'] else 0
    r['pct_roof'] = 100 * r['gflops'] / r['roof'] if r['roof'] else 0
    r['bound'] = '' if not r['ai'] else ('memory' if a.bw * r['ai'] < a.peak else 'compute')
    r['kind'] = ('Conv ' + r['desc'].split()[0]) if r['op'] == 'Conv' else \
        ('SiLU' if r['op'] == 'QuickGelu' else ('Softmax' if r['op'] == 'Softmax' else 'other'))
rows.sort(key=lambda r: -r['ms'])

os.makedirs(a.out, exist_ok=True)
keys = ['name', 'op', 'desc', 'ms', 'flops', 'bytes', 'ai', 'gflops', 'roof', 'pct_roof', 'bound']
with open(os.path.join(a.out, 'roofline.csv'), 'w') as f:
    w = csv.writer(f)
    w.writerow(keys)
    for r in rows:
        w.writerow([('%.4g' % r[k]) if isinstance(r[k], float) else r[k] for k in keys])

tot_ms = sum(r['ms'] for r in rows)
tot_fl = sum(r['flops'] for r in rows)
ridge = a.peak / a.bw
print('roofs: compute %.1f GFLOP/s, memory %.1f GB/s, ridge %.2f FLOP/byte' % (a.peak, a.bw, ridge))
print('model: %.3f GFLOP counted, %.1f ms node time -> %.1f GFLOP/s overall (%.0f%% of the compute roof)' %
      (tot_fl / 1e9, tot_ms, tot_fl / tot_ms / 1e6, 100 * tot_fl / tot_ms / 1e6 / a.peak))
print('\n== by kind: ms (share), GFLOP, GFLOP/s, nodes memory-bound / all')
kinds = {}
for r in rows:
    k = kinds.setdefault(r['kind'], [0, 0, 0, 0])
    k[0] += r['ms']; k[1] += r['flops']; k[2] += 1; k[3] += r['bound'] == 'memory'
for k, (ms, fl, n, mb) in sorted(kinds.items(), key=lambda kv: -kv[1][0]):
    print('%-16s %6.1f ms (%4.1f%%)  %6.3f GFLOP  %5.1f GFLOP/s  %d/%d' %
          (k, ms, 100 * ms / tot_ms, fl / 1e9, fl / ms / 1e6 if ms else 0, mb, n))
print('\n== slowest 20 nodes')
print('%7s %6s %8s %7s %6s %-8s %s' % ('ms', 'MFLOP', 'FLOP/B', 'GFLOP/s', '%roof', 'bound', 'node'))
for r in rows[:20]:
    print('%7.2f %6.1f %8.1f %7.2f %5.0f%% %-8s %s  [%s]' % (r['ms'], r['flops'] / 1e6, r['ai'], r['gflops'],
                                                           r['pct_roof'], r['bound'], r['name'], r['desc']))

# ---- figure: log-log roofline, one dot per node, area ~ time
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

SERIES = {'Conv 3x3': '#257de0', 'Conv 1x1': '#f47230', 'SiLU': '#00b894', 'Softmax': '#f2a600'}
OTHER = '#999999'
fig, ax = plt.subplots(figsize=(9, 6), dpi=130)
x = np.logspace(-2, 3, 200)
ax.plot(x, np.minimum(a.peak, a.bw * x), color='#191919', lw=2, zorder=1)
ax.text(a.peak / a.bw * 1.4, a.peak * 0.8, 'compute roof %.1f GFLOP/s (%s)' % (a.peak, a.peak_label),
        ha='left', va='top', fontsize=9, color='#191919')
ax.text(0.012, a.bw * 0.012 * 1.6, 'memory roof %.1f GB/s (%s)' % (a.bw, a.bw_label), rotation=33, fontsize=9,
        color='#191919')
if a.peak2:
    ax.plot(x, np.minimum(a.peak2, a.bw * x), color='#666666', lw=1.5, ls='--', zorder=1)
    ax.text(200, a.peak2 * 1.12, '%.1f GFLOP/s (%s)' % (a.peak2, a.peak2_label), ha='right', fontsize=9,
            color='#666666')
for kind in list(SERIES) + ['other']:
    pts = [r for r in rows if r['ai'] and (r['kind'] == kind if kind in SERIES else r['kind'] not in SERIES)]
    if not pts:
        continue
    ax.scatter([r['ai'] for r in pts], [max(r['gflops'], 1e-3) for r in pts],
               s=[20 + 60 * r['ms'] for r in pts], color=SERIES.get(kind, OTHER), alpha=0.85,
               edgecolors='white', linewidths=1.5, zorder=3,
               label='%s (%d nodes, %.0f ms)' % (kind, len(pts), sum(r['ms'] for r in pts)))
conv = [r for r in rows if r['op'] == 'Conv']
for r, off in [([r for r in rows if r['op'] == 'Softmax'][0], (12, -4)), (conv[0], (-10, -22))]:
    ax.annotate('%s  %.1f ms' % (r['name'].replace('/model.', 'model.').rsplit('/', 1)[0], r['ms']),
                (r['ai'], r['gflops']), xytext=off, textcoords='offset points', fontsize=8, color='#666666',
                ha='left' if off[0] > 0 else 'right', arrowprops=dict(arrowstyle='-', color='#999999', lw=0.6))
ax.set_xscale('log')
ax.set_yscale('log')
ax.set_xlim(0.01, 300)
ax.set_ylim(0.005, max(a.peak, a.peak2 or 0, max(r['gflops'] for r in rows)) * 2)
ax.set_xlabel('arithmetic intensity (FLOP / byte, %s, no cache reuse)' % a.dtype, color='#666666')
ax.set_ylabel('achieved GFLOP/s', color='#666666')
ax.set_title(a.title + ': one dot per node, area = time',
             fontsize=10, color='#191919')
ax.grid(True, which='major', color='#e6e6e6', lw=0.6)
for s in ('top', 'right'):
    ax.spines[s].set_visible(False)
ax.legend(loc='lower right', fontsize=8, frameon=False)
fig.tight_layout()
fig.savefig(os.path.join(a.out, 'roofline.png'))
import roofline_html
roofline_html.write(os.path.join(a.out, 'roofline.html'), rows, a.peak, a.bw, a.title,
                    a.peak_label, a.bw_label, a.peak2, a.peak2_label, a.dtype)
print('\nwrote', *(os.path.join(a.out, 'roofline.' + e) for e in ('csv', 'png', 'html')))
