#!/usr/bin/env python3
"""ovdetect.py - YOLO object detection on the OV5647 live view (E850-96 CPU, onnxruntime).

    ov5647-cap.py --live -n 0 -b 8 --share /dev/shm/ovframe --overlay /dev/shm/ovdet.json
    /opt/ai/bin/python ovdetect.py --model /opt/ai/models/yolo11n-320.onnx

ov5647-cap.py --share copies every frame it draws (320x240 XRGB8888, the half-resolution demosaic)
into a shared file. This reads the newest one, runs the model, and writes the boxes (320x240
coordinates) as JSON to --out, which ov5647-cap.py --overlay draws on HDMI (and so ovweb.py shows
them too). The model is an ultralytics YOLO export (output [1, 4+classes, anchors], class names in
the ONNX metadata; tools/ai/README.md has the export command), or one cut by dfl_cut.py (outputs
box_dist and scores): then the DFL and box decoding run here, for the anchors above --conf only.

    ovdetect.py --bench 50     time preprocessing, inference and postprocessing on the current frame

--model DIR/x.ncnn.param runs the ncnn export instead (ultralytics format=ncnn: in0 -> out0, same
output as the ONNX one); fp16 storage and arithmetic unless --fp32 (tools/ai/ncnn_bench.py).
Class names then come from --names (the ultralytics metadata.yaml), else the COCO list of the ONNX
model next to it.
"""
import argparse
import ast
import json
import mmap
import os
import time

import numpy as np
import onnxruntime as ort

from dfl_cut import anchors, decode

W, H = 320, 240

ap = argparse.ArgumentParser()
ap.add_argument('--model', default='/opt/ai/models/yolo11n-320.onnx')
ap.add_argument('--share', default='/dev/shm/ovframe')
ap.add_argument('--out', default='/dev/shm/ovdet.json')
ap.add_argument('--threads', type=int, default=6, help='onnxruntime threads (the live view needs a core)')
ap.add_argument('--conf', type=float, default=0.35)
ap.add_argument('--iou', type=float, default=0.45)
ap.add_argument('--fp32', action='store_true', help='ncnn: no fp16')
ap.add_argument('--names', default='/opt/ai/models/yolo11n-320.onnx', help='ncnn: model with the class names')
ap.add_argument('--bench', type=int, default=0, help='time this many frames (pre / infer / post) and exit')
a = ap.parse_args()

NCNN = a.model.endswith('.param')
if NCNN:
    import ncnn
    net = ncnn.Net()
    net.opt.num_threads = a.threads
    for k in ('use_fp16_packed', 'use_fp16_storage', 'use_fp16_arithmetic'):
        setattr(net.opt, k, not a.fp32)
    net.load_param(a.model)
    net.load_model(a.model[:-len('.param')] + '.bin')
    S = 320
    names = ast.literal_eval(ort.InferenceSession(a.names, providers=['CPUExecutionProvider'])
                             .get_modelmeta().custom_metadata_map['names'])

    class _Out:
        name = 'out0'

    class sess:                                    # the bit of the onnxruntime API used below
        @staticmethod
        def get_outputs():
            return [_Out]

        @staticmethod
        def run(_, feed):
            with net.create_extractor() as ex:
                ex.input('in0', ncnn.Mat(feed['in0'][0]).clone())
                return [np.array(ex.extract('out0')[1])[None]]

    class inp:
        name = 'in0'
else:
    so = ort.SessionOptions()
    so.intra_op_num_threads = a.threads
    sess = ort.InferenceSession(a.model, so, providers=['CPUExecutionProvider'])
    inp = sess.get_inputs()[0]
    S = inp.shape[2]                               # square model input, e.g. 320
    names = ast.literal_eval(sess.get_modelmeta().custom_metadata_map['names'])
scale = min(S / W, S / H)
nw, nh = round(W * scale), round(H * scale)
px, py = (S - nw) // 2, (S - nh) // 2              # letterbox padding
x = np.full((1, 3, S, S), 114 / 255, np.float32)
CUT = [o.name for o in sess.get_outputs()] == ['box_dist', 'scores']
if CUT:
    PTS, ST = anchors(S)

while not os.path.exists(a.share):
    time.sleep(0.5)
f = open(a.share, 'rb')
mm = mmap.mmap(f.fileno(), W * H * 4, mmap.MAP_SHARED, mmap.PROT_READ)
frame = np.frombuffer(mm, np.uint8).reshape(H, W, 4)   # XRGB8888 little-endian: B, G, R, X


def nms(boxes, scores, thr):
    order = scores.argsort()[::-1]
    keep = []
    while order.size:
        i = order[0]
        keep.append(i)
        xx0 = np.maximum(boxes[i, 0], boxes[order[1:], 0])
        yy0 = np.maximum(boxes[i, 1], boxes[order[1:], 1])
        xx1 = np.minimum(boxes[i, 2], boxes[order[1:], 2])
        yy1 = np.minimum(boxes[i, 3], boxes[order[1:], 3])
        inter = np.clip(xx1 - xx0, 0, None) * np.clip(yy1 - yy0, 0, None)
        area = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
        iou = inter / (area[i] + area[order[1:]] - inter + 1e-9)
        order = order[1:][iou < thr]
    return keep


def detect():
    """One frame: returns the detections and the pre / inference / post times in ms."""
    t0 = time.perf_counter()
    rgb = frame[:, :, 2::-1]                       # BGRX -> RGB (a copy is taken below)
    if S == W and nh == H:
        img = rgb
    else:                                          # nearest-neighbour resize (320x240 -> S)
        yi = (np.arange(nh) / scale).astype(int)
        xi = (np.arange(nw) / scale).astype(int)
        img = rgb[yi][:, xi]
    x[0, :, py:py + nh, px:px + nw] = img.transpose(2, 0, 1) / np.float32(255)
    t1 = time.perf_counter()
    out = sess.run(None, {inp.name: x})
    t2 = time.perf_counter()
    if CUT:                                        # decode only the anchors that pass --conf
        sco = out[1][0]
        score = sco.max(0)
        m = np.flatnonzero(score > a.conf)
        cls = sco[:, m].argmax(0)
        boxes = decode(out[0][0][:, m], PTS[m], ST[m])
        sc = score[m]
    else:
        out = out[0][0]                            # [4 + classes, anchors]: cx, cy, w, h
        score = out[4:].max(0)
        m = score > a.conf
        cls = out[4:, m].argmax(0)
        cx, cy, bw, bh = out[:4, m]
        boxes = np.stack([cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2], 1)
        sc = score[m]
    boxes = (boxes - [px, py, px, py]) / scale     # back to 320x240
    keep = nms(boxes + cls[:, None] * 4096.0, sc, a.iou) if len(sc) else []   # per-class NMS
    dets = [dict(box=[round(float(v), 1) for v in np.clip(boxes[k], 0, [W, H, W, H])],
                 name=names[int(cls[k])], score=round(float(sc[k]), 2)) for k in keep]
    t3 = time.perf_counter()
    return dets, ((t1 - t0) * 1000, (t2 - t1) * 1000, (t3 - t2) * 1000)


if a.bench:
    for _ in range(3):
        detect()
    ts = np.array([detect()[1] for _ in range(a.bench)])
    dets = detect()[0]
    med = np.median(ts, 0)
    print('%s: pre %.2f ms, inference %.1f ms, post %.2f ms, total %.1f ms (median of %d); %d objects: %s' % (
        os.path.basename(a.model), med[0], med[1], med[2], np.median(ts.sum(1)), a.bench, len(dets),
        ', '.join('%s %.2f' % (d['name'], d['score']) for d in dets)))
    for d in dets:
        print('    %-12s %.3f  box %s' % (d['name'], d['score'], d['box']))
    raise SystemExit

n, t_fps, fps = 0, time.time(), 0.0
while True:
    dets, (tp, ti, tq) = detect()
    ms = tp + ti + tq
    n += 1
    now = time.time()
    if now - t_fps >= 2:
        fps, n, t_fps = n / (now - t_fps), 0, now
        print('%.1f fps, %.0f ms (pre %.1f, infer %.0f, post %.1f), %d objects: %s' % (
            fps, ms, tp, ti, tq, len(dets), ', '.join(d['name'] for d in dets)), flush=True)
    tmp = a.out + '.tmp'
    with open(tmp, 'w') as o:
        json.dump(dict(t=now, fps=round(fps, 1), ms=round(ms), dets=dets), o)
    os.replace(tmp, a.out)                         # atomic: the overlay never reads half a file
