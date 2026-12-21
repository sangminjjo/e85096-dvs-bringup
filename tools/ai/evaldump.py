#!/usr/bin/env python3
"""evaldump.py - run one engine over letterboxed images and save raw detections (for mAP on the PC).

    python evaldump.py val320.npy MODE OUT.npz [--threads 4]
MODE: ncnn-fp32, ncnn-fp16 (MODEL.ncnn.param) or ort (MODEL.onnx). Output per image: boxes (xyxy in the
320 letterbox), score, class, after conf > 0.001 and per-class NMS IoU 0.7, at most 300 (ultralytics val settings).
Also saves the raw 84x2100 output of the first 100 images as float32 for a direct FP32/FP16 comparison.
"""
import argparse, time, numpy as np
ap = argparse.ArgumentParser(); ap.add_argument('npy'); ap.add_argument('mode'); ap.add_argument('out')
ap.add_argument('--model'); ap.add_argument('--threads', type=int, default=4); a = ap.parse_args()
X = np.load(a.npy, mmap_mode='r')
if a.mode.startswith('ncnn'):
    import ncnn
    net = ncnn.Net(); net.opt.num_threads = a.threads; f16 = a.mode.endswith('fp16')
    net.opt.use_fp16_packed = net.opt.use_fp16_storage = net.opt.use_fp16_arithmetic = f16
    net.opt.use_bf16_storage = False
    net.load_param(a.model); net.load_model(a.model[:-6] + '.bin')
    def run(x):
        with net.create_extractor() as ex:
            ex.input('in0', ncnn.Mat(x).clone()); return np.array(ex.extract('out0')[1])
else:
    import onnxruntime as ort
    o = ort.SessionOptions(); o.intra_op_num_threads = a.threads
    sess = ort.InferenceSession(a.model, o, providers=["CPUExecutionProvider"]); nm = sess.get_inputs()[0].name
    def run(x): return sess.run(None, {nm: x[None]})[0][0]

def nms(b, s, thr):
    x1, y1, x2, y2 = b.T; area = (x2 - x1) * (y2 - y1); order = s.argsort()[::-1]; keep = []
    while order.size:
        i = order[0]; keep.append(i)
        xx1 = np.maximum(x1[i], x1[order[1:]]); yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]]); yy2 = np.minimum(y2[i], y2[order[1:]])
        inter = np.clip(xx2 - xx1, 0, None) * np.clip(yy2 - yy1, 0, None)
        order = order[1:][inter / (area[i] + area[order[1:]] - inter + 1e-9) < thr]
    return np.array(keep, int)

dets, raws, ts = [], [], []
for k in range(len(X)):
    x = np.ascontiguousarray(X[k].transpose(2, 0, 1), np.float32) / 255
    t0 = time.perf_counter(); y = run(x); ts.append(time.perf_counter() - t0)
    if k < 100: raws.append(y.astype(np.float32))      # raw outputs of the first 100 images only (size)
    cxcywh, sc = y[:4].T, y[4:].T
    i, c = np.nonzero(sc > 0.001); s = sc[i, c]
    b = np.concatenate([cxcywh[i, :2] - cxcywh[i, 2:] / 2, cxcywh[i, :2] + cxcywh[i, 2:] / 2], 1)
    keep = nms(b + c[:, None] * 4096.0, s, 0.7)[:300] if len(s) else np.zeros(0, int)
    dets.append(np.concatenate([b[keep], s[keep, None], c[keep, None]], 1).astype(np.float32))
n = np.array([len(d) for d in dets])
np.savez_compressed(a.out, dets=np.concatenate(dets), n=n, raw=np.stack(raws))
print('%s: %d images, median %.1f ms, %d detections' % (a.mode, len(X), np.median(ts) * 1000, n.sum()))
