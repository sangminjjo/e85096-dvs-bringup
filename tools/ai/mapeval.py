"""mapeval.py - COCO-style mAP50 / mAP50-95 of evaldump.py outputs against YOLO-format labels (ultralytics metrics)."""
import sys, numpy as np, torch
from ultralytics.utils.metrics import ap_per_class, box_iou
D = sys.argv[1]; files = sys.argv[2:]
ids = open(D + '/ids.txt').read().split(); meta = np.load('meta.npy')
iouv = np.linspace(0.5, 0.95, 10)
gts = []
for i, (w, h, r, px, py) in zip(ids, meta):
    L = np.loadtxt('%s/labels/%s.txt' % (D, i), ndmin=2)
    c, xy, wh = L[:, 0], L[:, 1:3] * [w, h], L[:, 3:5] * [w, h]
    gts.append((c, np.concatenate([xy - wh / 2, xy + wh / 2], 1)))

def match(pc, pb, gc, gb):
    """ultralytics DetectionValidator.match_predictions: greedy by IoU, one GT per prediction per threshold."""
    tp = np.zeros((len(pc), 10), bool)
    if not len(pc) or not len(gc): return tp
    iou = box_iou(torch.tensor(gb), torch.tensor(pb)).numpy() * (gc[:, None] == pc[None])
    for k, t in enumerate(iouv):
        m = np.array(np.nonzero(iou >= t)).T
        if m.shape[0]:
            if m.shape[0] > 1:
                m = m[iou[m[:, 0], m[:, 1]].argsort()[::-1]]
                m = m[np.unique(m[:, 1], return_index=True)[1]]
                m = m[np.unique(m[:, 0], return_index=True)[1]]
            tp[m[:, 1].astype(int), k] = True
    return tp

for f in files:
    z = np.load(f); d = z['dets']; n = z['n']; off = np.concatenate([[0], np.cumsum(n)])
    TP, CONF, PC, TC = [], [], [], []
    for k, (gc, gb) in enumerate(gts):
        p = d[off[k]:off[k + 1]].astype(np.float64); w, h, r, px, py = meta[k]
        pb = (p[:, :4] - [px, py, px, py]) / r
        pb[:, [0, 2]] = pb[:, [0, 2]].clip(0, w); pb[:, [1, 3]] = pb[:, [1, 3]].clip(0, h)
        TP.append(match(p[:, 5], pb, gc, gb)); CONF.append(p[:, 4]); PC.append(p[:, 5]); TC.append(gc)
    res = ap_per_class(np.concatenate(TP), np.concatenate(CONF), np.concatenate(PC), np.concatenate(TC))
    ap = res[5]   # (nc, 10)
    print('%-22s mAP50 %.4f  mAP50-95 %.4f  (classes %d, GT %d, dets %d)' % (f, ap[:, 0].mean(), ap.mean(), len(ap), sum(len(t) for t in TC), n.sum()))
