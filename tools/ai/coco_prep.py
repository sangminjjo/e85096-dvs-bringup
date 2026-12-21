"""Letterbox COCO val images to 320x320 (ultralytics style: keep aspect, pad 114, centered); save uint8 + meta."""
import sys, numpy as np, cv2
D = sys.argv[1]; S = 320
ids = open(D + '/ids.txt').read().split()
X = np.full((len(ids), S, S, 3), 114, np.uint8); meta = []
for k, i in enumerate(ids):
    im = cv2.imread('%s/images/%s.jpg' % (D, i))[:, :, ::-1]          # RGB
    h, w = im.shape[:2]; r = min(S / h, S / w); nw, nh = round(w * r), round(h * r)
    px, py = (S - nw) // 2, (S - nh) // 2
    X[k, py:py + nh, px:px + nw] = cv2.resize(im, (nw, nh), interpolation=cv2.INTER_LINEAR)
    meta.append((w, h, r, px, py))
np.save('val320.npy', X); np.save('meta.npy', np.array(meta, np.float64))
print(X.shape)
