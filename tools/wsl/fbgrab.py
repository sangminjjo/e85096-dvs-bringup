# Board-side helper (copy to /var/tmp): screenshot of the HDMI framebuffer (/dev/fb0, mmap) -> /tmp/hdmi.ppm,
# cropped to the non-black area at half size. The DECON fb does not support read(), only mmap.
import numpy as n, fcntl, struct, sys
f = open('/dev/fb0', 'rb')
v = fcntl.ioctl(f, 0x4600, bytes(160))
xr, yr, xv, yv, xo, yo = struct.unpack('6I', v[:24])
import mmap; mm = mmap.mmap(f.fileno(), xv * yv * 4, mmap.MAP_SHARED, mmap.PROT_READ); d = n.frombuffer(mm, n.uint8).reshape(yv, xv, 4)[yo:yo + yr, :xr]
m = d[..., :3].max(axis=2); ys, xs = n.nonzero(m > 0)
print('vis', xr, yr, 'yoff', yo, 'bbox y', ys.min(), ys.max(), 'x', xs.min(), xs.max())
c = d[ys.min():ys.max() + 1:2, xs.min():xs.max() + 1:2, :3][:, :, ::-1]
h, w = c.shape[:2]
open('/tmp/hdmi.ppm', 'wb').write(b'P6 %d %d 255\n' % (w, h) + c.tobytes())
print('saved', w, h)
