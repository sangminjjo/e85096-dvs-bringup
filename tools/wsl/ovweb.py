#!/usr/bin/env python3
"""ovweb.py - OV5647 live view in a web browser (board side).

`ov5647-cap.py --live` draws the camera picture on HDMI (/dev/fb0, 1280x960 at x=320, y=60).
This serves that picture as PNG (half size, 640x480) and a page that keeps fetching it:

    python3 /var/tmp/ovweb.py [--port 8080]       then open http://<board>:8080/

No camera access of its own: it only reads the frame buffer (mmap; the DECON fb has no read()),
so the live view must be running (systemd unit ovlive). No authentication: pass --allow when the
board is reachable from the internet.
"""
import argparse
import fcntl
import http.server
import mmap
import socketserver
import struct
import time
import zlib

import numpy as np

FBIOGET_VSCREENINFO = 0x4600
X0, Y0, W, H = 320, 60, 1280, 960        # where ov5647-cap.py --live draws (4x of 320x240)

PAGE = b"""<!doctype html><html><head><meta charset="utf-8"><title>E850-96 OV5647</title>
<style>body{background:#111;color:#ddd;font-family:sans-serif;text-align:center}
img{width:min(96vw,1280px);image-rendering:pixelated;border:1px solid #333}</style></head>
<body><h3>E850-96 OV5647 live</h3><img id="v"><p id="s">-</p>
<script>
const v=document.getElementById('v'), s=document.getElementById('s'); let n=0, t0=performance.now();
async function loop(){
  try{ const r=await fetch('/frame.png?'+Date.now()); const b=await r.blob();
       const u=URL.createObjectURL(b); v.onload=()=>URL.revokeObjectURL(u); v.src=u; n++; }
  catch(e){ s.textContent='error: '+e; await new Promise(r=>setTimeout(r,1000)); }
  const dt=(performance.now()-t0)/1000; if(dt>2){ s.textContent=(n/dt).toFixed(1)+' fps'; n=0; t0=performance.now(); }
  loop();
}
loop();
</script></body></html>"""


class Fb:
    def __init__(self):
        self.f = open('/dev/fb0', 'rb')
        v = fcntl.ioctl(self.f, FBIOGET_VSCREENINFO, bytes(160))
        self.xres, self.yres, self.xv, self.yv = struct.unpack('4I', v[:16])
        self.mm = mmap.mmap(self.f.fileno(), self.xv * self.yv * 4, mmap.MAP_SHARED, mmap.PROT_READ)
        self.a = np.frombuffer(self.mm, np.uint8).reshape(self.yv, self.xv, 4)

    def frame(self):
        yoff = struct.unpack('6I', fcntl.ioctl(self.f, FBIOGET_VSCREENINFO, bytes(160))[:24])[5]
        y = yoff + Y0
        return self.a[y:y + H:2, X0:X0 + W:2, 2::-1]          # BGRX -> RGB, half size


def png(rgb):
    h, w = rgb.shape[:2]
    raw = np.empty((h, w * 3 + 1), np.uint8)
    raw[:, 0] = 0
    raw[:, 1:] = rgb.reshape(h, w * 3)

    def chunk(t, d):
        return struct.pack('>I', len(d)) + t + d + struct.pack('>I', zlib.crc32(t + d))
    return (b'\x89PNG\r\n\x1a\n' + chunk(b'IHDR', struct.pack('>IIBBBBB', w, h, 8, 2, 0, 0, 0)) +
            chunk(b'IDAT', zlib.compress(raw.tobytes(), 1)) + chunk(b'IEND', b''))


class Handler(http.server.BaseHTTPRequestHandler):
    protocol_version = 'HTTP/1.1'       # keep-alive: one TCP connection for the frame loop

    def send(self, body, ctype):
        self.send_response(200)
        self.send_header('Content-Type', ctype)
        self.send_header('Content-Length', str(len(body)))
        self.send_header('Cache-Control', 'no-store')
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if ALLOW and self.client_address[0] not in ALLOW:
            self.send_error(403)
            return
        if self.path == '/':
            self.send(PAGE, 'text/html; charset=utf-8')
        elif self.path.startswith('/frame.png'):
            self.send(png(fb.frame()), 'image/png')
        else:
            self.send_error(404)

    def log_message(self, *a):
        pass


class Server(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True
    allow_reuse_address = True


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--port', type=int, default=8080)
    ap.add_argument('--bench', action='store_true', help='time 10 frames and exit')
    ap.add_argument('--allow', default='', help='comma-separated client IPs; others get 403. '
                    'Use it when the board has a public address (11.50: the KT router handed one out)')
    a = ap.parse_args()
    ALLOW = {ip for ip in a.allow.split(',') if ip}
    fb = Fb()
    if a.bench:
        t = time.time()
        for _ in range(10):
            n = len(png(fb.frame()))
        print('%.1f ms/frame, %d bytes' % ((time.time() - t) * 100, n))
    else:
        Server(('', a.port), Handler).serve_forever()
