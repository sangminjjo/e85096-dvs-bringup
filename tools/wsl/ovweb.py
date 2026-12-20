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
import json
import mmap
import os
import socketserver
import struct
import threading
import time
import zlib

import numpy as np

FBIOGET_VSCREENINFO = 0x4600
X0, Y0, W, H = 320, 60, 1280, 960        # where ov5647-cap.py --live draws (4x of 320x240)

PAGE = b"""<!doctype html><html><head><meta charset="utf-8"><title>E850-96 OV5647</title>
<style>body{background:#111;color:#ddd;font-family:sans-serif;text-align:center}
img{width:min(90vw,640px);border:1px solid #333}
#cpu{width:min(90vw,640px);margin:8px auto;text-align:left;font:13px monospace}
.r{display:flex;align-items:center;margin:2px 0}.l{width:44px}.f{width:90px;text-align:right;color:#999}
.b{flex:1;height:14px;background:#2a2a2a;position:relative}.u{height:100%;background:#4caf50;position:absolute}
.k{height:100%;background:#e53935;position:absolute}
table{border-collapse:collapse;width:100%;margin-top:6px}td,th{padding:1px 6px;text-align:right}
td:last-child,th:last-child{text-align:left}</style></head>
<body><h3>E850-96 OV5647 live</h3><img id="v"><p id="s">-</p>
<div id="cpu"></div>
<script>
const v=document.getElementById('v'), s=document.getElementById('s'); let n=0, t0=performance.now();
async function loop(){
  try{ const r=await fetch('/frame.png?'+Date.now()); const b=await r.blob();
       const u=URL.createObjectURL(b); v.onload=()=>URL.revokeObjectURL(u); v.src=u; n++; }
  catch(e){ s.textContent='error: '+e; await new Promise(r=>setTimeout(r,1000)); }
  const dt=(performance.now()-t0)/1000; if(dt>2){ s.textContent=(n/dt).toFixed(1)+' fps (browser)'; n=0; t0=performance.now(); }
  loop();
}
loop();
async function cpu(){
  try{ const c=await (await fetch('/cpu')).json(); let h='';
    c.cores.forEach((x,i)=>{ h+=`<div class="r"><span class="l">cpu${i}</span><div class="b">`+
      `<div class="u" style="width:${x.user}%"></div><div class="k" style="left:${x.user}%;width:${x.sys}%"></div></div>`+
      `<span class="f">${(x.user+x.sys).toFixed(0)}% ${x.mhz}MHz</span></div>`; });
    h+='<div style="color:#999">green: user, red: kernel (incl. irq). Busiest threads, last 1 s:</div>'+
       '<table><tr><th>core</th><th>CPU%</th><th>pid</th><th>tid</th><th>name</th></tr>';
    c.threads.forEach(t=>{ h+=`<tr><td>${t.core}</td><td>${t.pct}</td><td>${t.pid}</td><td>${t.tid}</td><td>${t.name}</td></tr>`; });
    document.getElementById('cpu').innerHTML=h+'</table>'; }
  catch(e){}
  setTimeout(cpu,1000);
}
cpu();
</script></body></html>"""


class CpuStat(threading.Thread):
    """Every second: per-core busy % from /proc/stat, core clocks, and the busiest threads with the
    core each last ran on (/proc/PID/task/TID/stat field 39), for the page's CPU panel."""
    def __init__(self):
        super().__init__(daemon=True)
        self.hz = os.sysconf('SC_CLK_TCK')
        self.data = b'{"cores":[],"threads":[]}'

    def cores(self):
        return [list(map(int, l.split()[1:8])) for l in open('/proc/stat') if l[:3] == 'cpu' and l[3].isdigit()]

    def tasks(self):
        out = {}
        for pid in os.listdir('/proc'):
            if not pid.isdigit():
                continue
            try:
                cmd = open('/proc/%s/cmdline' % pid, 'rb').read().split(b'\0')
                name = next((os.path.basename(c.decode()) for c in cmd[1:] if c.endswith(b'.py')),
                            open('/proc/%s/comm' % pid).read().strip())
                for tid in os.listdir('/proc/%s/task' % pid):
                    f = open('/proc/%s/task/%s/stat' % (pid, tid)).read()
                    f = f[f.rindex(')') + 2:].split()
                    out[tid] = (pid, name, int(f[11]) + int(f[12]), int(f[36]))
            except (OSError, StopIteration, ValueError, IndexError):
                pass
        return out

    def run(self):
        c0, t0, w0 = self.cores(), self.tasks(), time.time()
        while True:
            time.sleep(1)
            c1, t1, w1 = self.cores(), self.tasks(), time.time()
            cores = []
            for i, (a, b) in enumerate(zip(c0, c1)):
                d = [y - x for x, y in zip(a, b)]          # user nice system idle iowait irq softirq
                tot = max(sum(d), 1)
                try:
                    mhz = int(open('/sys/devices/system/cpu/cpu%d/cpufreq/scaling_cur_freq' % i).read()) // 1000
                except OSError:
                    mhz = 0
                cores.append(dict(user=round(100 * (d[0] + d[1]) / tot, 1),
                                  sys=round(100 * (d[2] + d[5] + d[6]) / tot, 1), mhz=mhz))
            th = []
            for tid, (pid, name, j, core) in t1.items():
                if tid in t0:
                    pct = 100 * (j - t0[tid][2]) / self.hz / (w1 - w0)
                    if pct >= 1:
                        th.append(dict(tid=int(tid), pid=int(pid), name=name, core=core, pct=round(pct)))
            th.sort(key=lambda x: -x['pct'])
            self.data = json.dumps(dict(cores=cores, threads=th[:12])).encode()
            c0, t0, w0 = c1, t1, w1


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
        elif self.path == '/cpu':
            self.send(cpustat.data, 'application/json')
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
        cpustat = CpuStat()
        cpustat.start()
        Server(('', a.port), Handler).serve_forever()
