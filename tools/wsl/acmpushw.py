"""acmpushw.py - copy a file to the board over the USB ACM shell from Windows (pyserial port of
tools/linux510/acmpush.py: raw tty + head -c, base64).

    python acmpushw.py COM5 LOCAL REMOTE

Prints the board's md5sum of REMOTE and the local one; they must match.
"""
import base64
import hashlib
import sys
import time

import serial

port, local, remote = sys.argv[1:4]
raw = open(local, 'rb').read()
data = base64.b64encode(raw)
s = serial.Serial(port, 115200, timeout=0.2)


def drain(t):
    out, end = b'', time.time() + t
    while time.time() < end:
        out += s.read(65536)
    return out


s.write(('\rstty raw -echo; head -c %d | base64 -d > %s; stty sane; md5sum %s\r'
         % (len(data), remote, remote)).encode())
drain(1.0)
t0 = time.time()
for i in range(0, len(data), 16384):
    s.write(data[i:i + 16384])              # blocking write: USB flow control paces it
s.flush()
out = drain(3.0).decode(errors='replace')
s.close()
dt = time.time() - t0
print(out.strip()[-200:])
print('local md5 %s  %d bytes  %.1f s  %.0f KB/s' % (hashlib.md5(raw).hexdigest(), len(raw), dt,
                                                     len(raw) / 1024 / dt))
