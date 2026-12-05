# acmw.py COMx "<cmd>" [timeout s]: Windows port of tools/host/acm.py (pyserial).
# Runs a shell command on the board over the USB ACM console (root autologin), prints output up to __END__.
import sys, time, serial
port, cmd = sys.argv[1], sys.argv[2]
t = float(sys.argv[3]) if len(sys.argv) > 3 else 10
s = serial.Serial(port, 115200, timeout=0.5)
s.write(b"\n" + f"{cmd}; echo __END__\n".encode())
out, end = b"", time.time() + t
while time.time() < end and b"__END__\n" not in out.replace(b"\r", b"").split(b"echo __END__", 1)[-1]:
    out += s.read(4096)
s.close()
print(out.decode(errors="replace"))
