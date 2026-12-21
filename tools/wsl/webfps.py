"""webfps.py - fetch /frame.png back to back on one keep-alive connection, like the ovweb page does.
    python webfps.py HOST PORT SECONDS"""
import http.client, sys, time, statistics
host, port, dur = sys.argv[1], int(sys.argv[2]), float(sys.argv[3])
c = http.client.HTTPConnection(host, port, timeout=10)
ts, sizes, srv = [], [], []
t_end = time.perf_counter() + dur
while time.perf_counter() < t_end:
    t0 = time.perf_counter()
    c.request('GET', '/frame.png'); r = c.getresponse(); b = r.read()
    ts.append(time.perf_counter() - t0); sizes.append(len(b))
    st = r.getheader('Server-Timing') or ''
    try: srv.append(sum(float(p.split('dur=')[1]) for p in st.split(',')))
    except Exception: pass
n = len(ts)
print('port %d: %d frames in %.1f s = %.1f fps | per frame: total %.0f ms (median), board grab+png %.0f ms, rest (network) %.0f ms | %.0f KB'
      % (port, n, sum(ts), n / sum(ts), statistics.median(ts) * 1000, statistics.median(srv) if srv else -1,
         statistics.median(ts) * 1000 - (statistics.median(srv) if srv else 0), statistics.mean(sizes) / 1024))
