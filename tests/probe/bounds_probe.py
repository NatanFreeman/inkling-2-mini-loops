"""Request bodies bounded (D35), live: a body that says it is over the bound is refused before it is read, one that
says nothing and keeps coming is refused at the first byte past the bound, and the server answers the next request.

    python3 bounds_probe.py https://127.0.0.1:8100 <ca.crt>
"""
import json
import socket
import ssl
import sys
import time
import urllib.parse
import urllib.request

BASE, CA = sys.argv[1], sys.argv[2]
CTX = ssl.create_default_context(cafile=CA)
HOST, PORT = urllib.parse.urlparse(BASE).hostname, urllib.parse.urlparse(BASE).port
BODY_MAX = 2_309_139_115  # vllm/entrypoints/serve/utils/request_bounds.py BODY_BYTES_MAX


def connect():
    raw = socket.create_connection((HOST, PORT), timeout=120)
    return CTX.wrap_socket(raw, server_hostname=HOST)


def status_of(sock):
    data = b""
    while b"\r\n\r\n" not in data:
        try:
            part = sock.recv(65536)
        except (TimeoutError, OSError):
            break
        if not part:
            break
        data += part
    line = data.split(b"\r\n", 1)[0].decode()
    return int(line.split()[1]) if line.startswith("HTTP/") else None, data


ok = []
head = (f"POST /v1/chat/completions HTTP/1.1\r\nHost: {HOST}\r\nContent-Type: application/json\r\n").encode()

# 1. Declared over the bound: refused before a byte of the body is sent.
s = connect()
t = time.monotonic()
s.sendall(head + f"Content-Length: {BODY_MAX + 1}\r\n\r\n".encode())
status, data = status_of(s)
took = time.monotonic() - t
s.close()
ok.append(status == 413)
print(f"{'ok  ' if status == 413 else 'FAIL'} declared {BODY_MAX + 1:,} bytes: {status} in {took:.2f} s")

# 2. No length, chunks that keep coming: refused once the bound is passed, not before.
s = connect()
s.sendall(head + b"Transfer-Encoding: chunked\r\n\r\n")
chunk = b"x" * (8 << 20)
frame = f"{len(chunk):x}\r\n".encode() + chunk + b"\r\n"
sent = 0
t = time.monotonic()
status = None
try:
    while sent <= BODY_MAX + len(chunk) * 4:
        s.sendall(frame)
        sent += len(chunk)
except (BrokenPipeError, ConnectionResetError, ssl.SSLError, OSError):
    pass
try:
    status, data = status_of(s)
except OSError:
    pass
took = time.monotonic() - t
s.close()
good = status == 413 and sent > BODY_MAX
ok.append(good)
print(f"{'ok  ' if good else 'FAIL'} chunked: {status} after {sent:,} bytes sent ({took:.1f} s)")

# 3. The server answers the next request.
req = urllib.request.Request(BASE + "/v1/chat/completions", json.dumps(
    {"model": "inkling-2-mini", "kv_scope": f"bounds-{time.time()}", "max_tokens": 8, "reasoning_effort": "none",
     "messages": [{"role": "user", "content": "Hi"}]}).encode(), {"Content-Type": "application/json"})
with urllib.request.urlopen(req, context=CTX, timeout=120) as r:
    good = r.status == 200
ok.append(good)
print(f"{'ok  ' if good else 'FAIL'} the next request: {r.status}")
print(f"{sum(ok)}/{len(ok)} passed")
sys.exit(0 if all(ok) else 1)
