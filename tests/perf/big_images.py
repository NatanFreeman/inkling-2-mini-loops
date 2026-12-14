"""Heavy legitimate image requests: N noise PNGs of 4096x4096, 16-bit RGBA (the largest bytes a pixel takes), one request
or several at once; the container's memory is watched from outside.
    python3 bigimg.py <base> <ca> <images per request> <concurrent requests>"""
import base64, json, os, ssl, struct, sys, threading, time, urllib.request, urllib.error, zlib
BASE, CA, N, K = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
SIDE = int(sys.argv[5]) if len(sys.argv) > 5 else 4096
CTX = ssl.create_default_context(cafile=CA)
def png(side):
    row = side * 8
    raw = bytearray()
    noise = os.urandom(row * 64)
    for y in range(side):
        raw += b"\x00" + noise[(y % 64) * row:(y % 64 + 1) * row]
    ch = lambda k, d: struct.pack(">I", len(d)) + k + d + struct.pack(">I", zlib.crc32(k + d) & 0xFFFFFFFF)
    return b"\x89PNG\r\n\x1a\n" + ch(b"IHDR", struct.pack(">IIBBBBB", side, side, 16, 6, 0, 0, 0)) + ch(b"IDAT", zlib.compress(bytes(raw), 0)) + ch(b"IEND", b"")
t = time.time(); one = base64.b64encode(png(SIDE)).decode(); print(f"one image: {len(one)/1e6:.0f} MB of base64, made in {time.time()-t:.0f} s", flush=True)
def body(i):
    parts = [{"type": "image_url", "image_url": {"url": "data:image/png;base64," + one}} for _ in range(N)]
    return json.dumps({"model": "inkling-2-mini", "kv_scope": f"big-{i}-{time.time()}", "max_tokens": 8, "reasoning_effort": "none",
                       "messages": [{"role": "user", "content": parts + [{"type": "text", "text": "What is this?"}]}]}).encode()
data = body(0); print(f"body: {len(data)/1e9:.2f} GB", flush=True)
def go(i):
    t = time.time()
    req = urllib.request.Request(BASE + "/v1/chat/completions", data, {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, context=CTX, timeout=1800) as r:
            a = json.loads(r.read()); print(f"request {i}: {r.status} in {time.time()-t:.0f} s, usage {a.get('usage')}", flush=True)
    except urllib.error.HTTPError as e:
        print(f"request {i}: {e.code} in {time.time()-t:.0f} s {e.read()[:300]!r}", flush=True)
    except Exception as e:
        print(f"request {i}: {e!r} in {time.time()-t:.0f} s", flush=True)
ts = [threading.Thread(target=go, args=(i,)) for i in range(K)]
[t.start() for t in ts]; [t.join() for t in ts]
