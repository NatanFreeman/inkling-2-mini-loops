"""Media hashed under the request's cache_salt (D45): the same picture sent under one salt twice hits the server's
multimodal cache the second time; under another salt, or with no salt, it does not.

    python3 media_salt_probe.py https://127.0.0.1:8100 <ca.crt>

Read from the server's own counters (`/metrics`: vllm:mm_cache_queries, vllm:mm_cache_hits).
"""
import base64
import io
import json
import random
import re
import ssl
import sys
import time
import urllib.request

BASE, CA = sys.argv[1], sys.argv[2]
CTX = ssl.create_default_context(cafile=CA)


def png() -> str:
    """A small PNG of noise, new each run (written by hand: no Pillow needed)."""
    import struct
    import zlib

    w = h = 64
    rows = b"".join(b"\x00" + bytes(random.randrange(256) for _ in range(w * 3)) for _ in range(h))

    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)

    raw = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)) + \
        chunk(b"IDAT", zlib.compress(rows)) + chunk(b"IEND", b"")
    return "data:image/png;base64," + base64.b64encode(raw).decode()


def hits():
    text = urllib.request.urlopen(BASE + "/metrics", context=CTX, timeout=30).read().decode()
    total = 0.0
    for line in text.splitlines():
        m = re.match(r"vllm:mm_cache_hits(?:_total)?(?:\{[^}]*\})?\s+([0-9.eE+-]+)$", line)
        if m:
            total += float(m[1])
    return total


def ask(image, salt):
    body = {"model": "inkling-2-mini", "kv_scope": f"salt-{time.time()}", "max_tokens": 2, "reasoning_effort": "none",
            "messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": image}},
                                                      {"type": "text", "text": "What is this?"}]}]}
    if salt is not None:
        body["cache_salt"] = salt
    req = urllib.request.Request(BASE + "/v1/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, context=CTX, timeout=300) as r:
        r.read()


def main():
    image = png()
    tag = f"{time.time()}"
    steps = [("first, salt A", f"A-{tag}", None), ("again, salt A", f"A-{tag}", True),
             ("salt B", f"B-{tag}", False), ("no salt", None, False), ("no salt again", None, False)]
    ok = []
    for name, salt, expect_hit in steps:
        before = hits()
        ask(image, salt)
        time.sleep(1)
        got = hits() - before > 0
        good = expect_hit is None or got == expect_hit
        ok.append(good)
        print(f"{'ok  ' if good else 'FAIL'} {name}: a cache hit {got}" + ("" if expect_hit is None else f" (expected {expect_hit})"))
    print(f"{sum(ok)}/{len(ok)} passed")
    sys.exit(0 if all(ok) else 1)


if __name__ == "__main__":
    main()
