"""What a PNG's or a GIF's container can cost the picture loader before any pixel is worth reading (D50): each sample
is loaded and decoded as a request's picture is, in a child process, and its time and peak resident memory printed.

    PYTHONPATH=/src:/root/.cache/testdeps python3 picture_containers.py
"""
import resource
import struct
import subprocess
import sys
import time
import zlib


def chunk(kind, data):
    return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)


SIG = b"\x89PNG\r\n\x1a\n"


def png(w=8, h=8, before=b"", after=b""):
    rows = b"".join(b"\x00" + b"\x40" * (w * 3) for _ in range(h))
    return (SIG + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)) + before + chunk(b"IDAT", zlib.compress(rows))
            + after + chunk(b"IEND", b""))


def apng_frame(fw, fh, x=0, y=0, seq=0):
    return chunk(b"fcTL", struct.pack(">IIIIIHHBB", seq, fw, fh, x, y, 1, 10, 0, 0))


def exif(entries):
    """A TIFF directory of that many entries (each an Orientation tag; the count field holds 65,535, so directories are chained)."""
    out, at = b"II*\x00" + struct.pack("<I", 8), 8
    while entries > 0:
        n = min(entries, 65535)
        entries -= n
        nxt = at + 2 + 12 * n + 4 if entries > 0 else 0
        out += struct.pack("<H", n) + struct.pack("<HHII", 0x0112, 3, 1, 6) * n + struct.pack("<I", nxt)
        at = nxt
    return out


def gif(extensions=b""):
    head = b"GIF89a" + struct.pack("<HHBBB", 8, 8, 0x80, 0, 0) + b"\x00\x00\x00\xff\xff\xff"
    image = b"\x2c" + struct.pack("<HHHHB", 0, 0, 8, 8, 0) + b"\x02\x16\x8c\x2d\x99\x87\x2a\x1c\xdc\x33\xa0\x02\x75\xec\x95\xfa\xa8\xde\x60\x8c\x04\x91\x4c\x01\x00"
    return head + extensions + image + b"\x3b"


def comment(n_bytes):
    return b"\x21\xfe" + b"".join(b"\xff" + b"c" * 255 for _ in range(n_bytes // 255)) + b"\x00"


SAMPLES = {
    "PNG, plain 8x8": lambda: png(),
    "PNG, animation frame 20000x20000 on an 8x8 picture": lambda: png(before=chunk(b"acTL", struct.pack(">II", 1, 0)) + apng_frame(20000, 20000)),
    "PNG, second animation frame 20000x20000": lambda: png(before=chunk(b"acTL", struct.pack(">II", 2, 0)) + apng_frame(8, 8),
                                                         after=apng_frame(20000, 20000, seq=1) + chunk(b"fdAT", struct.pack(">I", 2) + zlib.compress(b"\x00" * 100))),
    "PNG, 2,000,000 empty unknown chunks (24 MB)": lambda: png(before=chunk(b"zzZz", b"") * 2_000_000),
    "PNG, 20,000,000 empty unknown chunks (240 MB)": lambda: png(before=chunk(b"zzZz", b"") * 20_000_000),
    "PNG, 2,000,000 tEXt chunks (34 MB)": lambda: png(before=chunk(b"tEXt", b"key\x00v") * 2_000_000),
    "PNG, EXIF of 1,000,000 entries (12 MB)": lambda: png(before=chunk(b"eXIf", exif(1_000_000))),
    "PNG, EXIF of 4,000,000 entries (48 MB)": lambda: png(before=chunk(b"eXIf", exif(4_000_000))),
    "GIF, plain 8x8": lambda: gif(),
    "GIF, one comment of 20 MB": lambda: gif(comment(20_000_000)),
    "GIF, 200,000 comments of 100 bytes (21 MB)": lambda: gif((b"\x21\xfe\x64" + b"c" * 100 + b"\x00") * 200_000),
    "GIF, 2,000,000 empty application blocks (6 MB)": lambda: gif(b"\x21\xff\x00" * 2_000_000),
    "GIF, 4,000,000 graphic control blocks (32 MB)": lambda: gif(b"\x21\xf9\x04\x00\x00\x00\x00\x00" * 4_000_000),
}

CHILD = """
import sys, time, resource
data = sys.stdin.buffer.read()
from vllm.multimodal.media.image import ImageMediaIO
from vllm.models.inkling2.processing import decode_image
base = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
t = time.monotonic()
try:
    m = ImageMediaIO().load_bytes(data); a = decode_image(m); said = "read %dx%d" % (a.shape[1], a.shape[0])
    from vllm.multimodal.hasher import MultiModalHasher
    MultiModalHasher.hash_kwargs("sha256", image=m)  # the cache key the server derives for it
except Exception as e:
    said = "refused: " + str(e)[:90]
print("%.2f s, +%d MiB over the process's %d MiB: %s" % (time.monotonic() - t, (resource.getrusage(resource.RUSAGE_SELF).ru_maxrss - base) // 1024, base // 1024, said))
"""

for name, make in SAMPLES.items():
    if len(sys.argv) > 1 and sys.argv[1] not in name:
        continue
    data = make()
    try:
        out = subprocess.run([sys.executable, "-c", CHILD], input=data, capture_output=True, timeout=300)
        said = out.stdout.decode().strip().splitlines()[-1] if out.stdout.strip() else f"exit {out.returncode}: {out.stderr.decode()[-200:]}"
    except subprocess.TimeoutExpired:
        said = "not done after 300 s"
    print(f"{name} ({len(data):,} bytes): {said}", flush=True)
