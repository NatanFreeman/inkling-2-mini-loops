#!/usr/bin/env python3
"""Patch Inkling-2-Mini's model file with the loop adapter, in place. Python 3 standard library only.

    python3 patch_model.py <model dir> <adapter.safetensors>            check, patch, verify
    python3 patch_model.py <model dir> <adapter.safetensors> --check    only say what it would do

The model file (model-00001-of-00001.safetensors) must be the original, by its SHA-256 recorded in the adapter, or
nothing is written. Each slice the adapter holds must hold, before patching, exactly the bytes the adapter recorded.
Every changed byte is written in place: tensor names, shapes, dtypes and the header stay as they are, so the file is
still a valid checkpoint that any loader reads as before. Afterwards every slice is read back and checked, and the
patched file's SHA-256 is printed: that is the line for the server's manifest (patch_server.sh).

Interrupted halfway, the file is neither model; run it again: a slice that already holds its new bytes is skipped,
one that holds its old bytes is written. Keep a copy of the original file if you may want it back.
"""
import hashlib
import json
import os
import struct
import sys

MODEL_FILE = "model-00001-of-00001.safetensors"
ELEM = {"BF16": 2, "F16": 2, "F32": 4}


def header(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        h = json.loads(f.read(n))
    return 8 + n, h


def file_sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(64 << 20), b""):
            h.update(block)
    return h.hexdigest()


def spans(info, base, kind, a, b):
    """The (offset, length) byte ranges of a 2-D tensor's slice: rows a..b, or columns a..b of every row."""
    rows, cols = info["shape"]
    e = ELEM[info["dtype"]]
    start = base + info["data_offsets"][0]
    if kind == "rows":
        return [(start + a * cols * e, (b - a) * cols * e)]
    return [(start + (r * cols + a) * e, (b - a) * e) for r in range(rows)]


def read_spans(f, sp):
    out = bytearray()
    for off, n in sp:
        f.seek(off)
        out += f.read(n)
    return bytes(out)


def write_spans(f, sp, data):
    pos = 0
    for off, n in sp:
        f.seek(off)
        f.write(data[pos:pos + n])
        pos += n


def main():
    if len(sys.argv) not in (3, 4) or (len(sys.argv) == 4 and sys.argv[3] != "--check"):
        sys.exit(__doc__)
    model_dir, adapter = sys.argv[1], sys.argv[2]
    only_check = len(sys.argv) == 4
    path = os.path.join(model_dir, MODEL_FILE)
    abase, ah = header(adapter)
    meta = json.loads(ah["__metadata__"]["inkling_adapter"])
    mbase, mh = header(path)

    print("hashing", path, "(about a minute) ...", flush=True)
    now = file_sha(path)
    with open(adapter, "rb") as af, open(path, "rb") as mf:
        plan = []
        for name, s in meta["slices"].items():
            info = mh[s["key"]]
            assert info["dtype"] == "BF16" and ah[name]["dtype"] == "BF16", name
            sp = spans(info, mbase, s["kind"], s["start"], s["stop"])
            new = read_spans(af, [(abase + ah[name]["data_offsets"][0],
                                   ah[name]["data_offsets"][1] - ah[name]["data_offsets"][0])])
            assert hashlib.sha256(new).hexdigest() == s["after_sha256"], ("the adapter is damaged", name)
            cur = hashlib.sha256(read_spans(mf, sp)).hexdigest()
            state = "old" if cur == s["before_sha256"] else "new" if cur == s["after_sha256"] else "other"
            plan.append((name, sp, new, state))
    states = {st for *_, st in plan}
    if now == meta["model_file_sha256"]:
        print("the model file is the original Inkling-2-Mini (sha256 %s)" % now)
    elif states == {"new"}:
        print("the model file is already patched with this adapter (sha256 %s); nothing to do" % now)
        return
    elif "other" in states or "old" not in states and "new" not in states:
        sys.exit("STOPPED: %s is neither the original model nor this adapter's patch (sha256 %s): nothing written"
                 % (path, now))
    else:
        print("the model file is partly patched (an earlier run was interrupted); finishing it")
    for name, _, _, st in plan:
        print("  %-60s %s" % (name, {"old": "to patch", "new": "already patched"}[st]))
    if only_check:
        return
    with open(path, "r+b") as mf:
        for name, sp, new, st in plan:
            if st == "old":
                write_spans(mf, sp, new)
        mf.flush()
        os.fsync(mf.fileno())
    with open(path, "rb") as mf:
        for name, sp, new, _ in plan:
            assert hashlib.sha256(read_spans(mf, sp)).hexdigest() == meta["slices"][name]["after_sha256"], name
    after = file_sha(path)
    print("patched and verified: %d slices" % len(plan))
    print("new manifest line for the server (patch_server.sh):")
    print("%s  %s" % (after, MODEL_FILE))


if __name__ == "__main__":
    main()
