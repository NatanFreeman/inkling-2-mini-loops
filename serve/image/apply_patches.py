"""Apply the patch series to an installed vLLM, refusing anything but the expected bytes.

The reference's serve/image/apply_patches.py (BigBIueWhale/meta_muse_agent_setup), for vLLM main at 94e09ea83 (its nightly image).

usage: python3 -I apply_patches.py PATCH_DIR SITE_PACKAGES
PATCH_DIR holds NN-name.patch files and SHA256SUMS: for every file the
series touches, `<sha256> before <path>` (the upstream bytes, or `absent`
for a file the series adds) and `<sha256> after <path>`. Every file is checked
before anything is written, the series is applied in order with no fuzz,
every file is checked after, and what changed is byte-compiled.
"""
import compileall
import hashlib
import os
import re
import subprocess
import sys

patch_dir, site = sys.argv[1:3]
before, after = {}, {}
for line in open(os.path.join(patch_dir, "SHA256SUMS")):
    digest, when, path = line.split()
    (before if when == "before" else after)[path] = digest
assert before.keys() == after.keys(), "SHA256SUMS lists different files before and after"


def digest(path):
    full = os.path.join(site, path)
    # A file the series deletes is "absent" after it.
    if not os.path.exists(full):
        return "absent"
    return hashlib.sha256(open(full, "rb").read()).hexdigest()


wrong = [p for p, d in before.items() if digest(p) != d]
if wrong:
    sys.exit(f"not the vLLM main (94e09ea83) these patches are for: {wrong}")
for name in sorted((f for f in os.listdir(patch_dir) if f.endswith(".patch")),
                   key=lambda f: int(f.split("-", 1)[0])):
    patch = open(os.path.join(patch_dir, name), encoding="ascii").read()
    if patch.startswith("# inkling-unicode-escapes\n"):
        # A patch marked inkling-unicode-escapes writes non-ASCII code points as
        # \u{hhhh}; the before/after digests still check the exact UTF-8 bytes.
        def unescape(match):
            codepoint = int(match[1], 16)
            if not 128 <= codepoint <= 0x10FFFF or 0xD800 <= codepoint <= 0xDFFF:
                sys.exit(f"invalid non-ASCII patch escape in {name}: {match[0]}")
            return chr(codepoint)

        patch = re.sub(r"\\u\{([0-9a-f]{4,6})\}", unescape, patch)
    subprocess.run(["patch", "-p1", "--fuzz=0", "--forward", "--batch", "--silent",
                    "--no-backup-if-mismatch", "-d", site],
                   input=patch.encode("utf-8"), check=True)
    print("applied", name)
wrong = [p for p, d in after.items() if digest(p) != d]
if wrong:
    sys.exit(f"patched files differ from the pinned ones: {wrong}")
for path, d in after.items():
    if d == "absent":
        continue
    if path.endswith(".py") and not compileall.compile_file(os.path.join(site, path), quiet=1, force=True):
        sys.exit(f"does not compile: {path}")
print(f"{len(after)} files patched and verified")
