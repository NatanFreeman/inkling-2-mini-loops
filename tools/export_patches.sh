#!/usr/bin/env bash
# Export the vLLM workspace's commits after vLLM main at 94e09ea83 (one per feature, branch `series-main`) as the ordered patch
# series of the files the image installs (vllm/), with SHA256SUMS of each touched file before (the release's
# bytes, or absent) and after. As the reference's tools/export_patches.sh: index lines are dropped (the applier
# checks every file's bytes instead) and a diff holding non-ASCII text is written with \u{hhhh} escapes under a
# first-line marker, so every patch file is ASCII.
# usage: tools/export_patches.sh [WORKSPACE]   (default work/vllm)
set -euo pipefail
root_dir=$(cd "$(dirname "$0")/.." && pwd)
ws=${1:-$root_dir/work/vllm}
out=$root_dir/serve/patches
base=94e09ea83c2bc6fcdf169fe80694dfb9b97f14c1
# Patches 01-03 (Inkling 2 backported onto 0.34.0) are in main: the series starts at 04, so every patch keeps its number.
first=4
branch=${INKLING_SERIES_BRANCH:-series-main}
[ "$(git -C "$ws" rev-parse --abbrev-ref HEAD)" = "$branch" ] || { echo "workspace is not on branch $branch" >&2; exit 1; }
[ -z "$(git -C "$ws" status --porcelain -- vllm)" ] || { echo "workspace has uncommitted changes" >&2; exit 1; }
mkdir -p "$out"; rm -f "$out"/*.patch
i=$first
for c in $(git -C "$ws" rev-list --reverse "$base..HEAD"); do
  name=$(git -C "$ws" log -1 --format=%s "$c")
  if [ -z "$(git -C "$ws" diff --name-only "$c~1" "$c" -- vllm)" ]; then i=$((i + 1)); continue; fi
  git -C "$ws" diff --no-color --no-renames --binary "$c~1" "$c" -- vllm | python3 -I -c '
import re, sys
text = re.sub(r"(?m)^index [0-9a-f]+\.\.[0-9a-f]+(?: [0-7]{6})?\n", "", sys.stdin.buffer.read().decode("utf-8"))
if text.isascii():
    sys.stdout.write(text)
    raise SystemExit
if re.search(r"\\u\{[0-9a-f]{4,6}\}", text):
    raise SystemExit("a diff holding both non-ASCII text and a literal \\u{...} escape cannot be written as ASCII")
sys.stdout.write("# inkling-unicode-escapes\n" + "".join(c if ord(c) < 128 else "\\u{%04x}" % ord(c) for c in text))
' > "$out/$(printf %02d $i)-$name.patch"
  i=$((i + 1))
done
git -C "$ws" diff --name-only "$base" HEAD -- vllm | sort | while read -r path; do
  if git -C "$ws" cat-file -e "$base:$path" 2>/dev/null; then
    echo "$(git -C "$ws" show "$base:$path" | sha256sum | cut -d' ' -f1) before $path"
  else
    echo "absent before $path"
  fi
  if git -C "$ws" cat-file -e "HEAD:$path" 2>/dev/null; then
    echo "$(git -C "$ws" show "HEAD:$path" | sha256sum | cut -d' ' -f1) after $path"
  else
    echo "absent after $path"
  fi
done > "$out/SHA256SUMS"
ls "$out" | head -50; echo "$(grep -c ' after ' "$out/SHA256SUMS") files"
# The series' own tests (vLLM's test files it adds or changes: they run in the workspace, against the patched tree,
# and are not installed in the image) are kept in this repository as their HEAD bytes, under tests/vllm-series/ (their path under vLLM's tests/).
tests_out=$root_dir/tests/vllm-series
rm -rf "$tests_out"
git -C "$ws" diff --name-only --diff-filter=AM "$base" HEAD -- tests | while read -r path; do
  rel=${path#tests/}
  mkdir -p "$tests_out/$(dirname "$rel")"
  git -C "$ws" show "HEAD:$path" > "$tests_out/$rel"
done
[ -d "$tests_out" ] && echo "$(find "$tests_out" -type f | wc -l) series test files in tests/vllm-series"
