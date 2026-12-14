#!/usr/bin/env bash
# Build every rebuilt DeepSWE task image (D62), N at a time; a task whose image exists with the same Dockerfile is
# skipped. One log per task under <out>/build-logs; a summary line per task to stdout.
# usage: build_tasks.sh <out dir> <parallel>
OUT=$1; N=${2:-3}
mkdir -p "$OUT/build-logs"
build_one() {
  t=$1; out=$2
  d="$out/tasks/$t/environment"; h=$(sha256sum "$d/Dockerfile" | cut -c1-16); img="inkling-deepswe-fat:$t"
  if [ "$(docker image inspect "$img" --format '{{index .Config.Labels "inkling.dockerfile"}}' 2>/dev/null)" = "$h" ]; then
    echo "skip $t"; return; fi
  start=$(date +%s)
  if docker build --label "inkling.dockerfile=$h" -t "$img" "$d" > "$out/build-logs/$t.log" 2>&1; then
    echo "ok   $t $(( $(date +%s) - start ))s $(docker image inspect "$img" --format '{{.Size}}' | numfmt --to=iec)"
  else
    echo "FAIL $t $(( $(date +%s) - start ))s: $(grep -E 'ERROR|error' "$out/build-logs/$t.log" | tail -1 | cut -c1-150)"
  fi
}
export -f build_one
ls "$OUT/tasks" | xargs -P "$N" -I{} bash -c 'build_one {} "$0"' "$OUT"
echo BUILD-TASKS-DONE
