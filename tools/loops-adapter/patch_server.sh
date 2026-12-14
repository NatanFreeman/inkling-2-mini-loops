#!/usr/bin/env bash
# Make a server image that accepts the patched model: the same image with one line of its model manifest changed.
#
#   bash patch_server.sh <image> <new sha256 of model-00001-of-00001.safetensors> [<name>, default loops1]
#   e.g. bash patch_server.sh inkling-2-mini-vllm:a24a5cf80a7e954a 3f1c...e9
#
# The server checks every model file against /opt/inkling/model/MODEL.sha256 at every start (patch 27, D43). This
# builds <image>-<name> FROM <image>, offline, with that manifest's model file line replaced by the patched file's
# SHA-256 (patch_model.py prints it). Nothing else changes: every other line, the code and the check itself stay. The
# new image accepts the patched model only; the original image still accepts the original model only.
set -euo pipefail
IMAGE=${1:?usage: patch_server.sh <image> <sha256>}
NEW=${2:?usage: patch_server.sh <image> <sha256>}
FILE=model-00001-of-00001.safetensors
[[ "$NEW" =~ ^[0-9a-f]{64}$ ]] || { echo "STOPPED: '$NEW' is no SHA-256 (64 lowercase hex digits)" >&2; exit 2; }
docker image inspect "$IMAGE" >/dev/null 2>&1 || { echo "STOPPED: no image $IMAGE here" >&2; exit 2; }
NAME=${3:-loops1}
[[ "$NAME" =~ ^[a-z0-9]+$ ]] || { echo "STOPPED: name '$NAME' must be lowercase letters and digits" >&2; exit 2; }
OUT="$IMAGE-$NAME"
W=$(mktemp -d); trap 'rm -rf "$W"' EXIT
C=$(docker create "$IMAGE")
docker cp "$C:/opt/inkling/model/MODEL.sha256" "$W/MODEL.sha256.orig" >/dev/null
docker rm "$C" >/dev/null
n=$(grep -c "  $FILE\$" "$W/MODEL.sha256.orig" || true)
[ "$n" = 1 ] || { echo "STOPPED: $IMAGE's manifest has $n lines for $FILE (expected 1)" >&2; exit 2; }
awk -v f="$FILE" -v h="$NEW" '{ if ($2 == f) print h "  " f; else print }' "$W/MODEL.sha256.orig" > "$W/MODEL.sha256"
[ "$(wc -l < "$W/MODEL.sha256")" = "$(wc -l < "$W/MODEL.sha256.orig")" ] || { echo "STOPPED: manifest changed length" >&2; exit 2; }
echo "manifest change:"; diff "$W/MODEL.sha256.orig" "$W/MODEL.sha256" || true
cat > "$W/Dockerfile" <<EOF
FROM $IMAGE
COPY MODEL.sha256 /opt/inkling/model/MODEL.sha256
LABEL org.opencontainers.image.description="thinkingmachines/Inkling-2-Mini on vLLM, patched for agents; model patched with the loop adapter ($NAME)"
EOF
docker build --network none -q -t "$OUT" "$W" >/dev/null
C=$(docker create "$OUT")
docker cp "$C:/opt/inkling/model/MODEL.sha256" "$W/check" >/dev/null
docker rm "$C" >/dev/null
cmp -s "$W/check" "$W/MODEL.sha256" || { echo "STOPPED: the built image's manifest is not the new one" >&2; exit 2; }
echo "built $OUT: start it in place of $IMAGE, with the patched model mounted at /model as before"
