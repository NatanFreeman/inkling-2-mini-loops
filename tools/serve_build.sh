#!/usr/bin/env bash
# On the HP: build the image from ~/inkling/repo/serve offline, tagged by the digest of its inputs.
set -euo pipefail
cd ~/inkling/repo/serve
T=$(cat image/Dockerfile patches/* model/* $(find third_party/tml_renderers -type f | sort) | sha256sum | cut -c1-16)
docker image inspect inkling-2-mini-vllm:$T >/dev/null 2>&1 || \
  docker build --network none -f image/Dockerfile --build-arg INKLING_BUILD=$T -t inkling-2-mini-vllm:$T . \
    > ~/inkling/logs/build-$T.log 2>&1
echo $T
