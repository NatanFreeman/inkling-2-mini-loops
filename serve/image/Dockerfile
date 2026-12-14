# Inkling-2-Mini on the official vLLM nightly image of main at 94e09ea83, patched. Built offline (`docker build --network none`, by
# serve/inkling build): nothing is downloaded; every input is in this repository's serve/ folder.
ARG BASE=vllm/vllm-openai:nightly-94e09ea83c2bc6fcdf169fe80694dfb9b97f14c1@sha256:3f80650e404965216b36042caca709598d4163342366d86c4247a06541eca81d
FROM ${BASE}

ARG INKLING_BUILD
ENV INKLING_BUILD=${INKLING_BUILD}

COPY patches /opt/inkling/patches
COPY model /opt/inkling/model
COPY third_party/tml_renderers /opt/inkling/tml_renderers
COPY image/apply_patches.py /opt/inkling/bin/

# 1. The patch series on the installed vLLM, checked against the release's bytes before and the pinned bytes after.
# 2. Thinking Machines' tokenizer (tml-renderers 0.5.0, PyPI's wheel checked by hash), by which Inkling-2's text is
#    encoded (D66).
# 3. The image's mark: `vllm serve` here is the Inkling server (D15).
# (The model's kernel modules need a GPU to import, Triton's CUDA backend: they are imported by the first start.)
RUN set -eu; SITE=/usr/local/lib/python3.14/dist-packages; \
    python3 -I /opt/inkling/bin/apply_patches.py /opt/inkling/patches $SITE; \
    (cd /opt/inkling/tml_renderers && sha256sum -c SHA256SUMS); \
    python3 -I -m pip install --no-index --no-deps --no-cache-dir /opt/inkling/tml_renderers/*.whl; \
    python3 -I -c "from tml_renderers.tokenizers import H200kBaseChatTokenizer as T; assert T().encode_ordinary(' ----------') == [162338, 89995]"; \
    mkdir -p /opt/inkling/serves; \
    echo "vllm serve here is Inkling-2-Mini's server, by the plan its GPU calls for; it takes no arguments" \
      > /opt/inkling/serves/inkling-2-mini; \
    python3 -I -c "import vllm.entrypoints.cli.inkling_serve, vllm.models.inkling2.configs; print('inkling modules import')"

ENV HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    DO_NOT_TRACK=1 \
    VLLM_NO_USAGE_STATS=1 \
    VLLM_MAX_IMAGE_PIXELS=16777216 \
    VLLM_MAX_MEDIA_REQUEST_DECODE_BYTES=838860800 \
    HOME=/cache \
    XDG_CACHE_HOME=/cache \
    TORCHINDUCTOR_CACHE_DIR=/cache/inductor \
    TRITON_CACHE_DIR=/cache/triton

LABEL org.opencontainers.image.title="inkling-2-mini-vllm" \
      org.opencontainers.image.description="thinkingmachines/Inkling-2-Mini on vLLM main (94e09ea83), patched for agents"
EXPOSE 6873
ENTRYPOINT ["vllm", "serve"]
