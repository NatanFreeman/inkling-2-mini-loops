# Inkling-2-Mini without the reasoning loops

Code, weights patch, server and data for the technical report
**"Finding and Removing Reasoning Loops in Inkling-2-Mini: Head-Level Localisation, Targeted Weight Offsets, and a
Faithful vLLM Serving Stack"** (Natan Freeman, Israel Ministry of Defense). The report is in
[`paper/inkling-loops-report.pdf`](paper/inkling-loops-report.pdf), with its LaTeX source beside it.

[`thinkingmachines/Inkling-2-Mini`](https://huggingface.co/thinkingmachines/Inkling-2-Mini) sometimes falls into
reasoning loops: it repeats a short phrase until it runs out of output tokens. This repository holds:

- **`loops2`**, a 22.2 MB patch to 10 weight slices of attention heads 12-17 in layers 17 and 23. On 8 held-out loop
  contexts it lowers the loop rate from 78.9 % to 20.9 %, and it changes clean agent text by 0.031 nats per token. On all 106 DeepSWE agent tasks, no task loops (7 unmodified)
  and it solves 37 (36 unmodified).
- **The vLLM server** the work was done on: 44 patches to vLLM main at `94e09ea83` that serve the maker's checkpoint
  and prompt format exactly, with a public Docker image.
- **The loop study**: the code that localised the loops to those heads and trained the patch, and every raw result.

## Server images (Docker Hub)

[`docker.io/natanfreeman/inkling-2-mini-vllm`](https://hub.docker.com/r/natanfreeman/inkling-2-mini-vllm)

| Tag | Model it accepts |
|---|---|
| `a24a5cf80a7e954a` | the original Inkling-2-Mini |
| `a24a5cf80a7e954a-loops2` | Inkling-2-Mini patched with `loops2` (recommended) |
| `a24a5cf80a7e954a-loops1` | Inkling-2-Mini patched with the earlier `loops1` |

All three tags run the same code. Each one hashes every model file at start and refuses any model other than the one
it names. The image needs one GPU (it was tested on an RTX 5090 with 32 GB).

## Quick start

```bash
git lfs install && git clone https://github.com/NatanFreeman/inkling-2-mini-loops.git
cd inkling-2-mini-loops

# 1. The base weights, pinned to the revision the server checks
hf download thinkingmachines/Inkling-2-Mini \
  --revision c9d028302cd0f035fdf8e7e91f089a4ce94d2195 --local-dir ~/models/Inkling-2-Mini
(cd ~/models/Inkling-2-Mini && sha256sum -c "$OLDPWD/serve/model/MODEL.sha256")

# 2. Apply loops2 in place (standard-library Python, no GPU; keep a copy of the original file if you want it back)
python3 tools/loops-adapter/patch_model.py ~/models/Inkling-2-Mini tools/loops-adapter/inkling-loops2.safetensors --check
python3 tools/loops-adapter/patch_model.py ~/models/Inkling-2-Mini tools/loops-adapter/inkling-loops2.safetensors

# 3. Serve it (TLS is required: put tls.crt and tls.key in ~/inkling-tls)
docker run -d --name inkling --gpus device=0 --memory 32g --shm-size 2g --read-only \
  --tmpfs /tmp:rw,exec,size=4g --tmpfs /cache:rw,exec,size=4g --cap-drop ALL --security-opt no-new-privileges \
  -v ~/inkling-tls:/run/inkling-tls:ro -v ~/models/Inkling-2-Mini:/model:ro \
  -p 127.0.0.1:8100:6873 docker.io/natanfreeman/inkling-2-mini-vllm:a24a5cf80a7e954a-loops2
```

The server speaks the OpenAI Chat Completions, Completions and Responses APIs and Anthropic's Messages API. Every
generation request must carry a `kv_scope` field that names its line of work (see [`docs/SERVER.md`](docs/SERVER.md)).
`serve/inkling` is the operator's command (`verify`, `build`, `start`, `check`), if you build the image yourself.

## What is where

| Path | Contents |
|---|---|
| [`paper/`](paper/) | The technical report (PDF and LaTeX). |
| [`tools/loops-adapter/`](tools/loops-adapter/) | `inkling-loops2.safetensors` and `inkling-loops1.safetensors`, `patch_model.py`, `patch_server.sh` (builds a server image that accepts the patched model), `build_adapter.py`. |
| [`checkpoints/loops-run1/`](checkpoints/loops-run1/) | The trained head offsets the adapters are built from. |
| [`tests/loops/`](tests/loops/) | The loop study: `probe.py` (ablations, loop rates, costs), `train_heads.py` (offset training, neuron attribution, masks), set builders, and every raw result (`full.jsonl`, `variants/*.jsonl`, `train-run1/`). |
| [`serve/`](serve/) | The server: `patches/` (the 44 vLLM patches and `SHA256SUMS`), `image/Dockerfile` (offline build on the official vLLM nightly), `model/MODEL.sha256`, the operator's `inkling` script. |
| [`tests/parity/`](tests/parity/), [`tests/probe/`](tests/probe/), [`tests/vllm-series/`](tests/vllm-series/) | Numerical parity against two reference implementations; live server checks; vLLM's tests that the series adds or changes. |
| [`tests/bench/`](tests/bench/), [`agent/`](agent/) | SWE-bench Verified and DeepSWE harnesses, and the 8 fixes to the Pi coding agent. |
| [`docs/`](docs/) | `SERVER.md` (the server), `decisions.md` (every decision and its reason), `evidence.md` (what each one rests on). |

## Hashes

| File | SHA-256 |
|---|---|
| `model-00001-of-00001.safetensors`, original | `65e60f51aa1284d4fb022584908c315270334d991828bb774af60584523539d1` |
| `inkling-loops2.safetensors` | `490727f1113a1ebd94f23202de59d715dcc6030c498fa1b7efe7e7d37dae775f` |
| model file after `loops2` | `9f20ed99fb28ccaa44697350e1fba7529baf9bb1d290c47a387cbffa6363304a` |
| `inkling-loops1.safetensors` | `cf9cff7653fd5f590ec11678eb13d3ea2634baf23696bdd414ce7ca50a114620` |
| model file after `loops1` | `4022e32d49e0b2f18e1824a2ac50e087f3cd9109547ec50c0e3d90b6bf174640` |

## Limitations

Everything was measured on one RTX 5090 (32 GB). The server's window is 131,072 tokens, an eighth of the
1,048,576 tokens the model was trained for, and the patch was never tested beyond that. Section 8 of the report
lists every other limitation.

## Licence

Apache-2.0 ([`LICENSE`](LICENSE)). The adapters are derived from Inkling-2-Mini, which Thinking Machines releases
under Apache-2.0. The vendored `tml-renderers` wheel is Thinking Machines' own, also Apache-2.0. The patches modify
vLLM, which is Apache-2.0.
