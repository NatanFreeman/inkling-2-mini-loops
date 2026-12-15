# Loop adapter: patch the model file, and the server that checks it

Two scripts for offline hosts, plus the 22 MB adapter file they read. No GPU, no network, no installs: the
model patch is Python 3's standard library, the server patch is bash and Docker.

## What to bring in

| File | Size | sha256 |
|---|---|---|
| `inkling-loops2.safetensors` (the adapter, current) | 22.2 MB | `490727f1113a1ebd94f23202de59d715dcc6030c498fa1b7efe7e7d37dae775f` |
| `inkling-loops1.safetensors` (the previous adapter) | 22.2 MB | `cf9cff7653fd5f590ec11678eb13d3ea2634baf23696bdd414ce7ca50a114620` |
| `patch_model.py` | 5 kB | |
| `patch_server.sh` | 3 kB | |

**loops2** (2026-12-11, the one to use) is loops1 plus 16 neurons off: "trained + heads x0.5 + loop top16 off". The
16 are the output columns (wo_ud) with the highest loop attribution in `tests/loops/variants/scores.json`: layer 17
columns 1536 + {11, 402, 418, 419, 431, 442, 570, 651, 675, 698, 751, 752}, layer 23 columns 1536 + {17, 102, 145,
230}, set to 0. It differs from loops1 only in those columns. Built with
`build_adapter.py <offsets.pt> <model dir> inkling-loops2.safetensors <scores.json> 16`. Patched model sha256
`9f20ed99fb28ccaa44697350e1fba7529baf9bb1d290c47a387cbffa6363304a`; server image
`bash patch_server.sh <image> 9f20ed99...304a loops2` builds `<image>-loops2`. On the 8 held-out loop contexts
(16 samples each): loop rate 21.1 % at cost 0.031, against loops1's 29.7 % at 0.034 and 78.9 % unmodified.
On DeepSWE's 106 fat-set tasks (2026-12-12/15): no task looped (unmodified: 7 of 106) and 37 solved (unmodified: 36);
see `docs/evidence.md`, "DeepSWE on the fat set, all 106 tasks, with the loops2 adapter".

**loops1** is "trained + heads x0.5" (`checkpoints/loops-run1`, `tests/loops/variants/`): the run1 epoch-3 trained
offsets on heads 12-17 of layers 17 and 23, with those heads' output halved. It holds the final bf16 values of 10
slices of 10 attention tensors (query, gate, sink, relative-position rows; output columns), not differences, with the
original model's sha256 and each slice's sha256 before and after.

## 1. Patch the model (in place, one model file at the end)

```bash
python3 patch_model.py <model dir> inkling-loops2.safetensors --check   # what it would do; writes nothing
python3 patch_model.py <model dir> inkling-loops2.safetensors           # patch, read back, print the new sha256
```

- Refuses anything but the original Inkling-2-Mini (`model-00001-of-00001.safetensors` sha256
  `65e60f51aa1284d4fb022584908c315270334d991828bb774af60584523539d1`) or a file it already patched.
- Changes only the bytes of the 10 slices; names, shapes, dtypes and the header stay, so the file loads as before.
- Patched file's sha256: loops2 `9f20ed99fb28ccaa44697350e1fba7529baf9bb1d290c47a387cbffa6363304a`, loops1
  `4022e32d49e0b2f18e1824a2ac50e087f3cd9109547ec50c0e3d90b6bf174640`.
- Safe to run again: a finished patch is left alone, an interrupted one is completed.
- **In place: keep a copy of the original file** if you may want it back. The script can't undo.

## 2. Patch the server (an image that accepts the patched file)

```bash
bash patch_server.sh inkling-2-mini-vllm:<tag> 9f20ed99fb28ccaa44697350e1fba7529baf9bb1d290c47a387cbffa6363304a loops2
```

The server hashes every model file at each start against `/opt/inkling/model/MODEL.sha256` (patch 27, D43). This
builds `inkling-2-mini-vllm:<tag>-loops2` (the third argument; default loops1) from the existing image, offline, with that one manifest line replaced.
The code and the check are unchanged. Start the new tag where you started the old one, with the patched model folder.

## loops2 tested on the HP (2026-12-11), on a copy of the model (~/inkling/models/Inkling-2-Mini-loops2)

- loops2 against loops1: the same 10 tensors; the only differing values are the 16 columns, all 0 there, and they are
  the top 16 by an independent ranking of scores.json.
- `patch_model.py` recognized the original, patched 10 slices, read them back; a second run did nothing.
- Every one of the 1,244 tensors of the patched file against the original: only the 10 changed, only in their slices,
  each slice equal to the adapter's values.
- `patch_server.sh ... loops2` built `inkling-2-mini-vllm:a24a5cf80a7e954a-loops2`; the manifest diff is the one line.
- Served (same flags as the production container: read-only, cap-drop ALL, TLS): the loops2 image refuses the
  original model (exit 2, "differs from the pinned files") and serves the patched one; a chat request answers
  normally; valibot-recursive-schema-0 through the server's /v1/completions: 2 of 32 samples loop (6 %), against
  5 of 64 (8 %) in probe.py's in-memory edit and about 50 % unmodified.
- 64-sample confirmation on the 8 held-out contexts: loops2 20.9 % at cost 0.031, loops1 30.3 % at 0.034; lower
  on 7 of 8 contexts.

## loops1 tested on the HP (2026-12-10), on a copy of the model

- `patch_model.py` recognized the original, patched 10 slices, read them back; a second run did nothing.
- Every tensor of the patched file, compared with the original: only the 10 tensors changed, and only in their slices;
  each changed slice equals exactly what `probe.py variants` measured as "trained + heads x0.5".
- The new image accepts the patched model and refuses the original; the original image does the reverse.

Not yet tested: the server serving the patched model, and its loop rate and cost there. Every number so far was
measured by editing the weights in memory in `probe.py`.
