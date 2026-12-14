# Loop study checkpoint 1: trained head offsets (run1, epoch 3)

Trained offsets for Inkling-2-Mini attention heads 12-17 of layers 17 and 23: fp32 offsets on their query, gate,
sink and relative-position rows and output columns, about 11M parameters. They are full-rank offsets added to those
slices of the base weights, not a low-rank LoRA; every other weight is the checkpoint as served.

- Produced by `tests/loops/train_heads.py`, run `run1`: 3 epochs, 312 steps, AdamW lr 3e-5, gradient clip 1.0, on
  16 loop and 40 clean contexts. Held out: oxvg-structural-selector-0, valibot-recursive-schema-0.
- Loaded into vLLM by `probe.py evaltrain` with `OFFSETS=<path to offsets.pt>`.
- `offsets.pt` sha256: `c79d36121a84baa60ab5d31068fe121016ec55bad5d1b70c10ca8702a4b7fad8` (stored in Git LFS).

| | Unmodified | Heads off | Trained |
|---|---|---|---|
| oxvg loop rate (16 x 600) | 62.5 % | 0 % | 37.5 % |
| valibot loop rate (16 x 600) | 50 % | 12.5 % | 6.25 % |
| Cost: size of the mean log-prob change on 8 clean contexts | 0 | 0.177 | 0.075 |

The loop rates rest on 16 samples from 2 prompts. Training log and evaluation rows: `tests/loops/train-run1/`.
