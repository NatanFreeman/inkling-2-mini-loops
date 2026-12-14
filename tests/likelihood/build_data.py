"""The likelihood study's documents (D37): real benchmark tasks with their gold solutions, rendered as Inkling sees
them, and which of their tokens are scored.

    python3 build_data.py <data dir> <out.pt> [max tokens a document]     (in the dev container: the served renderer)

Sources: SWE-bench Verified (500 tasks), SWE-bench Multilingual (300) and the rest of SWE-bench's test split (2,294,
less Verified's): each task's issue as the user's message and its gold patch, the change the project's own
developers merged (none of it written by Inkling), as the assistant's answer. Rendered by the served renderer
(`vllm.renderers.inkling_encoding.render_inkling2_messages`, D13: equal to TML's own renderer's in 65 of 65
conversations), reasoning effort at the served default. Scored: the tokens of the patch itself (not the turn's
framing tokens), each predicted from all before it. A document longer than the cap is left out (whole: never cut).
Each document is in half 0 or 1 by the parity of a hash of its id, fixed before any score is seen.
"""
import hashlib
import sys

import pyarrow.parquet as pq
import torch
from transformers import AutoTokenizer

from vllm.renderers.inkling import _HfBackedTmlTokenizer
from vllm.renderers.inkling_encoding import render_inkling2_messages

DATA, OUT = sys.argv[1], sys.argv[2]
CAP = int(sys.argv[3]) if len(sys.argv) > 3 else 4096


class Row:
    def __init__(self, d: dict) -> None:
        self.__dict__.update(d)


def rows(path: str) -> list[Row]:
    return [Row(d) for d in pq.read_table(path, columns=["instance_id", "repo", "problem_statement", "patch"]).to_pylist()]


def tasks():
    verified = rows(f"{DATA}/SWE-bench_Verified/data/test-00000-of-00001.parquet")
    seen = {r.instance_id for r in verified}
    yield from (("verified", r) for r in verified)
    yield from (("multilingual", r) for r in rows(f"{DATA}/SWE-bench_Multilingual/data/test-00000-of-00001.parquet"))
    full = rows(f"{DATA}/SWE-bench/data/test-00000-of-00001.parquet")
    yield from (("swebench", r) for r in full if r.instance_id not in seen)


def find(hay: list[int], needle: list[int], start: int) -> int:
    for i in range(start, len(hay) - len(needle) + 1):
        if hay[i:i + len(needle)] == needle:
            return i
    return -1


def main():
    tok = AutoTokenizer.from_pretrained("/models/Inkling-2-Mini")
    t = _HfBackedTmlTokenizer(tok, split_special_tokens=True)
    docs, skipped, unlocated = [], 0, 0
    for source, r in tasks():
        user = {"role": "user", "content": f"Resolve this issue in the repository {r.repo}.\n\n{r.problem_statement}\n\n"
                                            "Answer with the patch, as a unified diff."}
        answer = {"role": "assistant", "content": r.patch}
        prefix = render_inkling2_messages([user], t)
        full = render_inkling2_messages([user, answer], t)
        assert full[:len(prefix)] == prefix, r.instance_id
        if len(full) > CAP:
            skipped += 1
            continue
        content = t.encode_text(r.patch)
        at = find(full, content, len(prefix))
        if at < 0:
            unlocated += 1
            continue
        half = int(hashlib.sha256(r.instance_id.encode()).hexdigest(), 16) % 2
        docs.append({"id": r.instance_id, "source": source, "half": half, "ids": full, "start": at,
                     "end": at + len(content)})
    torch.save(docs, OUT)
    scored = sum(d["end"] - d["start"] for d in docs)
    total = sum(len(d["ids"]) for d in docs)
    by = {s: sum(1 for d in docs if d["source"] == s) for s in ("verified", "multilingual", "swebench")}
    print(f"{len(docs)} documents {by}, {scored:,} scored tokens of {total:,}; halves "
          f"{sum(d['end'] - d['start'] for d in docs if d['half'] == 0):,} / "
          f"{sum(d['end'] - d['start'] for d in docs if d['half'] == 1):,}; over {CAP} tokens: {skipped}; "
          f"patch not found as rendered: {unlocated}")


if __name__ == "__main__":
    main()
