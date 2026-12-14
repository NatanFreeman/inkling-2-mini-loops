# The server: Inkling-2-Mini on vLLM main, served exactly

`thinkingmachines/Inkling-2-Mini` (commit `c9d0283`), served on the official vLLM nightly image of main at `94e09ea83` (D67),
patched offline, for autonomous agents behind a KV-aware load balancer. It follows the method and server contract of an
earlier reference deployment (a patched vLLM server for another model, not public): the same hardware plans (an RTX
PRO 6000, a B200 with a 256 GiB CPU KV tier, an RTX 5090), the same `kv_scope` and `cache_salt` contract, the same
load-balancer statistics, TLS, and the same discipline: every decision written down with its reason, every claim
backed by a measurement or a read, each patch pinned to the bytes it changes.

The first requirement is numerical: the model runs **as Thinking Machines trained it**. Their vLLM code, which names
their training-side reference at every rounding decision, is the authority; transformers 5.24.1's port is the
independent check of the model's semantics; and the checkpoint's own `hf_quant_config.json` declares the experts'
quantized numerics. `docs/decisions.md` D6 and D10 say what "exact" means for a W4A4 model and how it is proven.

## What is here

| Path | What |
|---|---|
| [`docs/decisions.md`](decisions.md) | Every decision, each the only mode, with its reason (D1-D67), in the reference's form. |
| [`docs/reference-study-qwen38.md`](reference-study-qwen38.md) | The second reference (`qwen_38_agent_setup`): each of its decisions and the same question's answer for Inkling. |
| [`audit/weights-audit-c9d0283.json`](../audit/weights-audit-c9d0283.json) | The result of the checkpoint audit (D56). |
| [`docs/evidence.md`](evidence.md) | What each decision rests on: hashed, read, or measured, with dates and figures. |
| [`serve/`](../serve/) | The server: `inkling` (the operator's command), `image/Dockerfile` (offline build on the official image), `patches/` (the vLLM series and `SHA256SUMS` of every touched file before and after), `model/MODEL.sha256`, the statistics' schemas and the reference's model of EDK's reader. |
| [`tests/parity/`](../tests/parity/) | The numerics: teacher-forced per-layer, attention, MoE, vision and renderer comparisons against transformers 5.24.1 and `tml-renderers`; bit-exact quantizer, schedule, CUDA-graph, prefix-cache and CPU-tier checks. |
| [`tests/probe/`](../tests/probe/) | The live server: API, `kv_scope`, refused fields, load-balancer statistics, privacy, the CPU tier's statistics. |
| [`tests/perf/`](../tests/perf/) | Speeds of the served plan. |
| [`tests/vllm-series/`](../tests/vllm-series/) | vLLM's test files the series adds or changes (Inkling 2's upstream tests, the strict tool-call parser, kv_scope retention's simulation and mutants), exported from the workspace with the patches; run in the workspace against the patched tree. |
| [`tools/`](../tools/) | `export_patches.sh` (the workspace's commits to the series), the HP's dev tools. |

## The patches (on vLLM main at `94e09ea83`, D67)

| Patch | What it does |
|---|---|
| 04 vllm-serves-inkling-by-its-gpu | In the image, `vllm serve` alone is the Inkling server: it refuses arguments and content-leaking settings, chooses its plan by its GPU, checks the container, TLS and model, and gives vLLM the plan's settings (D15-D17). |
| 05 media-in-request-only | Images arrive as data URLs; any other URL is a 400 before anything is fetched (D18). |
| 06 kv-scope-required | `kv_scope` on every generation request; one request in flight per line of work (409); a salt of its own for an unsalted request; the engine knows a line by its SHA-256 (D19). |
| 07 load-balancer-stats | The statistics EDK reads, schemas 6, 7 and 8, at `/v1/load_balancer/stats`, `/load_balancer/stats` and `/load`, judged whole by the reference's model of EDK's reader (D20). |
| 08 load-balancer-stats-cpu-tier | The CPU tier in the statistics as its manager holds it (D20, D21). |
| 09 request-fields-served-or-refused | Fields that would change what the model is shown (a prompt cut to a length included), hold a request beyond its line, or bypass the cache are refused by name (D22). |
| 10 logs-and-answers-without-request-values | No log line and no answer repeats a model name the caller sent (D23). |
| 11 kv-scope-kind-and-parent | A request may state its line's kind and parent; the statistics name each listed line by them (D20). |
| 12 inkling-tool-calls-read-strictly | A finished tool call is exactly the renderer's object, complete, or a retryable GenerationError; a call cut by `max_tokens` ends `length` (D26). |
| 13 engine-live-keep-alive | SSE keep-alives every 5 s while the engine's last output is under 60 s old; the launcher passes the interval (D27). |
| 14 context-authority | P < W with output unset, an explicit allowance must fit, every context refusal carries `context_length` counts (D28). |
| 15 no-core-in-any-process | Every process of the image: dump filter 0, core limit 0, not dumpable, read back, or it stops (D29). |
| 16 watchdogs | A hung engine or a stalled API loop ends the server for its restart policy; the sampler starts with the server (D30). |
| 17 kv-scope-retention | A finished turn stays resumable to its last aligned position in all twelve KV groups (conv tails caught as they leave the table); a line's turns are one unit in the GPU's free queue, the context its next request supersedes reused first (D31). |
| 18 load-balancer-stats-lines-at-rest | The directory names a line by its kv_scope's SHA-256 (one entry per kv_scope), lists lines at rest with what they hold and resume, and counts cached blocks by their own hash (D32). |
| 19 answers-quote-no-input | A refused request's 400 repeats nothing it sent: fixed words, the field by this server's names, the value by type and size (D34). |
| 20 messages-thinking-only-when-asked | A Messages request that does not ask for thinking gets the answer alone, full or streamed (D33). |
| 21 request-bodies-and-media-work-bounded | A body over a whole window's worth (2.3 GB) is a 413 as it arrives; bodies in flight and media decoding are bounded, the excess a 503 (D35). |
| 22 failures-told-by-their-cause | Once serving, every traceback is types and frames, never a message; a failed step by counts (D39). |
| 23 answers-and-ids-of-the-servers-own | An unexpected exception's answer has no words; renderer errors quote nothing sent; ids are the server's (D39). |
| 24 served-routes | Only the served routes are mounted; elastic EP scaling and SageMaker's dispatcher are not (D40). |
| 25 grammars-read-and-compiled-in-helpers | A caller's grammar is read and compiled in killable helpers; the engine takes up the result (D41). |
| 26 reasoning-fields | OpenRouter's reasoning object; differing reasoning fields refused; hidden reasoning never constrains token 0 (D42). |
| 27 model-files-hashed-at-every-start | Every start hashes the 12 model files; after loading they must be the ones hashed (D43). |
| 28 grammar-refused-before-the-answer-begins | A refused grammar is the HTTP status of a streamed request too (D44). |
| 29 media-hashed-under-cache-salt | Media caches are per cache_salt (D45). |
| 30 json-structure-bounded | A body of more JSON objects and arrays than the window could hold is a 413 before parsing (D46). |
| 31 grammar-helpers-measured-by-resident-memory | Helpers held by resident memory; a failed compile is the server's 503 (D41). |
| 32 messages-as-tml-reads-them | Messages bodies converted as TML's own reader reads them: system blocks apart, tool results in the tool's turn, errors as tool errors (D47). |
| 33 runner-limits-checked-before-the-engine | Logit-bias, allowed-token and stop-id lists over the model runner's limits are a 400, not a dead engine (D48). |
| 34 pictures-read-as-tml-reads-them | Pictures read as TML's renderer reads them: its five formats, no EXIF turn, a JPEG without its end marker read, 16-bit grey by its high byte; refusals in fixed words (D49). |
| 35 picture-containers-bounded | A PNG of over 1,000,000 chunks, or a GIF of over 100,000 blocks or 65,535 comment bytes before its picture, refused before Pillow reads it (D50). |
| 36 rtx-5090-prefill-cap | On the RTX 5090 a prompt prefills 640 tokens a step beside other requests, so a short request is not held behind a long one (D51). |
| 37 callers-stops-end-a-turn-only-in-the-answer | A caller's stop ids and stop strings end a turn only in the visible answer, never in thinking or a tool call (D52). |
| 38 a-cut-answer-goes-on | `edk_resume` on Chat Completions: a load balancer's cut answer goes on under its id, checked against what the client has, else 422 `resume_mismatch` (D53). |
| 39 images-of-the-cards-whole-range | Images up to 4,096 pixels a side are served (vLLM main refused every image over 2,704 tokens); a larger side is a 400 in the server's words (D54). |
| 40 a-requests-memory-is-one-budget | Bodies, decoded pictures and processed pixels of all requests draw on one budget sized by the container; a misfit is the retryable 503 (D55). |
| 41 kv-cache-is-bfloat16-or-no-server | Inkling's attention refuses to load under any quantized KV cache type (D58). |
| 42 a-call-cut-by-its-length-ends-length | An answer cut inside a tool call by `max_tokens` or the window ends `length`, never a 500, on full responses, streams and Responses (D60). |
| 43 inkling2-text-is-encoded-by-tmls-tokenizer | Inkling-2's text is encoded by Thinking Machines' tokenizer (D66). |
| 44 cache-salt-from-a-shared-prefix | A salt `<salt>.<count>.<digest>` shares the KV of a published public prefix only; with no published pair, nothing is shared (ref patches 37, 74; D67). |
| 45 a-responses-tool-is-its-declaration-and-each-has-one-recipient | Two Responses tools that reach the model under one name are a 400; a call to an undeclared tool is the client's retry, never a call (ref patch 97; D67). |
| 46 one-compiled-grammar-for-a-requests-choices | A request's choices (n > 1) take its helper-compiled grammar up once, never shared between requests (ref patch 92; D67). |

## What is proven (2026-11-26, the HP's RTX 5090; `docs/evidence.md`)

- The weights are the maker's commit, every file hashed. The image's Python is main's at `94e09ea83`, every file hashed.
- **Numerics.** The served computation of each layer visit, given the engine's own inputs, is as close to
  transformers' fp32 graph and to its bf16 execution as those two are to each other, at all 48 visits (attention to
  bf16 rounding: 0.35-0.63 %; MoE, given identical inputs, 0.06-0.67 %, the router's top-8 identical); the head
  agrees with the fp32 oracle to 3.5e-6 nats. The activation quantizers match their specification bit for bit on
  41,031 rows. Chunked prefill and decode are as exact as one prefill at every position; log scaling past 8,192
  tokens is exact; CUDA graphs, prefix-cache resumption and the CPU tier each reproduce the verified path **bit for
  bit**. The vision path decodes pixels bit for bit and encodes within its bf16 floor. The prompt equals TML's own
  renderer's, token for token, in 65 of 65 conversations.
- **An agent's turn comes back from the cache.** On Chat Completions, Responses and Messages the next turn renders
  the previous one as it was generated, token for token, and resumes from the cache at exactly the last 64-token
  position the previous turn computed, its output included; resuming from decode-written KV is within the noise floor
  of a split prefill.
- **The server.** It builds offline and serves under the reference's hardening; the API, `kv_scope`, refusals and
  statistics checks pass (`./inkling check`: all checks passed); no log line holds a request's text.

## What is not done (open)

0. **Bit identity with the training run is not claimed** (D59): the training code is not public. What is shown is
   per operation, against two independent references and TML's own vLLM code, within the noise floor D6 defines. The
   change against vLLM main (`94e09ea83`) is 6,476 added lines.

1. **The B200 and the RTX PRO 6000 were never run** (no such GPU here): their plans are derived (D17), the SM100
   kernel library is compiled but not executed. The CPU tier is proven on the RTX 5090 with a 4 GiB tier.
2. **The CPU tier is not worked on** (the owner, D36: the GPU on the HP only): it resumes a finished turn only to
   its prompt's end, evicts least recently used by chunk (the reference's patch 18 not ported), and the statistics'
   CPU retained counts are 0. The GPU's retention and its statistics are served (patches 17, 18).
3. **Of the first reference's hardening, not ported**: the B200 hand-over image and image server. The shared prefix
   (patch 44) shares nothing until Inkling's public-prefix pair is derived and installed. `edk_resume` is served on
   Chat Completions only, and refuses an answer held to a grammar (D53).
4. **Speed**: decode on the RTX 5090 is 178 tokens/s for one stream and 825 for eight, with a dip between (D24).
5. **Judging the forks by likelihood (D37)** and **one published benchmark on the served stack (D38)**: planned by
   the owner, in progress.

## Building and running

On a host with Docker, the NVIDIA runtime and the official image
`vllm/vllm-openai:nightly-94e09ea83c2bc6fcdf169fe80694dfb9b97f14c1`:

    cd serve
    ./inkling verify      # the model's files against model/MODEL.sha256
    ./inkling build       # offline, tagged by the digest of serve/'s inputs
    ./inkling start       # by the plan the GPU calls for; INKLING_* settings in the script's header
    ./inkling check       # the live checks

A change to the server is made as a commit on the workspace's `series-main` branch (main at `94e09ea83` and the patches), exported
with `tools/export_patches.sh`, and recorded in `docs/decisions.md` with its evidence.
