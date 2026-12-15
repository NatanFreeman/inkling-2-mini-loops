# Evidence

What each decision rests on, each item dated and said how it was established (read, hashed, measured). A later
release is not validated by an earlier entry.

## 2026-11-26

### The weights are the maker's commit (D1) - hashed
`hf download thinkingmachines/Inkling-2-Mini --revision c9d028302cd0f035fdf8e7e91f089a4ce94d2195` on the HP. Every
file's SHA-256 (`serve/model/MODEL.sha256`) was compared with the Hub's tree API at that commit: the four LFS files
(`model-00001-of-00001.safetensors` 19,526,019,168 bytes, `mtp.safetensors`, `tokenizer.json`,
`tiktoken/tokenizer.model`) by their LFS SHA-256, and the nine small files by their git blob id (`git hash-object`).
All 13 matched.

### The workspace's base is the image's code (D2) - hashed
`vllm/vllm-openai:v0.34.0` (pulled 2026-11-26, 36,285,785,399 bytes): every regular file under
`/usr/local/lib/python3.12/dist-packages/vllm` except `.pyc`, `.so`, `third_party/` and `vllm_flash_attn/` was hashed
as a git blob and joined with `git ls-tree -r v0.34.0 vllm`: 4,002 files in common, 0 differing. The image's extras are
`_version.py`, `vllm-rs`, the compiled `.so` libraries and the build-generated `third_party/` trees; the tag's extras
are 25 `third_party` sources the build replaces. Image versions: torch 2.14.0+cu130, CUDA 13.0 `nvcc` at
`/usr/local/cuda/bin/nvcc`, flashinfer 0.7.3, triton 3.8.0, transformers 5.22.2, xgrammar 0.2.8,
nvidia-cutlass-dsl 4.8.0, Ubuntu 24.04.3.

### Inkling 2 is not in v0.34.0; it is on main (D3) - read
`v0.34.0`'s registry has `InklingForCausalLM`/`InklingForConditionalGeneration` (Inkling 1) and no
`Inkling2LoopForConditionalGeneration`; vLLM main (2026-11-25, `ed686ccec`) registers it from `vllm/models/inkling2`.
`git log v0.34.0..origin/main -- vllm/models/inkling2 csrc/inkling2` lists the six commits of D3. Cherry-picked onto
`v0.34.0`: only `abb8194dc` conflicted, in `rust/src/chat/src/error.rs` and `rust/src/chat/src/renderer/inkling/mod.rs`.

### The model loads and answers on the RTX 5090 (D3, D8) - run
`tests/dev/smoke.py`, eager, `max_model_len` 8,192, `max_num_batched_tokens` 2,048, `gpu_memory_utilization` 0.9:
weights 17.68 GiB loaded in 11.7 s; 9.92 GiB available for KV, reported as 16,124 tokens; greedy answer to "What is
84 * 3 / 2? Answer briefly." at reasoning effort low: reasoning "The user asks: 84 * 3 / 2. Compute: 84*3 = 252.
252/2 = 126. ..." then the answer "126", ending in token 200006 (`<|content_model_end_sampling|>`). At the default
`max_num_batched_tokens` (8,192) the engine refused to start: the conv states hold a row per in-flight token in each
of the 48 layer visits, and 7.52 GiB of KV would be needed for one 8,192-token request.

### TML's vLLM code names its reference at its rounding decisions (D6) - read
In the cherry-picked tree: `ops/moe.py:23` ("the summation order of the reference renormalization kernel, so routing
weights match bitwise"), `ops/linear.py:4` ("reference `linear` with fp32 accumulation in ordered 1024-wide K
groups"), `sconv.py:101`, `vision.py:236` ("Same max_seqlen as the reference FA4 launch"), `ops/loop.py:7,129`
("unfused as the reference"; "The blend is unfused (no FMA), as the reference"), `ops/sconv.py:380` ("Residual update
in the reference order"), `ops/attention.py:407` ("tml_fa4 utils.ex2_emulation_2: degree-3 polynomial on the
fraction"), `ops/norm.py:16` ("Non-FTZ rsqrt.approx, as emitted by CuTe's cute.math.rsqrt"); `CMakeLists.txt`:
"The mixes and norms of its kernels must not contract into FMAs" (`--fmad=false`). Transformers 5.24.1
`conversion_mapping.py`: "Temporary: the original Inkling2Loop checkpoints store NVFP4 and MXFP8 experts. They are
dequantized on load".

### The served forward is Thinking Machines' computation within its own noise floor (D6, D10) - measured
Prompt: 2,048 tokens of a rendered chat (system + user log, reasoning effort high), `ids2048.pt`. vLLM: the
workspace, eager, one prefill, prefix caching off. References (`tests/parity/`): transformers 5.24.1's
`Inkling2LoopForCausalLM` with the checkpoint's weights (every key used, every parameter set) and the experts replaced
by `QATExperts`, which compute the checkpoint's declared quantization (`qat.py`); "oracle" = that model in fp32 with
TF32 off and exact functions, "bf16" = transformers' own bf16 execution. Metric: relative L2 error per layer visit.

- **Free-running, all three are mutually as far apart** (`compare.py`): at layer 0, oracle-bf16 3.4 %, vLLM-bf16
  3.2 %, vLLM-oracle 3.2 %; by the last visit 50-65 % each; logits KL 1.0-1.4 nats, argmax agreement 76-78 %. NVFP4
  activation quantization turns any difference before an expert (one bf16 ulp) into flipped e2m1 codes, so the
  forward is chaotic and a free-running comparison cannot tell a correct implementation from a wrong one below ~50 %.
- **Teacher-forced per layer** (`ref_capture.py <ids> <out> <mode> <vllm.pt>`: each reference layer visit gets vLLM's
  own inputs for that visit and passes vLLM's output on): vLLM-oracle 1.3-5.4 % per visit, vLLM-bf16 1.0-5.8 %,
  and the two references against each other (same inputs) 1.6-3.4 %: vLLM is as close to each reference as they are to
  each other at every one of the 48 visits. MXFP8 layers (20-23) 1.0-2.2 %. Head on vLLM's final state: KL
  3.5e-6 nats against the oracle, argmax agreement 100 % (80 positions).
- **Attention alone, teacher-forced** (`ref_attn.py`: the reference attention module on vLLM's normalized q/k/v
  inputs): vLLM-oracle 0.35-0.63 % per visit (27-42 % of elements bf16-equal), vLLM-bf16 0.46-1.40 % (transformers'
  eager attention rounds QK^T to bf16 before the softmax). About eight bf16 roundings in the pipeline predict
  sqrt(8) x 0.11 % ~ 0.3 %: the attention is right to its rounding. Covered: q/k/v projections, L2 clips and scales,
  static and dynamic short convs, the relative position bias over its whole 1,024-token extent, the sliding window
  (the prompt is twice its length), sinks, the output gate, `wo_ud`. Not covered at 2,048 tokens: log scaling
  (positions from 8,192).
- **MoE alone, teacher-forced** (`ref_moe.py`: the reference router and `QATExperts` on vLLM's own bf16 MoE input):
  the router's top-8 set equals vLLM's for 100 % of tokens in 47 visits and 99.95 % in one (a near tie); outputs
  0.27-0.67 % (NVFP4 layers, 92-95 % of elements bf16-equal) and 0.06-0.07 % (MXFP8 layers 21-23, 96-97 %). With
  exact sigmoid/tanh instead of torch's fp32 ones: 4.605e-3 mean against 4.604e-3, no difference. With the routing
  weight applied after the down projection, as transformers orders it: 2.45 % mean, 7-10 % of elements equal: vLLM
  applies it before (TML's `swiglu_quantize`), and the two orders are measurably different computations.
- **Activation quantizers bit for bit** (`test_quantizers.py`): vLLM's `nvfp4_quantize` and `mxfp8_quantize` against
  the specification in `qat.py` (written from the checkpoint's declaration and the formats, e2m1 rounding derived
  from the grid) on 41,031 rows (the MoE inputs of 20 visits plus adversarial rows: every e2m1 midpoint at 5 scales
  down to 1e-30, zeros, a 1e4 outlier among 1e-3s, 64 rows spanning 1e-8..1e8): 0 rows differ in codes, scales or
  amax. The same rule evaluated in the fouroversix library's PyTorch order chooses the other block scale in 1,452 of
  5,908,464 blocks (2.5e-4): "fouroversix_mae" itself is ambiguous at that level, and TML's order is the one served.
- **Schedules compute one function, teacher-forced per position** (`vllm_capture.py` stitches every forward of one
  request into full-sequence tensors; `compare_positions.py`): the prompt prefilled in eight 256-token chunks
  (`MNBT=256`) against the oracle given vLLM's inputs: positions that begin a chunk 2.24e-2 mean error over the
  visits, offsets 1-3 2.45e-2, the rest 2.48e-2, as in one prefill (2.48e-2): the conv and KV states are handed from
  forward to forward exactly. 32 decode steps after one prefill: decode positions 2.55e-2 (max 2.94e-2), the prompt's
  2.48e-2: the decode kernels compute what the prefill kernels compute.
- **Free-running, the schedule moves the outputs as much as the references differ** (`consistency.py`, against one
  prefill of the same 2,096 tokens): decode, the chosen tokens' logprobs differ by 0.44 nat mean (max 15.6), top-1
  agreement 94 %; prefill in 256-token chunks, 1.02 nat mean over all positions; batched with three other requests,
  the greedy decode departs at step 2. Chunking changes only where a computation is split and summed, so this is the
  model's own sensitivity to accumulation order, compounded through 48 W4A4 visits, the same magnitude as the two
  references' 1.0-1.4 nats. No serving engine can be schedule-invariant without batch-invariant kernels; this one is
  correct at each step (above), not identical across schedules.
- **Long context and log scaling** (12,288-token prompt, prefilled in 2,048-token chunks; `ref_attn.py` with
  `BLOCKED=1`, the query-blocked transcription of transformers' attention in `ref_attn_blocked.py`, which equals the
  module bit for bit in fp32 on all 48 visits at 2,048 tokens): the 8 global-layer visits 0.33-0.49 % from the oracle,
  positions >= 8,192 (log-scaled q and relative states) and < 8,192 alike (e.g. layer 11 pass 0: 4.78e-3 / 4.77e-3).
- **Attention at agent length** (`long_context.sh`, 2026-11-30, image `10786b667e8ef63e`): one 90,112-token prompt
  prefilled in 2,048-token chunks as served; the 8 global visits (layers 5, 11 and 17 on each pass, 23) against the
  reference in its bf16 mode (query blocks of 64; the reference model held on the CPU, each visit's attention alone on
  the GPU): relL2 0.66-1.06 % (worst layer 11 pass 0), and flat by position: the mean error of [65536, 90112) is at or
  below that of [0, 8192) on 7 of 8 visits (layer 17 pass 2: 0.82 % / 0.79 %). Length adds no error up to 90,112.
  The bf16 reference itself rounds, so these are above the 12,288-token fp32-oracle figures; the claim is the flat profile.
- **The served configuration is the verified one, bit for bit** (`served_paths.py`): greedy decode of 48 tokens
  with CUDA graphs (the served mode) and eagerly: the same tokens and all 48 steps' top-20 logprobs bitwise equal.
  Prefix caching: the first 1,536 tokens alone, then the 2,048-token prompt resumes from the cache at 1,472 tokens
  (per group, `debug_hit.py`: full attention 1,536, the conv-state windows (4 tokens, 16-token blocks) and the
  1,024-token windows 1,472: the hit stops a block before the prefix's end); 24 decoded tokens against a fresh engine
  whose prefill is split at 1,472 (`max_num_batched_tokens` 1,472): the same tokens, all 24 steps' top-20 logprobs
  bitwise equal. A request asking for prompt logprobs bypasses the cache (vLLM computes every prompt position for
  it), which the first version of this test met as `num_cached_tokens` 0 [HARNESS].
- **Vision** (`vision_images.py`, `vision_capture.py`, `vision_ref.py`): five images sent as data URLs through
  `LLM.chat` (a 517x391 and a 1280x960 JPEG, an RGBA PNG with graded alpha, a palette PNG with a transparent index, a
  161-row greyscale PNG). vLLM's decoded pixels equal transformers' processor's bit for bit for all five (the
  checkerboard composite included); the grids match. Encoder output (130, 40, 6, 12, 768 tokens) against
  transformers' `Inkling2VisionModel` in fp32 on TML's input pipeline (CLIP-normalized, rounded to bf16, mapped to
  [-1, 1], as `_gather_patches_kernel` does): 1.9-4.2 % relative, minimum per-token cosine 0.980; transformers' own
  bf16 tower against the same oracle: 2.1-4.6 %, 0.978: vLLM is within the tower's bf16 floor, a little closer to the
  oracle than transformers' bf16. The input pipeline itself (TML's bf16 CLIP round trip against transformers'
  direct `2x/255 - 1`) moves the embeddings by 0.8-1.6 %: a property of TML's training data the port does not carry,
  served as TML's code has it (D6).
- **The prompt is TML's, token for token** (`test_renderer.py`): vLLM's `render_inkling2_messages` against
  `tml-renderers` 0.5.0 `renderers.Inkling2(effort=...)`, TML's TMLv0 renderer ("for training and inference"), on 13
  OpenAI-format conversations (one turn, system, multi-turn, reasoning sent back, text parts, special-token spellings
  in user text, Unicode with a NUL, two tools declared, a tool round trip with reasoning, two parallel calls, text
  beside a call, system plus tools, an 81x40 image) at efforts 0, 0.2, 0.7, 0.9 and 0.99: 65 of 65 renders
  identical, the image as its marker and 6 tokens (vLLM's renderer and processor; TML's image span).

### The image and the server, live on the HP (D15-D19) - run
`tools/serve_build.sh` builds `inkling-2-mini-vllm:<16 hex of the inputs' SHA-256>` with `docker build --network none`
on `vllm/vllm-openai:v0.34.0@sha256:20fdb089...`: the series applies with every touched file checked before and
after (69 files at patch 06), tml_fa4 `2133206` replaces the release's, `_inkling2_C.abi3.so` compiles for SM100/SM103
with the image's nvcc (loads, registers `torch.ops._C.inkling2_conv_mix`; not run: no SM100 here). `tools/serve_start.sh`
runs it as the reference runs Muse (read-only root, tmpfs `/tmp` and `/cache`, `--cap-drop ALL`, no-new-privileges,
no core, 24 GiB, 2 GiB shm, TLS, 127.0.0.1:8100): healthy in 110 s; plan rtx-5090; 9.97 GiB of KV, 169,246 tokens,
1.29x of a 131,072-token window. With 2,048-token steps the engine refused to start (7.81 GiB needed for one full
window, 7.31 GiB available); at 0.95 of the GPU the plan's own check refused it beside the 1,445 MiB another
user's process holds.
`tests/probe/api_probe.py` (over TLS, every request with its own kv_scope): 10 of 10 - an answer with its reasoning
apart (17*23 = 391), usage, a tool call parsed (`get_weather {"city":"Paris"}`, finish_reason `tool_calls`), its
result read back ("Paris is 18°C with light rain."), a streamed answer with usage and `[DONE]`, a PNG read from a
data URL ("red blue"), an image URL refused 400 (before patch 05: the server connected to the URL's host and answered
500 naming it), Responses and Messages answers. `tests/probe/kv_scope_probe.py`: 5 of 5 - no kv_scope 400, a second
request on a busy line 409 (the message does not contain the ID), the same ID under another salt 200, a differing
session_id 400, an empty salt 200.
- **The statistics are read as EDK reads them** (`tests/probe/lb_stats_probe.py`, the reference's
  `lb_stats_reader.Judge` with its schema files): schemas 6 (default and asked), 7 and 8 at each of the three paths,
  three reads each: every read accepted (schema, invariants, model `inkling-2-mini`, sequence, form), 3-5 ms a read;
  `?schema_version=` 5, 07, empty and given twice: 400. Idle server's geometry: 1 full-attention group (64-token
  blocks), 5 sliding-window groups (cap 18), 6 conv-state groups (cap 3); 2,156 blocks a 131,072-token line, 3,967
  usable blocks: capacity by length 1,024 tokens 34 lines, 8,192 tokens 16, 131,072 tokens 1.

### The CPU tier with Inkling's groups (D21) - run
`tests/parity/cpu_tier.py` on the RTX 5090, vLLM's native offloading with a 4 GiB tier: the first 1,536 tokens alone,
the GPU's prefix cache emptied (`reset_prefix_cache(reset_connector=False)`), then the whole 2,048-token prompt: it
resumed at 1,472 tokens from the tier; 24 decoded tokens against a fresh engine split at 1,472: the same tokens and
all 24 steps' top-20 logprobs bitwise equal. `debug_tier.py`: twelve groups as the GPU's (6 conv-state, 16-token
chunks; 5 window, 64-token; 1 full-attention, 64-token), 2,048 chunks of 2 MiB; a 1,536-token prompt took 110 chunks
(24 full-attention, 5 x 16 of the windows, 6 of the conv states). `tests/probe/tier_stats.sh`: a server with a 4 GiB
tier: every statistics read accepted by the reader model before and after traffic (16 of 16 twice); after a
~5,000-token request, 173 chunks cached, `capacity_tokens` 131,072.
- **Refused fields** (`tests/probe/fields_probe.py`): `chat_template`, `chat_template_kwargs` beyond
  `reasoning_effort`, `continue_final_message`, `prompt_logprobs`, `priority`, `kv_transfer_params`,
  `previous_response_id`, `background`: each 400 naming the field, none quoting the value sent; `reasoning_effort`
  through `chat_template_kwargs` served (9 of 9). Before the check ran first, `previous_response_id` was a 404 that
  quoted the caller's value. With it: the API probe 10/10, kv_scope 5/5, statistics 16/16 on the same image.
- **No conversation in the log** (`tests/probe/privacy_probe.sh`): eleven requests carrying one random secret
  (answers 200 200 400 400 404 400 400 400 400 200 400), then `docker logs inkling | grep -c <secret>`: 0. Before
  patch 10: 1 (the unknown model's name, logged at ERROR by `serving.py:284`, and quoted in its 404).
- **Lines' kinds** (`lb_stats_probe.py`, `kinds_while_running`): an agent and its subagent running together: the
  directory lists them as `agent` and `subagent`, the subagent with its parent's digest; the reader accepts the
  document; a subagent stated without a parent: 400. `./inkling check` on image `7aa046143322a401`: all checks passed
  (API 10/10, kv_scope 5/5, fields 9/9, statistics 17/17).

### Speeds of the RTX 5090 plan (D24) - measured
`tests/perf/bench.py` against the served image (CUDA graphs at 1, 2, 4, 8, 16 tokens; FULL_AND_PIECEWISE): one
stream 178.3 tokens/s; prefill of 20,632 tokens 2.95 s to the first token (6,995 tokens/s); total decode at 2-8
concurrent streams 296.9, 206.2, 286.8, 330.9, 395.7, (7 not run), 824.9 tokens/s; an earlier run 1: 174.0, 4: 201.1,
8: 838.6. The verify of the model's 12 files against the manifest: 6 s with the files in the page cache.
- **Tool calls read strictly** (D26): `tests/parser/engine/test_inkling.py` in the image (pytest 9.2, tblib and
  pytest-asyncio added for the run): 122 passed (upstream's 113 with its six lenient-policy cases rewritten to the
  strict policy, 11 strict cases added: no args, args a list or a string, cut short, trailing text, no name, an empty
  or non-string name, another key, not an object; each a GenerationError whose message does not hold the payload).
  Live (`api_probe.py`, 11 of 11): a tool request at `max_tokens` 4, 6, ..., 20: no answer carried a call whose
  arguments are not a JSON object, none was a 500.
- **Keep-alives over a long prefill** (`tests/probe/keepalive_probe.py`, D27): a 94,219-token prompt streamed: the
  first token after 19.3 s, three keep-alive comments before it, the longest silence 5.1 s. `./inkling check` (now
  with this probe) on image `55e7d69ab5ba93c2`: all checks passed.
- **Context authority** (`tests/probe/context_probe.py`, D28): a prompt built by `/tokenize` to exactly 131,072
  tokens, output unset: 400, `context_length` {prompt_tokens 131072, window 131072, requested_output_tokens null,
  count_is_exact true}; 200 words more: 400 with 131,272; 130,672 tokens with `max_tokens` 1,000: 400 with 1000.
- **No core, and the watchdog** (D29, D30), image `f6f2d99e8a146cd6`: every process in the container: core limit
  0/0, `coredump_filter` 00000000. The engine core frozen (`kill -STOP` of `VLLM::EngineCore`): the server logged
  "watchdog: the engine has not answered a liveness question in 300 s" and ended at 330 s; Docker started it again;
  healthy at 420 s.

### An agent's turn resumed from the cache (D31) - measured
- **The renderer writes a turn back as it was generated** (`tests/parity/chat_turn1_ids.py` then
  `tests/parity/debug_turn_tokens.py`): a chat turn served with `return_token_ids`, rendered again as the next turn's
  history: a thinking answer (3,328 + 181 tokens) and a tool call (3,414 + 81): the served prompt equals the local
  render, and the next turn's rendered head equals the served prompt and generated IDs, token for token, to the last.
  Messages (`tests/parity/messages_turn1.py`, `debug_messages_render.py`): its conversion renders turn 1 (3,328) and
  turn 2 (3,658) exactly as the chat API renders them; `count_tokens` of turn 2 equals its served prompt (3,493 of
  3,493 = input 37 + cache creation 192 + cache read 3,264 before patch 17).
- **Before patch 17, image `f6f2d99e8a146cd6` (patches 01-16)** (`tests/parity/debug_decode_reuse.py`: turn 1 by chat,
  then completions of its prompt and output IDs cut at several lengths plus 200 new tokens, one salt): no block turn 1
  wrote while decoding was ever reused, and a block-aligned prompt's last block was not either: 3,328 + 181 -> a
  3,509-token resend hit 3,456 only through the previous probe requests' own prefills; 3,337 + 1,500 -> 3,584 of 4,836
  reusable. Cause, read: `SingleTypeKVCacheManager.cache_blocks` masks sliding-window blocks to the replay boundary
  (`num_prompt_tokens - 1`) under `prefix_cache_retention_interval` 0. `tests/probe/turns_probe.py`: chat 3,392 of
  3,456, Responses 3,328 of 3,456, Messages 3,264 of 3,392.
- **Patch 17, simulated** (`tests/v1/core/test_kv_scope_retention.py` in the workspace, vLLM 0.34.0's
  `KVCacheManager` with Inkling's geometry: full attention 64-token blocks, 1,024-token windows in 64-token blocks,
  4-token conv windows in 16-token blocks, two of each window kind; requests driven as the scheduler drives them, every
  block's written positions tracked by a rolling hash of the prefix through each token): 40 turn shapes (block-aligned
  prompts, outputs ending -1, 0, +1, +3, +4, +63 tokens from a boundary): the next turn hits exactly
  `floor((P + G - 1) / 64) * 64`, stock vLLM never past `floor((P - 1) / 64) * 64`; every served block holds, at every
  position, the KV of the new request's own prefix, and each group serves its whole window; 80 interleaved turns of 12
  lines in a 1,500-block pool: every hit correct, the pool whole after; after one turn every retained window block is
  reachable and every other hashed window block is ahead of all retained blocks in the queue. 81 passed. Mutants
  (`kv_scope_retention_mutants.py`): wrong block hash, unaligned window, released windows not hashed, a stale tail taken
  as final, final window not hashed: 5 of 5 killed. vLLM's own `test_prefix_caching.py`,
  `test_single_type_kv_cache_manager.py`, `test_kv_cache_utils.py`: the same 46 failures with and without the patch
  (hisparse, NIXL and DCP cases this environment cannot run); one more failed with the first version
  (`test_hybrid_local_kv_retention_interval_survives_recycling`: vLLM's periodic checkpoints were demoted as dead), fixed
  by counting them as the request's own windows. `test_scheduler.py`: 22 passed, 281 failed alike with and without
  (its fixture asks for 2 GPUs).
- **Patch 17, live** (image `7fe6c046b7dee2a1`): `debug_decode_reuse.py`: the whole of turn 1 resent with new
  tokens hits 3,456 of 3,508 computed and 4,800 of 4,836 (exactly the aligned position); a cut inside turn 1's output
  hits only up to the previous boundary a window was kept at, as designed. `turns_probe.py`, now requiring the exact
  position: chat 3,456 of 3,456, Responses 3,456 of 3,456, Messages 3,456 of 3,456 (count_tokens equal), 3 of 3.
- **What resuming from decode-written KV does to the numbers** (`tests/parity/decode_kv_reuse.py`, 8 conversations,
  turn 1 of 300-928 sampled tokens, then the next turn by completions, greedy 32 tokens with top-20 logprobs): A
  resumed from turn 1's cache (hit exact in 8 of 8), B computed whole, B' computed whole again, C resumed at the same
  position from turn 1 prefilled. B and B' are identical bit for bit (8 of 8). First token: A vs B KL (renormalised
  top 20) at most 3.4e-8, A vs C 5.9e-8, C vs B 3.8e-8; the largest |logprob| change among shared top-20 tokens (the
  tail: the top tokens agree to the KL above) 5.4, 6.6 and 3.8 nats; greedy 32 tokens identical in 1, 1 and 3 of 8 (the
  W4A4 forward is chaotic, D10: any change of schedule makes greedy text part ways within tens of tokens, splitting a
  prefill as much as resuming from decode). So the KV a turn wrote while decoding is, for its next turn, within the
  noise floor of the prefill-split schedule vLLM already serves at every prompt-end hit.

### The statistics name lines as EDK looks them up, and count what is cached (D32) - run
- **Before patch 18**, image `47584c353f1e862d` (patches 01-17), `tests/probe/lb_stats_probe.py` with its new checks:
  a subagent's `parent` was not the SHA-256 of its parent's kv_scope; after a turn under kv_scope `rest-...` finished,
  no entry under that kv_scope's SHA-256, nothing `retained_gpu`, `blocks` {in_use 0, retained 0, other_cached 14,
  empty 4,297} after the whole check run (thousands of free blocks hold hashes). 16 of 18. The reader model accepted
  every document (`lb_stats_reader.py` checks a key's form, not what it names).
- **Patch 18**, image `d2516ec748784ab0`: `./inkling check`: all checks passed (statistics 18 of 18, turns 3 of 3).
  The finished line: `retained_gpu`, 160 blocks, 3,712 tokens retained, 3,712 resumable = its turn's last aligned
  position; one kv_scope under two salts: one entry, the line with more KV, the other in `unlisted.retained_gpu`,
  `directory_truncated` true; the subagent's `parent` is SHA-256(`k-root`), the agent listed under it; `blocks`
  {in_use 0, retained 3,113, other_cached 0, empty 1,198}. EDK's reader model accepts each document, schemas 6, 7, 8.

### Messages thinking only when asked, and answers that repeat no input (D33, D34) - run
- **Before** (image `d2516ec748784ab0`, patches 01-18), `tests/probe/answers_probe.py`, a marker placed in each refused
  field: the 400 repeated it for `max_tokens` a string (chat and Messages), a `logit_bias` key, `temperature` a
  string, and content parts that are strings (pydantic's text, `input_value='zq7-private-ma...`); a Messages request
  without `thinking` answered `['thinking', 'text']`, streamed `thinking_delta` events.
- **After** (image `77aa82c38d2c3542`, patches 01-20): `./inkling check`: all checks passed, `answers_probe` 11 of 11:
  every 400 holds no marker (`body.logit_bias.<key>`, `'input': '<str of 18 characters>'`); Messages without
  `thinking`: `['text']`, 14 input tokens (the effort line `Thinking effort level: 0`, 2 tokens shorter than 0.9's), 73
  output tokens (reasoning included); streamed: one `text` block, `text_delta` only; with thinking enabled:
  `['thinking', 'text']`.
- **vLLM's own tests** (`tests/entrypoints/serve/exception_handling`, `tests/entrypoints/anthropic`,
  `tests/renderers/test_inkling.py`, `tests/v1/structured_output`): with and without patches 19-20, the same 21
  failures and 89 errors this environment cannot run (offline Hub, GPU-only); the tests that encoded the old policy
  (input echoed, absent thinking left untouched, the regex pattern in the timeout, an unsalted request's salt None)
  rewritten to the new one, with new cases for a caller's key and a parser's reason.

### Request bodies and media work bounded (D35) - run
- **Inkling's numbers, read**: `tiktoken/tokenizer.model`, every line decoded: 200,058 tokens, the longest 46 bytes
  (a Tamil word). `vllm/models/inkling2/processing.py`: an image is padded to a 40-pixel grid, one token a cell, never
  resized: a window's images hold at most 131,072 x 1,600 = 209,715,200 pixels.
- **Unit** (`tests/vllm-series/entrypoints/serve/test_request_bounds.py`, 10 passed): a body within the bound read
  whole; a declared length over it 413 with no byte read; an undeclared one 413 at the first chunk past it; bodies in
  flight past the budget 503, their bytes given back; a 512 x 512 noise PNG (RGBA, and 16-bit) within its allowance a
  pixel, as base64 too; the gate: 2 through, 1 waiting, the next `QueueOverflowError`, a cancelled waiter's place
  given back; what carries media (any part not plain text, an unknown type included). vLLM's `tests/renderers`: the
  same 47 failures and 164 errors with and without the patch (offline Hub, GPU-only).
- **Live** (`tests/probe/bounds_probe.py`): the release image (patches 01-20, `77aa82c38d2c3542`) held a connection
  whose header declared 2,309,139,116 bytes until the probe's 120 s timeout. Image `12720911eddb1fb5` (patches 01-21):
  413 in 0.00 s; a chunked body of 8 MiB chunks with no length: 413 once past the bound (2,348,810,240 bytes sent,
  1.6 s); the next request 200; the container at 5.4 GiB of 24 after (3.7 before: the read bytes are freed, the
  process keeps its heap). `./inkling check` with `bounds_probe`: all checks passed.

### TML's announcement against the checkpoint and vLLM main (D6, D37) - read
Settled in the owner's thread "Our vLLM Patches: Problems and Fixes" (2026-11-26). TML's training code is not public
and there is no paper. TML's own announcement (https://thinkingmachines.ai/news/inkling-2-mini/) was checked claim by
claim against `config.json`, `hf_quant_config.json` and vLLM main's `vllm/models/inkling2/`; every claim matches.
Among them: 6 + 3 x 12 + 6 layer visits; every loop pass restarts from the prelude's output; messages only in passes
2 and 3; four rank-64 gates (attention, k, v, MLP); 5 sliding-window layers and 1 full-attention layer per block;
expert selection by sigmoid plus bias, renormalised, scaled by 8; NVFP4 experts with activation quantization in
layers 0-19 and MXFP8 experts in layers 20-23 with attention in bf16 there (the post's "last four layers MXFP8" is
looser than the checkpoint, which quantizes only those layers' experts). The posts say nothing of log scaling, the
softcaps, the L2 clips or vision: for those TML's vLLM code stays the only authority (D6).

### The CPU tier resumes a turn only to its prompt (D36) - measured
`tests/parity/cpu_tier_turns.py` (its first form; dev container, 4 GiB native tier, prefix caching, patches 01-21):
turn 1, its stores let finish, the GPU's prefix cache emptied with the tier kept, then turn 1's prompt and output and
40 new tokens. The tier's hit, against the prompt's and the turn's last aligned positions: 1,000 + 300: 960 (960,
1,280); 1,500 + 129: 1,472 (1,472, 1,600); 2,048 + 700: 1,984 (1,984, 2,688); 1,234 + 64: 1,216 (1,216, 1,280). The
connector stores sliding-window chunks only at the replay boundary at `prefix_cache_retention_interval` 0, and a
short-convolution group's boundary block has left the request's table by the time it finishes. Not pursued (D36).

### Failures, routes, grammars, model files, media and JSON shape (D39-D46) - run, 2026-11-26
Images: patches 01-28 `73098401b1147602`, 01-30 `f68946620e313784`, 01-31 `b05474353d351a48` (final). Every probe below ran
against the live server on the HP's RTX 5090; `./inkling check` passed on each image.
- **Leaks** (`tests/probe/leak_probe.py`, D39): 21 failing requests, each with its own marker (bad regex, schema, grammar,
  tool schema and name, tool arguments, role, image data, MIME, part and item types, `include`, Messages blocks, token ids,
  `/tokenize`, model name, `X-Request-Id`). Release image of patches 01-21: 18 of 21 (the role echoed on chat and
  `/tokenize`; the header returned as the response id). Patches 01-31: 21 of 21; no log line held a marker.
- **Routes** (D40): before, `POST /scale_elastic_ep` 400 (mounted), `/is_scaling_elastic_ep` 200, `/invocations` 400;
  after, only the listed routes.
- **Grammars** (`tests/probe/grammar_probe.py`, D41, D44): release image of patches 01-21: a JSON schema nested 24 deep
  (a 335 MB body) killed the container (OOM, exit 137); nested 16 deep took 180 s (engine +800 MB, API +500 MB).
  Image `b05474353d351a48`: 10 of 10 with a plain request beside each answered in 0.1 s and one after each answered 200:
  a streamed bad regex 400; nested quantifiers 200 in 0.7 s; a 20,000-way alternation 200 in 0.9 s; counted repetition
  200 in 0.3 s; a 100,000-value enum 200 in 9.9 s (compiled by the engine: its artifact is over 64 MiB); the 335 MB body
  413 in 0.7 s (D46); a pattern of nested quantifiers 200; `minLength` 50,000 200; 3,000 EBNF rules 200 in 0.2 s; 200
  strict tools 400 (600,237 prompt tokens, over the window). The container's memory peaked at 7.7 of 24 GiB.
  Measured beside it (dev container, Inkling's tokenizer): the enum compiles in 5.5 s at a 1.1 GB peak (229 MiB, 553 MB
  serialized); 3,000 EBNF rules 0.1 s (18 MiB, 707 MB serialized); under a 6 GiB address-space limit the first fails
  `std::bad_alloc` and the second "Resource temporarily unavailable", so the helpers are held by resident memory.
  Unit (`tests/vllm-series/v1/structured_output/test_grammar_helpers.py`): the helper's Lark check is the engine's; its
  tokenizer descriptions are the engine's byte for byte; a grammar compiled in a helper and taken up by the engine
  serializes as the engine's own for JSON, JSON object, regex, EBNF, Lark and structural tags, with and without
  whitespace; a read past its deadline is ended and the pool goes on; the compiled grammar crosses vLLM's msgpack.
- **Model files** (D43): every start: "all 12 files of /model (18.8 GiB) match the pinned files"; the first start found
  the maker's `.eval_results` folder and stopped, as designed, before it was listed as no part of the model.
- **Media salt** (`tests/probe/media_salt_probe.py`, D45): the server's `vllm:mm_cache_hits`: the same picture under one
  salt a second time hits; under another salt, with no salt, and with no salt again, none does (5 of 5).
- **vLLM's own tests**, with patches 22-31 and without them (the series at patch 21), in one capped container each:
  `tests/entrypoints/{serve,anthropic,openai/chat_completion,openai/responses,openai/completion}`, `tests/renderers`,
  `tests/v1/structured_output`, `tests/test_logger.py`, `tests/logging_utils`, `tests/parser/engine/test_inkling.py`,
  `tests/multimodal/test_{cache,hasher}.py`: with, 183 failed, 1,877 passed, 603 errors; without, 192 failed, 1,833
  passed, 605 errors (the failures and errors this environment cannot run: no Hub, no second GPU). Failing only with the
  patches: none. Failing only without them: the new tests and those rewritten to the new rules (a raw exception's
  words withheld, a structural tag checked where it is read, the renderer's role refusal).

### Messages as TML reads them, runner limits, pictures and their containers (D47-D50) - run and measured, 2026-11-26 and 27
Images: patches 01-32 `dbad6a8b3da87bb0`, 01-33 `785683a8a5e91872`, 01-34 `15588bf668eefc04`, 01-35 `3c29177b085636eb`
(final). `./inkling check` passed on each on the HP's RTX 5090; on the last, all 15 probes, the container's memory at
most 7.50 GiB of 24 (6.28 GiB on 01-33; the picture probe's 12 MB body is the difference).
- **Messages** (`tests/parity/test_messages_renderer.py`, D47): 18 Messages bodies rendered by `tml-renderers` 0.5.0 and
  by this server's conversion and renderer, token for token: 13 of 18 identical before patch 32, 18 of 18 after; the
  chat comparison (`tests/parity/test_renderer.py`) stays 65 of 65. Live (`tests/probe/messages_content_probe.py`): 4 of
  4; two bodies' prompts went from 111 to 115 and from 106 to 109 tokens, and `count_tokens` counts the same.
- **Runner limits** (`tests/probe/limits_probe.py`, D48): on the image of patches 01-32 one request of 2,000 `logit_bias`
  entries was answered 500 and every later request failed (the engine core ended). On 01-33: the four oversized lists
  are each a 400 and the next request a 200 (4 of 4).
- **What TML's renderer reads** (`tests/parity/tml_pictures.py`, D49), a 130x40 picture in each form: PNG, JPEG, WebP
  read as themselves, GIF and BMP read (named PNG in its span), MPO as JPEG; progressive, CMYK and grey JPEGs read; a
  JPEG whose EXIF says "turn 90 degrees" read at 130x40; a 16-bit grey PNG read; a JPEG without its end marker, one cut
  200 bytes short, one with bytes after its end and a PNG cut in half all read (it reads the header only). Refused:
  TIFF, ICO, PNM, DDS, QOI, AVIF ("The image format ... is not supported"), DIB, TGA, PCX, SGI, JPEG 2000, EPS, IM and
  bytes that are no picture ("could not be determined").
- **Pictures, live** (`tests/probe/picture_probe.py`, D49, D50): on the image of patches 01-33, 5 of 12: the five formats
  answered; the JPEG without its end marker a 400; TIFF and an ICO named a PNG answered 200; a PNG cut in half, bytes
  that are no picture and an empty picture a 400 saying only "ValueError while reading the request". On 01-34, 12 of 12:
  the JPEG without its end marker is the same 18-token prompt as the whole one, and the five refusals are the fixed
  sentence, the next request a 200. On 01-34 a PNG of 1,000,100 chunks (a 12 MB body) was answered 200 after 1.4 s and a
  GIF with 76,500 bytes of comment 200; on 01-35 both are the 400 of D50 (14 of 14).
- **Pictures, unit** (`tests/vllm-series/multimodal/test_picture_reading.py`): the loader and Inkling's decoder agree on
  each of the five formats; eight other formats refused by both in the fixed words with no cause kept; a JPEG without
  its end marker decodes to the whole one's pixels; the EXIF turn is not applied; 16-bit grey is each value's high
  byte, its transparent value kept; the pixel bound's words hold neither the size nor the setting; a PNG at the chunk
  bound is read and one chunk past it refused; a GIF's blocks and comments likewise; a cut container is left to Pillow.
  Beside them (dev container): a multi-picture JPEG loads as its first picture, equal to the JPEG; an animated GIF as
  its first frame; a JPEG cut 200 bytes short is read (its end as the decoder fills it), as TML's renderer reads it.
- **Containers** (`tests/dev/picture_containers.py`, D50), time and added resident memory to load, decode and hash, before
  and after patch 35: 2,000,000 empty PNG chunks (24 MB) 3.97 s, 465 MiB -> refused in 0.07 s; 20,000,000 (240 MB) 39.9 s,
  4,598 MiB -> 0.07 s; 2,000,000 tEXt chunks (34 MB) 3.48 s -> 0.07 s; a GIF comment of 20 MB 0.04 s, 66 MiB -> refused;
  200,000 comments of 100 bytes 0.13 s, 98 MiB -> refused; 4,000,000 graphic-control blocks (32 MB) 1.58 s -> 0.01 s.
  Unchanged: an animation frame of 20000x20000 on an 8x8 PNG is refused by Pillow itself in 0.01 s; a PNG's EXIF block of
  4,000,000 entries (48 MB) is read in 0.18 s, 137 MiB (three times its bytes; nothing parses it).
- **A test that waited for ever**: with patches 32 and 33 the suites below stopped at
  `tests/entrypoints/serve/utils/test_sse_keep_alive.py::test_keep_alive_during_silent_start` (found by pytest's
  `faulthandler_timeout`). Keep-alives are sent only while the engine's last output is under 60 s old (D27), and the
  module counts from its import, minutes earlier in a long run, so the test's keep-alive never came. The tests now mark
  an output before each, and one more holds the rule (a stream waiting on a silent engine gets none). The server is
  not touched: asked after five idle minutes, the keep-alive probe got its keep-alive at 5 s and its first token at
  10.1 s, because the engine's steps are outputs.
- **vLLM's own tests**, with patches 32-34 and without them (the series at patch 31, the keep-alive test's fix on both
  sides), one capped container each: `tests/entrypoints/{anthropic,openai/chat_completion,serve}`, `tests/renderers`,
  `tests/multimodal`, `tests/models/inkling2`, `tests/test_sampling_params.py`: with, 220 failed, 1,652 passed, 429
  errors; without, 211 failed, 1,640 passed, 429 errors (the failures and errors this environment cannot run: no Hub,
  no fetched media). Failing only with the patches: nine upstream tests that held the old rules (seven of the Messages
  conversion: system blocks joined, a tool result's parts joined and its images moved to a user message; one expecting
  a `ValueError` for an unreadable picture; one expecting an error to repeat a URL). Each is rewritten to the new rule,
  and the three files then fail only the ten tests that fail without the patches. Failing only without them: none.

### The prefill cap on the RTX 5090 (D51) - measured, 2026-11-27
`tests/perf/prefill_beside.py` on the HP's RTX 5090 (image `3c29177b085636eb` started with each cap; then the plan's own
on image `605bde6c4757bc90`, patches 01-36): one stream decodes, a 94,226-token prompt arrives (first timed alone:
10.1 s to its first token), and a 22-token request arrives 2 s into its prefill. A warm run, then two measured.

| cap | stream's gap, median / 95th | long prompt's first token | short request's first token |
|---|---|---|---|
| none | 111 / 154 ms | 10.3 s | 8.3 s |
| 512 | 61 / 82 ms | 11.3 s | 0.12 s |
| 640 | 67 / 89 ms | 10.0 s | 0.12 s |
| 768 | 77 / 98 ms | 9.4 s | 0.15 s |

The stream alone: median gap 6 ms. On the image of patches 01-36 the plan's line at start says "1024-token steps (640
of a prompt beside other requests)", the statistics (schema 7) give `long_prefill_token_threshold` 640 and
`max_num_batched_tokens` 1024, the two trials repeat the 640 row (67 ms, 10.0 s, 0.13 s), `./inkling check` passes
(memory peak 7.7 of 24 GiB), and the speed is unchanged: 177.9 tokens/s for one stream, 825.9 for eight, prefill of
20,632 tokens 3.11 s to the first token. The first trial after a start is slow once (the warm run: kernels' first use).

### A caller's stops count only in the answer (D52) - run, 2026-11-27
`tests/probe/stops_probe.py` (one question at effort high, temperature 0; the word " the" is in the thinking and in the
answer of the plain request: 1,229 and 507 characters):

| request | image of patches 01-36 | image `e3e7cea284bd6017` (01-37) |
|---|---|---|
| `stop_token_ids: [149876]` | finish `stop`, thinking 46 characters, answer empty | finish `stop`, `stop_reason` 149876, thinking 1,229 characters, answer 16 characters, cut before the word |
| `stop: [" the"]` | finish `stop`, thinking 46 characters, answer empty | finish `stop`, `stop_reason` " the", thinking 1,229 characters, answer 16 characters, cut before the word |

Unit (`tests/vllm-series/v1/core/test_answer_stops.py`, 11 tests): a stop id in thinking or a tool call ends nothing; in
the answer it ends the turn at that token; after the answer closed it ends nothing while the model's own end token does;
a framing token given as a stop id ends the turn at the answer's end, never the thinking's; a stop string is found only
in answer text, fed one token, three or all at a time, never across the answer's opening, and what follows it is
dropped; without the mark both behave as vLLM's. `./inkling check` on the image: all 16 probes passed (memory peak
6.4 of 24 GiB).

### An answer that was cut goes on (D53) - run, 2026-11-27
`tests/probe/resume_probe.py` on image `7164851312826612` (patches 01-38), as the load balancer would: a streamed answer
read whole (temperature 0, effort low), then the same request with `edk_resume` built from its first frames.

| answer | cut | ids kept | went on | the uncut answer, token for token |
|---|---|---|---|---|
| text (204 tokens, 205 frames) | after the role frame | 0 | 204 tokens, `stop` | yes |
| | early | 24 | 170 tokens, `stop` | first 52 new tokens, then another wording (194 in all) |
| | midway | 101 | 103 tokens, `stop` | yes |
| | late | 201 | 3 tokens, `stop` | yes |
| tool call (73 tokens, 74 frames) | after the role frame | 0 | 78 tokens, `tool_calls` | first 36 new tokens |
| | early | 8 | 70 tokens, `tool_calls` | first 28 new tokens |
| | midway (inside the call) | 36 | 37 tokens, `tool_calls` | yes |
| | late | 70 | 3 tokens, `tool_calls` | yes |

In all eight: the answer's id and `created` on every frame, no role frame, no prompt ids, `usage.completion_tokens` the
whole answer's, the tool call's arguments valid JSON and its id the first try's. Refused with 422 `resume_mismatch`, five
ways for each answer (10 of 10): another frame hash, another build, one id changed, another prompt, not a stream. Before
the tool-call id was made of the answer's id (it was random), the late cut of the tool call was refused: the frame that
names the call did not hash to what was sent. Unit (`tests/vllm-series/entrypoints/test_resume.py`, 26 tests): each
refusal of the check, the member's shape, the prompt digest, the frame text read as the wire spells it, tool-call ids
by answer and place, and the engine's `Request` beginning with the ids as output with D52's answer state. `./inkling
check`: all 17 probes passed (memory peak 7.7 of 24 GiB).

### Images of the card's whole range, and one memory budget (D54, D55) - measured, 2026-11-27
`tests/perf/big_images.py` (noise PNGs of 4,096 by 4,096 pixels, 16-bit RGBA: 179 MB of base64 each, the most bytes a
pixel takes), the container's memory read every 2 s from outside.

| image | request | answer | container, highest |
|---|---|---|---|
| patches 01-38, 24 GiB | 1 image | 400 "exceeds the pre-allocated encoder cache size 2704" | 8.0 GiB |
| 01-39, 24 GiB | 1 image | 200, 10,610 image tokens, 7 s | 8.0 GiB |
| | 10 images (1.79 GB body) | 200, 106,100 image tokens, 49 s | 12.0 GiB |
| | 2 such at once | 200, 200 (83 s, 94 s) | 18.2 GiB |
| | 3 such at once | 200, 200, 503 | 21.7 GiB |
| 01-40, 32 GiB, budget 12 GiB | 3 such at once | 200, 503, 503 | 18.5 GiB |
| | 1 such, three times in turn | 200 each (42 to 61 s) | 10.4, 11.4, 11.9 GiB; at rest after each 5.5, 6.6, 6.7 |

The GPU's memory was 31,289 MiB at most in every run; no run restarted or OOM-killed the container. `./inkling check` on
image `0fc4084a7f48761d` (patches 01-40): all 17 probes passed, the picture probe now 16 of 16 with the 4,096-pixel
image read (10,610 image tokens) and the 4,097-pixel-wide one refused in the server's words. Unit
(`tests/vllm-series/utils_/test_memory_budget.py`, `tests/vllm-series/multimodal/test_picture_reading.py`): a
reservation taken and given back once, with its owner, and after a collection; the budget by container, tier and
reserve; a processed input's arrays each counted once; a picture counted before it is decoded until it is gone; a side
over 4,096 refused before decoding.

### The checkpoint's bytes, vision over the whole range, the cache's dtype (D56-D58) - run and measured, 2026-11-27
- **Weights audit** (`tests/audit/weights_audit.py` in the official image, `--network none`, the model read-only;
  result `audit/weights-audit-c9d0283.json`, SHA-256 `e1ab2d6353a70666ab908bdafa9658f5f57224d0a0f2b20921b53a58e55b944c`):
  `PASS`, no problem recorded. Files: 12 of 12 pinned. Census: 1,244 tensors in the model file and 54 in the MTP head;
  1,116 listed in the 5 groups of `hf_quant_config.json` (74 float32, 993 + 1 bfloat16, 40 NVFP4, 8 MXFP8), 128
  companions (a block scale, `amax` and an outer denominator for each NVFP4 tensor, a block scale for each MXFP8), none
  unlisted; by dtype 154 F32, 1,048 BF16, 48 F8_E4M3, 48 U8. Finite: 1,202 float tensors, 2,245,363,384 elements.

  | experts | tensors | values | at the format's end | blocks scaled to the top | block scales | readers unequal |
  |---|---|---|---|---|---|---|
  | NVFP4 (layers 0-19) | 40 | 20,384,317,440 codes | 11.21 % at 6 (10.86 to 11.38 by tensor) | 1,274,019,840 of 1,274,019,840 top at 6 | 6 to 448, 5.9e-6 at 448 | 0 BF16 values |
  | MXFP8 (layers 20-23) | 8 | 4,076,863,488 values | 0.38 % at 448 | 127,401,984 of 127,401,984 top in (224, 448] | 2^-14 to 2^-9 | 0 BF16 values |

  Each NVFP4 expert's largest dequantized weight over its stored `amax`: 1 to within 2e-16, all 5,120 experts; the
  outer denominator is 2,688 (6 x 448) in every tensor.
- **Vision over the range** (`VISION_SET=range`, `vision_capture.py` then `vision_ref.py`):

  | image | tokens | vLLM to the fp32 oracle | transformers' BF16 to the oracle | pixels |
  |---|---|---|---|---|
  | 40 x 40 PNG | 1 | 0.92 % | 1.33 % | equal |
  | 41 x 41 PNG | 4 | 1.77 % | 1.52 % | equal |
  | 2,048 x 2,048 JPEG | 2,704 | 4.22 % (cosine 0.9830) | 4.62 % (0.9838) | equal |
  | 4,096 x 40 PNG | 103 | 2.47 % | 3.17 % | equal |
  | 40 x 4,096 PNG | 103 | 2.77 % | 3.36 % | equal |
  | 4,096 x 4,096 JPEG | 10,609 | 3.31 % (cosine 0.9919) | 3.98 % (0.9864) | equal |
- **The cache's dtype** (patch 41, `tests/vllm-series/models/inkling2/test_kv_format.py`, 22 tests): `auto` and
  `bfloat16` load; every other cache type vLLM 0.34.0 names is refused. `./inkling check` on image `a09ccbbd415c4b2b`
  (patches 01-41): all 17 probes passed; the engine's log: 8.42 GiB of KV, 183,918 tokens, 1.40 windows of 131,072.

### vLLM's own tests with patches 36-41 and without them - run, 2026-11-27
One capped container (16 GiB), each test path in its own process, first with the series, then with patches 36-41
reversed (the series at patch 35): `tests/entrypoints/{serve,openai/chat_completion,openai/responses,anthropic}`,
`tests/multimodal`, `tests/models/inkling2`, `tests/v1/core/test_scheduler.py`, `tests/detokenizer`,
`tests/test_sampling_params.py`, `tests/parser/engine/test_inkling.py` and the series' new test files. The counts are
the same path for path (for example chat completions 46 failed, 239 passed, 146 errors both ways; the failures and
errors are those this environment cannot run: no Hub, no fetched media), except `tests/multimodal` (111 failed with,
113 without). Failing only with the patches: one upstream test that held the old rule (a video decode budget expected
as a `ValueError` naming `VLLM_MAX_MEDIA_REQUEST_DECODE_BYTES`), rewritten to the new one (D54). Failing only without
them: the new tests. The first run of this comparison was killed at its memory cap: with a mocked parser, as vLLM's
chat tests use, the helper that tells a stream's parser its answer's id (D53) followed attributes the mock made on
asking, without end. It now follows only what an object itself holds (a test holds it to that); a real parser was
never affected.

### The likelihood study's pilot: A against B on 102,550 tokens (D37) - measured, 2026-11-27
`tests/likelihood/score.py` on the first 221 documents of the study's set (gold patches of real benchmark tasks,
rendered as the model sees them; 102,550 scored tokens), the reference harness in its bf16 mode on the HP's RTX 5090
with the server stopped: variant A (TML's computation) 3,476 s, mean NLL 0.58414 nats a token; variant B (the routing
weight after the down projection, transformers' order) 3,460 s, 0.58235. `compare.py`, paired by token, 95 % intervals
by bootstrap over documents:

| | documents | tokens | B minus A, nats a token (positive: B fits better) | 95 % interval | documents B wins |
|---|---|---|---|---|---|
| all | 221 | 102,550 | +0.0018 | -0.0028 to +0.0064 | 51.6 % |
| half 0 | 110 | 51,402 | -0.0011 | -0.0073 to +0.0054 | 56.4 % |
| half 1 | 111 | 51,148 | +0.0047 | -0.0012 to +0.0109 | 46.8 % |

The two halves disagree in sign and every interval holds 0: at 100,000 tokens the likelihood does not tell A from B.
The difference it would have to resolve is 0.3 % of the loss; the interval's half-width is 0.0045 nats here and would
be about 0.0011 on the whole set (1.69M tokens, about 10.7 hours a variant at the measured 61 tokens/s). By D37's rule
B does not beat A (it wins on neither half by more than the noise), so D6 stands. On the way: transformers' own
attention holds about 0.9 KB for every query-key pair, which stopped the first run at its 51st document (2,312 tokens)
on the 32 GB card; the scorer now runs the harness's attention a block of queries at a time
(`ref_attn_blocked.attention_blocked`), and prints the two against each other on the shortest document before scoring.

### SWE-bench Verified on the server as served (D38) - running, 2026-11-27
Setup (`tests/bench/`): mini-swe-agent 2.4.6, `swebench.yaml` with `inkling.yaml` (model `openai/inkling-2-mini`
through the proxy on 127.0.0.1:8111, which adds `kv_scope` and `cache_salt` from the hash of a conversation's first
two messages; task containers capped at 6 GiB and 2 CPUs); image `c05e4eaa6f883210` (patches 01-41); the dataset's
500 instances sorted by id and shuffled with the harness's seed 42; evaluation by `swebench` 4.1.0's
`run_evaluation` with containers capped at 8 GiB. Smoke: `django__django-14672` in 1 min 28 s, 24 requests, the patch
the known fix (`make_hashable(self.through_fields)`), resolved.

| tranche | instances | agents | time | requests | resolved | no patch | notes |
|---|---|---|---|---|---|---|---|
| 1 (0:50) | 50 | 4 | 2 h 20 min | 3,026 (3,023 answered 200, 3 the 400 of a full window) | 42 (84 %) | 4 | 3 `ContextWindowExceededError`, 1 `RepeatedFormatError` (three answers cut by the window's end) |

In the finished trajectories: a median of 53 model calls an instance, the largest prompt a median of 51,450 tokens
(maximum 86,981 among those that submitted), no generation over 10,000 tokens (`vllm:request_generation_tokens`). The
server: 193 preemptions with four agents (their contexts together reached 265,565 tokens against a pool of 183,918),
91.7 % falling to 86 % of prompt tokens read from the cache, memory 7.3 GiB, no error and no restart.

### A call cut by its length (D60) - found by the benchmark, run 2026-11-28
`django__django-15554` of the benchmark's second tranche: 276 messages, a prompt of 131,056 tokens; replayed, the answer
is the same 15 tokens every time (`<|message_model|>bash<|content_invoke_tool_json|>{"name":"bash","args"`) and then
the window ends: 500 as a full response, with `max_tokens` 5, and as a stream's error event; the agent asked 30 times.
A fresh 77-token answer cut at tokens 68 to 76 on image `c05e4eaa6f883210`: 500 and an error event at every cut; at
tokens 3 to 67 (inside the thinking) `length`, which is why the earlier probes, cutting there, passed. On image
`c7438d2b8ffc7ece` (patches 01-42): `cut_call_probe` 3 of 3 (25 cuts, both ways); `./inkling check` all 18 probes
passed. Unit: `tests/vllm-series/entrypoints/openai/chat_completion/test_cut_call.py` (the stream's step ends
`length`; `stop` or no finish still raises; the count judges nothing). The benchmark's instances 200 to 500 run on
this image; the first 200 ran on `c05e4eaa6f883210`, where this case could only cost an instance that had already run
out of window. The chain that runs the tranches stood still from 04:43 to 06:15: its wait for the agent's end matched
another waiting shell's command line.

| all 500 (final, 2026-11-28) | 500 | 3 | about 20 h | 28,462 | 407 (81.4 %, Wilson 95 % 77.8-84.6) | 32 | 23 `ContextWindowExceededError`, 8 `RepeatedFormatError`, 1 `InternalServerError` (D60); 61 patched but unresolved; 0 evaluation errors |

Card: 79.2 %. Evaluation by `swebench` 4.1.0 on the HP, 468 patches graded (`bench/eval/openai__inkling-2-mini.all.json`).

### vLLM's tests with and without patch 42 (D60) - run, 2026-11-28
One capped container (16 GiB), each path in its own process, with the series and then with patch 42 reversed:
`tests/entrypoints/openai/{chat_completion,responses}`, `tests/entrypoints/anthropic`, `tests/parser`, `tests/detokenizer`.
The same counts both ways except chat completions (46 failed and 243 passed with; 48 and 241 without). Failing only with
the patch: none. Failing only without it: its own two new tests (`test_cut_call.py`).

### DeepSWE's tasks gradable on the fat image (D62, D63) - measured, 2026-11-28 and 29
Every step ran on the HP: the task images built there (`agent/deepswe-on-fat/build_tasks.sh`, three at a time), DeepSWE's
reference solution run by Harbor 0.27.0's `oracle` agent in Harbor's no-network sandbox, four at a time.
- **First form** (toolchain layer 1, the fat image's packages visible to the task's Python): 103 of 113 built. Oracle
  (stopped at 37 finished): 32 passed; fastapi ×2 (`accept-encoding: gzip, deflate, br, zstd` in an expected error),
  adaptix (`cannot import name 'NoExtraItems' from 'typing_extensions'`), gql (`aiohttp.streams` has no
  `AsyncStreamReaderMixin`), bandit failed; aiomonitor and two httpx tasks idle inside pytest for 17 to 26 minutes,
  each run loading the fat image's plugins (`plugins: ... sugar, hydra-core, typeguard, returns, Faker, xonsh, dash,
  benchmark, anyio, xdist, mock, time-machine, hypothesis`).
- **The 10 failed builds, on mars-base:latest itself** (the original Dockerfiles): eight fail the same way there
  (`ERR_PNPM_IGNORED_BUILDS` six times, `ERR_PNPM_FETCH_404` for drizzle-kit-0.25.0-b1faa33.tgz, dateutil's
  `python-dateutil-*.tar.gz: Cannot open`); eicrud (215 s) and meriyah (231 s) build. On the fat image meriyah stopped
  at `npm error code EALLOWGIT` (npm 12.2.0, `allow-git` none; mars-base's npm 11.19.1: all) and eicrud at
  `repo.mongodb.org/apt/ubuntu noble/mongodb-org/7.0 ... does not have a Release file`.
- **Layer 3** (task venv isolated, 77 mars-base packages, `allow-git=all`; the overrides): 113 of 113 built; oracle 97 of
  113 in 42 min. The 16 on DeepSWE's own images: 10 pass (dateutil, drizzle, fastapi ×2, gql, ipython, numba, obsidian
  auto-table-of-contents, python-statemachine, valibot), 6 fail (eicrud: 20 of 216 tests; langchain: a snapshot;
  narwhals; pest: `failed to download from https://static.crates.io`; prometheus: `[setup failed]` downloading Go
  modules; skrub). Compared package by package, fastapi's image has 139 packages and the rebuild 145, gql's 99 and 104,
  with most versions newer here (aiohttp 3.13.5 there, 3.14.5 here; anyio 4.12.0 and 4.16.0; `backports.zstd` only here).
- **Pins and pnpm**: the seven Python tasks pinned to their images' freezes: 6 of 7 pass; python-statemachine still fails
  `test_initial_edge_with_compound_state_has_lhead` and a mermaid test (its image has no `dot`; the fat image's is
  graphviz 2.43.0), excluded. The seven pnpm tasks with their images' pnpm (`/usr/lib/node_modules/pnpm`: drizzle
  10.6.3, obsidian 10.26.1) and caches: 7 of 7 pass (before: drizzle `resolve pnpm@10.6.3 ... tls handshake eof`,
  valibot corepack fetching `pnpm/latest`, obsidian timed out at 30 min with no test output).
- **Final**: 106 tasks gradable (oracle 1.0 on each, on its final image), 7 excluded (`excluded.txt`). The HP's disk
  went from 460 to 260 GB free over these builds and pulls.

### DeepSWE slice with patched Pi on patch 43 (D64-D66) - run, 2026-11-29

`fat-pinkling43-slice-1`: the same 12 fat-set tasks as the stock-Pi slice, Pi 0.83.0 with patches 01-08, image
10786b667e8ef63e (patches 01-43), no agent time limit (D65), four trials at a time on the RTX 5090, 12:06 to 17:49.
**5 of 12** (abs-module-cache-flags, awilix-async-container-initialization, csstree-shorthand-expansion-compression,
happy-dom-abort-pending-body-reads, koota-entity-snapshot-rollback); stock Pi on the same tasks 3 of 12, the first
patched Pi (90-minute limit, before patch 43) 4 of 12 with 5 stopped by the limit. Too few tasks to separate them.
Every failure was read: each agent ended by its own `stop` with a summary claiming its work verified, and missed some
hidden tests: fastapi 1 of 133 (a nested `include_router`'s `Sunset` override), ipython 1 of 17 (replay stopping on an
error keeps history), obsidian 2 of 41 (case-insensitive and padded TOC markers), vitest 5 of 71, participle, testem
(`TypeError` in its bail report), scriggo 2 of 1,111 (3 h 36 min, 13 compactions at about 95,000 tokens). The server's
log in the window: no error, traceback or abort. Replies cut at the 32,768-token output limit (patch 01 kept none as a
turn; Pi asked again): participle 2, honest reasoning (about 120,000 characters each, at 31,021 tokens of context);
scriggo 5, degenerate loops (`the decision -- the decision -- ...`), at 55,382 tokens of context once and four times at
the same 87,987-token prompt. The model card names this: "Repetitive reasoning. In internal testing the model sometimes
became stuck in long reasoning loops, or repeatedly re-checked its own work without making progress, particularly when
debugging code. We recommend setting limits on output tokens and agent turns." Sampling was the maker's
(`generation_config.json`: temperature 1.0, nothing else; Pi sends no sampling field) at the default effort, high
(D14). No harness or server fault found; nothing changed. Open: the server's agreement with the reference is measured
to 12,288 tokens (above), and the agents run at 50,000-95,000.

## D66: Inkling-2's text encoded by TML's tokenizer (patch 43)

- **Before** (image c7438d2b8ffc7ece, patches 01-42): the 1,909 Chat Completions bodies of 22 real Pi runs on the fat
  set, each rendered by this server's request path and by `tml_renderers` 0.5.0 (`renderers.Inkling2`), token for
  token (`tests/audit/render_compare.py --variant rc`, in the server image, no network): 814 identical, 1,095 not (21 of
  22 runs; median 1 token, up to 59), each first difference at a run of punctuation or whitespace
  (`audit/prompt-render-before-p43.jsonl`). ` ----------`: tokenizer.json 220, 68022, 145041; TML 162338, 89995; the
  model's own reasoning, asked for that separator, writes 162338, 89995.
- **After** (image 10786b667e8ef63e, patches 01-43): 1,909 of 1,909 identical (`audit/prompt-render-p43.jsonl`, the
  same on b90e397ae8f02d41, the first form without `bad_words`). The renderer's tests in the image: 76 passed (three
  new: the TML split; a raw prompt's added tokens, text and truncation; `bad_words` in TML's split). The start check (all 199,998 ordinary ids of 200,058 spelled alike by both tokenizers) passes on the
  model's tokenizer.
- **Live** (image 10786b667e8ef63e on the HP, 2026-11-29): `./inkling check` 18 of 18 passed, the container's memory at
  most 6.0 GiB of its 32 GiB. `/tokenize` of the raw prompt `<|message_user|> ----------<|end_message|>` gives 200000,
  162338, 89995, 200010; the same text as a chat message ends 162338, 89995: TML's split on both paths.

### Reasoning loops: the served model against the reference, token by token - measured, 2026-12-01

The loop is the model's, not the server's. A real loop prompt (scriggo-method-declarations, Pi's request 1094 of the
patched-Pi slice, 55,351 tokens, rebuilt byte for byte from its session with Pi's own code and rendered by the
server) sampled 4 times on image a24a5cf80a7e954a (vLLM main + patches 04-47, temperature 1.0 as the maker's
generation_config): 2 answered with a tool call, 2 fell into `the epilogue — the epilogue — ...` within 20 tokens
(one cut at the 3,000-token test bound, one escaping after 2,087). The reference (`loop_teacher.py`: transformers'
Inkling2Loop in its bf16 mode, TML's activation functions, the whole 55,551-token sequence in one forward; its query-
blocked attention equal to the module, 0 difference on all 24 layers in fp32) scored the first 200 generated tokens
of the looping sample: the reference's top token equals vLLM's choice at 198 of 200 (the other 2 are near-ties vLLM
sampled at temperature 1: ` think` 1.45/1.28 nats against ` make`, ` interface` 0.86/0.80 against ` ep`); the
log-probability of vLLM's token differs by 0.0033 nats on average (max 0.18, at the fork); once in the loop each
repeated token has probability above 0.99 under both, and the chance of staying in it for the 180 tokens after the
fork is 0.928 under vLLM and 0.926 under the reference. Loop rate over the benchmark runs: 8 replies cut at 32,768
tokens in about 6,000 (0.13 %), all at 30,000-88,000 tokens of context; the model card names it ("Repetitive
reasoning").

### Reasoning loops: which attention heads carry them - measured, 2026-12-01/02

`tests/loops/probe.py` in the served image (a24a5cf80a7e954a), edits applied in the forward (no weight changed): an
attention head's gated output scaled to 0 before `wo`, on the loop passes named. Loop rate: 64 samples per prompt at
temperature 1.0, 600 tokens, the same seeds in every condition, a loop being some 3-8-token sequence repeated 6 times
in a row. Cost: the change in mean log-probability of the prompt's last 4,000 tokens (positive: the edit makes the
real context more likely). Three real loop prompts, two tasks: scriggo at 87,956 and 55,351 tokens (rebuilt from the
patched-Pi slice), anko-default-function-arguments at 41,328 (saved by the proxy, `loops-collect-1`).

| heads off, all passes | scriggo 88k | scriggo 55k | anko 41k | mean | mean cost |
|---|---|---|---|---|---|
| none | 100 % | 77 % | 83 % | 87 % | 0 |
| L16 0-5 / 6-11 / 12-17 / 18-23 | 100 / 100 / 100 / 100 % | 61 / 69 / 64 / 75 % | 80 / 91 / 80 / 91 % | 80-89 % | -0.067 to +0.103 |
| L17 0-5 | 100 % | 55 % | 75 % | 77 % | +0.007 |
| L17 6-11 | 100 % | 70 % | 89 % | 86 % | -0.082 |
| **L17 12-17** | **70 %** | **25 %** | **3 %** | **33 %** | **+0.001** |
| L17 18-23 | 91 % | 58 % | 58 % | 69 % | -0.014 |
| L17 0-5 + 12-17, L16 12-17 | 42 % | 28 % | 8 % | 26 % | +0.079 |

One group of six heads, layer 17 heads 12-17, carries most of the looping on both tasks. The cost column is not a cost: the last 4,000 tokens of each loop prompt are themselves mostly earlier loops kept in the history (4-gram repeat share 0.71, 0.92 and 0.96), so an edit that makes repetition likelier scores higher there. The real cost is still to measure, on loop-free agent text, once the full collection run has given the prompts;
the 48 heads one at a time each moved the looping reply's log-probability by under 0.003 (`heads2.jsonl`), and the
whole attention of layers 16 and 17 on pass 3 stopped every loop of scriggo 55k at a cost of -0.10
(`sweep.jsonl`). The loops are rare: `loops-collect-1` (8 tasks that had looped or cut before) gave one new loop
prompt in 1,588 replies; scriggo, the source of all 5 earlier loops, did not loop in 666.

### Reasoning loops: sweep on 9 prompts from 7 tasks - measured, 2026-12-05/08

`tests/loops/probe.py` full mode (commits 228f959, d8cc574) in image a24a5cf80a7e954a, rebuilt on 2026-12-06 from the
pinned base and commit e3ed28e (its log-prob baseline matches the old image to every digit). The 11 loop prompts from
`fat-pmain47-full-3`; base loop rate 64 samples x 600 tokens; prompts under 30 % dropped (scriggo-method-declarations
5 %, koota-pair-relation-tracking-0 27 %), leaving 9 from 7 tasks, base mean **70.8 %**. Layer screen: each layer's
attention or MoE scaled to 0 on all its passes, 32 x 400 (screen baseline 61.8 %). Head groups: each 6-head group of
every attention layer that cut the screen by 10 points or more (L17, L23, L11), 48 x 600; then the best group and the
best two together. Cost: change in mean log-probability of the last 4,000 tokens of 8 loop-free agent contexts
(`clean.json`); negative = harm. Data: `tests/loops/full.jsonl`, `sanity.jsonl`; decisions: `tests/loops/decisions-log.md`.

Base loop rate: scriggo-1082 100 %, scriggo-1094 77 %, anko-default 83 %, anko-default-function-arguments 73 %,
dynamodb-toolbox-lazy 41 %, koota-query-predicates 98 %, koota-pair-relation-1 38 %, oxvg-structural-selector 81 %,
valibot-recursive-schema 47 %.

Layers (screen, 61.8 % base) that cut 10 points or more: **L17-attn 4.5 %** (cost -0.649), **L23-attn 6.6 %** (-1.252),
L11-attn 46.9 % (+0.431), L23-mlp 48.3 % (-0.333). Every other condition 52.8-73.6 %.

| heads off | scr-1082 | scr-1094 | anko | anko-fn | dynamo | koota-q | koota-p | oxvg | valibot | mean | cost |
|---|---|---|---|---|---|---|---|---|---|---|---|
| none | 100 | 77 | 83 | 73 | 41 | 98 | 38 | 81 | 47 | 70.8 | 0 |
| L17 0-5 | 100 | 54 | 77 | 65 | 23 | 98 | 48 | 85 | 67 | 68.5 | +0.082 |
| L17 6-11 | 100 | 69 | 96 | 83 | 46 | 98 | 54 | 83 | 77 | 78.5 | -0.345 |
| **L17 12-17** | 69 | 23 | 4 | 0 | 0 | 27 | 8 | 0 | 27 | **17.6** | +0.149 |
| L17 18-23 | 88 | 56 | 60 | 31 | 8 | 83 | 38 | 56 | 33 | 50.5 | -0.043 |
| L23 0-5 | 100 | 79 | 71 | 60 | 25 | 98 | 2 | 58 | 50 | 60.4 | -0.075 |
| L23 6-11 | 98 | 67 | 85 | 77 | 48 | 100 | 27 | 67 | 44 | 68.1 | -0.015 |
| L23 12-17 | 90 | 54 | 52 | 21 | 8 | 94 | 2 | 33 | 25 | 42.1 | -0.381 |
| L23 18-23 | 98 | 85 | 90 | 73 | 54 | 100 | 40 | 71 | 46 | 72.9 | -0.056 |
| L11 0-5 | 98 | 75 | 65 | 69 | 50 | 98 | 23 | 85 | 38 | 66.7 | +0.059 |
| L11 6-11 | 100 | 27 | 40 | 38 | 6 | 92 | 73 | 79 | 46 | 55.6 | +0.223 |
| L11 12-17 | 96 | 60 | 83 | 67 | 35 | 100 | 21 | 83 | 44 | 65.5 | -0.032 |
| L11 18-23 | 100 | 58 | 85 | 54 | 33 | 100 | 25 | 92 | 48 | 66.2 | +0.194 |
| **L17 12-17 + L23 12-17** | 15 | 8 | 0 | 0 | 0 | 0 | 0 | 0 | 10 | **3.7** | **-0.177** |

Layer 17 heads 12-17 carry the looping across all 7 tasks: 17.6 % from 70.8 %, 0-27 % on 8 of 9 prompts (scriggo-1082,
88k tokens, stays at 69 %). With layer 23 heads 12-17 as well, every prompt is at 15 % or below (mean 3.7 %), at a
cost of -0.177 nats per token on the clean contexts. Cost check (`probe.py sanity`): each context's baseline repeats
exactly; every layer's attention off gives -9.81 (-6.8 to -11.4 on all 8 contexts), so the cost has the right sign
and scale. The positive costs (L0-attn +0.347, re-measured per context: +0.65 to -0.03; L17 12-17 +0.149) stay
unexplained; read single costs as relative, not as harm-free. Five GPU watchdog hangs (Xid 8) interrupted the sweep;
from d8cc574 each prompt's rate is saved as measured (`partial.jsonl`), so a restart re-runs at most one prompt.

### DeepSWE on the fat set, all 106 tasks, on vLLM main (D38, D67) - measured, 2026-12-02/05

`fat-pmain47-full-3`: Pi 0.83.0 with patches 01-08 (PiInkling), image a24a5cf80a7e954a (vLLM main 94e09ea83 + patches
04-47), 4 trials at a time on the RTX 5090, no agent time limit (D65). **36 of 106 (34.0 %)**. Three trials broken
when the server was stopped during the owner's pause (2026-12-03 08:44-17:10) were re-run as `fat-pmain47-full-3-rerun`
and counted from it (happy-dom-abort-pending-body-reads 1, go-git-worktree-merge-conflicts 0,
helm-unified-manifest-stream 0); the HP's reboot (2026-12-02 13:44) re-ran 4 more from scratch. Four trials ended in
an error, each the model's: etree-xml-diff-patch and kea-atomic-signal-selectors gave up after Pi's 6 retries of honest
long reasoning cut at 32,768 tokens (4-gram repeat share 0.01-0.04); mashumaro-flattened-dataclass-fields' grading
tests ran into DeepSWE's 1,800 s limit (the reference solution passes them in 41 s); pebble-durability-wait-apis' agent
ran `go test ./...` in the background, which reached the task's 8 GB memory cap and the kernel killed it and Pi. No
server error in the run's logs. Of 24,970 replies, 45 were cut at the output limit; degenerate loops among them
(repeat share > 0.5) came from 7 tasks, 11 distinct prompts (scriggo 3, anko-default-function-arguments 2,
koota-pair-relation-tracking 2, dynamodb-toolbox-lazy-recursive 1, koota-query-predicates 1,
oxvg-structural-selector-preservation 1, valibot-recursive-schema-composition 1); the rest were honest long
reasoning. Not comparable to DeepSWE's leaderboard (113 tasks, mini-swe-agent).

### DeepSWE on the fat set, all 106 tasks, with the loops2 adapter - measured, 2026-12-12/15

`fat-loops2-full-1`: the setup of `fat-pmain47-full-3` above (Pi 0.83.0 with patches 01-08, 4 trials at a time on the
RTX 5090, no agent time limit) on image `a24a5cf80a7e954a-loops2`, i.e. the model patched with
`tools/loops-adapter/inkling-loops2.safetensors` ("trained + heads x0.5 + loop top16 off"; patched sha256 9f20ed99...).
The task images were rebuilt for it after the 2026-12-06 Docker cutover deleted them: their base hermes-agent r16 from
its saved layer (matches its pinned manifest), the task layers from the same Dockerfiles (package downloads fetched
again). Four pauses of the GPU for other work interrupted 16 trials; each was moved aside and re-run from scratch, so every result
is one whole attempt. Per task: `tests/loops/deepswe-loops2/per-task.csv`; the cut replies' classification:
`tests/loops/deepswe-loops2/classify-cut.txt`; decisions: `tests/loops/decisions-log.md`.

| | unmodified (`fat-pmain47-full-3`) | loops2 (`fat-loops2-full-1`) |
|---|---|---|
| tasks with a degenerate loop | 7 of 106 (6.6 %) | **0 of 106** |
| solved | 36 of 106 (34.0 %) | **37 of 106 (34.9 %)** |
| replies cut at 32,768 tokens | 45 of 24,970 | 23 of 28,972, on 6 tasks |
| trials ending in an error | 4 (each the model's) | 0 |

Each cut reply's request body was resampled once on the loops2 server (seed 5000, 3,000 tokens; `tests/loops/classify_cut.py`
pointed at the loops2 server): 4-gram repeat share 0.00-0.06 for all 23 (etree-xml-diff-patch 10, superjson-error-stack-serialization
7, kea-atomic-signal-selectors 3, clack, kcp-go, koota-deferred-mutation-buffer 1 each), i.e. honest long reasoning, none
over the 0.5 loop line. All 7 tasks the unmodified model looped on ran without a loop; one of them,
oxvg-structural-selector-preservation, is now solved (the unmodified model solved none of the 7). Solved sets: 22 both,
15 loops2 only, 14 unmodified only; with one attempt per task, that turnover is the run-to-run noise, so the edit
removes the loops at no measurable cost in solve rate. Pi compacted 540 times; no request overflowed the 131,072-token
context in either run. Not comparable to DeepSWE's leaderboard (113 tasks, mini-swe-agent).

