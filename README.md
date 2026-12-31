**Ports to other hardware, including macOS, are available; see the [wiki](https://github.com/kazuho/citron/wiki).**

# Citron

Citron is a Ruby inference engine designed for long contexts and agentic work on a single Radeon RX 7900 XTX. It targets Qwen4-35B-A3B in the GSQ-RCO-IQ3_XXS quantization and defaults to a **256K-token context** (262,144 tokens shared by the prompt and response). Other RDNA3 cards are supported, provided that they have enough memory.

At commit `595609a`, Citron achieved the following throughput (tokens/s) with 65,024-token prompts in its default 256K window.

| Workload | Prefill | Decode | Prefill (DFlash2) | Decode (DFlash2) |
| --- | ---: | ---: | ---: | ---: |
| English | 4,568.3 | 178.02 | 4,565.9 | 232.34 |
| Python | 4,571.2 | 170.48 | 4,567.3 | 304.16 |

[Benchmark details, near-full-window results, comparisons with llama.cpp and Strata, and reproduction commands](benchmark.md)

## Build

Install Ruby and its development headers, Rake, CMake, GNU Make, C and C++ compilers with OpenMP, Vulkan headers and loader, `glslc`, SPIR-V Tools, Git LFS, and `unzip`. The chat UI also requires the Ruby `webrick` gem.

From the checkout, build Citron with the following commands:

```sh
git submodule update --init
rake
```

We recommend using the GSQ-RCO models from [ISTA-DASLab](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF). Save them with the names below:

| Download | Save as |
| --- | --- |
| [IQ3_XXS model (15.5 GB)](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/resolve/main/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf) | `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf` |
| [Shared Q8_0 n-gram table (21.8 GB)](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/resolve/main/ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf) | `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00002-of-00002.gguf` |

Citron also supports [Unsloth's UD-IQ4_XS or UD-Q4_K_M files](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF).

## Using Citron

Start the OpenAI-compatible endpoint at `http://127.0.0.1:8080/v1`. Pass the first shard with `--model`; Citron finds the second shard in the same directory.

```sh
bin/citron --listen --model /path/to/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf
```

Use that base URL in your client. Get the model ID from `GET /v1/models` and send messages to `POST /v1/chat/completions`. For browser access, open the [bundled chat UI](http://127.0.0.1:8080/).

To listen on another port, use `--listen 9000`. A port alone binds to loopback. Use `--listen HOST:PORT` to choose an address. The API accepts requests without authentication.

Reasoning defaults to `high`. Use `--reasoning off|low|high|xhigh` to change it. Both decoders use the [sampling defaults recommended by Unsloth](https://unsloth.ai/docs/jp/moderu/qwen4), including temperature 1.0 with reasoning on and 0.7 with reasoning off. See `bin/citron --help` for all options.

### Concurrent Requests

The server runs one request on the GPU at a time and queues the rest in arrival order. Up to `--queue-depth` requests (default 8) wait; beyond that the server answers `503` with `Retry-After: 1`. A queued request whose client disconnects leaves the queue without running. `GET /slots` reports `n_queued`. A streamed request sends `: queued N` comments while it waits (N requests ahead), or, with `return_progress`, chunks carrying `queue_position`. Response timings include `queue_ms`. Requests can change `top_k`, temperature and penalties freely: the GPU graph is recorded once and these settings apply per request.

### DFlash2 Drafter

For speculative decoding, download gufo-org’s BF16 GGUF conversion of RadixArk’s Qwen4-35B-A3B drafter. [Download the BF16 GGUF](https://huggingface.co/gufo-org/Qwen4-35B-A3B-DFlash2-GGUF/resolve/66d7eb473e4a26ce6331e7cf78a2551b439e341a/Qwen4-35B-A3B-DFlash2-BF16.gguf) · [Original RadixArk checkpoint](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)

From the download directory, use llama.cpp’s `llama-quantize` to convert the drafter to Q8_0 while keeping its selector tables in BF16.

```sh
draft_gguf="$PWD/Qwen4-35B-A3B-DFlash2-Q8_0.gguf"
llama-quantize --tensor-type 'selector_.*=bf16' Qwen4-35B-A3B-DFlash2-BF16.gguf "$draft_gguf" q8_0
```

Add `--draft "$draft_gguf"` to the `bin/citron` command to enable DFlash2.

### Images

To accept images, download the [vision projector (903 MB)](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/resolve/main/mmproj-Qwen4-35B-A3B-BF16.gguf) and pass its path with `--mmproj /path/to/mmproj-Qwen4-35B-A3B-BF16.gguf`. Chat messages can then include images as `image_url` parts with base64 data URLs. Citron encodes each image on the CPU with llama.cpp’s mtmd, which maps the projector (about 0.9 GB) from the file, so the system can reclaim its pages between images.

### Fixing Language Mixtures

Use `--langfix` to reduce unintended language switching in the answer. Citron skips the correction inside `<think>…</think>`. [Qwen4 LangFix](https://github.com/yi-sudo/qwen4-langfix)

### Raising the Reasoning Temperature
[@raspy135 reported](https://x.com/raspy135/status/2129447779777015836) that a higher temperature during reasoning improved Qwen4’s scores on GPQA Diamond and AIME 2024. Try `--reasoning-temperature 0.9 --temperature 0.6`.

### Three-pass Adapter

Download Jason Titus’s [three-pass adapter](https://huggingface.co/sliderforthewin/Looped-Qwen4-35B-A3B/resolve/1574631bdf25566d969a65292cc41234da4228c8/mlx/default_t3/loop_adapter_mlx.safetensors) and pass its path with `--looped /path/to/loop_adapter_mlx.safetensors`. Add `--draft "$draft_gguf"` to use DFlash2 with the three-pass target.

On its own `--looped` runs three passes for every request. With `--listen`, add `--loop-on-request` to let each request choose:

```sh
bin/citron --listen --model "$gguf" --looped "$adapter" --loop-on-request 65536 --parallel 4 --context-size 680000 --draft "$draft_gguf"
curl localhost:8080/v1/chat/completions -H 'Content-Type: application/json' -d '{"loop_passes": 3, "messages": [{"role": "user", "content": "Hi"}]}'
```

* A request without `loop_passes`, or with `1`, runs the plain model as if the adapter were not loaded: it batches, speculates and keeps its share of `--context-size`.
* A request with `loop_passes: 3` may hold up to the number of tokens given to `--loop-on-request` (default 65536), prompt and reply together. Each GPU runs one such request at a time. It takes turns with the others, `--slot-quantum` tokens at a time, and speculates with `--draft` whoever else decodes (`--no-loop-draft` turns that off).
* The server never answers with another number of passes than asked for. It returns 400 `loop_unsupported` when it cannot run that many, 400 `loop_context_exceeded` when the prompt is too long, and 503 `loop_busy` with `Retry-After` when every GPU already has a looped request. Every reply names its passes in `timings.loop_passes`. An older server ignores the field, so check that `GET /props` lists 3 under `loop.passes` before sending it.
* Plain and looped conversations share nothing in the prompt cache, even under one `prompt_cache_key`: each kind keeps its own history. A conversation that switches starts from an empty cache, so choose per task and not per turn.
* The extra state takes about 1 GiB per GPU at 65536 tokens and four 170K slots. Prompts then run in chunks of up to 2048 tokens instead of 4096, and a looped prompt in chunks of 128, so its prefill is several times slower. `diagnostics/check-loop-on-request` compares both kinds with servers of one kind.

`CITRON_POLL=0` makes Citron sleep instead of polling while it waits for short GPU runs. That frees a CPU core per GPU during decoding, at some cost in speed.

### Parallel Requests

`--parallel N` keeps N conversations resident on the GPU at once. Like llama-server, the slots split `--context-size`: `--parallel 4` with the default 256K window serves up to 4 × 64K tokens, in about the same VRAM. Requests take turns on the GPU after each 8K-token prefill chunk and every `--slot-quantum` decoded tokens (default 32), so one long prompt no longer blocks short ones. Switching between resident conversations moves their KV and recurrent state within VRAM. Only a conversation that loses its slot is parked in host RAM, as with `--parallel 1`. Requests that are decoding at the same time share one batched GPU step (up to 8 rows), so their combined throughput grows with the number of slots; `--no-batch-decode` turns this off. With DFlash2 (`--draft`), a request speculates while it decodes alone and joins the batched steps while at least `--draft-batch-min` requests (default 2) decode at once; each slot keeps its own drafter context, so speculation resumes when the others finish. `--draft-batch-adapt` (experimental, off by default) lets two or three requests keep speculating in turns while that measures faster than their batched steps. `--langfix` requests batch as well: each row keeps its own language phase. `diagnostics/bench-parallel-slots` measures the difference against a running server.

### Prompt cache metrics

Each request's `timings` include `cache_path`, where its cached tokens came from (`live`: the conversation resident in its slot, `parked`: host RAM, `pin`: a pinned opening, `shared`: another key's parked conversation, `disk`: the disk tier, `none`), and `cache_reason`, why its prompt was or was not served whole: `hit`; `diverged`, with `cache_diverged_at` (the first token that differs from the cached history) and `cache_restored_at` (the checkpoint it resumed from; the tokens in between are prefilled again); `tools_or_effort_changed` (as diverged, but none of the key's recent requests had this reasoning effort and tool list); `key_busy` (another request was using the same key); `evicted`; `key_not_found`; `no_key`; or `cache_prompt_false`. The server's log line for each request shows the same. `GET /metrics` gives totals in Prometheus text format, and `/props` the same under `prompt_cache`: prompt tokens cached and computed, requests by path and reason, tokens recomputed between divergence and checkpoint, parks and restores, evictions by cause (`count`, `bytes`, `replaced`, `pin`), keys released, divergences of a key's history and the cached tokens they discard, pins made and used, and the bytes and entries parked and pinned.

### Prompt cache behaviour

The last bits of a model's arithmetic depend on how a prompt is split into GPU dispatches, which by default depends on what the cache restored, so at `--temperature 0` the same prompt can give a different reply. `--stable-prefill` splits every prompt at the same points and resumes only from them, every 2048 tokens, so the prompt's logits are the same on a fresh server and on a busy one. The tokens past the last such point, including earlier replies, are prefilled again. It does not cover decoding: with `--draft`, the drafter picks how many tokens to verify at once from measured times.

Agents that share one `prompt_cache_key` (a harness stage and the subagents it runs) each keep their own history: a request continues the history under its key that it shares most with, and one that would discard more than half of it starts another branch in an empty slot, or parks the other branch first. Up to 4 branches per key stay parked. A conversation with a new key also starts from another key's parked conversation that opens the same way: it copies that conversation's rows up to its last checkpoint within the shared opening (`cache_path` `shared`), and the other conversation stays parked for its own key; `--no-share-prefixes` turns this off. Near the end of each prompt (the last 16384 tokens), prefill also saves a checkpoint every 2048 tokens, so a later request that rewrites a recent message rolls back at most 2048 tokens.

`--pin-prefixes N` (0 by default, which keeps none) also keeps up to N openings for good, such as a long system prompt with its tools. Any conversation then starts there, with or without a key, and the result is the same as computing the opening. An opening is pinned at a multiple of 8192 tokens once conversations of two keys have computed it. Where a new conversation shares at least 2048 tokens with one of another key, the place where they part is pinned at once (not with `--no-share-prefixes`). Up to 3N shorter openings of 2048, 4096 and 6144 tokens are kept besides.

* One conversation that is read again does not count as two if it has a key. Without a key, two prompts that go on differently after the opening do, and so do two requests of one key that run at the same time.
* When places run out, the pins at multiples of 8192 tokens inside a longer one go first, so that a long opening keeps one place, and then the one that was not used for longest. Those that a client asked for (below) go after all others, but one place is always left for the server's own choice, unless N is 1. N should cover the long openings in use at one time.
* Pins count toward `--cache-size` and are the last to go when room is short. One that would take more than a quarter of it is not made, and neither is one with an image. With `--stable-prefill`, pins end at multiples of 2048 tokens. Plain and looped conversations have pins of their own. Pins do not survive a restart, and there are none with `--cache-storage file`. `diagnostics/check-shared-cache` compares the logits after a pin with those of a cold prefill.

Agents that start at the same time with the same opening each prefill it. To prefill it once, send the messages they share first, with `"n_predict": 0, "citron": {"cache_pin": true}` (or `max_tokens: 0`, only together with `cache_pin`). The server reads the prompt up to the reply's turn, pins it and answers without generating. Then start the agents, with any key. The pin belongs to no key, and a conversation that already holds the opening stays as it is.

* Where the shared text is only the start of a message, give the number of tokens to pin instead, `"cache_pin": 30000`, counted from the start of the prompt. The server reads no more than that. More than the prompt has stands for `true`.
* `timings.cache_pinned_tokens` says how many tokens the pin holds. 0 means there is none: the server has no room for pins, the opening is shorter than 1024 tokens or holds an image, or its pin would take more than a quarter of the cache. The prompt was then read as usual, under its own key.
* An agent starts from the pin only if its prompt begins with all of it, with the same tools and reasoning effort.

Or let the server see to it with `--hold-openings SECONDS` (0 by default, which is never; it needs `--pin-prefixes`). A new conversation then waits, for at most so long, while a request in another slot is still reading an opening that both share and the cache does not hold (2048 tokens or more). That request pins the opening when it gets to its end, and the new one starts there. The one that waits keeps its slot, which reads nothing meanwhile; it would have read the same tokens there, by turns with the other request, so both are done sooner. If the request that reads is cancelled or fails, one of those that wait reads the opening and the others wait for that one. 30 seconds are enough for an opening of 40,000 tokens. `timings.cache_held_ms` says how long a request waited.

When a stage or an agent is done, `POST /v1/cache/release` with `{"prompt_cache_key": "KEY"}` makes room at once. The key's parked conversations are dropped, those with `loop_passes: 3` and those on disk included, and one that is still in a GPU slot is the first to make way and is not parked. The reply is `{"released": 1, "bytes": 1043333120}`: how many were dropped and the host memory they held. The next request of the key takes the release back and prefills whatever is gone. `GET /props` lists `cache_release`, `cache_pin` and `cache_pin_tokens` under `citron.features`.

`--cache-sessions N` limits how many conversations the cache holds, 4 by default, often long before `--cache-size` does. `--cache-sessions auto` leaves the limit to the size. With `--cache-park-thin` (off by default), a full cache first drops saved states in the middle of its oldest conversations, and then conversations. More of them stay; one that is rewritten far back computes more again.

With `--cache-disk DIR`, the prompt cache survives restarts: when the server stops (SIGINT or SIGTERM) it writes its resident and parked conversations to DIR for up to 10 seconds, and after it starts again, a request whose conversation is there loads it instead of prefilling (`cache_path` `disk`). Entries are only used by the same model and drafter files, expire after `--cache-disk-ttl` hours (24 by default), and the oldest go first beyond `--cache-disk-size` MiB (65536 by default). A server killed without a chance to stop writes nothing.

### Reasoning budget, thinking switches and forced tool calls

A chat request may hold the reasoning to a budget as llama-server does: `reasoning_budget_tokens` (or `thinking_budget_tokens`) is the number of tokens the model may reason before Citron writes `reasoning_budget_message` (if any) and `</think>` for it, after which the model answers in the same reply. `-1` means no limit and `0` closes the thinking block at once. Forced tokens are part of the reply and of `usage.completion_tokens`; `usage.completion_tokens_details.reasoning_tokens` counts the tokens of the thinking block.

The reasoning effort comes from `reasoning_effort` or `chat_template_kwargs.reasoning_effort` (`off`, `low`, `high`, `xhigh`; `none` and `minimal` are read as `off` and `low`). `chat_template_kwargs.enable_thinking: false` or `reasoning_effort: "none"` turns thinking off for one reply without changing the prompt's first line, which keeps naming the server's effort: the reply starts with an empty thinking block, takes the sampling defaults of `off`, and the conversation's cached prefix still serves it. `reasoning_effort: "off"` writes `off` into the first line, as before. `tool_choice` may be `auto`, `none`, `required` or a named function: `required` makes the answer start with `<tool_call>` and a named function with its `<function=NAME>` too, after any reasoning; `none` keeps the tool list in the prompt and never samples `<tool_call>`. `--no-stable-header` restores the earlier behaviour, where thinking off writes `off` into the first line and `none` leaves the tools out.

Each request's log line starts with the local time and adds a short hash of its key, its effort, its reasoning tokens (and whether the budget ended them), its drafter's accepted proposals and batched tokens, and hashes of its first 2K, 4K, 8K and 16K tokens, so that openings that conversations share can be counted. `GET /metrics` also gives prefill and decode seconds, generated tokens by phase, replies whose budget ended their reasoning, and busy and idle slots.

### Dashboard and 24-hour request log

`/dashboard` (for example `http://127.0.0.1:8080/dashboard`) is a live page of the server: requests running now with their phase (queued, prefill with progress, decode), prompt and cached tokens and prefill and decode speed; tiles for the chosen window (15 minutes to 24 hours) with requests, token cache hit rate, prefill speed, median decode speed per request, tokens generated per second, and time to first token; charts of generation and prefill throughput, cache hit rate, busy slots and finished requests over time; requests by cache outcome; and the newest finished requests, each with its cache outcome, speeds, queue wait and duration. It reads `GET /stats?minutes=N`, which returns the same numbers as JSON.

Every finished request (and every cancelled or failed one) is recorded, with a snapshot of the server each minute, for the last 24 hours (`--request-log-hours N`). Without `--request-log DIR` the record is kept in memory only. With it, the records also go to hourly files `DIR/requests-YYYYMMDD-HH.jsonl` (UTC hours, one JSON object per line) and the server's own log to `DIR/server-YYYYMMDD-HH.log`; files older than the retention are deleted, and a restarted server reads the records back, so the dashboard keeps its history. `GET /stats/requests?hours=H&format=jsonl` downloads them (`type=snapshot` for the snapshots, `type=all` for both).

### Command-line Mode

Without `--listen`, Citron reads a prompt from stdin and writes its response to stdout.

```sh
echo 'What is the purpose of HTTP caching?' | bin/citron --model /path/to/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf
```

## Frequently Asked Questions

### Any plan to support other models or video cards?

No. But you can fork the repository and have an AI agent adjust the code. Forks are listed on the [wiki](https://github.com/kazuho/citron/wiki).

Citron takes a minimalist approach. It is easy for the agents to vibe code support for new models or GLSL shaders optimized for each deployment.
