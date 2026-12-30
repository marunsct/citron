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

Install Ruby 3.2 or newer and its development headers, Rake, CMake, GNU Make, C and C++ compilers with OpenMP, Vulkan headers and loader, `glslc`, SPIR-V Tools, Git LFS, and `unzip`. The server also requires the Ruby `webrick` gem (`bundle install` installs it, Rake and Minitest). The `glslc` of Ubuntu 24.04 (shaderc 2023.8) is too old for 12 of the shaders; the LunarG Vulkan SDK has a newer one.

From the checkout, build Citron with the following commands:

```sh
git submodule update --init
rake doctor
rake
```

`rake doctor` checks the tools and libraries first and says what is missing. `rake test` runs the tests, which need no GPU and no model, and `rake gpu_checks` lists [those that do](docs/gpu-checks.md). The server's first log line and `citron.build` in `GET /props` name the commit, `glslc` and Ruby it runs with.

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

Use that base URL in your client. Get the model ID from `GET /v1/models` and send messages to `POST /v1/chat/completions`. For browser access, open the [bundled chat UI](http://127.0.0.1:8080/). Without a built UI (`rake chat_ui`), the server warns and serves the API and the dashboard.

To listen on another port, use `--listen 9000`. A port alone binds to loopback. Use `--listen HOST:PORT` to choose an address. The API accepts requests without authentication unless you start it with `--api-key-file FILE`; do that before others can reach it ([docs/clients.md](docs/clients.md#a-server-that-others-can-reach)).

Claude Code and Codex can use the server too, through `POST /v1/messages` and `POST /v1/responses`: [docs/clients.md](docs/clients.md) has their settings.

Reasoning defaults to `high`. Use `--reasoning off|low|high|xhigh` to change it. Both decoders use the [sampling defaults recommended by Unsloth](https://unsloth.ai/docs/jp/moderu/qwen4), including temperature 1.0 with reasoning on and 0.7 with reasoning off. See `bin/citron --help` or [docs/options.md](docs/options.md) for all options.

### Running a Server

Say how many requests each GPU runs at once and how long each may get. This serves eight requests of up to 170,000 tokens on two cards:

```sh
bin/citron --list-gpus
bin/citron --listen --model "$gguf" --draft "$draft_gguf" --gpu 1,2 --slots 4x170000
```

`--preset agents-8` stands for these slots, and `agents-12`, `agents-16` and `long` for [others](docs/config.md#presets). The options can also come from a file: `bin/citron --config citron.yml`. A flag beats the file, the file beats the preset. Add `--print-config` to see every setting, where it comes from, and how much GPU memory the server will take, without starting it. A server that would not fit its GPUs says so before it loads the model, and what would help. [docs/config.md](docs/config.md) describes all of this.

### Concurrent Requests

The server runs one request on the GPU at a time and queues the rest in arrival order, unless a request [says how urgent it is](docs/api.md#priority). Up to `--queue-depth` requests (default 8) wait; beyond that the server answers `503` with `Retry-After: 1` (`--retry-after SECONDS` changes it, and `--retry-after auto` estimates it from the queue, at most 30). A queued request whose client disconnects leaves the queue without running, and a running one stops at its next turn (closing just the sending side counts as disconnecting). Request bodies over 64 MiB are refused with `413`; fields sent as `null` count as unset. `GET /slots` reports `n_queued`. A streamed request sends `: queued N` comments while it waits (N requests ahead), or, with `return_progress`, chunks carrying `queue_position`. Response timings include `queue_ms`. Requests can change `top_k` (up to 64; 0 or more than 64 reads as 64), temperature and penalties freely: the GPU graph is recorded once and these settings apply per request.

An error is an object with `message`, `type` and `code`. A request the server cannot take gets `400` with type `invalid_request_error` and code `invalid_request`, and `param` where one field is to blame; `unsupported_parameter` means that leaving out `param` would help, and `context_length_exceeded` comes with `prompt_tokens` and `context_size`. A failure of the engine gets `500` with type `server_error`, or an `error` event in a stream, and its cause is in the server's log. Every completion reply carries an `X-Request-Id`, the name the logs know it by. [docs/api.md](docs/api.md) lists the errors and what a client should do about each.

### DFlash2 Drafter

For speculative decoding, download gufo-org’s BF16 GGUF conversion of RadixArk’s Qwen4-35B-A3B drafter. [Download the BF16 GGUF](https://huggingface.co/gufo-org/Qwen4-35B-A3B-DFlash2-GGUF/resolve/66d7eb473e4a26ce6331e7cf78a2551b439e341a/Qwen4-35B-A3B-DFlash2-BF16.gguf) · [Original RadixArk checkpoint](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)

From the download directory, use llama.cpp’s `llama-quantize` to convert the drafter to Q8_0 while keeping its selector tables in BF16.

```sh
draft_gguf="$PWD/Qwen4-35B-A3B-DFlash2-Q8_0.gguf"
llama-quantize --tensor-type 'selector_.*=bf16' Qwen4-35B-A3B-DFlash2-BF16.gguf "$draft_gguf" q8_0
```

Add `--draft "$draft_gguf"` to the `bin/citron` command to enable DFlash2. `diagnostics/check-draft-gguf FILE` says whether another drafter's file would load. `--draft-copy` also drafts by copying from the conversation, for replies that repeat what they read ([docs/output.md](docs/output.md#drafting-by-copying)).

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
* A request with `loop_passes: 3` may hold up to the number of tokens given to `--loop-on-request` (default 65536), prompt and reply together. Each GPU runs one such request at a time. It takes turns with the others, `--slot-quantum` tokens at a time (`--loop-quantum` sets another number for it), and speculates with `--draft` whoever else decodes (`--no-loop-draft` turns that off).
* The server never answers with another number of passes than asked for. It returns 400 `loop_unsupported` when it cannot run that many, 400 `loop_context_exceeded` when the prompt is too long, and 503 `loop_busy` with `Retry-After` when every GPU already has a looped request. `--loop-queue N` (0 by default) lets N more wait in line instead, where others may pass them; `/props` counts them in `loop.queued`. Every reply names its passes in `timings.loop_passes`. An older server ignores the field, so check that `GET /props` lists 3 under `loop.passes` before sending it.
* Plain and looped conversations share nothing in the prompt cache, even under one `prompt_cache_key`: each kind keeps its own history. A conversation that switches starts from an empty cache, so choose per task and not per turn.
* The extra state takes about 1 GiB per GPU at 65536 tokens and four 170K slots. Prompts then run in chunks of up to 2048 tokens instead of 4096, and a looped prompt in chunks of 128, so its prefill is several times slower. `diagnostics/check-loop-on-request` compares both kinds with servers of one kind.

`CITRON_POLL=0` makes Citron sleep instead of polling while it waits for short GPU runs. That frees a CPU core per GPU during decoding, at some cost in speed.

### Parallel Requests

`--parallel N` keeps N conversations resident on the GPU at once. Like llama-server, the slots split `--context-size`: `--parallel 4` with the default 256K window serves up to 4 × 64K tokens, in about the same VRAM. `--slots 4x65536` says the same per slot. Requests take turns on the GPU after each 8K-token prefill chunk and every `--slot-quantum` decoded tokens (default 32), so one long prompt no longer blocks short ones. Switching between resident conversations moves their KV and recurrent state within VRAM. Only a conversation that loses its slot is parked in host RAM, as with `--parallel 1`. Requests that are decoding at the same time share one batched GPU step (up to 8 rows), so their combined throughput grows with the number of slots; `--no-batch-decode` turns this off. With DFlash2 (`--draft`), a request speculates while it decodes alone and joins the batched steps while at least `--draft-batch-min` requests (default 2) decode at once; each slot keeps its own drafter context, so speculation resumes when the others finish. `--draft-batch-adapt` (experimental, off by default) lets two or three requests keep speculating in turns while that measures faster than their batched steps. `--batch-speculate` (prototype, off by default) lets two to four decoding requests speculate together instead: one drafter pass drafts a block for each, and one verification pass checks every block, so the batched step's weight reads serve several tokens per request. `diagnostics/check-batch-speculation` and `diagnostics/check-batch-drafting` check that both passes match each request's own speculation. `--langfix` requests batch as well: each row keeps its own language phase. `diagnostics/bench-parallel-slots` measures the difference against a running server.

### Several GPUs

With `--listen`, `--gpu` also takes a list such as `--gpu 1,2`. `--gpu all` names every RDNA3 card. Each GPU then holds its own copy of the model with `--parallel` slots, and one endpoint serves them all. Every copy loads at startup, one after another, and the endpoint serves requests as soon as the first is ready. A GPU that fails to load is left out and tried again later (see [When a GPU fails](#when-a-gpu-fails)).

GPUs may have different slots, such as `--slots 1=4x170000,2=8x85000` (or `--preset mixed`): long conversations then go to the large slots and the others wherever there is room. [docs/config.md](docs/config.md#different-slots-for-each-gpu) says how requests are placed.

You can take a GPU out while the server runs and use the card for something else: `POST /admin/gpus/2/drain` lets its requests end, moves its conversations to the shared cache and frees its memory; `/resume` brings it back. See [docs/operations.md](docs/operations.md#take-a-gpu-out-and-bring-it-back).

A waiting request goes to the GPU with the fewest active requests; on a tie it goes to the GPU listed first, so list the GPU on the fastest PCIe link first. A returning conversation goes back to the GPU that still holds it, found by `prompt_cache_key` (or `x-conversation-id`) or, without a key, by matching the start of the prompt. It moves to a less busy GPU only when its home GPU has at least two more active requests, plus one per 64K tokens of conversation. A move parks the conversation in host RAM and resumes it on the other GPU without prefilling it again.

All GPUs park conversations in one shared store in host RAM. `--cache-size` reserves it (10240 MiB by default with a list), and `--cache-size-max` lets it grow up to that limit (20480 MiB by default) while more than 4 GiB of RAM stays available. `--cache-sessions` counts sessions per GPU (4 by default), and `--cache-sessions auto` leaves the limit to the size alone, for example `--cache-size 40960 --cache-sessions auto`. If you set a size, the server says at startup when the count binds long before it. A full cache drops its oldest conversations; with `--cache-park-thin` (off by default) it first drops saved states in the middle of the oldest ones, so that about a third more conversations stay, and a rewrite far back in one of those prefills more. While a GPU has no requests, it copies its idle conversations into the store a few thousand tokens at a time (`--cache-sync`, on by default with a list), so that parking or moving one later only adds what changed since. `--no-cache-sync` turns this off; it also works with one GPU, and does nothing with `--cache-storage file`.

With `--pin-prefixes N`, Citron keeps up to N prompt openings that several conversations share, such as a long system prompt and tool list. Once two conversations that go on differently have prefilled the same opening, it is saved at its last 8192-token boundary, and every later conversation that starts with it, on any GPU and with or without a key, starts from the saved copy instead of prefilling it. The result is the same as prefilling. Openings of 2048, 4096 and 6144 tokens are pinned the same way, once conversations of two keys that go on differently have both started with them, and up to 3N of these short pins are kept besides the N longer ones. Pins share the cache's memory and are off by default (0).

A conversation with a new key also starts from another key's parked conversation that opens the same way: it copies that conversation's rows up to its last checkpoint within the shared opening (`cache_path` `shared`), and the other conversation stays parked for its own key. With pins on, when a new conversation shares at least 2048 tokens with another key's conversation (parked or resident on any GPU), its prefill stops where the two part and that opening is pinned at once, so a third conversation that opens the same way starts from it. `--no-share-prefixes` turns both off.

The last bits of a model's arithmetic depend on how a prompt is split into GPU dispatches, which by default depends on what the cache restored, so at `--temperature 0` the same prompt can give a different reply. `--stable-prefill` splits every prompt at the same points and resumes only from them, every 2048 tokens, so the prompt's logits are the same on a fresh server and on a busy one. The tokens past the last such point, including earlier replies, are prefilled again. `--stable-prefill 512` (or 1024) uses a finer grid: less is prefilled again on each turn, but a cold prompt is read in smaller dispatches. With `--draft`, the drafter reads every prompt token under `--stable-prefill`; `--stable-prefill-draft-window` feeds it only the last 2048, as without it. It does not cover decoding: with `--draft`, the drafter picks how many tokens to verify at once from measured times.

Agents that share one `prompt_cache_key` (a harness stage and the subagents it runs) each keep their own history: a request continues the history under its key that it shares most with, and one that would discard more than half of it starts another branch in an empty slot, or parks the other branch first. The store keeps up to 4 branches per key. A new agent also leaves a parked branch where it is: it copies the opening they share (`cache_path` `shared`), and the other agent finds its whole history when it returns. `--no-protect-siblings` lets it take that branch out and drop the rest, as before. Near the end of each prompt (the last 16384 tokens), prefill also saves a checkpoint every 2048 tokens, so a later request that rewrites a recent message rolls back at most 2048 tokens.

With `--cache-disk DIR`, the prompt cache survives restarts: when the server stops (SIGINT or SIGTERM) it writes its resident and parked conversations and its pins to DIR for up to 30 seconds (`--cache-disk-save-seconds`), and after it starts again, a request whose conversation is there loads it instead of prefilling (`cache_path` `disk`). Entries are only used by the same model and drafter files, expire after `--cache-disk-ttl` hours (24 by default), and the oldest go first beyond `--cache-disk-size` MiB (65536 by default). A server killed without a chance to stop writes nothing. With `--cache-disk-overflow GIB`, conversations of a key that are evicted from RAM while the server runs (by the session count or the memory budget) are written to DIR too, up to GIB an hour, and a later request of the key loads them (`cache_path` `disk`); `/metrics` counts them in `citron_prompt_cache_disk_overflows_total`. A conversation is often near 1 GB, so the allowance bounds the disk wear; it is 0 (off) by default. `/props` reports each GPU's state under `replicas`, and `/slots` gives each slot's `gpu`. With `CITRON_PROFILE=1`, each GPU thread prints its own totals each time it runs out of work; `GET /metrics` reports the same totals since the start without it.

A harness can tell the cache what it knows ([docs/api.md](docs/api.md#prompt-cache)): `POST /v1/cache/release` says that a conversation is finished, so that its room goes to those that may return, and `"citron": {"cache_pin": true}` on a request with `n_predict: 0` reads and pins an opening before the agents that share it start. `/props` lists `cache_release` and `cache_pin` under `citron.features`.

### When a GPU fails

One failure is not seen by clients. The GPU is set up again, and every request it was running goes to the front of the queue and runs once more, on another GPU if there is one. Only a stream that has already sent part of its reply ends with an error event.

After three failures in a row the GPU goes out of service: requests go to the others, `GET /health` says `degraded`, and the server's log has a line with `OUT OF SERVICE`. It is loaded again every 60 seconds until that works, but only while the memory that the server planned to take is free there. A success in between starts the count again, and one request that fails over and over counts once, or not at all if a second GPU failed on it too. Only errors that the device reports count: an error in the engine itself ends the request that met it with `500`, and only the requests beside it run again. This also covers a GPU that could not load at startup, such as while another program held its memory. `--gpu-fail-after N` changes the three (0 keeps a failing GPU in service) and `--gpu-retry SECONDS` the 60 (0 never tries again). For example, `--gpu-fail-after 2 --gpu-retry 30`.

`GET /health` answers `200` while any GPU serves or still loads, with a `status` of `ok`, `loading` or `degraded` and the state of each GPU, and `503` when none can serve (`failed`) or the server is stopping (`stopping`). `GET /metrics` has `citron_replica_state`, `citron_gpu_failures_total` and `citron_requests_requeued_total`.

### Troubleshooting

* **`503` with code `queue_full`.** Every slot is busy and `--queue-depth` requests wait. `citron_refusals_total{reason="queue_full"}` in `GET /metrics` and the status `refused` on the dashboard say how often. A client should wait for `Retry-After` and send the request again. If it happens often, raise `--queue-depth` to let more wait, or `--parallel` to run more.
* **One card failed.** `GET /health` names the card and its last error. `GPU memory is full` means that another program holds its memory, or that the settings do not fit: close the program and the card comes back by itself, or lower `--context-size`. `Vulkan returned -4` means that the driver lost the card, and the kernel log says why. If the log says that a GPU thread stopped, restart the server.

### Prompt cache metrics

Each request's `timings` include `cache_path`, where its cached tokens came from (`live`: the conversation resident in its slot, `parked`: the host-RAM store, `pin`: a pinned opening, `shared`: another key's parked conversation, `disk`, `none`), and `cache_reason`, why its prompt was or was not served whole: `hit`; `diverged`, with `cache_diverged_at` (the first token that differs from the cached history) and `cache_restored_at` (the checkpoint it resumed from; the tokens in between are prefilled again); `tools_or_effort_changed` (as diverged, but the key's previous request had another reasoning effort or tool list); `key_busy` (another request was using the same key); `evicted`; `key_not_found`; `no_key`; or `cache_prompt_false`. `cache_part` names the message that changed (its place among the messages, its role and its tool), `cache_cause` says how, such as `reply_resent_differently` or `tools_changed`, and `cache_lost_tokens` how many tokens were prefilled for it that the cache would have served otherwise; [docs/api.md](docs/api.md#why-a-prompt-missed-the-cache) lists the causes. `--cache-explain-text` (off by default) also keeps the text around the last 50 such places in memory, for `curl http://127.0.0.1:8080/stats/misses/text` on the server's machine; it is never logged. The server's log line for each request shows the same. `GET /metrics` gives totals in Prometheus text format, and `/props` the same under `prompt_cache`: prompt tokens cached and computed, requests by path and reason, tokens recomputed between divergence and checkpoint, parks, restores, pin restores and moves between GPUs, evictions by cause (`count`, `bytes`, `replaced`, `shadow`, `pin`), divergences of a key's history and the cached tokens they discard, tokens lost by cause (`citron_prompt_cache_lost_tokens_total`), prompt tokens computed while another GPU slot held them (`citron_prompt_cache_duplicate_opening_tokens_total`), and the store's bytes and entries.

### Reasoning budget, thinking switches and forced tool calls

A chat request may hold the reasoning to a budget as llama-server does: `reasoning_budget_tokens` (or `thinking_budget_tokens`) is the number of tokens the model may reason before Citron writes `reasoning_budget_message` (if any) and `</think>` for it, after which the model answers in the same reply. `-1` means no limit and `0` closes the thinking block at once. Forced tokens are part of the reply and of `usage.completion_tokens`; `usage.completion_tokens_details.reasoning_tokens` counts the tokens of the thinking block.

The reasoning effort comes from `reasoning_effort` or `chat_template_kwargs.reasoning_effort` (`off`, `low`, `high`, `xhigh`; `none`, `minimal` and `medium` are read as `off`, `low` and `high`). `chat_template_kwargs.enable_thinking: false` or `reasoning_effort: "none"` turns thinking off for one reply without changing the prompt's first line, which keeps naming the server's effort: the reply starts with an empty thinking block, takes the sampling defaults of `off`, and the conversation's cached prefix still serves it. `reasoning_effort: "off"` writes `off` into the first line, as before. Within one `prompt_cache_key`, thinking off keeps the effort the key's last prompt named (not only the server's), and a lower effort than that (such as `low` after `high`) keeps it too when the request sets a reasoning budget, which then bounds the reasoning: the conversation's cached prefix serves the request, and the lower effort's sampling defaults apply. A higher effort, or a lower one without a budget, writes its own line. `tool_choice` may be `auto`, `none`, `required` or a named function: `required` makes the answer start with `<tool_call>` and a named function with its `<function=NAME>` too, after any reasoning; `none` keeps the tool list in the prompt and never samples `<tool_call>`. `--no-stable-header` restores the earlier behaviour, where thinking off writes `off` into the first line and `none` leaves the tools out. Stop strings apply to the answer, not to the reasoning. A tool call the model writes before closing its reasoning counts if the reply ends on it; if the reasoning goes on, it stays reasoning text.

Each request's log line starts with the local time and adds a short hash of its key, its effort, its reasoning tokens (and whether the budget ended them), its drafter's accepted proposals and batched tokens, and hashes of its first 2K, 4K, 8K and 16K tokens, so that openings that conversations share can be counted. `GET /metrics` also gives prefill and decode seconds, generated tokens by phase, replies whose budget ended their reasoning, and busy and idle slots. It also gives each GPU thread's time since the server started, whether or not `CITRON_PROFILE` is set: `citron_gpu_busy_seconds_total`, `citron_gpu_phase_seconds_total` by phase (`prefill`, `cache` for restoring and rewinding conversations, `decode_batched` for steps and speculation rounds shared by several requests, `decode_alone` for a request decoding by itself, and `other`, mostly host work between steps), and `citron_gpu_section_seconds_total` and `citron_gpu_section_calls_total` by the sections `CITRON_PROFILE=1` prints (such as `step/rows 4`, with the steps of 4 rows). A request's batched tokens include those decoded in batch speculation rounds.

### Early ends, broken tool calls and guided output

A tool call whose `</tool_call>` is missing at the end of a reply counts as a call if its `<function=...>` block is whole (`--tool-call-recovery off|safe|lenient`, default `safe`). `--thinking-guard` keeps a reply from ending inside its reasoning, and `--reasoning-budget N` sets a budget for requests without one. `POST /v1/chat/completions/control` with `{"id": ID, "action": "reasoning_end"}` closes the thinking block of a running request. `--guided-output` accepts `response_format` with `json_object` or `json_schema` and holds strict and required tool calls to their schemas, choosing among the 64 likeliest tokens; `/props` then lists `guided_output`. `GET /metrics` counts replies by what they held (`citron_replies_total`) and tool calls by what became of them (`citron_tool_calls_total`). [docs/output.md](docs/output.md) describes these options, their limits and the metrics.

### Dashboard and 24-hour request log

`/dashboard` (for example `http://127.0.0.1:8080/dashboard`) is a live page of the server: requests running now with their phase (queued, moving, waiting for the GPU, restoring, prefill with progress, decode), prompt and cached tokens and prefill and decode speed; tiles for the chosen window (15 minutes to 24 hours) with requests, token cache hit rate, prefill speed, median decode speed per request, tokens generated per second, and time to first token; charts of generation and prefill throughput, cache hit rate, busy slots and finished requests over time; requests by cache outcome; and the newest finished requests, each with its cache outcome, speeds, queue wait and duration. It reads `GET /stats?minutes=N`, which returns the same numbers as JSON.

Each record says where the request's time went: waiting for a slot, for the GPU, for others' prompts, or its own work. The reply's `timings` say the same, and `/metrics` has histograms of it and how full the slots were. [docs/observability.md](docs/observability.md) describes every field and metric. To find a request again, name it with an `X-Citron-Label` header, `citron.label` in the body or OpenAI's `user`.

Every finished request is recorded, and so is every cancelled, failed or refused one (status `refused`, with the reason in `refusal`; at most 60 refusals a minute, while `citron_refusals_total` counts all), with a snapshot of the server each minute, for the last 24 hours (`--request-log-hours N`). Without `--request-log DIR` the record is kept in memory only. With it, the records also go to hourly files `DIR/requests-YYYYMMDD-HH.jsonl` (UTC hours, one JSON object per line) and the server's own log to `DIR/server-YYYYMMDD-HH.log`; files older than the retention are deleted, and a restarted server reads the records back, so the dashboard keeps its history. `GET /stats/requests?hours=H&format=jsonl` downloads them (`type=snapshot` for the snapshots, `type=all` for both).

### Command-line Mode

Without `--listen`, Citron reads a prompt from stdin and writes its response to stdout.

```sh
echo 'What is the purpose of HTTP caching?' | bin/citron --model /path/to/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf
```

## Frequently Asked Questions

### Any plan to support other models or video cards?

No. But you can fork the repository and have an AI agent adjust the code. Forks are listed on the [wiki](https://github.com/kazuho/citron/wiki).

Citron takes a minimalist approach. It is easy for the agents to vibe code support for new models or GLSL shaders optimized for each deployment.
