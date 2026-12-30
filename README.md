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

## Quick start

Pass the first shard with `--model`; Citron finds the second in the same directory.

```sh
gguf=/path/to/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf
bin/citron --listen --model "$gguf"
```

This serves one request at a time at `http://127.0.0.1:8080`:

| Address | What |
| --- | --- |
| `http://127.0.0.1:8080/v1` | The base URL for OpenAI-compatible clients. `GET /v1/models` has the model ID |
| `http://127.0.0.1:8080/dashboard` | [What the server does, and how well](#the-dashboard) |
| `http://127.0.0.1:8080/` | The chat UI, if it was built (`rake chat_ui`) |

A server for several agents on two cards looks like this: eight requests at once, of up to 170,000 tokens each, with a [drafter](#a-drafter), a large prompt cache, and a day of request records.

```sh
bin/citron --listen --gpu 1,2 --slots 4x170000 --model "$gguf" --draft "$draft_gguf" \
  --cache-size 40960 --cache-sessions 16 --pin-prefixes 8 --stable-prefill --request-log ~/citron-logs
```

`bin/citron --help` lists the options, and [docs/options.md](docs/options.md) says more about each. Without `--listen`, Citron reads a prompt from stdin and writes the reply to stdout:

```sh
echo 'What is the purpose of HTTP caching?' | bin/citron --model "$gguf"
```

## Running a server

* **See what fits first.** `--list-gpus` shows the cards, and `--print-config` with the options you would start with shows every setting, where it comes from, and the GPU memory it takes, without starting. A server that would not fit says so before it loads the model.
* **Slots.** `--slots 4x170000` gives each GPU 4 conversations of up to 170,000 tokens. `--preset agents-8` stands for that, `agents-12` and `agents-16` for more and shorter ones. GPUs may differ. The options can also come from a file (`--config citron.yml`). [docs/config.md](docs/config.md)
* **More requests than slots.** Eight more wait in line (`--queue-depth`), and others get `503` with `Retry-After`. A request can say that it is urgent, and a slot can be kept for those, so that a chat does not wait for the agents. Requests on one GPU take turns and share decode steps. [docs/scheduling.md](docs/scheduling.md)
* **Several GPUs.** `--gpu 1,2` serves a copy of the model on each behind one endpoint. If one fails, the other goes on. You can take a card out and bring it back while the server runs, from the dashboard or by a request. [docs/operations.md](docs/operations.md)
* **Others on the network.** `--listen HOST:PORT` binds to another address than loopback. Nobody is asked for a password unless you start the server with `--api-key-file FILE`: do that first. [docs/clients.md](docs/clients.md#a-server-that-others-can-reach)
* **As a service**, with a clean stop: [docs/operations.md](docs/operations.md#as-a-systemd-service)

### A drafter

DFlash2 drafts tokens that the model then only has to check, which is faster (see the table at the top). Download gufo-org's [BF16 GGUF](https://huggingface.co/gufo-org/Qwen4-35B-A3B-DFlash2-GGUF/resolve/66d7eb473e4a26ce6331e7cf78a2551b439e341a/Qwen4-35B-A3B-DFlash2-BF16.gguf) of RadixArk's [drafter](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2), and use llama.cpp's `llama-quantize` to convert it to Q8_0 with its selector tables in BF16:

```sh
draft_gguf="$PWD/Qwen4-35B-A3B-DFlash2-Q8_0.gguf"
llama-quantize --tensor-type 'selector_.*=bf16' Qwen4-35B-A3B-DFlash2-BF16.gguf "$draft_gguf" q8_0
```

Then add `--draft "$draft_gguf"`. `diagnostics/check-draft-gguf FILE` says whether another drafter's file would load. `--draft-copy` also drafts by copying from the conversation, for replies that repeat what they read ([docs/output.md](docs/output.md#drafting-by-copying)).

### Other options

* **Reasoning** defaults to `high`; `--reasoning off|low|high|xhigh` changes it. The [sampling defaults](https://unsloth.ai/docs/jp/moderu/qwen4) are Unsloth's, with temperature 1.0 while reasoning is on and 0.7 while it is off. [@raspy135 reported](https://x.com/raspy135/status/2129447779777015836) better scores on GPQA Diamond and AIME 2024 with a higher temperature during reasoning: try `--reasoning-temperature 0.9 --temperature 0.6`.
* **Images.** Download the [vision projector (903 MB)](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/resolve/main/mmproj-Qwen4-35B-A3B-BF16.gguf) and pass it with `--mmproj FILE`. Messages can then have `image_url` parts with base64 data URLs. The CPU encodes them.
* **Mixed languages.** `--langfix` reduces unintended switches of language in the answer, not in the reasoning. [Qwen4 LangFix](https://github.com/yi-sudo/qwen4-langfix)
* **Three passes** through the looped layers, for every request or for those that ask: [docs/looping.md](docs/looping.md)

## The dashboard

`/dashboard` opens with four questions and the answers for the last 15 minutes to 24 hours: is the server full, why are requests slow, why does the cache miss, and what should be changed. Below are

* the slots of each GPU now, with what each request does and how long others kept it waiting,
* a timeline of who held which slot, waits and stalls included,
* speeds, and where the time of all requests went,
* cache misses by what changed, with the tokens that each cost,
* every request of the last 24 hours, with a sentence on why it took as long as it did,
* temperature, power, memory and PCIe link of the cards.

The same numbers come as JSON (`/stats/...`) and for Prometheus (`/metrics`). [docs/observability.md](docs/observability.md) describes the page and every number. `--request-log DIR` keeps the records and the server's log across restarts. To find requests again, name them with an `X-Citron-Label` header, `citron.label` in the body or OpenAI's `user`.

To see the page without a GPU: `rake dashboard_demo`. `rake dashboard_preview` writes it with made-up data into one file, `build/dashboard-preview.html`, for people who have no server.

## The prompt cache

The server keeps the state of each conversation, so that a turn computes only what is new. Send a `prompt_cache_key` for each conversation. On a second GPU or after a few other conversations it still finds its history, in host memory or, with `--cache-disk DIR`, on disk after a restart.

* `--cache-size` and `--cache-sessions` say how much it may hold.
* `--pin-prefixes 8` keeps openings that many conversations share, such as a system prompt with its tools.
* `--stable-prefill` makes the reply to a prompt independent of what was cached.

[docs/cache.md](docs/cache.md) describes it, and [docs/api.md](docs/api.md#prompt-cache) what a client can tell it and why a prompt misses.

## The API

| Endpoint | |
| --- | --- |
| `POST /v1/chat/completions`, `/v1/completions` | As OpenAI's and llama-server's |
| `POST /v1/messages`, `/v1/responses` | For Claude Code and Codex: [docs/clients.md](docs/clients.md) has their settings |
| `GET /health`, `/props`, `/slots`, `/metrics`, `/stats/...` | About the server |

Requests may also set `reasoning_effort` and `reasoning_budget_tokens`, force a tool call, ask for JSON by a schema (`--guided-output`), run three passes (`loop_passes`), go first in the line, and pin or release what the cache holds. Every reply has `timings` that say where its time went. [docs/api.md](docs/api.md) lists the fields and the errors, and [docs/output.md](docs/output.md) what can be done about the shape of a reply.

## Troubleshooting

* **`503` with code `queue_full`**: every slot is in use and the queue is full. Clients should wait and try again; if it happens often, see the dashboard's advice.
* **One card failed**: the dashboard and `GET /health` say which and why. The others serve, and it comes back by itself once it can.
* **Slow, or missing the cache**: open the request on the dashboard.

[docs/operations.md](docs/operations.md#when-something-is-wrong) has more.

## Frequently Asked Questions

### Any plan to support other models or video cards?

No. But you can fork the repository and have an AI agent adjust the code. Forks are listed on the [wiki](https://github.com/kazuho/citron/wiki).

Citron takes a minimalist approach. It is easy for the agents to vibe code support for new models or GLSL shaders optimized for each deployment.
