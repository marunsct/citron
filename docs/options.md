# Options

<!-- Written by `rake docs` from lib/citron/options.rb. Change it there. -->

Every option of `bin/citron`. The same names, without the dashes, work in a [config file](config.md).

## Settings

| Option | What it does | Default |
| --- | --- | --- |
| `--config FILE` | Read options from a YAML file; flags win over it. Keys are the names below. See docs/config.md. | - |
| `--preset NAME` | Apply a named set: agents-8, agents-12, agents-16. The config file and flags win over it. NAME+loop adds looping on request. See docs/config.md for all of them. | - |
| `--print-config` | Print every setting and the memory plan, then exit. Each setting comes with where it is from: a flag, the config file, the preset or the default. Exits with 78 if the plan does not fit a GPU. | - |
| `--list-gpus` | List the GPUs with their memory and link, then exit. | - |

## Model

| Option | What it does | Default |
| --- | --- | --- |
| `--model PATH` | Target GGUF (first shard, required). | - |
| `--draft FILE` | Use a Q8 DFlash2 drafter. | off |
| `--looped FILE` | Use the three-pass Qwen4 adapter (.safetensors). For every request, unless --loop-on-request. | off |
| `--loop-on-request [TOKENS]` | Loop only requests with loop_passes 3, up to TOKENS. With --looped, run three passes only for requests that send loop_passes 3, one at a time per GPU and up to TOKENS of prompt and output each (65536 if left out); the others run the plain model. | off |
| `--[no-]loop-draft` | With --loop-on-request, let looped requests speculate. Needs --draft. | on |
| `--langfix` | Apply LangFix v4 to answer tokens. | off |
| `--mmproj FILE` | Accept images, encoded with this vision projector. | off |

## GPUs and slots

| Option | What it does | Default |
| --- | --- | --- |
| `--gpu INDEX[,INDEX...]\|all` | Vulkan GPUs to use. By default an RX 7900 XTX, else another RDNA3 Radeon. With --listen, a list serves one model replica per GPU behind one endpoint; list the fastest-linked GPU first. all takes every RDNA3 card, the widest PCIe link first. --list-gpus shows the indexes. | the best RDNA3 card |
| `--slots N\|NxTOKENS\|auto` | Requests per GPU at a time, and tokens for each. Conversations that stay on the GPU at once. N alone splits --context-size between them; NxTOKENS gives each that many tokens. GPUs may differ: 1=4x170000,2=8x85000 names them, and 4x170000,8x85000 goes by the order of --gpu. auto takes the most slots (up to 8) of --slot-context tokens that fit. | 1 |
| `--parallel N` | The same as --slots N. | - |
| `--context-size N` | Tokens per GPU, split between its slots. | 262144 |
| `--slot-context TOKENS\|auto` | Tokens per slot, instead of --context-size. auto takes the most that fit with the given --slots, in thousands. | - |
| `--vram-reserve MIB` | GPU memory the plan must leave free. The plan is checked against the memory that is free on each GPU less this. auto (--slots, --slot-context) leaves 512 if this is 0. | 0 |
| `--[no-]vram-check` | Refuse to start if the memory plan does not fit. Checked before the model loads. With --no-vram-check the server starts, and a GPU whose memory runs out fails to load. | on |
| `--[no-]batch-decode` | Decode requests in different slots in one GPU step. | on |
| `--slot-quantum N` | Tokens before a request yields the GPU to another. Decoded tokens before a request yields the GPU to one in another slot. | 32 |
| `--loop-quantum N` | The same for a request with several passes. With --loop-on-request. Looped tokens take longer, so fewer of them make a turn of the same length. | --slot-quantum |
| `--gpu-fail-after N` | Failures in a row that take a GPU out of service. The other GPUs then serve alone. 0 never takes one out. | 3 |
| `--gpu-retry SECONDS` | How often to load a GPU that is out of service. Skipped while other programs hold the memory that the model needs there, unless --no-vram-check. 0 for never. | 60 |

## Queue and scheduling

| Option | What it does | Default |
| --- | --- | --- |
| `--queue-depth N` | Requests that may wait; more get 503. With a preset, twice the number of slots. | 8 |
| `--queue-age-limit SECONDS` | Wait after which a request is as urgent as any. Requests may say how urgent they are (docs/api.md, Priority). One that has waited this long lets nobody else pass, so that none waits for ever. If most wait longer than this anyway, urgent ones gain little: raise it. 0 keeps the line in arrival order. | 30 |
| `--[no-]client-priority-hints` | Heed what coding agents say of urgency. The requests of their subagents then have low priority, and OpenAI's service_tier counts: priority as high, flex as low. Without it only citron.priority and X-Citron-Priority count, which nobody sends unasked. An agent that waits for its subagents gets slower by it while every slot is taken. See docs/clients.md. | off |
| `--reserve-slots N` | Slots that only requests of high priority take. Of all GPUs together. The others run in the rest, so the first chat that sends high priority starts at once beside any number of agents. While that one runs, the others may have all the other slots, and a second chat waits. The slot is idle otherwise: one of eight costs the agents about 6% of their requests per hour (simulated). See docs/operations.md. | 0 |
| `--prefill-turn TOKENS` | Prompt tokens to read before others get a turn. A multiple of the width in which the model reads prompts (4096 for the IQ3_XXS model in slots of 32,768 tokens or more). 4096 shortens the longest waits inside other replies by about a third, with as many requests an hour (simulated). No effect with --stable-prefill, which pauses at every grid point. | 8192 |
| `--max-request-seconds N` | Longest a request may run; its reply then ends. Counted from the start of its run, not from its arrival. The reply ends as at its token limit, with finish_reason length and citron.deadline true. | no limit |
| `--loop-queue N` | Looped requests that may wait; more get 503. With --loop-on-request, each GPU runs one looped request at a time. So many more wait in line, where others may pass them. | 0 |
| `--retry-after SECONDS\|auto` | Retry-After of a request refused while busy. In seconds. auto estimates it from the queue, at most 30. | 1 |
| `--shutdown-grace N` | Seconds running requests get to finish at shutdown. Then they are cancelled. | 5 |

## Cache

| Option | What it does | Default |
| --- | --- | --- |
| `--cache-sessions N\|auto` | Cached sessions per GPU, active ones included. With a preset, twice the number of slots, but at least 4. auto leaves the limit to --cache-size. | 4 |
| `--cache-size MIB` | Prompt cache in RAM. It takes less while the host is short of memory. All GPUs share it. | 8192, 10240 with more GPUs |
| `--cache-size-max MIB` | Most it may grow to. While the host keeps a tenth of its memory (at least 4 GiB) available. | --cache-size, 20480 with more GPUs |
| `--cache-storage MODE` | Where the prompt cache is: file or ram. | ram |
| `--[no-]cache-sync` | Copy idle conversations to RAM early. In the background, so that parking or moving them is cheap. | on with more GPUs |
| `--pin-prefixes N` | Keep up to N openings that conversations share. Prompt openings that several conversations share (such as a long system prompt), every 8192 tokens, and up to 3N shorter ones (2048, 4096 or 6144 tokens), for any conversation on any GPU to start from. | 0 |
| `--hold-openings SECONDS` | Wait while another request reads the same opening. For at most so long, a new conversation waits for a request in another slot of its GPU to read the opening they share (2048 tokens or more), then starts from there. Needs --pin-prefixes; 0 for never. | 0 |
| `--[no-]share-prefixes` | Start from another key's conversation that opens alike. A new conversation starts from another key's parked conversation that opens the same way. With --pin-prefixes, the opening where two such conversations part is pinned. | on |
| `--[no-]protect-siblings` | Copy, not take, what agents of one key share. When agents share one prompt_cache_key, a new one copies the opening it has in common with another's parked conversation and leaves that conversation in the cache, instead of taking it out and dropping the rest. Not with --cache-storage file. | on |
| `--[no-]cache-park-thin` | When full, drop checkpoints before conversations. Checkpoints in the middle of the oldest parked conversations go first. More conversations stay, and a rewrite far back in one computes more again. | off |
| `--stable-prefill [GRID]` | Same GPU work for a prompt whatever was cached. So a prompt's logits do not depend on the cache: prefill and resume only every GRID tokens (512, 1024 or 2048; 2048 if left out), computing the rest (earlier replies too) again. | off |
| `--[no-]stable-prefill-draft-window` | Draft from the last 2048 tokens only. With --stable-prefill and --draft, feed the drafter only the last 2048 tokens of a prompt, as without --stable-prefill, instead of every token. | off |
| `--[no-]stable-header` | Keep the prompt's first line if thinking goes off. Turning thinking off for one request (enable_thinking false) or tool_choice none keeps the prompt's first line, so the conversation's cache holds. Off writes effort off and drops the tools there. | on |
| `--cache-disk DIR` | Keep the prompt cache in DIR across restarts. Written when the server stops, loaded on demand after it starts. | off |
| `--cache-disk-size MIB` | Most the disk tier holds; the oldest go first. | 65536 |
| `--cache-disk-ttl HOURS` | Hours a disk entry stays usable. | 24 |
| `--cache-disk-save-seconds N` | Most time a shutdown spends writing the cache to disk. | 30 |
| `--cache-disk-overflow GIB` | GiB an hour of evicted conversations to write. With --cache-disk, write up to this much an hour of the conversations evicted from RAM while the server runs, so that a later request of their key loads them instead of prefilling. 0 writes only at shutdown. | 0 |

## Sampling defaults

| Option | What it does | Default |
| --- | --- | --- |
| `--max-output-tokens N` | Output token cap. | the remaining context |
| `--seed N` | Sampling seed. Without --listen, 1 by default, or 42 with --draft. | random per request |
| `--reasoning LEVEL` | Effort: off, low, high, xhigh. | high |
| `--temperature N` | Temperature; 0 for greedy. | 1.0, 0.7 with reasoning off |
| `--reasoning-temperature N` | Temperature while it reasons. | --temperature |
| `--top-p P` | Nucleus probability. | 0.95, 0.80 with reasoning off |
| `--top-k K` | Candidate count from 1 to 64. | 20 |
| `--min-p P` | Least probability relative to the likeliest token. | 0 |
| `--presence-penalty N` | Penalty for tokens that appeared. | 0, 1.5 with reasoning off |
| `--repetition-penalty N`<br>`--repetition-penaly` | Factor against tokens that appeared. | 1 |

## Replies

| Option | What it does | Default |
| --- | --- | --- |
| `--[no-]thinking-guard` | An end token while thinking starts the answer. While a reply is still thinking, an end token closes the thinking block instead of ending the reply, so that an answer follows. See docs/output.md for this group. | off |
| `--reasoning-budget N` | Reasoning tokens before the answer; -1 for no limit. After them the thinking block is closed, for requests that do not set reasoning_budget_tokens. | -1 |
| `--answer-reserve N` | Tokens that --thinking-guard keeps for the answer. Of a reply's limit, or half of a small limit. | 1024 |
| `--thinking-loop-detect MODE` | Reasoning that repeats itself: off, log or act. log counts it; act closes the thinking block too. | log |
| `--tool-call-recovery MODE` | Tool calls with a missing tag: off, safe or lenient. safe accepts a whole call without </tool_call> at the end of a reply; lenient also one without </function>, and calls written as JSON. | safe |
| `--[no-]honor-parallel-tool-calls` | One tool call a reply for clients that ask so. End the reply after its first tool call if the request has parallel_tool_calls false (disable_parallel_tool_use in /v1/messages). By default that field is ignored. | off |
| `--[no-]guided-output` | Hold JSON answers and tool calls to a schema. Accept response_format json_object and json_schema, and hold strict and required tool calls to their schemas, choosing among the 64 likeliest tokens. | off |
| `--guided-fallback MODE` | Where no token fits the format: fail or relax. With --guided-output: fail the request, or go on unguided and report valid: false. | fail |
| `--[no-]draft-copy` | Also draft by copying from the conversation. With --draft: a request that decodes alone also proposes what followed the last time its last tokens appeared. | off |

## API and access

| Option | What it does | Default |
| --- | --- | --- |
| `--listen [ENDPOINT]` | Serve HTTP on PORT or HOST:PORT. Without it, citron answers one prompt from stdin. A port alone binds to loopback. | 127.0.0.1:8080 |
| `--model-id NAME` | Model ID that the API reports. | from the GGUF |
| `--model-alias NAME[,NAME...]` | Other model IDs that requests may use. For clients that ask for a model by a name of their own. All get the same model, and any other name is refused. May be given again to add more, such as --model-alias claude-haiku-5-5. | none |
| `--api-key KEY` | Ask every request for this key. As a bearer token, as x-api-key, or in a browser as the password (the user name does not matter). GET /health needs none. Other users of this machine can read a command line: prefer --api-key-file, or the config file. | off |
| `--api-key-file FILE` | The same, with the key in a file. The whole file is the key, without the blanks around it. | off |
| `--[no-]check-host` | Refuse requests for a host name that is not ours. This stops a web page that makes its own name resolve to this machine. Ours are localhost, 127.0.0.1, [::1], the address that a request came to, the --listen host and those of --allow-host. Without it such requests are served, logged once per name and counted in citron_foreign_host_requests_total. | off |
| `--allow-host NAME[,NAME...]` | Host names that are ours too. Such as the name that a reverse proxy passes on: --allow-host citron.home.arpa. May be given again to add more. /admin then needs --admin-token, because a request that a proxy passes on can look like one from this machine. | none |
| `--sse-keepalive SECONDS` | Keep-alive on streams silent for so long. 15 for /v1/messages and /v1/responses, 0 (never) for the others. It is there so that a client or a proxy does not give up on a request that waits or prefills. | 15 for newer APIs |
| `--admin-token TOKEN` | Let whoever sends it use /admin. From anywhere, as Authorization: Bearer TOKEN; without this option /admin answers only on this machine, and not with --allow-host. Set it behind a reverse proxy. /admin takes GPUs out of service and back. Other users of the machine can read a command line, so prefer a config file. See docs/operations.md. | this machine only |

## Logging

| Option | What it does | Default |
| --- | --- | --- |
| `--request-log DIR` | Keep request records and the log in DIR. A record of every request (speeds, cache use) and a copy of the server log, in hourly files, for the dashboard at /dashboard and later analysis. | in memory only |
| `--request-log-hours N` | Hours of request records and logs to keep. | 24 |
| `--[no-]cache-explain-text` | Keep the text around the last 50 cache misses. In memory only, old and new, for GET /stats/misses/text on this machine. It quotes prompts, and is never logged. | off |

## Experimental

| Option | What it does | Default |
| --- | --- | --- |
| `--[no-]batch-speculate` | Let 2 to 4 decoding requests speculate together. With --draft and batched decode: their draft tokens share one verification pass (prototype). | off |
| `--draft-batch-min N` | Decoding requests from which to batch, not draft. With --draft and batched decode, batch once N requests decode at once; fewer speculate. | 2 |
| `--[no-]draft-batch-adapt` | Let 2 or 3 requests draft in turns if that is faster. With --draft, let 2 or 3 concurrent requests keep speculating in turns while that measures faster than their batched steps. Measured slower on a 7900 XTX. | off |

## Stdin generation (without --listen)

| Option | What it does | Default |
| --- | --- | --- |
| `--raw-prompt` | Complete stdin verbatim. Preformatted chat prompts are preserved without it too. | off |
| `--prefill-batch N` | Prompt batch width. | automatic |
| `--dflash2-confidence P` | Draft confidence cutoff. | 0.35 |
| `--dflash2-width N` | Draft block width with its anchor: 2, 4 or 8. | 8 |
| `--[no-]dflash2-adaptive` | Adaptive verification. Off for sampling. Always on with --listen. | on for greedy |
