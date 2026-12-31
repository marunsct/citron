# The HTTP API

What the endpoints are, which fields a request may have, what can go wrong and what a client should do about it, and how a client works with the [prompt cache](#prompt-cache). [output.md](output.md) describes `response_format`, strict tools and reasoning, and [clients.md](clients.md) the endpoints that Claude Code and Codex use, and access control.

## Endpoints

| Request | What |
| --- | --- |
| `POST /v1/chat/completions` | A chat request, as OpenAI's |
| `POST /v1/completions` | The same for one text prompt, without a template |
| `POST /v1/messages`, `/v1/messages/count_tokens` | A chat request, as Anthropic's |
| `POST /v1/responses` | A chat request, as OpenAI's Responses |
| `POST /v1/chat/completions/control` | [End the reasoning](output.md#ending-the-reasoning-of-a-running-request) of a running request |
| `POST /v1/cache/release` | [Say that a conversation is finished](#release-a-finished-conversation) |
| `POST /tokenize`, `/detokenize`, `/apply-template` | [Tokens and templates](#tokens-and-templates) |
| `GET /v1/models` | The model, and the aliases of `--model-alias` |
| `GET /props` | What the server is and offers: slots, passes, sampling defaults, state of the GPUs, and under `citron` its features, settings, memory plan and build |
| `GET /slots` | Each slot: `is_processing`, `n_ctx`, `gpu`, `n_queued` (requests in line), and the conversation it holds: `n_tokens`, `key`, `request` |
| `GET /health` | [Whether it serves](#health) |
| `GET /admin/gpus`, `POST /admin/gpus/INDEX/drain`, `/resume` | [GPUs](#gpus) |
| `GET /dashboard`, `/stats`, `/stats/...`, `/metrics` | [observability.md](observability.md) |

A feature that a client should look for before it uses it is named in `citron.features` of `GET /props`: `admin_gpus`, `cache_pin`, `cache_pin_tokens`, `cache_release`, `control`, `guided_output`, `messages`, `priority`, `responses`, `tokenize`.

## Fields of a request

For `POST /v1/chat/completions`; `/v1/completions` takes the same with `prompt` instead of the fields on messages, tools and reasoning. A field sent as `null` counts as unset. A body may have 64 MiB.

| Field | |
| --- | --- |
| `model` | The ID in `/v1/models` or an alias. May be left out |
| `messages`, `tools`, `tool_choice` | As OpenAI's. `tool_choice`: `auto`, `none`, `required` or a function. Images need `--mmproj` |
| `stream`, `stream_options.include_usage` | As OpenAI's |
| `max_completion_tokens`, `max_tokens`, `n_predict` | The most tokens of the reply, reasoning included; the first one present counts. Without any, `--max-output-tokens`, or what room the slot has |
| `temperature`, `reasoning_temperature`, `top_k`, `top_p`, `min_p`, `presence_penalty`, `repetition_penalty` (or `repeat_penalty`) | Sampling. `top_k` goes up to 64, which 0 and more than 64 stand for. The server's flags are the defaults |
| `seed`, `stop` | `stop`: up to four strings, looked for in the answer |
| `reasoning_effort`, `chat_template_kwargs`, `reasoning_budget_tokens`, `reasoning_budget_message` | [Reasoning](output.md#reasoning) |
| `response_format` | `text`, and with `--guided-output` also `json_object` and `json_schema` |
| `loop_passes` | [Passes](looping.md) through the looped layers |
| `prompt_cache_key` (or the header `x-conversation-id`) | The conversation, for the [prompt cache](cache.md#keys) |
| `cache_prompt` | `false` computes the whole prompt, whatever the cache holds |
| `citron.priority` (or the header `X-Citron-Priority`), `service_tier` | Its [place in line](#priority) |
| `parallel_tool_calls` | `false` ends the reply after [one tool call](#shorter-replies-than-the-model-would-give), with `--honor-parallel-tool-calls`. Otherwise ignored |
| `user`, `citron.label` | A [label](#request-names) |
| `citron.cache_pin` | [Pin this opening](#pin-an-opening-before-a-fan-out): `true`, or its number of tokens |
| `return_progress`, `timings_per_token` | As llama-server's: progress of a stream's prompt, and `timings` in every chunk |

**Refused**, with `unsupported_parameter` and the field in `param`: `n` other than 1, `logprobs`, `logit_bias`, `echo`, `suffix`, a `frequency_penalty` other than 0, `continue_final_message`, and `add_generation_prompt: false`.

**Ignored**: every other field. `/v1/messages` and `/v1/responses` ignore what they do not know as well, since their clients add new ones often, and refuse little: [clients.md](clients.md) says what each does with thinking, tools, formats and images.

The reply has a `timings` object beside `usage`, in a stream with the last chunk. Its fields are those of llama-server, `gpu`, `loop_passes`, how the [cache](#why-a-prompt-missed-the-cache) served the prompt, and [where the time went](observability.md#where-the-time-of-a-request-goes).

## Errors

An error reply is a JSON object:

```json
{"error": {"message": "...", "type": "invalid_request_error", "code": "context_length_exceeded", "prompt_tokens": 180000, "context_size": 170000}}
```

`type` is `invalid_request_error` for a status below 500 and `server_error` otherwise. `param` names the request field to blame, where there is one. Errors with a status of 500 or more carry `request_id`.

| Status | `code` | Meaning | What to do |
| --- | --- | --- | --- |
| 400 | `invalid_request` | The request is malformed, or a field has a bad value | Fix it |
| 400 | `unsupported_parameter` | The server cannot do what `param` asks for | Leave the field out |
| 400 | `context_length_exceeded` | The prompt does not fit a slot; see `prompt_tokens` and `context_size` | Shorten the conversation |
| 400 | `loop_unsupported` | The server does not run that many `loop_passes` | Ask for a number listed in `/props` under `loop.passes` |
| 400 | `loop_context_exceeded` | The prompt is too long to run with several passes | Shorten it, or use one pass |
| 400 | `guided_schema_unsupported` | `--guided-output` cannot hold a reply to this schema; `param` and the message say where | Leave the keyword out of the schema |
| 401 | `unauthorized` | The server was started with `--api-key`, and the request has no or another key. For `/admin`, see [GPUs](#gpus) | Send it as a bearer token, as `x-api-key` or as the password of HTTP Basic |
| 404 | `model_not_found` | `model` names another model | Use a name in `/v1/models` |
| 404 | `not_found` | `/v1/chat/completions/control`: no such request waits or runs | Nothing: it has ended |
| 413 | `request_too_large` | The body is over 64 MiB | Send less |
| 415 | `invalid_request` | The body is not `application/json` | Set `Content-Type` |
| 421 | `host_not_allowed` | With `--check-host`: the `Host` header names another host | Use the server's address, or start it with `--allow-host NAME` |
| 500 | `null` | The engine failed. The request was tried twice if a GPU was the cause | Report it; the server's log has the cause under `request_id` |
| 500 | `guided_output_failed` | The model gave no continuation that the requested format allows ([output.md](output.md#its-limits)). No GPU failed, and the request was not tried twice | Send it again, with another `seed` if it has one, or start the server with `--guided-fallback relax` |
| 503 | `queue_full` | Every slot is busy and the queue is full | Wait `Retry-After` seconds and send it again |
| 503 | `loop_busy` | Every GPU already runs a request with several passes, and `--loop-queue` more wait | The same |
| 503 | `gpu_reset` | The GPU was reset, twice, by other requests' failures | The same |
| 503 | `unavailable` | No GPU is in service, or none whose slots hold the prompt | The same. Without `Retry-After` the server will not try again by itself |
| 503 | `shutting_down` | The server is stopping | Send it again once the server is back |

A stream that has begun already has status 200. It ends with an event that holds the `error` object and then `[DONE]`; its codes are `gpu_reset`, `unavailable`, `shutting_down`, `guided_output_failed`, or none for a failure of the engine. What was sent before is not repeated, so the client decides whether to send the request again.

`/v1/messages` answers in the form of Anthropic's API instead: `{"type": "error", "error": {"type": "overloaded_error", "message": "..."}, "request_id": "..."}`. The statuses are the same; there are no codes, and a prompt that is too long says `Prompt is too long: N tokens > M maximum`. `/v1/responses` has the errors above, but with the code `server_is_overloaded` for `queue_full`, `loop_busy` and `unavailable`, since Codex waits and retries on that one. A stream of either ends with an `error` or `response.failed` event.

## Tokens and templates

As in llama-server. None of these waits for a slot or uses a GPU; look for `tokenize` in `citron.features` of `GET /props`.

| Request | Reply |
| --- | --- |
| `POST /tokenize` `{"content": TEXT}` | `{"tokens": [ID, ...]}`. `add_special` (false) adds the tokens that open a prompt, `parse_special` (true) reads the text of a special token as that token, and `with_pieces` (false) gives `{"id", "piece"}` for each, with bytes for a part of a character |
| `POST /detokenize` `{"tokens": [ID, ...]}` | `{"content": TEXT}` |
| `POST /apply-template` `{"messages": [...], "tools": [...]}` | `{"prompt": TEXT}`: what a chat request with these fields becomes |

## Request names

Every reply to a completion request, an error included, has an `X-Request-Id` header. It equals the `id` in the body, and the server's log and the request log use it.

A client may send an `X-Request-Id` of its own, up to 128 printable ASCII characters. The request log keeps it as `client_id`.

It may also label requests, such as with the run or the stage they belong to: with an `X-Citron-Label` header, `"citron": {"label": "run-17/review"}` in the body, or OpenAI's `user`; the first of these that is present counts. The request log keeps up to 64 printable characters as `label`, so do not put anything there that should not be stored.

## Priority

Requests wait for a slot in arrival order. A client may say that one is more or less urgent: `high`, `normal` or `low`. Look for `priority` in `citron.features` of `GET /props`. The first of these that is present counts:

| Where | Values |
| --- | --- |
| `"citron": {"priority": "high"}` in the body | `high`, `normal`, `low`; anything else is refused |
| `X-Citron-Priority` header | The same |
| `service_tier` in the body, with `--client-priority-hints` | `priority` means `high` and `flex` means `low`; others say nothing |
| Headers that Claude Code and Codex send by themselves, with `--client-priority-hints` ([clients.md](clients.md#who-goes-first)) | `low` for a subagent's request |

* Capital letters make no difference. Without `--client-priority-hints` (the default) the last two rows change nothing: clients send them to any server, so nobody meant this one's line by them.
* It only sorts the line. While a slot is free, it changes nothing, and a request that runs is never interrupted.
* Requests of the same priority keep arrival order.
* A request that has waited for `--queue-age-limit` seconds (30) is as urgent as any: only those that came before it still go first. So nobody waits for ever.
* A request is refused with `queue_full` for the requests that would be ahead of it. One of high priority still gets a place in a line full of others. With `--queue-depth 0` nobody waits, so it needs a slot that is free and promised to no one.
* A request that lost its GPU and runs again goes before all of them.

[operations.md](operations.md#the-chat-feels-slow-while-agents-run) says when this helps, and what `--reserve-slots` adds.

## Shorter replies than the model would give

**One tool call.** `parallel_tool_calls: false` asks for one tool call at most. The model does not know of it, and by default the server ignores it. With `--honor-parallel-tool-calls` it ends the reply after the first call, with `finish_reason` `tool_calls`; what else the model would have called, it calls in the next turn, if it still wants to. In `/v1/messages` the field is `disable_parallel_tool_use` of `tool_choice`.

**A time limit.** With `--max-request-seconds N` a reply that is still being generated N seconds after its request started to run ends there. That is no error: `finish_reason` is `length`, as at the token limit (`max_tokens` in `/v1/messages`, `incomplete` in `/v1/responses`), and the response has `"citron": {"deadline": true}`. The wait in line does not count, and a prompt is always read to its end, so that the next request finds it in the cache. A tool call that was cut off is not passed on. Use it against replies that would go on until the slot is full, and set it well above the longest that you want.

## Records of requests that did not end well

`GET /stats/requests` gives one record for each request. `status` is one of:

| `status` | Meaning |
| --- | --- |
| `ok` | The reply is whole |
| `error` | The engine failed, or the reply could not keep its format (then `guided` is `failed`) |
| `reset` | Another request's failure reset the GPU (`gpu_reset`) |
| `cancelled` | The client went away |
| `shutdown` | The server stopped first |
| `refused` | It never ran: `refusal` is the error's code and `http` its status |

`requeued` says that the request lost its GPU before any output and ran again: `gpu_failure` for its own GPU's failure, `gpu_reset` for another request's. Its `queue_ms` covers the lost run, whose time `lost_ms` gives by itself; every other number is that of the run that answered. A stream with `return_progress` hears nothing of the second run until that is past what the first one read.

[observability.md](observability.md) describes every field of a record.

## Health

`GET /health` answers `{"status": "ok", "gpus": [{"gpu": 1, "state": "ready"}, ...]}`. A failed GPU has its last `error` too.

| `status` | HTTP | Meaning |
| --- | --- | --- |
| `ok` | 200 | Every GPU serves |
| `loading` | 200 | One is still loading; requests wait if none is ready yet |
| `degraded` | 200 | At least one GPU serves and at least one is out of service: `failed`, `draining` or `drained` |
| `failed` | 503 | No GPU is in service, and one or more failed |
| `drained` | 503 | Every GPU was [drained](operations.md#take-a-gpu-out-and-bring-it-back) |
| `stopping` | 503 | The server is shutting down |

## GPUs

`GET /admin/gpus` lists the GPUs with their state and memory, and `POST /admin/gpus/INDEX/drain` and `/resume` take one out of service and back. [operations.md](operations.md#take-a-gpu-out-and-bring-it-back) describes them. Look for `admin_gpus` in `citron.features` of `GET /props`. Their own errors:

| Status | `code` | Meaning |
| --- | --- | --- |
| 401 | `unauthorized` | The `--admin-token` is missing or wrong; without one, the `--api-key` |
| 403 | `unauthorized` | Without `--admin-token`, only the machine itself may ask, and with `--allow-host` nobody |
| 404 | `not_found` | The server has no such GPU |
| 409 | `last_gpu` | No other GPU is ready; `?force=1` drains it all the same |
| 409 | `gpu_stopped` | The GPU's thread has ended; only a restart of the server brings it back |

## Prompt cache

Citron keeps each conversation's cache under its `prompt_cache_key` (or the `x-conversation-id` header). The two calls here let a harness tell it what it knows. Both are citron's own: look for `cache_release`, `cache_pin` and `cache_pin_tokens` in `citron.features` of `GET /props` before using them. Nothing changes for a client that uses neither.

### Release a finished conversation

```sh
curl http://127.0.0.1:8080/v1/cache/release -H 'Content-Type: application/json' -d '{"prompt_cache_key": "run-17/review"}'
```

```json
{"released": 1, "bytes": 1043333120}
```

The key's parked histories are dropped, those of `loop_passes: 3` and those on disk included. `released` counts them and `bytes` is the host memory they held. A conversation of the key that is still in a GPU slot is the first to make way for a new one, and is not parked.

Send it when a stage or an agent is done. All agents that share the key are released together. The next request of the key takes the release back; it prefills whatever is gone, so a wrong call costs one cache miss.

### Pin an opening before a fan-out

Agents that start at the same time with the same opening each prefill it. To prefill it once, send the messages they share first:

```json
{"messages": [...], "tools": [...], "n_predict": 0, "citron": {"cache_pin": true}}
```

`max_tokens: 0` works too, only together with `cache_pin`. The server reads the prompt up to the reply's turn, pins it, and answers without generating. Then start the agents: with any key, on any GPU, each begins at the pin. A `prompt_cache_key` on the request itself changes nothing: the pin belongs to no key, and a conversation of that key which already holds the opening stays as it is.

Where the shared text is only the start of a message, such as documents with each agent's task after them, say how many tokens to pin (`cache_pin_tokens` in `citron.features`):

```json
{"messages": [...], "tools": [...], "n_predict": 0, "citron": {"cache_pin": 30000}}
```

The server reads and pins no more than that, counted from the start of the prompt, tools and system message included. That holds for a number too small to be pinned as well. More than the prompt has stands for `true`. To count, cut the text of `POST /apply-template` where the agents' prompts part and send it to `POST /tokenize`. The last token there may belong to the next word in the full prompt, so ask for one less, or leave it to the grid of `--stable-prefill`.

* `timings.cache_pinned_tokens` says how many tokens the pin holds. 0 means there is none: the server has no room for pins (`--pin-prefixes`, 0 by default), the opening is shorter than 1024 tokens or holds an image, or its pin would take more than a quarter of the cache.
* Under `--stable-prefill` the pin ends at the last grid point, and each agent prefills the rest.
* An agent starts from the pin only if its prompt begins with all of it. Share whole messages, with the same tools and reasoning effort; text added to the end of a shared message does not match, unless the pin ends before it.
* Beyond `--pin-prefixes`, pins that the server made itself go first, and then the one that a client asked for and that was not used for longest.

### Why a prompt missed the cache

`timings` and the request log say how the cache served each request:

| Field | Meaning |
| --- | --- |
| `cache_path` | Where the cached tokens came from: `live`, `parked`, `pin`, `shared`, `disk` or `none` |
| `cache_reason` | Whether the prompt matched the history held for it: `hit`, `diverged`, `tools_or_effort_changed`, `key_busy`, `evicted`, `key_not_found`, `no_key` or `cache_prompt_false` |
| `cache_diverged_at`, `cache_restored_at` | The first token that differs from that history, and the checkpoint the request resumed from |
| `cache_cause` | What changed (below) |
| `cache_part` | The message it changed in: `index` of `of` messages, `role`, and `tool` for a tool's result or an assistant's calls. Message 0 is the template's own, with the role `header` (the reasoning effort) or `tools` (the tool list); `reply` is the turn the model is to write |
| `cache_lost_tokens` | Tokens prefilled that the cache would have served had nothing changed |
| `cache_pinned_tokens` | With `cache_pin`: the tokens pinned |
| `cache_held_ms` | With `--hold-openings`: how long it waited for another request to read the opening they share. Part of `setup_ms` in the request log |

| `cache_cause` | Meaning | What helps |
| --- | --- | --- |
| `none` | Nothing changed | |
| `reply_resent_differently` | The prompt departs inside the last reply | Send replies and tool calls back as they came, reasoning included or left out the same way each time |
| `earlier_text_changed` | A message of the previous prompt changed | Append; keep times, counters and reminders out of old messages |
| `system_changed` | The system message did | The same |
| `tools_changed` | The tool list did | Keep its order and content; use `tool_choice` to restrict it |
| `effort_changed` | The reasoning effort did | Keep it for a key |
| `new_branch` | Another conversation under the same key, or one rewritten from early on | A key for each agent |
| `new_key` | Nothing was held under this key | Pin what new conversations share |
| `evicted` | The history was dropped for room, or lost when its GPU failed | A larger cache, or release what is finished |
| `key_busy` | Another request was using the key | A key for each agent |

The request log also has `history_tokens` (how long the history was), `discarded_tokens` (how much of it lies past the divergence), `openings` (hashes of the first 2K, 4K, 8K and 16K tokens) and `tokenize_ms`.

`GET /stats/misses/text` returns the last 50 misses, newest first, with 24 tokens of text `before` the divergence and the `old` and `new` text after it. It needs `--cache-explain-text`, and since it quotes prompts it answers only on the server's machine, not through a proxy and not with `--allow-host` (403 otherwise).
