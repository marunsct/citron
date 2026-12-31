# Coding agents as clients

Citron speaks three APIs, over the same model and the same prompt cache:

| Endpoint | For |
| --- | --- |
| `POST /v1/chat/completions` | Most clients; see [api.md](api.md) |
| `POST /v1/messages` | Claude Code and others that use Anthropic's API |
| `POST /v1/responses` | Codex and others that use OpenAI's Responses API |

The last two ignore request fields they do not know, since their clients add new ones often. `GET /props` lists `messages` and `responses` under `citron.features`.

In both examples the server was started with 170,000 tokens for each slot (`--slots 4x170000`), and `GET /v1/models` gives the model ID. Tell the client the size of a slot: neither can ask for it, and both assume far more for a model they do not know. A client that knows shortens its conversation in time.

If the GPUs have [slots of different sizes](config.md#different-slots-for-each-gpu), give the tokens of the largest, which `GET /props` has as `default_generation_settings.n_ctx`. A conversation moves to a larger slot when it outgrows a smaller one. Two things to know:

* A slot must hold the prompt and the longest reply that the request allows. Claude Code allows 32,000 tokens or more each time, so in slots of 85,000 it stays only up to some 53,000. `export CLAUDE_CODE_MAX_OUTPUT_TOKENS=16000` lets it stay longer. Codex sets no limit, and counts as one that needs 16,384.
* While the GPU with the large slots is out of service, long conversations get `503`, as from a server that is overloaded. They are not told that the prompt is too long, so no client shortens a conversation for it. If they must go on without that GPU, give the tokens of the smallest slot instead.

## Claude Code

```sh
export ANTHROPIC_BASE_URL=http://127.0.0.1:8080
export ANTHROPIC_AUTH_TOKEN=local                  # the --api-key, if the server has one
export ANTHROPIC_MODEL=MODEL_ID
export ANTHROPIC_DEFAULT_HAIKU_MODEL=MODEL_ID      # for titles and other small jobs
export CLAUDE_CODE_MAX_CONTEXT_TOKENS=170000       # the tokens of a slot
export CLAUDE_CODE_DISABLE_EXPERIMENTAL_BETAS=1    # leaves out what only Anthropic's servers do
export CLAUDE_CODE_ATTRIBUTION_HEADER=0
export MCP_CONNECTION_NONBLOCKING=0                # the tools of MCP servers are there from the first turn
export CLAUDE_CODE_GATEWAY_HINT_HEADERS=1          # says which requests are a subagent's, for --client-priority-hints
claude
```

Where a client asks for a model by a name of its own that you cannot change, start the server with `--model-alias NAME`.

* **Attribution line.** Claude Code opens its system prompt with a line about its version and the conversation (`x-anthropic-billing-header: ...`). It differs between conversations, so they could share nothing in the prompt cache. The variable above leaves it out. Citron also takes it out itself: the name and the `KEY=VALUE;` pairs after it at the very start of `system`, and nothing else.
* **Cache key.** The session and the agent that a request comes from (`x-claude-code-session-id`, `x-claude-code-agent-id`), unless the body has a `prompt_cache_key`.
* **Thinking.** `thinking: {"type": "adaptive"}` or `"enabled"` turns it on and `output_config.effort` sets how much (`low`; `medium` and `high`, which are the same here; `xhigh` and `max`, which are too). `budget_tokens` is the reasoning budget. A request with neither `thinking` nor an effort gets none, as in Anthropic's API. With `display: "omitted"` the text stays out of `thinking`, and travels in the block's `signature` so that it can come back.
* **MCP servers** connect in the background, and their tools join the list once they have. The tool list stands at the start of the prompt, so a server that is ready only after the first turn makes the second one read everything again (`cache_cause` `tools_changed`). `export MCP_CONNECTION_NONBLOCKING=0` lets Claude Code wait for them when it starts, for up to 5 seconds or `MCP_CONNECT_TIMEOUT_MS`. All their tools are in every prompt, so leave out the servers that you do not need; `--strict-mcp-config` starts without any.
* **Tools.** Those with an `input_schema`. Anthropic's server tools, such as web search, are left out. Tools with `defer_loading` are all in the prompt from the start.
* **`output_config.format`** needs `--guided-output`, and is refused otherwise.
* **Images** need `--mmproj`. Without it, and for images given as a link, a note in the prompt says that an image was there. PDFs become such a note too.
* `stop_sequences`: the first four count.
* **An assistant message at the end** is the start of the reply: the model writes on from there, and the answer has only what it adds. That is without thinking and without `output_config.format`; with either, the message counts as a finished turn, and a new one begins.
* `POST /v1/messages/count_tokens` counts a request's tokens without running it, also of one that is too long.

`usage.input_tokens` counts only what the cache did not serve; `cache_read_input_tokens` has the rest.

## Codex

In `~/.codex/config.toml`:

```toml
model = "MODEL_ID"
model_provider = "citron"
model_context_window = 170000   # the tokens of a slot

[model_providers.citron]
name = "citron"
base_url = "http://127.0.0.1:8080/v1"
wire_api = "responses"
# env_key = "CITRON_KEY"        # the variable that holds the --api-key, if the server has one
```

* **Nothing is stored.** Codex sends the whole conversation each time. `store` is accepted without effect; `previous_response_id`, `conversation` and `background` are refused.
* **Reasoning** comes back only in `encrypted_content`, so that is where it is, as plain text after `citron:`. What another server encrypted there is skipped.
* **Tools.** Functions, functions in a `namespace` (the model sees `NAMESPACE__NAME`; the reply has both parts again) and `custom` tools, which the model sees as functions with one text parameter, `input`. Their grammar is only described to the model, not enforced. `web_search`, `tool_search` and others that OpenAI's servers run are left out.
* **`text.format`** with a schema needs `--guided-output`, and is refused otherwise.
* **Cache key.** `prompt_cache_key`, or else the `thread-id` or `session-id` header.

## What both do for the prompt cache

A reply that comes back in the next request is put into the prompt as the very tokens that were generated, so the cache holds up to the end of the last reply. Citron keeps the tokens of recent replies for this in memory (32 MiB at most) and recognizes a reply by its text, its reasoning, its calls and all that was said before it. A reply that it no longer has, such as after a restart, or that the client changed, or before which it changed something, is rendered from what the client sent; the conversation then misses the cache once from there on.

Results of parallel tool calls go into the prompt in the order of the calls, whatever order they came in, because the model tells them apart by that order.

A stream that is silent for 15 seconds, while it waits, reads a prompt or writes a long tool call, gets an event that says nothing (`ping`, or `response.in_progress`). `--sse-keepalive SECONDS` changes the 15.

## Who goes first

While every slot is taken, requests run in the order they came. A client goes before or behind others only if you say so: send an `X-Citron-Priority` header with everything (`ANTHROPIC_CUSTOM_HEADERS`, `http_headers`; [api.md](api.md#priority)).

Both clients also say in their headers when a request is not the main conversation's: Claude Code with `x-claude-code-request-class` (if `CLAUDE_CODE_GATEWAY_HINT_HEADERS=1` is set), Codex with `x-openai-subagent`. By default that changes nothing. With `--client-priority-hints` such requests have low priority: those of a `subagent` or `workflow` and `auxiliary` ones, such as for a title, but not a `compaction`, which the conversation waits for. That helps a person who chats beside agents. It slows down an agent whose main conversation waits for its subagents: while every slot is taken, each of their turns may wait up to `--queue-age-limit` seconds longer.

## Finding their requests

`label` in the [request records](observability.md#request-records) is what a client calls a request: the `X-Citron-Label` header, `citron.label` in the body, or for `/v1/responses` also `user`. Claude Code can send the header with everything it asks:

```sh
export ANTHROPIC_CUSTOM_HEADERS="X-Citron-Label: refactoring"
```

In Codex it is `http_headers = { "X-Citron-Label" = "refactoring" }` in the provider's section. The `metadata.user_id` of Anthropic's API is not used: Claude Code puts the ids of the account and the session there. Every conversation has a `key` of its own in the records anyway, by its cache key.

## A server that others can reach

With `--api-key-file FILE` every request but `GET /health` needs the key: as `Authorization: Bearer KEY`, as `x-api-key: KEY`, or in a browser as the password, with any user name. Prometheus can use `basic_auth` the same way. `--api-key KEY` does the same, but other users of the machine can read a command line.

```sh
head -c 24 /dev/urandom | base64 > ~/.config/citron.key && chmod 600 ~/.config/citron.key
bin/citron --listen 0.0.0.0:8080 --api-key-file ~/.config/citron.key --model MODEL
```

The key opens everything but `/admin`, which takes GPUs out of service: that also needs the machine itself, or the `--admin-token` instead of the key ([operations.md](operations.md#who-may-do-this)).

The key travels unencrypted. Beyond a network you trust, put a reverse proxy with TLS in front, and give the server the proxy's host name with `--allow-host NAME`: `/admin` then needs `--admin-token`. Without either, a proxy on the same machine that adds no header of its own (`X-Forwarded-For`, `X-Real-IP`, `Via` and the like) looks like the machine itself, and whoever has the key can take your GPUs out of service.

A server bound to loopback can still be reached by a web page that you visit, if the page makes its own host name resolve to `127.0.0.1`. `--check-host` refuses requests that name such a host (`421`). Without it they are served, logged once for each name, and counted in `citron_foreign_host_requests_total`; if that stays 0, `--check-host` is safe to turn on. A reverse proxy that passes on the host name of its own needs `--allow-host NAME`.
