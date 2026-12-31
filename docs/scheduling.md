# How requests share the GPUs

[config.md](config.md) says how to choose the slots, [observability.md](observability.md) how to see whether they are enough. This page says what the server does with them.

## Waiting for a slot

A slot is a conversation that stays on a GPU. Every GPU runs as many requests at once as it has slots; the others wait in line, in the order they came unless a request says how urgent it is.

* Up to `--queue-depth` requests wait (8 by default). One more is refused with `503`, code `queue_full` and `Retry-After: 1`. `--retry-after SECONDS` sets another number, and `--retry-after auto` estimates it from the queue, at most 30.
* A client that goes away while it waits leaves the line, and its request never runs. A running request stops at its next turn. Closing only the sending side counts as going away.
* A stream sends `: queued N` comments while it waits, with N requests ahead of it, or with `return_progress` chunks that carry `queue_position`. `timings.queue_ms` says how long it was.
* A request that lost its GPU and runs again goes first.

**Priority.** A request may be of `high`, `normal` or `low` priority ([api.md](api.md#priority)). The line goes by that and then by arrival. Nothing changes while a slot is free, and a request that runs is never interrupted. Without a word from you all are `normal`: what clients send to any server, such as the marks that coding agents put on a subagent's requests, counts only with `--client-priority-hints` ([clients.md](clients.md#who-goes-first)).

| Flag | Default | Effect |
| --- | --- | --- |
| `--queue-age-limit SECONDS` | 30 | Who has waited that long is as urgent as any, so that none waits for ever. 0 keeps the line in arrival order |
| `--client-priority-hints` | off | A coding agent's word on its subagents, and OpenAI's `service_tier`, say how urgent a request is |
| `--reserve-slots N` | 0 | The others run in all slots but N, counted over all GPUs, so that the first N requests of high priority start at once. Further ones wait like any other |
| `--max-request-seconds N` | no limit | A reply that is not finished after so long ends as at its token limit ([api.md](api.md#shorter-replies-than-the-model-would-give)) |

[operations.md](operations.md#the-chat-feels-slow-while-agents-run) says which to use when a chat has to wait for agents, and what each costs them.

## Taking turns on a GPU

Requests in the slots of one GPU take turns. A turn is a piece of up to 8,192 prompt tokens, or `--slot-quantum` decoded tokens (32 by default), so one long prompt does not block the others for long. `--stable-prefill` ends the turn of a prompt at each of its grid points, every 2,048 tokens. Without it, `--prefill-turn 4096` makes the pieces shorter: the pauses in other replies too, though there are more of them. Going from one conversation to another moves its state within the GPU's memory. Only a conversation that loses its slot goes to host memory ([cache.md](cache.md)).

**Batched decoding.** Requests that decode at the same time share one GPU step, up to 8 of them. Together they get more tokens a second than one alone. `--no-batch-decode` turns this off. `diagnostics/bench-parallel-slots` measures the difference against a running server.

**With a drafter** (`--draft`), a request speculates while it decodes alone, and joins the shared steps once `--draft-batch-min` requests decode at once (2 by default). Each slot keeps its own drafter context, so speculation goes on when the others finish.

| Flag | Default | Effect |
| --- | --- | --- |
| `--batch-speculate` | off | Two to four decoding requests speculate together: one drafter pass drafts for all of them and one pass checks every draft. A prototype |
| `--draft-batch-adapt` | off | Two or three requests keep speculating in turns while that measures faster than their shared steps. An experiment |

`--langfix` requests share steps as well.

While it waits for short GPU runs, the server polls, which keeps a CPU core for each GPU busy during decoding. `CITRON_POLL=0` makes it sleep instead: on a Radeon RX 7900 XTX, one request alone then decoded at 264 instead of 275 tokens per second, and took 0.09 instead of 0.86 CPU cores.

## Several GPUs

With `--gpu 1,2` or `--gpu all`, each GPU holds its own copy of the model and its own slots, behind one endpoint. The copies load one after another, and the server takes requests as soon as the first is ready. A GPU that cannot load is left out and tried again ([operations.md](operations.md#when-a-gpu-fails)).

* A waiting request goes to the GPU with the fewest active requests. On a tie the one listed first gets it, so list the GPU on the fastest PCIe link first.
* A returning conversation goes back to the GPU that still holds it. It is found by its `prompt_cache_key` (or `x-conversation-id`), or without one by how its prompt starts.
* It moves to a less busy GPU only if its own has at least two more active requests, and one more for each 64K tokens of the conversation. The move goes through host memory; nothing is computed again.

GPUs may have [slots of different sizes](config.md#different-slots-for-each-gpu). Long conversations then go to the large ones and the others wherever there is room.
