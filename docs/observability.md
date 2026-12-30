# What a server says about itself

A server reports in five places:

| Where | What |
| --- | --- |
| `/dashboard` | A page for people |
| `timings` in each reply | Where this request's time went |
| `GET /stats/requests` and `--request-log DIR` | One [record](#request-records) for each request of the last 24 hours, and a [snapshot](#minute-snapshots) each minute (`type=snapshot`) |
| `GET /stats` | Now, and sums over a window |
| `GET /metrics` | Counters and [histograms](#metrics) for Prometheus |

Two kinds of time must not be mixed. **Request time** is what one request lived through; requests overlap, so eight of them can spend eight seconds in one. **GPU time** is what a card's thread did, and it cannot exceed the clock. A step that four requests share counts whole in each one's request time, and once in GPU time.

## Where the time of a request goes

These terms follow one another, and they add up to `duration_ms`:

```
duration = parse + queue + move + gpu_wait + setup + prefill + decode + tail
prefill  = prefill_own + waits for other requests
decode   = decode_own  + waits for other requests
```

They hold for every request that had a place in line, whatever became of it: for one that failed or was cancelled, the phase it was in runs until it ended, and later ones are 0.

| Field | From | To | A large value means |
| --- | --- | --- | --- |
| `parse_ms` | The request's headers were read | It has a place in line | A long body to receive, or a prompt slow to turn into tokens (`tokenize_ms` is part of it) |
| `queue_ms` | | It gets a slot | Every slot was taken. Of a request that ran twice, the lost run too |
| `lost_ms` | *Part of `queue_ms`:* the slot of the run that lost its GPU | Back in line | A GPU failed; only there if the request has `requeued` |
| `move_ms` | *After the slot:* the conversation sits on another, busier GPU | That GPU has parked it | That GPU was in the middle of a long turn |
| `gpu_wait_ms` | The slot, without `move_ms` | Its first turn on the GPU's thread | Another request's turn: a piece of a long prompt takes up to two seconds |
| `setup_ms` | The first turn | Its prompt is read | A conversation was copied to the GPU, and another may have been parked to make room. `setup_path` says where the history came from (as `cache_path`), `setup_bytes` how much was copied to the GPU; nothing was for `live` and `none` |
| `prefill_ms` | | The first token is known | Many new tokens, or waits |
| `decode_ms` | | The last token | |
| `tail_ms` | The last token, or the start of a reply of one token | The record is written | The step that found the reply's end, and at times one more wait for the GPU |

| Field | Meaning |
| --- | --- |
| `prefill_own_ms`, `decode_own_ms` | The part of the phase in which this request had the GPU. A step shared with others counts whole |
| `blocked_setup_ms`, `blocked_prefill_ms`, `blocked_decode_ms` | The rest of both phases: another request had the GPU, by what **that one** did. `blocked_prefill_ms` is time spent waiting for others' prompts. `setup` includes moves and writes to disk |
| `lost_own_ms` | GPU time of the lost run |
| `ttft_ms` | Arrival to the first token of any kind |
| `ttfc_ms` | Arrival to the first token of the answer or of a tool call, after any reasoning. Absent if the reply had none |
| `stalls` | Up to 8 waits of 250 ms or more inside the reply, the longest, in order: `[ms from the start of the reply, ms, what the GPU did most]`, the last being `setup`, `prefill`, `decode` or `other` (the host was slow) |
| `stall_n`, `stalled_ms` | How many there were and how long together, listed or not |
| `slot` | The slot on its GPU, from 0 |
| `rows_mean` | Requests that shared a batched step with it, itself included, on average. Absent if it always decoded by itself |
| `context_peak` | Tokens it held at its end: prompt and reply |

The three `blocked_*` fields together fall short of the waits by the server's own work between turns.

To draw a request on a time line, start at `arrived` (seconds since 1970) and add the terms up.

In the reply, `timings` has the same fields, except that `prefill_ms` and `decode_ms` go by llama-server's names `prompt_ms` and `predicted_ms`.

### Reading an example

```json
{"duration_ms": 18240, "parse_ms": 38.2, "queue_ms": 16, "move_ms": 0.0, "gpu_wait_ms": 940.5, "setup_ms": 310.0, "setup_path": "parked", "setup_bytes": 1288490188,
 "prefill_ms": 782, "prefill_own_ms": 610.3, "decode_ms": 16141, "decode_own_ms": 11290.0, "tail_ms": 12.1,
 "blocked_setup_ms": 55.0, "blocked_prefill_ms": 4720.2, "blocked_decode_ms": 240.9, "stalls": [[6200.0, 1810.4, "prefill"]], "stall_n": 1, "stalled_ms": 1810.4}
```

It waited 0.9 s for the GPU although a slot was free, and 4.7 s more while others' prompts were read. Its own work took 12.2 s of 18.2 s.

## Request records

Every record has `t` (when it was written, seconds since 1970) and `type` (`request`). `v` is 2; records of older servers have no `v` and none of the fields above but `duration_ms`, `queue_ms`, `prefill_ms` and `decode_ms`. Their `duration_ms` starts after `parse_ms`. A field that does not apply is left out.

| Field | Meaning |
| --- | --- |
| `id`, `client_id` | Its name in the reply and the logs, which begins with `chatcmpl-`, `cmpl-`, `msg_` or `resp_`, by the API it came by, and the client's own `X-Request-Id` |
| `label` | The client's word for it: the `X-Citron-Label` header, else `citron.label`, else `user` of the request body. Not `metadata.user_id` of `/v1/messages`. Printable characters, 64 at most. It is stored in the request log and never a metric label |
| `arrived` | When it came, seconds since 1970 |
| `status`, `refusal`, `http`, `requeued` | How it ended ([api.md](api.md#records-of-requests-that-did-not-end-well)) |
| `finish_reason` | `stop`, `length` or `tool_calls` |
| `gpu`, `slot` | Where it ran; `gpu` only with several |
| `key` | A hash of its `prompt_cache_key` |
| `effort`, `stream`, `loop_passes`, `priority` | What it asked for; `loop_passes` if more than 1, `priority` if `high` or `low` ([api.md](api.md#priority)) |
| `prompt_tokens`, `cached_tokens`, `prefill_tokens` | The prompt, what the cache served of it, and what was computed. If the prompt was not read to its end, `prefill_tokens` is what was |
| `prefill_per_second`, `decode_per_second` | Tokens by `prefill_ms` and `decode_ms`, waits included |
| `generated_tokens`, `reasoning_tokens`, `budget_ended`, `deadline` | The reply, its reasoning, whether a budget ended that, and whether `--max-request-seconds` ended the reply |
| `cache_path`, `cache_reason`, `cache_diverged_at`, `cache_restored_at`, `cache_part`, `cache_cause`, `cache_lost_tokens`, `history_tokens`, `discarded_tokens`, `openings` | How the cache served it ([api.md](api.md#why-a-prompt-missed-the-cache)) |
| `tokenize_ms` | Time to turn the prompt into tokens |
| `draft_n`, `draft_accepted`, `draft_batched_n`, `draft_by_pos`, `draft_copy_n`, `draft_copy_accepted` | Drafted tokens, how many held, tokens decoded in shared steps, and drafts by place in the block and by copying |
| `empty_reply`, `ended_in_reasoning`, `thinking_loop_at`, `tool_calls`, `guided` | What the reply held ([output.md](output.md)) |

A request refused before it had a place in line has `v`, `id`, `client_id`, `label`, `status`, `refusal`, `http`, `stream`, `key`, `prompt_tokens` and `parse_ms`, as far as they were known.

## Running requests

`live` in `GET /stats` has one entry for each request with a place in line:

| `phase` | Meaning |
| --- | --- |
| `queued` | Waits for a slot |
| `moving` | Has a slot; another GPU parks its conversation |
| `waiting_gpu` | Has a slot; another request has the GPU |
| `restoring` | Setup: the conversation is copied to the GPU |
| `prefill` | Its prompt is read: `processed` of `prompt_tokens` |
| `decode` | It generates: `generated` tokens so far |

`phase_ms` is the time in that phase, `age_ms` the time since it arrived, and `blocked_ms` how long others had the GPU while it could have gone on.

## Minute snapshots

A snapshot is what `current` in `GET /stats` shows. These counters only grow until the server stops, so the difference of two snapshots is exact for the time between them. Lists have one value for each entry of `gpus`.

| Field | Meaning |
| --- | --- |
| `slot_seconds` | Slots in service (also while the GPU loads), summed over time, and those still in use on a GPU that was taken out of service |
| `busy_slot_seconds` | Slots in use, summed over time. By `slot_seconds`: how full the GPU was, however many slots it has and however long it served. By the seconds that passed: slots in use on average |
| `full_seconds` | Time with every slot of the GPU in use |
| `all_full_seconds` | Time with no free slot on any GPU in service |
| `queue_seconds` | Waiting requests, summed over time |
| `queue_peak` | Most that waited at once since the last minute snapshot. Not a counter |
| `refusals` | Refused requests by code |
| `evictions` | Cache entries dropped, by cause |
| `gpu_phase_seconds` | GPU time: `busy`, and within it `prefill`, `cache`, `decode_batched`, `decode_alone` and `other` |
| `rows` | Batched steps by the requests that shared one, such as `{"1": 90, "3": 4100}`. A round of batch speculation counts as a step |

`slots`, `busy`, `queued`, `gpus`, the `store_*` and memory fields are values of the moment. `cache_requests`, `cached_tokens` and `computed_tokens` are counters too.

With `--reserve-slots`, requests can wait while the reserved slot is free: `queue_seconds` grows, and `all_full_seconds` only while that slot is in use too.

A server is too small if `full_seconds` grows nearly as fast as the clock while `queue_seconds` grows too. A card can be busy all the time and still have room: then `rows` shows few requests in each step.

Where GPUs have [slots of different sizes](config.md#different-slots-for-each-gpu), a long request can wait for a large slot while small ones are free. `queue_seconds` then grows and `all_full_seconds` does not: look at `full_seconds` of the GPU with the large slots. A request with several passes also waits for a GPU of its own (`--loop-queue`), whatever slots are free.

## Metrics

Names begin with `citron_`. Labels only take values that the server knows; a key, a label or an id is never one. Counters start at 0 with the server.

### Requests

| Metric | Type | Labels | Meaning |
| --- | --- | --- | --- |
| `citron_requests_total` | counter | `status`, `finish_reason` (`none` if it had no whole reply) | Requests that ended, the refused ones included |
| `citron_request_phase_seconds_total` | counter | `phase`: `parse`, `queue`, `lost`, `move`, `gpu_wait`, `setup`, `prefill_own`, `prefill_blocked`, `decode_own`, `decode_blocked`, `tail` | Request time. The phases add up to the durations; `queue` is without `lost` |
| `citron_refusals_total` | counter | `reason` | Refused requests. With `unauthorized` and `host_not_allowed`, requests of any kind, which have no record |
| `citron_foreign_host_requests_total` | counter | | Requests of any kind for a host name that is not the server's ([clients.md](clients.md#a-server-that-others-can-reach)) |
| `citron_requests_requeued_total` | counter | `cause` | Requests that lost their GPU and ran again |
| `citron_replies_total`, `citron_tool_calls_total`, `citron_thinking_loops_total` | counter | `kind`, `finish`; `result`; none | What replies held ([output.md](output.md)) |
| `citron_deadline_ends_total` | counter | | Replies that `--max-request-seconds` ended |
| `citron_guided_total`, `citron_guided_forced_total`, `citron_guided_fallback_total` | counter | `kind`, `result`; none; `reason` | Guided replies ([output.md](output.md)) |
| `citron_generated_tokens_total` | counter | `phase`: `reasoning`, `answer` | Tokens generated |
| `citron_reasoning_budget_ends_total` | counter | | Replies whose reasoning a budget ended |
| `citron_prefill_seconds_total`, `citron_decode_seconds_total` | counter | | Request time in the two phases, waits included. **Not** GPU time |
| `citron_draft_proposals_total` | counter | `bin`, `pos`, `phase`, `outcome` | Drafted tokens judged |
| `citron_draft_copy_tokens_total` | counter | `outcome` | Tokens drafted by copying |

Histograms, over whole replies (`status` `ok`) alone:

| Metric | Labels | Record field |
| --- | --- | --- |
| `citron_request_duration_seconds` | | `duration_ms` |
| `citron_time_to_first_token_seconds` | | `ttft_ms` |
| `citron_time_to_first_content_seconds` | | `ttfc_ms` |
| `citron_request_queue_seconds` | | `queue_ms` less `lost_ms` |
| `citron_request_gpu_wait_seconds` | | `gpu_wait_ms` |
| `citron_request_setup_seconds` | `path` | `setup_ms` |
| `citron_request_prefill_seconds` | | `prefill_ms` |
| `citron_request_decode_seconds` | | `decode_ms` |
| `citron_decode_stall_seconds` | `cause` | Every stall, also those that `stalls` leaves out |
| `citron_request_prompt_tokens` | | `prompt_tokens` |
| `citron_request_prefill_tokens` | | `prefill_tokens` |
| `citron_request_generated_tokens` | | `generated_tokens` |
| `citron_request_decode_tokens_per_second` | | `decode_per_second`, for replies of two tokens or more |
| `citron_tokenize_seconds` | | `tokenize_ms` |

Such as the 95th percentile of the time to the first token over an hour:

```
histogram_quantile(0.95, sum by (le) (rate(citron_time_to_first_token_seconds_bucket[1h])))
```

### Slots and GPUs

| Metric | Type | Labels | Meaning |
| --- | --- | --- | --- |
| `citron_slots` | gauge | `state` | Slots busy and idle now |
| `citron_queued_requests` | gauge | | Requests that wait now |
| `citron_queue_peak` | gauge | | Most that waited since the last minute snapshot |
| `citron_slot_seconds_total` | counter | `gpu` | As `slot_seconds` |
| `citron_slot_busy_seconds_total` | counter | `gpu` | As `busy_slot_seconds` |
| `citron_slots_full_seconds_total` | counter | `gpu` | As `full_seconds` |
| `citron_all_slots_full_seconds_total` | counter | | As `all_full_seconds` |
| `citron_queue_wait_seconds_total` | counter | | As `queue_seconds` |
| `citron_decode_step_rows_total` | counter | `gpu`, `rows` | As `rows` |
| `citron_loop_slots` | gauge | `state` | Places for requests with several passes; only with `--loop-on-request` |
| `citron_loop_queued_requests` | gauge | | Those requests that wait for another to end (`--loop-queue`) |
| `citron_replica_state` | gauge | `gpu`, `state` | 1 for the state the GPU is in: `loading`, `ready`, `failed`, `draining` or `drained` ([operations.md](operations.md)) |
| `citron_gpu_failures_total` | counter | `gpu` | Times work on it failed |
| `citron_gpu_busy_seconds_total` | counter | `thread` | GPU time: the thread had work |
| `citron_gpu_phase_seconds_total` | counter | `thread`, `phase` | GPU time by phase |
| `citron_gpu_section_seconds_total`, `citron_gpu_section_calls_total` | counter | `thread`, `section` | The same in the sections of `CITRON_PROFILE=1` |
| `citron_build_info` | gauge | `commit`, `glslc` | Always 1 |
| `citron_config_info` | gauge | `slots` (of all GPUs), `context` (of the largest slot), `gpus`, `shapes` (slots x tokens on each of `gpus`), `preset` | Always 1 |

`gpu` is the card's index, or `default` for a server without `--gpu`.

### Prompt cache and memory

| Metric | Type | Labels |
| --- | --- | --- |
| `citron_prompt_cache_requests_total` | counter | |
| `citron_prompt_tokens_total` | counter | `source` |
| `citron_prompt_cache_path_total`, `citron_prompt_cache_reason_total` | counter | `path`; `reason` |
| `citron_prompt_cache_lost_tokens_total`, `citron_prompt_cache_duplicate_opening_tokens_total` | counter | `cause`; `holder` |
| `citron_prompt_cache_recomputed_tokens_total`, `citron_prompt_cache_divergences_total`, `citron_prompt_cache_divergence_discarded_tokens_total`, `citron_prompt_cache_key_busy_total` | counter | |
| `citron_prompt_cache_parks_total`, `citron_prompt_cache_restores_total`, `citron_prompt_cache_moves_total`, `citron_prompt_cache_branches_total`, `citron_prompt_cache_releases_total`, `citron_prompt_cache_thinned_checkpoints_total` | counter | |
| `citron_prompt_cache_pin_restores_total`, `citron_prompt_cache_shared_restores_total`, `citron_prompt_cache_opening_pins_total` | counter | |
| `citron_prompt_cache_disk_restores_total`, `citron_prompt_cache_disk_overflows_total` | counter | |
| `citron_prompt_cache_evictions_total` | counter | `cause` |
| `citron_prompt_cache_store_bytes`, `citron_prompt_cache_store_entries` | gauge | `kind` |
| `citron_prompt_cache_store_budget_bytes`, `citron_prompt_cache_store_limit_bytes`, `citron_prompt_cache_disk_bytes`, `citron_prompt_cache_disk_entries` | gauge | |
| `citron_process_anon_bytes`, `citron_host_memory_available_bytes`, `citron_host_memory_floor_bytes` | gauge | |

The help text of each in `/metrics` says what it counts.
