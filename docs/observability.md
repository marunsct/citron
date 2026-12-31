# What a server says about itself

A server reports in five places:

| Where | What |
| --- | --- |
| `/dashboard` | [A page for people](#the-dashboard) |
| `timings` in each reply | Where this request's time went |
| `GET /stats/requests` and `--request-log DIR` | One [record](#request-records) for each request of the last 24 hours, and a [snapshot](#minute-snapshots) each minute (`type=snapshot`) |
| `GET /stats/now`, `/stats/window`, `/stats/timeline`, `/stats` | [The numbers of the dashboard](#the-numbers-as-json) |
| `GET /metrics` | Counters and [histograms](#metrics) for Prometheus |

Two kinds of time must not be mixed. **Request time** is what one request lived through; requests overlap, so eight of them can spend eight seconds in one. **GPU time** is what a card's thread did, and it cannot exceed the clock. A step that four requests share counts whole in each one's request time, and once in GPU time.

## The dashboard

The first line says how the server is. It stays in view.

| Word | Meaning |
| --- | --- |
| Healthy | Every GPU serves, and a slot is free or was a moment ago |
| Full | A request has waited for a slot for over 2 seconds, or requests waited for more than 5 seconds together in the last minute, or every slot was in use for most of it |
| Loading | A GPU loads the model |
| Degraded | A GPU failed or was taken out of service; the others serve |
| Down, Out of service | No GPU serves, and every request is refused |
| Stopping | The server lets running requests finish and refuses new ones |
| No answer | The page cannot reach the server, or it said nothing for 5 seconds. The page goes on trying, loses its colours, and says since when it has not been updated |

Then come four questions about the chosen window, each with a figure and a sentence. If something is wrong at this moment, they begin with that. The rest of the page has the numbers behind them:

* **Now**: the slots of each GPU. A row says which conversation holds the slot, what it does, how much of the slot it fills, how fast it decodes and how long others kept it waiting. An idle slot keeps the conversation that it names. A row with `…` is a request that has a slot but has not begun, so it does not know which one yet. Whoever may use [`/admin`](operations.md#who-may-do-this) also gets a button to take a GPU out of service or bring it back.
* **Timeline**: one lane for each slot. Press a block to see its request.
* **Speed**: how long requests take, what the time of all of them went to, and what each card did. "Half within" is the median.
* **Prompt cache**: misses by what changed and in which part of the prompt, with the tokens that were computed again for it. [What each cause means](api.md#why-a-prompt-missed-the-cache).
* **Requests**: press the time of one to see where its time went, with a sentence on why. The filters look through the whole window. "Slowest tenth" means those that took longer than 90% of the finished ones.
* **Conversations**: requests by `prompt_cache_key`, or by label if your clients send one.
* **Hardware and memory**: what the kernel tells about the cards, and what the prompt cache holds.
* **Advice**: what the numbers suggest to change, most of it from 50 finished requests on. Nothing is changed for you.
* **Settings**: what the server was started with.

In every picture of time the colour is the phase: orange for waiting, purple for restoring a conversation, blue for prefill, green for decode. What is no phase is grey. Hatched parts are waits, in which the GPU did something for another request.

The page's address holds the window, the filters and the open request, so you can bookmark or share it. Every chart has a table, and the arrow keys read its points. The page asks for the slots once a second and for the rest every ten seconds; in a tab that is not in front, once in 30 seconds. "Pause updates" stops that. Everything comes from the server itself, so the page works through a tunnel and offline.

Large windows are added up anew only once in a while (one of 24 hours every 12 minutes), so that open pages cost the GPUs nothing. Numbers that are older than 15 seconds say `as of` when they are. How full the slots were, the refusals, the memory, the sensors and the advice are always up to date.

If a part of the page cannot be read, a line at the top says which and since when. The page asks for it again after 10 seconds, then less and less often, up to every five minutes.

To work on the page without a GPU, `rake dashboard_demo` serves it over made-up cards and traffic, and prints the scenarios it has. To show the page to somebody without a server, `rake dashboard_preview` records three of them for a minute and writes `build/dashboard-preview.html`: the same page with that minute in it, in one file that asks nobody for anything.

### What the advice looks at

| Rule | When |
| --- | --- |
| Requests found no GPU | A request was refused while no GPU served, or none with slots as long as its prompt |
| The server is too small | A request was refused because the queue was full. Or every slot of a GPU was in use for more than 30% of the time, and one request in 20 waited over 2 s |
| Slow first tokens wait for others | In the slowest 5% of first tokens, more than 40% of the time was waiting for the GPU |
| A cause of cache misses | It cost more than 5% of all prompt tokens |
| Conversations dropped before they return | More than 5% of requests |
| Replies cut off by their limit | More than 2% of replies; or a reasoning budget ended more than 10% |
| Few drafted tokens hold | Under 25% |
| A card decodes slower | By more than 15%, with about as many requests in each step |
| A card is hot | Within 5 °C of its limit |
| Slots are larger than any request | In 24 hours none filled half of one |
| Room to spare | Slots in use under half of the time, nothing waited, and nothing is wrong now |

A preset with more and shorter slots is named only if the log covers the last 24 hours, the server ran for 6 of them, and the largest request of that time, prompt and reply, would have left a fifth of such a slot free. How fast more slots are is an estimate until you measure it with `diagnostics/bench-parallel-slots`.

## The numbers as JSON

All of them are `GET` requests that change nothing. Times are in seconds since 1970 and shares between 0 and 1. A field that is unknown is left out.

### `/stats/now`

Made to be asked for every second.

| Field | Meaning |
| --- | --- |
| `health` | As the `status` of [`GET /health`](api.md#health) |
| `uptime_s`, `model`, `logged` | `logged` counts the records written since the start: when it moves, there are new ones |
| `admin` | `open` if you may use `/admin`, `token` if you may with the admin token |
| `queue` | `waiting`, `oldest_ms` (how long the first has waited), `depth` (how many may), and with `--reserve-slots` `reserved` |
| `loops` | With `--loop-on-request`: `slots`, `busy` and `queued` of requests with several passes |
| `gpus` | For each: `gpu` (its name in `/admin`), `label`, `state`, `error`, `slots`, `busy`, `n_ctx`, [`hw`](#sensors) and `slot_list`: `slot`, `busy`, `key`, `tokens`, and `request` if one runs there |
| `live` | [Running requests](#running-requests) |
| `last_minute` | `busy_share` and `full_share` for each GPU, `all_full_share`, `queue_seconds`, `refused`, `generated_per_second`, over so many `seconds` |
| `last_hour` | `refused`, over so many `seconds` |

### `/stats/window?minutes=60`

| Field | Meaning |
| --- | --- |
| `at`, `now` | When the requests were added up, and when it answered. `saturation`, `refused`, `evictions`, `hardware`, `memory`, `health`, `advice` and `current` are as of `now`, the rest as of `at` |
| `covered_seconds` | How much of the window the log covers: a server that started ten minutes ago has no hour |
| `health` | As in `/stats/now` |
| `summary` | Counts, tokens, speeds and percentiles, as in `/stats` |
| `time_share` | Each [term](#where-the-time-of-a-request-goes) as a share of all requests' time |
| `slow_first_tokens` | The slowest 5%: from how many `ttft_ms` on, how many `requests`, and the `share` of each term before the first token |
| `contexts` | Tokens that requests held at their end: `p50`, `p99`, `max` |
| `saturation` | `busy_share`, `all_full_share`, `queue_seconds`, `queue_mean`, `queue_peak`, with `--reserve-slots` `reserved`, and for each of `gpus` `busy_share`, `full_share`, `phases` (shares of the time, `busy` being all of them together), `rows`, `rows_mean`, `decode_per_second` (the median) |
| `misses` | Rows of `cause`, `role` and `tool` of the part, `requests`, `lost_tokens`, `keys` (three of `key_count`). Records of older servers have a `reason` instead of a cause |
| `keys`, `labels` | `count`, and the 50 `rows` that lost the most tokens |
| `refused`, `evictions` | Counts by code and by cause |
| `hardware`, `hardware_by` | The [sensors](#sensors) of each GPU. `order` instead of `pci` if the driver did not say which card is which, so that they were matched by their order |
| `series` | 60 values for each chart, from `start` in steps of `seconds`. The last step is still going on |
| `advice` | `items` with `id`, `level` (`warn` or `info`), `title`, `text`, `try` |
| `current` | The [snapshot](#minute-snapshots) of now |

### `/stats/timeline?seconds=600`

`lanes`, one for each slot, with `blocks` for the requests that held it. `t` has six times in seconds after `from`: it got the slot, had its first turn, began to read its prompt, began its reply, had its last token, ended. `stalls` are `[at, seconds, cause]`. `queue` lists `[at, requests waiting from then on]`. Of more than 200 requests the answer is kept for a few seconds; `to` says of when it is.

### `/stats/requests`

The [records](#request-records), oldest first. `/stats/requests/ID` has one, by its ID or by the client's `X-Request-Id`.

| Parameter | |
| --- | --- |
| `hours` or `since` | From when on. All of the log without either |
| `after` | Only those written after the request with this ID; `404` if the log no longer has it. At most 200 without a `limit` |
| `limit` | The newest so many |
| `status`, `gpu`, `cause`, `key`, `min_ms` | Only those with this status or finish reason, on this GPU (its label), with this `cache_cause`, whose key, label or ID holds this text, that took at least so long |
| `type` | `request` (default), `snapshot` or `all` |
| `format` | `jsonl` for one record a line |

```sh
curl 'http://127.0.0.1:8080/stats/requests?hours=1&status=refused'
```

With `--request-log DIR` the records also go to `DIR/requests-YYYYMMDD-HH.jsonl` (hours in UTC) and the server's log to `DIR/server-YYYYMMDD-HH.log`. Files older than `--request-log-hours` (24) are deleted. A server that starts again reads the records back. At most 60 refusals are recorded each minute; `citron_refusals_total` counts all.

### `/stats?minutes=60&recent=100`

What the page used before it had the others: `current`, `live`, `summary`, `series` and the `recent` requests in one answer.

### Sensors

Read every 5 seconds from the files of the kernel's amdgpu driver, with no work for the GPU.

| Field | Meaning |
| --- | --- |
| `vram_used`, `vram_total` | Bytes, whoever holds them |
| `temp_c`, `temp_crit_c` | By sensor (`edge`, `junction`, `mem`): now, and the limit |
| `power_w`, `power_cap_w`, `fan_rpm`, `core_mhz`, `mem_mhz` | |
| `link_width`, `link_width_max`, `link_gts` | Lanes of the narrowest PCIe link between the card and the processor, those the card has, and the speed. An idle link runs slower |
| `busy_pct` | The driver's activity. It is near 100 long before the slots are full |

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
| `cache_path`, `cache_reason`, `cache_diverged_at`, `cache_restored_at`, `cache_part`, `cache_cause`, `cache_lost_tokens`, `cache_held_ms`, `history_tokens`, `discarded_tokens`, `openings` | How the cache served it ([api.md](api.md#why-a-prompt-missed-the-cache)) |
| `tokenize_ms` | Time to turn the prompt into tokens |
| `draft_n`, `draft_accepted`, `draft_batched_n`, `draft_by_pos`, `draft_copy_n`, `draft_copy_accepted` | Drafted tokens, how many held, tokens decoded in shared steps, and drafts by place in the block and by copying |
| `empty_reply`, `ended_in_reasoning`, `thinking_loop_at`, `tool_calls`, `guided` | What the reply held ([output.md](output.md)) |

A request refused before it had a place in line has `v`, `id`, `client_id`, `label`, `status`, `refusal`, `http`, `stream`, `key`, `prompt_tokens` and `parse_ms`, as far as they were known.

## Running requests

`live` in `GET /stats/now` and `GET /stats` has one entry for each request with a place in line. `slot` is there once it has begun, `gpu` with several GPUs, and `/stats` has all that is known of it:

| `phase` | Meaning |
| --- | --- |
| `queued` | Waits for a slot |
| `moving` | Has a slot; another GPU parks its conversation |
| `waiting_gpu` | Has a slot; another request has the GPU |
| `restoring` | Setup: the conversation is copied to the GPU |
| `prefill` | Its prompt is read: `processed` of `prompt_tokens` |
| `decode` | It generates: `generated` tokens so far |

`phase_ms` is the time in that phase, `age_ms` the time since it arrived, and `blocked_ms` how long others had the GPU while it could have gone on. `priority` is there if it is [`high` or `low`](api.md#priority).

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
| `uptime_s` | Seconds since the start. Where it falls from one snapshot to the next, the server started again and the counters too |

`slots`, `busy`, `queued`, `gpus`, `hw` (the [sensors](#sensors) of each GPU), the `store_*` fields (what the prompt cache holds: `store_kinds` by kind, and `store_entries` conversations), `disk_bytes`, `disk_entries` and the memory fields are values of the moment. `cache_requests`, `cached_tokens` and `computed_tokens` are counters too.

With `--reserve-slots` (`reserved_slots`), requests can wait while the reserved slot is free: `queue_seconds` grows, and `all_full_seconds` only while that slot is in use too.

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
| `citron_gpu_temperature_celsius` | gauge | `gpu`, `sensor` | As `temp_c` of the [sensors](#sensors); like the next three, only where the kernel tells |
| `citron_gpu_power_watts` | gauge | `gpu` | As `power_w` |
| `citron_gpu_vram_used_bytes` | gauge | `gpu` | As `vram_used` |
| `citron_gpu_link_width` | gauge | `gpu` | As `link_width` |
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
| `citron_prompt_cache_pin_restores_total`, `citron_prompt_cache_shared_restores_total`, `citron_prompt_cache_opening_pins_total`, `citron_prompt_cache_opening_holds_total` | counter | |
| `citron_prompt_cache_disk_restores_total`, `citron_prompt_cache_disk_overflows_total` | counter | |
| `citron_prompt_cache_evictions_total` | counter | `cause` |
| `citron_prompt_cache_store_bytes`, `citron_prompt_cache_store_entries` | gauge | `kind` |
| `citron_prompt_cache_store_budget_bytes`, `citron_prompt_cache_store_limit_bytes`, `citron_prompt_cache_disk_bytes`, `citron_prompt_cache_disk_entries` | gauge | |
| `citron_process_anon_bytes`, `citron_host_memory_available_bytes`, `citron_host_memory_floor_bytes` | gauge | |

The help text of each in `/metrics` says what it counts.
