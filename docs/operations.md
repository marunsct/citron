# Running a server

[config.md](config.md) says how to set one up, [api.md](api.md) what its replies mean. This page is about a server that runs. [observability.md](observability.md) describes its dashboard and what it measures.

## When something is wrong

| What you see | What it is | What to do |
| --- | --- | --- |
| `503` with code `queue_full`; the dashboard says Full | Every slot is in use and `--queue-depth` requests wait | Clients should wait for `Retry-After` and try again. If it happens often, let more wait or add slots; the dashboard's advice says which presets the contexts allow |
| The dashboard says Degraded | A GPU failed, or somebody drained it | It names the GPU and its last error; see below |
| `GPU memory is full` | Another program holds the card's memory, or the settings do not fit | Close the program, and the card comes back by itself. Or use shorter or fewer slots: `--print-config` shows what fits |
| `Vulkan returned -4` | The driver lost the card | The kernel's log (`dmesg`) says why |
| The log says that a GPU thread stopped | The server cannot use that card any more | Restart it |
| The hit rate fell | Prompts changed, or conversations were dropped | The dashboard lists the causes, the tokens that each cost and the conversations |
| One card is slower | Heat, power, a narrow PCIe slot, or more requests in each of its steps | Compare the cards on the dashboard, under Hardware and under Speed |
| A chat waits while agents run | The agents have every slot, or read long prompts | [Let it go first](#the-chat-feels-slow-while-agents-run) |
| Requests are slow but the GPUs have free slots | The requests themselves: long prompts that missed the cache, long replies | Open one on the dashboard. It says where its time went |

## When a GPU fails

Clients do not see one failure. The GPU is set up again, and every request it was running goes to the front of the line and runs once more, on another GPU if there is one. Only a stream that has already sent a part of its reply ends with an error.

After three failures in a row the GPU goes out of service. Requests go to the others, `GET /health` says `degraded`, and the log has a line with `OUT OF SERVICE`. Every 60 seconds the server tries to load it again, but only while the memory that it planned to take is free there. If no GPU is left it tries after 5 seconds, and then less and less often. A success in between starts the count again, and one request that fails over and over counts once, or not at all if a second GPU failed on it too. Only errors that the device reports count: an error in the engine itself ends the request that met it with `500`, and only the requests beside it run again. The same goes for a GPU that could not load at the start.

`--gpu-fail-after N` changes the three (0 keeps a failing GPU in service), and `--gpu-retry SECONDS` the 60 (0 never tries again). `citron_replica_state`, `citron_gpu_failures_total` and `citron_requests_requeued_total` in `GET /metrics` tell a monitor.

## Take a GPU out and bring it back

A server with several GPUs goes on serving while one of them does something else: a test of another build, a different model, a driver check.

```sh
curl -X POST -H 'Content-Type: application/json' http://127.0.0.1:8080/admin/gpus/2/drain
curl http://127.0.0.1:8080/admin/gpus            # until its state is drained
# ... use the card ...
curl -X POST -H 'Content-Type: application/json' http://127.0.0.1:8080/admin/gpus/2/resume
```

The dashboard has a button for each GPU that does the same, and asks first. It is there for whoever may use `/admin` ([below](#who-may-do-this)). With an `--admin-token` it asks for the token, keeps it until the page is closed and stores it nowhere.

The number is the GPU's Vulkan index, as in `--gpu`. The only GPU of a server that was started without `--gpu` is called `default`. Both calls answer `202` at once, with the state the GPU is in now:

```json
{"gpu": 2, "state": "draining", "busy": 1, "slots": 4, "n_ctx": 170000, "vram": {"planned": 22880000000, "used": 23100000000}}
```

| State | Meaning |
| --- | --- |
| `loading` | The model loads. Requests wait for it if no other GPU serves |
| `ready` | It serves |
| `draining` | It takes no new request. Those it runs (`busy`) end first, however long they take |
| `drained` | Its memory is free. It stays out until you resume it |
| `failed` | It failed and is tried again by itself (`--gpu-retry`) |

What happens to its conversations: one that sits idle there moves to another GPU as soon as a request continues it, and when the last request has ended, all that are left are parked in the shared cache in host memory. Any GPU resumes them from there (`cache_path` is `parked`). They need room in `--cache-size`: if there is too little, the ones unused for longest are dropped, or written to disk with `--cache-disk-overflow`.

* `vram.used` is what everything on the card takes, in bytes, and `vram.planned` what the server takes when it is loaded. `used` falls by about that much once the state is `drained`.
* A resume while the GPU still drains calls the drain off, and nothing is loaded again. If the model cannot be loaded, say because the other program still runs, the GPU is `failed` and tried again like any other.
* The last GPU that is ready is refused with `409` and code `last_gpu`. Add `?force=1` to drain it too; every request then gets `503` with code `unavailable`, until a resume.
* If GPUs have [different slots](config.md#slots-and-context), draining the one with the long slots leaves nobody for long prompts. They get `503` `unavailable`, also those that already wait.
* `GET /health` says `degraded` while a GPU is out, and `drained` with `503` if all of them are. The `citron_replica_state` metric has both states.
* The server may be stopped at any time. A stop saves the conversations of a GPU that still drains, too.

### Who may do this

`/admin` answers only requests from the machine itself: from a loopback address, for a host name such as `localhost`, and without a header that a proxy adds (`X-Forwarded-For`, `X-Forwarded-Host`, `X-Forwarded-Proto`, `X-Real-IP`, `Forwarded`, `Via`). Others get `403`.

A reverse proxy on the same machine that adds none of these headers cannot be told from you. **Behind a proxy, set `--admin-token`.** With `--allow-host` the server takes it that there is one, and `/admin` answers nobody without the token.

On a server with an `--api-key` they need the key, too.

With `--admin-token TOKEN`, whoever sends `Authorization: Bearer TOKEN` may use it from anywhere, and nobody without it, on the machine or not. The API key does not open `/admin` then, nor does the token open anything else. Put the token into the config file (`admin-token: ...`), and make that readable for you only: other users see a command line. The server speaks plain HTTP, so on a network you do not trust, use a tunnel or a proxy with TLS.

## The chat feels slow while agents run

First find out what it waits for: `queue_ms` in its `timings` is the wait for a slot, `gpu_wait_ms` and `blocked_prefill_ms` the wait for others once it has one ([observability.md](observability.md)).

**It waits for a slot.** Then every slot is taken by the agents.

1. Send the chat's requests with [high priority](api.md#priority). A chat goes first when a slot comes free, which costs nobody anything.
2. If the agents themselves wait longer than 30 seconds, most of them count as urgent too by then, and the chat gains little in its worst cases. Raise `--queue-age-limit`, such as to 120.
3. If it should not wait at all, keep a slot for it: `--reserve-slots 1`. Only requests of high priority may have that slot, so it does nothing for a client that does not send one, and the agents have one less. The first chat then starts at once. While it runs, the agents may take all the other slots, so a second chat at the same time waits as before; `--reserve-slots 2` is for two. It counts over all GPUs together, so the chat may start on another GPU than its last message; its conversation then moves there. Where GPUs have slots of different sizes, a long chat may still wait for a large one.

A simulation of 12 agent runs on two GPUs with 4 slots each, and a chat message a minute (two runs of two hours; no GPU was involved):

| | Wait for a slot: median, 95th percentile | Agents' requests an hour |
| --- | --- | --- |
| No priority | 27 s, 80 s | 538 |
| High priority | 8 s, 75 s | 543 |
| High priority, `--queue-age-limit 120` | 4 s, 17 s | 542 |
| High priority, `--reserve-slots 1` | 0 s, 0 s | 508 |

With 8 runs on the same slots a chat rarely waits: the median is 0 in every case, and the 95th percentile falls from 26 to 16 seconds with high priority, or to 0 with a reserved slot.

**It waits for the GPU.** While a long prompt is read, replies on that GPU stand still, for up to two seconds at a time. With `--stable-prefill` it is half a second at a time (a grid of 2048 tokens). Without it, `--prefill-turn 4096` shortens it: in the same simulation the 95th percentile of the pauses over 250 ms went from 2.2 to 1.6 seconds. There are more of them, and requests an hour and time to the first token stay as they were.

**Everything waits.** Then there is more work than slots, and no order of the line helps: more slots do ([config.md](config.md#presets)).

## As a systemd service

```ini
[Unit]
Description=Citron
After=network.target

[Service]
User=citron
ExecStart=/opt/citron/bin/citron --config /etc/citron.yml
Restart=on-failure
# Settings that cannot work: do not try them over and over.
RestartPreventExitStatus=78
KillMode=mixed
TimeoutStopSec=90

[Install]
WantedBy=multi-user.target
```

On SIGTERM the server refuses new requests, gives running ones `--shutdown-grace` seconds (5), cancels the rest, which takes up to 15 seconds, and with `--cache-disk` writes the prompt cache for up to `--cache-disk-save-seconds` (30). `TimeoutStopSec` must be longer than all of that together, or systemd kills it before the cache is saved. A second signal stops it at once, without saving.

The user needs access to the cards: on most systems, the groups `render` and `video`.

## Checks on a GPU

`rake test` needs no GPU and no model. What only a card can prove is in [gpu-checks.md](gpu-checks.md): `rake gpu_checks` prints the list, and `RUN=1 rake gpu_checks` runs it. Do that after an update of the driver or of Citron, on a card that no server uses.

## Environment variables

None of them is a setting ([config.md](config.md) has those). They are for measuring and for finding faults: on a server in use, leave all but the first two alone.

| Variable | Effect |
| --- | --- |
| `CITRON_PROFILE=1` | Each GPU thread prints what it spent its time on whenever it runs out of work. `GET /metrics` has the same totals without it |
| `CITRON_POLL=0` | Sleep instead of polling while the GPU runs. Frees a CPU core for each GPU during decoding, at some cost in speed |
| `CITRON_SLOT_TRACE=1` | Print every turn and shared step |
| `CITRON_DEBUG=1` | Say why batch speculation is off, if it is |
| `CITRON_PROFILE_PROMPT`, `CITRON_PROFILE_VERIFY_WIDTH`, `CITRON_PROFILE_WEIGHTS`, `CITRON_PROFILE_DRAFT`, `CITRON_PROFILE_GATE_REPLAY` | Time the GPU's work in detail, for `bin/citron-bench` |
| `CITRON_PROFILE_TICKS=FILE` | Write the GPU's timestamps of a run without `--listen` |
| `CITRON_REPLAY=NAMES` | Run some kernels twice, to see what they cost |
| `CITRON_SPLIT_FFN`, `CITRON_ATTN_SPLIT=N`, `CITRON_JOIN_ALL=1` | Other ways to split the work of a layer. The first one turns batched decoding off |

[benchmark.md](../benchmark.md#environment-variables) has those of its tools.
