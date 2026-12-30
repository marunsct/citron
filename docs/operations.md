# Running a server

[config.md](config.md) says how to set one up, [api.md](api.md) what its replies mean. This page is about a server that runs.

## Take a GPU out and bring it back

A server with several GPUs goes on serving while one of them does something else: a test of another build, a different model, a driver check.

```sh
curl -X POST -H 'Content-Type: application/json' http://127.0.0.1:8080/admin/gpus/2/drain
curl http://127.0.0.1:8080/admin/gpus            # until its state is drained
# ... use the card ...
curl -X POST -H 'Content-Type: application/json' http://127.0.0.1:8080/admin/gpus/2/resume
```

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
