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
