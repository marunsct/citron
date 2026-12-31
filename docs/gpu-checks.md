# GPU checks

`rake test` runs without a GPU and without a model. What only a card can prove is listed here. `rake gpu_checks` prints the list, `RUN=1 rake gpu_checks` runs it, and `ONLY=text` picks the checks whose title has that text.

The list ends with how long they take together. Stop the server first, or use a card that it does not. Set these variables:

| Variable | Value |
| --- | --- |
| `GPU` | The card's Vulkan index |
| `GPUS` | Two cards' indexes, such as `1,2`, for the checks that need both |
| `MODEL` | The first shard of the target GGUF |
| `DRAFT` | The Q8_0 DFlash2 drafter |
| `ADAPTER` | The three-pass adapter (`--looped`) |

To add a check, write a `## title`, a `Minutes:` line, a `Pass:` line and one `sh` block. It must exit with an error if it fails; if someone has to read its output, say so under `Pass:`.

## Batched decode matches each conversation alone

Minutes: 5
Pass: it exits 0; every row's candidates and logits match bit for bit, with and without the drafter's graphs.

```sh
diagnostics/check-batched-decode --gpu $GPU $MODEL
diagnostics/check-batched-decode --gpu $GPU --draft $DRAFT $MODEL
```

## Batch speculation matches each conversation alone

Minutes: 8
Pass: both exit 0.

```sh
diagnostics/check-batch-speculation --gpu $GPU --server-graphs --draft $DRAFT $MODEL
diagnostics/check-batch-drafting --gpu $GPU $MODEL $DRAFT
```

## A prompt's logits do not depend on the cache, on every grid

Minutes: 15
Pass: it exits 0; the runs with grids 512, 1024 and 2048 show no difference.

```sh
diagnostics/check-stable-prefill --gpu $GPU --draft $DRAFT --grids 512,1024,2048 $MODEL
diagnostics/check-stable-prefill --gpu $GPU --draft $DRAFT --draft-window --grids 512,2048 $MODEL
```

## Looping on request matches servers of one kind

Minutes: 10
Pass: it exits 0; plain requests match a plain server and looped ones a looped server.

```sh
diagnostics/check-loop-on-request --gpu $GPU $ADAPTER $MODEL
```

## Agents that share a cache key or a pinned opening

Minutes: 12
Pass: it exits 0; every line says SAME, and the protected stage returns with fewer than 2400 tokens to prefill, the other one with more than 20000. Of two agents that start at once, the second prefills fewer than 3600.

```sh
diagnostics/check-shared-cache --gpu $GPU --draft $DRAFT $MODEL
```

## The cost of a decode step at 4 to 8 rows

Minutes: 20
Pass: read the profile; each row past the fourth adds less than about 0.8 ms to a step.

```sh
diagnostics/bench-rows-long-context --rows 4,6,8 --context 85000 $MODEL -- --gpu $GPU
```

## The GPUs are listed with their memory and link

Minutes: 1
Pass: read the table; each card's name, VRAM and PCI address are right, and the link is that of its slot (`x4 of x16` for a card in a four-lane slot). It loads nothing, so a running server may stay.

```sh
bin/citron --list-gpus
```

## The memory plan is what a server takes

Minutes: 20
Pass: it exits 0; for each preset, plan and VRAM in use differ by at most 0.3 GiB.

```sh
diagnostics/check-memory-plan --gpu $GPU $MODEL -- --draft $DRAFT
diagnostics/check-memory-plan --gpu $GPU --presets agents-8+loop $MODEL -- --draft $DRAFT --looped $ADAPTER
diagnostics/check-memory-plan --gpu $GPUS --presets mixed $MODEL -- --draft $DRAFT
```

## A GPU without room for the model is left out, and comes back

Minutes: 10
Pass: it exits 0; the other GPU answers every request meanwhile. It needs both GPUs of the list to itself.

```sh
diagnostics/check-gpu-recovery --gpus $GPUS $MODEL
```

## A GPU is drained and comes back under load

Minutes: 10
Pass: it exits 0; the VRAM in use falls by what was planned, the other GPU goes on with the conversation from the cache, and no request fails. The check sets `--cache-sessions auto`: its own short requests would otherwise push the conversation out of the cache. It needs both GPUs of the list to itself.

```sh
diagnostics/check-gpu-drain --gpus $GPUS $MODEL -- --draft $DRAFT
diagnostics/check-gpu-drain --gpus $GPUS --slots 4x170000,8x85000 --rounds 1 $MODEL -- --draft $DRAFT --batch-speculate --stable-prefill
```

## Copying drafts, the thinking guard and guided output

Minutes: 20
Pass: it exits 0: greedy replies are the same with `--draft-copy`, guided replies are valid and none ends inside its reasoning. If a guided reply failed, the lines below say where. Read the tokens per second too: with copying, the first reply (a file repeated) is faster and the second not slower; and few guided tokens needed a fallback.

```sh
diagnostics/check-output-options --rounds 8 $MODEL -- --gpu $GPU --draft $DRAFT --parallel 4 --batch-speculate
```

## The thinking guard and guided calls on real work

Minutes: 30
Pass: read the metrics after a replay of the harness's requests: fewer `reasoning_only` and `empty` replies than without the guard and no new failures; with strict tools no `schema_invalid` call, fallbacks rare, and decoding under 2% slower.

```sh
bin/citron --listen 8095 --gpu $GPU --model $MODEL --draft $DRAFT --parallel 4 --batch-speculate --thinking-guard --guided-output & server=$!; echo 'Replay against port 8095, read /metrics, then press Enter.'; read -r _; curl -s http://127.0.0.1:8095/metrics | grep -E 'citron_(replies|tool_calls|guided|thinking)'; kill $server
```

## The simulator's costs match a card

Minutes: 20
Pass: read the profile; put the step times at 4 to 8 rows into `SimCosts::TABLE` (`test/support/sim_target.rb`: `step_ms`, `row_ms`). Then `diagnostics/sim-replay --follow` on a day of request logs gives the rows per step and the tokens per second of that day within 10%.

```sh
diagnostics/bench-rows-long-context --rows 4,5,6,7,8 --context 85000 $MODEL -- --gpu $GPU
```

## A shorter prefill turn gives the same logits

Minutes: 5
Pass: it exits 0; every line says `turns agree`.

```sh
diagnostics/check-stable-prefill --gpu $GPU --draft $DRAFT --turns 4096 $MODEL
```

## An urgent request passes agents that wait

Minutes: 10
Pass: read it. The chat's `queue_ms` is near 0 with a reserved slot, while the agents' are not. Run the harness, or any eight requests at a time, against port 8095 meanwhile.

```sh
bin/citron --listen 8095 --gpu $GPU --model $MODEL --draft $DRAFT --slots 4x170000 --batch-speculate --stable-prefill --reserve-slots 1 & server=$!; until curl -sf http://127.0.0.1:8095/health; do sleep 1; done
echo 'Start the agents, then press Enter.'; read -r _
for i in 1 2 3 4 5; do curl -s http://127.0.0.1:8095/v1/chat/completions -H 'Content-Type: application/json' -H 'X-Citron-Priority: high' -d '{"messages": [{"role": "user", "content": "Say hello."}], "max_tokens": 50}' >/dev/null; sleep 5; done
curl -s 'http://127.0.0.1:8095/stats/requests?limit=60' | ruby -rjson -e 'JSON.parse($stdin.read).each { |r| puts r.values_at("priority", "status", "queue_ms", "ttft_ms").inspect }'; kill $server
```

## Claude Code and Codex finish a task

Minutes: 15
Pass: read it. Each client lists the files, reads one and answers, without an error. The metrics then show `citron_refusals_total` at 0 and cached prompt tokens; and in the last requests' records, `cache_reason` is `hit` from the second turn of each conversation on. (`tools_changed` in the second turn means that an MCP server of Claude Code's was not ready for the first: not a fault of the server's, see [clients.md](clients.md#claude-code).) It needs both clients installed ([clients.md](clients.md) has their settings; the second one reads `~/.codex/config.toml`).

```sh
bin/citron --listen 8095 --gpu $GPU --model $MODEL --draft $DRAFT --slots 2x170000 --model-id citron --model-alias claude-haiku-5-5 & server=$!; until curl -sf http://127.0.0.1:8095/health; do sleep 1; done
ANTHROPIC_BASE_URL=http://127.0.0.1:8095 ANTHROPIC_AUTH_TOKEN=local ANTHROPIC_MODEL=citron CLAUDE_CODE_MAX_CONTEXT_TOKENS=170000 CLAUDE_CODE_GATEWAY_HINT_HEADERS=1 MCP_CONNECTION_NONBLOCKING=0 claude -p 'List the files here, read the README and say in one sentence what this is.'
codex exec -c model=citron -c model_provider=citron -c model_context_window=170000 -c 'model_providers.citron={name="citron", base_url="http://127.0.0.1:8095/v1", wire_api="responses"}' 'List the files here, read the README and say in one sentence what this is.'
curl -s http://127.0.0.1:8095/metrics | grep -E 'citron_(refusals_total|tool_calls_total|prompt_cache_.*requests)'; curl -s 'http://127.0.0.1:8095/stats/requests?limit=20' | ruby -rjson -e 'JSON.parse($stdin.read).each { |r| puts r.values_at("id", "status", "prompt_tokens", "cached_tokens", "cache_reason", "cache_cause").join(" ") }'; kill $server
```

## The dashboard shows the cards' sensors

Minutes: 5
Pass: read it. The files exist and can be read. After a minute of requests, `hw` of each card has its temperature, power and memory, `link_width` is that of its slot (the smaller one for a card in a four-lane slot), and `hardware_by` is `pci`. Then open `/dashboard` in a browser, in light and dark and on a phone: the timeline fills, and nothing overlaps or runs off the side. A browser on a computer may keep a window at 500 pixels or more, whatever size it is asked for, so use a phone or the browser's own view of one, not a cropped picture.

```sh
ls -l /sys/class/drm/card*/device/gpu_busy_percent /sys/class/drm/card*/device/mem_info_vram_used /sys/class/drm/card*/device/current_link_width; lspci -t
bin/citron --listen 8095 --gpu $GPUS --model $MODEL & server=$!; until curl -sf http://127.0.0.1:8095/health; do sleep 1; done
for i in 1 2 3 4; do curl -s http://127.0.0.1:8095/v1/chat/completions -H 'Content-Type: application/json' -d '{"messages": [{"role": "user", "content": "Write about the sea."}], "max_tokens": 1500}' >/dev/null & jobs="$jobs $!"; done
sleep 12; curl -s http://127.0.0.1:8095/stats/window | ruby -rjson -e 'w = JSON.parse($stdin.read); puts w["hardware_by"], w["hardware"]'; wait $jobs; echo 'Open http://127.0.0.1:8095/dashboard, then press Enter.'; read -r _; kill $server
```
