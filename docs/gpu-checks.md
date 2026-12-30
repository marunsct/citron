# GPU checks

`rake test` runs without a GPU and without a model. What only a card can prove is listed here. `rake gpu_checks` prints the list, `RUN=1 rake gpu_checks` runs it, and `ONLY=text` picks the checks whose title has that text.

Stop the server first, or use a card that it does not. Set these variables:

| Variable | Value |
| --- | --- |
| `GPU` | The card's Vulkan index |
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

## The cost of a decode step at 4 to 8 rows

Minutes: 20
Pass: read the profile; each row past the fourth adds less than about 0.8 ms to a step.

```sh
diagnostics/bench-rows-long-context --rows 4,6,8 --context 85000 $MODEL -- --gpu $GPU
```
