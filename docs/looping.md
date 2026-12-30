# Three passes through the looped layers

Download Jason Titus's [three-pass adapter](https://huggingface.co/sliderforthewin/Looped-Qwen4-35B-A3B/resolve/1574631bdf25566d969a65292cc41234da4228c8/mlx/default_t3/loop_adapter_mlx.safetensors) and pass it with `--looped /path/to/loop_adapter_mlx.safetensors`. It works with a drafter (`--draft`).

On its own, `--looped` runs three passes for every request. With `--listen`, `--loop-on-request` lets each request choose:

```sh
bin/citron --listen --model "$gguf" --looped "$adapter" --loop-on-request 65536 --slots 4x170000 --draft "$draft_gguf"
curl localhost:8080/v1/chat/completions -H 'Content-Type: application/json' -d '{"loop_passes": 3, "messages": [{"role": "user", "content": "Hi"}]}'
```

* A request without `loop_passes`, or with `1`, runs the plain model as if there were no adapter.
* A request with `loop_passes: 3` may hold as many tokens as `--loop-on-request` says (65536 by default), prompt and reply together.
* Each GPU runs one such request at a time. It takes turns with the others, `--slot-quantum` tokens each (`--loop-quantum` sets another number for it), and speculates with `--draft` whoever else decodes; `--no-loop-draft` turns that off.
* The server never answers with another number of passes than asked for. It returns `400` `loop_unsupported` if it cannot run that many, `400` `loop_context_exceeded` if the prompt is too long, and `503` `loop_busy` if every GPU already has such a request. `--loop-queue N` (0 by default) lets N more wait instead, where others may pass them.
* Every reply names its passes in `timings.loop_passes`. An older server ignores the field, so check that `GET /props` lists 3 under `loop.passes` first.
* Plain and looped conversations share nothing in the prompt cache, even under one key. Choose for a task, not for a turn.

The extra state takes about 1 GiB on each GPU at 65,536 tokens and four slots of 170K. Prompts then run in pieces of up to 2,048 tokens instead of 4,096, and a looped prompt in pieces of 128, so it is read several times more slowly. `diagnostics/check-loop-on-request` compares both kinds with servers of one kind.
