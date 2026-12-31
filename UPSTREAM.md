# Upstream

This fork follows [kazuho/citron](https://github.com/kazuho/citron). Upstream has since moved its Qwen4 engine to [kazuho/citri-qwen4-rx7900xtx](https://github.com/kazuho/citri-qwen4-rx7900xtx) and its server to [kazuho/citri](https://github.com/kazuho/citri).

**Last reviewed: `4a4df30` (2026-12-30).** Look at what came after it, add a row below for each change worth a decision, and move this line.

```sh
git remote add upstream https://github.com/kazuho/citron.git
git fetch upstream
git log --oneline 4a4df30..upstream/main
```

Shaders, graphs and C files still apply with few conflicts, so avoid cosmetic edits in `src/`, `ext/`, `shaders/`, `qwen4*.rb` and `graph*.rb`. The server, the prompt cache and the schedulers have diverged: port ideas there, not patches.

## Ported

| Upstream | What | Here |
| --- | --- | --- |
| `bf9b988` | Ignore trailing unit dimensions in GGUF shapes | cherry-picked, `495c3bc` |
| `a29699c` | Fail when the arenas exceed the VRAM budget | cherry-picked, `fde38e5` |
| `bdc717e` | Packed Q8 mixer-down for every prompt tail | cherry-picked, `2c6715f`; `caa0bb7` retires disk cache entries from before it |
| `55d2d15` | Run the drafter's independent steps together | cherry-picked, `2cd6090` |
| `20cdbe4` | Poll for the end of short runs | adapted, `234ae41` |
| `7ff7a32`, `e35c341` | Tokenize without the GVL, once | rewritten, `7f970b9` |
| `693ad26` | Compare the verifier with the graphs a server records | adapted, `4617516` |
| `446456c` | Thin old checkpoints before dropping any | adapted, `784ee44` |
| `1ea2124` | `/props` reports that images are accepted | rewritten |
| `5ec817e` | Tests require `minitest/mock`, for Minitest 6 | rewritten |

## Skipped

| Upstream | Why |
| --- | --- |
| Several sessions on one card (citri pull request 11) | It takes turns and does not batch decode steps, and it ignores `prompt_cache_key`. This fork's slots do both. |
| The split into a front end and one gem per engine | Churn for a single-machine fork, and every later pick would get harder. |

## Open

| Upstream | What it needs |
| --- | --- |
| Faster decode kernels in citri-qwen4-rx7900xtx (its README reports about 11 to 16% on plain decode) | A diff of the shaders against a tree that has diverged, and a GPU: batched, looped and drafted decoding all bind them. |
| Prefill width chosen from the expert geometry instead of the GGUF's name (its pull request 11) | A look at `Qwen4.prefill_batch`. |
