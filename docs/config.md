# Configuring a server

A server takes its settings from the command line, a config file and presets. [options.md](options.md) lists every option. No environment variable changes a setting.

## Which value counts

For each option, the first of these that names it:

1. the command line
2. the config file (`--config FILE`)
3. the preset (`--preset NAME`)
4. the default

`citron --print-config` with the options you would start with prints every value and which of the four it is from, then the [memory plan](#the-memory-plan), and exits. It loads no model.

## The config file

A YAML file. Its keys are the names of the options without the dashes:

```yaml
listen: 0.0.0.0:8080
model: ~/models/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf
draft: ~/models/Qwen4-35B-A3B-DFlash2-Q8_0.gguf
gpu: all
preset: agents-12
stable-prefill: true
pin-prefixes: 8
cache-size: 40960
cache-disk: /var/cache/citron
request-log: /var/log/citron
```

```sh
citron --config citron.yml                     # as written
citron --config citron.yml --slots 4x170000    # with other slots
```

* An option without a value on the command line, such as `--langfix` or `--batch-speculate`, takes `true` or `false`. `--no-batch-decode` is `batch-decode: false`.
* An option whose value may be left out, such as `--listen` or `--stable-prefill`, takes its value, `true` or `false`. `true`, like the bare flag, uses the value that the file or the preset below gives, or else the default. So `citron --listen --config citron.yml` listens where the file says.
* Other values are written as on the command line. A list of GPUs may be `1,2` or `[1, 2]`. `~` stands for your home directory.
* JSON is YAML too, so a JSON file works.
* A name that Citron does not know, one that is there twice and a value that does not fit stop the start, with the line in the message.

## Slots and context

A slot is a conversation that stays on the GPU. Each GPU runs as many requests at once as it has slots.

| Written | Means |
| --- | --- |
| `--slots 4x170000` | 4 slots per GPU, 170,000 tokens each |
| `--slots 4 --slot-context 170000` | the same |
| `--parallel 4 --context-size 680000` | the same: `--context-size` is what all slots of a GPU share |

`--slot-context` and `--context-size` exclude each other in one place; between places the first one counts.

### Different slots for each GPU

Long conversations need large slots, and more slots serve more requests. With two GPUs you can have both:

| Written | Means |
| --- | --- |
| `--slots 1=4x170000,2=8x85000` | GPU 1 has 4 slots of 170,000 tokens, GPU 2 has 8 of 85,000 |
| `--slots 4x170000,8x85000` | the same in the order of `--gpu`; GPUs beyond the list get the last shape |
| `--preset mixed` | the same |

In a config file, `gpus` changes the slots of single GPUs. It takes `slots`, `slot-context` and `context-size`, and goes before the rest of the file, but not before a flag:

```yaml
gpu: 1,2
slots: 4x170000
gpus:
  2: { slots: 8x85000 }
```

How requests are placed then:

* A request goes only to a GPU whose slots hold its prompt and the reply it asks for (`max_tokens`). If it does not say, room for 16,384 tokens of reply is enough. So a client that always asks for far more than it needs sends everything to the large slots.
* A prompt that no slot of the server holds is refused with `context_length_exceeded`.
* Among the GPUs that fit, the one that is less busy for its number of slots gets it, and on a tie the one with the smaller slots.
* A conversation that outgrows its slot moves to a larger one, and keeps its cache.
* While a long request waits for a large slot, others may start before it in the small ones. The next large slot is its own.
* `/props` and `/slots` give each GPU's or slot's tokens as `n_ctx`; `default_generation_settings.n_ctx` is the largest.

Looped requests may hold the same number of tokens on every GPU, at most what the smallest slot has. With `--stable-prefill`, keep all slots at 32,768 tokens or more: shorter ones read prompts in narrower pieces, which rounds differently.

### Let the server work it out

`auto` stands for the one number that you leave to the memory of the GPUs:

```sh
citron --listen --gpu 1,2 --slots 6 --slot-context auto ...       # the longest slots of which 6 fit
citron --listen --gpu 1,2 --slots auto --slot-context 85000 ...   # the most slots of this size, up to 8
```

It uses what is free on the card when the server starts, less `--vram-reserve`, or less 512 MiB if that is 0. Contexts are whole thousands. Cards of the same size get the same. The start (and `--print-config`) shows the result. Since it depends on what else runs, put the numbers it finds into your config file if you want the same server every time. `auto` never changes a number that you give, and it needs the GPU: without one the server does not start.

### Which GPUs

`--gpu all` takes every RDNA3 card, the one with the widest PCIe link first. An integrated GPU counts only if there is no card. `--list-gpus` shows the indexes, the free memory and the links.

## Presets

| Name | Sets | For |
| --- | --- | --- |
| `agents-8` | `slots: 4x170000` | 8 requests on two GPUs, long conversations |
| `agents-12` | `slots: 6x113000` | 12 requests on two GPUs |
| `agents-16` | `slots: 8x85000` | 16 requests on two GPUs, shorter conversations |
| `agents-16-wide` | `slots: 8x100000` | as `agents-16`, with about 1 GiB of a 24 GB card left |
| `mixed` | `slots: 4x170000,8x85000` | 12 requests: long conversations on the first GPU, more of them on the others |
| `long` | `slots: 1x262144` | one conversation at a time |

With a preset, `--queue-depth` is twice the number of slots of all GPUs, and `--cache-sessions` twice the slots of a GPU (on average) but at least 4, unless you set them.

`+loop` after the name adds `loop-on-request: 65536`. It needs `--looped FILE`:

```sh
citron --listen --config citron.yml --preset agents-8+loop --looped loop_adapter_mlx.safetensors
```

A config file can define presets of its own:

```yaml
presets:
  night:
    slots: 8x90000
    queue-depth: 64
```

## The memory plan

Before it reads the model, `citron --listen` works out how much GPU memory these settings take, prints it, and compares it with what each GPU has free:

```
2 GPUs x 4 slots = 8 requests, up to 170,000 tokens each; queue 8; cache 40 GiB
Memory plan for each GPU, GiB
  Weights                        11.69
  KV cache, 4 x 170,000 tokens    7.30
  Recurrent states                0.37
  Working memory                  1.38
  Output projection               0.28
  Drafter                         0.30
  Total                          21.31
GPU 1 (AMD Radeon RX 7900 XTX (RADV NAVI31)): 23.98 GiB free, 2.67 left
GPU 2 (AMD Radeon RX 7900 XTX (RADV NAVI31)): 23.98 GiB free, 2.67 left
```

GPUs with different slots have a plan each. If a GPU could never hold its plan, or none has room for it now, the server does not start. It exits with status 78 and says what would help: how much 100,000 tokens, a slot or the drafter take, and a context that fits. If other programs hold the memory of one GPU of several, the server starts and the others serve.

`--vram-reserve MIB` keeps that much free besides. `--no-vram-check` starts in any case. `GET /props` shows the plan in bytes under `citron.plan`, and the settings under `citron.config` (`citron.config_given` says where those that are not defaults come from), with files and directories by their last name only.

Status 78 also stands for a mistake in the config file and for settings that exclude each other. In a systemd unit, `RestartPreventExitStatus=78` keeps such a start from being tried over and over.
