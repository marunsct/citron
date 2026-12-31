# The prompt cache

A conversation sends its whole history again each turn. The cache keeps the model's state for it, so that only new tokens are computed. [api.md](api.md#prompt-cache) has the calls with which a client helps the cache, and [what a miss means](api.md#why-a-prompt-missed-the-cache). The dashboard shows what the misses of an hour cost.

## Keys

Give each conversation a `prompt_cache_key` (or the `x-conversation-id` header) and keep it as long as the conversation lasts. Without a key the server compares how prompts start.

Agents may share a key, such as a stage of a harness and its subagents. Each keeps its own history: a request goes on with the history under its key that it shares most with, and one that would drop more than half of it starts another branch. There are up to 4 branches for each key. A new agent copies the opening it shares with another's parked branch and leaves that where it is; `--no-protect-siblings` lets it take the branch out and drop the rest.

## Where conversations are

| `cache_path` | The cached tokens came from |
| --- | --- |
| `live` | The conversation in the request's own slot |
| `parked` | Host memory |
| `pin` | A pinned opening |
| `shared` | Another conversation that opens the same way |
| `disk` | The disk (`--cache-disk`) |
| `none` | Nowhere |

A conversation that loses its slot is parked in host memory, in one store that all GPUs share.

| Flag | Default | |
| --- | --- | --- |
| `--cache-size MIB` | 8192, 10240 with several GPUs | What the store may hold |
| `--cache-size-max MIB` | the same, 20480 with several GPUs | What it may grow to while the host has memory to spare: a tenth of it, and at least 4 GiB, stay free |
| `--cache-sessions N` | 4 | Conversations for each GPU. `auto` leaves the limit to the size. If you set a size, the server says at the start when this number binds long before it |
| `--cache-park-thin` | off | A full store first drops saved states in the middle of its oldest conversations, and then conversations. About a third more of them stay; one that is rewritten far back computes more again |
| `--cache-sync` | on with several GPUs | Copy idle conversations to host memory while a GPU has nothing to do, so that parking or moving them later is cheap |

Near the end of each prompt (the last 16,384 tokens) the state is saved every 2,048 tokens. A request that rewrites a recent message goes back at most that far.

## Openings that conversations share

A new conversation starts from another one that is parked and opens the same way, up to the last saved state that both share (`cache_path` is `shared`). `--no-share-prefixes` turns this off.

`--pin-prefixes N` (0 by default) also keeps up to N openings for good, such as a long system prompt with its tools. An opening is pinned at a multiple of 8,192 tokens once conversations of two keys have both computed it. Where a new conversation shares at least 2,048 tokens with one of another key, the place where they part is pinned at once. Up to 3N shorter openings of 2,048, 4,096 and 6,144 tokens are kept besides. Any conversation on any GPU then starts there, with or without a key. The result is the same as computing it. To pin an opening before agents start with it, see [api.md](api.md#pin-an-opening-before-a-fan-out).

Which pins take the N places:

* A conversation that is read again, after a rewrite or because it was dropped, does not count as a second one. That needs a key: without one, two prompts that go on differently after the opening count as two conversations. So do two requests of one key that run at the same time, since those are two agents.
* When places run out, the pins at multiples of 8,192 tokens inside a longer one go first, so that a long opening keeps one place. Those where conversations parted count like any other, since others start there.
* Then the pin that was not used for longest goes. Those that a client asked for go after all others, but one place is always left for the server's own choice, unless N is 1.

So N should cover the long openings in use at one time, such as the number of runs times the number of tool lists.

Conversations that start together would each read the opening they share. A client can pin it first. Or let the server see to it with `--hold-openings SECONDS` (0 by default, which is never; it needs `--pin-prefixes`): a new conversation then waits, for at most so long, while a request in another slot of its GPU is still reading an opening that both share and the cache does not hold (2,048 tokens or more). That request pins the opening when it gets to its end, and the new one starts there.

* The waiting request keeps its slot, which reads nothing meanwhile. It would have read the same tokens there, by turns with the other request, so both are done sooner.
* If the request that reads is cancelled or fails, one of those that wait reads the opening and the others wait for that one. A request that has waited for SECONDS in all reads its prompt itself. 30 is enough for an opening of 40,000 tokens.
* It covers one GPU: a fan-out over two reads its opening twice. To read it once, [pin it](api.md#pin-an-opening-before-a-fan-out).
* A conversation that the slot held is parked before the wait.

## The same reply for the same prompt

The last bits of the model's arithmetic depend on how a prompt is split into GPU runs, and that depends on what the cache had. So even at `--temperature 0` a prompt can get another reply on a busy server.

`--stable-prefill` splits every prompt at the same places, every 2,048 tokens, and resumes only there. The prompt's logits are then the same on a fresh server and on a busy one. The tokens after the last such place, earlier replies included, are computed again.

* `--stable-prefill 512` (or 1024) computes less again each turn, but reads a new prompt in smaller runs.
* With `--draft`, the drafter then reads every prompt token. `--stable-prefill-draft-window` gives it only the last 2,048, as without the flag.
* It does not cover decoding: a drafter picks how many tokens to check at once by measured times.

## Across restarts

With `--cache-disk DIR`, a server that is asked to stop writes its conversations and pins to DIR, for up to 30 seconds (`--cache-disk-save-seconds`). After the next start a request that continues one of them loads it. Entries serve only the same model and drafter files, for `--cache-disk-ttl` hours (24). Beyond `--cache-disk-size` MiB (65536) the oldest go. A server that is killed writes nothing.

`--cache-disk-overflow GIB` (0 by default) also writes conversations that the store drops while the server runs, up to so many GiB an hour. A conversation is often near 1 GB, and the limit bounds the wear of the disk.
