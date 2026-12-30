# The engine interface

The serving code (`Server`, `Scheduler`, `Router`, `SlotScheduler`, `SessionStore`, `DiskTier`) names no model. `PromptCache` reaches the model through two objects only: a **target**, which computes tokens, and an optional **drafter**, which proposes them. This page says what those two promise. `Qwen4Verifier` and `DraftGraph` are the real ones; the tests and the simulator use stand-ins.

`test/support/engine_contract.rb` holds the promises as tests. `test/engine_contract_test.rb` runs them on `Qwen4Verifier` (on a recorded device: which row goes where, no arithmetic), on the simulator's target and on the stand-ins of `test/slots_test.rb`. Run them on any new target first.

## Rules

- **One thread.** Every call for one GPU happens on that GPU's `SlotScheduler` thread. Neither object has to be safe for use from several threads.
- **Regions.** A target opened with `slots: N` has N regions, each with room for one sequence. Region 0 is *live*: the calls below that name no region act on it. `PromptCache` keeps the map from its slots to regions.
- **Tokens describe the device.** `tokens` lists exactly the inputs whose rows are on the device. `PromptCache` compares prompts with it and replaces its content after a restore, so it must return the array itself, not a copy.
- **Recurrent state cannot be cut.** Attention rows can be dropped from the end, recurrent state cannot: going back needs a state that was saved at that position. That is why the cache keeps checkpoints.
- **Errors.** If a call raises, the device state is unknown. `PromptCache` then releases the graphs and starts again from nothing.
- **A row** is what the output head returns for one input: a string of `[id (uint32), logit (float32)]` pairs, highest logit first.

## Opening

`PromptCache#bind` opens the target and the drafter; those two calls and the prefill batch are the only places that name Qwen4. Graphs are recorded once and serve every request: sampling settings are per request and set from the host.

| Call | Meaning |
| --- | --- |
| `Qwen4Verifier.open(model, capacity, slots:, batched:, ...) { \|target\| }` | Yields the target. With `lifetime:` it stays open after the block. |
| `DraftGraph.new(path, width, target:, slots:)`, `.taps`, `.run(buffers:, lifetime:) { \|drafter\| }` | The drafter reads its features from the target's buffers (`target.draft_buffers`). |

## Target: one sequence

| Call | Promise |
| --- | --- |
| `tokens`, `position` | The live sequence, and its length. |
| `prefill(ids) { \|first, n\| }` | Appends `ids`, in as many dispatches as it likes. After each one it yields where the dispatch began and how many tokens it took; pieces are consecutive. The features of its last 2048 tokens are readable during the block. |
| `step(id)` | Appends one token, returns its row. |
| `snapshot(into: nil)` | The recurrent state at `position`, in host memory. `into:` is an earlier state whose strings may be filled again. The caller treats it as opaque, except that the first element may be an array of strings, one for each state range. |
| `rewind(position, state)` | Cuts the sequence to `position` and loads `state`, which was saved there. `rewind(0, nil)` empties it. A state can be used any number of times. |
| `state_bytes`, `kv_bytes(tokens)` | Host bytes that a state and that many rows take. |
| `sampling=` | The settings of the request that is about to run (penalties are applied on the device). |
| `langfix_phase=` | Only with `langfix:`. |

## Target: rows in host memory

`kv` starts as an empty array, which the target fills; only the target knows its layout. `PromptCache#layout` ties it to the sizes above, so rows never go to a target of another shape.

| Call | Promise |
| --- | --- |
| `transfer_kv(tokens, kv)` | Copies the rows of the first `tokens` tokens from the live region to `kv`. |
| `transfer_kv(tokens, kv, stored_tokens)` | Copies them back, where `kv` holds `stored_tokens` tokens. The caller then sets `tokens` and calls `rewind` with the state. |
| `append_kv(from, to, kv)`, `truncate_kv(kv, tokens)` | Grow or cut a copy that ends at `from`. Only needed for background copies (`--cache-sync`). |

## Target: several sequences

| Call | Promise |
| --- | --- |
| `swap_slot(region)` | Exchanges the live sequence with that region's, rows, state and history, without host memory. |
| `slot_tokens(region)`, `slot_position(region)` | As `tokens` and `position`. |
| `batch_widths` | The numbers of rows `step_batch` takes, 8 at most. Any other number steps one at a time. |
| `step_batch([[region, id, sampling], ...])` | One step for sequences in distinct regions. Rows come back in the same order. It does not matter which region is live. |
| `slot_penalty_history(region)` | Recent tokens for the penalties, or nil. |

## Target: speculation

Between a verification and its commit nothing else may run; `tokens` still shows the sequence before the block, and `position` means nothing.

| Call | Promise |
| --- | --- |
| `verify(ids, minimum_keep:)` | Runs a block (the last sampled token, then the proposals) and returns the row after each input. |
| `commit(count, defer:)` | Keeps the first `count` inputs. `defer:` may put the device work off until the next pass; `flush_deferred` does it now. |
| `segment_layouts` | `[sequences, tokens each]` that `verify_segments` takes; empty without batch speculation. |
| `verify_segments([[region, ids, sampling], ...])`, `commit_segments(counts, defer:)` | The same for several sequences at once. |
| `loops`, `loops=` | Passes through the looped layers. Only with `loop_context:`. |

## Drafter

The drafter reads the target's features of each token exactly once and in order. It keeps a window of them for each region and raises if one is missing or repeated.

| Call | Promise |
| --- | --- |
| `inject(position, count, source_row:, defer:)` | Reads the features of `count` (at most 32) live tokens from `position` on, from the target's last dispatch. `defer:` puts it off until the next forecast; `flush_injection` does it now and must run before the target overwrites the features. |
| `inject_rows([[region, position], ...])` | The same after a `step_batch`, one token for each row. |
| `inject_segments([[region, position, count, source_row], ...])` | The same after `verify_segments`. |
| `lattice(position, anchor)`, `lattice_segments([[region, position, anchor], ...], width)` | Forecasts what follows `anchor`: for each place 16 candidate ids and their logits for each candidate before it (1088 bytes, float32). `DFlash2.propose_lattice` draws from it. |
| `snapshot`, `rewind(state)`, `state_bytes`, `swap_slot(region)` | As the target's. `rewind(nil)` empties the window; the next `inject` may then start anywhere. |

## The simulator

`SimTarget` and `SimDrafter` (`test/support/sim_target.rb`) keep these promises without a device and take as long as a card would. `SimServer` (`test/support/sim_server.rb`) puts the engine's own scheduler, router and prompt cache on them, in virtual time.

- `test/sim_regression_test.rb` runs three small workloads and bounds the rows per step, the tokens read and the tokens per second.
- `diagnostics/sim-replay requests-*.jsonl` replays a server's request log with other slots, contexts or costs. `--synthetic RUNS` makes up agent runs instead.
- `diagnostics/sim-replay --costs` prints every cost and says whether it was measured, fitted or assumed. `--cost row_ms=0.8` changes one.

What it can answer: how a scheduling, routing or cache change moves rows per step, tokens read and waiting. What it cannot: how fast a kernel is, whether output is right, or how long a context a real workload needs. Its numbers are predictions until a replay on a card has confirmed the costs.
