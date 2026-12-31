# Reasoning, tool calls and guided output

What Citron can do about the shape of a reply: end its reasoning in time, read tool calls with a missing tag, and hold an answer or a call to a schema. Everything here that changes what is sampled is off by default.

| Flag | Default | Effect |
| --- | --- | --- |
| `--thinking-guard` | off | An end token inside the thinking block closes the block instead of ending the reply |
| `--reasoning-budget N` | -1 | Reasoning budget of requests that do not set `reasoning_budget_tokens`; -1 for no limit |
| `--answer-reserve N` | 1024 | With `--thinking-guard`, tokens of the reply's limit that reasoning leaves to the answer |
| `--thinking-loop-detect MODE` | `log` | Reasoning that repeats itself: `off`, `log` or `act` |
| `--tool-call-recovery MODE` | `safe` | Tool calls with a missing tag: `off`, `safe` or `lenient` |
| `--guided-output` | off | Accept `response_format` and hold strict and required tool calls to their schemas |
| `--guided-fallback MODE` | `fail` | Where no likely token fits: `fail` the request or `relax` |
| `--draft-copy` | off | With `--draft`, also draft by copying from the conversation |

Example: `bin/citron --listen --model MODEL --draft DRAFT --thinking-guard --guided-output --draft-copy`

## Reasoning

### Effort, and thinking on or off

The effort comes from `reasoning_effort` or `chat_template_kwargs.reasoning_effort`: `off`, `low`, `high` or `xhigh`. `none`, `minimal` and `medium` are read as `off`, `low` and `high`. Without either, the server's `--reasoning` counts.

`chat_template_kwargs.enable_thinking: false`, or `reasoning_effort: "none"`, turns thinking off for one reply and leaves the first line of the prompt as it was. The conversation's cache then still serves the prompt. The reply starts with an empty thinking block and takes the sampling defaults of `off`. `reasoning_effort: "off"` writes `off` into the first line, which costs the cache.

Within one `prompt_cache_key` the first line keeps the effort that the last prompt named, not only the server's, in two cases: when thinking is off, and when a request asks for a lower effort and sets a reasoning budget, which then bounds it. A higher effort, or a lower one without a budget, writes its own line. `--no-stable-header` writes the effort of each request into the line, and leaves the tools out for `tool_choice: "none"`.

### A budget

`reasoning_budget_tokens` (or `thinking_budget_tokens`) is the number of tokens after which the server writes `reasoning_budget_message`, if there is one, and `</think>` for the model, which then answers in the same reply. `-1` is no limit, and `0` closes the block at once. Forced tokens count in `usage.completion_tokens`, and `usage.completion_tokens_details.reasoning_tokens` counts the block. `--reasoning-budget N` sets a budget for requests without one.

### A reply that ends inside its reasoning

A model may stop inside its thinking block. The client then gets `finish_reason: "stop"` and no answer. `citron_replies_total{kind="reasoning_only"}` counts these replies, and their log records carry `ended_in_reasoning`.

With `--thinking-guard`, the probability of an end token goes to `</think>` while the model is thinking, so that it goes on to answer. The reasoning also gets a budget: the reply's limit less `--answer-reserve`, or half of a limit too small for that. A smaller budget in the request holds. A tool call that the model writes inside its reasoning may still end the reply.

Reasoning that repeats itself is looked for from 3,000 tokens on: at least a quarter of the last 1,024 tokens has to lie in pieces of 20 tokens that occur at least four times. A table's rule or a path that is named often is not enough. `log` counts it (`citron_thinking_loops_total`, and `thinking_loop_at` in the log record). `act` also closes the thinking block, as an exhausted budget does.

### Ending the reasoning of a running request

```
POST /v1/chat/completions/control
{"id": "chatcmpl-...", "action": "reasoning_end"}
```

`id` is the one in the reply's chunks and in the `X-Request-Id` header. The answer is `{"ok": true}`, or `404` with code `not_found` if no such request waits or runs. The thinking block is closed at the next token, with the request's `reasoning_budget_message` if it has one, and the model answers. A request that is not thinking goes on as it was. `/props` lists the feature as `control`.

## Forced tool calls

`tool_choice` is `auto`, `none`, `required` or a named function. With `required` the answer begins with `<tool_call>`, after any reasoning, and with a named function also with its `<function=NAME>`. `none` keeps the tool list in the prompt, so that the cache holds, and never samples a call.

Stop strings count in the answer, not in the reasoning. A tool call that the model writes before it closes its reasoning counts if the reply ends on it; if the reasoning goes on, it is reasoning.

## Tool calls with a missing tag

| Mode | What counts as a call |
| --- | --- |
| `off` | Only `<tool_call>` ... `</tool_call>` around a whole `<function=...>` block |
| `safe` | Also a whole block without `</tool_call>` where the reply ends |
| `lenient` | Also a block without `</function>` whose parameters are all closed, and `{"name": ..., "arguments": {...}}` of a declared tool |

`lenient` does not accept a call that lacks a required parameter: it was probably cut off. Text that is no call reaches the client as text. The server's log then shows its first 200 bytes.

The model writes every parameter as text. A value becomes a number, boolean, list, object or null where the parameter's `type` says so, or the types of its `anyOf` or `oneOf`: `5` for an integer or null gives `5`, not `"5"`. Where such a union allows a string, or has a branch without a `type` (a `$ref`), the value stays a string, except that `null` is null if that is allowed. Strict tools under `--guided-output` read values by the whole schema.

`citron_tool_calls_total{result}` counts each call once: `parsed`, `recovered`, `schema_invalid` (it parsed, but the tool is unknown, a required parameter is missing or a value has another type; it is passed on unless the tool is unknown) or `unparsed`. A call that the reply's limit cut off is not counted, and never recovered: what looks like its end may stand inside a value, such as a file about tool calls.

## Guided output

With `--guided-output` these requests are held to a format while they are sampled:

- `response_format: {"type": "json_object"}`: the answer is a JSON object.
- `response_format: {"type": "json_schema", "json_schema": {"schema": {...}}}`: the answer follows the schema.
- Tools with `function.strict: true`: a call follows its tool's `parameters`.
- `tool_choice` `required` or a named function: every call has the right form, a declared name and declared parameters with values of their types.

Only the answer is guided, never the reasoning. A request with a JSON answer or a required call also gets the thinking guard, since a reply that ends in its reasoning has no answer. Where a tool says `strict`, the calls of the request's other tools are held to the form too, not to their whole schemas. Without the flag, `response_format` is refused as before and `strict` has no effect.

The model is told the format too: the prompt ends with a short system turn that holds the schema, or asks for a JSON object. Without it, a model that is held to names it never saw keeps reaching for others. You need not repeat the schema in your messages. It comes last, so that the conversation before it stays in the cache. The next turn then reads again from the last checkpoint before the format, which is the last reply and at most 2,048 tokens more, and the statistics call it `earlier_text_changed`. Tools are in the prompt anyway; with `tool_choice: "required"` there is no such turn.

The reply says how it went, next to `usage` (in a stream, in the chunk with the `finish_reason`):

```json
"citron": {"guided": {"valid": true, "forced": 0, "fallbacks": 0}}
```

`valid` is the result of checking the finished reply again. It is `false` where the limit cut the reply off (`finish_reason: "length"`).

### Its limits

The GPU returns the 64 likeliest tokens of each step, and Citron picks among those that fit. Where none fits:

1. If only one text can come next, such as the name of the last required property, that text is written. `forced` counts its tokens.
2. If only the form is open, it goes on by itself: a number ends, an object, list or call closes as soon as it may, and until then the next required property comes, in the schema's order. After a comma of the model's that may be an optional one. These tokens count as `forced` too.
3. Otherwise, where the model would have to choose a value (one of an `enum`, a number, one of several types), the request fails, since a value is not made up: `500` with code `guided_output_failed`, or an error event with that code in a stream, whose text so far is not a valid answer. It is not run again, and says nothing against the GPU. With `--guided-fallback relax`, the model goes on unguided instead; `fallbacks` is then 1 and `valid` is `false`.

So this is not a proof that every request succeeds, as an engine that sees all tokens could give. Watch `citron_guided_total{kind,result}` and `citron_guided_fallback_total{reason}`.

### Supported schemas

`type` (a name or a list), `properties`, `required`, `additionalProperties`, `items`, `enum`, `const`, `anyOf`, and `$ref` into the same schema that does not lead back to itself. Descriptions, titles, defaults and examples are ignored. Any other keyword (`pattern`, `format`, `minimum`, `maxLength`, `oneOf`, `allOf`, `not` ...) gets `400` with code `guided_schema_unsupported`; the message names the keyword and its place, and `param` the field.

- `additionalProperties` defaults to `true` in `response_format`, as JSON Schema has it. For a tool's parameters it defaults to `false`.
- Properties may come in any order. The name of an undeclared property holds no escapes.
- Whole numbers have at most 20 digits, fractions 17 and exponents 2. A run of blanks between two parts has at most 96 characters. Values without a schema nest at most 32 deep.
- `anyOf` stands alone: no other keyword beside it but annotations.

Values of a strict tool are read by their schema. `anyOf` an integer or null gives `5`, not `"5"`.

Drafting, batched decoding and batch speculation work as they do without a format: a drafted token is accepted with the probability that the guided distribution gives it.

## Drafting by copying

Agents write much that they have read: the lines around an edit, paths, commands. With `--draft-copy`, a request that decodes alone looks up its last four tokens in its own conversation. Where they appeared before, the next seven tokens are drafted from there, without running the drafter. The target checks them as it checks the drafter's, so greedy output stays the same and sampled output keeps its distribution. When copies are accepted less often than the drafter's tokens, the drafter takes over again. Requests that decode beside others do not copy.

The log record carries `draft_copy_n` and `draft_copy_accepted`, which `draft_n` and `draft_accepted` include. To see what it would give on replies you have already, without a GPU:

```sh
diagnostics/replay-copy-draft --vocab MODEL.gguf transcripts.jsonl
```

`citron_draft_proposals_total{bin,pos,phase,outcome}` counts the drafter's own tokens as the target judged them: by the drafter's confidence (`bin` 0 to 7, in eighths), place in the block, phase (`reasoning` or `answer`) and outcome. `draft_by_pos` in the log record has `[judged, accepted]` for each place. To check whether another drafter's GGUF would load, use `diagnostics/check-draft-gguf FILE`.
