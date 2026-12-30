# The HTTP API

The [README](../README.md) describes the endpoints and Citron's own request fields. This page says what can go wrong with a request and what a client should do.

## Errors

An error reply is a JSON object:

```json
{"error": {"message": "...", "type": "invalid_request_error", "code": "context_length_exceeded", "prompt_tokens": 180000, "context_size": 170000}}
```

`type` is `invalid_request_error` for a status below 500 and `server_error` otherwise. `param` names the request field to blame, where there is one. Errors with a status of 500 or more carry `request_id`.

| Status | `code` | Meaning | What to do |
| --- | --- | --- | --- |
| 400 | `invalid_request` | The request is malformed, or a field has a bad value | Fix it |
| 400 | `unsupported_parameter` | The server cannot do what `param` asks for | Leave the field out |
| 400 | `context_length_exceeded` | The prompt does not fit a slot; see `prompt_tokens` and `context_size` | Shorten the conversation |
| 400 | `loop_unsupported` | The server does not run that many `loop_passes` | Ask for a number listed in `/props` under `loop.passes` |
| 400 | `loop_context_exceeded` | The prompt is too long to run with several passes | Shorten it, or use one pass |
| 404 | `model_not_found` | `model` names another model | Use the name in `/v1/models` |
| 413 | `request_too_large` | The body is over 64 MiB | Send less |
| 415 | `invalid_request` | The body is not `application/json` | Set `Content-Type` |
| 500 | `null` | The engine failed. The request was tried twice if a GPU was the cause | Report it; the server's log has the cause under `request_id` |
| 503 | `queue_full` | Every slot is busy and the queue is full | Wait `Retry-After` seconds and send it again |
| 503 | `loop_busy` | Every GPU already runs a request with several passes | The same |
| 503 | `gpu_reset` | The GPU was reset, twice, by other requests' failures | The same |
| 503 | `unavailable` | No GPU is in service | The same. Without `Retry-After` the server will not try again by itself |
| 503 | `shutting_down` | The server is stopping | Send it again once the server is back |

A stream that has begun already has status 200. It ends with an event that holds the `error` object and then `[DONE]`; its codes are `gpu_reset`, `unavailable`, `shutting_down`, or none for a failure of the engine. What was sent before is not repeated, so the client decides whether to send the request again.

## Request names

Every reply to a completion request, an error included, has an `X-Request-Id` header. It equals the `id` in the body, and the server's log and the request log use it.

A client may send an `X-Request-Id` of its own, up to 128 printable ASCII characters. The request log keeps it as `client_id`.

## Records of requests that did not end well

`GET /stats/requests` gives one record for each request. `status` is one of:

| `status` | Meaning |
| --- | --- |
| `ok` | The reply is whole |
| `error` | The engine failed |
| `reset` | Another request's failure reset the GPU (`gpu_reset`) |
| `cancelled` | The client went away |
| `shutdown` | The server stopped first |
| `refused` | It never ran: `refusal` is the error's code and `http` its status |

`requeued` says that the request lost its GPU before any output and ran again: `gpu_failure` for its own GPU's failure, `gpu_reset` for another request's. Its `queue_ms` covers the lost run.

## Health

`GET /health` answers `{"status": "ok", "gpus": [{"gpu": 1, "state": "ready"}, ...]}`. A failed GPU has its last `error` too.

| `status` | HTTP | Meaning |
| --- | --- | --- |
| `ok` | 200 | Every GPU serves |
| `loading` | 200 | One is still loading; requests wait if none is ready yet |
| `degraded` | 200 | At least one GPU serves and at least one is out of service |
| `failed` | 503 | No GPU is in service |
| `stopping` | 503 | The server is shutting down |
