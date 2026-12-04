# API production features

Date: 2026-12-03. Functional tests and loopback HTTP load results are recorded
under [results/production](results/production/load_test.json).

## Text completion protocol

`GET /v1/models`, `POST /v1/completions` and `POST /v1/chat/completions` use
OpenAI-style JSON envelopes, usage counts, model IDs and finish reasons.
Both POST routes support `stream: true` with SSE chunks and a final `[DONE]`.
The model ID is the configured model name returned by `/v1/models`.

Supported fields are `model`, `prompt` (text completion), `messages` (chat),
`max_tokens`, `temperature`, `top_p`, `seed`, `stream` and `n: 1`. Messages accept
text content and system/user/assistant roles. Tools, multimodal content, stop
sequences, logprobs, penalties, multiple choices and the Responses API are outside
this subset; unsupported fields return 422 rather than being silently ignored.
Existing `/generate`, `/chat` and `/generate/stream` routes remain available.
This protocol support does not improve the model's technical answer quality.

## Access controls and validation

Set `MINIGPT_API_KEYS` to comma-separated Bearer keys. Empty keys disable auth for
local development. Compose requires a key. Key comparisons use constant-time
comparison and Prometheus labels never contain keys, prompts or arbitrary URLs.
All routes except health probes and CORS preflights require authentication when
keys are configured, including `/metrics` and `/v1/models`.

`MINIGPT_REQUESTS_PER_MINUTE` defaults to 60, with a sliding 60-second window per
key (or direct client IP without auth). Zero disables rate limiting. The limiter
returns 429 and Retry-After; the bounded inference queue also returns 429.
Rate state is per process and capped at 1,024 identities. Forwarded headers are
not used for rate identities. Deploy one worker per model instance; distributed
rate limits and TLS belong at the reverse proxy. Server body size is capped at
one MiB, with additional Pydantic string, token and field limits. HTTP/validation
errors use an error envelope; unexpected errors are logged and return a generic
500 message. Streaming errors are sent as SSE errors after headers are committed.

## Health and metrics

`/health/live` is a process liveness probe. `/health/ready` and `/health` return 200
only when the model and scheduler are ready, otherwise 503. Metrics at `/metrics`
include full-response duration histograms, status/route request counters, active
requests and generated token counts. Streaming duration includes its full body.
Generated tokens count scheduler work, including outputs discarded after a
disconnect. Auth/rate rejections use a constant unmatched-route label.

## Load testing

```powershell
$env:MINIGPT_LOAD_TEST_KEY = $env:MINIGPT_API_KEYS
.\.venv\Scripts\python.exe -m evaluation.load_test --url http://127.0.0.1:8000 --requests 24 --concurrency 4
```

The recorded run used a local Uvicorn process on port 8765, the medium full-SFT
checkpoint, RTX 3050 CUDA, and 24 requested output tokens. All 24 requests succeeded
at concurrency four: 11.46 requests/s, 275.12 output tokens/s, successful-request
P50/P95/P99 latency 264.51/734.20/752.94 ms. No warmup is excluded. Tests and the
load run overlapped, so resource contention may affect these figures. This small
loopback run does not establish public-network capacity or a service-level target.

## Docker and CI/CD

```powershell
$env:MINIGPT_API_KEYS = 'replace-with-your-own-random-key'
docker compose up --build -d
```

The CPU image runs as a non-root user, exposes readiness health checks and loads
the checkpoint from a read-only bind mount. Model files, datasets, environment
secrets and experiment directories are excluded from the build context. Compose
binds to localhost and requires the existing medium full-SFT checkpoint. Adjust
the mount and config together to serve another model. The image has no baked-in
checkpoint and cannot serve requests without supplied artifacts.

The initial attempt validated Compose while the local Linux engine was stopped.
A later [container smoke check](results/production/container_validation.json)
successfully verified liveness, readiness, authentication, completion, metrics,
non-root execution, the read-only checkpoint mount and the health-check command.
That receipt uses the earlier full-SFT checkpoint, not the current 31M QA weights.
The GitHub Actions workflow tests on CPU, uploads JUnit results, then builds the image. On main it publishes
SHA-tagged and latest images to GHCR with GITHUB_TOKEN; PRs build without publishing.
This is container delivery, not automatic deployment to a running host. A remote
workflow result is not inferred from local tests. [Run 19](https://github.com/dhanushkumar-amk/MINIGPT/actions/runs/47330111661)
was separately verified successful for commit `cdcd811` across test, frontend and
container delivery jobs. The [checklist audit](results/checklist_audit/report.md)
records the latest local verification and its scope.

## Verification

28 local checks passed, including text/chat completion envelopes, usage,
stream consistency, unsupported-field validation, authentication, rate limiting,
body limits, metrics, readiness, scheduling and training regression tests.
CI's selected suite builds temporary model/tokenizer artifacts and needs no
downloaded datasets or existing checkpoints. CUDA tests skip on CPU runners.
PyTorch currently emits deprecation warnings for the legacy dynamic INT8 API.
