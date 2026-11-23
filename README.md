# Lighthouse AI 🔦

A grounded AI guide that turns student questions into the next recorded lab step.

[Backend](https://github.com/LightHoouse/LightHosue-Backend) · [Desktop app](https://github.com/LightHoouse/LightHouse-App) · [Service guide](docs/ai-service.md) · [Organization](https://github.com/LightHoouse)

![CI](https://github.com/LightHoouse/LightHouse-AI/actions/workflows/ci.yml/badge.svg)

## How it works

1. Receive the student's question and current screen state as a snapshot.
2. Retrieve candidate recorded steps using intent, keywords, and screen context.
3. Select a step reference or ask a clarifying question.
4. Build a guide command using locators from the recorded step.

The model selects references and explanatory text. Application code builds actions and copies locators; the model does not invent selectors or coordinates. Commands are guide-only.

## Stack

Python · FastAPI · Pydantic · OpenAI-compatible provider · pytest

## Run offline

Requires Python 3.11+ and a virtual environment. No model key is needed for the fake provider.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
$env:LAB_AI_PROVIDER = 'fake'
python -m pytest -q
python eval.py
python -m uvicorn lab_ai.server:app --host 127.0.0.1 --port 8100
```

The fake provider uses heuristic selection and word-based embeddings. Its results do not measure the quality of a live language model.

## API

| Method | Path | Purpose |
| --- | --- | --- |
| GET | `/healthz` | Service liveness |
| POST | `/answer` | Legacy fixture snapshot to guide command |
| POST | `/guide` | Select from live recording steps supplied by the backend |

See [snapshot](contracts/snapshot.template.json), [command](contracts/command.template.json), [acknowledgment](contracts/ack.template.json), and [shared types](contracts/types.ts) for the protocol. Template alternatives and angle-bracket placeholders must be replaced with real values.

## Connect a model

Copy `.env.example` to `.env`. Set `LAB_AI_PROVIDER=openai`, `LAB_AI_CHAT_MODEL`, and `OPENAI_API_KEY`, or use `LAB_AI_BASE_URL` with `LAB_AI_API_KEY` for an OpenAI-compatible endpoint. The provider needs both a compatible Responses API model and an embedding model. Start with `python -m uvicorn lab_ai.server:app --env-file .env --port 8100`.

API keys remain in the AI service. Never include them in the desktop installer. See the [service guide](docs/ai-service.md) for provider options, guardrails, retrieval weights, and evaluation caveats.

## Current status

The deployment target is https://lighthouse-ai.yanzz.dev. GitHub Actions tests the service, builds an image, uploads private runtime configuration through restricted SSH, and deploys to Coolify. API keys and `LAB_AI_SERVICE_TOKEN` live in GitHub Secrets; Coolify mounts `/opt/lighthouse-ai/runtime` without storing their values in its environment settings.

`/guide` embeds the question and supplied recorded actions, retrieves candidates plus neighbors, and asks the model for a validated step reference. The authenticated backend limits candidates to one member's group and recording. `/answer` retains the fixture-based pipeline for compatibility. Unknown sessions never search other sessions.

All POST endpoints require the service token in production. The backend sends `Authorization: Bearer <LAB_AI_SERVICE_TOKEN>`; desktop clients never receive this token. Health is public. The offline fixture evaluation is a baseline, not a measure of live classroom accuracy. Custom controls and unfamiliar workflows still need real-world evaluation.

## Project layout

```text
lab_ai/retrieval.py  Candidate retrieval and neighboring steps
lab_ai/selector.py   Step selection and abstention
lab_ai/command.py    Deterministic command construction
lab_ai/guardrails.py Input checks and sanitization
lab_ai/server.py     FastAPI endpoints
contracts/          Shared wire-format examples and types
tests/              Offline and mocked provider tests
eval.py             Fixture evaluation
```

## CI

GitHub Actions runs tests and the fake-provider evaluation before publishing a commit-tagged container image to GHCR. AI production deployment is intentionally separate. Desktop downloads live in [LightHouse-App Releases](https://github.com/LightHoouse/LightHouse-App/releases).

The authenticated POST /guide/stream endpoint validates a recorded step first, then streams plain-text explanation deltas as NDJSON. A done event is required; provider failures emit an error without exposing upstream details.
