# Lighthouse AI 🔦

A grounded AI guide that turns student questions into the next recorded lab step.

[Backend](https://github.com/LightHoouse/LightHosue-Backend) · [Desktop app](https://github.com/LightHoouse/LightHouse-App) · [Organization](https://github.com/LightHoouse)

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

API keys remain in the AI service. Never include them in the desktop installer.

## Offline ML experiments

For Google Colab, upload [LightHouse.ipynb](notebooks/LightHouse.ipynb) and run all cells
on a CPU runtime. The final cell downloads a ZIP with the synthetic dataset, models and
evaluation report. Regenerate the embedded source after training code changes with
`python scripts/build_colab.py`.

### V4 shadow model

The notebook runs V4. It downloads a pinned quantized Multilingual E5 Small encoder,
checks its SHA-256 and embeds questions and control descriptions on CPU. The ZIP
contains the synthetic data, evaluation report and XGBoost models. Fetch the encoder
separately to use these models outside Colab. With Python 3.13 and the dependencies
in `requirements-training.txt`, run the following from the repository root.

```sh
python -m ml.fetch_e5
python -m training.prepare_dataset --v4
python -m training.pipeline train --v4
python -m training.pipeline evaluate --v4
```

For inference, pass `ml.semantic.Encoder()` as the second argument to
`ml.inference.Predictor` with the extracted model directory. The task router uses
observable frame labels and window titles for Login, Dashboard and Register. It
keeps the current section across a Notes detour. Training adds groups that contrast
the correct step with identical actions on other pages and similar actions nearby.
The segmentation model is evaluated independently and does not decide the route.

The default seed retains the V3 test recordings and adds a separate three-page
challenge. Read `v3_test` and `multi_test` separately. The old set informed feature
development. The challenge reuses one held-out phrase per action across layouts.
Scores measure simulated workflows, not independent classroom questions.
The Docker image includes the V4 Colab bundle and a checksum-verified encoder.
Model downloads occur at build time. The shadow worker embeds locally and drops
question text and nonstandard control descriptions from its E5 cache after scoring.

### Reproduce V3

Run from the repository root with Python 3.13 and uv. No API key or student data is needed.

```sh
uv run --python 3.13 --with-requirements requirements-training.txt python -m training.prepare_dataset
uv run --python 3.13 --with-requirements requirements-training.txt python -m training.pipeline train
uv run --python 3.13 --with-requirements requirements-training.txt python -m training.pipeline evaluate
```

The generator uses seed 42 by default. It overwrites only `datasets/synthetic-v3.jsonl`.
Each line contains one fictional recording with ordered LiveRequest steps, zero-based part
starts, a task ID per part and queries. Each query has one expected step ID and a query
kind for reporting. Task IDs, expected answers and kinds stay out of model inputs.
Figma, Excel, VS Code and PowerPoint are training families. Word and Paint are held out.
Additional design lessons have Figma training examples and browser-based test recordings
with different question templates. They include repeated controls, window switches,
Notepad references and an unrelated dashboard.
Version 3 also includes shared-file exercises with a Login Page and Dashboard in one
document, Ctrl+C and Ctrl+V, Alt+Tab, changing control labels and wordings held out
from training. Inspect the `same_file` slice separately when evaluating a new bundle.
Shared templates and repeated controls make this a pipeline check, not a classroom accuracy estimate.

Training overwrites `models/synthetic-v3/` with two XGBoost JSON models and a metadata
report containing dataset and model hashes, feature order and test metrics. Evaluation
reloads those files. The ranker scores all steps per question against an offline hash
similarity baseline with UI bonuses. Top-1, recall at five and reciprocal rank measure
retrieval before LLM selection. The classifier predicts whether each new part starts
a new task. Its positive-class F1 is compared with splitting at every app change.
It cannot link noncontiguous tasks or name a task. Both models use synthetic labels.

## Shadow mode

The Docker image sets `LAB_AI_SHADOW=1`. For local execution install the training
requirements, run `python -m ml.fetch_e5` and set the same environment variable.
Unset defaults to off outside Docker.
Set it to `0` and restart to disable comparisons. The reviewed model bundle lives in
`artifacts/synthetic-v4/`. Retraining writes to a separate directory. To refresh the
bundle, evaluate the new models and copy both JSON models and metadata together.
Generated datasets are excluded from Git and Docker.

Both guide routes queue a comparison after live selection. The worker uses one thread
and drops extra jobs when three are outstanding. The API response, LLM input and cursor
selection stay unchanged. The shadow ranker filters login-related candidates by window
title or visible control names across app switches, with exceptions for reference questions.
It cannot identify unrelated actions reliably when a recording lacks meaningful UI labels.
Part boundaries are inferred from app, title and design section transitions because desktop offsets are
absent from the request.

Search the service logs for `ml_shadow`. Each successful comparison reports the version,
elapsed milliseconds, step, part, task and candidate counts, and the 1-based rank of
the live step within the shadow top five. A null rank means no match or no live step.
Agreement is not accuracy. Validate with independently labeled recordings before promotion.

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
