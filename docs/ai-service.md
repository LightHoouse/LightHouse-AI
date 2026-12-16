# Lab Assistant: AI service (Python3)

Takes a student's snapshot (question plus what's on their screen) and returns a **guide command**
that matches `contracts/command.template.json`. Your Node.js backend calls it over HTTP and publishes the
result over MQTT.

```
Snapshot -> Retriever (RAG) -> Selector (LLM) -> Command builder -> command JSON
              steps + hybrid       picks stepRef      copies locators from
              search + neighbors   and writes say     the recorded step
```

The LLM never produces selectors, coordinates or actions. It picks a `stepRef` (plus an optional
`goalStepRef`) and writes the short `say` and optional `detail`. Locators, verification and the action
type (`pointTo` / `scrollTo`) come from the recorded step in plain code.

## Guardrail contract

- Obvious requests to override the assistant's instructions or disclose credentials get a safe `say` response:
  `stepRef: null`, no locators, and no query embedding/chat request.
- A generic failure report without a failing control, step or error gets a clarifying question, not an
  inferred next step. Short, actionable follow-ups such as "next?" can still use the screen context.
- Obvious instruction-injection strings in screen labels, window metadata and recent actions are
  excluded from model input. Ordinary UI evidence is retained; the original snapshot is not modified.
- A selection must use a candidate ID and pass schema validation. Low confidence or an explicit
  clarifying question produces `say`, never a pointer command.
- Provider errors (including content filtering) remain fail-closed. Do not disable Azure filtering.

These local English/Indonesian pattern checks are a first layer, not comprehensive attack detection.
Expected eval labels stay unchanged; guardrail decisions are reported separately from model selection.

## Run it (offline, no API key)

```bash
pip install -r requirements.txt
python3 scripts/make_fixtures.py     # writes data/steps.json and data/eval_cases.json
python3 -m pytest -q                 # offline and mocked tests
LAB_AI_PROVIDER=fake python3 eval.py  # explicitly override a real provider in .env
uvicorn lab_ai.server:app --port 8100
```

Offline mode is a baseline, not a preview of LLM quality. Its embeddings only match shared words.

## Run it with a real LLM

```bash
export OPENAI_API_KEY=...
export LAB_AI_PROVIDER=openai
export LAB_AI_CHAT_MODEL=<a current chat model>   # no default on purpose
python3 eval.py                      # compare with the offline baseline
```

Put these in `.env` (see `.env.example`) and start the service with
`uvicorn lab_ai.server:app --env-file .env --port 8100`. The API key lives only in this Python3 service.
For another provider with an OpenAI-compatible API, set `LAB_AI_BASE_URL` and `LAB_AI_API_KEY`.

### OpenAI-compatible endpoint (including Azure)

The same OpenAI provider works with an Azure endpoint exposing the OpenAI v1 API. Set its base URL,
key, and deployment names:

```dotenv
LAB_AI_PROVIDER=openai
LAB_AI_BASE_URL=https://williamsopenaiapi-resource.services.ai.azure.com/openai/v1
LAB_AI_API_KEY=<your-Azure-key>
LAB_AI_CHAT_MODEL=gpt-6-luna
LAB_AI_EMBED_MODEL=<embedding-deployment-name>
```

Keep the key in your local, git-ignored `.env`; never commit it or send it from the Node.js backend/client.
The chat deployment must support the Responses API and JSON-schema output, and the endpoint needs an
embedding deployment for retrieval. Run `python3 eval.py` to check your configuration.

Optional: `LAB_AI_EMBED_MODEL` (default `text-embedding-3-small`), `LAB_AI_TEMPERATURE` (default `none`,
so the parameter is omitted; only set a number if your model supports it), `LAB_AI_TIMEOUT_S`,
`LAB_AI_MIN_CONFIDENCE`.

The OpenAI adapter is covered by mocked tests only (request shape); it has not been run against a live
API. Run `eval.py` with your deployment settings before trusting it. If your account or model rejects
structured output or `temperature`, that is the first place to look
(`lab_ai/llm.py`).

## Calling it from the backend

```
POST /answer   body: snapshot JSON (see snapshot.template.json; only "question" is required)
200            command JSON (action: pointTo | scrollTo | highlight | say)
GET  /healthz
```

Publish the response on `lab/{sessionId}/student/{studentId}/cmd`. A clarifying question comes back as
`action: "say"` with `stepRef: null` and no locators. Return the Action Agent's ack to your backend as
before.

## Layout

| File | Job |
|---|---|
| `lab_ai/models.py` | Pydantic models for steps, snapshots and the selector output |
| `lab_ai/llm.py` | Provider layer: OpenAI-compatible client, offline fake, embedding cache. Swap providers here |
| `lab_ai/guardrails.py` | Local question checks and untrusted screen-text sanitization |
| `lab_ai/intent.py` | Writes `semantics.intent` for steps that don't have one (run at record time) |
| `lab_ai/retrieval.py` | Vector + keyword + screen-state + app scoring, then neighbor and "where is the student" expansion |
| `lab_ai/selector.py` | LLM selector (strict JSON schema, validation, retry, abstain) and the no-LLM baseline |
| `lab_ai/command.py` | Builds the command JSON deterministically |
| `lab_ai/pipeline.py` / `server.py` | Wiring and the FastAPI service |
| `eval.py` | Accuracy, retrieval recall, abstention, per-category results |
| `scripts/make_fixtures.py` | Generates the example lab (13 steps, 23 labeled snapshots) |

## How retrieval works

Each step is scored on `0.45 * embedding + 0.15 * keyword (BM25) + 0.35 * screen-state match + 0.05 * same app`.
Screen-state match compares the student's visible element names with the step's `preState`. The top hits
are expanded with their `seq` neighbors and with the step in their prerequisite chain that best matches the
student's current screen (or the first step of the chain if nothing matches). That last part is what lets a
student who asks about step 9 from the desktop be pointed at step 1.

## Original baseline results (offline, before guardrails)

23 labeled cases: 78% accuracy, 100% retrieval recall. It passes every case where the student is on a
recorded screen, and fails the cases that need judgment: vague or off-topic questions (should abstain),
a student in another app, and non-English UI labels. Those are what the LLM selector should improve; if
it doesn't beat 78% on your real data, look at retrieval and the intent text before changing the prompt.

## Before real use

- Replace the example fixtures with steps recorded in your real labs, and label real student questions.
  23 invented cases show the harness works. They do not measure real accuracy.
- Prompts redact emails, long numbers and Windows user names, but redact at record time too, and check your
  provider's data retention terms before sending student screens to it.
- `suggestedInput` carries the recorded typed text when it isn't marked sensitive. If a lab step needs a
  value the student should choose themselves, mark it so in the recorder.
- Locale: recorded labels are matched as text. Labs run on non-English Windows need a label per locale in
  the step (or a locale-neutral `automationId` in the match), or the screen-state score will be zero.

