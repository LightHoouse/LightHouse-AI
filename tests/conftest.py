import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from lab_ai.llm import FakeLLM  # noqa: E402
from lab_ai.models import Snapshot, Step  # noqa: E402
from lab_ai.retrieval import Retriever  # noqa: E402


@pytest.fixture(scope="session")
def steps():
    data = json.loads((ROOT / "data" / "steps.json").read_text(encoding="utf-8"))
    return sorted((Step.model_validate(d) for d in data), key=lambda s: s.seq)


@pytest.fixture(scope="session")
def cases():
    return json.loads((ROOT / "data" / "eval_cases.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="session")
def retriever(steps):
    return Retriever(steps, FakeLLM())


def snap_of(cases, case_id) -> Snapshot:
    return Snapshot.model_validate(next(c for c in cases if c["id"] == case_id)["snapshot"])


class StubLLM:
    """Returns canned chat answers in order; records the prompts it was given."""

    def __init__(self, answers):
        self.answers, self.prompts = list(answers), []

    def chat_json(self, *, system, user, schema_name, schema):
        self.prompts.append(user)
        ans = self.answers.pop(0)
        if isinstance(ans, Exception):
            raise ans
        return ans

    def embed(self, texts):
        return FakeLLM().embed(texts)
