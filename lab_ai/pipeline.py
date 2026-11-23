from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from .command import build_command
from .config import Config
from .guardrails import question_guardrail, sanitize_snapshot
from .intent import ensure_intents
from .llm import LLM, make_llm
from .models import Selection, Snapshot, Step
from .retrieval import Candidate, Retriever
from .selector import HeuristicSelector, LLMSelector, Selector, clarification


def load_steps(path: Path) -> list[Step]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return sorted((Step.model_validate(d) for d in data), key=lambda s: (s.sessionId, s.seq))


@dataclass
class Result:
    command: dict
    candidates: list[Candidate]
    selection: Selection
    guardrail: str | None = None


class Pipeline:
    def __init__(self, steps: list[Step], retriever: Retriever, selector: Selector):
        self.steps_by_id = {s.stepId: s for s in steps}
        self.retriever, self.selector = retriever, selector

    def run(self, snap: Snapshot) -> Result:
        decision = question_guardrail(snap.question)
        if decision is not None:
            sel = clarification(decision.message)
            return Result(build_command(sel, snap, self.steps_by_id), [], sel, decision.reason)
        safe_snap = sanitize_snapshot(snap)
        cands = self.retriever.retrieve(safe_snap)
        sel = self.selector.select(safe_snap, cands)
        return Result(build_command(sel, snap, self.steps_by_id), cands, sel)

    def answer(self, snap: Snapshot) -> dict:
        return self.run(snap).command


def build_pipeline(cfg: Config | None = None, llm: LLM | None = None, selector: Selector | None = None) -> Pipeline:
    cfg = cfg or Config.from_env()
    llm = llm or make_llm(cfg)
    steps = load_steps(cfg.steps_path)
    ensure_intents(steps, llm)  # only touches steps whose intent is empty
    retriever = Retriever(steps, llm)
    if selector is None:
        selector = HeuristicSelector() if cfg.provider == "fake" else LLMSelector(llm, cfg.min_confidence)
    return Pipeline(steps, retriever, selector)
