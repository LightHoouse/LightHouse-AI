"""Retrieval (the RAG part). Scores every step on four signals, then expands the top hits so
the step the student should do NEXT is always in the candidate list, even when the question
is about a much later step."""
from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass

from .llm import LLM, cosine, normalize
from .models import Snapshot, Step
from .textutil import norm, redact, tokenize

W_VEC, W_KW, W_STATE, W_APP = 0.45, 0.15, 0.35, 0.05


@dataclass
class Candidate:
    step: Step
    score: float
    state_match: float
    source: str  # "top" | "neighbor" | "position"


def step_text(step: Step) -> str:
    """What gets embedded and keyword-indexed for a step."""
    parts = [step.semantics.intent, step.semantics.section, step.target.element.name, " ".join(step.semantics.tags)]
    return " ".join(p for p in parts if p)


def state_match(step: Step, snap: Snapshot) -> float:
    """0..1: how well the student's screen matches this step's starting state."""
    pre = step.context.preState
    required = [norm(n) for n in (pre.requiredElements or pre.visibleNames) if norm(n)]
    if not required:
        return 0.0
    visible = {norm(e.name) for e in snap.visibleElements}
    overlap = sum(1 for n in required if n in visible) / len(required)
    title, current = norm(pre.windowTitle), norm(snap.activeWindow.title)
    title_bonus = 0.15 if title and current and (title in current or current in title) else 0.0
    return min(1.0, overlap * 0.85 + title_bonus)


class BM25:
    def __init__(self, docs: list[list[str]], k1: float = 1.5, b: float = 0.75):
        self.docs, self.k1, self.b = docs, k1, b
        self.avgdl = (sum(len(d) for d in docs) / len(docs)) if docs else 1.0
        df: Counter = Counter()
        for d in docs:
            df.update(set(d))
        n = len(docs)
        self.idf = {t: math.log(1 + (n - c + 0.5) / (c + 0.5)) for t, c in df.items()}
        self.tf = [Counter(d) for d in docs]

    def score(self, query: list[str], i: int) -> float:
        dl = len(self.docs[i]) or 1
        s = 0.0
        for t in set(query):
            f = self.tf[i].get(t, 0)
            if f and t in self.idf:
                s += self.idf[t] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * dl / self.avgdl))
        return s


class Retriever:
    def __init__(self, steps: list[Step], embedder: LLM, top_k: int = 4, max_candidates: int = 8):
        self.steps = sorted(steps, key=lambda s: (s.sessionId, s.seq))
        self.by_id = {s.stepId: s for s in self.steps}
        self.by_seq = {(s.sessionId, s.seq): s for s in self.steps}
        self.embedder, self.top_k, self.max_candidates = embedder, top_k, max_candidates
        texts = [step_text(s) for s in self.steps]
        self.vecs = [normalize(v) for v in embedder.embed(texts)] if texts else []
        self.bm25 = BM25([tokenize(t) for t in texts])

    def retrieve(self, snap: Snapshot) -> list[Candidate]:
        idxs = [i for i, s in enumerate(self.steps) if not snap.sessionId or s.sessionId == snap.sessionId]
        if not idxs:  # unknown session id: search everything
            idxs = list(range(len(self.steps)))
        if not idxs:
            return []

        query = f"{redact(snap.question)} {redact(snap.activeWindow.title)}"
        qvec = normalize(self.embedder.embed([query])[0])
        qtok = tokenize(query)
        process = (snap.activeWindow.process or "").lower()

        kw = {i: self.bm25.score(qtok, i) for i in idxs}
        kw_max = max(kw.values()) or 1.0
        scored: list[tuple[float, float, int]] = []
        for i in idxs:
            step = self.steps[i]
            sm = state_match(step, snap)
            app = 1.0 if process and step.target.window.process.lower() == process else 0.0
            score = W_VEC * cosine(qvec, self.vecs[i]) + W_KW * kw[i] / kw_max + W_STATE * sm + W_APP * app
            scored.append((score, sm, i))
        scored.sort(key=lambda t: -t[0])

        chosen: dict[str, Candidate] = {}

        def add(step: Step, score: float, sm: float, source: str) -> None:
            if step.stepId not in chosen:
                chosen[step.stepId] = Candidate(step, score, sm, source)

        for score, sm, i in scored[: self.top_k]:
            add(self.steps[i], score, sm, "top")

        score_of = {self.steps[i].stepId: (sc, sm) for sc, sm, i in scored}
        for score, _sm, i in scored[:3]:
            hit = self.steps[i]
            for delta in (-1, 1):  # neighbours by seq
                nb = self.by_seq.get((hit.sessionId, hit.seq + delta))
                if nb is not None:
                    add(nb, *score_of.get(nb.stepId, (0.0, 0.0)), "neighbor")
            # position step: where in this hit's prerequisite chain the student currently is
            chain = [self.by_id[p] for p in hit.prerequisites if p in self.by_id] + [hit]
            chain.sort(key=lambda s: s.seq)
            best, best_sm = chain[0], -1.0
            for s in chain:
                sm = state_match(s, snap)
                if sm > best_sm:  # strict > keeps the earliest step on ties
                    best, best_sm = s, sm
            add(best, *score_of.get(best.stepId, (0.0, max(best_sm, 0.0))), "position")

        # when capping, keep top hits first, then the "where is the student now" steps, then neighbours
        priority = {"top": 0, "position": 1, "neighbor": 2}
        ranked = sorted(chosen.values(), key=lambda c: (priority[c.source], -c.score))
        kept = ranked[: self.max_candidates]
        return sorted(kept, key=lambda c: (c.step.sessionId, c.step.seq))
