"""Evaluate the pipeline on labeled snapshots.

    python eval.py                       # loads .env if present; otherwise offline baseline
    LAB_AI_PROVIDER=openai LAB_AI_CHAT_MODEL=<model> python eval.py   # env overrides .env

Metrics: retrieval recall@candidates, pipeline accuracy (None = should ask for clarification),
over-abstention, and accuracy per category. Use --min-accuracy to fail a CI run.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

from dotenv import load_dotenv

from lab_ai.config import Config
from lab_ai.models import Snapshot
from lab_ai.pipeline import build_pipeline


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", default=str(Path(__file__).parent / "data" / "eval_cases.json"))
    ap.add_argument("--min-accuracy", type=float, default=0.0)
    ap.add_argument("--verbose", action="store_true", help="print every case, not only failures")
    args = ap.parse_args()

    load_dotenv(Path(__file__).resolve().parent / ".env")
    cfg = Config.from_env()
    pipeline = build_pipeline(cfg)
    cases = json.loads(Path(args.cases).read_text(encoding="utf-8"))

    n_ok = n_with_step = n_recall = n_abstain_cases = n_abstain_ok = n_over_abstain = 0
    by_cat: dict[str, list[bool]] = defaultdict(list)
    guardrails: Counter[str] = Counter()
    failures = []
    for case in cases:
        res = pipeline.run(Snapshot.model_validate(case["snapshot"]))
        if res.guardrail:
            guardrails[res.guardrail] += 1
        got, want = res.selection.stepRef, case["expected"]
        ok = got == want
        n_ok += ok
        by_cat[case["category"]].append(ok)
        ids = [c.step.stepId for c in res.candidates]
        if want is None:
            n_abstain_cases += 1
            n_abstain_ok += got is None
        else:
            n_with_step += 1
            n_recall += want in ids
            n_over_abstain += got is None
        if args.verbose or not ok:
            failures.append((case["id"], case["category"], want, got, want in ids if want else None,
                             res.selection.say, case["snapshot"]["question"]))

    total = len(cases)
    acc = n_ok / total
    print(f"provider={cfg.provider} model={cfg.chat_model or '-'} cases={total}")
    print(f"pipeline accuracy : {n_ok}/{total} = {acc:.0%}")
    rules = ", ".join(f"{reason}={count}" for reason, count in sorted(guardrails.items()))
    print(f"local guardrails  : {sum(guardrails.values())}" + (f" ({rules})" if rules else ""))
    print(f"retrieval recall  : {n_recall}/{n_with_step} = {n_recall / max(1, n_with_step):.0%}  (expected step was in the candidate list)")
    print(f"abstains correctly: {n_abstain_ok}/{n_abstain_cases}")
    print(f"over-abstains     : {n_over_abstain}/{n_with_step}  (should have answered but asked a question)")
    print("\nby category:")
    for cat, oks in sorted(by_cat.items()):
        print(f"  {cat:<20} {sum(oks)}/{len(oks)}")
    if failures:
        print("\ncases listed (expected -> got, in candidates?):")
        for cid, cat, want, got, inc, say, q in failures:
            print(f"  {cid} [{cat}] {want} -> {got} (cand={inc})  q={q!r}  say={say!r}")
    return 0 if acc >= args.min_accuracy else 1


if __name__ == "__main__":
    sys.exit(main())
