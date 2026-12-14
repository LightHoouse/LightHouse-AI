import pytest

from lab_ai.live import LiveRequest
from training.multitask import extra


def test_multi_split():
    rows = list(extra(count=10))
    assert rows == list(extra(count=10))
    phrases = {part: {q["question"] for r in rows if r["split"] == part for q in r["queries"]}
               for part in ("train", "test")}
    assert phrases["train"] and phrases["test"]
    assert not phrases["train"] & phrases["test"]


def test_task_route_and_hard_negatives():
    pytest.importorskip("xgboost")
    from ml.semantic import FEATURES, features
    from training.pipeline import examples

    class Stub:
        def scores(self, question, labels):
            return [0.5] * len(labels)

    for r in extra(count=5):
        for q in r["queries"]:
            req = LiveRequest(steps=r["steps"], **{k: v for k, v in q.items() if k not in ("correct", "kind")})
            rows = list(features(req, Stub()))
            allowed = [s.stepId for s, x in zip(req.steps, rows) if x[FEATURES.index("in_scope")]]
            assert q["correct"] in allowed
            assert len(allowed) <= 14
        x, y, sizes, _, _, kinds = examples([r], Stub(), hard=True)
        assert sum(sizes) == len(x) == len(y)
        assert kinds.count("hard_negative") == len(r["queries"])
        start = 0
        for n in sizes:
            assert y[start:start+n].sum() == 1
            start += n
