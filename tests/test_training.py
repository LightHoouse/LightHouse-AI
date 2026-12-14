import json

import pytest

from training.prepare_dataset import generate


def test_split_and_replay():
    data = list(generate(count=2))
    assert data == list(generate(count=2))
    families = {s: {r["steps"][0]["process"] for r in data if r["split"] == s}
                for s in ("train", "test")}
    assert not families["train"] & families["test"]
    login = data[0]
    assert [login["steps"][i]["process"] for i in login["starts"][:3]] == ["figma", "notepad", "figma"]
    assert login["tasks"][:3] == [0, 0, 0]
    for row in data:
        for q in row["queries"]:
            if q["kind"] == "repeat":
                assert int(q["correct"][1:]) < int(q["currentStepId"][1:])


def test_round_trip(tmp_path):
    pytest.importorskip("xgboost")
    from lab_ai.live import LiveRequest
    from ml.inference import Predictor
    from training.pipeline import run

    rows = list(generate(count=3))
    data = tmp_path / "samples.jsonl"
    data.write_text("".join(json.dumps(row) + "\n" for row in rows))
    report = run(True, data, tmp_path)
    assert run(False, data, tmp_path) == report
    assert 0 <= report["ranker"]["top1"] <= report["ranker"]["recall5"] <= 1
    predictor = Predictor(tmp_path)
    row = rows[0]
    fields = {k: v for k, v in row["queries"][0].items() if k not in ("correct", "kind")}
    req = LiveRequest(steps=row["steps"], **fields)
    ids = predictor.rank(req)
    assert len(set(ids)) == 5 and set(ids) <= {s.stepId for s in req.steps}
    assert len(predictor.tasks(req.steps, row["starts"])) == len(row["starts"])
    assert predictor.tasks(req.steps, [0]) == [1]
    with pytest.raises(ValueError):
        predictor.tasks(req.steps, [0, 0])
    data.write_text(" " + data.read_text())
    with pytest.raises(ValueError, match="mismatch"):
        run(False, data, tmp_path)


def test_same_file_questions_and_shortcuts():
    from lab_ai.live import LiveRequest
    from ml.focus import scope
    from training.workflows import workflows

    rows = list(workflows(42, 10))
    phrases = {"train": set(), "test": set()}
    for row in rows:
        assert row["tasks"][:4] == [0, 0, 0, 1]
        boundary = row["starts"][3]
        assert row["steps"][0]["windowTitle"] == row["steps"][boundary]["windowTitle"]
        for query in row["queries"]:
            phrases[row["split"]].add(query["question"])
            fields = {k: v for k, v in query.items() if k not in ("correct", "kind")}
            request = LiveRequest(steps=row["steps"], **fields)
            allowed = scope(request)
            assert query["correct"] in {request.steps[i].stepId for i in allowed}
            if query["correct"] not in {s["stepId"] for s in row["steps"][row["starts"][1]:row["starts"][2]]}:
                assert all(i < boundary for i in allowed)
    assert not phrases["train"] & phrases["test"]
    assert any(s.get("key") == "C" for row in rows for s in row["steps"])
