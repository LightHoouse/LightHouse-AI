import json
from threading import Event

import pytest
from fastapi.testclient import TestClient

from lab_ai import server, shadow
from lab_ai.live import LiveRequest
from ml.focus import scope


def lesson(question="Gimana bikin login page?"):
    steps = []
    for process, title, names in [
        ("explorer", "Taskbar", ["Figma"]),
        ("figma", "Login Page", ["Frame", "Email", "Password", "Minimize"]),
        ("notepad", "Login Page notes", ["Select All", "Copy"]),
        ("figma", "Login Page", ["Paste", "Auto layout", "Gap"]),
        ("figma", "Dashboard", ["Frame", "Auto layout"]),
    ]:
        for name in names:
            i = len(steps)+1
            steps.append(dict(seq=i, stepId=f"S{i}", process=process, windowTitle=title,
                              event="click", target=dict(name=name, automationId="", controlType="Button")))
    return LiveRequest(question=question, steps=steps, currentStepId="S8", activeProcess="figma")


def test_scope_across_notes():
    assert scope(lesson()) == {1, 2, 3, 7, 8, 9}
    assert 6 in scope(lesson("Cara nyalin dari catatan buat login page?"))
    assert 11 in scope(lesson("Bagaimana dashboard?"))
    same_file = lesson()
    same_file.steps[10].windowTitle = same_file.steps[11].windowTitle = "Login Page"
    same_file.steps[10].target.name = "Dashboard"
    assert 11 not in scope(same_file)


def test_packaged_predictions():
    pytest.importorskip("xgboost")
    model = shadow.model()
    request = lesson()
    assert model.rank(request)[0] == "S2"
    assert set(model.rank(request)) <= {"S2", "S3", "S4", "S8", "S9", "S10"}
    assert model.rank(lesson("Tadi nyalin teks dari catatan pakai apa?"))[0] == "S7"
    result = shadow.compare(request, "S2")
    assert result["live_rank"] == 1
    assert result["version"] == "synthetic-v4"
    assert not any(k.startswith("query:") for k in model.encoder.cache)
    assert result["parts"] == 5
    assert "Login" not in json.dumps(result)


@pytest.mark.parametrize("stream", [False, True])
def test_shadow_is_async_and_failure_does_not_change_response(monkeypatch, stream, caplog):
    monkeypatch.delenv("LAB_AI_SERVICE_TOKEN", raising=False)
    monkeypatch.setenv("LAB_AI_SHADOW", "1")
    monkeypatch.setattr(server, "OpenAILLM", lambda cfg: None)
    started, release = Event(), Event()
    def fail(req, chosen):
        started.set()
        release.wait(5)
        raise RuntimeError("sensitive failure")
    monkeypatch.setattr(shadow, "compare", fail)
    selection = dict(stepId="S7", mode="guide", explanation="original")
    events = [dict(type="selection", stepId="S7"), dict(type="delta", text="original"), dict(type="done")]
    monkeypatch.setattr(server, "select_live", lambda *args: selection)
    monkeypatch.setattr(server, "stream_live", lambda *args: iter(events))
    try:
        with TestClient(server.create_app()) as client:
            response = client.post("/guide/stream" if stream else "/guide", json=lesson().model_dump())
            assert started.wait(1)
            assert response.status_code == 200
            if stream:
                assert [json.loads(line) for line in response.text.splitlines()] == events
            else:
                assert response.json() == selection
    finally:
        release.set()
        shadow.POOL.submit(lambda: None).result(timeout=3)
    assert "ml_shadow failed" in caplog.text
    assert "sensitive failure" not in caplog.text


def test_disabled_or_busy_drops_work(monkeypatch):
    monkeypatch.setattr(shadow.POOL, "submit", lambda *args: pytest.fail("unexpected job"))
    monkeypatch.setenv("LAB_AI_SHADOW", "0")
    shadow.observe(lesson(), None)
    monkeypatch.setenv("LAB_AI_SHADOW", "1")
    monkeypatch.setattr(shadow, "SLOTS", shadow.BoundedSemaphore(0))
    shadow.observe(lesson(), None)


def test_v4_disagreement_does_not_override_live(monkeypatch, caplog):
    pytest.importorskip("xgboost")
    monkeypatch.delenv("LAB_AI_SERVICE_TOKEN", raising=False)
    monkeypatch.setenv("LAB_AI_SHADOW", "1")
    monkeypatch.setattr(server, "OpenAILLM", lambda cfg: None)
    original = dict(stepId="S12", mode="guide", explanation="Live answer")
    monkeypatch.setattr(server, "select_live", lambda *args: original)
    caplog.set_level("INFO", logger="uvicorn.error")
    req = lesson()
    with TestClient(server.create_app()) as client:
        assert client.post("/guide", json=req.model_dump()).json() == original
    shadow.POOL.submit(lambda: None).result(timeout=30)
    line = next(r.message for r in caplog.records if r.message.startswith("ml_shadow {"))
    data = json.loads(line.removeprefix("ml_shadow "))
    assert data["version"] == "synthetic-v4" and data["live_rank"] is None
    assert data["candidates"] > 0 and req.question not in line
