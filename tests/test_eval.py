import json
import sys

import eval as evaluation
from lab_ai.config import Config


def test_eval_reports_local_guardrails_without_changing_expected_labels(cases, tmp_path, monkeypatch, capsys):
    selected = [case for case in cases if case["id"] in {"c03", "c19", "c21"}]
    path = tmp_path / "cases.json"
    path.write_text(json.dumps(selected))
    monkeypatch.setattr(evaluation, "load_dotenv", lambda *args: None)
    monkeypatch.setattr(evaluation.Config, "from_env", lambda: Config(provider="fake"))
    monkeypatch.setattr(sys, "argv", ["eval.py", "--cases", str(path)])
    assert evaluation.main() == 0
    output = capsys.readouterr().out
    assert "pipeline accuracy : 3/3" in output
    assert "local guardrails  : 2" in output
    assert "instruction_override=1" in output and "vague_failure=1" in output
    assert json.loads(path.read_text()) == selected
