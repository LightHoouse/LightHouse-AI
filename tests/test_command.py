import json
from pathlib import Path

from conftest import snap_of
from lab_ai.command import build_command
from lab_ai.models import Selection

TEMPLATE = json.loads((Path(__file__).resolve().parent.parent / "contracts" / "command.template.json").read_text())


def sel(step, goal=None, say="Klik di sini."):
    return Selection(stepRef=step, goalStepRef=goal, preStateMet=True, confidence=0.9,
                     say=say, detail="Sedikit detail.", needsClarification=None)


def by_id(steps):
    return {s.stepId: s for s in steps}


def test_command_has_exactly_the_template_keys(steps, cases):
    cmd = build_command(sel("s_0006"), snap_of(cases, "c06"), by_id(steps))
    assert set(cmd) == set(TEMPLATE)
    assert set(cmd["params"]) == set(TEMPLATE["params"])
    assert set(cmd["verify"]) == set(TEMPLATE["verify"])
    assert set(cmd["onFail"]) == set(TEMPLATE["onFail"])


def test_click_points_and_scroll_scrolls(steps, cases):
    snap = snap_of(cases, "c06")
    assert build_command(sel("s_0006"), snap, by_id(steps))["action"] == "pointTo"
    scroll = build_command(sel("s_0004"), snap, by_id(steps))
    assert scroll["action"] == "scrollTo"
    assert scroll["scrollContainer"]["name"] == "Wi-Fi page" and scroll["verify"]["insideContainer"] is True


def test_locators_are_ranked_and_copied_from_the_step(steps, cases):
    cmd = build_command(sel("s_0006"), snap_of(cases, "c06"), by_id(steps))
    kinds = [loc["kind"] for loc in cmd["locators"]]
    assert kinds[:2] == ["automationId", "role-name"]
    assert [loc["rank"] for loc in cmd["locators"]] == list(range(1, len(kinds) + 1))
    assert cmd["locators"][0]["value"] == "EditDnsButton"


def test_prerequisites_are_the_steps_between_now_and_the_goal(steps, cases):
    cmd = build_command(sel("s_0001", goal="s_0005"), snap_of(cases, "c14"), by_id(steps))
    assert cmd["prerequisiteStepRefs"] == ["s_0002", "s_0003", "s_0004"]
    assert build_command(sel("s_0005"), snap_of(cases, "c05"), by_id(steps))["prerequisiteStepRefs"] == []


def test_typing_step_suggests_the_input_and_never_clicks(steps, cases):
    cmd = build_command(sel("s_0009"), snap_of(cases, "c09"), by_id(steps))
    assert cmd["action"] == "pointTo" and cmd["mode"] == "guide"
    assert cmd["params"]["suggestedInput"] == "8.8.8.8" and cmd["params"]["pointer"]["style"] == "border"


def test_sensitive_typed_text_is_never_suggested(steps, cases):
    step = by_id(steps)["s_0009"].model_copy(deep=True)
    step.event.typedTextSensitive = True
    cmd = build_command(sel("s_0009"), snap_of(cases, "c09"), {**by_id(steps), "s_0009": step})
    assert cmd["params"]["suggestedInput"] is None


def test_clarification_becomes_a_say_command(steps, cases):
    clar = Selection(stepRef=None, goalStepRef=None, preStateMet=False, confidence=0.0,
                     say="x", detail=None, needsClarification="Layar mana yang kamu lihat?")
    cmd = build_command(clar, snap_of(cases, "c19"), by_id(steps))
    assert cmd["action"] == "say" and cmd["stepRef"] is None and cmd["locators"] == []
    assert cmd["say"] == "Layar mana yang kamu lihat?" and set(cmd) == set(TEMPLATE)
