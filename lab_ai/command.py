"""Deterministic command builder. The LLM only chooses a step and writes text; locators,
verification and the action all come from the recorded step. Output matches
contracts/command.template.json."""
from __future__ import annotations

import time
import uuid
from typing import Callable

from .models import Selection, Snapshot, Step

EVENT_TO_ACTION = {
    "click": "pointTo", "doubleClick": "pointTo", "rightClick": "pointTo", "type": "pointTo",
    "keypress": "pointTo", "dragDrop": "pointTo", "navigate": "pointTo", "scroll": "scrollTo",
}
POINTER_STYLE = {"type": "border", "keypress": "border"}


def build_locators(step: Step) -> list[dict]:
    el, web = step.target.element, step.target.web
    kinds: list[dict] = []
    if el.automationId:
        kinds.append({"kind": "automationId", "value": el.automationId})
    if web.testId:
        kinds.append({"kind": "testId", "value": web.testId})
    if el.role and (el.name or el.namePattern):
        kinds.append({"kind": "role-name", "role": el.role, "name": el.name})
    chain = [a.name for a in step.target.ancestors if a.name]
    if chain:
        kinds.append({"kind": "ancestors-text", "chain": chain})
    if web.cssPath:
        kinds.append({"kind": "css", "value": web.cssPath})
    crop = step.evidence.elementCropRef
    if crop:
        kinds.append({"kind": "visual", "cropRef": crop, "relativeBox": step.target.bboxNorm})
    return [{**k, "rank": i + 1} for i, k in enumerate(kinds)]


def prerequisite_refs(step: Step, goal: Step | None) -> list[str]:
    """Steps strictly between the one shown now and the one the student asked about."""
    if goal is None or goal.sessionId != step.sessionId or goal.seq <= step.seq:
        return []
    order = goal.prerequisites  # ordered oldest-first
    if step.stepId not in order:
        return []
    return order[order.index(step.stepId) + 1 :]


def build_command(
    selection: Selection,
    snap: Snapshot,
    steps_by_id: dict[str, Step],
    now: Callable[[], float] = time.time,
) -> dict:
    base = {
        "schemaVersion": 1,
        "cmdId": "c_" + uuid.uuid4().hex[:12],
        "sessionId": snap.sessionId,
        "studentId": snap.studentId,
        "snapshotId": snap.snapshotId,
        "issuedAt": int(now()),
        "ttlMs": 30000,
        "mode": "guide",
        "onFail": {"retries": 1, "fallbackStepRefs": [], "returnSnapshot": True},
    }
    step = steps_by_id.get(selection.stepRef) if selection.stepRef else None
    if step is None:  # clarification: just talk to the student, no pointer
        return {
            **base,
            "action": "say",
            "stepRef": None,
            "prerequisiteStepRefs": [],
            "params": {
                "scrollAlign": "center", "smooth": True,
                "pointer": {"style": "arrow", "durationMs": 800}, "suggestedInput": None,
            },
            "locators": [],
            "window": {"process": snap.activeWindow.process, "titlePattern": "", "urlPattern": snap.activeWindow.urlPattern},
            "scrollContainer": None,
            "verify": {
                "visible": False, "insideContainer": False, "expectName": "", "expectRole": "",
                "postCondition": {"windowTitle": None, "visibleNames": []},
            },
            "say": selection.needsClarification or selection.say,
            "detail": None,
        }

    goal = steps_by_id.get(selection.goalStepRef) if selection.goalStepRef else None
    sc = step.target.scrollContainer
    post = step.context.postState
    typed = None if step.event.typedTextSensitive else step.event.typedText
    return {
        **base,
        "action": EVENT_TO_ACTION.get(step.event.type, "pointTo"),
        "stepRef": step.stepId,
        "prerequisiteStepRefs": prerequisite_refs(step, goal),
        "params": {
            "scrollAlign": "center",
            "smooth": True,
            "pointer": {"style": POINTER_STYLE.get(step.event.type, "arrow"), "durationMs": 800},
            "suggestedInput": typed if step.event.type == "type" else None,
        },
        "locators": build_locators(step),
        "window": {
            "process": step.target.window.process,
            "titlePattern": step.target.window.titlePattern,
            "urlPattern": step.target.web.urlPattern,
        },
        "scrollContainer": (
            {"role": sc.role, "name": sc.name, "direction": sc.direction, "virtualized": sc.virtualized}
            if sc else None
        ),
        "verify": {
            "visible": True,
            "insideContainer": sc is not None,
            "expectName": step.target.element.name,
            "expectRole": step.target.element.role,
            "postCondition": {"windowTitle": post.windowTitle or None, "visibleNames": post.visibleNames},
        },
        "say": selection.say,
        "detail": selection.detail,
    }
