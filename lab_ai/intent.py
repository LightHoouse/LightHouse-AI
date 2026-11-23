"""Intent writer: turns a raw recorded step into one searchable sentence (semantics.intent).
Run once at record time, not per student question."""
from __future__ import annotations

from .llm import LLM
from .models import Step

INTENT_SYSTEM = (
    "You write one-line descriptions of recorded UI steps for a lab-assistant search index. "
    "Write ONE imperative sentence of at most 20 words in plain English that says what the "
    "step achieves and names the on-screen element, e.g. 'Open the Network & internet page "
    "in Settings.' Do not mention selectors, IDs or coordinates, and never include typed text "
    "that is marked sensitive."
)

INTENT_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["intent"],
    "properties": {"intent": {"type": "string"}},
}

_VERBS = {
    "click": "Click",
    "doubleClick": "Double-click",
    "rightClick": "Right-click",
    "type": "Type into",
    "keypress": "Press a key in",
    "scroll": "Scroll to",
    "dragDrop": "Drag",
    "navigate": "Open",
}


def template_intent(step: Step) -> str:
    """Rule-based fallback used offline or when the LLM call fails."""
    el = step.target.element
    verb = _VERBS.get(step.event.type, "Use")
    label = el.name or el.text or el.role or "the element"
    where = step.context.preState.windowTitle or step.target.window.process
    sentence = f"{verb} '{label}'" + (f" in {where}" if where else "")
    return sentence + "."


def _describe(step: Step) -> str:
    el = step.target.element
    typed = "" if step.event.typedTextSensitive or not step.event.typedText else f" typed={step.event.typedText!r}"
    return (
        f"event={step.event.type}{typed}\n"
        f"element={el.role} {el.name!r}\n"
        f"window={step.context.preState.windowTitle!r} app={step.target.window.process!r}\n"
        f"before_on_screen={step.context.preState.visibleNames}\n"
        f"after_on_screen={step.context.postState.visibleNames}"
    )


def write_intent(step: Step, llm: LLM | None) -> str:
    if llm is None:
        return template_intent(step)
    try:
        out = llm.chat_json(
            system=INTENT_SYSTEM, user=_describe(step), schema_name="step_intent", schema=INTENT_SCHEMA
        )
        text = str(out.get("intent", "")).strip()
        return text or template_intent(step)
    except NotImplementedError:
        return template_intent(step)
    except Exception:
        return template_intent(step)


def ensure_intents(steps: list[Step], llm: LLM | None) -> int:
    """Fill every empty semantics.intent in place. Returns how many were written."""
    n = 0
    for step in steps:
        if not step.semantics.intent.strip():
            step.semantics.intent = write_intent(step, llm)
            n += 1
    return n
