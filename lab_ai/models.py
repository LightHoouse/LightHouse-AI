"""Typed views of the JSON templates. Unknown fields are kept (extra="allow") so the
recorder can add fields without breaking the AI service."""
from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field


class Loose(BaseModel):
    model_config = ConfigDict(extra="allow")


# ---------------- Step (recorded by the aslab) ----------------

class Event(Loose):
    type: str = "click"
    typedText: str | None = None
    typedTextSensitive: bool = False


class Element(Loose):
    automationId: str | None = None
    role: str = ""
    name: str = ""
    namePattern: str | None = None
    text: str | None = None
    className: str | None = None
    indexInParent: int | None = None


class WindowInfo(Loose):
    process: str = ""
    className: str = ""
    titlePattern: str = ""
    appVersion: str = ""


class WebInfo(Loose):
    urlPattern: str | None = None
    cssPath: str | None = None
    xpath: str | None = None
    testId: str | None = None
    domId: str | None = None


class Ancestor(Loose):
    role: str = ""
    name: str = ""


class ScrollContainer(Loose):
    role: str = ""
    name: str = ""
    direction: str = "vertical"
    virtualized: bool = False


class Target(Loose):
    surface: str = "uia"
    window: WindowInfo = Field(default_factory=WindowInfo)
    web: WebInfo = Field(default_factory=WebInfo)
    element: Element = Field(default_factory=Element)
    ancestors: list[Ancestor] = Field(default_factory=list)
    scrollContainer: ScrollContainer | None = None
    bboxNorm: list[float] = Field(default_factory=lambda: [0.0, 0.0, 0.0, 0.0])


class StateBlock(Loose):
    windowTitle: str = ""
    urlPattern: str | None = None
    visibleNames: list[str] = Field(default_factory=list)
    requiredElements: list[str] = Field(default_factory=list)
    expectedElements: list[str] = Field(default_factory=list)


class Context(Loose):
    windowTitle: str = ""
    preState: StateBlock = Field(default_factory=StateBlock)
    postState: StateBlock = Field(default_factory=StateBlock)


class Semantics(Loose):
    intent: str = ""
    section: str = ""
    tags: list[str] = Field(default_factory=list)
    embeddingRef: str | None = None


class Evidence(Loose):
    screenshotRef: str | None = None
    elementCropRef: str | None = None
    ocrNearby: list[str] = Field(default_factory=list)


class Step(Loose):
    stepId: str
    sessionId: str = ""
    seq: int = 0
    prerequisites: list[str] = Field(default_factory=list)  # ordered chain of earlier stepIds
    event: Event = Field(default_factory=Event)
    target: Target = Field(default_factory=Target)
    context: Context = Field(default_factory=Context)
    semantics: Semantics = Field(default_factory=Semantics)
    evidence: Evidence = Field(default_factory=Evidence)


# ---------------- Snapshot (captured when the student asks) ----------------

class ActiveWindow(Loose):
    process: str = ""
    title: str = ""
    urlPattern: str | None = None


class VisibleElement(Loose):
    role: str = ""
    name: str = ""
    automationId: str | None = None
    enabled: bool | None = None
    selected: bool | None = None
    checkedValue: bool | None = None
    expanded: bool | None = None
    boundsNorm: list[float] | None = None


class RecentAction(Loose):
    type: str = "click"
    elementName: str = ""


class Snapshot(Loose):
    snapshotId: str = "snap_unknown"
    studentId: str = "anon"
    sessionId: str = ""
    question: str
    activeWindow: ActiveWindow = Field(default_factory=ActiveWindow)
    visibleElements: list[VisibleElement] = Field(default_factory=list)
    recentActions: list[RecentAction] = Field(default_factory=list)


# ---------------- Selector output ----------------

class Selection(BaseModel):
    model_config = ConfigDict(extra="forbid")

    stepRef: str | None            # the step to show the student NOW (None = clarify instead)
    goalStepRef: str | None        # the step the student's question is about, if different
    preStateMet: bool              # does the student's screen match stepRef's starting state?
    confidence: float = Field(ge=0.0, le=1.0)
    say: str                       # one short sentence: what to do
    detail: str | None             # optional 1-3 sentences of extra help
    needsClarification: str | None # a question to ask the student when stepRef is None
