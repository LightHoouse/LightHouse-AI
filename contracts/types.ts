// Shared message and record types for the Record Agent, backend and Action Agent.

export type Surface = "uia" | "cdp" | "vision";
export type Mode = "guide"; // guide-only: the Action Agent never clicks or types for the student

export type EventType =
  | "click"
  | "doubleClick"
  | "rightClick"
  | "type"
  | "keypress"
  | "scroll"
  | "dragDrop"
  | "navigate";

export type ActionType = "pointTo" | "scrollTo" | "highlight" | "say";

export type LocatorKind =
  | "automationId"
  | "testId"
  | "role-name"
  | "ancestors-text"
  | "css"
  | "xpath"
  | "visual";

export type BBoxNorm = [x: number, y: number, w: number, h: number]; // 0..1, relative to the window

export interface ElementState {
  enabled: boolean | null;
  selected: boolean | null;
  expanded?: boolean | null;
  checked?: boolean | null;
}

export interface Env {
  os: string;
  dpi: number | null;
  resolution: [number, number];
  monitorCount: number;
  locale: string;
  theme: "light" | "dark" | null;
}

// ---------- Step (recorded by the aslab, one per click or action) ----------

export interface StepEvent {
  type: EventType;
  button: "left" | "right" | "middle" | null;
  modifiers: string[] | null;
  key: string | null;
  typedText: string | null; // null when typedTextSensitive is true
  typedTextSensitive: boolean;
  scrollDelta: [number, number] | null;
}

export interface StepTarget {
  surface: Surface;
  window: {
    process: string;
    className: string | null;
    titlePattern: string | null;
    appVersion: string | null;
  };
  web: {
    urlPattern: string | null;
    frames: string[];
    shadowRoots: string[];
    cssPath: string | null;
    xpath: string | null;
    testId: string | null;
    domId: string | null;
  };
  element: {
    automationId: string | null;
    role: string;
    name: string;
    namePattern: string | null;
    text: string | null;
    className: string | null;
    state: ElementState;
    indexInParent: number | null;
    supportedPatterns: string[];
  };
  ancestors: { role: string; name: string }[];
  scrollContainer: {
    role: string;
    name: string;
    direction: "vertical" | "horizontal" | "both";
    virtualized: boolean;
    itemKey: string | null;
  } | null;
  bboxNorm: BBoxNorm | null;
}

export interface StateBlock {
  windowTitle: string;
  urlPattern: string | null;
  visibleNames: string[];
}

export interface Step {
  schemaVersion: 1;
  stepId: string;
  sessionId: string;
  seq: number;
  prevStepId: string | null;
  nextStepId: string | null;
  prerequisites: string[]; // stepIds that must have happened first
  ts: number;
  event: StepEvent;
  target: StepTarget;
  context: {
    windowTitle: string;
    preState: (StateBlock & { requiredElements: string[] }) | null;
    postState: (StateBlock & { expectedElements: string[] }) | null;
  };
  semantics: {
    intent: string;
    section: string;
    tags: string[];
    embeddingRef: string | null;
  };
  evidence: {
    screenshotRef: string | null;
    elementCropRef: string | null;
    ocrNearby: string[];
  };
  env: Env | null;
  meta: {
    recordedBy: string;
    recorderVersion: string | null;
    reviewed: boolean;
    redactions: string[];
  };
  health: {
    replaySuccesses: number;
    replayFailures: number;
    lastStrategyUsed: number | null;
    lastVerifiedAt: number | null;
  };
}

// ---------- Snapshot (captured on demand when the student asks the LLM) ----------

export interface Snapshot {
  schemaVersion: 1;
  snapshotId: string;
  studentId: string;
  sessionId: string;
  ts: number;
  question: string;
  activeWindow: {
    process: string;
    className: string | null;
    title: string;
    urlPattern: string | null;
    appVersion: string | null;
  };
  visibleElements: {
    role: string;
    name: string;
    automationId: string | null;
    state: Partial<ElementState>;
  }[];
  focusedElement: { role: string; name: string } | null;
  recentActions: { type: EventType; elementName: string; ts: number }[];
  openWindows: { process: string; title: string }[];
  screenshotRef: string | null;
  env: Env | null;
  privacy: { redacted: boolean; redactions: string[]; retentionDays: number };
}

// ---------- Command (LLM reasoning layer -> Action Agent, over MQTT) ----------

export type Locator =
  | { kind: "automationId" | "testId" | "css" | "xpath"; value: string; rank: number }
  | { kind: "role-name"; role: string; name: string; rank: number }
  | { kind: "ancestors-text"; chain: string[]; rank: number }
  | { kind: "visual"; cropRef: string; relativeBox: BBoxNorm; rank: number };

export interface Command {
  schemaVersion: 1;
  cmdId: string;
  sessionId: string;
  studentId: string;
  snapshotId: string;
  issuedAt: number;
  ttlMs: number;
  action: ActionType;
  mode: Mode;
  stepRef: string | null; // null for action "say" (a clarifying question, no pointer)
  prerequisiteStepRefs: string[];
  params: {
    scrollAlign: "center" | "start" | "end" | "nearest";
    smooth: boolean;
    pointer: { style: "arrow" | "pulse" | "border"; durationMs: number };
    suggestedInput: string | null; // the recorded typed text when not marked sensitive, otherwise null
  };
  locators: Locator[];
  window: { process: string; titlePattern: string | null; urlPattern: string | null };
  scrollContainer: {
    role: string;
    name: string;
    direction: "vertical" | "horizontal" | "both";
    virtualized: boolean;
  } | null;
  verify: {
    visible: boolean;
    insideContainer: boolean;
    expectName: string;
    expectRole: string;
    postCondition: { windowTitle: string | null; visibleNames: string[] };
  };
  onFail: {
    retries: number;
    fallbackStepRefs: string[];
    returnSnapshot: boolean;
  };
  say: string; // one short sentence: what to do
  detail: string | null; // optional extra explanation, 1-3 sentences
}

// ---------- Ack (Action Agent -> backend) ----------

export type AckStatus = "shown" | "dismissed" | "failed" | "expired";

export interface Ack {
  schemaVersion: 1;
  cmdId: string;
  studentId: string;
  ts: number;
  ok: boolean;
  status: AckStatus;
  resolution: {
    strategyUsed: number | null;
    strategyKind: LocatorKind | null;
    surface: Surface | null;
    attempts: { rank: number; kind: LocatorKind; found: boolean }[];
  };
  verified: boolean;
  verification: {
    visible: boolean;
    insideContainer: boolean;
    nameMatches: boolean;
    postConditionMet: boolean;
  };
  matchedElement: { role: string; name: string; bboxNorm: BBoxNorm } | null;
  error: { code: string; message: string } | null;
  snapshotRef: string | null; // set when onFail.returnSnapshot is true and the command failed
  latencyMs: number;
}
