"""Features derived exclusively from observable recording and query fields."""
import re
from functools import lru_cache

from lab_ai.live import LiveRequest, RecordedStep
from lab_ai.llm import HashEmbedder, cosine, normalize
from ml.focus import scope, incidental

RANK = ["similarity", "visible", "active", "document", "offset", "distance",
        "name_match", "replay", "next", "intent_match", "in_scope", "incidental", "last_match"]
SEGMENT = ["same_app", "same_document", "title_overlap", "return_to_document", "copy_paste",
           "design_section"]


def tokens(value):
    return set(re.findall(r"\w+", value.casefold()))


@lru_cache(maxsize=2048)
def vector(text):
    return normalize(HashEmbedder().embed([text])[0])


def intent_match(words, step):
    aliases = {
        "copy": {"nyalin", "salin", "menyalin", "disalin", "copy", "salinnya", "dipindahin", "duplikat"},
        "paste": {"tempel", "nempelin", "tempelkan", "paste", "ditempel", "taruh", "letakkan"},
        "auto layout": {"sejajar", "rapi", "rapihin", "berjejer", "otomatis"},
        "gap": {"jarak", "spasi", "renggang", "ruang", "dempet"},
        "fill": {"warna", "latar", "background", "fill"},
        "export": {"ekspor", "export", "png"},
        "login button": {"tombol", "button"},
        "frame": {"mulai", "awal"},
        "password": {"sandi", "password"},
        "email": {"email", "surel"},
        "crop": {"potong", "memotong", "pangkas"},
        "margins": {"tepi", "margin"},
        "sort": {"urutin", "urutkan"},
        "find": {"cari", "temukan"},
        "new slide": {"tambah", "halaman"},
    }
    name = step.target.name.strip().casefold()
    for label in ("email", "password", "gap", "frame", "auto layout"):
        if name.startswith(label + " "):
            name = label
            break
    if name in {"sign in button", "tombol masuk"}:
        name = "login button"
    if "ctrl" in map(str.lower, step.modifiers):
        name = {"c": "copy", "v": "paste"}.get((step.key or "").lower(), name)
    if name == "frame" and words & {"mulai", "awal"}:
        return 1
    if name == "frame" and words & {"bikin", "buat", "membuat"}:
        return int(not any(words & terms for key, terms in aliases.items() if key != "frame"))
    return int(bool(aliases.get(name, set()) & words))


def rank_rows(request: LiveRequest):
    q = request.question
    words = tokens(q)
    allowed = scope(request)
    query_vector = normalize(HashEmbedder().embed([q])[0])
    visible = {s.casefold() for s in request.visibleNames}
    pos = next((i for i, s in enumerate(request.steps) if s.stepId == request.currentStepId), None)
    replay = bool(words & {"tadi", "again", "ulangi", "sebelumnya"})
    last = next((i for i in reversed(range(pos or 0)) if replay and i in allowed
                 and request.steps[i].target.name and tokens(request.steps[i].target.name) <= words), None)
    for i, step in enumerate(request.steps):
        name = step.target.name
        text = " ".join([step.process, step.windowTitle, step.event, "+".join(step.modifiers),
                         step.key or "", step.target.controlType, name, step.target.automationId,
                         *step.activeTools, *step.stateChanges, step.motionSummary])
        offset = i - pos if pos is not None else float("nan")
        yield [cosine(query_vector, vector(text)), int(name.casefold() in visible),
               int(bool(request.activeProcess) and request.activeProcess == step.process),
               int(pos is not None and bool(step.windowTitle)
                   and step.windowTitle == request.steps[pos].windowTitle),
               offset, abs(offset), int(bool(name) and tokens(name) <= words),
               int(replay),
               int(bool(words & {"terus", "berikutnya", "next", "lanjut"})),
               intent_match(words, step), int(i in allowed), int(incidental(step)), int(i == last)]


def segment_rows(steps: list[RecordedStep], starts: list[int]):
    if not starts or starts[0] != 0 or starts != sorted(set(starts)) or starts[-1] >= len(steps):
        raise ValueError("Expected sorted, unique part offsets starting at zero")
    for i, start in enumerate(starts[1:], 1):
        a, b = steps[start-1], steps[start]
        x, y = tokens(a.windowTitle), tokens(b.windowTitle)
        earlier = steps[starts[i-2]] if i >= 2 else None
        yield [int(a.process == b.process), int(bool(x) and x == y),
               len(x & y) / max(1, len(x | y)),
               int(bool(earlier and b.windowTitle and earlier.process == b.process
                        and earlier.windowTitle == b.windowTitle)),
               int(a.target.name.casefold() == "copy" and b.target.name.casefold() == "paste"),
               int(b.target.name.strip().casefold() in {"dashboard", "profile", "checkout", "register"})]
