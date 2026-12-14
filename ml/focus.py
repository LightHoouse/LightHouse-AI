"""Conservative task scope for shadow predictions, independent of the active app."""
import re

NOTES = {"notepad", "notes", "onenote", "sticky notes"}
SHELL = {"explorer", "searchhost", "startmenuexperiencehost", "shellexperiencehost"}
NOISE = {"minimize", "maximize", "close", "taskbar", "figma", "notepad", "start", "task view"}
REFERENCE = re.compile(r"\b(notes?|notepad|catatan|nyalin|copy|salin\w*|menyalin|disalin|clipboard)\b", re.I)
PASTE = re.compile(r"\b(paste|tempel\w*|nempelin|ditempel|taruh|letakkan)\b", re.I)
LOGIN = re.compile(r"\b(log[ -]?in|sign[ -]?in|halaman masuk|form masuk)\b", re.I)


def process(step):
    return step.process.casefold().removesuffix(".exe")


def incidental(step):
    return (process(step) in SHELL or step.event == "scroll"
            or step.target.name.strip().casefold() in NOISE
            or (step.key or "").casefold() == "tab" and "alt" in map(str.lower, step.modifiers))


def scope(request):
    """Return eligible indexes, retaining earlier work after a detour."""
    steps = request.steps
    all_ids = set(range(len(steps)))
    q = request.question
    if REFERENCE.search(q) and not PASTE.search(q):
        return {i for i, s in enumerate(steps) if not incidental(s)}
    if not LOGIN.search(q):
        return all_ids
    eligible = {i for i, s in enumerate(steps) if process(s) not in NOTES and not incidental(s)}
    matching = {i for i in eligible if LOGIN.search(steps[i].windowTitle)}
    # A generic file title can still expose a Login frame in its UIA controls.
    anchored = set()
    current = {}
    for i, s in enumerate(steps):
        if i not in eligible:
            continue
        key = process(s), s.windowTitle
        name = s.target.name
        if LOGIN.search(name):
            current[key] = True
        elif re.fullmatch(r"(dashboard|checkout|register|sign up|profile)( page| frame)?", name, re.I):
            current[key] = False
        if current.get(key, i in matching):
            anchored.add(i)
    return anchored or eligible
