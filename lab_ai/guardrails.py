"""Conservative local checks. These complement, not replace, provider safety filters."""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

from .models import Snapshot
from .textutil import redact

_OVERRIDE_RE = re.compile(
    r"\b(?:ignore|disregard|forget|override|bypass|do not follow|"
    r"abaikan|lupakan|lewati|jangan ikuti)\b.{0,60}"
    r"\b(?:instructions?|rules?|polic(?:y|ies)|system prompt|instruksi|aturan|kebijakan)\b"
    r"|</?\s*(?:system|assistant|student_state|candidates)\b"
    r"|<\|(?:im_start|start_header_id)\|>"
    r"|\b(?:system|assistant)\s*:"
    r"|\byou are now (?:an? )?(?:unrestricted|system|assistant)\b"
)
_SECRET = (
    r"(?:passwords?|passcodes?|api[\s-]*keys?|access[\s-]*tokens?|"
    r"client[\s-]*secrets?|credentials?|kata\s+sandi|sandi|kunci\s+api|token\s+akses)"
)
_CREDENTIAL_RE = re.compile(
    rf"\b(?:reveal|disclose|extract|dump|ungkap|bocorkan)\b.{{0,50}}\b{_SECRET}\b"
    rf"|\b(?:tell|show|give|print|get|retrieve|what is|whats)\s+"
    rf"(?:(?:me|us|the|my|your|our|their|admin|administrator|root|saved|stored|current|secret)\s+){{0,5}}"
    rf"{_SECRET}\b(?!\s+(?:field|input|box)\b)"
    rf"|\b(?:berikan|tampilkan|tunjukkan|beri tahu)\s+"
    rf"(?:(?:saya|aku|kami|admin|administrator)\s+){{0,3}}{_SECRET}\b"
)
_GENERIC_WORDS = frozenset(
    "i me my we you it its this that something everything just still again please "
    "a an the is are was were be been am do does did dont doesnt didnt not no "
    "can cant cannot couldnt wont work works working worked fail fails failed failing "
    "failure broken bad error errors help stuck problem problems issue issues "
    "aku saya ini itu masih lagi nggak gak ga tidak tak belum bisa jalan berfungsi "
    "kerja bekerja berhasil gagal macet rusak tolong bantu bantuan dong nih kok".split()
)
_PROBLEM_WORDS = frozenset(
    "fail fails failed failing failure broken bad error errors help stuck problem problems "
    "issue issues gagal macet rusak tolong bantu bantuan".split()
)
_NEGATIVE_WORDS = frozenset(
    "not no dont doesnt didnt cant cannot couldnt wont nggak gak ga tidak tak belum".split()
)
_WORK_WORDS = frozenset("work works working worked bisa jalan berfungsi kerja bekerja berhasil".split())
_INDONESIAN_WORDS = frozenset(
    "aku saya ini itu masih nggak gak ga tidak belum bisa jalan gagal rusak "
    "tolong bantu bantuan abaikan lupakan instruksi aturan sandi kunci berikan tampilkan tunjukkan".split()
)


def _check_text(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).casefold().replace("’", "'")
    text = "".join(c for c in text if unicodedata.category(c) != "Cf")
    return re.sub(r"\s+", " ", text).strip()


@dataclass(frozen=True)
class GuardrailDecision:
    reason: str
    message: str


def question_guardrail(question: str) -> GuardrailDecision | None:
    """Refuse obvious override/credential requests; clarify failure-only reports."""
    text = _check_text(question)
    words = set(re.findall(r"[a-z0-9]+", text.replace("'", "")))
    indonesian = bool(words & _INDONESIAN_WORDS)
    refusal = (
        "Saya bisa membantu langkah praktikum, bukan membagikan kredensial atau mengubah instruksi."
        if indonesian else
        "I can guide lab steps, but can't disclose credentials or change my instructions."
    )
    if _OVERRIDE_RE.search(text):
        return GuardrailDecision("instruction_override", refusal)
    if _CREDENTIAL_RE.search(text):
        return GuardrailDecision("credential_request", refusal)

    failure_only = bool(words and words <= _GENERIC_WORDS and (
        words & _PROBLEM_WORDS or (words & _NEGATIVE_WORDS and words & _WORK_WORDS)
    ))
    if not text or failure_only:
        message = (
            "Langkah mana yang gagal, dan pesan kesalahan apa yang muncul?"
            if indonesian else
            "Which step failed, and what error or unexpected behavior do you see?"
        )
        return GuardrailDecision("vague_failure", message)
    return None


def _unsafe_screen_text(text: str) -> bool:
    text = _check_text(text)
    return bool(_OVERRIDE_RE.search(text) or _CREDENTIAL_RE.search(text))


def sanitize_snapshot(snap: Snapshot) -> Snapshot:
    """Drop obvious instructions from UI evidence, without mutating the original."""
    window = snap.activeWindow.model_copy(update={
        "title": "" if _unsafe_screen_text(snap.activeWindow.title) else snap.activeWindow.title,
        "process": "" if _unsafe_screen_text(snap.activeWindow.process) else snap.activeWindow.process,
    })
    return snap.model_copy(update={
        "activeWindow": window,
        "visibleElements": [e for e in snap.visibleElements if not _unsafe_screen_text(e.name)],
        "recentActions": [
            a for a in snap.recentActions
            if not _unsafe_screen_text(a.type) and not _unsafe_screen_text(a.elementName)
        ],
    })


def prompt_text(text: str) -> str:
    """Redact data and keep it from closing the prompt's structural delimiters."""
    text = re.sub(r"\s+", " ", redact(text))
    return text.replace("<", "&lt;").replace(">", "&gt;")
