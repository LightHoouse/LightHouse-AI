from __future__ import annotations

import re

_COUNT_RE = re.compile(r"\(\d+\)")
_WS_RE = re.compile(r"\s+")
_TOKEN_RE = re.compile(r"[a-z0-9]+")
_STOPWORDS = frozenset(
    "the a an to of in on is it do i we you how what where when can my me this that "
    "di ke yang dan apa ini itu aku mau nya kok sih dong terus lalu".split()
)

_EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
_LONG_DIGITS_RE = re.compile(r"\d{6,}")
_WIN_USER_RE = re.compile(r"(?i)([a-z]:\\users\\)[^\\\s>\"']+")


def norm(text: str) -> str:
    """Normalise a UI label for comparison: case, counters like "(3)", extra spaces."""
    return _WS_RE.sub(" ", _COUNT_RE.sub("", text or "")).strip().lower()


def tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN_RE.findall((text or "").lower()) if t not in _STOPWORDS]


def redact(text: str) -> str:
    """Remove obvious personal data before text is sent to a third-party API."""
    text = _EMAIL_RE.sub("<email>", text or "")
    text = _WIN_USER_RE.sub(r"\1<user>", text)
    return _LONG_DIGITS_RE.sub("<number>", text)
