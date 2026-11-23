from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class Config:
    # "fake" runs fully offline (hash embeddings + heuristic selector).
    # "openai" uses OpenAI or another OpenAI-compatible API.
    provider: str = "fake"
    # No default model name on purpose: set LAB_AI_CHAT_MODEL to a current model from your provider.
    chat_model: str = ""
    embed_model: str = "text-embedding-3-small"
    # Optional: point the OpenAI SDK at any OpenAI-compatible provider (check its docs for the URL).
    base_url: str | None = None
    # Optional provider key. If unset the SDK reads OPENAI_API_KEY.
    api_key: str | None = None
    # Omit temperature by default; only opt in for models that support it.
    temperature: float | None = None
    timeout_s: float = 30.0
    min_confidence: float = 0.5
    steps_path: Path = ROOT / "data" / "steps.json"
    embed_cache_path: Path = ROOT / "data" / ".embedding_cache.json"

    @staticmethod
    def from_env() -> "Config":
        temp = os.getenv("LAB_AI_TEMPERATURE", "none").strip().lower()
        provider = os.getenv("LAB_AI_PROVIDER", "fake").strip().lower()
        api_key = os.getenv("LAB_AI_API_KEY", "").strip() or None
        return Config(
            provider=provider,
            chat_model=os.getenv("LAB_AI_CHAT_MODEL", "").strip(),
            embed_model=os.getenv("LAB_AI_EMBED_MODEL", "text-embedding-3-small").strip(),
            base_url=os.getenv("LAB_AI_BASE_URL", "").strip() or None,
            api_key=api_key,
            temperature=None if temp in ("", "none") else float(temp),
            timeout_s=float(os.getenv("LAB_AI_TIMEOUT_S", "30")),
            min_confidence=float(os.getenv("LAB_AI_MIN_CONFIDENCE", "0.5")),
            steps_path=Path(os.getenv("LAB_AI_STEPS_PATH", str(ROOT / "data" / "steps.json"))),
        )
