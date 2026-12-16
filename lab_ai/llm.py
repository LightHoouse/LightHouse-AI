"""Provider layer. Everything else in the project only talks to the LLM protocol, so
switching provider means changing this file only."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Protocol

from .config import Config
from .textutil import tokenize


class LLM(Protocol):
    def chat_json(self, *, system: str, user: str, schema_name: str, schema: dict) -> dict: ...

    def embed(self, texts: list[str]) -> list[list[float]]: ...


def normalize(vec: list[float]) -> list[float]:
    n = math.sqrt(sum(x * x for x in vec)) or 1.0
    return [x / n for x in vec]


def cosine(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b))



class HashEmbedder:
    """Deterministic bag-of-words + char-trigram hashing embeddings. Not semantic: it only
    matches shared words, so it is a baseline, not a stand-in for a real embedding model."""

    def __init__(self, dim: int = 256):
        self.dim = dim

    def _add(self, vec: list[float], feature: str, weight: float) -> None:
        h = int(hashlib.md5(feature.encode("utf-8")).hexdigest(), 16)
        vec[h % self.dim] += weight if (h >> 64) & 1 else -weight

    def embed(self, texts: list[str]) -> list[list[float]]:
        out = []
        for text in texts:
            vec = [0.0] * self.dim
            for tok in tokenize(text):
                self._add(vec, "w:" + tok, 1.0)
                if len(tok) >= 4:
                    for i in range(len(tok) - 2):
                        self._add(vec, "c:" + tok[i : i + 3], 0.4)
            out.append(normalize(vec))
        return out


class FakeLLM:
    """Offline provider: real (hash) embeddings, no chat. Use HeuristicSelector with it."""

    def __init__(self) -> None:
        self._emb = HashEmbedder()

    def chat_json(self, *, system: str, user: str, schema_name: str, schema: dict) -> dict:
        raise NotImplementedError("The fake provider has no chat model. Use HeuristicSelector.")

    def embed(self, texts: list[str]) -> list[list[float]]:
        return self._emb.embed(texts)


# ---------------- OpenAI provider ----------------

class OpenAILLM:
    def __init__(self, cfg: Config):
        if not cfg.chat_model:
            raise RuntimeError(
                "Set LAB_AI_CHAT_MODEL to a current chat model from your provider "
                "(the project deliberately has no default)."
            )

        from openai import OpenAI  # imported lazily so the offline mode needs no SDK

        self.cfg = cfg
        # api_key / base_url fall back to OPENAI_API_KEY / OPENAI_BASE_URL when None
        self.client = OpenAI(timeout=cfg.timeout_s, max_retries=1, api_key=cfg.api_key, base_url=cfg.base_url)

    def chat_json(self, *, system: str, user: str, schema_name: str, schema: dict) -> dict:
        kwargs = {}
        if self.cfg.temperature is not None:
            kwargs["temperature"] = self.cfg.temperature
        res = self.client.responses.create(
            model=self.cfg.chat_model,
            input=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            text={
                "format": {
                    "type": "json_schema",
                    "name": schema_name,
                    "strict": True,
                    "schema": schema,
                }
            },
            **kwargs,
        )
        return json.loads(res.output_text or "{}")

    def chat_json_image(
        self,
        *,
        system: str,
        user_text: str,
        image_base64: str,
        schema_name: str,
        schema: dict,
    ) -> dict:
        kwargs = {}
        if self.cfg.temperature is not None:
            kwargs["temperature"] = self.cfg.temperature
        res = self.client.responses.create(
            model=self.cfg.chat_model,
            input=[
                {"role": "system", "content": system},
                {
                    "role": "user",
                    "content": [
                        {"type": "input_text", "text": user_text},
                        {
                            "type": "input_image",
                            "image_url": f"data:image/jpeg;base64,{image_base64}",
                        },
                    ],
                },
            ],
            text={
                "format": {
                    "type": "json_schema",
                    "name": schema_name,
                    "strict": True,
                    "schema": schema,
                }
            },
            **kwargs,
        )
        return json.loads(res.output_text or "{}")

    def stream_text(self, *, system: str, user: str):
        kwargs = {} if self.cfg.temperature is None else {"temperature": self.cfg.temperature}
        completed = False
        with self.client.responses.create(
            model=self.cfg.chat_model,
            input=[{"role":"system","content":system},{"role":"user","content":user}],
            stream=True, **kwargs,
        ) as events:
            for event in events:
                if event.type == 'response.output_text.delta':
                    yield event.delta
                elif event.type == 'response.completed':
                    completed = True
                elif event.type in ('response.failed','response.incomplete','error'):
                    raise RuntimeError('Provider stream failed')
        if not completed:
            raise RuntimeError('Provider stream ended before completion')

    def embed(self, texts: list[str]) -> list[list[float]]:
        res = self.client.embeddings.create(model=self.cfg.embed_model, input=texts)
        return [d.embedding for d in res.data]



class CachedEmbedder:
    """Wraps any provider's embed() with an on-disk cache so re-runs cost nothing."""

    def __init__(self, inner: LLM, path: Path, model_key: str):
        self.inner, self.path, self.model_key = inner, Path(path), model_key
        try:
            self.cache: dict[str, list[float]] = json.loads(self.path.read_text())
        except (OSError, ValueError):
            self.cache = {}

    def _key(self, text: str) -> str:
        return hashlib.sha256(f"{self.model_key}\n{text}".encode("utf-8")).hexdigest()

    def chat_json(self, **kwargs) -> dict:
        return self.inner.chat_json(**kwargs)

    def chat_json_image(self, **kwargs) -> dict:
        return self.inner.chat_json_image(**kwargs)

    def stream_text(self, **kwargs):
        return self.inner.stream_text(**kwargs)

    def embed(self, texts: list[str]) -> list[list[float]]:
        missing = [t for t in dict.fromkeys(texts) if self._key(t) not in self.cache]
        if missing:
            for text, vec in zip(missing, self.inner.embed(missing)):
                self.cache[self._key(text)] = vec
            try:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                self.path.write_text(json.dumps(self.cache))
            except OSError:
                pass  # cache is an optimisation only
        return [self.cache[self._key(t)] for t in texts]


def make_llm(cfg: Config) -> LLM:
    if cfg.provider == "openai":
        model_key = f"{cfg.base_url}:{cfg.embed_model}" if cfg.base_url else cfg.embed_model
        return CachedEmbedder(OpenAILLM(cfg), cfg.embed_cache_path, model_key)

    if cfg.provider == "fake":
        return FakeLLM()
    raise ValueError(f"Unknown LAB_AI_PROVIDER: {cfg.provider!r} (use 'fake' or 'openai')")
