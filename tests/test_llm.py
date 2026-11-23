import json
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from lab_ai.config import Config
from lab_ai.llm import (
    CachedEmbedder,
    FakeLLM,
    HashEmbedder,
    OpenAILLM,
    cosine,
    make_llm,
)
from lab_ai.selector import SELECTION_SCHEMA


def make_openai(cfg):
    fake_client = MagicMock()
    fake_client.responses.create.return_value = SimpleNamespace(output_text='{"ok": true}')
    fake_client.embeddings.create.return_value = SimpleNamespace(
        data=[SimpleNamespace(embedding=[0.1, 0.2]), SimpleNamespace(embedding=[0.3, 0.4])]
    )
    with patch("openai.OpenAI", return_value=fake_client):
        return OpenAILLM(cfg), fake_client


def test_openai_chat_request_shape():
    llm, client = make_openai(Config(provider="openai", chat_model="some-model", temperature=0.0))
    out = llm.chat_json(system="sys", user="usr", schema_name="step_selection", schema=SELECTION_SCHEMA)
    assert out == {"ok": True}
    kw = client.responses.create.call_args.kwargs
    assert kw["model"] == "some-model" and kw["temperature"] == 0.0
    assert kw["text"]["format"]["type"] == "json_schema"
    assert kw["text"]["format"]["strict"] is True
    assert [m["role"] for m in kw["input"]] == ["system", "user"]


def test_custom_base_url_and_key_are_passed_to_the_sdk():
    cfg = Config(provider="openai", chat_model="m", base_url="https://example.test/v1", api_key="k-123")
    with patch("openai.OpenAI") as ctor:
        OpenAILLM(cfg)
    kw = ctor.call_args.kwargs
    assert kw["base_url"] == "https://example.test/v1" and kw["api_key"] == "k-123"


def test_config_from_env_reads_openai_compatible_settings(monkeypatch):
    monkeypatch.setenv("LAB_AI_PROVIDER", "openai")
    monkeypatch.setenv("LAB_AI_API_KEY", "azure-key")
    monkeypatch.setenv("LAB_AI_BASE_URL", "https://example.services.ai.azure.com/openai/v1")
    monkeypatch.setenv("LAB_AI_CHAT_MODEL", "chat-deployment")
    monkeypatch.setenv("LAB_AI_EMBED_MODEL", "embedding-deployment")

    cfg = Config.from_env()

    assert cfg.provider == "openai"
    assert cfg.api_key == "azure-key"
    assert cfg.base_url == "https://example.services.ai.azure.com/openai/v1"
    assert cfg.chat_model == "chat-deployment"
    assert cfg.embed_model == "embedding-deployment"


def test_make_llm_namespaces_custom_base_url_in_embed_cache(tmp_path):
    cfg = Config(
        provider="openai",
        chat_model="chat-deployment",
        embed_model="embedding-deployment",
        base_url="https://example.services.ai.azure.com/openai/v1",
        embed_cache_path=tmp_path / "embeddings.json",
    )

    with patch("lab_ai.llm.OpenAILLM") as ctor:
        llm = make_llm(cfg)

    assert isinstance(llm, CachedEmbedder)
    ctor.assert_called_once_with(cfg)
    assert llm.model_key == "https://example.services.ai.azure.com/openai/v1:embedding-deployment"


def test_temperature_is_omitted_when_none():
    llm, client = make_openai(Config(provider="openai", chat_model="m", temperature=None))
    llm.chat_json(system="s", user="u", schema_name="n", schema=SELECTION_SCHEMA)
    assert "temperature" not in client.responses.create.call_args.kwargs


def test_temperature_is_omitted_by_default():
    llm, client = make_openai(Config(provider="openai", chat_model="m"))
    llm.chat_json(system="s", user="u", schema_name="n", schema=SELECTION_SCHEMA)
    assert "temperature" not in client.responses.create.call_args.kwargs


@pytest.mark.parametrize(
    ("value", "expected"),
    [(None, None), ("", None), ("none", None), (" NONE ", None), ("0", 0.0), ("0.7", 0.7)],
)
def test_temperature_env_is_opt_in(monkeypatch, value, expected):
    if value is None:
        monkeypatch.delenv("LAB_AI_TEMPERATURE", raising=False)
    else:
        monkeypatch.setenv("LAB_AI_TEMPERATURE", value)
    assert Config.from_env().temperature == expected


def test_openai_requires_an_explicit_chat_model():
    with pytest.raises(RuntimeError, match="LAB_AI_CHAT_MODEL"):
        OpenAILLM(Config(provider="openai", chat_model=""))


def test_selection_schema_is_strict_compatible():
    assert SELECTION_SCHEMA["additionalProperties"] is False
    assert set(SELECTION_SCHEMA["required"]) == set(SELECTION_SCHEMA["properties"])


def test_embed_cache_only_asks_for_missing_texts(tmp_path):
    inner = MagicMock()
    inner.embed.side_effect = lambda texts: [[float(len(t)), 1.0] for t in texts]
    cached = CachedEmbedder(inner, tmp_path / "c.json", "model-x")
    first = cached.embed(["aa", "bbb"])
    second = CachedEmbedder(inner, tmp_path / "c.json", "model-x").embed(["bbb", "aa", "cccc"])
    assert second[:2] == [first[1], first[0]]
    assert inner.embed.call_args_list[-1].args[0] == ["cccc"]
    assert json.loads((tmp_path / "c.json").read_text())


def test_hash_embedder_is_deterministic_and_prefers_shared_words():
    e = HashEmbedder()
    q, a, b = e.embed(["change the dns server", "set dns server manually", "open bluetooth devices"])
    assert e.embed(["change the dns server"])[0] == q
    assert cosine(q, a) > cosine(q, b)


def test_make_llm_rejects_unknown_provider():
    assert isinstance(make_llm(Config(provider="fake")), FakeLLM)
    with pytest.raises(ValueError):
        make_llm(Config(provider="nope"))
