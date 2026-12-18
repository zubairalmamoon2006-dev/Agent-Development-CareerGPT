"""careergpt/llm.py: Gemini stays the default; LLM_PROVIDER=openai_compat builds ChatOpenAI."""
import pytest

from careergpt import llm


def test_default_provider_is_gemini(monkeypatch):
    monkeypatch.delenv("LLM_PROVIDER", raising=False)
    assert llm.provider() == "gemini"
    m = llm.build_chat_model(google_api_key="test-not-a-real-key")
    assert type(m).__name__ == "ChatGoogleGenerativeAI"
    assert llm.model_label() == llm.GEMINI_MODEL


def test_openai_compat(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "openai_compat")
    monkeypatch.setenv("LLM_BASE_URL", "http://127.0.0.1:9/v1")
    monkeypatch.setenv("LLM_MODEL", "qwen-test")
    monkeypatch.setenv("LLM_TIMEOUT", "42")
    monkeypatch.setenv("LLM_ENABLE_THINKING", "0")
    m = llm.build_chat_model()
    assert type(m).__name__ == "ChatOpenAI"
    assert m.model_name == "qwen-test"
    assert m.request_timeout == 42
    assert m.max_retries == 0
    assert m.temperature == 0
    assert m.extra_body == {"chat_template_kwargs": {"enable_thinking": False}}
    assert llm.model_label() == "qwen-test"


def test_openai_compat_needs_base_url(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "openai_compat")
    monkeypatch.delenv("LLM_BASE_URL", raising=False)
    with pytest.raises(ValueError):
        llm.build_chat_model()


def test_unknown_provider(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "nope")
    with pytest.raises(ValueError):
        llm.provider()
