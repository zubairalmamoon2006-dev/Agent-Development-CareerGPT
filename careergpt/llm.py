"""Chat model factory: Gemini by default, or any OpenAI-compatible server.

LLM_PROVIDER=gemini (default) keeps the behaviour from before this file existed:
ChatGoogleGenerativeAI(model=GEMINI_MODEL, temperature=0).

LLM_PROVIDER=openai_compat points the agent at an OpenAI-compatible endpoint, for
example llama.cpp's llama-server running a GGUF model inside a Colab notebook
(colab_bench/). Settings:
  LLM_BASE_URL     e.g. http://127.0.0.1:8080/v1   (required)
  LLM_MODEL        model name sent in the request  (default "local-model")
  LLM_API_KEY      sent as the bearer token        (default "not-needed")
  LLM_TIMEOUT      seconds per request             (default 600)
  LLM_MAX_RETRIES  client retries on errors        (default 0: failures are counted
                   by the benchmark instead of hidden)
  LLM_TEMPERATURE  default 0
  LLM_MAX_TOKENS   cap on generated tokens per call (default: no cap)
  LLM_ENABLE_THINKING  "1"/"0" sends chat_template_kwargs.enable_thinking; empty
                   (default) leaves the model's own default.
"""
from __future__ import annotations

import os

from .config import GEMINI_MODEL

PROVIDERS = ("gemini", "openai_compat")


def _env(name: str, default: str = "") -> str:
    return os.getenv(name, default).strip()


def provider() -> str:
    p = _env("LLM_PROVIDER", "gemini").lower() or "gemini"
    if p not in PROVIDERS:
        raise ValueError(f"LLM_PROVIDER={p!r}: use one of {PROVIDERS}")
    return p


def model_label() -> str:
    """Name of the model the agent will use, for logs and /health."""
    if provider() == "openai_compat":
        return _env("LLM_MODEL", "local-model")
    return GEMINI_MODEL


def build_chat_model(http_client=None, **overrides):
    """Return the chat model chosen by the environment.

    http_client: optional httpx.Client for the OpenAI-compatible provider (the
    Colab benchmark passes one with event hooks that record every call).
    overrides: keyword arguments passed on to the model class."""
    if provider() == "gemini":
        from langchain_google_genai import ChatGoogleGenerativeAI
        return ChatGoogleGenerativeAI(**{"model": GEMINI_MODEL, "temperature": 0, **overrides})

    from langchain_openai import ChatOpenAI
    base_url = _env("LLM_BASE_URL")
    if not base_url:
        raise ValueError("LLM_PROVIDER=openai_compat needs LLM_BASE_URL, e.g. http://127.0.0.1:8080/v1")
    kwargs = {
        "model": _env("LLM_MODEL", "local-model"),
        "base_url": base_url,
        "api_key": _env("LLM_API_KEY", "not-needed"),
        "temperature": float(_env("LLM_TEMPERATURE", "0") or 0),
        "timeout": float(_env("LLM_TIMEOUT", "600") or 600),
        "max_retries": int(_env("LLM_MAX_RETRIES", "0") or 0),
    }
    if _env("LLM_MAX_TOKENS"):
        kwargs["max_tokens"] = int(_env("LLM_MAX_TOKENS"))
    thinking = _env("LLM_ENABLE_THINKING").lower()
    if thinking in ("1", "true", "yes", "0", "false", "no"):
        kwargs["extra_body"] = {"chat_template_kwargs": {
            "enable_thinking": thinking in ("1", "true", "yes")}}
    if http_client is not None:
        kwargs["http_client"] = http_client
    kwargs.update(overrides)
    return ChatOpenAI(**kwargs)
