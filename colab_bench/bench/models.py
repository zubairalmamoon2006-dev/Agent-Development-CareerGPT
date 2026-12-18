"""The three open models under test, with what was checked on Hugging Face on 2026-12-18.

total_params: from the original (safetensors) repo's parameter count.
active_params: parameters used per token (MoE models use only some experts).
ctx: default context per slot. CareerGPT sends ~5.7k tokens of prompt + tool
schemas on every call and one question can reach ~12k tokens, so 16k is the
practical minimum and 32k gives room for long multi-tool questions.
With --ctx 0 (the default) the runner tries ctx_candidates from the largest down
and keeps the first one the server loads with (llama-server runs with --fit off,
so it fails instead of silently shrinking). --ctx N forces one value.
"""

MODELS = {
    "minicpm5-15b-a2.5b-q4": {
        "label": "MiniCPM5-15B-A2.5B (Q4_K_M)",
        "repo": "openbmb/MiniCPM5-15B-A2.5B-GGUF",
        "file": "MiniCPM5-15B-A2.5B-Q4_K_M.gguf",
        "file_bytes": 9_115_883_936,
        "quant": "Q4_K_M (4-bit)",
        "total_params": 15_002_556_640,
        "active_params": 2_500_000_000,
        "architecture": "minicpm5_moe (MoE)",
        "license": "Apache-2.0",
        "ctx": 32768,
        "ctx_candidates": [32768, 24576, 16384],
        # Model card: llama.cpp b12847+; min_p 0 avoids repetition (card note).
        "min_llama_build": 12847,
        "extra_args": ["--min-p", "0"],
    },
    "qwen3.8-27b-iq3": {
        "label": "Qwen3.8 27B (UD-IQ3_XXS)",
        "repo": "unsloth/Qwen3.8-27B-GGUF",
        "file": "Qwen3.8-27B-UD-IQ3_XXS.gguf",
        "file_bytes": 10_934_860_704,
        "quant": "UD-IQ3_XXS (~3-bit)",
        "total_params": 27_781_427_952,
        "active_params": 27_781_427_952,
        "architecture": "qwen35 (dense, hybrid linear/full attention)",
        "license": "Apache-2.0",
        # hybrid attention: only some layers keep a KV cache, so long contexts are cheap
        "ctx": 32768,
        "ctx_candidates": [32768, 24576, 16384],
        "min_llama_build": 0,
        "extra_args": [],
    },
    "gemma4-31b-iq3": {
        "label": "Gemma 4 31B (UD-IQ3_XXS)",
        "repo": "unsloth/gemma-4-31B-it-GGUF",
        "file": "gemma-4-31B-it-UD-IQ3_XXS.gguf",
        "file_bytes": 11_837_782_976,
        "quant": "UD-IQ3_XXS (~3-bit)",
        "total_params": 31_273_088_876,
        "active_params": 31_273_088_876,
        "architecture": "gemma4 (dense, sliding-window + global attention)",
        "license": "Apache-2.0",
        # Tightest fit on a T4 (11.8 GB of weights). Only 10 of the 60 layers are global, so
        # with a q8_0 KV cache 32k costs ~1.3 GiB + ~0.6 GiB for the sliding-window layers:
        # ~14 GB in total (estimate). Smaller sizes are tried if it does not load.
        "ctx": 32768,
        "ctx_candidates": [32768, 24576, 16384, 12288],
        # one checkpoint holds the whole sliding-window cache (~0.6 GiB of host RAM)
        "ctx_checkpoints": 4,
        "min_llama_build": 0,
        "extra_args": ["-ctk", "q8_0", "-ctv", "q8_0"],
    },
}

# For quick wiring checks on Colab (downloads in a minute, fits anywhere).
TINY_TEST_MODEL = {
    "label": "Qwen3 0.6B (Q8_0) wiring check",
    "repo": "unsloth/Qwen3-0.6B-GGUF",
    "file": "Qwen3-0.6B-Q8_0.gguf",
    "file_bytes": None,
    "quant": "Q8_0",
    "total_params": 600_000_000,
    "active_params": 600_000_000,
    "architecture": "qwen3",
    "license": "Apache-2.0",
    "ctx": 16384,
    "ctx_candidates": [16384],
    "min_llama_build": 0,
    "extra_args": [],
}
MODELS["tiny-test"] = TINY_TEST_MODEL


def get_model(key: str) -> dict:
    if key not in MODELS:
        raise SystemExit(f"unknown model {key!r}; choose one of {sorted(MODELS)}")
    return {"key": key, **MODELS[key]}
