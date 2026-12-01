"""Path anchoring in config.py.

CHROMA_DIR used to resolve against the current working directory, so running a
script from the wrong directory opened an EMPTY Chroma DB (count 0, no error).
These tests pin the anchoring behaviour.
"""
from pathlib import Path

from careergpt.config import CHROMA_DIR, ROOT, _resolve


def test_root_is_the_repo_root():
    """ROOT must be the directory holding both the package and the data files."""
    assert (ROOT / "careergpt" / "config.py").exists()
    assert (ROOT / "eval" / "questions.jsonl").exists()


def test_relative_paths_anchor_at_root():
    assert _resolve("./chroma_db") == str(ROOT / "chroma_db")
    assert _resolve("logs/tool_calls.jsonl") == str(ROOT / "logs" / "tool_calls.jsonl")


def test_absolute_paths_pass_through_untouched():
    """Tests and deployments set absolute temp paths; those must not be moved."""
    for p in (r"C:\temp\careergpt_chroma", "/var/lib/careergpt", "C:/x/y"):
        assert _resolve(p) == str(Path(p))


def test_chroma_dir_is_absolute():
    """Whatever CHROMA_DIR came from, it must never be cwd-relative."""
    assert Path(CHROMA_DIR).is_absolute()
