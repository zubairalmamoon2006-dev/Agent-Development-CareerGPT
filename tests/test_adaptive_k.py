"""Adaptive chunk count (careergpt/adaptive_k.py): query typing and k selection.
Offline: pure functions, plus resolve_k's fallback with the flag off."""
import pytest

from careergpt import adaptive_k as A
from careergpt import store


@pytest.mark.parametrize("query,expected", [
    ("When is the registration deadline for the M.Sc. internship season?", A.LOOKUP),
    ("Does Graviton Research Capital hire interns?", A.LOOKUP),
    ("What funding does the Charpak scholarship give?", A.LOOKUP),
    ("How many incentive points can I earn?", A.LOOKUP),
    ("How should I write my SOP and get LORs for grad school?", A.ADVICE),
    ("How do I prepare for consulting interviews?", A.ADVICE),
    ("What was the ICICI Bank selection process like?", A.ADVICE),
    ("When is the 2026-27 placement deadline, and how should a student prepare?", A.BROAD),
    ("What is the one job rule? Can I keep applying after an offer?", A.BROAD),
    ("Which newspapers should I read for UPSC?", A.DEFAULT),
])
def test_classify(query, expected):
    assert A.classify(query) == expected


def test_sharp_drop_gives_type_minimum():
    sims = [0.89, 0.80, 0.78] + [0.75] * 17      # one clear answer, then a cliff
    assert A.choose_k("policies", "When is the M.Sc. deadline?", sims, 5) == 3


def test_flat_scores_give_type_maximum():
    sims = [0.70 - 0.001 * i for i in range(20)]  # 20 near-equal chunks
    assert A.choose_k("booklets", "How should I prepare for UPSC?", sims, 5) == 12
    assert A.choose_k("booklets", "When do OIST applications open?", sims, 5) == 6


def test_window_count_between_bounds():
    sims = [0.80, 0.79, 0.78, 0.77, 0.765, 0.70, 0.69] + [0.6] * 13
    # 5 chunks within delta=0.04 of the top; policies default bounds are 4..10
    assert A.choose_k("policies", "What happens if I withdraw an offer?", sims, 5) == 5


def test_fallback_without_policy_or_pool():
    assert A.choose_k("unknown", "anything", [0.9, 0.5], 7) == 7
    assert A.choose_k("policies", "anything", [], 5) == 5


def test_bounds_are_ordered():
    for key in A.POLICY:
        assert all(lo <= hi for t, v in A.POLICY[key].items() if t != "delta" for lo, hi in [v])


def test_resolve_k_flag_off_uses_fixed_k(monkeypatch):
    monkeypatch.setattr(store, "ADAPTIVE_K_ENABLED", False)
    monkeypatch.setattr(store, "get_collection",
                        lambda key: pytest.fail("no pool query when the flag is off"))
    assert store.resolve_k("booklets", "How should I prepare?") == store.top_k_for("booklets")
