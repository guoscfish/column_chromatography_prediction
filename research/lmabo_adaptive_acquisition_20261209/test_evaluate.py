from dataclasses import replace

import pytest

from .controller import DecisionLedger, RetryableTransportError
from .evaluate import DevelopmentCurve, score_short_window
from .light_state import Binding, LightState, canonical


class OfflineTransport:
    def send(self, request, key):
        raise RetryableTransportError

    recover = send


def test_policy_evaluation_opens_paired_aggregates_only_after_freeze(tmp_path):
    sha = "a" * 64
    binding = Binding(157, 429, sha, sha, sha, sha, sha, sha, (3.0, 4.0))
    features = {"budget": {"current": 429}, "policy_history": {"scientific_eligible": True},
                "scientific": None, "feedback": {"recent": []}}
    state = LightState(binding, "mock", canonical(features), sha)
    ledger = DecisionLedger(tmp_path)
    s = DevelopmentCurve(binding, "S", (429, 461, 493), (0.5, 0.46, 0.34),
                         (sha, "b" * 64, "c" * 64), sha)
    n = DevelopmentCurve(binding, "N", s.budgets, (0.5, 0.40, 0.48),
                         (sha, "d" * 64, "e" * 64), sha)
    opened = []

    def reader(origin):
        opened.append(origin)
        return {"S": s, "N": n}

    with pytest.raises(RuntimeError, match="frozen first"):
        score_short_window(ledger, state, reader)
    assert not opened
    ledger.freeze_baselines(state)
    ledger.freeze_llm(state, OfflineTransport())

    result = score_short_window(ledger, state, reader)
    assert opened == [binding]
    assert result["windows"][1]["policies"]["LLM-Policy"]["correct"] is True
    assert result["windows"][2]["delta_n_minus_s"] == pytest.approx(0.005)
    assert result["windows"][2]["policies"]["LLM-Policy"]["regret"] == pytest.approx(0.005)

    with pytest.raises(ValueError, match="same measured origin"):
        score_short_window(ledger, state, lambda _: {"S": s, "N": replace(n, nrmse=(0.6, 0.4, 0.44))})
