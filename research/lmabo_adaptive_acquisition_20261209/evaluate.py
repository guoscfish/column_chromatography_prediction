"""Score an admitted, decision-sealed S/N comparison on aggregate development metrics."""

from dataclasses import dataclass

from .light_state import BATCH, Binding, number, require_hash


@dataclass(frozen=True)
class DevelopmentCurve:
    """Produced by the evaluator after verifying the branch's real training receipts."""

    origin: Binding
    strategy: str
    budgets: tuple[int, ...]
    nrmse: tuple[float, ...]
    fit_receipt_sha256: tuple[str, ...]
    source_checkpoint_sha256: str
    historical_replay: bool = False


def score_short_window(ledger, state, reader):
    """Call an aggregate-only reader after the complete immutable policy panel exists."""

    def score(binding, decisions):
        arms = reader(binding)
        if set(arms) != {"S", "N"}:
            raise ValueError("paired scoring requires both S and N")
        budgets = tuple(binding.budget + i * BATCH for i in range(3))
        for strategy, curve in arms.items():
            if (curve.strategy != strategy or curve.origin != binding or curve.budgets != budgets
                    or curve.source_checkpoint_sha256 != binding.checkpoint_sha256
                    or len(curve.fit_receipt_sha256) != 3 or len(curve.nrmse) != 3
                    or any(number(value) < 0 for value in curve.nrmse)):
                raise ValueError("curve disagrees with the frozen start or two-round contract")
            for digest in curve.fit_receipt_sha256:
                require_hash(digest)
        if (arms["S"].nrmse[0] != arms["N"].nrmse[0]
                or arms["S"].fit_receipt_sha256[0] != arms["N"].fit_receipt_sha256[0]):
            raise ValueError("branches do not share the same measured origin")
        lane = state.experiment_lane
        if lane == "prospective" and any(curve.historical_replay for curve in arms.values()):
            raise ValueError("historical replay cannot produce a prospective score")
        result = {"lane": lane, "seed": binding.seed, "start_budget": binding.budget,
                  "state_sha256": state.state_sha256, "windows": {}}
        for rounds in (1, 2):
            window = {}
            for strategy, curve in arms.items():
                prefix = curve.nrmse[:rounds + 1]
                aulc = sum((left + right) / 2 for left, right in zip(prefix, prefix[1:])) / rounds
                window[strategy] = {"aulc": aulc, "endpoint_nrmse": prefix[-1],
                                    "first_step_improvement": prefix[0] - prefix[1]}
            delta = window["N"]["aulc"] - window["S"]["aulc"]
            best = min(window["N"]["aulc"], window["S"]["aulc"])
            policies = {}
            for policy, receipt in decisions.items():
                decision = receipt["result"]
                strategy = decision["selected_strategy"]
                aulc = window[strategy]["aulc"]
                policies[policy] = {
                    "strategy": strategy, "status": decision["status"], "aulc": aulc,
                    "regret": aulc - best,
                    "correct": None if delta == 0 else strategy == ("S" if delta > 0 else "N"),
                }
            result["windows"][rounds] = {
                "arms": window, "delta_n_minus_s": delta, "oracle_aulc": best, "policies": policies,
                "equally_random_expected_aulc": (window["N"]["aulc"] + window["S"]["aulc"]) / 2,
            }
        return result

    return ledger.read_outcomes(state, score)
