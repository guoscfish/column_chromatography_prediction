"""Deterministic constrained swaps on the current Gradient-IVR posterior."""

import numpy as np
from scipy.linalg import cho_factor, cho_solve

from studies.active_learning.numerical_al_v2_20261127.posterior import gradient_posterior_factors


SWAP_CAP = 8
GAIN_RETENTION = 0.95
CONTRAST_USES = {"single_factor", "model_contrast", "replicate", "model_repeat"}


class BatchGain:
    """Evaluate complete B32s using the Gram matrices of the relevant rows."""

    def __init__(self, bank, n_labeled, rows):
        factors = gradient_posterior_factors(
            bank[n_labeled:], bank[:n_labeled], prior_precision=1, observation_noise=np.eye(2)
        )
        reference = factors.reshape(-1, factors.shape[-1])
        moment = (reference.T @ reference) / len(reference)
        self.positions = {row: position for position, row in enumerate(rows)}
        selected = factors[list(rows)].reshape(-1, factors.shape[-1])
        self.gram = selected @ selected.T
        self.risk = (selected @ moment) @ selected.T
        self.initial_risk = float(np.trace(moment))

    def __call__(self, batch):
        pairs = 2 * np.array([self.positions[row] for row in batch], dtype=int)
        columns = np.column_stack((pairs, pairs + 1)).ravel()
        square = np.ix_(columns, columns)
        information = np.eye(len(columns)) + self.gram[square]
        return float(np.trace(cho_solve(cho_factor(information, lower=True), self.risk[square])))


def _tail_profile(geometry, n_labeled, batch):
    profile = {}
    for name, distances in geometry.items():
        nearest = distances[:, :n_labeled].min(axis=1)
        nearest = np.minimum(nearest, distances[:, n_labeled + np.asarray(batch)].min(axis=1))
        p95, p99 = np.percentile(nearest, [95, 99])
        profile[name] = {"mean": float(nearest.mean()), "p95": float(p95), "p99": float(p99)}
    return profile


def _worse_tail(before, after):
    return any(after[kind][p] > before[kind][p] + 1e-8 for kind in before for p in ("p95", "p99"))


def select_constrained(bank, n_labeled, baseline, proposals, *, geometry=None, observed_molecules=(),
                       pool_molecules=None, official_gain=None):
    """Return finalized U positions and the decision for every LLM candidate.

    `proposals` supplies one record per proposed U position with original rank,
    scientific purpose, structured validated evidence, and candidate peer positions.
    """
    baseline = tuple(map(int, baseline))
    original = set(baseline)
    pool_size = len(bank) - n_labeled
    proposed = tuple(int(item["position"]) for item in proposals)
    if (len(baseline) != 32 or len(original) != 32 or len(proposed) != 32 or len(set(proposed)) != 32
            or any(row < 0 or row >= pool_size for row in original.union(proposed))):
        raise ValueError("Current IVR and LLM proposals must each contain 32 unique current U positions")
    geometry = geometry or {}
    pool_molecules = {} if pool_molecules is None else pool_molecules
    observed_molecules = set(observed_molecules)
    gain = BatchGain(bank, n_labeled, sorted(original.union(proposed)))
    reference_gain = gain(baseline)
    if (not np.isfinite(reference_gain) or reference_gain <= 0 or official_gain is not None
            and not np.isclose(reference_gain, official_gain, rtol=1e-8, atol=1e-10)):
        raise ValueError("independent B32 evaluation disagrees with the official Current-U IVR gain")
    threshold = GAIN_RETENTION * reference_gain
    current = baseline
    original_tail = current_tail = _tail_profile(geometry, n_labeled, current)
    accepted, protected, records = set(), set(), []
    by_order = []
    for rank, item in enumerate(proposals):
        position = int(item["position"])
        evidence = [fact for fact in item["evidence"] if fact["supported"]]
        strict = any(fact["requested_use"] == "single_factor" for fact in evidence)
        molecule = pool_molecules.get(position)
        novel = molecule is not None and molecule not in observed_molecules
        tier = 0 if strict else 1 if evidence else 2 if novel else 3
        by_order.append((tier, rank, item, novel))
    for tier, rank, item, novel in sorted(by_order, key=lambda entry: entry[:2]):
        row = int(item["position"])
        record = {**item, "llm_rank": rank + 1, "scientific_priority": tier}
        records.append(record)
        if row in original:
            record["decision"] = "original_ivr_overlap"
            continue
        if len(accepted) >= SWAP_CAP:
            record["decision"] = "swap_cap"
            continue
        if not item["purpose"].strip() or tier == 3:
            record["decision"] = "no_verified_scientific_basis"
            continue
        peers = set(item["required_peers"])
        if not peers <= set(current):
            record["decision"] = "required_peer_absent"
            continue
        trials = []
        best_trial_gain = None
        for slot, outgoing in enumerate(current):
            if outgoing in accepted or outgoing in protected or outgoing in peers:
                continue
            trial = current[:slot] + (row,) + current[slot + 1:]
            trial_gain = gain(trial)
            if not np.isfinite(trial_gain):
                raise ValueError("nonfinite complete-batch risk reduction")
            best_trial_gain = trial_gain if best_trial_gain is None else max(best_trial_gain, trial_gain)
            # Treat floating-point boundary cases conservatively.
            if trial_gain < threshold or np.isclose(trial_gain, threshold, rtol=1e-11, atol=1e-13):
                continue
            trial_tail = _tail_profile(geometry, n_labeled, trial)
            worse = _worse_tail(current_tail, trial_tail)
            trial_molecule_is_new = novel and pool_molecules[row] not in {
                pool_molecules.get(kept) for kept in current if kept != outgoing
            }
            if not worse or tier == 0 or trial_molecule_is_new:
                trials.append((worse, -trial_gain, outgoing, slot, trial, trial_tail))
        record["best_trial_gain"] = best_trial_gain
        if not trials:
            record["decision"] = ("no_eligible_outgoing" if best_trial_gain is None else
                                  "risk_limit" if best_trial_gain <= threshold or np.isclose(
                                      best_trial_gain, threshold, rtol=1e-11, atol=1e-13) else "coverage_tail")
            continue
        worse, _, outgoing, slot, trial, after_tail = min(trials, key=lambda value: value[:3])
        verified_gain = gain(trial)
        if verified_gain < threshold:
            raise RuntimeError("recomputed complete B32 violates the risk constraint")
        record.update(decision="accepted", outgoing_position=outgoing, slot=slot,
                      gain_before=gain(current), gain_after=verified_gain,
                      loss_fraction=1 - verified_gain / reference_gain,
                      coverage_before=current_tail, coverage_after=after_tail,
                      coverage_tail_tradeoff=worse)
        current, current_tail = trial, after_tail
        accepted.add(row)
        protected.update(peers)
    final_gain = gain(current)
    if (len(set(current)) != 32 or not accepted <= set(current) or not protected <= set(current)
            or len(set(current) - original) != len(accepted) or final_gain < threshold):
        raise RuntimeError("final B32 failed its eligibility, dependency or risk invariant")
    return {"baseline": list(baseline), "batch": list(current), "accepted_count": len(accepted),
            "original_overlap": len(original.intersection(proposed)),
            "final_overlap": len(set(current).intersection(proposed)), "initial_risk": gain.initial_risk,
            "baseline_gain": reference_gain, "final_gain": final_gain,
            "loss_fraction": 1 - final_gain / reference_gain,
            "baseline_coverage": original_tail, "final_coverage": current_tail, "candidates": records}
