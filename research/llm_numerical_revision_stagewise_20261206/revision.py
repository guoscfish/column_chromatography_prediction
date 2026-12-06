"""Current-U objectives and dependency-aware revisions on a frozen L333 state."""

from itertools import combinations
from numbers import Integral

import numpy as np

from research.llm_numerical_overnight_20261205.fusion import BatchGain


BATCH_SIZE = 32
SWAP_CAP = 8
CONTRAST_USES = {"single_factor", "model_contrast", "replicate", "model_repeat"}


def _rows(rows, name, *, size=None):
    rows = tuple(rows)
    if any(isinstance(row, (bool, np.bool_)) or not isinstance(row, Integral) or row < 0 for row in rows):
        raise ValueError(f"{name} requires nonnegative integer positions")
    if len(set(rows)) != len(rows) or size is not None and len(rows) != size:
        raise ValueError(f"{name} contains duplicate positions or an incorrect count")
    return tuple(map(int, rows))


class BatchEvaluator(BatchGain):
    """Complete risk reduction under the existing two-output Current-U contract."""

    def __init__(self, bank, n_labeled, candidates):
        bank = np.asarray(bank)
        candidates = _rows(candidates, "diagnostic candidates")
        if (bank.ndim != 3 or not isinstance(n_labeled, Integral) or not 0 <= n_labeled < len(bank)
                or not candidates or max(candidates) >= len(bank) - n_labeled):
            raise ValueError("candidate positions and L/U bank do not agree")
        super().__init__(bank, n_labeled, candidates)

    def __call__(self, batch):
        batch = _rows(batch, "evaluation batch")
        if not set(batch) <= self.positions.keys():
            raise ValueError("batch contains a position outside the diagnostic candidate union")
        if not batch:
            return 0.0
        # Use one matrix ordering for the objective regardless of acquisition order.
        gain = super().__call__(tuple(sorted(batch)))
        if not np.isfinite(gain) or gain < 0:
            raise FloatingPointError("nonfinite or negative full-batch risk reduction")
        return gain

    def redundancy(self, left, right):
        """Frobenius cosine of the two posterior gradient information matrices."""
        left, right = (slice(2 * self.positions[row], 2 * self.positions[row] + 2) for row in (left, right))
        norm = np.linalg.norm(self.gram[left, left]) * np.linalg.norm(self.gram[right, right])
        return float(np.clip(np.square(self.gram[left, right]).sum() / norm, 0, 1)) if norm else 0.0


def build_dependencies(original, proposals):
    """Protect verified within-batch C-to-C contrasts and repeats.

    A contrast to a C reference outside the original batch remains a comparison
    to a prediction. An O reference is already observed. Both remain recorded
    in the source proposal without imposing an acquisition requirement.
    """
    original = set(_rows(original, "original scientific batch", size=BATCH_SIZE))
    positions = _rows([item["position"] for item in proposals], "scientific proposal", size=BATCH_SIZE)
    if set(positions) != original:
        raise ValueError("original scientific notes do not describe the whole original batch")
    return {position: tuple(sorted(original & set(item["required_peers"])))
            for position, item in zip(positions, proposals, strict=True)
            if original & set(item["required_peers"])}


def dependency_status(batch, dependencies):
    selected = set(batch)
    return [{"candidate": row, "required_peer": peer, "status": (
        "preserved" if row in selected and peer in selected else
        "missing_required_peer" if row in selected else "candidate_removed"
    )} for row, peers in sorted(dependencies.items()) for peer in sorted(peers)]


def missed_dependencies(batch, dependencies):
    selected = set(batch)
    return [(row, peer) for row, peers in dependencies.items() if row in selected
            for peer in peers if peer not in selected]


def apply_changes(original, changes, candidates, dependencies):
    """Replace original slots once, preserving the order of every retained row."""
    original = _rows(original, "original scientific batch", size=BATCH_SIZE)
    allowed = set(_rows(candidates, "candidate union"))
    outgoing = _rows([pair[0] for pair in changes], "outgoing rows")
    incoming = _rows([pair[1] for pair in changes], "incoming rows")
    if (len(outgoing) > SWAP_CAP or not set(original) <= allowed or not set(outgoing) <= set(original)
            or not set(incoming) <= allowed - set(original)):
        raise ValueError("changes must replace at most eight original slots with rows from the union")
    replacements = dict(zip(outgoing, incoming, strict=True))
    batch = tuple(replacements.get(row, row) for row in original)
    if missed_dependencies(batch, dependencies):
        raise ValueError("revision would remove a required scientific comparator")
    return batch


def _check_union(evaluator, original, ivr):
    original = _rows(original, "original scientific batch", size=BATCH_SIZE)
    ivr = _rows(ivr, "original IVR batch", size=BATCH_SIZE)
    if set(original) | set(ivr) != evaluator.positions.keys():
        raise ValueError("evaluator candidates must equal the original LLM/IVR union")
    return original, ivr


def diagnose(evaluator, original, ivr, dependencies):
    """Retain all B31 removals, B33 additions and B32 replacement trials."""
    original, ivr = _check_union(evaluator, original, ivr)
    gain = evaluator(original)
    outsiders = sorted(set(ivr) - set(original))
    points = []
    for row in sorted(evaluator.positions):
        reduced = tuple(item for item in original if item != row)
        selected = row in original
        conditioned = evaluator(reduced) if selected else evaluator((*original, row))
        nearest = sorted(
            ((evaluator.redundancy(row, peer), peer) for peer in reduced),
            key=lambda pair: (-pair[0], pair[1]),
        )
        points.append({
            "position": row, "original": selected,
            "gain_without": conditioned if selected else None,
            "gain_with": conditioned if not selected else None,
            "conditional_gain": (gain - conditioned) if selected else (conditioned - gain),
            "singleton_gain": evaluator((row,)),
            "most_redundant_original": [{"position": peer, "cosine": score} for score, peer in nearest[:3]],
        })
    swaps = []
    for slot, outgoing in enumerate(original):
        for incoming in outsiders:
            trial = original[:slot] + (incoming,) + original[slot+1:]
            trial_gain = evaluator(trial)
            swaps.append({"outgoing": outgoing, "incoming": incoming, "gain_after": trial_gain,
                          "gain_delta": trial_gain - gain,
                          "missing_dependencies": [list(pair) for pair in missed_dependencies(trial, dependencies)]})
    return {"initial_risk": evaluator.initial_risk, "original_gain": gain, "ivr_gain": evaluator(ivr),
            "points": points, "swaps": swaps, "dependencies": dependency_status(original, dependencies)}


def _removal_closure(row, current, dependencies):
    """Find the minimal group removed when a selected required peer is dropped."""
    removed = {row}
    while True:
        forced = {dependent for dependent, peers in dependencies.items()
                  if dependent in current and removed.intersection(peers)}
        if forced <= removed:
            return removed
        removed.update(forced)


def choose_d(evaluator, original, ivr, dependencies):
    """Greedily choose positive exact gains over legal single and forced group revisions.

    For a dependency-forced group, enumerate each equally sized subset of the
    remaining alternatives. Slot assignment follows original slot order and
    ascending U position because the objective is invariant to row order.
    """
    original, ivr = _check_union(evaluator, original, ivr)
    current = original
    available = set(ivr) - set(original)
    untouched = set(original)
    changes = []
    gain_before = current_gain = evaluator(original)
    total_trials = 0
    while available and len(changes) < SWAP_CAP:
        slots = {row: slot for slot, row in enumerate(current)}
        groups = {tuple(sorted(slots[row] for row in _removal_closure(outgoing, untouched, dependencies)))
                  for outgoing in untouched}
        limit = min(SWAP_CAP - len(changes), len(available))
        best = None
        step_trials = 0
        for group in sorted(groups):
            if len(group) > limit:
                continue
            for incoming in combinations(sorted(available), len(group)):
                replace = dict(zip(group, incoming, strict=True))
                trial = tuple(replace.get(slot, row) for slot, row in enumerate(current))
                if missed_dependencies(trial, dependencies):
                    continue
                gain = evaluator(trial)
                step_trials += 1
                if gain <= current_gain or np.isclose(gain, current_gain, rtol=1e-11, atol=1e-13):
                    continue
                rank = (-gain, len(group), group, incoming)
                if best is None or rank < best[0]:
                    best = (rank, trial, gain)
        total_trials += step_trials
        if best is None:
            break
        (_, _, group, incoming), trial, gain = best
        for slot, row in zip(group, incoming, strict=True):
            changes.append({"slot": slot, "outgoing": current[slot], "incoming": row,
                            "group_size": len(group), "gain_before_group": current_gain, "gain_after_group": gain})
            untouched.remove(current[slot])
            available.remove(row)
        current, current_gain = trial, gain
    actual = [(record["outgoing"], record["incoming"]) for record in changes]
    if current != apply_changes(original, actual, evaluator.positions, dependencies):
        raise RuntimeError("D revision failed final acquisition validation")
    return {"batch": list(current), "gain_before": gain_before, "gain_after": evaluator(current),
            "changes": changes, "actual_swaps": len(changes), "complete_trial_count": total_trials,
            "original_overlap_fraction": len(untouched) / BATCH_SIZE,
            "dependencies": dependency_status(current, dependencies), "no_swap": not changes}
