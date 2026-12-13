"""Outcome-free, deterministic selection for a fixed ordered molecule list."""

from collections import Counter, defaultdict, deque
from math import isfinite


def require(test, message):
    if not test:
        raise ValueError(message)


def candidates(template, original_batches, molecules, conditions):
    require(len(conditions) == len(molecules), "candidate arrays disagree")
    batches = [tuple(batch) for batch in original_batches]
    require(len(batches) == 2 and tuple(template) in batches, "use the original S and N")
    for batch in batches:
        require(len(set(batch)) == len(batch) == 32 and
                all(type(i) is int and 0 <= i < len(molecules) for i in batch), "invalid ordered B32")
    keys = list(zip(molecules, conditions))
    forbidden = {keys[i] for batch in batches for i in batch}
    quotas = Counter(molecules[i] for i in template)
    valid = [i for i, key in enumerate(keys) if key[0] in quotas and key not in forbidden]
    distinct = Counter(key[0] for key in {keys[i] for i in valid})
    require(all(distinct[m] >= count for m, count in quotas.items()), "insufficient distinct alternative conditions")
    return valid


def choose(template, original_batches, molecules, conditions, gain):
    """Maximize conditional gain across all molecules with unfilled quotas."""
    available = candidates(template, original_batches, molecules, conditions)
    remaining = Counter(molecules[i] for i in template)
    per_molecule = defaultdict(deque)
    trace, picked = [], []
    previous = 0.0
    for _ in template:
        scores = [(float(gain((*picked, i))), i) for i in available]
        require(scores and all(isfinite(value) for value, _ in scores), "invalid IVR scores")
        current, winner = max(scores, key=lambda pair: (pair[0], -pair[1]))
        require(current >= previous - 1e-10, "negative IVR marginal gain")
        trace.append(dict(position=winner, candidates=len(available), gain=current, marginal=current - previous))
        picked.append(winner)
        mole = molecules[winner]
        remaining[mole] -= 1
        per_molecule[mole].append(winner)
        available = [i for i in available if remaining[molecules[i]] > 0 and
                     (molecules[i], conditions[i]) != (mole, conditions[winner])]
        previous = current
    batch = [per_molecule[molecules[i]].popleft() for i in template]
    require(len(set(batch)) == 32 and not any(remaining.values()), "quota mismatch")
    require([molecules[i] for i in batch] == [molecules[i] for i in template], "wrong molecular slot")
    return batch, trace
