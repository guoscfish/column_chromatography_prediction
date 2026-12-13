"""Outcome-free block IVR on independent molecule kernels."""
from collections import defaultdict
from hashlib import sha256

import numpy as np


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def covariance(x, length):
    x = np.asarray(x, dtype=np.float64)
    if length is None:
        return np.ones((len(x), len(x)))
    return np.exp(-np.abs(x[:, None] - x[None, :]) / length)


def posterior(k, obs, reference):
    cross = k[np.ix_(reference, obs)]
    observed = k[np.ix_(obs, obs)]
    return k[np.ix_(reference, reference)] - cross @ np.linalg.solve(
        observed + np.eye(len(obs)), cross.T)


def length_scale(x):
    levels = np.unique(np.asarray(x, dtype=np.float64))
    require(len(levels) >= 2 and np.all((levels >= 0) & (levels <= 1)), "invalid EA levels")
    left, right = np.triu_indices(len(levels), 1)
    return float(np.median(levels[right] - levels[left]))


def priority(ids, seed, budget, by_order):
    prefix = f"4g-kernel-v1|{seed}|{budget}|"
    if by_order:
        return np.arange(len(ids))
    return np.argsort(np.argsort([sha256((prefix + str(x)).encode()).hexdigest() for x in ids],
                                 kind="stable"))


def select(ids, mol, x, n_l, seed, arm, *, slots=None, batch_size=32, by_order=False):
    """IDs, molecule keys and x ordered as L followed by the original U."""
    require(arm in ("I", "E", "C") and (arm == "C") == (slots is not None), "arm mismatch")
    require(0 < n_l < len(ids) and len(set(ids)) == len(ids) == len(mol) == len(x),
            "invalid ordered support")
    x = np.asarray(x, dtype=np.float64)
    require(x.ndim == 1, "expected one EA value per row")
    ell = length_scale(x)
    length = None if arm == "I" else ell
    m = np.asarray(mol[n_l:])
    n = len(m)
    require(0 < batch_size <= n and (slots is None or len(slots) == batch_size), "batch size")
    tie = priority(ids[n_l:], seed, n_l, by_order)
    by_mol = defaultdict(list)
    for i, key in enumerate(mol):
        by_mol[key].append(i)
    values, selected, trace = np.empty(n), [], []
    allowed = np.ones(n, dtype=bool)
    blocks = {}

    def update(key):
        rows, k, known, ref, p, chosen = blocks[key]
        score = np.sum(p*p, axis=0) / ((1 + np.diag(p))*n)
        if arm == "I":
            t = len(known) + len(chosen)
            exact = len(rows) / (n*(t+1)*(t+2))
            require(np.max(np.abs(score-exact)) < 1e-13, "intercept formula drift")
        values[rows] = score

    for key, indices in by_mol.items():
        indices = np.asarray(indices)
        ref, known = np.flatnonzero(indices >= n_l), np.flatnonzero(indices < n_l)
        if not len(ref):
            continue
        rows = indices[ref] - n_l
        k = covariance(x[indices], length)
        blocks[key] = (rows, k, known, ref, posterior(k, known, ref), [])
        update(key)
    initial = sum(np.trace(g[4]) for g in blocks.values())/n
    for j in range(batch_size):
        feasible = allowed if slots is None else allowed & (m == slots[j])
        require(feasible.any(), "no row for slot")
        top = values[feasible].max()
        ties = np.flatnonzero(feasible & (values >= top - 1e-13))
        i = int(ties[tie[ties].argmin()])
        key = m[i]
        rows, _, _, ref, p, chosen = blocks[key]
        local = int(np.flatnonzero(rows == i)[0])
        chosen.append(int(ref[local]))
        gain = float(values[i])
        trace.append(dict(slot=j, position=i, ties=len(ties), gain=gain))
        selected.append(i)
        allowed[i] = False
        p -= np.outer(p[:, local], p[:, local])/(1.0 + p[local, local])
        update(key)
    final = 0.
    for rows, k, known, ref, p, chosen in blocks.values():
        direct = posterior(k, np.r_[known, np.asarray(chosen, dtype=int)], ref)
        require(np.max(np.abs(direct-p)) < 1e-11, "block posterior drift")
        final += np.trace(direct)/n
    require(abs((initial-final)-sum(r["gain"] for r in trace)) < 1e-11, "fixed risk drift")
    return dict(batch=selected, trace=trace, initial=float(initial), final=float(final), ell=length)
