"""Versioned geometry selectors and label-free reference kernels."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from src.qgeognn_al.active_learning_v2.lcmd import LCMDResult, _squared_distances
from src.qgeognn_al.active_learning_v2.sequential_acquisition import v2_hybrid_select_current


def lcmd_tp_v2(pool_features, train_features, batch_size):
    pool, train = (np.asarray(x, dtype=np.float64) for x in (pool_features, train_features))
    if (pool.ndim != 2 or train.ndim != 2 or pool.shape[1] != train.shape[1]
            or not len(train) or not 0 < batch_size <= len(pool)
            or not np.isfinite(pool).all() or not np.isfinite(train).all()):
        raise ValueError("finite, aligned pool and train features and legal batch size required")
    initial = _squared_distances(pool, train)
    closest = initial.argmin(axis=1)
    minimum = initial[np.arange(len(pool)), closest]
    initial_closest, initial_minimum = closest.copy(), minimum.copy()
    available = np.ones(len(pool), dtype=bool)
    selected, trace = [], []
    for step in range(batch_size):
        scores = np.bincount(closest[available], weights=minimum[available], minlength=len(train) + step)
        occupied = np.unique(closest[available])
        cluster = occupied[np.argmax(scores[occupied])]
        candidates = np.flatnonzero(available & (closest == cluster))
        point = candidates[np.argmax(minimum[candidates])]
        selected.append(point)
        trace.append({
            "selection_order": step, "pool_position": int(point), "selected_from_center": int(cluster),
            "largest_cluster_score": float(scores[cluster]),
            "nearest_center_sq_distance_before_selection": float(minimum[point]),
        })
        available[point] = False
        distance = _squared_distances(pool, pool[point:point + 1])[:, 0]
        improved = available & (distance < minimum)
        closest[improved] = len(train) + step
        minimum[improved] = distance[improved]
    return LCMDResult(np.asarray(selected), initial_closest, initial_minimum, tuple(trace))


def population_qbc(predictions, scales):
    """Historical marginal score convention, extended to any K >= 2."""
    outputs = np.asarray(predictions, dtype=np.float64)
    scales = np.asarray(scales, dtype=np.float64)
    if (outputs.ndim != 3 or outputs.shape[0] < 2 or not outputs.shape[1] or outputs.shape[-1] != 6
            or scales.shape != (2,) or np.any(scales <= 0)
            or not np.isfinite(scales).all() or not np.isfinite(outputs).all()):
        raise ValueError("expected finite K x N x 6 predictions, K >= 2, and two positive L0 scales")
    return np.linalg.norm(outputs[..., [1, 4]].std(axis=0) / scales, axis=1)


def hybrid_top25_v2(latent, predictions, n_labeled, scales, batch_size=32):
    """Preserve the frozen K=3 implementation and tie behavior."""
    if len(predictions) == 3:
        return v2_hybrid_select_current(latent, predictions, n_labeled, scales, batch_size)
    scores = population_qbc(predictions, scales)
    ranking = np.argsort(-scores, kind="stable")
    shortlist = ranking[:max(batch_size, int(np.ceil(len(scores) / 4)))]
    latent = np.asarray(latent)
    if len(latent) != len(scores) + n_labeled:
        raise ValueError("L/U prediction and latent rows are misaligned")
    from src.qgeognn_al.active_learning_v2.coverage import coreset_tp_select
    positions = coreset_tp_select(latent[n_labeled + shortlist], latent[:n_labeled], batch_size)
    return {"selected_pool_positions": shortlist[positions], "shortlist_pool_positions": shortlist,
            "uncertainty_ranking": ranking, "uncertainty_scores": scores}


def _unit_mean_distance(distance):
    mean = distance.mean()
    return distance / mean if mean > 0 else distance


def latent_distances(members: Sequence[np.ndarray]):
    """Fuse distances in each network's own coordinate system."""
    arrays = [np.asarray(x, dtype=np.float64) for x in members]
    if (not arrays or any(x.ndim != 2 or not len(x) or len(x) != len(arrays[0])
                          or not np.isfinite(x).all() for x in arrays)):
        raise ValueError("latent members must contain the same ordered finite rows")
    return sum(_unit_mean_distance(_squared_distances(x, x)) for x in arrays) / len(arrays)


def fixed_chemical_distances(frame, n_labeled):
    """Equal weighting of Tanimoto, descriptors, and observable conditions."""
    from rdkit import Chem, DataStructs
    from rdkit.Chem import Descriptors, rdFingerprintGenerator

    if not 0 < n_labeled < len(frame):
        raise ValueError("expected ordered L followed by U")
    smiles = frame["canonical_smiles"].astype(str)
    mols = {s: Chem.MolFromSmiles(s) for s in smiles.unique()}
    if any(mol is None for mol in mols.values()):
        raise ValueError("invalid canonical SMILES")
    generator = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    fingerprints = [generator.GetFingerprint(mols[s]) for s in mols]
    similarities = np.array([DataStructs.BulkTanimotoSimilarity(fp, fingerprints) for fp in fingerprints])
    lookup = {s: i for i, s in enumerate(mols)}
    positions = smiles.map(lookup).to_numpy()
    structural = 1 - similarities[np.ix_(positions, positions)]
    functions = (Descriptors.MolWt, Descriptors.MolLogP, Descriptors.TPSA,
                 Descriptors.NumHDonors, Descriptors.NumHAcceptors, Descriptors.NumRotatableBonds)
    descriptors = np.array([[fn(mols[s]) for fn in functions] for s in mols])[positions]
    ratio = frame["PE/EA"].str.split("/", expand=True).to_numpy(float)
    ea_fraction = ratio[:, 1] / ratio.sum(axis=1)
    conditions = np.column_stack((ea_fraction, frame[["V/ul", "Volume of loading solvent/ul"]].to_numpy(float)))
    if not np.isfinite(conditions).all():
        raise ValueError("fixed representation requires finite raw condition values")

    def numeric_distance(values):
        mean = values[:n_labeled].mean(axis=0)
        scale = values[:n_labeled].std(axis=0)
        normalized = (values - mean) / np.where(scale > 0, scale, 1)
        return _squared_distances(normalized, normalized)

    solvent = frame["loading solvent"].fillna("").astype(str).str.strip().str.casefold().to_numpy()
    solvent_mismatch = (solvent[:, None] != solvent).astype(float)
    condition_distance = (_unit_mean_distance(numeric_distance(conditions))
                          + _unit_mean_distance(solvent_mismatch)) / 2
    return (_unit_mean_distance(structural) + _unit_mean_distance(numeric_distance(descriptors))
            + _unit_mean_distance(condition_distance)) / 3


def joint_coverage_select(distances, n_labeled, batch_size, *, uncertainty=None):
    """Greedy k-center, or the frozen equal rank sum on the whole pool."""
    d = np.asarray(distances, dtype=np.float64)
    if (d.ndim != 2 or d.shape[0] != d.shape[1] or not 0 < n_labeled < len(d)
            or not 0 < batch_size <= len(d) - n_labeled or not np.isfinite(d).all()):
        raise ValueError("finite joint L/U distance matrix and legal batch required")
    nearest = d[n_labeled:, :n_labeled].min(axis=1)
    available = np.ones(len(nearest), dtype=bool)
    if uncertainty is not None:
        from scipy.stats import rankdata
        uncertainty = np.asarray(uncertainty, dtype=np.float64)
        if uncertainty.shape != nearest.shape or not np.isfinite(uncertainty).all():
            raise ValueError("uncertainty must align to U")
        uncertainty_rank = rankdata(uncertainty) / len(uncertainty)
    selected = []
    for _ in range(batch_size):
        positions = np.flatnonzero(available)
        score = nearest[positions]
        if uncertainty is not None:
            score = rankdata(score) / len(positions) + uncertainty_rank[positions]
        point = positions[np.argmax(score)]
        selected.append(point)
        available[point] = False
        nearest = np.minimum(nearest, d[n_labeled:, n_labeled + point])
    return np.asarray(selected)
