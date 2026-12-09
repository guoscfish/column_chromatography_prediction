"""Build the bounded Task E menu from legal preselection arrays alone."""
from __future__ import annotations

import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.linalg import cho_factor, cho_solve

from src.qgeognn_al.active_learning_v2.coverage import coreset_tp_select
from src.qgeognn_al.active_learning_v2.protocol import stable_hash
from ..numerical_al_v2_20261127 import posterior
from ..numerical_al_v2_20261127.audit_purellm import PHYSICAL_KEYS, geometry_pairs, strict_pairs
from ..numerical_al_v2_20261127.numerical_selectors import population_qbc
from ..numerical_al_v4_method_improvement_20261202.fusion import build_fusion_geometry, select_from_fusion_geometry
from ..numerical_al_v4_method_improvement_20261202.ivr import select_gradient_ivr
from ..numerical_al_v4_method_improvement_20261202.residuals import grouped_ridge_oof, noise_models
from .ensemble import select_committee

PROTOCOL = Path(__file__).with_name("TASK_E_MENU_PROTOCOL.json")
CONFIG = json.loads(PROTOCOL.read_text())
N = CONFIG["batch_size"]


def _endpoint_iv(bank, n, weights):
    return posterior.gradient_ivr(
        bank[n:], bank[:n], bank[n:], N, prior_precision=1,
        observation_noise=np.eye(2), risk_weights=weights,
    )["selected_candidate_positions"]


def _strict_batch(public, labeled, pool, axis, fallback_scores):
    # The original strict helper requires identical recorded context except the requested axis.
    ordered = np.r_[labeled, pool]
    local = public.iloc[ordered][list(PHYSICAL_KEYS)].reset_index(drop=True).dropna()
    n, count = len(labeled), len(pool)
    incidence = np.zeros(count, dtype=np.int64)
    pairs = []
    for observed_axis, left, right in strict_pairs(local):
        if observed_axis != axis:
            continue
        for i in left:
            for j in right:
                if i >= n and j >= n:
                    pairs.append((i - n, j - n))
                elif i >= n:
                    incidence[i - n] += 1
                elif j >= n:
                    incidence[j - n] += 1
    neighbor = [set() for _ in pool]
    for i, j in pairs:
        neighbor[i].add(j)
        neighbor[j].add(i)
    chosen = []
    available = np.ones(count, dtype=bool)
    current = incidence.copy()
    for _ in range(N):
        candidates = np.flatnonzero(available)
        order = np.lexsort((candidates, -fallback_scores[candidates], -current[candidates]))
        winner = int(candidates[order[0]])
        chosen.append(winner)
        if neighbor[winner]:
            current[list(neighbor[winner])] += 1
        available[winner] = False
    selected = set(chosen)
    return chosen, {"with_labeled_pairs": int(incidence[chosen].sum()),
                    "inside_batch_pairs": sum(i in selected and j in selected for i, j in pairs),
                    "available_u_u_pairs": len(pairs), "available_l_u_pairs": int(incidence.sum())}


def _risk_function(bank, n_labeled):
    candidate = posterior.gradient_posterior_factors(
        bank[n_labeled:], bank[:n_labeled], prior_precision=1, observation_noise=np.eye(2),
    )
    flat = candidate.reshape(-1, candidate.shape[-1])
    moment = flat.T @ flat / len(flat)
    weighted = candidate @ moment

    def gain(positions):
        block = candidate[positions].reshape(-1, candidate.shape[-1])
        projected = weighted[positions].reshape(block.shape)
        factor = cho_factor(np.eye(len(block)) + block @ block.T, lower=True)
        return float(np.trace(cho_solve(factor, projected @ block.T)))

    return gain, float(np.trace(moment))


def _nearest_gain(distances, n_labeled, positions):
    pool_distances = distances[n_labeled:]
    before = pool_distances[:, :n_labeled].min(axis=1)
    after = np.minimum(before, pool_distances[:, n_labeled + np.asarray(positions)].min(axis=1))
    return {"mean": float((before.mean() - after.mean()) / max(float(before.mean()), 1e-30)),
            "max": float((before.max() - after.max()) / max(float(before.max()), 1e-30))}


def _summary(values):
    return np.quantile(np.asarray(values), [0.1, 0.5, 0.9], axis=0).tolist()


def build_menu(*, bank, latent, public, labeled, pool, observed_labeled_truth,
               predictions, scales, seed, archived_a0_ids=None):
    started = perf_counter()
    labeled, pool = np.asarray(labeled), np.asarray(pool)
    bank = np.asarray(bank, dtype=np.float64)
    latent = np.asarray(latent, dtype=np.float64)
    scales = np.asarray(scales, dtype=np.float64)
    n = len(labeled)
    if (bank.shape != (n + len(pool), 2, 512) or latent.shape != (n + len(pool), 128)
        or predictions.shape != (3, len(pool), 6) or np.asarray(observed_labeled_truth).shape != (n, 2)
        or len(np.unique(np.r_[labeled, pool])) != n + len(pool) or pool.max() >= len(public)):
        raise ValueError("Task E requires aligned source q50/latent/current L and nested K3 banks")
    rng = np.random.default_rng(seed + n * 59 + CONFIG["random_offset"])
    a0 = select_gradient_ivr(bank, labeled, pool)
    original = a0["selected_candidate_positions"]
    if archived_a0_ids is not None and public.iloc[pool[original]].sample_id.tolist() != archived_a0_ids:
        raise RuntimeError("Archived Current-U ordered selection differs")
    gain, risk = _risk_function(bank, n)
    a0_gain = gain(original)
    if not np.isclose(a0_gain, a0["audit"]["initial_risk"] - a0["audit"]["final_risk"], atol=1e-9, rtol=1e-8):
        raise RuntimeError("Independent 64-dimensional update does not reproduce full A0 objective")

    geometry = build_fusion_geometry(public, latent, labeled, pool)
    scales = scales[None, :]
    groups = public.iloc[labeled].canonical_smiles.to_numpy()
    residuals = grouped_ridge_oof(latent[:n], observed_labeled_truth / scales, groups,
                                  folds=CONFIG["ridge_folds"], seed=seed, penalty=CONFIG["ridge_penalty"])
    noise, noise_audit = noise_models(residuals["normalized_residuals"], molecule_groups=groups)
    residual = select_gradient_ivr(bank, labeled, pool, observation_noise=noise["R3"])
    hybrid = select_committee("hybrid", predictions, scales.ravel(), latent=latent, labeled_count=n)
    ensemble = select_committee("ensemble_ivr", predictions, scales.ravel())
    ensemble_bank = posterior.ensemble_factors(predictions[..., [1, 4]] / scales)
    # Ensemble is already a conditional predictive factor model. Do not condition on L a second time.
    ensemble_padded = np.zeros((n + len(pool), 2, ensemble_bank.shape[-1]))
    ensemble_padded[n:] = ensemble_bank
    e_gain, e_risk = _risk_function(ensemble_padded, n)
    qbc = population_qbc(predictions, scales.ravel())
    scores = a0["initial_scores"]
    menu, skipped = {}, []
    seen = set()

    def admit(name, selected, detail=None):
        positions = np.asarray(selected, dtype=int)
        if positions.shape != (N,) or len(np.unique(positions)) != N or np.any((positions < 0) | (positions >= len(pool))):
            raise ValueError(f"Invalid menu positions for {name}")
        unordered = frozenset(positions.tolist())
        if unordered in seen:
            skipped.append({"arm": name, "identical_to": next(k for k, v in menu.items()
                           if frozenset(v["positions"]) == unordered)})
            return False
        seen.add(unordered)
        coordinates = pool[positions]
        ids = public.iloc[coordinates].sample_id.tolist()
        menu[name] = {
            "positions": positions.tolist(), "canonical_indices": coordinates.tolist(), "ids": ids,
            "ordered_ids_sha256": stable_hash(ids), "set_sha256": stable_hash(sorted(ids)),
            "full_current_u_gain": gain(positions), "initial_current_u_risk": risk,
            "ensemble_relative_gain": e_gain(positions) / max(e_risk, 1e-30),
            "qbc_mean": float(qbc[positions].mean()), "qbc_q10_q50_q90": _summary(qbc[positions]),
            "main_q50_endpoint_quantiles_ml": _summary(predictions[0, positions][:, [1, 4]]),
            "latent_coverage_gain": _nearest_gain(geometry.latent_distances, n, positions),
            "chemical_coverage_gain": _nearest_gain(geometry.chemical_distances, n, positions),
            "one_factor_pairs": geometry_pairs(public, labeled, coordinates), "design": detail or {},
        }
        return True

    admit("current_ivr", original)
    admit("hybrid_k3", hybrid["selected_candidate_positions"])
    admit("core_set", coreset_tp_select(latent[n:], latent[:n], N))
    admit("residual_iv_working_r3", residual["selected_candidate_positions"],
          {"source": "molecule-grouped L-only ridge head on full-L encoder, proxy only"})
    admit("random", rng.choice(len(pool), size=N, replace=False))
    for axis in CONFIG["strict_axes"]:
        values, audit = _strict_batch(public, labeled, pool, axis, scores)
        admit("strict_ea" if axis == "EA_fraction" else "strict_sample_volume", values, audit)

    candidates = np.argsort(-scores, kind="stable")[:min(256, len(pool))]
    replacements = np.setdiff1d(candidates, original)
    variations = []
    for iteration in range(CONFIG["perturbation_trials"]):
        change = 1 + (iteration % 4)
        proposed = np.asarray(original).copy()
        slots = rng.choice(N, size=change, replace=False)
        proposed[slots] = rng.choice(replacements, size=change, replace=False)
        value = gain(proposed)
        variations.append((value, proposed, change))
    variations.sort(key=lambda row: -row[0])
    for value, positions, change in variations:
        if admit("high_ivr_random_perturbation", positions, {"replaced": change, "a0_gain_ratio": value / a0_gain}):
            break
    for name, distance in (("value_matched_latent", geometry.latent_distances),
                           ("value_matched_chemical", geometry.chemical_distances)):
        viable = [row for row in variations if row[0] >= CONFIG["near_iv_ratio_floor"] * a0_gain
                  and frozenset(row[1].tolist()) not in seen]
        threshold = CONFIG["near_iv_ratio_floor"]
        if not viable:
            threshold = CONFIG["near_iv_ratio_fallback_floor"]
            viable = [row for row in variations if row[0] >= threshold * a0_gain
                      and frozenset(row[1].tolist()) not in seen]
        if viable:
            value, positions, change = max(viable, key=lambda row: _nearest_gain(distance, n, row[1])["mean"])
            admit(name, positions, {"replaced": change, "a0_gain_ratio": value / a0_gain, "ratio_floor": threshold})
        else:
            skipped.append({"arm": name, "reason": "no qualifying candidate in frozen perturbation menu"})

    admit("endpoint_v1_ivr", _endpoint_iv(bank, n, (1., 0.)))
    admit("endpoint_v2_ivr", _endpoint_iv(bank, n, (0., 1.)))
    # A duplicated or unsupported mechanism remains in the audit. The menu stays distinct.
    if len(menu) < CONFIG["menu_size"]:
        candidates = (
            ("ensemble_ivr_k3", ensemble["selected_candidate_positions"]),
            ("chemical_core_set", select_from_fusion_geometry(geometry, N, alpha=0).selected_pool_positions),
        )
        for name, positions in candidates:
            if len(menu) < CONFIG["menu_size"]:
                admit(name, positions, {"reason": "frozen substitution for skipped test"})
    for attempt in range(16):
        if len(menu) == CONFIG["menu_size"]:
            break
        admit(f"random_fill_{attempt:02d}", rng.choice(len(pool), N, replace=False),
              {"reason": "frozen substitution for skipped test"})
    if len(menu) != CONFIG["menu_size"]:
        raise RuntimeError("Failed to freeze the twelve distinct candidate sets")
    return menu, {"label_access_scope": "revealed current L only",
                  "residual_proxy": {**residuals["audit"], **noise_audit, "matrix_R3": noise["R3"].tolist()},
                  "committee": {k: ensemble["audit"]["factor_diagnostics"][k] for k in ("numerical_rank", "effective_rank")},
                  "skipped_or_duplicated_designs": skipped, "geometry_seconds": geometry.latent_wall_seconds + geometry.chemical_wall_seconds,
                  "menu_wall_seconds": perf_counter() - started}
