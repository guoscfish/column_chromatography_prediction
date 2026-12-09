"""Screen feature-only B32 replacements; leave all newly added labels unopened."""

from __future__ import annotations

from io import BytesIO
import argparse
from pathlib import Path
from itertools import product
import json
import sys
from tempfile import TemporaryDirectory
import time

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist

from physical_dev_bank import FROZEN, ROOT, SEEDS, SOURCE_DATA, STUDY, _partition, frozen_members, raw_inputs, require
from physical_response import archived_l333, archived_l525, features
from scientific_choice_audit import design_links
from src.qgeognn_al.artifacts import sha256_file
from src.qgeognn_al.active_learning_v2.protocol import RestrictedLabelStore, stable_hash
from src.qgeognn_al.active_learning_v2.runner import make_label_scrubbed_graphs, predict_outputs
from studies.active_learning.numerical_al_v2_20261127.audit_purellm import PHYSICAL_KEYS, strict_pairs
from studies.active_learning.numerical_al_v2_20261127.states import load_model
import torch
from studies.active_learning.numerical_al_v2_20261127.posterior import gradient_posterior_factors

sys.path.insert(0, str(FROZEN))
from ivr_substitutions import batch_reduction, marginal_scores
from l333_common import new_evidence

# These screen thresholds apply to a proposed pilot, with neither dev metrics nor U labels as inputs.
LIMITS = {"max_loss_percent": 1., "max_pair_loss_gap_percent": .10,
          "max_pair_latent_gain_gap_percent_points": .5, "max_representative_gain_loss_pp": 1.,
          "max_q50_rank_gap": .15, "low_variance_rank": .25, "control_min_variance_rank": .50,
          "max_sample_loading_step_ratio": 1.25, "min_already_observed_response_error_ml": 2.}


def difference_percentage(value, base):
    return float(100 * (value - base) / base)


def observe_candidates(seed, labeled, table, molecules, q50_l, acquired):
    """Bind a potential blind arm to actual already-observed matched contrasts."""
    if not molecules:
        return []
    l_frame = table.iloc[labeled].dropna(subset=list(PHYSICAL_KEYS))
    l_frame = l_frame.loc[l_frame.canonical_smiles.isin(molecules)]
    pairs = [(a, b) for axis, a, b in strict_pairs(l_frame) if axis == "V/ul"]
    if not pairs:
        return []
    recorded = sorted({row for group in pairs for level in group for row in level})
    ids = table.sample_id.iloc[recorded].tolist()
    store = RestrictedLabelStore(SOURCE_DATA, _partition(seed))
    if acquired:
        store.freeze_acquisitions(acquired)
        target = store.reveal(ids, "after_acquisition_fit")
    else:
        target = store.reveal(ids, "initial_fit")
    q50 = q50_l.loc[ids].to_numpy()
    position = {row: i for i, row in enumerate(recorded)}
    events = []
    for a, b in pairs:
        ai, bi = [position[j] for j in a], [position[j] for j in b]
        contrast = target[bi].mean(axis=0) - target[ai].mean(axis=0)
        estimate = q50[bi].mean(axis=0) - q50[ai].mean(axis=0)
        error = float(np.max(np.abs(contrast - estimate)))
        events.append({"seed": seed, "molecule": table.at[a[0], "canonical_smiles"],
                       "a_ids": "|".join(table.sample_id.iloc[a]), "b_ids": "|".join(table.sample_id.iloc[b]),
                       "L_only": True, "V1_observed_ml": float(contrast[0]), "V2_observed_ml": float(contrast[1]),
                       "V1_predicted_ml": float(estimate[0]), "V2_predicted_ml": float(estimate[1]),
                       "max_error_ml": error, "passes_error_gate": error >= LIMITS["min_already_observed_response_error_ml"]})
    return events


def q50_from_checkpoint(path, indices, expected_state_hash, inputs, canonical_ids):
    source, graph_cache = inputs
    require(sha256_file(path) == expected_state_hash["checkpoint_sha256"], "forward checkpoint digest")
    model = load_model(path, expected_state_hash["checkpoint_state_hash"])
    preprocessing = torch.load(path, map_location="cpu", weights_only=False)["preprocessing"]
    a_graph, b_graph = make_label_scrubbed_graphs(source.iloc[indices], graph_cache, preprocessing["scaler"])
    prediction, order = predict_outputs(model, a_graph, b_graph, np.arange(len(indices)))
    require(np.array_equal(order, np.arange(len(indices))), "frozen q50 row order")
    return pd.DataFrame(prediction[:, (1, 4)], index=canonical_ids[indices])


def l525_history(seed, v3, table, l_ids, u_ids, members):
    early = ROOT / "studies/active_learning/numerical_al_v2_20261127/receipts/a100_stage_a/full"
    disclosed = []
    l0 = np.load(BytesIO(members[seed, "labeled_indices.npy"]), allow_pickle=False)
    u0 = np.load(BytesIO(members[seed, "unlabeled_indices.npy"]), allow_pickle=False)
    current_l = table.sample_id.iloc[l0].tolist()
    current_u = table.sample_id.iloc[u0].tolist()
    for r in range(6):
        if r <= 2:
            path = early / f"windows/gradient_ivr32-{seed}/round_{r:02d}/round_receipt.json"
            record = json.loads(path.read_text())
            audit = json.loads((early / "local_response/local_response_audit.json").read_text())
            require(sha256_file(path) == audit["verified_window_round_receipts"][f"gradient_ivr32-{seed}"][r],
                    "early actual selection receipt")
        else:
            base = v3 / f"round_{r:02d}"
            record = json.loads((base / "selection_receipt.json").read_text())
            require(sha256_file(base / "fit_receipt.json") == record["fit_receipt_sha256"]
                    and stable_hash(current_l) == record["labeled_ids_hash"]
                    and stable_hash(current_u) == record["pool_ids_hash"], "historical state order")
        ids = record["outgoing_ids"]
        require(record["seed"] == seed and record["active_labels"] == 333 + r * 32
                and record["test_truth_access_count"] == 0 and len(ids) == len(set(ids)) == 32
                and set(ids).issubset(current_u), "actual historical B32")
        disclosed.extend(ids)
        current_l.extend(ids)
        used = set(ids)
        current_u = [sid for sid in current_u if sid not in used]
    require(current_l == l_ids and current_u == u_ids, "six authorized selections must reproduce ordered L525 and U")
    return disclosed


def main():
    start = time.perf_counter()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--budget", type=int, choices=(333, 525), default=333)
    parser.add_argument("--l525-packet", type=Path)
    parser.add_argument("--v3-extract", type=Path)
    args = parser.parse_args()
    if args.budget == 525 and not (args.l525_packet and args.v3_extract):
        parser.error("L525 requires --l525-packet and --v3-extract")
    output = STUDY / "results"
    suffix = "_l525" if args.budget == 525 else ""
    dtype = {"candidate_id": str, "anchor_id": str}
    links = pd.read_csv(output / "physical_L333_anchored_contrast_support.csv", dtype=dtype)
    b32 = pd.read_csv(FROZEN / "l333_selected_rows.csv").query('method == "gradient_ivr32"')
    members = frozen_members()
    table = features()
    results, denominator, designs, observed, states = [], [], [], [], []
    torch.set_num_threads(2)
    inputs = raw_inputs()
    for seed in SEEDS:
        if args.budget == 333:
            bank, (labeled, pool), fit, bank_hash = archived_l333(seed, members)
        else:
            bank, (labeled, pool), fit, bank_hash = archived_l525(seed, args.l525_packet)
        ids = table.sample_id.to_numpy()
        l_ids, u_ids = ids[labeled].tolist(), ids[pool].tolist()
        require(stable_hash(l_ids) == fit["labeled_ids_hash"] and stable_hash(u_ids) == fit["pool_ids_hash"],
                "L/U order")
        if args.budget == 333:
            early_path = (ROOT / "studies/active_learning/numerical_al_v2_20261127/receipts/a100_stage_a/full"
                          / f"windows/gradient_ivr32-{seed}/round_00/round_receipt.json")
            early = json.loads(early_path.read_text())
            frozen = b32.loc[b32.seed.eq(seed)].sort_values("selection_order").sample_id.tolist()
            require(early["outgoing_ids"] == frozen
                    and early["fit"]["checkpoint_sha256"] == fit["fit"]["checkpoint_sha256"]
                    and early["test_truth_access_count"] == 0, "archived L333 B32")
            latent = np.load(BytesIO(frozen_members_latent(seed)), allow_pickle=False)
            q50_u = new_evidence(seed, fit["fit"]["checkpoint_sha256"], l_ids, u_ids)[1][["V1_q50", "V2_q50"]]
        else:
            v3 = args.v3_extract / f"trajectories_a100/rounds/gradient_ivr32-{seed}"
            state = v3 / "round_06"
            selection = json.loads((state / "selection_receipt.json").read_text())
            frozen = selection["outgoing_ids"]
            latent_file = state / "latent.npy"
            v3_path = state / "fit_receipt.json"
            v3_fit = json.loads(v3_path.read_text())
            require(sha256_file(v3_path) == selection["fit_receipt_sha256"]
                    and selection["test_truth_access_count"] == 0
                    and sha256_file(latent_file) == v3_fit["files"][latent_file.name]
                    and v3_fit["fit"]["checkpoint_sha256"] == fit["fit"]["checkpoint_sha256"]
                    and v3_fit["labeled_ids_hash"] == fit["labeled_ids_hash"]
                    and v3_fit["pool_ids_hash"] == fit["pool_ids_hash"], "L525 state, latent and B32")
            latent = np.load(latent_file, allow_pickle=False)
            checkpoint = args.l525_packet / f"seed_{seed}/numerical/best.pt"
            q50_all = q50_from_checkpoint(checkpoint, np.r_[labeled, pool], fit["fit"], inputs, ids)
            q50_u = q50_all.loc[u_ids]
        require(len(frozen) == len(set(frozen)) == 32 and set(frozen).issubset(u_ids), "actual B32")
        states.append({"seed": seed, "checkpoint_sha256": fit["fit"]["checkpoint_sha256"],
                       "bank_sha256": bank_hash, "ordered_L_sha256": fit["labeled_ids_hash"],
                       "ordered_U_sha256": fit["pool_ids_hash"], "B0_ordered_sha256": stable_hash(frozen)})
        u_pos = {sample: i for i, sample in enumerate(u_ids)}
        numerical = np.asarray([u_pos[sample] for sample in frozen])
        posterior_all = gradient_posterior_factors(bank, bank[:len(labeled)], prior_precision=1.,
                                                    observation_noise=np.eye(2))
        if args.budget == 525:
            links = design_links(table, labeled, pool, posterior_all).assign(seed=seed)
        posterior = posterior_all[len(labeled):]
        flat = posterior.reshape(-1, posterior.shape[-1])
        moment = flat.T @ flat / len(flat)
        base = batch_reduction(posterior, moment, numerical)
        require(len(latent) == len(labeled) + len(pool), "malformed latent matrix")
        q50 = q50_u.rank(pct=True).to_numpy()
        strata = links.loc[links.seed.eq(seed) & links.axis.eq("V/ul") & ~links.candidate_id.isin(frozen)]
        candidates = strata.groupby("candidate_id").agg(
            molecule=("molecule", "first"), lowest_contrast_rank=("contrast_variance_percentile", "min"),
            anchors=("anchor_id", lambda ids: "|".join(sorted(set(ids))))
        )
        by_id = table.set_index("sample_id")
        candidates["minimum_step_ul"] = [min(abs(by_id.at[sid, "V/ul"] - by_id.at[a, "V/ul"])
                                               for a in anchors.split("|"))
                                           for sid, anchors in candidates.anchors.items()]
        low = candidates.loc[candidates.lowest_contrast_rank.le(LIMITS["low_variance_rank"])]
        moderate = candidates.loc[candidates.lowest_contrast_rank.ge(LIMITS["control_min_variance_rank"])]
        common_candidates = sorted(set(low.index) | set(moderate.index))
        id_to_local = {sid: i for i, sid in enumerate(common_candidates)}
        indices = np.asarray([u_pos[sid] for sid in common_candidates], dtype=int)
        u_latent = latent[len(labeled):]
        prior_distance = cdist(u_latent, latent[:len(labeled)], metric="sqeuclidean").min(axis=1)
        chosen_distance = cdist(u_latent, u_latent[numerical], metric="sqeuclidean")
        incoming_distances = cdist(u_latent, u_latent[indices], metric="sqeuclidean")
        numerical_coverage = 100 * (1 - np.minimum(prior_distance, chosen_distance.min(axis=1)).mean()
                                    / prior_distance.mean())
        risk_and_coverage_feasible = 0
        same_molecule_feasible = 0
        for removed, outgoing in enumerate(frozen):
            retained = np.delete(numerical, removed)
            kept_gain = batch_reduction(posterior, moment, retained)
            scores = marginal_scores(posterior, moment, retained, indices) + kept_gain
            costs = -100 * (scores - base) / base
            nearest = np.minimum(prior_distance, np.delete(chosen_distance, removed, axis=1).min(axis=1))
            coverage = 100 * (1 - np.minimum(nearest[:, None], incoming_distances).mean(axis=0)
                              / prior_distance.mean())
            eligible = (costs <= LIMITS["max_loss_percent"]) & (
                coverage >= numerical_coverage - LIMITS["max_representative_gain_loss_pp"])
            for blind_id, ordinary_id in product(low.index, moderate.index):
                b, c = id_to_local[blind_id], id_to_local[ordinary_id]
                if not (eligible[b] and eligible[c]):
                    continue
                cost_gap = abs(costs[b] - costs[c])
                coverage_gap = abs(coverage[b] - coverage[c])
                q50_gap = np.abs(q50[indices[b]] - q50[indices[c]]).max()
                if (cost_gap > LIMITS["max_pair_loss_gap_percent"]
                        or coverage_gap > LIMITS["max_pair_latent_gain_gap_percent_points"]
                        or q50_gap > LIMITS["max_q50_rank_gap"]):
                    continue
                risk_and_coverage_feasible += 1
                same_molecule = low.at[blind_id, "molecule"] == moderate.at[ordinary_id, "molecule"]
                same_molecule_feasible += int(same_molecule)
                steps = [low.at[blind_id, "minimum_step_ul"], moderate.at[ordinary_id, "minimum_step_ul"]]
                step_ratio = max(steps) / min(steps)
                results.append({
                    "seed": seed, "outgoing_id": outgoing, "blind_candidate_id": blind_id,
                    "ordinary_candidate_id": ordinary_id, "blind_molecule": low.at[blind_id, "molecule"],
                    "ordinary_molecule": moderate.at[ordinary_id, "molecule"], "same_molecule": same_molecule,
                    "blind_anchor_ids": low.at[blind_id, "anchors"],
                    "ordinary_anchor_ids": moderate.at[ordinary_id, "anchors"],
                    "blind_min_variance_percentile": low.at[blind_id, "lowest_contrast_rank"],
                    "ordinary_min_variance_percentile": moderate.at[ordinary_id, "lowest_contrast_rank"],
                    "blind_loss_pct": costs[b], "ordinary_loss_pct": costs[c], "loss_gap_pct": cost_gap,
                    "base_latent_mean_coverage_gain_pct": numerical_coverage,
                    "blind_latent_mean_coverage_gain_pct": coverage[b],
                    "ordinary_latent_mean_coverage_gain_pct": coverage[c], "coverage_gap_pct": coverage_gap,
                    "minimum_step_ratio": step_ratio, "q50_rank_gap": q50_gap, "checkpoint_sha256": fit["fit"]["checkpoint_sha256"],
                    "baseline_b32_ids_sha256": stable_hash(frozen), "reference": "Current-U covariates only",
                    "candidate_truth_accessed": False, "counterfactual_fit_status": "NOT_RUN",
                })
        rows = [row for row in results if row["seed"] == seed and row["same_molecule"]
                and row["minimum_step_ratio"] <= LIMITS["max_sample_loading_step_ratio"]]
        molecules = {row["blind_molecule"] for row in rows}
        if args.budget == 333 and molecules:
            with TemporaryDirectory() as temp:
                checkpoint = Path(temp) / "best.pt"
                checkpoint.write_bytes(members[seed, "model/best.pt"])
                q50_l = q50_from_checkpoint(checkpoint, labeled, fit["fit"], inputs, ids)
            acquired = []
        elif args.budget == 525 and molecules:
            q50_l = q50_all.loc[l_ids]
            acquired = l525_history(seed, v3, table, l_ids, u_ids, members)
        else:
            q50_l, acquired = None, []
        evidence = observe_candidates(seed, labeled, table, molecules, q50_l, acquired)
        observed.extend(evidence)
        supported = {item["molecule"] for item in evidence if item["passes_error_gate"]}
        qualified = [row for row in rows if row["blind_molecule"] in supported]
        denominator.append({"seed": seed, "low_proxy_candidate_count": len(low),
                            "ordinary_candidate_count": len(moderate),
                            "comparisons_screened": len(low) * len(moderate) * 32,
                            "geometric_matches": risk_and_coverage_feasible,
                            "same_molecule_matches": same_molecule_feasible,
                            "same_molecule_and_step_matches": len(rows),
                            "matches_with_same_molecule_prior_L_error": len(qualified)})
        if qualified:
            rows = qualified
            best = min(rows, key=lambda row: (row["loss_gap_pct"], row["coverage_gap_pct"],
                                              row["blind_candidate_id"], row["ordinary_candidate_id"]))
            j = frozen.index(best["outgoing_id"])
            for arm, replacement in (("B0", None), ("B1", "blind_candidate_id"), ("B2", "ordinary_candidate_id")):
                chosen = frozen.copy()
                if replacement:
                    chosen[j] = best[replacement]
                require(len(set(chosen)) == 32 and set(chosen).issubset(u_ids), f"{seed} {arm}: legal B32")
                designs.append({"seed": seed, "arm": arm, "ordered_B32": json.dumps(chosen),
                                "ordered_B32_sha256": stable_hash(chosen),
                                "checkpoint_sha256": best["checkpoint_sha256"],
                                "L_order_sha256": fit["labeled_ids_hash"], "U_order_sha256": fit["pool_ids_hash"],
                                "status": "DESIGN_ONLY_SAME_MOLECULE_L_EVIDENCE_IN_DIFFERENT_CONTEXT_POSSIBLE"})
    pd.DataFrame(denominator).to_csv(output / f"physical_pilot_screen_denominator{suffix}.csv", index=False)
    if observed:
        pd.DataFrame(observed).to_csv(output / f"physical_pilot_prior_L_evidence{suffix}.csv", index=False)
    if results:
        pd.DataFrame(results).to_csv(output / f"physical_pilot_matched_candidates{suffix}.csv", index=False)
    if designs:
        pd.DataFrame(designs).to_csv(output / f"physical_pilot_batch_designs{suffix}.csv", index=False)
    (output / f"physical_pilot_screen_receipt{suffix}.json").write_text(json.dumps({
        "budget": args.budget, "states": states, "limits": LIMITS, "wall_seconds": time.perf_counter() - start, "dev_responses_accessed": 0,
        "candidate_responses_accessed": 0, "already_observed_pair_events": len(observed), "new_fits": 0, "new_api_calls": 0,
        "designs": len(designs),
    }, indent=2) + "\n")


def frozen_members_latent(seed):
    import tarfile
    from hashlib import sha256
    name = f"rounds/fixed_chemical32-{seed}/round_00/latent.npy"
    with tarfile.open(FROZEN / "l333_frozen_inputs.tar.gz") as archive:
        raw = archive.extractfile(name).read()
    manifest = json.loads((FROZEN / "l333_frozen_inputs_manifest.json").read_text())
    require(sha256(raw).hexdigest() == manifest["members"][name]["sha256"], "frozen latent integrity")
    return raw


if __name__ == "__main__":
    main()
