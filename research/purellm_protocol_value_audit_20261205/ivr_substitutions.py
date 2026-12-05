"""Evaluate every single PureLLM substitution into the frozen numerical IVR B32."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import subprocess

import numpy as np
import pandas as pd
from scipy.linalg import cho_factor, cho_solve
from scipy.stats import rankdata
from threadpoolctl import threadpool_limits

from l333_common import (
    CONDITION_NAMES, DEFAULT_FROZEN_ROOT, DEFAULT_STAGE_SCORES_ROOT, ROOT, SEEDS,
    load_l333, load_new_archive,
)
from ivr_rebuild_bank import DEFAULT_OUTPUT as DEFAULT_BANK_ROOT
from src.qgeognn_al.active_learning_v2.protocol import stable_hash
from src.qgeognn_al.artifacts import sha256_file
from studies.active_learning.numerical_al_v2_20261127.audit_purellm import PHYSICAL_KEYS
from studies.active_learning.numerical_al_v2_20261127.posterior import gradient_posterior_factors
from studies.active_learning.numerical_al_v4_method_improvement_20261202.fusion import build_fusion_geometry

HERE = Path(__file__).resolve().parent
OLD_ARCHIVE = "1dbbdee0a732fad48156d957805c6b8a115bc575"
OLD_RELATIVE = "reports/purellm_a7_final_20261130"
THRESHOLDS = (1, 2, 5, 10)
DISTRIBUTIONS = ("mean", "p95", "p99", "max")


def json_cell(data):
    return json.dumps(data, ensure_ascii=False, separators=(",", ":"))


def from_old_archive(name):
    return subprocess.run(
        ["git", "show", f"{OLD_ARCHIVE}:{OLD_RELATIVE}/{name}"],
        cwd=ROOT, check=True, capture_output=True,
    ).stdout


def source_choices(state):
    seed = state.seed
    relative = f"selections/seed_{seed}_accepted_rounds.jsonl"
    checksums = dict(line.split()[::-1] for line in from_old_archive("SHA256SUMS").decode().splitlines())
    old_raw = from_old_archive(relative)
    if sha256(old_raw).hexdigest() != checksums[relative]:
        raise RuntimeError(f"{seed}: old accepted choices SHA256 mismatch")
    old = json.loads(old_raw.splitlines()[0])
    if ([x["frozen_candidate_id"] for x in old["ordered_choices"]]
            != state.ids[state.pool[state.batches["purellm_old"]]].tolist()
            or old["provenance"]["previous_checkpoint_sha256"] != state.checkpoint_sha256):
        raise RuntimeError(f"{seed}: old accepted choices differ from bound L333 state")
    new_archive = load_new_archive()
    new_raw = new_archive[seed, "round_00/selection.json"]
    new = json.loads(new_raw)
    freeze = json.loads(new_archive[seed, "round_00/batch_freeze.json"])
    if (freeze["selection_file_sha256"] != sha256(new_raw).hexdigest()
            or freeze["batch_ids"] != state.ids[state.pool[state.batches["purellm_new"]]].tolist()
            or freeze["binding"]["checkpoint_sha256"] != state.checkpoint_sha256):
        raise RuntimeError(f"{seed}: new accepted choices differ from bound L333 state")
    return {
        "purellm_old": (old["ordered_choices"], old["selection_fields"], old["provenance"]["selection_sha256"]),
        "purellm_new": (new["choices"], new, freeze["selection_file_sha256"]),
    }


def nearest_profile(distances):
    return dict(zip(DISTRIBUTIONS, [distances.mean(), *np.quantile(distances, [0.95, 0.99]),
                                    distances.max()], strict=True))


def contrast_index(state):
    index = defaultdict(set)
    for axis, pairs in state.strict_pairs.items():
        for left, right in pairs:
            name = CONDITION_NAMES[axis]
            index[left].add((name, int(right)))
            index[right].add((name, int(left)))
    return index


def map_axis_levels(state, row, counterpart, axis):
    reverse = {name: field for field, name in CONDITION_NAMES.items()}
    varied = reverse[axis]
    source = state.data.iloc[row]
    reference = state.data.iloc[counterpart]
    if (pd.isna(source[varied]) or pd.isna(reference[varied]) or source[varied] == reference[varied]
            or any(pd.isna(source[key]) or source[key] != reference[key]
                   for key in PHYSICAL_KEYS if key != varied)):
        raise RuntimeError(f"{state.seed}: non-strict physical contrast in {axis}")
    return str(source[varied]), str(reference[varied])


def recorded_contrasts(state, index, row, labeled, retained, cached):
    counterparts = labeled | retained
    if row not in cached:
        cached[row] = {
            (axis, against): map_axis_levels(state, row, against, axis)
            for axis, against in index[row]
        }
    out = []
    for (axis, against), levels in sorted(cached[row].items()):
        if against in counterparts:
            out.append({
                "axis": axis, "counterpart_id": state.ids[against],
                "counterpart_role": "L333" if against in labeled else "retained_B31",
                "row_level": levels[0], "counterpart_level": levels[1],
            })
    return out


def batch_reduction(factors, moment, batch):
    chosen = factors[batch].reshape(-1, factors.shape[-1])
    eigenspace = cho_factor(np.eye(len(chosen)) + chosen @ chosen.T, lower=True)
    return float(np.trace(cho_solve(eigenspace, (chosen @ moment) @ chosen.T)))


def marginal_scores(factors, moment, retained, incoming):
    """Calculate simultaneous two-output updates conditional on the shared B31."""
    kept = factors[retained].reshape(-1, factors.shape[-1])
    block = factors[incoming]
    covariance = np.eye(factors.shape[-1]) - kept.T @ cho_solve(
        cho_factor(np.eye(len(kept)) + kept @ kept.T, lower=True), kept
    )
    conditioned = block @ covariance
    den = np.eye(2)[None] + conditioned @ block.swapaxes(-1, -2)
    num = (conditioned @ moment) @ conditioned.swapaxes(-1, -2)
    return np.trace(np.linalg.solve(den, num), axis1=-2, axis2=-1)


def risk_profile(state, pool_pos):
    values = state.predictions.iloc[pool_pos]
    return {field: float(values[field]) for field in ("V1_q50", "V2_q50")} | {
        f"{endpoint}_span_q90_q10": float(values[f"{endpoint}_q90"] - values[f"{endpoint}_q10"])
        for endpoint in ("V1", "V2")
    }


def pilot_screen(state, swaps, ids, distances, after_l, baseline_profiles, factors, moment,
                 numerical, baseline, labeled, contrasts):
    accepted_positions = set(state.batches["purellm_old"]) | set(state.batches["purellm_new"])
    other = np.asarray(sorted(set(range(len(ids))) - accepted_positions - set(numerical)))
    id_positions = dict(zip(ids, range(len(ids)), strict=True))
    seen_molecules = set(state.data.iloc[state.labeled].canonical_smiles)

    def match_controls(picked):
        result = {}
        outgoing = id_positions[picked["outgoing_id"]]
        kept = numerical[numerical != outgoing]
        kept_rows = set(state.pool[kept])
        retained_reduction = picked["retained_b31_risk_reduction"]
        cost_pcts = 100 * (baseline - retained_reduction - marginal_scores(factors, moment, kept, other)) / baseline
        contrast_against = labeled | kept_rows
        selected_contrasts = Counter(
            (pair["axis"], pair["counterpart_role"] == "L333")
            for pair in json.loads(picked["added_strict_contrasts"])
        )
        center_molecules = set(state.data.iloc[state.pool[kept]].canonical_smiles) | seen_molecules
        picked_new_molecule = picked["smiles"] not in center_molecules
        retained_distances = {
            kind: np.minimum(after_l[kind], values[:, kept].min(axis=1))
            for kind, values in distances.items()
        }
        order = np.lexsort((ids[other], np.abs(cost_pcts - picked["ivr_reduction_cost_pct"])))
        controls = set()
        for i in order:
            pos = other[i]
            global_row = int(state.pool[pos])
            molecule = state.data.iloc[global_row].canonical_smiles
            if cost_pcts[i] > 1 or (molecule not in center_molecules) != picked_new_molecule:
                continue
            observed = Counter((axis, against in labeled) for axis, against in contrasts[global_row]
                               if against in contrast_against)
            if not observed:
                comparator = "numeric_no_strict"
            elif observed == selected_contrasts:
                comparator = "numeric_strict_axis_match"
            else:
                continue
            if comparator in controls:
                continue
            deltas = {}
            for kind, values in distances.items():
                profile = nearest_profile(np.minimum(retained_distances[kind], values[:, pos]))
                deltas[kind] = {stat: value - baseline_profiles[kind][stat] for stat, value in profile.items()}
            if any(deltas[kind][stat] > tolerance for kind, tolerance in (("latent", 1e-8), ("chemical", 1e-10))
                   for stat in ("p95", "p99", "max")):
                continue
            result.update({
                f"{comparator}_incoming_id": ids[pos],
                f"{comparator}_ivr_reduction_cost_pct": float(cost_pcts[i]),
                f"{comparator}_abs_cost_gap_percentage_points": abs(cost_pcts[i] - picked["ivr_reduction_cost_pct"]),
                f"{comparator}_added_strict_contrasts": json_cell(
                    recorded_contrasts(state, contrasts, global_row, labeled, kept_rows, {})
                ),
                "incoming_molecule_new_to_L333_and_B31": picked_new_molecule,
                **{f"{comparator}_{kind}_{stat}_delta": value
                   for kind, profile in deltas.items() for stat, value in profile.items()},
            })
            controls.add(comparator)
            if len(controls) == 2:
                break
        return result

    rows = []
    alternatives = []
    for source in ("purellm_old", "purellm_new"):
        nominated = [row for row in swaps if row["source"] == source]
        eligible = sorted(
            (row for row in nominated if row["within_1pct"] and row["physical_tail_gate"]),
            key=lambda row: (row["ivr_reduction_cost_pct"], row["candidate_id"], row["outgoing_id"]),
        )
        result = {"seed": state.seed, "source": source, "eligible_pairs": len(eligible),
                  "eligible_candidates": len({row["candidate_id"] for row in eligible})}
        if not eligible:
            result["screen_result"] = "no_swap_at_1pct_with_verified_strict_and_tail_gate"
            rows.append(result)
            continue
        picked = eligible[0]
        selected_fields = (
            "candidate_id", "outgoing_id", "ivr_reduction_cost_pct", "absolute_ivr_reduction_cost",
            "net_strict_pairs", "added_strict_contrasts", "removed_strict_contrasts",
            "archived_candidate_reason", "candidate_level_reason_present", "archived_batch_reason",
            "V1_q50", "V2_q50", "V1_span_q90_q10", "V2_span_q90_q10",
            *(f"{kind}_{stat}_delta" for kind in distances for stat in DISTRIBUTIONS),
        )
        selected = {**result, **{field: picked[field] for field in selected_fields},
                    **match_controls(picked)}
        selected["screen_result"] = ("historical_candidate_reason_present"
                                     if picked["candidate_level_reason_present"]
                                     else "exploratory_batch_reason_only")
        rows.append(selected)
        strict_gap = "numeric_strict_axis_match_abs_cost_gap_percentage_points"
        if source == "purellm_old" and selected.get(strict_gap, np.inf) > 0.05:
            for alternative in eligible[1:]:
                if alternative["candidate_id"] == picked["candidate_id"]:
                    continue
                matches = match_controls(alternative)
                if matches.get(strict_gap, np.inf) <= 0.05:
                    alternatives.append({
                        **result, **{field: alternative[field] for field in selected_fields}, **matches,
                        "screen_result": "lowest_cost_with_strict_axis_comparator_within_0.05pp",
                    })
                    break
    return rows, alternatives


def evaluate(state, bank_root):
    seed = state.seed
    dirname = bank_root / f"seed_{seed}"
    path = dirname / "gradient_bank.npy"
    receipt = json.loads((dirname / "gradient_bank.receipt.json").read_text())
    expected = (state.checkpoint_sha256, state.checkpoint_state_hash,
                stable_hash(state.ids[state.labeled].tolist()), stable_hash(state.ids[state.pool].tolist()))
    if (sha256_file(path) != receipt["bank_sha256"] or expected != (
            receipt["checkpoint_sha256"], receipt["checkpoint_state_hash"],
            receipt["ordered_labeled_ids_sha256"], receipt["ordered_pool_ids_sha256"])
            or not np.array_equal(state.scale, [receipt["endpoint_scales"][x] for x in ("V1", "V2")])):
        raise RuntimeError(f"{seed}: IVR bank provenance mismatch")

    choices = source_choices(state)
    bank = np.load(path, allow_pickle=False)
    n = len(state.labeled)
    factors = gradient_posterior_factors(
        bank[n:], bank[:n], prior_precision=1, observation_noise=np.eye(2)
    )
    flattened = factors.reshape(-1, factors.shape[-1])
    moment = (flattened.T @ flattened) / len(flattened)
    numerical = state.batches["gradient_ivr32"]
    numerical_set = set(numerical)
    baseline = batch_reduction(factors, moment, numerical)
    initial = float(np.trace(moment))
    if not np.isclose(initial - baseline, receipt["reconstructed_frozen_final_risk"], rtol=1e-9, atol=1e-11):
        raise RuntimeError(f"{seed}: independent direct B32 risk does not reproduce frozen-order replay")
    latent = build_fusion_geometry(state.data, state.latent, state.labeled, state.pool)
    after_l = {
        "latent": latent.latent_distances[n:, :n].min(axis=1),
        "chemical": latent.chemical_distances[n:, :n].min(axis=1),
    }
    distances = {
        "latent": latent.latent_distances[n:, n:],
        "chemical": latent.chemical_distances[n:, n:],
    }
    baseline_profiles = {
        kind: nearest_profile(np.minimum(after_l[kind], values[:, numerical].min(axis=1)))
        for kind, values in distances.items()
    }
    ids = state.ids[state.pool]
    singleton_percentiles = 100 * rankdata(state.ivr_singleton_score) / len(state.pool)
    labeled = set(state.labeled)
    contrast_cache = {}
    contrasts = contrast_index(state)
    candidates = []
    swaps = []
    for source, (selection, strategy, digest) in choices.items():
        positions = state.batches[source]
        if len(selection) != len(positions):
            raise RuntimeError(f"{seed}/{source}: inconsistent accepted choice count")
        offered = {}
        for rank, (pos, choice) in enumerate(zip(positions, selection, strict=True), 1):
            reason = choice.get("reason")
            documented = bool(reason and reason != "No per-candidate purpose supplied.")
            row = state.data.iloc[state.pool[pos]]
            item = {
                "seed": seed, "source": source, "candidate_id": ids[pos], "accepted_rank": rank,
                "display_candidate_id": choice["candidate_id"], "candidate_level_reason_present": documented,
                "archived_candidate_reason": reason if documented else None,
                "archived_candidate_references": json_cell(choice.get("references", [])),
                "archived_candidate_hypothesis_id": choice.get("hypothesis_id"),
                "archived_batch_reason": strategy.get("batch_strategy"),
                "selection_sha256": digest,
                "already_in_frozen_ivr": pos in numerical_set,
                "archived_ivr_singleton_percentile": singleton_percentiles[pos],
                "smiles": row.canonical_smiles, "PE_EA": row["PE/EA"],
                "EA_fraction": row["EA_fraction"], "sample_volume_uL": row["V/ul"],
                "loading_solvent_volume_uL": row["Volume of loading solvent/ul"],
                "loading_solvent": row["loading solvent"], "flow_mL_per_min": row["Flow mL/min"],
            } | risk_profile(state, pos)
            candidates.append(item)
            if pos not in numerical_set:
                offered[pos] = item

        for index, outgoing in enumerate(numerical):
            keep = np.delete(numerical, index)
            kept_rows = set(state.pool[keep])
            retained_reduction = batch_reduction(factors, moment, keep)
            incoming = np.asarray(list(offered), dtype=int)
            marginal = marginal_scores(factors, moment, keep, incoming)
            reductions = retained_reduction + marginal
            leave_one_loss = baseline - retained_reduction
            lost = recorded_contrasts(state, contrasts, int(state.pool[outgoing]), labeled,
                                      kept_rows, contrast_cache)
            retained_distance = {
                kind: np.minimum(after_l[kind], values[:, keep].min(axis=1))
                for kind, values in distances.items()
            }
            for pos, gain, reduction in zip(incoming, marginal, reductions, strict=True):
                if (index == 0 and (pos == incoming[0] or pos == incoming[-1])) or index == 31:
                    direct = batch_reduction(factors, moment, np.r_[keep, pos])
                    if not np.isclose(direct, reduction, rtol=1e-10, atol=1e-11):
                        raise RuntimeError(f"{seed}/{source}: conditional exact-swap check failed")
                added = recorded_contrasts(state, contrasts, int(state.pool[pos]), labeled,
                                          kept_rows, contrast_cache)
                cost = baseline - reduction
                cost_pct = 100 * cost / baseline
                result = {
                    **offered[pos], "outgoing_id": ids[outgoing], "outgoing_ivr_rank": index + 1,
                    "bank_origin": receipt["origin"], "checkpoint_sha256": state.checkpoint_sha256,
                    "initial_risk": initial, "frozen_b32_final_risk": initial - baseline,
                    "frozen_b32_risk_reduction": baseline, "retained_b31_risk_reduction": retained_reduction,
                    "outgoing_conditional_loss": leave_one_loss, "incoming_conditional_gain": gain,
                    "swap_b32_final_risk": initial - reduction, "swap_b32_risk_reduction": reduction,
                    "absolute_ivr_reduction_cost": cost, "ivr_reduction_cost_pct": cost_pct,
                    "added_strict_pairs": len(added), "removed_strict_pairs": len(lost),
                    "net_strict_pairs": len(added) - len(lost),
                    "added_strict_contrasts": json_cell(added),
                    "removed_strict_contrasts": json_cell(lost),
                }
                for threshold in THRESHOLDS:
                    result[f"within_{threshold}pct"] = cost_pct <= threshold
                for kind, values in distances.items():
                    profile = nearest_profile(np.minimum(retained_distance[kind], values[:, pos]))
                    for stat, value in profile.items():
                        result[f"{kind}_{stat}_delta"] = value - baseline_profiles[kind][stat]
                result["latent_tail_nonworsening"] = all(
                    result[f"latent_{stat}_delta"] <= 1e-8 for stat in ("p95", "p99", "max")
                )
                result["chemical_tail_nonworsening"] = all(
                    result[f"chemical_{stat}_delta"] <= 1e-10 for stat in ("p95", "p99", "max")
                )
                result["physical_tail_gate"] = (
                    result["net_strict_pairs"] > 0 and result["latent_tail_nonworsening"]
                    and result["chemical_tail_nonworsening"]
                )
                swaps.append(result)
    pilot, alternatives = pilot_screen(state, swaps, ids, distances, after_l, baseline_profiles, factors,
                         moment, numerical, baseline, labeled, contrasts)
    return candidates, swaps, pilot, alternatives, {
        "seed": seed, "unconditional_risk": initial, "frozen_b32_risk_reduction": baseline,
        "ordered_frozen_b32": ids[numerical].tolist(), "baseline_coverage": baseline_profiles,
        "risk_bank": receipt,
    }


def summarize(candidates, swaps):
    seed_threshold = []
    for (seed, source), slate in candidates.groupby(["seed", "source"], sort=True):
        details = swaps.loc[(swaps.seed == seed) & (swaps.source == source)]
        for threshold in THRESHOLDS:
            admissible = details.loc[details[f"within_{threshold}pct"]]
            physical = admissible.loc[admissible.net_strict_pairs.gt(0)]
            pilot = physical.loc[physical.physical_tail_gate]
            example = pilot.sort_values(["ivr_reduction_cost_pct", "candidate_id", "outgoing_id"]).head(1)
            seed_threshold.append({
                "seed": seed, "source": source, "tolerance_pct": threshold,
                "candidate_count": len(slate), "already_in_frozen_batch": int(slate.already_in_frozen_ivr.sum()),
                "possible_swaps": len(details), "risk_eligible_pairs": len(admissible),
                "risk_eligible_candidates": admissible.candidate_id.nunique(),
                "eligible_net_strict_pairs_swaps": len(physical),
                "eligible_net_strict_pairs_candidates": physical.candidate_id.nunique(),
                "eligible_strict_and_tail_swaps": len(pilot),
                "eligible_strict_and_tail_candidates": pilot.candidate_id.nunique(),
                "eligible_strict_and_tail_with_candidate_reason": pilot.loc[
                    pilot.candidate_level_reason_present, "candidate_id"
                ].nunique(),
                "example_incoming_id": None if example.empty else example.candidate_id.iloc[0],
                "example_outgoing_id": None if example.empty else example.outgoing_id.iloc[0],
                "example_cost_pct": None if example.empty else example.ivr_reduction_cost_pct.iloc[0],
            })
    return pd.DataFrame(seed_threshold)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frozen", type=Path, default=DEFAULT_FROZEN_ROOT)
    parser.add_argument("--stage-scores", type=Path, default=DEFAULT_STAGE_SCORES_ROOT)
    parser.add_argument("--bank-root", type=Path, default=DEFAULT_BANK_ROOT)
    parser.add_argument("--output", type=Path, default=HERE)
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS, choices=SEEDS)
    args = parser.parse_args()
    rows, swaps, pilot, matched_alternatives, receipts = [], [], [], [], []
    with threadpool_limits(limits=2):
        for seed in args.seeds:
            state = load_l333(seed, frozen_root=args.frozen, stage_scores_root=args.stage_scores)
            candidates, pairwise, screened, alternatives, receipt = evaluate(state, args.bank_root)
            rows.extend(candidates)
            swaps.extend(pairwise)
            pilot.extend(screened)
            matched_alternatives.extend(alternatives)
            receipts.append(receipt)
            print(f"seed {seed}: {len(candidates)} accepted rows, {len(pairwise)} evaluated swaps", flush=True)
    candidate_table = pd.DataFrame(rows)
    swap_table = pd.DataFrame(swaps).sort_values(["seed", "source", "accepted_rank", "outgoing_ivr_rank"])
    best = swap_table.sort_values("ivr_reduction_cost_pct", kind="stable")
    best = best.drop_duplicates(["seed", "source", "candidate_id"]).sort_index()
    summary = summarize(candidate_table, swap_table)
    args.output.mkdir(parents=True, exist_ok=True)
    csv_tables = {
        "ivr_all_single_swaps.csv.gz": swap_table,
        "ivr_best_swap_by_candidate.csv": candidate_table.merge(
            best[["seed", "source", "candidate_id", "outgoing_id", "ivr_reduction_cost_pct",
                  "absolute_ivr_reduction_cost", "added_strict_contrasts", "removed_strict_contrasts",
                  "added_strict_pairs", "removed_strict_pairs", "net_strict_pairs", "physical_tail_gate",
                  *(f"within_{t}pct" for t in THRESHOLDS),
                  *(f"{kind}_{stat}_delta" for kind in ("latent", "chemical") for stat in DISTRIBUTIONS)]],
            on=["seed", "source", "candidate_id"], how="left", validate="one_to_one",
        ),
        "ivr_threshold_summary.csv": summary,
        "ivr_pilot_screening.csv": pd.DataFrame(pilot + matched_alternatives),
    }
    output_hashes = {}
    for name, table in csv_tables.items():
        destination = args.output / name
        compression = {"method": "gzip", "mtime": 0} if name.endswith(".gz") else None
        table.to_csv(destination, index=False, compression=compression)
        output_hashes[name] = sha256_file(destination)
    metadata = {
        "purpose": "single swaps, exact posterior conditional on the verified bank or CPU regeneration",
        "old_archive_git_commit": OLD_ARCHIVE,
        "seeds": receipts, "artifacts_sha256": output_hashes,
        "strict_condition_axes": CONDITION_NAMES,
        "test_truth_access_count": 0, "new_fits": 0, "new_api_calls": 0,
    }
    (args.output / "ivr_receipt.json").write_text(json.dumps(metadata, indent=2) + "\n")


if __name__ == "__main__":
    main()
