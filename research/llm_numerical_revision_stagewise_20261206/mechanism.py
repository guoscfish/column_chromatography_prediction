"""Analyze frozen Task B/D development predictions without fitting or dispatching."""

import argparse
from collections import Counter
from itertools import combinations
import json
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit.Chem.Scaffolds.MurckoScaffold import MurckoScaffoldSmiles

from src.qgeognn_al.active_learning_v2.protocol import RestrictedLabelStore, ids_hash, stable_hash
from src.qgeognn_al.artifacts import sha256_file
from src.qgeognn_al.evaluation.point import point_metrics
from src.qgeognn_al.resources import SOURCE_DATA


HERE = Path(__file__).resolve().parent
PARENT = HERE.parent / "llm_numerical_overnight_20261205"
RESULTS = PARENT / "results"
SPLITS = HERE.parents[1] / "studies/active_learning/qgeognn_v2_row_sequential_b32/splits"
ENDPOINTS = ["V1", "V2"]
METRIC = "combined_normalized_rmse"
COVARIATES = ["sample_id", "canonical_smiles", "name", "PE/EA", "Density g/ml", "V/ul",
              "loading solvent", "Volume of loading solvent/ul", "Flow mL/min", "column_specs",
              "CAS", "Purity"]
GROUPS = ["PE/EA", "loading_mass_band_mg", "loading solvent",
          "Volume of loading solvent/ul", "scaffold", "canonical_smiles"]
JOINT = ["EA_band", "loading_mass_band_mg", "loading solvent", "Volume of loading solvent/ul",
         "scaffold"]
MODEL_INPUT = ["canonical_smiles", "EA_fraction", "loading solvent",
               "Volume of loading solvent/ul", "loading_amount_mg"]


def read(path):
    return json.loads(path.read_text())


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path, expected):
    require(sha256_file(path) == expected, f"Receipt hash mismatch: {path}")
    return path


def molecular_covariates():
    frame = pd.read_csv(SOURCE_DATA, usecols=COVARIATES)
    scaffolds = {s: MurckoScaffoldSmiles(smiles=s) or "(acyclic)" for s in frame.canonical_smiles.unique()}
    frame["scaffold"] = frame.canonical_smiles.map(scaffolds)
    ratio = frame["PE/EA"].str.split("/", expand=True).astype(float)
    frame["EA_fraction"] = ratio[1] / ratio.sum(axis=1)
    frame["EA_band"] = pd.cut(frame.EA_fraction, [-1, .05, .20, 1], labels=["≤5%", ">5–20%", ">20%"])
    frame["loading_amount_mg"] = frame["Density g/ml"] * frame["V/ul"]
    frame["loading_mass_band_mg"] = pd.cut(
        frame.loading_amount_mg, [-1, 50, 100, 150, 200, 300, np.inf],
        labels=["≤50", ">50–100", ">100–150", ">150–200", ">200–300", ">300"],
    )
    return frame


def split_and_anchor(seed):
    sources = read(PARENT / "stagewise_anchor_evidence.json")
    anchor, = [entry for entry in sources["seeds"] if entry["seed"] == seed]
    digest(SOURCE_DATA, sources["canonical_source_sha256"])
    split = pd.read_csv(digest(SPLITS / f"row_seed_{seed}.csv", anchor["split_file_sha256"]))
    return split, anchor


def load_round(path, split, seed, budget):
    receipt = read(path / "fit_receipt.json")
    require(receipt["seed"] == seed and receipt["active_labels"] == budget
            and receipt["test_truth_access_count"] == 0, f"Unqualified fit receipt: {path}")
    files = {}
    for key in ("labeled_indices", "unlabeled_indices", "validation_indices", "validation_predictions"):
        filename = key + ".npy"
        files[key] = np.load(digest(path / filename, receipt["files"][filename]), allow_pickle=False)
    l, u, dev, pred = files.values()
    require(np.array_equal(dev, split.loc[split.role.eq("validation"), "canonical_index"])
            and len(l) == budget and not np.intersect1d(l, u).size
            and np.array_equal(np.sort(np.r_[l, u]), split.loc[split.role.isin(("l0", "u0")), "canonical_index"])
            and pred.shape == (len(dev), 6) and np.isfinite(pred).all(), f"Invalid L/U/dev arrays: {path}")
    require(stable_hash(split.iloc[l].sample_id.tolist()) == receipt["labeled_ids_hash"]
            and stable_hash(split.iloc[u].sample_id.tolist()) == receipt["pool_ids_hash"],
            f"Invalid ordered L/U hashes: {path}")
    return receipt, l, u, dev, pred


def sealed_selection(path, split, state, next_state):
    before, old_l, old_u, _, _ = state
    _, new_l, new_u, _, _ = next_state
    selector_path = path / "selection_receipt.json"
    selection = read(selector_path)
    reveal = read(path / "reveal_receipt.json")
    digest(path / "fit_receipt.json", selection["fit_receipt_sha256"])
    digest(selector_path, reveal["selection_receipt_sha256"])
    ids = selection["outgoing_ids"]
    lookup = dict(zip(split.iloc[old_u].sample_id, old_u, strict=True))
    require(len(ids) == len(set(ids)) == 32 and set(ids) <= set(lookup), f"Invalid B32: {path}")
    chosen = np.array([lookup[row] for row in ids])
    require(np.array_equal(np.r_[old_l, chosen], new_l)
            and np.array_equal(old_u[~np.isin(old_u, chosen)], new_u)
            and before["pool_ids_hash"] == selection["pool_ids_hash"]
            and before["labeled_ids_hash"] == selection["labeled_ids_hash"]
            and reveal["selected_ids_ordered_hash"] == stable_hash(ids)
            and reveal["label_access"]["requested_ids_hash"] == ids_hash(ids)
            and reveal["label_access"]["acquisitions_frozen"]
            and selection["test_truth_access_count"] == reveal["test_truth_access_count"] == 0,
            f"Invalid sealed batch transition: {path}")
    return selection, chosen


def errors(frame, split, anchor, states):
    dev = next(iter(states.values()))[3]
    require(np.array_equal(frame.sample_id, split.sample_id), "Canonical source/split row order differs")
    ids = frame.iloc[dev].sample_id
    labels = RestrictedLabelStore(SOURCE_DATA, split)
    truth = labels.reveal(ids, "initial_fit")
    require(labels.audit[0]["roles"] == "validation", "Expected development labels only")
    result = frame.iloc[dev].reset_index(drop=True).copy()
    scales = anchor["endpoint_scale_ml"]
    for state, (receipt, _, _, _, pred) in states.items():
        metrics = point_metrics(truth, pred, scales)
        for key in (METRIC, "V1_rmse", "V2_rmse"):
            require(np.isclose(metrics[key], receipt["validation"][key], atol=1e-7),
                    f"Recomputed development metrics differ for {state}.{key}")
        sq_errors = np.square(truth.astype(float) - pred[:, [1, 4]].astype(float))
        for idx, endpoint in enumerate(ENDPOINTS):
            result[f"{state}_{endpoint}_sq_error_ml2"] = sq_errors[:, idx]
        result[f"{state}_normalized_sq_error"] = (
            sq_errors / np.square([scales[endpoint] for endpoint in ENDPOINTS])
        ).mean(axis=1)
    return result


def deltas(frame, before, after):
    data = frame.copy()
    for suffix in ("V1_sq_error_ml2", "V2_sq_error_ml2", "normalized_sq_error"):
        data[f"delta_{suffix}"] = frame[f"{before}_{suffix}"] - frame[f"{after}_{suffix}"]
    return data


def group_errors(frame, comparison):
    values = ["delta_V1_sq_error_ml2", "delta_V2_sq_error_ml2", "delta_normalized_sq_error"]
    records = []
    for axis in GROUPS + ["joint_inputs"]:
        keys = JOINT if axis == "joint_inputs" else axis
        for key, group in frame.groupby(keys, observed=True, dropna=False):
            total = group[values].sum().to_dict()
            label = " | ".join(map(str, key)) if axis == "joint_inputs" else key
            records.append({"comparison": comparison, "grouping": axis, "group": label,
                            "development_rows": len(group),
                            "improving_rows": int((group.delta_normalized_sq_error > 0).sum()), **total,
                            "mean_delta_normalized_sq_error": total[values[-1]] / len(group)})
    return records


def concentration(frame, before):
    delta = frame.delta_normalized_sq_error
    positive = delta.clip(lower=0).sum()
    indexed = frame.sort_values([f"{before}_normalized_sq_error", "sample_id"], ascending=[False, True])
    top = indexed.head(int(np.ceil(.1 * len(frame))))
    prior_tail_gain = top.delta_normalized_sq_error.sum()
    net = delta.sum()
    return {"development_rows": len(frame), "improving_rows": int((delta > 0).sum()),
            "worsening_rows": int((delta < 0).sum()), "net_normalized_sse_gain": net,
            "gross_positive_normalized_sse_gain": positive,
            "gross_negative_normalized_sse_gain": delta.clip(upper=0).sum(),
            "top_5_realized_gain_share_of_positive": delta.nlargest(5).clip(lower=0).sum() / positive,
            "top_10_realized_gain_share_of_positive": delta.nlargest(10).clip(lower=0).sum() / positive,
            "highest_prior_error_decile_count": len(top),
            "highest_prior_error_decile_gain": prior_tail_gain,
            "highest_prior_error_decile_share_of_net": prior_tail_gain / net if net > 0 else None}


def batch_rows(frame, split, states, selections):
    store = RestrictedLabelStore(SOURCE_DATA, split)
    store.freeze_acquisitions(frame.iloc[np.concatenate(selections)].sample_id)
    pieces = []
    for (source, target), chosen in zip(zip(states, tuple(states)[1:]), selections, strict=True):
        block = frame.iloc[chosen].copy()
        block.insert(0, "rank", np.arange(1, 33))
        block.insert(0, "transition", f"{source}_to_{target}")
        block[["measured_V1_ml", "measured_V2_ml"]] = store.reveal(block.sample_id, "after_acquisition_fit")
        pieces.append(block)
    return pd.concat(pieces)


def model_input_keys(data):
    keys = data[MODEL_INPUT].copy()
    keys["loading_amount_mg"] = keys.loading_amount_mg.astype(np.float32)
    return set(keys.itertuples(index=False, name=None))


def lu_distributions(frame, states, batches):
    cells = []
    summaries = {}
    for label, rows in states.items():
        data = frame.iloc[rows]
        summaries[label] = {"state": label, "rows": len(rows), "molecules": data.canonical_smiles.nunique(),
                            "scaffolds": data.scaffold.nunique(), "EA_fraction_median": data.EA_fraction.median(),
                            "mass_mg_median": data.loading_amount_mg.median(),
                            "distinct_model_input_keys": len(model_input_keys(data))}
        cells.append(data.value_counts(JOINT, dropna=False).rename(label))
    table = pd.concat(cells, axis=1).fillna(0).astype(int).reset_index()
    for transition, batch in batches.groupby("transition"):
        previous = transition.split("_to_")[0]
        prior = f"{previous}_L"
        source = table.loc[table[transition].gt(0), prior]
        summaries[transition].update(joint_cells=len(source), new_joint_cells_vs_prior_L=int(source.eq(0).sum()),
                                     new_model_input_keys_vs_prior_L=len(
                                         model_input_keys(batch) - model_input_keys(frame.iloc[states[prior]])))
    return table, list(summaries.values())


def task_b(root, frame, out):
    split, anchor = split_and_anchor(157)
    paths = {f"L{budget}": root / "task_b/rounds/handoff_ivr-157" / f"round_{index:02d}"
             for index, budget in ((6, 525), (7, 557), (8, 589))}
    states = {label: load_round(path, split, 157, int(label[1:])) for label, path in paths.items()}
    batches = [sealed_selection(paths[before], split, states[before], states[after])[1]
               for before, after in (("L525", "L557"), ("L557", "L589"))]
    selected = batch_rows(frame, split, states, batches)
    selected.to_csv(out / "task_b_157_selected_rows.csv", index=False)
    lu = {f"{label}_{name}": states[label][idx] for label in paths for name, idx in (("L", 1), ("U", 2))}
    lu |= {label: selected.loc[selected.transition.eq(label)].index.to_numpy()
           for label in selected.transition.unique()}
    cells, states_summary = lu_distributions(frame, lu, selected)
    cells.to_csv(out / "task_b_157_joint_input_counts.csv", index=False)
    dev = deltas(errors(frame, split, anchor, states), "L557", "L589")
    dev.to_csv(out / "task_b_157_development_sse.csv", index=False)
    pd.DataFrame(group_errors(dev, "L557_to_L589")).to_csv(out / "task_b_157_development_groups.csv", index=False)
    return {"metrics": {label: state[0]["validation"] for label, state in states.items()},
            "endpoint_scales_ml": anchor["endpoint_scale_ml"], "LU": states_summary,
            "concentration": concentration(dev, "L557")}


def task_d(root, frame, out):
    split, anchor = split_and_anchor(6101)
    paths = {arm: root / f"task_d/phase_D/rounds/{arm}-6101" for arm in "ABC"}
    starts = {arm: load_round(path / "round_00", split, 6101, 333) for arm, path in paths.items()}
    ends = {arm: load_round(path / "round_01", split, 6101, 365) for arm, path in paths.items()}
    require(all(state[0]["fit"]["checkpoint_sha256"] == anchor["initial_L333_checkpoint_sha256"]
                and all(np.array_equal(x, y) for x, y in zip(state[1:], starts["A"][1:], strict=True))
                for state in starts.values()), "Task D comparisons do not share one frozen start")
    selections = {arm: sealed_selection(path / "round_00", split, starts[arm], ends[arm])[0]
                  for arm, path in paths.items()}
    proposals = paths["B"] / "round_00/proposal_receipt.json"
    executions = {}
    for arm in "BC":
        path = paths[arm] / "round_00/executed_proposal.json"
        executions[arm] = read(digest(path, selections[arm]["files"]["acquisition_artifacts/executed_batch.json"]))
        digest(proposals, executions[arm]["proposal_receipt_sha256"])
        digest(proposals, selections[arm]["files"]["acquisition_artifacts/proposal_receipt.json"])
        require(executions[arm]["final_ids"] == selections[arm]["outgoing_ids"]
                and executions[arm]["fit_checkpoint_sha256"] == anchor["initial_L333_checkpoint_sha256"],
                f"Task D execution differs from sealed fit {arm}")
    proposal = read(proposals)
    require(proposal["valid"] and proposal["canonical_ids"] == selections["B"]["outgoing_ids"],
            "Task D PureLLM batch differs from validated proposal")
    pool_ids = split.iloc[starts["C"][2]].sample_id.to_numpy()
    rows = []
    order = {arm: {row: idx for idx, row in enumerate(selections[arm]["outgoing_ids"], start=1)} for arm in "ABC"}
    for index, entry in enumerate(executions["C"]["audit"]["candidates"], start=1):
        peers = entry["required_peers"]
        aliases = [fact["reference_id"] for fact in entry["evidence"]
                   if fact["supported"] and fact["reference_kind"] == "candidate"
                   and fact["requested_use"] in {"single_factor", "model_contrast", "replicate", "model_repeat"}]
        require(len(peers) == len(aliases), f"Invalid dependency audit for {entry['candidate_id']}")
        rows.append({"program_review_order": index, "candidate_alias": entry["candidate_id"],
                     "row_id": entry["sample_id"], "original_llm_rank": entry["llm_rank"],
                     "original_ivr_slot": order["A"].get(entry["sample_id"]),
                     "fusion_slot": order["C"].get(entry["sample_id"]),
                     "scientific_priority": entry["scientific_priority"], "disposition": entry["decision"],
                     "outgoing_ivr_row_id": entry.get("outgoing_sample_id"),
                     "required_candidate_peers": " ".join(aliases),
                     "required_peer_row_ids": " ".join(pool_ids[p] for p in peers),
                     "required_peers_in_b": sum(pool_ids[p] in order["B"] for p in peers),
                     "required_peers_in_c": sum(pool_ids[p] in order["C"] for p in peers),
                     "best_trial_gain": entry.get("best_trial_gain"), "gain_after": entry.get("gain_after"),
                     "reason": entry["purpose"]})
    pd.DataFrame(rows).to_csv(out / "task_d_6101_fusion_dispositions.csv", index=False)
    universe = set().union(*(set(positions) for positions in order.values()))
    batch_table = frame.loc[frame.sample_id.isin(universe)].copy()
    for arm, positions in order.items():
        batch_table[f"{arm}_slot"] = batch_table.sample_id.map(positions)
    batch_table.to_csv(out / "task_d_6101_batch_membership.csv", index=False)
    dev = errors(frame, split, anchor, {"L333": starts["A"], **ends})
    groups = []
    stats = {}
    for before, after in [("L333", arm) for arm in "ABC"] + [("A", "B"), ("C", "B")]:
        comparison = f"{before}_to_{after}"
        changes = deltas(dev, before, after)
        groups.extend(group_errors(changes, comparison))
        stats[comparison] = concentration(changes, before)
        for suffix in ("V1_sq_error_ml2", "V2_sq_error_ml2", "normalized_sq_error"):
            dev[f"{comparison}_delta_{suffix}"] = changes[f"delta_{suffix}"]
    dev.to_csv(out / "task_d_6101_development_sse.csv", index=False)
    pd.DataFrame(groups).to_csv(out / "task_d_6101_development_groups.csv", index=False)
    return {"metrics": {arm: state[0]["validation"] for arm, state in {"L333": starts["A"], **ends}.items()},
            "endpoint_scales_ml": anchor["endpoint_scale_ml"],
            "overlap": {f"{a}_{b}": len(set(order[a]) & set(order[b])) for a, b in combinations("ABC", 2)},
            "submitted_batch_review": proposal["plan"]["batch_review"],
            "submitted_batch_strategy": proposal["plan"]["batch_strategy"],
            "dispositions": Counter(row["disposition"] for row in rows),
            "baseline_gain": executions["C"]["audit"]["baseline_gain"],
            "final_gain": executions["C"]["audit"]["final_gain"], "concentration": stats}


def same_state_pairs(out):
    task_b_path = RESULTS / "task_b/L813"
    b_gain = pd.read_csv(task_b_path / "shared_L525_proxy.csv")
    b_fit = pd.read_csv(task_b_path / "per_round.csv")
    b_fit = b_fit.loc[b_fit.budget.isin((525, 557))].pivot(index=["seed", "method"], columns="budget", values=METRIC)
    b = b_gain.merge(b_fit, on=["seed", "method"], validate="one_to_one").rename(
        columns={"same_historical_L525_proxy_gain": "full_batch_IVR_gain", 525: "NRMSE_before", 557: "NRMSE_after"})
    b["study"], b["budget_before"] = "Task B", 525
    d_fit = pd.read_csv(RESULTS / "task_d/formal_L429_20261206/per_round.csv")
    d = d_fit.loc[d_fit.budget.eq(333), ["seed", "arm", METRIC, "proxy_risk_reduction", "same_state_llm_proxy_gain"]].copy()
    d["full_batch_IVR_gain"] = d.proxy_risk_reduction.fillna(d.same_state_llm_proxy_gain)
    d = d.merge(d_fit.loc[d_fit.budget.eq(365), ["seed", "arm", METRIC]], on=["seed", "arm"], validate="one_to_one")
    d = d.rename(columns={"arm": "method", f"{METRIC}_x": "NRMSE_before", f"{METRIC}_y": "NRMSE_after"})
    d["study"], d["budget_before"] = "Task D", 333
    task_c_path = RESULTS / "task_c"
    c_summary = read(task_c_path / "task_c_summary.json")
    c = pd.read_csv(task_c_path / "task_c_curves.csv").rename(
        columns={"arm": "method", "L333_NRMSE": "NRMSE_before", "L365_NRMSE": "NRMSE_after"})
    c["full_batch_IVR_gain"] = [c_summary["qualification"][str(row.seed)]["archived_cuda_IVR_gain"][row.method]
                                for row in c.itertuples()]
    c["study"], c["budget_before"] = "Task C", 333
    columns = ["study", "seed", "budget_before", "method", "NRMSE_before", "NRMSE_after", "full_batch_IVR_gain"]
    values = pd.concat([b[columns], c[columns], d[columns]], ignore_index=True)
    values["actual_NRMSE_gain"] = values.NRMSE_before - values.NRMSE_after
    values.to_csv(out / "same_state_gains.csv", index=False)
    results = []
    for (study, seed, budget), state in values.groupby(["study", "seed", "budget_before"]):
        require(len(state) == 3 and state.NRMSE_before.nunique() == 1
                and np.isfinite(state.full_batch_IVR_gain).all(), f"Unqualified state: {study}/{seed}")
        for left, right in combinations(state.sort_values("method").itertuples(), 2):
            g = left.full_batch_IVR_gain - right.full_batch_IVR_gain
            d = left.actual_NRMSE_gain - right.actual_NRMSE_gain
            tie = np.isclose(left.full_batch_IVR_gain, right.full_batch_IVR_gain, rtol=1e-8, atol=1e-10)
            results.append({"study": study, "seed": seed, "budget_before": budget,
                            "left": left.method, "right": right.method, "IVR_gain_left_minus_right": g,
                            "actual_gain_left_minus_right": d, "ranking": "proxy_tie" if tie else
                            ("real_tie" if np.isclose(d, 0, atol=1e-10) else
                             ("concordant" if np.sign(g) == np.sign(d) else "discordant"))})
    pd.DataFrame(results).to_csv(out / "same_state_pair_ranks.csv", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=HERE / "mechanism")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    frame = molecular_covariates()
    results = {"original_task_b_seed_157": task_b(args.artifacts_root, frame, args.output),
               "original_task_d_seed_6101": task_d(args.artifacts_root, frame, args.output)}
    same_state_pairs(args.output)
    (args.output / "case_summary.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2, default=lambda value: value.item()) + "\n"
    )


if __name__ == "__main__":
    main()
