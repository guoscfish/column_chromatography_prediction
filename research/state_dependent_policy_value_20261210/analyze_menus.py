"""Recompute finite-menu policy value from sealed historical development outcomes."""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
from statistics import mean, median

from menu_inputs import HERE, ROOT, INPUTS, check, digest, local_inputs, read, rows, stable, transition

TOL = 1e-10
BASELINES = {
    "Task C": ("A", None),
    "Task D": ("A", "B"),
    "LLM-first": ("A", "B"),
    "Historical Stagewise": ("handoff_ivr", "historical_replay"),
    "Scientific Stagewise": ("switch", "pure"),
    "V4 common": ("current_ivr", "purellm_replay"),
    "V4 IVR origin": ("current_ivr", None),
    "V4 Core-set origin": (None, None),
    "V5 trajectory": ("replay_best_512", None),
    "V5 guarded": ("current_ivr", None),
    "Task E": ("current_ivr", None),
}


def write(path, data):
    if not data:
        return
    fields = list(dict.fromkeys(field for row in data for field in row))
    with path.open("w", newline="") as fp:
        writer = csv.DictWriter(fp, fields)
        writer.writeheader()
        writer.writerows(data)


def add_task_e_shards(shards):
    # Use the study's existing receipt verifier, without running runtime or opening truth.
    from studies.active_learning.numerical_al_v5_comprehensive_20261209.analyze_task_e import collect

    fitted, _, menus, runs, _ = collect(shards, include_complete_states=True)
    by_menu = {row.menu_sha256: row for row in menus.itertuples()}
    output = []
    for run in runs:
        for key, receipt in run["verified_complete_states"].items():
            seed, budget = map(int, key.split(":"))
            root = Path(run["run"]) / f"seed_{seed}/L{budget}"
            menu = read(root / "menu.json")
            source = menu["source"]
            menu_hash = digest(root / "menu.json")
            check(by_menu[menu_hash].complete_sha256 == receipt, root)
            for row in fitted.loc[fitted.menu_sha256.eq(menu_hash)].itertuples():
                fit = read(root / row.arm / "fit/fit_audit.json")
                check(fit["checkpoint_sha256"] == row.trained_checkpoint_sha256
                      and fit.get("member", 0) == 0 and fit["train_rows"] == budget + 32
                      and fit["validation_rows"] == 416
                      and fit["test_labels_used_for_fit_or_checkpoint_selection"] == 0, (root, row.arm))
                output.append(transition("Task E", seed, budget, row.arm, row.before_combined, row.after_combined,
                                         batch=menu["menu"][row.arm]["ids"],
                                         source_checkpoint_sha256=source["source_checkpoint_sha256"],
                                         source_state_hash=source["source_checkpoint_state_hash"],
                                         ordered_l_sha256=source["ordered_labeled_sha256"],
                                         ordered_u_sha256=source["ordered_pool_sha256"],
                                         initialization_hash=fit["initialization_hash"],
                                         development_ids_sha256=fit["validation_ids_hash"],
                                         training_contract_sha256=source["fixed_training_sha256"],
                                         outcome_checkpoint_sha256=row.trained_checkpoint_sha256,
                                         gpu=row.hardware_uuid, evidence=receipt,
                                         qualification="task_e_raw_complete_chain_verified"))
    return output


def attach_horizon(data):
    path = HERE / "horizon_l557_menu.csv"
    if not path.is_file():
        return
    for evidence in rows(path):
        study = {"Historical": "Historical Stagewise", "Scientific": "Scientific Stagewise"}[
            evidence["origin"]]
        matching = [record for record in data if record["study"] == study
                    and record["seed"] == int(evidence["seed"]) and record["arm"] == evidence["arm"]]
        check(len(matching) == 1, evidence)
        row = matching[0]
        check(abs(row["nrmse_before"] - float(evidence["nrmse_before"])) <= TOL
              and abs(row["nrmse_after"] - float(evidence["nrmse_after"])) <= TOL
              and row["outcome_checkpoint_sha256"] == evidence["post_checkpoint_sha256"], evidence)
        for field in ("source_checkpoint_sha256", "ordered_l_sha256", "ordered_u_sha256",
                      "source_state_hash", "initialization_hash", "development_ids_sha256", "batch_ordered_sha256",
                      "batch_set_sha256", "batch_ids"):
            if evidence.get(field):
                check(not row.get(field) or row[field] == evidence[field], (field, evidence))
                row[field] = evidence[field]
        row["batch_evidence"] = evidence.get("batch_evidence")
        for source_field, out_field in (("training_config_sha256", "training_contract_sha256"),
                                       ("fit_receipt_sha256", "evidence"), ("gpu", "gpu"),
                                       ("qualification", "qualification")):
            if evidence.get(source_field):
                row[out_field] = evidence[source_field]


def build_arm_ledger(arms):
    # State identity uses exact weights plus ordered L/U, with binary checkpoint
    # as a fallback where a compact receipt omits the tensor-state digest.
    state_equivalence = {row["source_checkpoint_sha256"]: row["source_state_hash"]
                         for row in arms if row.get("source_state_hash")}
    sorted_arms = sorted(arms, key=lambda r: (r["study"] != "Task D", r["study"], r["budget"], r["seed"], r["arm"]))
    by_batch = defaultdict(list)
    for row in sorted_arms:
        state = state_equivalence.get(row["source_checkpoint_sha256"], row["source_checkpoint_sha256"])
        key = [row["seed"], row["budget"], state, row.get("ordered_l_sha256"), row.get("ordered_u_sha256")]
        row["state_id"] = stable(key)
        if not row["batch_set_sha256"]:
            row["exposure_status"] = "unbound_batch"
            continue
        exposure = stable([row["state_id"], row["batch_set_sha256"]])
        row["exposure_id"] = exposure
        others = by_batch[exposure]
        reused = next((item for item in others if (item.get("outcome_checkpoint_sha256")
                       and item["outcome_checkpoint_sha256"] == row.get("outcome_checkpoint_sha256"))
                       or item["evidence"] == row["evidence"]), None)
        if reused:
            check(abs(reused["nrmse_after"] - row["nrmse_after"]) <= TOL, (reused, row))
            row["exposure_status"] = ("same_outcome_receipt" if reused["evidence"] == row["evidence"]
                                      else "same_checkpoint_and_outcome")
            row["same_outcome_as"] = f'{reused["study"]}:{reused["arm"]}'
        elif others:
            row["exposure_status"] = "same_batch_separate_fit_or_receipt"
        else:
            row["exposure_status"] = "first_batch_reference"
        others.append(row)
    return sorted_arms


def local_state(arms, mode, ivr, llm):
    available = {row["arm"]: row for row in arms}
    if mode == "two_policy":
        if ivr not in available or llm not in available:
            return None
        available = {arm: available[arm] for arm in (ivr, llm)}
    for field in ("source_checkpoint_sha256", "state_id", "nrmse_before", "initialization_hash",
                  "development_ids_sha256", "training_contract_sha256"):
        check(len({row.get(field) for row in available.values()}) == 1, (field, available))
    grouped = defaultdict(list)
    for arm, row in available.items():
        grouped[row["batch_set_sha256"] or arm].append(row)
    for equivalent in grouped.values():
        check(max(r["nrmse_after"] for r in equivalent) - min(r["nrmse_after"] for r in equivalent) <= TOL,
              ("same-batch alias with unequal outcomes", equivalent))
    values = {arm: row["nrmse_after"] for arm, row in available.items()}
    evidence_key = stable(sorted((arm, row.get("outcome_checkpoint_sha256") or row["evidence"],
                                  row["batch_set_sha256"], row["state_id"]) for arm, row in available.items()))
    best = min(values.values())
    hits = [arm for arm, v in values.items() if abs(v - best) <= TOL]
    row = next(iter(available.values()))
    return {"study": row["study"], "budget": row["budget"], "seed": row["seed"], "mode": mode,
            "state_id": row["state_id"], "menu_roles": "|".join(sorted(available)),
            "evidence_key": evidence_key,
            "archived_arms": len(available), "unique_batch_candidates": len(grouped),
            "batch_hashes_available": sum(records[0]["batch_set_sha256"] is not None for records in grouped.values()),
            "qualification": "|".join(sorted({item["qualification"] for item in available.values()})),
            "oracle_nrmse": best, "oracle_winners": "|".join(sorted(hits)),
            "ivr_arm": ivr if ivr in values else None, "llm_arm": llm if llm in values else None,
            "ivr_minus_llm": values[ivr] - values[llm] if ivr in values and llm in values else None,
            "oracle_vs_ivr": values[ivr] - best if ivr in values else None,
            "oracle_vs_llm": values[llm] - best if llm in values else None}, values


def fixed_choices(values):
    common = set.intersection(*(set(item) for item in values))
    check(common, "no fixed policy present at all states in this composition")
    averages = {arm: mean(item[arm] for item in values) for arm in common}
    best = min(averages.values())
    return sorted(arm for arm, value in averages.items() if abs(value - best) <= TOL)


def checked_regret(value, best):
    return max(0.0, value - best)


def estimate(arms):
    by_state, groups = defaultdict(list), defaultdict(list)
    states, summary, sensitivity, contributions, fixed_table, aliases = [], [], [], [], [], []
    for row in arms:
        by_state[row["study"], row["budget"], row["seed"]].append(row)
    for (study, _, _), items in by_state.items():
        for mode in ("full", "two_policy"):
            comparison = local_state(items, mode, *BASELINES[study])
            if comparison:
                state, values = comparison
                key = study, state["budget"], mode, state["menu_roles"]
                groups[key].append((state, values))
    canonical = {}
    by_priority = sorted(groups.items(), key=lambda group: (group[0][0] != "Task D", group[0]))
    for (study, budget, mode, roles), pairs in by_priority:
        pairs.sort(key=lambda row: row[0]["seed"])
        cohort = dict(study=study, budget=budget, mode=mode, menu_roles=roles)
        records, values = zip(*pairs)
        identity = (mode, tuple(r["evidence_key"] for r in records))
        if identity in canonical:
            aliases.append({**cohort, "states": len(records), "reported_under": canonical[identity]})
            continue
        canonical[identity] = study
        fixed = fixed_choices(values)
        for arm in sorted(values[0]):
            fixed_table.append({**cohort, "arm": arm, "states": len(records),
                                "mean_nrmse": mean(v[arm] for v in values),
                                "hits": sum(abs(v[arm] - r["oracle_nrmse"]) <= TOL for r, v in pairs)})
        for i, (row, values_i) in enumerate(pairs):
            row["best_fixed_roles"] = "|".join(fixed)
            row["oracle_vs_best_fixed"] = checked_regret(values_i[fixed[0]], row["oracle_nrmse"])
            if len(records) > 1:
                training = [v for j, v in enumerate(values) if j != i]
                fold = fixed_choices(training)
                row["loso_fixed_role"] = fold[0]
                row["oracle_vs_loso_fixed"] = checked_regret(values_i[fold[0]], row["oracle_nrmse"])
                row["ivr_vs_loso_fixed"] = (values_i[row["ivr_arm"]] - values_i[fold[0]]
                                           if row["ivr_arm"] in values_i else None)
            states.append(row)
        for metric in ("oracle_vs_ivr", "oracle_vs_llm", "oracle_vs_best_fixed", "oracle_vs_loso_fixed"):
            usable = [r for r in records if r.get(metric) is not None]
            if not usable:
                continue
            effects = [r[metric] for r in usable]
            total = sum(effects)
            summary.append({**cohort, "metric": metric, "n_seeds": len(usable), "sum": total,
                            "mean": mean(effects), "median": median(effects), "minimum": min(effects),
                            "maximum": max(effects), "oracle_hit_count": sum(x <= TOL for x in effects),
                            "oracle_hit_rate": sum(x <= TOL for x in effects) / len(effects),
                            "max_seed_contribution_fraction": max(effects) / total if total > TOL else None,
                            "best_fixed_roles": "|".join(fixed)})
            for row in usable:
                held = row["seed"]
                contributions.append({**cohort, "metric": metric, "seed": held, "gap": row[metric],
                                      "fraction_of_total": row[metric] / total if total > TOL else None})
                kept = [r[metric] for r in usable if r["seed"] != held]
                if not kept or metric == "oracle_vs_loso_fixed":
                    continue
                sub = [(r, v) for r, v in pairs if r["seed"] != held]
                reselected = fixed_choices([v for _, v in sub])
                sensitivity.append({**cohort, "metric": metric, "held_out_seed": held,
                                    "retained_n": len(kept), "retained_mean_gap_original_reference": mean(kept),
                                    "retained_mean_gap_reselected_reference":
                                        mean(checked_regret(v[reselected[0]], r["oracle_nrmse"]) for r, v in sub)
                                        if metric == "oracle_vs_best_fixed" else None,
                                    "reselected_fixed_role": reselected[0] if metric == "oracle_vs_best_fixed" else None})
    return {"per_state": states, "menu_summary": summary, "leave_one_seed_out": sensitivity,
            "seed_contributions": contributions, "fixed_policy_scores": fixed_table, "menu_aliases": aliases}


def plot(summary, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    def panel(ax, records, title, metrics):
        keys = list(dict.fromkeys((r["study"], r["budget"], r["menu_roles"]) for r in records))
        colors = ("#266678", "#bd6636", "#66617d")
        for j, (metric, label) in enumerate(metrics):
            selected = { (r["study"], r["budget"], r["menu_roles"]): r for r in records if r["metric"] == metric}
            for i, key in enumerate(keys):
                if key in selected:
                    r = selected[key]
                    offset = (j - 1) * .20
                    low, high = r["minimum"], r["maximum"]
                    ax.hlines(i + offset, low, high, color=colors[j], alpha=.50, lw=1.2)
                    ax.plot(r["mean"], i + offset, "o", color=colors[j], ms=4.5,
                            label=label if not any(k in selected for k in keys[:i]) else None)
        ax.set_yticks(range(len(keys)), [f"{s} · L{b}" for s, b, _ in keys])
        ax.invert_yaxis()
        ax.set_title(title, loc="left", fontweight="bold")
        ax.set_xlabel("Oracle advantage in development NRMSE")
        ax.grid(axis="x", alpha=.2)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(fontsize=8, loc="lower right", frameon=False)

    fig, axes = plt.subplots(1, 2, figsize=(12, 7.8), layout="constrained")
    metrics = [("oracle_vs_ivr", "Current-U comparator"), ("oracle_vs_llm", "PureLLM"),
               ("oracle_vs_best_fixed", "Best fixed, retrospective")]
    panel(axes[0], [r for r in summary if r["mode"] == "full"], "Full archived menus", metrics)
    panel(axes[1], [r for r in summary if r["mode"] == "two_policy"], "IVR versus PureLLM only", metrics)
    fig.suptitle("Finite-menu headroom across seeds · dot = mean, line = range", fontsize=13)
    fig.savefig(output / "finite_menu_headroom.png", dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task-e-shard", action="append", type=Path, default=[],
                        help="Existing Task E directory with formal cohort and completed state receipt chains")
    parser.add_argument("--output", type=Path, default=HERE / "menu_results")
    args = parser.parse_args()
    output = args.output.resolve()
    if any(output.is_relative_to(shard.resolve()) for shard in args.task_e_shard):
        parser.error("Write analysis outside immutable archive roots")
    output.mkdir(exist_ok=True, parents=True)
    arms = local_inputs()
    attach_horizon(arms)
    if args.task_e_shard:
        arms += add_task_e_shards(args.task_e_shard)
    else:
        from task_e_inputs import load_task_e

        task_e, repeats = load_task_e(output.parent / "task_e_results")
        arms += task_e
        write(output.parent / "task_e_results/optimization_repeats.csv", repeats)
    ledger = build_arm_ledger(arms)
    write(output / "arm_ledger.csv", ledger)
    tables = estimate(ledger)
    for name, table in tables.items():
        write(output / f"{name}.csv", table)
    plot(tables["menu_summary"], output)
    input_hashes = {str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path): digest(path)
                    for path in sorted(INPUTS)}
    (output / "receipt.json").write_text(json.dumps({
        "inputs_sha256": input_hashes,
        "outputs_sha256": {p.name: digest(p) for p in sorted(output.iterdir()) if p.name != "receipt.json"},
        "full_menu_states": sum(row["mode"] == "full" for row in tables["per_state"]),
        "task_e_states": sum(row["study"] == "Task E" for row in tables["per_state"]),
        "task_e_newly_recovered_existing_fits": sum(row["study"] == "Task E" for row in ledger),
        "arm_references": len(ledger),
        "known_batch_exposures": len({row["exposure_id"] for row in ledger if row.get("exposure_id")}),
        "new_fits": 0, "paid_llm_calls": 0, "sealed_test_truth_reads": 0,
    }, indent=2) + "\n")


if __name__ == "__main__":
    main()
