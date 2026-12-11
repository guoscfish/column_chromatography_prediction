"""Bind archived development outcomes to their source states and ordered selections."""
import csv
from collections import defaultdict
from hashlib import sha256
from io import BytesIO
import json
from math import isclose
from pathlib import Path
import tarfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
R = ROOT / "research"
S = ROOT / "studies/active_learning"
OVERNIGHT = R / "llm_numerical_overnight_20261205"
REVISION = R / "llm_numerical_revision_stagewise_20261206"
MISS = R / "model_misspecification_scientific_al_20261207/results"
DYNAMICS = R / "numerical_al_v5_training_dynamics_20261208"
V4 = S / "numerical_al_v4_method_improvement_20261202"
V5 = S / "numerical_al_v5_comprehensive_20261209"
SEEDS = (157, 887, 2357, 6101, 12203)
METRIC = "combined_normalized_rmse"
INPUTS = set()


def read(path):
    INPUTS.add(path)
    return json.loads(path.read_text())


def rows(path):
    INPUTS.add(path)
    with path.open(newline="") as fp:
        return list(csv.DictReader(fp))


def digest(path):
    INPUTS.add(path)
    return sha256(path.read_bytes()).hexdigest()


def stable(value):
    raw = json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    return sha256(raw).hexdigest()


def check(condition, where):
    if not condition:
        raise ValueError(f"Archive binding failed at {where}")


def same(x, y):
    return isclose(float(x), float(y), rel_tol=0, abs_tol=1e-12)


def hashes(path):
    INPUTS.add(path)
    return dict((name, value) for value, name in (line.split(maxsplit=1)
                for line in path.read_text().splitlines() if line))


def reveal_check(record, batch):
    check(record["requested_ids_hash"] == stable(sorted(batch))
          and record["requested_rows"] == 32 and record["roles"] == "u0"
          and record["acquisitions_frozen"] and record["purpose"] == "after_acquisition_fit", "label rights")


def fit_check(fit, before, dev_hash, expected_count):
    for field in ("initialization_hash", "initialization_seed"):
        check(fit[field] == before[field], field)
    check(fit["train_rows"] == expected_count and fit["validation_rows"] == 416
          and fit["validation_ids_hash"] == dev_hash
          and fit["test_labels_used_for_fit_or_checkpoint_selection"] == 0, "fit support")


def transition(study, seed, budget, arm, before, after, **binding):
    batch = binding.pop("batch", None)
    if batch is not None:
        check(len(batch) == len(set(batch)) == 32, (study, seed, arm))
    return {"study": study, "seed": seed, "budget": budget, "arm": arm,
            "nrmse_before": float(before), "nrmse_after": float(after),
            "batch_ordered_sha256": stable(batch) if batch else None,
            "batch_set_sha256": stable(sorted(batch)) if batch else None,
            "batch_ids": json.dumps(batch, separators=(",", ":")) if batch else None, **binding}


def load_v4(partitions):
    import numpy as np

    frozen = R / "purellm_protocol_value_audit_20261205"
    initial_manifest = read(frozen / "l333_frozen_inputs_manifest.json")["members"]
    early_order = {}
    initial_archive = frozen / "l333_frozen_inputs.tar.gz"
    INPUTS.add(initial_archive)
    with tarfile.open(initial_archive) as archive:
        for seed in SEEDS:
            for field in ("labeled", "unlabeled"):
                name = f"rounds/fixed_chemical32-{seed}/round_00/{field}_indices.npy"
                content = archive.extractfile(name).read()
                check(sha256(content).hexdigest() == initial_manifest[name]["sha256"], name)
                early_order[seed, field] = np.load(BytesIO(content), allow_pickle=False)
    groups = defaultdict(list)
    for row in rows(V4 / "results/per_round.csv"):
        groups[row["phase"], row["origin"], row["method"], int(row["seed"])].append(row)
    outputs, initial = [], {}
    origin_budget = {"common": (333, "V4 common"), "gradient_ivr32": (813, "V4 IVR origin"),
                     "core_set32": (813, "V4 Core-set origin")}
    for (phase, origin, arm, seed), timeline in groups.items():
        if (origin, phase) not in {("common", "A"), ("common", "D"),
                                    ("gradient_ivr32", "B"), ("core_set32", "B")}:
            continue
        budget, study = origin_budget[origin]
        lookup = {int(row["budget"]): row for row in timeline}
        source, outcome = lookup[budget], lookup[budget + 32]
        round_id = (budget - 333) // 32
        path = V4 / "receipts/completed_v4" / f"phase_{phase}/rounds/{origin}-{arm}-{seed}"
        start_path, next_path = (path / f"round_{i:02d}" for i in (round_id, round_id + 1))
        pre, post = (read(p / "fit_receipt.json") for p in (start_path, next_path))
        for r, raw, p in ((pre, source, start_path), (post, outcome, next_path)):
            check(digest(p / "fit_receipt.json") == raw["fit_receipt_sha256"]
                  and r["fit"]["checkpoint_sha256"] == raw["checkpoint_sha256"]
                  and same(r["validation"][METRIC], raw[METRIC])
                  and r["test_truth_access_count"] == 0, p)
        index_map = {int(row["canonical_index"]): row["sample_id"] for row in partitions[seed]}
        ordered = []
        for field, key in (("labeled", "labeled_ids_hash"), ("unlabeled", "pool_ids_hash")):
            if budget == 333:
                indices = early_order[seed, field]
            else:
                retained = "current_ivr" if origin == "gradient_ivr32" else "core_set"
                f = path.parent / f"{origin}-{retained}-{seed}/round_15/{field}_indices.npy"
                check(digest(f) == pre["files"][f.name], f)
                indices = np.load(f, allow_pickle=False)
            ids = [index_map[int(i)] for i in indices]
            check(stable(ids) == pre[key], (start_path, key))
            ordered.append(ids)
        l_ids, u_ids = ordered
        selected = read(start_path / "selection_receipt.json")
        reveal = read(start_path / "reveal_receipt.json")
        batch = json.loads(source["outgoing_ids"])
        check(selected["outgoing_ids"] == batch and set(batch) <= set(u_ids)
              and post["labeled_ids_hash"] == stable(l_ids + batch)
              and post["pool_ids_hash"] == stable([i for i in u_ids if i not in set(batch)])
              and selected["fit_receipt_sha256"] == source["fit_receipt_sha256"]
              and reveal["selection_receipt_sha256"] == digest(start_path / "selection_receipt.json")
              and reveal["selected_ids_ordered_hash"] == stable(batch), start_path)
        reveal_check(reveal["label_access"], batch)
        dev = stable(sorted(row["sample_id"] for row in partitions[seed] if row["role"] == "validation"))
        fit_check(post["fit"], pre["fit"], dev, budget + 32)
        binding = dict(source_checkpoint_sha256=source["checkpoint_sha256"],
                       source_state_hash=pre["fit"]["checkpoint_state_hash"],
                       ordered_l_sha256=stable(l_ids), ordered_u_sha256=stable(u_ids),
                       initialization_hash=post["fit"]["initialization_hash"], development_ids_sha256=dev,
                       outcome_checkpoint_sha256=outcome["checkpoint_sha256"], gpu=outcome["gpu_uuid"],
                       evidence=outcome["fit_receipt_sha256"], qualification="receipt_and_order_verified")
        outputs.append(transition(study, seed, budget, arm, source[METRIC], outcome[METRIC],
                                  batch=batch, **binding))
        if study == "V4 common" and arm == "current_ivr":
            initial[seed] = (l_ids, u_ids, binding, pre)
    return outputs, initial


def load_early(raw, initial):
    c_root = OVERNIGHT / "results/task_c"
    c_contract = read(c_root / "evidence/run_contract.json")
    c_batches = read(OVERNIGHT / "task_c_batches.json")["seeds"]
    check(c_contract["batch_contract_sha256"] == digest(OVERNIGHT / "task_c_batches.json"), "Task C batch contract")
    d_root = OVERNIGHT / "results/task_d/formal_L429_20261206"
    d_contract = read(d_root / "frozen_contract_snapshot.json")
    d_rows = {(int(row["seed"]), row["arm"], int(row["budget"])): row for row in rows(d_root / "per_round.csv")}
    six_root = REVISION / "results/b"
    six_summary = read(six_root / "summary.json")
    six_rows = {(int(row["seed"]), row["arm"]): row for row in rows(six_root / "per_seed.csv")}
    check(six_summary["all_revisions_complete"] and c_contract["test_truth_access_count"] == 0
          and d_contract["test_truth_access_count"] == 0 and six_summary["test_truth_access_count"] == 0,
          "Task C/D/revision completion")
    records = []
    for row in raw:
        study = row["study"]
        if study not in ("Task C", "Task D", "LLM-first"):
            continue
        seed, arm = int(row["seed"]), row["arm"]
        l_ids, u_ids, source, pre = initial[seed]
        batch = json.loads(row["B32_ordered_ids"])
        check(row["checkpoint_sha256"] == source["source_checkpoint_sha256"]
              and stable(batch) == row["B32_ordered_hash"] and set(batch) <= set(u_ids)
              and same(row["nrmse_before"], pre["validation"][METRIC]), (study, seed, arm))
        record = {k: source[k] for k in ("source_checkpoint_sha256", "source_state_hash", "ordered_l_sha256",
                                         "ordered_u_sha256", "initialization_hash", "development_ids_sha256")}
        if study == "Task C":
            choice = c_batches[str(seed)]
            qualification_path = c_root / f"evidence/qualification/seed_{seed}.json"
            qual = read(qualification_path)
            path = c_root / f"evidence/fits/{seed}/{arm}"
            completed = read(path / "complete.json")
            selected, revealed = (read(path / name) for name in ("selection.json", "reveal.json"))
            check(selected["batch"] == choice["batches"][arm] == batch
                  and selected["ordered_b32_sha256"] == stable(batch)
                  and selected["qualification_sha256"] == digest(qualification_path)
                  and revealed["selection_sha256"] == digest(path / "selection.json")
                  and choice["source"]["ordered_L_sha256"] == stable(l_ids)
                  and choice["source"]["ordered_U_sha256"] == stable(u_ids)
                  and qual["anchor_checkpoint_sha256"] == row["checkpoint_sha256"]
                  and qual["initialization_hash"] == record["initialization_hash"]
                  and same(completed["validation"][METRIC], row["nrmse_after"]), path)
            reveal_check(revealed["label_access"], batch)
            fit_check(completed["fit"], pre["fit"], record["development_ids_sha256"], 365)
            record.update(outcome_checkpoint_sha256=completed["fit"]["checkpoint_sha256"],
                          gpu=c_contract["gpu_uuid"], evidence=digest(path / "complete.json"),
                          qualification="receipt_and_order_verified")
        else:
            qualification = six_summary["source_qualification"][str(seed)]
            check(qualification["start_checkpoint_sha256"] == row["checkpoint_sha256"]
                  and qualification["ordered_L_sha256"] == stable(l_ids)
                  and qualification["ordered_U_sha256"] == stable(u_ids)
                  and qualification["gpu_uuid"] == d_contract["gpu_uuid"], (study, seed))
            end = six_rows[seed, arm]
            checkpoint = None
            if arm in "ABC":
                check(d_rows[seed, arm, 333]["checkpoint_sha256"] == row["checkpoint_sha256"]
                      and d_rows[seed, arm, 365]["fit_receipt_sha256"] == end["fit_receipt_sha256"]
                      and same(d_rows[seed, arm, 365][METRIC], row["nrmse_after"]), (study, seed, arm))
                checkpoint = d_rows[seed, arm, 365]["checkpoint_sha256"]
            check(same(end[METRIC], row["nrmse_after"]) and same(end["nrmse_before"], row["nrmse_before"])
                  and end["fit_receipt_sha256"], (study, seed, arm))
            record.update(outcome_checkpoint_sha256=checkpoint, gpu=qualification["gpu_uuid"],
                          evidence=end["fit_receipt_sha256"], qualification="published_fit_index_and_state_verified")
        records.append(transition(study, seed, 333, arm, row["nrmse_before"], row["nrmse_after"],
                                  batch=batch, **record))
    return records


def verify_early_raw(records, partitions):
    """Verify every three-/six-arm row against its archived or explicitly reused fit."""
    import numpy as np

    archive = HERE / "early_archive/receipts.tar.gz"
    INPUTS.add(archive)
    fit_paths = {
        "task_d": f"{OVERNIGHT.name}/task_d/phase_D/rounds",
        "revisions": f"{REVISION.name}/b/rounds",
    }
    public_index = {seed: {int(r["canonical_index"]): r["sample_id"] for r in entries}
                    for seed, entries in partitions.items()}
    checked = {}
    with tarfile.open(archive) as tar:
        def contents(name):
            with tar.extractfile(name) as stream:
                return stream.read()

        for record in records:
            study, seed, arm = (record[field] for field in ("study", "seed", "arm"))
            if study == "Task C":
                continue
            # The original revision summary reuses B for the zero-swap E in seed 887.
            expected_arm = "B" if (study, seed, arm) == ("LLM-first", 887, "E") else arm
            source = "task_d" if expected_arm in ("A", "B", "C") else "revisions"
            key = source, seed, expected_arm
            if key not in checked:
                root = f"{fit_paths[source]}/{expected_arm}-{seed}"
                a, b = f"{root}/round_00", f"{root}/round_01"
                raw_start, raw_end = (contents(f"{step}/fit_receipt.json") for step in (a, b))
                start, end = (json.loads(raw) for raw in (raw_start, raw_end))
                raw_selected = contents(f"{a}/selection_receipt.json")
                selected = json.loads(raw_selected)
                reveal = json.loads(contents(f"{a}/reveal_receipt.json"))
                all_orders = []
                for step, receipt in ((a, start), (b, end)):
                    for name, field in (("labeled_indices.npy", "labeled_ids_hash"),
                                        ("unlabeled_indices.npy", "pool_ids_hash")):
                        data = contents(f"{step}/{name}")
                        check(sha256(data).hexdigest() == receipt["files"][name], (step, name))
                        ids = [public_index[seed][i] for i in np.load(BytesIO(data), allow_pickle=False).tolist()]
                        check(stable(ids) == receipt[field], (step, field))
                        all_orders.append(ids)
                l_ids, u_ids, next_l, next_u = all_orders
                batch = selected["outgoing_ids"]
                check(start["seed"] == end["seed"] == seed and start["active_labels"] == 333
                      and end["active_labels"] == 365 and not end["reused_stage_a"]
                      and start["test_truth_access_count"] == end["test_truth_access_count"]
                      == selected["test_truth_access_count"] == reveal["test_truth_access_count"] == 0
                      and len(l_ids) == 333 and len(u_ids) == 2997 and set(batch) <= set(u_ids)
                      and next_l == l_ids + batch and next_u == [sample for sample in u_ids if sample not in batch]
                      and selected["fit_receipt_sha256"] == sha256(raw_start).hexdigest()
                      and reveal["selection_receipt_sha256"] == sha256(raw_selected).hexdigest()
                      and reveal["selected_ids_ordered_hash"] == stable(batch), root)
                reveal_check(reveal["label_access"], batch)
                fit_check(end["fit"], start["fit"], record["development_ids_sha256"], 365)
                checked[key] = {
                    "source_checkpoint_sha256": start["fit"]["checkpoint_sha256"],
                    "ordered_l_sha256": stable(l_ids),
                    "ordered_u_sha256": stable(u_ids),
                    "batch_ordered_sha256": stable(batch),
                    "initialization_hash": end["fit"]["initialization_hash"],
                    "nrmse_before": start["validation"][METRIC],
                    "nrmse_after": end["validation"][METRIC],
                    "evidence": sha256(raw_end).hexdigest(),
                    "outcome_checkpoint_sha256": end["fit"]["checkpoint_sha256"],
                }
            proof = checked[key]
            for field, val in proof.items():
                current = record.get(field)
                check(current is None or (same(current, val) if field.startswith("nrmse") else current == val),
                      (study, seed, arm, field))
            record["outcome_checkpoint_sha256"] = proof["outcome_checkpoint_sha256"]
            record["qualification"] = "receipt_and_order_verified"
            if expected_arm != arm:
                record["batch_evidence"] = "no_swap_reuses_verified_task_d_B_fit"


def load_dynamics():
    base = DYNAMICS / "results/phase1_fast_DaCCU6"
    transfer = read(base / "completed_gpfs_transfer_receipt.json")
    reference = { (int(row["seed"]), int(row["source_budget"]), row["method"]): row
                 for row in rows(DYNAMICS / "results/phase1_analysis/phase1_paired.csv")}
    manifest = hashes(base / "gpfs_full_sha256.txt")
    check(digest(base / "gpfs_full_sha256.txt") == transfer["gpfs_manifest_sha256"]
          and transfer["verified_outcome_rows"] == len(reference) == 30
          and transfer["test_truth_access_count"] == 0, base)
    records = []
    for seed in SEEDS:
        context = read(base / f"contexts/{seed}/context.json")["contract"]
        for budget in (333, 525):
            here = base / f"seed_{seed}/L{budget}"
            menu, completed, parity = (read(here / name) for name in ("sealed_menu.json", "complete.json", "parity.json"))
            check(menu["seed"] == completed["seed"] == seed and menu["budget"] == completed["budget"] == budget
                  and completed["sealed_menu_sha256"] == digest(here / "sealed_menu.json")
                  and menu["test_truth_access_count"] == 0 and menu["new_candidate_label_access_count"] == 0, here)
            start = read(here / "replay/fit_audit.json")
            check(start["checkpoint_sha256"] == menu["replayed_checkpoint_sha256"]
                  and start["checkpoint_state_hash"] == parity["same_L_state_hash"]
                  and start["validation_ids_hash"] == context["validation_ids_hash"], here)
            for arm in ("replay_best_512", "trajectory_kernel", "trajectory_marginal"):
                path = here / arm
                rec = read(path / "result.json")
                batch = menu["selected"][arm]["ids"]
                path_id = str((path / "result.json").relative_to(base))
                matched = reference[seed, budget, arm]
                check(any(digest(path / "result.json") == v for k, v in manifest.items() if k.endswith(path_id))
                      and rec["seed"] == seed and rec["method"] == arm and rec["source_budget"] == budget
                      and same(rec["candidate"][METRIC], matched["candidate_combined_normalized_rmse"])
                      and same(rec["start"][METRIC], matched["replay_start_combined_normalized_rmse"]), path)
                selection = here / f"selection_{arm}.csv"
                check(digest(selection) == menu["selected"][arm]["csv_sha256"]
                      and [r["sample_id"] for r in rows(selection)] == batch, selection)
                if rec["new_full_fits"]:
                    fit_check(read(path / "model/fit_audit.json"), start, context["validation_ids_hash"], budget + 32)
                    reveal = read(path / "reveal_receipt.json")
                    check(reveal["sealed_menu_sha256"] == completed["sealed_menu_sha256"]
                          and reveal["selected_ids_ordered_hash"] == stable(batch)
                          and reveal["test_truth_access_count"] == 0, path)
                    reveal_check(reveal["label_access"], batch)
                else:
                    check(arm == "replay_best_512" and budget == 525
                          and menu["a0_exact_order"] and parity["archive_state_exact"]
                          and parity["historical_refit_threshold_sensitivity"]["passed"], path)
                records.append(transition("V5 trajectory", seed, budget, arm, rec["start"][METRIC],
                                          rec["candidate"][METRIC], batch=batch,
                                          source_checkpoint_sha256=menu["replayed_checkpoint_sha256"],
                                          source_state_hash=menu["source_state_sha256"],
                                          ordered_l_sha256=menu["ordered_L_sha256"],
                                          ordered_u_sha256=menu["ordered_U_sha256"],
                                          initialization_hash=start["initialization_hash"],
                                          development_ids_sha256=context["validation_ids_hash"],
                                          outcome_checkpoint_sha256=rec["checkpoint_sha256"],
                                          gpu=transfer["physical_gpu_uuid"], evidence=digest(path / "result.json"),
                                          qualification="receipt_and_order_verified"))
    return records


def load_guarded(dynamics):
    base = DYNAMICS / "results/followup_trials"
    seal, complete, transfer = (read(base / name) for name in
                                ("cohort_seal.json", "complete.json", "completed_transfer_receipt.json"))
    check(complete["cohort_seal_sha256"] == digest(base / "cohort_seal.json")
          and transfer["terminal_receipt_sha256"] == digest(base / "complete.json")
          and transfer["completed_arms"] == 20 and transfer["test_truth_read"] == 0
          and transfer["all_menus_and_cohort_sealed_before_first_reveal"], base)
    previous = {row["seed"]: row for row in dynamics if row["budget"] == 525 and row["arm"] == "replay_best_512"}
    records = []
    for seed in SEEDS:
        path = base / f"seed_{seed}"
        menu, end = (read(path / name) for name in ("menu.json", "complete.json"))
        ctx = read(base / f"contexts/{seed}/context.json")["contract"]
        check(seal["menus"][str(seed)] == end["menu_sha256"] == digest(path / "menu.json")
              and complete["cases"][str(seed)] == digest(path / "complete.json")
              and not any(menu[k] for k in ("current_U_labels_read", "direct_risk_reference_labels_read",
                                            "sealed_test_label_access")), path)
        previous_control = previous[seed]
        for arm, value in menu["menu"].items():
            batch = value["ids"]
            result_path = path / arm / "result.json"
            result = read(result_path)
            check(result["menu_sha256"] == end["menu_sha256"]
                  and digest(result_path) == end["arm_results"][arm], result_path)
            if result["new_full_fits"]:
                fit = read(path / arm / "model/fit_audit.json")
                check(fit["initialization_hash"] == previous_control["initialization_hash"]
                      and fit["validation_ids_hash"] == ctx["validation_ids_hash"]
                      and fit["test_labels_used_for_fit_or_checkpoint_selection"] == 0
                      and fit["train_rows"] == 557 and fit["validation_rows"] == 416, result_path)
                revealed = read(path / arm / "reveal.json")
                check(revealed["selected_ids_sha256"] == stable(batch)
                      and revealed["menu_sha256"] == end["menu_sha256"]
                      and revealed["cohort_sha256"] == complete["cohort_seal_sha256"], result_path)
                reveal_check(revealed["access"], batch)
            else:
                check(arm == "current_ivr" and result["reuse"] == "verified_archive_a0"
                      and stable(batch) == previous_control["batch_ordered_sha256"]
                      and result["checkpoint_sha256"] == previous_control["outcome_checkpoint_sha256"]
                      and same(result[METRIC], previous_control["nrmse_after"])
                      and previous_control["ordered_l_sha256"] == menu["ordered_L_sha256"]
                      and previous_control["ordered_u_sha256"] == menu["ordered_U_sha256"], result_path)
            records.append(transition("V5 guarded", seed, 525, arm, end["preselection"][METRIC],
                                      result[METRIC], batch=batch, source_checkpoint_sha256=menu["checkpoint_sha256"],
                                      source_state_hash=previous_control["source_state_hash"],
                                      ordered_l_sha256=menu["ordered_L_sha256"], ordered_u_sha256=menu["ordered_U_sha256"],
                                      initialization_hash=previous_control["initialization_hash"],
                                      development_ids_sha256=ctx["validation_ids_hash"],
                                      outcome_checkpoint_sha256=result["checkpoint_sha256"],
                                      gpu=transfer["gpu_uuid"], evidence=digest(result_path),
                                      qualification="receipt_and_order_verified"))
    return records


def load_stagewise(raw):
    # Local legacy summaries retain fit and checkpoint bindings even when raw B32 is unavailable.
    paths = {
        "Historical Stagewise": (OVERNIGHT / "results/task_b/L813/per_round.csv", "method"),
        "Scientific Stagewise": (REVISION / "results/a/five_seed_with_supplemental_2357/a_per_round.csv", "arm"),
    }
    outputs = []
    for name, (path, arm_field) in paths.items():
        lookup = {(int(x["seed"]), int(x["budget"]), x[arm_field]): x for x in rows(path)}
        for row in raw:
            if row["study"] != name:
                continue
            seed, arm = int(row["seed"]), row["arm"]
            before, after = (lookup[seed, budget, arm] for budget in (525, 557))
            check(before["checkpoint_sha256"] == row["checkpoint_sha256"]
                  and same(before[METRIC], row["nrmse_before"])
                  and same(after[METRIC], row["nrmse_after"]), (name, seed, arm))
            batch = json.loads(row["B32_ordered_ids"]) if row["B32_ordered_ids"] else None
            outputs.append(transition(name, seed, 525, arm, before[METRIC], after[METRIC], batch=batch,
                                      source_checkpoint_sha256=before["checkpoint_sha256"],
                                      outcome_checkpoint_sha256=after["checkpoint_sha256"],
                                      evidence=after.get("fit_receipt_sha256") or str(path.relative_to(ROOT)),
                                      qualification="published_fork_summary_raw_chain_incomplete"))
    return outputs


def local_inputs():
    partitions = {seed: rows(S / f"qgeognn_v2_row_sequential_b32/splits/row_seed_{seed}.csv") for seed in SEEDS}
    raw = rows(MISS / "common_state_retrains.csv")
    v4, initial = load_v4(partitions)
    early = load_early(raw, initial)
    verify_early_raw(early, partitions)
    dynamics = load_dynamics()
    return early + load_stagewise(raw) + v4 + dynamics + load_guarded(dynamics)
