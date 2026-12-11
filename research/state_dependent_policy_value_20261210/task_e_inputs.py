"""Revalidate Task E's completed GPFS metadata and compute optimization repeat contrasts."""
from collections import defaultdict
import csv
from hashlib import sha256
from io import BytesIO
import json
from statistics import mean, stdev
import tarfile

from menu_inputs import HERE, SEEDS, S, V5, INPUTS, METRIC, check, digest, reveal_check, rows, same, stable, transition

ARCHIVE = HERE / "task_e_archive"
BUDGETS = (333, 653, 1005)


def hash_bytes(raw):
    return sha256(raw).hexdigest()


def tar_read(tar, name, expected=None):
    member = tar.getmember(name)
    check(member.isfile(), name)
    with tar.extractfile(member) as fp:
        contents = fp.read()
    if expected:
        check(hash_bytes(contents) == expected, name)
    return contents


def parse(tar, name, expected=None):
    return json.loads(tar_read(tar, name, expected))


def verify_repeat(tar, terminal_hash, primary, hardware):
    root = "utility_repeats"
    complete = parse(tar, f"{root}/complete.json")
    contract = parse(tar, f"{root}/contract.json")
    data = tar_read(tar, f"{root}/repeat_outcomes.csv", complete["data_sha256"])
    check(complete["new_main_like_repeat_fits"] == 24 and complete["test_truth_access_count"] == 0
          and contract["primary_shard_sha256"] == terminal_hash and contract["hardware"] == hardware
          and contract["seeds"] == [157, 2357] and contract["budgets"] == list(BUDGETS)
          and contract["repeat_members"] == [1, 2] and contract["arms"] == ["current_ivr", "random"], root)
    groups = defaultdict(dict)
    records = list(csv.DictReader(data.decode().splitlines()))
    for row in records:
        seed, budget, member = (int(row[k]) for k in ("seed", "source_budget", "member"))
        arm = row["arm"]
        main = primary[seed, budget, arm]
        check(row["outcome_receipt_sha256"] == main["arm_outcome_sha256"]
              and (member != 0 or (same(row[METRIC], main["nrmse_after"])
                                   and row["checkpoint_sha256"] == main["outcome_checkpoint_sha256"])),
              (seed, budget, member, arm))
        check(member not in groups[seed, budget, arm], (seed, budget, member, arm))
        groups[seed, budget, arm][member] = float(row[METRIC])
    results = []
    for seed in contract["seeds"]:
        for budget in BUDGETS:
            ivr, random = (groups[seed, budget, arm] for arm in contract["arms"])
            check(set(ivr) == set(random) == {0, 1, 2}, (seed, budget))
            differences = [ivr[i] - random[i] for i in range(3)]
            results.append({"seed": seed, "budget": budget, "members_per_arm": 3,
                            "current_ivr_sd": stdev(ivr.values()), "random_sd": stdev(random.values()),
                            "ivr_minus_random_member_0": differences[0], "ivr_minus_random_member_1": differences[1],
                            "ivr_minus_random_member_2": differences[2], "paired_difference_mean": mean(differences),
                            "paired_difference_sd": stdev(differences), "paired_range": max(differences) - min(differences),
                            "sign_flip": min(differences) < -1e-10 and max(differences) > 1e-10})
    check(len(records) == 36 and len(groups) == 12, root)
    return results


def load_task_e(output=None):
    import numpy as np

    receipt_path = ARCHIVE / "receipts.tar.gz"
    orders_path = ARCHIVE / "public_orders.tar.gz"
    INPUTS.update((receipt_path, orders_path))
    partitions = {seed: rows(S / f"qgeognn_v2_row_sequential_b32/splits/row_seed_{seed}.csv") for seed in SEEDS}
    output_files = ("batches.csv", "menus.csv", "proxy_diagnostics.csv", "headroom_summary.csv")
    expected = {f"{seed}:{budget}" for seed in SEEDS for budget in BUDGETS}
    base = "batch_utility"
    with tarfile.open(receipt_path) as tar, tarfile.open(orders_path) as orders:
        receipt_raw = tar_read(tar, f"{base}/run_completion.json")
        terminal = json.loads(receipt_raw)
        terminal_hash = hash_bytes(receipt_raw)
        cohort = parse(tar, f"{base}/pre_reveal_cohort.json", terminal["pre_reveal_cohort_sha256"])
        contract = parse(tar, f"{base}/run_contract.json", terminal["run_contract_sha256"])
        formal = parse(tar, "utility_analysis/receipt.json")
        original = formal["shards"][0]
        check(len(formal["shards"]) == 1 and formal["states_complete"] == 15
              and formal["counterfactual_fits"] == terminal["main_fits"] == contract["main_fits_cap"] == 180
              and not formal["required_states_excluded_or_pending"]
              and set(terminal["completed_menu_receipts"]) == set(cohort["menus"]) == expected
              and cohort["contract_sha256"] == terminal["run_contract_sha256"] == original["run_contract_sha256"]
              and original["run_completion_sha256"] == terminal_hash
              and original["pre_reveal_cohort_sha256"] == terminal["pre_reveal_cohort_sha256"]
              and original["verified_complete_states"] == terminal["completed_menu_receipts"]
              and original["worker_code_sha256"] == contract["worker_code_sha256"]
              and original["menu_code_sha256"] == contract["menu_code_sha256"]
              and contract["seeds"] == list(SEEDS) and contract["budgets"] == list(BUDGETS)
              and contract["protocol_sha256"] == digest(V5 / "TASK_E_MENU_PROTOCOL.json")
              and contract["frozen_comprehensive_sha256"] == digest(V5 / "FROZEN_CONFIG.json"), base)
        for record in (terminal, contract, formal):
            check(record["sealed_test_label_access_count"] == 0, "Task E test rights")
        check(terminal["new_llm_calls"] == contract["new_paid_llm_calls"] == formal["new_paid_llm_calls"] == 0,
              "Task E LLM accounting")
        reports = {name: tar_read(tar, f"utility_analysis/{name}", formal["outputs"][name]["sha256"])
                   for name in output_files}
        by_arm = {(int(r["seed"]), int(r["budget"]), r["arm"]): r
                  for r in csv.DictReader(reports["batches.csv"].decode().splitlines())}
        records = {}
        for key in sorted(expected):
            seed, budget = map(int, key.split(":"))
            root = f"{base}/seed_{seed}/L{budget}"
            menu = parse(tar, f"{root}/menu.json", cohort["menus"][key])
            state = menu["source"]
            completed = parse(tar, f"{root}/complete.json", terminal["completed_menu_receipts"][key])
            check(state["seed"] == completed["seed"] == seed and state["budget"] == completed["source_budget"] == budget
                  and completed["completed_refits"] == len(menu["menu"]) == 12
                  and set(completed["arm_files"]) == set(menu["menu"])
                  and not any(menu[f] for f in ("current_U_truth_access_count",
                                  "development_truth_used_for_acquisition", "sealed_test_label_access_count"))
                  and completed["sealed_test_label_access_count"] == 0, root)
            id_by_index = {int(r["canonical_index"]): r["sample_id"] for r in partitions[seed]}
            membership = {r["role"]: set() for r in partitions[seed]}
            for part in partitions[seed]:
                membership[part["role"]].add(part["sample_id"])
            indices = []
            for name in ("labeled_canonical_indices.npy", "unlabeled_canonical_indices.npy"):
                data = tar_read(orders, f"{root}/{name}", menu["files"][name])
                indices.append(np.load(BytesIO(data), allow_pickle=False).tolist())
            l_index, u_index = indices
            l_ids, u_ids = [[id_by_index[i] for i in index] for index in indices]
            dev_hash = stable(sorted(membership["validation"]))
            check(len(l_ids) == budget and len(u_ids) == 3330 - budget
                  and set(l_ids[:333]) == membership["l0"] and set(l_ids[333:] + u_ids) == membership["u0"]
                  and set(l_ids).isdisjoint(u_ids)
                  and stable(l_ids) == state["ordered_labeled_sha256"]
                  and stable(u_ids) == state["ordered_pool_sha256"], root)
            sets = set()
            for arm, entry in menu["menu"].items():
                arm_path = f"{root}/{arm}"
                result_hash = completed["arm_files"][arm]
                result = parse(tar, f"{arm_path}/result.json", result_hash)
                reveal = parse(tar, f"{arm_path}/reveal.json", result["files"]["reveal.json"])
                fit = parse(tar, f"{arm_path}/fit/fit_audit.json", result["files"]["fit/fit_audit.json"])
                archived = by_arm[seed, budget, arm]
                batch = entry["ids"]
                batch_set = stable(sorted(batch))
                positions = entry["positions"]
                check(len(batch) == len(set(batch)) == len(positions) == 32
                      and [u_ids[i] for i in positions] == batch
                      and [u_index[i] for i in positions] == entry["canonical_indices"]
                      and stable(batch) == entry["ordered_ids_sha256"] == result["selected_ids_sha256"]
                      == reveal["selected_ids_sha256"]
                      and entry["set_sha256"] == batch_set == archived["batch_set_sha256"]
                      and batch_set not in sets, arm_path)
                sets.add(batch_set)
                reveal_check(reveal["access"], batch)
                check(result["seed"] == seed and result["source_budget"] == budget and result["arm"] == arm
                      and result["member"] == 0 and result["new_refits"] == 1
                      and result["menu_sha256"] == cohort["menus"][key] == reveal["menu_sha256"] == archived["menu_sha256"]
                      and reveal["cohort_sha256"] == terminal["pre_reveal_cohort_sha256"]
                      and reveal["sealed_test_label_access_count"] == result["sealed_test_label_access_count"]
                      == fit["test_labels_used_for_fit_or_checkpoint_selection"] == 0
                      and fit["train_ids_hash"] == stable(sorted(l_ids + batch))
                      and fit["train_rows"] == budget + 32 and fit["validation_rows"] == 416
                      and fit["validation_ids_hash"] == dev_hash
                      and fit["checkpoint_sha256"] == result["outcome_checkpoint_sha256"]
                      == archived["trained_checkpoint_sha256"] == result["files"]["fit/best.pt"]
                      and result["validation_predictions_sha256"] == result["files"]["validation_predictions.npy"]
                      and archived["hardware_uuid"] == contract["hardware"]["gpu_uuid"], arm_path)
                before, after = (result[name][METRIC] for name in ("formal_before", "formal_after"))
                check(same(before, archived["before_combined"]) and same(after, archived["after_combined"])
                      and same(after, fit["best_validation_combined_normalized_rmse"])
                      and same(before - after, result["formal_nrmse_gain"])
                      and same(before - after, archived["gain_combined"]), arm_path)
                records[seed, budget, arm] = transition(
                    "Task E", seed, budget, arm, before, after, batch=batch,
                    source_checkpoint_sha256=state["source_checkpoint_sha256"],
                    source_state_hash=state["source_checkpoint_state_hash"],
                    source_origin=state["origin"], ordered_l_sha256=state["ordered_labeled_sha256"],
                    ordered_u_sha256=state["ordered_pool_sha256"],
                    initialization_hash=fit["initialization_hash"], development_ids_sha256=dev_hash,
                    training_contract_sha256=state["fixed_training_sha256"],
                    outcome_checkpoint_sha256=fit["checkpoint_sha256"], gpu=contract["hardware"]["gpu_uuid"],
                    evidence=terminal["completed_menu_receipts"][key], arm_outcome_sha256=result_hash,
                    qualification="task_e_formal_raw_verifier_plus_local_receipt_and_order_checks")
        check(set(records) == set(by_arm) and len(records) == 180, "Task E complete panel")
        repeats = verify_repeat(tar, terminal_hash, records, contract["hardware"])
        if output is not None:
            output.mkdir(parents=True, exist_ok=True)
            for name, contents in reports.items():
                (output / name).write_bytes(contents)
            (output / "receipt.json").write_bytes(tar_read(tar, "utility_analysis/receipt.json"))
            (output / "task_e_jobs.tsv").write_bytes(tar_read(tar, "jobs.tsv"))
            (output / "task_e_run_completion.json").write_bytes(receipt_raw)
        return list(records.values()), repeats
