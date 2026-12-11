"""Recompute the L525 horizon comparison from development-only exports."""

import argparse
import csv
import hashlib
import io
import json
import math
import statistics
import subprocess
import tarfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUTPUT = Path(__file__).resolve().parent
OLD = Path("research/llm_numerical_overnight_20261205")
HISTORICAL = OLD / "results/task_b"
NEW = Path("research/llm_numerical_revision_stagewise_20261206")
SCIENTIFIC = NEW / "results/a"
REUSE = Path("research/model_misspecification_scientific_al_20261207/results")
SEEDS = (157, 887, 2357, 6101, 12203)
ARMS = {
    "Historical": ("historical_replay", "handoff_ivr", "handoff_random"),
    "Scientific": ("pure", "switch"),
}
POLICY = {
    "historical_replay": "Historical PureLLM replay",
    "handoff_ivr": "Current-U IVR",
    "handoff_random": "Random",
    "pure": "Scientific PureLLM",
    "switch": "Current-U IVR",
}
SCORE = "combined_normalized_rmse"
ARCHIVE = OUTPUT / "horizon_archive/receipts.tar.gz"
ARCHIVE_SHA256 = "96a406f451ee9b818b219f02e019f940a47234e4809781feac7375d04d6f10ea"


def require(condition, detail):
    if not condition:
        raise ValueError(detail)


def rows(path):
    with (ROOT / path).open(newline="") as source:
        return list(csv.DictReader(source))


def read(path):
    return json.loads((ROOT / path).read_text())


def file_hash(path):
    return hashlib.sha256((ROOT / path).read_bytes()).hexdigest()


def stable(value):
    data = json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(data).hexdigest()


def array_sha256(indices):
    buffer = io.BytesIO()
    np.save(buffer, np.array(indices, dtype=np.int64))
    return hashlib.sha256(buffer.getvalue()).hexdigest()


def original_receipts():
    require(file_hash(ARCHIVE) == ARCHIVE_SHA256, "exported GPFS archive digest")
    permitted = {"fit_receipt.json", "selection_receipt.json", "reveal_receipt.json",
                 "labeled_indices.npy", "unlabeled_indices.npy"}
    records = {}
    with tarfile.open(ARCHIVE, "r:gz") as stream:
        for entry in stream:
            require(entry.isfile() and Path(entry.name).name in permitted and entry.name not in records,
                    ("unexpected archive member", entry.name))
            records[entry.name] = stream.extractfile(entry).read()
    require(len(records) == 300, "expected GPFS archive member count")
    return records


def original_round_path(cohort, seed, arm):
    if cohort == "Scientific":
        root = "a_recovery_2357" if seed == 2357 else "a"
        name = f"B-{seed}" if arm == "pure" else f"IVR-{seed}"
        return f"{NEW.name}/{root}/{arm}/rounds/{name}"
    return f"{OLD.name}/task_b/rounds/{arm}-{seed}"


def verify_original_transition(archive, cohort, seed, arm, split, state, series):
    prefix = original_round_path(cohort, seed, arm)
    current = f"{prefix}/round_06"
    after = f"{prefix}/round_07"
    name = {"pure": "scientific_purellm", "switch": "current_ivr"}.get(arm, arm)
    fit_raw = archive[f"{current}/fit_receipt.json"]
    new_fit_raw = archive[f"{after}/fit_receipt.json"]
    choice_raw = archive[f"{current}/selection_receipt.json"]
    reveal_raw = archive[f"{current}/reveal_receipt.json"]
    old, new, selection, reveal = (json.loads(raw) for raw in (fit_raw, new_fit_raw, choice_raw, reveal_raw))
    post_selection = json.loads(archive[f"{after}/selection_receipt.json"])
    old_fit, new_fit = old["fit"], new["fit"]
    old_fields = ("method", "seed", "round", "active_labels", "labeled_ids_hash", "pool_ids_hash",
                  "test_truth_access_count")
    require(tuple(old[field] for field in old_fields) == (
        name, seed, 6, 525, state["ordered_L_sha256"], state["ordered_U_sha256"], 0
    ), (prefix, "L525 published identity"))
    require(all(all(record[field] == old[field] for field in old_fields)
                for record in (selection, reveal)), (prefix, "fit/selection/reveal identity"))
    require((new["method"], new["seed"], new["round"], new["active_labels"],
             new["test_truth_access_count"], new["reused_stage_a"]) == (name, seed, 7, 557, 0, False),
            (prefix, "new L557 main fit"))
    fit_digest = hashlib.sha256(fit_raw).hexdigest()
    after_fit_digest = hashlib.sha256(new_fit_raw).hexdigest()
    require(selection["fit_receipt_sha256"] == fit_digest
            and post_selection["fit_receipt_sha256"] == after_fit_digest
            and all(post_selection[field] == new[field] for field in old_fields),
            (prefix, "original fit receipt hashes"))
    if cohort == "Scientific":
        handoff = read(state["state_receipt"])
        if arm == "pure":
            require(fit_digest == handoff["files"]["fit_receipt.json"], (prefix, "original handoff fit"))
        else:
            require(old["source_fit_receipt_sha256"] == file_hash(state["state_receipt"]),
                    (prefix, "original IVR handoff manifest"))
    contract = selection["acquisition_contract"]
    require((contract["outer_seed"], contract["method"], contract["source_round"]) == (seed, name, 6)
            and contract["source_checkpoint_sha256"] == old_fit["checkpoint_sha256"] == state["checkpoint_sha256"]
            and old_fit["checkpoint_state_hash"] == state["checkpoint_tensor_sha256"],
            (prefix, "acquisition checkpoint and tensor digest"))
    if "ordered_reference_ids_hash" in contract:
        require(contract["ordered_labeled_ids_hash"] == old["labeled_ids_hash"]
                and contract["ordered_pool_ids_hash"] == contract["ordered_reference_ids_hash"] == old["pool_ids_hash"]
                and contract["source_checkpoint_state_hash"] == old_fit["checkpoint_state_hash"],
                (prefix, "Current-U selection support"))
    batch = selection["outgoing_ids"]
    batch_set = set(batch)
    batch_hash = stable(batch)
    reveal_fields = reveal["label_access"]
    require(len(batch) == len(batch_set) == 32
            and batch_hash == contract["selected_ids_ordered_hash"] == reveal["selected_ids_ordered_hash"]
            and hashlib.sha256(choice_raw).hexdigest() == reveal["selection_receipt_sha256"]
            and reveal_fields["requested_ids_hash"] == stable(sorted(batch))
            and (reveal_fields["requested_rows"], reveal_fields["roles"], reveal_fields["purpose"],
                 reveal_fields["acquisitions_frozen"]) == (32, "u0", "after_acquisition_fit", True),
            (prefix, "exact selected and revealed B32"))

    index = {int(row["canonical_index"]): row["sample_id"] for row in split}
    identities = {role: [row["sample_id"] for row in split if row["role"] == role]
                  for role in ("l0", "u0", "validation")}
    orders = []
    dev_order_hash = array_sha256([int(row["canonical_index"]) for row in split if row["role"] == "validation"])
    for directory, fit_receipt, budget in ((current, old, 525), (after, new, 557)):
        pair = []
        for source, field in (("labeled", "labeled_ids_hash"), ("unlabeled", "pool_ids_hash")):
            filename = f"{source}_indices.npy"
            raw = archive[f"{directory}/{filename}"]
            require(hashlib.sha256(raw).hexdigest() == fit_receipt["files"][filename], (directory, filename))
            ordered = [index[int(value)] for value in np.load(io.BytesIO(raw), allow_pickle=False)]
            require(stable(ordered) == fit_receipt[field], (directory, field))
            pair.append(ordered)
        labeled, pool = pair
        fit = fit_receipt["fit"]
        require((len(labeled), len(pool)) == (budget, 3330 - budget)
                and len(set(labeled + pool)) == 3330
                and labeled[:333] == identities["l0"]
                and set(labeled + pool) == set(identities["l0"] + identities["u0"]),
                (directory, "ordered train and candidate support"))
        require(fit["train_ids_hash"] == stable(sorted(labeled))
                and fit["validation_ids_hash"] == state["development_membership_sha256"]
                and fit_receipt["files"]["validation_indices.npy"] == dev_order_hash
                and (fit["train_rows"], fit["validation_rows"]) == (budget, 416)
                and fit["initialization_seed"] == state["initialization_seed"]
                and fit["initialization_hash"] == state["initialization_state_sha256"]
                and fit.get("member", 0) == 0 and fit["model_variant"] == "qgeognn_v2"
                and fit["test_labels_used_for_fit_or_checkpoint_selection"] == 0,
                (directory, "fixed initialization and evaluation support"))
        require(fit["checkpoint_sha256"] == series[budget]["checkpoint_sha256"]
                and all(math.isclose(fit_receipt["validation"][field], float(series[budget][field]),
                                     rel_tol=0, abs_tol=1e-14) for field in (SCORE, "V1_rmse", "V2_rmse")),
                (directory, "published development outcome"))
        orders.append((labeled, pool))
    (l_before, u_before), (l_after, u_after) = orders
    require(batch_set <= set(u_before)
            and l_after == l_before + batch
            and u_after == [candidate for candidate in u_before if candidate not in batch_set],
            (prefix, "new L/U reconstructed from exact revealed B32"))
    return batch, {
        "receipt_root": prefix,
        "source_fit_receipt_sha256": fit_digest,
        "fit_receipt_sha256": after_fit_digest,
        "selection_receipt_sha256": hashlib.sha256(choice_raw).hexdigest(),
        "reveal_receipt_sha256": hashlib.sha256(reveal_raw).hexdigest(),
        "outcome_fit_contract_sha256": new_fit["fit_contract_hash"],
        "outcome_epochs_run": new_fit["epochs_run"],
        "outcome_best_epoch": new_fit["best_epoch"],
        "outcome_training_seconds": new_fit["training_seconds"],
    }


def git_blob(commit, path):
    return subprocess.check_output(["git", "show", f"{commit}:{path}"], cwd=ROOT)


def qualified_historical_batches(archive, proof):
    seed = proof["seed"]
    origin = proof["historical_purellm_A7_M2_with_external_repairs"]
    require(file_hash(proof["split"]) == proof["split_file_sha256"], (seed, "split bytes"))
    split = rows(proof["split"])
    identities = {role: [row["sample_id"] for row in split if row["role"] == role]
                  for role in ("l0", "u0", "validation")}
    labeled, pool, dev = (identities[role] for role in ("l0", "u0", "validation"))
    require((len(labeled), len(pool), len(dev)) == (333, 2997, 416), (seed, "split support"))
    require(len(set(labeled + pool + dev)) == 3746, (seed, "non-overlapping data roles"))
    require(stable(labeled) == proof["initial_ordered_L_sha256"]
            and stable(pool) == proof["initial_ordered_U_sha256"]
            and stable(sorted(dev)) == proof["development_ids_membership_sha256"], (seed, "split ID digests"))

    # Check the archived checkpoint member as opaque bytes. No tensor deserialization.
    shard = f"archives/seed_{seed}_fits_00-12.tar.gz"
    shard_data = git_blob(archive["archive_commit"], f"{archive['archive_root']}/{shard}")
    require(hashlib.sha256(shard_data).hexdigest() == origin["archive_shards"][shard], (seed, "Git archive integrity"))
    with tarfile.open(fileobj=io.BytesIO(shard_data), mode="r:gz") as stream:
        weight = stream.extractfile(origin["checkpoint_member"]).read()
    require(hashlib.sha256(weight).hexdigest() == origin["checkpoint_sha256"], (seed, "raw L525 checkpoint"))

    selection_path = f"{archive['archive_root']}/selections/seed_{seed}_accepted_rounds.jsonl"
    selections = [json.loads(raw) for raw in git_blob(archive["archive_commit"], selection_path).splitlines()]
    require(len(selections) >= 15, (seed, "historical continuing batches"))
    for round_index, selection in enumerate(selections[:7]):
        start = 333 + 32 * round_index
        end = start + 32
        require((selection["seed"], selection["labels_before"], selection["labels_after"]) == (seed, start, end),
                (seed, "historical selection identity", round_index))
        batch = [choice["frozen_candidate_id"] for choice in selection["ordered_choices"]]
        require(len(set(batch)) == 32 and set(batch) <= set(pool), (seed, "historical batch uses current U", start))
        if end == 557:
            break
        require(stable(batch) == origin["archived_feedback_and_freeze_by_postfit_budget"][str(end)]["ordered_batch_sha256"],
                (seed, "historical acquired order", end))
        labeled += batch
        pool = [candidate for candidate in pool if candidate not in batch]
    require((len(labeled), len(pool)) == (525, 2805) and stable(labeled) == origin["ordered_L_sha256"]
            and stable(pool) == origin["ordered_U_sha256"], (seed, "L525 ordered IDs"))
    require(selections[6]["provenance"]["previous_checkpoint_sha256"] == origin["checkpoint_sha256"],
            (seed, "L557 historical proposal source"))
    random_order = np.random.default_rng(proof["registered_random_trajectory_seed"]).permutation(len(pool))
    random_batch = [pool[index] for index in random_order[:32]]
    return pool, batch, random_batch, split


def measure_trajectory(source, seed, arm, arm_col, maximum, state):
    records = {int(row["budget"]): row for row in source
               if int(row["seed"]) == seed and row[arm_col] == arm and 525 <= int(row["budget"]) <= maximum}
    require(set(records) == set(range(525, maximum + 1, 32)), (seed, arm, "complete B32 grid"))
    for node, row in records.items():
        score = float(row[SCORE])
        normalized = math.sqrt(0.5 * sum((float(row[f"{end}_rmse"]) / state[f"scale_{end}_ml"]) ** 2
                                        for end in ("V1", "V2")))
        require(row["all_outputs_finite"] == "True" and math.isclose(score, normalized, abs_tol=1e-12),
                (seed, arm, node, "development scales"))
        if node > 525:
            require(int(row["new_fit"]) == 1 and len(row["checkpoint_sha256"]) == 64,
                    (seed, arm, node, "real fit"))
    require(records[525]["checkpoint_sha256"] == state["checkpoint_sha256"], (seed, arm, "checkpoint common start"))
    return records


def scientific_state(seed, proof, split):
    supplemental = seed == 2357
    folder = SCIENTIFIC / ("recovery_2357_L653" if supplemental else "final_L653")
    execution = read(folder / "a_execution_receipt.json")
    handoff_path = folder / ("handoff_seed2357.json" if supplemental else f"handoffs/{seed}.json")
    handoff = read(handoff_path)
    contract_sha = file_hash(folder / "a_contract.json")
    require(execution["execution_contract_sha256"] == contract_sha == handoff["study_contract_sha256"]
            and handoff["active_labels"] == 525 and handoff["seed"] == seed
            and handoff["method"] == "scientific_purellm"
            and execution["test_truth_access_count"] == handoff["test_truth_access_count"] == 0,
            (seed, "scientific execution and anchor binding"))
    if supplemental:
        require(execution["status"] == "COMPLETE" and execution["handoff_sha256"] == file_hash(handoff_path)
                and execution["new_L525_checkpoint_sha256"] == handoff["checkpoint_sha256"]
                and execution["new_completion_sha256"] == file_hash(folder / "a_recovery_complete.json")
                and execution["original_terminal_failure_sha256"]
                == file_hash(SCIENTIFIC / "final_L653/terminal_failures/2357.json"),
                (seed, "supplemental binding"))
        assert_terminal = execution["terminal_fit_receipts_sha256"]
    else:
        require(execution["status"] == "PARTIAL" and set(execution["completed_seeds"]) == set(SEEDS) - {2357},
                (seed, "original planned vs sealed cohort"))
        assert_terminal = {}
        for arm, filename in (("A1", "a1_eligible_complete.json"), ("A2", "a2_eligible_complete.json")):
            key = "pure" if arm == "A1" else "switch"
            completion = read(folder / filename)
            require(execution["eligible_completion_sha256"][key] == file_hash(folder / filename)
                    and seed in completion["completed_seeds"] and completion["gpu_uuid"] == execution["gpu_uuid"],
                    (seed, arm, "eligible seal"))
            assert_terminal[arm] = completion["terminal_fit_receipts_sha256"][str(seed)]
    train = handoff["training_contract"]
    typed_split = {key: [int(row[key]) if key in ("canonical_index", "outer_seed") else row[key] for row in split]
                   for key in split[0]}
    dev_sha = array_sha256([int(row["canonical_index"]) for row in split if row["role"] == "validation"])
    require(train["split_sha256"] == stable(typed_split)
            and dev_sha == handoff["files"]["validation_indices.npy"]
            and train["seed"] == proof["fit_shuffle_seed"] and train["outer_seed"] == seed
            and not train["test_during_training"] and train["checkpoint_selection"] == "validation_combined_normalized_rmse"
            and handoff["target_scales"] == proof["endpoint_scale_ml"],
            (seed, "scientific training, support and scales"))
    return folder, {
        "checkpoint_sha256": handoff["checkpoint_sha256"],
        "checkpoint_tensor_sha256": handoff["checkpoint_state_hash"],
        "ordered_L_sha256": handoff["labeled_ids_hash"],
        "ordered_U_sha256": handoff["pool_ids_hash"],
        "fit_or_study_contract_sha256": contract_sha,
        "training_config_sha256": stable(train),
        "physical_gpu_uuid": execution["gpu_uuid"],
        "development_array_sha256": handoff["files"]["validation_indices.npy"],
        "state_receipt": str(handoff_path),
        "execution_receipt": str(folder / "a_execution_receipt.json"),
        "checkpoint_evidence": "attached manifest, matched to both exported model rows",
        "ordered_LU_evidence": "raw sealed index arrays matched to the handoff for both arms",
        "terminal_receipts": json.dumps(assert_terminal, sort_keys=True, separators=(",", ":")),
    }


def collect():
    archive = read(OLD / "stagewise_anchor_evidence.json")
    gpfs = original_receipts()
    old_execution_path = HISTORICAL / "L813_execution_receipt.json"
    old_execution = read(old_execution_path)
    old_status = old_execution["status"]
    require(old_status["status"] == "COMPLETE" and old_status["main_fits"] == 180
            and old_status["test_truth_access_count"] == 0 and old_status["new_llm_calls"] == 0
            and old_execution["ledger"]["qualifications/bridge_attempts"]["unique"] == 0,
            "Historical Task B formal receipt")
    overlap = {row["seed"]: row for row in read(NEW / "mechanism/l525_state_overlap.json")["states"]}
    inputs = {(row["study"].split()[0], int(row["seed"]), row["arm"]): row
              for row in rows(REUSE / "common_state_retrains.csv") if row["study"].endswith("Stagewise")}
    old_source = rows(HISTORICAL / "L813/per_round.csv")
    states, nodes, menus, controls, trajectories = [], [], [], [], {}
    for proof in archive["seeds"]:
        seed = proof["seed"]
        pool, replay, random, split = qualified_historical_batches(archive, proof)
        old = proof["historical_purellm_A7_M2_with_external_repairs"]
        initial = {
            "state_budget": 525,
            "seed": seed,
            "initialization_seed": proof["initialization_seed"],
            "initialization_state_sha256": proof["initialization_state_sha256"],
            "training_shuffle_seed": proof["fit_shuffle_seed"],
            "split_file_sha256": proof["split_file_sha256"],
            "development_rows": 416,
            "development_membership_sha256": proof["development_ids_membership_sha256"],
            **{f"scale_{end}_ml": proof["endpoint_scale_ml"][end] for end in ("V1", "V2")},
        }
        historical = {
            "checkpoint_sha256": old["checkpoint_sha256"],
            "checkpoint_tensor_sha256": old["checkpoint_state_sha256"],
            "ordered_L_sha256": old["ordered_L_sha256"],
            "ordered_U_sha256": old["ordered_U_sha256"],
            "fit_or_study_contract_sha256": old["fit_contract_sha256"],
            "training_config_sha256": proof["training_config_sha256"],
            "physical_gpu_uuid": old_status["gpu_uuid"],
            "development_array_sha256": array_sha256(
                [int(row["canonical_index"]) for row in split if row["role"] == "validation"]),
            "state_receipt": str(OLD / "stagewise_anchor_evidence.json"),
            "execution_receipt": str(old_execution_path),
            "checkpoint_evidence": "raw Git archive member SHA-256, matches three L525 model rows",
            "ordered_LU_evidence": "reconstructed from frozen split and six accepted ordered B32 batches",
            "terminal_receipts": json.dumps({arm: old_execution["terminal_fit_receipts"][f"{arm}-{seed}"]["fit_receipt_sha256"]
                                              for arm in ARMS["Historical"]}, sort_keys=True, separators=(",", ":")),
        }
        scientific_folder, scientific = scientific_state(seed, proof, split)
        require(historical["checkpoint_sha256"] != scientific["checkpoint_sha256"]
                and historical["ordered_L_sha256"] != scientific["ordered_L_sha256"]
                and historical["ordered_U_sha256"] != scientific["ordered_U_sha256"], (seed, "origin distinction"))
        if seed != 2357:
            witness = overlap[seed]
            require(witness["status"] == "SEALED_AND_ORDER_VERIFIED"
                    and witness["historical_checkpoint_sha256"] == historical["checkpoint_sha256"]
                    and witness["revised_checkpoint_sha256"] == scientific["checkpoint_sha256"]
                    and witness["historical_ordered_hashes"] == {"L": historical["ordered_L_sha256"], "U": historical["ordered_U_sha256"]}
                    and witness["revised_ordered_hashes"] == {"L": scientific["ordered_L_sha256"], "U": scientific["ordered_U_sha256"]},
                    (seed, "independent L525 archive audit"))
        choices = (
            ("Historical", historical, old_source, "method", 813, HISTORICAL / "L813/per_round.csv"),
            ("Scientific", scientific, rows(scientific_folder / "a_per_round.csv"), "arm", 653,
             scientific_folder / "a_per_round.csv"),
        )
        for cohort, receipt, source, arm_col, maximum, source_path in choices:
            state = {"cohort": cohort, "last_sealed_budget": maximum, **initial, **receipt}
            states.append(state)
            for arm in ARMS[cohort]:
                series = measure_trajectory(source, seed, arm, arm_col, maximum, state)
                if cohort == "Historical":
                    require(old_status["progress"][f"{arm}-{seed}"]["main_fits"] == 9
                            and old_status["progress"][f"{arm}-{seed}"]["fit_sealed"]
                            and math.isclose(float(series[813][SCORE]),
                                             old_execution["terminal_fit_receipts"][f"{arm}-{seed}"][SCORE], abs_tol=1e-14),
                            (seed, arm, "historical trajectory seal"))
                trajectories[cohort, seed, arm] = series
                for node, row in series.items():
                    nodes.append({"cohort": cohort, "seed": seed, "arm": arm, "budget": node,
                                  **{key: row[key] for key in (SCORE, "V1_rmse", "V2_rmse", "checkpoint_sha256", "new_fit")},
                                  "source_csv": str(source_path)})
                crosscheck = inputs[cohort, seed, arm]
                require(crosscheck["checkpoint_sha256"] == state["checkpoint_sha256"]
                        and math.isclose(float(crosscheck["nrmse_after"]), float(series[557][SCORE]), abs_tol=1e-14)
                        and math.isclose(float(crosscheck["nrmse_before"]), float(series[525][SCORE]), abs_tol=1e-14),
                        (seed, cohort, arm, "one-step audit crosscheck"))
                batch, binding = verify_original_transition(gpfs, cohort, seed, arm, split, state, series)
                archived_order = {"historical_replay": replay, "handoff_random": random}.get(arm)
                if archived_order is not None:
                    require(batch == archived_order and set(batch) <= set(pool), (seed, arm, "archived batch order"))
                if crosscheck["B32_ordered_ids"]:
                    require(batch == json.loads(crosscheck["B32_ordered_ids"])
                            and stable(batch) == crosscheck["B32_ordered_hash"], (seed, arm, "published batch hash"))
                menus.append({
                    "origin": cohort, "seed": seed, "budget": 525, "arm": arm, "policy": POLICY[arm],
                    "source_checkpoint_sha256": state["checkpoint_sha256"],
                    "source_state_hash": state["checkpoint_tensor_sha256"],
                    "post_checkpoint_sha256": series[557]["checkpoint_sha256"],
                    "ordered_l_sha256": state["ordered_L_sha256"], "ordered_u_sha256": state["ordered_U_sha256"],
                    "initialization_hash": state["initialization_state_sha256"],
                    "development_ids_sha256": state["development_membership_sha256"],
                    "training_config_sha256": state["training_config_sha256"],
                    "execution_receipt": state["execution_receipt"],
                    "gpu": state["physical_gpu_uuid"],
                    "batch_ordered_sha256": stable(batch),
                    "batch_set_sha256": stable(sorted(batch)),
                    "batch_ids": json.dumps(batch, separators=(",", ":")),
                    "batch_evidence": "raw GPFS fit, selection, reveal and ordered index arrays",
                    "qualification": "receipt_and_order_verified",
                    **binding,
                    "nrmse_before": series[525][SCORE], "nrmse_after": series[557][SCORE],
                    "source_csv": str(source_path),
                })
        own = proof["current_U_gradient_IVR_own_path"]
        own_state = {**initial, "checkpoint_sha256": own["L525_checkpoint_sha256"],
                     "checkpoint_tensor_sha256": own["L525_checkpoint_state_sha256"],
                     "ordered_L_sha256": own["ordered_L_sha256"], "ordered_U_sha256": own["ordered_U_sha256"]}
        own_series = measure_trajectory(old_source, seed, "current_ivr", "method", 813, own_state)
        own_batch, binding = verify_original_transition(gpfs, "IVR", seed, "current_ivr", split, own_state, own_series)
        require(stable(own_batch) == own["L525_B32_ordered_ids_sha256"],
                (seed, "archived IVR-origin B32 on original and Task B card"))
        controls.append({
            "seed": seed, "origin": "IVR own path", "state_budget": 525, **own_state,
            "gpu": old_status["gpu_uuid"], "batch_ordered_sha256": stable(own_batch),
            "batch_ids": json.dumps(own_batch, separators=(",", ":")),
            "nrmse_before": own_series[525][SCORE], "nrmse_after": own_series[557][SCORE],
            "outcome_checkpoint_sha256": own_series[557]["checkpoint_sha256"], **binding,
        })
    require({row["seed"] for row in states} == set(SEEDS) and len(states) == 10, "expected state denominator")
    for (cohort, seed, arm), series in trajectories.items():
        baseline = trajectories[cohort, seed, ARMS[cohort][0]]
        require(all(series[525][metric] == baseline[525][metric] for metric in (SCORE, "V1_rmse", "V2_rmse")),
                (cohort, seed, arm, "same baseline evaluation"))
    return states, nodes, menus, controls, trajectories


def aulc(series, end):
    scores = [float(series[node][SCORE]) for node in range(525, end + 1, 32)]
    return sum((first + second) / 2 for first, second in zip(scores, scores[1:])) / (len(scores) - 1)


def choice(delta, base, comparator):
    if math.isclose(delta, 0, abs_tol=1e-12):
        return "tie"
    return base if delta > 0 else comparator


def paired(trajectories):
    output = []
    published = {(row["cohort"].title(), int(row["seed"]), row["comparator"], int(row["end_budget"])): row
                 for row in rows(REUSE / "reuse_stagewise_paired_windows.csv")}
    for cohort, arms in ARMS.items():
        base = arms[0]
        for compare in arms[1:]:
            for seed in SEEDS:
                baseline = trajectories[cohort, seed, base]
                comparator = trajectories[cohort, seed, compare]
                one_round = float(comparator[557][SCORE]) - float(baseline[557][SCORE])
                first_winner = choice(one_round, base, compare)
                for window in (557, 653, 813):
                    if window not in baseline:
                        continue
                    left, right = float(baseline[window][SCORE]), float(comparator[window][SCORE])
                    base_area, compare_area = aulc(baseline, window), aulc(comparator, window)
                    terminal, area = right - left, compare_area - base_area
                    term_winner, area_winner = choice(terminal, base, compare), choice(area, base, compare)
                    known = published[cohort, seed, compare, window]
                    for value, key in ((terminal, "terminal_delta_nrmse"), (area, "local_delta_aulc")):
                        require(math.isclose(value, float(known[key]), abs_tol=1e-9), (cohort, seed, compare, window, key))
                    output.append({
                        "cohort": cohort, "seed": seed, "baseline": base, "comparator": compare,
                        "start_budget": 525, "end_budget": window, "first_step_winner": first_winner,
                        "first_step_delta_nrmse": one_round, "terminal_winner": term_winner, "aulc_winner": area_winner,
                        "baseline_terminal_nrmse": left, "comparator_terminal_nrmse": right, "terminal_delta_nrmse": terminal,
                        "terminal_delta_pct_of_baseline": 100 * terminal / left,
                        "baseline_local_aulc": base_area, "comparator_local_aulc": compare_area, "local_delta_aulc": area,
                        "first_vs_terminal_reversal": first_winner != term_winner,
                        "first_vs_aulc_reversal": first_winner != area_winner,
                        "terminal_vs_aulc_disagreement": term_winner != area_winner,
                        "regret_terminal_if_commit_to_first_winner": abs(terminal) if first_winner != term_winner else 0.0,
                        "regret_aulc_if_commit_to_first_winner": abs(area) if first_winner != area_winner else 0.0,
                        "terminal_delta_V1_rmse_ml": float(comparator[window]["V1_rmse"]) - float(baseline[window]["V1_rmse"]),
                        "terminal_delta_V2_rmse_ml": float(comparator[window]["V2_rmse"]) - float(baseline[window]["V2_rmse"]),
                    })
    return output


def summary(pairs):
    output = []
    for group in sorted({(row["cohort"], row["comparator"], row["end_budget"]) for row in pairs}):
        cohort, compare, window = group
        samples = [row for row in pairs if (row["cohort"], row["comparator"], row["end_budget"]) == group]
        for kind, key in (("terminal", "terminal_delta_nrmse"), ("aulc", "local_delta_aulc")):
            values = [row[key] for row in samples]
            omitted = {row["seed"]: statistics.mean([value for j, value in enumerate(values) if i != j])
                       for i, row in enumerate(samples)}
            output.append({
                "cohort": cohort, "comparator": compare, "end_budget": window, "readout": kind,
                "planned_seeds": len(SEEDS), "paired_seeds": len(values), "comparator_wins": sum(value < 0 for value in values),
                "mean_delta": statistics.mean(values), "median_delta": statistics.median(values),
                "first_step_winner_agreement": sum(row["first_step_winner"] == row[f"{kind}_winner"] for row in samples),
                "mean_regret_commit_to_first_winner": statistics.mean(
                    row[f"regret_{kind}_if_commit_to_first_winner"] for row in samples),
                "mean_regret_always_use_comparator": statistics.mean(max(0, value) for value in values),
                "leave_one_seed_out_mean_delta": json.dumps(omitted, separators=(",", ":")),
            })
    return output


def plot(nodes, target):
    import matplotlib.pyplot as plt

    colors = dict(zip(SEEDS, ("#1976a3", "#7356a6", "#b34735", "#317d69", "#aa7000")))
    fig, panels = plt.subplots(1, 2, figsize=(11, 4.1), sharey=True, layout="constrained")
    for panel, (cohort, arms) in zip(panels, ARMS.items()):
        panel.axhline(0, color="#767682", linewidth=1.0)
        panel.axvline(557, color="#bcbcc6", linewidth=1.0, linestyle="--")
        panel.set_title(f"{cohort} L525 origin", loc="left", fontweight="bold")
        panel.set_xlabel("Labeled rows")
        panel.grid(axis="y", linewidth=0.5, alpha=0.35)
        for seed, color in colors.items():
            outcomes = {arm: {row["budget"]: float(row[SCORE]) for row in nodes
                              if row["cohort"] == cohort and row["seed"] == seed and row["arm"] == arm}
                        for arm in arms[:2]}
            x = list(outcomes[arms[0]])
            panel.plot(x, [outcomes[arms[1]][budget] - outcomes[arms[0]][budget] for budget in x],
                       marker="o", markersize=3.6, color=color, label=str(seed), linewidth=1.35)
        panel.set_xticks([value for value in (525, 557, 653, 717, 813) if value <= max(x)])
    panels[0].set_ylabel("Development NRMSE (IVR − continued LLM)")
    panels[1].legend(title="Seed", frameon=False, fontsize=8, ncol=1, loc="lower left")
    fig.savefig(target, dpi=180)
    plt.close(fig)


def save(path, contents):
    with path.open("w", newline="") as target:
        writer = csv.DictWriter(target, fieldnames=contents[0])
        writer.writeheader()
        writer.writerows(contents)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--skip-plot", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    states, nodes, menus, controls, trajectories = collect()
    pairs = paired(trajectories)
    for name, contents in (("horizon_state_receipts", states), ("horizon_nodes", nodes),
                           ("horizon_l557_menu", menus), ("horizon_paired", pairs),
                           ("horizon_reverse_ivr_controls", controls),
                           ("horizon_summary", summary(pairs))):
        save(args.output / f"{name}.csv", contents)
    if not args.skip_plot:
        plot(nodes, args.output / "horizon_ivrswitch_delta.png")


if __name__ == "__main__":
    main()
