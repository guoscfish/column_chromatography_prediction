"""Audit archived L429 origins and matched A1 prefixes without fitting or opening labels.

Stream the script over an already trusted SSH session with `python -B - audit`.
Use `compare` locally to match the receipt digests to the published indexes.
"""
from argparse import ArgumentParser
import csv
from hashlib import file_digest, sha256
import json
from math import isclose, isfinite
from pathlib import Path

import numpy as np

SEEDS = (157, 887, 2357, 6101, 12203)
N, S = "current_ivr", "scientific_purellm"
TASK_D = Path("llm_numerical_overnight_20261205/task_d")
A1 = Path("llm_numerical_revision_stagewise_20261206/a")
V3 = Path("numerical_al_v3_long_horizon_20261129/trajectories_a100")
SPLITS = Path("studies/active_learning/qgeognn_v2_row_sequential_b32/splits")
ROLE_COUNTS = {"l0": 333, "u0": 2997, "validation": 416, "test": 417}
TASK_D_REPORT = Path("research/llm_numerical_overnight_20261205/results/task_d/formal_L429_20261206")
A1_REPORT = Path("research/llm_numerical_revision_stagewise_20261206/results/a/cohort_L493")
V3_REPORT = Path("studies/active_learning/numerical_al_v3_long_horizon_20261129/reports/sealed_L1485")
FIT_ARTIFACTS = frozenset({
    "labeled_indices.npy", "unlabeled_indices.npy", "validation_indices.npy", "latent.npy",
    "validation_predictions.npy", "model/best.pt", "model/fit_audit.json", "model/history.csv",
    "model/predictions.csv.gz", "model/timing.json", "model/training_progress.json",
})
SELECTION_ARTIFACTS = frozenset({
    "selected_predictions.npy", "acquisition_artifacts/contract.json", "acquisition_artifacts/gradient_bank.npy",
    "acquisition_artifacts/score_trace.json", "acquisition_artifacts/selected_next_batch.csv",
    "acquisition_artifacts/singleton_scores.csv", "acquisition_artifacts/executed_batch.json",
    "acquisition_artifacts/proposal_receipt.json",
})
SNAPSHOT_ARTIFACTS = frozenset({
    "fit_audit.json", "llm_state.json", "memory.json", "observed_feedback.json", "predictions.csv.gz",
})


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    with path.open("rb") as handle:
        return file_digest(handle, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def digest(value):
    data = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)
    return sha256(data.encode()).hexdigest()


def csv_rows(path):
    with path.open(newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def verify_files(directory, checksums, allowed):
    require(bool(checksums) and checksums.keys() <= allowed, f"unexpected artifact role at {directory.name}")
    for name, expected in checksums.items():
        path = directory / name
        require(path.resolve().is_relative_to(directory.resolve()) and sha(path) == expected,
                f"artifact checksum mismatch: {name}")


def split_rows(directory, seed):
    path = directory / f"row_seed_{seed}.csv"
    manifest = next(x for x in read(directory / "split_manifest.json")["splits"] if x["outer_seed"] == seed)
    split_sha = sha(path)
    require(split_sha == manifest["sha256"], "split bytes differ from the split manifest")
    rows = csv_rows(path)
    require([int(row["canonical_index"]) for row in rows] == list(range(sum(ROLE_COUNTS.values())))
            and {int(row["outer_seed"]) for row in rows} == {seed}, "split seed or index coordinates changed")
    ids = np.asarray([row["sample_id"] for row in rows])
    require(len(set(ids)) == len(ids), "split has repeated identities")
    roles = {role: np.asarray([index for index, row in enumerate(rows) if row["role"] == role])
             for role in ROLE_COUNTS}
    for role, indices in roles.items():
        require(len(indices) == ROLE_COUNTS[role] and digest(sorted(ids[indices].tolist()))
                == manifest[f"{role}_ids_hash"], f"split role mismatch: {role}")
    return split_sha, ids, roles


def fit_at(directory, *, ids, labeled, pool, validation, seed, method, index, origin, source):
    path = directory / "fit_receipt.json"
    record = read(path)
    fit = record["fit"]
    expected = {
        "seed": seed, "method": method, "round": index, "active_labels": 333 + 32 * index,
        "labeled_ids_hash": digest(ids[labeled].tolist()), "pool_ids_hash": digest(ids[pool].tolist()),
        "test_truth_access_count": 0, "reused_stage_a": origin,
    }
    require(all(record[key] == value for key, value in expected.items())
            and record["validation"]["all_outputs_finite"] is True and len(labeled) == expected["active_labels"],
            f"fit identity or ordered partition differs at R{index}")
    verify_files(directory, record["files"], FIT_ARTIFACTS)
    for filename, indices in (("labeled_indices.npy", labeled), ("unlabeled_indices.npy", pool),
                              ("validation_indices.npy", validation)):
        require(filename in record["files"] and np.array_equal(np.load(directory / filename, allow_pickle=False), indices),
                f"ordered fit support mismatch: {filename}")
    require(record["files"]["model/best.pt"] == fit["checkpoint_sha256"], "fit checkpoint mismatch")
    if origin:
        require(record["source_fit_receipt_sha256"] == source["source_receipt_sha256"]
                and fit["checkpoint_sha256"] == source["checkpoint_sha256"]
                and fit["checkpoint_state_hash"] == source["checkpoint_state_hash"], "anchor binding mismatch")
    else:
        require((fit["outer_seed"], fit["method"], fit["round"], fit["member"]) == (seed, method, index, 0)
                and fit["train_ids_hash"] == digest(sorted(ids[labeled].tolist()))
                and fit["validation_ids_hash"] == digest(sorted(ids[validation].tolist()))
                and fit["test_labels_used_for_fit_or_checkpoint_selection"] == 0
                and fit["test_graph_label_state"] == "zero_sentinel", f"fitting role/label audit mismatch at R{index}")
    return record, sha(path)


def selection_at(directory, record, fit_sha, ids, pool):
    path = directory / "selection_receipt.json"
    reveal_path = directory / "reveal_receipt.json"
    chosen, reveal = read(path), read(reveal_path)
    for key in ("seed", "method", "round", "active_labels", "labeled_ids_hash", "pool_ids_hash",
                "test_truth_access_count"):
        require(record[key] == chosen[key] == reveal[key], f"transition identity mismatch: {key}")
    chosen_ids = chosen["outgoing_ids"]
    pool_positions = dict(zip(ids[pool].tolist(), pool.tolist(), strict=True))
    require(len(chosen_ids) == len(set(chosen_ids)) == 32 and set(chosen_ids) <= pool_positions.keys()
            and chosen["fit_receipt_sha256"] == fit_sha and chosen["auxiliary_fits"] == [], "invalid sealed B32")
    chosen_sha, reveal_sha = sha(path), sha(reveal_path)
    contract = chosen["acquisition_contract"]
    require(reveal["selection_receipt_sha256"] == chosen_sha
            and reveal["selected_ids_ordered_hash"] == contract["selected_ids_ordered_hash"] == digest(chosen_ids)
            and contract["source_checkpoint_sha256"] == record["fit"]["checkpoint_sha256"]
            and (contract["outer_seed"], contract["method"], contract["source_round"])
            == (record["seed"], record["method"], record["round"]), "selection lineage mismatch")
    event = reveal["label_access"]
    require(event["roles"] == "u0" and event["requested_ids_hash"] == digest(sorted(chosen_ids))
            and event["requested_rows"] == 32 and event["acquisitions_frozen"] is True
            and event["purpose"] == "after_acquisition_fit", "B32 reveal receipt permits foreign labels")
    verify_files(directory, chosen["files"], SELECTION_ARTIFACTS)
    require("selected_predictions.npy" in chosen["files"], "unbound premeasurement predictions")
    predictions = np.load(directory / "selected_predictions.npy", allow_pickle=False)
    require(predictions.shape == (32, 6) and np.isfinite(predictions).all(), "malformed acquisition-time quantiles")
    if record["method"] == N:
        bank_name = "acquisition_artifacts/gradient_bank.npy"
        bank = np.load(directory / bank_name, mmap_mode="r", allow_pickle=False)
        require(contract == read(directory / "acquisition_artifacts/contract.json")
                and bank.shape == (3330, 2, 512) and bank.dtype.kind == "f"
                and contract["files"][bank_name] == chosen["files"][bank_name]
                and contract["ordered_labeled_ids_hash"] == record["labeled_ids_hash"]
                and contract["ordered_pool_ids_hash"] == contract["ordered_reference_ids_hash"] == record["pool_ids_hash"]
                and contract["source_checkpoint_state_hash"] == record["fit"]["checkpoint_state_hash"]
                and contract["audit"]["reference"] == "current_u", "Current-U gradient bank binding changed")
    moved = np.asarray([pool_positions[key] for key in chosen_ids])
    return chosen_ids, moved, pool[~np.isin(pool, moved)], [chosen_sha, reveal_sha]


def verify_memory(path, seed, history):
    mem = read(path)
    snapshot = {name: data for name, data in mem.items() if name != "snapshot_sha256"}
    require(mem["seed"] == seed and mem["memory_version"] == "pure-llm-v3-memory-1"
            and digest(snapshot) == mem["snapshot_sha256"] and set(mem["rounds"]) == set(map(str, range(len(history)))),
            "M2 snapshot hash, owner or scope changed")
    for index, (checkpoint, chosen) in enumerate(history):
        entry = mem["rounds"][str(index)]
        require(entry["round"] == index and entry["checkpoint_sha256"] == checkpoint
                and [item["sample_id"] for item in entry["selected"]] == chosen, "M2 prior selection/checkpoint drift")
    return mem


def verify_scientific_selection(directory, outbox, job, record, chosen, route):
    proposal_path = directory / "proposal_receipt.json"
    proposal = read(proposal_path)
    executed = read(directory / "executed_proposal.json")
    primary_dir = outbox / job
    primary = read(primary_dir / "request.json")
    require(primary["job_id"] == job and primary["attempt"] == 0
            and primary["binding"]["seed"] == record["seed"] and primary["binding"]["round"] == record["round"]
            and primary["binding"]["checkpoint_sha256"] == record["fit"]["checkpoint_sha256"]
            and digest(primary["messages"][0]["content"]) == route["prompt_sha256"] == primary["binding"]["prompt_sha256"]
            and digest(primary["messages"]) == primary["binding"]["base_messages_sha256"]
            and digest(json.loads(primary["messages"][1]["content"])) == primary["binding"]["wire_packet_sha256"],
            "scientific request did not bind the original prompt and anchor")
    require(proposal["job_id"] in (job, job + "-repair") and proposal["valid"] is True and proposal["errors"] == []
            and proposal == read(primary_dir / "accepted_proposal.json")
            and digest(primary["binding"]) == proposal["binding_sha256"]
            and proposal["canonical_ids"] == executed["final_ids"] == chosen
            and executed["proposal_receipt_sha256"] == sha(proposal_path)
            and executed["fit_checkpoint_sha256"] == record["fit"]["checkpoint_sha256"],
            "scientific proposal and executed B32 differ")
    answer_dir = outbox / proposal["job_id"]
    answer_request = answer_dir / "request.json"
    answer = read(answer_request)
    reconciled = answer_dir / "reconciled_provider_reply.json"
    reply = read(reconciled if reconciled.is_file() else answer_dir / "provider_reply.json")
    require(answer["binding"] == primary["binding"] and answer["messages"][:2] == primary["messages"]
            and reply["status"] == "completed" and reply["job_id"] == answer["job_id"] == proposal["job_id"]
            and reply["response_id"] == proposal["response_id"] and bool(reply["response_id"])
            and reply["request_sha256"] == proposal["request_sha256"] == sha(answer_request)
            and reply["wire_mode"] == proposal["wire_mode"] == route["wire_mode"]
            and reply["key_slot"] == proposal["key_slot"] == route["key_slot"]
            and reply["model"] == proposal["model"], "provider reply or route binding differs")
    return sha(proposal_path)


def audit_trajectory(directory, outbox, source, seed, method, ids, labeled, pool, validation, start, stop,
                     route, prefix_history=()):
    history, receipt_chain, rows = list(prefix_history), [], {}
    initial_identity = None
    for index in range(start, stop + 1):
        node = directory / f"round_{index:02d}"
        record, fit_sha = fit_at(node, ids=ids, labeled=labeled, pool=pool, validation=validation, seed=seed,
                                 method=method, index=index, origin=index == start, source=source)
        fit = record["fit"]
        identity = (fit["initialization_seed"], fit["initialization_hash"])
        if initial_identity is None:
            initial_identity = identity
        require(identity == initial_identity, "fixed initialization changed during the trajectory")
        receipt_chain.append(fit_sha)
        rows[str(333 + 32 * index)] = {
            "checkpoint_sha256": fit["checkpoint_sha256"], "fit_receipt_sha256": fit_sha,
            "ordered_l_sha256": record["labeled_ids_hash"], "ordered_u_sha256": record["pool_ids_hash"],
            "development_nrmse": record["validation"]["combined_normalized_rmse"],
        }
        if method == S and index:
            memory_path = node / "memory.json"
            verify_memory(memory_path, seed, history)
            if index > start:
                require(sha(memory_path) == sha(directory / f"round_{index - 1:02d}" / "next_memory.json"),
                        "stored M2 differs from the previous accepted scientific round")
            rows[str(333 + 32 * index)]["memory_file_sha256"] = sha(memory_path)
        if index == stop:
            break
        chosen, moved, pool, transition_hashes = selection_at(node, record, fit_sha, ids, pool)
        receipt_chain.extend(transition_hashes)
        history.append((fit["checkpoint_sha256"], chosen))
        if method == S:
            job = (f"d-formal-{'shared' if index == 0 else 'B'}-{seed}-r{index}"
                   if start == 0 else f"a-formal-B-{seed}-r{index}")
            verify_scientific_selection(node, outbox, job, record, chosen, route)
        labeled = np.r_[labeled, moved]
    return rows, receipt_chain, history, labeled, pool


def check_contracts(gpfs):
    d, a = gpfs / TASK_D, gpfs / A1
    d_contract, a_contract = read(d / "contract.json"), read(a / "contract.json")
    qualification = d / "qualification_release.json"
    route = read(qualification)
    require(d_contract["seeds"] == a_contract["seeds"] == list(SEEDS)
            and d_contract["arms"] == {"A": N, "B": S, "C": "constrained_llm"}
            and d_contract["budgets"] == [333, 365, 397, 429]
            and a_contract["budgets"][:6] == [333, 365, 397, 429, 461, 493]
            and d_contract["gpu_uuid"] == a_contract["gpu_uuid"] and d_contract["packages"] == a_contract["packages"]
            and d_contract["test_truth_access_count"] == a_contract["test_truth_access_count"] == 0
            and a_contract["source_task_d_contract_sha256"] == sha(d / "contract.json")
            and sha(qualification) == d_contract["qualification_sha256"] == a_contract["qualification_sha256"]
            == sha(a / "qualification_release.json")
            and route["status"] == "PASS" and route["code"] == d_contract["code"]
            and route["wire_mode"] == a_contract["route_wire_mode"] == "responses_stream"
            and route["key_slot"] == a_contract["route_key_slot"], "Task D and A1 run or API contracts differ")
    status = read(d / "status.json")
    require(status["status"] == "COMPLETE" and status["test_truth_access_count"] == 0
            and status["gpu_uuid"] == d_contract["gpu_uuid"], "Task D cohort lacks the original completion receipt")
    return d, a, d_contract, a_contract, route


def check_context(archive, source, seed, d_contract):
    context = read(archive / "contexts" / str(seed) / "context.json")
    contract = context["contract"]
    require(context["test_truth_access_count"] == 0
            and digest(contract) == context["contract_hash"] == source["context_hash"]
            and contract["code_hashes"] == d_contract["training_source"]
            and contract["preprocessing"]["target_scales"] == source["target_scales"]
            and contract["partition_hash"] == source["training"]["split_sha256"]
            and source["training"]["test_during_training"] is False
            and all(isfinite(value) and value > 0 for value in source["target_scales"].values()),
            "frozen training provenance or endpoint scales differ")


def verify_prefix(d_rounds, a3, d_chain, d_endpoint):
    seal_path = a3 / "task_d_snapshot_binding.json"
    seal = read(seal_path)
    predecessor = {
        "l429_memory": d_rounds / "round_03/memory.json",
        "last_state": d_rounds / "round_02/llm_state.json",
        "last_memory": d_rounds / "round_02/memory.json",
        "last_proposal": d_rounds / "round_02/proposal_receipt.json",
        "last_executed": d_rounds / "round_02/executed_proposal.json",
    }
    require(seal["predecessor_sha256"] == {name: sha(path) for name, path in predecessor.items()}
            and seal["task_d_receipts_sha256"] == d_chain, "A1 restored L429 provenance differs from Task D")
    require(seal["restored_files_sha256"].keys() == SNAPSHOT_ARTIFACTS, "A1 restore receipt scope differs")
    verify_files(a3, seal["restored_files_sha256"], SNAPSHOT_ARTIFACTS)
    require(sha(a3 / "memory.json") == d_endpoint["memory_file_sha256"], "A1 original M2 contents changed")
    return sha(seal_path)


def verify_v3_origin(gpfs, seed, endpoint, ids, labeled, pool, validation):
    """Reconcile the historical N route without granting its execution hardware qualification."""
    root = gpfs / V3 / "rounds" / f"gradient_ivr32-{seed}"
    node = root / "round_03"
    path = node / "fit_receipt.json"
    record = read(path)
    support = {"labeled_indices.npy": labeled, "unlabeled_indices.npy": pool,
               "validation_indices.npy": validation}
    required = {name: record["files"][name] for name in ("model/best.pt", *support)}
    verify_files(node, required, FIT_ARTIFACTS)
    require(record["seed"] == seed and record["method"] == "gradient_ivr32"
            and record["round"] == 3 and record["active_labels"] == 429 and record["test_truth_access_count"] == 0
            and record["fit"]["checkpoint_sha256"] == required["model/best.pt"] == endpoint["checkpoint_sha256"]
            and record["labeled_ids_hash"] == digest(ids[labeled].tolist()) == endpoint["ordered_l_sha256"]
            and record["pool_ids_hash"] == digest(ids[pool].tolist()) == endpoint["ordered_u_sha256"]
            and all(np.array_equal(np.load(node / name, allow_pickle=False), values)
                    for name, values in support.items()), "V3 L429 ordered state mismatches Task D N")
    later = {}
    for budget, index in ((461, 4), (493, 5)):
        later_node = root / f"round_{index:02d}"
        later_fit = read(later_node / "fit_receipt.json")
        checkpoint = later_fit["fit"]["checkpoint_sha256"]
        require(later_fit["seed"] == seed and later_fit["method"] == "gradient_ivr32"
                and later_fit["round"] == index and later_fit["active_labels"] == budget
                and later_fit["test_truth_access_count"] == 0
                and later_fit["files"]["model/best.pt"] == checkpoint
                and sha(later_node / "model/best.pt") == checkpoint, "historical V3 continuation fit mismatch")
        later[str(budget)] = {"checkpoint_sha256": checkpoint,
                              "fit_receipt_sha256": sha(later_node / "fit_receipt.json")}
    return {"status": "EXACT_ARCHIVED_L429_STATE", "fit_receipt_sha256": sha(path),
            "existing_n_outcome_nodes": later, "continuation_hardware_status": "NOT_ADMITTED_BY_THIS_AUDIT"}


def audit(gpfs):
    d, a, d_contract, a_contract, route = check_contracts(gpfs)
    report = {
        "schema": "lmabo-gpfs-admission-v1", "archived_gpu_uuid": d_contract["gpu_uuid"],
        "archive_contract_sha256": {"task_d": sha(d / "contract.json"), "a1": sha(a / "contract.json")},
        "archive_contract": {"task_d": d_contract, "a1": a_contract}, "states": [],
        "new_fits": 0, "new_api_requests": 0, "label_tables_opened": 0,
        "runtime_qualification": "UNVERIFIED_BY_STATIC_AUDIT",
    }
    for seed in SEEDS:
        split_dir = gpfs / "worktree" / SPLITS
        for arm, method in (("A", N), ("B", S)):
            row = {"seed": seed, "task_d_arm": arm, "origin": "N" if arm == "A" else "S"}
            report["states"].append(row)
            try:
                split_sha, ids, roles = split_rows(split_dir, seed)
                directory = d / "phase_D" / "rounds" / f"{arm}-{seed}"
                source = read(directory / "source.json")
                check_context(d, source, seed, d_contract)
                fits, chain, history, labeled, pool = audit_trajectory(
                    directory, d / "outbox", source, seed, method, ids, roles["l0"], roles["u0"], roles["validation"],
                    0, 3, route)
                row.update(archive_status="VERIFIED", task_d_fit_nodes=fits, split_manifest_file_sha256=split_sha,
                           training_config_sha256=digest(source["training"]), training_rng=source["training"]["seed"],
                           endpoint_scales=source["target_scales"], context_sha256=source["context_hash"])
            except (ValueError, OSError, KeyError, StopIteration, TypeError) as error:
                row.update(archive_status="FAILED", archive_reason=str(error))
                continue
            if arm == "A":
                row.update(a1_prefix_status="NOT_APPLICABLE")
                try:
                    row["v3_reconciliation"] = verify_v3_origin(gpfs, seed, fits["429"], ids, labeled, pool,
                                                              roles["validation"])
                except (ValueError, OSError, KeyError, StopIteration, TypeError) as error:
                    row["v3_reconciliation"] = {"status": "UNVERIFIED", "reason": str(error)}
                continue
            try:
                a_dir = a / "pure" / "rounds" / f"B-{seed}"
                a_source = read(a_dir / "source.json")
                endpoint = fits["429"]
                require(a_source["source_receipt_sha256"] == endpoint["fit_receipt_sha256"]
                        and a_source["checkpoint_sha256"] == endpoint["checkpoint_sha256"]
                        and a_source["labeled_ids_hash"] == endpoint["ordered_l_sha256"]
                        and a_source["pool_ids_hash"] == endpoint["ordered_u_sha256"]
                        and all(a_source[key] == source[key] for key in ("training", "target_scales", "context_hash")),
                        "A1 source does not match original Task D L429")
                restore_sha = verify_prefix(directory, a_dir / "round_03", chain, endpoint)
                a_fits, _, _, _, _ = audit_trajectory(
                    a_dir, a / "outbox", a_source, seed, method, ids, labeled, pool, roles["validation"], 3, 5,
                    route, prefix_history=history)
                require(isclose(endpoint["development_nrmse"], a_fits["429"]["development_nrmse"],
                                rel_tol=0, abs_tol=2e-7), "A1 original GPU development parity drift")
                row.update(a1_prefix_status="VERIFIED", a1_fit_nodes=a_fits, a1_restore_receipt_sha256=restore_sha)
            except (ValueError, OSError, KeyError, StopIteration, TypeError) as error:
                row.update(a1_prefix_status="FAILED", a1_reason=str(error))
    return report


def compare(repo, report):
    expected = read(repo / TASK_D_REPORT / "frozen_contract_snapshot.json")
    require(report["archive_contract"]["task_d"] == expected, "Task D contract differs from the published copy")
    expected_a = read(repo / "research/llm_numerical_revision_stagewise_20261206/results/a/final_L653/a_contract.json")
    require(report["archive_contract"]["a1"] == expected_a, "A1 contract differs from the published copy")
    task = {(int(row["seed"]), row["arm"], row["budget"]): row
            for row in csv_rows(repo / TASK_D_REPORT / "per_round.csv")}
    a1 = {(int(row["seed"]), row["budget"]): row for row in csv_rows(repo / A1_REPORT / "a_per_round.csv")
          if row["arm"] == "pure"}
    v3 = {(int(row["seed"]), row["active_labels"]): row for row in csv_rows(repo / V3_REPORT / "per_round.csv")
          if row["method"] == "gradient_ivr32"}
    actual_keys = {(row["seed"], row["task_d_arm"]) for row in report["states"]}
    require(len(report["states"]) == 10 and actual_keys == {(seed, arm) for seed in SEEDS for arm in "AB"},
            "archive audit denominator differs from the preregistered cohort")
    for row in report["states"]:
        if row["archive_status"] != "VERIFIED":
            continue
        for budget, fit in row["task_d_fit_nodes"].items():
            published = task[row["seed"], row["task_d_arm"], budget]
            require(all(fit[key] == published[key] for key in ("checkpoint_sha256", "fit_receipt_sha256")),
                    "Task D archived fit differs from published receipt digest")
        row["published_task_d_match"] = True
        if row["origin"] == "N":
            row["v3_published_checkpoint_agreement"] = all(
                fit["checkpoint_sha256"] == v3[row["seed"], budget]["checkpoint_sha256"]
                and fit["development_nrmse"] == float(v3[row["seed"], budget]["combined_normalized_rmse"])
                for budget, fit in row["task_d_fit_nodes"].items())
            reconciled = row.get("v3_reconciliation", {})
            if reconciled.get("status") == "EXACT_ARCHIVED_L429_STATE":
                reconcile_fit = {"429": {"fit_receipt_sha256": reconciled["fit_receipt_sha256"]},
                                 **reconciled["existing_n_outcome_nodes"]}
                reconciled["published_fit_digests_agree"] = all(
                    fit["fit_receipt_sha256"] == v3[row["seed"], budget]["fit_receipt_sha256"]
                    for budget, fit in reconcile_fit.items())
        if row["a1_prefix_status"] != "VERIFIED":
            continue
        for budget, fit in row["a1_fit_nodes"].items():
            published = a1[row["seed"], budget]
            require(fit["checkpoint_sha256"] == published["checkpoint_sha256"]
                    and isclose(fit["development_nrmse"], float(published["combined_normalized_rmse"]),
                                rel_tol=0, abs_tol=2e-7)
                    and (not published["fit_receipt_sha256"]
                         or fit["fit_receipt_sha256"] == published["fit_receipt_sha256"]),
                    "A1 continuation differs from published checkpoints or metrics")
        row["published_a1_match"] = True
        row["published_a1_fit_receipt_sha256_available"] = sum(bool(a1[row["seed"], budget]["fit_receipt_sha256"])
                                                             for budget in row["a1_fit_nodes"])
    return report


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("audit", "compare"))
    parser.add_argument("--gpfs", type=Path, default=Path("/1/column_chromatography_prediction"))
    parser.add_argument("--repo", type=Path, default=Path.cwd())
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    report = audit(args.gpfs) if args.command == "audit" else compare(args.repo, read(args.report))
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
