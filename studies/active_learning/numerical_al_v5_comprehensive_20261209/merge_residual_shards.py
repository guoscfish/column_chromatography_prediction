"""Verify Task A on each device mount and combine compact, disjoint seed reports."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from src.qgeognn_al.active_learning_v2.protocol import ids_hash, stable_hash
from src.qgeognn_al.artifacts import sha256_file
from src.qgeognn_al.training.predictor import atomic_json
from ..numerical_al_v3_long_horizon_20261129 import phase_integrity, run_v3
from ..numerical_al_v3_long_horizon_20261129.admission import formal_partition
from . import summarize_geometry, summarize_runs
from .merge_fixed_reference_shards import check, parity_for, read
from .resume_residual_subset import LAST, METHODS, PARENT_COMPLETE, PARENT_CONTRACT, SEEDS, SUBSET_COMPLETE, SUBSET_CONTRACT


SCIENCE = ("methods", "frozen_config_sha256", "stage_a_queue_sha256", "code_sha256")
FIT_ARRAYS = ("labeled_indices", "unlabeled_indices", "validation_indices", "validation_predictions", "latent")
REPORT_FILES = ("round_receipts.json", "rounds.csv", "coverage.csv", "strict_validation_response.csv", "strict_batch_pairs.csv")
KEYS = ["method", "seed", "round", "active_labels"]


def new_output(output, inputs):
    check(not output.exists() and all(not output.is_relative_to(path) and not path.is_relative_to(output)
                                      for path in inputs), f"Expected a new independent output: {output}")


def scope(root, mode):
    is_subset = mode == "continued"
    path = root / (SUBSET_CONTRACT if is_subset else PARENT_CONTRACT)
    end = root / (SUBSET_COMPLETE if is_subset else PARENT_COMPLETE)
    contract, terminal = read(path), read(end)
    seeds = contract["seeds"]
    check(contract["task"] == ("trajectory_subset" if is_subset else "trajectory")
          and tuple(contract["methods"]) == METHODS and 0 < len(seeds) == len(set(seeds))
          and set(seeds) <= set(SEEDS) and not contract["test_truth_access_count"]
          and not terminal["test_truth_access_count"] and sha256_file(path) == terminal["contract_sha256"]
          and terminal["formal_main_fits"] == LAST * len(METHODS) * len(seeds),
          f"Task A scope or completion is invalid at {root}")
    if is_subset:
        parent = root / PARENT_CONTRACT
        original = read(parent)
        complement = [seed for seed in SEEDS if seed not in seeds]
        check(not (root / PARENT_COMPLETE).exists() and original["task"] == "trajectory"
              and original["seeds"] == list(SEEDS) and not original["test_truth_access_count"]
              and all(original[key] == contract[key] for key in (*SCIENCE, "qualified_device"))
              and terminal["parent_contract_sha256"] == contract["parent_contract_sha256"] == sha256_file(parent)
              and terminal["seeds"] == seeds and complement and contract["excluded_seeds"] == complement
              and set(terminal["terminal_fit_sha256"]) == {f"{method}-{seed}" for method in METHODS for seed in seeds},
              f"Task A resumed seeds are unbound from their original all-seed contract at {root}")
    return path, end, contract, terminal


def audit_arm(root, seed, method, split):
    ids = split.sample_id.astype(str).to_numpy()
    labeled, pool, dev = (split.loc[split.role.eq(role), "canonical_index"].to_numpy(dtype=int)
                          for role in ("l0", "u0", "validation"))
    source = read(root / "source.json")
    files, rows = {}, []
    diagnostics = Path(source["options"]["diagnostics"])
    fit_init = None
    for index in range(LAST + 1):
        directory = root / f"round_{index:02d}"
        path = directory / "fit_receipt.json"
        fit = read(path)
        run_v3.verify_files(directory, fit["files"])
        expected = {"method": method, "seed": seed, "round": index, "active_labels": len(labeled),
                    "labeled_ids_hash": stable_hash(ids[labeled].tolist()),
                    "pool_ids_hash": stable_hash(ids[pool].tolist()), "test_truth_access_count": 0}
        L, U, D, prediction, latent = [phase_integrity.checked_array(directory, fit, name) for name in FIT_ARRAYS]
        trained = fit["fit"]
        initialization = (trained["initialization_seed"], trained["initialization_hash"])
        if not index:
            check(source["source_origin"] == "common" and all(source[key] == value for key, value in expected.items())
                  and source["source_receipt_sha256"] == fit["source_fit_receipt_sha256"]
                  and all(source[key] == trained[key] for key in ("checkpoint_sha256", "checkpoint_state_hash")),
                  f"Task A common origin differs from its first fit at {root}")
            fit_init = initialization
        check(all(fit[key] == value for key, value in expected.items()) and fit_init == initialization
              and fit["reused_stage_a"] is (index == 0) and np.array_equal(L, labeled) and np.array_equal(U, pool)
              and np.array_equal(D, dev) and prediction.shape == (len(dev), 6) and np.isfinite(prediction).all()
              and latent.shape == (len(L) + len(U), 128) and fit["validation"]["all_outputs_finite"]
              and trained.get("test_labels_used_for_fit_or_checkpoint_selection", trained.get("test_truth_access_count")) == 0
              and fit["files"]["model/best.pt"] == trained["checkpoint_sha256"], f"Task A fit changed at {directory}")
        if index:
            check(trained["train_ids_hash"] == ids_hash(ids[L]) and trained["validation_ids_hash"] == ids_hash(ids[D]),
                  f"Task A training support changed at {directory}")
        files[index] = {"fit": sha256_file(path)}
        rows.append(path)
        choice_path, reveal_path = (directory / name for name in ("selection_receipt.json", "reveal_receipt.json"))
        if index == LAST:
            check(not choice_path.exists() and not reveal_path.exists(), f"Task A terminal already selected at {directory}")
            continue
        choice = read(choice_path)
        acq = choice["acquisition_contract"]
        run_v3.verify_files(directory, choice["files"])
        check(acq == read(directory / "acquisition_artifacts/contract.json")
              and all(choice["files"].get(name) == digest for name, digest in acq["files"].items())
              and (acq["method"], acq["outer_seed"], acq["source_round"]) == (method, seed, index)
              and acq["source_checkpoint_sha256"] == trained["checkpoint_sha256"]
              and acq["ordered_labeled_ids_hash"] == expected["labeled_ids_hash"]
              and acq["ordered_pool_ids_hash"] == expected["pool_ids_hash"], f"Task A acquisition differs at {directory}")
        if method != "R0":
            budget = acq["audit"]["calibration_budget"]
            expected_budget = 333 if len(L) < 813 else 813
            calibration = (diagnostics / f"seed_{seed}/L333/compound" if budget == 333
                           else root / "calibration/L813")
            cal_path = calibration / "crossfit_receipt.json"
            cal = read(cal_path)
            check(budget == expected_budget and sha256_file(cal_path) == acq["audit"]["calibration_sha256"]
                  and cal["rows"] == budget and cal["scheme"] == "compound" and not cal["test_truth_access_count"]
                  and cal["context_hash"] == source["context_hash"] and cal["noise"][method] == acq["audit"]["noise"]
                  and cal["labeled_ids_hash"] == ids_hash(ids[L[:budget]])
                  and sha256_file(calibration / "out_of_fold.csv") == cal["OOF_csv_sha256"],
                  f"Task A residual calibration differs at {directory}")
        selected = pd.read_csv(directory / "acquisition_artifacts/selected_next_batch.csv", dtype={"sample_id": str})
        positions = run_v3.b32_positions(choice["outgoing_ids"], ids[U].tolist())
        check(selected.sample_id.tolist() == choice["outgoing_ids"]
              and np.array_equal(selected.pool_position, positions)
              and np.array_equal(selected.canonical_index, U[positions])
              and np.array_equal(selected.selection_order, np.arange(len(positions))),
              f"Task A selected batch file differs from frozen ordered IDs at {directory}")
        labeled, pool, _ = phase_integrity.verify_transition(directory, source, expected, path, L, U, ids, D)
        files[index].update(selection=sha256_file(choice_path), reveal=sha256_file(reveal_path))
    return files, rows


def audit(args):
    root, output = args.root.resolve(), args.output.resolve()
    new_output(output, (root, args.parity_source.resolve(), args.parity.resolve().parent))
    path, end, contract, terminal = scope(root, args.mode)
    parity = parity_for({"qualification": contract["qualified_device"]}, {sha256_file(args.parity): args.parity},
                        args.parity_source, read(args.parity_source / "contract.json"))
    ledgers, points, terminal_fits = {}, [], {}
    for seed in contract["seeds"]:
        split = formal_partition(seed)
        for method in METHODS:
            key = f"{method}-{seed}"
            records, paths = audit_arm(root / "rounds" / key, seed, method, split)
            ledgers[key] = records
            terminal_fits[key] = records[LAST]["fit"]
            points.extend(paths)
    if args.mode == "continued":
        check(terminal_fits == terminal["terminal_fit_sha256"], "Continued Task A terminal fit digest mismatch")
    output.mkdir(parents=True)
    atomic_json(output / "round_receipts.json", ledgers)
    pd.DataFrame([summarize_runs.read_round(point) for point in points]).to_csv(output / "rounds.csv", index=False)
    with threadpool_limits(2):
        summarize_geometry.run(points, output)
    atomic_json(output / "report.json", {
        "mode": args.mode, "source": str(root), "contract_sha256": sha256_file(path),
        "completion_sha256": sha256_file(end), "contract": contract, "terminal_fit_sha256": terminal_fits,
        "hardware_parity_sha256": sha256_file(parity), "code_sha256": sha256_file(Path(__file__)),
        "files": {name: sha256_file(output / name) for name in REPORT_FILES}, "test_truth_access_count": 0,
    })


def combine(args):
    sources, output = [path.resolve() for path in args.report], args.output.resolve()
    new_output(output, sources)
    check(len(sources) == len(set(sources)), "Task A compact reports must be distinct")
    by_seed, reports, tables = {}, [], {name: [] for name in REPORT_FILES if name.endswith(".csv")}
    science, packages, continued = None, None, None
    for source in sources:
        report = read(source / "report.json")
        contract = report["contract"]
        qualification = contract["qualified_device"]
        check(report["mode"] in ("continued", "fresh") and not report["test_truth_access_count"]
              and not contract["test_truth_access_count"] and tuple(contract["methods"]) == METHODS
              and report["hardware_parity_sha256"] == qualification["hardware_parity_sha256"]
              and report["code_sha256"] == sha256_file(Path(__file__)) and set(report["files"]) == set(REPORT_FILES),
              f"Invalid compact Task A report at {source}")
        fields = {name: contract[name] for name in SCIENCE}
        if science is None:
            science, packages = fields, qualification["packages"]
        check(science == fields and qualification["packages"] == packages, f"Mixed Task A code, stage or packages: {source}")
        if report["mode"] == "continued":
            check(continued is None and contract["task"] == "trajectory_subset", "Expected a single continued cohort")
            continued = contract
        else:
            check(contract["task"] == "trajectory", f"Expected a fresh IDT trajectory at {source}")
        for seed in contract["seeds"]:
            check(seed in SEEDS and seed not in by_seed, f"Duplicate or out-of-scope Task A seed {seed}")
            by_seed[seed] = {"gpu_uuid": qualification["gpu_uuid"], "report_sha256": sha256_file(source / "report.json"),
                             "mode": report["mode"]}
        for name, digest in report["files"].items():
            check(sha256_file(source / name) == digest, f"Changed compact report file {source / name}")
        ledger = read(source / "round_receipts.json")
        expected = {(method, seed, index) for method in METHODS for seed in contract["seeds"] for index in range(LAST + 1)}
        frame = pd.read_csv(source / "rounds.csv")
        check(not frame.duplicated(KEYS[:3]).any()
              and set(frame[KEYS[:3]].itertuples(index=False, name=None)) == expected
              and frame.active_labels.eq(333 + 32 * frame["round"]).all()
              and frame.main_fit_count.eq(frame["round"].ne(0)).all(), f"Incorrect round denominator in {source}")
        for row in frame.itertuples(index=False):
            key = f"{row.method}-{row.seed}"
            check(ledger[key][str(row.round)]["fit"] == row.fit_receipt_sha256
                  and (row.round != LAST or report["terminal_fit_sha256"][key] == row.fit_receipt_sha256),
                  f"Unbound compact fit row in {source}: {key} round {row.round}")
        tables["rounds.csv"].append(frame)
        for name in tables.keys() - {"rounds.csv"}:
            geometry = pd.read_csv(source / name)
            expected_geometry = ({key for key in expected if key[2] < LAST} if name == "strict_batch_pairs.csv"
                                 else expected)
            check(set(geometry[KEYS[:3]].itertuples(index=False, name=None)) == expected_geometry
                  and geometry.active_labels.eq(333 + 32 * geometry["round"]).all(),
                  f"Incomplete or non-cohort geometry rows in {source / name}")
            if name == "coverage.csv":
                spaces = {(method, seed, index, space) for method, seed, index in expected
                          for space in (("chemical", "latent", "gradient") if index < LAST else ("chemical", "latent"))}
                check(not geometry.duplicated([*KEYS[:3], "space"]).any()
                      and set(geometry[[*KEYS[:3], "space"]].itertuples(index=False, name=None)) == spaces,
                      f"Missing representation coverage in {source / name}")
            tables[name].append(geometry)
        reports.append(sha256_file(source / "report.json"))
    check(set(by_seed) == set(SEEDS) and continued is not None
          and set(continued["excluded_seeds"]) == {seed for seed in SEEDS if by_seed[seed]["mode"] == "fresh"}
          and all(row["gpu_uuid"] != continued["qualified_device"]["gpu_uuid"] for row in by_seed.values()
                  if row["mode"] == "fresh"), "Expected complete, disjoint continued and fresh Task A seed cohorts")
    output.mkdir(parents=True)
    merged = {name: pd.concat(frames, ignore_index=True).sort_values(KEYS, kind="stable") for name, frames in tables.items()}
    areas, crossings = summarize_runs.summarize(merged["rounds.csv"], args.thresholds)
    pairs, effects = summarize_runs.paired(areas, "R0")
    savings = summarize_runs.label_savings(crossings, "R0")
    merged.update({"aulc.csv": areas, "thresholds.csv": crossings, "paired_aulc.csv": pairs,
                   "paired_effects.csv": effects, "paired_label_savings.csv": savings})
    for name, frame in merged.items():
        frame.to_csv(output / name, index=False)
    atomic_json(output / "merge_receipt.json", {
        "source_reports_sha256": reports, "seeds": by_seed, "scientific_contract": science, "packages": packages,
        "selection": "one qualified physical GPU for all four paired methods within each outer seed",
        "round_points": len(merged["rounds.csv"]), "formal_main_fits": LAST * len(METHODS) * len(SEEDS),
        "files": {name: sha256_file(output / name) for name in merged}, "test_truth_access_count": 0,
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    verification = commands.add_parser("audit", help="Compact and seal one source shard on its own mount")
    verification.add_argument("--mode", choices=("continued", "fresh"), required=True)
    for name in ("root", "parity", "parity-source", "output"):
        verification.add_argument(f"--{name}", type=Path, required=True)
    aggregation = commands.add_parser("combine", help="Merge the disjoint compact reports")
    aggregation.add_argument("--report", type=Path, action="append", required=True)
    aggregation.add_argument("--output", type=Path, required=True)
    aggregation.add_argument("--thresholds", type=float, nargs="+", default=(0.60, 0.55, 0.50, 0.45))
    args = parser.parse_args()
    (audit if args.command == "audit" else combine)(args)


if __name__ == "__main__":
    main()
