"""Resume selected complete seed cohorts in an existing Task A trajectory root."""
from __future__ import annotations

import argparse
from pathlib import Path

from src.qgeognn_al.active_learning_v2 import sequential_runner as seq
from src.qgeognn_al.artifacts import sha256_file
from src.qgeognn_al.training.predictor import atomic_json

from . import run_residual as residual


PARENT_CONTRACT = "trajectory_contract.json"
PARENT_COMPLETE = "trajectory_complete.json"
SUBSET_CONTRACT = "trajectory_subset_contract.json"
SUBSET_COMPLETE = "trajectory_subset_complete.json"
SUBSET_STATUS = "trajectory_subset_status.json"
METHODS = tuple(residual.RESIDUAL["arms"])
SEEDS = tuple(residual.CONFIG["seeds"])
LAST = (residual.CONFIG["primary_terminal_labels"] - residual.CONFIG["initial_labels"]) // residual.CONFIG["batch_size"]


def binding(args):
    stage_path = args.stage_a / "queue_contract.json"
    residual.v3.verify_frozen_config(seq._json(stage_path))
    return {
        "frozen_config_sha256": sha256_file(residual.CONFIG_FILE),
        "code_sha256": {name: sha256_file(residual.HERE / name)
                        for name in ("run_residual.py", "crossfit.py", "runtime.py")},
        "stage_a_queue_sha256": sha256_file(stage_path),
    }


def preflight(args):
    if not args.seeds or len(set(args.seeds)) != len(args.seeds) or not set(args.seeds) < set(SEEDS):
        raise ValueError("Select a nonempty, distinct proper subset of the five frozen outer seeds")
    for archive in (args.v3, args.stage_a, args.anchor_root, args.diagnostics):
        if args.output.is_relative_to(archive) or archive.is_relative_to(args.output):
            raise ValueError("Task A output must be independent of all diagnostic and archive inputs")
    parent_path = args.output / PARENT_CONTRACT
    if sha256_file(parent_path) != args.parent_contract_sha256:
        raise RuntimeError("Existing Task A contract differs from the requested parent digest")
    if (args.output / PARENT_COMPLETE).exists():
        raise RuntimeError("Existing Task A root already has a full-cohort completion")
    parent = seq._json(parent_path)
    expected = {"task": "trajectory", "seeds": list(SEEDS), "methods": list(METHODS),
                "test_truth_access_count": 0, **binding(args)}
    if any(parent.get(key) != value for key, value in expected.items()):
        raise RuntimeError("Existing Task A contract differs from the original frozen all-seed cohort")
    hardware = parent["qualified_device"]
    if (str(args.lease_file.resolve(strict=True)) != hardware["lease_file"]
            or sha256_file(args.hardware_parity) != hardware["hardware_parity_sha256"]):
        raise RuntimeError("Subset must continue on the original qualified physical GPU and lock")
    diagnostics_path = args.diagnostics / "diagnostics_contract.json"
    diagnostics = seq._json(diagnostics_path)
    complete = seq._json(args.diagnostics / "diagnostics_complete.json")
    if (complete != {"contract_sha256": sha256_file(diagnostics_path), "formal_main_fits": 0,
                     "test_truth_access_count": 0}
            or any(diagnostics.get(key) != value for key, value in {
                **expected, "task": "diagnostics", "qualified_device": hardware,
            }.items())):
        raise RuntimeError("Crossfit diagnostics differ from the original sealed Task A inputs")
    chosen = [seed for seed in SEEDS if seed in args.seeds]
    for seed in chosen:
        initial = args.diagnostics / f"seed_{seed}" / "L333" / "compound"
        diagnostic = seq._json(initial / "crossfit_receipt.json")
        if sha256_file(initial / "out_of_fold.csv") != diagnostic["OOF_csv_sha256"]:
            raise RuntimeError(f"Common L333 compound OOF records changed for seed {seed}")
        for method in METHODS:
            source = seq._json(args.output / "rounds" / f"{method}-{seed}" / "source.json")
            if (source["options"] != {"diagnostics": str(args.diagnostics)}
                    or source["seed"] != seed or source["method"] != method
                    or source["active_labels"] != residual.CONFIG["initial_labels"]
                    or source["round"] != 0 or source["test_truth_access_count"] != 0
                    or source["source_origin"] != "common"
                    or source["context_hash"] != diagnostic["context_hash"]
                    or source["source_receipt_sha256"] != diagnostic["source_receipt_sha256"]):
                raise RuntimeError(f"Existing source or diagnostics differ for {method}-{seed}")
    contract = {
        **parent, "task": "trajectory_subset", "seeds": chosen,
        "excluded_seeds": [seed for seed in SEEDS if seed not in chosen],
        "parent_contract_sha256": args.parent_contract_sha256,
        "diagnostics_complete_sha256": sha256_file(args.diagnostics / "diagnostics_complete.json"),
        "wrapper_sha256": sha256_file(Path(__file__)),
    }
    prior = args.output / SUBSET_CONTRACT
    if prior.exists() and seq._json(prior) != contract:
        raise RuntimeError("Trailing Task A run differs from its existing subset plan")
    return contract


def run(args, hardware):
    contract = preflight(args)
    if hardware != contract["qualified_device"]:
        raise RuntimeError("Active hardware differs from the existing Task A contract")
    stage = seq._json(args.stage_a / "queue_contract.json")
    states = {}
    for seed in contract["seeds"]:
        context = seq.SequentialSeedContext(seed, residual.admission.formal_partition(seed),
                                            args.output / "contexts" / str(seed), residual.PREREG)
        source = residual.v4.admit_origin(args, context, "common", 0, stage)
        for method in METHODS:
            path = args.output / "rounds" / f"{method}-{seed}"
            state = residual.ResidualTrajectory(method, context, path, args.anchor_root, source, 0,
                                                {"diagnostics": str(args.diagnostics)})
            states[method, seed] = state
    contract_path = args.output / SUBSET_CONTRACT
    seq._write_json_once(contract_path, contract)
    for state in states.values():
        state.restore(LAST)
    for round_index in range(LAST):
        for (method, seed), state in states.items():
            if state.round <= round_index:
                atomic_json(args.output / SUBSET_STATUS, {"active": [seed, method, round_index],
                                                          "seeds": contract["seeds"]})
                state.step()
                print(f"V5 Task A subset {method}/{seed} L{len(state.labeled)} sealed", flush=True)
    if any(state.round != LAST or state.main_fits != LAST for state in states.values()):
        raise RuntimeError("Selected Task A trajectories have inconsistent terminal rounds or fit counts")
    seq._write_json_once(args.output / SUBSET_COMPLETE, {
        "contract_sha256": sha256_file(contract_path),
        "parent_contract_sha256": contract["parent_contract_sha256"],
        "seeds": contract["seeds"], "formal_main_fits": LAST * len(states),
        "terminal_fit_sha256": {f"{method}-{seed}": sha256_file(state.directory / "fit_receipt.json")
                                for (method, seed), state in states.items()},
        "test_truth_access_count": 0,
    })
    atomic_json(args.output / SUBSET_STATUS, {"active": None, "seeds": contract["seeds"]})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("output", "diagnostics", "v3", "stage-a", "anchor-root"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--parent-contract-sha256", required=True)
    parser.add_argument("--seeds", type=int, nargs="+", choices=SEEDS, required=True)
    parser.add_argument("--preflight-only", action="store_true")
    residual.add_device_arguments(parser)
    args = parser.parse_args()
    for name in ("output", "diagnostics", "v3", "stage_a", "anchor_root"):
        setattr(args, name, getattr(args, name).resolve(strict=True))
    contract = preflight(args)
    if args.preflight_only:
        print(residual.json.dumps(contract, indent=2))
        return
    with residual.qualified_device(args) as hardware:
        run(args, hardware)


if __name__ == "__main__":
    main()
