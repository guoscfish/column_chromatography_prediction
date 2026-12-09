"""Execute V5's receipt-bound residual diagnostics and continuous R0–R3 arms."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd

from src.qgeognn_al.active_learning_v2 import sequential_runner as seq
from src.qgeognn_al.active_learning_v2.protocol import stable_hash
from src.qgeognn_al.artifacts import sha256_file
from src.qgeognn_al.training.predictor import atomic_json
from ..numerical_al_v2_20261127 import run_cuda as cuda
from ..numerical_al_v2_20261127.states import PREREG, load_model
from ..numerical_al_v3_long_horizon_20261129 import admission, run_v3 as v3
from ..numerical_al_v4_method_improvement_20261202 import run_v4 as v4
from ..numerical_al_v4_method_improvement_20261202.ivr import select_gradient_ivr
from .crossfit import run_crossfit
from .runtime import add_device_arguments, qualified_device

HERE = Path(__file__).resolve().parent
CONFIG_FILE = HERE / "FROZEN_CONFIG.json"
CONFIG = json.loads(CONFIG_FILE.read_text())
RESIDUAL = CONFIG["residual"]


def revealed_truth(context, labeled):
    store = context.new_method_store()
    ids = context.ids(labeled[len(context.l0_truth):])
    if not ids:
        return context.l0_truth
    store.freeze_acquisitions(ids)
    return np.vstack((context.l0_truth, store.reveal(ids, "after_acquisition_fit")))


class ResidualTrajectory(v4.PairedTrajectory):
    def noise(self, fit):
        if self.method == "R0":
            return np.eye(2), {}
        budget = max(value for value in RESIDUAL["update_budgets"] if value <= len(self.labeled))
        if budget == CONFIG["initial_labels"]:
            directory = Path(self.options["diagnostics"]) / f"seed_{self.seed}" / f"L{budget}" / "compound"
        else:
            anchor_round = (budget - CONFIG["initial_labels"]) // CONFIG["batch_size"]
            anchor = self.root / f"round_{anchor_round:02d}"
            directory = self.root / "calibration" / f"L{budget}"
            if not (directory / "crossfit_receipt.json").is_file():
                if len(self.labeled) != budget:
                    raise RuntimeError("Missing previous calibration receipt after the calibration budget")
                run_crossfit(self.context, self.labeled, self.truth, "compound", directory,
                             sha256_file(anchor / "fit_receipt.json"))
        report = seq._json(directory / "crossfit_receipt.json")
        expected_ids = self.context.ids(self.labeled[:budget])
        if (report["rows"] != budget or report["scheme"] != "compound"
                or report["context_hash"] != stable_hash(self.context.context_contract)
                or report["labeled_ids_hash"] != seq.ids_hash(expected_ids)
                or sha256_file(directory / "out_of_fold.csv") != report["OOF_csv_sha256"]):
            raise RuntimeError("Frozen covariance does not match this trajectory's revealed prefix")
        return np.asarray(report["noise"][self.method]), {
            "calibration_budget": budget, "calibration_sha256": sha256_file(directory / "crossfit_receipt.json"),
        }

    def acquisition(self, fit):
        start = time.perf_counter()
        root = self.directory
        artifacts = root / "acquisition_artifacts"
        plan = artifacts / "selected_next_batch.csv"
        seal = artifacts / "contract.json"
        if seal.is_file():
            contract = seq._json(seal)
            v3.verify_files(root, contract["files"])
            return pd.read_csv(plan, dtype={"sample_id": str}).sample_id.tolist(), contract, []
        if artifacts.exists():
            v3.seal_attempt(artifacts, self.root / "attempts" / root.name, "partial_residual_acquisition")
        artifacts.mkdir()
        noise, calibration = self.noise(fit)
        model = load_model(self.checkpoint(), fit["fit"]["checkpoint_state_hash"])
        settings = cuda.CONFIG["acquisition"]["gradient"]
        key = (settings["sketch_dimension"], self.seed + settings["projection_seed_offset"])
        ordered = np.r_[self.labeled, self.pool]
        timer = time.perf_counter()
        raw, reused, backend = cuda.current_gradient_bank(
            model, self.context, ordered, key, fit["fit"]["checkpoint_sha256"],
            cache_root=self.root.parents[2] / "gradient_cache",
        )
        gradient_seconds = time.perf_counter() - timer
        scales = [self.context.preprocessing["target_scales"][name] for name in ("V1", "V2")]
        bank = raw / np.asarray(scales)[None, :, None]
        np.save(artifacts / "gradient_bank.npy", bank, allow_pickle=False)
        choice = select_gradient_ivr(bank, self.labeled, self.pool, observation_noise=noise,
                                     batch_size=CONFIG["batch_size"])
        positions = choice["selected_candidate_positions"]
        ids = self.context.ids(self.pool[positions])
        pd.DataFrame({"selection_order": np.arange(len(ids)), "pool_position": positions,
                      "canonical_index": self.pool[positions], "sample_id": ids}).to_csv(plan, index=False)
        atomic_json(artifacts / "score_trace.json", choice["trace"])
        contract = {
            "method": self.method, "outer_seed": self.seed, "source_round": self.round,
            "source_checkpoint_sha256": fit["fit"]["checkpoint_sha256"],
            "ordered_labeled_ids_hash": self.round_identity()["labeled_ids_hash"],
            "ordered_pool_ids_hash": self.round_identity()["pool_ids_hash"],
            "selected_ids_ordered_hash": stable_hash(ids), "elapsed_seconds": time.perf_counter() - start,
            "audit": {**choice["audit"], **calibration, "noise": noise.tolist(),
                      "gradient_cache_reused": reused, "gradient_backend": backend,
                      "gradient_bank_seconds": gradient_seconds},
            "files": v3.files_under(root, artifacts),
        }
        seq._write_json_once(seal, contract)
        return ids, contract, []


def run(args, hardware):
    stage = seq._json(args.stage_a / "queue_contract.json")
    v3.verify_frozen_config(stage)
    args.output.mkdir(parents=True, exist_ok=True)
    contract = {
        "task": args.task, "seeds": args.seeds, "methods": args.methods, "qualified_device": hardware,
        "frozen_config_sha256": sha256_file(CONFIG_FILE),
        "code_sha256": {name: sha256_file(HERE / name) for name in ("run_residual.py", "crossfit.py", "runtime.py")},
        "stage_a_queue_sha256": sha256_file(args.stage_a / "queue_contract.json"),
        "test_truth_access_count": 0,
    }
    seq._write_json_once(args.output / f"{args.task}_contract.json", contract)
    states = {}
    for seed in args.seeds:
        context = seq.SequentialSeedContext(seed, admission.formal_partition(seed), args.output / "contexts" / str(seed), PREREG)
        if args.task == "diagnostics":
            for budget in RESIDUAL["common_diagnostic_budgets"]:
                first = (budget - CONFIG["initial_labels"]) // CONFIG["batch_size"]
                origin = "common" if first == 0 else "gradient_ivr32"
                source = v4.admit_origin(args, context, origin, first, stage)
                labeled = source["labeled"]
                truth = revealed_truth(context, labeled)
                for scheme in RESIDUAL["diagnostic_schemes"]:
                    path = args.output / f"seed_{seed}" / f"L{budget}" / scheme
                    run_crossfit(context, labeled, truth, scheme, path, source["source_receipt_sha256"])
        else:
            source = v4.admit_origin(args, context, "common", 0, stage)
            for method in args.methods:
                path = args.output / "rounds" / f"{method}-{seed}"
                state = ResidualTrajectory(method, context, path, args.anchor_root, source, 0,
                                           {"diagnostics": str(args.diagnostics.resolve())})
                states[method, seed] = state
    if args.task == "trajectory":
        last = (CONFIG["primary_terminal_labels"] - CONFIG["initial_labels"]) // CONFIG["batch_size"]
        for state in states.values():
            state.restore(last)
        for round_index in range(last):
            for (method, seed), state in states.items():
                if state.round <= round_index:
                    atomic_json(args.output / "status.json", {"active": [seed, method, round_index]})
                    state.step()
                    print(f"V5 {method}/{seed} L{len(state.labeled)} sealed", flush=True)
        if any(state.main_fits != last for state in states.values()):
            raise RuntimeError("One or more residual trajectories have incomplete fit counts")
    seq._write_json_once(args.output / f"{args.task}_complete.json", {
        "contract_sha256": sha256_file(args.output / f"{args.task}_contract.json"),
        "formal_main_fits": sum(state.main_fits for state in states.values()),
        "test_truth_access_count": 0,
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=("diagnostics", "trajectory"), required=True)
    for name in ("output", "v3", "stage-a", "anchor-root"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--diagnostics", type=Path)
    parser.add_argument("--seeds", type=int, nargs="+", choices=CONFIG["seeds"], default=CONFIG["seeds"])
    parser.add_argument("--methods", nargs="+", choices=RESIDUAL["arms"], default=RESIDUAL["arms"])
    add_device_arguments(parser)
    args = parser.parse_args()
    if args.task == "trajectory" and args.diagnostics is None:
        parser.error("--diagnostics is required for the trajectory")
    if len(set(args.seeds)) != len(args.seeds) or len(set(args.methods)) != len(args.methods):
        parser.error("Seeds and arms must be unique")
    for archive in (args.v3, args.stage_a, args.anchor_root):
        target = args.output.resolve()
        source = archive.resolve()
        if target.is_relative_to(source) or source.is_relative_to(target):
            parser.error("V5 output must be independent of all archives")
    with qualified_device(args) as hardware:
        run(args, hardware)


if __name__ == "__main__":
    main()
