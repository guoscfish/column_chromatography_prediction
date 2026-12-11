"""Inventory or verify the sealed Random L813 inputs for an ensemble-middle shard."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from threadpoolctl import threadpool_limits

from src.qgeognn_al.active_learning_v2 import sequential_runner as seq
from src.qgeognn_al.artifacts import sha256_file
from studies.active_learning.numerical_al_v2_20261127.states import PREREG, check_inputs
from studies.active_learning.numerical_al_v3_long_horizon_20261129 import admission, phase_integrity, run_v3
from studies.active_learning.numerical_al_v4_method_improvement_20261202.run_v4 import admit_origin


ANCHORS = Path("formal_cuda/row4g_b32_20261124/trajectories")
STAGE_A = Path("numerical_al_v2_20261127/a100_sxm_42095/stage_a_same_card")
V3 = Path("numerical_al_v3_long_horizon_20261129/trajectories_a100")
BUDGET = 813
LAST = run_v3.FINAL_ROUNDS[BUDGET]
SEEDS = run_v3.SEEDS
ARCHIVE_MODEL_FILES = ("best.pt", "fit_audit.json", "history.csv", "predictions.csv.gz")


def required_paths(seeds):
    yield STAGE_A / "queue_contract.json"
    yield V3 / "phase_1_completed.json"
    for seed in seeds:
        route = f"random-{seed}"
        anchor = ANCHORS / route / "rounds/random/round_00"
        for name in ("contract.json", "labeled_indices.npy", "unlabeled_indices.npy", "model/best.pt"):
            yield anchor / name
        stage = STAGE_A / "windows" / route
        for name in ("run_contract.json", "completed.json", "context/context.json"):
            yield stage / name
        cut = run_v3.starting_round("random")
        for index in range(cut + 1):
            directory = stage / f"round_{index:02d}"
            yield directory / "round_receipt.json"
            if index:
                for name in ARCHIVE_MODEL_FILES:
                    yield directory / "model" / name
            if index < cut:
                for name in ("contract.json", "selected_next_batch.csv"):
                    yield directory / "acquisition_artifacts" / name
        archive = V3 / "rounds" / route
        yield archive / "source.json"
        for index in range(cut, LAST + 1):
            directory = archive / f"round_{index:02d}"
            for name in ("fit_receipt.json", "labeled_indices.npy", "unlabeled_indices.npy", "validation_indices.npy"):
                yield directory / name
            if index < LAST:
                yield directory / "selection_receipt.json"
                yield directory / "reveal_receipt.json"
        for name in ARCHIVE_MODEL_FILES:
            yield archive / f"round_{LAST:02d}" / "model" / name


def manifest(root, seeds):
    phase_path, phase = phase_integrity.phase_completion(root / V3, BUDGET, run_v3.METHODS)
    paths = tuple(required_paths(seeds))
    missing = [str(relative) for relative in paths if not (root / relative).is_file()]
    if missing:
        raise FileNotFoundError(f"Frozen source lacks {len(missing)} files: {', '.join(missing[:8])}")
    files = {str(relative): {"size": (root / relative).stat().st_size, "sha256": sha256_file(root / relative)}
             for relative in paths}
    for seed in seeds:
        route = f"random-{seed}"
        terminal = str(V3 / "rounds" / route / f"round_{LAST:02d}" / "fit_receipt.json")
        if files[terminal]["sha256"] != phase["terminal_fit_receipts_sha256"][route]:
            raise RuntimeError(f"Historical Random L813 fit no longer matches the sealed V3 phase for seed {seed}")
    return {"schema_version": 1, "mode": "ensemble_middle_random_L813", "seeds": list(seeds),
            "phase_1_sha256": files[str(phase_path.relative_to(root))]["sha256"], "files": files}


def compare(root, source):
    seeds, files = source["seeds"], source["files"]
    if (source["schema_version"] != 1 or source["mode"] != "ensemble_middle_random_L813"
            or not seeds or len(set(seeds)) != len(seeds) or not set(seeds) <= set(SEEDS)
            or set(files) != {str(relative) for relative in required_paths(seeds)}
            or source["phase_1_sha256"] != files[str(V3 / "phase_1_completed.json")]["sha256"]):
        raise ValueError("Transfer manifest does not contain the exact registered Random L813 inputs")
    missing, changed = [], []
    for name, expected in files.items():
        path = root / name
        if path.is_symlink() and not path.is_file():
            changed.append(name)
        elif not path.exists():
            missing.append(name)
        elif (not path.is_file() or path.stat().st_size != expected["size"]
                or sha256_file(path) != expected["sha256"]):
            changed.append(name)
    return missing, changed


def verify_admission(root, seeds):
    """Run the same origin admission as production without invoking CUDA or fitting."""
    check_inputs()
    options = SimpleNamespace(anchor_root=root / ANCHORS, stage_a=root / STAGE_A, v3=root / V3)
    stage = seq._json(options.stage_a / "queue_contract.json")
    run_v3.verify_frozen_config(stage)
    with TemporaryDirectory(prefix="random_l813_admit_") as scratch, threadpool_limits(2):
        for seed in seeds:
            context = seq.SequentialSeedContext(seed, admission.formal_partition(seed), Path(scratch) / str(seed), PREREG)
            admitted = admit_origin(options, context, "random", LAST, stage)
            print(json.dumps({"seed": seed, "historical_random_budget": len(admitted["labeled"]),
                              "fit_receipt_sha256": admitted["source_receipt_sha256"],
                              "checkpoint_sha256": admitted["fit"]["checkpoint_sha256"],
                              "new_fits": 0, "test_truth_access_count": 0}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, required=True)
    commands = parser.add_subparsers(dest="command", required=True)
    export = commands.add_parser("manifest", help="Hash the minimal source set on EIAS")
    export.add_argument("--seed", type=int, action="append", choices=SEEDS)
    for command in ("missing-file-list", "verify"):
        subparser = commands.add_parser(command)
        subparser.add_argument("--manifest", default="-", help="Trusted source manifest JSON or - for standard input")
        if command == "verify":
            subparser.add_argument("--admit", action="store_true", help="Also replay the production CPU origin admission")
    args = parser.parse_args()
    root = args.project_root.resolve(strict=True)
    if args.command == "manifest":
        seeds = args.seed or SEEDS
        if len(seeds) != len(set(seeds)):
            parser.error("Provide each seed once")
        print(json.dumps(manifest(root, seeds)))
        return
    source = json.load(sys.stdin) if args.manifest == "-" else json.loads(Path(args.manifest).read_text())
    missing, changed = compare(root, source)
    if args.command == "missing-file-list" and not changed:
        for name in missing:
            print(name)
        return
    report_stream = sys.stderr if args.command == "missing-file-list" else sys.stdout
    print(json.dumps({"files": len(source["files"]), "missing": missing, "changed": changed}),
          file=report_stream, flush=True)
    if missing or changed:
        raise SystemExit(2)
    if args.command == "verify" and args.admit:
        verify_admission(root, source["seeds"])


if __name__ == "__main__":
    main()
