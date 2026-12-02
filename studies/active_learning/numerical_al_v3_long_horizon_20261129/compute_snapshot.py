"""Summarize costs from the sealed V3 training and acquisition receipts."""

from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import asdict, dataclass
import json
from pathlib import Path

from src.qgeognn_al.artifacts import sha256_file
from src.qgeognn_al.training.predictor import atomic_json

from .extension_contract import EXTENSION_TARGET, verify_extension_authorization


CONFIG_PATH = Path(__file__).with_name("FROZEN_CONFIG.json")


@dataclass
class Cost:
    fits_sealed: int = 0
    reused_start_fits: int = 0
    main_fits: int = 0
    auxiliary_fits: int = 0
    main_training_seconds: float = 0.0
    main_fit_artifact_wall_seconds: float = 0.0
    auxiliary_training_seconds: float = 0.0
    fit_diagnostic_seconds: float = 0.0
    selection_including_auxiliary_wall_seconds: float = 0.0
    instrumented_pipeline_wall_seconds: float = 0.0
    main_peak_cuda_bytes: int = 0


def read(path):
    return json.loads(path.read_text())


def identity(row):
    return tuple(row[key] for key in ("method", "seed", "round", "active_labels"))


def collect(root, requested_cap=None, *, extension_authorization=None):
    config = read(CONFIG_PATH)
    baseline = config["common_initial_labels"]
    cutoff = config["phase_1"]["terminal_labels"]
    final = config["phase_2"]["terminal_labels"]
    registered_caps = (None, cutoff, final, EXTENSION_TARGET) if extension_authorization else (None, cutoff, final)
    if requested_cap not in registered_caps or (requested_cap == EXTENSION_TARGET) != bool(extension_authorization):
        raise ValueError("cost cap must be a registered endpoint; L1485 requires its extension authorization")
    cap = final if requested_cap is None else requested_cap
    extension_sha = verify_extension_authorization(root, extension_authorization) if extension_authorization else None

    def phase_at(destination):
        if destination <= cutoff:
            return "phase_1"
        return "phase_2" if destination <= final else "phase_3"

    costs = defaultdict(Cost)
    for setup in config["methods"]:
        method = setup["id"]
        first = setup["start_labels"]
        for seed in config["seeds"]:
            trajectory = root / "rounds" / f"{method}-{seed}"
            for index in range((first - baseline) // config["batch_size"],
                               (cap - baseline) // config["batch_size"] + 1):
                directory = trajectory / f"round_{index:02d}"
                source = directory / "fit_receipt.json"
                if not source.is_file():
                    break
                fit = read(source)
                labels = baseline + index * config["batch_size"]
                reused = fit["reused_stage_a"]
                if identity(fit) != (method, seed, index, labels) or fit["test_truth_access_count"] or reused != (labels == first):
                    raise RuntimeError(f"unregistered fit or label boundary violation: {source}")
                row = costs[phase_at(labels), method]
                row.fits_sealed += 1
                row.reused_start_fits += int(reused)
                row.main_fits += int(not reused)
                row.main_training_seconds += float(fit["fit"]["training_seconds"]) if not reused else 0.0
                row.main_fit_artifact_wall_seconds += float(fit["fit_wall_seconds"])
                row.fit_diagnostic_seconds += float(fit["diagnostic_wall_seconds"])
                row.instrumented_pipeline_wall_seconds += float(fit["fit_wall_seconds"]) + float(fit["diagnostic_wall_seconds"])
                peak = int(fit["training_timing"].get("peak_allocated_cuda_bytes", 0))
                row.main_peak_cuda_bytes = max(row.main_peak_cuda_bytes, peak)
                selection_path = directory / "selection_receipt.json"
                if labels == cap or not selection_path.is_file():
                    continue
                selection = read(selection_path)
                if (identity(selection) != identity(fit) or selection["test_truth_access_count"]
                        or selection["fit_receipt_sha256"] != sha256_file(source)):
                    raise RuntimeError(f"unbound selection receipt: {selection_path}")
                aux = [item for item in selection["auxiliary_fits"] if not item["reused"]]
                if len(aux) != setup["auxiliary_fits_per_new_batch"]:
                    raise RuntimeError(f"unexpected new ensemble fit count: {selection_path}")
                row = costs[phase_at(labels + config["batch_size"]), method]
                row.auxiliary_fits += len(aux)
                row.auxiliary_training_seconds += sum(float(item["training_seconds"]) for item in aux)
                row.selection_including_auxiliary_wall_seconds += float(selection["elapsed_seconds"])
                row.instrumented_pipeline_wall_seconds += float(selection["elapsed_seconds"])

    result = {
        "scope": "sealed receipts only",
        "labels_through": cap,
        "frozen_config_sha256": sha256_file(CONFIG_PATH),
        "wall_time_definition": (
            "All timings come from the exclusive CUDA worker. Pipeline wall time sums fit artifact, "
            "diagnostic and acquisition time and includes CPU/I/O. It excludes GPU lease waits, "
            "queue start/restore, unsealed attempts and uninstrumented overhead. Auxiliary training "
            "is already included in selection wall time. This is not a GPU kernel-time measure."
        ),
        "by_method": [{"phase": phase, "method": method, **asdict(row)} for (phase, method), row in sorted(costs.items())],
        "counts": {
            "main_fits": sum(row.main_fits for row in costs.values()),
            "auxiliary_fits": sum(row.auxiliary_fits for row in costs.values()),
            "reused_start_fits": sum(row.reused_start_fits for row in costs.values()),
        },
    }
    if extension_sha is not None:
        result["extension_authorization_sha256"] = extension_sha
        result["phase_3_counts"] = {
            name: sum(getattr(row, name) for (phase, _), row in costs.items() if phase == "phase_3")
            for name in ("main_fits", "auxiliary_fits", "reused_start_fits")
        }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--through", type=int)
    parser.add_argument("--extension-authorization", type=Path)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    result = collect(args.run_root, args.through, extension_authorization=args.extension_authorization)
    atomic_json(args.output, result)
    print(json.dumps(result["counts"], sort_keys=True))


if __name__ == "__main__":
    main()
