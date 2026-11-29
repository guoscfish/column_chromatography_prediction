"""Build the deterministic source overlay for the existing EIT CUDA environment."""

from __future__ import annotations

import argparse
import ast
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import tarfile

STUDY = Path(__file__).resolve().parent
ROOT = STUDY.parents[2]
SPLITS = ROOT / "studies/active_learning/qgeognn_v2_row_sequential_b32/splits"
SOURCE_RECEIPT = ROOT / "reports/eit_cuda_three_methods_20261124/evidence/qualification_verified/source_receipt.json"
FILES = (
    "FROZEN_CONFIG.json", "FROZEN_CONFIG.sha256", "FROZEN_ARCHIVE_RECEIPTS.json", "states.py",
    "run_cuda.py", "cuda_vjp_smoke.py", "gradients.py", "numerical_selectors.py", "posterior.py", "emcm.py",
    "cuda_hardware_parity.py", "CUDA_HARDWARE_PARITY_CONFIG.json", "CUDA_HARDWARE_PARITY_REFERENCE.json",
    "queue_stage_a.py", "cuda_vjp_pool_qualification.py",
)
ANALYSIS_FILES = (
    "capture_frozen.py", "summarize_cuda_windows.py", "summarize_local_response.py", "audit_purellm.py",
    "audit_archived_cuda.py", "historical_cuda/stage_a_validation_points.csv", "plot_cuda_windows.py",
    "run_a100_pilot.py", "run_a100_stage_a.py", "summarize_a100_stage_a.py",
    "run_a100_stage_b.py", "summarize_a100_stage_b.py", "A100_STAGE_B_CONFIG.json",
    "receipts/a100_stage_a/full/a100_screening_decision.json",
    "run_a100_ensemble_diagnostics.py", "A100_ENSEMBLE_DIAGNOSTIC_PLAN.json",
    "compare_nested_ensembles.py", "NESTED_ENSEMBLE_PROTOCOL.json",
    "ensemble_diagnostics.py", "ENSEMBLE_DIAGNOSTIC_CONFIG.json",
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--include-analysis", action="store_true")
    args = parser.parse_args()
    members = FILES + ANALYSIS_FILES if args.include_analysis else FILES
    member_set = set(members)
    for name in members:
        if name.endswith(".py"):
            for node in ast.walk(ast.parse((STUDY / name).read_text())):
                if isinstance(node, ast.ImportFrom) and node.level == 1 and node.module:
                    dependency = node.module + ".py"
                    if (STUDY / dependency).exists() and dependency not in member_set:
                        raise RuntimeError(f"release is missing {dependency}, used by {name}")
    inputs = ()
    if args.include_analysis:
        seeds = json.loads((STUDY / "FROZEN_CONFIG.json").read_text())["stage_a"]["seeds"]
        inputs = (SPLITS / "split_manifest.json", *(SPLITS / f"row_seed_{seed}.csv" for seed in seeds))
    digests = {}
    with tarfile.open(args.output, "x", format=tarfile.USTAR_FORMAT) as archive:
        for path in sorted((SOURCE_RECEIPT, *inputs, *(STUDY / name for name in members))):
            data = path.read_bytes()
            name = path.relative_to(ROOT).as_posix()
            record = tarfile.TarInfo(name)
            record.size = len(data)
            archive.addfile(record, BytesIO(data))
            digests[name] = sha256(data).hexdigest()
    print(json.dumps({"archive_sha256": sha256(args.output.read_bytes()).hexdigest(),
                      "file_sha256": digests}, indent=2))


if __name__ == "__main__":
    main()
