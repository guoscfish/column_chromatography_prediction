import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.qgeognn_al.active_learning_v2.protocol import ids_hash, stable_hash
from src.qgeognn_al.artifacts import sha256_file
from studies.active_learning.numerical_al_v5_comprehensive_20261209 import analyze_fixed_reference as analysis
from studies.active_learning.numerical_al_v5_comprehensive_20261209 import merge_fixed_reference_shards as merger


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data) + "\n")
    return sha256_file(path)


def fake_parity(directory, reference, gpu):
    members = {str(seed): write(directory / gpu / f"seed_{seed}/seed_parity.json", {
        "seed": seed, "seed_pass": True, "test_truth_access_count": 0, "newly_revealed_candidate_labels": 0,
    }) for seed in merger.SEEDS}
    path = directory / gpu / "hardware_parity.json"
    write(path, {"status": "PASS", "reference_gpu_uuid": "GPU-reference", "gpu_uuid": gpu,
                 "seeds": list(merger.SEEDS), "passed_seeds": list(merger.SEEDS), "parity_refits": len(merger.SEEDS),
                 "source_contract_sha256": sha256_file(reference / "contract.json"), "training_source": {},
                 "test_truth_access_count": 0, "newly_revealed_candidate_labels": 0, "per_seed_receipts_sha256": members,
                 "packages": {"torch": "fixture"}})
    return path


def fake_shard(root, seed, parity, gpu, *, diverge=False):
    scope = "late"
    start, end = map(merger.budget_round, merger.WINDOWS[scope])
    split = merger.formal_partition(seed).sort_values("canonical_index")
    ids = split.sample_id.astype(str).to_numpy()
    l0, u0, dev = (split.loc[split.role.eq(role), "canonical_index"].to_numpy() for role in ("l0", "u0", "validation"))
    origin_l, origin_u = np.r_[l0, u0[:32 * start]], u0[32 * start:]
    methods = merger.METHODS
    states = {method: (origin_l, origin_u) for method in methods}
    pairs, metrics = [], []
    for index in range(start, end + 1):
        outgoing, choices = {}, {}
        budget = 333 + index * 32
        for method in methods:
            l, u = states[method]
            route = root / f"rounds/seed_{seed}/{method}"
            directory = route / f"round_{index:02d}"
            directory.mkdir(parents=True)
            identity = {"seed": seed, "method": method, "round": index, "active_labels": budget,
                        "labeled_ids_hash": stable_hash(ids[l].tolist()), "pool_ids_hash": stable_hash(ids[u].tolist()),
                        "test_truth_access_count": 0}
            reused = not diverge and method == methods[1] and index > start
            checkpoint = f"checkpoint-{seed}-{index}" + (f"-{method}" if diverge and index > start else "")
            if index == start:
                write(route / "source.json", {**identity, "checkpoint_sha256": checkpoint, "checkpoint_state_hash": checkpoint,
                        "source_receipt_sha256": "source-proof", "training": {"seed": seed}, "context_hash": "frozen",
                        "source_origin": "V3_IVR_L1229", "target_scales": {"V1": 1., "V2": 2.}})
            files = {"model/best.pt": checkpoint}
            arrays = l, u, dev, np.zeros((len(dev), 6), dtype=np.float32)
            for name, array in zip(merger.FIT_ARRAYS, arrays, strict=True):
                path = directory / f"{name}.npy"
                np.save(path, array, allow_pickle=False)
                files[path.name] = sha256_file(path)
            validation = {"all_outputs_finite": True, "combined_normalized_rmse": .5}
            record = {**identity, "reused_stage_a": index == start, "fit": {
                "outer_seed": seed, "method": methods[0] if reused else method, "round": index, "member": 0, "train_rows": budget,
                "checkpoint_sha256": checkpoint, "checkpoint_state_hash": checkpoint, "initialization_seed": seed,
                "initialization_hash": "same-init", "train_ids_hash": ids_hash(ids[l]), "validation_ids_hash": ids_hash(ids[dev]),
                "test_labels_used_for_fit_or_checkpoint_selection": 0},
                "files": files, "validation": validation, "training_timing": {},
                "source_fit_receipt_sha256": "source-proof" if index == start else None}
            if reused:
                record.update(reused_identical_ordered_prefix=True, prefix_fit_source_sha256=metrics[-1]["fit_sha256"],
                              two_arm_seal_sha256=pairs[-1])
            fit_sha = write(directory / "fit_receipt.json", record)
            metrics.append({"seed": seed, "method": method, "budget": budget, **validation, "training_wall_seconds": 1.,
                            "new_full_fit": index > start and not reused, "fit_sha256": fit_sha})
            if index == end:
                continue
            positions = np.arange(32, 64) if diverge and method == methods[1] else np.arange(32)
            selected = u[positions]
            outgoing[method] = selected.tolist()
            picked = ids[selected].tolist()
            states[method] = np.r_[l, selected], u[~np.isin(u, selected)]
            contract_path, csv_path = (directory / name for name in merger.ACQUISITION)
            csv_path.parent.mkdir()
            with csv_path.open("w", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow(["sample_id"])
                writer.writerows([[item] for item in picked])
            acquisition = {"source_checkpoint_sha256": checkpoint, "source_checkpoint_state_hash": checkpoint,
                           "ordered_labeled_ids_hash": identity["labeled_ids_hash"], "ordered_pool_ids_hash": identity["pool_ids_hash"],
                           "ordered_reference_ids_hash": stable_hash(ids[u if method == methods[0] else u0].tolist()),
                           "selected_ids_ordered_hash": stable_hash(picked)}
            acq_sha = write(contract_path, acquisition)
            choices[method] = write(directory / "selection_receipt.json", {**identity, "outgoing_ids": picked,
                "fit_receipt_sha256": fit_sha, "acquisition_contract": acquisition, "auxiliary_fits": [],
                "files": {merger.ACQUISITION[0]: acq_sha, merger.ACQUISITION[1]: sha256_file(csv_path)}})
            write(directory / "reveal_receipt.json", {**identity, "selection_receipt_sha256": choices[method],
                "selected_ids_ordered_hash": stable_hash(picked), "label_access": {"purpose": "after_acquisition_fit", "roles": "u0",
                    "acquisitions_frozen": True, "requested_rows": 32, "requested_ids_hash": ids_hash(picked)}})
        if index < end:
            equal = outgoing[methods[0]] == outgoing[methods[1]]
            pairs.append(write(root / f"seed_{seed}/paired_round_{index:02d}.json", {"seed": seed, "source_budget": budget,
                "current_and_fixed_ordered_B32_equal": equal, "reuse_next_fit": not diverge, "arms": choices, "test_truth_access_count": 0}))
    n_fits = sum(row["new_full_fit"] for row in metrics)
    write(root / f"seed_{seed}/complete.json", {"seed": seed, "mode": scope, "test_truth_access_count": 0,
          "pair_seals_sha256": pairs, "per_round_metrics": metrics, "new_full_fits": n_fits})
    summary = root / "per_round.csv"
    summary.write_bytes(merger.csv_bytes(metrics))
    write(root / "complete.json", {"seeds": [seed], "method_count": len(methods), "completed_points": len(metrics),
          "new_full_fits": n_fits, "test_truth_access_count": 0, "per_round_sha256": sha256_file(summary)})
    write(root / "contract.json", {"mode": scope, "seeds": [seed], "window": list(merger.WINDOWS[scope]), "methods": list(methods),
          "worker_sha256": "same-worker", "stage_a_sha256": "same-stage", "V3_completion_sha256": "same-V3",
          "maximum_main_fits": (end - start) * len(methods), "batch_size": 32, "test_truth_access_count": 0, "paid_llm_calls": 0,
          "qualification": {"gpu_uuid": gpu, "packages": {"torch": "fixture"}, "hardware_parity_sha256": sha256_file(parity),
                            "lease_file": f"/shared/locks/{gpu}/physical-gpu-0.lock"}})


def test_sealed_disjoint_devices_merge_and_tamper_fails(tmp_path, monkeypatch):
    reference = tmp_path / "reference"
    write(reference / "contract.json", {"gpu_uuid": "GPU-reference", "training_source": {}})
    p1, p2 = (fake_parity(tmp_path / "parities", reference, gpu) for gpu in ("GPU-shard-a", "GPU-shard-b"))
    s1, s2, out = (tmp_path / name for name in ("one", "two", "merged"))
    fake_shard(s1, 157, p1, "GPU-shard-a")
    fake_shard(s2, 887, p2, "GPU-shard-b", diverge=True)
    merger.merge([s2, s1], "late", [p1, p2], reference, [157, 887], out)
    receipt = merger.read(out / "merge_receipt.json")
    assert receipt["seeds"]["157"]["gpu_uuid"] == "GPU-shard-a"
    assert receipt["seeds"]["887"]["gpu_uuid"] == "GPU-shard-b"
    assert receipt["label_reads"] == 0
    assert merger.read(out / "complete.json")["completed_points"] == 16
    assert merger.read(out / "contract.json")["seeds"] == [157, 887]
    public = tmp_path / "features_only.csv"
    ids = merger.formal_partition(157).sort_values("canonical_index").sample_id
    pd.DataFrame({"sample_id": ids, "PE/EA": ["1/1"] * len(ids)}).to_csv(public, index=False)

    class DevelopmentOnly:
        def __init__(self, source, split):
            self.allowed = set(split.loc[split.role.eq("validation"), "sample_id"])

        def reveal(self, ids, purpose):
            assert purpose == "initial_fit" and set(ids) == self.allowed
            return np.zeros((len(ids), 2))

    monkeypatch.setattr(analysis, "SOURCE_DATA", public)
    monkeypatch.setattr(analysis, "RestrictedLabelStore", DevelopmentOnly)
    monkeypatch.setattr(analysis, "point_metrics", lambda truth, pred, scales:
                        {"all_outputs_finite": True, "combined_normalized_rmse": .5})
    monkeypatch.setattr(analysis, "validation_response", lambda *args: [])
    diagnostics = tmp_path / "analysis"
    analysis.analyze(out, diagnostics)
    assert merger.read(diagnostics / "receipt.json")["verified_rounds"] == 16
    files = merger.manifest(s1, "late")
    assert all((s1 / name).is_file() for name in files)
    assert not any(Path(name).name in {"best.pt", "gradient_bank.npy"} for name in files)
    assert len(merger.parity_manifest(p1)) == 6
    with pytest.raises(ValueError, match="differ from requested"):
        merger.merge([s1], "late", [p1], reference, [157, 887], tmp_path / "omitted")
    with pytest.raises(ValueError, match="distinct sealed shards"):
        merger.merge([s1, s1], "late", [p1], reference, [157], tmp_path / "duplicated")
    reveal = next((s2 / "rounds").rglob("reveal_receipt.json"))
    record = merger.read(reveal)
    record["label_access"]["roles"] = "test"
    write(reveal, record)
    bad = tmp_path / "invalid"
    with pytest.raises(RuntimeError, match="invalid reveal support"):
        merger.merge([s1, s2], "late", [p1, p2], reference, [157, 887], bad)
    assert not bad.exists()
