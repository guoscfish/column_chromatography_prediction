from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from src.qgeognn_al.active_learning_v2.protocol import ids_hash, stable_hash
from src.qgeognn_al.artifacts import sha256_file
from src.qgeognn_al.training.predictor import atomic_json
from studies.active_learning.numerical_al_v5_comprehensive_20261209 import publish_ensemble_b3 as worker


def write(path, record):
    atomic_json(path, record)
    return sha256_file(path)


def synthetic_phase(root, parity, seed=157):
    phase = "ensemble_middle"
    origin, first, last, methods = worker.PHASES[phase]
    hardware = {"gpu_uuid": "GPU-fixture", "hardware_parity_sha256": sha256_file(parity),
                "packages": {"torch": "fixture"}, "lease_file": "/lease/GPU-fixture/physical-gpu-0.lock"}
    contract = write(root / "contract.json", {"phase": phase, "origin": origin, "start": 333 + 32 * first,
        "terminal": 333 + 32 * last, "methods": list(methods), "seeds": [seed], "test_truth_access_count": 0,
        "qualified_device": hardware, "stage_a_queue_sha256": "fixture", "source_sha256": {"worker": "fixture"}})
    frame = worker.formal_partition(seed)
    canonical = frame.sort_values("canonical_index").sample_id.astype(str).to_numpy()
    l0, u0, dev = (frame.loc[frame.role.eq(role), "canonical_index"].to_numpy() for role in ("l0", "u0", "validation"))
    terminals = {}
    for method in methods:
        labeled, pool = np.r_[l0, u0[:first * 32]], u0[first * 32:]
        source = root / "rounds" / f"{method}-{seed}"
        k = int(method.split("_k")[1])
        for i in range(first, last + 1):
            budget = 333 + 32 * i
            direc = source / f"round_{i:02d}"
            checkpoint = direc / "model/best.pt"
            checkpoint.parent.mkdir(parents=True)
            checkpoint.write_text(f"same checkpoint in each arm at round {i}")
            checkpoint_sha = sha256_file(checkpoint)
            files = {"model/best.pt": checkpoint_sha}
            arrays = {"labeled_indices": labeled, "unlabeled_indices": pool, "validation_indices": dev,
                      "validation_predictions": np.zeros((len(dev), 6), dtype=np.float32)}
            for name, values in arrays.items():
                path = direc / f"{name}.npy"
                np.save(path, values, allow_pickle=False)
                files[path.name] = sha256_file(path)
            identity = {"seed": seed, "method": method, "round": i, "active_labels": budget, "test_truth_access_count": 0,
                        "labeled_ids_hash": stable_hash(canonical[labeled].tolist()), "pool_ids_hash": stable_hash(canonical[pool].tolist())}
            if i == first:
                write(source / "source.json", {**identity, "source_origin": origin, "options": {"qualified_device": hardware},
                    "checkpoint_sha256": checkpoint_sha, "checkpoint_state_hash": checkpoint_sha, "training": {},
                    "source_receipt_sha256": "same-anchor", "target_scales": {"V1": 1., "V2": 2.}, "context_hash": "fixture"})
            fit = write(direc / "fit_receipt.json", {**identity, "fit": {"checkpoint_sha256": checkpoint_sha,
                "checkpoint_state_hash": checkpoint_sha, "test_labels_used_for_fit_or_checkpoint_selection": 0,
                "outer_seed": seed, "method": method, "round": i, "member": 0, "train_rows": budget,
                "train_ids_hash": ids_hash(canonical[labeled]), "validation_ids_hash": ids_hash(canonical[dev]),
                "initialization_seed": 1234, "initialization_hash": "same-init"}, "reused_stage_a": i == first, "files": files,
                "source_fit_receipt_sha256": "same-anchor" if i == first else None,
                "validation": {"combined_normalized_rmse": .7 - (i - first) * k / 100., "all_outputs_finite": True}})
            if i == last:
                terminals[f"{method}-{seed}"] = fit
                continue
            artifact = direc / "acquisition_artifacts"
            state = {"qualified_device": hardware, "outer_seed": seed, "source_round": i, "checkpoint_sha256": checkpoint_sha,
                     "checkpoint_state_hash": checkpoint_sha, "ordered_L_sha256": identity["labeled_ids_hash"],
                     "ordered_U_sha256": identity["pool_ids_hash"], "ordered_validation_sha256": stable_hash(canonical[dev].tolist())}
            digest = stable_hash(state)
            file_names = {f"acquisition_artifacts/committee_state.json": write(artifact / "committee_state.json", state)}
            aux = [{"member": m, "reused": True, "state_sha256": digest, "train_ids_hash": ids_hash(canonical[labeled]),
                    "validation_ids_hash": ids_hash(canonical[dev]), "test_truth_access_count": 0} for m in range(1, k)]
            file_names["acquisition_artifacts/auxiliary_fits.json"] = write(artifact / "auxiliary_fits.json", aux)
            picked = canonical[pool[:32]].tolist()
            pd.DataFrame({"sample_id": picked, "pool_position": np.arange(32), "canonical_index": pool[:32]}).to_csv(
                artifact / "selected_next_batch.csv", index=False)
            file_names["acquisition_artifacts/selected_next_batch.csv"] = sha256_file(artifact / "selected_next_batch.csv")
            acq = {"method": method, "outer_seed": seed, "source_round": i, "source_checkpoint_sha256": checkpoint_sha,
                "source_checkpoint_state_hash": checkpoint_sha, "ordered_labeled_ids_hash": identity["labeled_ids_hash"],
                "ordered_pool_ids_hash": identity["pool_ids_hash"], "ordered_reference_ids_hash": identity["pool_ids_hash"],
                "selected_ids_ordered_hash": stable_hash(picked), "audit": {"committee_state_sha256": digest, "member_count": k,
                "formal_evaluation_member": 0, "new_auxiliary_fits": 0, "new_auxiliary_training_seconds": 0., "initial_risk": .8,
                "final_risk": .7, "factor_diagnostics": {"numerical_rank": k - 1, "effective_rank": 1.5}}, "files": file_names}
            acq_sha = write(artifact / "contract.json", acq)
            selected = write(direc / "selection_receipt.json", {**identity, "outgoing_ids": picked, "acquisition_contract": acq,
                "files": {**file_names, "acquisition_artifacts/contract.json": acq_sha}, "auxiliary_fits": aux,
                "elapsed_seconds": 1., "fit_receipt_sha256": fit})
            write(direc / "reveal_receipt.json", {**identity, "selection_receipt_sha256": selected,
                "selected_ids_ordered_hash": stable_hash(picked), "label_access": {"purpose": "after_acquisition_fit",
                "roles": "u0", "requested_rows": 32, "requested_ids_hash": ids_hash(picked), "acquisitions_frozen": True}})
            labeled, pool = np.r_[labeled, pool[:32]], pool[32:]
    write(root / "complete.json", {"contract_sha256": contract, "completed_main_fits": 9, "auxiliary_created_fits": 0,
                                    "terminal_fit_sha256": terminals, "test_truth_access_count": 0})


def test_b3_pub_uses_k3_baseline_and_rejects_overlap(tmp_path, monkeypatch):
    monkeypatch.setattr(worker, "parity_for", lambda *inputs: None)
    reference = tmp_path / "reference"
    write(reference / "contract.json", {})
    parity = tmp_path / "qualification" / "hardware_parity.json"
    write(parity, {})
    shard = tmp_path / "shard"
    synthetic_phase(shard, parity)
    args = SimpleNamespace(shard=[shard], phase="ensemble_middle", parity=[parity], parity_source=reference,
                           output=tmp_path / "published", expect_seed=[157], geometry=False)
    worker.publish(args)
    receipt = worker.read(args.output / "idt_complete.json")
    assert receipt["completed_main_fits"] == 9 and receipt["completed_budget_points"] == 12
    assert receipt["common_state_overlap_pairs"] == 9 and receipt["test_truth_access_count"] == 0
    effects = pd.read_csv(args.output / "paired_effects.csv")
    assert set(effects.baseline) == {"ensemble_ivr_k3"} and set(effects.method) == {"ensemble_ivr_k5", "ensemble_ivr_k10"}
    for line in (args.output / "manifest.sha256").read_text().splitlines():
        digest, name = line.split("  ")
        assert digest == sha256_file(args.output / Path(name))
    args.output = tmp_path / "rejected-duplicate"
    args.shard.append(shard)
    with pytest.raises(ValueError, match="Duplicate seeds"):
        worker.publish(args)
    args.shard.pop()
    reveal = next((shard / "rounds").rglob("reveal_receipt.json"))
    data = worker.read(reveal)
    data["label_access"]["roles"] = "test"
    write(reveal, data)
    with pytest.raises(ValueError, match="selection/reveal seal"):
        worker.publish(args)
