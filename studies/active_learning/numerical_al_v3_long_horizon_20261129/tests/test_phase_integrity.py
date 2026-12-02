import json

import numpy as np
import pytest

from src.qgeognn_al.active_learning_v2.protocol import ids_hash, stable_hash
from src.qgeognn_al.artifacts import sha256_file
from src.qgeognn_al.evaluation.point import point_metrics
from studies.active_learning.numerical_al_v3_long_horizon_20261129 import phase_integrity as audit


def write(path, obj):
    path.write_text(json.dumps(obj))
    return sha256_file(path)


def test_review_requires_completed_registered_cohort(tmp_path):
    with pytest.raises(RuntimeError, match="unavailable"):
        audit.audit_phase(tmp_path, 813)
    receipt = tmp_path / "phase_1_completed.json"
    keys = {f"{method}-{seed}": "terminal-sha" for method in audit.METHODS for seed in audit.SEEDS}
    payload = {"target": 813, "trajectories": 30, "test_truth_access_count": 0,
               "main_fits": 375, "auxiliary_fits": 120, "terminal_fit_receipts_sha256": keys}
    write(receipt, payload)
    assert audit.phase_completion(tmp_path, 813, audit.METHODS)[0] == receipt
    del keys["random-157"]
    write(receipt, payload)
    with pytest.raises(RuntimeError, match="completion scope"):
        audit.audit_phase(tmp_path, 813)


def test_partial_route_recomputes_validation_and_checks_post_seal_reveal(tmp_path):
    l0, u0, validation = np.arange(333), np.arange(333, 379), np.arange(379, 383)
    ids = np.asarray([f"row{index}" for index in range(383)])
    selected = u0[:32][::-1]
    picks = ids[selected].tolist()
    truth = np.arange(8, dtype=np.float32).reshape(4, 2)
    predictions = np.arange(24, dtype=np.float32).reshape(4, 6) / 4
    scales = {"V1": 2.5, "V2": 3.0}
    validation_metrics = point_metrics(truth, predictions, scales)
    method = "fixed_chemical32"

    def release(index, labeled, pool):
        directory = tmp_path / f"round_{index:02d}"
        directory.mkdir()
        identity = {"method": method, "seed": 157, "round": index, "active_labels": len(labeled),
                    "test_truth_access_count": 0}
        record = {**identity, "reused_stage_a": index == 0, "source_fit_receipt_sha256": "source",
                  "fit": {"checkpoint_sha256": "anchor" if index == 0 else "child", "test_truth_access_count": 0},
                  "labeled_ids_hash": stable_hash(ids[labeled].tolist()),
                  "pool_ids_hash": stable_hash(ids[pool].tolist()), "validation": validation_metrics, "files": {}}
        for name, values in (("labeled_indices", labeled), ("unlabeled_indices", pool),
                             ("validation_indices", validation), ("validation_predictions", predictions)):
            name = f"{name}.npy"
            np.save(directory / name, values, allow_pickle=False)
            record["files"][name] = sha256_file(directory / name)
        digest = write(directory / "fit_receipt.json", record)
        return directory, identity, digest, record

    root, identity, digest, origin = release(0, l0, u0)
    end, _, terminal, _ = release(1, np.r_[l0, selected], u0[32:])
    write(tmp_path / "source.json", {"checkpoint_sha256": "anchor", "source_receipt_sha256": "source",
                                    "target_scales": scales, "labeled_ids_hash": origin["labeled_ids_hash"],
                                    "pool_ids_hash": origin["pool_ids_hash"]})
    selection = write(root / "selection_receipt.json", {
        **identity, "outgoing_ids": picks, "fit_receipt_sha256": digest, "auxiliary_fits": [],
        "acquisition_contract": {"selected_ids_ordered_hash": stable_hash(picks)},
    })
    reveal_path = root / "reveal_receipt.json"
    event = {"purpose": "after_acquisition_fit", "roles": "u0", "requested_rows": 32,
             "acquisitions_frozen": True, "requested_ids_hash": ids_hash(picks)}
    reveal = {**identity, "selection_receipt_sha256": selection,
              "selected_ids_ordered_hash": stable_hash(picks), "label_access": event}
    write(reveal_path, reveal)
    inputs = (tmp_path, method, 157, 1, ids, l0, u0, validation, truth)
    counts, digest, score = audit.verify_route(*inputs)
    assert digest == terminal and score == validation_metrics["combined_normalized_rmse"]
    assert counts == {"main_fits": 1, "auxiliary_fits": 0, "round_states": 2, "ordered_transitions": 1}
    write(end / "selection_receipt.json", {})
    with pytest.raises(RuntimeError, match="later outgoing"):
        audit.verify_route(*inputs)
    (end / "selection_receipt.json").unlink()
    event["acquisitions_frozen"] = False
    write(reveal_path, reveal)
    with pytest.raises(RuntimeError, match="invalid reveal support"):
        audit.verify_route(*inputs)
