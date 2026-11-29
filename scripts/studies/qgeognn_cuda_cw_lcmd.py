"""Run the historical Center/Width gradient LCMD acquisition on a CUDA fit."""

from pathlib import Path
import time
from unittest.mock import patch

import numpy as np
import pandas as pd

from src.qgeognn_al.active_learning_v2 import gradient_features, runner, sequential_runner as seq
from src.qgeognn_al.active_learning_v2.benchmark_protocol import sketch_seed
from src.qgeognn_al.active_learning_v2.cache import array_hash
from src.qgeognn_al.active_learning_v2.cw_lcmd_extension_runner import select_current_cw_lcmd
from src.qgeognn_al.active_learning_v2.cw_lcmd_extension_study import (
    BATCH_SIZE, METHOD as HISTORICAL_METHOD, SKETCH_DIMENSION,
)
from src.qgeognn_al.active_learning_v2.gradient_transforms import center_width_transform
from src.qgeognn_al.active_learning_v2.protocol import ids_hash, stable_hash
from src.qgeognn_al.artifacts import sha256_file
from src.qgeognn_al.training.predictor import atomic_json


def _checked_loaders(atom, angle, indices, batch_size=1):
    if batch_size != 1:
        raise ValueError("historical CW gradient sketch uses one graph per batch")
    atom_loader, angle_loader = runner.loader_pair(atom, angle, indices, batch_size)

    def ordered_atoms():
        for position, batch in zip(indices, atom_loader, strict=True):
            if int(batch.canonical_position.item()) != position:
                raise RuntimeError("CW gradient batch does not match the ordered canonical row")
            yield batch

    return ordered_atoms(), angle_loader


def acquire_next(context, round_index, labeled_indices, unlabeled_indices, labeled_truth,
                 evaluation_fit, directory: Path):
    """Acquire from current X using only the L0 transform and the current checkpoint."""
    current = np.r_[labeled_indices, unlabeled_indices]
    expected = np.r_[context.roles["l0"], context.roles["u0"]]
    if (not np.array_equal(labeled_indices[:len(context.roles["l0"])], context.roles["l0"])
            or not np.array_equal(np.sort(current), np.sort(expected))):
        raise RuntimeError("CW gradient rows must be a disjoint exhaustive L_t and U_t partition")
    labeled_ids = context.ids(labeled_indices)
    unlabeled_ids = context.ids(unlabeled_indices)
    transform, transform_audit = center_width_transform(context.l0_truth)
    seed = sketch_seed(context.seed)
    checkpoint = directory / "model/best.pt"
    checkpoint_sha = sha256_file(checkpoint)
    if checkpoint_sha != evaluation_fit["checkpoint_sha256"]:
        raise RuntimeError("CW acquisition checkpoint does not match this round's fit")
    input_contract = {
        "outer_seed": context.seed,
        "method": "cw_lcmd",
        "historical_method": HISTORICAL_METHOD,
        "source_round": round_index,
        "acquisition_round": round_index + 1,
        "L_t_ids_hash": ids_hash(labeled_ids),
        "U_t_ids_hash": ids_hash(unlabeled_ids),
        "ordered_current_ids_hash": stable_hash(labeled_ids + unlabeled_ids),
        "evaluation_checkpoint_sha256": checkpoint_sha,
        "evaluation_checkpoint_state_hash": evaluation_fit["checkpoint_state_hash"],
        "center_width_transform": transform_audit,
        "sketch_dimension": SKETCH_DIMENSION,
        "sketch_seed": seed,
        "batch_size": BATCH_SIZE,
        "centers_are_current_L_t": True,
        "test_truth_access_count": 0,
    }
    if cached := seq._load_completed_acquisition(directory, input_contract):
        return cached[0], cached[1], []

    artifacts = directory / "acquisition_artifacts"
    artifacts.mkdir(parents=True, exist_ok=True)
    model = seq.load_predictor_checkpoint(checkpoint)
    if gradient_features.state_dict_hash(model) != evaluation_fit["checkpoint_state_hash"]:
        raise RuntimeError("CW acquisition model state changed on load")

    def progress(event):
        atomic_json(artifacts / "gradient_progress.json", event)
        count = event["completed_rows"]
        if count in (1, event["total_rows"]) or count % 500 == 0:
            print(f"CW-LCMD round {round_index:02d}: gradient rows {count}/{event['total_rows']}", flush=True)

    started = time.perf_counter()
    with patch.object(gradient_features, "loader_pair", _checked_loaders):
        result = gradient_features.extract_linear_output_gradient_sketches(
            model, context.atom, context.angle, current, transform,
            dimension=SKETCH_DIMENSION, sketch_seed=seed, progress=progress,
        )
    gradient_seconds = time.perf_counter() - started
    features = result.features
    if features.shape != (len(current), SKETCH_DIMENSION) or not np.isfinite(features).all():
        raise RuntimeError("CW gradient features do not match the current labeled/pool rows")

    started = time.perf_counter()
    selection = select_current_cw_lcmd(features, len(labeled_indices))
    positions = selection["selected_pool_positions"]
    selector_seconds = time.perf_counter() - started
    selected_ids = np.asarray(unlabeled_ids)[positions].tolist()
    if len(set(selected_ids)) != BATCH_SIZE or not set(selected_ids) <= set(unlabeled_ids):
        raise RuntimeError("CW selector returned duplicate, labeled, or out-of-pool IDs")

    feature_path = artifacts / "current_center_width_gradient_features.npz"
    audit_path = artifacts / "gradient_audit.json"
    parameter_path = artifacts / "gradient_parameters.csv"
    trace_path = artifacts / "lcmd_trace.csv"
    selection_path = artifacts / "selected_next_batch.csv"
    np.savez_compressed(feature_path, features=features, canonical_indices=current)
    seq._write_json_once(audit_path, {
        "gradient_audit": result.audit,
        "transform_audit": transform_audit,
        "feature_hash": array_hash(features),
        "current_checkpoint_sha256": checkpoint_sha,
    })
    seq._write_csv_once(parameter_path, pd.DataFrame(result.parameter_audit))
    seq._write_csv_once(trace_path, pd.DataFrame(selection["trace"]))
    seq._write_csv_once(selection_path, pd.DataFrame({
        "outer_seed": context.seed,
        "method": "cw_lcmd",
        "acquisition_round": round_index + 1,
        "selection_order": np.arange(BATCH_SIZE),
        "previous_U_t_position": positions,
        "canonical_index": unlabeled_indices[positions],
        "sample_id": selected_ids,
    }))
    files = (feature_path, audit_path, parameter_path, trace_path, selection_path)
    metadata = {
        "definition": "current_CW_q50_full_network_512D_CountSketch_corrected_LCMD_TP",
        "center_count": selection["center_count"],
        "gradient_extraction_seconds": gradient_seconds,
        "selector_seconds": selector_seconds,
    }
    contract = {
        "input": input_contract,
        "metadata": metadata,
        "selected_ids_ordered_hash": stable_hash(selected_ids),
        "selected_ids_set_hash": ids_hash(selected_ids),
        "files": {str(path.relative_to(directory)): sha256_file(path) for path in files},
    }
    seq._write_json_once(artifacts / "contract.json", contract)
    return selected_ids, contract, []
