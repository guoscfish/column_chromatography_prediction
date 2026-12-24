"""Load a Random CUDA state and bind every observation to its archived receipt."""

from __future__ import annotations

import json
from pathlib import Path
import tarfile

import numpy as np

from src.qgeognn_al.active_learning_v2 import sequential_runner as seq
from src.qgeognn_al.active_learning_v2.gradient_features import state_dict_hash
from src.qgeognn_al.active_learning_v2.protocol import ids_hash, stable_hash
from src.qgeognn_al.artifacts import sha256_file

STUDY = Path(__file__).resolve().parent
ROOT = STUDY.parents[2]
CONFIG = json.loads((STUDY / "FROZEN_CONFIG.json").read_text())
CUDA_REPORT = ROOT / "reports/eit_cuda_three_methods_20261124"
LEGACY_INPUT = json.loads((CUDA_REPORT / "evidence/qualification_verified/source_receipt.json").read_text())
COMPACT_ARCHIVE_SHA256 = "f44069ba9fe7e763f562cd78aea1096dd50e1fc6b77bf52afd5838f54c48ef3c"
PREREG = "a419ea75e7894004aef393cb3734a7ae5e1356a1"


def check_inputs():
    expected = (CONFIG["source_sha256"], CONFIG["graph_cache_sha256"])
    if tuple(map(sha256_file, (seq.SOURCE_DATA, seq.SOURCE_GRAPH_CACHE))) != expected:
        raise RuntimeError("canonical data or graph cache changed")
    paths = seq.code_hashes()
    for key, digest in paths.items():
        if LEGACY_INPUT["sha256"].get(key, digest) != digest:
            raise RuntimeError(f"historical sequential source differs: {key}")


def archive_record(seed, arm, relative):
    name = f"{arm}-{seed}"
    outer = CUDA_REPORT / "archives" / f"{name}.tar.gz"
    if not outer.exists():
        compact = STUDY / "FROZEN_ARCHIVE_RECEIPTS.json"
        if sha256_file(compact) != COMPACT_ARCHIVE_SHA256:
            raise RuntimeError("portable archive receipt hash changed")
        return seq._json(compact)[f"{name}/{relative}"]
    fragment = f"/{name}/rounds/{arm}/{relative}"
    with tarfile.open(outer, "r|gz") as archive:
        for member in archive:
            if member.name.endswith(fragment) and member.isfile():
                return json.load(archive.extractfile(member))
    raise FileNotFoundError(f"{name}: {relative}")


def snapshot(context, anchor_root, source_round):
    seed = context.seed
    round_name = f"round_{source_round:02d}"
    base = anchor_root / f"random-{seed}" / "rounds/random" / round_name
    receipt = seq._json(base / "contract.json")
    for name in ("model/best.pt", "labeled_indices.npy", "unlabeled_indices.npy"):
        if sha256_file(base / name) != receipt["files"][name]:
            raise RuntimeError(f"snapshot does not match receipt: {name}")
    if receipt != archive_record(seed, "random", f"{round_name}/contract.json"):
        raise RuntimeError("snapshot receipt differs from repository archive")
    inputs = receipt["input"]
    labeled = np.load(base / "labeled_indices.npy", allow_pickle=False)
    pool = np.load(base / "unlabeled_indices.npy", allow_pickle=False)
    l_ids, u_ids = context.ids(labeled), context.ids(pool)
    outer = np.r_[labeled, pool]
    n_l0 = len(context.roles["l0"])
    if (inputs["outer_seed"] != seed or inputs["round"] != source_round
            or len(labeled) != 333 + 32 * source_round or not np.array_equal(labeled[:n_l0], context.roles["l0"])
            or not np.array_equal(np.sort(outer), np.sort(context.outer))
            or ids_hash(l_ids) != inputs["L_t_ids_hash"] or ids_hash(u_ids) != inputs["U_t_ids_hash"]
            or stable_hash(l_ids) != inputs["ordered_L_t_hash"] or stable_hash(u_ids) != inputs["ordered_U_t_hash"]
            or inputs["training_config"] != context.training_config(0)
            or inputs["endpoint_scales"] != context.preprocessing["target_scales"]
            or inputs["endpoint_scales_fit_ids_hash"] != context.preprocessing["target_scale_fit_ids_hash"]
            or receipt["test_truth_access_count"]):
        raise RuntimeError("snapshot L/U, seed, scales, or training contract does not match")
    path = base / "model/best.pt"
    if sha256_file(path) != receipt["checkpoint_sha256"]:
        raise RuntimeError("checkpoint digest mismatch")
    return labeled, pool, path, receipt


def load_model(path, expected_state_hash):
    model = seq.load_predictor_checkpoint(path)
    if state_dict_hash(model) != expected_state_hash:
        raise RuntimeError(f"checkpoint parameter state mismatch: {path}")
    return model


def hybrid_anchor_paths(context, anchor_root, labeled, pool, receipt):
    """Only round-00 auxiliaries may be reused across the two historical arms."""
    seed = context.seed
    hybrid = archive_record(seed, "hybrid", "round_00/contract.json")
    for key in ("checkpoint_sha256", "checkpoint_state_hash", "initialization_hash"):
        if hybrid[key] != receipt[key]:
            raise RuntimeError("Hybrid and Random anchor differ")
    for key in ("ordered_L_t_hash", "ordered_U_t_hash", "endpoint_scales", "training_config"):
        if hybrid["input"][key] != receipt["input"][key]:
            raise RuntimeError("Hybrid and Random anchor state differs")
    if (stable_hash(context.ids(labeled)) != hybrid["input"]["ordered_L_t_hash"]
            or stable_hash(context.ids(pool)) != hybrid["input"]["ordered_U_t_hash"]):
        raise RuntimeError("auxiliary ensemble reuse requested outside verified L333")
    base = anchor_root / f"hybrid-{seed}" / "rounds/hybrid/round_00/acquisition_artifacts"
    for member in (1, 2):
        relative = f"ensemble_member_{member}/fit_audit.json"
        audit = seq._json(base / relative)
        if audit != archive_record(seed, "hybrid", f"round_00/acquisition_artifacts/{relative}"):
            raise RuntimeError("auxiliary fit audit differs from archived record")
        path = (base / relative).with_name("best.pt")
        if (sha256_file(path) != audit["checkpoint_sha256"] or audit["train_rows"] != len(labeled)
                or audit["train_ids_hash"] != ids_hash(context.ids(labeled))
                or audit["validation_ids_hash"] != ids_hash(context.ids(context.roles["validation"]))):
            raise RuntimeError("auxiliary checkpoint or training support differs")
        yield path, audit
