"""Reconstruct standardized forecast Jacobians from authorized frozen checkpoints."""

from __future__ import annotations

import argparse
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import sys
import tarfile
from tempfile import TemporaryDirectory
import time

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

STUDY = Path(__file__).resolve().parents[1]
ROOT = STUDY.parents[1]
sys.path.insert(0, str(ROOT))

from src.qgeognn_al.active_learning_v2.protocol import stable_hash
from src.qgeognn_al.active_learning_v2.runner import make_label_scrubbed_graphs, predict_outputs
from src.qgeognn_al.active_learning_v2.sequential_runner import _partition
from src.qgeognn_al.artifacts import sha256_file
from src.qgeognn_al.resources import SOURCE_DATA, SOURCE_GRAPH_CACHE
from src.qgeognn_al.training.predictor import loader_pair
from studies.active_learning.numerical_al_v2_20261127.gradients import extract_bank
from studies.active_learning.numerical_al_v2_20261127.states import CONFIG, load_model

FROZEN = ROOT / "research/purellm_protocol_value_audit_20261205"
SEEDS = CONFIG["stage_a"]["seeds"]
FEATURES = ["sample_id", "canonical_smiles", "PE/EA", "loading solvent", "Density g/ml",
            "V/ul", "Volume of loading solvent/ul"]


def require(condition, description):
    if not condition:
        raise ValueError(description)


def raw_inputs():
    require(sha256_file(SOURCE_DATA) == CONFIG["source_sha256"], "canonical source mismatch")
    require(sha256_file(SOURCE_GRAPH_CACHE) == CONFIG["graph_cache_sha256"], "graph cache mismatch")
    features = pd.read_csv(SOURCE_DATA, usecols=FEATURES, dtype={"sample_id": str})
    graphs = torch.load(SOURCE_GRAPH_CACHE, map_location="cpu", weights_only=False)
    require(all(set(item).issubset({"graph", "descriptor", "metadata"}) for item in graphs.values()),
            "unexpected molecular cache fields")
    return features, graphs


def context_indices(seed, features, extra_indices=()):
    split = _partition(seed)
    require(np.array_equal(features.sample_id.to_numpy()[split.canonical_index],
                           split.sample_id.to_numpy()), "canonical partition mismatch")
    validation = split.loc[split.role.eq("validation"), "canonical_index"].to_numpy(int)
    extra = np.asarray(extra_indices, dtype=int)
    allowed = split.set_index("canonical_index").loc[extra, "role"]
    require(allowed.isin(["l0", "u0"]).all() and len(np.unique(extra)) == len(extra),
            "extra indices must be unique members of the L0/U0 outer train support")
    return np.r_[validation, extra]


def extract(checkpoint, seed, indices, features, graphs, expected_state_hash):
    """Return mL q50 and standardized J on the requested canonical indices."""
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    preprocessing = payload["preprocessing"]
    scales = np.asarray([preprocessing["target_scales"][f"V{i}"] for i in (1, 2)])
    model = load_model(checkpoint, expected_state_hash)
    atoms, angles = make_label_scrubbed_graphs(features.iloc[indices], graphs, preprocessing["scaler"])
    require(all(torch.count_nonzero(item.y).item() == 0 for item in atoms), "graph is not X-only")
    spec = CONFIG["acquisition"]["gradient"]
    mapping = (spec["sketch_dimension"], seed + spec["projection_seed_offset"])
    local_indices = np.arange(len(indices))
    gradients = extract_bank(model, zip(*loader_pair(atoms, angles, local_indices, 4)),
                             local_indices, maps=[mapping], engine="chunk", block_size=4)[mapping]
    predictions, positions = predict_outputs(model, atoms, angles, local_indices)
    require(np.array_equal(positions, local_indices), "prediction order mismatch")
    return predictions[:, (1, 4)], gradients / scales[None, :, None], scales


def frozen_members():
    names = ("fit_receipt.json", "labeled_indices.npy", "unlabeled_indices.npy", "model/best.pt")
    locations = {f"rounds/fixed_chemical32-{seed}/round_00/{name}": (seed, name)
                 for seed in SEEDS for name in names}
    manifest = json.loads((FROZEN / "l333_frozen_inputs_manifest.json").read_text())["members"]
    members = {}
    with tarfile.open(FROZEN / "l333_frozen_inputs.tar.gz") as archive:
        for member in archive:
            if member.name in locations:
                raw = archive.extractfile(member).read()
                require(sha256(raw).hexdigest() == manifest[member.name]["sha256"], member.name)
                members[locations[member.name]] = raw
    require(len(members) == len(locations), "L333 frozen archive is incomplete")
    return members


def save_forward(args, inputs, seed, checkpoint, checkpoint_sha256, expected_state_hash, scales,
                 extra_indices=()):
    started = time.perf_counter()
    features, graphs = inputs
    require(sha256_file(checkpoint) == checkpoint_sha256, "checkpoint bytes mismatch against receipt")
    indices = context_indices(seed, features, extra_indices)
    predictions, gradient, frozen_scales = extract(checkpoint, seed, indices, features, graphs,
                                                    expected_state_hash)
    require(np.array_equal(frozen_scales, [scales["V1"], scales["V2"]]), "endpoint scales mismatch")
    ids = features.sample_id.to_numpy(str)[indices]
    path = args.output / f"seed_{seed}.npz"
    require(not path.exists() and not path.with_suffix(".json").exists(), f"output exists: {path}")
    np.savez_compressed(path, indices=indices, ids=ids, gradient=gradient, q50=predictions,
                        scales=frozen_scales)
    report = {
        "seed": seed, "checkpoint_sha256": checkpoint_sha256,
        "checkpoint_state_hash": expected_state_hash, "sha256": sha256_file(path),
        "validation_rows": len(indices) - len(extra_indices), "additional_x_only_rows": len(extra_indices),
        "ids_hash": stable_hash(ids.tolist()), "source_sha256": CONFIG["source_sha256"],
        "source_graph_cache_sha256": CONFIG["graph_cache_sha256"], "torch": str(torch.__version__),
        "gradient_engine": "CPU chunk", "forward_rows": 4, "block_size": 4,
        "target_reads": 0, "gpu_fits": 0, "api_calls": 0,
        "wall_seconds": time.perf_counter() - started,
    }
    path.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--seeds", nargs="+", type=int, default=SEEDS, choices=SEEDS)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--receipt", type=Path,
                        help="Alternative fit receipt with checkpoint hashes and input.endpoint_scales")
    parser.add_argument("--extra-indices", type=Path, help="Additional outer-train row indices for X-only inference")
    args = parser.parse_args()
    if args.checkpoint and (not args.receipt or len(args.seeds) != 1):
        parser.error("a custom checkpoint requires --receipt and a single --seeds value")
    if not args.checkpoint and (args.receipt or args.extra_indices):
        parser.error("--receipt and --extra-indices require a custom checkpoint")
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    with threadpool_limits(limits=2):
        inputs = raw_inputs()
        if args.checkpoint:
            record = json.loads(args.receipt.read_text())
            fit = record.get("fit", record)
            extra = [] if args.extra_indices is None else np.load(args.extra_indices, allow_pickle=False)
            seed = args.seeds[0]
            anchored = json.loads(frozen_members()[seed, "fit_receipt.json"])
            scales = anchored["fit"]["input"]["endpoint_scales"]
            require(fit.get("input", {}).get("endpoint_scales", scales) == scales, "fit scale differs from L333")
            save_forward(args, inputs, seed, args.checkpoint, fit["checkpoint_sha256"],
                         fit["checkpoint_state_hash"], scales, extra)
            return
        members = frozen_members()
        with TemporaryDirectory() as temp:
            path = Path(temp) / "best.pt"
            for seed in args.seeds:
                fit = json.loads(members[seed, "fit_receipt.json"])
                partition = _partition(seed)
                for role, name, hash_key in (("l0", "labeled_indices.npy", "labeled_ids_hash"),
                                             ("u0", "unlabeled_indices.npy", "pool_ids_hash")):
                    indices = np.load(BytesIO(members[seed, name]), allow_pickle=False)
                    current = partition.loc[partition.role.eq(role), "canonical_index"].to_numpy()
                    require(set(indices) == set(current)
                            and stable_hash(inputs[0].sample_id.iloc[indices].tolist()) == fit[hash_key],
                            f"{seed}: invalid thawed {role} order or membership")
                path.write_bytes(members[seed, "model/best.pt"])
                require(fit["active_labels"] == 333 and not fit["test_truth_access_count"], "invalid L333 receipt")
                item = fit["fit"]
                save_forward(args, inputs, seed, path, item["checkpoint_sha256"],
                             item["checkpoint_state_hash"], item["input"]["endpoint_scales"])


if __name__ == "__main__":
    main()
