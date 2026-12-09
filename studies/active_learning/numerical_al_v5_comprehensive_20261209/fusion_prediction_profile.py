"""Infer public member-0 predictions on common L333 to profile archived fusion batches."""
from __future__ import annotations

import argparse
import hashlib
import io
import json
from pathlib import Path
import tarfile
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from src.qgeognn_al.active_learning_v2.protocol import ids_hash, stable_hash
from src.qgeognn_al.active_learning_v2.runner import predict_outputs

from ..numerical_al_v2_20261127.states import load_model
from .audit_ensemble_fusion_archives import ANCHORS, ROOT, SEEDS, V4_FROZEN, digest


def profile(seed, cache, external_cache, metadata, archive, members, frozen, temporary):
    graph_path = cache / f"seed_{seed}/context/scrubbed_graphs.pt"
    proof_path = graph_path.with_suffix(".pt.contract.json")
    if external_cache is not None:
        graph_path = external_cache / f"seed_{seed}/scrubbed_graphs.pt"
    proof = json.loads(proof_path.read_text())
    identity = proof["contract"]
    if proof["sha256"] != digest(graph_path) or proof["contract_hash"] != stable_hash(identity):
        raise ValueError("Scrubbed graph state provenance changed")
    atom, angle = torch.load(graph_path, map_location="cpu", weights_only=False)
    if any(torch.count_nonzero(g.y) for g in atom):
        raise ValueError("Graph cache contains response values")
    base = f"rounds/fixed_chemical32-{seed}/round_00"

    def protected(name):
        member = f"{base}/{name}"
        content = archive.extractfile(member).read()
        if hashlib.sha256(content).hexdigest() != members[member]["sha256"]:
            raise ValueError("Unbound archived file")
        return content

    source = json.loads(protected("fit_receipt.json"))["fit"]
    pool = np.load(io.BytesIO(protected("unlabeled_indices.npy")), allow_pickle=False)
    ids = metadata.iloc[pool].sample_id.tolist()
    if identity["outer_seed"] != seed or ids_hash(ids) != identity["u0_ids_hash"] or source["checkpoint_sha256"] != members[f"{base}/model/best.pt"]["sha256"]:
        raise ValueError("Prediction state does not bind the current model and candidates")
    path = temporary / f"seed_{seed}.pt"
    path.write_bytes(protected("model/best.pt"))
    model = load_model(path, source["checkpoint_state_hash"])
    output, order = predict_outputs(model, atom, angle, pool)
    if not np.array_equal(order, pool):
        raise RuntimeError("Ordered candidate inference changed")
    values = pd.DataFrame(output[:, [1, 4]], index=ids, columns=["V1", "V2"])
    percentile = values.rank(pct=True)
    rows = []
    for sample in frozen.query("seed == @seed and budget == 333").itertuples():
        selected = json.loads(sample.selected_ids)
        record = {"seed": seed, "source_method": sample.source_method, "selector": sample.selector,
                  "source_checkpoint_sha256": source["checkpoint_sha256"]}
        for endpoint in values:
            record[f"{endpoint}_median_prediction_percentile"] = percentile.loc[selected, endpoint].median()
            record[f"{endpoint}_highest_quartile_picks"] = int(
                (values.loc[selected, endpoint] >= values[endpoint].quantile(.75)).sum())
        rows.append(record)
    return rows, {
        "seed": seed, "canonical_candidate_order_sha256": stable_hash(ids),
        "graph_cache_sha256": proof["sha256"], "graph_receipt_sha256": digest(proof_path),
        "checkpoint_sha256": source["checkpoint_sha256"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--graph-context-root", required=True, type=Path)
    parser.add_argument("--graph-cache-root", type=Path, help="Optional external root for stored binary caches")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    started = perf_counter()
    torch.set_num_threads(2)
    encoded = ANCHORS / "l333_frozen_inputs_manifest.json"
    members = json.loads(encoded.read_text())["members"]
    metadata = pd.read_csv(ROOT / "experiments/e0_4g_baseline/canonical_4g.csv", usecols=["sample_id"])
    frozen_path = V4_FROZEN / "frozen_batches.csv"
    frozen = pd.read_csv(frozen_path)
    records, receipts = [], []
    with TemporaryDirectory() as temp, tarfile.open(ANCHORS / "l333_frozen_inputs.tar.gz") as archive:
        for seed in SEEDS:
            rows, receipt = profile(seed, args.graph_context_root, args.graph_cache_root, metadata, archive, members, frozen, Path(temp))
            records.extend(rows)
            receipts.append(receipt)
    args.output.mkdir(parents=True, exist_ok=True)
    result = args.output / "fusion_l333_prediction_profile.csv"
    pd.DataFrame(records).to_csv(result, index=False)
    receipt = {
        "seeds": receipts, "wall_seconds": perf_counter() - started,
        "frozen_batches_sha256": digest(frozen_path), "archive_manifest_sha256": digest(encoded),
        "public_prediction_profile_sha256": digest(result),
        "loaded_prediction_roles": ["U0"], "labels_read": 0, "new_qgeognn_fits": 0,
    }
    (args.output / "prediction_profile_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")


if __name__ == "__main__":
    main()
