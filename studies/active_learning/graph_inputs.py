"""Read the five original split contracts and their single, label-free PyG graph."""
from __future__ import annotations

import hashlib
import io
import json
import lzma
from pathlib import Path

STUDY = Path("studies/active_learning/qgeognn_v2_row_sequential_b32")
GRAPH_SHA256 = "29c2d4c5d9b4b0165c7ef5d400c0d7a5ae53795e10aea67318f68705ec9d9239"


def graph_contract(root, seed):
    record = json.loads((root / STUDY / "graph_contracts.json").read_bytes())[f"seed_{seed}"]
    context, seal = record["context"], record["seal"]
    contract = context["contract"]
    digest = hashlib.sha256(json.dumps(contract, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    if not (context["contract_hash"] == seal["contract_hash"] == digest
            and seal["contract"] == contract and contract["outer_seed"] == seed
            and seal["sha256"] == GRAPH_SHA256 and context["test_truth_access_count"] == 0):
        raise ValueError(f"Invalid frozen graph contract for seed {seed}")
    return contract


def graph_bytes(root):
    data = lzma.decompress((root / STUDY / "scrubbed_graphs.pt.xz").read_bytes())
    if hashlib.sha256(data).hexdigest() != GRAPH_SHA256:
        raise ValueError("Frozen PyG graph digest mismatch")
    return data


def load_scrubbed_graphs(root, seed):
    import torch

    contract = graph_contract(root, seed)
    atom, angle = torch.load(io.BytesIO(graph_bytes(root)), map_location="cpu", weights_only=False)
    if len(atom) != len(angle) or not atom or any(
        int(a.canonical_position) != i or torch.count_nonzero(a.y) for i, a in enumerate(atom)
    ):
        raise ValueError("Unexpected labels or row order in frozen PyG graph")
    return atom, angle, contract
