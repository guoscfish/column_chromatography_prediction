"""Frozen 4 g input data and original E0 reference model."""

from __future__ import annotations

import json
from pathlib import Path

from .artifacts import sha256_file

ROOT = Path(__file__).resolve().parents[2]
BASELINE = ROOT / "dataset/4g_baseline"
SOURCE_DATA = BASELINE / "canonical_4g.csv"
SOURCE_GRAPH_CACHE = BASELINE / "graph_cache_4g.pt"
PROTECTED_ARTIFACTS = ROOT / "docs/PROTECTED_ARTIFACTS.json"


def verify_baseline() -> None:
    """Check frozen inputs against the original E0 digests before reuse."""
    manifest = json.loads(PROTECTED_ARTIFACTS.read_text(encoding="utf-8"))
    protected = {ROOT / item["path"]: item["sha256"] for item in manifest["artifacts"]}
    required = {
        SOURCE_DATA, SOURCE_GRAPH_CACHE, BASELINE / "checkpoints/best.pt",
        BASELINE / "scaler.json", BASELINE / "config.json", BASELINE / "metrics.json",
        BASELINE / "data_metadata.json", BASELINE / "environment.json",
    }
    if required != protected.keys():
        raise ValueError("Protected 4 g baseline manifest does not match the expected files")
    for path, expected in protected.items():
        if sha256_file(path) != expected:
            raise ValueError(f"4 g baseline SHA-256 mismatch: {path}")
    metadata = json.loads((BASELINE / "data_metadata.json").read_text(encoding="utf-8"))
    if sha256_file(ROOT / metadata["source_file"]) != metadata["source_sha256"]:
        raise ValueError("4 g source CSV differs from the frozen dataset")
