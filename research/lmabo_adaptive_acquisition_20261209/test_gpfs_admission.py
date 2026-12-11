"""Validate the archive reader without SSH, model execution or label data."""
from copy import deepcopy
from pathlib import Path

import pytest

from research.lmabo_adaptive_acquisition_20261209 import gpfs_admission as audit

STUDY = Path(__file__).resolve().parent
REPO = STUDY.parents[1]


def test_published_row_keys_and_archive_matches():
    report = audit.read(STUDY / "gpfs_admission_20261211.json")
    assert audit.compare(REPO, deepcopy(report)) == report
    assert len(report["states"]) == 10
    assert all(row["published_task_d_match"] for row in report["states"])
    for row in report["states"]:
        if row["origin"] == "S":
            assert row["published_a1_match"]
        else:
            assert row["v3_reconciliation"]["published_fit_digests_agree"]


def test_files_reject_unregistered_role_before_opening_anything(tmp_path, monkeypatch):
    monkeypatch.setattr(audit, "sha", lambda path: pytest.fail(f"read {path}"))
    with pytest.raises(ValueError, match="artifact role"):
        audit.verify_files(tmp_path, {"test_truth.csv": "mock-digest"}, audit.FIT_ARTIFACTS)


def test_published_check_rejects_spliced_fit(tmp_path):
    report = audit.read(STUDY / "gpfs_admission_20261211.json")
    report["states"][0]["task_d_fit_nodes"]["429"]["fit_receipt_sha256"] = "f" * 64
    with pytest.raises(ValueError, match="differs from published receipt"):
        audit.compare(REPO, report)
