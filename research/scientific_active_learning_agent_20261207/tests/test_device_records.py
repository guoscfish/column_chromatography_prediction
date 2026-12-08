import pytest

from research.scientific_active_learning_agent_20261207.device_records import seal_device_contract, seal_refit_device
from studies.active_learning.pure_llm_v3_20261124.pure_llm_v3.records import file_digest, once, read

OLD = "GPU-b7680d2c-434f-c1a3-1272-a875a0e2025f"
NEW = "GPU-96f867df-160e-9c31-0c4c-de29195f6d70"


def test_migrated_contract_preserves_original_science(tmp_path):
    original = {"gpu_uuid": OLD, "hardware_parity_sha256": "original", "seed_cohort": [157],
                "code": {"runner.py": "old", "protocol.py": "same"}, "test_truth_access_count": 0}
    old = seal_device_contract(tmp_path, "contract_P1.json", original)
    previous = old.read_bytes()
    new = {**original, "gpu_uuid": NEW, "hardware_parity_sha256": "new",
           "code": {"runner.py": "migration", "protocol.py": "same"}}
    path = seal_device_contract(tmp_path, "contract_P1.json", new, operational_file="runner.py")
    assert path == tmp_path / "hardware" / NEW / "contracts" / old.name
    assert old.read_bytes() == previous
    assert read(path)["original_contract_sha256"] == file_digest(old)
    assert seal_device_contract(tmp_path, old.name, new, operational_file="runner.py") == path
    revised = {**new, "code": {**new["code"], "runner.py": "role-mapping-fix"}}
    revision = seal_device_contract(tmp_path, old.name, revised, operational_file="runner.py")
    assert revision != path
    assert read(path)["code"]["runner.py"] == "migration"
    assert read(revision)["previous_device_contract_sha256"] == file_digest(path)
    assert seal_device_contract(tmp_path, old.name, revised, operational_file="runner.py") == revision
    with pytest.raises(RuntimeError, match="qualification differs"):
        seal_device_contract(tmp_path, old.name, {**new, "hardware_parity_sha256": "drift"},
                             operational_file="runner.py")
    with pytest.raises(RuntimeError, match="scientific protocol differs"):
        seal_device_contract(tmp_path, old.name, {**new, "seed_cohort": [887]}, operational_file="runner.py")


def test_refit_record_binds_new_fit_digest(tmp_path):
    fit = tmp_path / "trajectories/P1-157/round_01/fit_receipt.json"
    once(fit, {"seed": 157, "round": 1, "test_truth_access_count": 0})
    parity = tmp_path / "hardware" / NEW / "hardware_parity.json"
    once(parity, {"status": "PASS"})
    seal_refit_device(tmp_path, fit, "P1", 157, 1, NEW, parity)
    result = read(parity.parent / "refits/P1-157-r01.json")
    assert result["fit_receipt_sha256"] == file_digest(fit)
    assert result["hardware_parity_sha256"] == file_digest(parity)
    assert result["fit_receipt"] == "trajectories/P1-157/round_01/fit_receipt.json"
    with pytest.raises(RuntimeError, match="newly sealed fit"):
        seal_refit_device(tmp_path, fit, "P1", 157, 2, NEW, parity)
