from pathlib import Path
from types import SimpleNamespace

import pytest

from src.qgeognn_al.artifacts import sha256_file
from studies.active_learning.numerical_al_v3_long_horizon_20261129 import qualify_third_a100 as qualify


def test_third_wrapper_binds_actual_gpu_and_both_programs(tmp_path, monkeypatch):
    old_uuid = qualify.previous.SECOND_A100
    old_source = Path(qualify.previous.__file__).read_bytes()
    source_fields = {"budget": 685, "source_queue_sha256": "v3-queue", "reference_inputs_sha256": "reference"}

    def replay(args):
        assert qualify.previous.SECOND_A100 == qualify.THIRD_A100
        inputs = {**source_fields, "gpu_uuid": qualify.THIRD_A100,
                  "program_sha256": qualify.SHARED_PROGRAM_SHA256}
        output = args.output
        qualify.previous.seq._write_json_once(output / "reference_inputs.json", source_fields)
        qualify.previous.seq._write_json_once(output / "parity_run_contract.json", inputs)
        qualify.previous.seq._write_json_once(output / "hardware_parity.json", {**inputs, "status": "PASS"})
        return 0

    monkeypatch.setattr(qualify.previous, "qualify", replay)
    assert qualify.qualify(SimpleNamespace(output=tmp_path)) == 0
    assert qualify.qualify(SimpleNamespace(output=tmp_path)) == 0
    assert qualify.previous.SECOND_A100 == old_uuid
    assert Path(qualify.previous.__file__).read_bytes() == old_source
    assert qualify.read_json(tmp_path / "reference_inputs.json") == source_fields
    proof = qualify.read_json(tmp_path / "hardware_parity.json")
    assert proof == {
        **source_fields, "gpu_uuid": qualify.THIRD_A100, "status": "PASS", "formal_main_fits": 0,
        "program_sha256": sha256_file(Path(qualify.__file__)), "shared_program_sha256": qualify.SHARED_PROGRAM_SHA256,
    }


def test_third_rejects_preexisting_second_device_contract(tmp_path):
    path = tmp_path / "parity_run_contract.json"
    qualify.previous.seq._write_json_once(path, {"gpu_uuid": qualify.previous.SECOND_A100})
    original = path.read_bytes()
    with pytest.raises(RuntimeError, match="different qualification"):
        qualify.qualify(SimpleNamespace(output=tmp_path))
    assert path.read_bytes() == original
