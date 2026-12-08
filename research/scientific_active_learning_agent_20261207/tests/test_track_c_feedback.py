"""Focused tests for authorized H2 diagnostics and recovery of committed rounds."""

from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest

from research.scientific_active_learning_agent_20261207.track_c_quantitative_feedback import (
    integration, policy, runner, state,
)


SCALES = {"V1": 2, "V2": 4}
CONDITIONS = {"CAS": "64-17-5", "column_specs": "4g", "purity_raw": "1", "density": "1.0",
              "sample_volume": "20", "loading_solvent": "DCM", "loading_solvent_volume": "400",
              "PE/EA": "2/1", "flow": "5"}


def card(key, *, smiles="CCO", ratio="2/1", flow="5", measured=None):
    row = {"id": key, "smiles": smiles,
           "conditions": {**CONDITIONS, "PE/EA": ratio, "flow": flow},
           "descriptors": {"LogP": 0.2, "TPSA_A2": 21.0}}
    if measured is not None:
        row.update(V1_ml=measured[0], V2_ml=measured[1])
    else:
        row.update({f"pred_{end}_{quantile}_ml": value
                    for end in state.ENDPOINTS for quantile, value in (("q10", 1), ("q50", 2), ("q90", 3))})
    return row


def observation(key, *, round_index, actual=(1.0, 3.0), prediction=(5.0, 1.0)):
    row = card(key, measured=actual)
    row.update(acquisition_round=round_index,
               premeasurement_prediction_V1_ml=prediction[0], premeasurement_prediction_V2_ml=prediction[1])
    receipt = {"id": key, "true_V1_ml": actual[0], "true_V2_ml": actual[1],
               "pred_V1_ml": prediction[0], "pred_V2_ml": prediction[1]}
    return row, receipt


@pytest.mark.parametrize("field", ["V1_ml", "true_V2_ml", "V2_true_ml", "premeasurement_error_V1_ml"])
def test_public_partitions_reject_label_leakage(field):
    public = card("C-0001")
    contaminated = {**public, field: 1.0}
    observed = card("O-0001", measured=(1, 2))
    with pytest.raises(ValueError, match="label-bearing"):
        state.build_learning_state([contaminated], [observed], [], SCALES, checkpoint="current")
    with pytest.raises(ValueError, match="label-bearing"):
        state.build_learning_state([public], [observed], [], SCALES, checkpoint="current",
                                   target_rows=[contaminated])
    with pytest.raises(ValueError, match="authorized observations"):
        state.build_learning_state([public], [observed], [], SCALES, checkpoint="current",
                                   current_predictions={"C-0001": {"V1": 1, "V2": 2}})


def test_prequential_window_uses_immutable_observations_and_prequery_predictions():
    old, old_receipt = observation("O-0001", round_index=0)
    new, new_receipt = observation("O-0002", round_index=1, actual=(3, 5), prediction=(1, 9))
    observed = [old, new]
    candidates = [card("C-0001")]
    history = [{"round": 0, "checkpoint_sha256": "r0", "records": [old_receipt]},
               {"round": 1, "checkpoint_sha256": "r1", "records": [new_receipt]}]
    report = state.build_learning_state(candidates, observed, history, SCALES, checkpoint="r2", recent_window=1,
                                        current_predictions={"O-0002": {"V1": 3, "V2": 5}})
    latest = report["prequential"]["latest_batch"]
    assert report["prequential"]["all"]["combined_normalized_mse"] == 1.0
    assert latest[0]["endpoints"]["V1"] == {"prediction_ml": 1, "observed_ml": 3, "residual_ml": -2,
                                            "normalized_squared_error": 1.0}
    assert [row["id"] for row in latest] == ["O-0002"]
    assert report["provenance"]["feedback_checkpoint_sequence"] == ["r0", "r1"]
    assert report["provenance"]["unselected_labels_used"] == 0
    with pytest.raises(ValueError, match="ordered checkpoint lineage"):
        state.build_learning_state(candidates, observed, history[::-1], SCALES, checkpoint="r2")
    tampered = deepcopy(history)
    tampered[1]["records"][0]["pred_V1_ml"] = 3
    with pytest.raises(ValueError, match="authorized observation"):
        state.build_learning_state(candidates, observed, tampered, SCALES, checkpoint="r2")
    tampered[1]["records"][0]["id"] = "C-0001"
    with pytest.raises(ValueError, match="outside current observed L"):
        state.build_learning_state(candidates, observed, tampered, SCALES, checkpoint="r2")


def test_strict_contrast_levels_sort_numerically_and_pool_permutation_is_stable():
    observed = [card("O-0003", ratio="1/1", measured=(9, 11)), card("O-0002", ratio="4/2", measured=(5, 9)),
                card("O-0005", ratio="2/1", measured=(7, 13)), card("O-0001", ratio="10/1", measured=(1, 3)),
                card("O-0004", ratio="1/9", flow=None, measured=(100, 100))]
    candidates = [card("C-0003", ratio="1/9"), card("C-0002", ratio="4/1"), card("C-0001", ratio="4/1")]
    report = state.build_learning_state(candidates, observed, [], SCALES, checkpoint="r0", target_rows=candidates)
    contrast = report["response"]["PE/EA"]
    assert contrast["strict_level_pair_support"] == 3
    example = contrast["observed_examples"][0]
    assert (example["low_level"], example["high_level"]) == ("1/11", "1/3")
    assert example["high_ids"] == ["O-0002", "O-0005"]
    assert example["endpoints"]["V1"]["measured_delta_ml"] == 5.0
    reversed_report = state.build_learning_state(candidates[::-1], observed[::-1], [], SCALES,
                                                 checkpoint="r0", target_rows=candidates[::-1])
    assert reversed_report == report
    batch, scores = policy.select_batch(candidates, observed, report, batch_size=3)
    assert (batch, scores) == policy.select_batch(candidates[::-1], observed[::-1], reversed_report, batch_size=3)
    assert batch.index("C-0001") < batch.index("C-0002")


def test_integrated_feedback_uses_reveal_order_and_fixed_target_membership(monkeypatch, tmp_path):
    # The authorized L list follows the actual reveal order. Catalog projection is allowed to sort its keys.
    ordered_ids = [f"O-{index:04d}" for index in range(1, 33)][::-1]
    initial = card("O-initial", measured=(1, 2))
    observed = {key: observation(key, round_index=0)[0] for key in reversed(ordered_ids)}
    observed[initial["id"]] = initial
    candidates = {"C-0001": card("C-0001")}
    aliases = {key: f"canonical-{key}" for key in (*observed, *candidates)}
    facts = {aliases[key]: {"acquisition_round": 0, "acquisition_checkpoint_sha256": "prequery"}
             for key in reversed(ordered_ids)}
    context = SimpleNamespace(observed=observed, candidates=candidates, all_row_ids=aliases, facts=facts,
                              round=1, checkpoint="refitted")
    labeled = [aliases[initial["id"]], *(aliases[key] for key in ordered_ids)]
    pool = [aliases[key] for key in candidates]
    trajectory = SimpleNamespace(context=SimpleNamespace(ids=lambda rows: list(rows),
                                 preprocessing={"target_scales_ml": SCALES, "target_scales": SCALES}),
                                 directory=tmp_path, checkpoint=lambda: tmp_path / "best.pt",
                                 labeled=labeled, pool=pool)
    monkeypatch.setattr(integration.task_d, "load_model", lambda *_: object())

    def predict(_model, _context, rows):
        assert list(rows) == labeled
        return np.zeros((len(labeled), 6))

    monkeypatch.setattr(integration.task_d.cuda, "predict", predict)
    latent = np.zeros((len(labeled) + len(pool), 128))
    latent[-1, 0] = 2.0
    monkeypatch.setattr(integration.task_d.phase_integrity, "checked_array", lambda *_: latent)
    report = integration.build_for_stage(trajectory, {"fit": {"checkpoint_state_hash": "tensor-hash"}},
                                         SimpleNamespace(context=context))
    assert [row["id"] for row in report["prequential"]["latest_batch"]] == ordered_ids
    assert report["provenance"]["feedback_checkpoint_sequence"] == ["prequery"]
    assert report["coverage"]["target_count"] == 33
    assert report["coverage"]["latent"]["reference_support"] == 33
    assert report["coverage"]["latent"]["mean_nearest_observed_distance"] == pytest.approx(2 / 33)


def test_h2_resumes_partial_node_and_replays_completed_target_without_acquiring(tmp_path, monkeypatch):
    args = SimpleNamespace(output=tmp_path, target=429, seeds=(157,), deadline_unix=float("inf"))
    trajectory_root = tmp_path / "trajectories" / "H2-157"
    completes = ("fit_receipt.json", "observed_feedback.json", "llm_state.json")
    restore_calls, advanced = [], []

    def publish(round_index, names):
        for name in names:
            runner.common.once(trajectory_root / f"round_{round_index:02d}" / name, {"round": round_index})

    class Trajectory:
        root = trajectory_root
        round = 0

        def restore(self, index):
            restore_calls.append(index)
            self.round = index

        def progress(self):
            return {"round": self.round, "main_fits": 99}

    def qualify(config, _packages, _uuid):
        runner.common.once(config.output / "contract_H2.json", {"frozen_training": True})
        return {}, None

    def advance(_config, trajectory):
        advanced.append(trajectory.round)
        trajectory.round += 1
        publish(trajectory.round, completes)

    publish(1, completes)
    publish(2, completes[:2])
    monkeypatch.setattr(runner.common, "qualification", qualify)
    monkeypatch.setattr(runner.common, "make_state", lambda *_: Trajectory())
    monkeypatch.setattr(runner, "_advance", advance)
    runner.run(args, {}, "qualified-gpu")
    runner.run(args, {}, "qualified-gpu")
    assert restore_calls == [1, 3]
    assert advanced == [1, 2]
    assert runner.common.read(tmp_path / "status_H2.json")["seeds"] == {"157": {"round": 3, "main_fits": 3}}
    contract = runner.common.read(tmp_path / "contract_H2_policy.json")
    assert contract["api_calls"] == 0
    assert set(contract["code"]) == {"runner.py", "integration.py", "policy.py", "state.py"}
