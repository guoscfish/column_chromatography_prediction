"""Tests for the isolated, label-free H2 factorial preparation."""

from copy import deepcopy
from itertools import product
import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from research.scientific_active_learning_agent_20261207.track_c_quantitative_feedback import (
    ablation, policy, state,
)


def _card(identity, molecule, ratio, logp, observed=False):
    return {
        "id": identity, "smiles": molecule,
        "conditions": {"CAS": "64-17-5", "column_specs": "4g", "purity_raw": "1",
                       "density": "1", "sample_volume": "20", "loading_solvent": "EA",
                       "loading_solvent_volume": "400", "PE/EA": ratio, "flow": "5"},
        "descriptors": {"LogP": logp, "TPSA_A2": 20.0},
        **({"V1_ml": 2, "V2_ml": 4} if observed else {
            f"pred_{endpoint}_{quantile}_ml": value for endpoint in ("V1", "V2")
            for quantile, value in (("q10", 1), ("q50", 2), ("q90", 3))
        }),
    }


def test_neutralizing_factors_preserves_original_policy_and_known_state():
    observed = [_card("O-A", "CCO", "4/1", 0.2, observed=True)]
    candidates = [_card("C-A", "CCO", "3/1", 0.2), _card("C-B", "CC", "4/1", 2.1)]
    report = state.build_learning_state(candidates, observed, [], {"V1": 1, "V2": 1},
                                        checkpoint="same-checkpoint", target_rows=candidates)
    report["prequential"] = {
        "all": {"combined_normalized_mse": 2},
        "by_region": {
            state.region_key(candidates[0]): {"support": 40, "combined_normalized_mse": 0.5},
            state.region_key(candidates[1]): {"support": 40, "combined_normalized_mse": 8},
        },
    }
    snapshot = deepcopy(report)
    full = ablation.select_variant(candidates, observed, report, strict=True, prequential=True, batch_size=2)
    assert full == policy.select_batch(candidates, observed, report, batch_size=2)
    scores = dict((row["id"], row) for row in full[1])
    assert scores["C-A"]["contrast_completion"] > 0
    _, no_pairs = ablation.select_variant(candidates, observed, report, strict=False, prequential=True, batch_size=2)
    assert all(row["contrast_completion"] == 0 for row in no_pairs)
    assert {row["id"]: row["regional_coverage"] for row in no_pairs} == {
        row["id"]: row["regional_coverage"] for row in full[1]
    }
    _, no_prequential = ablation.select_variant(candidates, observed, report, strict=True,
                                               prequential=False, batch_size=2)
    unboosted = {row["id"]: row for row in no_prequential}
    assert unboosted["C-A"]["regional_coverage"] > scores["C-A"]["regional_coverage"]
    assert unboosted["C-B"]["regional_coverage"] < scores["C-B"]["regional_coverage"]
    assert unboosted["C-A"]["contrast_completion"] == scores["C-A"]["contrast_completion"]
    assert report == snapshot
    assert policy.select_batch(candidates, observed, report, batch_size=2) == full


def test_strict_new_pair_counts_and_coverage_do_not_read_labels():
    observed = [_card("O-A", "CCO", "4/1", 0.2, observed=True)]
    acquired = [_card("C-A", "CCO", "3/1", 0.2),
                _card("C-B", "CCO", "6/2", 0.2), _card("C-C", "CC", "4/1", 2.1)]
    pairs = ablation.strict_new_pairs(observed, acquired)
    assert pairs["PE/EA"] == sum(pairs.values()) == 1
    baseline = ablation.relative_coverage(observed, acquired)
    after = ablation.relative_coverage([*observed, *acquired], acquired)
    assert after["target_region_mass_covered"] == after["target_molecule_mass_covered"] == 1
    assert after["target_weighted_regional_shortfall"] < baseline["target_weighted_regional_shortfall"]


def test_h2_quantitative_digest_and_scope_fail_closed(tmp_path):
    candidates = [_card("C-A", "CCO", "3/1", 0.2)]
    observed = [_card("O-A", "CCO", "4/1", 0.2, observed=True)]
    report = state.build_learning_state(candidates, observed, [], {"V1": 1, "V2": 1}, checkpoint="common")
    path = tmp_path / "quantitative_state.json"
    path.write_text(json.dumps(report))
    context = SimpleNamespace(checkpoint="common", observed={"O-A": observed[0]}, candidates={"C-A": candidates[0]})
    proposal = {"quantitative_state_sha256": report["state_sha256"]}
    assert ablation._checked_quantitative(path, proposal, context, "common") == report
    report["provenance"]["validation_labels_used"] = 1
    report["state_sha256"] = state.digest({key: val for key, val in report.items() if key != "state_sha256"})
    proposal["quantitative_state_sha256"] = report["state_sha256"]
    path.write_text(json.dumps(report))
    with pytest.raises(ValueError, match="legal pre-query"):
        ablation._checked_quantitative(path, proposal, context, "common")


@pytest.mark.parametrize("seed", [157, 887])
def test_archived_transition_rejects_candidate_scope_corruption(tmp_path, seed):
    sha = ablation.common.sha
    hash_order = ablation.stable_hash
    partition = pd.DataFrame({"sample_id": [f"row-{index:03d}" for index in range(433)],
                              "canonical_index": np.arange(433),
                              "role": ["l0"] * 333 + ["u0"] * 99 + ["test"]})
    current, successor = ablation._round_dirs(tmp_path, 397, seed=seed)
    current.mkdir(parents=True)
    successor.mkdir()
    labeled, pool = np.arange(397), np.arange(397, 432)
    picks = pool[:32][::-1]
    chosen = ablation._ids(partition, picks)

    def node(path, old, unseen):
        np.save(path / "labeled_indices.npy", old)
        np.save(path / "unlabeled_indices.npy", unseen)
        record = {
            "seed": seed, "method": "H2", "test_truth_access_count": 0,
            "labeled_ids_hash": hash_order(ablation._ids(partition, old)),
            "pool_ids_hash": hash_order(ablation._ids(partition, unseen)),
            "files": {name: sha(path / name) for name in ("labeled_indices.npy", "unlabeled_indices.npy")},
        }
        (path / "fit_receipt.json").write_text(json.dumps(record))

    node(current, labeled, pool)
    node(successor, np.r_[labeled, picks], pool[32:])
    proposal = current / "proposal_receipt.json"
    proposal.write_text('{"api_calls": 0}')
    selection = current / "selection_receipt.json"
    selection.write_text(json.dumps({
        "seed": seed, "method": "H2", "test_truth_access_count": 0, "outgoing_ids": chosen,
        "fit_receipt_sha256": sha(current / "fit_receipt.json"),
    }))
    reveal = current / "reveal_receipt.json"
    reveal.write_text(json.dumps({
        "seed": seed, "method": "H2", "test_truth_access_count": 0,
        "selection_receipt_sha256": sha(selection), "selected_ids_ordered_hash": hash_order(chosen),
        "label_access": {"requested_ids_hash": ablation.ids_hash(chosen), "roles": "u0", "acquisitions_frozen": True},
    }))
    assert ablation._archived_transition(tmp_path, partition, 397, seed=seed)[-1] == chosen
    np.save(current / "unlabeled_indices.npy", np.r_[pool[:-1], 432])
    with pytest.raises(ValueError, match="archive array differs"):
        ablation._archived_transition(tmp_path, partition, 397, seed=seed)


def _design(confirmation):
    seeds, factors = ablation._scope(confirmation)
    states = []
    for seed, budget in product(seeds, ablation.BUDGETS):
        variants = {}
        for strict, prequential in factors:
            start = budget if strict else budget + 32
            ids = [f"{seed}-{pos}" for pos in range(start, start + 32)]
            variants[ablation._variant_name(strict, prequential)] = {
                "strict": strict, "prequential": prequential, "selected_ids": ids,
                "ordered_sha256": ablation.stable_hash(ids),
            }
        row = {"source_budget": budget, "checkpoint_sha256": str(seed),
               "input_files_sha256": {}, "variants": variants}
        states.append({**row, "seed": seed} if confirmation else row)
    return {
        **({"confirmation_seeds": list(seeds)} if confirmation else {"seed": 157}),
        "states": states, "maximum_new_fits": len(states) * len(factors),
        "api_calls": 0, "candidate_labels_read": 0, "test_truth_access_count": 0,
    }


def test_design_scope_locks_all_four_seeds_and_prequential_on():
    assert ablation._check_design_scope(_design(False), False) == ((157,), 8)
    design = _design(True)
    assert ablation._check_design_scope(design, True) == ((887, 2357, 6101, 12203), 16)
    corruptions = [
        {**design, "confirmation_seeds": [157, 2357, 6101, 12203]},
        {**design, "states": design["states"][:-1]},
        {**design, "states": design["states"][::-1]},
        {**design, "maximum_new_fits": 32},
    ]
    prequential_off = deepcopy(design)
    prequential_off["states"][2]["variants"]["strict_off_prequential_off"] = prequential_off["states"][2]["variants"].pop(
        "strict_off_prequential_on"
    )
    for invalid in [*corruptions, prequential_off]:
        with pytest.raises(ValueError, match="fixed ablation cohort"):
            ablation._check_design_scope(invalid, True)


def test_confirmation_refits_all_16_cells_in_isolated_seed_paths(tmp_path, monkeypatch):
    design = _design(True)
    args = SimpleNamespace(confirmation=True, output=tmp_path / "results", h2=tmp_path / "h2", source=tmp_path / "source",
                           hardware_parity=tmp_path / "parity.json", deadline_unix=float("inf"))
    args.h2.mkdir()
    args.source.mkdir()
    args.output.mkdir()
    parity = {"passed_seeds": [157, 887, 2357, 6101, 12203]}
    args.hardware_parity.write_text(json.dumps(parity))
    (args.source / "contract.json").write_text('{"packages": {}}')
    policy_receipt = args.h2 / "contract_H2_policy.json"
    policy_receipt.write_text("{}")
    design.update(preparer_sha256=ablation.common.sha(ablation.Path(ablation.__file__)),
                  h2_policy_contract_sha256=ablation.common.sha(policy_receipt))
    (args.output / "design.json").write_text(json.dumps(design))

    def context(seed, partition, runtime, commit):
        return SimpleNamespace(seed=seed, partition=partition, roles={"validation": np.array([0, 1])},
                               validation_truth=np.zeros((2, 2)),
                               ids=lambda rows: [f"{seed}-{pos}" for pos in rows],
                               training_config=lambda: {"seed": seed})

    def saved_transition(path, partition, budget, *, seed):
        assert seed == partition
        labeled, pool = np.arange(budget), np.arange(budget, budget + 64)
        prior = {"fit": {"checkpoint_sha256": str(seed)}}
        original = [f"{seed}-{pos}" for pos in pool[:32]]
        return path, path, {}, prior, {}, labeled, pool, original

    finish = []

    def record_fit(context, path, indices, current_round):
        assert path.parts[-4] == f"seed_{context.seed}"
        assert len(indices) == 333 + current_round * 32
        finish.append((context.seed, current_round, path))
        return {"checkpoint_sha256": str(len(finish)), "training_seconds": 1.0}, np.zeros((2, 6))

    archive = {"checkpoint": "loaded", "record": {"fit": {"checkpoint_state_hash": "checkpoint"}},
               "arrays": {"validation_predictions": np.zeros((2, 6))}}
    monkeypatch.setattr(ablation.common, "_parity_ok", lambda *_: True)
    monkeypatch.setattr(ablation.common.source.admission, "formal_partition", lambda seed: seed)
    monkeypatch.setattr(ablation.common.source.seq, "SequentialSeedContext", context)
    monkeypatch.setattr(ablation.common.source, "load_model", lambda *_: object())
    monkeypatch.setattr(ablation.common.source.cuda, "predict", lambda *_: np.zeros((2, 6)))
    monkeypatch.setattr(ablation, "_archived_transition", saved_transition)
    monkeypatch.setattr(ablation, "_response_frame", lambda: None)
    monkeypatch.setattr(ablation, "validation_response", lambda *_: [])
    monkeypatch.setattr(ablation.pilot, "bound_round", lambda *_: archive)
    monkeypatch.setattr(ablation.pilot, "fit", record_fit)
    monkeypatch.setattr(ablation.pilot, "point", lambda *_: {})
    monkeypatch.setattr(ablation.pilot, "compatibility", lambda *_: {"passed": True})
    ablation.fit_prepared(args, "qualified-gpu", {})
    assert len(finish) == 16
    receipt = json.loads((args.output / "completed.json").read_text())
    assert receipt["evaluated_variants"] == receipt["unique_ordered_fits"] == 16
    assert not (args.output / "seed_157").exists()
    assert not (args.output / "L397").exists()
    assert (args.output / "seed_12203" / "L525" / "strict_off_prequential_on.json").is_file()
    ablation.fit_prepared(args, "qualified-gpu", {})
    assert len(finish) == 16
