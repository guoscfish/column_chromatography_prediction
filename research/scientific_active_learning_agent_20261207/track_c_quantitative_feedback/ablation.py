"""Isolated, no-API, same-state H2 factorial and confirmation."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from contextlib import nullcontext
from itertools import product
import os
from pathlib import Path
import time
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

from . import policy, runner
from .state import AXES, digest, region_key, strict_match_groups
from ..track_a_numerical import pilot
from ..track_b_purellm import runner as common
from src.qgeognn_al.active_learning_v2.protocol import ids_hash, stable_hash
from studies.active_learning.numerical_al_v2_20261127.audit_purellm import FEATURE_COLUMNS, validation_response


SEED = 157
CONFIRMATION_SEEDS = (887, 2357, 6101, 12203)
BUDGETS = (397, 525)
BASE = "strict_on_prequential_on"


def _scope(confirmation):
    seeds = CONFIRMATION_SEEDS if confirmation else (SEED,)
    factors = tuple(product((True, False), (True,) if confirmation else (True, False)))
    return seeds, factors


def _variant_name(strict, prequential):
    return f"strict_{'on' if strict else 'off'}_prequential_{'on' if prequential else 'off'}"


def _check_design_scope(design, confirmation):
    seeds, factors = _scope(confirmation)
    cohort = {"confirmation_seeds": list(seeds)} if confirmation else {"seed": SEED}
    state_keys = tuple((row.get("seed", design.get("seed")), row["source_budget"]) for row in design["states"])
    valid_variants = {_variant_name(*pair) for pair in factors}
    maximum_fits = len(seeds) * len(BUDGETS) * len(factors)
    if (
        any(design.get(key) != value for key, value in cohort.items())
        or len({"seed", "confirmation_seeds"} & design.keys()) != 1
        or state_keys != tuple(product(seeds, BUDGETS))
        or design["maximum_new_fits"] != maximum_fits
        or any(state["variants"].keys() != valid_variants for state in design["states"])
    ):
        raise ValueError("case plan differs from the fixed ablation cohort or factor assignment")
    return seeds, maximum_fits


def select_variant(candidates, observed, metrics, *, strict, prequential, batch_size=32):
    """Reuse the sealed policy and neutralize exactly the specified factors."""
    if not prequential:
        metrics = {**metrics, "prequential": {**metrics["prequential"], "by_region": {}}}
    strict_groups = nullcontext() if strict else patch.object(policy, "strict_match_groups", return_value={})
    with strict_groups:
        return policy.select_batch(candidates, observed, metrics, batch_size=batch_size)


def relative_coverage(cards, target):
    regions = Counter(map(region_key, cards))
    molecules = {row["smiles"] for row in cards}
    target_regions = Counter(map(region_key, target))
    count = len(target)
    return {
        "target_region_mass_covered": sum(value for key, value in target_regions.items() if regions[key]) / count,
        "target_molecule_mass_covered": sum(row["smiles"] in molecules for row in target) / count,
        "target_weighted_regional_shortfall": float(sum(value / np.sqrt(1 + regions[key])
                                                       for key, value in target_regions.items()) / count),
    }


def strict_new_pairs(observed, acquired):
    before = strict_match_groups(observed)
    after = strict_match_groups([*observed, *acquired])
    total = defaultdict(int)
    for key, levels in after.items():
        old, new = len(before.get(key, ())), len(levels)
        total[key[1]] += new * (new - 1) // 2 - old * (old - 1) // 2
    return {axis: total[axis] for axis in AXES}


def _checked_array(directory, record, name):
    artifact = directory / f"{name}.npy"
    if common.sha(artifact) != record["files"][artifact.name]:
        raise ValueError(f"archive array differs from its fit receipt: {artifact}")
    return np.load(artifact, allow_pickle=False)


def _round_dirs(h2, budget, *, seed=SEED):
    marker = (budget - 333) // 32
    trajectory = h2 / "trajectories" / f"H2-{seed}"
    return tuple(trajectory / f"round_{index:02d}" for index in (marker, marker + 1))


def _ids(partition, indices):
    return partition.iloc[indices].sample_id.astype(str).tolist()


def _archived_transition(h2, partition, budget, *, seed=SEED):
    current, successor = _round_dirs(h2, budget, seed=seed)
    artifacts = {
        "fit": current / "fit_receipt.json", "next_fit": successor / "fit_receipt.json",
        "selection": current / "selection_receipt.json", "reveal": current / "reveal_receipt.json",
        "proposal": current / "proposal_receipt.json", "state": current / "llm_state.json",
        "quantitative": current / "quantitative_state.json",
    }
    fit, next_fit, selection, reveal, proposal = (common.read(artifacts[key]) for key in
                                                  ("fit", "next_fit", "selection", "reveal", "proposal"))
    labeled, pool = (_checked_array(current, fit, name) for name in ("labeled_indices", "unlabeled_indices"))
    next_labeled, next_pool = (_checked_array(successor, next_fit, name) for name in
                              ("labeled_indices", "unlabeled_indices"))
    observed_ids, candidate_ids = _ids(partition, labeled), _ids(partition, pool)
    outer = partition.loc[partition.role.isin(("l0", "u0")), "canonical_index"].to_numpy()
    initial_l = partition.loc[partition.role.eq("l0"), "canonical_index"].to_numpy()
    chosen = selection["outgoing_ids"]
    b32 = pool[pilot.cuda_locations(chosen, candidate_ids)]
    if (
        len(labeled) != budget or not np.array_equal(labeled[:333], initial_l)
        or not np.array_equal(np.sort(np.r_[labeled, pool]), np.sort(outer))
        or any(record["test_truth_access_count"] for record in (fit, next_fit, selection, reveal))
        or any(record["method"] != "H2" or record["seed"] != seed for record in (fit, next_fit, selection, reveal))
        or fit["labeled_ids_hash"] != stable_hash(observed_ids) or fit["pool_ids_hash"] != stable_hash(candidate_ids)
        or proposal["api_calls"] != 0
        or selection["fit_receipt_sha256"] != common.sha(artifacts["fit"])
        or reveal["selection_receipt_sha256"] != common.sha(artifacts["selection"])
        or reveal["selected_ids_ordered_hash"] != stable_hash(chosen)
        or reveal["label_access"]["requested_ids_hash"] != ids_hash(chosen)
        or reveal["label_access"]["roles"] != "u0" or not reveal["label_access"]["acquisitions_frozen"]
        or not np.array_equal(next_labeled, np.r_[labeled, b32])
        or not np.array_equal(next_pool, pool[~np.isin(pool, b32)])
    ):
        raise ValueError(f"archived H2 scope or transition differs for seed {seed} at L{budget}")
    return current, successor, artifacts, fit, proposal, labeled, pool, chosen


def _checked_quantitative(path, proposal, context, checkpoint):
    report = common.read(path)
    bound = report["provenance"]
    if (
        report["state_sha256"] != digest({key: value for key, value in report.items() if key != "state_sha256"})
        or proposal["quantitative_state_sha256"] != report["state_sha256"]
        or context.checkpoint != checkpoint or context.checkpoint != bound["checkpoint"]
        or bound["observed_membership_sha256"] != digest(sorted(context.observed))
        or bound["candidate_membership_sha256"] != digest(sorted(context.candidates))
        or any(bound[name] != 0 for name in ("validation_labels_used", "test_labels_used", "unselected_labels_used"))
    ):
        raise ValueError("archived quantitative state is not the actual legal pre-query state")
    return report


def prepare(args):
    """Construct all choices without a label store, optimizer, GPU, or API."""
    policy_contract = args.h2 / "contract_H2_policy.json"
    contract = common.read(policy_contract)
    if (contract["method"] != "H2" or contract["api_calls"]
            or contract["train_contract_sha256"] != common.sha(args.h2 / "contract_H2.json")
            or contract["code"]["policy.py"] != common.sha(Path(policy.__file__))):
        raise ValueError("deployed selector differs from the archived H2 policy")
    seeds, factors = _scope(args.confirmation)
    partitions = {seed: common.source.admission.formal_partition(seed) for seed in seeds}
    states = []
    for seed, budget in product(seeds, BUDGETS):
        partition = partitions[seed]
        targets = set(partition.loc[partition.role.eq("u0"), "sample_id"])
        current, _, inputs, fit, proposal, labeled, pool, original = _archived_transition(
            args.h2, partition, budget, seed=seed,
        )
        frozen, context = runner._context(args.data_root, SimpleNamespace(directory=current))
        observed, candidates = list(context.observed.values()), context.candidates
        mapped = context.all_row_ids
        if ((frozen.seed, frozen.round) != (seed, (budget - 333) // 32)
                or set(mapped[key] for key in context.observed) != set(_ids(partition, labeled))
                or set(mapped[key] for key in candidates) != set(_ids(partition, pool))):
            raise ValueError("scientific packet does not correspond to the archived ordered L/U")
        target = [{field: card[field] for field in ("id", "smiles", "conditions", "descriptors")}
                  for card in [*observed, *candidates.values()] if mapped[card["id"]] in targets]
        if set(mapped[card["id"]] for card in target) != targets:
            raise ValueError("fixed label-free U0 reference differs")
        quantitative = _checked_quantitative(inputs["quantitative"], proposal, context, fit["fit"]["checkpoint_sha256"])
        if quantitative["provenance"]["target_membership_sha256"] != digest(sorted(targets)):
            raise ValueError("original H2 and ablation disagree about target support")
        options = {}
        for strict, prequential in factors:
            aliases, scores = select_variant(candidates.values(), observed, quantitative,
                                             strict=strict, prequential=prequential)
            ids = [mapped[key] for key in aliases]
            name = _variant_name(strict, prequential)
            if name == BASE and (ids != original or aliases != proposal["selected_public_ids"]):
                raise ValueError("the untouched H2 selector failed the ordered-B32 replay check")
            acquired = [candidates[key] for key in aliases]
            options[name] = {
                "selected_ids": ids, "ordered_sha256": stable_hash(ids),
                "strict": strict, "prequential": prequential,
                "overlap_with_h2": len(set(ids) & set(original)),
                "positive_contrast_contribution_rows": sum(row["contrast_completion"] > 0 for row in scores),
                "new_strict_level_pairs_by_axis": strict_new_pairs(observed, acquired),
                "fixed_u0_coverage": relative_coverage([*observed, *acquired], target),
            }
        states.append({
            **({"seed": seed} if args.confirmation else {}),
            "source_budget": budget, "checkpoint_sha256": fit["fit"]["checkpoint_sha256"],
            "input_files_sha256": {key: common.sha(value) for key, value in inputs.items()},
            "base_fixed_u0_coverage": relative_coverage(observed, target), "variants": options,
        })
    cohort = {"confirmation_seeds": list(seeds)} if args.confirmation else {"seed": SEED}
    result = {
        **cohort, "states": states, "h2_policy_contract_sha256": common.sha(policy_contract),
        "maximum_new_fits": len(states) * len(factors),
        "api_calls": 0, "candidate_labels_read": 0, "test_truth_access_count": 0,
        "preparer_sha256": common.sha(Path(__file__)),
    }
    _check_design_scope(result, args.confirmation)
    common.once(args.output / "design.json", result)
    return result


def _response_frame():
    frame = pd.read_csv(common.source.seq.SOURCE_DATA, usecols=list(FEATURE_COLUMNS), dtype={"sample_id": str})
    ratios = frame["PE/EA"].str.split("/", expand=True).to_numpy(float)
    frame["EA_fraction"] = ratios[:, 1] / ratios.sum(axis=1)
    return frame


def fit_prepared(args, uuid, packages):
    design = common.read(args.output / "design.json")
    design_sha = common.sha(args.output / "design.json")
    seeds, maximum_fits = _check_design_scope(design, args.confirmation)
    if (design["preparer_sha256"] != common.sha(Path(__file__))
            or design["h2_policy_contract_sha256"] != common.sha(args.h2 / "contract_H2_policy.json")
            or design["api_calls"] or design["candidate_labels_read"] or design["test_truth_access_count"]):
        raise ValueError("case plan is foreign or has unverified data access")
    parity = common.read(args.hardware_parity)
    bound = common.read(args.source / "contract.json")
    tolerance = common.read(common.source.cuda.STUDY / "CUDA_HARDWARE_PARITY_CONFIG.json")
    if packages != bound["packages"] or not common._parity_ok(args, uuid, bound):
        raise ValueError("GPU does not have the bound five-seed replay qualification")
    completed = args.output / "completed.json"
    if completed.is_file():
        receipt = common.read(completed)
        if (receipt["design_sha256"] != design_sha or receipt["gpu_uuid"] != uuid
                or receipt["test_truth_access_count"] or receipt["api_calls"]):
            raise ValueError("completed ablation does not match its design or assigned device")
        return
    contexts = {}
    for seed in seeds:
        root = args.output / f"seed_{seed}" if args.confirmation else args.output
        contexts[seed] = common.source.seq.SequentialSeedContext(
            seed, common.source.admission.formal_partition(seed), root / "fit_context", common.source.PREREG,
        )
    plans = []
    for state in design["states"]:
        seed = state.get("seed", SEED)
        budget = state["source_budget"]
        context = contexts[seed]
        current, successor, inputs, prior, _, labeled, pool, original = _archived_transition(
            args.h2, context.partition, budget, seed=seed,
        )
        if any(common.sha(value) != state["input_files_sha256"][key] for key, value in inputs.items()):
            raise ValueError("archived input changed after pre-query freeze")
        if state["checkpoint_sha256"] != prior["fit"]["checkpoint_sha256"] or state["variants"][BASE]["selected_ids"] != original:
            raise ValueError("the common checkpoint or H2 ordered replay differs")
        after = pilot.bound_round(successor, context, budget + 32)
        before = pilot.bound_round(current, context, budget)
        for artifact in (before, after):
            source_model = common.source.load_model(artifact["checkpoint"], artifact["record"]["fit"]["checkpoint_state_hash"])
            replay = common.source.cuda.predict(source_model, context, context.roles["validation"])
            saved = artifact["arrays"]["validation_predictions"]
            if not pilot.compatibility(context, replay, saved, tolerance, "fixed_checkpoint")["passed"]:
                raise ValueError("frozen H2 checkpoint forward metric differs on the selected GPU")
        variants = {}
        for name, variant in state["variants"].items():
            ids = variant["selected_ids"]
            if name != _variant_name(variant["strict"], variant["prequential"]) or variant["ordered_sha256"] != stable_hash(ids):
                raise ValueError("factorial assignment or ordered B32 changed")
            variants[name] = (variant, pool[pilot.cuda_locations(ids, context.ids(pool))])
        plans.append((seed, budget, labeled, variants, after))
    training = {str(seed): context.training_config() for seed, context in contexts.items()}
    common.once(args.output / "fit_contract.json", {
        "design_sha256": design_sha, "gpu_uuid": uuid,
        "hardware_parity_sha256": common.sha(args.hardware_parity), "passed_seeds": parity["passed_seeds"],
        "training": training if args.confirmation else training[str(SEED)],
        "api_calls": 0, "maximum_new_fits": maximum_fits,
        "test_truth_access_count": 0,
    })
    frame = _response_frame()
    started = time.perf_counter()
    outcomes = []
    for seed, budget, labeled, variants, archived in plans:
        context = contexts[seed]
        val = context.roles["validation"]
        root = args.output / f"seed_{seed}" if args.confirmation else args.output
        root = root / f"L{budget}"
        terminal = (budget + 32 - 333) // 32
        cached = {}
        for method in (BASE, *(name for name in variants if name != BASE)):
            variant, batch = variants[method]
            key = variant["ordered_sha256"]
            if key not in cached:
                if time.time() + 150 >= args.deadline_unix:
                    return
                audit, output = pilot.fit(context, root / "fits" / key, np.r_[labeled, batch], terminal)
                cached[key] = (audit, output)
            audit, output = cached[key]
            metrics = pilot.point(context, output)
            replay = None
            if method == BASE:
                replay = pilot.compatibility(context, output, archived["arrays"]["validation_predictions"], tolerance, "refit")
                if not replay["passed"]:
                    raise ValueError("same-card H2 replay exceeded the preregistered CUDA refit tolerances")
            response = [{
                **row, "true_change_at_least_0p1ml": int(row["true_change_at_least_0p1ml"]),
            } for row in validation_response(frame, val, context.validation_truth, output[:, (1, 4)])]
            row = {
                "seed": seed, "source_budget": budget, "target_budget": budget + 32, "variant": method,
                "selected_ordered_sha256": key, "fit_checkpoint_sha256": audit["checkpoint_sha256"],
                "development": metrics, "strict_response": response, "training_seconds": audit["training_seconds"],
                "archived_h2_replay": replay,
                "api_calls": 0, "test_truth_access_count": 0,
            }
            common.once(root / f"{method}.json", row)
            outcomes.append(row)
            print(f"SEALED seed {seed} L{budget} {method}", flush=True)
    common.once(args.output / "completed.json", {
        "design_sha256": design_sha, "evaluated_variants": len(outcomes), "gpu_uuid": uuid,
        "unique_ordered_fits": len({(row["seed"], row["source_budget"], row["selected_ordered_sha256"]) for row in outcomes}),
        "wall_seconds": time.perf_counter() - started, "api_calls": 0, "test_truth_access_count": 0,
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("prepare", "fit"))
    for name in ("h2", "data-root", "output", "source", "hardware-parity", "lease-root"):
        parser.add_argument(f"--{name}", type=lambda value: Path(value).resolve(),
                            required=name in ("h2", "data-root", "output"))
    parser.add_argument("--gpu", type=int)
    parser.add_argument("--deadline-unix", type=int)
    parser.add_argument("--confirmation", action="store_true",
                        help="Run strict on/off for the four independent seeds with prequential weighting retained")
    args = parser.parse_args()
    for protected in (args.h2, args.data_root, args.source, args.lease_root):
        if protected and (args.output.is_relative_to(protected) or protected.is_relative_to(args.output)):
            parser.error("write into an isolated ablation output outside the historical and main arms")
    if args.phase == "prepare":
        prepare(args)
        return
    if any(arg is None for arg in (args.source, args.hardware_parity, args.lease_root, args.gpu, args.deadline_unix)):
        parser.error("fit requires historical Task D source, parity, an exclusive GPU lease and a deadline")
    if time.time() + 150 >= args.deadline_unix:
        parser.error("fit requires at least 150 seconds before the GPU cutoff")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    cuda = common.source.cuda
    uuid = cuda.bind_cuda_before_runtime(args.gpu)
    if args.lease_root.name != uuid:
        parser.error("target GPU lease UUID differs")
    common.source.check_inputs()
    legacy = cuda.legacy_adapter()
    with cuda.physical_gpu_lease(args.lease_root, args.gpu):
        _, packages = legacy.frozen_inputs()
        device = legacy.configure_device()
        cuda.verified_cuda_uuid(device, uuid)
        if torch.cuda.get_device_capability(device) != (8, 0):
            raise RuntimeError("a qualified A100 is required")
        with legacy.cuda_adapter(device):
            fit_prepared(args, uuid, packages)


if __name__ == "__main__":
    main()
