"""Recover L333 IVR banks from sealed banks or the frozen CPU checkpoint state."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from threadpoolctl import threadpool_limits
import torch

from src.qgeognn_al.active_learning_v2.cache import verify_cache
from src.qgeognn_al.active_learning_v2.protocol import ids_hash, stable_hash
from src.qgeognn_al.artifacts import sha256_file
from src.qgeognn_al.resources import SOURCE_DATA
from src.qgeognn_al.training.predictor import loader_pair
from studies.active_learning.numerical_al_v2_20261127.gradients import extract_bank
from studies.active_learning.numerical_al_v2_20261127.states import CONFIG, load_model
from studies.active_learning.numerical_al_v4_method_improvement_20261202.ivr import select_gradient_ivr

ROOT = Path(__file__).resolve().parents[2]
STUDIES = ROOT / "studies/active_learning"
V2 = STUDIES / "numerical_al_v2_20261127"
V4 = STUDIES / "numerical_al_v4_method_improvement_20261202"
DEFAULT_OUTPUT = Path("/private/tmp/purellm-protocol-audit-20261205")
DEFAULT_FROZEN = Path("/private/tmp/v4-supplement-facility-core")
DEFAULT_STAGE = Path("/private/tmp/v4-stage-a-scores")
DEFAULT_GRAPHS = Path("/private/tmp/v4-purellm-inference")


def read(path):
    return json.loads(path.read_text())


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def verify(path, digest):
    require(sha256_file(path) == digest, f"{path}: SHA256 mismatch")


def rebuild(seed, args, ids):
    started = time.perf_counter()
    folder = args.frozen / "rounds" / f"fixed_chemical32-{seed}" / "round_00"
    fit_path = folder / "fit_receipt.json"
    fit = read(fit_path)
    report_path = (STUDIES / "numerical_al_v3_long_horizon_20261129"
                   / "reports/sealed_L1485/per_round.csv")
    report = pd.read_csv(report_path)
    published, = report.loc[report.method.eq("fixed_chemical32") & report.seed.eq(seed)
                            & report.active_labels.eq(333)].itertuples()
    verify(fit_path, published.fit_receipt_sha256)
    require((fit["seed"], fit["active_labels"], fit["test_truth_access_count"]) == (seed, 333, 0),
            f"{seed}: invalid fit identity")
    l_u = []
    for name in ("labeled_indices.npy", "unlabeled_indices.npy"):
        verify(folder / name, fit["files"][name])
        l_u.append(np.load(folder / name, allow_pickle=False))
    labeled, pool = l_u
    current = np.r_[labeled, pool]
    require(len(labeled) == 333 and len(pool) == 2997 and len(np.unique(current)) == len(current),
            f"{seed}: invalid L/U")
    require((stable_hash(ids[labeled].tolist()), stable_hash(ids[pool].tolist()))
            == (fit["labeled_ids_hash"], fit["pool_ids_hash"]), f"{seed}: L/U ordering mismatch")
    previous_relative = Path("windows") / f"gradient_ivr32-{seed}" / "round_00"
    previous = V2 / "receipts/a100_stage_a/full"
    early_path = previous / previous_relative / "round_receipt.json"
    early = read(early_path)
    early_audit = read(previous / "local_response/local_response_audit.json")
    verify(early_path, early_audit["verified_window_round_receipts"][f"gradient_ivr32-{seed}"][0])
    require((ids_hash(ids[labeled]), ids_hash(ids[pool]))
            == (early["labeled_ids_hash"], early["pool_ids_hash"]), f"{seed}: V2 L/U mismatch")
    source_fit = fit["fit"]
    checkpoint_sha = source_fit["checkpoint_sha256"]
    state_hash = source_fit["checkpoint_state_hash"]
    scales = source_fit["input"]["endpoint_scales"]
    require(checkpoint_sha == published.checkpoint_sha256 == early["fit"]["checkpoint_sha256"]
            and state_hash == early["fit"]["checkpoint_state_hash"], f"{seed}: checkpoint mismatch")
    historical_bank_sha = early["files"]["acquisition_artifacts/gradient_bank.npy"]
    scores_path = args.stage / previous_relative / "acquisition_artifacts/singleton_scores.csv"
    verify(scores_path, early["files"]["acquisition_artifacts/singleton_scores.csv"])
    score_table = pd.read_csv(scores_path, dtype={"sample_id": str}, float_precision="round_trip")
    require(score_table.sample_id.tolist() == ids[pool].tolist(), f"{seed}: singleton scores misordered")
    old_scores = score_table.singleton_score.to_numpy()

    exact_file = args.stage / previous_relative / "acquisition_artifacts/gradient_bank.npy"
    graph_sha = None
    if exact_file.is_file():
        verify(exact_file, historical_bank_sha)
        bank = np.load(exact_file, allow_pickle=False)
        origin = "archived_bank_byte_verified"
    else:
        checkpoint = folder / "model/best.pt"
        verify(checkpoint, checkpoint_sha)
        graph_dir = args.graphs / f"context_{seed}"
        graph_path = graph_dir / "scrubbed_graphs.pt"
        graph_context = read(graph_dir / "context.json")
        contract = graph_context["contract"]
        require(graph_context["test_truth_access_count"] == 0
                and stable_hash(contract) == graph_context["contract_hash"]
                and contract["outer_seed"] == seed
                and contract["source_sha256"] == CONFIG["source_sha256"]
                and contract["source_graph_cache_sha256"] == CONFIG["graph_cache_sha256"]
                and contract["l0_ids_hash"] == ids_hash(ids[labeled])
                and contract["u0_ids_hash"] == ids_hash(ids[pool])
                and contract["preprocessing"]["target_scales"] == scales
                and verify_cache(graph_path, contract), f"{seed}: invalid scrubbed graph binding")
        graph_sha = sha256_file(graph_path)
        atom, angle = torch.load(graph_path, map_location="cpu", weights_only=False)
        require(all(torch.count_nonzero(atom[i].y) == 0 for i in current),
                f"{seed}: L/U graph labels differ from sentinels")
        model = load_model(checkpoint, state_hash).cpu()
        specification = CONFIG["acquisition"]["gradient"]
        mapping = (specification["sketch_dimension"], seed + specification["projection_seed_offset"])
        bank = extract_bank(
            model, zip(*loader_pair(atom, angle, current, args.forward_rows)), current,
            maps=[mapping], engine=args.engine, block_size=args.vjp_block_size,
        )[mapping]
        bank = bank / np.asarray([scales["V1"], scales["V2"]])[None, :, None]
        origin = "cpu_regenerated_frozen_checkpoint"

    require(bank.shape == (3330, 2, 512) and np.isfinite(bank).all(), f"{seed}: invalid bank")
    observed = select_gradient_ivr(bank, labeled, pool, fixed_reference=pool)
    scores = observed["initial_scores"]
    frozen_row = next(
        entry for entry in read(V4 / "receipts/frozen" / f"seed_{seed}.json")["states"]
        if entry["budget"] == 333 and entry["source_method"] == "gradient_ivr32"
    )
    require(frozen_row["checkpoint_sha256"] == checkpoint_sha, f"{seed}: V4 checkpoint mismatch")
    old_risk = frozen_row["cross_risk"]["fixed_batch_fixed_reference"]
    pool_position = {sample_id: index for index, sample_id in enumerate(ids[pool])}
    fixed_batch = [pool_position[sample_id] for sample_id in early["outgoing_ids"]]
    pinned = select_gradient_ivr(
        bank, labeled, pool, fixed_reference=pool, selected_candidate_positions=fixed_batch
    )
    new_risk = pinned["audit"]["final_risk"]
    score_l2 = float(np.linalg.norm(scores - old_scores) / np.linalg.norm(old_scores))
    relative_risk_error = abs(new_risk - old_risk) / old_risk
    new_ids = ids[observed["selected_canonical_indices"]].tolist()
    exact_order = new_ids == early["outgoing_ids"]
    overlap = len(set(new_ids) & set(early["outgoing_ids"]))
    # Greedy tie handling and CUDA arithmetic can change the replayed order.
    # Preserve the archived B32 for the calculation and report CPU parity separately.
    if origin == "archived_bank_byte_verified":
        require(score_l2 <= 1e-8 and relative_risk_error <= 1e-8,
                f"{seed}: archived IVR risk/score parity fails")
    out = args.output / f"seed_{seed}"
    out.mkdir(parents=True, exist_ok=True)
    output_bank = out / "gradient_bank.npy"
    staging_bank = out / "gradient_bank.pending.npy"
    np.save(staging_bank, bank, allow_pickle=False)
    staging_bank.replace(output_bank)
    receipt = {
        "seed": seed,
        "origin": origin,
        "checkpoint_sha256": checkpoint_sha,
        "checkpoint_state_hash": state_hash,
        "frozen_fit_receipt_sha256": sha256_file(fit_path),
        "early_round_receipt_sha256": sha256_file(early_path),
        "ordered_labeled_ids_sha256": fit["labeled_ids_hash"],
        "ordered_pool_ids_sha256": fit["pool_ids_hash"],
        "endpoint_scales": scales,
        "scrubbed_graph_cache_sha256": graph_sha,
        "historical_bank_sha256": historical_bank_sha,
        "bank_sha256": sha256_file(output_bank),
        "singleton_scores_file_sha256": sha256_file(scores_path),
        "singleton_score_relative_l2_error": score_l2,
        "singleton_score_max_absolute_error": float(np.max(np.abs(scores - old_scores))),
        "singleton_score_spearman": float(spearmanr(scores, old_scores).statistic),
        "cpu_regreedy_reproduces_frozen_b32_order": exact_order,
        "cpu_regreedy_frozen_b32_set_overlap": overlap,
        "cpu_regreedy_final_risk": observed["audit"]["final_risk"],
        "historical_frozen_final_risk": old_risk,
        "reconstructed_frozen_final_risk": new_risk,
        "frozen_final_risk_relative_error": relative_risk_error,
        "cpu_torch": str(torch.__version__),
        "gradient_engine": args.engine if graph_sha else "archived",
        "forward_rows": args.forward_rows if graph_sha else None,
        "vjp_block_size": args.vjp_block_size if graph_sha else None,
        "wall_seconds": time.perf_counter() - started,
        "test_truth_access_count": 0,
        "new_fits": 0,
        "new_api_calls": 0,
    }
    (out / "gradient_bank.receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps(receipt), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frozen", type=Path, default=DEFAULT_FROZEN)
    parser.add_argument("--stage", type=Path, default=DEFAULT_STAGE)
    parser.add_argument("--graphs", type=Path, default=DEFAULT_GRAPHS)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--seeds", nargs="+", type=int, default=CONFIG["stage_a"]["seeds"])
    parser.add_argument("--engine", choices=("row", "chunk", "batched_vjp"), default="chunk")
    parser.add_argument("--forward-rows", type=int, default=4)
    parser.add_argument("--vjp-block-size", type=int, default=4)
    args = parser.parse_args()
    torch.set_num_threads(2)
    verify(SOURCE_DATA, CONFIG["source_sha256"])
    ids = pd.read_csv(SOURCE_DATA, usecols=["sample_id"], dtype={"sample_id": str}).sample_id.to_numpy()
    with threadpool_limits(limits=2):
        for seed in args.seeds:
            rebuild(seed, args, ids)


if __name__ == "__main__":
    main()
