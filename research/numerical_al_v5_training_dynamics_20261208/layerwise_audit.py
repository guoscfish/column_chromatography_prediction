"""Compare layerwise q50 Jacobians on two verified seed-157 archives without labels."""
from __future__ import annotations

import argparse
import json
import platform
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from threadpoolctl import threadpool_limits
import torch

from src.qgeognn_al.active_learning_v2.benchmark_protocol import load_features, package_versions, sketch_seed
from src.qgeognn_al.active_learning_v2.gradient_features import countsketch_mapping, parameter_slices
from src.qgeognn_al.active_learning_v2.protocol import stable_hash
from src.qgeognn_al.active_learning_v2.runner import make_label_scrubbed_graphs
from src.qgeognn_al.artifacts import sha256_file
from src.qgeognn_al.resources import SOURCE_DATA, SOURCE_GRAPH_CACHE
from src.qgeognn_al.training.predictor import loader_pair
from studies.active_learning.numerical_al_v2_20261127.audit_purellm import (
    CONDITIONS, PHYSICAL_KEYS, strict_pairs,
)
from studies.active_learning.numerical_al_v2_20261127.gradients import extract_bank
from studies.active_learning.numerical_al_v2_20261127.posterior import factor_diagnostics
from studies.active_learning.numerical_al_v2_20261127.states import CONFIG as SOURCE_CONFIG, load_model
from studies.active_learning.numerical_al_v4_method_improvement_20261202.ivr import select_gradient_ivr

HERE = Path(__file__).resolve().parent
N0_TABLE = HERE.parent / "scientific_active_learning_agent_20261207/results/n0_h2_l653_42030/per_round.csv"
CONFIG = json.loads((HERE / "FROZEN_CONFIG.json").read_text())
SEED = CONFIG["mechanism_pilot_seed"]
SUBSAMPLE_SEED = 20261208
WIDTH = CONFIG["layerwise"]["width"]
MODULES = tuple(CONFIG["layerwise"]["modules"])
METHODS = ("all", *MODULES)
CPU_THREADS = 2
EXTRACTION_BATCH = 4


def frozen_source(directory, budget, sample_ids, n0):
    receipt_path = directory / "fit_receipt.json"
    receipt = json.loads(receipt_path.read_text())
    checkpoint = directory / "model/best.pt"
    digest = receipt["fit"]["checkpoint_sha256"]
    if (receipt["seed"] != SEED or receipt["active_labels"] != budget
            or receipt["test_truth_access_count"] != 0
            or n0.get(budget) != digest or sha256_file(checkpoint) != digest):
        raise ValueError(f"Unqualified N0 checkpoint at {directory}")
    ordered = []
    for name, key in (("labeled_indices.npy", "labeled_ids_hash"), ("unlabeled_indices.npy", "pool_ids_hash")):
        path = directory / name
        if sha256_file(path) != receipt["files"][name]:
            raise ValueError(f"Unqualified state order at {path}")
        values = np.load(path, allow_pickle=False)
        if (values.ndim != 1 or np.any(values < 0) or np.any(values >= len(sample_ids))
                or stable_hash(sample_ids[values].tolist()) != receipt[key]):
            raise ValueError(f"Canonical IDs mismatch at {path}")
        ordered.append(values)
    l, u = ordered
    if len(l) != budget or len(l) + len(u) != 3330 or len(np.unique(np.r_[l, u])) != 3330:
        raise ValueError(f"Unqualified L/U partition at {directory}")
    prep = torch.load(checkpoint, map_location="cpu", weights_only=False)["preprocessing"]
    if prep["target_scale_fit_role"] != "l0_labels_only":
        raise ValueError("Endpoint scales do not have the frozen L333 provenance")
    return l, u, checkpoint, digest, receipt["fit"]["checkpoint_state_hash"], prep


class ParameterView(torch.nn.Module):
    """Expose one actual module to the repository gradient oracle for CPU timing."""

    def __init__(self, model, name):
        super().__init__()
        self.model = model
        self.head = getattr(model, name)

    def forward(self, atom, angle):
        return self.model(atom, angle)


def extract(model, atoms, angles, ordered, scales):
    entries = parameter_slices(model)
    count = entries[-1].stop
    group = {module: torch.cat([
        torch.arange(item.start, item.stop) for item in entries if item.name.startswith(module + ".")
    ]) for module in MODULES}
    joined = torch.cat(list(group.values())).sort().values
    if not torch.equal(joined, torch.arange(count)):
        raise ValueError("Named modules do not partition the trainable parameter coordinates")
    index = {"all": torch.arange(count), **group}
    buckets, signs = [q[:count] for q in countsketch_mapping(count, WIDTH, sketch_seed(SEED))]
    projections = {name: (buckets[coords], signs[coords]) for name, coords in index.items()}

    def project(flat, name, *, pre_sliced=False):
        coordinates = index[name]
        if not pre_sliced and name != "all":
            flat = flat[:, coordinates]
        b, s = projections[name]
        out = flat.new_zeros((len(flat), WIDTH))
        return out.scatter_add_(1, b.expand(len(flat), -1), flat * s).reshape(-1, 2, WIDTH)

    buffers = {name: np.empty((len(ordered), 2, WIDTH), dtype=np.float32) for name in METHODS}
    scale = torch.tensor(scales, dtype=torch.float64)[None, :, None]
    started = time.perf_counter()
    position = 0
    local = np.arange(len(ordered))
    for atom, angle in zip(*loader_pair(atoms, angles, local, EXTRACTION_BATCH), strict=True):
        batch_index = atom.canonical_position.reshape(-1).tolist()
        if batch_index != local[position:position + len(batch_index)].tolist():
            raise RuntimeError("Canonical graph-row order changed")
        raw = extract_bank(model, [(atom, angle)], batch_index, engine="chunk")[None]
        flat = torch.from_numpy(raw.reshape(-1, count))
        sl = slice(position, position + len(batch_index))
        for name in METHODS:
            buffers[name][sl] = project(flat, name).numpy()
        position += len(batch_index)
        if position % 400 == 0 or position == len(local):
            print(f"Projected {position}/{len(local)} rows in {time.perf_counter() - started:.2f}s", flush=True)
    elapsed = time.perf_counter() - started
    if position != len(local) or any(not np.isfinite(v).all() for v in buffers.values()):
        raise RuntimeError("Incomplete or nonfinite bank")
    composed = sum(buffers[name].astype(np.float64) for name in MODULES)
    error = float(np.linalg.norm(composed - buffers["all"]) / np.linalg.norm(buffers["all"]))
    if not np.isfinite(error) or error > 1e-5:
        raise RuntimeError(f"Module projections do not reconstruct the shared full sketch: {error}")
    timing_rows = np.arange(min(16, len(local)))
    timing = {}
    for name in METHODS:
        view = model if name == "all" else ParameterView(model, name)
        elapsed_runs = []
        residuals = []
        for _ in range(2):
            start = time.perf_counter()
            solo = extract_bank(view, zip(*loader_pair(atoms, angles, timing_rows, EXTRACTION_BATCH), strict=True),
                                timing_rows, head_only=name != "all", engine="chunk")[None]
            projected = project(torch.from_numpy(solo.reshape(-1, len(index[name]))), name, pre_sliced=True)
            elapsed_runs.append(time.perf_counter() - start)
            expected = buffers[name][timing_rows]
            residuals.append(float(np.linalg.norm(projected.numpy() - expected) / max(np.linalg.norm(expected), 1e-12)))
        if max(residuals) > 1e-5:
            raise RuntimeError(f"Direct module gradient disagrees with its full-gradient slice: {name}")
        timing[name] = {"seconds": elapsed_runs, "median_seconds": float(np.median(elapsed_runs)),
                        "relative_slice_error": max(residuals), "rows": len(timing_rows)}
    audit = {"extract_seconds": elapsed, "parameter_count": {k: len(v) for k, v in index.items()},
             "module_standalone_cpu": timing, "full_vs_module_sum_relative_error": error,
             "mapping_seed": sketch_seed(SEED)}
    return {name: (torch.from_numpy(bank) / scale).numpy() for name, bank in buffers.items()}, audit


def centered_features(bank):
    flat = bank.reshape(-1, bank.shape[-1])
    return flat - flat.mean(axis=0)


def cka(a, b):
    x, y = map(centered_features, (a, b))
    denominator = np.linalg.norm(x.T @ x) * np.linalg.norm(y.T @ y)
    return float(np.linalg.norm(x.T @ y) ** 2 / denominator) if denominator > 0 else None


def physical_table(ordered):
    cols = (set(PHYSICAL_KEYS) - {"EA_fraction"}) | {"PE/EA"}
    frame = pd.read_csv(SOURCE_DATA, usecols=list(cols)).iloc[ordered].reset_index(drop=True)
    pe, ea = frame.pop("PE/EA").astype("string").str.split("/", n=1, expand=True).apply(
        pd.to_numeric, errors="coerce"
    ).to_numpy(float).T
    frame["EA_fraction"] = np.round(ea / (pe + ea), 10)
    return frame.dropna(subset=list(PHYSICAL_KEYS))


def physical_records(frame, ids, banks):
    rows = []
    for axis, left, right in strict_pairs(frame):
        entry = {"kind": axis, "left": "|".join(ids[left]), "right": "|".join(ids[right])}
        for name, bank in banks.items():
            distance = bank[right].mean(axis=0) - bank[left].mean(axis=0)
            entry.update({f"{name}_V1": float(np.linalg.norm(distance[0])),
                          f"{name}_V2": float(np.linalg.norm(distance[1]))})
        rows.append(entry)
    # Matched structure contrasts hold recorded experiment conditions fixed.
    groups = frame.groupby([column for column in PHYSICAL_KEYS if column not in {"canonical_smiles", "CAS"}],
                           sort=False)
    for _, group in groups:
        by_molecule = [part.index.to_list() for _, part in group.groupby("canonical_smiles", sort=False)]
        if len(by_molecule) < 2:
            continue
        left, right = by_molecule[:2]
        entry = {"kind": "structure", "left": "|".join(ids[left]), "right": "|".join(ids[right])}
        for name, bank in banks.items():
            distance = bank[right].mean(axis=0) - bank[left].mean(axis=0)
            entry.update({f"{name}_V1": float(np.linalg.norm(distance[0])),
                          f"{name}_V2": float(np.linalg.norm(distance[1]))})
        rows.append(entry)
    return pd.DataFrame(rows, columns=["kind", "left", "right", *(
        f"{name}_{endpoint}" for name in METHODS for endpoint in ("V1", "V2")
    )])


def analyze(state, labels, pool, features, graphs, budget, output, save_banks):
    _, _, checkpoint, digest, state_hash, prep = state
    model = load_model(checkpoint, state_hash)
    scales = [prep["target_scales"][endpoint] for endpoint in ("V1", "V2")]
    ordered = np.r_[labels, pool]
    atom, angle = make_label_scrubbed_graphs(features.iloc[ordered], graphs, prep["scaler"])
    banks, audit = extract(model, atom, angle, ordered, scales)
    traces = {name: float(np.einsum("ned,ned->", bank, bank) / (2 * len(bank))) for name, bank in banks.items()}
    scales_to_all = {name: float(np.sqrt(traces["all"] / trace)) for name, trace in traces.items()}
    normalized = {name: bank * scales_to_all[name] for name, bank in banks.items()}
    started = time.perf_counter()
    choices = {name: select_gradient_ivr(bank, labels, pool, batch_size=CONFIG["batch_size"])
               for name, bank in normalized.items()}
    select_elapsed = time.perf_counter() - started
    baseline = choices["all"]
    metrics = []
    ids = features.sample_id.astype(str).to_numpy()
    scores = {"canonical_index": pool, "sample_id": ids[pool]}
    selected_frames = []
    for name, choice in choices.items():
        selected = choice["selected_candidate_positions"]
        replay = baseline if name == "all" else select_gradient_ivr(
            banks["all"], labels, pool, batch_size=CONFIG["batch_size"], selected_candidate_positions=selected,
        )
        spectrum = factor_diagnostics(normalized[name])
        denominator = baseline["audit"]["initial_risk"] - baseline["audit"]["final_risk"]
        classification = {
            "module": name, "mean_kernel_diagonal_unscaled": traces[name], "scale_to_all": scales_to_all[name],
            "singleton_spearman_to_all": float(spearmanr(choice["initial_scores"], baseline["initial_scores"]).statistic),
            "joint_CKA_to_all": cka(normalized[name], normalized["all"]),
            "overlap_B32_to_all": len(set(selected) & set(baseline["selected_candidate_positions"])),
            "fraction_of_all_B32_IVR_gain_on_all_objective": (
                (baseline["audit"]["initial_risk"] - replay["audit"]["final_risk"]) / denominator
            ),
            "module_own_selection_audit": choice["audit"],
            "parameters": audit["parameter_count"][name],
            "standalone_cpu_median_seconds": audit["module_standalone_cpu"][name]["median_seconds"],
            **spectrum,
        }
        metrics.append(classification)
        scores[name] = choice["initial_scores"]
        picked = pool[selected]
        selected_frames.append(pd.DataFrame({
            "module": name, "rank": np.arange(1, len(picked) + 1), "canonical_index": picked,
            "sample_id": ids[picked], "canonical_smiles": features.iloc[picked].canonical_smiles.to_numpy(),
        }))
    physical = physical_records(physical_table(ordered), ids[ordered], normalized)
    pd.concat(selected_frames, ignore_index=True).to_csv(output / f"L{budget}_B32.csv", index=False)
    pd.DataFrame(scores).to_csv(output / f"L{budget}_singleton.csv", index=False)
    physical.to_csv(output / f"L{budget}_contrasts.csv", index=False)
    if save_banks:
        np.savez_compressed(output / f"L{budget}_normalized_banks.npz", canonical_indices=ordered, **normalized)
    return banks, ordered, {
        "source_budget": budget, "source_type": "N0 common L333" if budget == 333 else "N0 own L525",
        "checkpoint_sha256": digest, "checkpoint_state_hash": state_hash,
        "l_canonical_indices": labels.tolist(), "u_canonical_indices": pool.tolist(),
        "l_ids_sha256": stable_hash(ids[labels].tolist()), "u_ids_sha256": stable_hash(ids[pool].tolist()),
        "endpoint_scales": scales, "selection_elapsed_seconds": select_elapsed, "methods": metrics,
        "pair_counts": physical.kind.value_counts().to_dict(), **audit,
    }


def run(args):
    for source, key in ((SOURCE_DATA, "source_sha256"), (SOURCE_GRAPH_CACHE, "graph_cache_sha256")):
        if sha256_file(source) != SOURCE_CONFIG[key]:
            raise ValueError(f"Canonical input hash differs for {source}")
    started = time.perf_counter()
    features = load_features()
    graphs = torch.load(SOURCE_GRAPH_CACHE, map_location="cpu", weights_only=False)
    sample_ids = features.sample_id.astype(str).to_numpy()
    curves = pd.read_csv(N0_TABLE, usecols=["method", "seed", "budget", "checkpoint_sha256", "provenance"])
    n0 = curves[curves.method.eq("N0") & curves.seed.eq(SEED) & curves.provenance.eq("current")]
    expected = dict(zip(n0.budget, n0.checkpoint_sha256, strict=True))
    sources = [frozen_source(path, budget, sample_ids, expected)
               for path, budget in zip((args.l333, args.l525), (333, 525), strict=True)]
    if sources[0][-1]["target_scales"] != sources[1][-1]["target_scales"] or sources[0][-1]["scaler"] != sources[1][-1]["scaler"]:
        raise ValueError("The source models use different endpoint or covariate scales")
    same_order = lambda pos: np.sort(pos, kind="stable")
    common_l = np.intersect1d(sources[0][0], sources[1][0])
    common_u = np.intersect1d(sources[0][1], sources[1][1])
    rng = np.random.default_rng(SUBSAMPLE_SEED)
    sampled = (same_order(rng.choice(common_l, 16, replace=False)),
               same_order(rng.choice(common_u, 64, replace=False)))
    args.output.mkdir(parents=True, exist_ok=False)
    state_results = []
    for source, budget in zip(sources, (333, 525), strict=True):
        labels, pool = (source[:2] if args.full_pool else sampled)
        result = analyze(source, labels, pool, features, graphs, budget, args.output, args.save_banks)
        state_results.append(result)
    # Same rows across states. This measures change across two independently fitted active rounds.
    common = np.r_[common_l, common_u] if args.full_pool else np.r_[sampled[0], sampled[1]]
    matched = []
    for bank, observed, _ in state_results:
        lookup = {value: idx for idx, value in enumerate(observed)}
        order = [lookup[i] for i in common]
        matched.append({name: values[order] for name, values in bank.items()})
    audit = {
        "seed": SEED, "full_pool": args.full_pool, "subsample_seed": SUBSAMPLE_SEED,
        "label_reads": 0, "new_fits": 0, "test_truth_access_count": 0,
        "cross_round_support_rows": len(common),
        "cross_round_support_sha256": stable_hash(sample_ids[common].tolist()),
        "same_rows_L333_to_L525_CKA": {name: cka(matched[0][name], matched[1][name]) for name in METHODS},
        "states": [result[2] for result in state_results], "wall_seconds": time.perf_counter() - started,
        "run_args": sys.argv, "python": platform.python_version(), "platform": platform.platform(),
        "packages": package_versions(), "threads": CPU_THREADS,
    }
    audit["files"] = {p.name: sha256_file(p) for p in args.output.iterdir()}
    (args.output / "receipt.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("l333", "l525", "output"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--full-pool", action="store_true")
    parser.add_argument("--save-banks", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(CPU_THREADS)
    with threadpool_limits(CPU_THREADS):
        run(args)


if __name__ == "__main__":
    main()
