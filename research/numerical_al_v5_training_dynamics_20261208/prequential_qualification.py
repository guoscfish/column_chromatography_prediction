"""Audit legal paired residual scenarios on past N0 selections available at L525."""
from hashlib import sha256
import io
from pathlib import Path
import tarfile
import time

import numpy as np
import pandas as pd

from src.qgeognn_al.active_learning_v2.protocol import RestrictedLabelStore, ids_hash, stable_hash

from . import offline_adam as a

V5 = Path(__file__).resolve().parent
STUDY = a.V4.parents[1]
ARCHIVE = STUDY / "results/round_outputs.tar.gz"
LIVE = V5.parent / "scientific_active_learning_agent_20261207/results/n0_h2_l653_42030/per_round.csv"
OUTPUT = V5 / "results/prequential"
SEEDS = (157, 887, 2357, 6101, 12203)


def qualification():
    started = time.perf_counter()
    a.check_inputs()
    archived = pd.read_csv(LIVE)
    features = a.seq.load_features(a.seq.SOURCE_DATA).set_index("sample_id")
    results, rows, lineage = [], [], []
    output = OUTPUT
    output.mkdir(parents=True, exist_ok=True)
    with tarfile.open(ARCHIVE, "r:gz") as bundle:
        manifest = bundle.getnames()
        for seed in SEEDS:
            partition = a.seq._partition(seed)
            store = RestrictedLabelStore(a.seq.SOURCE_DATA, partition)
            p = partition.set_index("sample_id")
            l0 = p.index[p.role.eq("l0")].tolist()
            u0 = p.index[p.role.eq("u0")].tolist()
            roles = set(u0)
            l0_truth = store.reveal(l0, "initial_fit")
            scales = l0_truth.std(axis=0)
            matched = archived.loc[archived.method.eq("N0") & archived.seed.eq(seed)]
            seen = []
            for round_idx in range(6):
                pre = a.V4 / "phase_A/rounds" / f"common-current_ivr-{seed}" / f"round_{round_idx:02d}"
                fit_path, selection_path, reveal_path = (pre / f"{k}_receipt.json" for k in ("fit", "selection", "reveal"))
                fit, selection, reveal = (a.seq._json(k) for k in (fit_path, selection_path, reveal_path))
                budget = 333 + 32 * round_idx
                expected_hashes = set(matched.loc[matched.budget.eq(budget), "checkpoint_sha256"])
                ids = selection["outgoing_ids"]
                rel = pre.relative_to(a.V4).as_posix() + "/selected_predictions.npy"
                entry, = (n for n in manifest if n.endswith("/" + rel))
                with bundle.extractfile(entry) as input_stream:
                    data = input_stream.read()
                if (expected_hashes != {fit["fit"]["checkpoint_sha256"]}
                        or len(ids) != 32 or len(set(ids)) != 32 or not set(ids) <= roles
                        or a.sha256_file(fit_path) != selection["fit_receipt_sha256"]
                        or a.sha256_file(selection_path) != reveal["selection_receipt_sha256"]
                        or reveal["selected_ids_ordered_hash"] != stable_hash(ids)
                        or reveal["label_access"]["requested_ids_hash"] != ids_hash(ids)
                        or not reveal["label_access"]["acquisitions_frozen"]
                        or reveal["test_truth_access_count"] or sha256(data).hexdigest() != selection["files"]["selected_predictions.npy"]):
                    raise RuntimeError("Archived prediction, selection, and reveal do not bind")
                prediction = np.load(io.BytesIO(data), allow_pickle=False)
                if prediction.shape != (32, 6) or not np.isfinite(prediction).all():
                    raise ValueError("Archived selected quantiles are not a finite B32")
                store.freeze_acquisitions(ids)
                truth = store.reveal(ids, "after_acquisition_fit")
                lineage.append({"seed": seed, "preselection_budget": budget, "fit_sha256": a.sha256_file(fit_path),
                                "selection_sha256": a.sha256_file(selection_path),
                                "reveal_sha256": a.sha256_file(reveal_path), "preprediction_sha256": sha256(data).hexdigest()})
                for index, sample in enumerate(ids):
                    row = {"seed": seed, "preselection_budget": budget, "sample_id": sample}
                    for i, name in enumerate(("V1", "V2")):
                        low, middle, high = prediction[index, i * 3:i * 3 + 3]
                        row.update({f"{name}_covered": low <= truth[index, i] <= high,
                                    f"{name}_q50_residual_l333_sd": (truth[index, i] - middle) / scales[i],
                                    f"{name}_interval_width_l333_sd": (high - low) / scales[i],
                                    f"{name}_crossing": low > middle or middle > high})
                    rows.append(row)
                seen.extend(ids)
                roles.difference_update(ids)
            boundary = a.V4 / "phase_A/rounds" / f"common-current_ivr-{seed}/round_06/fit_receipt.json"
            record = a.seq._json(boundary)
            if (len(roles) != 2805 or record["labeled_ids_hash"] != stable_hash(l0 + seen)
                    or record["pool_ids_hash"] != stable_hash([i for i in u0 if i in roles])):
                raise RuntimeError("Feedback is not a subset of current N0 L525")
            chosen, current_u = features.loc[seen], features.loc[sorted(roles)]
            result = {"seed": seed, "prequential_feedback_rows": len(chosen), "remaining_U_rows": len(current_u),
                      "feedback_molecules": chosen.canonical_smiles.nunique(), "remaining_molecules": current_u.canonical_smiles.nunique(),
                      "feedback_molecules_also_in_U_fraction": float(chosen.canonical_smiles.isin(current_u.canonical_smiles).mean())}
            axes = {"sample_amount": (chosen["V/ul"] * chosen["Density g/ml"], current_u["V/ul"] * current_u["Density g/ml"]),
                    "loading_solvent_volume": (chosen["Volume of loading solvent/ul"], current_u["Volume of loading solvent/ul"])}
            for axis, (observed, remaining) in axes.items():
                result.update({f"{axis}_feedback_median": observed.median(), f"{axis}_remaining_U_median": remaining.median()})
            results.append(result)
    observations = pd.DataFrame(rows)
    observations.to_csv(output / "feedback.csv", index=False)
    pd.DataFrame(results).to_csv(output / "support_shift.csv", index=False)
    stats = []
    for seed, examples in observations.groupby("seed"):
        item = {"seed": seed, "rows": len(examples), "endpoints_residual_pearson": examples[
            ["V1_q50_residual_l333_sd", "V2_q50_residual_l333_sd"]].corr().iloc[0, 1]}
        for e in ("V1", "V2"):
            r = examples[f"{e}_q50_residual_l333_sd"]
            item.update({f"{e}_empirical_q10_q90_coverage": examples[f"{e}_covered"].mean(),
                         f"{e}_q50_rmse_l333_sd": np.sqrt(np.mean(r**2)),
                         f"{e}_q50_bias_l333_sd": r.mean(),
                         f"{e}_crossing_fraction": examples[f"{e}_crossing"].mean(),
                         f"{e}_median_interval_width_l333_sd": examples[f"{e}_interval_width_l333_sd"].median()})
        stats.append(item)
    pd.DataFrame(stats).to_csv(output / "qualification.csv", index=False)
    a.seq._write_json_once(output / "receipt.json", {
        "wall_seconds": time.perf_counter() - started, "historical_feedback": lineage,
        "current_budget": 525, "new_reveals": 0, "test_label_access": 0, "development_rows_accessed": 0,
        "source_archive_sha256": a.sha256_file(ARCHIVE),
        "use": "offline qualification only; selection-biased prequential support",
    })
    print(pd.DataFrame(stats).round(4).to_string(index=False), flush=True)


if __name__ == "__main__":
    qualification()
