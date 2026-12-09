"""One-pilot scale calibration for archived static updates with four held-out seeds."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import kendalltau, spearmanr

from research.model_misspecification_scientific_al_20261207.scripts import common_state_proxy, linearization_pilot

from .batch_reoptimization_audit import l525, split_rows
from . import offline_adam as a

OUTPUT = Path(__file__).resolve().parent / "results/linear_update_shrinkage"
SOURCE = a.EVIDENCE / "linearization_dev_updates.csv.gz"
PILOT = 157


def data_blocks(rows, key):
    return rows[[f"V1_{key}_ml", f"V2_{key}_ml"]].to_numpy()


def late_transfer(root, alpha):
    rows, details = [], []
    features = a.seq.load_features(a.seq.SOURCE_DATA)
    for seed in (887, 2357, 6101, 12203):
        partition, validation = linearization_pilot.split(seed, features)
        sample_ids, roles = split_rows(seed)
        bank, labeled, pool, binding, _, _ = l525(root, seed, sample_ids, roles)
        path = root / "trajectories_a100/rounds" / f"gradient_ivr32-{seed}"
        before, after, old, new, _, ids, positions = linearization_pilot.sealed_local_transition(
            path / "round_06", path / "round_07", features,
        )
        if binding["checkpoint_sha256"] != before["fit"]["checkpoint_sha256"]:
            raise RuntimeError("L525 source bank differs from the archived checkpoint")
        dev = linearization_pilot.verified_dev(a.EVIDENCE / f"dev_jacobians/ivr_l525/seed_{seed}.npz",
                                               binding["checkpoint_sha256"])
        context = a.seq.SequentialSeedContext(seed, partition, OUTPUT / "contexts" / str(seed), a.PREREG)
        model = a.load_model(path / "round_06/model/best.pt", binding["checkpoint_state_hash"])
        prior, order = a.runner.predict_outputs(model, context.atom, context.angle, positions)
        if not np.array_equal(order, positions) or not np.array_equal(dev["indices"], validation):
            raise RuntimeError("L525 posterior mechanism row order changed")
        store = context.new_method_store()
        store.freeze_acquisitions(ids)
        truth_batch = store.reveal(ids, "after_acquisition_fit")
        scale = dev["scales"]
        residual = (truth_batch - prior[:, a.Q50]) / scale
        index = {int(i): p for p, i in enumerate(pool)}
        picks = [index[int(i)] for i in positions]
        initial, gain, update = common_state_proxy.batch_update(
            common_state_proxy.posterior(bank, len(labeled)), bank[len(labeled) + np.asarray(picks)],
            dev["gradient"], residual,
        )
        start, outcome = (checkpoint["validation_predictions"][:, a.Q50] for checkpoint in (old, new))
        for label, estimate in (("zero", start), ("static", start + scale * update),
                                ("pilot_shrunk", start + alpha * scale * update)):
            rows.append({"seed": seed, "model": label, "source_budget": 525,
                         **a.score(start, outcome, estimate, context.validation_truth, scale)})
        details.append({"seed": seed, "gain": gain, "risk": initial,
                        "source_checkpoint": binding["checkpoint_sha256"], "bank": binding["bank_sha256"],
                        "outcome_checkpoint": after["fit"]["checkpoint_sha256"]})
    data = pd.DataFrame(rows)
    data.to_csv(OUTPUT / "late_transfer.csv", index=False)
    a.seq._write_json_once(OUTPUT / "late_transfer_binding.json", {
        "cases": details, "coefficients_fitted_at_L333_only": alpha.tolist(), "online_use": False,
        "new_fits": 0, "new_labels": 0,
    })
    print(data[["seed", "model", "update_error", "zero_error"]].round(5).to_string(index=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--l525-extract", type=Path)
    args = parser.parse_args()
    output = OUTPUT
    output.mkdir(parents=True, exist_ok=True)
    data = pd.read_csv(SOURCE)
    data = data.loc[data.study.eq("Numerical V4") & data.budget.eq(333) & data.arm.isin(a.ARMS)]
    pilot = data.loc[data.seed.eq(PILOT)]
    base = data_blocks(pilot, "baseline")
    fixed_update = data_blocks(pilot, "linear") - base
    true_update = data_blocks(pilot, "full") - base
    alpha = np.clip((fixed_update * true_update).sum(axis=0) / (fixed_update**2).sum(axis=0), 0, 1)
    results = []
    for (seed, tag), frame in data.loc[~data.seed.eq(PILOT)].groupby(["seed", "arm"]):
        context = a.seq._json(output.parent / f"adam/seed_{seed}/context/context.json")
        scale = np.array([context["contract"]["preprocessing"]["target_scales"][e] for e in ("V1", "V2")])
        start = data_blocks(frame, "baseline")
        estimate = data_blocks(frame, "linear")
        end = data_blocks(frame, "full")
        truth = data_blocks(frame, "truth")
        for label, pred in (("zero", start), ("static", estimate), ("pilot_shrunk", start + alpha * (estimate - start))):
            result = {"seed": seed, "arm": tag, "model": label,
                      **a.score(start, end, pred, truth, scale)}
            results.append(result)
    result = pd.DataFrame(results)
    result.to_csv(output / "paired_updates.csv", index=False)
    rank = []
    for (seed, method), cells in result.groupby(["seed", "model"]):
        prediction = cells.estimated_gain.to_numpy()
        outcome = cells.cold_gain.to_numpy()
        if np.ptp(prediction) > 0:
            rank.append({"seed": seed, "method": method,
                         "spearman": spearmanr(prediction, outcome).statistic,
                         "kendall": kendalltau(prediction, outcome).statistic,
                         "regret_nrmse": outcome.max() - outcome[np.argmax(prediction)]})
    pd.DataFrame(rank).to_csv(output / "paired_rank.csv", index=False)
    a.seq._write_json_once(output / "receipt.json", {
        "source_sha256": a.sha256_file(SOURCE), "calibration_seed": PILOT,
        "estimated_scale_by_endpoint": dict(zip(("V1", "V2"), alpha.tolist())),
        "calibration_batch_count": pilot.arm.nunique(), "held_out_seeds": sorted(result.seed.unique().tolist()),
        "new_full_fits": 0, "current_U_access": 0, "test_truth_access": 0,
        "online_use": False,
    })
    result["lower_error_than_zero"] = result.update_error < result.zero_error
    print(result.groupby("model").agg(
        median_update_error=("update_error", "median"), improved=("lower_error_than_zero", "sum")).round(4))
    print("Calibration scale", alpha)
    if args.l525_extract is not None:
        late_transfer(args.l525_extract, alpha)


if __name__ == "__main__":
    main()
