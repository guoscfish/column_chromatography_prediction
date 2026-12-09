"""Two same-state CPU full-retrain pairs from the sealed layer-wise B32 screen."""
import argparse
from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch

from src.qgeognn_al.active_learning_v2.protocol import stable_hash
from src.qgeognn_al.evaluation.point import point_metrics

from . import gpu_screen as g
from . import offline_adam as a

HERE = Path(__file__).resolve().parent
SCREEN = HERE / "results/layerwise_full"
BUDGETS = (333, 525)
METHODS = ("all", "head")


def prepare(args, context):
    record_path = SCREEN / "receipt.json"
    record = a.seq._json(record_path)
    qualification = a.seq._json(SCREEN / "qualification.json")
    if (record["seed"] != 157 or not record["full_pool"] or record["label_reads"]
            or qualification["layerwise_receipt_sha256"] != a.sha256_file(record_path)):
        raise ValueError("Layerwise screen is not sealed and qualified")
    paths = [args.early / "rounds/fixed_chemical32-157/round_00",
             args.late / "trajectories_a100/rounds/gradient_ivr32-157/round_06"]
    cases = {}
    for budget, source in zip(BUDGETS, paths):
        source_receipt = a.seq._json(source / "fit_receipt.json")
        checkpoint = source / "model/best.pt"
        arrays = {}
        for name in ("labeled_indices.npy", "unlabeled_indices.npy"):
            path = source / name
            if a.sha256_file(path) != source_receipt["files"][name]:
                raise ValueError("Source L/U hash changed")
            arrays[name] = np.load(path, allow_pickle=False)
        labeled, pool = arrays["labeled_indices.npy"], arrays["unlabeled_indices.npy"]
        csv = SCREEN / f"L{budget}_B32.csv"
        if a.sha256_file(csv) != record["files"][csv.name]:
            raise ValueError(f"Layerwise B32 artifact changed at {budget}")
        design = pd.read_csv(csv, dtype={"sample_id": str})
        if (len(labeled) != budget or not np.array_equal(np.sort(np.r_[labeled, pool]), np.sort(context.outer))
                or a.sha256_file(checkpoint) != source_receipt["fit"]["checkpoint_sha256"]
                or stable_hash(context.ids(labeled)) != source_receipt["labeled_ids_hash"]
                or stable_hash(context.ids(pool)) != source_receipt["pool_ids_hash"]):
            raise ValueError(f"Source receipt or row split mismatch at {budget}")
        menu = {}
        for method in METHODS:
            ordered = design.loc[design.module.eq(method)].sort_values("rank")
            ids = ordered.sample_id.tolist()
            positions = g.pilot.cuda_locations(ids, context.ids(pool))
            if pool[positions].tolist() != ordered.canonical_index.tolist():
                raise ValueError("Layerwise picked rows do not map to the sealed canonical order")
            menu[method] = {"ids": ids, "canonical_indices": pool[positions].tolist(), "ids_sha256": stable_hash(ids)}
        cases[budget] = (labeled, pool, menu, source_receipt)
    a.seq._write_json_once(args.output / "sealed_pair_menu.json", {
        "purpose": "Layer-wise CPU mechanism; two methods, matched cold starts, seed 157",
        "training_config": context.training_config(), "max_new_full_fits": 4, "test_label_budget": 0,
        "screen_sha256": a.sha256_file(record_path),
        "cases": {budget: {"source": case[3]["fit"]["checkpoint_sha256"], "methods": case[2]}
                  for budget, case in cases.items()},
    })
    return cases


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("early", "late", "output"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    args = parser.parse_args()
    started = time.perf_counter()
    torch.use_deterministic_algorithms(True)
    a.check_inputs()
    context = a.seq.SequentialSeedContext(157, a.seq._partition(157), args.output / "context", a.PREREG)
    prep = prepare(args, context)
    menu_path = args.output / "sealed_pair_menu.json"
    rows = []
    for budget, (labeled, _, menu, origin) in prep.items():
        for arm, choice in menu.items():
            out = args.output / f"L{budget}/{arm}"
            out.mkdir(parents=True, exist_ok=True)
            store, known = g.historical_labeled_truth(context, labeled)
            store.freeze_acquisitions(choice["ids"])
            revealed = store.reveal(choice["ids"], "after_acquisition_fit")
            digest = a.sha256_file(menu_path)
            a.seq._write_json_once(out / "reveal_receipt.json", {
                "sealed_menu_sha256": digest, "selected_ids_ordered_sha256": choice["ids_sha256"],
                "label_access": store.audit[-1], "test_truth_access_count": 0,
            })
            train = np.r_[labeled, choice["canonical_indices"]]
            print(f"CPU_FULL_REFIT_START L{budget} method={arm}", flush=True)
            fit = g.fit_context(context, out / "model", train, np.vstack((known, revealed)),
                                f"cpu_layerwise_{arm}", (budget + 32 - 333) // 32)
            if fit["initialization_hash"] != origin["fit"]["initialization_hash"]:
                raise RuntimeError("CPU pair does not match the original initialization")
            model = a.load_model(out / "model/best.pt", fit["checkpoint_state_hash"])
            prediction, indices = a.runner.predict_outputs(model, context.atom, context.angle, context.roles["validation"])
            if not np.array_equal(indices, context.roles["validation"]):
                raise RuntimeError("Invalid development prediction order")
            np.save(out / "validation_predictions.npy", prediction, allow_pickle=False)
            result = {"seed": 157, "source_budget": budget, "end_budget": budget + 32,
                      "method": arm, "device": "cpu", "checkpoint_sha256": fit["checkpoint_sha256"],
                      "training_wall_seconds": fit["training_seconds"], "epoch_count": fit["epochs_run"],
                      "peak_gpu_bytes": 0, "test_labels_accessed": 0,
                      "prediction_sha256": a.sha256_file(out / "validation_predictions.npy"),
                      **point_metrics(context.validation_truth, prediction, context.preprocessing["target_scales"])}
            a.seq._write_json_once(out / "result.json", result)
            rows.append(result)
            pd.DataFrame(rows).to_csv(args.output / "matches.csv", index=False)
            print(f"CPU_FULL_REFIT_DONE L{budget} method={arm} NRMSE={result['combined_normalized_rmse']}", flush=True)
    a.seq._write_json_once(args.output / "complete.json", {
        "new_full_fits": len(rows), "wall_seconds": time.perf_counter() - started,
        "new_gpu_fits": 0, "sealed_menu_sha256": a.sha256_file(menu_path), "test_truth_access_count": 0,
    })


if __name__ == "__main__":
    main()
