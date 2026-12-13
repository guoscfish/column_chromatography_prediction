"""Independent read-only check on EIAS. Emit one aggregate JSON document, no row IDs."""

import argparse
import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from threadpoolctl import threadpool_limits

from . import switch_continue as runner
from .switch_guard import BUDGETS, START, END, SHORT_SHA256, match, require, check_prefix

read, sha = runner.read, runner.sha
checked = runner.integrity.checked_array


def verify(seed, output, archive, task_d, packages, complete):
    short = archive / f"seed_{seed}_complete.json"
    finish = read(short)
    check_prefix(seed, sha(short), finish)
    baseline = archive / f"rounds/N-{seed}/round_05"
    source_digest = sha(baseline / "fit_receipt.json")
    fit = read(baseline / "fit_receipt.json")
    match(finish["curve"][-1], fit_receipt_sha256=source_digest)
    audit = output / "audit" / f"seed_{seed}.json"
    match(read(audit), short_complete_sha256=sha(short), seed=seed, status="PASS")
    contract = output / "contracts" / f"seed_{seed}.json"
    root = output / "continuation" / "rounds" / f"N-{seed}"
    destination = output / "receipts"
    rows = []
    sealed = [index for index in range(START+1, END+1)
              if (destination / f"seed_{seed}_L{BUDGETS[index]}.json").is_file()]
    require(sealed == list(range(START+1, START+len(sealed)+1)), "gaps in the new trajectory")
    require(not complete or len(sealed) == END-START, f"incomplete S3N: {seed}")
    if not sealed:
        return rows
    match(read(contract), seed=seed, source_receipt_sha256=source_digest, budgets=list(BUDGETS[START:]),
          main_fit_cap=END-START, method="current_ivr", prefix_admission_sha256=sha(audit),
          packages=packages, test_truth_access_count=0, api_requests=0)
    source = read(root / "source.json")
    match(source, source_receipt_sha256=source_digest, source_origin="scientific_L429_then_current_ivr_L493",
          target_scales=read(audit)["target_scales"], training=read(audit)["training"])
    previous = root / "round_05"
    row = read(previous / "fit_receipt.json")
    match(row, source_fit_receipt_sha256=source_digest, fit=fit["fit"], reused_stage_a=True)
    labeled, pool, validation = [checked(baseline, fit, name) for name in
                                 ("labeled_indices", "unlabeled_indices", "validation_indices")]
    context = SimpleNamespace(data=runner.original.admission.formal_partition(seed), roles={"validation": validation})
    ids = context.data.sample_id.astype(str).to_numpy()
    require(len(validation) == 416 and len(np.unique(np.r_[labeled, pool, validation])) == 3746, "bad support")
    for index in range(START, sealed[-1]+1):
        path = root / f"round_{index:02d}"
        row = read(path / "fit_receipt.json")
        model = row["fit"]
        match(row, seed=seed, method="current_ivr", round=index, active_labels=BUDGETS[index],
              test_truth_access_count=0, reused_stage_a=index == START,
              labeled_ids_hash=runner.original.stable_hash(ids[labeled].tolist()),
              pool_ids_hash=runner.original.stable_hash(ids[pool].tolist()))
        match(model, checkpoint_sha256=sha(path / "model/best.pt"), initialization_hash=fit["fit"]["initialization_hash"],
              train_rows=len(labeled), validation_rows=416, test_labels_used_for_fit_or_checkpoint_selection=0)
        runner.v3.verify_files(path, row["files"])
        for name, array in (("labeled_indices", labeled), ("unlabeled_indices", pool), ("validation_indices", validation)):
            require(np.array_equal(checked(path, row, name), array), f"changed support: {name}")
        if index > START:
            file = f"seed_{seed}_L{BUDGETS[index]}.json"
            summary = read(destination / file)
            intent = read(output / "intents" / file)
            match(intent, contract_sha256=sha(contract), source_fit_receipt_sha256=sha(previous / "fit_receipt.json"))
            match(summary, **intent, seed=seed, budget=BUDGETS[index], checkpoint_sha256=model["checkpoint_sha256"],
                  fit_receipt_sha256=sha(path / "fit_receipt.json"), selection_sha256=sha(previous / "selection_receipt.json"),
                  reveal_sha256=sha(previous / "reveal_receipt.json"), acquisition=selection["acquisition_contract"]["audit"],
                  labeled_ids_hash=row["labeled_ids_hash"], pool_ids_hash=row["pool_ids_hash"], development=row["validation"],
                  api_requests=0, test_truth_access_count=0, fit_wall_seconds=row["fit_wall_seconds"],
                  selection_wall_seconds=selection["elapsed_seconds"])
            gpu = summary["physical_gpu_uuid"]
            bridge = output.parent / "parity" / gpu / "hardware_parity.json"
            runner.short.admitted_device(task_d, packages, gpu, bridge)
            if gpu != read(task_d / "contract.json")["gpu_uuid"]:
                match(intent, bridge_sha256=sha(bridge))
            rows.append(dict(**summary, b32_replay="PASS", b32_sha256=selection["acquisition_contract"]["selected_ids_ordered_hash"],
                             receipt_sha256=sha(destination / file), training_seconds=model["training_seconds"]))
        if index == sealed[-1]:
            break
        previous = path
        selection = read(path / "selection_receipt.json")
        next_l, next_u = runner.audit_transition(root, source, row, context, labeled, pool)
        bank = np.load(path / "acquisition_artifacts/gradient_bank.npy", allow_pickle=False)
        replay = runner.v4.select_gradient_ivr(bank, labeled, pool)
        require(ids[replay["selected_canonical_indices"]].tolist() == selection["outgoing_ids"], "B32 replay changed")
        for field in ("initial_risk", "final_risk"):
            require(np.isclose(replay["audit"][field], selection["acquisition_contract"]["audit"][field],
                               rtol=1e-10, atol=1e-10), f"IVR replay changed {field}")
        labeled, pool = next_l, next_u
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--complete", action="store_true", help="require all five seeds at L653")
    args = parser.parse_args()
    output = Path(os.environ["R"]) / "switch"
    archive = Path(os.environ["SHORT"]) / "counterfactual_s_origin"
    task = Path(os.environ["SOURCE"])
    _, packages = runner.cuda.legacy_adapter().frozen_inputs()
    with threadpool_limits(2):
        rows = {seed: verify(seed, output, archive, task, packages, args.complete) for seed in SHORT_SHA256}
    count = sum(map(len, rows.values()))
    print(json.dumps(dict(verified_fits=count, expected_fits=25, complete=count == 25, rows=rows),
                     allow_nan=False, sort_keys=True))


if __name__ == "__main__":
    main()
