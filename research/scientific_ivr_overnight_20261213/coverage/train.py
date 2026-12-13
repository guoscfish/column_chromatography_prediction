"""One deterministic fit per sealed L333 intervention. Re-enter to recover completed receipts."""
import csv
import fcntl
import os
from pathlib import Path
from time import perf_counter
from unittest.mock import patch
import numpy as np
from threadpoolctl import threadpool_limits

from research.lmabo_adaptive_acquisition_20261209 import numerical_short_window as short
from .replay import ROOT, SOURCE, SEEDS, archive, require, sha, read, once, stable_hash

GPU = "GPU-ac1a4c81-6e5d-c41e-1394-218af25c9556"
BRIDGE = Path(os.environ["R"]) / "parity" / GPU / "hardware_parity.json"
FORMAL = Path(os.environ["FORMAL"])
TASK = Path(os.environ["SOURCE"])
OUTPUT = ROOT / "training"
MANIFEST = SOURCE / "replay.csv"
orig, hist = archive.orig, archive.hist
cuda = hist.cuda


def inputs():
    require(sha(MANIFEST) == "3834b544a39812ea416a1b914b2af75926903b24a994f5a27a7478005177d267",
            "CPU decisions changed")
    orig.check_inputs()
    hist.v3.verify_frozen_config(read(Path(os.environ["STAGE"]) / "queue_contract.json"))
    _, packages = cuda.legacy_adapter().frozen_inputs()
    require(sha(BRIDGE) == "9a4fdf87f71884f12369a618e13dc85b583b8e9cd1f784468fbc75179b23a09f",
            "bridge changed")
    short.admitted_device(TASK, packages, GPU, BRIDGE)
    bindings = {}
    with MANIFEST.open() as stream:
        for row in csv.DictReader(stream):
            seed, arm = int(row["seed"]), row["arm"]
            path = ROOT / "decisions" / f"seed_{seed}" / f"{arm}.json"
            d = read(path)
            require(sha(path) == row["decision_sha256"] and d["seed"] == seed and d["arm"] == arm
                    and stable_hash(d["batch_ids"]) == row["ordered_batch_sha256"]
                    and d["source"]["source_contract_sha256"] == sha(TASK / "contract.json")
                    and d["source"]["program"]["CONTRACT.md"] == sha(SOURCE / "CONTRACT.md")
                    and d["diagnostic"]["row_changes"] == 32, "invalid frozen B32")
            bindings[seed, arm] = (d, sha(path))
    require(set(bindings) == {(seed, arm) for seed in SEEDS for arm in "SN"}, "incomplete prefix")
    return bindings, packages


def fit_one(ctx, arm, decision, digest):
    seed = ctx.seed
    p = archive.paths(archive.GPFS, seed, 333)
    output = OUTPUT / f"seed_{seed}" / arm
    base = p.scientific
    fit = read(base / "fit_receipt.json")
    source = read(base.parent / "source.json")
    d = decision["source"]
    require(d["start_fit_sha256"] == sha(base / "fit_receipt.json")
            and d["numeric_fit_sha256"] == sha(p.numeric / "fit_receipt.json")
            and d["start_checkpoint_sha256"] == sha(base / "model/best.pt")
            and source["training"] == ctx.training_config(0)
            and d["target_scales"] == source["target_scales"] == ctx.preprocessing["target_scales"]
            and source["context_hash"] == stable_hash(ctx.context_contract), "changed L333 origin")
    labeled, pool = ctx.roles["l0"], ctx.roles["u0"]
    require(stable_hash(ctx.ids(labeled)) == d["ordered_L_sha256"]
            and stable_hash(ctx.ids(pool)) == d["ordered_U_sha256"]
            and ctx.ids(pool[decision["batch"]]) == decision["batch_ids"], "changed ordered support")
    admitted = dict(labeled=labeled, pool=pool, checkpoint=base / "model/best.pt", fit=fit["fit"],
                    origin="Task_D_common_L333", source_receipt_sha256=d["start_fit_sha256"])
    state = hist.v4.PairedTrajectory("purellm_replay", ctx, output / "trajectory", FORMAL / "trajectories",
                                     admitted, 0, dict(outgoing_ids=decision["batch_ids"], source_sha256=digest))
    start = state.directory
    anchor = state.fit_current()
    require(anchor["fit"] == fit["fit"] and all(np.isclose(anchor["validation"][key], val, rtol=0, atol=2e-7)
            for key, val in fit["validation"].items()), "L333 development mismatch")
    choice = state.select(anchor)
    require(choice["outgoing_ids"] == decision["batch_ids"]
            and choice["acquisition_contract"]["audit"]["archived_B32_source_sha256"] == digest, "B32 changed")
    state.reveal_next(choice)
    dest = state.directory
    intent = dict(seed=seed, arm=arm, contract_sha256=sha(OUTPUT/"contract.json"), decision_sha256=digest,
                  selection_sha256=sha(start/"selection_receipt.json"), reveal_sha256=sha(start/"reveal_receipt.json"))
    require(cuda.fit_recovery_status(dest/"model") != "partial", "no automatic retraining of partial fits")
    once(output/"intent.json", intent)
    after = state.fit_current()
    state.verify_fit(after)
    require(after["active_labels"] == 365 and not after["reused_stage_a"] and after["fit"]["member"] == 0
            and after["test_truth_access_count"] == after["fit"]["test_labels_used_for_fit_or_checkpoint_selection"] == 0
            and after["fit"]["train_rows"] == 365 and after["fit"]["validation_rows"] == 416,
            "unqualified L365 fit")
    orig.admission._verify_fit(dest, ctx, stable_hash(ctx.context_contract), state.labeled, state.truth, after)
    once(output/"result.json", dict(**intent, metrics=after["validation"], checkpoint=after["fit"]["checkpoint_sha256"],
         fit_sha256=sha(dest/"fit_receipt.json"), fit_seconds=after["fit_wall_seconds"],
         training_seconds=after["training_timing"]["training_validation_checkpoint_seconds"],
         anchor_seconds=anchor["fit_wall_seconds"]+anchor["diagnostic_wall_seconds"],
         diagnostic_seconds=after["diagnostic_wall_seconds"], selection_seconds=choice["elapsed_seconds"],
         physical_gpu_uuid=GPU, api_requests=0, new_gradient_banks=0, test_truth_access_count=0))
    print("PASS", seed, arm, sha(output / "result.json"), flush=True)


def main():
    require(cuda.bind_cuda_before_runtime(1) == GPU, "wrong physical card")
    lease = FORMAL / "physical_gpu_leases" / GPU
    locks = list(lease.glob("physical-gpu-*.lock"))
    require(locks == [lease/"physical-gpu-1.lock"] and locks[0].is_file(), "lock identity mismatch")
    bindings, packages = inputs()
    print("PASS environment, all decisions and parity", GPU, flush=True)
    OUTPUT.mkdir(exist_ok=True)
    with (OUTPUT/".lane.lock").open("a") as lane, threadpool_limits(2):
        fcntl.flock(lane, fcntl.LOCK_EX | fcntl.LOCK_NB)
        once(OUTPUT/"contract.json", dict(seeds=SEEDS, arms=["S","N"], budget=333, endpoint=365, maximum_fits=10,
             manifest_sha256=sha(MANIFEST), bridge=sha(BRIDGE), gpu=GPU, packages=packages,
             programs={f.name:sha(f) for f in (Path(__file__), Path(hist.v4.__file__), Path(hist.v3.__file__),
                       Path(short.__file__), Path(hist.seq.__file__))}, new_gradient_banks=0, api_requests=0))
        with short.physical_lease(locks[0], GPU):
            start = perf_counter()
            legacy = cuda.legacy_adapter()
            device = legacy.configure_device()
            cuda.verified_cuda_uuid(device, GPU)
            with legacy.cuda_adapter(device), patch.object(cuda, "current_gradient_bank", side_effect=AssertionError):
                for seed in SEEDS:
                    if seed != 157:
                        require((OUTPUT/"pilot.json").is_file(), "missing 157 pilot")
                    ctx = hist.seq.SequentialSeedContext(seed, orig.admission.formal_partition(seed),
                                                        OUTPUT / f"seed_{seed}" / "context", orig.PREREG)
                    for arm in "SN":
                        fit_one(ctx, arm, *bindings[seed, arm])
                    if seed == 157:
                        once(OUTPUT/"pilot.json", {arm:sha(OUTPUT/"seed_157"/arm/"result.json") for arm in "SN"})
                        print("PILOT PASS 157", flush=True)
            print("LEASE_SECONDS", perf_counter()-start, flush=True)


if __name__ == "__main__":
    main()
