"""Fit only the sealed ascending permutations with the qualified coverage adapter."""
import fcntl
import os
from pathlib import Path
from time import perf_counter
from unittest.mock import patch
from threadpoolctl import threadpool_limits
from .design import ARMS, SEEDS, require
from .replay import ROOT, OUTPUT, SOURCE, MANIFEST, old, sha, read, once, decisions

GPU = "GPU-8e00723b-d322-e0a4-6409-bfadc77bd4d6"
BRIDGE = Path(os.environ["R"]) / "parity" / GPU / "hardware_parity.json"
cuda, orig, hist, short = old.cuda, old.orig, old.hist, old.short


def inputs():
    orig.check_inputs()
    hist.v3.verify_frozen_config(read(Path(os.environ["STAGE"]) / "queue_contract.json"))
    _, packages = cuda.legacy_adapter().frozen_inputs()
    require(sha(BRIDGE) == "765814af39a51ca9e8c9e8f3217e39f834cf498cd096208465d0c14ffbc588fa",
            "changed parity")
    short.admitted_device(old.TASK, packages, GPU, BRIDGE)
    require(sha(Path(old.__file__))=="2e90c5400b60f78cd63b41c8ee76982b036a99c920af13f5f3187eb6b912d54b",
            "coverage adapter changed")
    bindings = decisions()
    audit = read(ROOT/"dedup.json")
    resolved = read(ROOT/"resolved.json")
    require(sha(MANIFEST) == audit["manifest_sha256"] ==
            "d83fce27742abb96a4da73d5922066de1fc60519d148b06b710bac8eca4addf8"
            and audit["inventory_sha256"]==sha(ROOT/"inventory.txt")
            and not audit["counts"]["same_sorted"] and resolved["eligible"]==0
            and resolved["scan_sha256"]==sha(ROOT/"dedup.json") and resolved["program_sha256"]==sha(SOURCE/"resolve.py")
            and len(resolved["reasons"])==len(audit["matches"])
            and {(h["seed"],h["arm"]) for h in audit["matches"] if h["same_original"]} == set(bindings),
            "unverified duplicate check")
    programs = {f.name:sha(f) for f in (Path(__file__),SOURCE/"design.py",SOURCE/"replay.py",
                SOURCE/"CONTRACT.md",Path(hist.v4.__file__),Path(hist.v3.__file__),
                Path(short.__file__),Path(hist.seq.__file__))}
    contract = dict(seeds=list(SEEDS),arms=list(ARMS),budget=333,endpoint=365,maximum_fits=20,
                    manifest_sha256=sha(MANIFEST), bridge=sha(BRIDGE),gpu=GPU,packages=packages,
                    programs=programs,adapter=sha(Path(old.__file__)),resolution_sha256=sha(ROOT/"resolved.json"),dedup_sha256=sha(ROOT/"dedup.json"),
                    new_gradient_banks=0,api_requests=0)
    return bindings, contract


def run(bindings):
    # Scoped changes affect only this process. The archived adapter and outputs remain immutable.
    with patch.multiple(old, OUTPUT=OUTPUT, GPU=GPU), patch.object(cuda, "current_gradient_bank",
                                                           side_effect=AssertionError):
        for seed in SEEDS:
            if seed != 157:
                require((OUTPUT/"pilot.json").is_file(),"no pilot")
            ctx = hist.seq.SequentialSeedContext(seed, orig.admission.formal_partition(seed),
                    OUTPUT/f"seed_{seed}"/"context", orig.PREREG)
            for arm in ARMS:
                d,digest = bindings[seed,arm]
                old.fit_one(ctx, arm, d, digest)
                dest = OUTPUT/f"seed_{seed}"/arm/"trajectory/round_01"
                row = read(dest/"fit_receipt.json")
                require(row["fit"]["train_ids_hash"] == d["set_L365_sha256"]
                        and row["labeled_ids_hash"] == d["new_L365_sha256"] != d["old_L365_sha256"]
                        and row["pool_ids_hash"] == d["U2965_sha256"]
                        and read(dest/"model/training_progress.json")["training_seed"] == ctx.training_config(0)["seed"],
                        "wrong L365 input order or training RNG")
            if seed==157:
                once(OUTPUT/"pilot.json",{arm:sha(OUTPUT/"seed_157"/arm/"result.json") for arm in ARMS})
                print("PILOT PASS 157",flush=True)


def main():
    require(cuda.bind_cuda_before_runtime(0)==GPU,"wrong physical card")
    lease = old.FORMAL/"physical_gpu_leases"/GPU
    lock = lease/"physical-gpu-0.lock"
    require(lock.is_file() and list(lease.glob("physical-gpu-*.lock"))==[lock],"wrong lock")
    bindings, contract = inputs()
    print("PASS sealed orders, duplicate check and five-seed parity",GPU,flush=True)
    OUTPUT.mkdir(exist_ok=True)
    with (OUTPUT/".lane.lock").open("a") as lane, threadpool_limits(2):
        fcntl.flock(lane, fcntl.LOCK_EX | fcntl.LOCK_NB)
        once(OUTPUT/"contract.json",contract)
        with short.physical_lease(lock,GPU):
            start = perf_counter()
            legacy = cuda.legacy_adapter()
            device = legacy.configure_device()
            cuda.verified_cuda_uuid(device, GPU)
            with legacy.cuda_adapter(device):
                run(bindings)
            print("LEASE_SECONDS",perf_counter()-start,flush=True)


if __name__=="__main__":
    main()
