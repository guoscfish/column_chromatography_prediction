"""Resolve same-set fit audits without a directly attached ordered receipt."""
import csv
import os
from collections import Counter
from .replay import ROOT, SOURCE, MANIFEST, archive, old_origin, read, sha, stable_hash, once
from .design import require


def reason(hit, info):
    path = archive.GPFS/hit["path"]
    if hit["ordered_hash"]:
        require(not hit["same_sorted"], "same order found")
        return "different_order_receipt"
    q = path.parent
    base = q.parent if q.name in {"model","fit"} else q
    p = archive.paths(archive.GPFS,hit["seed"],333)
    original = old_origin(p,hit["arm"]).parent/"round_01/fit_receipt.json"
    require(sha(original)==info["old_fit_sha256"], "original fit changed")
    if (base/"fit_receipt.json").exists():
        require(read(base/"fit_receipt.json")["labeled_ids_hash"]==info["old_L365_sha256"],"mirror order")
        return "mirrored_old_fit"
    ref = read(original)["fit"]
    audit = read(path)
    if audit["initialization_hash"] != ref["initialization_hash"]:
        return "different_initialization"
    if (base/"seed_parity.json").exists():
        proof = read(base/"seed_parity.json")
        require(proof["source"]["fit_receipt_sha256"] == sha(original), "unbound parity")
        return "original_hardware_parity"
    if q.name == "parity_replay":
        proof = read(q.parent/"training_parity.json")
        require(proof["passed"] and proof["state_hash_equal"]
                and proof["scope"]=="One seed-157 current-IVR L365 replay for pilot hardware qualification only"
                and audit["checkpoint_state_hash"]==ref["checkpoint_state_hash"],"unbound pilot")
        return "original_157_parity_replay"
    if (base/"round_receipt.json").exists():
        batch = stable_hash(read(base.parent/"round_00/round_receipt.json")["outgoing_ids"])
    elif (base/"selection.json").exists():
        batch = stable_hash(read(base/"selection.json")["batch"])
    else:
        result = read(base/"result.json")
        batch = result.get("selected_ids_sha256") or result.get("batch") or stable_hash(result["selected_ids"])
    require(batch==info["old_batch_sha256"]!=info["batch_sha256"],"ambiguous order")
    return "original_batch"


def main():
    require(os.environ.get("CUDA_VISIBLE_DEVICES")=="","CPU only")
    with MANIFEST.open() as f:
        info = {(int(r["seed"]),r["arm"]):r for r in csv.DictReader(f)}
    scan = read(ROOT/"dedup.json")
    reasons = [reason(h, info[h["seed"],h["arm"]]) for h in scan["matches"]]
    counts = Counter(reasons)
    require(not scan["counts"]["same_sorted"] and len(reasons)==scan["counts"]["same_set_paths"],
            "check for reusable fits")
    print("PASS",dict(counts),flush=True)
    once(ROOT/"resolved.json",dict(reasons=reasons,summary=counts,eligible=0,
         scan_sha256=sha(ROOT/"dedup.json"),program_sha256=sha(SOURCE/"resolve.py")))


if __name__=="__main__":
    main()
