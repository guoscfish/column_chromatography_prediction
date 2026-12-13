"""Run with CUDA hidden. Freeze all B32 permutations before fitting any model."""
import csv
import io
import json
import os
from collections import Counter
from pathlib import Path
from time import perf_counter
from src.qgeognn_al.active_learning_v2.protocol import ids_hash
from research.scientific_ivr_overnight_20261213.coverage import train as old
from .design import SEEDS, ARMS, reorder, require

archive = old.archive
read, sha, once, stable_hash = old.read, old.sha, old.once, old.stable_hash
SOURCE = Path(__file__).resolve().parent
ROOT = archive.GPFS / "scientific_ivr_generalization_20261213/order"
MANIFEST = ROOT / "replay.csv"
OUTPUT = ROOT / "training"


def old_origin(p, arm):
    if arm in ("S","N"):
        return p.scientific if arm == "S" else p.numeric
    return old.OUTPUT / f"seed_{p.seed}" / arm[0] / "trajectory/round_00"


def derive(seed, previous):
    p = archive.paths(archive.GPFS, seed, 333)
    split = archive.orig.admission.formal_partition(seed)
    ids = split.sample_id.astype(str).to_numpy()
    l0,u0,valid = (split.loc[split.role.eq(r),"canonical_index"].to_numpy(int)
                   for r in ("l0","u0","validation"))
    labeled, pool = ids[l0].tolist(), ids[u0].tolist()
    anchor = read(p.scientific/"fit_receipt.json")
    require(sha(p.scientific/"model/best.pt") == anchor["fit"]["checkpoint_sha256"], "checkpoint mismatch")
    seen = set()
    for arm in ARMS:
        key = arm[0]
        path = old.ROOT/"decisions"/f"seed_{seed}"/f"{key}.json"
        saved = read(path)
        require(sha(path) == previous[seed,key]["decision_sha256"] and saved["seed"] == seed
                and saved["arm"] == key, "coverage decision changed")
        src = saved["source"]
        require(src["source_contract_sha256"] == sha(p.task/"contract.json")
                and src["ordered_L_sha256"] == stable_hash(labeled)
                and src["ordered_U_sha256"] == stable_hash(pool)
                and src["start_fit_sha256"] == sha(p.scientific/"fit_receipt.json")
                and src["numeric_fit_sha256"] == sha(p.numeric/"fit_receipt.json")
                and src["scientific_selection_sha256"] == sha(p.scientific/"selection_receipt.json")
                and src["numeric_selection_sha256"] == sha(p.numeric/"selection_receipt.json")
                and src["start_checkpoint_sha256"] == anchor["fit"]["checkpoint_sha256"], "detached L333")
        positions = saved["batch"] if arm != key else saved["original_batches"][key]
        batch, chosen, next_l, next_u, moved = reorder(positions, labeled, pool)
        require(tuple(batch) not in seen and moved, "duplicate intervention")
        seen.add(tuple(batch))
        start = old_origin(p, arm)
        method = ("purellm_replay" if arm != key else
                  archive.hist.METHOD if key == "S" else "current_ivr")
        fit, sel, l1, u1 = archive.source_node(start, seed, 0, method, ids, valid, l0, u0)
        require(fit["fit"] == anchor["fit"] and sel["outgoing_ids"] == [pool[j] for j in positions]
                and ids[l1].tolist() == labeled+sel["outgoing_ids"] and ids[u1].tolist() == next_u,
                "original first batch cannot be reproduced")
        if arm != key:
            require(sel["acquisition_contract"]["audit"]["archived_B32_source_sha256"] == sha(path),
                    "detached coverage fit")
        old_fit = start.parent/"round_01/fit_receipt.json"
        before = read(old_fit)
        require(before["labeled_ids_hash"] == stable_hash(ids[l1].tolist())
                and before["fit"]["train_ids_hash"] == ids_hash(next_l)
                and before["fit"]["member"] == 0 and before["pool_ids_hash"] == stable_hash(next_u)
                and before["fit"]["initialization_hash"] == anchor["fit"]["initialization_hash"],
                "not the paired member-0 fit")
        info = dict(seed=seed,arm=arm,moved=moved,old_batch_sha256=stable_hash(sel["outgoing_ids"]),
                    batch_sha256=stable_hash(chosen),set_L365_sha256=ids_hash(next_l),
                    old_L365_sha256=before["labeled_ids_hash"],new_L365_sha256=stable_hash(next_l),
                    U2965_sha256=stable_hash(next_u),old_fit_sha256=sha(old_fit))
        decision = dict(**info,source=src,positions_before=positions,batch=batch,batch_ids=chosen,
                        original_selection_sha256=sha(start/"selection_receipt.json"),
                        coverage_sha256=sha(path),protocol_sha256=sha(SOURCE/"CONTRACT.md"))
        yield info, decision


def decisions(freeze=False):
    require(tuple(archive.SEEDS) == SEEDS and
            sha(old.MANIFEST) == "3834b544a39812ea416a1b914b2af75926903b24a994f5a27a7478005177d267",
            "coverage manifest changed")
    with old.MANIFEST.open() as stream:
        previous = {(int(r["seed"]),r["arm"]):r for r in csv.DictReader(stream)}
    bindings = {}
    rows = []
    for seed in SEEDS:
        for info, d in derive(seed, previous):
            arm = d["arm"]
            path = ROOT/"decisions"/f"seed_{seed}"/f"{arm}.json"
            if freeze:
                once(path, d)
            require(read(path) == d, "decision drift")
            bindings[seed,arm] = d, sha(path)
            rows.append(dict(**info,decision_sha256=sha(path)))
    require(len(bindings)==len(rows)==20 and len({r["set_L365_sha256"] for r in rows})==20,
            "unexpected number of distinct fits")
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=list(rows[0]),lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    if freeze and not MANIFEST.exists():
        with MANIFEST.open("x") as handle:
            handle.write(buf.getvalue())
    require(MANIFEST.read_text() == buf.getvalue(), "manifest drift")
    return bindings


def duplicates(bindings):
    by_set = {d["set_L365_sha256"]:d for d,_ in bindings.values()}
    hits = []
    counts = Counter()
    index = ROOT/"inventory.txt"
    for name in index.read_text().splitlines():
        path = archive.GPFS/name
        row = read(path)
        audit = path.name=="fit_audit.json"
        fit = row if audit else row.get("fit",{})
        counts[path.name] += 1
        if fit.get("train_rows")!=365:
            continue
        counts["L365_"+path.name] += 1
        d = by_set.get(fit.get("train_ids_hash"))
        if d is None:
            continue
        receipt = path.parent.parent/"fit_receipt.json" if audit else path
        expected = read(receipt) if receipt.is_file() else {}
        order = expected.get("labeled_ids_hash")
        hits.append(dict(path=name,seed=d["seed"],arm=d["arm"],ordered_hash=order,
                         same_original=order==d["old_L365_sha256"],same_sorted=order==d["new_L365_sha256"]))
    counts.update(same_set_paths=len(hits), same_sorted=sum(h["same_sorted"] for h in hits),
                  unknown_order=sum(h["ordered_hash"] is None for h in hits))
    print("Inventory",dict(counts),flush=True)
    audit = dict(counts=counts,matches=hits,inventory_sha256=sha(index),manifest_sha256=sha(MANIFEST))
    once(ROOT/"dedup.json",audit)
    require(not counts["same_sorted"] and
            {(h["seed"],h["arm"]) for h in hits if h["same_original"]} == set(bindings),
            "check missing original or possible reusable fit")


def main():
    require(os.environ.get("CUDA_VISIBLE_DEVICES")=="","CPU only")
    old.orig.check_inputs()
    start = perf_counter()
    bindings = decisions(True)
    print("SEALED",sha(MANIFEST),flush=True)
    duplicates(bindings)
    from .resolve import main as resolve
    resolve()
    print(json.dumps(dict(elapsed=perf_counter()-start,decisions=len(bindings),api=0,new_banks=0,fits=0)))


if __name__ == "__main__":
    main()
