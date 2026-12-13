"""Replay the original L333 bank on CPU and seal two new, label-free B32 designs."""
from pathlib import Path
from types import SimpleNamespace
from time import perf_counter
import csv
import json
import os
import sys

import numpy as np
from threadpoolctl import threadpool_limits

from research.scientific_ivr_complementarity_20261212 import revision_replay as archive
from src.qgeognn_al.data import condition_matrix, minmax_transform
from . import design
from .design import require

NAME = "scientific_ivr_overnight_20261213"
ROOT = archive.GPFS / NAME / "coverage"
SOURCE = Path(__file__).resolve().parent
SEEDS = archive.SEEDS
sha, read, once = archive.sha, archive.read, archive.once
stable_hash = archive.orig.stable_hash


def values(frame, labeled, pool):
    # build_model_data multiplies in Python float then casts the product to float32.
    outer = frame.iloc[np.r_[labeled, pool]]
    x = condition_matrix(outer)
    x[:, 7] = (outer["Density g/ml"] * outer["V/ul"]).to_numpy(dtype=np.float32)
    x[:, :6] = minmax_transform(x[:, :6], dict(min=x[:, :6].min(0), max=x[:, :6].max(0)))
    require(np.isfinite(x).all() and not outer.canonical_smiles.isna().any(), "invalid model covariates")
    keys = [tuple(map(float, row)) for row in x]
    molecules = outer.canonical_smiles.astype(str).tolist()
    seen = set(zip(molecules[:333], keys[:333], strict=True))
    return molecules[333:], keys[333:], seen


def frozen(seed, frame):
    p = archive.paths(archive.GPFS, seed, 333)
    part = archive.orig.admission.formal_partition(seed)
    ids = part.sample_id.astype(str).to_numpy()
    require(np.array_equal(ids, frame.sample_id.astype(str).to_numpy()), "source rows changed")
    labeled, pool, val = [part.loc[part.role.eq(k), "canonical_index"].to_numpy(int)
                          for k in ("l0", "u0", "validation")]
    require((len(labeled), len(pool), len(val)) == (333, 2997, 416), "invalid split")
    sfit, ssel, *_ = archive.source_node(p.scientific, seed, 0, archive.hist.METHOD, ids, val, labeled, pool)
    nfit, nsel, *_ = archive.source_node(p.numeric, seed, 0, "current_ivr", ids, val, labeled, pool)
    require(sfit["fit"] == nfit["fit"], "unpaired S/N anchor")
    source = read(p.scientific.parent / "source.json")
    nsource = read(p.numeric.parent / "source.json")
    require(all(source[key] == nsource[key] for key in ("training", "context_hash", "target_scales"))
            and source["target_scales"] == sfit["fit"]["input"]["endpoint_scales"], "training context drift")
    proposal = read(p.scientific / "proposal_receipt.json")
    require(proposal["valid"] and proposal["canonical_ids"] == ssel["outgoing_ids"], "S differs from approved B32")
    context = SimpleNamespace(ids=lambda idx: ids[idx].tolist(), preprocessing={"target_scales": source["target_scales"]})
    state = SimpleNamespace(context=context, labeled=labeled, pool=pool)
    bank, bank_receipt, gain_n = archive.bank_from_archive(p, state, sfit, nsel)
    batches = {arm: archive.hist.v3.b32_positions(selection["outgoing_ids"], ids[pool].tolist()).tolist()
               for arm, selection in (("S", ssel), ("N", nsel))}
    original = archive.hist.v4.select_gradient_ivr(bank, labeled, pool)
    require(original["selected_candidate_positions"] == batches["N"], "historical N failed greedy replay")
    provenance = dict(start_checkpoint_sha256=sfit["fit"]["checkpoint_sha256"],
                      ordered_L_sha256=sfit["labeled_ids_hash"], ordered_U_sha256=sfit["pool_ids_hash"],
                      start_fit_sha256=sha(p.scientific / "fit_receipt.json"), numeric_fit_sha256=sha(p.numeric / "fit_receipt.json"),
                      scientific_selection_sha256=sha(p.scientific / "selection_receipt.json"),
                      numeric_selection_sha256=sha(p.numeric / "selection_receipt.json"),
                      bank_receipt_sha256=bank_receipt, source_contract_sha256=sha(p.task / "contract.json"),
                      target_scales=source["target_scales"], program={f.name: sha(f) for f in
                      (Path(__file__), Path(design.__file__), Path(archive.__file__), Path(archive.revision.__file__),
                       SOURCE / "CONTRACT.md")})
    return labeled, pool, ids[pool], bank, batches, gain_n, provenance


def replay(seed, frame):
    labeled, pool, ids, bank, batches, expected_gain, source = frozen(seed, frame)
    molecules, conditions, seen = values(frame, labeled, pool)
    keys = list(zip(molecules, conditions, strict=True))
    union = set(batches["S"] + batches["N"])
    allowed = {arm: design.candidates(batch, batches.values(), molecules, conditions) for arm, batch in batches.items()}
    support = sorted(union.union(*allowed.values()))
    gain = archive.BatchEvaluator(bank, 333, support)
    require(np.isclose(gain(batches["N"]), expected_gain, atol=1e-10, rtol=1e-9), "historical IVR gain drift")
    records = {}
    for arm, template in batches.items():
        batch, trace = design.choose(template, batches.values(), molecules, conditions, gain)
        new_keys = {keys[i] for i in batch}
        require(len(new_keys) == 32 and new_keys.isdisjoint(keys[i] for i in union), "input reused")
        ref = archive.hist.v4.select_gradient_ivr(bank, labeled, pool, selected_candidate_positions=batch)["audit"]
        delta = abs(gain(batch) - (ref["initial_risk"] - ref["final_risk"]))
        require(delta < 1e-9 and abs(trace[-1]["gain"] - gain(batch)) < 1e-10, "independent IVR score drift")
        compact = dict(seed=seed, arm=arm, molecules=len({molecules[i] for i in batch}),
                       available_rows=len(allowed[arm]), available_keys=len({keys[i] for i in allowed[arm]}),
                       row_changes=len(set(batch)-union), distinct_inputs=len(new_keys),
                       prior_l333_inputs=len(new_keys & seen), changed_eluent=sum(
                           conditions[a][:6] != conditions[b][:6] for a, b in zip(template, batch, strict=True)),
                       changed_solvent=sum(conditions[a][6] != conditions[b][6] for a, b in zip(template, batch, strict=True)),
                       changed_mass=sum(conditions[a][7] != conditions[b][7] for a, b in zip(template, batch, strict=True)),
                       changed_volume=sum(conditions[a][8] != conditions[b][8] for a, b in zip(template, batch, strict=True)),
                       gain_before=gain(template), gain_after=gain(batch), gain_delta=gain(batch)-gain(template),
                       gain_replay_error=delta, evaluated_batches=sum(t["candidates"] for t in trace),
                       ordered_batch_sha256=stable_hash(ids[batch].tolist()), bank_receipt_sha256=source["bank_receipt_sha256"])
        records[arm] = dict(seed=seed, budget=333, arm=arm, source=source, original_batches=batches, batch=batch,
                            batch_ids=ids[batch].tolist(), greedy_trace=trace, diagnostic=compact,
                            api_requests=0, test_truth_access_count=0, new_gradient_banks=0, new_fits=0)
    shared = len(set(records["S"]["batch"]) & set(records["N"]["batch"]))
    output = []
    for arm, record in records.items():
        path = ROOT / "decisions" / f"seed_{seed}" / f"{arm}.json"
        once(path, record)
        output.append(dict(**record["diagnostic"], common_rows_after=shared, decision_sha256=sha(path)))
    return output


def main():
    require(os.environ.get("CUDA_VISIBLE_DEVICES") == "", "CPU only")
    archive.orig.check_inputs()
    start = perf_counter()
    frame = archive.hist.seq.load_features()
    writer = None
    with threadpool_limits(2):
        for seed in SEEDS:
            rows = replay(seed, frame)
            if writer is None:
                writer = csv.DictWriter(sys.stdout, fieldnames=list(rows[0]), lineterminator="\n")
                writer.writeheader()
            writer.writerows(rows)
            sys.stdout.flush()
            print(f"seed {seed} PASS", file=sys.stderr, flush=True)
    print(json.dumps(dict(elapsed_seconds=perf_counter()-start, new_banks=0, api=0, fits=0, gpu=0,
                          candidate_labels=0, dev_labels=0, test_labels=0), sort_keys=True), file=sys.stderr)


if __name__ == "__main__":
    main()
