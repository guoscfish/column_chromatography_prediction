"""Freeze 15 common-state forks and blind X-only decisions. No trainer is called."""
from pathlib import Path
from time import perf_counter
import os
from collections import defaultdict
import json
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from research.scientific_ivr_complementarity_20261212 import revision_replay as r
from research.lmabo_adaptive_acquisition_20261209 import numerical_short_window as short
from src.qgeognn_al.resources import SOURCE_DATA
import design

G, hist, orig, check, sha, once, read = r.GPFS, r.hist, r.orig, r.check, r.sha, r.once, r.read
stable = orig.stable_hash
HERE = Path(__file__).resolve().parent
FORMAL = Path(os.environ["FORMAL"])
GPU = "GPU-8e00723b-d322-e0a4-6409-bfadc77bd4d6"
BRIDGE = Path(os.environ["R"])/"parity"/GPU/"hardware_parity.json"
BUDGETS = [333,429,525]
SEEDS = [157,887,2357,6101,12203]
ARMS = ["I","E","C"]


def program():
    return {name:sha(HERE/name) for name in ("CONTRACT.md","design.py","replay.py")}


def environment():
    orig.check_inputs()
    hist.v3.verify_frozen_config(read(Path(os.environ["STAGE"])/"queue_contract.json"))
    _, packages = hist.cuda.legacy_adapter().frozen_inputs()
    check(sha(BRIDGE)=="765814af39a51ca9e8c9e8f3217e39f834cf498cd096208465d0c14ffbc588fa",
          "GPU bridge differs")
    short.admitted_device(Path(os.environ["SOURCE"]),packages,GPU,BRIDGE)
    return packages


def public_features():
    frame = pd.read_csv(SOURCE_DATA, usecols=["sample_id","canonical_smiles","PE/EA"], dtype={"sample_id":str})
    ratio = frame["PE/EA"].str.split("/", expand=True).astype(float)
    check(ratio.shape==(4163,2) and ratio.ge(0).all().all() and ratio.sum(axis=1).gt(0).all(), "invalid EA")
    frame["x"] = ratio[1]/ratio.sum(axis=1)
    return frame


def directory(seed, budget):
    return HERE/"decisions"/f"L{budget}"/f"seed_{seed}"


def decide(frame, seed, budget):
    p = r.paths(G, seed, budget)
    state, fit, s, n = r.qualify(p)
    ordered = np.r_[state.labeled,state.pool]
    x = frame.iloc[ordered]
    ids = x.sample_id.tolist()
    mol = x.canonical_smiles.to_numpy()
    ea = x.x.to_numpy()
    check(ids==state.context.ids(ordered) and len(ids)==3330 and len(state.labeled)==budget,
          "ordered support mismatch")
    check(list(mol)==orig.admission.formal_partition(seed).iloc[ordered].canonical_smiles.tolist(),
          "molecule mismatch")
    source = dict(ordered_L=fit["labeled_ids_hash"],ordered_U=fit["pool_ids_hash"],
                  checkpoint=fit["fit"]["checkpoint_sha256"],fit_sha=sha(p.scientific/"fit_receipt.json"),
                  source_sha=sha(p.scientific.parent/"source.json"),numeric_sha=sha(p.numeric/"fit_receipt.json"),
                  features=stable([ids,mol.tolist(),ea.tolist()]),contract=program())
    choices={}
    # Both the registered hash tie-break and the order-only diagnostic see no comparator decisions.
    for by_order in (False,True):
        for arm in ARMS:
            slots = mol[budget:][choices[by_order,"I"]["batch"]] if arm=="C" else None
            choices[by_order,arm]=design.select(ids,mol,ea,budget,seed,arm,slots=slots,by_order=by_order)
    bound=[]
    for arm in ARMS:
        z = choices[False,arm]
        alt = choices[True,arm]
        indices = budget+np.asarray(z["batch"])
        new_ids = [ids[i] for i in indices]
        batch = set(new_ids)
        selected = mol[indices]
        old = set(mol[:budget])
        controls = {"S":s["outgoing_ids"], "N":n["outgoing_ids"]}
        summary = dict(seed=seed,budget=budget,arm=arm,ell=z["ell"],initial=z["initial"],final=z["final"],
            gain=z["initial"]-z["final"],source_checkpoint=source["checkpoint"],
            L=source["ordered_L"],U=source["ordered_U"],batch=stable(new_ids),
            ordered_next_L=stable(ids[:budget]+new_ids),
            ordered_next_U=stable([key for key in ids[budget:] if key not in batch]),
            unique_molecules=len(set(selected)),unseen_molecules=len(set(selected)-old),
            new_molecule_rows=sum(1 for key in selected if key not in old),
            distinct_molecule_EA=len(set(zip(selected,ea[indices]))),
            median_EA=float(np.median(ea[indices])),pure_EA=int((ea[indices]==1).sum()),
            order_only_median_EA=float(np.median(ea[budget:][alt["batch"]])),
            order_only_pure_EA=int((ea[budget:][alt["batch"]]==1).sum()),
            ties=sum(step["ties"]>1 for step in z["trace"]),
            overlap_order_only=len(set(z["batch"])&set(alt["batch"])),
            **{f"overlap_{k}":len(batch&set(v)) for k,v in controls.items()},
            **{f"overlap_{k}":len(set(z["batch"])&set(choices[False,k]["batch"])) for k in ARMS})
        if arm=="C":
            check(list(selected)==list(mol[budget:][choices[False,"I"]["batch"]]), "slot mismatch")
        target = directory(seed,budget)/f"{arm}.json"
        once(target,dict(summary=summary,ids=new_ids,source=source,decision=z,order_diagnostic=alt))
        bound.append(dict(**summary,decision_sha=sha(target)))
    return bound


def check_prior(rows):
    expected = {(row["seed"],row["budget"]+32,row["ordered_next_L"]):row["arm"] for row in rows}
    check(len(expected)==45,"Identical ordered inputs within trial. Review for exact reuse.")
    matches, counts, errors = [], defaultdict(int), []
    for top in sorted(G.iterdir()):
        if not top.name.startswith(("numerical_al_","llm_numerical_","scientific_active_","lmabo_",
                                   "purellm_","scientific_ivr_complementarity_","scientific_ivr_overnight_",
                                   "formal_cuda","scientific_ivr_generalization_")):
            continue
        for branch,dirs,files in os.walk(top):
            path=Path(branch)
            dirs[:]=[d for d in dirs if path/d!=HERE and not d.startswith(
                ("release","source_",".","deploy","__pycache__","venv","outbox","wheels","lib","gradient_cache"))
                and d not in ("model","acquisition_artifacts","contexts","context","proposals")]
            for name in ("fit_receipt.json","round_receipt.json","contract.json"):
                if name not in files or (name=="contract.json" and path.name not in ("round_01","round_04","round_07")):
                    continue
                f=path/name
                try:
                    data=read(f)
                except (OSError,ValueError):
                    errors.append(str(f.relative_to(G)))
                    continue
                raw=data.get("input") or {}
                seed=data.get("seed",raw.get("outer_seed"))
                size=data.get("active_labels",raw.get("active_label_count"))
                label=data.get("labeled_ids_hash",raw.get("ordered_L_t_hash"))
                if size not in (365,461,557) or label is None:
                    continue
                counts[f"L{size}"]+=1
                if (seed,size,label) in expected:
                    matches.append(str(f.relative_to(G)))
    report=dict(examined=dict(counts),matches=matches,errors=errors,unique_decisions=len(expected))
    print("PRIOR",report,flush=True)
    check(not matches and not errors and set(counts)=={"L365","L461","L557"},"Check duplicate audit")
    return report


def smoke():
    packages=environment()
    frame=public_features()
    out=[]
    for budget in BUDGETS:
        for seed in SEEDS:
            start=perf_counter()
            group=decide(frame,seed,budget)
            out.extend(group)
            print("CPU PASS",budget,seed,[row["decision_sha"][:10] for row in group],
                  round(perf_counter()-start,3),flush=True)
    marker=HERE/"frozen.json"
    audit=read(marker)["prior"] if marker.exists() else check_prior(out)
    once(marker,dict(rows=out,prior=audit,program=program(),gpu=GPU,parity=sha(BRIDGE),packages=packages))
    print("FROZEN",sha(marker),flush=True)


if __name__=="__main__":
    with threadpool_limits(2):
        smoke()
