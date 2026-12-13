"""Index existing same-budget training signatures only, without loading predictions or labels."""
import json
from collections import Counter
from pathlib import Path
import os

HERE=Path(__file__).resolve().parent
G=HERE.parents[1]


def main():
    records=[]
    for top in sorted(G.iterdir()):
        if not top.name.startswith(("numerical_al_","llm_numerical_","scientific_active_","lmabo_",
                                   "purellm_","scientific_ivr_complementarity_","scientific_ivr_overnight_",
                                   "formal_cuda","scientific_ivr_generalization_")):
            continue
        for branch,dirs,files in os.walk(top):
            path=Path(branch)
            dirs[:]=[d for d in dirs if path/d!=HERE and not d.startswith(
                ("release","source_",".","deploy","__pycache__","venv","outbox","wheels","lib","gradient_cache"))
                and d not in ("model","acquisition_artifacts","contexts","context")]
            for name in ("fit_receipt.json","round_receipt.json","contract.json"):
                if name not in files or (name=="contract.json" and path.name not in ("round_02","round_03")):
                    continue
                f=path/name
                data=json.loads(f.read_bytes())
                raw=data.get("input") or {}
                seed=data.get("seed",raw.get("outer_seed"))
                size=data.get("active_labels",raw.get("active_label_count"))
                label=data.get("labeled_ids_hash",raw.get("ordered_L_t_hash"))
                if size not in (397,429) or not label:
                    continue
                records.append(dict(source=str(f.relative_to(G)),budget=size,seed=seed,L=label))
    counts=Counter(r["budget"] for r in records)
    if set(counts)!={397,429}:
        raise ValueError("incomplete prior index")
    with (HERE/"prior.json").open("x") as out:
        json.dump(sorted(records,key=lambda x:x["source"]),out,sort_keys=True)
    print("GPFS same-budget prior index",dict(counts),"receipts")


if __name__=="__main__":
    main()
