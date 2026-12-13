"""Identity/role and public covariate audit. Never instantiate a label store or trainer."""
from hashlib import sha256
from itertools import combinations
from pathlib import Path
import json
import pandas as pd
import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
STUDY=ROOT/"studies/active_learning"
SEQ=STUDY/"qgeognn_v2_row_sequential_b32"
OLD=STUDY/"qgeognn_v2_row_small_batch_benchmark"
MAIN=[157,887,2357,6101,12203]
DEV=[73,311,1297,4093,8191]
COUNTS={"l0":333,"u0":2997,"validation":416,"test":417}


def check(ok,what):
    if not ok:
        raise ValueError(what)


def sha(file):
    return sha256(file.read_bytes()).hexdigest()


def read(file):
    return json.loads(file.read_bytes())


def ids_hash(values):
    return sha256(json.dumps(sorted(values),separators=(",",":")).encode()).hexdigest()


def load():
    source=read(ROOT/"reports/eit_cuda_three_methods_20261124/evidence/qualification_verified/source_receipt.json")
    split_sha={Path(k).name:v for k,v in source["sha256"].items() if "/splits/row_seed_" in k}
    check(set(split_sha)=={f"row_seed_{seed}.csv" for seed in MAIN},"unexpected CUDA cohort")
    data={}
    for study,seeds in ((OLD,MAIN+DEV),(SEQ,MAIN)):
        manifest=read(study/"splits/split_manifest.json")["splits"]
        check({r["outer_seed"] for r in manifest}==set(seeds),"split membership")
        for r in manifest:
            seed=r["outer_seed"]
            f=study/"splits"/f"row_seed_{seed}.csv"
            frame=pd.read_csv(f,usecols=["sample_id","canonical_smiles","canonical_index","role","outer_seed"],
                              dtype={"sample_id":str})
            check(sha(f)==r["sha256"] and frame.role.value_counts().to_dict()==COUNTS==r["role_counts"]
                  and frame.sample_id.nunique()==4163 and (frame.outer_seed==seed).all()
                  and np.array_equal(frame.canonical_index,np.arange(4163)), "split identity")
            for role in COUNTS:
                check(ids_hash(frame.loc[frame.role.eq(role),"sample_id"])==r[f"{role}_ids_hash"],"role digest")
            if study==SEQ:
                check(r["sha256"]==data[seed][1]["sha256"]==split_sha[f.name], "CUDA vs benchmark")
            data[seed]=frame,r
    f=data[157][0]
    for seed,(x,_) in data.items():
        check(f.iloc[:,:3].equals(x.iloc[:,:3]),f"identity order mismatch {seed}")
    return data


def old_controls(data):
    lock=read(OLD/"primary_results_freeze.json")
    for name in ("fit_audit_b32.csv","global_pre_test_freeze_b32.json"):
        file="formal_results/"+name
        check(sha(OLD/file)==lock["files"][file],"prior audit changed")
    fields=["outer_seed","arm","member","l0_ids_hash","initialization_seed","initialization_hash",
            "train_rows","validation_rows","prediction_rows","checkpoint_sha256","checkpoint_state_hash",
            "test_labels_used_for_fit_or_checkpoint_selection","test_graph_label_state"]
    fits=pd.read_csv(OLD/"formal_results/fit_audit_b32.csv",usecols=fields)
    old=read(OLD/"formal_results/global_pre_test_freeze_b32.json")["seeds"]
    anchor=STUDY/"numerical_al_v2_20261127/FROZEN_ARCHIVE_RECEIPTS.json"
    check(sha(anchor)=="f44069ba9fe7e763f562cd78aea1096dd50e1fc6b77bf52afd5838f54c48ef3c","CUDA source")
    cuda=read(anchor)
    result=[]
    for seed in MAIN+DEV:
        fs=fits[fits.outer_seed==seed]
        base,=fs[fs.arm=="baseline_l0"].itertuples(index=False)
        seal=old[str(seed)]
        check(seal["test_truth_access_count"]==base.test_labels_used_for_fit_or_checkpoint_selection==0
              and base.member==0 and base.initialization_seed==seed+2000003 and base.train_rows==333
              and base.validation_rows==416 and base.prediction_rows==417 and base.test_graph_label_state=="zero_sentinel"
              and base.l0_ids_hash==data[seed][1]["l0_ids_hash"]
              and base.checkpoint_state_hash==seal["checkpoint_state_hash"]
              and base.checkpoint_sha256==seal["files"]["baseline_l0/best.pt"], "old L333 receipt")
        runtime=OLD/"runtime"/f"seed_{seed}"
        if runtime.exists():
            for rel in ("baseline_l0/best.pt","baseline_l0/fit_audit.json","gradient_features.npz"):
                check(sha(runtime/rel)==seal["files"][rel],"local runtime differs")
            print("Verified local runtime",seed)
        origin=cuda.get(f"random-{seed}/round_00/contract.json")
        check((origin is not None)==(seed in MAIN),"foreign CUDA origin")
        result.append(dict(seed=seed,cohort="confirmation" if seed in MAIN else "development",
                           sha256=data[seed][1]["sha256"],old_checkpoint=base.checkpoint_sha256,
                           old_state=base.checkpoint_state_hash,old_init=base.initialization_hash,
                           old_b32_arms="|".join(sorted(set(fs.arm))),
                           cuda_state=origin["checkpoint_state_hash"] if origin else None,
                           cuda_init_matches=origin["initialization_hash"]==base.initialization_hash if origin else None,
                           cuda_state_matches=origin["checkpoint_state_hash"]==base.checkpoint_state_hash if origin else None))
    return pd.DataFrame(result)


def overlaps(data):
    m=pd.DataFrame({k:g[0].role for k,g in data.items()})
    molecules=data[157][0].canonical_smiles
    pairs=[]
    for a,b in combinations(MAIN,2):
        pairs.append(dict(left=a,right=b,**{role:int(((m[a]==role)&(m[b]==role)).sum()) for role in COUNTS}))
    rows=[]
    for k in MAIN+DEV:
        others=m[[s for s in MAIN if s!=k]]
        other_test=(others=="test").any(axis=1)
        dev,l0=m[k]=="validation",m[k]=="l0"
        prior=others.isin(["l0","validation"]).any(axis=1)
        rows.append(dict(seed=k,n_reference_splits=others.shape[1],
                         l0_in_other_test=(l0&other_test).sum(),dev_in_other_test=(dev&other_test).sum(),
                         dev_disjoint_other_dev=(dev&~(others=="validation").any(axis=1)).sum(),
                         dev_not_other_l0_dev_test=(dev&~prior&~other_test).sum(),
                         dev_unseen_in_own_l0=(dev&~molecules.isin(molecules[l0])).sum(),
                         dev_unseen_in_all_l0_other_dev=(dev&~molecules.isin(molecules[l0|prior])).sum()))
    s=m[MAIN]
    t=s.eq("test").any(axis=1)
    o=s.isin(["l0","validation"]).any(axis=1)
    facts=dict(rows=len(s),molecules=molecules.nunique(),n_molecules_in_l0_or_dev=molecules[o].nunique(),
               n_always_u0=s.eq("u0").all(axis=1).sum(),test_and_other_l0_or_dev=(t&o).sum(),
               n_never_test=(~t).sum(),l0_or_dev_never_test=(o&~t).sum(),
               **{"union_"+r:s.eq(r).any(axis=1).sum() for r in COUNTS})
    return pd.DataFrame(pairs),pd.DataFrame(rows),pd.DataFrame([facts])


def tie_audit(data):
    pub=pd.read_csv(ROOT/"experiments/e0_4g_baseline/canonical_4g.csv",
                    usecols=["sample_id","PE/EA","V/ul","Density g/ml"],dtype={"sample_id":str})
    f=data[157][0]
    check(pub.sample_id.equals(f.sample_id),"condition identity mismatch")
    rows=[]
    for seed in MAIN:
        group=data[seed][0].role
        x=pub[group.isin(["l0","u0"])].copy()
        pe_ea=x["PE/EA"].str.split("/",expand=True).astype(float)
        x["EA"]=pe_ea[1]/pe_ea.sum(axis=1)
        x["mass"]=x["V/ul"]*x["Density g/ml"]
        x["mol"]=f.loc[x.index,"canonical_smiles"]
        levels=sorted(x.EA.unique())
        u=x[group.loc[x.index]=="u0"]
        first=u.groupby("mol",sort=False).head(1)
        rows.append(dict(seed=seed,levels=len(levels),ell=np.median([r-l for l,r in combinations(levels,2)]),
                         u_molecules=u.mol.nunique(),u_rows=len(u),rows_tied_molecule=u.duplicated("mol",False).sum(),
                         rows_tied_molecule_EA=u.duplicated(["mol","EA"],False).sum(),
                         median_EA_all=u.EA.median(),median_EA_first=first.EA.median(),
                         median_mass_all=u.mass.median(),median_mass_first=first.mass.median(),
                         unweighted_mol_pure_EA_fraction=u.EA.eq(1).groupby(u.mol).mean().mean(),
                         first_rows_pure_EA_fraction=first.EA.eq(1).mean()))
    return pd.DataFrame(rows)


if __name__=="__main__":
    data=load()
    pairs,rows,facts=overlaps(data)
    outputs={"pairs":pairs,"split_roles":rows,"union":facts,"anchors":old_controls(data),
             "order_sensitivity":tie_audit(data)}
    for name,table in outputs.items():
        table.to_csv(HERE/(name+".csv"),index=False)
    print(facts.to_string(index=False))
    print("PASS — split and metadata audit only. No label access.")
