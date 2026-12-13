"""Pure aggregation over a frozen split. Input is normalized squared error, never raw targets."""
import numpy as np

ARMS = ("N","S","S1N","S3N","S6N")
PAIR = (("S3N","S6N"),("S3N","N"),("S1N","S3N"))
STAGES = range(11)


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def score(error, molecule, mask):
    """Return additive totals and two RMSEs. Empty groups do not have a score."""
    count = np.bincount(molecule[mask])
    sums = np.bincount(molecule[mask], weights=error[mask])
    n = int(mask.sum())
    present = count > 0
    m = int(present.sum())
    total = float(sums.sum())
    per_mol = float((sums[present]/count[present]).sum())
    return dict(rows=n,molecules=m,sse=total,molecular_sum=per_mol,
                row_nrmse=(total/n)**.5 if n else None,
                macro_nrmse=(per_mol/m)**.5 if m else None)


def leave_one(error_series, molecule):
    """Matrices of 11 × M node scores when omitting all rows of each molecule in turn."""
    n = np.bincount(molecule)
    check(len(n) >= 2 and np.all(n>0), "insufficient molecules")
    sums = np.array([np.bincount(molecule,weights=e) for e in error_series])
    means = sums/n
    rows = (sums.sum(1)[:,None]-sums)/(n.sum()-n)
    macro = (means.sum(1)[:,None]-means)/(len(n)-1)
    return dict(row=np.sqrt(np.maximum(rows,0)),macro=np.sqrt(np.maximum(macro,0)))


def dynamic_masks(initially_unseen, acquired_left, acquired_right):
    return {"both":initially_unseen & acquired_left & acquired_right,
            "left":initially_unseen & acquired_left & ~acquired_right,
            "right":initially_unseen & ~acquired_left & acquired_right,
            "neither":initially_unseen & ~acquired_left & ~acquired_right}


def difficult(errors, labeled, smiles, dev, molecule, seen, out):
    # Stable descending rank reproduces pandas rank(method="first", ascending=False).
    tail = np.zeros(len(dev), dtype=bool)
    tail[np.argsort(-errors["N",0],kind="stable")[:42]] = True
    hits = {arm:np.isin(smiles[dev],smiles[labeled[arm,1][-32:]]) for arm in ("S","N")}
    fixed = tail & hits["S"] & ~hits["N"]
    cluster = np.isin(molecule,molecule[fixed])
    check(fixed.sum()==11 and cluster.sum()==20 and len(set(molecule[fixed]))==9,
          "different historical 6101 support")
    for group,mask in (("all",np.ones(len(dev),bool)),("fixed_11",fixed),
                       ("fixed_seen",fixed & seen),("fixed_unseen",fixed & ~seen),
                       ("full_9_molecules",cluster),("other_177_molecules",~cluster)):
        for arm,t in (("initial",0),("S",1),("N",1)):
            e = errors[("S" if t==0 else arm),t]
            out["difficulty"].append(dict(seed=6101,group=group,arm=arm,**score(e,molecule,mask)))
    return cluster


def stratify(seed, smiles, errors, labeled, dev, pool, out):
    distinct, molecule = np.unique(smiles[dev],return_inverse=True)
    seen = np.isin(smiles[dev],smiles[labeled["N",0]])
    # L333/U0 union from the verified partition is supplied as a separate argument.
    u0 = np.isin(smiles[dev],smiles[pool])
    unseen = ~seen & u0
    outside = ~seen & ~u0
    masks = {"all":np.ones(len(dev),bool),"seen":seen,"u_only":unseen,"outside":outside}
    if seed == 6101:
        masks["omit_9"] = ~difficult(errors,labeled,smiles,dev,molecule,seen,out)
    check(len(distinct)==len(set(molecule)) and (seen.astype(int)+unseen+outside==1).all(),
          "initial strata overlap")
    for t in STAGES:
        budget = 333+32*t
        acquired = {arm:np.isin(smiles[dev],smiles[labeled[arm,t]]) for arm in ARMS}
        for arm in ARMS:
            check(np.all(acquired[arm][seen]), "lost initial support")
            for group,mask in masks.items():
                present = mask & acquired[arm]
                out["curves"].append(dict(seed=seed,arm=arm,budget=budget,group=group,
                   dev_rows_with_labeled_molecule=int(present.sum()),
                   dev_molecules_labeled=len(set(molecule[present])),
                   **score(errors[arm,t],molecule,mask)))
        all_miss = unseen & ~np.logical_or.reduce(list(acquired.values()))
        for arm in ARMS:
            out["uncovered"].append(dict(seed=seed,budget=budget,arm=arm,**score(errors[arm,t],molecule,all_miss)))
        for left,right in PAIR:
            for group,mask in dynamic_masks(unseen,acquired[left],acquired[right]).items():
                for arm in (left,right):
                    out["dynamic"].append(dict(seed=seed,budget=budget,left=left,right=right,
                                                group=group,arm=arm,**score(errors[arm,t],molecule,mask)))
    omitted = {arm:leave_one([errors[arm,t] for t in STAGES],molecule) for arm in ARMS}
    for left,right in PAIR:
        for weighting in ("row","macro"):
            diff = omitted[left][weighting] - omitted[right][weighting]
            for endpoint,values in (("aulc",np.mean((diff[1:]+diff[:-1])/2,axis=0)), ("L653",diff[-1])):
                out["molecule_deletion"].append(dict(seed=seed,left=left,right=right,weighting=weighting,
                    endpoint=endpoint,molecules=len(distinct),minimum=values.min(),maximum=values.max(),
                    improved=int((values<0).sum()),tied=int((values==0).sum()),deteriorated=int((values>0).sum())))
