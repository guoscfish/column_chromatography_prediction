"""Rebuild C1 from frozen New Free32 H1005 catalogs + role-checked validation archive, offline only."""
from pathlib import Path
import hashlib, json, lzma, sys
from fractions import Fraction
import pandas as pd
import numpy as np
from collections import Counter
OUT=Path(__file__).resolve().parent
ROOT=OUT.parents[3]
sys.path.insert(0, str(ROOT))
from studies.active_learning.graph_inputs import graph_bytes, graph_contract

OLD=ROOT/'studies/active_learning'
HIST=OUT.parent/'sources'
ANCHOR=OLD/'qgeognn_v2_row_sequential_b32'
INPUT=OUT/'input'
XCOLS='sample_id|canonical_smiles|PE/EA|loading solvent|Volume of loading solvent/ul|CAS|Flow mL/min|column_specs|Purity|Density g/ml|V/ul'.split('|')
def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def track(p,h=None):
    actual=sha(p)
    if h is not None: assert actual==h, str(p)
    return actual
def read(p,h=None):
    track(p,h)
    return json.loads(p.read_text())
def save(p,d):
    p.parent.mkdir(exist_ok=True, parents=True)
    a=p.with_suffix('.tmp')
    a.write_text(json.dumps(d, ensure_ascii=False,indent=1,allow_nan=False)+'\n');a.replace(p)
def digest(s):
    return hashlib.sha256(s.encode()).hexdigest()
def jhash(d):
    return digest(json.dumps(d, sort_keys=True,separators=(',',':')))
def splits(seed,x,history,validation,L0):
    # Determine roles entirely from condition and selection metadata before reading targets.
    h=x.loc[history]
    ban=set(x.loc[validation+L0].broad)
    options=[]
    for key,g in h.groupby('strict'):
        b=g.broad.iloc[0]
        if b in ban or g['V/ul'].nunique()<2: continue
        rank=digest(f"C1|{seed}|{key}|"+'|'.join(sorted(g.index)))
        options.append((rank,g.canonical_smiles.iloc[0],key,b))
    seen=set(); broad=set(); selections=[]
    for rank,m,key,b in sorted(options):
        if m in seen or len(seen)==30: continue
        seen.add(m); broad.add(b); selections.append([rank,m,key,b])
    assert len(seen)>=10
    check=[i for i in history if x.loc[i,'broad'] in broad]
    train=[i for i in history if x.loc[i,'broad'] not in broad]
    assert not set(x.loc[train+validation+L0].broad)&set(x.loc[check].broad)
    assert set(L0)<=set(train)
    audit=dict(eligible_series=len(options),eligible_mols=len({s[1] for s in options}),selected_broad=len(broad),
         holdout_validation_overlap_broad=0,holdout_train_overlap_broad=0,holdout_L333_overlap_broad=0)
    return dict(train=train,check=check,validation=validation),audit,selections
def pairs(d):
    rows=[]
    for key,g in d.groupby('strict'):
        groups=[(float(v),sorted(level.index)) for v,level in g.groupby('V/ul')]
        for (v,low),(u,high) in zip(groups,groups[1:]):
            rows.append(dict(series=key,molecule=g.canonical_smiles.iloc[0],low=low,high=high,v_low=v,v_high=u))
    counts=Counter(r['molecule'] for r in rows)
    for r in rows: r['weight']=1/(len(counts)*counts[r['molecule']])
    assert len(counts)>=10 and np.isclose(sum(r['weight'] for r in rows),1)
    return rows
def scenario(seed,x,state,gate,output):
    h0=next(i for i in gate['pretraining_checks'] if i['seed']==seed)
    d0=HIST/f'data/seed_{seed}'
    identity=read(d0/'identity.json',h0['data_identity_sha256'])
    spath=ANCHOR/f'splits/row_seed_{seed}.csv'
    track(spath)
    part=pd.read_csv(spath)
    assert part.sample_id.tolist()==x.index.tolist()==identity['ordered_ids'] and part.canonical_smiles.tolist()==x.canonical_smiles.tolist()
    assert x.index.is_unique and part.canonical_index.tolist()==list(range(len(x)))
    ctx=graph_contract(ROOT,seed)
    assert ctx['partition_hash']==identity['training_config']['split_sha256']==jhash(part.to_dict('list'))
    assert ctx['source_sha256']==gate['canonical_covariate_source_sha256']
    assert all(ctx[k]==identity[k] for k in ['normalization','preprocessing'])
    scale=identity['preprocessing']
    assert scale['target_scale_fit_role']=='l0_labels_only' and scale['target_scale_fit_rows']==333
    assert sha(output/'scrubbed_graphs.pt')==identity['graphs_sha256']
    base=d0/'round_21'
    freeze=read(base/'batch_freeze.json',state['source_sha256'])
    contract=read(base/'contract.json',freeze['artifact_hashes']['contract.json'])
    assert not contract['dry_run'] and contract['round']==21 and contract['seed']==seed
    history=identity['history_ids']
    assert len(history)==len(set(history))==1005 and set(history)==set(contract['L_t_ids'])==set(state['labeled_ids'])
    assert set(contract['U_t_ids'])==set(state['unlabeled_ids']) and set(history).isdisjoint(contract['U_t_ids'])
    role=part.set_index('sample_id').role
    L0=role[role=='l0'].index.tolist()
    val=role[role=='validation'].index.tolist()
    assert len(val)==416 and val==identity['validation_ids'] and len(L0)==333
    assert set(history)|set(contract['U_t_ids'])==set(role[role.isin(['l0','u0'])].index)
    ids,audit,selected=splits(seed,x,history,val,L0)
    pairsets={k:pairs(x.loc[ids[k]]) for k in ('train','check')}
    catalog=lzma.decompress((base/'catalog.json.xz').read_bytes())
    assert hashlib.sha256(catalog).hexdigest()==contract['catalog_sha256']
    observed=json.loads(catalog)['observed']
    Y={v['id']:np.asarray([v['V1_ml'],v['V2_ml']],dtype=np.float32) for v in observed}
    assert len(observed)==1005 and set(history)==set(Y)
    track(d0/'authorized_labels.npz',identity['authorized_labels_sha256'])
    stored=np.load(d0/'authorized_labels.npz',allow_pickle=False)
    for rolekey in ['train','check']:
        assert np.array_equal(stored[rolekey+'_y'],np.stack([Y[i] for i in identity[rolekey+'_ids']]))
    assert all(r['roles']=='validation' and r['requested_rows']==416 for r in identity['label_access'])
    Y.update(dict(zip(val,stored['validation_y'])))
    scale_hat=np.stack([Y[i] for i in L0]).astype('float64').std(axis=0)
    assert np.allclose(scale_hat,list(scale['target_scales'].values()),rtol=2e-6)
    io=output/str(seed);io.mkdir(exist_ok=True)
    for rolekey,sub in ids.items():
        assert np.isfinite(np.stack([Y[i] for i in sub])).all()
        # check targets are separate from optimization inputs
        np.save(io/(rolekey+'_y.npy'),np.stack([Y[i] for i in sub]),allow_pickle=False)
        if rolekey in pairsets:
            rows=pairsets[rolekey]
            audit[rolekey+'_series']=len({r['series'] for r in rows})
            audit[rolekey+'_pairs']=len(rows)
            audit[rolekey+'_mols']=len({r['molecule'] for r in rows})
        audit[rolekey+'_n']=len(sub)
    audit['check_mol_seen']=len(set(x.loc[ids['check']].canonical_smiles)&set(x.loc[ids['train']].canonical_smiles))
    audit['check_mol_also_validation_mol']=len(set(x.loc[ids['check']].canonical_smiles)&set(x.loc[val].canonical_smiles))
    audit['validation_broad_also_train']=int(x.loc[val].broad.isin(x.loc[ids['train']].broad).sum())
    audit['validation_exact_also_train']=int(x.loc[val].exact.isin(x.loc[ids['train']].exact).sum())
    d=dict(seed=seed,history=history,ids=ids,positions={k:[int(x.index.get_loc(i)) for i in sub] for k,sub in ids.items()},
           selected=selected,pairs=pairsets,audit=audit,initial_hash=h0['common_initial_hash']['A_original'],
           **{k:identity[k] for k in ['initialization_seed','training_config','preprocessing','normalization','graphs_sha256']})
    save(io/'frozen.json',d)
    (x.loc[history+val].assign(section=[('train' if i in set(ids['train']) else 'check') for i in history]+['validation']*len(val))).to_csv(io/'meta.csv')
    print(seed,audit,flush=True)
    return dict(seed=seed,**audit)
def main(output=INPUT):
    pr=read(OUT/'protocol.v1.json',(OUT/'protocol.sha256').read_text().split()[0])
    output.mkdir(exist_ok=True)
    graph=output/'scrubbed_graphs.pt'
    if not graph.exists():
        graph.write_bytes(graph_bytes(ROOT))
    gate=read(HIST/'DATA_FEASIBILITY.json')
    snap=HIST/'states.json.xz'
    track(snap)
    states=json.loads(lzma.decompress(snap.read_bytes()))['states']
    p=ROOT/'dataset/4g_baseline/canonical_4g.csv'
    track(p,gate['canonical_covariate_source_sha256'])
    x=pd.read_csv(p,usecols=XCOLS).set_index('sample_id')
    assert not x.isna().any().any()
    x['PE/EA']=x['PE/EA'].map(lambda s:str(Fraction(s)))
    for name,cols in (('strict',XCOLS[1:-1]),('broad',XCOLS[1:5]),('exact',XCOLS[1:])):
        x[name]=x[cols].apply(lambda row:jhash(row.tolist()),axis=1)
    for s in pr['outer']:
        state,=[t for t in states if t['method']=='new_free_cw_sol61_xhigh' and t['seed']==s and t['L_before']==1005]
        scenario(s,x,state,gate,output)
    # Fail on drift. Rebuilding inputs must never rewrite the reference hashes.
    for name,expected in read(OUT/'input_hashes.json').items():
        path=output/Path(name).relative_to('input')
        if sha(path)!=expected:
            raise ValueError(f'Frozen input mismatch: {name}')

if __name__=='__main__': main()
