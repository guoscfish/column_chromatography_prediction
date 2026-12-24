"""Make exploratory local panels after restricting 4g to the old 157 development pool."""
from pathlib import Path
from itertools import combinations
from functools import lru_cache
import csv, hashlib, json, os, tempfile
import pandas as pd
import numpy as np
from rdkit import Chem
from rdkit.Chem.MolStandardize import rdMolStandardize
from rdkit.Chem.Scaffolds.MurckoScaffold import MurckoScaffoldSmiles

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
P=HERE/'protocol_v1.json'
CFG=json.loads(P.read_text())
REG={r['dataset_id']:r for r in json.loads((ROOT/'docs/data_consumption_register.json').read_text())['datasets']}
DOMAINS=CFG['domains']
def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()
assert sha(P)=='62b1c5f45e7c240e180ba83a1b88d9c2063d16f484d494fd01c4c906b695f7bb'

def atom(path, data):
    path=Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent,delete=False) as f:
        to=Path(f.name)
        if isinstance(data, bytes): f.write(data)
        else: f.write(data.encode('utf-8'))
    os.replace(to,path)
def csvwrite(path,data):
    if not isinstance(data,pd.DataFrame): data=pd.DataFrame(data)
    atom(path,data.to_csv(index=False,float_format='%.12g'))
def digest(s,n=14):return hashlib.sha256(s.encode()).hexdigest()[:n]
@lru_cache(None)
def molecule(s):
    m=Chem.MolFromSmiles(s)
    assert m is not None,s
    full=Chem.MolToSmiles(m,isomericSmiles=True)
    parent=rdMolStandardize.Uncharger().uncharge(rdMolStandardize.FragmentParent(m))
    p=Chem.MolToSmiles(parent,isomericSmiles=False)
    scaffold=MurckoScaffoldSmiles(smiles=p,includeChirality=False)
    return full,p,'core:'+scaffold if scaffold else 'acyclic:'+p
def entry(domain):
    name='4g' if domain=='4g_short' else domain
    meta=DOMAINS[name].copy()
    if domain=='4g_short': meta['queries']=meta['queries'][-2:]
    return name,meta,meta['queries']+meta['targets']
def frame(domain):
    name,meta,grid=entry(domain)
    src=ROOT/meta.get('source',REG[name]['source_file'])
    sh=sha(src)
    assert sh==meta.get('source_sha',REG[name]['source_sha256']) and REG[name]['developmental_available']
    if name=='4g':
        split=ROOT/meta['split']
        assert sha(split)==meta['split_sha']
        roles=pd.read_csv(split).sort_values('canonical_index')
        assert np.array_equal(roles.canonical_index.to_numpy(),np.arange(4163))
        allowed=roles.role.isin(meta['allowed_roles'])
        assert roles[allowed].role.value_counts().to_dict()=={'u0':2997,'l0':333}
        # No conversion of excluded rows. Check the ID order before processing outcomes.
        df=pd.read_csv(src,skiprows=(1+roles.loc[~allowed,'canonical_index']).tolist())
        assert np.array_equal(df.sample_id.values,roles.loc[allowed,'sample_id'].values)
        assert np.array_equal(df.canonical_smiles.values,roles.loc[allowed,'canonical_smiles'].values)
        df['role']=roles.loc[allowed,'role'].values
    else:
        df=pd.read_csv(src)
        df['source_row_1based']=np.arange(len(df))+2
        df['sample_id']=[digest(f"{name}:{sh}:{i}",20) for i in df.source_row_1based]
        df['role']='development'
    assert df['sample_id'].is_unique
    df=df.rename(columns={'V/ul':'sample_ul','Density g/ml':'rho','Flow mL/min':'flow',
                        'loading solvent':'solvent','Volume of loading solvent/ul':'load_ul','PE/EA':'ratio'})
    # Two NH2 compounds contain nonbreaking spaces in densities, values differ across ratios.
    df['rho']=pd.to_numeric(df.rho.astype(str).str.strip(),errors='raise')
    df['purity']=df['Purity'].astype(str).str.strip() if 'Purity' in df else 'unreported'
    for k in ['sample_ul','flow','load_ul','rho']:
        assert df[k].gt(0).all(),(name,k)
    df[['iso','parent','scaffold']]=pd.DataFrame(df.smiles.map(molecule).tolist())
    if name=='4g':
        assert (df.iso==df.canonical_smiles).all()
    df['pid']=df.parent.map(digest)
    assert df.groupby('CAS').pid.nunique().max()==1
    assert df.pid.nunique()==df.parent.nunique()
    group=['pid','iso','CAS','rho','purity','sample_ul','load_ul','solvent','flow','column_specs']
    assert not df[group].isna().any().any()
    df['sid']=df[group].astype(str).agg('|'.join,axis=1).map(digest)
    assert df.sid.nunique()==len(df.drop_duplicates(group))
    df['n_same']=df.groupby(['sid','ratio']).sample_id.transform('size')
    df['V1']=df.t1*df.flow/1200
    df['V2']=df.t2*df.flow/1200
    if name=='4g':
        assert np.allclose(df[['V1','V2']].to_numpy(),df[['V1_ml','V2_ml']].to_numpy(),atol=1e-6)
    assert np.allclose(df[['t1','t2']],df[['verified t1','verified t2']],equal_nan=True)
    df['qc']=np.select([~np.isfinite(df[['t1','t2']]).all(axis=1),(df.t1==-1)&(df.t2==-1),
                        (df.t1<0)|(df.t2<0),df.t1>df.t2],['missing','minus_one_both','negative','reversed'],default='ok')
    df['on_grid']=df.ratio.isin(grid)
    df['domain']=domain
    return df

def support(df,domain):
    name,meta,grid=entry(domain)
    cols=['pid','sid','iso','CAS','rho','purity','sample_ul','load_ul','solvent','flow','column_specs','parent','scaffold']
    x=df.drop_duplicates('sid')[cols].copy().set_index('sid')
    n=df.groupby(['sid','ratio']).size().unstack(fill_value=0).reindex(columns=grid,fill_value=0)
    x['n_distinct']=n.gt(0).sum(axis=1)
    x['n_unique']=n.eq(1).sum(axis=1)
    x['complete_unique']=n.eq(1).all(axis=1)
    x['menu_counts']=n.astype(str).agg('|'.join,axis=1)
    # Freeze one eligible context per parent before any QC or outcome checks.
    sel=x[x.complete_unique].copy()
    for k,v in [('sample_ul',100),('load_ul',300),('flow',10)]:
        sel['d_'+k]=(sel[k]-v).abs()
    sel=sel.sort_values(['pid','d_sample_ul','d_load_ul','d_flow','sid']).drop_duplicates('pid')
    x['preselected']=x.index.isin(sel.index)
    valid=df[df.on_grid].groupby('sid').qc.apply(lambda a: a.eq('ok').all())
    x['included']=x.preselected & x.index.isin(valid[valid].index)
    x['domain']=domain
    x['menu']='|'.join(grid)
    return x.reset_index()
def panel(domain):
    name,meta,grid=entry(domain)
    df=frame(domain)
    s=support(df,domain)
    elig=s[s.included].sort_values('pid').reset_index(drop=True)
    assert elig.pid.is_unique
    use=df[df.sid.isin(elig.sid)&df.on_grid].set_index(['pid','ratio'])
    assert len(use)==len(grid)*len(elig) and use.index.is_unique
    aligned=use.reindex(pd.MultiIndex.from_product([elig.pid,grid]))
    assert aligned.qc.eq('ok').all()
    y=aligned[['V1','V2']].to_numpy().reshape(len(elig),len(grid),2)
    ids=aligned.sample_id.to_numpy().reshape(len(elig),len(grid))
    return elig,y,ids,df,s
def audit():
    audits=[]; allrows=[]; allctx=[]; allparents=[]; reps=[]; overlaps=[]
    for d in [*DOMAINS,'4g_short']:
        name,meta,grid=entry(d)
        el,y,ids,f,g=panel(d)
        f['eligible']=f.sid.isin(el.sid)&f.on_grid
        src=meta.get('source',REG[name]['source_file'])
        tot=f.pid.nunique()
        audit=dict(dataset=d,source=src,source_sha256=sha(ROOT/src),role='exploratory, no pristine sample',
             mobile_phase=meta['solvents'],rows=len(f),structures=f.iso.nunique(),parents=tot,ratios=f.ratio.nunique(),
             menus_with_at_least_4=g[g.n_distinct>=4].pid.nunique(),menu='|'.join(grid),queries='|'.join(meta['queries']),
             targets='|'.join(meta['targets']),series=len(g),series_complete=g.complete_unique.sum(),
             parent_complete=g.preselected.sum(),parent_used=len(el),fraction=len(el)/tot,measurements_used=len(el)*len(grid),
             distinct_conditions=len(f[['ratio','sample_ul','load_ul','solvent','flow','column_specs']].drop_duplicates()),
             same_input_repeat_rows=f.n_same.gt(1).sum(),exact_repeat_cells=f[f.n_same.gt(1)].groupby(['sid','ratio']).ngroups,
             n_CAS=f.CAS.nunique(),n_parents_multiCAS=f.groupby('pid').CAS.nunique().gt(1).sum(),
             missing_endpoints=f.qc.eq('missing').sum(),sentinel_minus_one_both=f.qc.eq('minus_one_both').sum(),
             negative_other=f.qc.eq('negative').sum(),reversed_nonnegative=f.qc.eq('reversed').sum(),qc_failed_parent=(g.preselected&~g.included).sum(),
             failures='unseparated / no elution / timeout / undetected not distinguished',units='mL (raw ticks * flow mL/min / 1200)',
             label='V1,V2 and V2-V1. No Rs.',
             tails_over_60_120_in_used=int(((y[:,:,0]>60)|(y[:,:,1]>120)).sum()),
             n_scaffolds_and_acyclic_parents=el.scaffold.nunique())
        audits.append(audit)
        print(d,'structure',f.iso.nunique(),'parents',tot,'grid>=4',audit['menus_with_at_least_4'],'complete',audit['parent_complete'],'retained',len(el),'cores incl acyclic',audit['n_scaffolds_and_acyclic_parents'])
        allctx.append(g)
        allrows.append(f[['domain','pid','sid','sample_id','source_row_1based','role','ratio','on_grid','n_same','qc','eligible']])
        for pid,h in g.groupby('pid'):
            r=f[f.pid==pid]
            allparents.append(dict(domain=d,pid=pid,parent=h.parent.iloc[0],CAS='|'.join(sorted(set(h.CAS))),n_series=len(h),n_rows=len(r),
                           n_ratios_any=r.ratio.nunique(),max_in_series=int(h.n_distinct.max()),max_unique=int(h.n_unique.max()),
                           n_complete=h.complete_unique.sum(),eligible=bool(h.included.any()),missing_or_qc=int((r.qc!='ok').sum()),
                           status='eligible' if h.included.any() else ('QC' if h.preselected.any() else 'incomplete_or_duplicate')))
        if d!='4g_short':
            for (sid,ratio),h in f[(f.n_same>1)&(f.qc=='ok')].groupby(['sid','ratio']):
                for a,b in combinations(h.itertuples(),2):
                    reps.append(dict(domain=d,pid=a.pid,sid=sid,ratio=ratio,first_id=a.sample_id,second_id=b.sample_id,
                                     abs_V1=abs(a.V1-b.V1),abs_V2=abs(a.V2-b.V2),abs_W=abs((a.V2-a.V1)-(b.V2-b.V1))))
    parents=pd.DataFrame(allparents)
    for d,e in combinations([*DOMAINS,'4g_short'],2):
        u,v=(parents[parents.domain==x] for x in [d,e])
        overlaps.append(dict(domain_a=d,domain_b=e,all_overlap=len(set(u.pid)&set(v.pid)),eligible_overlap=len(set(u[u.eligible].pid)&set(v[v.eligible].pid))))
    csvwrite(HERE/'DATASET_AUDIT.csv',audits)
    csvwrite(HERE/'source_matrix.csv',pd.concat(allrows))
    csvwrite(HERE/'context_support.csv',pd.concat(allctx))
    csvwrite(HERE/'parent_support.csv',parents)
    csvwrite(HERE/'overlap.csv',overlaps)
    csvwrite(HERE/'replicates.csv',reps)

if __name__=='__main__':
    audit()
