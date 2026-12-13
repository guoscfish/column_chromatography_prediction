"""Post-acquisition only. Verify original seals and aggregate validation losses on CPU."""
from pathlib import Path
import io, sys, json, os, csv, hashlib
import numpy as np
from research.llm_numerical_revision_stagewise_20261206 import mechanism as base
from src.qgeognn_al.active_learning_v2.protocol import RestrictedLabelStore, ids_hash
from src.qgeognn_al.artifacts import sha256_file as sha
from src.qgeognn_al.evaluation.point import point_metrics
from src.qgeognn_al.resources import SOURCE_DATA

GPFS=Path(os.environ['GPFS'])
G=GPFS/'scientific_ivr_generalization_20261213'
PAIR=G/'proposals'
OLD=GPFS/'scientific_ivr_overnight_20261213/sol'
seeds=[157,887,2357,6101,12203]
check=base.require
read=base.read
target='combined_normalized_rmse'


def frozen(seed,records,mode):
    for arm in 'SN':
        rec=records[seed,arm]
        yield arm,GPFS/rec['source'],rec['fit_receipt_sha256']
    f=read(OLD/'receipts'/f'seed_{seed}_L365.json')
    yield 'Sol',OLD/f'rounds/S-{seed}/round_01',f['fit_receipt_sha256']
    if mode in ('all','kernel'):
        for arm in 'IEC':
            case=G/f'kernel/training/L333/seed_{seed}/{arm}'
            r=read(case/'result.json')
            yield arm,case/'trajectory/round_01',r['fit_receipt']
    if mode in ('all','pair'):
        score=PAIR/f'scores/{seed}.json'
        for k,v in read(score)['arms'].items():
            if not v['accepted']:
                check(v['error_codes'] and not (PAIR/f'summaries/{seed}-{k}.json').exists(),'unexpected rejection')
                continue
            f=read(PAIR/f'summaries/{seed}-{k}.json')
            check(f['score_sha256']==sha(score) and f['ordered_batch_sha256']==v['batch_sha256'],'score detached')
            draw=f.get('reuse_from',k)
            yield k,PAIR/f'{draw}/rounds/S-{seed}/round_01',f['fit_receipt_sha256']


def calculate(seed,records,mode):
    split,anchor=base.split_and_anchor(seed)
    nodes={};hashes={};selected={}
    for arm,path,expected in frozen(seed,records,mode):
        base.digest(path/'fit_receipt.json',expected)
        parent=path.parent/'round_00'
        start=base.load_round(parent,split,seed,333)
        node=base.load_round(path,split,seed,365)
        for root,state in [(parent,start),(path,node)]:
            fit=state[0]
            base.digest(root/'model/best.pt',fit['fit']['checkpoint_sha256'])
            check(fit['fit']['initialization_hash']==anchor['initialization_state_sha256']
                  and fit['files']['model/best.pt']==fit['fit']['checkpoint_sha256']
                  and ((root==parent and fit['fit']['input']['endpoint_scales']==anchor['endpoint_scale_ml'])
                       or (root==path and fit['fit']['validation_rows']==416 and fit['fit']['train_rows']==365
                           and not fit['fit']['test_labels_used_for_fit_or_checkpoint_selection'])),'contract drift')
        check(start[0]['fit']['checkpoint_sha256']==anchor['initial_L333_checkpoint_sha256']
              and start[0]['labeled_ids_hash']==anchor['initial_ordered_L_sha256']
              and start[0]['pool_ids_hash']==anchor['initial_ordered_U_sha256'],'anchor')
        _,picked=base.sealed_selection(parent,split,start,node)
        if arm=='S':
            nodes['initial']=start
            hashes['initial']=sha(parent/'fit_receipt.json')
        nodes[arm]=node
        hashes[arm]=expected
        selected[arm]=picked
    dev=nodes['initial'][3]
    ids=split.iloc[dev].sample_id.tolist()
    check(ids_hash(ids)==anchor['development_ids_membership_sha256'] and len(dev)==416,'development')
    store=RestrictedLabelStore(SOURCE_DATA,split)
    y=store.reveal(ids,'initial_fit')
    check(len(store.audit)==1 and store.audit[0]['roles']=='validation' and store.audit[0]['requested_rows']==416,'access')
    scales=anchor['endpoint_scale_ml']
    factor=np.array([scales['V1'],scales['V2']],float)
    loss={}
    for arm,(fit,l,u,v,pred) in nodes.items():
        metric=point_metrics(y,pred,scales)
        check(np.array_equal(v,dev) and metric['all_outputs_finite'] and all(abs(t-fit['validation'][k])<2e-7
              for k,t in metric.items() if k!='all_outputs_finite'),'evaluation')
        loss[arm]=(((y.astype(float)-pred[:,[1,4]].astype(float))/factor)**2).mean(axis=1)
        check(abs(np.sqrt(loss[arm].mean())-metric[target])<3e-7,'row loss')
    mol=split.canonical_smiles.to_numpy()
    seen=np.isin(mol[dev],mol[nodes['initial'][1]])
    covered={k:np.isin(mol[dev],mol[v]) for k,v in selected.items()}
    hard=np.zeros(len(dev),dtype=bool)
    hard[np.argsort(-loss['initial'],kind='stable')[:42]]=True
    masks=dict(all=np.ones(len(dev),bool),hard=hard,rest=~hard)
    if seed==6101:
        fixed=hard & covered['S'] & ~covered['N']
        other=~np.isin(mol[dev],mol[dev][fixed])
        check((fixed.sum(),(fixed&seen).sum(),other.sum())==(11,4,396),'post hoc groups')
        for a,x in [('S',39.90524073),('N',179.90800217)]:
            check(abs(loss[a][fixed].sum()-x)<1e-6,'historical difficult subset changed')
        masks.update(fixed=fixed,fixed_seen=fixed&seen,fixed_new=fixed&~seen,omit9=other)
    for arm,x in loss.items():
        for k,mask in masks.items():
            den=416*(np.sqrt(loss['N'].mean())+np.sqrt(x.mean()))
            yield dict(seed=seed,arm=arm,group=k,rows=int(mask.sum()),molecules=len(set(mol[dev][mask])),
                       newly_sampled_rows_of_same_molecule=int((covered[arm]&mask).sum()) if arm in covered else None,
                       sampled_molecules=len(set(mol[dev][mask&covered[arm]])) if arm in covered else None,
                       sse=float(x[mask].sum()),within=float(np.sqrt(x[mask].mean())),
                       versus_N=float(np.sqrt(x[mask].mean())-np.sqrt(loss['N'][mask].mean())),
                       contribution=float((x[mask]-loss['N'][mask]).sum()/den),fit_sha256=hashes[arm])


if __name__=='__main__':
    check(os.getenv('CUDA_VISIBLE_DEVICES')=='','CPU only')
    raw=sys.stdin.buffer.read()
    check(hashlib.sha256(raw).hexdigest()=='698bb131f653e097f1a7da74646c2ebe5a6a4f601b150d090b706a48f151ed8f','curves')
    rows={(int(r['seed']),r['strategy']):r for r in csv.DictReader(io.StringIO(raw.decode())) if r['round']=='1'}
    mode=sys.argv[1]
    check(mode in ('history','kernel','pair','all'),'mode')
    records=[r for s in seeds for r in calculate(s,rows,mode)]
    print(json.dumps(records,allow_nan=False))
