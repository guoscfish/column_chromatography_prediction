"""Paired H1005 GNN training. Use launch.py for the exclusive, time-limited CUDA entry."""
from pathlib import Path
import argparse, copy, csv, hashlib, json, os, sys, time, traceback
OUT=Path(__file__).resolve().parent
ROOT=OUT/'deps' if (OUT/'deps').is_dir() else OUT.parents[3]
sys.path.insert(0,str(ROOT))
os.environ.update(GRADIO_ANALYTICS_ENABLED='False',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',MPLCONFIGDIR=str(OUT/'.mpl'))
import numpy as np
import pandas as pd
import torch
from torch_geometric.data import Batch, Data
from torch_geometric.nn import global_add_pool
from src.qgeognn_al.models import build_predictor, predictor_checkpoint
from src.qgeognn_al.training.predictor import seed_everything, target_loss
from src.qgeognn_al.evaluation.point import point_metrics
from src.qgeognn_al.schemas.conditions import ConditionNormalization
from src.qgeognn_al.data import qg
from studies.active_learning.pure_llm_v3_a7_gpu_20261124.a7_gpu.cuda_runtime import configure_device, cuda_contract, move_model
IN=OUT/'input'
def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):
    return json.loads(p.read_text())
def atomic(p,fun):
    p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_suffix(p.suffix+'.tmp')
    fun(tmp)
    tmp.replace(p)
def save(p,o):
    atomic(p,lambda tmp:tmp.write_text(json.dumps(o,indent=1,allow_nan=False)+'\n'))
def save_pt(p,o):
    atomic(p,lambda tmp:torch.save(o,tmp))
def save_csv(p,table):
    atomic(p,lambda tmp:pd.DataFrame(table).to_csv(tmp,index=False))
def digest(x):
    return hashlib.sha256(x).hexdigest()
def check_assets():
    assert sha(OUT/'protocol.v1.json')==(OUT/'protocol.sha256').read_text().split()[0]
    for p,h in read(OUT/'dependency_hashes.json').items():
        assert sha(ROOT/p)==h,p
    for p,h in read(OUT/'input_hashes.json').items():
        assert sha(OUT/p)==h,p
    ref={x:sha(OUT/x) for x in ['protocol.v1.json','dependency_hashes.json','input_hashes.json','train.py']}
    return dict(ref=ref,run_hash=digest(json.dumps(ref,sort_keys=True).encode()))
def load_graphs():
    atom,angle=torch.load(IN/'scrubbed_graphs.pt',map_location='cpu',weights_only=False)
    assert all(a.y.count_nonzero().item()==0 and int(a.canonical_position)==i for i,a in enumerate(atom))
    return atom,angle
def checked_batch(g,indices):
    return Batch.from_data_list([g[i] for i in indices])
class Shuffle:
    """Vectorized graph reindexing preserving the exact order/offsets of PyG Batch.from_data_list."""
    def __init__(self,g,indices,device):
        raw=checked_batch(g,indices)
        self.src=raw.to(device)
        self.device=device
        self.nptr=raw.ptr.cpu().numpy()
        self.eptr=raw._slice_dict['edge_attr'].cpu().numpy()
        assert len(self.nptr)==len(self.eptr)==len(indices)+1
    @staticmethod
    def perm(ptr,order):
        lengths=np.diff(ptr)[order]
        out=np.concatenate(([0],np.cumsum(lengths)))
        which=np.repeat(np.arange(len(order)),lengths)
        delta=ptr[order]-out[:-1]
        idx=np.arange(ptr[-1])+delta[which]
        return out,which,delta,idx
    def __call__(self,order):
        src=self.src
        arr=lambda a:torch.as_tensor(a,device=self.device)
        ptr,batch,delta,nidx=self.perm(self.nptr,order)
        _,ebatch,_,eidx=self.perm(self.eptr,order)
        eidx=arr(eidx)
        out=Data(batch=arr(batch),ptr=arr(ptr),edge_attr=src.edge_attr[eidx],
                 edge_index=src.edge_index[:,eidx]-arr(delta[ebatch])[None,:])
        if 'x' in src:
            out.x=src.x[arr(nidx)]
            out.canonical_position=src.canonical_position[arr(order)]
            out.y=src.y[arr(order)]
        return out
def compare_permutation(gs,shuffles,indices,order):
    for g,shuffle in zip(gs,shuffles):
        ref=checked_batch(g,np.array(indices)[order])
        dat=shuffle(order).cpu()
        assert set(ref.keys())==set(dat.keys())
        for k,v in ref:
            assert torch.equal(v,dat[k]),k
def head_qa(model,a,b,ids,pairs,graphs,meta):
    """Measured cancellation of the molecular term, not inferred from the architecture alone."""
    model.eval()
    idx={v:i for i,v in enumerate(ids)}
    atom,angle=graphs
    with torch.no_grad():
        y=model(a,b)
        g=global_add_pool(model.backbone(a,b),a.batch)
        r,_=model.condition_branch(a)
        typ=model.condition_branch.typed_inputs(a)
        z=model.head[0](g+r)
        assert torch.allclose(y,z.clamp(0,1e8),atol=1e-5,rtol=1e-6)
        dens=meta.loc[ids,'Density g/ml'].to_numpy()
        vol=meta.loc[ids,'V/ul'].to_numpy()
        nrm=model.condition_branch.normalization
        typ_amount=(dens*vol-nrm.loading_amount_min)/(nrm.loading_amount_max-nrm.loading_amount_min)
        assert np.allclose(typ[:,2].cpu().numpy(),typ_amount,atol=3e-6)
    pos=a.canonical_position.cpu().numpy()
    assert len(qg.bond_id_names)==3 and len(qg.bond_float_names)==5
    def graph_ok(x,k):
        for p,q in [(atom[x].x,atom[k].x),(atom[x].edge_index,atom[k].edge_index),
                    (atom[x].edge_attr[:,:8],atom[k].edge_attr[:,:8]),
                    (angle[x].edge_index,angle[k].edge_index),(angle[x].edge_attr,angle[k].edge_attr)]:
            if not torch.equal(p,q):return False
        return True
    result=[]
    # Treat one per-pair graph translation as a shared variable added at all levels, autograd through real head.
    h=model.head.cpu()
    g,r,z,y=[x.detach().cpu() for x in (g,r,z,y)]
    for j,row in enumerate(pairs):
        lo=[idx[s] for s in row['low']];hi=[idx[s] for s in row['high']]
        union=lo+hi
        same=all(graph_ok(pos[i],pos[lo[0]]) for i in union)
        dz=r[hi].mean(0)-r[lo].mean(0)
        dg=g[hi].mean(0)-g[lo].mean(0)
        for t,k in [('V1',1),('V2',4)]:
            real=float(y[hi,k].mean()-y[lo,k].mean())
            res=float(dz@h[0].weight[k].detach())
            raw=z[union,k]
            active=bool((raw>0).all() and (raw<1e8).all())
            shift=torch.zeros(g.shape[-1],requires_grad=True)
            yp=h(g[union]+shift+r[union]).clamp(0,1e8)
            derivative=torch.autograd.grad(yp[len(lo):,k].mean()-yp[:len(lo),k].mean(),shift)[0]
            grad=float(derivative.abs().max())
            result.append(dict(pair=j,molecule=row['molecule'],series=row['series'],target=t,weight=row['weight']/2,
                graph_equal=same,min_pre=float(raw.min()),max_pre=float(raw.max()),both_open=active,shared_gradient_max=grad,
                pool_delta_max=float(dg.abs().max()),actual_delta=real,residual_only_delta=res,abs_error=abs(real-res),
                cancelled=bool(same and active and grad<=1e-7 and abs(real-res)<=1e-4)))
    model.head.to(a.edge_attr.device)
    return result
def contrast(ids,pairs,device):
    ids_pos={sid:i for i,sid in enumerate(ids)}
    d=np.zeros((len(pairs),len(ids)),np.float32)
    for i,p in enumerate(pairs):
        for k,s in [('low',-1),('high',1)]:
            for q in p[k]: d[i,ids_pos[q]]=s/len(p[k])
    weight=np.array([p['weight'] for p in pairs],dtype=np.float32)
    assert np.isclose(weight.sum(),1) and np.allclose(d.sum(1),0,atol=1e-6)
    return torch.from_numpy(d).to(device),torch.from_numpy(weight).to(device)
def predict(m,batch):
    m.eval()
    with torch.no_grad():
        return m(*batch).cpu().numpy()
def training_hash(m):
    h=hashlib.sha256()
    for k,v in m.state_dict().items():
        h.update(k.encode());h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()
def train(seed,ref,device,graphs,cpu_smoke=False):
    start=time.time()
    home=OUT/('smoke' if cpu_smoke else 'fits')/str(seed)
    p=IN/str(seed)
    d=read(p/'frozen.json')
    conf=d['training_config']; ids=d['ids']; pos=d['positions']
    scale=d['preprocessing']['target_scales']
    max_epoch=2 if cpu_smoke else conf['maximum_epochs']
    contract=dict(**ref,seed=seed,device_id=os.getenv('CUDA_VISIBLE_DEVICES',''),torch_version=str(torch.__version__),max_epoch=max_epoch)
    if (home/'done.json').exists():
        old=read(home/'done.json');assert old['contract']==contract
        assert all(sha(home/k)==v for k,v in old['hashes'].items())
        print('reuse paired',seed,flush=True);return
    if (home/'started.json').exists():
        assert read(home/'started.json')==contract
    else: save(home/'started.json',contract)
    tr,va=pos['train'],pos['validation']
    assert len(tr)<=conf['batch_size'] and len(set(tr+va+pos['check']))==len(tr)+len(va)+len(pos['check'])
    y=np.load(p/'train_y.npy');yv=np.load(p/'validation_y.npy')
    assert y.shape==(len(tr),2) and yv.shape==(416,2)
    y=torch.tensor(y,device=device)
    shuffles=[Shuffle(g,tr,device) for g in graphs]
    val=tuple(checked_batch(g,va).to(device) for g in graphs)
    assert val[0].canonical_position.tolist()==va
    base_seed=conf['seed']*10000
    for e in (1,2,1000):
        compare_permutation(graphs,shuffles,tr,np.random.default_rng(base_seed+e).permutation(len(tr)))
    D,W=contrast(ids['train'],d['pairs']['train'],device)
    target=D@y
    scales=torch.tensor([scale['V1'],scale['V2']],device=device)
    lam=scales.prod()
    norm=ConditionNormalization(**d['normalization'])
    models={};opt={};best={};records=[];theta={}
    for arm in ['A','B']:
        seed_everything(d['initialization_seed'])
        m=build_predictor(norm)
        assert sum(v.numel() for v in m.parameters())==458952
        theta[arm]=training_hash(m)
        models[arm]=move_model(m,device)
        opt[arm]=torch.optim.Adam(m.parameters(),lr=conf['learning_rate'],weight_decay=conf['weight_decay'])
        best[arm]=dict(score=1e12,step=0,closed=0)
    assert theta['A']==theta['B']==d['initial_hash']
    begin=1
    saved=home/'resume.pt'
    if saved.exists():
        snap=torch.load(saved,map_location=device,weights_only=False)
        assert snap['contract']==contract
        for arm in models:
            models[arm].load_state_dict(snap['models'][arm])
            opt[arm].load_state_dict(snap['opt'][arm])
        records=snap['records'];best=snap['best'];begin=snap['epoch']+1
        torch.set_rng_state(snap['cpu_rng'].cpu())
        if device.type=='cuda':torch.cuda.set_rng_state(snap['cuda_rng'].cpu())
        del snap
    print('train',seed,begin,'through',max_epoch,'init',theta['A'],flush=True)
    measured=0
    for epoch in range(begin,max_epoch+1):
        t=time.time()
        order=np.random.default_rng(base_seed+epoch).permutation(len(tr))
        x=tuple(s(order) for s in shuffles)
        inv=torch.as_tensor(np.argsort(order),device=device)
        yy=y[torch.as_tensor(order,device=device)]
        epoch_rows=[]
        for arm,m in models.items():
            m.train();pred=m(*x)
            if epoch==1:
                if arm=='A': first=pred.detach().clone()
                else: assert torch.equal(first,pred), 'initial outputs disagree'
            main=target_loss(yy[:,0],pred[:,:3])+target_loss(yy[:,1],pred[:,3:])
            delta=D@pred[inv][:,[1,4]]
            extra=lam*(((delta-target)/scales).square().sum(1)*W).sum()
            loss=main if arm=='A' else main+extra
            assert torch.isfinite(loss) and torch.isfinite(extra)
            opt[arm].zero_grad();loss.backward();opt[arm].step()
            vpred=predict(m,val)
            metrics=point_metrics(yv,vpred,scale)
            score=metrics['combined_normalized_rmse']
            assert np.isfinite(score) and metrics['all_outputs_finite']
            state=best[arm]
            if not state['closed']:
                if score<state['score']:
                    state.update(score=score,step=epoch,weights=copy.deepcopy(m.state_dict()))
                if epoch-state['step']>=conf['patience']:
                    state['closed']=epoch
            epoch_rows.append(dict(seed=seed,arm=arm,epoch=epoch,order_hash=digest(order.tobytes()),main=float(main.detach()),extra=float(extra.detach()),
               train_loss=float(loss.detach()),best_epoch=state['step'],virtual_stop=state['closed'],**metrics))
        measured+=time.time()-t
        if epoch==1:
            assert epoch_rows[0]['extra']>0 and epoch_rows[0]['main']==epoch_rows[1]['main']
            assert training_hash(models['A'])!=training_hash(models['B'])
        records.extend(epoch_rows)
        if epoch==1 or epoch%50==0 or epoch==max_epoch:
            progress=dict(seed=seed,epoch=epoch,updated=time.time(),seconds=time.time()-start,
                step_time=measured/(epoch-begin+1),valid=[r['combined_normalized_rmse'] for r in epoch_rows],
                best=[v['step'] for v in best.values()],device=str(device))
            print(json.dumps(progress),flush=True)
            save(home/'progress.json',progress)
            save_csv(home/'history.csv',records)
        if epoch%100==0:
            save_pt(saved,dict(contract=contract,epoch=epoch,records=records,best=best,models={a:m.state_dict() for a,m in models.items()},
               opt={a:o.state_dict() for a,o in opt.items()},cpu_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state() if device.type=='cuda' else None))
    assert len(records)==max_epoch*2
    if cpu_smoke:
        # No local-check labels read or scores used by the smoke test.
        save(home/'done.json',dict(contract=contract,hashes={'history.csv':sha(home/'history.csv')},status='CPU smoke only'))
        return
    # Local check batch is first built after all training and checkpoint decisions are locked.
    meta=pd.read_csv(p/'meta.csv',index_col='sample_id')
    check=tuple(checked_batch(g,pos['check']).to(device) for g in graphs)
    assert check[0].canonical_position.tolist()==pos['check']
    outfiles=['history.csv','started.json','progress.json']
    for arm,m in models.items():
        b=best[arm]
        for stage in ('final','selected'):
            if stage=='selected':m.load_state_dict(b['weights'])
            key=arm+'_'+stage
            c=predictor_checkpoint(m,preprocessing=d['preprocessing'],training_config=conf,provenance=dict(
                  protocol=ref['ref']['protocol.v1.json'],arm=arm,stage=stage,seed=seed,lambda_ml2=float(lam) if arm=='B' else 0.,
                  epoch=b['step'] if stage=='selected' else max_epoch,validation_selection_score=b['score'] if stage=='selected' else None,
                  trained_steps=max_epoch,closure=b['closed'],split_sha256=sha(p/'frozen.json'),holdout_not_used_for_selection=True))
            save_pt(home/(key+'.pt'),c);outfiles.append(key+'.pt')
            for split,batch in [('validation',val),('check',check)]:
                a=predict(m,batch);assert np.isfinite(a).all()
                if stage=='selected' and split=='validation':
                    assert abs(point_metrics(yv,a,scale)['combined_normalized_rmse']-b['score'])<1e-6
                frame=pd.DataFrame(a,columns=c['output_order']);frame.insert(0,'sample_id',ids[split])
                name=key+'_'+split+'.csv';save_csv(home/name,frame);outfiles.append(name)
            if stage=='selected':
                rows=head_qa(m,*check,ids['check'],d['pairs']['check'],graphs,meta)
                save_csv(home/(key+'_mechanism.csv'),rows);outfiles.append(key+'_mechanism.csv')
    done=dict(seed=seed,paired_fits=2,training_steps_per_arm=max_epoch,contract=contract,device=cuda_contract(device),
        maximum_gpu_memory=torch.cuda.max_memory_allocated(),elapsed_in_process=time.time()-start,finish=time.time(),
        initial_hash=theta,best={a:{k:v for k,v in r.items() if k!='weights'} for a,r in best.items()},
        hashes={f:sha(home/f) for f in outfiles},status='PAIRED_COMPLETE')
    save(home/'done.json',done)
    print('PAIRED_COMPLETE',seed,done['elapsed_in_process'],flush=True)
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--cpu-smoke',action='store_true')
    parser.add_argument('--seed',type=int,default=157)
    args=parser.parse_args()
    assert args.seed in read(OUT/'protocol.v1.json')['outer']
    ref=check_assets()
    torch.set_num_threads(2)
    if args.cpu_smoke:
        device=torch.device('cpu')
    else:
        assert os.getenv('C1_LAUNCHER')==ref['run_hash'] and os.environ['CUDA_VISIBLE_DEVICES'].startswith('GPU-')
        assert read(OUT/'smoke/157/done.json')['contract']['run_hash']==ref['run_hash']
        device=configure_device()
    train(args.seed,ref,device,load_graphs(),args.cpu_smoke)
