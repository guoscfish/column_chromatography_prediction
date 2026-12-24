"""Frozen overnight adaptation. Original network, optimizer, checkpoint selection and IVR gradients."""
from pathlib import Path
import hashlib,json,os,sys,csv,time,contextlib,functools,uuid
from unittest.mock import patch
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
REPO=ROOT.parents[1]
sys.path.insert(0, str(REPO))
F=ROOT/'FROZEN_v1.json'
P=json.loads(F.read_text())
GPU=P['gpu']
os.environ.update(CUDA_VISIBLE_DEVICES=GPU,CUBLAS_WORKSPACE_CONFIG=':4096:8',OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',MKL_NUM_THREADS='2',GRADIO_ANALYTICS_ENABLED='False')
import numpy as np,pandas as pd
import torch
from rdkit import Chem
from rdkit.Chem.MolStandardize import rdMolStandardize as std
from src.qgeognn_al.active_learning_v2 import runner,benchmark_protocol as bp
from src.qgeognn_al.training import predictor as pr
from src.qgeognn_al.evaluation.point import point_metrics
from src.qgeognn_al.artifacts import sha256_file as sha
from studies.active_learning.numerical import run_cuda as cuda
from studies.active_learning.numerical.states import load_model
from threadpoolctl import threadpool_limits
write=pr.atomic_json
digest=pr.stable_hash
def read(p):return json.loads(p.read_text())
def seal(p,d):
    if p.exists():
        if read(p)!=d:raise ValueError('contract mismatch '+str(p))
    else:write(p,d)
def announce(*args):print(time.strftime('%F %T'),*args,flush=True)
def budget(n=40):
    if time.time()+n>=P['gpu_stop']: raise TimeoutError('research cutoff')
def data_ok():
    if not __debug__:
        raise RuntimeError("Sampling requires Python assertions")
    for path, key in [(bp.SOURCE_DATA, "csv_sha256"), (bp.SOURCE_GRAPH_CACHE, "graph_sha256"),
                      (bp.STUDY / "splits/row_seed_157.csv", "row157_sha256")]:
        if sha(path) != P[key]:
            raise ValueError(f"Unexpected data in {path}")
    for line in (HERE / "input.sha256").read_text().splitlines():
        expected, relative = line.split("  ", 1)
        if sha(REPO / relative) != expected:
            raise ValueError(f"Unexpected input in {relative}")

@functools.lru_cache(None)
def parent(s):
    x=std.Uncharger().uncharge(std.FragmentParent(Chem.MolFromSmiles(s)))
    return Chem.MolToSmiles(x,isomericSmiles=False)
def reveal(ids,allowed):
    want=set(ids)
    assert want<=allowed and len(want)==len(ids)
    with bp.SOURCE_DATA.open(encoding='utf-8-sig') as f:
        d={r['sample_id']:(float(r['V1_ml']),float(r['V2_ml'])) for r in csv.DictReader(f) if r['sample_id'] in want}
    y=np.array([d[i] for i in ids],np.float32)
    assert np.isfinite(y).all()
    return y
def save_npy(p,v):
    t=p.with_suffix('.tmp.npy')
    np.save(t,v)
    t.replace(p)
class Context:
    def ids(self,ii):return self.keys[ii].tolist()
    def __init__(self,s):
        self.seed=s
        self.d=HERE/'runs'/str(s)
        self.d.mkdir(parents=True,exist_ok=True)
        idx=pd.read_csv(bp.STUDY/'splits/row_seed_157.csv')
        X=bp.load_features()
        assert list(X.sample_id)==list(idx.sample_id) and list(X.canonical_smiles)==list(idx.canonical_smiles)
        keep=idx.role.isin(['l0','u0']).to_numpy()
        X=X.loc[keep].reset_index(drop=True)
        self.X=X
        self.keys=X.sample_id.astype(str).to_numpy()
        self.group=X.canonical_smiles.map(parent).to_numpy()
        assert len(set(self.keys))==3330
        rg=np.random.default_rng(s)
        names=rg.permutation(np.unique(self.group))
        a,b=round(len(names)*.2),round(len(names)*.1)
        self.outer,self.val,self.train=[np.flatnonzero(np.isin(self.group,l)) for l in [names[:a],names[a:a+b],names[a+b:]]]
        self.L=rg.choice(self.train,333,replace=False)
        self.U=np.setdiff1d(self.train,self.L)
        assert len(self.U)>192 and len(set(self.group[self.train])&set(self.group[self.val]))==0
        self.contract={'protocol':sha(F),'source':sha(Path(__file__)),'inputs':sha(HERE/'input.sha256'),'seed':s,'uuid':GPU,
                       'nparents':len(names),'outer':self.ids(self.outer),'early':self.ids(self.val),'L0':self.ids(self.L),'U0':self.ids(self.U)}
        seal(self.d/'split.json',self.contract)
        frame=pd.DataFrame(dict(id=self.keys,parent=self.group,role=np.select([np.isin(np.arange(len(X)),j) for j in (self.L,self.U,self.val)],['L0','U0','early'],default='outer')))
        frame.to_csv(self.d/'groups.csv',index=False)
        self.allowed=set(self.ids(self.train))
        self.y0=reveal(self.ids(self.L),self.allowed)
        self.yv=reveal(self.ids(self.val),set(self.ids(self.val)))
        self.cache=torch.load(bp.SOURCE_GRAPH_CACHE,weights_only=False)
        self.norm,self.pre=runner.fit_al_preprocessing(X,self.cache,self.train,self.ids(self.L),self.y0,self.d/'scaler.json')
        self.scale=np.array([self.pre['target_scales'][k] for k in ['V1','V2']])
        self.atom,self.angle=runner.make_label_scrubbed_graphs(X,self.cache,self.pre['scaler'])
        assert all(not torch.count_nonzero(a.y) for a in self.atom)
        self.floor=float(np.percentile(self.y0[self.y0[:,1]>0,1],5))
        seal(self.d/'scales.json',{'scales':self.scale.tolist(),'floor':self.floor,'L0meanV2':float(self.y0[:,1].mean()),'allowed':len(self.train),'val':len(self.val),'outer':len(self.outer)})
        announce('split',s,len(names),len(self.train),len(self.val),len(self.outer))
    def fit(self,d,L,val,yt,yv,target,name,steps=400):
        cfg=bp.seed_config(self.seed)
        cfg.update(maximum_epochs=steps,patience=steps,shuffle='first_epoch_permutation_held_fixed',split_sha256=digest(self.contract))
        ids=self.ids
        spec={'train_sample_ids':ids(L),'validation_sample_ids':ids(val),'prediction_ids':ids(target),'branch':name,
              'cfg':cfg,'split':digest(self.contract),'L_target':digest(yt.tolist()),'early_target':digest(yv.tolist())}
        if (d/'result.json').exists():
            r=read(d/'result.json')
            assert r['spec']==digest(spec) and sha(d/'best.pt')==r['fit']['checkpoint_sha256'] and sha(d/'pred.npy')==r['pred_sha']
            return r
        budget()
        assert len(L)==len(set(L)) and not set(L)&set(val) and set(L)<=set(self.train)
        if d.exists(): d.rename(d.with_name(d.name+'.unsealed.'+uuid.uuid4().hex[:6]))
        temp=d.with_name(d.name+'.partial.'+uuid.uuid4().hex[:6])
        temp.mkdir(parents=True,exist_ok=False)
        write(temp/'spec.json',spec)
        norm,pre=self.norm,self.pre
        if name.startswith('cal'):
            assert set(L)<=set(self.L) and set(val)<=set(self.L) and set(target)<=set(self.L)
            assert not (set(self.group[L]) | set(self.group[val])) & set(self.group[target])
            norm,pre=runner.fit_al_preprocessing(self.X,self.cache,self.train,ids(L),yt,temp/'scaler.json')
        base=pr.loader_pair
        # One full-batch pass per step. Reuse the same ordered graph tensors after the first permutation.
        streams={}
        def cache(atom,angle,indices,batch_size=2048):
            key=tuple(sorted(indices))
            assert len(indices)<=batch_size and key in [tuple(sorted(L)),tuple(sorted(val))]
            if key not in streams:
                streams[key]=tuple(tuple(b) for b in base(atom,angle,indices,batch_size))
                assert all(len(b)==1 for b in streams[key])
                if key==tuple(sorted(L)):write(temp/'permutation.json',ids(indices))
            return streams[key]
        t=time.time()
        with patch.object(pr,'loader_pair',cache):
            fit=runner.fit_from_same_initialization(atom_base=self.atom,angle=self.angle,normalization=norm,preprocessing=pre,
                train_indices=L,train_truth=yt,validation_indices=val,validation_truth=yv,prediction_indices=target,prediction_sample_ids=ids(target),
                initialization_seed=bp.initialization_seed(self.seed),training_config=cfg,contract=spec,runtime=temp)
        assert fit['epochs_run']==steps and fit['test_labels_used_for_fit_or_checkpoint_selection']==0
        model=load_model(temp/'best.pt',fit['checkpoint_state_hash'])
        z=cuda.predict(model,self,target)
        assert np.isfinite(z).all()
        save_npy(temp/'pred.npy',z)
        r={'spec':digest(spec),'fit':fit,'start':t,'end':time.time(),'pred_sha':sha(temp/'pred.npy'),'gpu':GPU,'branch':name}
        if np.array_equal(target,self.outer):
            # isolated evaluator, no return of validation targets to acquisition
            y=reveal(ids(target),set(ids(self.outer)))
            rm=((y.astype(float)-z[:,[1,4]])/self.scale)**2
            r['outer']=point_metrics(y,z,pre['target_scales'])
            r['macro']=float(np.sqrt(pd.Series(rm.mean(1)).groupby(self.group[target]).mean().mean()))
            assert np.isfinite(r['macro'])
        write(temp/'result.json',r)
        temp.rename(d)
        announce('SEALED',self.seed,name,len(L),fit['best_epoch'],'elapsed',round(r['end']-t,2))
        return r
    def start(self):
        smoke=self.d/'smoke'
        if not (smoke/'result.json').exists():
            self.fit(smoke,self.L,self.val,self.y0,self.yv,self.U[:32],'smoke',2)
        return self.fit(self.d/'initial',self.L,self.val,self.y0,self.yv,self.outer,'initial')
    def calibration(self):
        rng=np.random.default_rng(self.seed+777)
        g=self.group[self.L]
        names=rng.permutation(np.unique(g))
        oof=np.full(len(g),np.nan)
        for k,h in enumerate(np.array_split(names,3)):
            rest=names[~np.isin(names,h)]
            v=rest[:max(1,round(len(rest)*.15))]
            a,b,c=[np.flatnonzero(np.isin(g,part)) for part in (rest[len(v):],v,h)]
            d=self.d/('cal'+str(k))
            self.fit(d,self.L[a],self.L[b],self.y0[a],self.y0[b],self.L[c],'cal'+str(k))
            oof[c]=np.load(d/'pred.npy')[:,4]
        delta=self.y0[:,1]-oof
        assert np.isfinite(delta).all()
        m=max(0.,float(np.percentile(delta,80)))
        seal(self.d/'margin.json',{'margin':m,'l0':self.ids(self.L),'oof':oof.tolist(),'residuals':delta.tolist()})
        return m
@contextlib.contextmanager
def leased(job):
    data_ok()
    budget()
    assert cuda.physical_gpu_uuid(0)==GPU
    lease=REPO/'formal_cuda/row4g_b32_20261124/physical_gpu_leases'/GPU
    assert len(list(lease.glob('physical-gpu-*.lock')))==1
    legacy=cuda.legacy_adapter()
    with cuda.physical_gpu_lease(lease,0):
        t=time.time()
        a=HERE/'ledger'/f'{int(t)}_{os.getpid()}.json'
        r={'start':t,'gpu':GPU,'job':job,'pid':os.getpid(),'torch':str(torch.__version__),'device':'A800','status':'active'}
        write(a,r)
        try:
            torch.set_num_threads(2)
            dev=legacy.configure_device()
            cuda.verified_cuda_uuid(dev,GPU)
            with legacy.cuda_adapter(dev),threadpool_limits(2):yield
            r.update(status='done')
        except BaseException as e:
            r.update(status='failed',reason=repr(e))
            raise
        finally:
            r.update(end=time.time())
            write(a,r)
if __name__=='__main__':
    if sys.argv[1:] in ([], ['--check']):
        data_ok()
        print("已检查 4 g 数据、分子图、分组和选样代码。")
        sys.exit(0)
    s=int(sys.argv[1])
    with leased('initial-and-cal-'+str(s)):
        ctx=Context(s)
        ctx.start()
        ctx.calibration()
