"""Predict hidden endpoints on disjoint parents. Selection, querying and scoring are separate."""
from itertools import combinations
import numpy as np
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.model_selection import KFold
from rdkit import Chem, DataStructs
from rdkit.Chem import Descriptors as D, rdFingerprintGenerator

def features(el):
    fp=rdFingerprintGenerator.GetMorganGenerator(radius=2,fpSize=2048,includeChirality=True)
    x=[]; f=[]
    for a in el.itertuples():
        m=Chem.MolFromSmiles(a.iso)
        f.append(fp.GetFingerprint(m))
        x.append([D.MolWt(m),D.MolLogP(m),D.TPSA(m),D.NumHDonors(m),D.NumHAcceptors(m),D.NumRotatableBonds(m),
                  D.RingCount(m),D.FractionCSP3(m),a.flow,a.sample_ul*a.rho,a.load_ul,
                  *[float(a.solvent==s) for s in ['DCM','MeOH','H2O','PE','EA']]])
    tan=np.array([DataStructs.BulkTanimotoSimilarity(g,f) for g in f])
    x=np.asarray(x,float)
    assert np.isfinite(x).all() and np.isfinite(tan).all() and np.allclose(np.diag(tan),1)
    return x,tan

def splits(el,seed,scaffold):
    n=len(el)
    k=5 if n>=25 else 3
    if n<15:raise ValueError('insufficient eligible parents')
    if scaffold:
        groups={}
        for i,s in enumerate(el.scaffold):groups.setdefault(s,[]).append(i)
        assert len(groups)>=k
        bins=[[] for _ in range(k)]
        for key in sorted(groups,key=lambda v:(-len(groups[v]),v)):
            min(bins,key=len).extend(groups[key])
        for b in bins:
            train=np.setdiff1d(np.arange(n),b)
            val=np.array(sorted(b))
            assert not set(el.scaffold.iloc[train])&set(el.scaffold.iloc[val])
            yield train,val
    else:
        yield from KFold(k,shuffle=True,random_state=seed).split(el)

def ordered(a):
    # Orthogonal projection to 0 <= V1 <= V2.
    a=np.asarray(a,dtype=float)
    return np.maximum(0,np.where(a[...,0,None]>a[...,1,None],a.mean(axis=-1,keepdims=True),a))

def actions(q):
    return [(a,) for a in range(q)]+list(combinations(range(q),2))

def coords(a):return np.array([[i*2,i*2+1] for i in a]).ravel()

class Predictor:
    def __init__(self,x,tan,train_y,seed):
        self.x=x
        self.t=tan
        self.n=len(train_y)
        self.q=train_y.shape[1]-2
        assert self.n>=10 and self.q>=2
        self.y=train_y
        self.z=np.log1p(train_y).reshape(self.n,-1)
        self.seed=seed
        tr=np.arange(self.n)
        seen=np.zeros(self.n,dtype=int)
        residual=np.empty_like(self.z)
        self.all=actions(self.q)
        self.loss=np.empty((self.n,len(self.all)))
        for k,(i,j) in enumerate(KFold(5,shuffle=True,random_state=seed+101).split(tr)):
            p,_=self.krr(i,j)
            residual[j]=self.z[j]-p
            seen[j]+=1
            r=np.full_like(self.z,np.nan)
            for a,b in KFold(5,shuffle=True,random_state=seed+201+k).split(i):
                pred,_=self.krr(i[a],i[b])
                r[i[b]]=self.z[i[b]]-pred
            assert np.isfinite(r[i]).all()
            for h,act in enumerate(self.all):
                c=coords(act)
                w,b=self.update(r[i],c)
                pred=ordered(np.expm1(p[:,-4:]+(self.z[j][:,c]-p[:,c])@w+b).reshape(-1,2,2))
                self.loss[j,h]=np.abs(pred-self.y[j,-2:]).mean(axis=(1,2))
        assert (seen==1).all()
        self.r=residual
        self.updates={a:self.update(residual,coords(a)) for a in self.all}
        self.perms=[]
        rng=np.random.default_rng(seed+301)
        fixed=(self.q-1,)
        c=coords(fixed)
        self.permutation_indices=[]
        for _ in range(20):
            perm=rng.permutation(self.n)
            self.permutation_indices.append(perm)
            shifted=residual.copy()
            shifted[:,c]=residual[perm][:,c]
            self.perms.append(self.update(shifted,c))
        self.ols={}
        for a in [fixed,(self.q-1,self.q-2)]:
            self.ols[a]=np.stack([np.linalg.lstsq(np.c_[np.ones(self.n),self.y[:,a,e]],self.y[:,-2:,e],
                                                    rcond=None)[0] for e in [0,1]])
        self.ratio=[]
        for e in [0,1]:
            t=self.y[:,fixed[0],e]
            self.ratio.append(np.median(self.y[t>0,-2:,e]/t[t>0,None],axis=0))
        self.ratio=np.asarray(self.ratio).T
        self.median=np.median(self.y[:,-2:],axis=0)
        self.tree=ExtraTreesRegressor(n_estimators=200,min_samples_leaf=2,max_features=1.0,random_state=seed,n_jobs=1)
        self.tree.fit(x[tr],self.z[:,-4:])
        test=np.arange(self.n,len(x))
        self.base,self.sim=self.krr(tr,test)
        self.tree_pred=ordered(np.expm1(self.tree.predict(x[test])).reshape(-1,2,2))
        assert np.isfinite(self.loss).all() and np.isfinite(self.ratio).all()

    def krr(self,i,j):
        # KRR centered on training means only. A test row never changes another's prediction.
        xi=self.x[i]
        sd=xi.std(axis=0)
        good=sd>1e-10
        def k(a):
            delta=(self.x[a][:,None,good]-xi[None,:,good])/sd[good]
            rbf=np.exp(-0.5*np.square(delta).mean(axis=-1))
            return 0.5*(rbf+self.t[np.ix_(a,i)])
        train_kernel=k(i)
        test_kernel=k(j)
        center=self.z[i].mean(axis=0)
        coeff=np.linalg.solve(train_kernel+0.25*np.eye(len(i)),self.z[i]-center)
        return test_kernel@coeff+center,test_kernel

    @staticmethod
    def update(r,c):
        # Linear residual projection with covariance regularization.
        x,y=r[:,c],r[:,-4:]
        xc=x-x.mean(axis=0)
        yc=y-y.mean(axis=0)
        gram=xc.T@xc
        m=np.diag(gram)>1e-12
        w=np.zeros((len(c),4))
        w[m]=np.linalg.solve(gram[np.ix_(m,m)]+0.1*np.diag(np.diag(gram)[m]),xc[:,m].T@yc)
        return w,y.mean(axis=0)-x.mean(axis=0)@w

    def risk(self,j,first=None,obs=None):
        d=2*(1-self.sim[j])
        if first is not None:
            assert np.shape(obs)==(2,)
            v=self.z[:,coords((first,))]
            sd=v.std(axis=0); use=sd>1e-10
            d=d+np.square((v[:,use]-np.log1p(obs)[use])/sd[use]).sum(axis=1)
        close=np.argsort(d,kind='stable')[:12]
        return (self.loss.mean(axis=0)+self.loss[close].mean(axis=0))/2

    def select(self,j,strategy,query):
        # Only this function can request labels, one at a time, from a new oracle per trajectory.
        q=self.q
        if strategy in ['median0','structure0','trees0']:return ()
        if strategy in ['fixed','ols','median','copy','scale','perm','ols_095','ols_105']:
            a=(q-1,)
        elif strategy in ['fixed2','ols2']:a=(q-1,q-2)
        elif strategy in ['global','global2']:
            u=self.loss.mean(axis=0)
            a=self.all[np.argmin(u[:q]) if strategy=='global' else q+np.argmin(u[q:])]
        elif strategy in ['active','planned2','feedback2']:
            u=self.risk(j)
            first=int(np.argmin(u[:q]))
            if strategy=='active':a=(first,)
            else:
                if strategy=='feedback2':
                    y=query(first)
                    u=self.risk(j,first,y)
                idx=min([k for k in range(q,len(self.all)) if first in self.all[k]],key=lambda k:u[k])
                second=next(x for x in self.all[idx] if x!=first)
                if strategy=='feedback2':
                    query(second)
                    return first,second
                a=(first,second)
        elif isinstance(strategy,tuple):a=strategy
        else:raise KeyError(strategy)
        for k in a:query(k)
        return tuple(a)

    def predict(self,j,strategy,a,visible,perm=-1):
        p=self.base[j]
        base=ordered(np.expm1(p.reshape(-1,2)))
        if strategy=='median0':return self.median
        if strategy=='structure0':return base[-2:]
        if strategy=='trees0':return self.tree_pred[j]
        v=np.stack([visible[k] for k in a])
        if strategy in ['ols','ols2','ols_095','ols_105']:
            factor={'ols_095':0.95,'ols_105':1.05}.get(strategy,1.)
            return ordered(np.stack([np.r_[1.,v[:,e]*factor]@self.ols[a][e] for e in [0,1]],axis=1))
        if strategy=='copy':return np.tile(v[0],(2,1))
        if strategy=='median':return ordered(self.ratio*v[0])
        if strategy=='scale':
            assert base[a[0]].sum()>0
            return ordered(base[-2:]*v[0].sum()/base[a[0]].sum())
        act=tuple(sorted(a))
        c=coords(act)
        residual=np.log1p(np.stack([visible[k] for k in act])).ravel()-p[c]
        w,b=self.perms[perm] if strategy=='perm' else self.updates[act]
        return ordered(np.expm1(p[-4:]+residual@w+b).reshape(2,2))

    def run(self,j,method,reveal,override=None,perm=-1):
        visible={}
        def query(k):
            assert 0<=k<self.q and k not in visible and len(visible)<2
            x=reveal(k)
            visible[k]=x
            return x
        a=self.select(j,override if override is not None else method,query)
        assert tuple(visible)==a
        pred=self.predict(j,method,a,visible,perm=perm)
        assert np.isfinite(pred).all() and (pred>=0).all() and (pred[:,1]>=pred[:,0]).all()
        return a,visible,pred

    def archive(self):
        return dict(x=self.x,tanimoto=self.t,train_y=self.y,inner_loss=self.loss,oof_residual=self.r,
                    permutation_indices=self.permutation_indices,base_log=self.base,sim=self.sim,
                    tree_pred=self.tree_pred,ols1=self.ols[(self.q-1,)],ols2=self.ols[(self.q-1,self.q-2)],
                    ratio=self.ratio,median=self.median)

def protocols(q):
    for method in ['median0','structure0','trees0','ols','median','copy','scale','fixed','global','active',
                   'ols2','fixed2','global2','planned2','feedback2','ols_095','ols_105']:
        yield method,None,-1,1.
    for h,a in enumerate(actions(q)):
        n=q if len(a)==1 else q*(q-1)//2
        yield 'random' if len(a)==1 else 'random2',a,h,1/n
    for h in range(20):yield 'perm',None,h,1/20
