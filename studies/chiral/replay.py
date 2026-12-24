"""Closed-loop finite-menu evaluation. Fitted models get only past subjects and the current queried value(s)."""
from __future__ import annotations
from pathlib import Path
import hashlib,json,time,sys,os,itertools
import numpy as np,pandas as pd
from structures import components,split
HERE=Path(__file__).resolve().parent
D=HERE/'results'
REPL=D/'replay'
def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def utility(y,a1):return (np.asarray(y)>=1.3).astype(float) if a1 else np.abs(np.log(y))
def response(y,a1):return np.asarray(y) if a1 else np.log(y)
def weight(k):
 w=np.exp((k-k.max())/.12)
 return w/w.sum()
def arg(scores,exclude=()):
 x=np.round(scores,12)
 if exclude:x[list(exclude)]=-np.inf
 return int(np.argmax(x))
def best_action(u,w,under):
 base=np.max(u[:,under],axis=1) if len(under) else np.zeros(len(u))
 gain=w@np.maximum(u-base[:,None],0)
 return arg(gain,under)
def optimal(u,w,first=None):
 if first is None:
  expected_pair=np.tensordot(w,np.maximum(u[:,:,None],u[:,None,:]),axes=1)
  np.fill_diagonal(expected_pair,-np.inf)
  maximum=np.round(expected_pair,12).max(axis=1)
  first=arg(np.where(maximum==maximum.max(),w@u,-np.inf))
 second=best_action(u,w,[first])
 return first,second
def fit_ridge(k,q,y):
 mu=y.mean(axis=0)
 return mu+q@np.linalg.solve(k+np.eye(len(k)),y-mu)
class ReadOnce:
 """The model observes only the current sample's chosen responses, never an evaluation peer."""
 def __init__(self,values,a1):
  self.__truth=values
  self.chosen=[];self.answer=[];self.a1=a1
 def ask(self,j):
  assert len(self.chosen)<3 and j not in self.chosen and 0<=j<len(self.__truth)
  assert not self.a1 or not self.answer or self.answer[-1]<1.3
  self.chosen.append(int(j))
  x=float(self.__truth[j]);self.answer.append(x)
  return x
class Policy:
 def __init__(self,y,k,groups,a1,seed):
  self.a1=a1
  self.Y=y.copy();self.U=utility(y,a1);self.R=response(y,a1)
  self.K=k.copy();self.g=groups.copy();self.seed=seed
  self.n,self.p=self.Y.shape
  assert self.n==len(k) and self.K.shape==(self.n,self.n) and np.isfinite(y).all()
  self.w0=np.ones(self.n)/self.n
  self.h=.35 if a1 else .12
  # Inner grouped cross-fit residuals and conditional-policy utility under every forced first.
  yall=np.column_stack([self.R,self.U])
  oof=np.zeros_like(yall);self.look=np.full_like(self.U,np.nan)
  f=split(self.g,seed+13077)
  for t in np.unique(f):
   tr=np.flatnonzero(f!=t);va=np.flatnonzero(f==t)
   assert not set(self.g[tr])&set(self.g[va])
   oof[va]=fit_ridge(self.K[np.ix_(tr,tr)],self.K[np.ix_(va,tr)],yall[tr])
   for i in va:
    w=weight(k[i,tr])
    for a in range(self.p):
     self.look[i,a]=self.U[i,a]
     if self.a1 and self.U[i,a]:continue
     b=self.update(w,[a],[self.Y[i,a]],idx=tr)
     self.look[i,a]=max(self.U[i,a],self.U[i,b])
  assert np.isfinite(self.look).all()
  self.res=yall-oof
  self.yp=yall
  self.sims=[]; self.perm_log=[]
  for trial in range(20):
   rng=np.random.default_rng([seed,trial,1705])
   shuffled=self.R.copy()
   for j in range(self.p):
    strata=[0,1] if a1 else [0]
    for value in strata:
     group=np.flatnonzero(self.U[:,j]==value) if a1 else np.arange(self.n)
     perm=rng.permutation(group)
     shuffled[group,j]=self.R[perm,j]
     assert np.allclose(np.sort(shuffled[group,j]),np.sort(self.R[group,j]))
     self.perm_log.append(dict(trial=trial,first=j,status=value if a1 else 'all',n=len(group),unique=len(set(self.R[group,j])),moved=int((shuffled[group,j]!=self.R[group,j]).sum())))
   self.sims.append(shuffled)
 def update(self,w,chosen,answers,mode='full',idx=None,shuf=None):
  train=slice(None) if idx is None else idx
  U=self.U[train]
  R=self.R[train] if shuf is None else self.sims[shuf]
  ok=(U[:,chosen].sum(axis=1)==0) if self.a1 else np.ones(len(U),bool)
  ww=w.copy()
  if self.a1:
   assert np.all(np.array(answers)<1.3)
   if ok.sum()<2:return best_action(U,w,chosen)
   ww[~ok]=0
  if mode!='threshold':
   loglike=np.zeros(len(ww))
   for j,x in zip(chosen,answers):
    z=response(x,self.a1)
    col=R[:,j]
    if mode=='unsigned':z,col=abs(z),np.abs(col)
    if mode=='coarse':
     z,col=np.sign(z),np.sign(col)
     loglike+=np.where(col==z,0,-np.inf)
    elif np.ptp(col[ok])>1e-12:
     loglike-=.5*((col-z)/self.h)**2
   if not np.isfinite(loglike[ok]).any():return best_action(U,w,chosen)
   ww*=np.exp(np.minimum(loglike-np.max(loglike[ok]),0))
  if ww.sum()<=0:return best_action(U,w,chosen)
  ww/=ww.sum()
  threshold=float(max(utility(answers,self.a1)))
  return arg(ww@np.maximum(U-threshold,0),chosen)
 def ridge(self,q,chosen,answers,numeric):
  j=chosen[0]
  pred=fit_ridge(self.K,q,self.yp)
  m=self.U[:,j]==0 if self.a1 else np.ones(self.n,dtype=bool)
  e=self.res[m]
  if not len(e):return arg(pred[self.p:],chosen)
  mu=e.mean(axis=0);corrected=pred[self.p:]+mu[self.p:]
  if numeric and len(e)>2:
   v=e[:,j]-mu[j];rest=e[:,self.p:]-mu[self.p:]
   cov=v@rest;var=v@v;vy=(rest**2).sum(0)
   slope=np.where(np.abs(cov)>=.20*np.sqrt(var*vy),.5*cov/max(var,1e-12),0)
   corrected+=slope*(response(answers[0],self.a1)-pred[j]-mu[j])
  return arg(corrected,chosen)
 def decide(self,q,method,chosen,answers):
  w=self.w0 if method.startswith('fixed') else weight(q)
  if not chosen:
   if method in ('fixed_greedy','struct_greedy','greedy_feedback','struct_simple'):
    return arg(w@self.U)
   if method in ('planned','planned_static'):return arg(w@self.look)
   return optimal(self.U,w)[0]
  if method in ('fixed_pair','fixed_greedy','struct_static','struct_greedy','planned_static','binary'):
   # Binary only sees failure. A precomputed optimal continuation is the exact same branch.
   return best_action(self.U,w,chosen)
  if method=='struct_simple':return arg(w@self.U,chosen)
  if method in ('ridge_static','ridge_update'):
   return self.ridge(q,chosen,answers,numeric=method=='ridge_update')
  mode={'coarse':'coarse','unsigned':'unsigned','threshold':'threshold'}.get(method,'full')
  sim=int(method[4:]) if method.startswith('perm') else None
  return self.update(w,chosen,answers,mode=mode,shuf=sim)
def methods(a1):
 return ['fixed_pair','fixed_greedy','fixed_feedback','struct_simple','struct_greedy','struct_static','feedback','greedy_feedback','ridge_static','ridge_update','planned_static','planned']+(['binary','coarse'] if a1 else ['threshold','unsigned'])+['perm%02d'%i for i in range(20)]
def single(model,q,truth,method):
 subject=ReadOnce(truth,model.a1)
 for _ in range(3):
  # The binary or prearranged branch after failure never receives the numerical response.
  binary=method in ('binary','fixed_pair','fixed_greedy','struct_static','struct_greedy','struct_simple','planned_static','ridge_static')
  a=model.decide(q,method,list(subject.chosen),[] if binary else list(subject.answer))
  r=subject.ask(a)
  if model.a1 and r>=1.3:break
 return subject.chosen,subject.answer
def panels():
 a1=pd.read_csv(D/'A1_matrix.csv',index_col=0).sort_index()
 a2=pd.read_csv(D/'A2_alpha_SI_matrix.csv',index_col=0).dropna().sort_index()
 az=pd.read_csv(D/'A2_alpha_Z_matrix.csv',index_col=0).dropna().sort_index()
 st=pd.read_csv(D/'structure_keys.csv',index_col=0,keep_default_na=False)
 return {'A1':a1,'A2':a2,'A2_Z':az,'A2_SI32':a2.loc[az.index],'A2_noOverlap':a2.loc[~a2.index.isin(a1.index)],'A2_noRolipram':a2.drop('Rolipram'),'A1_noFlag':a1.loc[st.loc[a1.index,'count_discrepancy']=='']}
def configs():
 for panel in ['A1','A2']:
  for s in [157,887,2357]:yield panel,s,'primary'
  for regime in ['strict','parent']:yield panel,157,regime
 for panel in ['A2_Z','A2_SI32','A2_noOverlap','A2_noRolipram','A1_noFlag']:yield panel,157,'primary'
def run(panel,seed,regime,smoke=False):
 start=time.time();m=panels()[panel];labels=m.columns.tolist();a1=panel.startswith("A1")
 path=REPL/('%s_%d_%s%s'%(panel,seed,regime,'_smoke' if smoke else ''))
 path.mkdir(parents=True,exist_ok=True)
 files=['raw.sha256','protocol_v1.json','protocol_v2.json','source_check.py','structures.py',
        'replay.py','results/structure_keys.csv','results/structural_similarity.csv']
 conf=dict(panel=panel,seed=seed,regime=regime,smoke=smoke,
           sources={p:digest(HERE/p) for p in files},matrix=hashlib.sha256(m.to_csv().encode()).hexdigest())
 if (path/'config.json').exists() and (path/'receipt.json').exists():
  if json.loads((path/'config.json').read_text())==conf:
   r=json.loads((path/'receipt.json').read_text())
   if all((path/f).is_file() and digest(path/f)==h for f,h in r['hashes'].items()):
    print('resume',path)
    return
 (path/'config.json').write_text(json.dumps(conf,indent=2))
 tab=pd.read_csv(D/'structure_keys.csv',index_col=0,keep_default_na=False).loc[m.index]
 sim=pd.read_csv(D/'structural_similarity.csv',index_col=0).loc[m.index,m.index].values
 groups=components(tab,sim,regime);folds=split(groups,seed)
 rows=[];meta=[];permlog=[]
 for f in np.unique(folds):
  tr=np.flatnonzero(folds!=f);te=np.flatnonzero(folds==f)
  assert not set(tab.parent.iloc[tr])&set(tab.parent.iloc[te])
  assert not set(groups[tr])&set(groups[te])
  if regime!='parent':assert np.max(sim[np.ix_(tr,te)])<(.4 if regime=='strict' else .5)
  train=m.values[tr].copy()
  model=Policy(train,sim[np.ix_(tr,tr)],groups[tr],a1,seed+103*int(f))
  permlog.extend([dict(**r,fold=f,action=labels[r['first']]) for r in model.perm_log])
  for i in te:
   q=sim[i,tr].copy()
   info=dict(name=m.index[i],fold=f,group=int(groups[i]),ntrain=len(tr),max_similarity=q.max())
   meta.append(dict(**info,parent=tab.parent.iloc[i],nearest=m.index[tr[q.argmax()]]))
   prev={}
   for method in methods(a1):
    chosen,observed=single(model,q,m.values[i],method)
    prev[method]=chosen
    row=dict(**info,policy=method,n=len(chosen))
    for j,(a,y) in enumerate(zip(chosen,observed),1):
     row['a'+str(j)]=labels[a];row['y'+str(j)]=y
    rows.append(row)
   assert all(prev[name][0]==prev['struct_static'][0] for name in ['feedback','ridge_update','ridge_static',*['perm%02d'%t for t in range(20)]])
   assert prev['fixed_pair'][0]==prev['fixed_feedback'][0] and prev['planned'][0]==prev['planned_static'][0]
   if a1:assert prev['binary']==prev['struct_static']
   if smoke:break
  if smoke:break
 for name,records in [('actions',rows),('split',meta),('shuffle_audit',permlog)]:
  p=path/(name+'.csv')
  pd.DataFrame(records).to_csv(path/(name+'.tmp'),index=False)
  os.replace(path/(name+'.tmp'),p)
 receipt=dict(n=len(meta),n_actions=len(rows),seconds=time.time()-start,hashes={p.name:digest(p) for p in [path/'config.json',*path.glob('*.csv')]})
 (path/'receipt.tmp').write_text(json.dumps(receipt,indent=2))
 os.replace(path/'receipt.tmp',path/'receipt.json')
 print(path,receipt['n'],receipt['n_actions'],round(receipt['seconds'],2),flush=True)
if __name__=='__main__':
 if '--smoke' in sys.argv:
  for p in ['A1','A2']:run(p,157,'primary',True)
 else:
  for args in configs():run(*args)
