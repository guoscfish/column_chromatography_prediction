"""Evaluate only sealed rollouts. Positive paired gain always favors the policy named first."""
import numpy as np,pandas as pd, itertools
from replay import D,REPL,panels,configs,digest,utility,json
def stats(x,folds):
 v=np.array(x,dtype=float)
 rng=np.random.default_rng(33221)
 q=np.quantile(v[rng.integers(0,len(v),(5000,len(v)))].mean(axis=1),[.025,.975])
 loo=(v.sum()-v)/(len(v)-1)
 byf={f'drop_fold{f}':v[folds!=f].mean() for f in np.unique(folds)}
 return dict(positive=int((v>1e-10).sum()),negative=int((v< -1e-10).sum()),tied=int((abs(v)<=1e-10).sum()),gain=v.mean(),median=np.median(v),ci_low=q[0],ci_high=q[1],min_drop_one=loo.min(),max_drop_one=loo.max(),min_drop_fold=min(byf.values()),max_drop_fold=max(byf.values()),**byf)
def score(p,s,r,m):
 path=REPL/f'{p}_{s}_{r}'
 a1=p.startswith('A1');info=dict(panel=p,seed=s,regime=r)
 receipt=json.loads((path/'receipt.json').read_text())
 assert all(digest(path/n)==h for n,h in receipt['hashes'].items())
 a=pd.read_csv(path/'actions.csv')
 # Post hoc access to the complete panel for utility, random expectations and the ceiling.
 Y=m.values; U=utility(Y,a1)
 oracle=U.max(axis=1)
 random=np.column_stack([U[:,list(itertools.combinations(range(m.shape[1]),k))].max(axis=-1).mean(axis=-1) for k in (1,2,3)])
 idx=a[a.policy=='struct_static'][['name','fold','group']].set_index('name').loc[m.index]
 ar=idx.reset_index();ar['policy']='random_exact'
 for k in range(3):ar['u'+str(k+1)]=random[:,k]
 chosen=a[['y1','y2','y3']].ffill(axis=1).to_numpy()
 u=np.maximum.accumulate(utility(chosen,a1),axis=1)
 a[['u1','u2','u3']]=u
 if not a1:
  sel=chosen[np.arange(len(a)),utility(chosen[:,:2],False).argmax(axis=1)]
  a['alpha_best_two']=sel
  a['elution_R']=np.where(sel==1,'unresolved',np.where(sel>1,'last','first'))
  a['outside_author_band']=~pd.Series(sel).between(.95,1.05)
 z=pd.concat([a,ar],ignore_index=True)
 z['oracle']=z.name.map(dict(zip(m.index,oracle)))
 for n in (1,2,3):
  z['metric'+str(n)]=z['u'+str(n)] if a1 else z.oracle-z['u'+str(n)]
  assert min(z['metric'+str(n)])>=-1e-10
 z['score']=z.u2
 z['trials2']=2-z.u1 if a1 else 2
 z['trials3']=3-z.u1-z.u2 if a1 else 3
 sums=[];pairs=[];allz=z.assign(**info)
 main=z[~z.policy.str.startswith('perm')].copy()
 perms=z[z.policy.str.startswith('perm')].groupby('name')[['metric1','metric2','metric3','score','u1','u2','u3','trials2','trials3','oracle','fold']].mean().reset_index().assign(policy='perm_mean')
 main=pd.concat([main,perms],ignore_index=True)
 for policy,g in pd.concat([z,perms],ignore_index=True).groupby('policy'):
  rec=dict(**info,policy=policy,n=len(g),mean_oracle=g.oracle.mean(),metric1=g.metric1.mean(),metric2=g.metric2.mean(),metric3=g.metric3.mean(),mean_trials2=g.trials2.mean(),mean_trials3=g.trials3.mean())
  if a1:
   rec.update(h1=g.u1.sum(),h2=g.u2.sum(),h3=g.u3.sum(),reachable=g.oracle.sum(),rescue2=(g.u2-g.u1).sum(),conditional_rescue=(g.u2-g.u1).sum()/(1-g.u1).sum(),among_reachable=g.u2.sum()/g.oracle.sum(),headroom=(g.oracle-g.u2).sum())
  else:
   if policy=='random_exact':
    maxima=U[:,list(itertools.combinations(range(m.shape[1]),2))].max(axis=-1)
    hits=np.isclose(maxima,oracle[:,None],rtol=0,atol=1e-10).mean(axis=1)
    dirs=[np.nan]*3
   else:
    dst=z[z.policy.str.startswith('perm')] if policy=='perm_mean' else g
    hits=dst.assign(hit=dst.metric2.abs()<1e-10).groupby('name').hit.mean().loc[m.index].to_numpy()
    dirs=[(dst.elution_R==xx).sum()*len(m)/len(dst) for xx in ('first','last','unresolved')]
   nonflat=np.ptp(U,axis=1)>1e-10
   rec.update(mean_best2=g.u2.mean(),at_oracle=hits.sum(),best2_accuracy=hits.mean(),nonflat=int(nonflat.sum()),nonflat_at_oracle=hits[nonflat].sum(),nonflat_accuracy=hits[nonflat].mean(),R_first=dirs[0],R_last=dirs[1],unresolved=dirs[2])
  sums.append(rec)
 x=main.pivot(index='name',columns='policy',values='score').loc[m.index]
 pairlist=[('feedback','struct_static'),('feedback','fixed_pair'),('feedback','fixed_greedy'),('feedback','perm_mean'),('struct_static','fixed_pair'),('fixed_feedback','fixed_pair'),('ridge_update','ridge_static'),('planned','planned_static'),('planned','greedy_feedback'),('greedy_feedback','struct_greedy')]
 if a1:pairlist+=[('binary','struct_static'),('coarse','struct_static'),('feedback','coarse')]
 else:pairlist+=[('unsigned','struct_static'),('threshold','struct_static'),('feedback','threshold'),('feedback','unsigned')]
 for i,j in pairlist:
  pairs.append(dict(**info,policy=i,baseline=j,n=len(x),**stats(x[i]-x[j],idx.fold.values)))
 y=main[main.policy=='feedback'].set_index('name').loc[m.index]
 byname=idx.copy()
 byname['first']=y.a1;byname['observed']=y.y1
 byname['second_static']=main[main.policy=='struct_static'].set_index('name').a2
 byname['second_feedback']=y.a2
 byname['switched']=(byname.second_static!=byname.second_feedback)&y.a2.notna()
 byname['visible2_static']=main[main.policy=='struct_static'].set_index('name').y2
 byname['visible2_feedback']=y.y2
 byname['static_score']=x.struct_static;byname['feedback_score']=x.feedback
 byname['fixed_score']=x.fixed_pair;byname['gain']=x.feedback-x.struct_static;byname['oracle']=oracle
 byname['optimal_actions']=[' '.join(m.columns[np.isclose(row,row.max(),atol=1e-10,rtol=0)]) if row.max()>0 else '' for row in U]
 byname['first_state']=np.select([y.y1>=1.3,y.y1==-1,y.y1==0],['hit','floor','zero'],default='partial') if a1 else np.select([y.y1==1,y.y1<1],['equal','R_first'],default='R_last')
 byname['nearest_similarity']=y.max_similarity
 byname=byname.reset_index().assign(**info)
 return sums,pairs,allz,byname
if __name__=='__main__':
 ps=panels()
 sums=[];pairs=[];actions=[];subjects=[]
 for p,s,r in configs():
  v,w,a,b=score(p,s,r,ps[p])
  sums+=v;pairs+=w;actions.append(a);subjects.append(b)
 sm=pd.DataFrame(sums)
 sm.to_csv(D/'summary.csv',index=False)
 pr=pd.DataFrame(pairs);pr.to_csv(D/'paired.csv',index=False)
 ac=pd.concat(actions,ignore_index=True);ac.to_csv(D/'actions_all.csv',index=False)
 sb=pd.concat(subjects,ignore_index=True);sb.to_csv(D/'subjects_all.csv',index=False)
 for p in ['A1','A2']:
  print('\n',p)
  def main(x):return x[(x.panel==p)&(x.seed==157)&(x.regime=='primary')]
  clean=main(sm);dist=clean[clean.policy.str.match('perm[0-9]')].metric2
  print('permutations',dist.agg(['min','mean','max']).to_dict())
  cols=['policy','metric1','metric2','metric3']+(['h1','h2','h3','reachable','rescue2','conditional_rescue','headroom'] if p=='A1' else ['mean_best2','mean_oracle','at_oracle','R_first','R_last','unresolved'])
  print(clean[~clean.policy.str.match('perm[0-9]')][cols].round(5).to_string(index=False))
  print(main(pr)[['policy','baseline','positive','negative','gain','ci_low','ci_high','min_drop_fold','max_drop_fold']].round(5).to_string(index=False))
  print(main(sb).groupby('first_state').agg(n=('name','count'),switched=('switched','sum'),static=('static_score','sum'),feedback=('feedback_score','sum'),reachable=('oracle','sum')).to_string())
  print(main(sb).query('abs(gain)>1e-10')[['name','first','observed','second_static','second_feedback','gain']].to_string(index=False))
  main(sb).to_csv(D/(p+'_subjects.csv'),index=False)
  main(ac).to_csv(D/(p+'_actions.csv'),index=False)
