"""Small preflight, including leakage and action trace checks. Never prints held-out ranks."""
import numpy as np
import pandas as pd
from panels import panel,entry,DOMAINS,sha,P
from methods import Predictor,features,splits,protocols,ordered,actions
assert np.allclose(ordered([[3,1],[-2,1],[-1,-2]]),[[2,2],[0,1],[0,0]])
print('Protocol hash',sha(P))
for d in [*DOMAINS,'4g_short']:
    el,y,ids,_,_=panel(d)
    x,t=features(el)
    assert len(np.unique(ids))==ids.size
    for scaffold in [False,True]:
        bags=list(splits(el,157,scaffold))
        assert sorted(np.concatenate([j for _,j in bags]))==list(range(len(el)))
        for i,j in bags:assert not set(el.pid.iloc[i])&set(el.pid.iloc[j]) and len(i)>=10
    print('PASS allowed IDs and grouped splits',d,len(el),'scaffold sizes',[len(j) for i,j in bags])
    if d!='4g':continue
    i,j=next(splits(el,157,False))
    order=np.r_[i,j]
    model=Predictor(x[order],t[np.ix_(order,order)],y[i],157)
    for z,h in enumerate(j[:2]):
        first=[]
        for m,a,k,w in protocols(model.q):
            calls=[]
            def oracle(c):
                assert c<y.shape[1]-2
                calls.append(c)
                return y[h,c].copy()
            act,v,pred=model.run(z,m,oracle,a,k)
            assert tuple(calls)==act and len(calls)<=2
            # Poison every unseen row in this test parent including its two target conditions.
            poison=np.full_like(y[h],np.nan)
            for c in act:poison[c]=y[h,c]
            act2,_,pred2=model.run(z,m,lambda c:poison[c],a,k)
            assert act==act2 and np.array_equal(pred,pred2)
            if m in ['active','planned2','feedback2']:first.append(act[0])
            if m in ['planned2','feedback2','active','global','global2','fixed','fixed2']:
                _,_,pred3=model.run(z,'random',oracle,tuple(sorted(act)),-1)
                assert np.array_equal(pred,pred3)
            if m=='ols':
                fitted=[]
                for e in [0,1]:
                    ax=y[i,-3,e]
                    fitted.append([np.polyval(np.polyfit(ax,y[i,k0,e],1),y[h,-3,e]) for k0 in [-2,-1]])
                assert np.allclose(ordered(np.array(fitted).T),pred)
        assert len(set(first))==1
    print('PASS all strategies, no hidden target access, no unseen probe access, first-match, shared predictor and independent OLS')
print('PASS')
