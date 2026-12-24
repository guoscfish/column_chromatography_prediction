"""One sealed checkpoint per branch. No target accessor is passed to the selector."""
from fit import *
from collections import Counter
from studies.active_learning.numerical import posterior as po
from studies.active_learning.numerical.ivr import select_gradient_ivr

def policy(bank,n,groups,den,cap=0,size=32):
    # Same equations and float64 order as the V2 posterior; only the winner criterion changes.
    bank=np.asarray(bank,dtype=np.float64)
    noise=np.eye(2)
    root,_,_=po._precision_factor(bank[:n],po._precision(1.,bank.shape[-1]),noise)
    cand=po._project(bank[n:],root)
    M=po._reference_moment(cand,po._risk_matrix((.5,.5)),po._reference_probabilities(len(cand),None))
    cand=po._left_whiten(cand,noise)
    S=np.eye(cand.shape[-1])
    q=cand.copy()
    h=q@M
    avail=np.ones(len(cand),bool)
    picked=[]; levels=[]; gains=[]; counts=Counter()
    assert np.isfinite(den).all() and np.min(den)>0
    prev=np.trace(M)
    for j in range(size):
        scores=po._conditional_scores(cand,q,h,noise)
        ok=avail.copy()
        if cap:
            while True:
                ok=avail & np.array([counts[k]<cap for k in groups])
                if np.any(ok):break
                cap+=1
        i=int(np.argmax(np.where(ok,scores/den,-np.inf)))
        assert ok[i]
        po._update(i,cand,S,q,h,noise)
        risk=float(np.einsum('ij,ji->',S,M))
        assert np.isclose(prev-risk,scores[i],rtol=1e-7,atol=1e-11*max(np.trace(M),1e-16))
        prev=risk
        picked.append(i);gains.append(float(scores[i]));levels.append(cap)
        counts[groups[i]]+=1;avail[i]=False
    return picked,gains,levels

def getbank(c,src,L,U,model,r):
    d=src/'bank'
    d.mkdir(exist_ok=True)
    b=d/'J.npy'
    spec={'source':r['fit']['checkpoint_sha256'],'L':digest(c.ids(L)),'U':digest(c.ids(U)),'key':[512,4000037+c.seed],
          'scale':c.scale.tolist(),'uuid':GPU,'input':sha(HERE/'input.sha256')}
    if (d/'seal.json').exists():
        rc=read(d/'seal.json')
        assert rc['spec']==spec and sha(b)==rc['sha']
        return np.load(b)
    budget(75)
    announce('GRADIENT',c.seed,src.name)
    t=time.time()
    raw,_,backend=cuda.current_gradient_bank(model,c,np.r_[L,U],tuple(spec['key']),spec['source'])
    assert raw.shape==(len(L)+len(U),2,512) and np.isfinite(raw).all() and backend['engine']=='row'
    bank=raw/c.scale[None,:,None]
    save_npy(b,bank)
    write(d/'seal.json',{'spec':spec,'sha':sha(b),'backend':backend,'started':t,'seconds':time.time()-t})
    announce('BANK',c.seed,src.name,round(time.time()-t,2))
    return bank

def pick(c,method,j,src,L,U,margin,d):
    assert j>=1 and len(L)==333+32*(j-1) and not set(L)&set(U) and set(L)|set(U)==set(c.train)
    r=read(src/'result.json')
    assert read(src/'spec.json')['train_sample_ids']==c.ids(L)
    ck=src/'best.pt'
    assert sha(ck)==r['fit']['checkpoint_sha256']
    spec={'round':j,'method':method,'source':sha(ck),'script':sha(Path(__file__)),'seed':c.seed,'margin':margin,'floor':c.floor,
          'L':c.ids(L),'U':c.ids(U),'scales':c.scale.tolist()}
    ticket=d/'choice.json'
    if ticket.exists():
        rec=read(ticket)
        assert rec['spec']==spec and rec['id_hash']==digest(rec['ids']) and sha(d/'q50.npy')==rec['q50_hash']
    else:
        budget()
        t=time.time()
        d.mkdir(parents=True,exist_ok=True)
        m=load_model(ck,r['fit']['checkpoint_state_hash'])
        q50=cuda.predict(m,c,U)[:,[1,4]].astype(float)
        assert np.isfinite(q50).all()
        save_npy(d/'q50.npy',q50)
        cost=np.maximum(c.floor,q50[:,1])+10.
        groups=c.group[U]
        gains=levels=[]
        gsec=0.
        if method=='random':
            indices=np.random.default_rng(c.seed+100000*j).choice(len(U),32,replace=False).tolist()
        elif method=='cheap':
            indices=np.argsort(cost,kind='stable')[:32].tolist()
        else:
            t0=time.time()
            bank=getbank(c,src,L,U,m,r)
            gsec=time.time()-t0
            if method=='ivr':
                exact=select_gradient_ivr(bank,L,U)
                indices=exact['selected_candidate_positions']
                alt,gains,levels=policy(bank,len(L),groups,np.ones(len(U)))
                assert alt==indices
                seal(d/'parity.json',{'matched_all_32':True,'indices':indices,'ref':'current_u','sha':sha(src/'bank/J.npy')})
            else:
                assert method in ['cost','safe','cap']
                den={'cost':cost,'safe':cost+margin,'cap':np.ones(len(U))}[method]
                indices,gains,levels=policy(bank,len(L),groups,den,2 if method in ['cap','safe'] else 0)
        idx=U[indices]
        ids=c.ids(idx)
        assert len(set(ids))==len(ids)==32 and set(ids)<=set(spec['U'])
        rec={'spec':spec,'ids':ids,'indices':indices,'id_hash':digest(ids),'q50_hash':sha(d/'q50.npy'),'pred_cost':cost[indices].tolist(),
             'levels':levels,'gains':gains,'groups':groups[indices].tolist(),'time':time.time(),'duration':time.time()-t,'bank_or_load':gsec}
        write(ticket,rec)
    ii=U[rec['indices']]
    assert len(set(ii))==len(ii)==32 and c.ids(ii)==rec['ids']
    return ii

def trajectory(c,method,last,margin):
    L,U=c.L.copy(),c.U.copy()
    y=c.y0.copy()
    src=c.d/'initial'
    for j in range(1,last+1):
        base=c.d/method/f'r{j}'
        take=pick(c,method,j,src,L,U,margin,base)
        # No candidate label conversion until after the ordered batch was sealed.
        selected=reveal(c.ids(take),set(c.ids(U)))
        seal(base/'reveal.json',{'selection':sha(base/'choice.json'),'ids':c.ids(take),'y':selected.tolist(),'flow':flows(c,take)})
        L=np.r_[L,take]
        U=U[~np.isin(U,take)]
        y=np.vstack([y,selected])
        src=base/'fit'
        result=c.fit(src,L,c.val,y,c.yv,c.outer,f'{method}-{j}')
        assert result['fit']['initialization_hash']==read(c.d/'initial/result.json')['fit']['initialization_hash']
        seal(base/'done.json',{'receipt':sha(src/'result.json'),'reveal':sha(base/'reveal.json'),'L':digest(c.ids(L)),'U':digest(c.ids(U))})
def flows(c,ii):
    data=pd.read_csv(bp.SOURCE_DATA,usecols=['sample_id','Flow mL/min']).set_index('sample_id')
    v=data.loc[c.ids(ii),'Flow mL/min'].to_numpy(float)
    assert np.min(v)>0
    return v.tolist()

if __name__=='__main__':
    s=int(sys.argv[1]);first=int(sys.argv[2]);last=int(sys.argv[3]);methods=sys.argv[4:]
    with leased('B-'+str(s)+'-'+str(first)+'-'+str(last)+'-'+','.join(methods)):
        c=Context(s)
        c.start()
        margin=c.calibration()
        failed=[]
        for j in range(first,last+1):
            for m in methods:
                if m in failed:continue
                try:
                    trajectory(c,m,j,margin)
                except TimeoutError:raise
                except Exception as e:
                    import traceback
                    traceback.print_exc()
                    write(c.d/f'failure-{m}-{int(time.time())}.json',{'branch':m,'round':j,'error':repr(e)})
                    failed.append(m)
        if failed:raise RuntimeError(f'failed branches: {failed}')
