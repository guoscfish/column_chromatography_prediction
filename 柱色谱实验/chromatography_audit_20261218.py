#!/usr/bin/env python3
"""复算柱色谱开发集对照、分层和方向诊断。只读项目内脱敏记录，不访问封存测试或原始模型请求。
用法：python3 chromatography_audit_20261218.py /path/to/column_chromatography_prediction
默认打印 JSON。加 --proposals 输出首轮三份候选名单及其散列，不训练或揭示新标签。
需要本机 research 下未提交的实验文件。Python 3.9 以上，无第三方依赖。
"""
import sys, json, csv, math, hashlib
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, median

if not __debug__:
    raise RuntimeError("校验依赖 assert，请勿启用 -O")
root=Path(sys.argv[1] if len(sys.argv)>1 else '.').expanduser().resolve()
r=root/'research'
h=r/'astra63_handoff_20261215'
d=r/'astra63_decision_audit_20261216'
b=d/'B'
seeds=[157,887,2357,6101,12203]
key='combined_normalized_rmse'
report={'seeds':seeds,'files':{}}
def data(p):
    raw=p.read_bytes()
    report['files'][str(p.relative_to(root))]=hashlib.sha256(raw).hexdigest()
    return raw.decode('utf-8-sig')
def table(p):
    return list(csv.DictReader(data(p).splitlines(keepends=True)))
def read(p):
    return json.loads(data(p))
def manifest(p,base):
    lines=data(p/'SHA256SUMS').splitlines()
    for line in lines:
        digest,name=line.split('  ',1)
        f=(base/name).resolve()
        assert root in f.parents
        assert hashlib.sha256(f.read_bytes()).hexdigest()==digest, f
    return len(lines)
report['manifest_entries']={p.name:manifest(p,base) for p,base in
     [(h,root),(h/'execution',root),(h/'continuation',root),(h/'plus3',root),(d/'A',d/'A'),(b,b)]}
main=read(h/'continuation/results.json')
extra=read(h/'plus3/results.json')
prefix=table(r/'purellm_astra63_20261215/results/rounds.csv')
historical=table(r/'scientific_ivr_complementarity_20261212/tables/curves.csv')
v3=table(root/'studies/active_learning/numerical_al_v3_long_horizon_20261129/reports/sealed_L1485/per_round.csv')
old=table(r/'scientific_ivr_generalization_20261213/strata/aggregate/curves.csv')
T=defaultdict(dict)
checkpoint={}
for p in prefix:
    if p['arm']!='6.3 Astra/xhigh': continue
    s,L=int(p['seed']),int(p['budget'])
    for a in ('Astra','Astra-IVR'):
        T[a,s][L]=float(p[key])
        checkpoint[a,s,L]=p['checkpoint_sha256']
for p in historical:
    s,L=int(p['seed']),int(p['budget'])
    if L==333:assert p['checkpoint_sha256']==checkpoint['Astra',s,333]
    if p['strategy']=='N':
        T['IVR',s][L]=float(p[key])
        checkpoint['IVR',s,L]=p['checkpoint_sha256']
    if p['strategy']=='S3N':T['Astra62-IVR',s][L]=float(p[key])
for p in v3:
    a,s,L=p['method'],int(p['seed']),int(p['active_labels'])
    if L>749: continue
    if L==333:assert p['checkpoint_sha256']==checkpoint['Astra',s,333]
    if a=='gradient_ivr32':
        if L<=653:
            assert abs(T['IVR',s][L]-float(p[key]))<1e-10
            assert checkpoint['IVR',s,L]==p['checkpoint_sha256']
        a='IVR'
    T[a,s][L]=float(p[key])
v5_dir=r/'scientific_ivr_complementarity_20261212/evidence/v5'
for run in ['hybrid','residual']:
    for p in table(v5_dir/run/'rounds.csv'):
        a,s,L='v5_'+p['method'],int(p['seed']),int(p['active_labels'])
        if L>749: continue
        if L==333:assert abs(T['Astra',s][333]-float(p[key]))<1e-9
        T[a,s][L]=float(p[key])
G={}
groups=['seen_L333','absent_L333']
for p in old:
    if p['arm']=='N' and p['group'] in ('seen','u_only'):
        G['IVR',int(p['seed']),int(p['budget']),groups[int(p['group']=='u_only')]]=(int(p['rows']),float(p['row_nrmse']))
for s in seeds:
    proof=read(h/'execution/proof'/f'{s}.json')
    assert proof['test_truth_access_count']==0
    for a in ('Astra','Astra-IVR'):
        for group,z in proof['L429_strata'].items():
            G[a,s,429,group]=(z['rows'],z[key])
assert len(main['nodes'])==70 and len(extra['nodes'])==50
nodes=main['nodes']+[p for p in extra['nodes'] if p['budget']>653]
assert len(nodes)==85
for p in sorted(nodes,key=lambda x:x['budget']):
    a={'S':'Astra','N':'Astra-IVR'}[p['arm']]
    s,L=p['seed'],p['budget']
    assert p['test_truth_access_count']==0 and p['new_fits']==1
    assert p['source_checkpoint_sha256']==checkpoint[a,s,L-32] and L not in T[a,s]
    checkpoint[a,s,L]=p['checkpoint_sha256']
    T[a,s][L]=p['development'][key]
    for g in groups:
        z=p['strata'][g]
        assert z['mask_sha256']==main['analysis']['strata'][g]['support'][str(s)]['mask_sha256']
        G[a,s,L,g]=(z['rows'],z[key])
for p in extra['nodes']:
    assert p['checkpoint_sha256']==checkpoint['Astra',p['seed'],p['budget']]
for p in table(h/'plus3/metrics.csv'):
    s,L=int(p['seed']),int(p['budget'])
    assert abs(float(p['NRMSE'])-T['Astra',s][L])<1e-9
    assert p['checkpoint_sha256']==checkpoint['Astra',s,L]
for (a,s,L,g),(n,x) in G.items():
    assert n==G['Astra',s,429,g][0]
    assert abs(math.sqrt(sum(G[a,s,L,k][0]*G[a,s,L,k][1]**2 for k in groups)/416)-T[a,s][L])<5e-7
def grid(l,u):return range(l,u+1,32)
def auc(v,l=333,u=653):
    return mean((v[t]+v[t+32])/2 for t in range(l,u,32))
def stats(v):
    return dict(mean=mean(v),median=median(v),individual=v,negative=sum(x<0 for x in v),
                leave_one_out=[mean(v[:j]+v[j+1:]) for j in range(len(v))])
arms=list(dict.fromkeys(a for a,s in T))
report['curves']={a:{s:T[a,s] for s in seeds} for a in arms}
report['summary']={}
for a in arms:
    line=report['summary'][a]={}
    for l,u in [(333,429),(333,653),(429,493),(429,653),(653,749),(333,749)]:
        if u>max(T[a,seeds[0]]):continue
        line[f'{l}-{u}']=stats([auc(T[a,s],l,u) for s in seeds])
        line[str(u)]=stats([T[a,s][u] for s in seeds])
    line['first045']=[min((t for t in grid(333,653) if T[a,s][t]<=.45),default=None) for s in seeds]
for a,x in [('Astra','S'),('Astra-IVR','N')]:
    for s in seeds:
        for t in grid(333,653):
            assert abs(T[a,s][t]-main['analysis']['curves'][str(s)][x][str(t)])<1e-10
report['comparisons']={}
for a,c in [('Astra-IVR','IVR'),('Astra','IVR'),('Astra-IVR','Astra'),('Astra-IVR','Astra62-IVR'),
            ('Astra','hybrid'),('Astra-IVR','hybrid'),('Astra-IVR','v5_hybrid_k3')]:
    temp=report['comparisons'][a+' minus '+c]={}
    for l,u in [(333,653),(429,493),(429,653),(653,749),(333,749)]:
        if min(max(T[a,seeds[0]]),max(T[c,seeds[0]]))<u:continue
        temp[f'{l}-{u}']=stats([auc(T[a,s],l,u)-auc(T[c,s],l,u) for s in seeds])
        temp[str(u)]=stats([T[a,s][u]-T[c,s][u] for s in seeds])
# 归一化平方误差分解后回到根号尺度。层贡献按行权重，跨划分等权。
def contribution(a,t,c,u,s,g):
    n,x=G[a,s,t,g]
    m,y=G[c,s,u,g]
    assert n==m
    return n/416*(x*x-y*y)/(T[a,s][t]+T[c,s][u])
report['decomposition']={}
for a,c in [('Astra-IVR','IVR'),('Astra','IVR'),('Astra-IVR','Astra')]:
    X=report['decomposition'][a+' minus '+c]={}
    for l,u in [(429,653),(653,653)]:
        item=X[f'{l}-{u}']={}
        for g in groups:
            rows=[{t:contribution(a,t,c,t,s,g) for t in grid(l,u)} for s in seeds]
            item[g]=stats([auc(w,l,u) if u>l else w[u] for w in rows])
        item['total']=stats([sum(item[g]['individual'][i] for g in groups) for i in range(5)])
        for s,delta in zip(seeds,item['total']['individual']):
            true=auc(T[a,s],l,u)-auc(T[c,s],l,u) if u>l else T[a,s][u]-T[c,s][u]
            assert abs(delta-true)<1e-6
for l,u in [(653,749),(717,749)]:
    item=report['decomposition'][f'Astra change {l}-{u}']={}
    for g in groups:
        item[g]=stats([contribution('Astra',u,'Astra',l,s,g) for s in seeds])
        item[g+'_raw']=stats([G['Astra',s,u,g][1]-G['Astra',s,l,g][1] for s in seeds])
    item['total']=stats([T['Astra',s][u]-T['Astra',s][l] for s in seeds])
report['stratum_means']={a:{g:{t:mean(G[a,s,t,g][1] for s in seeds) for t in grid(429,749 if a=='Astra' else 653)} for g in groups} for a in ['Astra','Astra-IVR','IVR']}


# 只使用揭示过的入选行。以下检验均为事后探索，未选点不计算误差。
picks=table(b/'picks.csv')
claims=table(b/'claims_B.csv')
components=table(b/'components_B.csv')
batches=table(b/'batch.csv')
assert len(picks)==1600 and len(batches)==50
bucket=defaultdict(list)
for p in picks:
    bucket[p['seed'],p['r']].append(p)
    e=mean(((float(p['q'+i])-float(p['V'+i]))/float(p['sig'+i]))**2 for i in '12')
    assert abs(e-float(p['e2']))<1e-8
    assert all(abs(float(p['q'+i])-float(p['V'+i])-float(p['residual'+i]))<1e-8 for i in '12')
mean_d=[]; med_d=[]; ratio_d=[]
for row in batches:
    sel=bucket[row['seed'],row['r']]
    assert len({p['token'] for p in sel})==len(sel)==32
    assert all(int(p['hi'])==int(int(p['rank'])<=math.ceil(int(row['pool_n'])/10)) for p in sel)
    def errors(hi,ratio=None):
        return [float(p['e2']) for p in sel if p['hi']==hi and (ratio is None or p['ratio']==ratio)]
    mean_d.append(mean(errors('1'))-mean(errors('0')))
    med_d.append(median(errors('1'))-median(errors('0')))
    weights=[]; diffs=[]
    for ratio in sorted({p['ratio'] for p in sel}):
        x,y=errors('1',ratio),errors('0',ratio)
        if x and y:
            weights.append(len(x)*len(y)/(len(x)+len(y)))
            diffs.append((mean(x)-mean(y))*weights[-1])
    ratio_d.append(sum(diffs)/sum(weights))
reverse=table(b/'same_score.csv')
agg=report['audit']=dict(unique_tokens=len({p['token'] for p in picks}),hi=sum(int(p['hi']) for p in picks),
    pool_hi=mean(float(x['pool_high_p']) for x in batches),main_expected=mean(float(x['main_expected']) for x in batches),
    top32=mean(float(x['top32']) for x in batches),ratio_axis=mean(int(x['ratio_axis']) for x in picks),
    ratio_expected=mean(float(x['expected_p']) for x in reverse if x['design']=='s_band' and x['condition']=='ratio_axis'),
    conditional_support=sum(int(x['molecule+ratio_informative']) for x in batches),same_ratio_e2=mean(ratio_d),
    batch_e2=mean(mean_d),pos_med=sum(x>0 for x in med_d),verdict=Counter(x['B_check'] for x in claims),
    by_stage={k:mean(v for v,x in zip(ratio_d,batches) if int(x['r']) in rr) for k,rr in [('r0',[0]),('r1-3',range(1,4)),('r4-9',range(4,10))]})
# 将指定方向套到同批同配比、同一高低组的其他已选点，不改变方向、端点和可比较子项。
# 对照仅是描述性参照，不对应训练后的策略效果。每个子项只贡献一个均值。
matched=[]
for row in components:
    direction=row['error_direction']
    if not direction:continue
    subset=bucket[row['seed'],row['r']]
    pt,=[x for x in subset if x['C']==row['actual_C']]
    assert pt['H']==row['H']
    ix=['2'] if row['mode']=='末端' else [str(i) for i,w in enumerate(row['rule'].split(','),1) if w not in ('*','标准化')]
    def hit(x):
        return int(all((1 if direction=='高估' else -1)*float(x['residual'+i])>0 for i in ix))
    assert hit(pt)==int(row['joint_sign_only'])
    m=dict(seed=row['seed'],H=pt['H'],hi=int(pt['hi']),side=direction[:2],hit=hit(pt),size_hit=int(row['pass_case']),token=pt['token'],
           novel=int(pt['novel']),early=int(pt['r'])<3)
    for mode,fields in [('basic',['ratio','hi']),('supported',['ratio','hi','ob','same','one'])]:
        pool=[x for x in subset if x['H']!=row['H'] and all(x[f]==pt[f] for f in fields)]
        m[mode]=[hit(x) for x in pool]
    matched.append(m)
agg.update(direction_n=len(matched),direction_seeds=Counter(x['seed'] for x in matched),
           direction_correct=sum(x['hit'] for x in matched),joint_pass=sum(x['size_hit'] for x in matched),
           direction_unique=len({x['token'] for x in matched}),high_by_side={})
for direction in ['高估','低估']:
    z=[x for x in matched if x['hi'] and x['side']==direction]
    agg['high_by_side'][direction]=[sum(x['hit'] for x in z),len(z)]
agg['comparisons']={}
for mode,minimum in [('basic',1),('basic',3),('supported',1),('supported',3)]:
    D=agg['comparisons'][mode+str(minimum)]={}
    for label in ['all','887','2357','6101','exclude6101']:
        z=[x for x in matched if len(x[mode])>=minimum and (label in ('all',x['seed']) or (label=='exclude6101' and x['seed']!='6101'))]
        if not z:continue
        D[label]=dict(n=len(z),hits=sum(x['hit'] for x in z),expected=mean(mean(x[mode]) for x in z),
                      claims=len({(x['seed'],x['H']) for x in z}))
# L429覆盖只用身份和已封存的覆盖汇总。IVR前三批来自对应的V2记录。
st=root/'studies/active_learning'
stage=st/'numerical_al_v2_20261127/receipts/a100_stage_a/full'
geom=table(stage/'local_response/outgoing_batch_geometry.csv')
for x in table(stage/'validation_points.csv'):
    if x['method']=='gradient_ivr32' and int(x['budget'])<=429:
        assert abs(T['IVR',int(x['seed'])][int(x['budget'])]-float(x[key]))<1e-8
def remap(conditions,allowed):
    """保持每个背景和每档PE/EA的次数。最小费用流的费用是必须保留的原条件数。
    给定初始有或无标签层，最多改动的槽位。未揭示的配比不使用其洗脱体积。
    """
    counts=Counter(conditions)
    by_row=Counter(c for c,t in conditions)
    by_ratio=Counter(t for c,t in conditions)
    adj=defaultdict(list)
    def edge(u,v,cap,cost):
        f=[v,cap,cost,len(adj[v])]
        adj[u].append(f)
        adj[v].append([u,0,-cost,len(adj[u])-1])
        return f
    src,sink=0,1
    links={}
    for c,n in sorted(by_row.items()):
        edge(src,c,n,0)
        for t in sorted(by_ratio):
            if (c,t) in counts:
                links[c,t]=edge(c,t,counts[c,t],1)
            elif (c,t) in allowed:
                links[c,t]=edge(c,t,1,0)
    for t,n in sorted(by_ratio.items()):
        edge(t,sink,n,0)
    cost=0
    for _ in range(len(conditions)):
        dist={src:0};pred={}
        for _ in range(len(adj)-1):
            change=False
            for u,outs in adj.items():
                if u not in dist:continue
                for j,(v,cap,w,rev) in enumerate(outs):
                    if cap>0 and dist[u]+w<dist.get(v,math.inf):
                        dist[v]=dist[u]+w
                        pred[v]=(u,j)
                        change=True
            if not change:break
        cost+=dist[sink]
        v=sink
        while v!=src:
            u,j=pred[v]
            f=adj[u][j]
            f[1]-=1
            adj[v][f[3]][1]+=1
            v=u
    out=Counter({(c,t):adj[t][f[3]][1] for (c,t),f in links.items() if adj[t][f[3]][1]})
    assert Counter(c for c,t in out.elements())==by_row
    assert Counter(t for c,t in out.elements())==by_ratio
    assert sum((out & counts).values())==cost
    assert all((c,t) in counts or (c,t) in allowed for c,t in out)
    return len(conditions)-cost
def tie(item):
    return hashlib.sha256(json.dumps(['exploratory-20261218',item],ensure_ascii=True).encode()).hexdigest()
def replace_new_molecules(exact,universe,init,eligible=None):
    """首批中初始无标签分子换成未入选、同样无标签的分子。每个分子的所有名额成组保留。
    配比、柱、两种体积、溶剂与流速相同。换分子时CAS、纯度、密度及质量可能不同。
    """
    profiles=defaultdict(Counter)
    for c,t in exact:
        if c[0] not in init:profiles[c[0]][(c[2],*c[5:],t)]+=1
    available=defaultdict(set)
    for c,t in universe:
        if c[0] not in init and c[0] not in profiles:available[c[0]].add((c[2],*c[5:],t))
    options={m:sorted([k for k in available if set(req)<=available[k] and max(req.values())==1],
                      key=lambda k:tie((m,k))) for m,req in profiles.items()}
    allocation={}
    def fill(m,seen):
        for k in options[m]:
            if k in seen:continue
            seen.add(k)
            if k not in allocation or fill(allocation[k],seen):
                allocation[k]=m
                return True
        return False
    for m in sorted(profiles,key=lambda x:(-sum(profiles[x].values()),x)):
        if eligible is not None and m not in eligible:continue
        fill(m,set())
    assert len(allocation)==len(set(allocation.values()))
    return dict(molecules=len(profiles),replaced=len(allocation),slots=sum(sum(profiles[m].values()) for m in allocation.values()),
        candidate_counts=sorted(map(len,options.values()))),{original:alt for alt,original in allocation.items()}

def make_proposals(original,mapping,allowed,sample):
    """按位置生成三个B32。用输入列匹配，不利用开发集分布或任何洗脱标签。"""
    selected=list(original)
    mol=selected.copy()
    ratio=selected.copy()
    slots=[]
    used=set()
    for i,k in enumerate(selected):
        c,t=physical[k]
        if c[0] not in mapping:continue
        slots.append(i+1)
        other_mol=[j for j in sample if physical[j][0][0]==mapping[c[0]] and physical[j][1]==t
                   and physical[j][0][2]==c[2] and physical[j][0][5:]==c[5:]]
        other_ratio=[j for j in sample if physical[j] in allowed and physical[j][0]==c and physical[j][1]!=t and physical[j] not in used]
        mol[i]=min(other_mol,key=lambda j:tie((s,i,'molecule',j)))
        ratio[i]=min(other_ratio,key=lambda j:tie((s,i,'ratio',j)))
        used.add(physical[ratio[i]])
    result={'positions_1based':slots}
    for name,ids in [('original',selected),('replace_molecule',mol),('replace_ratio',ratio)]:
        assert len(set(ids))==len(ids)==32 and set(ids)<=sample.keys()
        assert (name=='original' or [j+1 for j in range(32) if selected[j]!=ids[j]]==slots)
        assert len({physical[k][0][0] for k in ids})==len({physical[k][0][0] for k in selected})
        values=[sample[k] for k in ids]
        result[name]={'sample_ids':values,'json_sha256':hashlib.sha256(json.dumps(values,separators=(',',':')).encode()).hexdigest()}
    return result
coverage=report['coverage']={}
# 仅提取实验条件列。既不取t1、t2、结束时间，也不取任何测试结果。
fixed=['CAS','column_specs','Purity','Density g/ml','V/ul','loading solvent','Volume of loading solvent/ul','Flow mL/min']
meta=table(st.parent/'predictor/final_4g_qualification/splits/compound_seed_42.csv')
raw_path=root/'dataset/dataset_4g.csv'
with raw_path.open(encoding='utf-8-sig',newline='') as fp:
    raw={i:(tuple(row[k].strip() for k in fixed),row['PE/EA'].strip()) for i,row in enumerate(csv.DictReader(fp),2)}
def token(uid):
    return hashlib.sha256(json.dumps(uid).encode()).hexdigest()[:14]
physical={token(x['sample_id']):((x['canonical_smiles'],)+raw[int(x['source_row'])][0],raw[int(x['source_row'])][1]) for x in meta}
assert len(physical)==4163
report['condition_identity_sha256']=hashlib.sha256(json.dumps(physical,sort_keys=True).encode()).hexdigest()
for s in seeds:
    ids=table(st/'qgeognn_v2_row_small_batch_benchmark/splits'/f'row_seed_{s}.csv')
    def molecules(role):return {x['canonical_smiles'] for x in ids if x['role']==role}
    init=molecules('l0')
    dev=molecules('validation')
    look={token(x['sample_id']):x['canonical_smiles'] for x in ids if x['role']=='u0'}
    assert len(look)==2997
    p0=[x for x in picks if int(x['seed'])==s and int(x['r'])<3]
    assert len(p0)==96
    assert all(physical[x['token']][0][0]==look[x['token']] and physical[x['token']][1]==x['ratio'] for x in p0)
    labeled={physical[token(x['sample_id'])] for x in ids if x['role']=='l0'}
    pool_cond={physical[k] for k in look}
    chosen={look[x['token']] for x in p0}
    # 保持分子和次数，最多能换多少个原始行ID。不同ID未必意味着条件不同。
    pool=Counter(look.values())
    swaps={}
    for rounds in [1,3]:
        slots=Counter(look[x['token']] for x in p0 if int(x['r'])<rounds)
        exact=[physical[x['token']] for x in p0 if int(x['r'])<rounds]
        demand=Counter(v for v,ratio in exact)
        other=Counter(v for v,ratio in pool_cond-labeled-set(exact))
        # 同一固定背景下，原配比集合、L0之外的不同配比各用一次。
        changed={v:min(n,other[v]) for v,n in demand.items()}
        allowed=pool_cond-labeled-set(exact)
        matched_counts=[remap([(c,t) for c,t in exact if (c[0] in init)==flag],allowed) for flag in (True,False)]
        swaps[rounds]=dict(n=sum(slots.values()),max_changed=sum(min(v,pool[m]-v) for m,v in slots.items()),
                           fixed_hist_total=remap(exact,allowed),
                           fixed_hist_by_stratum=sum(matched_counts),fixed_hist_absent=matched_counts[1],
                           ratio_only=sum(changed.values()),absent_ratio_only=sum(t for v,t in changed.items() if v[0] not in init),
                           absent_rows=sum(v for m,v in slots.items() if m not in init),
                           absent_max_changed=sum(min(v,pool[m]-v) for m,v in slots.items() if m not in init))
        if rounds==1:
            swaps[rounds]['new_molecule_swap']=replace_new_molecules(exact,pool_cond,init)[0]
            unusable={c[0] for c,n in demand.items() if other[c]<n}
            common,mapping=replace_new_molecules(exact,pool_cond,init,set(slots)-unusable)
            swaps[rounds]['can_swap_either_on_same_slots']=common['slots']
            sample={token(x['sample_id']):x['sample_id'] for x in ids if x['role']=='u0'}
            first=sorted([x for x in p0 if int(x['r'])==0],key=lambda x:int(x['order']))
            plan=make_proposals([p['token'] for p in first],mapping,allowed,sample)
            assert len(plan['positions_1based'])==common['slots']
            ref_hash,=[x['ordered_batch_sha256'] for x in prefix if x['arm']=='6.3 Astra/xhigh' and int(x['seed'])==s and x['budget']=='365']
            assert plan['original']['json_sha256']==ref_hash
            if '--proposals' in sys.argv[2:]:report.setdefault('proposals',{})[s]=plan
    for point in matched:
        if int(point['seed'])==s:
            point['absent']=look[point['token']] not in init
    z=[x for x in geom if x['method']=='gradient_ivr32' and x['seed']==str(s) and int(x['budget_before'])<429 and x['axis']=='EA_fraction']
    assert len(z)==3
    ref,=[x for x in old if x['arm']=='N' and x['group']=='all' and x['budget']=='429' and int(x['seed'])==s]
    coverage[s]=dict(swap_by_rounds=swaps,start=len(init),astra=len(chosen|init),ivr=len(init)+sum(int(x['new_molecules']) for x in z),
        astra_dev=len((chosen|init)&dev),ivr_dev=int(ref['dev_molecules_labeled']),
        new_astra_dev=len((chosen-init)&dev),new_ivr_dev=int(ref['dev_molecules_labeled'])-len(init&dev))
agg['direction_subsets']={}
for label,subset in [('all',matched),('first3',[p for p in matched if p['early']])]:
    agg['direction_subsets'][label]={name:[sum(p['hit'] for p in subset if keep(p)),sum(1 for p in subset if keep(p))]
        for name,keep in [('all',lambda p: True),('absent_L333',lambda p:p['absent']),('absent_at_selection',lambda p:p['novel'])]}
print(json.dumps(report,ensure_ascii=False,indent=2))

