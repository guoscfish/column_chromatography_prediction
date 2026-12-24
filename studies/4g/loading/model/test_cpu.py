"""No fits or held-out scores. Verify algebra and the graph transfer using training pairs only."""
import numpy as np, json, hashlib
from train import *
import prepare

def test_deltas():
    pairs=[dict(low=['a','b'],high=['c'],weight=.25),dict(low=['c'],high=['d'],weight=.25),
           dict(low=['e'],high=['f'],weight=.5)]
    ids=list('abcdef');D,W=contrast(ids,pairs,'cpu')
    y=torch.arange(12,dtype=torch.float32).reshape(6,2)
    assert torch.equal(D@y,torch.tensor([[3.,3.],[2.,2.],[2.,2.]]))
    assert torch.equal(W,torch.tensor([.25,.25,.5]))
    y.requires_grad_(True);l=(((D@y)**2).sum(1)*W).sum();l.backward()
    assert torch.allclose(y.grad.sum(0),torch.zeros(2))
    print('PASS exact repeat averaging, molecule weighting, shared-translation gradient')
def test_hinge():
    head=torch.nn.Sequential(torch.nn.Linear(2,1,bias=False),torch.nn.ReLU())
    with torch.no_grad():head[0].weight.copy_(torch.tensor([[1.,0.]]))
    for low,high,grad in [(1.,2.,0.),(-1.,2.,1.),(-2.,-1.,0.)]:
        g=torch.zeros(2,requires_grad=True)
        d=head(g+torch.tensor([high,0.]))-head(g+torch.tensor([low,0.]))
        d.backward();assert g.grad[0].item()==grad
    print('PASS ReLU exception at one negative preactivation')
def test_graphs(tmp_path, monkeypatch):
    import train
    prepare.main(tmp_path)
    monkeypatch.setattr(train, 'IN', tmp_path)
    gs=load_graphs()
    torch.set_num_threads(1)
    for seed in [157,887,2357,6101,12203]:
        p=tmp_path/str(seed)
        d=read(p/'frozen.json');tr=d['positions']['train']
        shuffles=[Shuffle(g,tr,'cpu') for g in gs]
        for e in [1,1000]:
            order=np.random.default_rng((seed+3000017)*10000+e).permutation(len(tr))
            compare_permutation(gs,shuffles,tr,order)
        seed_everything(d['initialization_seed'])
        m=build_predictor(ConditionNormalization(**d['normalization']))
        assert training_hash(m)==d['initial_hash']
        train_pairs=d['pairs']['train'][:5]
        items=sorted({i for pair in train_pairs for i in pair['low']+pair['high']})
        idx=[tr[d['ids']['train'].index(i)] for i in items]
        temp=[checked_batch(g,idx) for g in gs]
        result=head_qa(m,*temp,items,train_pairs,gs,pd.read_csv(p/'meta.csv',index_col='sample_id'))
        assert len(result)==10
        print(seed,'PASS PyG permutation parity, exact initialization, train-only AD path')
if __name__=='__main__':
    import pytest
    raise SystemExit(pytest.main([str(Path(__file__).resolve()), '-q']))
