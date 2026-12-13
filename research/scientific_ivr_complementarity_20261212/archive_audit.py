"""Run on EIAS. Export only metrics and digests of the preexisting evidence."""
from pathlib import Path
import csv
import hashlib
import json
import os
import numpy as np

G = Path(os.environ['GPFS'])
D = Path(os.environ['SOURCE']) / 'phase_D/rounds'
A = Path(os.environ['A'])
N = G / 'numerical_al_v3_long_horizon_20261129/trajectories_a100/rounds'
SHORT = Path(os.environ['SHORT']) / 'counterfactual_s_origin/rounds'
AGENT = Path(os.environ['SCI']) / 'experiment/trajectories'
SEEDS = (157,887,2357,6101,12203)
read = lambda p: json.loads(p.read_bytes())
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()


def audit(root, seed, first, last, prior=None):
    rows = []
    previous = None
    source = read(root/'source.json')
    for r in range(first,last+1):
        node = root/f'round_{r:02d}'
        f = node/'fit_receipt.json'
        d = read(f)
        fit = d['fit']
        assert (d['seed'],d['round'],d['active_labels'],d['test_truth_access_count']) == (seed,r,333+32*r,0), f
        for name in ['labeled_indices.npy','unlabeled_indices.npy','validation_indices.npy','model/best.pt','validation_predictions.npy']:
            assert sha(node/name) == d['files'][name], node/name
        assert fit['checkpoint_sha256']==d['files']['model/best.pt']
        assert fit['initialization_hash']==read(root/f'round_{first:02d}/fit_receipt.json')['fit']['initialization_hash']
        L,U,V = [np.load(node/(x+'_indices.npy'),allow_pickle=False) for x in ['labeled','unlabeled','validation']]
        assert len(L)==d['active_labels'] and len(U)==3330-len(L) and len(V)==416 and len(np.unique(np.r_[L,U,V]))==3746
        if previous:
            ll,uu,vv,idx = previous
            assert np.array_equal(np.r_[ll,uu[idx]],L) and np.array_equal(np.delete(uu,idx),U) and np.array_equal(vv,V),f
        if r==first and prior:
            for k in ('labeled_ids_hash','pool_ids_hash'):
                assert d[k]==prior[k], (node,k)
            assert fit['checkpoint_sha256']==prior['checkpoint_sha256'] and sha(node/'validation_indices.npy')==prior['dev_sha256'],f
        if r:
            assert fit['validation_rows']==416 and fit['train_rows']==len(L)
            assert fit['test_labels_used_for_fit_or_checkpoint_selection']==0
        row = dict(seed=seed,budget=len(L),source=str(node.relative_to(G)), fit_receipt_sha256=sha(f),
                   checkpoint_sha256=fit['checkpoint_sha256'], init_sha256=fit['initialization_hash'],
                   labeled_ids_hash=d['labeled_ids_hash'],pool_ids_hash=d['pool_ids_hash'],
                   dev_sha256=sha(node/'validation_indices.npy'),fit_wall_seconds=d['fit_wall_seconds'],
                   train_seconds=fit.get('training_seconds',0),diagnostic_seconds=d['diagnostic_wall_seconds'],**d['validation'])
        if r < last:
            sel,rv = node/'selection_receipt.json',node/'reveal_receipt.json'
            s,a = read(sel),read(rv)
            assert sha(sel)==a['selection_receipt_sha256'] and s['fit_receipt_sha256']==sha(f)
            assert s['test_truth_access_count']==a['test_truth_access_count']==0
            assert a['label_access']['acquisitions_frozen'] and a['label_access']['requested_rows']==32
            file = 'acquisition_artifacts/selected_next_batch.csv'
            assert sha(node/file)==s['files'][file]
            batch = list(csv.DictReader((node/file).open()))
            idx = [int(b['pool_position']) for b in batch]
            assert len(set(idx))==len(idx)==32 and min(idx)>=0 and max(idx)<len(U)
            assert [b['sample_id'] for b in batch]==s['outgoing_ids']
            assert np.array_equal(U[idx],[int(b['canonical_index']) for b in batch])
            previous = (L,U,V,idx)
            info=s['acquisition_contract']['audit']
            row.update(selection_sha256=sha(sel), reveal_sha256=sha(rv), selection_seconds=s['elapsed_seconds'],
                       gradient_seconds=info.get('gradient_bank_seconds',0), cached=info.get('gradient_cache_reused'),
                       b32_sha256=a['selected_ids_ordered_hash'])
        rows.append(row)
    return rows


def collect(seed):
    s = audit(D/f'B-{seed}',seed,0,3)
    n = audit(D/f'A-{seed}',seed,0,3,s[0])
    long_n = audit(N/f'gradient_ivr32-{seed}',seed,3,10,n[-1])
    three = audit(SHORT/f'N-{seed}',seed,3,5,s[-1])
    origin = A/('a_recovery_2357' if seed==2357 else 'a')
    pure = audit(origin/f'pure/rounds/B-{seed}',seed,3,10,s[-1])
    six = audit(origin/f'switch/rounds/IVR-{seed}',seed,6,10,pure[3])
    d = audit(A/f'b/rounds/D-{seed}',seed,0,1,s[0])
    def join(first, last):
        # Charge acquisitions to the destination to keep the correct cost at a fork.
        return first + last[1:]
    def incoming(rows):
        acq = ('selection_sha256','reveal_sha256','selection_seconds','gradient_seconds','cached','b32_sha256')
        for i in reversed(range(len(rows))):
            rows[i]={**{k:v for k,v in rows[i].items() if k not in acq},
                     **{k:rows[i-1][k] for k in acq if i and k in rows[i-1]}}
        return rows
    for seq in (s,n,long_n,pure,three,six,d):
        incoming(seq)
    rows = {'N':join(n,long_n), 'S':join(s,pure), 'S3N':join(s,three),
            'S6N':join(join(s,pure[:4]),six),'D333':d}
    for seq in rows.values():
        for row in seq:
            for name in ('dev_sha256','init_sha256'):
                assert row[name]==s[0][name]
    for track in ('P1','H1','A1'):
        root, = AGENT.glob(f'{track}-*{seed}')
        rounds = sorted(int(x.parent.name[-2:]) for x in root.glob('round_*/fit_receipt.json'))
        assert rounds == list(range(max(rounds)+1))
        rows[track]=audit(root,seed,0,max(rounds))
    return rows


if __name__=='__main__':
    print(json.dumps({seed:collect(seed) for seed in SEEDS},allow_nan=False))
