"""Sum unique new receipts. GPU wall times overlap nested components."""
import hashlib
import json
from pathlib import Path
import pandas as pd

D=Path(__file__).resolve().parent
E=D/'evidence'
read=lambda p:json.loads(p.read_bytes())
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()


def audit():
    records=[]
    for receipt in (E/'parity').glob('*/hardware_parity.json'):
        summary=read(receipt)
        assert summary['status']=='PASS' and summary['mean_absolute_combined_nrmse_delta']==0
        for seed in summary['passed_seeds']:
            path=receipt.parent/f'seed_{seed}/seed_parity.json'
            data=read(path)
            assert sha(path)==summary['per_seed_receipts_sha256'][str(seed)] and data['seed_pass']
            assert data['test_truth_access_count']==data['newly_revealed_candidate_labels']==0
            records.append(dict(group='device',gpu=summary['gpu_uuid'],seed=seed,budget=365,
                                parity_seconds=data['elapsed_seconds'],fits=1,banks=0,api_calls=0,receipt=sha(path)))
    switches=read(E/'switch_verified.json')
    assert switches['complete']
    for arr in switches['rows'].values():
        for data in arr:
            acq=data['acquisition']
            records.append(dict(group='S3N',seed=data['seed'],budget=data['budget'],gpu=data['physical_gpu_uuid'],
                                parity_seconds=0,fit_wall=data['fit_wall_seconds'],training=data['training_seconds'],
                                diagnostics=data['diagnostic_wall_seconds'],selection_incl_bank=data['selection_wall_seconds'],
                                gradient_bank=acq['gradient_bank_seconds'],fits=1,banks=int(not acq['gradient_cache_reused']),
                                api_calls=data['api_requests'],receipt=data['receipt_sha256']))
    assert len(list((E/'switch/intents').glob('*.json')))==switches['verified_fits']==25
    for path in (E/'revision').glob('L*/seed_*/result.json'):
        d=read(path)
        assert d['contract_sha256']==sha(path.with_name('contract.json'))
        assert sha(E/'parity'/d['physical_gpu_uuid']/'hardware_parity.json')==d['bridge_sha256']
        records.append(dict(group=f'D{d["budget"]}',seed=d['seed'],budget=d['target'],gpu=d['physical_gpu_uuid'],
                            parity_seconds=0,fit_wall=d['fit_wall_seconds'],training=d['training_seconds'],
                            diagnostics=d['diagnostic_wall_seconds'],selection_incl_bank=0,gradient_bank=0,
                            fits=d['new_fits'],banks=d['new_gradient_banks'],api_calls=d['api_requests'],receipt=sha(path)))
    df=pd.DataFrame(records)
    assert df.api_calls.sum()==0 and not df.duplicated(['group','seed','budget','gpu']).any()
    assert df[df.group!='device'].fits.sum()==35 and df[df.group=='device'].fits.sum()==10
    verified=read(E/'revision_verified.json')
    assert verified['verified']==verified['new_fits']==verified['planned']==10
    assert len(list((E/'revision').glob('L*/seed_*/intent.json')))==df[df.group.str.startswith('D')].fits.sum()
    df['timed_seconds']=df[['parity_seconds','fit_wall','diagnostics','selection_incl_bank']].sum(axis=1)
    df.to_csv(D/'tables/new_cost_by_fit.csv',index=False)
    table=df.drop(columns=['seed','budget']).groupby('group').sum(numeric_only=True)
    table.loc['total']=table.sum()
    table.to_csv(D/'tables/new_cost.csv')
    print(table.to_string())


if __name__=='__main__':
    audit()
