"""Conditional lower bound on any completion of the prespecified gate, no imputation."""
from analyze import load_data, HERE, SEEDS, NRMSE, GRID, gate, write_csv
import json,statistics
def lower_bound(rows):
    missing=[(s,b) for s in SEEDS for b in GRID[:4] if rows[s,b,'Sol'][NRMSE] is None]
    if missing!=[(6101,429)]:raise ValueError('unexpected incomplete window')
    known=sum(rows[s,b,'Sol'][NRMSE]*(1 if b in (333,429) else 2)/30
              for s in SEEDS for b in GRID[:4] if (s,b) not in missing)
    g=gate(rows)
    return dict(missing=missing,constant=known,coefficient_of_missing_nrmse=1/30,
                required_upper_bound=min(g['mean']['N'],g['astra_limit']),
                pass_mathematically_possible=known<=min(g['mean']['N'],g['astra_limit']))

if __name__=='__main__':
    rows=load_data(HERE/'receipts')
    target=HERE/'results'
    bound=lower_bound(rows)
    (target/'gate_bound.json').write_text(json.dumps(bound,indent=2)+'\n')
    print(bound)
    pairs=[]
    for seed in SEEDS:
        for b in GRID[1:4]:
            row=dict(seed=seed,end=b)
            for arm in ('Sol','Astra','N'):
                for j,m in [('nrmse',NRMSE),('aulc','normalized_aulc_from_333')]:
                    row[arm+'_'+j]=rows[seed,b,arm][m]
                    if arm!='Sol':
                        sol=row['Sol_'+j]
                        row['Sol_minus_'+arm+'_'+j]=None if sol is None else sol-row[arm+'_'+j]
            pairs.append(row)
    write_csv(target/'early.csv',pairs)
