"""比较同一分子、其他条件相同的两次测量。"""
import csv
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def matched_changes():
    split = pd.read_csv(ROOT / 'studies/predictor/final_4g_qualification/splits/row_seed_42.csv')
    ids = set(split.loc[split.split.isin(['train', 'validation']), 'sample_id'])
    source = ROOT / 'dataset/4g_baseline/canonical_4g.csv'
    with source.open(encoding='utf-8-sig', newline='') as stream:
        data = pd.DataFrame(r for r in csv.DictReader(stream) if r['sample_id'] in ids)
    for col in ('V1_ml', 'V2_ml', 'V/ul', 'Flow mL/min', 'Volume of loading solvent/ul', 'Density g/ml'):
        data[col] = data[col].astype(float)
    data = data.loc[(data.quality_flags == '') & (data.V1_ml >= 0) & (data.V2_ml >= data.V1_ml)].copy()
    pe, ea = data['PE/EA'].str.split('/', expand=True).astype(float).to_numpy().T
    data['EA'] = ea / (pe + ea)
    data['W'] = data.V2_ml - data.V1_ml
    axes = ['EA', 'V/ul', 'Flow mL/min', 'Volume of loading solvent/ul', 'loading solvent']
    keys = ['canonical_smiles', 'CAS', 'column_specs', 'Purity', 'Density g/ml', *axes]
    endpoints = ['V1_ml', 'V2_ml', 'W']
    levels = data.groupby(keys, as_index=False)[endpoints].mean()
    for axis in axes:
        fixed = [k for k in keys if k != axis]
        # 只比较相邻档位。上样溶剂按两两组合比较。
        if axis == 'loading solvent':
            pairs = levels.merge(levels, on=fixed, suffixes=('_a', '_b'))
            pairs = pairs[pairs[axis + '_a'] < pairs[axis + '_b']]
            for (a, b), group in pairs.groupby([axis + '_a', axis + '_b']):
                yield f'{a} → {b}', group.canonical_smiles, pd.DataFrame({
                    col: group[col + '_b'] - group[col + '_a'] for col in endpoints
                })
        else:
            ordered = levels.sort_values(axis)
            changes = ordered.groupby(fixed)[endpoints].diff().dropna()
            yield axis, ordered.loc[changes.index, 'canonical_smiles'], changes


if __name__ == '__main__':
    for condition, molecule, delta in matched_changes():
        flags = pd.DataFrame({
            '两端提前': (delta.V1_ml < -1e-9) & (delta.V2_ml < -1e-9),
            '区间变宽': delta.W > 1e-9,
        })
        # 先在各分子内求比例，再让每个分子占同样的权重。
        earlier, wider = flags.groupby(molecule).mean().mean()
        print(f'{condition}  {len(delta)} 对  两端提前 {earlier:.1%}  区间变宽 {wider:.1%}')
