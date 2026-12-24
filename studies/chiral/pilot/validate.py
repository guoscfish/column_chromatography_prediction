"""Prospective data integrity check. Never opens instrument software or issues commands."""
import csv,sys,math,tempfile
from pathlib import Path
from datetime import datetime
FIELDS='injection_id instrument mode sample_id parent_id analyte_id stock_lot condition_id column_id mobile_phase gradient_id flow_ml_min temp_C load_ug start_iso end_iso wash_min equilibrate_min solvent_ml status identity t0_min t1_min t2_min width1_min width2_min width_rule rs k2 detector raw_relpath replicate_of notes'.split()
STATES={'resolved','partial','coeluted','not_eluted','not_detected','timeout','instrument_error','unknown','no_target'}
def validate(p):
    rows=[];units={};parents={};seen=set();conds={}
    def check(cond,desc):
        if not cond:raise ValueError(f'line {lineno}: '+desc)
    with p.open(encoding='utf-8-sig',newline='') as f:
        c=csv.DictReader(f)
        if c.fieldnames!=FIELDS:raise ValueError('header mismatch')
        for lineno,x in enumerate(c,2):
            check(set(x)==set(FIELDS) and None not in x.values(),'wrong field count')
            for k in FIELDS[:11]+['status','identity','start_iso','end_iso','detector','raw_relpath']:check(x[k].strip()!='','missing '+k)
            check(x['status'] in STATES,'ambiguous status')
            unit=x['injection_id']
            check((unit,x['analyte_id']) not in seen,'duplicate unit/analyte')
            seen.add((unit,x['analyte_id']))
            check(x['identity'] in {'confirmed','tentative','unknown'},'identity')
            key=(x['sample_id'],x['analyte_id'])
            check(parents.setdefault(key,x['parent_id'])==x['parent_id'],'conflicting parent')
            t1,t2=[datetime.fromisoformat(x[k]) for k in ['start_iso','end_iso']]
            check(t1.tzinfo and t2.tzinfo and t2>t1,'timestamps require timezone and positive duration')
            for k in ['flow_ml_min','temp_C','load_ug','wash_min','equilibrate_min','solvent_ml','t0_min','t1_min','t2_min','width1_min','width2_min','rs','k2']:
                if not x[k]:
                    check(k not in ['flow_ml_min','wash_min','equilibrate_min','solvent_ml','temp_C','load_ug'],'missing '+k)
                    continue
                v=float(x[k]);check(math.isfinite(v),'nonfinite '+k)
                if k!='temp_C':check(v>=0,'negative '+k)
                if k in ['flow_ml_min','t0_min','width1_min','width2_min']:check(v>0,'nonpositive '+k)
            if x['status'] not in ['resolved','partial']:
                check(not any(x[k] for k in ['t2_min','width2_min','rs','k2']),'unobservable second peak')
            if x['status'] in ['resolved','partial']:
                check(all(x[k] for k in ['t1_min','t2_min','width1_min','width2_min','width_rule','rs']),'incomplete peak documentation')
                check(float(x['t2_min'])>float(x['t1_min']),'peak order')
            if x['k2']:check(x['t0_min'] and x['t2_min'],'unverifiable retention factor')
            fpath=(p.parent/x['raw_relpath']).resolve()
            check(not Path(x['raw_relpath']).is_absolute() and p.parent.resolve() in fpath.parents and fpath.is_file(),'local source missing')
            shared=tuple(x[k] for k in 'instrument mode sample_id stock_lot condition_id start_iso end_iso wash_min equilibrate_min solvent_ml replicate_of'.split())
            check(units.setdefault(unit,shared)==shared,'inconsistent injection')
            signature=tuple(x[k] for k in 'mode column_id mobile_phase gradient_id flow_ml_min temp_C'.split())
            check(conds.setdefault(x['condition_id'],signature)==signature,'condition identity drift')
            rows.append(x)
    for x in rows:
        if x['replicate_of']:
            if x['replicate_of']==x['injection_id'] or (x['replicate_of'],x['analyte_id']) not in seen:raise ValueError('invalid replicate')
            if units[x['replicate_of']][:5]!=units[x['injection_id']][:5]:raise ValueError('mismatched replicate')
    if not rows:raise ValueError('empty template, no observations')
    return dict(analyte_rows=len(rows),injections=len(units),parents=len(set(parents.values())),conditions=len(conds))
def test():
    with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent) as d:
        p=Path(d)/'smoke.csv';(p.parent/'fixture').write_bytes(b'fixture')
        x={k:'' for k in FIELDS}
        x.update({k:'test' for k in FIELDS[:11]})
        x.update(flow_ml_min='1',temp_C='20',load_ug='1',wash_min='1',equilibrate_min='1',solvent_ml='1',status='coeluted',identity='unknown',detector='example',raw_relpath='fixture',start_iso='2020-01-01T08:00:00+08:00',end_iso='2020-01-01T08:01:00+08:00')
        for patch,expected in [({'analyte_id':'a'},True),({},False),({'analyte_id':'a','k2':'0'},False),({'analyte_id':'a','mode':'other'},False),({'analyte_id':'a','raw_relpath':'missing_file'},False),({'analyte_id':'a','end_iso':x['start_iso']},False)]:
            with p.open('w') as f:
                w=csv.DictWriter(f,fieldnames=FIELDS);w.writeheader();w.writerows([x,x|patch])
            try:r=validate(p)
            except ValueError:assert not expected
            else:assert expected and r['injections']==1 and r['analyte_rows']==2
        print('PASS six synthetic software fixtures only. No experimental result.')
if __name__=='__main__':
    if len(sys.argv)!=2:raise SystemExit('用法：python validate.py 记录.csv 或 python validate.py --test')
    if sys.argv[1]=='--test':test()
    elif sys.argv[1]=='--template':
        with Path(__file__).with_name('injections.csv').open('x') as f:csv.writer(f).writerow(FIELDS)
    else:print(validate(Path(sys.argv[1]).resolve()))
