"""Audit only experimental responses under source SHA-256 lock, never impute failures."""
import hashlib, json, zipfile, xml.etree.ElementTree as ET, re
from pathlib import Path
import openpyxl, numpy as np, pandas as pd
from fetch_names import norm
def load(p):
 return openpyxl.load_workbook(p,data_only=True,read_only=True)
HERE=Path(__file__).resolve().parent
DIR=HERE/'raw'
RES=HERE/'results'
def check():
 m=json.loads((DIR/'PMC12809703.1.json').read_text())
 assert m['pmcid']=='PMC12809703' and m['license_code']=='CC BY' and not m['is_retracted']
 objs=[]
 for url in m['media_urls']:
  if '_si_' in url:
   name,md5=url.split('/')[-1].split('?md5=')
   objs.append((name,md5))
 z=json.loads((DIR/'zenodo.json').read_text())
 assert z['metadata']['license']['id']=='cc-by-4.0'
 for item in z['files']:
  objs.append((item['key'],item['checksum'].split(':')[1]))
 for n,digest in objs:
  assert hashlib.md5((DIR/n).read_bytes()).hexdigest()==digest,n
 print('PASS official PMC/Zenodo MD5',len(objs))
 if (HERE/'raw.sha256').exists():
  for line in (HERE/'raw.sha256').read_text().splitlines():
   h,p=line.split('  ',1)
   assert hashlib.sha256((HERE/p).read_bytes()).hexdigest()==h,p
def A1():
 s=load(DIR/'ac5c06117_si_002.xlsx').worksheets[0]
 assert s.title=='YX matrixes'
 header=[v.strip() for v in next(s.iter_rows(min_row=1,max_row=1,values_only=True))]
 opts=[30,40,50,60,70,80,90,95,98]
 assert header[3:12]==['EES %s%% ACN'%a for a in opts]
 assert next(s.iter_rows(min_row=2,max_row=2,values_only=True))[3]=='Y-matrix (non-scaled)'
 ids=[i[0] for i in s.iter_rows(min_row=79,max_row=80,min_col=2,max_col=2,values_only=True)]
 assert ids==['s1','s2']
 rs=list(s.iter_rows(min_row=3,max_row=78,values_only=True))
 assert [r[1] for r in rs]==list(range(1,77)) and rs[0][0].startswith('Learning stage')
 x=pd.DataFrame([[r[2].strip(),norm(r[2]),*r[12:]] for r in rs],columns=['source_name','name',*header[12:]])
 assert len(set(x.name))==76
 x.to_csv(RES/'A1_descriptors.csv',index=False)
 y=pd.DataFrame([[norm(r[2]),*r[3:12]] for r in rs],columns=['name',*['ACN'+str(a) for a in opts]]).set_index('name')
 assert np.isfinite(y.values).all() and y.min().min()>=-1 and y.max().max()<=6 and y.loc['Donepezil','ACN40']==-1
 y.to_csv(RES/'A1_matrix.csv')
 print('A1',y.shape,'floor -1', (y==-1).sum().sum(),'zero',(y==0).sum().sum())
azmap={'Tryptophan methyl ester':'AZ1','Fmoc-3-bromo-phenylalanine':'AZ3','Fmoc-D-citrulline':'AZ6','Fmoc-D-propraglycine':'AZ8','Fmoc-3-[(2-methylpropan-2-yl)oxy]propanoic acid-D-Serine':'AZ11'}
cols=['OD-RH','LA-2','LC-3','LA-1','LC-2','LC-4']
opt_order=['pH'+str(j)+'_'+c for j in (9,2) for c in cols]
def readtables():
 ns='{http://schemas.openxmlformats.org/wordprocessingml/2006/main}'
 root=ET.fromstring(zipfile.ZipFile(DIR/'A2-SI.docx').read('word/document.xml'))
 def get(x):return ''.join(t.text or '' for t in x.iter(ns+'t')).strip()
 caps=[get(p) for p in root.iter(ns+'p') if re.match('Table S[0-9]+. Chromatographic results',get(p))]
 tables=list(root.iter(ns+'tbl'))
 assert len(caps)==12 and len(tables)==39
 out=[]
 for i,table in enumerate(tables[:12]):
  cap=caps[i]
  assert cap.startswith('Table S%d.'%(i+1)) and ('pH 9' if i<6 else 'pH 2') in cap
  phase=cap.split(" on ")[-1].split(';')[0].replace('Chiralcel ','').replace('Lux amylose','LA').replace('Lux cellulose','LC')
  assert phase==cols[i%6]
  t0=float(cap.split('t0 = ')[-1].split()[0])
  rows=[[get(c) for c in row.findall(ns+'tc')] for row in table.findall(ns+'tr')]
  assert len(rows)==97 and rows[0][-1]=='αRS' and rows[0][2]=='tR (min)'
  for j in range(1,len(rows),2):
   a,b=rows[j:j+2]
   assert a[0] and not b[0] and not b[5] and len(a)==len(b)==6
   name=norm(azmap.get(a[0],a[0]))
   assert set([a[1],b[1]])=={'R','S'}
   r,s=(a,b) if a[1]=='R' else (b,a)
   def val(v): return float(v) if v!='/' else np.nan
   tr,ts,kr,ks,alpha=map(val,[r[2],s[2],r[3],s[3],a[5]])
   reason='reported' if alpha>0 else 'k_zero' if kr==0 or ks==0 else 'no_peak_or_uninterpretable'
   ratio=kr/ks if ks>0 else np.nan
   out.append(dict(table=i+1,source_name=a[0],name=name,action=opt_order[i],t0=t0,tR_R=tr,tR_S=ts,k_R=kr,k_S=ks,alpha_SI=alpha,ratio_check=ratio,reason=reason,first_row=a[1]))
 return pd.DataFrame(out)
def Z():
 z=[]
 for j,ph in [('basic',9),('acidic',2)]:
  wb=load(DIR/('Chiral models '+j+' mobile phase final.xlsx'))
  qc=load(DIR/('Chiral models '+j+' mobile phase with and without pretreatment.xlsx'))
  for c in cols:
   sheet='MLR pred alfaRS '+c
   s=wb[sheet]
   rows=list(s.iter_rows(max_col=2,values_only=True))
   assert rows[0][1]=='Experimental alfaRS'
   tr={norm(x):a for x,a in rows[1:] if x}
   assert len(tr)==sum(bool(x) for x,a in rows[1:]) and min(tr.values())>0
   for n,a in tr.items():z.append(dict(name=n,action='pH'+str(ph)+'_'+c,alpha_Z=a))
   for q in qc:
    if q.title.startswith(sheet+' '):
     rr=list(q.iter_rows(max_col=6,values_only=True))
     assert rr[1][1::2]==('Experimental alfaRS',)*3
     assert set(norm(r[0]) for r in rr[2:] if r[0])==set(tr)
     for r in rr[2:]:
      if r[0]:assert all(abs(a-tr[norm(r[0])])<1e-10 for a in r[1::2])
 return pd.DataFrame(z)
def A2():
 a=readtables().merge(Z(),on=['name','action'],how='outer',validate='1:1')
 assert len(a)==48*12 and not a.source_name.isna().any()
 a['source_rel_diff']=abs(a.alpha_SI/a.alpha_Z-1)
 a['ratio_rel_diff']=abs(a.alpha_SI/a.ratio_check-1)
 a['k_vs_time']=np.maximum(abs(a.k_R-(a.tR_R/a.t0-1)),abs(a.k_S-(a.tR_S/a.t0-1)))
 a.to_csv(RES/'A2_source_audit.csv',index=False)
 print('A2',a.reason.value_counts().to_dict())
 for field in ['alpha_SI','alpha_Z']:
  m=a.pivot(index='name',columns='action',values=field)[opt_order]
  m.to_csv(RES/('A2_'+field+'_matrix.csv'))
  print(field,m.count().sum(),m.notna().all(axis=1).sum(),m.count(axis=1).value_counts().to_dict(),'ones',(m==1).sum().sum())
 print(a.loc[(a.alpha_SI.notna()!=a.alpha_Z.notna())|(a.source_rel_diff>.006)|(a.ratio_rel_diff>.02)|(a.k_vs_time>.15),['name','action','alpha_SI','alpha_Z','ratio_check','k_vs_time','reason']].to_string(index=False))
if __name__=='__main__':
 RES.mkdir(exist_ok=True)
 check();A1();A2()
