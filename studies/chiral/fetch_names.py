"""Cache public chemical dictionary entries for published compound names only. No user data."""
import openpyxl, json, time, subprocess, urllib.parse,unicodedata
from pathlib import Path
RAW=Path(__file__).resolve().parent/'raw'
aliases={'Rabeprazol':'Rabeprazole','Nicotina':'Nicotine','Rivastigmina':'Rivastigmine','Silbutamine':'Sibutramine','Chortalidone':'Chlorthalidone','Pantoprazol':'Pantoprazole','Cinildipine':'Cilnidipine','Lansoprazol':'Lansoprazole','Flavanona':'Flavanone','Vinclozoline':'Vinclozolin','Oxacepam':'Oxazepam','Loracepam':'Lorazepam','Aminogluthetimide':'Aminoglutethimide','Blebbistatine':'Blebbistatin','Bupivacaïne':'Bupivacaine','Ofloxacine':'Ofloxacin','Tamsulosine':'Tamsulosin','Tetramisol':'Tetramisole','Warfarine':'Warfarin'}
def norm(name):
 name=name.strip()
 return aliases.get(name,name)
def url(name):
 return 'https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/name/'+urllib.parse.quote(name)+'/property/SMILES,ConnectivitySMILES,MolecularFormula,MolecularWeight,InChIKey/JSON'
def key(name):
 return RAW/'pubchem'/(name+'.json')
if __name__=='__main__':
 (RAW/'pubchem').mkdir(exist_ok=True)
 w=openpyxl.load_workbook(RAW/'ac5c06117_si_002.xlsx',data_only=True,read_only=True).worksheets[0]
 v=openpyxl.load_workbook(RAW/'Chiral descriptors.xlsx',data_only=True,read_only=True).worksheets[0]
 names=[norm(r[0]) for r in w.iter_rows(min_row=3,max_row=78,min_col=3,max_col=3,values_only=True)]
 names+=[norm(r[0]) for r in v.iter_rows(min_row=2,min_col=1,max_col=1,values_only=True) if not r[0].startswith("AZ")]
 for name in sorted(set(names)):
  path=key(name)
  if path.exists():continue
  for i in range(3):
   time.sleep([.42,2.,4.][i])
   res=subprocess.run(['curl','-fsSL','--max-time','11',url(name)],stdout=subprocess.PIPE,stderr=subprocess.PIPE)
   if res.returncode==0 and res.stdout.startswith(b'{'):
    prop=json.loads(res.stdout)['PropertyTable']['Properties'][0];path.write_bytes(res.stdout)
    print(name,prop['CID'],prop['MolecularWeight']);break
   print(name,res.stderr)
   if b'404' in res.stderr:break
