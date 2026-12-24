from rdkit import Chem,rdBase
from rdkit.Chem import rdFingerprintGenerator,Descriptors,rdMolDescriptors
from rdkit.Chem.MolStandardize.rdMolStandardize import FragmentParent,Uncharger
from rdkit.Chem.Scaffolds.MurckoScaffold import MurckoScaffoldSmiles
from fetch_names import key,url,norm
from source_check import *
import hashlib
fmoc='NC(=O)OCC1c2ccccc2-c2ccccc21'
# Two mirrored forms generated later. MW and aliases independently checked on author-side MS data.
amino={'AZ1':'COC(=O)C(N)Cc1c[nH]c2ccccc12',
       'AZ3':'O=C(O)C(Cc1cccc(Br)c1)'+fmoc,
       'AZ6':'O=C(O)C(CCCNC(N)=O)'+fmoc,
       'AZ8':'O=C(O)C(CC#C)'+fmoc,
       'AZ11':'O=C(O)C(COC(C)(C)C)'+fmoc}
def vectors():
 print('RDKit',rdBase.rdkitVersion)
 a1=pd.read_csv(RES/'A1_descriptors.csv').set_index('name')
 a2=pd.read_csv(RES/'A2_alpha_SI_matrix.csv').set_index('name')
 mw2={}
 for phase in ['acidic','basic']:
  w=load(DIR/('Achiral models '+phase+' mobile phase.xlsx')).worksheets[0]
  mw2[phase]={norm(n):float(v) for n,v in w.iter_rows(min_row=2,max_col=2,values_only=True)}
  assert set(mw2[phase])==set(a2.index)
 names=sorted(set(a1.index)|set(a2.index))
 gen=rdFingerprintGenerator.GetMorganGenerator(radius=2,fpSize=2048,includeChirality=True)
 records=[];xs=[]
 for n in names:
  if n not in amino:
   p=json.loads(key(n).read_text())['PropertyTable']['Properties'][0]
   smiles=p['SMILES'];cid=p['CID'];link=url(n)
  else:
   smiles=amino[n];cid=None;link='A2 S1-S12, structure transcribed from published amino acid name'
  mol=Uncharger().uncharge(FragmentParent(Chem.MolFromSmiles(smiles)))
  mw=Descriptors.MolWt(mol)
  centers=Chem.FindMolChiralCenters(mol,includeUnassigned=True,useLegacyImplementation=False)
  assert len(centers)==1,(n,centers)
  pair=[];fps=[]
  for tag in [Chem.ChiralType.CHI_TETRAHEDRAL_CW,Chem.ChiralType.CHI_TETRAHEDRAL_CCW]:
   tmp=Chem.Mol(mol)
   tmp.GetAtomWithIdx(centers[0][0]).SetChiralTag(tag)
   Chem.AssignStereochemistry(tmp,cleanIt=True,force=True)
   pair.append(Chem.MolToSmiles(tmp,isomericSmiles=True))
   fps.append(gen.GetFingerprintAsNumPy(tmp).astype(float))
  assert pair[0]!=pair[1],(n,pair)
  xs.append(np.mean(fps,axis=0))
  parent=Chem.MolToSmiles(mol,isomericSmiles=False)
  scaffold=MurckoScaffoldSmiles(mol=mol,includeChirality=False)
  bad=[];h=[a.GetSymbol() for a in mol.GetAtoms()]
  if n in a1.index:
   assert abs(mw-a1.loc[n,'Mr'])<.8,(n,mw,a1.loc[n,'Mr'])
   for element in ['C','N','O','S','Cl','F']:
    if h.count(element)!=a1.loc[n,element]:bad.append('%s %d vs %d'%(element,h.count(element),a1.loc[n,element]))
  if n in a2.index:
   assert max(abs(mw-mw2[phase][n]) for phase in mw2)<2.2,(n,mw,mw2['acidic'][n])
  records.append(dict(name=n,A1=n in a1.index,A2=n in a2.index,A2complete=n in a2.index and bool(a2.loc[n].notna().all()),
   parent=parent,scaffold=scaffold,dictionary_smiles=smiles,cid=cid,mirror1=pair[0],mirror2=pair[1],formula=rdMolDescriptors.CalcMolFormula(mol),mw=mw,
   source_Mr_A1=a1.loc[n,'Mr'] if n in a1.index else None,source_MW_acidic_A2=mw2['acidic'].get(n),source_MW_basic_A2=mw2['basic'].get(n),count_discrepancy='; '.join(bad),source=link))
 tab=pd.DataFrame(records).set_index('name')
 assert not tab.parent.duplicated().any()
 tab.to_csv(RES/'structure_keys.csv')
 tab[tab.A1&tab.A2].to_csv(RES/'overlap_A1_A2.csv')
 print('Structures',len(names),'overlap',int((tab.A1&tab.A2).sum()),int((tab.A1&tab.A2complete).sum()),'flags',list(tab.index[tab.count_discrepancy!='']))
 x=np.array(xs);g=x@x.T
 k=g/(g.diagonal()[:,None]+g.diagonal()[None,:]-g)
 assert np.allclose(np.diag(k),1.) and np.isfinite(k).all()
 pd.DataFrame(k,index=names,columns=names).to_csv(RES/'structural_similarity.csv',float_format='%.14g')
def components(tab,k,regime):
 n=len(tab);idx=np.arange(n);names=tab.index
 for i,j in zip(*np.triu_indices(n,1)):
  strict=regime=='strict'
  same=tab.parent.iat[i]==tab.parent.iat[j]
  fam=(names[i] in amino and names[j] in amino and 'AZ1' not in (names[i],names[j]))
  scaf=bool(tab.scaffold.iat[i]) and tab.scaffold.iat[i]==tab.scaffold.iat[j]
  if same or (regime!='parent' and ((strict and scaf) or fam or k[i,j]>=(.4 if strict else .5))):
   idx[idx==idx[j]]=idx[i]
 return idx
def split(g,seed):
 rng=np.random.default_rng(seed)
 n=len(g);levels=np.unique(g);nfold=min(len(levels),5 if len(levels)>=20 else 3)
 folds=np.full(n,-1);sizes=np.zeros(nfold,dtype=int)
 for key in sorted(rng.permutation(levels),key=lambda t:-(g==t).sum()):
  f=int(rng.choice(np.flatnonzero(sizes==sizes.min())))
  folds[g==key]=f;sizes[f]+=(g==key).sum()
 assert min(sizes)>0 and min(folds)>=0
 return folds
if __name__=='__main__':
 vectors()
 tab=pd.read_csv(RES/'structure_keys.csv',index_col=0,keep_default_na=False)
 sim=pd.read_csv(RES/'structural_similarity.csv',index_col=0)
 for field in ['A1','A2complete']:
  t=tab[tab[field]];k=sim.loc[t.index,t.index].to_numpy()
  for regime in ['primary','strict','parent']:
   g=components(t,k,regime)
   print(field,regime,'groups',len(set(g)),'max',np.bincount(g).max(),'folds',np.bincount(split(g,157)))
