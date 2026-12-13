"""Export only unordered training hashes and target member keys for a conservative archive search."""
import json
from pathlib import Path
from hashlib import sha256

g=Path("/1/column_chromatography_prediction")
src=json.loads(Path(__file__).with_name("manifest.json").read_bytes())
keys=[]
for item in src["cases"]:
    path=g/item["source"]/"fit_receipt.json"
    assert sha256(path.read_bytes()).hexdigest()==item["fit_sha"]
    meta=json.loads(path.read_bytes())
    fit=meta["fit"]
    assert fit["train_rows"]==item["target"] and fit["initialization_seed"]==item["seed"]+2000003
    assert fit["initialization_hash"]==item["init_sha256"]
    for member in (1,2):
        keys.append(dict(seed=item["seed"],target=item["target"],arm=item["arm"],member=member,
                 train_ids_hash=fit["train_ids_hash"],initialization_seed=item["seed"]+2000003+1000033*member))
print(json.dumps(keys,sort_keys=True,indent=2))
