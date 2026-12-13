"""Count matched molecule slots at identical budgets across I and C, using IDs only."""
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import sys

D=Path(__file__).resolve().parent
G=D.parents[1]
SPLITS=G/"worktree/studies/active_learning/qgeognn_v2_row_sequential_b32/splits"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def compare(writer):
    idx={r["outer_seed"]:r for r in read(SPLITS/"split_manifest.json")["splits"]}
    for s in [157,887,2357,6101,12203]:
        f=SPLITS/f"row_seed_{s}.csv"
        if sha(f)!=idx[s]["sha256"]:
            raise ValueError("split changed")
        with f.open() as stream:
            mol={row["sample_id"]:row["canonical_smiles"] for row in csv.DictReader(stream)}
        for b in [333,365,397]:
            data={}
            root=D.parent/"kernel" if b==333 else D
            for a in ("I","C"):
                path=root/"decisions"/f"L{b}"/f"seed_{s}"/f"{a}.json"
                rec=root/"training"/f"L{b}"/f"seed_{s}"/a/"result.json"
                if sha(path)!=read(rec)["decision"]:
                    raise ValueError("frozen batch changed")
                data[a]=read(path)["ids"]
            left,right=[[mol[i] for i in data[a]] for a in ("I","C")]
            writer.writerow([s,b,sum(x==y for x,y in zip(left,right,strict=True)),
                sum((Counter(left)&Counter(right)).values()),len(set(data["I"]) & set(data["C"]))])


if __name__=="__main__":
    writer=csv.writer(sys.stdout,lineterminator="\n")
    writer.writerow(["seed","budget","same_molecule_slot","matched_count","identical_rows"])
    compare(writer)
