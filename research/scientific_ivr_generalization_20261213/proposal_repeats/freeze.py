"""Create the immutable hash list locally before the new technical repeats."""
from pathlib import Path
from hashlib import sha256
import json

HERE = Path(__file__).resolve().parent
OLD = HERE.parents[1] / "scientific_ivr_overnight_20261213/repeats"
PAIR = HERE.parent / "proposals"


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


if __name__ == "__main__":
    files = ("PROTOCOL.md","worker/score.py","worker/prior.json","worker/launch_fit.py",
             "worker/sol_state.py","worker/train.py","worker/stage_first.py")
    prior = ("run.json","complete.json",*[f"groups/L365/seed_{s}.json" for s in (157,887,2357,6101,12203)])
    manifest = dict(protocol=digest(HERE/"CONTRACT.md"),repeat=digest(OLD/"repeat.py"),
                    controls=digest(OLD/"controls.json"), old={p:digest(OLD/"receipts"/p) for p in prior},
                    pair={p:digest(PAIR/p) for p in files})
    path=HERE/"inputs.json"
    content=json.dumps(manifest,sort_keys=True,indent=2)+"\n"
    if path.exists():
        if path.read_text()!=content:
            raise ValueError("frozen inputs no longer match")
    else:
        path.write_text(content)
