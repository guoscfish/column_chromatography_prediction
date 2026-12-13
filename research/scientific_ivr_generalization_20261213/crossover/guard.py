"""Guards for a single N acquisition from the original second scientific round."""
from pathlib import Path
from research.scientific_ivr_overnight_20261213.s1n import guard as prior
from research.scientific_ivr_complementarity_20261212.switch_guard import require,match

SEEDS = (157,887,2357,6101,12203)
BUDGETS = (333,365,397,429)
START,END = 2,3


def identity(seed,index,origin,row):
    match(origin,seed=seed,budget=BUDGETS[index],labeled_ids_hash=row["labeled_ids_hash"],
          pool_ids_hash=row["pool_ids_hash"],checkpoint_sha256=row["fit"]["checkpoint_sha256"],
          init_sha256=row["fit"]["initialization_hash"])
    match(row,seed=seed,active_labels=BUDGETS[index],round=index,method="scientific_purellm",
          test_truth_access_count=0)


def check_scan(scan):
    require(not scan["errors"] and not scan["banks"],"unresolved archive or possible bank")
    require(len(scan["hits"])==len(SEEDS) and {int(h["seed"]) for h in scan["hits"]}==set(SEEDS),
            "extra or missing matched fit")
    for h in scan["hits"]:
        match(h,same_pool=True,same_checkpoint=True,identical_receipt=True,method="scientific_purellm",bank=False)
    require(len(scan["acquisitions"])==len(SEEDS) and all(h["method"]=="scientific_purellm"
            for h in scan["acquisitions"]),"conflicting acquisition")
    require({(h["seed"],h["node"]) for h in scan["acquisitions"]}==
            {(h["seed"],h["node"]) for h in scan["hits"]},"detached selection")


def check_step(source,selection,acquisition):
    require(source["round"]==START and source["active_labels"]==397,"only L397 can acquire")
    prior.check_step(source,selection,acquisition)
    match(acquisition["audit"],candidate_rows=2933,reference_rows=2933,
          gradient_backend={"engine":"row"})
