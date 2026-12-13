"""Pure checks shared by the CPU smoke, admission gate and GPU continuation."""
from statistics import mean
from research.scientific_ivr_overnight_20261213.s1n import guard as prior
from research.scientific_ivr_complementarity_20261212.switch_guard import BUDGETS, require, match

START,END=3,10
SEEDS=(157,887,2357,6101,12203)
METRIC="combined_normalized_rmse"
FOLLOWUP="4b7a29d7bed64d20a0053c69eed66977ea616bae705f20cc2f51a72c61716f4b"


def decision(rows):
    require(tuple(r["seed"] for r in rows)==SEEDS,"missing, duplicated or unordered pilot")
    deltas={}
    for r in rows:
        match(r,verified=True,budget=429,test_truth_access_count=0,api_requests=0)
        require(r["development"]["all_outputs_finite"] and r["S_metrics"]["all_outputs_finite"],
                "invalid development results")
        deltas[r["seed"]]=r["development"][METRIC]-r["S_metrics"][METRIC]
    omit={str(s):mean(v for k,v in deltas.items() if k!=s) for s in SEEDS}
    wins=sum(x<0 for x in deltas.values())
    return dict(eligible=wins>=4 and max(omit.values())<0,wins=wins,delete_one=omit,
                delta={str(k):v for k,v in deltas.items()},followup_sha256=FOLLOWUP)


def check_origin(row,sealed):
    match(row,active_labels=429,round=START,method="current_ivr",seed=sealed["seed"],
          reused_stage_a=False,test_truth_access_count=0,labeled_ids_hash=sealed["labeled_ids_hash"],
          pool_ids_hash=sealed["pool_ids_hash"],validation=sealed["development"])
    match(row["fit"],member=0,checkpoint_sha256=sealed["checkpoint_sha256"],train_rows=429,
          validation_rows=416,test_labels_used_for_fit_or_checkpoint_selection=0)


def check_step(source,selection,acquisition):
    require(START<=source["round"]<END,"outside S2N extension")
    prior.check_step(source,selection,acquisition)
    match(acquisition["audit"],candidate_rows=3330-source["active_labels"],gradient_backend={"engine":"row"})


def next_budget(current):
    require(current in BUDGETS[START:END],"bad source budget")
    return current+32


def check_scan(scan):
    require(not scan["errors"] and not scan["banks"] and not scan["acquisitions"],
            "possible existing L429 transition or unreadable receipt")
    if scan["root"].startswith("/1/"):
        require(len(scan["hits"])==5 and {int(h["seed"]) for h in scan["hits"]}==set(SEEDS),
                "incomplete or duplicated SSN inventory")
    for h in scan["hits"]:
        match(h,same_pool=True,same_checkpoint=True,identical_receipt=True,method="current_ivr",bank=False)
