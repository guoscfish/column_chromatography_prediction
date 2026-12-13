"""Provenance rules shared by EIAS and the offline analysis. No training imports."""
import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PAIR = ROOT.parent / "proposals"
OLD = ROOT.parents[1] / "scientific_ivr_overnight_20261213/repeats"
SEEDS = (157,887,2357,6101,12203)
ARMS = ("a","b")
ERR = "combined_normalized_rmse"
DEV = (ERR,"V1_rmse","V2_rmse","V1_r2","V2_r2")
GPU = ("GPU-8e00723b-d322-e0a4-6409-bfadc77bd4d6","GPU-ac1a4c81-6e5d-c41e-1394-218af25c9556")
BRIDGE = ("765814af39a51ca9e8c9e8f3217e39f834cf498cd096208465d0c14ffbc588fa",
          "9a4fdf87f71884f12369a618e13dc85b583b8e9cd1f784468fbc75179b23a09f")
FIXED = ("seed","target","arm","origin_ckpt","previous_L","previous_U","context","scale",
         "fit0_sha256","L","U","selection_sha256","reveal_sha256","batch","member0_sha256")
COMMON = ("seed","target","origin_ckpt","previous_L","previous_U","context","scale")
ZERO = ("test_truth_access_count","unlabeled_truth_count","api_calls","gradient_banks")


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def fixed_inputs(archives):
    lock = read(ROOT/"inputs.json")
    check(sha(ROOT/"CONTRACT.md")==lock["protocol"] and sha(OLD/"repeat.py")==lock["repeat"]
          and all(sha(PAIR/k)==v for k,v in lock["pair"].items())
          and all(sha(archives/k)==v for k,v in lock["old"].items()),"frozen inputs changed")
    controls = OLD/"controls.json" if archives.name=="receipts" else archives/"controls.json"
    run = read(archives/"run.json")
    complete = read(archives/"complete.json")
    check(sha(controls)==lock["controls"]==run["controls"]
          and run["code"]["repeat.py"]==lock["repeat"]
          and complete["run_sha"]==lock["old"]["run.json"] and complete["new_fits"]==106,
          "historical repeat run mismatch")
    return lock


def validate_row(row,seed,arm,m,control=None):
    check((row["seed"],row["target"],row["arm"],row["member"])==(seed,365,arm,m)
          and all(row[k]==0 for k in ZERO) and row["all_outputs_finite"]
          and all(math.isfinite(row[k]) for k in DEV)
          and row["initialization"]==seed+2000003+1000033*m
          and row["training_seed"]==seed+3000017+1000033*m, "wrong seed, training RNG, access or metric")
    if control is not None:
        check(all(row[k]==control[k] for k in COMMON)
              and row["initialization_hash"]==control["initialization_hash"], "different member or source state")


def controls(archives,seed):
    rel = f"groups/L365/seed_{seed}.json"
    group = read(archives/rel)
    check(sha(archives/rel)==read(archives/"complete.json")["groups"][rel]
          and group["run_sha"]==sha(archives/"run.json"), "old reference mismatch")
    rows = {(r["arm"],r["member"]):r for r in group["rows"] if r["arm"] in ("S","N")}
    check(len(group["rows"])==9 and len(rows)==6,"missing historical controls")
    for arm in ("S","N"):
        for m in range(3):
            row=rows[arm,m]
            validate_row(row,seed,arm,m,rows["S",m])
            check(all(row[k]==rows[arm,0][k] for k in FIXED),"historical member order drift")
    return rows


def score_check(seed,score,lock,source):
    check(seed in SEEDS and score["seed"]==seed and set(score["arms"])==set(ARMS)
          and score["test_truth_access_count"]==score["new_gradient_banks"]==0
          and score["source_sha256"]==lock["pair"]["worker/score.py"]
          and score["contract_sha256"]==lock["pair"]["PROTOCOL.md"]
          and score["history_sha256"]==lock["pair"]["worker/prior.json"]
          and score["checkpoint"]==source["origin_ckpt"]
          and score["labeled"]==source["previous_L"] and score["pool"]==source["previous_U"],
          "unbound proposal scores")
    accepted = []
    for arm in ARMS:
        meta=score["arms"][arm]
        check(type(meta["accepted"]) is bool and score["statuses"][arm]==(
            "ACCEPTED" if meta["accepted"] else "SCIENTIFIC_REJECTED"), "invalid acceptance")
        if meta["accepted"]:
            check(meta["batch_sha256"] and meta["target_labeled_sha256"] and meta["validation_sha256"]
                  and meta["replies"] and not meta["historical_hit"], "historical match or missing evidence")
            accepted.append(arm)
        else:
            check(arm not in score["gains"], "rejected arm was scored")
    gains=score["gains"]
    for key in (*accepted,"N","S","prior_sol"):
        check(math.isfinite(gains[key]) and gains[key]>=0 and 0<=score["score_replay_error"][key]<1e-9,
              "unverified batch gain")
    winner = ("a" if gains["a"]>=gains["b"] else "b") if len(accepted)==2 else None
    check(score["selected"]==winner,"winner differs from blind IVR rule")
    return accepted


def member0_check(seed,arm,record,score,digest):
    meta=score["arms"][arm]
    duplicate = (arm=="b" and score["arms"]["a"].get("batch_sha256")==meta["batch_sha256"])
    check(meta["accepted"] and score["statuses"][arm]=="ACCEPTED" and record["seed"]==seed
          and (record["draw"],record["round"],record["budget"])==(arm,1,365)
          and record["score_sha256"]==digest and record["source_checkpoint_sha256"]==score["checkpoint"]
          and record["ordered_batch_sha256"]==meta["batch_sha256"]
          and record["labeled_ids_hash"]==meta["target_labeled_sha256"]
          and record["accepted_sha256"]==meta["validation_sha256"]
          and record["accepted_after_repair"]==meta["repair"]
          and record["primary_request_sha256"]==meta["primary_sha256"]
          and record["accepted_reply_sha256"]==meta["replies"][-1]
          and (record["model"],record["effort"])==("gpt-6.2-sol","max")
          and record["test_truth_access_count"]==record["new_gradient_banks"]==0
          and record["new_fits"]==int(not duplicate)
          and record.get("reuse_from")==("a" if duplicate else None)
          and record["physical_gpu_uuid"]==GPU[1] and record["bridge_sha256"]==BRIDGE[1]
          and record["development"]["all_outputs_finite"] and all(math.isfinite(record["development"][k]) for k in DEV),
          "unverified member 0")
    return "a" if duplicate else arm


def recovery(intent, result, model_status):
    if intent and model_status=="complete":
        return "verify"
    check(not intent and not result and model_status=="unstarted", "partial model or orphan intent; no automatic retry")
    return "new"
