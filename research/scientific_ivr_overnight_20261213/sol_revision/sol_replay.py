"""CPU-only decision replay from a sealed Sol Scientific receipt and paired N bank."""
from pathlib import Path
import os
import numpy as np

import sol_state as sol
import stage_first as stage0
from sol_state import (BRIDGE, FORMAL, GPFS, GPU, SEEDS, check, cuda, hist, once,
                       orig, prior, read, receipt_path, sha, trajectory)
from research.scientific_ivr_complementarity_20261212 import revision_adapter as runner
from research.llm_numerical_revision_stagewise_20261206 import revision as rev

ROOT = Path(os.environ["REV"])


def case(seed):
    p = prior.paths(GPFS, seed, 333)
    p.old = p.audit / "decision.json"
    p.audit = ROOT / "audit" / f"seed_{seed}"
    p.output = ROOT / "fits" / f"seed_{seed}"
    p.scientific = trajectory(seed) / "round_00"
    return p


def inputs(p):
    lock = read(ROOT / "inputs.json")
    key = str(p.seed)
    check(lock["contract"] == sha(ROOT / "CONTRACT.md")
          and sha(receipt_path(p.seed, 1)) == lock["sol"][key]
          and sha(p.old) == lock["original_D"][key]
          and all(sha(Path(m.__file__)) == lock["code"][Path(m.__file__).name]
                  for m in (sol, stage0, runner, prior, rev)), "frozen inputs or code changed")
    contract = read(p.revision / "b/contract.json")
    check(contract["revision_code_sha256"] == lock["code"]["revision.py"]
          and sha(p.task / "contract.json") == contract["source_contract_sha256"]
          and rev.SWAP_CAP == 8, "historical D contract changed")


def qualified(p):
    inputs(p)
    # Verify the accepted Sol branch and both original branches separately.
    sol.source(p.seed, 1)
    state, fit, ssel, nsel = prior.qualify(p)
    old = read(p.old)
    src = old["source"]
    check(sha(p.request) == src["original_request_sha256"] == stage0.HASHES[p.seed]
          and src["start_checkpoint_sha256"] == fit["fit"]["checkpoint_sha256"]
          and src["ordered_L_sha256"] == fit["labeled_ids_hash"]
          and src["ordered_U_sha256"] == fit["pool_ids_hash"]
          and src["numeric_selection_sha256"] == sha(p.numeric / "selection_receipt.json")
          and old["replay"]["ordered_batch_match"], "D(S), Sol, N origin mismatch")
    return state, fit, ssel, nsel


def scientific(p, state, fit, selected):
    source = p.scientific / "proposal_receipt.json"
    receipt = read(source)
    summary = read(receipt_path(p.seed, 1))
    request = sol.ROOT / "outbox" / stage0.job_id(p.seed, 0) / "request.json"
    job = read(request)
    check(job == dict(read(p.request), job_id=request.parent.name)
          and sha(request) == summary["primary_request_sha256"]
          and sha(source) == summary["accepted_sha256"]
          and receipt["reply_file_sha256"] == summary["accepted_reply_sha256"]
          and receipt["request_sha256"] == summary["accepted_request_sha256"]
          and receipt["valid"] and not receipt["errors"]
          and receipt["canonical_ids"] == selected["outgoing_ids"], "Sol receipt mismatch")
    stage = hist.resume.bind_existing_stage(orig._stage_state(state, p.data, fit), job, request.parent.name)
    # The accepted proposal is already decoded, including any scoped correction.
    # Revalidate the structured content without sending or reinterpreting any answer.
    context, proposal = stage.context, receipt["proposal"]
    assessment = hist.llm.baseline.assess(proposal, candidates=context.candidates, observed=context.observed,
                                          validator=lambda plan: hist.llm._validator(stage, plan))
    plan = {**assessment.plan, "batch_review": proposal["batch_review"]}
    ids = [context.all_row_ids[row["candidate_id"]] for row in plan["choices"]]
    decision = hist.llm.Decision(orig.digest(stage.binding), proposal, plan, assessment.comparisons,
                                 ids, assessment.validation.errors, assessment)
    check(decision.valid and proposal["feedback_interpretation"] == "NO_PRIOR_BATCH"
          and proposal["batch_review"].strip() and all(c["purpose"].strip() for c in proposal["choices"])
          and all(receipt[k] == v for k, v in decision.receipt().items()),
          "decoded Sol proposal or scientific comparisons changed")
    return orig._proposal_positions(state, stage, decision)


def replay(p):
    state, fit, selected, numeric = qualified(p)
    proposals = scientific(p, state, fit, selected)
    pool = state.context.ids(state.pool)
    sol32, n32 = [hist.v3.b32_positions(r["outgoing_ids"], pool).tolist() for r in (selected, numeric)]
    deps = rev.build_dependencies(sol32, proposals)
    bank, bank_hash, expected = prior.bank_from_archive(p, state, fit, numeric)
    old = read(p.old)
    check(old["ivr_batch"] == n32 and bank_hash == old["source"]["bank_receipt_sha256"], "different bank/N32")
    evaluator = rev.BatchEvaluator(bank, 333, sorted(set(sol32) | set(n32)))
    result = rev.choose_d(evaluator, sol32, n32, deps)
    ng = evaluator(n32)
    check(np.isclose(ng, expected, atol=1e-10, rtol=1e-7) and abs(ng - old["ivr_gain"]) < 1e-10,
          "N32 gain does not match paired original")
    source = dict(start_checkpoint_sha256=fit["fit"]["checkpoint_sha256"],
                  ordered_L_sha256=fit["labeled_ids_hash"], ordered_U_sha256=fit["pool_ids_hash"],
                  start_fit_sha256=sha(p.scientific / "fit_receipt.json"),
                  scientific_selection_sha256=sha(p.scientific / "selection_receipt.json"),
                  accepted_sha256=sha(p.scientific / "proposal_receipt.json"),
                  numeric_selection_sha256=sha(p.numeric / "selection_receipt.json"),
                  sol_L365_sha256=sha(receipt_path(p.seed, 1)), original_D_sha256=sha(p.old),
                  bank_receipt_sha256=bank_hash, bank_sha256=sha(p.numeric / "acquisition_artifacts/gradient_bank.npy"),
                  inputs_sha256=sha(ROOT / "inputs.json"), replay_code_sha256=sha(Path(__file__)))
    record = dict(**result, batch_ids=[pool[i] for i in result["batch"]], seed=p.seed, budget=333, source=source,
                  science_batch=sol32, ivr_batch=n32, ivr_gain=ng, ivr_gain_error=abs(ng-expected),
                  required_peers={str(k): list(v) for k,v in deps.items()},
                  new_gradient_banks=0, api_requests=0, test_truth_access_count=0)
    prior.validate_decision(record)
    independent(bank, record, old)
    return record


def independent(bank, record, old):
    """Re-score with a different candidate index, apply sealed slots, and replay D(S)."""
    combined = sorted(set(record["science_batch"] + old["science_batch"] + old["ivr_batch"]), reverse=True)
    evaluate = rev.BatchEvaluator(bank, 333, combined)
    for d in (record, old):
        deps = {int(k): tuple(v) for k, v in d["required_peers"].items()}
        rows = list(d["science_batch"])
        check(len(set(rows)) == 32 and abs(evaluate(rows)-d["gain_before"]) <= 1e-10,
              "initial batch or gain drift")
        i = 0
        while i < len(d["changes"]):
            size = d["changes"][i]["group_size"]
            group = d["changes"][i:i+size]
            initial = evaluate(rows)
            check(0 < size == len(group), "incomplete group")
            for item in group:
                slot = item["slot"]
                check(item["outgoing"] == rows[slot] == d["science_batch"][slot]
                      and item["incoming"] in d["ivr_batch"] and item["incoming"] not in rows
                      and item["incoming"] not in d["science_batch"]
                      and abs(initial-item["gain_before_group"]) <= 1e-10, "bad slot or initial gain")
                rows[slot] = item["incoming"]
            after = evaluate(rows)
            check(after > initial and all(abs(after-r["gain_after_group"]) <= 1e-10 for r in group)
                  and not rev.missed_dependencies(rows, deps), "non-improving or illegal group")
            i += size
        check(rows == d["batch"] and i == d["actual_swaps"] <= 8
              and abs(evaluate(rows)-d["gain_after"]) <= 1e-10, "decision mismatch")
    prior.reproduce_333(prior.paths(GPFS, old["seed"], 333), old)


def public(d):
    return dict(seed=d["seed"], budget=d["budget"], source=d["source"],
                ordered_batch_sha256=orig.stable_hash(d["batch_ids"]), swaps=d["actual_swaps"],
                dependencies=sum(map(len,d["required_peers"].values())), gain_before=d["gain_before"],
                gain_after=d["gain_after"], gain_N=d["ivr_gain"], trials=d["complete_trial_count"],
                overlap_with_N=len(set(d["science_batch"]) & set(d["ivr_batch"])),
                final_overlap_with_N=len(set(d["batch"]) & set(d["ivr_batch"])),
                no_swap=d["no_swap"], new_gradient_banks=0, api_requests=0, test_truth_access_count=0)


def decide(p, *, seal=False):
    d = replay(p)
    path = p.audit / "decision.json"
    if seal:
        once(path, d)
    check(read(path) == d, "offline decision differs")
    summary = dict(**public(d), decision_sha256=sha(path))
    if seal:
        once(ROOT / f"evidence/seed_{p.seed}_decision.json", summary)
    check(read(ROOT / f"evidence/seed_{p.seed}_decision.json") == summary, "decision summary changed")
    print(p.seed, "PASS ordered batch, bank, dependencies, D(S) and D(Sol)", sha(path),
          "swaps", d["actual_swaps"], "edges", summary["dependencies"], flush=True)
    return d, sha(path)
