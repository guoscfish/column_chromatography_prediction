"""Offline, label-free reproduction of dependency-constrained D at three real S states.

The only observations available to the scientific validator are those in the
historical prompt. No model is loaded. Never create or repair a source file.
"""
from argparse import ArgumentParser
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace
import traceback

import numpy as np
from threadpoolctl import threadpool_limits

from research.llm_numerical_revision_stagewise_20261206 import continuation as hist, revision
from research.llm_numerical_revision_stagewise_20261206.revision import (
    BatchEvaluator, apply_changes, build_dependencies, choose_d,
)

orig, sha, read, once, check = hist.original, hist.sha, hist.read, hist.once, hist.require
SEEDS = hist.SEEDS
ROUNDS = {333: 0, 429: 3, 525: 6}
GPFS = Path("/1/column_chromatography_prediction")
STUDY = "scientific_ivr_complementarity_20261212"


def paths(gpfs, seed, budget):
    index = ROUNDS[budget]
    task = gpfs / "llm_numerical_overnight_20261205" / "task_d"
    revision_root = gpfs / "llm_numerical_revision_stagewise_20261206"
    supplemental = (seed, budget) == (2357, 525)
    stage = revision_root / ("a_recovery_2357" if supplemental else "a")
    short = gpfs / "lmabo_adaptive_acquisition_20261209" / "phase0b_20261211"
    route = f"round_{index:02d}"
    s_root = task / "phase_D" if index == 0 else stage / "pure"
    numeric = {0: task / "phase_D" / "rounds" / f"A-{seed}",
               3: short / "counterfactual_s_origin" / "rounds" / f"N-{seed}",
               6: stage / "switch" / "rounds" / f"IVR-{seed}"}[index]
    job = (f"d-formal-shared-{seed}-r0" if index == 0 else
           f"{'a1' if supplemental else 'a'}-formal-B-{seed}-r{index}")
    output = gpfs / STUDY
    case = Path(f"L{budget}") / f"seed_{seed}"
    return SimpleNamespace(
        task=task, revision=revision_root, stage=stage, short=short, index=index,
        seed=seed, budget=budget, data=task.parent / "source_task_d_20261206",
        scientific=s_root / "rounds" / f"B-{seed}" / route, numeric=numeric / route,
        cache={0: task, 3: short, 6: stage}[index] / "gradient_cache",
        request=(task if index == 0 else stage) / "outbox" / job / "request.json",
        audit=output / "revision_audit" / case, output=output / "revision" / case,
    )


def source_node(path, seed, index, method, ids, val, labeled, pool, *, transition=True):
    fit_path = path / "fit_receipt.json"
    fit = read(fit_path)
    identity = dict(seed=seed, round=index, method=method, active_labels=333+32*index,
                    test_truth_access_count=0)
    check(all(fit[k] == v for k, v in identity.items())
          and fit["labeled_ids_hash"] == orig.stable_hash(ids[labeled].tolist())
          and fit["pool_ids_hash"] == orig.stable_hash(ids[pool].tolist())
          and fit["fit"]["checkpoint_sha256"] == sha(path / "model/best.pt"),
          f"{path}: unexpected state or checkpoint")
    for name, rows in (("labeled_indices", labeled), ("unlabeled_indices", pool), ("validation_indices", val)):
        check(np.array_equal(rows, orig.phase_integrity.checked_array(path, fit, name)),
              f"{path}: different {name}")
    if not transition:
        return fit
    next_l, next_u, _ = orig.phase_integrity.verify_transition(
        path, {}, identity, fit_path, labeled, pool, ids, val)
    selected = read(path / "selection_receipt.json")
    hist.v3.verify_files(path, selected["files"])
    contract = selected["acquisition_contract"]
    check(contract["method"] == method and contract["outer_seed"] == seed
          and contract["source_round"] == index
          and contract["source_checkpoint_sha256"] == fit["fit"]["checkpoint_sha256"],
          f"{path}: selection not bound to source")
    return fit, selected, next_l, next_u


def qualify(p):
    """Reconstruct ordered S prefix via sealed B32 receipts without replaying labels."""
    part = orig.admission.formal_partition(p.seed)
    ids = part.sample_id.astype(str).to_numpy()
    labeled, pool, val = (part.loc[part.role.eq(k), "canonical_index"].to_numpy(int)
                          for k in ("l0", "u0", "validation"))
    base = p.task / "phase_D" / "rounds" / f"B-{p.seed}"
    source = read(base / "source.json")
    for arm in (p.scientific, p.numeric):
        anchor = read(arm.parent / "source.json")
        check(all(anchor[k] == source[k] for k in ("training", "target_scales", "context_hash")),
              "inconsistent normalization, training or context")
    for i in range(p.index):
        parent = base if i < 3 else p.scientific.parent
        node = parent / f"round_{i:02d}"
        _, history, labeled, pool = source_node(
            node, p.seed, i, hist.METHOD, ids, val, labeled, pool)
        check(history["outgoing_ids"] == read(node / "proposal_receipt.json")["canonical_ids"],
              "non-S prefix")
    sfit, ssel, sl, su = source_node(p.scientific, p.seed, p.index, hist.METHOD, ids, val, labeled, pool)
    nfit, nsel, nl, nu = source_node(p.numeric, p.seed, p.index, "current_ivr", ids, val, labeled, pool)
    check(sfit["fit"] == nfit["fit"], "S/N differ in checkpoint or fit")
    for node, fit, next_l, next_u in ((p.scientific, sfit, sl, su), (p.numeric, nfit, nl, nu)):
        post = node.parent / f"round_{p.index+1:02d}"
        source_node(post, p.seed, p.index+1, fit["method"], ids, val, next_l, next_u, transition=False)
    if p.index == 3:
        prior = base / "round_03" / "fit_receipt.json"
        check(sha(prior) == sfit["source_fit_receipt_sha256"] == nfit["source_fit_receipt_sha256"],
              "L429 anchors must originate from Task D scientific")
    if p.index == 6:
        handoff = p.stage / "handoffs" / str(p.seed) / "manifest.json"
        check(sha(handoff) == nfit["source_fit_receipt_sha256"]
              and read(handoff)["files"]["fit_receipt.json"] == sha(p.scientific / "fit_receipt.json")
              and read(handoff)["study_contract_sha256"] == sha(p.stage / "contract.json"),
              "L525 handoff changed")
        if p.seed == 2357:
            complete = read(p.stage / "complete.json")
            check(complete["status"] == "COMPLETE" and complete["recovery_seed"] == p.seed
                  and complete["contract_sha256"] == sha(p.stage / "contract.json"),
                  "supplemental recovery missing")
    context = SimpleNamespace(ids=lambda rows: ids[rows].tolist(),
                              preprocessing={"target_scales": source["target_scales"]})
    state = SimpleNamespace(seed=p.seed, round=p.index, directory=p.scientific,
                            context=context, labeled=labeled, pool=pool)
    return state, sfit, ssel, nsel


def scientific_evidence(p, state, fit, selected):
    check((p.scientific / "llm_state.json").is_file(), "missing frozen prompt state")
    frozen = orig._stage_state(state, p.data, fit)
    job = p.request.parent.name
    stage = hist.resume.bind_existing_stage(frozen, read(p.request), job)
    receipt = read(p.scientific / "proposal_receipt.json")
    executed = read(p.scientific / "executed_proposal.json")
    check(receipt["valid"] and not receipt["errors"]
          and receipt["job_id"] in (job, job+"-repair")
          and receipt == read(p.request.with_name("accepted_proposal.json"))
          and receipt["binding_sha256"] == orig.digest(stage.binding)
          and executed["proposal_receipt_sha256"] == sha(p.scientific / "proposal_receipt.json")
          and executed["fit_checkpoint_sha256"] == fit["fit"]["checkpoint_sha256"]
          and executed["final_ids"] == selected["outgoing_ids"] == receipt["canonical_ids"],
          "unbound scientific proposal")
    reply = orig._response(p.request.parent, p.request, job)
    decision = hist.assess(stage, reply["text"])
    if receipt["job_id"] != job:
        repair = p.request.parent.with_name(receipt["job_id"]) / "request.json"
        scope, messages = hist.llm.repair_request(stage, decision)
        check(read(repair)["messages"] == messages, "repair outside original scope")
        reply = orig._response(repair.parent, repair, repair.parent.name)
        decision = hist.assess(stage, reply["text"], prior=decision, scope=scope)
    check(reply["status"] == "completed" and decision.valid
          and all(reply[k] == receipt[k] for k in ("response_id", "request_sha256", "wire_mode", "key_slot"))
          and all(receipt[k] == v for k, v in decision.receipt().items()),
          "scientific plan or comparisons differ after original validation")
    return orig._proposal_positions(state, stage, decision)


def bank_from_archive(p, state, fit, selected):
    artifact = p.numeric / "acquisition_artifacts"
    c = selected["acquisition_contract"]
    check(c == read(artifact / "contract.json")
          and c["ordered_labeled_ids_hash"] == fit["labeled_ids_hash"]
          and c["ordered_pool_ids_hash"] == c["ordered_reference_ids_hash"] == fit["pool_ids_hash"],
          "not the paired Current-U selection")
    config = hist.cuda.CONFIG["acquisition"]["gradient"]
    packages = read(p.task / "contract.json")
    gpu = packages["gpu_uuid"]
    if p.index == 3:
        gpu = read(p.short / "counterfactual_s_origin" / f"seed_{p.seed}_contract.json")["physical_gpu_uuid"]
    key = dict(ordered_ids_hash=orig.stable_hash(state.context.ids(np.r_[state.labeled, state.pool])),
               checkpoint_sha256=fit["fit"]["checkpoint_sha256"],
               mapping=[config["sketch_dimension"], p.seed+config["projection_seed_offset"]],
               code_sha256=sha(hist.cuda.STUDY / "gradients.py"), device_uuid=gpu.removeprefix("GPU-"),
               torch_version=packages["packages"]["torch"])
    path = p.cache / (orig.stable_hash(key) + ".json")
    metadata = read(path)
    check(metadata["input"] == key and metadata["backend"]["engine"] == "row"
          and metadata["matrix_sha256"] == sha(path.with_suffix(".npy")), "bank metadata mismatch")
    raw = np.load(path.with_suffix(".npy"), allow_pickle=False)
    scales = [state.context.preprocessing["target_scales"][k] for k in ("V1", "V2")]
    bank = raw / np.array(scales)[None, :, None]
    check(bank.shape == (3330, 2, 512) and np.isfinite(bank).all()
          and np.array_equal(bank, np.load(artifact / "gradient_bank.npy", allow_pickle=False)),
          "normalization or bank mismatch")
    return bank, sha(path), c["audit"]["initial_risk"] - c["audit"]["final_risk"]


def validate_decision(d):
    changes = [(x["outgoing"], x["incoming"]) for x in d["changes"]]
    deps = {int(k): tuple(v) for k, v in d["required_peers"].items()}
    union = sorted(set(d["science_batch"]) | set(d["ivr_batch"]))
    check(d["batch"] == list(apply_changes(d["science_batch"], changes, union, deps))
          and d["actual_swaps"] == len(changes)
          and d["no_swap"] == (not changes), "invalid dependency, slot or change count")


def reproduce_333(p, d):
    root = p.revision / "b" / "seeds" / str(p.seed)
    archived = read(root / "D_decision.json")
    provenance = read(root / "qualification.json")
    check(archived["qualification_sha256"] == sha(root / "qualification.json")
          and all(provenance[k] == d["source"][k] for k in (
              "accepted_original_proposal_sha256", "bank_receipt_sha256", "ordered_L_sha256",
              "ordered_U_sha256", "original_request_sha256", "start_checkpoint_sha256", "start_fit_sha256"))
          and read(root / "D_L365.json")["decision_sha256"] == sha(root / "D_decision.json"),
          "historical revision lineage changed")
    check(all(archived[k] == d[k] for k in (
        "batch", "batch_ids", "dependencies", "actual_swaps", "complete_trial_count", "no_swap")),
        "historical D batch differs")
    errors = [abs(d[k] - archived[k]) for k in ("gain_before", "gain_after")]
    for old, new in zip(archived["changes"], d["changes"], strict=True):
        check(all(old[k] == new[k] for k in ("slot", "outgoing", "incoming", "group_size")),
              "historical D changes differ")
        errors += [abs(old[k]-new[k]) for k in ("gain_before_group", "gain_after_group")]
    check(max(errors) <= 1e-10, "historical D gains differ")
    return {"ordered_batch_match": True, "max_abs_gain_error": max(errors),
            "historical_decision_sha256": sha(root / "D_decision.json")}


def replay(p):
    started = perf_counter()
    reference = read(p.revision / "b" / "contract.json")
    check(sha(Path(revision.__file__)) == reference["revision_code_sha256"]
          and sha(p.task / "contract.json") == reference["source_contract_sha256"],
          "revision or Task D code lineage changed")
    state, fit, ssel, nsel = qualify(p)
    proposals = scientific_evidence(p, state, fit, ssel)
    pool = state.context.ids(state.pool)
    science, ivr = (hist.v3.b32_positions(sel["outgoing_ids"], pool).tolist() for sel in (ssel, nsel))
    deps = build_dependencies(science, proposals)
    bank, bank_hash, expected = bank_from_archive(p, state, fit, nsel)
    evaluator = BatchEvaluator(bank, p.budget, sorted(set(science) | set(ivr)))
    check(np.isclose(evaluator(ivr), expected, rtol=1e-7, atol=1e-10), "IVR score mismatch")
    result = choose_d(evaluator, science, ivr, deps)
    source = {
        "accepted_original_proposal_sha256": sha(p.scientific / "proposal_receipt.json"),
        "bank_receipt_sha256": bank_hash, "ordered_L_sha256": fit["labeled_ids_hash"],
        "ordered_U_sha256": fit["pool_ids_hash"], "original_request_sha256": sha(p.request),
        "start_checkpoint_sha256": fit["fit"]["checkpoint_sha256"],
        "start_fit_sha256": sha(p.scientific / "fit_receipt.json"),
        "scientific_selection_sha256": sha(p.scientific / "selection_receipt.json"),
        "numeric_selection_sha256": sha(p.numeric / "selection_receipt.json"),
        "revision_code_sha256": reference["revision_code_sha256"], "job_id": p.request.parent.name,
    }
    record = dict(**result, batch_ids=[pool[i] for i in result["batch"]], seed=p.seed, budget=p.budget,
                  source=source, science_batch=science, ivr_batch=ivr, ivr_gain=evaluator(ivr),
                  ivr_gain_error=abs(evaluator(ivr)-expected), required_peers={str(k):list(v) for k,v in deps.items()},
                  new_gradient_banks=0, api_requests=0, test_truth_access_count=0)
    validate_decision(record)
    if p.budget == 333:
        record["replay"] = reproduce_333(p, record)
    path = p.audit / "decision.json"
    once(path, record)
    print(p.budget, p.seed, "PASS", "elapsed_seconds", round(perf_counter()-started, 3),
          "swaps", result["actual_swaps"], "sha256", sha(path), flush=True)
    return sha(path)


def certification(gpfs):
    hashes = {}
    for seed in SEEDS:
        path = paths(gpfs, seed, 333).audit / "decision.json"
        check(read(path)["replay"]["ordered_batch_match"], "L333 replay missing")
        hashes[str(seed)] = sha(path)
    return {"L333": hashes, "status": "PASS"}


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--gpfs", type=Path, default=GPFS)
    parser.add_argument("--budgets", type=int, nargs="+", choices=ROUNDS, default=list(ROUNDS))
    parser.add_argument("--seeds", type=int, nargs="+", choices=SEEDS, default=SEEDS)
    args = parser.parse_args()
    failed = []
    with threadpool_limits(2):
        for budget in args.budgets:
            if budget != 333:
                once(args.gpfs / STUDY / "revision_audit" / "L333_pass.json", certification(args.gpfs))
            for seed in args.seeds:
                try:
                    replay(paths(args.gpfs, seed, budget))
                except Exception:
                    failed.append((budget, seed))
                    print("UNAVAILABLE", budget, seed, flush=True)
                    traceback.print_exc()
    if failed:
        raise SystemExit(f"Blocked states: {failed}")


if __name__ == "__main__":
    main()
