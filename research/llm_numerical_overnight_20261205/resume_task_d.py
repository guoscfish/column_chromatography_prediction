"""Resume frozen requests with narrowly scoped feedback and sparse patch compatibility."""

from argparse import ArgumentParser
from dataclasses import dataclass, replace
import json
from math import isfinite
import sys

from studies.active_learning.pure_llm_v3_20261124.pure_llm_v3.records import digest, file_digest, once, read

from . import task_d


ARM_BY_METHOD = {method: arm for arm, method in task_d.ARMS.items() if arm != "A"}
BUILD_STAGE = task_d._stage_state
ASSESS_PROPOSAL = task_d.llm.assess_proposal
RUN = task_d._run
FULL_SEEDS = tuple(task_d.SEEDS)
FEEDBACK_DIAGNOSTIC = {"code": "missing_or_unbound_feedback", "path": "/feedback_interpretation"}
SPARSE_PATCH_DIAGNOSTIC = {"code": "format_error", "path": "", "detail": "patch changes a locked hypothesis update"}


@dataclass(frozen=True)
class CompatibleDecision(task_d.llm.Decision):
    compatibility: tuple[str, ...] = ()
    original_diagnostics: tuple[dict, ...] = ()
    repair_scope_sha256: str | None = None

    def receipt(self):
        operation = self.compatibility[0] if len(self.compatibility) == 1 else list(self.compatibility)
        return {**super().receipt(), "resume_compatibility": operation,
                "resume_original_diagnostics": list(self.original_diagnostics),
                "resume_repair_scope_sha256": self.repair_scope_sha256}


def bind_existing_stage(stage, request, job_id):
    old_messages = request["messages"]
    old_binding = request["binding"]
    if (request["job_id"] != job_id or request["kind"] != "formal" or request["attempt"] != 0
            or len(old_messages) != 2 or old_messages[0] != stage.messages[0]
            or old_messages[1]["role"] != "user"
            or {**old_binding, "base_messages_sha256": stage.binding["base_messages_sha256"]} != stage.binding
            or old_binding["base_messages_sha256"] != digest(old_messages)
            or digest(json.loads(old_messages[1]["content"])) != old_binding["wire_packet_sha256"]):
        raise RuntimeError(f"{job_id}: existing request belongs to a different frozen scientific state")
    return replace(stage, messages=old_messages, binding=old_binding)


def restore_stage(state, data_root, fit):
    stage = BUILD_STAGE(state, data_root, fit)
    group = "shared" if state.round == 0 else ARM_BY_METHOD[state.method]
    job_id = f"d-formal-{group}-{state.seed}-r{state.round}"
    path = state.root.parents[2] / "outbox" / job_id / "request.json"
    return bind_existing_stage(stage, read(path), job_id) if path.is_file() else stage


def _bound_feedback(stage, decision):
    if FEEDBACK_DIAGNOSTIC not in decision.errors or decision.assessment is None:
        return False
    refs = set(task_d.llm.ROW_ID.findall(decision.proposal["feedback_interpretation"]))
    observed = {reference for reference in refs if reference.startswith("O-")}
    candidates = refs - observed
    latest = {row["observed_id"] for row in stage.packet["memory"]["latest_feedback"]}
    return (bool(candidates) and bool(latest & observed) and observed <= stage.context.observed.keys()
            and candidates <= stage.context.candidates.keys())


def _hypothesis_key(update):
    if not isinstance(update, dict) or not isinstance(update.get("hypothesis_id"), str) or "expected_version" not in update:
        return None
    version = update["expected_version"]
    return (update["hypothesis_id"], version) if version is None or type(version) is int else None


def _expand_authorized_hypothesis_patch(reply, prior, scope):
    if scope["mode"] != "patch" or "hypothesis_updates" not in scope["plan_fields"]:
        return None
    patch = task_d.llm.parse_response(reply) if isinstance(reply, str) else reply
    if patch.get("repair_id") != scope["repair_id"]:
        return None
    original = prior.proposal["hypothesis_updates"]
    sparse = patch.get("hypothesis_updates")
    slots = scope["hypothesis_update_slots"]
    if (not isinstance(sparse, list) or not 0 < len(slots) == len(sparse) < len(original)
            or slots != sorted(set(slots)) or not all(0 <= slot < len(original) for slot in slots)):
        return None
    original_keys = [_hypothesis_key(update) for update in original]
    expected_keys = [original_keys[slot] for slot in slots]
    if (any(key is None or original_keys.count(key) != 1 for key in expected_keys)
            or [_hypothesis_key(update) for update in sparse] != expected_keys):
        return None
    expanded = list(original)
    for slot, update in zip(slots, sparse, strict=True):
        expanded[slot] = update
    return {**patch, "hypothesis_updates": expanded}


def assess_resumed_proposal(stage, reply, *, prior=None, scope=None):
    original = ASSESS_PROPOSAL(stage, reply, prior=prior, scope=scope)
    index = stage.context.round
    if index not in (1, 2) or stage.binding["round"] != index:
        return original
    decision = original
    operations = []
    if scope is not None and original.errors == [SPARSE_PATCH_DIAGNOSTIC]:
        expanded = _expand_authorized_hypothesis_patch(reply, prior, scope)
        if expanded is not None:
            decision = ASSESS_PROPOSAL(stage, expanded, prior=prior, scope=scope)
            operations.append(f"round_{index}_authorized_sparse_hypothesis_patch")
    # Keep the exact old repair scope for an R1 first reply that still has real errors.
    if ((index == 2 or scope is not None or decision.errors == [FEEDBACK_DIAGNOSTIC])
            and _bound_feedback(stage, decision)):
        errors = [entry for entry in decision.errors if entry != FEEDBACK_DIAGNOSTIC]
        validation = replace(decision.assessment.validation, errors=errors)
        decision = replace(decision, errors=errors, assessment=replace(decision.assessment, validation=validation))
        operations.append(f"round_{index}_visible_candidate_feedback_mentions")
    if not operations:
        return decision
    return CompatibleDecision(decision.binding_sha256, decision.proposal, decision.plan, decision.comparisons,
                              decision.canonical_ids, decision.errors, decision.assessment, tuple(operations),
                              tuple(original.errors), digest(scope) if scope is not None else None)


def parse_subset_seeds(text):
    try:
        seeds = tuple(int(token) for token in text.split(","))
    except ValueError:
        raise ValueError("R2 subset requires a comma-separated list of the original seeds") from None
    if (text != ",".join(map(str, seeds)) or not 0 < len(seeds) < len(FULL_SEEDS)
            or seeds != tuple(seed for seed in FULL_SEEDS if seed in seeds)):
        raise ValueError("R2 subset must be a proper set of unique original seeds in frozen order")
    return seeds


def _checked_l397(trajectory, seed, arm):
    source = trajectory / "round_01"
    target = trajectory / "round_02"
    accepted_path = source / "selection_receipt.json"
    revealed_path = source / "reveal_receipt.json"
    fit_path = target / "fit_receipt.json"
    fit, accepted, revealed = read(fit_path), read(accepted_path), read(revealed_path)
    method = task_d.ARMS[arm]
    identity = ("seed", "method", "round", "active_labels", "test_truth_access_count")
    batch = accepted["outgoing_ids"]
    fit_sha = fit["fit"]["checkpoint_sha256"]
    if (tuple(fit[field] for field in identity) != (seed, method, 2, 397, 0)
            or fit.get("reused_stage_a") is not False
            or not fit["validation"]["all_outputs_finite"]
            or not isfinite(fit["validation"]["combined_normalized_rmse"])
            or file_digest(target / "model" / "best.pt") != fit_sha
            or any(tuple(receipt[field] for field in identity) != (seed, method, 1, 365, 0)
                   for receipt in (accepted, revealed))
            or accepted["fit_receipt_sha256"] != file_digest(source / "fit_receipt.json")
            or revealed["selection_receipt_sha256"] != file_digest(accepted_path)
            or len(batch) != 32 or len(set(batch)) != 32
            or revealed["selected_ids_ordered_hash"] != task_d.stable_hash(batch)
            or revealed["label_access"]["acquisitions_frozen"] is not True
            or revealed["label_access"]["requested_rows"] != 32):
        raise RuntimeError(f"R2 subset requires a sealed L397 trajectory for {arm}-{seed}")
    paths = {"l397_fit": fit_path, "l365_selection": accepted_path, "l365_reveal": revealed_path}
    if arm != "A":
        snapshot_path = target / "llm_state.json"
        memory_path = target / "memory.json"
        snapshot, memory = read(snapshot_path), read(memory_path)
        if ((snapshot["seed"], snapshot["round"], snapshot["checkpoint"]) != (seed, 2, fit_sha)
                or memory["seed"] != seed or set(memory["rounds"]) != {"0", "1"}):
            raise RuntimeError(f"R2 subset scientific state does not bind the sealed L397 fit for {arm}-{seed}")
        paths |= {"l397_scientific_state": snapshot_path, "l397_memory": memory_path}
    return {role: file_digest(path) for role, path in paths.items()}


def _seal_r2_subset(output, seeds, gpu_uuid):
    contract_path = output / "contract.json"
    contract = read(contract_path)
    if (contract["seeds"] != list(FULL_SEEDS) or contract["budgets"] != [333, 365, 397, 429]
            or contract["arms"] != task_d.ARMS or contract["gpu_uuid"] != gpu_uuid
            or contract["test_truth_access_count"] != 0):
        raise RuntimeError("R2 subset requires the immutable five-seed Task D contract on its qualified GPU")
    rounds = output / "phase_D" / "rounds"
    receipts = {f"{arm}-{seed}": _checked_l397(rounds / f"{arm}-{seed}", seed, arm)
                for seed in seeds for arm in task_d.ARMS}
    manifest_path = output / "r2_subsets" / "-".join(map(str, seeds)) / "manifest.json"
    once(manifest_path, {"schema": "task_d_r2_subset_1", "round": 2, "budgets": [397, 429],
                         "contract_sha256": file_digest(contract_path), "gpu_uuid": gpu_uuid,
                         "planned_seeds": list(FULL_SEEDS), "subset_seeds": list(seeds),
                         "pending_seeds": [seed for seed in FULL_SEEDS if seed not in seeds],
                         "l397_receipts": receipts, "test_truth_access_count": 0})
    return manifest_path


def run_r2_subset(args, packages, gpu_uuid, seeds):
    if args.round != 2 or args.mode not in ("stage", "advance"):
        raise ValueError("subset execution is limited to staging or advancing L397→429")
    if seeds != parse_subset_seeds(",".join(map(str, seeds))):
        raise ValueError("invalid R2 subset seed order")
    manifest_path = _seal_r2_subset(args.output, seeds, gpu_uuid)
    manifest_sha = file_digest(manifest_path)
    contract_path = args.output / "contract.json"
    contract_sha = read(manifest_path)["contract_sha256"]
    original_seeds, original_once, original_status = task_d.SEEDS, task_d.once, task_d.atomic_json

    def preserve_contract(path, record):
        if path == contract_path:
            if file_digest(path) != contract_sha or record["seeds"] != list(seeds):
                raise RuntimeError("frozen Task D contract changed after subset admission")
            record = {**record, "seeds": list(FULL_SEEDS)}
        return original_once(path, record)

    def preserve_partial_status(path, record):
        if path == args.output / "status.json":
            complete = record["status"] == "COMPLETE"
            record = {**record, "status": "PARTIAL", "subset_status": "SUBSET_COMPLETE" if complete else "PARTIAL",
                      "subset_seeds": list(seeds), "planned_seeds": list(FULL_SEEDS),
                      "pending_seeds": [seed for seed in FULL_SEEDS if seed not in seeds],
                      "subset_manifest_sha256": manifest_sha}
            original_status(manifest_path.with_name("status.json"), record)
        return original_status(path, record)

    task_d.SEEDS, task_d.once, task_d.atomic_json = seeds, preserve_contract, preserve_partial_status
    try:
        status = RUN(args, packages, gpu_uuid)
    finally:
        task_d.SEEDS, task_d.once, task_d.atomic_json = original_seeds, original_once, original_status
    return "SUBSET_COMPLETE" if status == "COMPLETE" else "PARTIAL"


def main():
    parser = ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--r2-subset-seeds", type=parse_subset_seeds)
    options, remaining = parser.parse_known_args()
    sys.argv[1:] = remaining
    if options.r2_subset_seeds is not None:
        def scoped_run(args, packages, gpu_uuid):
            return run_r2_subset(args, packages, gpu_uuid, options.r2_subset_seeds)
        task_d._run = scoped_run
    task_d._stage_state = restore_stage
    task_d.llm.assess_proposal = assess_resumed_proposal
    task_d.main()


if __name__ == "__main__":
    main()
