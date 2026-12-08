"""Run the deterministic feedback control through the shared QGeoGNN fit/reveal path."""

import argparse
import fcntl
import os
from pathlib import Path
import time
from types import SimpleNamespace

import torch

from ..track_b_purellm import runner as common
from .integration import build_for_stage
from .policy import select_batch
from .state import ENDPOINTS

source = common.source


def _context(data_root, state):
    frozen = common.FrozenState(**common.read(state.directory / "llm_state.json"))
    from studies.active_learning.pure_llm_v3_20261124.pure_llm_v3.context_builder import make_context
    from studies.active_learning.pure_llm_v3_20261124.pure_llm_v3.metadata_view import load_4g_metadata

    return frozen, make_context(frozen, load_4g_metadata(data_root))


def _advance(args, state):
    fit = state.fit_current()
    frozen, context = _context(args.data_root, state)
    if (frozen.checkpoint != fit["fit"]["checkpoint_sha256"]
            or set(context.all_row_ids[row] for row in context.candidates) != set(state.context.ids(state.pool))
            or set(context.all_row_ids[row] for row in context.observed) != set(state.context.ids(state.labeled))):
        raise RuntimeError("the H2 scientific packet does not bind the fitted ordered partition")
    metrics = build_for_stage(state, fit, SimpleNamespace(context=context))
    aliases, audit = select_batch(context.candidates.values(), context.observed.values(), metrics)
    ids = [context.all_row_ids[alias] for alias in aliases]
    path = state.directory / "proposal_receipt.json"
    common.once(state.directory / "quantitative_state.json", metrics)
    common.once(path, {"selector": "H2", "quantitative_state_sha256": metrics["state_sha256"],
                       "selected_public_ids": aliases, "scores": audit, "api_calls": 0})
    common.once(state.directory / "executed_proposal.json",
                {"final_ids": ids, "proposal_receipt_sha256": common.sha(path),
                 "fit_checkpoint_sha256": frozen.checkpoint, "audit": {"selector": "H2", "api_calls": 0}})
    selection = state.select(fit)
    if selection["outgoing_ids"] != ids:
        raise RuntimeError("selection differs from sealed H2 B32")
    state.reveal_next(selection)
    next_fit = state.fit_current()
    records = []
    for alias, key, observed in zip(aliases, ids, state.truth[-32:], strict=True):
        record = {"candidate_id": key, "source": "H2",
                  "reason": "Deterministic coverage and contrast priority", "hypothesis_id": None}
        for index, end in enumerate(ENDPOINTS):
            prediction = context.candidates[alias][f"pred_{end}_q50_ml"]
            actual = float(observed[index])
            record.update({f"pred_{end}_ml": prediction, f"true_{end}_ml": actual,
                           f"error_{end}_ml": prediction - actual})
        records.append(record)
    feedback = {"seed": state.seed, "method": "H2", "round": frozen.round,
                "checkpoint_sha256": frozen.checkpoint, "records": records}
    common.once(state.directory / "observed_feedback.json", feedback)
    if not (state.directory / "llm_state.json").is_file():
        source._update_state(state, args.data_root, frozen, next_fit, feedback)


def run(args, packages, uuid):
    stage, _ = common.qualification(args, packages, uuid)
    code = Path(__file__).parent
    common.once(args.output / "contract_H2_policy.json", {
        "method": "H2", "api_calls": 0, "train_contract_sha256": common.sha(args.output / "contract_H2.json"),
        "code": {name: common.sha(code / name) for name in ("runner.py", "integration.py", "policy.py", "state.py")},
    })
    statuses = {}
    target = (args.target - 333) // 32
    for seed in args.seeds:
        if time.time() + 150 >= args.deadline_unix:
            statuses[str(seed)] = "PAUSED_FOR_DEADLINE"
            continue
        state = common.make_state(args, seed, stage)
        completed = 0
        for index in range(1, target + 1):
            node = state.root / f"round_{index:02d}"
            if not all((node / name).is_file() for name in ("fit_receipt.json", "observed_feedback.json", "llm_state.json")):
                break
            completed = index
        state.restore(completed)
        if state.round != completed:
            raise RuntimeError("H2 cannot reconstruct the sealed trajectory prefix")
        while state.round < target:
            if time.time() + 150 >= args.deadline_unix:
                break
            _advance(args, state)
            print(f"H2 seed {seed} committed L{333 + 32 * state.round}", flush=True)
        statuses[str(seed)] = {**state.progress(), "main_fits": state.round}
        source.atomic_json(args.output / "status_H2.json", {"seeds": statuses, "api_calls": 0,
                                                            "test_truth_access_count": 0})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("output", "source", "data-root", "anchor-root", "stage-a", "lease-root"):
        parser.add_argument(f"--{name}", type=lambda value: Path(value).resolve(), required=True)
    parser.add_argument("--hardware-parity", type=Path)
    parser.add_argument("--gpu", type=int, required=True)
    parser.add_argument("--seeds", nargs="+", type=int, choices=common.SEEDS, default=common.SEEDS)
    parser.add_argument("--target", type=int, choices=range(365, 654, 32), default=653)
    parser.add_argument("--deadline-unix", type=int, required=True)
    args = parser.parse_args()
    args.method = "H2"
    if args.output.is_relative_to(args.source) or args.source.is_relative_to(args.output):
        parser.error("new outputs and historical Task D must be disjoint")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    cuda = source.cuda
    uuid = cuda.bind_cuda_before_runtime(args.gpu)
    if args.lease_root.name != uuid:
        parser.error("lease path must match actual GPU UUID")
    source.check_inputs()
    legacy = cuda.legacy_adapter()
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / ".H2.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with cuda.physical_gpu_lease(args.lease_root, args.gpu):
            _, packages = legacy.frozen_inputs()
            device = legacy.configure_device()
            cuda.verified_cuda_uuid(device, uuid)
            if torch.cuda.get_device_capability(device) != (8, 0):
                raise RuntimeError("a qualified A100 is required")
            with legacy.cuda_adapter(device):
                run(args, packages, uuid)


if __name__ == "__main__":
    main()
