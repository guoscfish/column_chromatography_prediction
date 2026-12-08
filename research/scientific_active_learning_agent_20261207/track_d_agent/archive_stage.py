"""Stage A1 R0 on the same Task D archive used by P1, without taking the GPU."""

from argparse import ArgumentParser
from pathlib import Path

from ..track_b_purellm.archive_stage import bind_l333, l333_request
from ..track_b_purellm.runner import SEEDS, FrozenState, read, sha, source
from ..track_c_quantitative_feedback.state import build_learning_state
from .agent import prepare_decision
from .tools import POLICY, Toolset


def _gpu_only(_ids):
    raise RuntimeError("resolve numerical requests through the canonical GPU worker")


def main():
    cli = ArgumentParser(description=__doc__)
    for key in ("output", "data-root", "source"):
        cli.add_argument(f"--{key}", type=lambda value: Path(value).resolve(), required=True)
    args = cli.parse_args()
    if args.output.is_relative_to(args.source) or args.source.is_relative_to(args.output):
        cli.error("new and historical output folders must be disjoint")
    source_contract = read(args.source / "contract.json")
    release_path = args.source / "qualification_release.json"
    route = read(release_path)
    if (route["status"] != "PASS" or source_contract["qualification_sha256"] != sha(release_path)
            or source_contract["seeds"] != list(SEEDS) or source_contract["test_truth_access_count"]):
        raise RuntimeError("Task D route and frozen five-seed contract disagree")
    for seed in SEEDS:
        directory = args.source / "phase_D" / "rounds" / f"B-{seed}"
        before = directory / "round_00" / "llm_state.json"
        frozen = FrozenState(**read(before))
        scales = read(directory / "source.json")["target_scales"]
        original = source.llm.stage_proposal(args.data_root, frozen, endpoint_scales=scales)
        scientific = bind_l333(original, args.source, seed)
        context = scientific.context
        learning = build_learning_state(context.candidates.values(), context.observed.values(), [],
                                        scales, checkpoint=frozen.checkpoint)
        tools = Toolset(context, learning, scientific.memory.hypothesis_view(
            observed=context.observed, all_row_ids=context.all_row_ids), ivr=_gpu_only)
        decision_root = args.output / "trajectories" / f"{POLICY}-{seed}" / "round_00"
        request_dir = args.output / "outbox" / f"a1-adaptive-{seed}-r0-plan"
        if (request_dir / "provider_reply.json").exists():
            raise RuntimeError("use the canonical GPU worker to resolve an answered planning request")
        _, _, status = prepare_decision(decision_root, args.output / "outbox", scientific, tools, route)
        if status != "WAITING_FOR_PROVIDER":
            raise RuntimeError(f"unexpected A1 archive status {status}")
        source.once(args.output / "anchors" / f"A1-{seed}.json", {
            "source_checkpoint_sha256": frozen.checkpoint, "archive_sha256": sha(before),
            "task_d_request_sha256": sha(l333_request(args.source, seed)),
            "planning_request_sha256": sha(request_dir / "request.json"), "test_truth_access_count": 0,
        })
        print(f"A1 seed {seed} L333: PLAN_STAGED", flush=True)


if __name__ == "__main__":
    main()
