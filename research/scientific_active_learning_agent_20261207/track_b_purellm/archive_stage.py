"""Stage the common L333 P1 calls directly from the frozen Task D A7 archive."""

import argparse
from pathlib import Path

from research.llm_numerical_overnight_20261205 import resume_task_d
from studies.active_learning.pure_llm_v3_20261124.pure_llm_v3.frozen_state import FrozenState

from . import runner


def l333_request(source, seed):
    return source / "outbox" / f"d-formal-shared-{seed}-r0" / "request.json"


def bind_l333(stage, source, seed):
    path = l333_request(source, seed)
    return resume_task_d.bind_existing_stage(stage, runner.read(path), path.parent.name)


def h1_anchor_state(output, seed, stage, endpoint_scales):
    from ..track_c_quantitative_feedback.state import digest

    path = output / "trajectories" / f"H2-{seed}" / "round_00" / "quantitative_state.json"
    state = runner.read(path)
    provenance = state["provenance"]
    if (state["state_sha256"] != digest({key: value for key, value in state.items() if key != "state_sha256"})
            or provenance["checkpoint"] != stage.context.checkpoint
            or provenance["endpoint_scales_ml"] != endpoint_scales
            or provenance["observed_membership_sha256"] != digest(sorted(stage.context.observed))
            or provenance["candidate_membership_sha256"] != digest(sorted(stage.context.candidates))
            or provenance["feedback_checkpoint_sequence"]
            or any(provenance[key] for key in ("validation_labels_used", "test_labels_used", "unselected_labels_used"))):
        raise RuntimeError("H2's shared R0 diagnostics differ from the frozen H1 science state")
    return state, runner.sha(path)


def stage_archive(output, source, data_root, *, seeds=runner.SEEDS, phase="stage", method="P1"):
    source, output, data_root = source.resolve(), output.resolve(), data_root.resolve()
    if output.is_relative_to(source) or source.is_relative_to(output):
        raise ValueError("archive and output must be disjoint")
    route_path = source / "qualification_release.json"
    contract, route = runner.read(source / "contract.json"), runner.read(route_path)
    if (route["status"] != "PASS" or route["wire_mode"] != "responses_stream"
            or contract["qualification_sha256"] != runner.sha(route_path) or contract["test_truth_access_count"] != 0):
        raise RuntimeError("archived Task D wire route and formal contract disagree")
    for seed in seeds:
        directory = source / "phase_D" / "rounds" / f"B-{seed}"
        archive_path = directory / "round_00" / "llm_state.json"
        frozen = FrozenState(**runner.read(archive_path))
        state_source = runner.read(directory / "source.json")
        stage = runner.source.llm.stage_proposal(data_root, frozen, endpoint_scales=state_source["target_scales"])
        archived = bind_l333(stage, source, seed)
        quantitative = None
        state_source_sha = None
        if method == "H1":
            quantitative, state_source_sha = h1_anchor_state(output, seed, archived, state_source["target_scales"])
        _, _, _, status = runner.stage_calls(output, archived, route, method=method, quantitative_state=quantitative,
                                             stage_only=phase == "stage")
        runner.once(output / "anchors" / f"{method}-{seed}.json", {
            "seed": seed, "source_checkpoint_sha256": frozen.checkpoint,
            "archive_sha256": runner.sha(archive_path), "task_d_request_sha256": runner.sha(l333_request(source, seed)),
            **({"quantitative_state_file_sha256": state_source_sha} if state_source_sha else {}),
            "test_truth_access_count": 0,
        })
        print(f"{method} seed {seed} L333: {status or 'PROPOSAL_VALIDATED'}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("output", "source", "data-root"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--seeds", type=int, choices=runner.SEEDS, nargs="+", default=runner.SEEDS)
    parser.add_argument("--phase", choices=("stage", "resolve"), default="stage")
    parser.add_argument("--method", choices=("P1", "H1"), default="P1")
    args = parser.parse_args()
    stage_archive(args.output, args.source, args.data_root, seeds=args.seeds, phase=args.phase, method=args.method)


if __name__ == "__main__":
    main()
