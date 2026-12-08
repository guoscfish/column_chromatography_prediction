"""Prepare mechanism-only payloads from actual archived P0 L397 histories."""

import argparse
from pathlib import Path

from research.llm_numerical_overnight_20261205 import resume_task_d
from studies.active_learning.pure_llm_v3_20261124.pure_llm_v3.frozen_state import FrozenState

from . import feedback_variants as feedback, protocol, runner


def stage_feedback(output, source, data_root):
    if output.is_relative_to(source) or source.is_relative_to(output) or "outbox" in output.parts:
        raise ValueError("a feedback mechanism work area must be independent of formal queues and old outputs")
    report = []
    for seed in runner.SEEDS:
        origin = source / "phase_D" / "rounds" / f"B-{seed}"
        directory = origin / "round_02"
        frozen = FrozenState(**runner.read(directory / "llm_state.json"))
        fit = runner.read(directory / "fit_receipt.json")
        if frozen.checkpoint != fit["fit"]["checkpoint_sha256"] or frozen.round != 2 or frozen.seed != seed:
            raise RuntimeError("archive state does not bind the L397 fit")
        stage = runner.source.llm.stage_proposal(data_root, frozen, snapshot=runner.read(directory / "memory.json"),
                                                  endpoint_scales=runner.read(origin / "source.json")["target_scales"])
        job_id = f"d-formal-B-{seed}-r2"
        original_request = source / "outbox" / job_id / "request.json"
        stage = resume_task_d.bind_existing_stage(stage, runner.read(original_request), job_id)
        regions = feedback.observed_region_feedback(stage)
        for condition in feedback.CONDITIONS:
            if condition == "shuffled_regions" and len(regions) < 2:
                report.append({"seed": seed, "condition": condition, "status": "INSUFFICIENT_REGIONS"})
                continue
            regional = regions if condition in {"actual_regions", "shuffled_regions"} else None
            permutation = 20261207 + seed if condition == "shuffled_regions" else None
            altered = feedback.offline_variant(stage, condition, regions=regional, permutation_seed=permutation)
            planned = protocol.planning_stage(altered)
            # Regional controls need an explicit interpretation instruction in both matched arms.
            messages = planned.messages
            if regional is not None:
                system = {**messages[0], "content": messages[0]["content"] + (
                    "\n\nFor this isolated mechanism study, the packet includes a grouped prequential diagnostic. "
                    "Use it as one hypothesis-generation input; confirm it against cited observations where possible."
                )}
                messages = [system, *messages[1:]]
            path = output / str(seed) / f"{condition}.json"
            runner.once(path, {"experiment": "offline_feedback_sensitivity", "seed": seed, "budget": 397,
                               "binding": {**planned.binding, "prompt_sha256": runner.source.digest(messages[0]["content"]),
                                           "base_messages_sha256": runner.source.digest(messages)},
                               "messages": messages, "source_request_sha256": runner.sha(original_request)})
            report.append({"seed": seed, "condition": condition, "status": "PAYLOAD_STAGED",
                           "payload_sha256": runner.sha(path),
                           "feedback_word_count": planned.binding["feedback_word_count"],
                           "region_count": len(regions) if regional is not None else 0})
    runner.once(output / "manifest.json", {"state_budget": 397, "conditions": list(feedback.CONDITIONS),
                                           "records": report, "api_calls": 0, "newly_revealed_labels": 0,
                                           "test_truth_access_count": 0})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("output", "source", "data-root"):
        parser.add_argument(f"--{name}", type=lambda value: Path(value).resolve(), required=True)
    args = parser.parse_args()
    stage_feedback(args.output, args.source, args.data_root)


if __name__ == "__main__":
    main()
