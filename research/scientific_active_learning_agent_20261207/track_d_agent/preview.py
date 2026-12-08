"""Exercise the adaptive planning request against the five audited L333 snapshots offline."""

from argparse import ArgumentParser
from pathlib import Path
from tempfile import TemporaryDirectory

from research.llm_numerical_overnight_20261205 import llm_protocol
from research.scientific_active_learning_agent_20261207.track_c_quantitative_feedback.state import build_learning_state
from studies.active_learning.pure_llm_v3_20261124.pure_llm_v3.frozen_state import SEEDS, load_historical
from studies.active_learning.pure_llm_v3_20261124.pure_llm_v3.records import file_digest, once, read

from .agent import prepare_decision
from .tools import POLICY, Toolset

SCALES = "research/llm_numerical_overnight_20261205/results/task_c/evidence/qualification"


def archived_preview(root):
    report = {"policy": POLICY, "source": "SHA-verified archived L333 states",
              "provider_calls": 0, "new_fits": 0, "new_label_reveals": 0, "states": []}
    for seed in SEEDS:
        frozen = load_historical(root, seed, 0)
        scale_file = root / SCALES / f"seed_{seed}.json"
        scales = read(scale_file)["target_scales"]
        staged = llm_protocol.stage_proposal(root, frozen, endpoint_scales=scales)
        context = staged.context
        state = build_learning_state(context.candidates.values(), context.observed.values(), [], scales,
                                     checkpoint=context.checkpoint)
        tools = Toolset(context, state, {})
        with TemporaryDirectory() as temp:
            working = Path(temp)
            args = working / "round", working / "outbox", staged, tools, {}
            first = prepare_decision(*args)
            second = prepare_decision(*args)
            if first != second or first[2] != "WAITING_FOR_PROVIDER":
                raise RuntimeError("archived staging did not reproduce without a provider")
            file = next((working / "outbox").rglob("request.json"))
            record = {"seed": seed, "checkpoint_sha256": frozen.checkpoint,
                      "archived_state_directory": frozen.provenance["source_directory"],
                      "archived_state_sha256": frozen.provenance["input_sha256"],
                      "endpoint_scale_source_sha256": file_digest(scale_file),
                      "observed_count": len(tools.observed), "candidate_count": len(tools.candidates),
                      "request_sha256": file_digest(file), "request_bytes": file.stat().st_size,
                      "provider_status": first[2], "test_truth_access_count": 0}
            report["states"].append(record)
    return report


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--data-root", type=Path, default=Path.cwd())
    cli.add_argument("--receipt", type=Path, required=True)
    args = cli.parse_args()
    once(args.receipt, archived_preview(args.data_root.resolve()))


if __name__ == "__main__":
    main()
