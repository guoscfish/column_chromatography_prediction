"""Resume Task B with recovery for a sealed reveal followed by an interrupted fit."""

import os
from pathlib import Path
import sys
from time import time

from . import task_b


ORIGINAL_RUNNER_SHA = "163cd8845e1e054b91534f1c1fd415c0c5e63fc76efb1fc1b36ca522eb62c74e"


class CutoffReached(RuntimeError):
    pass


def check_cutoff(reserve_seconds):
    cutoff = os.environ.get("TASK_B_CUTOFF_EPOCH")
    if cutoff is not None and time() + reserve_seconds >= int(cutoff):
        raise CutoffReached(f"reserve {reserve_seconds} seconds for the next operation before the Task B cutoff")


class ResumableTrajectory(task_b.StagewiseTrajectory):
    def restore(self, target):
        super().restore(target)
        if self.round > task_b.FIRST and not (self.directory / "fit_receipt.json").is_file():
            previous = self.root / f"round_{self.round - 1:02d}" / "reveal_receipt.json"
            task_b.REQUIRE(previous.is_file(), "incomplete fit is missing its predecessor reveal receipt")
            check_cutoff(180)
            recovered = self.fit_current()
            self.main_fits += 1
            self.run_fit_seconds += recovered["training_timing"]["training_validation_checkpoint_seconds"]

    def step(self):
        numerical = self.method in ("current_ivr", "handoff_ivr")
        check_cutoff(480 if numerical else 180)
        super().step()


def main():
    task_b.any_file(Path(task_b.__file__), ORIGINAL_RUNNER_SHA)
    if "--help" not in sys.argv:
        output = Path(sys.argv[sys.argv.index("--output") + 1])
        task_b.REQUIRE((output / "contract.json").is_file(), "resume requires the original Task B state")
        task_b.seq._write_json_once(output / "resume_boundary_recovery.json", {
            "original_runner_sha256": ORIGINAL_RUNNER_SHA,
            "recovery_source_sha256": task_b.sha256_file(Path(__file__)),
            "scope": "Recover a fit after its next label set is already frozen and revealed",
            "test_truth_access_count": 0,
        })
    task_b.StagewiseTrajectory = ResumableTrajectory
    try:
        task_b.main()
    except CutoffReached as error:
        path = output / "status.json"
        previous = task_b.READ(path)
        task_b.atomic_json(path, {**previous, "status": "PAUSED", "error": None, "pause_reason": str(error)})
        print(f"Task B paused before cutoff: {error}", flush=True)


if __name__ == "__main__":
    main()
