"""Run in the qualified environment. No CUDA, fresh gradients, refits or network."""

import os
from pathlib import Path
from shutil import copytree
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

from . import switch_continue as sc


def main():
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise RuntimeError("set CUDA_VISIBLE_DEVICES='' for the offline smoke test")
    short = Path(os.environ["SHORT"])
    with TemporaryDirectory() as out, sc.threadpool_limits(2):
        args = SimpleNamespace(seed=157, source=Path(os.environ["SOURCE"]), output=Path(out),
                               short_root=short / "counterfactual_s_origin", stage_a=Path(os.environ["STAGE"]),
                               anchor_root=Path(os.environ["FORMAL"]) / "trajectories",
                               admission=short / "release_v3/research/lmabo_adaptive_acquisition_20261209/gpfs_admission_20261211.json")
        _, packages = sc.cuda.legacy_adapter().frozen_inputs()
        with patch.object(sc.seq.SequentialSeedContext, "fit", side_effect=AssertionError("unexpected refit")), \
                patch.object(sc.cuda, "current_gradient_bank", side_effect=AssertionError("unexpected bank")):
            context, admitted, row = sc.admit_short(args, packages)
            origin, *_ = sc.history.read_origin(args, context, sc.read(args.stage_a / "queue_contract.json"))
            clone = copytree(args.short_root / "rounds/N-157", args.output / "clone")
            traj = sc.v4.PairedTrajectory("current_ivr", context, clone, args.anchor_root, origin, 3, {})
            traj.restore(5)
            sc.require(traj.round == 5 and traj.fit_current() == row, "failed to reach archived L493")
            # Build the new anchor and re-open it. CPU metrics are not used in any experiment.
            for _ in range(2):
                state = sc.v4.PairedTrajectory("current_ivr", context, args.output / "fresh", args.anchor_root,
                                              admitted, 5, {})
                anchor = state.fit_current()
                sc.require(anchor["fit"] == row["fit"] and anchor["reused_stage_a"] and
                           all(sc.np.array_equal(getattr(traj, k), getattr(state, k)) for k in ("labeled", "pool", "truth")),
                           "mismatched resumed anchor")
                sc.require(state.main_fits == 0, "counted anchor as a fit")
            print("PASS: S3N2 157 restored two sealed N steps and reopened the L493 anchor. Zero refits/gradients/API.")


if __name__ == "__main__":
    main()
