"""Run the frozen V5 Fixed-U0 worker with its registered long budget windows."""

from unittest.mock import patch

from . import run_fixed_reference
from ..numerical_al_v3_long_horizon_20261129.parallel_seed_worker import extension_budget_scope


def main():
    run_seed = run_fixed_reference.run_seed

    def run_extended_seed(args, context, stage, completion, first, last):
        with extension_budget_scope():
            return run_seed(args, context, stage, completion, first, last)

    # Extend the legacy helpers only while running a seed. Admission and frozen
    # input verification must still see the original protocol.
    with patch.object(run_fixed_reference, "run_seed", run_extended_seed):
        run_fixed_reference.main()


if __name__ == "__main__":
    main()
