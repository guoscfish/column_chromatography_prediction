"""Run the frozen Task E worker through the registered L1005 plus B32 refit."""

from contextlib import nullcontext
from unittest.mock import patch

from . import run_task_e
from ..numerical_al_v3_long_horizon_20261129.parallel_seed_worker import EXTENSION_BOUNDARY, extension_budget_scope


def main():
    evaluate = run_task_e.evaluate

    def evaluate_with_budget(args, context, public, seal_info, cohort_file):
        _, source, _ = seal_info
        scope = extension_budget_scope() if len(source["labeled"]) == EXTENSION_BOUNDARY else nullcontext()
        with scope:
            return evaluate(args, context, public, seal_info, cohort_file)

    with patch.object(run_task_e, "evaluate", evaluate_with_budget):
        run_task_e.main()


if __name__ == "__main__":
    main()
