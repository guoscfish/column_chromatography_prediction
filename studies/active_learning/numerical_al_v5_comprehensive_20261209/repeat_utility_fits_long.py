"""Run the frozen Task E repeats through the registered L1005 plus B32 fit."""

from contextlib import nullcontext
from unittest.mock import patch

from . import repeat_utility_fits
from ..numerical_al_v3_long_horizon_20261129.parallel_seed_worker import EXTENSION_BOUNDARY, extension_budget_scope


def main():
    fit_case = repeat_utility_fits.fit_case

    def fit_case_with_budget(args, context, budget, terminal, cohort):
        scope = extension_budget_scope() if budget == EXTENSION_BOUNDARY else nullcontext()
        with scope:
            return fit_case(args, context, budget, terminal, cohort)

    with patch.object(repeat_utility_fits, "fit_case", fit_case_with_budget):
        repeat_utility_fits.main()


if __name__ == "__main__":
    main()
