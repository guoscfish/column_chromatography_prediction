import pytest

from src.qgeognn_al.active_learning_v2 import sequential_acquisition, sequential_runner
from studies.active_learning.numerical_al_v5_comprehensive_20261209 import run_fixed_reference_long as worker


@pytest.mark.parametrize("interrupted", (False, True))
def test_frozen_worker_gets_registered_budgets_only_within_launch_scope(monkeypatch, interrupted):
    budget = sequential_runner.label_budget
    original_rounds = sequential_acquisition.ACQUISITION_ROUNDS
    original = budget(1005)

    def run_seed(args, context, stage, completion, first, last):
        assert budget(1005) == original
        assert sequential_acquisition.ACQUISITION_ROUNDS == 36
        for first, last in worker.run_fixed_reference.WINDOWS.values():
            for active in range(first, last + 1, 32):
                assert budget(active)["active_label_count"] == active
        for invalid in (1029, 1517):
            with pytest.raises(ValueError, match="outside the frozen budget schedule"):
                budget(invalid)
        if interrupted:
            raise RuntimeError("worker interrupted")

    def run():
        assert budget(1005) == original
        assert sequential_acquisition.ACQUISITION_ROUNDS == original_rounds
        with pytest.raises(ValueError, match="outside the frozen budget schedule"):
            budget(1037)
        worker.run_fixed_reference.run_seed(None, None, None, None, 0, 36)

    monkeypatch.setattr(worker.run_fixed_reference, "run_seed", run_seed)
    monkeypatch.setattr(worker.run_fixed_reference, "main", run)
    if interrupted:
        with pytest.raises(RuntimeError, match="worker interrupted"):
            worker.main()
    else:
        worker.main()
    assert worker.run_fixed_reference.run_seed is run_seed
    assert sequential_acquisition.ACQUISITION_ROUNDS == original_rounds
    with pytest.raises(ValueError, match="outside the frozen budget schedule"):
        budget(1037)
