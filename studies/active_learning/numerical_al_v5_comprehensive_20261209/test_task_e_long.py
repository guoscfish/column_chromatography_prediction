import pytest

from src.qgeognn_al.active_learning_v2.sequential_runner import label_budget
from studies.active_learning.numerical_al_v5_comprehensive_20261209 import repeat_utility_fits_long, run_task_e_long


@pytest.mark.parametrize("repeats", (False, True))
def test_only_l1005_utility_evaluation_extends_the_budget(monkeypatch, repeats):
    if repeats:
        launcher, name = repeat_utility_fits_long, "fit_case"
        worker = launcher.repeat_utility_fits
    else:
        launcher, name = run_task_e_long, "evaluate"
        worker = launcher.run_task_e

    def callback(args, context, third, fourth, fifth):
        budget = third if repeats else len(fourth[1]["labeled"])
        active = budget + 32
        assert label_budget(active)["active_label_count"] == active
        if budget < 1005:
            with pytest.raises(ValueError, match="outside the frozen budget"):
                label_budget(1037)
        return active

    def run():
        with pytest.raises(ValueError, match="outside the frozen budget"):
            label_budget(1037)
        for budget in (333, 653, 1005):
            args = (None, None, budget, None, None) if repeats else (
                None, None, None, (None, {"labeled": range(budget)}, None), None)
            assert getattr(worker, name)(*args) == budget + 32
        with pytest.raises(ValueError, match="outside the frozen budget"):
            label_budget(1037)

    monkeypatch.setattr(worker, name, callback)
    monkeypatch.setattr(worker, "main", run)
    launcher.main()
    assert getattr(worker, name) is callback
