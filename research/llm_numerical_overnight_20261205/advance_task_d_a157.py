"""Seal only the pre-registered Current-U B32 steps of Task D seed 157."""

from pathlib import Path

from research.llm_numerical_overnight_20261205 import task_d


def advance_a157(args, packages, gpu_uuid):
    if args.mode != "advance" or args.round != 2:
        raise RuntimeError("A-157 execution is limited to the frozen L429 target")
    output = args.output
    stage_a = task_d.read(args.stage_a / "queue_contract.json")
    task_d.v3.verify_frozen_config(stage_a)
    qualification_path = output / "qualification_release.json"
    qualification = task_d.read(qualification_path)
    contract_path = output / "contract.json"
    code = {name: task_d.sha256_file(Path(task_d.__file__).with_name(name))
            for name in ("llm_protocol.py", "SCIENTIFIC_PROMPT.md", "fusion.py", "task_d.py")}
    expected = {"study": "Task D constrained LLM", "seeds": list(task_d.SEEDS),
                "budgets": [333, 365, 397, 429], "arms": task_d.ARMS, "gpu_uuid": gpu_uuid,
                "packages": packages, "qualification_sha256": task_d.sha256_file(qualification_path),
                "code": code, "training_source": task_d.seq.code_hashes(), "test_truth_access_count": 0}
    if (qualification["status"] != "PASS" or qualification["code"] != code
            or task_d.read(contract_path) != expected):
        raise RuntimeError("qualified deployment or the original five-seed Task D contract changed")
    seed = 157
    route = output / "phase_D" / "rounds" / f"A-{seed}"
    if not (route / "round_01" / "fit_receipt.json").is_file():
        raise RuntimeError("A-157 must already have a sealed L365 fit")
    context = task_d.seq.SequentialSeedContext(
        seed, task_d.admission.formal_partition(seed), output / "contexts" / str(seed), task_d.PREREG,
    )
    admitted = task_d.v4.admit_origin(args, context, "common", 0, stage_a)
    state = task_d._make_state(args, context, admitted, "A")
    state.restore(3)
    if state.round not in (1, 2, 3):
        raise RuntimeError("A-157 ordered state did not reach L365")
    for index in range(state.round, 3):
        state.step()
        print(f"A-157 sealed L{len(state.labeled)}", flush=True)
    state.fit_current()
    receipts = {str(333 + 32 * index): task_d.sha256_file(route / f"round_{index:02d}" / "fit_receipt.json")
                for index in (1, 2, 3)}
    operation = output / "independent_baseline" / "A-157.json"
    task_d.once(operation, {"seed": seed, "arm": "A", "method": "current_ivr", "budgets": [365, 397, 429],
                           "contract_sha256": task_d.sha256_file(contract_path), "gpu_uuid": gpu_uuid,
                           "fit_receipts": receipts, "test_truth_access_count": 0, "llm_requests": 0})
    return f"A-157 baseline sealed through L429 ({operation})"


if __name__ == "__main__":
    task_d._run = advance_a157
    task_d.main()
