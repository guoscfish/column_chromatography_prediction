#!/usr/bin/env python3
"""Audit and extend the saved sequential B32 Random and Numerical Hybrid arms."""

import argparse
import ast
from contextlib import contextmanager
from datetime import datetime
import fcntl
import math
import os
from pathlib import Path
import platform
import shutil
import statistics
import subprocess
import sys
import time
from unittest.mock import patch
from zoneinfo import ZoneInfo

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("MPLCONFIGDIR", "/tmp/random_hybrid_1485_mpl")

import numpy as np
import pandas as pd
import torch

from src.qgeognn_al.active_learning_v2 import runner, sequential_acquisition as acquisition
from src.qgeognn_al.active_learning_v2 import sequential_protocol as registered_protocol
from src.qgeognn_al.active_learning_v2 import sequential_runner as seq
from src.qgeognn_al.active_learning_v2.benchmark_protocol import STUDY as SPLIT_STUDY, TRAINING_CONFIG
from src.qgeognn_al.active_learning_v2.cache import verify_cache
from src.qgeognn_al.active_learning_v2.protocol import ids_hash, make_row_protocol, stable_hash
from src.qgeognn_al.active_learning_v2.sequential_protocol import package_versions
from src.qgeognn_al.artifacts import sha256_file as sha
from src.qgeognn_al.training.predictor import atomic_json

OLD = seq.STUDY
RUNTIME = HERE / "runtime"
REPORT = ROOT / "reports/random_hybrid_to1485_20261122"
SEEDS = seq.CONFIRMATION_SEEDS
METHODS = {"random": "random", "hybrid": "numerical_hybrid32"}
START, STEP, OLD_END, TARGET = 333, seq.BATCH_SIZE, seq.FINAL_ACTIVE_LABELS, 1485
BUDGETS = tuple(range(START, TARGET + 1, STEP))
LAST_OLD, LAST = BUDGETS.index(OLD_END), BUDGETS.index(TARGET)
METRIC = "best_validation_combined_normalized_rmse"
COMMIT = "a419ea75e7894004aef393cb3734a7ae5e1356a1"
# Later LCMD additions share a module with the frozen state-dict hashing helper.
LCMD_ONLY = "src/qgeognn_al/active_learning_v2/gradient_features.py"
TRAINING_PATHS = [
    "src/qgeognn_al/active_learning_v2/benchmark_protocol.py",
    *(str(path.relative_to(ROOT)) for folder in ("data", "evaluation", "models", "schemas", "training")
      for path in sorted((ROOT / "src/qgeognn_al" / folder).rglob("*.py"))),
]


def require(condition, reason):
    if not condition:
        raise RuntimeError(str(reason))


def now():
    return datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(timespec="seconds")


def rel(path):
    return str(path.relative_to(ROOT))


def arm_runtime(method, seed):
    return RUNTIME / f"seed_{seed}" / method


def round_path(runtime, index):
    return runtime / f"round_{index:02d}"


@contextmanager
def lock(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def frozen_protocol():
    saved = seq._json(OLD / "protocol.json")
    code = seq.code_hashes()
    require(code.keys() == saved["code_hashes"].keys(), "frozen code inventory differs")
    changes = {
        path: {"historical": saved["code_hashes"][path], "current": digest}
        for path, digest in code.items() if digest != saved["code_hashes"][path]
    }
    require(set(changes) <= {LCMD_ONLY}, f"scientific code drift: {changes}")
    historical_gradient = subprocess.check_output(["git", "show", f"{COMMIT}:{LCMD_ONLY}"], cwd=ROOT, text=True)
    def state_hash_definition(source):
        return next(ast.dump(node) for node in ast.parse(source).body
                    if isinstance(node, ast.FunctionDef) and node.name == "state_dict_hash")
    hash_definition = state_hash_definition(historical_gradient)
    require(state_hash_definition((ROOT / LCMD_ONLY).read_text()) == hash_definition,
            "shared state_dict_hash changed")
    require(saved["training"] == TRAINING_CONFIG, "training configuration differs")
    current = package_versions()
    require(saved["packages"] == current and saved["python"] == platform.python_version(),
            f"historical runtime version drift: {current}")
    require(saved["confirmation_seeds"] == list(SEEDS) and saved["batch_size"] == STEP
            and saved["active_label_budgets"] == list(BUDGETS[:LAST_OLD + 1]),
            "historical seeds or schedule differ")
    resources = {rel(seq.SOURCE_DATA): sha(seq.SOURCE_DATA),
                 rel(seq.SOURCE_GRAPH_CACHE): sha(seq.SOURCE_GRAPH_CACHE)}
    require(list(resources.values()) == [saved["source_sha256"], saved["graph_cache_sha256"]],
            "canonical data/graph cache differs")
    changed = subprocess.check_output(["git", "diff", "--name-only", COMMIT, "--", *TRAINING_PATHS],
                                      cwd=ROOT, text=True).splitlines()
    require(not changed, f"shared training dependencies differ: {changed}")
    audit = {"original_preregistration_commit": COMMIT,
             "git_head": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
             "historical_code_hashes": saved["code_hashes"], "current_code_hashes": code,
             "lcmd_only_code_drift": changes, "state_dict_hash_definition_hash": stable_hash(hash_definition),
             "shared_training_code_hashes": {path: sha(ROOT / path) for path in TRAINING_PATHS},
             "entrypoint_sha256": sha(Path(__file__)),
             "source_assets": resources, "training": TRAINING_CONFIG, "packages": current,
             "python": platform.python_version(), "python_executable": sys.executable,
             "platform": platform.platform(), "logical_cpus": os.cpu_count(),
             "training_device": "cpu", "threads_per_worker": 2, "planned_workers": 2,
             "thread_environment": {variable: os.environ.get(variable) for variable in
                                    ("KMP_DUPLICATE_LIB_OK", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
                                     "OPENBLAS_NUM_THREADS")},
             "batch_size": STEP, "budgets": BUDGETS, "seeds": SEEDS,
             "row_counts": {"outer_train": 3330, "l0": 333, "u0": 2997, "validation": 416, "test": 417},
             "validation_metric": METRIC, "target_scales": saved["target_scales"],
             "random_seed_rule": saved["random_trajectory_seed_formula"],
             "hybrid": {"ensemble_members": [0, 1, 2], "q50_shortlist_fraction": 0.25,
                        "latent_dimension": 128, "centers": "current L_t"},
             "retraining": "fresh seed/member-specific original initialization per fit",
             "test_truth_access_count": 0}
    return saved, audit


def validated_partition(seed):
    partition = seq._partition(seed)
    expected = make_row_protocol(seq.load_features(), seed)
    expected["study"] = SPLIT_STUDY.name
    require(partition.to_dict("list") == expected.to_dict("list"), f"canonical partition drift for seed {seed}")
    return partition


def old_context_record(seed, partition, protocol):
    runtime = OLD / "runtime" / f"seed_{seed}"
    record = seq._json(runtime / "context.json")
    context = record["contract"]
    require(record["contract_hash"] == stable_hash(context)
            and context["code_hashes"] == protocol["code_hashes"]
            and context["preregistration_commit"] == COMMIT and record["test_truth_access_count"] == 0
            and context["source_sha256"] == protocol["source_sha256"]
            and context["source_graph_cache_sha256"] == protocol["graph_cache_sha256"]
            and context["outer_seed"] == seed
            and context["partition_hash"] == stable_hash(partition.to_dict("list")), "context identity drift")
    for role in ("l0", "u0", "validation", "test"):
        ids = partition.loc[partition.role.eq(role), "sample_id"]
        require(context[f"{role}_ids_hash"] == ids_hash(ids), f"context role drift: {role}")
    require(verify_cache(runtime / "scrubbed_graphs.pt", context), "missing original scrubbed graph cache")
    return context


def make_context(seed, partition, protocol, runtime, context_class=seq.SequentialSeedContext):
    old = OLD / "runtime" / f"seed_{seed}"
    contract = old_context_record(seed, partition, protocol)
    runtime.mkdir(parents=True, exist_ok=True)
    for name in ("scrubbed_graphs.pt", "scrubbed_graphs.pt.contract.json"):
        link, source = runtime / name, old / name
        if not link.is_symlink():
            link.symlink_to(source)
        require(link.resolve() == source, f"wrong scrubbed-graph link: {link}")
    # Reconstruct the original context identity for old graph/checkpoint receipts.
    # The only current source drift is LCMD-only and is recorded separately.
    with patch.object(seq, "code_hashes", return_value=protocol["code_hashes"]):
        context = context_class(seed, partition, runtime, COMMIT)
    require(context.context_contract == contract, "preprocessing, L0 scales or context differ")
    return context


def state_ids(directory, role):
    return np.load(directory / f"{role}_ids.npy", allow_pickle=False).tolist()


def read_point(path, method, seed, budget, labeled_hash, context, init_hash=None):
    audit = seq._json(path)
    value = audit[METRIC]
    require(math.isfinite(value) and value >= 0 and audit["train_rows"] == budget
            and audit["train_ids_hash"] == labeled_hash
            and audit["validation_rows"] == 416
            and audit["validation_ids_hash"] == context["validation_ids_hash"]
            and audit["initialization_seed"] == seq.initialization_seed(seed)
            and (init_hash is None or audit["initialization_hash"] == init_hash)
            and audit["model_variant"] == "qgeognn_v2"
            and audit["test_labels_used_for_fit_or_checkpoint_selection"] == 0, f"fit audit differs: {path}")
    return {"method": METHODS[method], "seed": seed, "budget": budget,
            "validation_nrmse": value, "fit_audit_path": rel(path), "fit_audit_sha256": sha(path),
            "reused_or_new": "reused" if budget <= OLD_END else "new"}


def audit_history(method, seed, context, frozen):
    path = OLD / "runtime" / f"seed_{seed}" / method
    trajectory_path = path / "trajectory_freeze.json"
    trajectory = seq._json(trajectory_path)
    require(trajectory["status"] == "FROZEN_BEFORE_TEST_TRUTH" and trajectory["outer_seed"] == seed
            and trajectory["method"] == method and trajectory["rounds"] == LAST_OLD
            and trajectory["final_active_labels"] == OLD_END and trajectory["test_truth_access_count"] == 0,
            f"trajectory identity differs: {path}")
    seq._assert_protected(path, trajectory["files"])
    require(sorted(p.name for p in path.glob("round_*")) ==
            [f"round_{index:02d}" for index in range(LAST_OLD + 1)], f"unexpected historical rounds: {path}")
    init_hash, outgoing = None, []
    old_l, old_u = context.ids(context.roles["l0"]), context.ids(context.roles["u0"])
    u0_indices = context.roles["u0"]
    permutation = acquisition.deterministic_random_permutation(old_u, seed) if method == "random" else None
    rows, contracts, ledger, seconds = [], {}, [], []
    for index, budget in enumerate(BUDGETS[:LAST_OLD + 1]):
        directory = round_path(path, index)
        record_path = directory / "contract.json"
        record = seq._json(record_path)
        entry = frozen["entries"][f"seed_{seed}/{method}/{directory.name}"]
        contracts[rel(record_path)] = sha(record_path)
        require(contracts[rel(record_path)] == entry["round_contract_sha256"]
                and stable_hash(record) == trajectory["round_contract_hashes"][index],
                f"freeze chain differs: {record_path}")
        seq._verify_round_artifacts(directory, record)
        labeled, unlabeled = state_ids(directory, "labeled"), state_ids(directory, "unlabeled")
        labeled_indices = np.load(directory / "labeled_indices.npy", allow_pickle=False)
        unlabeled_indices = np.load(directory / "unlabeled_indices.npy", allow_pickle=False)
        require(context.ids(labeled_indices) == labeled and context.ids(unlabeled_indices) == unlabeled
                and len(labeled) == budget, f"ordered L/U state differs: {directory}")
        incoming = pd.read_csv(directory / "selected_batch.csv").sample_id.astype(str).tolist()
        require(incoming == outgoing, f"saved outgoing/incoming transition differs: {directory}")
        if index:
            seq.validate_trajectory_transition(old_l, old_u, incoming, labeled, unlabeled)
            ledger.extend(incoming)
            require(labeled == old_l + incoming and unlabeled == [item for item in old_u if item not in set(incoming)],
                    f"ordered transition differs: {directory}")
            if permutation is not None:
                require(tuple(incoming) == permutation[(index - 1) * STEP:index * STEP],
                        f"Random permutation differs: {directory}")
        else:
            require(labeled == old_l and unlabeled == old_u, "round zero pool differs")
        old_l, old_u = labeled, unlabeled
        with patch.object(seq, "code_hashes", return_value=context.context_contract["code_hashes"]):
            expected = seq._round_input_contract(context, method, index, labeled_indices, unlabeled_indices, incoming)
        require(record["input"] == expected == seq._json(directory / "input_contract.json"),
                f"round input differs: {directory}")
        audit_path = directory / "model/fit_audit.json"
        fit = seq._json(audit_path)
        summary = seq._json(directory / "validation_metrics.json")
        require(record["evaluation_fit_contract_hash"] == fit["fit_contract_hash"]
                and entry["active_ids_hash"] == ids_hash(labeled)
                and entry["checkpoint_hash"] == fit["checkpoint_sha256"] == record["files"]["model/best.pt"]
                and entry["prediction_hash"] == fit["prediction_sha256"] == record["files"]["model/predictions.csv.gz"]
                and entry["checkpoint_state_hash"] == fit["checkpoint_state_hash"]
                and summary[METRIC] == fit[METRIC] and summary["best_epoch"] == fit["best_epoch"]
                and summary["epochs_run"] == fit["epochs_run"] and summary["test_labels_used"] == 0,
                f"checkpoint or validation binding differs: {directory}")
        rows.append(read_point(audit_path, method, seed, budget, ids_hash(labeled),
                               context.context_contract, init_hash))
        init_hash = fit["initialization_hash"]
        if index >= LAST_OLD - 4:
            seconds.append(fit["training_seconds"])
        outgoing = []
        if index < LAST_OLD:
            selection = directory / "acquisition_artifacts/selected_next_batch.csv"
            outgoing = pd.read_csv(selection).sample_id.astype(str).tolist()
            if method == "hybrid" and index >= LAST_OLD - 4:
                seconds.extend(item["training_seconds"] for item in
                               seq._cached_hybrid_fit_rows(context, index, directory, budget))
        require(record["outgoing_selected_ids_hash"] == stable_hash(outgoing),
                f"outgoing selection hash differs: {directory}")

    require(trajectory["selected_ids_hash"] == stable_hash(ledger)
            and trajectory["final_L_t_ids_hash"] == ids_hash(old_l)
            and trajectory["final_U_t_ids_hash"] == ids_hash(old_u), f"final ledger differs: {path}")
    require(context.ids(u0_indices) != old_u, f"pool did not shrink: {path}")
    store = context.new_method_store()
    for index in range(0, len(ledger), STEP):
        store.freeze_acquisitions(ledger[:index + STEP])
        store.reveal(ledger[index:index + STEP], "after_acquisition_fit")
    require(pd.DataFrame(store.audit).equals(pd.read_csv(path / "label_access_audit.csv")),
            f"label access replay differs: {path}")

    endpoint_dir = round_path(path, LAST_OLD)
    labeled_truth = np.vstack([context.l0_truth, store.reveal(ledger, "after_acquisition_fit")])
    # A failed cache lookup during preflight must never cause historical training.
    with patch.object(runner, "train_source", side_effect=RuntimeError("historical training forbidden")):
        context.fit(method=method, round_index=LAST_OLD, labeled_indices=labeled_indices,
                    labeled_truth=labeled_truth, runtime=endpoint_dir / "model")
    return rows, {
        "status": "ready", "method": METHODS[method], "seed": seed,
        "historical_completed_budget": OLD_END, "first_new_budget": OLD_END + STEP,
        "last_planned_budget": TARGET, "points_reused": len(rows), "missing_artifacts": [],
        "historical_trajectory_freeze": rel(trajectory_path), "trajectory_sha256": sha(trajectory_path),
        "historical_round_contracts": contracts, "endpoint_initialization_hash": init_hash,
        "endpoint_checkpoint_sha256": fit["checkpoint_sha256"],
        "endpoint_fit_audit_sha256": rows[-1]["fit_audit_sha256"],
        "endpoint_L_t_ids_hash": ids_hash(old_l), "endpoint_U_t_ids_hash": ids_hash(old_u),
        "endpoint_ordered_L_t_hash": stable_hash(old_l), "endpoint_ordered_U_t_hash": stable_hash(old_u),
        "endpoint_label_ledger_hash": stable_hash(ledger), "historical_fit_seconds_median_near_endpoint":
            round(statistics.median(seconds), 2),
        "new_validation_fits": LAST - LAST_OLD, "new_acquisition_only_fits":
            (seq.ENSEMBLE_K - 1) * (LAST - LAST_OLD) if method == "hybrid" else 0,
        "random_trajectory_seed": seq.random_trajectory_seed(seed) if method == "random" else None,
        "next_acquisition": "L1005 checkpoint reused; original L1005 final round has no outgoing batch",
    }


def precheck():
    require(not (RUNTIME / "launch.json").exists(), "precheck is frozen after launch")
    historical, audit = frozen_protocol()
    frozen_path = OLD / "global_pre_test_freeze.json"
    frozen = seq._json(frozen_path)
    audit["historical_global_freeze"] = {rel(frozen_path): sha(frozen_path)}
    audit["splits"] = {}
    plans, points = [], []
    for seed in SEEDS:
        try:
            partition = validated_partition(seed)
            context = make_context(seed, partition, historical, RUNTIME / f"seed_{seed}" / "context")
            contract = context.context_contract
            split_path = OLD / "splits" / f"row_seed_{seed}.csv"
            audit["splits"][seed] = {
                "path": rel(split_path), "sha256": sha(split_path), "partition_hash": contract["partition_hash"],
                "context_hash": stable_hash(contract), "context_path": rel(OLD / "runtime" / f"seed_{seed}/context.json"),
                "endpoint_scales": context.preprocessing["target_scales"],
                "endpoint_scale_fit_ids_hash": context.preprocessing["target_scale_fit_ids_hash"],
                "role_ids_hashes": {role: contract[f"{role}_ids_hash"] for role in context.roles},
                "training_config": {member: context.training_config(member) for member in range(seq.ENSEMBLE_K)},
            }
            context_error = None
        except Exception as exc:
            context_error = f"{type(exc).__name__}: {exc}"
        for method, identifier in METHODS.items():
            try:
                require(context_error is None, context_error)
                rows, plan = audit_history(method, seed, context, frozen)
                points.extend(rows)
            except Exception as exc:
                plan = {"status": "paused", "method": identifier, "seed": seed,
                        "historical_completed_budget": None, "first_new_budget": None,
                        "failure": f"{type(exc).__name__}: {exc}"}
            plans.append(plan)
            print(now(), identifier, seed, plan["status"], plan.get("failure", ""), flush=True)
    audit["prechecked_at"] = now()
    ready = [plan for plan in plans if plan["status"] == "ready"]
    fit_seconds = sum(plan["historical_fit_seconds_median_near_endpoint"] *
                      (plan["new_validation_fits"] + plan["new_acquisition_only_fits"]) for plan in ready)
    audit["resources"] = {"disk_free_bytes": shutil.disk_usage(HERE).free,
                          "historical_fit_hours_at_near_endpoint_rate": round(fit_seconds / 3600, 1),
                          "rough_wall_clock_hours_two_workers": [round(fit_seconds / 7200), round(fit_seconds / 3600)],
                          "estimate_basis": "historical late-round medians; higher budgets/epochs and concurrent load can extend it"}
    atomic_json(HERE / "protocol_audit.json", audit)
    atomic_json(HERE / "resume_plan.json", {"trajectories": plans,
                                            "historical_points": points,
                                            "target": TARGET, "entrypoint": rel(Path(__file__))})
    lines = ["# Random 与 Numerical Hybrid32 续跑预检查", "",
             "原始五 seed、4g row split、B32、L0 固定分母和逐轮从同一初始化重训。",
             "训练读固定 validation 和已授权训练标签。原 test 样本仅走标签清零后的推理路径。", "",
             "| 方法 | Seed | 已核验终点 | 首个新预算 | 历史点 | 状态 |",
             "| --- | ---: | ---: | ---: | ---: | --- |"]
    for plan in plans:
        lines.append(f"| {plan['method']} | {plan['seed']} | {plan.get('historical_completed_budget') or '待核验'} "
                     f"| {plan.get('first_new_budget') or '—'} | {plan.get('points_reused', 0)} "
                     f"| {plan.get('failure', '可续跑')} |")
    lines.extend(["", "历史证据包括全局冻结、逐轮 SHA256、L/U 有序状态、前后选样链、标签账本、"
                  "验证摘要和 fit audit。L1005 的主模型通过原 fit 缓存契约重新核验。",
                  "Random 五个 seed 的既有选样逐批对照了原始 U0 单次排列。Hybrid 在 L1005 "
                  "需要补训成员 1、2 进行首批选样，L1005 验证点直接复用。",
                  "", "以原 Adam、1000 epoch 上限、100 patience、训练 batch 2048 和 CPU 双线程续跑。"
                  "按历史近端 fit 中位数估计，两并发约 "
                  f"{audit['resources']['rough_wall_clock_hours_two_workers'][0]}–"
                  f"{audit['resources']['rough_wall_clock_hours_two_workers'][1]} 小时；"
                  "实际受早停和并发负载影响。维持交流电和唤醒可减少暂停。",
                  "", "当前源码与历史哈希的差异位于 LCMD 梯度模块新增路径。两方法共用的 `state_dict_hash` 定义一致。"
                  "训练依赖与历史 Git commit 逐文件比对。版本一致的 fish Python 环境沿用历史 OpenMP 启动设置。",
                  "冻结的历史工件保持原位，异常或缺档的 seed 按计划标为暂停。", "",
                  "启动入口为本目录 `run.py supervise`，两种方法均调用原 `SequentialSeedContext.fit` "
                  "和 `_acquire_next`。Random 仅把原函数的轮数入口上界由 21 放宽至 36，沿用相同的 seed、排列和切片。",
                  "训练状态、checkpoint 和选样契约写入本目录 `runtime/`。", ""])
    (HERE / "PRECHECK.md").write_text("\n".join(lines), encoding="utf-8")


class ExtensionContext(seq.SequentialSeedContext):
    def fit(self, **kwargs):
        # Install each complete fit atomically. Keep interrupted, uncommitted
        # attempts out of the next fit path while preserving their files.
        runtime = kwargs["runtime"]
        if runtime.exists():
            require(all((runtime / name).is_file() for name in
                        ("best.pt", "predictions.csv.gz", "fit_audit.json", "history.csv")),
                    f"incomplete committed fit: {runtime}")
            with patch.object(runner, "train_source", side_effect=RuntimeError("committed fit cannot rerun")):
                return super().fit(**kwargs)
        staging = runtime.with_name(f"{runtime.name}.in_progress")
        complete = all((staging / name).is_file() for name in
                       ("best.pt", "predictions.csv.gz", "fit_audit.json", "history.csv"))
        if staging.exists() and not complete:
            staging.rename(staging.with_name(f"{staging.name}.interrupted.{time.time_ns()}"))
        train = runner.train_source

        def fit_with_observation(*args, **options):
            def progress(epoch):
                atomic_json(staging / "training_progress.json", {**epoch, "updated": now()})
            return train(*args, **options, progress=progress)

        with patch.object(runner, "train_source", fit_with_observation):
            fit = super().fit(**{**kwargs, "runtime": staging})
        staging.rename(runtime)
        return fit


def run_one(method, seed, seal_existing_only=False):
    status_path = arm_runtime(method, seed) / "status.json"
    with lock(status_path.with_name("worker.lock")):
        started = now()
        state = {"method": METHODS[method], "seed": seed, "started": started, "pid": os.getpid(),
                 "status": "running", "last_verified_budget": OLD_END, "next_budget": OLD_END + STEP}

        def update(**fields):
            state.update(fields)
            atomic_json(status_path, {**state, "updated": now()})

        try:
            plans = seq._json(HERE / "resume_plan.json")["trajectories"]
            plan = next(item for item in plans if item["seed"] == seed and item["method"] == METHODS[method])
            require(plan["status"] == "ready", f"precheck paused {method}/{seed}")
            frozen_audit = seq._json(HERE / "protocol_audit.json")
            runtime = arm_runtime(method, seed)
            update(phase="verify_resume")
            amendment = seq._json(HERE / "continuation_correction.json")
            require(amendment["previous_entrypoint_sha256"] == frozen_audit["entrypoint_sha256"]
                    and sha(Path(__file__)) == amendment["entrypoint_sha256"]
                    and seq.code_hashes() == frozen_audit["current_code_hashes"]
                    and all(sha(ROOT / path) == digest for path, digest in
                            frozen_audit["shared_training_code_hashes"].items()),
                    "source changed after precheck")
            historical = seq._json(OLD / "protocol.json")
            partition = validated_partition(seed)
            # Bind the original class construction and use transactional fitting
            # solely for the new arm. The shared context performs no fitting.
            context = make_context(seed, partition, historical, runtime / "context", ExtensionContext)
            frozen_disk = ROOT / plan["historical_trajectory_freeze"]
            require(sha(frozen_disk) == plan["trajectory_sha256"], "historical trajectory freeze changed")
            require(all(sha(ROOT / path) == digest for path, digest in plan["historical_round_contracts"].items()),
                    "historical round contract changed")
            original = frozen_disk.parent
            old_endpoint = round_path(original, LAST_OLD)
            seq._verify_round_artifacts(old_endpoint, seq._json(old_endpoint / "contract.json"))
            labeled = np.load(old_endpoint / "labeled_indices.npy", allow_pickle=False)
            unlabeled = np.load(old_endpoint / "unlabeled_indices.npy", allow_pickle=False)
            labeled_ids, unlabeled_ids = context.ids(labeled), context.ids(unlabeled)
            ledger = list(labeled_ids[START:])
            require(stable_hash(ledger) == plan["endpoint_label_ledger_hash"]
                    and stable_hash(labeled_ids) == plan["endpoint_ordered_L_t_hash"]
                    and stable_hash(unlabeled_ids) == plan["endpoint_ordered_U_t_hash"], "resume L/U order changed")
            store = context.new_method_store()
            store.freeze_acquisitions(ledger)
            truth = np.vstack([context.l0_truth, store.reveal(ledger, "after_acquisition_fit")])
            evaluation = seq._json(old_endpoint / "model/fit_audit.json")
            require(sha(old_endpoint / "model/fit_audit.json") == plan["endpoint_fit_audit_sha256"],
                    "historical endpoint fit audit changed")
            source = round_path(runtime, LAST_OLD)
            source.mkdir(parents=True, exist_ok=True)
            if not (source / "model").is_symlink():
                (source / "model").symlink_to(old_endpoint / "model", target_is_directory=True)
            require((source / "model").resolve() == old_endpoint / "model", "wrong endpoint checkpoint link")
            seq._write_json_once(source / "historical_anchor.json", {
                "original_round": rel(old_endpoint), "old_endpoint": OLD_END,
                "original_round_contract_sha256": sha(old_endpoint / "contract.json"),
                "original_fit_audit_sha256": plan["endpoint_fit_audit_sha256"],
                "runtime_protocol_audit_sha256": sha(HERE / "protocol_audit.json"),
            })

            for index in range(LAST_OLD + 1, LAST + 1):
                budget = BUDGETS[index]
                if seal_existing_only:
                    target = round_path(runtime, index)
                    complete = any(all((target / dirname / name).is_file() for name in
                                       ("best.pt", "predictions.csv.gz", "fit_audit.json", "history.csv"))
                                   for dirname in ("model", "model.in_progress"))
                    if not complete or not (source / "acquisition_artifacts/contract.json").is_file():
                        update(status="queued", phase="ready_for_next_budget", next_budget=budget)
                        return
                update(phase="acquisition", next_budget=budget)
                # The existing selector has a preregistration guard for 21 rounds.
                # Widen that guard only while calling the unchanged selector.
                with patch.object(acquisition, "ACQUISITION_ROUNDS", LAST):
                    selected, receipt, _ = seq._acquire_next(
                        context, method, index - 1, labeled, unlabeled, truth, evaluation, source,
                    )
                selected_set = set(selected)
                positions = dict(zip(unlabeled_ids, unlabeled))
                next_l = np.r_[labeled, [positions[item] for item in selected]]
                next_u = np.asarray([positions[item] for item in unlabeled_ids if item not in selected_set])
                next_l_ids, next_u_ids = context.ids(next_l), context.ids(next_u)
                seq.validate_trajectory_transition(labeled_ids, unlabeled_ids, selected, next_l_ids, next_u_ids)
                require(len(next_l) == budget and len(ledger) + len(selected_set) == budget - START,
                        "extension budget or selected ledger length differs")
                ledger.extend(selected)
                store.freeze_acquisitions(ledger)
                truth = np.vstack([truth, store.reveal(selected, "after_acquisition_fit")])
                directory = round_path(runtime, index)
                expected = seq._round_input_contract(context, method, index, next_l, next_u, selected)
                incoming = pd.DataFrame({"outer_seed": seed, "method": method, "round": index,
                                         "selection_order": range(STEP), "sample_id": selected})
                seq._save_round_state(directory, expected, next_l, next_u, next_l_ids, next_u_ids, incoming)
                marker = directory / "extension_round.json"
                if marker.exists():
                    seq._assert_protected(directory, seq._json(marker)["files"])
                update(phase="evaluation_fit")
                evaluation = context.fit(method=method, round_index=index, labeled_indices=next_l,
                                         labeled_truth=truth, runtime=directory / "model")
                require(evaluation["initialization_hash"] == plan["endpoint_initialization_hash"],
                        "initialization differs from L1005")
                seq._write_json_once(directory / "label_access.json", store.audit[-1])
                point = read_point(directory / "model/fit_audit.json", method, seed, budget, ids_hash(next_l_ids),
                                   context.context_contract, plan["endpoint_initialization_hash"])
                seq._write_json_once(directory / "validation_metrics.json", {
                    "outer_seed": seed, "method": method, "round": index,
                    "selection_metric": "validation_combined_normalized_rmse",
                    METRIC: point["validation_nrmse"], "best_epoch": evaluation["best_epoch"],
                    "epochs_run": evaluation["epochs_run"], "test_labels_used": 0,
                })
                protected = (
                    "input_contract.json", "selected_batch.csv", "label_access.json", "validation_metrics.json",
                    "labeled_ids.npy", "labeled_indices.npy", "unlabeled_ids.npy", "unlabeled_indices.npy",
                    "labeled_ids.npy.contract.json", "labeled_indices.npy.contract.json",
                    "unlabeled_ids.npy.contract.json", "unlabeled_indices.npy.contract.json",
                    "model/best.pt", "model/predictions.csv.gz", "model/fit_audit.json", "model/history.csv",
                )
                seq._write_json_once(marker, {
                    "point": point, "input": expected, "label_ledger_hash": stable_hash(ledger),
                    "incoming_acquisition": rel(source / "acquisition_artifacts/contract.json"),
                    "incoming_contract_hash": stable_hash(receipt),
                    "files": {name: sha(directory / name) for name in protected},
                    "test_truth_access_count": 0,
                })
                print(now(), method, seed, "verified", budget, point["validation_nrmse"], flush=True)
                update(last_verified_budget=budget, next_budget=budget + STEP if budget < TARGET else None)
                labeled, unlabeled, labeled_ids, unlabeled_ids = next_l, next_u, next_l_ids, next_u_ids
                source = directory
            update(status="complete", phase="complete", ended=now())
        except BaseException as exc:
            update(status="paused", failure=f"{type(exc).__name__}: {exc}", ended=now())
            raise


def worker_status(method, seed):
    status = arm_runtime(method, seed) / "status.json"
    return seq._json(status) if status.is_file() else {}


def worker_active(method, seed):
    try:
        with lock(arm_runtime(method, seed) / "worker.lock"):
            return False
    except BlockingIOError:
        return True


def supervise():
    with lock(RUNTIME / "supervisor.lock"):
        require((HERE / "PRECHECK.md").is_file(), "precheck must finish before supervision")
        plans = seq._json(HERE / "resume_plan.json")["trajectories"]
        ready = {(p["method"], p["seed"]) for p in plans if p["status"] == "ready"}
        jobs = [(method, seed) for seed in SEEDS for method in reversed(METHODS)
                if (METHODS[method], seed) in ready]
        adopted = {}
        for job in list(jobs):
            if worker_active(*job):
                adopted[job] = worker_status(*job).get("pid")
                jobs.remove(job)
        active = {}
        failures = {}
        refresh = 0.0
        reporter = None
        atomic_json(RUNTIME / "supervisor_recovery_launch.json", {
            "started": now(), "supervisor_pid": os.getpid(), "workers": 2,
            "jobs": jobs, "adopted": [[*job, pid] for job, pid in adopted.items()],
        })
        while jobs or active or adopted:
            for job in list(adopted):
                if worker_active(*job):
                    continue
                del adopted[job]
                state = worker_status(*job)
                if state.get("status") == "complete":
                    continue
                if state.get("failure") == "ValueError: active label count is outside the frozen budget schedule":
                    jobs.insert(0, job)
                else:
                    failures[f"{job[0]}/{job[1]}"] = "adopted worker ended before completion"
                refresh = 0
            for child, (method, seed) in list(active.items()):
                if (code := child.poll()) is not None:
                    if code:
                        failures[f"{method}/{seed}"] = code
                    del active[child]
                    refresh = 0
            while jobs and len(active) + len(adopted) < 2:
                method, seed = jobs.pop(0)
                if worker_status(method, seed).get("status") == "complete":
                    continue
                folder = arm_runtime(method, seed)
                folder.mkdir(parents=True, exist_ok=True)
                with (folder / "worker.log").open("a") as log:
                    child = subprocess.Popen([sys.executable, "-u", __file__, "run-one", method, str(seed)],
                                             stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
                active[child] = (method, seed)
                print(now(), "dispatched", method, seed, child.pid, flush=True)
            atomic_json(RUNTIME / "supervisor_status.json", {
                "updated": now(),
                "active": [[method, seed, child.pid] for child, (method, seed) in active.items()]
                          + [[*job, pid] for job, pid in adopted.items()],
                "queued": jobs, "nonzero_exit_codes": failures, "finished": not (jobs or active or adopted),
            })
            if time.monotonic() >= refresh and (reporter is None or reporter.poll() is not None):
                if reporter is not None and reporter.returncode:
                    print(now(), "report refresh exited", reporter.returncode, flush=True)
                reporter = subprocess.Popen([sys.executable, "-u", str(HERE / "report.py")])
                refresh = time.monotonic() + 300
            if jobs or active or adopted:
                time.sleep(15)
        if reporter is not None:
            reporter.wait()
        subprocess.run([sys.executable, "-u", str(HERE / "report.py")], check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("precheck")
    commands.add_parser("supervise")
    worker = commands.add_parser("run-one")
    worker.add_argument("method", choices=METHODS)
    worker.add_argument("seed", type=int, choices=SEEDS)
    worker.add_argument("--seal-existing-only", action="store_true")
    args = parser.parse_args()
    if args.command == "precheck":
        precheck()
    elif args.command == "supervise":
        supervise()
    else:
        # label_budget computes reporting counters and checks the allowed budget.
        # Keep its original formula, extending only the process-local schedule.
        with patch.object(registered_protocol, "ACTIVE_LABEL_BUDGETS", BUDGETS):
            run_one(args.method, args.seed, args.seal_existing_only)
