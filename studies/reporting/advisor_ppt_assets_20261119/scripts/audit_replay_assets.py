#!/usr/bin/env python3
"""Recheck P15/P16/P17/P19/P30 and Free retry counts from frozen archives.

Run in the working repository with Python and NumPy. The P19 replay uses the
working machine's saved check/validation arrays and predictions. It does not
load model weights or candidate/test outcomes. All generated tables stay in
the new reporting directory.
"""

from collections import defaultdict
import csv
from hashlib import sha256
import json
from math import isclose
from pathlib import Path
from statistics import mean
import sys


ASSETS = Path(__file__).resolve().parents[1]
ROOT = ASSETS.parents[2]
OLD = ASSETS.parent / "advisor_ppt_20261118"
OUT = ASSETS / "source_audit"
ACTIVE = ROOT / "studies/active_learning"
FOLLOW = ACTIVE / "decision_mechanism_followup_20261117"
HISTORY = ACTIVE / "comprehensive_history_diagnostics_20261112"
BEHAVIOR = ACTIVE / "llm_decision_behavior_audit_20261116"
SEEDS = (157, 887, 2357, 6101, 12203)
METHODS = ("cw_gradient_lcmd32", "free16_lcmd16")
ENDPOINTS = ("V1", "V2")

sys.path.insert(0, str(OLD / "scripts"))
import audit_model_figures as condition_model
import audit_selection_behavior as selection


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def publish(name, rows, reference=None):
    rows = list(rows)
    path = OUT / f"replay_{name}.csv"
    if reference:
        expected = read_csv(OLD / "sources" / reference)
        assert len(rows) == len(expected), name
        for produced, archived in zip(rows, expected):
            assert tuple(produced) == tuple(archived), name
            for key, value in produced.items():
                other = archived[key]
                if isinstance(value, float):
                    assert isclose(value, float(other), abs_tol=2e-12), (name, key, value, other)
                else:
                    assert str(value) == other, (name, key, value, other)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=tuple(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def aulc(points):
    first, last = points[0][0], points[-1][0]
    return sum((x2 - x1) * (y1 + y2) / 2 for (x1, y1), (x2, y2) in zip(points, points[1:])) / (last - first)


def hybrid_performance():
    curves = []
    groups = defaultdict(list)
    for row in read_csv(BEHAVIOR / "row_curves.csv"):
        seed, budget = int(row["seed"]), int(row["budget"])
        method = row["method"]
        if seed in (157, 6101) and method in METHODS and 333 <= budget <= 1453:
            curves.append(dict(window="hybrid_two_seed", **row))
            groups[seed, method].append((budget, float(row["nrmse"])))

    plot_reference = read_csv(OLD / "sources/performance_curves.csv")
    plot_reference = [row for row in plot_reference if row["window"] == "hybrid_two_seed"]
    by_key = lambda rows: {(r["method"], r["seed"], r["budget"]): r for r in rows}
    assert by_key(curves) == by_key(plot_reference) and len(curves) == 144
    native_values = {}
    for source in {r["source"] for r in curves}:
        for row in read_csv(ROOT / source):
            native_values[source, row["method"], int(row["seed"]), int(row["budget"])] = float(row["validation_nrmse"])
    for row in curves:
        method = "cw" if row["method"] == METHODS[0] else row["method"]
        key = row["source"], method, int(row["seed"]), int(row["budget"])
        assert isclose(float(row["nrmse"]), native_values[key], abs_tol=2e-13, rel_tol=0)
    publish("P15_plot_data", curves)

    phase_reference = {int(r["seed"]): r for r in read_csv(FOLLOW / "phase_overall.csv")}
    results = []
    for (seed, method), points in sorted(groups.items()):
        points.sort()
        assert [budget for budget, _ in points] == list(range(333, 1454, 32))
        rises = sum(y2 > y1 for (_, y1), (_, y2) in zip(points, points[1:]))
        assert rises
        value = aulc(points)
        source_column = "hybrid_AULC" if method == METHODS[1] else "cw_AULC"
        assert isclose(value, float(phase_reference[seed][source_column]), abs_tol=2e-13)
        results.append(dict(seed=seed, method=method, points=len(points), increases=rises,
                            AULC=value, NRMSE_at_1453=points[-1][1],
                            early_AULC=aulc([p for p in points if p[0] <= 525]),
                            NRMSE_at_525=dict(points)[525]))
    publish("P15_seed_readouts", results)
    return results


def selection_archives():
    states = selection.hybrid_rows()
    summary = selection.summarize_hybrid(states)
    f04 = json.loads((FOLLOW / "counterfactual_verification.json").read_text())
    independent = json.loads((FOLLOW / "counterfactual_independent_verification.json").read_text())
    assert independent["lc_first16_ordered_equal"] and independent["scalar_metadata_max_error"] == 0
    assert not independent["counterfactual_candidate_truth_read"]
    assert f04["candidate_truth_files_opened"] == f04["new_training"] == 0
    assert len(states) == f04["exact_prefix_verified"] == 71
    transitions = {}
    for state in states:
        if state["L_before"] == 813:
            receipt = ROOT / Path(state["freeze"]).with_name("model_transition.json")
            transition = json.loads(receipt.read_text())
            assert (transition["extension_start_labels"], transition["model"], transition["reasoning_effort"]) == (
                813, "gpt-6.1-sol", "xhigh"
            )
            transitions[str(state["seed"])] = {
                "path": str(receipt.relative_to(ROOT)), "sha256": digest(receipt), **transition,
            }
    assert set(transitions) == {"157", "6101"}
    publish("P16_plot_data", states, "f04_replay_states.csv")
    publish("P16_seed_readouts", summary, "f04_replay_seed_summary.csv")

    batches = selection.prefix_rows()
    prefix_summary = selection.summarize_prefix(batches)
    chosen = [r for r in batches if r["prefix_final"]]
    assert len(batches) == 540 and len(chosen) == 127
    assert all(r["first_failure"] != "none" for r in chosen)
    total = prefix_summary[-1]
    assert (total["original_legal"], total["historical_retained"]) == (3634, 440)
    publish("P08_retry_readouts", prefix_summary, "f05_prefix_repair_summary.csv")
    return [r for r in summary if r["scope"] == "all"], total, transitions


def condition_archives(scratch):
    # The historical auditor can recompute from the local, authorized archived
    # predictions/check/validation arrays. Redirect every write to our directory.
    scratch.mkdir(exist_ok=True)
    condition_model.SOURCES = scratch
    frozen = condition_model.frozen_history()
    selected = condition_model.selected_pairs()
    arms, gates = condition_model.fit_results()
    pairs = [
        r for r in read_csv(FOLLOW / "condition_response_pairs.csv")
        if (r["method"], r["source_half"], r["axis"]) == ("new_free_cw_sol61_xhigh", "all32", "V/ul")
    ]
    assert len(pairs) == 330 and len({r["molecule_key"] for r in pairs}) == 93
    name_map = {
        "f06_frozen_response_seed.csv": "P17_frozen_seed_plot_data",
        "f06_frozen_response_equal_seed.csv": "P17_frozen_equal_seed_plot_data",
        "selected_165_volume_pairs_seed.csv": "P17_selected_165_seed_data",
        "selected_165_volume_pairs_summary.csv": "P17_selected_165_summary",
        "f07_control_seed.csv": "P19_seed_plot_data",
        "f07_check_denominators.csv": "P19_check_denominators",
        "f07_control_equal_seed.csv": "P19_equal_seed_plot_data",
        "f07_control_gates.csv": "P19_gate_plot_data",
    }
    for old_name, new_name in name_map.items():
        with (scratch / old_name).open(encoding="utf-8", newline="") as existing, (
            OLD / "sources" / old_name
        ).open(encoding="utf-8", newline="") as archived:
            recomputed, previous = list(csv.reader(existing)), list(csv.reader(archived))
            assert recomputed == previous, old_name
        (scratch / old_name).replace(OUT / f"replay_{new_name}.csv")
    scratch.rmdir()
    condition_checks = condition_model.CHECKS
    local_provenance = {
        "reference_comparisons": len(condition_checks),
        "max_absolute_difference": max(row["maximum_absolute_difference"] for row in condition_checks),
        "inputs_sha256": dict(sorted(condition_model.PROVENANCE.items())),
    }
    return frozen, selected, arms, gates, local_provenance


def quantile_archives():
    source = HISTORY / "tables/model_batch_metrics.csv"
    checked = HISTORY / "tables/model_seed_phase_errors.csv"
    summaries = {(r["target"], r["phase"], int(r["seed"])): r for r in read_csv(checked)}
    batches = [r for r in read_csv(source) if r["method"] == "new_free_cw_sol61_xhigh"]
    assert len(batches) == 180
    phases = ("333-525", "525-813", "813-1005", "1005-1485")
    plot_rows, totals = [], []
    for target in ENDPOINTS:
        metric = f"selected_{target.lower()}_coverage80_raw"
        endpoint_count = 0
        for phase in phases:
            values, phase_count = [], 0
            for seed in SEEDS:
                selected = [r for r in batches if r["phase"] == phase and int(r["seed"]) == seed]
                assert selected and all(int(r["selected_n"]) == 32 for r in selected)
                hits = [float(r[metric]) * int(r["selected_n"]) for r in selected]
                assert all(round(n) == n for n in hits)
                denominator = 32 * len(selected)
                phase_count += int(sum(hits))
                value = sum(hits) / denominator
                assert isclose(value, float(summaries[target, phase, seed]["coverage80_raw"]), abs_tol=1e-13)
                values.append((value, denominator))
            assert len({n for _, n in values}) == 1
            rates, denominator = zip(*values)
            plot_rows.append(dict(phase=phase, target=target, coverage=mean(rates),
                                  seed_min=min(rates), seed_max=max(rates), events=sum(denominator)))
            endpoint_count += phase_count
        total = sum(row["events"] for row in plot_rows if row["target"] == target)
        totals.append(dict(target=target, covered_events=endpoint_count, events=total, coverage=endpoint_count / total))
        assert total == 5760
    publish("P30_plot_data", plot_rows, "f09_selected_interval_coverage.csv")
    publish("P30_overall_readouts", totals)
    return totals


def main():
    from tempfile import TemporaryDirectory

    OUT.mkdir(exist_ok=True)
    phase = hybrid_performance()
    replays, prefix, transitions = selection_archives()
    with TemporaryDirectory(prefix="advisor_replay_") as run_directory:
        frozen, selected, controls, gates, model_qa = condition_archives(Path(run_directory) / "recomputed")
    coverage = quantile_archives()
    results = {
        "P15": {"seeds": phase, "L813_transitions": transitions},
        "P16": replays, "P08_retry": prefix,
        "P17": {"selected_pair_summary": selected, "selected_molecules": 93, "frozen_summary": frozen},
        "P19": {"arms": controls, "gates": gates}, "P30": coverage, "P17_P19_provenance": model_qa,
    }
    (OUT / "replay_results.json").write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n")
    print("Verified P15, P16, P17, P19, P30 and P08 retry counts.")


if __name__ == "__main__":
    main()
