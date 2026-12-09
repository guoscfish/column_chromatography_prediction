"""Audit canonical row roles and Current-U drift using explicit X-only projections."""
from __future__ import annotations

import argparse
from itertools import combinations
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from src.qgeognn_al.artifacts import sha256_file
from src.qgeognn_al.data import eluent_descriptor

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[1]
AL = ROOT / "studies/active_learning"
CAN = ROOT / "experiments/e0_4g_baseline/canonical_4g.csv"
SPLITS = AL / "qgeognn_v2_row_sequential_b32/splits"
V2 = AL / "numerical_al_v2_20261127/receipts/a100_stage_a/full/windows"
V3 = AL / "numerical_al_v3_long_horizon_20261129/reports/sealed_L1485/batches.csv"
SEEDS = (157, 887, 2357, 6101, 12203)
BUDGETS = (333, 525, 813, 1005, 1229, 1485)
MOLECULE = "canonical_smiles"
ELUENT = "PE/EA"
SAMPLE_VOL = "V/ul"
LOAD_VOL = "Volume of loading solvent/ul"
SOLVENT = "loading solvent"
DENSITY = "Density g/ml"
AMOUNT = "loading_amount_mg"
FLOW = "Flow mL/min"
PHYSICAL = [MOLECULE, "CAS", "column_specs", "Purity", DENSITY, SAMPLE_VOL,
            SOLVENT, LOAD_VOL, "ea_fraction", FLOW]
MODEL = [MOLECULE, "float32_eluent_descriptor", SOLVENT, AMOUNT, LOAD_VOL]
DIST = [MOLECULE, "ea_fraction", SOLVENT, LOAD_VOL, AMOUNT, FLOW]


def x_projection():
    cols = ["sample_id", *[name for name in PHYSICAL if name != "ea_fraction"], ELUENT]
    rows = pd.read_csv(CAN, usecols=cols, dtype={"CAS": str, "Purity": str})
    if rows[cols].isna().any().any() or not rows.sample_id.is_unique:
        raise ValueError("Incomplete condition metadata or duplicate canonical ID")
    ratios = rows[ELUENT].str.split("/", expand=True).astype(float)
    rows["ea_fraction"] = ratios[1] / ratios.sum(axis=1)
    rows[AMOUNT] = (rows[DENSITY] * rows[SAMPLE_VOL]).astype(np.float32)
    descriptors = {ratio: tuple(eluent_descriptor(ratio)) for ratio in rows[ELUENT].unique()}
    rows["float32_eluent_descriptor"] = rows[ELUENT].map(descriptors)
    for key, fields in (("model", MODEL), ("physical", PHYSICAL)):
        rows[key] = rows.groupby(fields, sort=False, dropna=False).ngroup()
    rows["molecule_ea_solvent"] = rows.groupby([MOLECULE, "ea_fraction", SOLVENT]).ngroup()
    return rows


def partition_for(seed, rows):
    path = SPLITS / f"row_seed_{seed}.csv"
    partition = pd.read_csv(path, usecols=["canonical_index", "sample_id", MOLECULE, "role", "outer_seed"])
    if not (len(partition) == len(rows) == 4163
            and partition.canonical_index.tolist() == list(rows.index)
            and partition.sample_id.equals(rows.sample_id)
            and partition[MOLECULE].equals(rows[MOLECULE])
            and partition.outer_seed.eq(seed).all()
            and partition.role.value_counts().to_dict() == {
                "u0": 2997, "test": 417, "validation": 416, "l0": 333}):
        raise ValueError(f"Canonical partition drift for {seed}")
    return partition.role, path


def outgoing_batches(seed, v3, sources):
    for step in range(3):
        path = V2 / f"gradient_ivr32-{seed}/round_{step:02d}/round_receipt.json"
        sources.add(path)
        rec = json.loads(path.read_text())
        if not (rec["seed"] == seed and rec["active_labels"] == 333 + 32 * step
                and rec["method"] == "gradient_ivr32" and rec["test_truth_access_count"] == 0):
            raise ValueError(f"Invalid V2 batch receipt {path}")
        yield rec["active_labels"], rec["outgoing_ids"]
    for row in v3.loc[v3.seed.eq(seed)].sort_values("active_labels").itertuples():
        yield row.active_labels, json.loads(row.outgoing_ids)


def tv(u, d):
    probs = pd.concat([u.value_counts(normalize=True), d.value_counts(normalize=True)], axis=1).fillna(0)
    return float((probs.iloc[:, 0] - probs.iloc[:, 1]).abs().sum() / 2)


def audit(output):
    started = perf_counter()
    rows = x_projection()
    sources = {CAN, V3}
    batch_table = pd.read_csv(V3, usecols=["method", "seed", "active_labels", "outgoing_ids"])
    ivr = batch_table.loc[batch_table.method.eq("gradient_ivr32")]
    id_to_index = pd.Series(rows.index, index=rows.sample_id)
    split_overlap, cross_seed, shifts, conflicts, roles_by_seed = [], [], [], [], {}
    for keys, part in rows.groupby("model", sort=False):
        if len(part) < 2:
            continue
        for a, b in combinations(part.index, 2):
            axes = [field for field in PHYSICAL if rows.at[a, field] != rows.at[b, field]]
            conflicts.append({"model_signature_id": keys, "id_a": rows.at[a, "sample_id"],
                              "id_b": rows.at[b, "sample_id"], "n_physical_axes_differing": len(axes),
                              "physical_axes_differing": "|".join(axes)})
    for seed in SEEDS:
        roles, path = partition_for(seed, rows)
        roles_by_seed[seed] = roles
        sources.add(path)
        groups = {role: rows[roles.eq(role)] for role in ("l0", "u0", "validation", "test")}
        groups["outer"] = rows[roles.isin(["l0", "u0"])]
        for role_a, role_b in (("l0", "validation"), ("l0", "test"), ("outer", "validation"),
                               ("outer", "test"), ("validation", "test")):
            a, b = groups[role_a], groups[role_b]
            for key in (MOLECULE, "model", "physical"):
                shared = set(a[key]) & set(b[key])
                split_overlap.append({"seed": seed, "role_a": role_a, "role_b": role_b,
                                      "key": key, "shared_signatures": len(shared),
                                      "n_rows_a": len(a), "n_rows_b": len(b),
                                      "matched_rows_a": int(a[key].isin(shared).sum()),
                                      "matched_rows_b": int(b[key].isin(shared).sum())})
        dev = groups["validation"]
        remaining = set(groups["u0"].index)
        expected_budget = 333
        states = outgoing_batches(seed, ivr, sources)
        for budget, batch in [*states, (1485, [])]:
            if budget != expected_budget or len(remaining) != 3330 - budget:
                raise ValueError(f"Incomplete V3 ordered acquisition history for {seed} at {budget}")
            if budget in BUDGETS:
                u = rows.loc[sorted(remaining)]
                for field in (*DIST, "molecule_ea_solvent", "model"):
                    shifts.append({"seed": seed, "active_labels": budget, "reference": "current-U",
                                   "field": field, "pool_rows": len(u), "dev_rows": len(dev),
                                   "tv_vs_dev": tv(u[field], dev[field]),
                                   "tv_vs_initial_u": tv(u[field], groups["u0"][field]),
                                   "fraction_dev_rows_in_pool_support": float(dev[field].isin(u[field]).mean())})
            if batch:
                indices = set(id_to_index.loc[batch])
                if len(batch) != 32 or len(indices) != 32 or not indices <= remaining:
                    raise ValueError(f"Illegal historical batch for {seed} at {budget}")
                remaining.difference_update(indices)
                expected_budget += 32
            elif budget != 1485:
                raise ValueError(f"Unexpected nonterminal empty batch for {seed} at {budget}")
    for seed_a, seed_b in combinations(SEEDS, 2):
        a, b = roles_by_seed[seed_a], roles_by_seed[seed_b]
        cross_seed.append({"seed_a": seed_a, "seed_b": seed_b,
                           "dev_shared_rows": int((a.eq("validation") & b.eq("validation")).sum()),
                           "test_shared_rows": int((a.eq("test") & b.eq("test")).sum()),
                           "a_dev_b_test_rows": int((a.eq("validation") & b.eq("test")).sum()),
                           "b_dev_a_test_rows": int((b.eq("validation") & a.eq("test")).sum())})
    output.mkdir(parents=True, exist_ok=True)
    for name, data in (("role_signature_overlap", split_overlap), ("cross_seed_role_overlap", cross_seed),
                       ("current_u_shift", shifts), ("model_signature_pairs", conflicts)):
        pd.DataFrame(data).to_csv(output / f"{name}.csv", index=False)
    model_groups = rows.groupby("model", sort=False).size()
    physical_groups = rows.groupby("physical", sort=False).size()
    multi_seed = pd.concat(roles_by_seed, axis=1)
    test_ever = multi_seed.eq("test").any(axis=1)
    result = {"canonical_rows": len(rows), "molecules": rows[MOLECULE].nunique(),
              "complete_record_repeat_groups": int(physical_groups.gt(1).sum()),
              "model_signature_repeat_groups": int(model_groups.gt(1).sum()),
              "model_signature_repeat_rows": int(model_groups[model_groups.gt(1)].sum()),
              "model_signature_pair_events": len(conflicts),
              "roles_dev_union_rows": int(multi_seed.eq("validation").any(axis=1).sum()),
              "roles_test_union_rows": int(test_ever.sum()),
              "roles_test_also_dev_rows": int((test_ever & multi_seed.eq("validation").any(axis=1)).sum()),
              "roles_test_also_l0_rows": int((test_ever & multi_seed.eq("l0").any(axis=1)).sum()),
              "x_ranges": {field: [float(rows[field].min()), float(rows[field].max())]
                           for field in (DENSITY, SAMPLE_VOL, AMOUNT, LOAD_VOL, FLOW, "ea_fraction")},
              "x_only_columns": ["sample_id", ELUENT, *[name for name in PHYSICAL if name != "ea_fraction"]],
              "source_sha256": {str(path.relative_to(ROOT)): sha256_file(path) for path in sorted(sources)},
              "test_truth_reads": 0, "new_fits": 0, "api_calls": 0}
    result["wall_seconds"] = perf_counter() - started
    (output / "data_audit_receipt.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=HERE / "results/data")
    print(json.dumps(audit(parser.parse_args().output), indent=2))
