"""Compare risk reductions and observed full-retrain gains within verified state groups."""
from __future__ import annotations

import argparse
from hashlib import sha256
from io import BytesIO
from itertools import combinations
import json
from pathlib import Path
import tarfile
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.linalg import cho_factor, cho_solve
from scipy.stats import kendalltau, spearmanr
from threadpoolctl import threadpool_limits

STUDY = Path(__file__).resolve().parents[1]
ROOT = STUDY.parents[1]
OVERNIGHT = ROOT / "research/llm_numerical_overnight_20261205"
REVISION = ROOT / "research/llm_numerical_revision_stagewise_20261206"
V4 = ROOT / "studies/active_learning/numerical_al_v4_method_improvement_20261202"
EARLY = ROOT / "research/purellm_protocol_value_audit_20261205"
SPLITS = ROOT / "studies/active_learning/qgeognn_v2_row_sequential_b32/splits"
SOURCE = ROOT / "experiments/e0_4g_baseline/canonical_4g.csv"
SEEDS = (157, 887, 2357, 6101, 12203)
METRIC = "combined_normalized_rmse"
ENDPOINTS = ("V1_rmse", "V2_rmse")
LABELS = {
    "Task C": "Single replacement · L333",
    "Task D": "Three arms · L333",
    "LLM-first": "Six arms · L333",
    "Historical Stagewise": "Historical handoff · L525",
    "Scientific Stagewise": "Scientific handoff · L525",
    "V4 common": "Numerical V4 · L333",
    "V4 IVR origin": "V4 IVR origin · L813",
    "V4 Core-set origin": "V4 Core-set origin · L813",
}


def read_json(path):
    return json.loads(path.read_text())


def encoded_ids(ids):
    return json.dumps(list(ids), separators=(",", ":"))


def ordered_hash(ids):
    return sha256(encoded_ids(ids).encode()).hexdigest()


def posterior(bank, labeled_count):
    labeled = bank[:labeled_count].reshape(-1, bank.shape[-1]).astype(float)
    return cho_factor(np.eye(bank.shape[-1]) + labeled.T @ labeled, lower=True)


def batch_update(factor, batch, reference, residual=None):
    """Use a single 2B solve to apply the Woodbury covariance update and optional mean update."""
    width = batch.shape[-1]
    batch, reference = batch.reshape(-1, width), reference.reshape(-1, width)
    c_bt = cho_solve(factor, batch.T)
    c_rt = cho_solve(factor, reference.T)
    cross = reference @ c_bt
    innovation = np.eye(len(batch)) + batch @ c_bt
    cholesky = cho_factor((innovation + innovation.T) / 2, lower=True)
    before = float(np.einsum("ij,ji->", reference, c_rt) / len(reference))
    gain = float(np.einsum("ij,ji->", cross, cho_solve(cholesky, cross.T)) / len(reference))
    if not 0 <= gain <= before:
        raise ValueError("Invalid posterior risk reduction")
    update = (cross @ cho_solve(cholesky, residual.reshape(-1))).reshape(-1, 2) if residual is not None else None
    return before, gain, update


def frozen_v4_traces():
    path = V4 / "results/round_outputs.tar.gz"
    members_sha = {line.split(maxsplit=1)[1].strip(): line.split(maxsplit=1)[0]
                   for line in (V4 / "results/round_outputs.SHA256SUMS").read_text().splitlines()}
    traces = {}
    with tarfile.open(path) as archive:
        for member in archive:
            if not member.name.endswith("/acquisition_artifacts/score_trace.json"):
                continue
            parts = member.name.split("/")
            phase, method, round_id = parts[2], parts[4], parts[5]
            if ((phase, round_id) not in {("phase_A", "round_00"), ("phase_B", "round_15")}
                    or not any(x in method for x in ("-current_ivr-", "-fixed_ivr-"))):
                continue
            raw = archive.extractfile(member).read()
            if sha256(raw).hexdigest() != members_sha[member.name]:
                raise ValueError(member.name)
            trace = json.loads(raw)
            if len(trace) != 32:
                raise ValueError(member.name)
            traces[method] = (trace[0]["risk_before"], trace[-1]["risk_after"])
    return traces


def frozen_l333_bank(seed):
    with tarfile.open(EARLY / "cpu_jacobians" / f"seed_{seed}.tar.gz") as archive:
        bank = archive.extractfile(f"seed_{seed}/gradient_bank.npy").read()
        receipt = json.load(archive.extractfile(f"seed_{seed}/gradient_bank.receipt.json"))
    if sha256(bank).hexdigest() != receipt["bank_sha256"] or receipt["test_truth_access_count"]:
        raise ValueError("L333 bank receipt mismatch")
    return np.load(BytesIO(bank), allow_pickle=False), receipt


def frozen_l333_data():
    required = {f"rounds/fixed_chemical32-{seed}/round_00/{name}": (seed, name) for seed in SEEDS
                for name in ("labeled_indices.npy", "unlabeled_indices.npy")}
    manifest = read_json(EARLY / "l333_frozen_inputs_manifest.json")["members"]
    orders = {}
    with tarfile.open(EARLY / "l333_frozen_inputs.tar.gz") as archive:
        for entry in archive:
            if entry.name in required:
                raw = archive.extractfile(entry).read()
                if sha256(raw).hexdigest() != manifest[entry.name]["sha256"]:
                    raise ValueError(entry.name)
                orders[required[entry.name]] = np.load(BytesIO(raw), allow_pickle=False)
    return {seed: tuple(orders[seed, name] for name in ("labeled_indices.npy", "unlabeled_indices.npy")) for seed in SEEDS}


def transition(study, seed, budget, arm, before, after, *, risk=None, gain=None, source=None, batch=None,
               checkpoint=None, coverage=None, **details):
    n0, n1 = float(before[METRIC]), float(after[METRIC])
    return {
        "study": study, "seed": seed, "budget": budget, "arm": arm, "checkpoint_sha256": checkpoint,
        "B32_ordered_hash": ordered_hash(batch) if batch else None, "B32_ordered_ids": encoded_ids(batch) if batch else None,
        "nrmse_before": n0, "nrmse_after": n1, "nrmse_gain": n0 - n1, "nrmse_squared_gain": n0*n0 - n1*n1,
        **{k + "_gain_ml": float(before[k]) - float(after[k]) for k in ENDPOINTS},
        "risk_before": risk, "full_current_u_gain": gain, "relative_current_u_gain": gain / risk if risk and gain is not None else None,
        "proxy_evidence": source, **(coverage or {}), **details,
    }


def read_stage_table(path, filters, method, budget_col="budget"):
    df = pd.read_csv(path)
    for col, value in filters.items():
        df = df[df[col].eq(value)]
    table = df.set_index(["seed", method, budget_col])
    if not table.index.is_unique:
        raise ValueError(f"Duplicate state entry: {path}")
    return table


def scientific_batches(seed, universe, current_u, ivr, proposals, revisions):
    """Restore acquired orders from the sealed proposals and slot-edit export."""
    d = proposals[proposals.seed.eq(seed) & proposals.budget.eq(333)]
    scientific = d[d.arm.eq("B")].sort_values("rank")
    alias = {f"C-{i:04d}": row for i, row in enumerate(sorted(universe), 1)}
    pure = scientific.row_id.tolist()
    if [alias[c] for c in scientific.candidate_alias] != pure:
        raise ValueError(f"Scientific proposal ID codec mismatch for {seed}")
    swaps = d[d.arm.eq("C") & d.decision.eq("accepted")]
    mapping = dict(zip(swaps.outgoing_row_id, swaps.row_id, strict=True))
    accepted = {"A": ivr, "B": pure, "C": [mapping.get(row, row) for row in ivr]}
    for arm in "DEF":
        revised = pure.copy()
        changes = revisions[revisions.seed.eq(seed) & revisions.arm.eq(arm)]
        for item in changes.itertuples(index=False):
            if item.id_kind == "U_position":
                outgoing, incoming = (current_u[int(v)] for v in (item.outgoing, item.incoming))
            elif item.id_kind == "C_alias":
                outgoing, incoming = (alias[v] for v in (item.outgoing, item.incoming))
            else:
                raise ValueError(f"Unknown revision ID kind: {item.id_kind}")
            if pure[item.slot] != outgoing:
                raise ValueError(f"Revision slot mismatch for {seed}/{arm}")
            revised[item.slot] = incoming
        accepted[arm] = revised
    if any(len(set(batch)) != 32 or not set(batch) <= set(current_u) for batch in accepted.values()):
        raise ValueError(f"Recovered scientific batches must be lawful ordered B32s for {seed}")
    return accepted


def selected_covariates(batch, labeled, features):
    lookup = features.set_index("sample_id")
    rows = lookup.loc[batch]
    prior = set(features.iloc[labeled].canonical_smiles)
    return {"batch_molecules": rows.canonical_smiles.nunique(),
            "new_batch_molecules": len(set(rows.canonical_smiles) - prior),
            "batch_ea_levels": rows["PE/EA"].nunique(),
            "batch_load_volume_levels": rows["Volume of loading solvent/ul"].nunique()}


def append_conditions(records, transitions, before, after):
    for axis_endpoint, post in after.set_index(["axis", "endpoint"]).iterrows():
        if axis_endpoint not in before.index:
            continue
        prior = before.loc[axis_endpoint]
        if prior.strict_level_pairs != post.strict_level_pairs:
            raise ValueError("Strict response support changed at a common state")
        records.append({**{k: transitions[k] for k in ("study", "seed", "budget", "arm")},
                        "axis": axis_endpoint[0], "endpoint": axis_endpoint[1],
                        "strict_pairs": int(post.strict_level_pairs),
                        "difference_mae_before_ml": prior.difference_mae_ml,
                        "difference_mae_after_ml": post.difference_mae_ml,
                        "difference_mae_gain_ml": prior.difference_mae_ml - post.difference_mae_ml,
                        "direction_accuracy_gain": post.sign_accuracy_0p1ml - prior.sign_accuracy_0p1ml})


def maybe_historical_risk(root):
    if root is None:
        return {}, {}
    state = root / "task_b/rounds/handoff_ivr-157/round_06"
    receipt = state / "selection_receipt.json"
    selected = read_json(receipt)
    contract = selected["acquisition_contract"]
    reveal = read_json(state / "reveal_receipt.json")
    if (sha256(receipt.read_bytes()).hexdigest() != reveal["selection_receipt_sha256"]
            or ordered_hash(selected["outgoing_ids"]) != reveal["selected_ids_ordered_hash"]):
        raise ValueError("Historical Stagewise batch receipt mismatch")
    return {157: contract["audit"]["initial_risk"]}, {(157, "handoff_ivr"): selected["outgoing_ids"]}


def late_v4_labeled(origin, seed, published_checkpoint, ids):
    retained = "current_ivr" if origin == "gradient_ivr32" else "core_set"
    path = V4 / "receipts/completed_v4/phase_B/rounds" / f"{origin}-{retained}-{seed}" / "round_15"
    contract = read_json(path / "fit_receipt.json")
    name = "labeled_indices.npy"
    raw = (path / name).read_bytes()
    labeled = np.load(BytesIO(raw), allow_pickle=False)
    if (len(labeled) != 813 or ordered_hash(ids[labeled]) != contract["labeled_ids_hash"]
            or contract["fit"]["checkpoint_sha256"] != published_checkpoint
            or sha256(raw).hexdigest() != contract["files"][name]):
        raise ValueError(f"V4 L813 ordered L differs from published receipt: {path}")
    return labeled


def common_states(local_case_root=None):
    traces = frozen_v4_traces()
    old = OVERNIGHT / "results"
    new = REVISION / "results"
    old_d = old / "task_d/formal_L429_20261206"
    old_b = old / "task_b/L813"
    new_a = new / "a/five_seed_with_supplemental_2357"
    v4 = pd.read_csv(V4 / "results/per_round.csv")
    v4_response = pd.read_csv(V4 / "results/validation_local_response.csv")
    d = read_stage_table(old_d / "per_round.csv", {}, "arm")
    dc = pd.read_csv(old_d / "condition_response.csv")
    d_coverage = pd.read_csv(old_d / "batch_coverage.csv").set_index(["seed", "arm", "budget"])
    proposals = pd.read_csv(old_d / "scientific_candidates.csv")
    revisions = pd.read_csv(new / "b/revision_changes.csv")
    six = pd.read_csv(new / "b/per_seed.csv").set_index(["seed", "arm"])
    six_c = pd.read_csv(new / "b/condition_response.csv")
    b = read_stage_table(old_b / "per_round.csv", {}, "method")
    bc = pd.read_csv(old_b / "condition_response.csv")
    scientific = read_stage_table(new_a / "a_per_round.csv", {}, "arm")
    scientific_c = pd.read_csv(new_a / "a_condition_response.csv")
    c = pd.read_csv(old / "task_c/task_c_curves.csv").set_index(["seed", "arm"])
    cc = pd.read_csv(old / "task_c/task_c_condition_response.csv")
    c_batches = read_json(OVERNIGHT / "task_c_batches.json")["seeds"]
    archived = pd.read_csv(REVISION / "mechanism/same_state_gains.csv").set_index(["study", "seed", "method"])
    risk_states = pd.read_csv(V4 / "diagnostics/ivr_mechanism/states.csv").set_index(["seed", "budget"])
    early_frozen = frozen_l333_data()
    features = pd.read_csv(SOURCE, usecols=["sample_id", "canonical_smiles", "PE/EA",
                                          "Volume of loading solvent/ul"])
    ids = features.sample_id.to_numpy(str)
    historical_risk, historical_batches = maybe_historical_risk(local_case_root)
    records, conditions = [], []

    def emit(row, before, after):
        records.append(row)
        append_conditions(conditions, row, before.set_index(["axis", "endpoint"]), after)

    def response(frame, seed, field, arm, budget=None):
        take = frame.seed.eq(seed) & frame[field].eq(arm)
        if budget is not None:
            take &= frame.budget.eq(budget)
        return frame[take]

    for seed in SEEDS:
        start = d.loc[(seed, "A", 333)]
        c_records = read_json(old / f"task_c/evidence/qualification/seed_{seed}.json")
        l, u = early_frozen[seed]
        bank, receipt = frozen_l333_bank(seed)
        if (ordered_hash(ids[l]) != receipt["ordered_labeled_ids_sha256"]
                or ordered_hash(ids[u]) != receipt["ordered_pool_ids_sha256"]
                or receipt["checkpoint_sha256"] != start.checkpoint_sha256):
            raise ValueError(f"Wrong L333 checkpoint or L/U order for {seed}")
        position = {sample: pos for pos, sample in enumerate(ids[u])}
        factor = posterior(bank, len(l))
        current_risk, current_final = traces[f"common-current_ivr-{seed}"]
        if not np.isclose(current_risk-current_final, six.loc[(seed, "A"), "proxy_gain_after"], rtol=1e-8):
            raise ValueError("L333 Current-IVR reference trace differs between V4 and revisions")
        for arm in "ABC":
            final = c.loc[(seed, arm)].rename({"L365_NRMSE": METRIC, "V1_RMSE_ml": ENDPOINTS[0],
                                               "V2_RMSE_ml": ENDPOINTS[1]})
            batch = c_batches[str(seed)]["batches"][arm]
            if (ordered_hash(batch) != c_batches[str(seed)]["ordered_batch_sha256"][arm]
                    or c_records["anchor_checkpoint_sha256"] != start.checkpoint_sha256):
                raise ValueError("Task C batch or state hash mismatch")
            emit(transition("Task C", seed, 333, arm, start, final, risk=current_risk,
                            gain=c_records["archived_cuda_IVR_gain"][arm], source="Task C verified CUDA",
                            batch=batch, checkpoint=start.checkpoint_sha256,
                            coverage=selected_covariates(batch, l, features)),
                 response(dc, seed, "arm", "A", 333), response(cc, seed, "arm", arm))
        source_revisions = six.loc[seed]
        batches = scientific_batches(seed, ids[np.r_[l, u]], ids[u], c_batches[str(seed)]["batches"]["A"],
                                     proposals, revisions)
        for arm in "ABCDEF":
            final = source_revisions.loc[arm]
            gain = final.proxy_gain_after
            if not np.isclose(start[METRIC], final.nrmse_before, atol=1e-12):
                raise ValueError("Unexpected L333 revision baseline")
            batch = batches[arm]
            indices = [position[sample] for sample in batch]
            _, approximate_gain, _ = batch_update(factor, bank[len(l):][indices], bank[len(l):])
            if not np.isclose(approximate_gain, gain, rtol=8e-4):
                raise ValueError(f"Recovered scientific B32 does not reproduce gross proxy gain: {seed}/{arm}")
            coverage = selected_covariates(batch, l, features)
            if arm in "ABC":
                prior = d.loc[(seed, arm, 333)]
                if prior.checkpoint_sha256 != start.checkpoint_sha256:
                    raise ValueError("Task D is not a common frozen state")
                archived_gain = archived.loc[("Task D", seed, arm), "full_batch_IVR_gain"]
                if not np.isclose(gain, archived_gain, atol=1e-8):
                    raise ValueError("Task D reused proxy score differs")
                keep = ("new_batch_molecules", "batch_molecules", "latent_mean_reduction_fraction",
                        "chemical_mean_reduction_fraction", "latent_max_reduction_fraction")
                coverage.update(d_coverage.loc[(seed, arm, 333), list(keep)].to_dict())
                emit(transition("Task D", seed, 333, arm, start, final, risk=current_risk, gain=gain,
                                source="Task D verified CUDA", checkpoint=start.checkpoint_sha256, coverage=coverage,
                                batch=batch),
                     response(dc, seed, "arm", "A", 333), response(dc, seed, "arm", arm, 365))
            emit(transition("LLM-first", seed, 333, arm, start, final, risk=current_risk, gain=gain,
                            source="six-arm revision verified CUDA", checkpoint=start.checkpoint_sha256, coverage=coverage,
                            reused_task_d_control=arm in "ABC", batch=batch),
                 response(dc, seed, "arm", "A", 333), response(six_c, seed, "arm", arm, 365))
        for arm in ("historical_replay", "handoff_ivr", "handoff_random"):
            before, after = (b.loc[(seed, arm, budget)] for budget in (525, 557))
            if before.checkpoint_sha256 != b.loc[(seed, "handoff_ivr", 525), "checkpoint_sha256"]:
                raise ValueError("Historical Stagewise compared different checkpoints")
            gain = archived.loc[("Task B", seed, arm), "full_batch_IVR_gain"]
            coverage = {k: after[k] for k in ("covered_molecules", "chemical_reference_nearest_mean")}
            coverage["new_batch_molecules"] = before.new_batch_molecules
            emit(transition("Historical Stagewise", seed, 525, arm, before, after, risk=historical_risk.get(seed),
                            gain=gain, source="historical same-state CUDA score", checkpoint=before.checkpoint_sha256,
                            coverage=coverage, batch=historical_batches.get((seed, arm))),
                 response(bc, seed, "method", arm, 525), response(bc, seed, "method", arm, 557))
        for arm in ("pure", "switch"):
            before, after = (scientific.loc[(seed, arm, budget)] for budget in (525, 557))
            if before.checkpoint_sha256 != scientific.loc[(seed, "pure", 525), "checkpoint_sha256"]:
                raise ValueError("Scientific Stagewise compared different checkpoints")
            coverage = {k: after[k] for k in ("covered_molecules", "chemical_reference_nearest_mean")}
            emit(transition("Scientific Stagewise", seed, 525, arm, before, after, checkpoint=before.checkpoint_sha256,
                            coverage=coverage, source="No local raw bank and batch receipt for both arms"),
                 response(scientific_c, seed, "arm", "pure", 525), response(scientific_c, seed, "arm", arm, 557))
        for study, phase, origin, budget in (("V4 common", ("A", "D"), "common", 333),
                                             ("V4 IVR origin", ("B",), "gradient_ivr32", 813),
                                             ("V4 Core-set origin", ("B",), "core_set32", 813)):
            states = v4[v4.seed.eq(seed) & v4.phase.isin(phase) & v4.origin.eq(origin)]
            if states.empty:
                raise ValueError((study, seed))
            pre = states[states.budget.eq(budget)]
            if pre.checkpoint_sha256.nunique() != 1 or pre[METRIC].max()-pre[METRIC].min() > 1e-12:
                raise ValueError(f"V4 {study} is not common for {seed}")
            labeled = l if budget == 333 else late_v4_labeled(origin, seed, pre.checkpoint_sha256.iloc[0], ids)
            for _, before in pre.iterrows():
                phase_id, arm = before.phase, before.method
                after, = states[states.budget.eq(budget+32) & states.phase.eq(phase_id) & states.method.eq(arm)].to_dict("records")
                batch = json.loads(before.outgoing_ids)
                scope = v4_response[(v4_response.seed == seed) & v4_response.phase.eq(phase_id)
                                    & v4_response.origin.eq(origin) & v4_response.method.eq(arm)]
                coverage = selected_covariates(batch, labeled, features)
                if study == "V4 common":
                    indices = [position[sample] for sample in batch]
                    approx_risk, approx_gain, _ = batch_update(factor, bank[len(l):][indices], bank[len(l):])
                    gain = current_risk-current_final if arm in ("current_ivr", "fixed_ivr") else approx_gain
                    risk = current_risk if arm in ("current_ivr", "fixed_ivr") else approx_risk
                    source = "V4 verified CUDA" if arm in ("current_ivr", "fixed_ivr") else "CPU bank reconstruction"
                elif study == "V4 IVR origin" and arm in ("current_ivr", "fixed_ivr"):
                    risk, archived_final = traces[f"{origin}-current_ivr-{seed}"]
                    target = risk_states.loc[(seed, budget)]
                    if not np.isclose(archived_final, target.current_batch_current_reference, rtol=1e-8):
                        raise ValueError("V4 L813 reference cross-check failed")
                    gain = risk - target[f"{'current' if arm == 'current_ivr' else 'fixed'}_batch_current_reference"]
                    source = "V4 initial CUDA risk and sealed batch cross-risk"
                else:
                    risk, gain, source = None, None, "No available matching bank or published replay"
                emit(transition(study, seed, budget, arm, before, after, risk=risk, gain=gain, source=source,
                                checkpoint=before.checkpoint_sha256, batch=batch, coverage=coverage),
                     scope[scope.budget.eq(budget)], scope[scope.budget.eq(budget+32)])
    return pd.DataFrame(records), pd.DataFrame(conditions)


def ranks(frame):
    summaries, pairs = [], []
    for (study, seed, budget), arms in frame.groupby(["study", "seed", "budget"], sort=False):
        vals = arms.dropna(subset=["full_current_u_gain"]).set_index("arm")
        methods = tuple(vals.index)
        local = []
        for left, right in combinations(methods, 2):
            x = vals.loc[left, "full_current_u_gain"] - vals.loc[right, "full_current_u_gain"]
            y = vals.loc[left, "nrmse_gain"] - vals.loc[right, "nrmse_gain"]
            proxy_tie = np.isclose(vals.loc[left, "full_current_u_gain"],
                                   vals.loc[right, "full_current_u_gain"], rtol=1e-8, atol=1e-10)
            comparison = "tie" if proxy_tie or abs(y) < 1e-10 else ("concordant" if x*y > 0 else "discordant")
            local.append(comparison)
            pairs.append({"study": study, "seed": seed, "budget": budget, "arm_left": left, "arm_right": right,
                          "difference_proxy": x, "difference_real_gain": y, "concordance": comparison})
        identified = len(vals) > 1 and vals.full_current_u_gain.max()-vals.full_current_u_gain.min() > 1e-10
        # Replace numerically tied values before computing within-state ranks.
        x, y = vals.full_current_u_gain.copy(), vals.nrmse_gain.round(10)
        for left, right in combinations(x.sort_values().index, 2):
            if np.isclose(x.loc[left], x.loc[right], rtol=1e-8, atol=1e-10):
                x.loc[right] = x.loc[left]
        proxy_winners = x.index[x.eq(x.max())].tolist()
        winner_gain = max((vals.loc[m, "nrmse_gain"] for m in proxy_winners), default=np.nan)
        summaries.append({"study": study, "seed": seed, "budget": budget, "arms": len(arms), "scored_arms": len(vals),
                          "concordant": local.count("concordant"), "discordant": local.count("discordant"),
                          "ties": local.count("tie"), "total_descriptive_pairs": len(local),
                          "spearman": spearmanr(x, y).statistic if identified and x.nunique()>1 and y.nunique()>1 else np.nan,
                          "kendall_tau_b": kendalltau(x, y).statistic if identified and x.nunique()>1 and y.nunique()>1 else np.nan,
                          "best_scored_real_arm": vals.nrmse_gain.idxmax() if len(vals) else None,
                          "best_real_arm": arms.loc[arms.nrmse_gain.idxmax(), "arm"],
                          "best_proxy_arms": "|".join(proxy_winners),
                          "observed_regret_among_scored": vals.nrmse_gain.max()-winner_gain if len(vals)>1 else np.nan,
                          "observed_regret_all_arms": arms.nrmse_gain.max()-winner_gain if len(vals)>1 else np.nan})
    return pd.DataFrame(summaries), pd.DataFrame(pairs)


def figure(frame, out):
    panels = ["Task C", "LLM-first", "Historical Stagewise", "V4 common", "V4 IVR origin"]
    plt.rcParams.update({"font.size": 9, "font.family": "DejaVu Sans", "axes.spines.top": False,
                         "axes.spines.right": False, "pdf.fonttype": 42})
    fig, axes = plt.subplots(2, 3, figsize=(10.4, 6.5), layout="constrained")
    colors = dict(zip(SEEDS, ("#17606d", "#c47431", "#786f9e", "#b34657", "#5e7c36")))
    for index, study in enumerate(panels):
        ax = axes.flat[index]
        rows = frame[frame.study.eq(study)].dropna(subset=["full_current_u_gain"])
        for seed, state in rows.groupby("seed", sort=False):
            proxy = state.full_current_u_gain.rank(method="average", pct=True)
            ax.scatter(proxy, state.nrmse_gain, s=23, color=colors[seed], alpha=.74, label=str(seed))
            order = np.argsort(proxy.to_numpy())
            ax.plot(proxy.to_numpy()[order], state.nrmse_gain.to_numpy()[order], color=colors[seed], alpha=.23)
        ax.axhline(0, linewidth=.65, linestyle="--", color="#5e6261")
        ax.set_title(LABELS[study], fontweight="bold", loc="left", fontsize=10)
        ax.set_xlabel("Within-state proxy percentile")
        ax.set_ylabel("Observed Δ NRMSE")
        ax.set_xlim(0, 1.05)
        ax.grid(axis="y", linewidth=.35, alpha=.18)
    handles, captions = axes.flat[0].get_legend_handles_labels()
    axes.flat[-1].axis("off")
    axes.flat[-1].legend(handles, captions, loc="center", title="Outer split seed", frameon=False)
    fig.savefig(out.with_suffix(".pdf"))
    fig.savefig(out.with_suffix(".png"), dpi=220)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local-case-root", type=Path, help="Optional inherited Task B seed157 raw case bundle")
    parser.add_argument("--output", type=Path, default=STUDY / "results")
    args = parser.parse_args()
    started = time.perf_counter()
    args.output.mkdir(parents=True, exist_ok=True)
    with threadpool_limits(limits=2):
        table, conditions = common_states(args.local_case_root)
    summaries, pairs = ranks(table)
    outputs = {"common_state_retrains": table, "common_state_conditions": conditions,
               "common_state_ranks": summaries, "common_state_method_pairs": pairs}
    for name, values in outputs.items():
        values.to_csv(args.output / f"{name}.csv", index=False)
    figure(table, STUDY / "figures/common_state_proxy")
    receipt = {"new_model_fits": 0, "new_api_calls": 0, "sealed_test_label_reads": 0,
               "wall_seconds": time.perf_counter()-started, "rows": {k: len(v) for k, v in outputs.items()},
               "args": {"local_case_root": str(args.local_case_root)}, "numpy": np.__version__, "pandas": pd.__version__}
    (args.output / "common_state_compute.json").write_text(json.dumps(receipt, indent=2)+"\n")


if __name__ == "__main__":
    main()
