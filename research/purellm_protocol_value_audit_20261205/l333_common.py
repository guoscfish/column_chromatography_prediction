"""Verified, label-free inputs for the shared L333 audit."""

from dataclasses import dataclass
from functools import cache
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import subprocess
import sys
import tarfile

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.qgeognn_al.active_learning_v2.protocol import ids_hash, stable_hash
from src.qgeognn_al.artifacts import sha256_file
from studies.active_learning.numerical_al_v2_20261127.posterior import ensemble_factors, qbc_scores
from studies.active_learning.numerical_al_v4_method_improvement_20261202.history import (
    SEEDS, STUDY, V2, V2_EARLY, V3_REPORT, features, read_json, require, strict_pair_index, verify,
)

DEFAULT_FROZEN_ROOT = Path("/private/tmp/v4-supplement-facility-core")
DEFAULT_STAGE_SCORES_ROOT = Path("/private/tmp/v4-stage-a-scores")
STUDY_REPORT = ROOT / "reports/purellm_a7_baseline_rerun_20261202"
PLATFORM = STUDY_REPORT / "platform"
ENSEMBLE = V2 / "ensemble_diagnostics"
OLD_ARCHIVE_REF = "1dbbdee0a732fad48156d957805c6b8a115bc575"
OLD_ARCHIVE_PATH = "reports/purellm_a7_final_20261130"
PREDICTION_FIELDS = [f"{endpoint}_q{q}" for endpoint in ("V1", "V2") for q in ("10", "50", "90")]
CONDITION_NAMES = {
    "EA_fraction": "ea",
    "V/ul": "sample_volume",
    "Volume of loading solvent/ul": "loading_solvent_volume",
    "loading solvent": "loading_solvent",
    "Flow mL/min": "flow",
}


@dataclass
class L333State:
    seed: int
    labeled: np.ndarray
    pool: np.ndarray
    ids: np.ndarray
    latent: np.ndarray
    data: pd.DataFrame
    scale: np.ndarray
    checkpoint_sha256: str
    checkpoint_state_hash: str
    strict_pairs: dict[str, np.ndarray]
    batches: dict[str, np.ndarray]
    ivr_singleton_score: np.ndarray
    qbc: np.ndarray
    predictions: pd.DataFrame
    provenance: dict


def validate_np(directory, filename, file_hash):
    path = directory / filename
    verify(path, file_hash)
    return np.load(path, allow_pickle=False)


def old_blob(path):
    return subprocess.check_output(["git", "-C", str(ROOT), "show", f"{OLD_ARCHIVE_REF}:{OLD_ARCHIVE_PATH}/{path}"])


@cache
def old_checksums():
    return {path: digest for digest, path in (line.split(maxsplit=1) for line in old_blob("SHA256SUMS").decode().splitlines())}


def old_evidence(seed, checkpoint, batch):
    relative = f"selections/seed_{seed}_accepted_rounds.jsonl"
    data = old_blob(relative)
    file_hash = sha256(data).hexdigest()
    require(file_hash == old_checksums()[relative], f"seed {seed}: old selection archive digest mismatch")
    record = json.loads(data.splitlines()[0])
    evidence = record["provenance"]
    require((record["seed"], record["round"], record["labels_before"], record["labels_after"]) == (seed, 0, 333, 365)
            and evidence["previous_checkpoint_sha256"] == checkpoint
            and [choice["frozen_candidate_id"] for choice in record["ordered_choices"]] == batch,
            f"seed {seed}: original PureLLM L333 archive differs from V4 accepted batch ledger")
    return {"archive_commit": OLD_ARCHIVE_REF, "accepted_rounds_sha256": file_hash,
            "freeze_sha256": evidence["freeze_sha256"], "selection_sha256": evidence["selection_sha256"]}


@cache
def load_new_archive():
    member_suffixes = (
        "initial/anchor/initial_state_receipt.json",
        "initial/anchor/predictions.csv.gz",
        "round_00/batch_freeze.json",
        "round_00/selection.json",
        "round_01/fit_000/fit_scope.json",
    )
    manifest_path = PLATFORM / "astra_xhigh_l493_sha256.csv"
    manifest = pd.read_csv(manifest_path).set_index("path", verify_integrity=True)
    requested = {
        f"astra_xhigh_l493/seed_{seed}/{suffix}": (seed, suffix)
        for seed in SEEDS for suffix in member_suffixes
    }
    contents = {}
    with tarfile.open(PLATFORM / "astra_xhigh_l493.tar.gz", "r|gz") as archive:
        for member in archive:
            if member.name in requested:
                raw = archive.extractfile(member).read()
                require(sha256(raw).hexdigest() == manifest.at[member.name, "archive_sha256"],
                        f"{member.name}: archived member digest mismatch")
                contents[requested[member.name]] = raw
    require(len(contents) == len(requested), "Incomplete new PureLLM L333 platform pack")
    return contents


def new_evidence(seed, checkpoint, l_ids, u_ids):
    contents = load_new_archive()
    data = contents[(seed, "initial/anchor/predictions.csv.gz")]
    receipt = json.loads(contents[(seed, "initial/anchor/initial_state_receipt.json")])
    freeze = json.loads(contents[(seed, "round_00/batch_freeze.json")])
    selection = contents[(seed, "round_00/selection.json")]
    scope_bytes = contents[(seed, "round_01/fit_000/fit_scope.json")]
    fit_scope = json.loads(scope_bytes)
    picked_ids = set(freeze["batch_ids"])
    require(sha256(data).hexdigest() == receipt["prediction_sha256"]
            and sha256(selection).hexdigest() == freeze["selection_file_sha256"]
            and receipt["checkpoint_sha256"] == freeze["binding"]["checkpoint_sha256"] == checkpoint
            and receipt["ordered_U_ids_sha256"] == stable_hash(u_ids)
            and fit_scope["labeled_order_sha256"] == stable_hash(l_ids + freeze["batch_ids"])
            and fit_scope["unlabeled_order_sha256"] == stable_hash([sid for sid in u_ids if sid not in picked_ids])
            and not freeze["label_access"] and not freeze["mock"],
            f"seed {seed}: new PureLLM batch, ordered U or checkpoint binding mismatch")
    pred = pd.read_csv(BytesIO(data), compression="gzip", dtype={"sample_id": str})
    require(pred.sample_id.tolist() == u_ids and np.isfinite(pred[PREDICTION_FIELDS].to_numpy()).all(),
            f"seed {seed}: unexpected U order or nonfinite predictions")
    return freeze["batch_ids"], pred, {
        "prediction_sha256": receipt["prediction_sha256"],
        "freeze_sha256": sha256(contents[(seed, "round_00/batch_freeze.json")]).hexdigest(),
        "selection_sha256": freeze["selection_file_sha256"],
        "subsequent_fit_scope_sha256": sha256(scope_bytes).hexdigest(),
    }


@cache
def load_archival_tables():
    old_batches = STUDY / "behavior/accepted_batch_ids.csv"
    verify(old_batches, read_json(STUDY / "behavior/receipt.json")["artifacts_sha256"][old_batches.name])
    cohort = pd.read_csv(old_batches).query("active_labels == 333")
    committee_scores = ENSEMBLE / "pool_scores.csv"
    committee_receipt = read_json(ENSEMBLE / "receipt.json")
    verify(committee_scores, committee_receipt["artifact_sha256"][committee_scores.name])
    return (
        features(), cohort,
        pd.read_csv(STUDY / "diagnostics/frozen_batches.csv"),
        pd.read_csv(STUDY / "diagnostics/frozen_states.csv"),
        pd.read_csv(V3_REPORT / "per_round.csv").query("method == 'fixed_chemical32' and active_labels == 333"),
        pd.read_csv(committee_scores, dtype={"sample_id": str}, float_precision="round_trip"),
        {capture["seed"]: capture for capture in committee_receipt["captures"]},
    )


def load_l333(seed, frozen_root=DEFAULT_FROZEN_ROOT, stage_scores_root=DEFAULT_STAGE_SCORES_ROOT):
    data, cohort, frozen_batches, frozen_states, published_fits, committee, capture = load_archival_tables()
    state_dir = frozen_root / "rounds" / f"fixed_chemical32-{seed}" / "round_00"
    fit_path = state_dir / "fit_receipt.json"
    verify(fit_path, published_fits.query("seed == @seed").fit_receipt_sha256.item())
    fit_receipt = read_json(fit_path)
    fit = fit_receipt["fit"]
    checkpoint = fit["checkpoint_sha256"]
    state_hash = fit["checkpoint_state_hash"]
    source_rows = frozen_states.query("seed == @seed and budget == 333")
    require(len(source_rows) == 2 and set(source_rows.checkpoint_sha256) == {checkpoint}
            and set(source_rows.checkpoint_state_hash) == {state_hash}
            and fit_receipt["test_truth_access_count"] == 0 and fit_receipt["active_labels"] == 333,
            f"seed {seed}: common checkpoint differs from V4 frozen replay")
    verify(state_dir / "model/best.pt", checkpoint)
    names = ("labeled_indices.npy", "unlabeled_indices.npy", "latent.npy")
    labeled, pool, latent = [validate_np(state_dir, name, fit_receipt["files"][name]) for name in names]
    ids = data.sample_id.to_numpy()
    l_ids, u_ids = (ids[rows].tolist() for rows in (labeled, pool))
    l_hash, u_hash = stable_hash(l_ids), stable_hash(u_ids)
    require((len(labeled), len(pool), len(set(l_ids) | set(u_ids))) == (333, 2997, 3330)
            and (l_hash, u_hash) == (fit_receipt["labeled_ids_hash"], fit_receipt["pool_ids_hash"])
            and latent.shape == (3330, 128) and np.isfinite(latent).all(),
            f"seed {seed}: invalid L333 state or latent")
    scales = fit["input"]["endpoint_scales"]
    scale = np.array([scales["V1"], scales["V2"]])
    require(np.isfinite(scale).all() and np.all(scale > 0), f"seed {seed}: invalid endpoint scales")

    accepted = {}
    for run in cohort.query("seed == @seed").itertuples(index=False):
        picked = json.loads(run.ordered_ids)
        require(run.source_checkpoint_sha256 == checkpoint and stable_hash(picked) == run.ordered_ids_sha256,
                f"seed {seed}: checkpoint or selection hash mismatch in {run.method}")
        accepted["purellm_old" if run.method == "purellm_astra_a7_m2" else run.method] = picked
    accepted["purellm_new"], predictions, new_hashes = new_evidence(seed, checkpoint, l_ids, u_ids)
    batch_check = read_json(STUDY / "PURELLM_PHASE_D_BATCHES.json")["first_batches"]
    require(accepted["purellm_old"] == batch_check[str(seed)], f"seed {seed}: old PureLLM phase-D batch mismatch")
    old_hashes = old_evidence(seed, checkpoint, accepted["purellm_old"])

    frozen_methods = frozen_batches.query("source_method == 'gradient_ivr32' and budget == 333 and seed == @seed")
    frozen_methods = frozen_methods.set_index("selector", verify_integrity=True)
    for method, selector in (("facility_latent", "facility_fixed"), ("fusion_facility", "facility_alpha_0.75")):
        accepted[method] = json.loads(frozen_methods.at[selector, "selected_ids"])
    require(accepted["gradient_ivr32"] == json.loads(frozen_methods.at["current_ivr", "selected_ids"])
            == json.loads(frozen_methods.at["fixed_ivr", "selected_ids"]),
            f"seed {seed}: historical Gradient-IVR batch differs from V4 exact replay")

    def bind_v2(method):
        relative = Path("windows") / f"{method}-{seed}" / "round_00"
        record = read_json(V2_EARLY / relative / "round_receipt.json")
        require(record["fit"]["checkpoint_sha256"] == checkpoint
                and record["fit"]["checkpoint_state_hash"] == state_hash
                and record["labeled_ids_hash"] == ids_hash(l_ids) and record["pool_ids_hash"] == ids_hash(u_ids)
                and record["fit"]["input"]["endpoint_scales"] == scales and record["test_truth_access_count"] == 0,
                f"seed {seed}: V2 {method} provenance mismatch")
        return record, relative

    ivr_record, relative = bind_v2("gradient_ivr32")
    qbc_record, _ = bind_v2("qbc32")
    require(accepted["gradient_ivr32"] == ivr_record["outgoing_ids"], f"seed {seed}: Gradient-IVR ordered B32 mismatch")
    accepted["qbc32"] = qbc_record["outgoing_ids"]
    ivr_name = "acquisition_artifacts/singleton_scores.csv"
    ivr_scores = stage_scores_root / relative / ivr_name
    verify(ivr_scores, ivr_record["files"][ivr_name])
    scores = pd.read_csv(ivr_scores, dtype={"sample_id": str}, float_precision="round_trip")
    require(scores.sample_id.tolist() == u_ids and np.isfinite(scores.singleton_score).all(),
            f"seed {seed}: invalid Gradient-IVR singleton data")

    meta = capture[seed]
    member_hashes = [checkpoint, *(x["checkpoint_sha256"] for x in qbc_record["auxiliary_fits"])]
    require(meta["source_checkpoint_sha256"] == checkpoint and meta["source_checkpoint_state_hash"] == state_hash
            and meta["ordered_L_t_hash"] == l_hash and meta["ordered_U_t_hash"] == u_hash
            and meta["endpoint_scales"] == scales and meta["member_checkpoint_sha256"] == member_hashes
            and meta["test_truth_access_count"] == 0, f"seed {seed}: K3 anchor or committee membership mismatch")
    committee_scores = committee.query("seed == @seed")
    require(committee_scores.sample_id.tolist() == u_ids and np.array_equal(committee_scores.pool_position, np.arange(len(pool))),
            f"seed {seed}: K3 pool order mismatch")
    member_q50 = np.stack([
        committee_scores[[f"member_{member}_V{endpoint}_q50_standardized" for endpoint in (1, 2)]].to_numpy()
        for member in range(3)
    ])
    computed_qbc = qbc_scores(ensemble_factors(member_q50))
    require(np.allclose(computed_qbc, committee_scores.qbc, rtol=1e-12, atol=1e-14),
            f"seed {seed}: K3 QBC score replay mismatch")

    position = {sid: pos for pos, sid in enumerate(u_ids)}
    for method, batch in accepted.items():
        require(len(batch) == len(set(batch)) == 32 and set(batch).issubset(position),
                f"seed {seed}: {method} must be unique B32 inside the same U")
    positions = {method: np.array([position[sid] for sid in batch], dtype=int) for method, batch in accepted.items()}
    provenance = {
        "seed": seed, "checkpoint_sha256": checkpoint, "checkpoint_state_hash": state_hash,
        "frozen_fit_receipt_sha256": sha256_file(fit_path),
        "original_labeled_indices_file_sha256": fit_receipt["files"][names[0]],
        "original_unlabeled_indices_file_sha256": fit_receipt["files"][names[1]],
        "latent_sha256": fit_receipt["files"][names[2]], "ordered_L_sha256": l_hash, "ordered_U_sha256": u_hash,
        "endpoint_scales": scales, "committee_member_checkpoint_sha256": member_hashes,
        "committee_pool_scores_sha256": sha256_file(ENSEMBLE / "pool_scores.csv"),
        "gradient_singleton_sha256": ivr_record["files"][ivr_name],
        "old_purellm": old_hashes, "new_purellm": new_hashes,
        "ordered_batch_sha256": {method: stable_hash(batch) for method, batch in accepted.items()},
    }
    return L333State(seed, labeled, pool, ids, latent, data, scale, checkpoint, state_hash,
                     strict_pair_index(data.iloc[np.r_[labeled, pool]]),
                     positions, scores.singleton_score.to_numpy(), committee_scores.qbc.to_numpy(),
                     predictions, provenance)
