"""Resume the V5 committee and representation arms under their qualified device."""
from __future__ import annotations

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from src.qgeognn_al.active_learning_v2 import sequential_runner as seq
from src.qgeognn_al.active_learning_v2.protocol import ids_hash, stable_hash
from src.qgeognn_al.artifacts import sha256_file
from src.qgeognn_al.training.predictor import atomic_json

from ..numerical_al_v2_20261127 import run_cuda as cuda
from ..numerical_al_v2_20261127.states import PREREG
from ..numerical_al_v3_long_horizon_20261129 import admission, phase_integrity, run_v3 as v3
from ..numerical_al_v4_method_improvement_20261202 import run_v4 as v4

from .ensemble import COMMITTEE_SIZES, capture_committee, select_committee
from .representation_fusion import ARMS as FUSION_ARMS, select_fusion_arm

HERE = Path(__file__).resolve().parent
SEEDS = (157, 887, 2357, 6101, 12203)
COMMITTEES = {f"{method}_k{k}": (method, k) for method in ("hybrid", "ensemble_ivr") for k in COMMITTEE_SIZES}
PHASES = {
    "hybrid": ("common", 0, 21, ("hybrid_k5", "hybrid_k10")),
    "ensemble_early": ("common", 0, 6, tuple(f"ensemble_ivr_k{k}" for k in COMMITTEE_SIZES)),
    "ensemble_middle": ("random", 15, 18, tuple(f"ensemble_ivr_k{k}" for k in COMMITTEE_SIZES)),
    "fusion_core": ("common", 0, 21, ("fusion_coreset_075", "fusion_coreset_050")),
    "fusion_fl": ("common", 0, 6, ("fusion_facility_075", "latent_facility")),
}


class NewTrajectory(v4.PairedTrajectory):
    """Production Row evaluation and select→freeze→reveal lifecycle are inherited."""

    def acquisition(self, fit):
        started = perf_counter()
        root = self.directory
        artifact = root / "acquisition_artifacts"
        seal, choices = artifact / "contract.json", artifact / "selected_next_batch.csv"
        if seal.is_file():
            contract = seq._json(seal)
            v3.verify_files(root, contract["files"])
            selection = pd.read_csv(choices, dtype={"sample_id": str}).sample_id.tolist()
            return selection, contract, seq._json(artifact / "auxiliary_fits.json")
        if artifact.exists():
            v3.seal_attempt(artifact, self.root / "attempts" / root.name, "partial_V5_acquisition")
        artifact.mkdir()
        latent = phase_integrity.checked_array(root, fit, "latent")
        aux = []
        if self.method in COMMITTEES:
            kind, k = COMMITTEES[self.method]
            committee = capture_committee(
                self.context, round_index=self.round, labeled=self.labeled, pool=self.pool, truth=self.truth,
                main_checkpoint=self.checkpoint(), main_fit=fit["fit"], member_count=k,
                cache_root=Path(self.options["committee_cache"]), device_binding=self.options["qualified_device"],
            )
            aux = committee["member_receipts"][1:]
            np.save(artifact / "member_predictions.npy", committee["pool_predictions"], allow_pickle=False)
            np.save(artifact / "validation_member_predictions.npy", committee["validation_predictions"], allow_pickle=False)
            atomic_json(artifact / "committee_state.json", committee["state"])
            result = select_committee(
                kind, committee["pool_predictions"],
                [self.context.preprocessing["target_scales"][e] for e in ("V1", "V2")],
                latent=latent, labeled_count=len(self.labeled),
            )
            positions, scores, trace = result["selected_candidate_positions"], result["initial_scores"], result["trace"]
            audit = {**result["audit"], "committee_state_sha256": committee["state_sha256"],
                     "new_auxiliary_fits": sum(not row["reused"] for row in aux),
                     "new_auxiliary_training_seconds": sum(row["training_seconds"] for row in aux if not row["reused"])}
        else:
            result = select_fusion_arm(self.method, self.context.data, latent, self.labeled, self.pool)
            positions, scores, trace, audit = (result.selected_pool_positions, result.initial_scores,
                                                result.trace, result.audit)
        picked = self.context.ids(self.pool[positions])
        if not np.array_equal(v3.b32_positions(picked, self.context.ids(self.pool)), positions):
            raise ValueError("V5 ordered selection does not map back to the admitted pool")
        pd.DataFrame({"selection_order": np.arange(len(picked)), "pool_position": positions,
                      "canonical_index": self.pool[positions], "sample_id": picked}).to_csv(choices, index=False)
        pd.DataFrame({"sample_id": self.context.ids(self.pool), "singleton_score": scores}).to_csv(
            artifact / "singleton_scores.csv", index=False)
        if trace is not None:
            atomic_json(artifact / "score_trace.json", trace)
        atomic_json(artifact / "auxiliary_fits.json", aux)
        contract = {
            "method": self.method, "outer_seed": self.seed, "source_round": self.round,
            "source_checkpoint_sha256": fit["fit"]["checkpoint_sha256"],
            "source_checkpoint_state_hash": fit["fit"]["checkpoint_state_hash"],
            "ordered_labeled_ids_hash": stable_hash(self.context.ids(self.labeled)),
            "ordered_pool_ids_hash": stable_hash(self.context.ids(self.pool)),
            "ordered_reference_ids_hash": stable_hash(self.context.ids(self.pool)),
            "selected_ids_ordered_hash": stable_hash(picked), "audit": audit,
            "elapsed_seconds": perf_counter() - started, "files": v3.files_under(root, artifact),
        }
        seq._write_json_once(seal, contract)
        return picked, contract, aux

    def verify_selection(self, record, source_digest):
        auxiliary = record["auxiliary_fits"]
        super().verify_selection({**record, "auxiliary_fits": []}, source_digest)
        if self.method not in COMMITTEES:
            if auxiliary:
                raise ValueError("Representation arms cannot fit committee members")
            return
        _, k = COMMITTEES[self.method]
        if [row["member"] for row in auxiliary] != list(range(1, k)):
            raise ValueError("Auxiliary receipt prefix differs from the frozen committee K")
        artifact = self.directory / "acquisition_artifacts"
        binding = record["acquisition_contract"]["audit"]["committee_state_sha256"]
        if stable_hash(seq._json(artifact / "committee_state.json")) != binding:
            raise ValueError("Committee state differs from saved acquisition")
        cache = Path(self.options["committee_cache"]) / binding
        expected = ids_hash(self.context.ids(self.labeled))
        for row in auxiliary:
            member = cache / f"member_{row['member']:02d}"
            if (row["state_sha256"] != binding or row["train_ids_hash"] != expected
                    or row["test_truth_access_count"] or sha256_file(member / "receipt.json") != row["member_receipt_sha256"]
                    or sha256_file(member / "fit/best.pt") != row["checkpoint_sha256"]):
                raise ValueError("Committee member not bound to this trajectory")

    def reveal_next(self, selection):
        super().reveal_next(selection)
        self.auxiliary_fits -= sum(row["reused"] for row in selection["auxiliary_fits"])


def audit_args(args):
    phase = PHASES[args.phase]
    methods = tuple(args.methods) if args.methods else phase[3]
    valid = set(phase[3])
    if args.phase == "hybrid":
        valid.add("hybrid_k3")
    if args.phase == "fusion_core":
        valid.add("latent_coreset")
    if args.phase == "fusion_fl":
        valid.update(("fusion_coreset_075", "fusion_coreset_050"))
    if not methods or len(methods) != len(set(methods)) or not set(methods) <= valid:
        raise ValueError("Requested methods differ from the selected frozen V5 phase")
    if len(args.seeds) != len(set(args.seeds)) or not set(args.seeds) <= set(SEEDS):
        raise ValueError("Seeds must belong to the five fixed Row splits")
    archive_paths = (args.anchor_root.resolve(), args.stage_a.resolve(), args.v3.resolve())
    output = args.output.resolve()
    if any(path.is_relative_to(output) or output.is_relative_to(path) for path in archive_paths):
        raise ValueError("V5 output must be independent from all archives")
    cache = args.committee_cache.resolve() if args.committee_cache else output / "nested_committee_cache"
    if output.is_relative_to(cache) or any(cache.is_relative_to(path) or path.is_relative_to(cache) for path in archive_paths):
        raise ValueError("Committee cache must be separate from archives and cannot contain the run output")
    return phase, methods


def run(args, hardware):
    (origin, declared_first, last, _), methods = audit_args(args)
    first = declared_first
    # Preserve the actual executed starting/terminal budget in source and cohort contracts.
    root = args.output / args.phase
    root.mkdir(parents=True, exist_ok=True)
    cache = args.committee_cache.resolve() if args.committee_cache else (args.output / "nested_committee_cache").resolve()
    stage = seq._json(args.stage_a / "queue_contract.json")
    v3.verify_frozen_config(stage)
    identity = {
        "phase": args.phase, "origin": origin, "start": 333 + first * 32, "terminal": 333 + last * 32,
        "methods": list(methods), "seeds": list(args.seeds), "qualified_device": hardware,
        "committee_cache": str(cache),
        "stage_a_queue_sha256": sha256_file(args.stage_a / "queue_contract.json"),
        "source_sha256": {name: sha256_file(HERE / name) for name in (
            "run_ensemble_fusion.py", "ensemble.py", "representation_fusion.py")},
        "test_truth_access_count": 0,
    }
    contract = root / "contract.json"
    seq._write_json_once(contract, identity)
    states = {}
    for seed in args.seeds:
        context = seq.SequentialSeedContext(seed, admission.formal_partition(seed), args.output / "contexts" / str(seed), PREREG)
        admitted = v4.admit_origin(args, context, origin, first, stage)
        for method in methods:
            options = {"committee_cache": str(cache),
                       "qualified_device": hardware}
            state = NewTrajectory(method, context, root / "rounds" / f"{method}-{seed}", args.anchor_root,
                                  admitted, first, options)
            state.restore(last)
            states[method, seed] = state
    total = (last - first) * len(states)
    for step in range(first, last):
        for (method, seed), state in states.items():
            if state.round > step:
                continue
            atomic_json(root / "status.json", {"active": [method, seed, state.round], "planned_main_fits": total,
                                               "progress": [item.progress() for item in states.values()]})
            state.step()
            print(f"V5 {args.phase} {method}/{seed} L{len(state.labeled)} sealed", flush=True)
    if any(s.round != last for s in states.values()) or sum(s.main_fits for s in states.values()) != total:
        raise RuntimeError("Continuous comparison finished with fit-count or round inconsistencies")
    atomic_json(root / "status.json", {"active": None, "planned_main_fits": total,
                                      "progress": [item.progress() for item in states.values()]})
    seq._write_json_once(root / "complete.json", {
        "contract_sha256": sha256_file(contract), "completed_main_fits": total,
        "auxiliary_created_fits": sum(state.auxiliary_fits for state in states.values()),
        "terminal_fit_sha256": {f"{method}-{seed}": sha256_file(state.directory / "fit_receipt.json")
                                for (method, seed), state in states.items()},
        "test_truth_access_count": 0,
    })


def main():
    from .runtime import add_device_arguments, qualified_device

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=PHASES, required=True)
    for option in ("output", "v3", "stage-a", "anchor-root"):
        parser.add_argument(f"--{option}", type=Path, required=True)
    parser.add_argument("--committee-cache", type=Path, help="Existing state-bound cache on the same qualified GPU")
    parser.add_argument("--methods", nargs="+", choices=(*COMMITTEES, *FUSION_ARMS))
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    add_device_arguments(parser)
    args = parser.parse_args()
    audit_args(args)
    with qualified_device(args) as hardware:
        run(args, hardware)


if __name__ == "__main__":
    main()
