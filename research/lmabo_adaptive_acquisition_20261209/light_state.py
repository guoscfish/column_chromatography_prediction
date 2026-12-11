"""Summarize admitted fit artifacts and previously revealed acquisition batches."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from hashlib import sha256
import json
from math import ceil, isfinite
import re
from statistics import median
from typing import Mapping, Sequence


SCHEMA = "lmabo-light-v1"
L0, BATCH, TARGET = 333, 32, 1485
SEEDS = (157, 887, 2357, 6101, 12203)
CONDITIONS = ("PE/EA", "Density g/ml", "V/ul", "loading solvent", "Volume of loading solvent/ul")
RESPONSE_AXES = ("EA_fraction", "V/ul", "Volume of loading solvent/ul")
ENDPOINTS = ("V1", "V2")
STRATEGIES = ("S", "N")


def canonical(value):
    # Match the acquisition runner's stable_hash for ordered row ID lists.
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def digest(value):
    return sha256(canonical(value).encode()).hexdigest()


def require_hash(value):
    if not isinstance(value, str) or re.fullmatch(r"[0-9a-f]{64}", value) is None:
        raise ValueError("expected a lowercase SHA-256")


def number(value):
    if type(value) not in (int, float) or not isfinite(value):
        raise ValueError("expected a finite number")
    return value


def count(value):
    if type(value) is not int or value < 0:
        raise ValueError("expected a nonnegative count")
    return value


def ordered_unique(ids):
    values = list(ids)
    if any(type(value) is not str or not value for value in values) or len(set(values)) != len(values):
        raise ValueError("row IDs must be unique nonempty strings")
    return values


@dataclass(frozen=True)
class Binding:
    seed: int
    budget: int
    checkpoint_sha256: str
    ordered_l_sha256: str
    ordered_u_sha256: str
    training_contract_sha256: str
    environment_sha256: str
    partition_sha256: str
    endpoint_scale: tuple[float, float]

    def __post_init__(self):
        if (type(self.seed) is not int or self.seed not in SEEDS or type(self.budget) is not int
                or not L0 <= self.budget <= TARGET or (self.budget - L0) % BATCH):
            raise ValueError("state is outside the frozen cohort or budget grid")
        for value in (self.checkpoint_sha256, self.ordered_l_sha256, self.ordered_u_sha256,
                      self.training_contract_sha256, self.environment_sha256, self.partition_sha256):
            require_hash(value)
        if len(self.endpoint_scale) != len(ENDPOINTS) or any(number(v) <= 0 for v in self.endpoint_scale):
            raise ValueError("two positive L333 endpoint scales are required")
        object.__setattr__(self, "endpoint_scale", tuple(self.endpoint_scale))


@dataclass(frozen=True)
class PublicRow:
    molecule: str
    conditions: tuple[float | str, ...]


@dataclass(frozen=True)
class Prediction:
    q50: tuple[float, float]
    q10: tuple[float, float] | None = None
    q90: tuple[float, float] | None = None


@dataclass(frozen=True)
class PriorBatch:
    """Selection and reveal data already checked by the authoritative receipt loader."""

    resulting_budget: int
    strategy: str
    checkpoint_sha256: str
    selection_sha256: str
    reveal_sha256: str
    pre_query: Mapping[str, tuple[float, float]]
    measured: Mapping[str, tuple[float, float]]


@dataclass(frozen=True)
class GeometrySummary:
    """Aggregates from a pre-existing, qualified, current-state representation."""

    binding: Binding
    source_sha256: str
    chemical_distance_p90: float | None = None
    latent_distance_p90: float | None = None
    gradient_bank_sha256: str | None = None
    gradient_norm_median: float | None = None
    gradient_effective_rank: float | None = None


@dataclass(frozen=True)
class ScienceSummary:
    """Counts from an admitted M2 and strict-pair evidence export for this state."""

    binding: Binding
    source_sha256: str
    supported: int
    contradicted: int
    pending: int
    observed_strict_pairs: tuple[int, int, int]
    available_strict_pairs: tuple[int, int, int]
    median_abs_predicted_response_ml: tuple[tuple[float, float] | None, ...]


@dataclass(frozen=True)
class TransitionQualification:
    """Receipt reference supplied by the live switch admission layer."""

    binding: Binding
    receipt_sha256: str


@dataclass(frozen=True)
class LightState:
    binding: Binding
    experiment_lane: str
    features_json: str
    provenance_sha256: str

    @property
    def features(self):
        return json.loads(self.features_json)

    @property
    def state_sha256(self):
        return digest({"schema": SCHEMA, "binding": asdict(self.binding), "lane": self.experiment_lane,
                       "features": self.features, "provenance_sha256": self.provenance_sha256})


def _distribution(values):
    if not values:
        return None
    values = sorted(values)
    return {"median": median(values), "p90": values[ceil(0.9 * len(values)) - 1]}


def _two(values):
    if len(values) != 2:
        raise ValueError("expected V1 and V2")
    return tuple(number(value) for value in values)


def _coverage(rows, labeled, pool):
    molecules = {rows[row_id].molecule for row_id in labeled}
    if any(not row.molecule or len(row.conditions) != len(CONDITIONS) for row in rows.values()):
        raise ValueError("public rows must have molecule and recorded condition fields")
    if any(not (type(value) is str and value or type(value) in (int, float) and isfinite(value))
           for row in rows.values() for value in row.conditions):
        raise ValueError("invalid recorded condition")
    conditions = {rows[row_id].conditions for row_id in labeled}
    return {"labeled_molecules": len(molecules), "labeled_condition_tuples": len(conditions),
            "pool_fraction_seen_molecule": sum(rows[row_id].molecule in molecules for row_id in pool) / len(pool),
            "pool_fraction_seen_conditions": sum(rows[row_id].conditions in conditions for row_id in pool) / len(pool)}


def _predictions(pool, predictions, scales):
    if set(predictions) != set(pool):
        raise ValueError("predictions must cover exactly current U")
    q50 = [[], []]
    spans = [[], []]
    for row_id in pool:
        row = predictions[row_id]
        centers = _two(row.q50)
        if (row.q10 is None) != (row.q90 is None):
            raise ValueError("q10 and q90 must be present together")
        for index, center in enumerate(centers):
            q50[index].append(center / scales[index])
        if row.q10 is not None:
            for index, (lo, center, hi) in enumerate(zip(_two(row.q10), centers, _two(row.q90), strict=True)):
                if not lo <= center <= hi:
                    raise ValueError("crossing prediction quantiles")
                spans[index].append((hi - lo) / scales[index])
    if len(spans[0]) not in (0, len(pool)):
        raise ValueError("prediction span coverage is partial")
    return {endpoint: {"q50_over_l333_scale": _distribution(q50[i]),
                       "upper_decile_q50": median(sorted(q50[i])[-ceil(0.1 * len(pool)):]),
                       "predicted_span_over_l333_scale": _distribution(spans[i])}
            for i, endpoint in enumerate(ENDPOINTS)}


def _feedback(batches, binding, labeled, history):
    totals = []
    end = binding.budget - BATCH * (len(batches) - 1)
    for batch in batches:
        ids = labeled[end - BATCH:end]
        if (batch.resulting_budget != end or batch.strategy != history[(end - L0) // BATCH - 1]
                or list(batch.pre_query) != ids or list(batch.measured) != ids):
            raise ValueError("feedback must match a consecutive revealed ordered-L suffix")
        for value in (batch.checkpoint_sha256, batch.selection_sha256, batch.reveal_sha256):
            require_hash(value)
        predictions = [_two(batch.pre_query[row_id]) for row_id in ids]
        measured = [_two(batch.measured[row_id]) for row_id in ids]
        endpoints = {}
        for i, endpoint in enumerate(ENDPOINTS):
            errors = [(prediction[i] - actual[i]) / binding.endpoint_scale[i]
                      for prediction, actual in zip(predictions, measured, strict=True)]
            tail_errors = [error for prediction, error in zip(predictions, errors, strict=True)
                           if prediction[i] / binding.endpoint_scale[i] >= 1]
            endpoints[endpoint] = {"median_signed": median(errors),
                                   "median_absolute": median(map(abs, errors)),
                                   "positive_fraction": sum(value > 0 for value in errors) / BATCH,
                                   "large_absolute_fraction": sum(abs(value) >= 1 for value in errors) / BATCH,
                                   "high_pre_query_prediction": {"count": len(tail_errors),
                                       "median_absolute": median(map(abs, tail_errors)) if tail_errors else None}}
        totals.append({"budget": end, "strategy": batch.strategy, "endpoints": endpoints})
        end += BATCH
    return totals


def _qualified_summaries(binding, geometry, science):
    for summary in (geometry, science):
        if summary is not None:
            if summary.binding != binding:
                raise ValueError("summary belongs to another checkpoint or ordered L/U")
            require_hash(summary.source_sha256)
    g, s = None, None
    if geometry is not None:
        gradient = (geometry.gradient_norm_median, geometry.gradient_effective_rank)
        if geometry.gradient_bank_sha256 is not None:
            require_hash(geometry.gradient_bank_sha256)
            if any(value is None for value in gradient):
                raise ValueError("admitted bank needs both gradient statistics")
        elif any(value is not None for value in gradient):
            raise ValueError("gradient statistics require an admitted bank hash")
        stats = (geometry.chemical_distance_p90, geometry.latent_distance_p90, *gradient)
        if any(value is not None and number(value) < 0 for value in stats):
            raise ValueError("negative geometry statistic")
        g = dict(zip(("chemical_distance_p90", "latent_distance_p90", "gradient_norm_median",
                      "gradient_effective_rank"), stats, strict=True))
        g["gradient_bank_qualification"] = "current-state admitted" if geometry.gradient_bank_sha256 else "unavailable"
    if science is not None:
        axis_stats = (science.observed_strict_pairs, science.available_strict_pairs,
                      science.median_abs_predicted_response_ml)
        if any(len(values) != len(RESPONSE_AXES) for values in axis_stats):
            raise ValueError("expected three distinct strict condition axes")
        s = {"supported": count(science.supported), "contradicted": count(science.contradicted),
             "pending": count(science.pending), "strict_pairs": {}}
        for axis, observed, available, response in zip(RESPONSE_AXES, *axis_stats, strict=True):
            if response is not None and (any(value < 0 for value in _two(response)) or not available):
                raise ValueError("predicted response requires available pairs and must be nonnegative")
            s["strict_pairs"][axis] = {"observed": count(observed), "available": count(available),
                                       "median_abs_predicted_response_ml": dict(zip(ENDPOINTS, response)) if response else None}
    return g, s


def build_light_state(binding, *, labeled_ids, pool_ids, roles, public_rows, predictions,
                      strategy_history=(), prior_batches: Sequence[PriorBatch] = (),
                      geometry=None, science=None, scientific_qualification=None, experiment_lane="mock",
                      planned_budget=TARGET):
    """Build from exact allowed-role inputs; never open a label store or evaluation artifact."""
    if experiment_lane not in ("mock", "historical-development", "prospective"):
        raise ValueError("unknown experiment lane")
    labeled, pool = ordered_unique(labeled_ids), ordered_unique(pool_ids)
    allowed = {row_id for row_id, role in roles.items() if role in ("l0", "u0")}
    initial = {row_id for row_id, role in roles.items() if role == "l0"}
    if any(role not in ("l0", "u0", "validation", "test") for role in roles.values()):
        raise ValueError("unknown partition role")
    role_counts = {role: sum(value == role for value in roles.values()) for role in ("u0", "validation", "test")}
    if experiment_lane == "prospective" and role_counts != {"u0": 2997, "validation": 416, "test": 417}:
        raise ValueError("prospective state requires the complete frozen partition roles")
    if (len(labeled) != binding.budget or len(initial) != L0 or set(labeled[:L0]) != initial
            or set(labeled) & set(pool) or set(labeled + pool) != allowed or set(public_rows) != allowed):
        raise ValueError("support or public metadata includes an unauthorized role or wrong budget")
    if (digest(labeled) != binding.ordered_l_sha256 or digest(pool) != binding.ordered_u_sha256
            or digest(dict(roles)) != binding.partition_sha256):
        raise ValueError("partition or ordered support drift")
    if (type(planned_budget) is not int or not binding.budget < planned_budget <= TARGET
            or (planned_budget - L0) % BATCH or len(pool) < planned_budget - binding.budget):
        raise ValueError("no complete B32 plan remains")
    history = tuple(strategy_history)
    if (len(history) != (binding.budget - L0) // BATCH or any(value not in STRATEGIES for value in history)
            or len(prior_batches) > min(len(history), 3)):
        raise ValueError("invalid strategy history or feedback window")
    if scientific_qualification is not None:
        if scientific_qualification.binding != binding:
            raise ValueError("scientific switch qualification belongs to another state")
        require_hash(scientific_qualification.receipt_sha256)
    eligible = not history or "N" not in history or scientific_qualification is not None
    g, s = _qualified_summaries(binding, geometry, science)
    features = {"budget": {"current": binding.budget, "target": planned_budget,
                           "remaining_rounds": (planned_budget - binding.budget) // BATCH, "batch_size": BATCH},
                "support": {"labeled": len(labeled), "unlabeled": len(pool),
                            **_coverage(public_rows, labeled, pool)},
                "policy_history": {"S_rounds": history.count("S"), "N_rounds": history.count("N"),
                                   "latest": history[-1] if history else None, "scientific_eligible": eligible},
                "model": {"endpoint": _predictions(pool, predictions, binding.endpoint_scale), "geometry": g},
                "scientific": s,
                "feedback": {"recent": _feedback(prior_batches, binding, labeled, history),
                             "scope": "selected acquisition rows only"}}
    provenance = {"role_map": binding.partition_sha256,
                  "predictions": digest({row_id: asdict(predictions[row_id]) for row_id in pool}),
                  "public_metadata": digest({row_id: asdict(public_rows[row_id]) for row_id in labeled + pool}),
                  "observed_feedback": [(batch.selection_sha256, batch.reveal_sha256, batch.checkpoint_sha256,
                                         digest(batch.pre_query), digest(batch.measured)) for batch in prior_batches],
                  "history": history, "scientific_qualification": asdict(scientific_qualification)
                  if scientific_qualification else None,
                  "geometry": asdict(geometry) if geometry else None, "science": asdict(science) if science else None}
    return LightState(binding, experiment_lane, canonical(features), digest(provenance))
