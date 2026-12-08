"""Learning-state diagnostics over authorized observations and public inputs."""

from collections import Counter, defaultdict
from decimal import Decimal, InvalidOperation
from fractions import Fraction
import hashlib
from itertools import combinations
import json
import math
from statistics import fmean, stdev

ENDPOINTS = ("V1", "V2")
AXES = ("CAS", "column_specs", "purity_raw", "density", "sample_volume",
        "loading_solvent", "loading_solvent_volume", "PE/EA", "flow")
NUMERIC_AXES = {"density", "sample_volume", "loading_solvent_volume", "flow"}
SCHEMA = "4g-quantitative-learning-state-v1"


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


def _finite(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _literal(axis, value):
    if value is None or value == "":
        return None
    try:
        if axis in NUMERIC_AXES:
            number = Decimal(str(value))
            return number if number.is_finite() else None
        if axis == "PE/EA":
            left, right = (Fraction(part.strip()) for part in str(value).split("/"))
            return right / (left + right) if min(left, right) >= 0 and left + right else None
    except (InvalidOperation, ValueError, ZeroDivisionError):
        return None
    return str(value)


def condition_key(card):
    return tuple(_literal(axis, card["conditions"].get(axis)) for axis in AXES)


def region_key(card):
    values = card.get("descriptors") or {}
    logp, tpsa = values.get("LogP"), values.get("TPSA_A2")
    polarity = f"{math.floor(logp / 2)}:{math.floor(tpsa / 40)}" if all(map(_finite, (logp, tpsa))) else "unknown"
    fraction = _literal("PE/EA", card["conditions"].get("PE/EA"))
    solvent_band = min(4, int(fraction * 5)) if fraction is not None else "unknown"
    return f"logP_TPSA={polarity}|EA_band={solvent_band}"


def _index(cards, *, public_only=False):
    result = {}
    for card in cards:
        key = card["id"]
        if not isinstance(key, str) or not key or key in result:
            raise ValueError("empty or duplicate row identity")
        if public_only and any(
            field in card for end in ENDPOINTS for field in
            (f"{end}_ml", f"true_{end}_ml", f"{end}_true_ml",
             f"premeasurement_error_{end}_ml", f"error_{end}_ml")
        ):
            raise ValueError("a label-bearing row entered a public input partition")
        result[key] = card
    return result


def _prediction(card, endpoint):
    return card.get(f"pred_{endpoint}_q50_ml", card.get(f"pred_{endpoint}_ml"))


def _recent_history(history, observed, scales, window):
    seen = set()
    batches = []
    for number, batch in enumerate(history):
        if batch["round"] != number or not batch.get("checkpoint_sha256"):
            raise ValueError("history lacks ordered checkpoint lineage")
        entries = []
        for row in batch["records"]:
            key = row.get("id", row.get("candidate_id"))
            if key not in observed or key in seen:
                raise ValueError("prequential feedback is outside current observed L or duplicated")
            seen.add(key)
            source = observed[key]
            output = {"id": key, "round": number, "region": region_key(source), "endpoints": {}}
            if source.get("acquisition_round", number) != number:
                raise ValueError("acquisition round differs from the observed card")
            for endpoint in ENDPOINTS:
                actual = row.get(f"true_{endpoint}_ml", row.get(f"{endpoint}_true_ml"))
                prediction = row.get(f"pred_{endpoint}_ml", row.get(f"{endpoint}_pred_ml"))
                if (not all(map(_finite, (actual, prediction))) or actual != source[f"{endpoint}_ml"]
                        or prediction != source.get(f"premeasurement_prediction_{endpoint}_ml", prediction)):
                    raise ValueError("feedback is not bound to the authorized observation")
                error = prediction - actual
                output["endpoints"][endpoint] = {"prediction_ml": prediction, "observed_ml": actual,
                                                  "residual_ml": error,
                                                  "normalized_squared_error": (error / scales[endpoint]) ** 2}
            entries.append(output)
        batches.append(entries)
    return batches[-window:]


def _errors(entries):
    count = len(entries)
    means = {end: fmean(row["endpoints"][end]["normalized_squared_error"] for row in entries)
             for end in ENDPOINTS} if count else {}
    return {"support": count, "rounds": sorted({row["round"] for row in entries}),
            "endpoint_normalized_mse": means,
            "combined_normalized_mse": fmean(means.values()) if means else None}


def strict_match_groups(cards):
    """Index complete, exactly matched settings; absent axes cannot qualify a contrast."""
    groups = defaultdict(lambda: defaultdict(list))
    for card in cards:
        values = condition_key(card)
        if None in values:
            continue
        for index, axis in enumerate(AXES):
            groups[(card["smiles"], axis, values[:index] + values[index + 1:])][values[index]].append(card)
    return groups


def _responses(observed, current_predictions, scales):
    groups = strict_match_groups(observed.values())
    support = defaultdict(list)
    for (_, axis, _), levels in groups.items():
        for low, high in combinations(sorted(levels), 2):
            left, right = levels[low], levels[high]
            result = {"low_ids": sorted(row["id"] for row in left),
                      "high_ids": sorted(row["id"] for row in right),
                      "low_level": str(low), "high_level": str(high), "endpoints": {}}
            for end in ENDPOINTS:
                left_pred = [current_predictions.get(row["id"], {}).get(end) for row in left]
                right_pred = [current_predictions.get(row["id"], {}).get(end) for row in right]
                measured = fmean(row[f"{end}_ml"] for row in right) - fmean(row[f"{end}_ml"] for row in left)
                predicted = fmean(right_pred) - fmean(left_pred) if all(map(_finite, left_pred + right_pred)) else None
                result["endpoints"][end] = {"measured_delta_ml": measured, "predicted_delta_ml": predicted,
                    "normalized_delta_abs_error": abs(predicted - measured) / scales[end] if predicted is not None else None,
                    "direction_agrees": predicted * measured > 0 if predicted not in (0, None) and measured else None}
            support[axis].append(result)
    response = {}
    for axis in AXES:
        pairs = support[axis]
        stats = {}
        for end in ENDPOINTS:
            errors = [pair["endpoints"][end]["normalized_delta_abs_error"] for pair in pairs
                      if pair["endpoints"][end]["normalized_delta_abs_error"] is not None]
            direction = Counter(pair["endpoints"][end]["direction_agrees"] for pair in pairs)
            stats[end] = {"predicted_support": len(errors), "mean_normalized_absolute_delta_error": fmean(errors) if errors else None,
                          "direction_agree": direction[True], "direction_disagree": direction[False]}
        relevant = [pair for pair in pairs if pair["endpoints"]["V1"]["predicted_delta_ml"] is not None
                    and pair["endpoints"]["V2"]["predicted_delta_ml"] is not None]
        relevant.sort(key=lambda pair: (-fmean(one["normalized_delta_abs_error"] for one in pair["endpoints"].values()),
                                        pair["low_ids"], pair["high_ids"]))
        response[axis] = {"strict_level_pair_support": len(pairs), "endpoints": stats,
                          "largest_observed_discrepancies": relevant[:3],
                          "observed_examples": sorted(pairs, key=lambda pair: (pair["low_ids"], pair["high_ids"]))[:2],
                          "status": "observed_only" if pairs else "not_identified"}
    return response


def _coverage(candidates, observed, target, geometry):
    l_regions, u_regions, t_regions = (Counter(map(region_key, partition.values()))
                                      for partition in (observed, candidates, target))
    l_molecules = {row["smiles"] for row in observed.values()}
    l_settings = {condition_key(row) for row in observed.values()}
    denom = len(target)
    rows = [{"region": key, "observed": l_regions[key], "remaining": u_regions[key],
             "target_mass": t_regions[key] / denom if denom else None} for key in sorted(l_regions.keys() | u_regions.keys() | t_regions.keys())]
    rows.sort(key=lambda row: (-(row["target_mass"] or 0) / (1 + row["observed"]), row["region"]))
    latent = None
    if geometry is not None:
        distance = geometry["nearest_observed_distance"]
        if not set(distance) <= target.keys() or any(not _finite(value) or value < 0 for value in distance.values()):
            raise ValueError("latent distances do not bind the label-free target reference")
        latent = {"reference_support": len(distance), "reference_total": denom,
                  "mean_nearest_observed_distance": fmean(distance.values()) if distance else None}
    return {"labeled_count": len(observed), "remaining_count": len(candidates), "target_count": denom,
            "observed_molecule_count": len(l_molecules),
            "remaining_new_molecule_rows": sum(row["smiles"] not in l_molecules for row in candidates.values()),
            "remaining_novel_condition_rows": sum(condition_key(row) not in l_settings for row in candidates.values()),
            "target_mass_in_observed_regions": sum(t_regions[key] for key in l_regions) / denom if denom else None,
            "regions": rows, "latent": latent}


def _scores(scores, candidates, checkpoint):
    result = {}
    for name, payload in (scores or {}).items():
        if name not in {"current_u_gradient_ivr", "training_aware", "response_contrast"}:
            raise ValueError("unknown numerical diagnostic")
        status = payload["status"]
        if status not in {"diagnostic_only", "qualified", "held"} or payload["checkpoint"] != checkpoint:
            raise ValueError("numerical diagnostic does not bind the state")
        if status == "qualified" and not payload.get("qualification_sha256"):
            raise ValueError("numeric ranking needs an auditable qualification")
        values = payload.get("candidate_values", {})
        if not values.keys() <= candidates.keys() or any(not _finite(value) for value in values.values()):
            raise ValueError("invalid numeric candidate diagnostic")
        gain = payload.get("batch_gain")
        if gain is not None and not _finite(gain):
            raise ValueError("batch gain must be finite")
        result[name] = {"status": status, "qualification_sha256": payload.get("qualification_sha256"),
                        "candidate_support": len(values), "batch_gain": gain,
                        "top_candidates": sorted(values.items(), key=lambda pair: (-pair[1], pair[0]))[:32]
                        if status == "qualified" else []}
    return result


def build_learning_state(candidates, observed, history, endpoint_scales, *, checkpoint,
                         current_predictions=None, target_rows=None, geometry=None,
                         qualified_scores=None, recent_window=3):
    """Compute fixed feedback from the exact online partition and pre-query receipts."""
    if not checkpoint or recent_window < 1 or any(
        not _finite(endpoint_scales.get(end)) or endpoint_scales[end] <= 0 for end in ENDPOINTS
    ):
        raise ValueError("missing checkpoint, valid window, or fixed two-endpoint scales")
    u, l = _index(candidates, public_only=True), _index(observed)
    if u.keys() & l.keys():
        raise ValueError("observed and candidate roles overlap")
    target = _index(target_rows, public_only=True) if target_rows is not None else {}
    current = current_predictions or {}
    if not current.keys() <= l.keys():
        raise ValueError("current response predictions must map to authorized observations")
    batches = _recent_history(history, l, endpoint_scales, recent_window)
    entries = [record for batch in batches for record in batch]
    by_region = defaultdict(list)
    for entry in entries:
        by_region[entry["region"]].append(entry)
    batch_summary = [_errors(batch) for batch in batches]
    values = [row["combined_normalized_mse"] for row in batch_summary if row["support"]]
    report = {
        "schema": SCHEMA, "coverage": _coverage(u, l, target, geometry),
        "prequential": {"scope": "adaptive_acquisitions_only", "window_rounds": recent_window,
                        "all": _errors(entries), "by_region": {key: _errors(rows) for key, rows in sorted(by_region.items())},
                        "by_round": batch_summary, "between_round_sd": stdev(values) if len(values) > 1 else None,
                        "latest_batch": batches[-1] if batches else [],
                        "oldest_to_latest_change": values[-1] - values[0] if len(values) > 1 else None},
        "response": _responses(l, current, endpoint_scales),
        "acquisition": _scores(qualified_scores, u, checkpoint),
        "provenance": {"checkpoint": checkpoint, "endpoint_scales_ml": dict(endpoint_scales),
                       "observed_membership_sha256": digest(sorted(l)), "candidate_membership_sha256": digest(sorted(u)),
                       "target_membership_sha256": digest(sorted(target)),
                       "feedback_checkpoint_sequence": [batch["checkpoint_sha256"] for batch in history],
                       "validation_labels_used": 0, "test_labels_used": 0, "unselected_labels_used": 0},
    }
    return {**report, "state_sha256": digest(report)}
