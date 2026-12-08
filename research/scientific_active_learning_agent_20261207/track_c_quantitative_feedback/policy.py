"""Deterministic H2 using marginal coverage and strict observed contrasts."""

from collections import Counter, defaultdict
from math import log, sqrt
from statistics import fmean, median

from .state import ENDPOINTS, condition_key, region_key, strict_match_groups


def _value(card, end, quantile):
    return card.get(f"pred_{end}_{quantile}_ml")


def _width(card, scales):
    widths = []
    for end in ENDPOINTS:
        low, high = (_value(card, end, quantile) for quantile in ("q10", "q90"))
        if low is not None and high is not None and high >= low:
            widths.append((high - low) / scales[end])
    return fmean(widths) if widths else 0.0


def select_batch(candidates, observed, learning_state, *, batch_size=32):
    """Greedily update diminishing coverage and conditional evidence at each slot."""
    candidates = {row["id"]: row for row in candidates}
    observed = list(observed)
    if batch_size <= 0 or len(candidates) < batch_size:
        raise ValueError("the current pool cannot supply a full legal batch")
    scales = learning_state["provenance"]["endpoint_scales_ml"]
    coverage = learning_state["coverage"]
    regions = {row["region"]: row for row in coverage["regions"]}
    recent = learning_state["prequential"]
    prior = recent["all"]["combined_normalized_mse"]
    coverage_count = Counter(map(region_key, observed))
    molecules = Counter(row["smiles"] for row in observed)
    conditions = Counter(map(condition_key, observed))
    widths = {key: _width(card, scales) for key, card in candidates.items()}
    typical_width = median(widths.values()) or 1.0
    observed_ids = {row["id"] for row in observed}
    available = set(candidates)
    row_groups = defaultdict(list)
    group_levels = defaultdict(set)
    for key, levels in strict_match_groups([*observed, *candidates.values()]).items():
        if len(levels) < 2:
            continue
        for value, rows in levels.items():
            for row in rows:
                if row["id"] in observed_ids:
                    group_levels[key].add(value)
                else:
                    row_groups[row["id"]].append((key, value))
    traits = {key: (region_key(card), card["smiles"], condition_key(card)) for key, card in candidates.items()}
    local_priority = {}
    for region, counts in regions.items():
        result = recent["by_region"].get(region)
        boost = 1.0
        if prior and result and result["support"]:
            n = result["support"]
            shrink = (n * result["combined_normalized_mse"] + 16 * prior) / (n + 16)
            boost = min(2.0, max(0.5, sqrt(shrink / prior)))
        # If fixed target features are unavailable, use the combined L/U region mass.
        mass = counts["target_mass"]
        if mass is None:
            mass = (counts["remaining"] + counts["observed"]) / (len(candidates) + len(observed))
        local_priority[region] = sqrt(mass) * boost

    def evaluate(key):
        region, molecule, setting = traits[key]
        support = coverage_count[region]
        breadth = local_priority[region] / sqrt(1 + support)
        uncertainty = (1 + min(4.0, widths[key] / typical_width)) / 2
        new_information = 1 / sqrt(1 + molecules[molecule]) + 1 / sqrt(1 + conditions[setting])
        merits = [(group, value) for group, value in row_groups[key]
                  if value not in group_levels[group] and group_levels[group]]
        contrasts = 0.0
        for group, _ in merits:
            stats = learning_state["response"][group[1]]
            errors = [value["mean_normalized_absolute_delta_error"] for value in stats["endpoints"].values()
                      if value["mean_normalized_absolute_delta_error"] is not None]
            size = stats["strict_level_pair_support"]
            evidence = fmean(errors) * size / (16 + size) if errors else 0.0
            contrasts += (1 + min(1.0, evidence)) / (1 + len(group_levels[group]))
        components = {"regional_coverage": breadth, "relative_width": uncertainty,
                      "novelty": new_information, "contrast_completion": log(1 + contrasts)}
        merit = breadth * uncertainty * (0.5 + new_information) * (1 + components["contrast_completion"])
        return merit, components

    selected = []
    audit = []
    for _ in range(batch_size):
        best, result = min(((key, evaluate(key)) for key in available), key=lambda item: (-item[1][0], item[0]))
        region, molecule, setting = traits[best]
        coverage_count[region] += 1
        molecules[molecule] += 1
        conditions[setting] += 1
        for group, value in row_groups[best]:
            group_levels[group].add(value)
        available.remove(best)
        selected.append(best)
        audit.append({"id": best, "marginal_priority": result[0], **result[1]})
    return selected, audit
