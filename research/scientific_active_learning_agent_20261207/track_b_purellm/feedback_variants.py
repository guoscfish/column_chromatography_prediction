"""Build isolated, same-state feedback ablations for an offline mechanism study."""

from dataclasses import replace
import json
from random import Random
import re
from statistics import mean

from studies.active_learning.pure_llm_v3_20261124.pure_llm_v3.records import digest, dumps


CONDITIONS = ("full", "no_history_explanation", "factual_matched_summary", "actual_regions", "shuffled_regions")
WORDS = re.compile(r"\S+")


def _summary(stage, original):
    # The only content about an experiment comes from that exact visible observation.
    count = len(WORDS.findall(original))
    if count == 0:
        return ""
    cited = list(dict.fromkeys(re.findall(r"\bO-[0-9]{1,12}\b", original)))
    ids = [alias for alias in cited if alias in stage.context.observed]
    if not ids:
        ids = [row["observed_id"] for row in stage.packet["memory"]["latest_feedback"]]
    if not ids:
        raise ValueError("a historical summary needs latest-batch observations")
    terms = ["Observed", "rows:"]
    for alias in ids:
        row = stage.context.observed[alias]
        fact = (f"{alias}: measured V1 {row['V1_ml']:.3f} mL and V2 {row['V2_ml']:.3f} mL "
                f"at PE/EA {row['conditions']['PE/EA']}.")
        if len(terms) + len(fact.split()) <= count:
            terms.extend(fact.split())
    # Complete the matched-length representation with already visible qualifiers and IDs.
    terms.extend(ids[:max(0, count - len(terms))])
    while len(terms) < count:
        terms.extend(("See", "measured", "values", "above.")[:count - len(terms)])
    return " ".join(terms[:count])


def _permute_regions(regions, seed):
    if not isinstance(regions, dict) or len(regions) < 2 or any(not isinstance(name, str) for name in regions):
        raise ValueError("a regional ablation needs at least two registered region keys")
    order = sorted(regions)
    Random(seed).shuffle(order)
    return {key: regions[order[(i + 1) % len(order)]] for i, key in enumerate(order)}


def observed_region_feedback(stage):
    """Group latest observed prequential errors by the public EA ratio bins."""
    groups = {}
    for outcome in stage.packet["memory"]["latest_feedback"]:
        row = stage.context.observed[outcome["observed_id"]]
        fraction = float(row["conditions"]["EA_fraction"])
        region = "[0,0.1)" if fraction < 0.1 else "[0.1,0.5)" if fraction < 0.5 else "[0.5,1]"
        groups.setdefault(region, []).append(outcome)
    return {
        region: {"observed_n": len(outcomes),
                 **{f"{end}_prequential_mae_ml": mean(abs(row[f"premeasurement_error_{end}_ml"]) for row in outcomes)
                    for end in ("V1", "V2")}}
        for region, outcomes in sorted(groups.items())
    }


def offline_variant(stage, condition, *, regions=None, permutation_seed=None):
    """Return an offline-only message pair and identity; do not publish a formal outbox job."""
    if condition not in CONDITIONS or stage.context.round == 0:
        raise ValueError("choose a registered control with a completed observation round")
    if ((condition in {"actual_regions", "shuffled_regions"}) != (regions is not None)
            or (condition == "shuffled_regions") != (permutation_seed is not None)):
        raise ValueError("regional controls need diagnostics; the offline shuffle also needs a frozen seed")
    packet = json.loads(stage.messages[1]["content"])
    memory = packet["memory"]
    original = memory["previous_feedback_interpretation"]
    if condition == "no_history_explanation":
        memory["previous_feedback_interpretation"] = ""
    elif condition == "factual_matched_summary":
        memory["previous_feedback_interpretation"] = _summary(stage, original)
    elif condition in {"actual_regions", "shuffled_regions"}:
        diagnostics = regions if condition == "actual_regions" else _permute_regions(regions, permutation_seed)
        packet["offline_regional_diagnostic"] = {
            "group_axis": "ethyl acetate volume fraction",
            "scope": "latest batch measured outcomes and their saved preselection predictions",
            "regions": {name: diagnostics[name] for name in sorted(diagnostics)},
        }
    messages = list(stage.messages)
    if condition != "full":
        messages[1] = {"role": "user", "content": dumps(packet)}
    binding = {
        **stage.binding,
        "base_messages_sha256": digest(messages),
        "wire_packet_sha256": digest(packet),
        "feedback_condition": condition,
        "feedback_original_sha256": digest(original),
        "feedback_word_count": len(WORDS.findall(memory["previous_feedback_interpretation"])),
        "offline_permutation_seed": permutation_seed,
        "offline_only": True,
    }
    return replace(stage, messages=messages, binding=binding)
