"""Read-only numerical tools for the adaptive 4g active-learning policy."""

from collections import Counter, defaultdict
from copy import deepcopy
import math
from time import perf_counter

from studies.active_learning.pure_llm_v3_20261124.pure_llm_v3.baseline_protocol import compare_evidence
from studies.active_learning.pure_llm_v3_20261124.pure_llm_v3.context_builder import CONDITIONS
from studies.active_learning.pure_llm_v3_20261124.pure_llm_v3.metadata_view import CONDITION_AXES
from studies.active_learning.pure_llm_v3_20261124.pure_llm_v3.records import digest

TARGETS = ("V1", "V2")
POLICY = "A1-adaptive-scientific-v1"
BATCH_SIZE = 32
MAX_TOOL_CALLS = 4
TOOL_BUDGET = 8
TOOLS = {
    "inspect_learning_state": (0, {}, "Current L/U and authorized learning-state summary"),
    "analyze_prequential_errors": (1, {}, "Acquisition-time errors, support and selection limitations"),
    "find_scientific_contrasts": (1, {"ids": "visible_row_ids", "axis": "axis", "limit": "limit"},
                                  "Same molecule and one exact recorded condition axis"),
    "analyze_model_response": (2, {"ids": "visible_row_ids", "axis": "axis", "limit": "limit"},
                               "Strict pair differences, with measured deltas only for O/O"),
    "compute_gradient_ivr": (5, {"ids": "candidate_ids"}, "Current-U batch and conditional IVR proxy gains"),
    "compute_training_aware_acquisition": (5, {"ids": "candidate_ids"},
                                          "Training-aware acquisition after independent qualification"),
    "analyze_coverage": (2, {"ids": "candidate_ids"}, "Chemical, experiment-condition and latent coverage"),
    "evaluate_joint_batch": (3, {"ids": "candidate_ids", "with_ivr": "boolean"},
                             "Complementarity, redundancy, coverage and optional joint proxy gain"),
    "inspect_hypothesis_evidence": (1, {"hypothesis_id": "text"}, "Registered support and contradictions"),
    "inspect_tool_reliability": (1, {}, "Frozen qualifications and observed limitations"),
    "search_candidate_region": (1, {"smiles": "text", "conditions": "conditions",
                                    "predicted_ml": "prediction_range", "limit": "limit"},
                                "Search full current U by exact molecule/conditions or predicted interval"),
}
IVR_QUALIFICATION = {
    "status": "qualified_as_variance_proxy",
    "scope": "Current-U, endpoint-scaled two-output QGeoGNN gradient posterior",
    "limitation": "Historical same-state analysis found 40 discordant and 34 concordant "
                  "pairwise comparisons with real retraining. A gain is variance reduction in the proxy.",
    "reference": "research/model_misspecification_scientific_al_20261207/FINAL_DECISION.md",
}
TRAINING_AWARE_UNAVAILABLE = {
    "status": "unavailable",
    "scope": "Requires independent Track A qualification before online use.",
}


def _project(cards, observed):
    """Project scientific cards before processing. No database or oracle is accepted."""
    result = {}
    prediction_fields = {f"pred_{t}_{q}_ml" for t in TARGETS for q in ("q10", "q50", "q90")}
    measure_fields = {f"{t}_ml" for t in TARGETS}
    premeasurement = {f"premeasurement_{k}_{t}_ml" for t in TARGETS for k in ("prediction", "error")}
    support_fields = {"acquisition_round", "record_kind"}
    for identity, row in cards.items():
        if row["id"] != identity or not identity.startswith("O-" if observed else "C-"):
            raise ValueError("scientific card and authorized role differ")
        if not observed and (measure_fields | premeasurement | support_fields).intersection(row):
            raise ValueError("a candidate card has observed-data fields")
        selected = (measure_fields | premeasurement | support_fields if observed else
                    prediction_fields | {f"pred_{t}_ml" for t in TARGETS})
        result[identity] = {"id": identity, "smiles": row["smiles"], "molecule_id": row["molecule_id"],
                            "conditions": {key: row["conditions"][key] for key in CONDITIONS
                                           if key in row["conditions"]},
                            **{key: row[key] for key in selected if key in row}}
    return result


def _counts(values):
    return [{"name": name, "count": count} for name, count in Counter(values).most_common(8)]


class Toolset:
    def __init__(self, context, learning_state, hypotheses, *, ivr=None, geometry=None,
                 observed_predictions=None, training_aware=None, qualifications=None):
        self.candidates = _project(context.candidates, False)
        self.observed = _project(context.observed, True)
        if self.candidates.keys() & self.observed.keys():
            raise ValueError("candidate and observed roles overlap")
        self.catalog = {**self.candidates, **self.observed}
        self.state = deepcopy(learning_state)
        provenance = dict(self.state.get("provenance", {}))
        expected = {"checkpoint": context.checkpoint,
                    "observed_membership_sha256": digest(sorted(self.observed)),
                    "candidate_membership_sha256": digest(sorted(self.candidates)),
                    "validation_labels_used": 0, "test_labels_used": 0, "unselected_labels_used": 0}
        if (any(provenance.get(key) != value for key, value in expected.items()) or
                self.state.get("state_sha256") != digest({k: v for k, v in self.state.items() if k != "state_sha256"})):
            raise ValueError("learning diagnostics do not bind the current checkpoint and authorized membership")
        self.hypotheses = deepcopy(hypotheses)
        self.ivr = ivr
        self.geometry = geometry
        self.observed_predictions = observed_predictions
        self.training_aware = training_aware
        supplied = qualifications or {}
        if training_aware and supplied.get("compute_training_aware_acquisition", {}).get("status") != "qualified":
            raise ValueError("online training-aware acquisition requires an explicit qualification")
        self.qualifications = {
            "compute_gradient_ivr": IVR_QUALIFICATION if ivr else {"status": "unavailable"},
            "compute_training_aware_acquisition": supplied.get(
                "compute_training_aware_acquisition", TRAINING_AWARE_UNAVAILABLE
            ),
        }
        self.source = digest({
            "policy": POLICY, "seed": context.seed, "round": context.round,
            "checkpoint": context.checkpoint, "L": list(self.observed), "U": list(self.candidates),
            "public_state": self.state["state_sha256"], "qualifications": self.qualifications,
            "hypotheses": self.hypotheses,
        })
        self.molecules = defaultdict(list)
        for row in (*self.observed.values(), *self.candidates.values()):
            self.molecules[row["molecule_id"]].append(row["id"])

    def _params(self, name, args):
        if name not in TOOLS or not isinstance(args, dict) or args.keys() - TOOLS[name][1].keys():
            raise ValueError(f"unknown tool or parameters: {name}")
        for key, value in args.items():
            kind = TOOLS[name][1][key]
            if kind in ("candidate_ids", "visible_row_ids"):
                allowed = self.candidates if kind == "candidate_ids" else self.catalog
                if (not isinstance(value, list) or not 0 < len(value) <= BATCH_SIZE
                        or any(type(i) is not str or i not in allowed for i in value)
                        or len(set(value)) != len(value)):
                    partition = "candidate aliases" if kind == "candidate_ids" else "authorized O/U aliases"
                    raise ValueError(f"tool IDs must be distinct current {partition}")
            elif kind == "axis" and value not in CONDITION_AXES:
                raise ValueError("unknown recorded physical axis")
            elif kind == "limit" and (type(value) is not int or not 1 <= value <= 24):
                raise ValueError("limit outside 1..24")
            elif kind == "text" and (type(value) is not str or not 0 < len(value) <= 256):
                raise ValueError("tool text outside allowed bounds")
            elif kind == "boolean" and type(value) is not bool:
                raise ValueError("expected a boolean")
            elif kind == "conditions" and (
                not isinstance(value, dict) or value.keys() - set(CONDITIONS) or
                any(type(v) not in (str, float, int) or (type(v) is float and not math.isfinite(v))
                    for v in value.values())
            ):
                raise ValueError("condition search uses exact public scalars")
            elif kind == "prediction_range" and (
                not isinstance(value, dict) or value.keys() - set(TARGETS) or
                any(not isinstance(r, list) or len(r) != 2
                    or not all(type(x) in (float, int) and math.isfinite(x) for x in r) or r[0] > r[1]
                    for r in value.values())
            ):
                raise ValueError("prediction range requires finite [low, high] in mL")
        if name == "evaluate_joint_batch" and len(args.get("ids", [])) != BATCH_SIZE:
            raise ValueError("joint-batch evaluation requires exactly B32")
        if name == "inspect_hypothesis_evidence" and args.get("hypothesis_id") not in self.hypotheses:
            raise ValueError("unknown current hypothesis")
        return TOOLS[name][0] + 5 * (name == "evaluate_joint_batch" and args.get("with_ivr", False))

    def validate_calls(self, calls):
        if not isinstance(calls, list) or len(calls) > MAX_TOOL_CALLS:
            raise ValueError(f"at most {MAX_TOOL_CALLS} optional calls")
        units = 0
        seen = set()
        for call in calls:
            if (not isinstance(call, dict) or set(call) != {"tool_name", "arguments", "purpose"}
                    or not isinstance(call["tool_name"], str) or not isinstance(call["purpose"], str)
                    or not call["purpose"].strip() or len(call["purpose"]) > 500):
                raise ValueError("each tool call needs a supported name, arguments and scientific purpose")
            units += self._params(call["tool_name"], call["arguments"])
            identity = digest([call["tool_name"], call["arguments"]])
            if identity in seen:
                raise ValueError("duplicate tool call")
            seen.add(identity)
        if units > TOOL_BUDGET:
            raise ValueError(f"requested {units} of {TOOL_BUDGET} available tool units")
        return units

    def _result(self, name, args):
        if name == "inspect_learning_state":
            return self.state, len(self.catalog), [], "mixed_typed_learning_state"
        if name == "analyze_prequential_errors":
            summary = self.state["prequential"]
            return summary, sum("acquisition_round" in row for row in self.observed.values()), [], "observed_prequential"
        if name in ("find_scientific_contrasts", "analyze_model_response"):
            return self._contrasts(args, response=name == "analyze_model_response")
        if name == "search_candidate_region":
            return self._search(args)
        if name == "analyze_coverage":
            ids = args.get("ids", [])
            result = {"coverage": self.state["coverage"],
                      "selected_molecules": _counts(self.candidates[i]["molecule_id"] for i in ids)}
            if self.geometry:
                result["distance_to_labeled_or_proposed"] = self.geometry(ids)
            return result, len(self.candidates), ids, "label_free_geometry"
        if name == "evaluate_joint_batch":
            ids = args["ids"]
            counts = Counter(self.candidates[i]["molecule_id"] for i in ids)
            strict, _, _, _ = self._contrasts({"ids": ids, "limit": 24}, response=False, restrict=True)
            result = {"unique_molecules": len(counts), "molecules_with_multiple_rows": sum(n > 1 for n in counts.values()),
                      "strict_links": strict, "coverage": self.geometry(ids) if self.geometry else None}
            if args.get("with_ivr"):
                result["gradient_ivr"] = self.ivr(ids) if self.ivr else {"status": "unavailable"}
            return result, len(ids), ids, "label_free_geometry_and_proxy"
        if name == "inspect_hypothesis_evidence":
            hypothesis = self.hypotheses[args["hypothesis_id"]]
            refs = [identity for key in ("supporting_observed_ids", "contradicting_observed_ids")
                    for identity in hypothesis.get(key, []) if identity in self.observed]
            return {"hypothesis": hypothesis, "observations": [self.observed[i] for i in refs]}, len(refs), refs, "hypothesis_and_observations"
        if name == "inspect_tool_reliability":
            return self.qualifications, len(self.qualifications), [], "frozen_qualifications"
        callback = self.ivr if name == "compute_gradient_ivr" else self.training_aware
        ids = args.get("ids", [])
        if callback is None:
            return {"status": "unavailable", "qualification": self.qualifications[name]}, 0, [], "unavailable"
        result = callback(ids)
        refs = list(dict.fromkeys([*ids, *result.get("batch_candidate_ids", [])]))
        if not set(refs) <= self.candidates.keys():
            raise RuntimeError("acquisition callback returned a row outside current U")
        return result, len(self.candidates), refs, "proxy_variance_reduction"

    def _contrasts(self, args, *, response, restrict=False):
        selected = args.get("ids")
        scope = selected or (list(self.observed) + list(self.candidates) if response else list(self.catalog))
        ids_allowed = set(selected or self.candidates)
        axis, limit = args.get("axis"), args.get("limit", 12)
        current_anchors = self.observed_predictions() if response and self.observed_predictions else {}
        pairs, seen, matches = [], set(), 0
        for key in scope:
            card = self.catalog[key]
            for other in self.molecules[card["molecule_id"]]:
                identity = tuple(sorted((key, other)))
                if key == other or identity in seen or (restrict and other not in ids_allowed and other not in self.observed):
                    continue
                seen.add(identity)
                peer = self.catalog[other]
                other_seen = other in self.observed
                evidence = compare_evidence(card, peer, observed=other_seen)
                changed = evidence["changed_recorded_axes"]
                if evidence["missing_recorded_axes"] or len(changed) != 1 or axis and changed != [axis]:
                    continue
                matches += 1
                if len(pairs) >= limit:
                    continue
                item = {"ids": [key, other], "axis": changed[0],
                        "values": evidence["changed_recorded_values"][changed[0]],
                        "model_axes_changed": evidence["changed_model_axes"],
                        "roles": ["observed" if i in self.observed else "candidate" for i in (key, other)]}
                if response:
                    item["current_q50_delta_ml"] = {}
                    for target in TARGETS:
                        left = self._point_prediction(key, target, current_anchors)
                        right = self._point_prediction(other, target, current_anchors)
                        if left is not None and right is not None:
                            item["current_q50_delta_ml"][target] = right - left
                    if key in self.observed and other_seen:
                        item["observed_delta_ml"] = {t: peer[f"{t}_ml"] - card[f"{t}_ml"] for t in TARGETS}
                        item["prediction_minus_observed_delta_ml"] = {
                            t: value - item["observed_delta_ml"][t] for t, value in item["current_q50_delta_ml"].items()
                        }
                pairs.append(item)
        refs = list(dict.fromkeys(i for pair in pairs for i in pair["ids"]))
        return {"pairs": pairs, "matches": matches, "truncated": matches > len(pairs)}, matches, refs, "strict_pair_comparison"

    def _point_prediction(self, identity, target, current_anchors):
        if identity in self.observed:
            return current_anchors.get(identity, {}).get(target)
        return self.candidates[identity].get(f"pred_{target}_q50_ml")

    def _search(self, args):
        conditions = args.get("conditions", {})
        predicted = args.get("predicted_ml", {})
        output = []
        for key, row in self.candidates.items():
            if (args.get("smiles") not in (None, row["smiles"])
                    or any(row["conditions"].get(axis) != value for axis, value in conditions.items())
                    or any(not low <= row[f"pred_{t}_q50_ml"] <= high for t, (low, high) in predicted.items())):
                continue
            output.append(key)
        exposed = output[:args.get("limit", 12)]
        return {"hits": len(output), "rows": [self.candidates[i] for i in exposed]}, len(output), exposed, "candidate_features_and_predictions"

    def execute(self, name, args):
        units = self._params(name, args)
        started = perf_counter()
        result, count, references, kind = self._result(name, args)
        elapsed = perf_counter() - started
        envelope = {"tool_name": name, "tool_version": POLICY, "source_state_hash": self.source,
                    "input_scope": {"roles": ["authorized_O", "public_U"], "arguments": args},
                    "result": result, "evidence_ids": references, "support_count": count,
                    "reliability_status": self.qualifications.get(name, {}).get("status", "descriptive"),
                    "evidence_kind": kind,
                    "assumptions": ["Current checkpoint and ordered authorized L/U bind this result."],
                    "limitations": ["Selected observations are not an unbiased target sample.",
                                    "Proxy values do not predict exact refit gains."],
                    "compute_cost": {"tool_units": units, "wall_seconds": elapsed}}
        envelope["receipt_id"] = "T-" + digest({k: v for k, v in envelope.items() if k != "compute_cost"})[:16]
        return envelope
