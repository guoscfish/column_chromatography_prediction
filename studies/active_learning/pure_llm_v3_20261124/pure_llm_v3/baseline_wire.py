"""Fixed-order display for the A7 baseline's complete scientific state."""
from copy import deepcopy
import math

from studies.active_learning.pure_llm_v3_a7_gpu_20261124.a7_gpu.compact_payload import _raw_numeric, round_view

from .context_builder import CONDITIONS, DESCRIPTORS, REAGENT_FIELDS, decode_context
from .memory_manager import MEASUREMENT_FIELDS, PREDICTION_FIELDS, PREMEASUREMENT_FIELDS, TARGETS
from .records import dumps


WIRE_SCHEMA = "a7_baseline_grouped_v1"
DISPLAY_PRECISION = 3
ROLES = ("observed", "candidates")
CONDITION_ORDER = (
    "PE/EA", "density", "sample_volume", "loading_solvent", "loading_solvent_volume",
    "flow", "reagent_index", "column_specs",
)
CONDITION_UNITS = {
    "PE/EA": "recorded petroleum ether / ethyl acetate volume ratio",
    "density": "g/mL", "sample_volume": "uL", "loading_solvent_volume": "uL",
    "flow": "mL/min", "EA_fraction": "volume fraction", "reagent_index": "zero-based index",
}
_NUMERIC_CONDITION_FIELDS = {"density", "sample_volume", "loading_solvent_volume", "flow"}
DESCRIPTOR_COLUMNS = tuple(sorted(DESCRIPTORS))
DESCRIPTOR_UNITS = {"HBA": "count", "HBD": "count", "LogP": "dimensionless",
                    "MW_g_mol": "g/mol", "TPSA_A2": "angstrom^2"}
_SIGNALS = ("condition_novelty", "molecule_novelty", "max_similarity_to_observed", "loading_amount_mg")
_WIDTHS = tuple(f"{target}_quantile_width_ml" for target in TARGETS)
_ROLE_COLUMNS = {
    "observed": ("id", "conditions", *MEASUREMENT_FIELDS, "historical_abs_error_ml", *_SIGNALS),
    "candidates": ("id", "conditions", *PREDICTION_FIELDS, *_WIDTHS, *_SIGNALS),
}
_ML_COLUMNS = {*PREDICTION_FIELDS, *_WIDTHS,
               *(name for name in MEASUREMENT_FIELDS if name.endswith("_ml")), "historical_abs_error_ml"}
COLUMN_UNITS = {**{name: "mL" for name in sorted(_ML_COLUMNS)}, "loading_amount_mg": "mg"}
_MEMORY_FIELDS = ("mode", "latest_feedback", "previous_feedback_interpretation", "hypotheses", "archived_hypotheses")
_FEEDBACK_FIELDS = {"observed_id", *MEASUREMENT_FIELDS}
_PACKET_METADATA = ("seed", "round", "selection_count", "candidate_count", "observed_count")
_SOURCE_KEYS = {*_PACKET_METADATA, "layout", "compression", "condition_columns", "reagent_columns",
                "reagents", "table_columns", "molecules", "memory"}
_EXPECTED_CONDITIONS = (set(CONDITIONS) - set(REAGENT_FIELDS)) | {"reagent_index"}
_ROLE_COUNTS = {"observed": "observed_count", "candidates": "candidate_count"}


def _record_from_observation(observed_id, observed):
    row = observed.get(observed_id)
    if row is None or not set(MEASUREMENT_FIELDS) <= row.keys():
        raise ValueError("latest feedback requires a complete, matching observed row")
    return {"observed_id": observed_id, **{name: row[name] for name in MEASUREMENT_FIELDS}}


def _compact_feedback(memory, observed):
    if set(memory) != set(_MEMORY_FIELDS) or memory.get("mode") != "M2":
        raise ValueError("baseline wire requires the complete M2 prompt view")
    ids = []
    for entry in memory["latest_feedback"]:
        if set(entry) != _FEEDBACK_FIELDS:
            raise ValueError("unexpected latest feedback fields")
        observed_id = entry["observed_id"]
        if dumps(entry, sort_keys=True) != dumps(_record_from_observation(observed_id, observed), sort_keys=True):
            raise ValueError("latest feedback differs from the exact observed values")
        ids.append(observed_id)
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate latest feedback observation")
    packed = {"mode": "M2", "latest_feedback_ids": ids,
              **{field: deepcopy(memory[field]) for field in _MEMORY_FIELDS[2:]}}
    hypotheses = packed["hypotheses"]
    if all(isinstance(item.get("current_claim"), str) and item.get("original_claim") == item["current_claim"]
           for item in hypotheses):
        for item in hypotheses:
            item.pop("original_claim")
    else:
        packed["original_claim_fields_as_supplied"] = True
    return packed


def _check_scales(scales):
    if (not isinstance(scales, dict) or set(scales) != set(TARGETS)
            or any(type(value) not in (float, int) or not math.isfinite(value) or value <= 0
                   for value in scales.values())):
        raise ValueError("baseline wire requires finite positive L333 endpoint scales for V1 and V2")


def _canonical_source_columns(condition_constants, round_number):
    source_conditions = [name for name in CONDITIONS if name not in REAGENT_FIELDS and name not in condition_constants]
    source_conditions.append("reagent_index")
    source_tables = {role: ["id", "conditions", *sorted(_ROLE_COLUMNS[role][2:])] for role in ROLES}
    if round_number == 0:
        source_tables["observed"] = ["id", "conditions", *sorted(("V1_ml", "V2_ml", "record_kind", *_SIGNALS))]
    return {"condition_columns": source_conditions, "table_columns": source_tables}


def baseline_display_packet(packet):
    """Apply the historical 3-decimal view, retaining exact newest-batch M2 values."""
    displayed = round_view(packet, DISPLAY_PRECISION, preserve_crossings=True)
    latest_ids = {entry["observed_id"] for entry in packet["memory"]["latest_feedback"]}
    if not latest_ids:
        return displayed
    columns = packet["table_columns"]["observed"]
    identity = columns.index("id")
    copied_positions = [index for index, name in enumerate(columns) if name in PREMEASUREMENT_FIELDS]
    for molecule_id, group in packet["molecules"].items():
        for original, row in zip(group["observed"], displayed["molecules"][molecule_id]["observed"], strict=True):
            if original[identity] in latest_ids:
                for position in copied_positions:
                    row[position] = original[position]
    return displayed


def _numeric_condition_strings(packet):
    source_columns = packet["condition_columns"]
    source_positions = {role: packet["table_columns"][role].index("conditions") for role in ROLES}
    conditions = [row[source_positions[role]] for group in packet["molecules"].values()
                  for role in ROLES for row in group[role]]
    return [name for index, name in enumerate(source_columns) if name in _NUMERIC_CONDITION_FIELDS
            and all(isinstance(values[index], str) for values in conditions)]


def pack_baseline_packet(packet, *, scales):
    """Project the authoritative layout-B packet, then encode the complete display losslessly."""
    _check_scales(scales)
    condition_constants = packet.get("condition_constants", {})
    if (set(packet) - {"condition_constants"} != _SOURCE_KEYS
            or packet["layout"] != "B" or packet["compression"] != "lossless"
            or tuple(packet["reagent_columns"]) != REAGENT_FIELDS
            or (set(packet["condition_columns"]) | set(condition_constants)) != _EXPECTED_CONDITIONS):
        raise ValueError("baseline wire requires the full-metadata lossless grouped A7 packet")
    packet = baseline_display_packet(packet)
    decoded = decode_context(packet)
    if any(len(decoded[role]) != packet[_ROLE_COUNTS[role]] for role in ROLES):
        raise ValueError("baseline wire row counts differ from the authoritative packet")

    source_conditions = packet["condition_columns"]
    condition_columns = [name for name in CONDITION_ORDER if name in source_conditions]
    numeric_strings = _numeric_condition_strings(packet)
    scales = {target: scales[target] for target in TARGETS}
    ea_fractions = {}
    molecules = {}
    for molecule_id, group in sorted(packet["molecules"].items()):
        packed_group = {"smiles": group["smiles"],
                        "descriptors": [group["descriptors"][name] for name in DESCRIPTOR_COLUMNS]}
        for role in ROLES:
            rows = []
            for values in group[role]:
                row = dict(zip(packet["table_columns"][role], values, strict=True))
                conditions = dict(zip(source_conditions, row["conditions"], strict=True))
                ratio, fraction = conditions["PE/EA"], conditions["EA_fraction"]
                if dumps(ea_fractions.setdefault(ratio, fraction)) != dumps(fraction):
                    raise ValueError("recorded EA fraction differs for the same ratio")
                row["conditions"] = [_raw_numeric(conditions[name]) if name in numeric_strings else conditions[name]
                                     for name in condition_columns]
                rows.append([row.get(name) for name in _ROLE_COLUMNS[role]])
            packed_group[role] = rows
        molecules[molecule_id] = packed_group

    packed = {
        "wire_schema": WIRE_SCHEMA,
        "feature_precision": DISPLAY_PRECISION,
        "crossing_guard": True,
        **{name: packet[name] for name in _PACKET_METADATA},
        "initial_L333_scales_ml": scales,
        "condition_columns": condition_columns,
        "condition_units": dict(CONDITION_UNITS),
        "numeric_condition_strings": numeric_strings,
        **({"condition_constants": deepcopy(condition_constants)} if "condition_constants" in packet else {}),
        "ea_fraction_by_ratio": dict(sorted(ea_fractions.items())),
        "reagent_columns": list(REAGENT_FIELDS),
        "reagents": deepcopy(packet["reagents"]),
        "descriptor_columns": list(DESCRIPTOR_COLUMNS),
        "descriptor_units": dict(DESCRIPTOR_UNITS),
        "table_columns": {role: list(_ROLE_COLUMNS[role]) for role in ROLES},
        "column_units": dict(COLUMN_UNITS),
        "molecules": molecules,
        "memory": _compact_feedback(packet["memory"], decoded["observed"]),
    }
    canonical = _canonical_source_columns(condition_constants, packet["round"])
    overrides = {name: deepcopy(packet[name]) for name, value in canonical.items() if packet[name] != value}
    if overrides:
        packed["source_schema_overrides"] = overrides
    if dumps(unpack_baseline_packet(packed), sort_keys=True) != dumps(packet, sort_keys=True):
        raise ValueError("baseline wire does not reconstruct the exact display packet")
    return packed


def unpack_baseline_packet(packed):
    """Reconstruct the displayed layout-B packet, including the exact M2 feedback."""
    if packed.get("wire_schema") != WIRE_SCHEMA or packed["table_columns"] != {
        role: list(_ROLE_COLUMNS[role]) for role in ROLES
    }:
        raise ValueError("unexpected baseline wire schema")
    source_columns = _canonical_source_columns(packed.get("condition_constants", {}), packed["round"])
    overrides = packed.get("source_schema_overrides", {})
    if overrides.keys() - source_columns.keys():
        raise ValueError("unexpected baseline reconstruction fields")
    source_columns.update(deepcopy(overrides))
    packet = {
        **{name: packed[name] for name in _PACKET_METADATA},
        "layout": "B", "compression": "lossless",
        **source_columns,
        **({"condition_constants": deepcopy(packed["condition_constants"])} if "condition_constants" in packed else {}),
        "reagent_columns": list(packed["reagent_columns"]),
        "reagents": deepcopy(packed["reagents"]),
        "molecules": {},
    }
    observed = {}
    for molecule_id, group in packed["molecules"].items():
        expanded_group = {"smiles": group["smiles"],
                          "descriptors": dict(zip(DESCRIPTOR_COLUMNS, group["descriptors"], strict=True))}
        for role in ROLES:
            rows = []
            for values in group[role]:
                row = dict(zip(_ROLE_COLUMNS[role], values, strict=True))
                if role == "observed":
                    observed[row["id"]] = {name: value for name, value in row.items() if value is not None}
                conditions = dict(zip(packed["condition_columns"], row["conditions"], strict=True))
                for name in packed["numeric_condition_strings"]:
                    conditions[name] = str(conditions[name])
                conditions["EA_fraction"] = packed["ea_fraction_by_ratio"][conditions["PE/EA"]]
                row["conditions"] = [conditions[name] for name in packet["condition_columns"]]
                rows.append([row[name] for name in packet["table_columns"][role]])
            expanded_group[role] = rows
        packet["molecules"][molecule_id] = expanded_group

    memory = packed["memory"]
    packet["memory"] = {
        "mode": memory["mode"],
        "latest_feedback": [_record_from_observation(observed_id, observed) for observed_id in memory["latest_feedback_ids"]],
        **{field: deepcopy(memory[field]) for field in _MEMORY_FIELDS[2:]},
    }
    if not memory.get("original_claim_fields_as_supplied", False):
        for item in packet["memory"]["hypotheses"]:
            item["original_claim"] = item["current_claim"]
    return packet
