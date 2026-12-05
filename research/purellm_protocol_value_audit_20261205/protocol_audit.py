"""Read-only protocol and memory audit of recorded L333–493 rounds."""
import argparse
from collections import Counter, defaultdict
import csv
import gzip
from hashlib import sha256
import io
import json
from pathlib import Path
import re
import subprocess
import tarfile

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
OLD = "1dbbdee0a732fad48156d957805c6b8a115bc575"
NEW = "61a5da334eeebca4c5e112c3b06321f558894a6c"
OLD_PATH = "reports/purellm_a7_final_20261130"
NEW_PATH = "reports/purellm_a7_baseline_rerun_20261202"
SEEDS = (157, 887, 2357, 6101, 12203)
ROLES = ("observed", "candidates")


def git(rev, path):
    return subprocess.check_output(["git", "show", f"{rev}:{path}"], cwd=ROOT)


def hash_bytes(value):
    return sha256(value).hexdigest()


def digest(value):
    return hash_bytes(json.dumps(value, sort_keys=True, ensure_ascii=True, allow_nan=False,
                                 separators=(",", ":")).encode())


def json_lines(raw):
    return [json.loads(line) for line in raw.splitlines() if line.strip()]


def write_table(name, rows):
    columns = list(dict.fromkeys(key for row in rows for key in row))
    with (OUT / name).open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: json.dumps(v, sort_keys=True, ensure_ascii=False)
                             if isinstance(v, (list, dict)) else v for k, v in row.items()})


def old_job(root, attempt):
    source = attempt["source_provenance"]["job"]
    data = (root / source["source"]).read_bytes()
    assert hash_bytes(data) == source["file_sha256"], source["source"]
    req = json.loads(data)["request"]
    assert req["payload_sha256"] == digest(req["payload"]) == attempt["payload_sha256"]
    assert req["request_id"] == attempt["request_id"]
    return req["payload"]


def observed_alias(candidate_id):
    assert candidate_id.startswith("C-")
    return "O-" + candidate_id[2:]


def display_rows(packet, role):
    cols = packet["table_columns"][role]
    group_cols = packet.get("group_columns", {}).get(role, [])
    constants = packet.get("row_constants", {}).get(role, {})
    for mid, group in packet["molecules"].items():
        for row in group[role]:
            entry = dict(zip(cols, row))
            entry.update(constants)
            entry.update(zip(group_cols, group.get(role + "_group", [])))
            conditions = dict(zip(packet["condition_columns"], entry["conditions"]))
            conditions.update(packet["condition_constants"])
            reagent_fields = packet["reagent_columns"]
            reagent = packet["reagents"][conditions.pop("reagent_index")]
            conditions.update(zip(reagent_fields, reagent))
            for field in packet.get("numeric_condition_strings", []):
                if conditions[field] is not None:
                    conditions[field] = float(conditions[field])
            entry["conditions"] = conditions
            entry["mid"] = mid
            if "loading_amount_mg" in packet.get("derived", {}).get(role, ()):
                entry["loading_amount_mg"] = None if any(
                    conditions[x] is None for x in ("density", "sample_volume")
                ) else round(float(conditions["density"]) * float(conditions["sample_volume"]), 3)
            yield entry


def feedback_display(packet):
    m = packet["memory"]
    if "latest_feedback_ids" in m:
        displayed = {r["id"]: r for r in display_rows(packet, "observed")}
        return [(oid, displayed[oid]) for oid in m["latest_feedback_ids"]]
    return [(item["observed_id"], item) for item in m["latest_feedback"]]


def count_note_evidence(reply):
    return sum(len(note["evidence"]) for note in reply.get("notes", []) if "evidence" in note)


def flag(choices, feedback_anchors, current_hyps):
    refs = [ref for choice in choices for ref in choice["references"]]
    return {
        "reference_count": len(refs),
        "relation_counts": dict(Counter(ref["relationship"] for ref in refs)),
        "last_feedback_reference_count": sum(ref["reference_id"] in feedback_anchors for ref in refs),
        "last_feedback_choices": sum(any(ref["reference_id"] in feedback_anchors for ref in ch["references"])
                                     for ch in choices),
        "last_feedback_observed_ids_referenced": sorted({ref["reference_id"] for ref in refs} & feedback_anchors),
        "hypothesis_linked_choices": sum(bool(ch["hypothesis_id"]) for ch in choices),
        "history_hypothesis_links": sum(ch["hypothesis_id"] in current_hyps for ch in choices),
        "nonempty_choice_purposes": sum(ch["reason"] != "No per-candidate purpose supplied."
                                        and bool(ch["reason"]) for ch in choices),
    }


def old_raw_reply(attempt):
    response = attempt["bridge_result"].get("raw_response") or {}
    text = [response["output"][i]["content"][j]["text"]
            for i, j in attempt.get("assistant_output_text_locations", [])]
    s = "\n".join(text).strip()
    if s.startswith("```"):
        s = s.split("\n", 1)[1].rsplit("```", 1)[0]
    try:
        return json.loads(s)
    except ValueError:
        return {}


def old_intervention_audit():
    path = "reports/PURELLM_A7_EXTERNAL_INTERVENTION_AUDIT_20261130.md"
    rows = {}
    for line in git(NEW, path).decode().splitlines():
        entries = [part.strip() for part in line.strip("|").split("|")]
        if len(entries) != 7 or not re.fullmatch(r"0[0-4]", entries[0]) or not entries[1].isdigit():
            continue
        for seed, cell in zip(SEEDS, entries[2:]):
            rows[seed, int(entries[0])] = cell
    assert len(rows) == 25
    return rows


def messages(payload):
    return payload["input"][0]["content"], json.loads(payload["input"][1]["content"])


def history_id_set(memory):
    return {x["persistent_hypothesis_id"]
            for field in ("hypotheses", "archived_hypotheses") for x in memory[field]}


def version_map(memory):
    return {x["persistent_hypothesis_id"]: x["version"]
            for field in ("hypotheses", "archived_hypotheses") for x in memory[field]}


def verify_feedback(displayed, previous_choices, feedback, prior_interpretation, m):
    alias_map = {observed_alias(ch["candidate_id"]): record["candidate_id"]
                 for ch, record in zip(previous_choices, feedback)}
    records = {r["candidate_id"]: r for r in feedback}
    assert len(displayed) == len(alias_map) == len(records)
    assert {oid for oid, _ in displayed} == set(alias_map)
    assert m["previous_feedback_interpretation"] == prior_interpretation
    fields = {"premeasurement_prediction_V1_ml": "pred_V1_ml",
              "premeasurement_prediction_V2_ml": "pred_V2_ml",
              "premeasurement_error_V1_ml": "error_V1_ml",
              "premeasurement_error_V2_ml": "error_V2_ml",
              "V1_ml": "true_V1_ml", "V2_ml": "true_V2_ml"}
    offsets = [(field, abs(row[field] - records[alias_map[oid]][source]))
               for oid, row in displayed for field, source in fields.items()]
    return max((e for _, e in offsets), default=0), sorted({field for field, e in offsets if e})


def error_targeting(packet, displayed, choices, scales):
    if not displayed:
        return {}
    observed = {r["id"]: r for r in display_rows(packet, "observed")}
    score = lambda row: max(abs(row[f"premeasurement_error_{t}_ml"]) / scales[t] for t in ("V1", "V2"))
    sorted_feedback = sorted(displayed, key=lambda item: (-score(item[1]), item[0]))
    high = {observed[oid]["mid"] for oid, _ in sorted_feedback[:8]}
    prior = {observed[oid]["mid"] for oid, _ in displayed}
    rows = packet["candidate_count"]
    pool_high = sum(c["mid"] in high for c in display_rows(packet, "candidates"))
    count = sum(c["molecule_id"] in high for c in choices)
    return {
        "latest_max_normalized_error": score(sorted_feedback[0][1]),
        "latest_error_top8_molecules": sorted(high),
        "eligible_on_latest_error_top8_molecules": pool_high,
        "selected_on_latest_error_top8_molecules": count,
        "selected_on_any_latest_molecule": sum(c["molecule_id"] in prior for c in choices),
        "top8_molecule_selected_to_pool_fraction_ratio": (count / len(choices)) / (pool_high / rows) if pool_high else None,
    }


def verify_selection(freeze, memory, selection, feedback, index):
    assert len(freeze["batch_ids"]) == len(set(freeze["batch_ids"])) == 32
    snapshot = memory["rounds"][str(index)]
    assert snapshot["plan_sha256"] == digest(selection)
    assert [c["choice"] for c in snapshot["selected"]] == selection["choices"]
    assert [c["sample_id"] for c in snapshot["selected"]] == freeze["batch_ids"]
    assert [c["candidate_id"] for c in feedback["records"]] == freeze["batch_ids"]
    assert snapshot["checkpoint_sha256"] == feedback["checkpoint_sha256"]
    return snapshot


def fit_row(fit, device):
    return {
        "fit_seed": fit["initialization_seed"],
        "fit_initialization_sha256": fit["initialization_hash"],
        "fit_contract_hash": fit["fit_contract_hash"],
        "fit_device": device["device_name"],
        "fit_runtime_sha256": digest(device),
        "fit_validation_ids_sha256": fit["validation_ids_hash"],
        "fit_train_ids_sha256": fit["train_ids_hash"],
        "fit_checkpoint_sha256": fit["checkpoint_sha256"],
        "model_variant": fit["model_variant"],
        "parameter_count": fit["parameter_count"],
        "fit_validation_rows": fit["validation_rows"],
        "best_epoch": fit["best_epoch"],
        "epochs_run": fit["epochs_run"],
        "training_seconds": fit["training_seconds"],
        "test_labels_used": fit["test_labels_used_for_fit_or_checkpoint_selection"],
        "combined_nrmse_after": fit["best_validation_combined_normalized_rmse"],
    }


def anchor_row(seed, raw_pairs, old_packet, new_packet):
    o, n = (p[0] for p in raw_pairs)
    row = {"seed": seed}
    for column in ("checkpoint_sha256", "ordered_U_ids_sha256", "resources_sha256",
                   "prediction_sha256", "validation_metrics_sha256"):
        row[f"old_{column}"], row[f"new_{column}"] = o[column], n[column]
        row[f"equal_{column}"] = o[column] == n[column]
    m, k = (p[1] for p in raw_pairs)
    row.update({"old_anchor_device": o["device"]["device_name"],
                "new_anchor_device": n["device"]["device_name"],
                "old_nrmse": m["combined_normalized_rmse"], "new_nrmse": k["combined_normalized_rmse"],
                **{f"equal_{key}": m[key] == k[key]
                   for key in ("V1_rmse", "V2_rmse", "V1_mae", "V2_mae", "V1_r2", "V2_r2")},
                **{f"new_frozen_{key}_scale_ml": new_packet["initial_L333_scales_ml"][key]
                   for key in ("V1", "V2")}})
    for role in ROLES:
        old = {x["id"]: x for x in display_rows(old_packet, role)}
        new = {x["id"]: x for x in display_rows(new_packet, role)}
        assert old.keys() == new.keys()
        row[f"{role}_count"] = len(old)
        row[f"same_{role}_order"] = list(old) == list(new)
        assert row[f"same_{role}_order"]
        common = set.intersection(*(set(x) for x in [*old.values(), *new.values()]))
        row[f"{role}_value_mismatches"] = {
            k: c for k in sorted(common) if (c := sum(old[x][k] != new[x][k] for x in old))
        }
        row[f"{role}_load_max_abs_diff_mg"] = max(
            abs(old[x]["loading_amount_mg"] - new[x]["loading_amount_mg"]) for x in old
            if old[x]["loading_amount_mg"] is not None and new[x]["loading_amount_mg"] is not None
        )
        if role == "candidates":
            row["l333_display_peak_q50_difference_ml"] = {
                target: max(abs(old[x][f"pred_{target}_q50_ml"] - new[x][f"pred_{target}_q50_ml"]) for x in old)
                for target in ("V1", "V2")
            }
    return row


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--spool", type=Path, default=Path.home() / ".config" / "purellm")
    args = p.parse_args()

    def old(path):
        return git(OLD, f"{OLD_PATH}/{path}")

    def new(path):
        return git(NEW, f"{NEW_PATH}/{path}")

    fresh = defaultdict(list)
    indexes = defaultdict(list)
    evidence_rows, attempt_rows, source_pairs, anchor_rows, version_rows, phase_d_rows = [], [], [], [], [], []
    metadata_views, prompts = {}, {}
    interventions = old_intervention_audit()
    replayed = {value["attempt_id"]: value for value in json_lines(old("replies/replayed_scientific_replies.jsonl"))}
    additional = json_lines(old("replies/additional_transport_records.jsonl"))
    for entry in json_lines(gzip.decompress(new("astra_xhigh_l493/requests_and_replies.jsonl.gz"))):
        assert entry["payload_sha256"] == digest(entry["payload"])
        fresh[entry["seed"], entry["round"]].append(entry)

    validator = defaultdict(list)
    for row in json_lines(old("replies/validator_decisions.jsonl")):
        if row["round"] < 5:
            validator[row["seed"], row["round"]].append(row)

    with tarfile.open(fileobj=io.BytesIO(new("platform/astra_xhigh_l493.tar.gz"))) as new_archive:
        for seed in SEEDS:
            fits = io.BytesIO(old(f"archives/seed_{seed}_fits_00-12.tar.gz"))
            with tarfile.open(fileobj=fits) as old_archive:
                accepted = json_lines(old(f"selections/seed_{seed}_accepted_rounds.jsonl"))[:5]
                historical = defaultdict(list)
                for prefix in ("responses", "attempts_without_complete_response"):
                    for row in json_lines(gzip.decompress(old(f"replies/{prefix}_{seed}.jsonl.gz"))):
                        if row["round"] < 5:
                            historical[row["round"]].append(row)
                new_base = f"astra_xhigh_l493/seed_{seed}"
                old_base = f"seed_{seed}"

                def get(archive, path):
                    return json.load(archive.extractfile(path))

                paths = ((old_archive, f"{old_base}/L333"), (new_archive, f"{new_base}/initial/anchor"))
                raw_anchors = [(get(archive, f"{prefix}/initial_state_receipt.json"),
                                get(archive, f"{prefix}/validation_metrics.json")) for archive, prefix in paths]
                history = {"old": ([], [], ""), "new": ([], [], "")}
                metrics = {name: pair[1]["combined_normalized_rmse"]
                           for name, pair in zip(("old", "new"), raw_anchors)}
                old_first_ids = None
                for index, old_commit in enumerate(accepted):
                    budget = 333 + index * 32
                    old_dir, new_dir = f"{old_base}/L{budget + 32}", f"{new_base}/round_{index:02d}"
                    next_dir = f"{new_base}/round_{index + 1:02d}"
                    actual_attempts = historical[index]
                    sent = []
                    for attempt in sorted(actual_attempts, key=lambda a: (a["logical_index"], a["physical_index"])):
                        payload = old_job(args.spool, attempt)
                        raw_answer = old_raw_reply(attempt)
                        identity = attempt["bridge_result"].get("model_identity") or {}
                        response = attempt["bridge_result"].get("raw_response") or {}
                        usage = response.get("usage") or {}
                        prompt_text = payload["input"][0]["content"]
                        system_hash = hash_bytes(prompt_text.encode())
                        prompts.setdefault("old_" + system_hash, prompt_text)
                        sent.append((attempt, payload, raw_answer))
                        attempt_rows.append({
                            "run": "old", "seed": seed, "round": index,
                            "logical": attempt["logical_index"], "physical": attempt["physical_index"],
                            "dispatched": attempt["bridge_result"].get("provider_dispatched"),
                            "body_state": attempt["body_state"], "provider": attempt["provider"],
                            "served": identity.get("served_model"), "model_version": identity.get("reported_model_version"),
                            "requested": attempt["requested_model"], "reported_effort": identity.get("reported_reasoning_effort"),
                            "wire_mode": attempt["wire_mode"], "payload_sha256": attempt["payload_sha256"],
                            "system_sha256": system_hash, "source": attempt["source_provenance"]["job"]["source"],
                            "source_sha256": attempt["source_provenance"]["job"]["file_sha256"],
                            "raw_update_count": len(raw_answer.get("hypothesis_updates", [])) if raw_answer else None,
                            "reply_keys": list(raw_answer), "max_output_tokens": payload["max_output_tokens"],
                            "input_tokens_provider": usage.get("input_tokens"),
                            "output_tokens_provider": usage.get("output_tokens"),
                            "elapsed_seconds": attempt["bridge_result"].get("elapsed_seconds"),
                        })
                    first_auditable = next((item for item in sent if item[0]["logical_index"] == 0
                                            and item[0]["body_state"] == "bridge_completed"), None)
                    assert first_auditable, (seed, index)
                    old_attempt, old_payload, _ = first_auditable
                    primary_new, *_ = fresh[seed, index]
                    old_system, old_packet = messages(old_payload)
                    new_system, new_packet = messages(primary_new["payload"])
                    for name, packet in (("old", old_packet), ("new", new_packet)):
                        m = packet["memory"]
                        layout = {
                            "wire_header_keys": list(packet), "condition_columns": packet["condition_columns"],
                            "numeric_condition_strings": packet.get("numeric_condition_strings"),
                            "table_columns": packet["table_columns"], "reagent_columns": packet["reagent_columns"],
                            "descriptor_columns": packet["descriptor_columns"],
                            "memory_fields": list(m),
                            "derived": packet.get("derived"),
                            "row_constant_keys": {k: list(v) for k, v in packet.get("row_constants", {}).items()},
                            "group_columns": packet.get("group_columns"),
                        }
                        first = f"{name}_round_{index}"
                        if metadata_views.setdefault(first, layout) != layout:
                            metadata_views[f"{first}_seed_{seed}"] = layout
                    new_replies = []
                    for entry in fresh[seed, index]:
                        body = json.loads(entry["reply"]["text"])
                        new_replies.append(body)
                        system_hash = hash_bytes(entry["payload"]["input"][0]["content"].encode())
                        prompts.setdefault("new_" + system_hash, entry["payload"]["input"][0]["content"])
                        attempt_rows.append({
                            "run": "new", "seed": seed, "round": index,
                            "logical": entry["logical_index"], "physical": entry["physical_attempt"],
                            "dispatched": True, "body_state": entry["reply"]["status"], "provider": "tremend",
                            "served": entry["reply"]["served_model"], "model_version": None,
                            "requested": entry["payload"]["model"], "reported_effort": "xhigh",
                            "wire_mode": "responses_json", "payload_sha256": entry["payload_sha256"],
                            "system_sha256": system_hash, "source": "astra_xhigh_l493/requests_and_replies.jsonl.gz",
                            "source_sha256": entry["raw_response_sha256"],
                            "raw_update_count": len(body.get("hypothesis_updates", [])),
                            "reply_keys": list(body), "max_output_tokens": entry["payload"]["max_output_tokens"],
                            "input_tokens_provider": entry["reply"]["usage"]["input_tokens"],
                            "output_tokens_provider": entry["reply"]["usage"]["output_tokens"],
                            "elapsed_seconds": entry["elapsed_seconds"],
                        })
                    if index == 0:
                        initial = get(new_archive, f"astra_xhigh_l493/public_graphs/seed_{seed}/resource_receipt.json")
                        prep = initial["preprocessing"]
                        anchor = anchor_row(seed, raw_anchors, old_packet, new_packet)
                        assert initial["scaler_sha256"] == initial["normalization"]["eluent_scaler_sha256"]
                        assert prep["target_scales"] == new_packet["initial_L333_scales_ml"]
                        anchor["target_scale_fit_ids_hash"] = prep["target_scale_fit_ids_hash"]
                        anchor["scaler_sha256"] = initial["scaler_sha256"]
                        assert anchor["equal_checkpoint_sha256"] and anchor["equal_resources_sha256"]
                        assert anchor["equal_ordered_U_ids_sha256"]
                        anchor_rows.append(anchor)
                    for run, archive, directory, following, packet, fit_path in (
                        ("old", old_archive, old_dir, old_dir, old_packet, "fit"),
                        ("new", new_archive, new_dir, next_dir, new_packet, "fit_000"),
                    ):
                        m = packet["memory"]
                        selection = get(archive, f"{directory}/selection.json")
                        memory = get(archive, f"{directory}/memory.json")
                        freeze = get(archive, f"{directory}/batch_freeze.json")
                        feedback = get(archive, f"{following}/authorized_feedback.json")
                        transition = get(archive, f"{following}/transition.json")
                        fit = get(archive, f"{following}/{fit_path}/fit_audit.json")
                        fit_device = get(archive, f"{following}/{fit_path}/fit_device.json")
                        snap = verify_selection(freeze, memory, selection, feedback, index)
                        assert hash_bytes(archive.extractfile(f"{following}/authorized_feedback.json").read()) == transition["feedback_sha256"]
                        assert hash_bytes(archive.extractfile(f"{directory}/memory.json").read()) == freeze["memory_file_sha256"]
                        assert hash_bytes(archive.extractfile(f"{directory}/selection.json").read()) == freeze["selection_file_sha256"]
                        assert transition["checkpoint_sha256"] == fit["checkpoint_sha256"]
                        assert feedback["selection_freeze_sha256"] == transition["selection_freeze_sha256"]
                        assert fit["test_labels_used_for_fit_or_checkpoint_selection"] == 0
                        if run == "old":
                            assert old_commit["provenance"]["previous_checkpoint_sha256"] == snap["checkpoint_sha256"]
                            assert old_commit["provenance"]["checkpoint_sha256"] == fit["checkpoint_sha256"]
                            assert [{k: v for k, v in ch.items() if k not in ("frozen_candidate_id", "rank")}
                                    for ch in old_commit["ordered_choices"]] == selection["choices"]
                            assert [ch["frozen_candidate_id"] for ch in old_commit["ordered_choices"]] == freeze["batch_ids"]
                            if index == 0:
                                old_first_ids = freeze["batch_ids"]
                            accepted_logical = old_commit["provider"].get("accepted_logical_index")
                            accepted_attempt = old_commit["provider"].get("attempt_id")
                            accepted_provider = next((a["provider"] for a in actual_attempts
                                                      if a["attempt_id"] == accepted_attempt), None)
                            if accepted_attempt in replayed:
                                accepted_provider = replayed[accepted_attempt]["request_configuration"]["provider"]
                            assert accepted_provider == "token4research"
                            original_decision = get(archive, f"{directory}/receipt/first_decision.json")["state"]
                            states = Counter(d["decision"]["state"] for d in validator[seed, index])
                        else:
                            assert primary_new["binding"]["checkpoint_sha256"] == snap["checkpoint_sha256"]
                            accepted_logical, accepted_provider = freeze["accepted_logical_index"], "tremend"
                            accepted_attempt = freeze["request_id"]
                            original_decision = get(archive, f"{directory}/turn_00/decision.json")["state"]
                            states = Counter(get(archive, f"{directory}/turn_{entry['logical_index']:02d}/decision.json")[
                                "state"] for entry in fresh[seed, index])
                            if index == 0:
                                assert old_first_ids
                        displayed = feedback_display(packet)
                        delta, changed_fields = verify_feedback(displayed, *history[run], m)
                        ids = {oid for oid, _ in displayed}
                        versions = version_map(m)
                        previous_versions = {key: len(records) for key, records in memory["hypotheses"].items()}
                        transitions = [{"id": key, "before": versions.get(key, 0), "after": n}
                                       for key, n in previous_versions.items() if versions.get(key) != n]
                        for update in selection["hypothesis_updates"]:
                            version_rows.append({"run": run, "seed": seed, "round": index,
                                                 "hypothesis_id": update["hypothesis_id"],
                                                 "before_version": versions.get(update["hypothesis_id"], 0),
                                                 "after_version": previous_versions[update["hypothesis_id"]],
                                                 **update})
                        result = {"run": run, "seed": seed, "round": index, "labels_before": budget,
                                  "input_checkpoint_sha256": snap["checkpoint_sha256"],
                                  "first_validator_state": original_decision,
                                  "recorded_validator_state_counts": dict(states),
                                  "first_payload_sha256": digest(old_payload if run == "old" else primary_new["payload"]),
                                  "split_sha256": (old_commit["provenance"]["split_sha256"] if run == "old"
                                                   else primary_new["binding"]["split_sha256"]),
                                  "first_provider": old_attempt["provider"] if run == "old" else "tremend",
                                  "accepted_provider": accepted_provider, "accepted_attempt_or_request": accepted_attempt,
                                  "accepted_logical_index": accepted_logical,
                                  "audited_accept_path": interventions[seed, index] if run == "old" else (
                                      "initial" if accepted_logical == 0 else "local_patch"),
                                  "local_archive_replay": run == "old" and accepted_attempt in replayed,
                                  "archived_provider_attestation": f"{accepted_provider}/gpt-6.2-astra/xhigh",
                                  "displayed_candidate_count": packet["candidate_count"],
                                  "displayed_observed_count": packet["observed_count"],
                                  "feedback_ids_in_prompt": len(displayed),
                                  "max_previous_feedback_numeric_diff_ml": delta,
                                  "previous_feedback_numeric_diff_fields": changed_fields,
                                  "previous_interpretation": m["previous_feedback_interpretation"],
                                  "output_interpretation": selection["feedback_interpretation"],
                                  "batch_reason": selection["batch_strategy"],
                                  "accepted_updates": len(selection["hypothesis_updates"]),
                                  "visible_hypothesis_versions": versions,
                                  "hypothesis_version_changes": transitions,
                                  "memory_sha256": memory["snapshot_sha256"],
                                  "accepted_selection_sha256": digest(selection),
                                  **flag(selection["choices"], ids, history_id_set(m)),
                                  **error_targeting(packet, displayed, selection["choices"], new_packet["initial_L333_scales_ml"]),
                                  **fit_row(fit, fit_device),
                                  "combined_nrmse_before": metrics[run],
                                  "combined_nrmse_gain": metrics[run] - fit["best_validation_combined_normalized_rmse"]}
                        if run == "new":
                            result.update(
                                raw_plan_keys=list(new_replies[0]),
                                raw_updates_field_present="hypothesis_updates" in new_replies[0],
                                raw_hypothesis_updates=len(new_replies[0].get("hypothesis_updates", [])),
                                raw_notes=len(new_replies[0].get("notes", [])),
                                raw_note_evidence=count_note_evidence(new_replies[0]),
                                raw_feedback_field_present="feedback_interpretation" in new_replies[0],
                            )
                        for ch, frozen in zip(selection["choices"], snap["selected"]):
                            evidence_rows.append({
                                "run": run, "seed": seed, "round": index, "labels_before": budget,
                                "candidate_id": ch["candidate_id"], "canonical_id": frozen["sample_id"],
                                "molecule_id": ch["molecule_id"],
                                "purpose": ch["reason"], "hypothesis_id": ch["hypothesis_id"],
                                "candidate_references": ch["references"],
                                "latest_feedback_links": [r["reference_id"] for r in ch["references"]
                                                          if r["reference_id"] in ids],
                            })
                        metrics[run] = result["combined_nrmse_after"]
                        history[run] = (selection["choices"], feedback["records"],
                                        selection["feedback_interpretation"])
                        source_pairs.append(result)
                    if index == 0:
                        v4 = "studies/active_learning/numerical_al_v4_method_improvement_20261202/receipts/completed_v4/phase_D"
                        contract = json.loads(git(NEW, f"{v4}/contract.json"))
                        phase = f"{v4}/rounds/common-purellm_replay-{seed}"
                        fit_d = json.loads(git(NEW, f"{phase}/round_01/fit_receipt.json"))["fit"]
                        o, n = source_pairs[-2:]
                        assert all(o[k] == n[k] for k in ("fit_seed", "fit_initialization_sha256", "fit_validation_ids_sha256"))
                        assert (fit_d["initialization_seed"], fit_d["initialization_hash"],
                                fit_d["validation_ids_hash"], fit_d["train_ids_hash"]) == (
                            o["fit_seed"], o["fit_initialization_sha256"], o["fit_validation_ids_sha256"], o["fit_train_ids_sha256"])
                        assert old_first_ids == contract["options"]["first_batches"][str(seed)]
                        phase_d_rows.append({
                            "seed": seed, "old_main_GPU": o["fit_device"], "new_GPU_model": n["fit_device"],
                            "phase_D_GPU_UUID": contract["physical_gpu_uuid"],
                            "old_L365_nrmse": o["combined_nrmse_after"],
                            "old_replay_L365_nrmse": fit_d["best_validation_combined_normalized_rmse"],
                            "new_L365_nrmse": n["combined_nrmse_after"],
                            "new_minus_old_replay_L365_nrmse": n["combined_nrmse_after"] - fit_d["best_validation_combined_normalized_rmse"],
                            "phase_D_fit_sha256": fit_d["checkpoint_sha256"],
                        })
    write_table("protocol_rounds.csv", source_pairs)
    write_table("protocol_choices.csv", evidence_rows)
    write_table("protocol_attempts.csv", attempt_rows)
    write_table("protocol_additional_transport.csv", [
        {"seed": row["seed"], "round": row["round"], "classification": row["classification"],
         "attempt_id": row["attempt_id"], "run": row["run_name"],
         "requested_model": row["request_configuration"].get("requested_model"),
         "logical_index": row["request_identity"]["logical_index"],
         "payload_sha256": row["request_identity"]["payload_sha256"], "source_files": row["source_files"]}
        for row in additional if row["round"] < 5
    ])
    write_table("protocol_hypothesis_versions.csv", version_rows)
    write_table("protocol_l333_payload_parity.csv", anchor_rows)
    write_table("protocol_phase_d_first_batch.csv", phase_d_rows)
    (OUT / "protocol_payload_schema.json").write_text(json.dumps(metadata_views, indent=2, ensure_ascii=False) + "\n")
    (OUT / "protocol_system_messages.json").write_text(json.dumps(prompts, indent=2, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
