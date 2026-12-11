"""Whole-batch strategy decisions, request recovery and write-once decision receipts."""

from __future__ import annotations

from dataclasses import asdict
from hashlib import sha256
import json
import os
from pathlib import Path
import re
from tempfile import NamedTemporaryFile

from src.qgeognn_al.active_learning_v3.artifacts import operation_lock

from .light_state import ENDPOINTS, SCHEMA, STRATEGIES, canonical, digest


VERSION = "lmabo-controller-v1"
BASELINES = ("Fixed-IVR", "Fixed-Scientific", "Fixed-Switch", "Random-Policy", "Budget-Policy", "Feedback-Policy")
LLM = "LLM-Policy"
RANDOM_SALT = "lmabo-random-policy-v1"
BUDGET_SWITCH, FIXED_SWITCH = 429, 525
MAX_REPLY_BYTES, MAX_TRANSPORT_ATTEMPTS = 8192, 2
ROW_ID = re.compile(r"\b(?:[COM]-\d{4}|[0-9a-f]{20})\b", re.IGNORECASE)
REQUIRED_TEXT = ("expected_advantage", "risk", "reconsideration_condition")
PROMPT = (
    "Select one eligible acquisition strategy for the next complete B32 in row-level prediction. "
    "S is Scientific PureLLM and N is Current-U Gradient-IVR. Aim for lower short-window predictive error. "
    "Use only the supplied pre-acquisition state. Feedback describes strategy-selected rows. "
    "Predicted span is a prediction distribution statistic. Output a single JSON object with selected_strategy "
    "(S or N), state_evidence (one to six objects with feature, value, interpretation), expected_advantage, "
    "risk and reconsideration_condition. Use exact dot-separated feature paths and copy scalar values unchanged. "
    "Index arrays with decimal digits starting at 0. Do not identify rows or propose experiments."
)


class RetryableTransportError(Exception):
    """Transport confirms a repeat is permitted under the same immutable request."""


class UnresolvedTransportError(Exception):
    """Attempt may already have reached the service. Recover by its attempt key."""


def _pairs(pairs):
    value = dict(pairs)
    if len(pairs) != len(value):
        raise ValueError("duplicate JSON key")
    return value


def _text(value):
    if not isinstance(value, str) or not 1 <= len(value.strip()) <= 500 or ROW_ID.search(value):
        raise ValueError("invalid explanation length or candidate ID in strategy response")


def _fact(features, path):
    pointer = features
    if not isinstance(path, str) or len(path) > 128:
        raise ValueError("invalid evidence field")
    for part in path.split("."):
        if isinstance(pointer, dict) and part in pointer:
            pointer = pointer[part]
        elif isinstance(pointer, list) and part in map(str, range(len(pointer))):
            pointer = pointer[int(part)]
        else:
            raise ValueError("evidence references a field absent from the state")
    if isinstance(pointer, (dict, list)):
        raise ValueError("evidence must reference a scalar")
    return pointer


def validate_response(raw, state):
    if not isinstance(raw, str) or len(raw.encode()) > MAX_REPLY_BYTES:
        raise ValueError("invalid controller response or maximum response size exceeded")
    response = json.loads(raw, object_pairs_hook=_pairs)
    if not isinstance(response, dict) or set(response) != {"selected_strategy", "state_evidence", *REQUIRED_TEXT}:
        raise ValueError("incorrect controller response keys")
    selected = response["selected_strategy"]
    features = state.features
    if selected not in STRATEGIES or (selected == "S" and not features["policy_history"]["scientific_eligible"]):
        raise ValueError("strategy is unknown or ineligible for this state")
    for field in REQUIRED_TEXT:
        _text(response[field])
    evidence = response["state_evidence"]
    if not isinstance(evidence, list) or not 1 <= len(evidence) <= 6:
        raise ValueError("controller must cite one to six state facts")
    seen = set()
    for item in evidence:
        if not isinstance(item, dict) or set(item) != {"feature", "value", "interpretation"}:
            raise ValueError("incorrect evidence keys")
        path = item["feature"]
        actual = _fact(features, path)
        if path in seen or canonical(item["value"]) != canonical(actual):
            raise ValueError("controller cited a duplicate fact or changed a supplied value")
        _text(item["interpretation"])
        seen.add(path)
    return response


def controller_request(state):
    return {"version": VERSION, "state_schema": SCHEMA, "instructions": PROMPT, "state": state.features}


def _feedback_choice(features):
    science = features["scientific"]
    recent = features["feedback"]["recent"]
    if (science and science["contradicted"] + science["pending"] > 0 and len(recent) >= 2
            and any(axis["available"] for axis in science["strict_pairs"].values())
            and any(all(batch["endpoints"][endpoint]["median_absolute"] >= 1 for batch in recent[-2:])
                    for endpoint in ENDPOINTS)):
        return "S", "persistent normalized residual plus testable scientific question"
    return _budget_choice(features["budget"]["current"]), "budget default given current feedback"


def _budget_choice(budget):
    return "S" if budget < BUDGET_SWITCH else "N"


def baseline_decision(policy, state):
    features = state.features
    budget = state.binding.budget
    if policy == "Fixed-IVR":
        choice, reason = "N", "fixed numerical strategy"
    elif policy == "Fixed-Scientific":
        choice, reason = "S", "fixed scientific strategy"
    elif policy == "Fixed-Switch":
        choice, reason = ("S" if budget < FIXED_SWITCH else "N"), "L525 switch"
    elif policy == "Budget-Policy":
        choice, reason = _budget_choice(budget), "L429 budget boundary"
    elif policy == "Feedback-Policy":
        choice, reason = _feedback_choice(features)
    elif policy == "Random-Policy":
        # Stable across retries and insensitive to changes in narrative, outcome or request timing.
        draw = digest([RANDOM_SALT, asdict(state.binding)])
        choice, reason = ("S" if int(draw[0], 16) < 8 else "N"), "frozen equal-probability draw"
    else:
        raise ValueError("unknown baseline")
    if choice == "S" and not features["policy_history"]["scientific_eligible"]:
        if policy in ("Fixed-Scientific", "Fixed-Switch"):
            return {"selected_strategy": None, "status": "INELIGIBLE", "reason": "scientific transition unqualified"}
        return {"selected_strategy": "N", "status": "ELIGIBILITY_FALLBACK", "reason": "scientific transition unqualified"}
    return {"selected_strategy": choice, "status": "SELECTED", "reason": reason}


def _atomic_once(path, value):
    if path.exists():
        if json.loads(path.read_text()) != value:
            raise RuntimeError(f"immutable controller artifact drift: {path.name}")
        return
    # Publish a complete record. An interruption before the rename leaves no partial final record.
    with NamedTemporaryFile(mode="w", dir=path.parent, prefix=".pending-", delete=False) as stream:
        temp = Path(stream.name)
        try:
            stream.write(canonical(value) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
            os.replace(temp, path)
            directory = os.open(path.parent, os.O_RDONLY)
            try:
                os.fsync(directory)
            finally:
                os.close(directory)
        finally:
            temp.unlink(missing_ok=True)


class DecisionLedger:
    """The caller supplies an admitted state and an isolated study runtime directory."""

    def __init__(self, directory):
        self.directory = Path(directory)

    def _round_directory(self, state):
        # State summaries and policy versions cannot be swapped to create a new decision key.
        binding = state.binding
        key = digest([binding.seed, binding.checkpoint_sha256,
                      binding.ordered_l_sha256, binding.ordered_u_sha256, state.experiment_lane])
        return self.directory / key

    def _contract(self, state):
        return {"controller_version": VERSION, "state_schema": SCHEMA, "state_sha256": state.state_sha256,
                "lane": state.experiment_lane}

    def _bind(self, directory, state):
        _atomic_once(directory / "state.json", self._contract(state))

    def _publish(self, directory, state, policy, result):
        record = {**self._contract(state), "policy": policy, "result": result}
        _atomic_once(directory / f"{policy}.json", {"record": record, "sha256": digest(record)})
        return record

    def _read(self, directory, state, policy):
        path = directory / f"{policy}.json"
        if not path.exists():
            raise RuntimeError(f"decision must be frozen first: {policy}")
        seal = json.loads(path.read_text())
        record = seal.get("record", {})
        if (seal.get("sha256") != digest(record) or record.get("policy") != policy
                or any(record.get(key) != value for key, value in self._contract(state).items())):
            raise RuntimeError(f"invalid decision receipt: {policy}")
        return record

    def freeze_baselines(self, state):
        directory = self._round_directory(state)
        with operation_lock(directory):
            self._bind(directory, state)
            return {policy: self._publish(directory, state, policy, baseline_decision(policy, state))
                    for policy in BASELINES}

    def freeze_llm(self, state, transport):
        directory = self._round_directory(state)
        with operation_lock(directory):
            self._bind(directory, state)
            if (directory / f"{LLM}.json").exists():
                return self._read(directory, state, LLM)
            features = state.features
            if not features["policy_history"]["scientific_eligible"]:
                return self._publish(directory, state, LLM, {
                    "selected_strategy": "N", "status": "ELIGIBILITY_FALLBACK", "reason": "scientific transition unqualified",
                    "attempts": []})
            request = controller_request(state)
            request_sha = digest(request)
            _atomic_once(directory / "llm_request.json", {"request": request, "request_sha256": request_sha})
            attempts = []
            for attempt in range(1, MAX_TRANSPORT_ATTEMPTS + 1):
                outcome = self._attempt(directory, state, transport, request, request_sha, attempt)
                attempts.append(outcome["receipt"])
                if outcome["receipt"]["status"] == "ACCEPTED":
                    response = outcome["response"]
                    return self._publish(directory, state, LLM, {
                        "selected_strategy": response["selected_strategy"], "status": "SELECTED",
                        "response": response, "attempts": attempts})
                if outcome["receipt"]["status"] == "INVALID_RESPONSE":
                    break
            return self._publish(directory, state, LLM, {"selected_strategy": "N", "status": "ENGINEERING_FALLBACK",
                                                        "reason": attempts[-1]["status"], "attempts": attempts})

    def _attempt(self, directory, state, transport, request, request_sha, attempt):
        key = digest([state.state_sha256, request_sha, attempt])
        binding = {"attempt": attempt, "attempt_key": key, "request_sha256": request_sha}
        start = directory / f"llm_attempt_{attempt}_start.json"
        end = directory / f"llm_attempt_{attempt}_outcome.json"
        if end.exists():
            if not start.exists() or json.loads(start.read_text()) != binding:
                raise RuntimeError("transport attempt has no matching start receipt")
            seal = json.loads(end.read_text())
            outcome = seal["outcome"]
            if seal["sha256"] != digest(outcome) or any(outcome["receipt"].get(k) != v for k, v in binding.items()):
                raise RuntimeError("transport attempt receipt drift")
            return outcome
        started = start.exists()
        _atomic_once(start, binding)
        try:
            # Recovery looks up a started attempt. It may only return its reply or a typed failure.
            send = transport.recover if started else transport.send
            raw = send(json.loads(canonical(request)), key)
        except RetryableTransportError:
            outcome = {"receipt": {**binding, "status": "RETRYABLE_TRANSPORT", "recovered": started}}
        except UnresolvedTransportError:
            _atomic_once(directory / f"llm_attempt_{attempt}_unresolved.json", {
                **binding, "status": "UNRESOLVED_TRANSPORT"})
            raise
        else:
            fields = {**binding, "response_sha256": sha256(raw.encode(errors="surrogatepass")).hexdigest()
                      if isinstance(raw, str) else None,
                      "recovered": started}
            try:
                response = validate_response(raw, state)
            except (ValueError, RecursionError):
                outcome = {"receipt": {**fields, "status": "INVALID_RESPONSE"}}
            else:
                outcome = {"receipt": {**fields, "status": "ACCEPTED"}, "response": response}
        _atomic_once(end, {"outcome": outcome, "sha256": digest(outcome)})
        return outcome

    def require_frozen_panel(self, state):
        """Require two feasible strategies and all decisions before starting reveals or fits."""
        directory = self._round_directory(state)
        with operation_lock(directory):
            decisions = {policy: self._read(directory, state, policy) for policy in (*BASELINES, LLM)}
            if any(record["result"]["status"] == "INELIGIBLE" for record in decisions.values()):
                raise RuntimeError("two-arm comparison requires eligible S and N")
            return decisions

    def read_outcomes(self, state, reader):
        """Open matched outcomes only after all named controls have immutable decisions."""
        return reader(state.binding, self.require_frozen_panel(state))
