"""Isolated Tremend Sol/max route for the Light controller and a synthetic probe."""

from argparse import ArgumentParser
import csv
from dataclasses import asdict
from decimal import Decimal, InvalidOperation
from hashlib import sha256
import json
import os
from pathlib import Path
import stat
from time import time

from src.qgeognn_al.active_learning_v3.artifacts import operation_lock
from studies.active_learning.pure_llm_v3_20261124.pure_llm_v3.frozen_state import SPLITS
from studies.active_learning.pure_llm_v3_20261124.pure_llm_v3.transport_manager import (
    TransportConfig, TransportFailure, TransportStop, make_request,
)
from studies.active_learning.pure_llm_v3_a7_gpu_20261124.a7_gpu import provider
from studies.active_learning.pure_llm_v3_a7_gpu_20261124.a7_gpu.credentials import private_text
from studies.active_learning.pure_llm_v3_a7_gpu_20261124.a7_gpu.formal_contract import RequestTimeouts
from studies.active_learning.pure_llm_v3_a7_gpu_20261124.a7_gpu.key_pool import KeyPool, PoolConfig, load_pool

from research.llm_numerical_overnight_20261205.gateway_dispatch import TREMEND_KEYS
from research.scientific_active_learning_agent_20261207.provider_balance import capture_balance
from research.scientific_active_learning_agent_20261207.budget_amendments import BALANCE_MAX_AGE_SECONDS

from .controller import (
    DecisionLedger, MAX_TRANSPORT_ATTEMPTS, RetryableTransportError, UnresolvedTransportError,
    _atomic_once, controller_request,
)
from .light_state import BATCH, L0, Binding, LightState, build_light_state, canonical, digest, require_hash


SCOPE = "lmabo-light-sol-max-v1"
KEY_SLOT = "key_01"
BILLING_UNITS = "Tremend provider currency units"
MODEL = "gpt-6.2-sol"
INPUT_LIMIT, OUTPUT_LIMIT = 12_000, 4_096
TIMEOUTS = RequestTimeouts(connect_seconds=30, write_seconds=60, read_idle_seconds=180,
                           total_seconds=300, bridge_margin_seconds=30)
PROFILE = TransportConfig("tremend", MODEL, MODEL, "max", "https://maas.tremend.ai/v1",
                          TIMEOUTS.total_seconds, OUTPUT_LIMIT, transport_attempts=1, logical_replies=1,
                          sdk_version="2.28.0")
BASE_FIELDS = {"scope", "mode", "authorization_reference", "pricing_evidence", "expires_unix",
               "max_physical_attempts", "max_spend_units", "credential_binding_sha256", "journal_path_sha256",
               "tariff"}
TARIFF_FIELDS = {"uncached_input_per_million", "cached_input_per_million", "output_per_million",
                 "cache_creation_input_per_million"}
REPO = Path(__file__).resolve().parents[2]


def _read(path):
    return json.loads(path.read_text())


def _amount(value):
    if not isinstance(value, (str, int, float)) or isinstance(value, bool):
        raise ValueError("expected a finite nonnegative billing amount")
    try:
        amount = Decimal(str(value))
    except InvalidOperation:
        raise ValueError("expected a finite nonnegative billing amount") from None
    if not amount.is_finite() or amount < 0:
        raise ValueError("expected a finite nonnegative billing amount")
    return amount


def load_scope(path):
    with private_text(Path(path)) as value:
        auth = json.loads(value)
    if not isinstance(auth, dict) or auth.get("scope") != SCOPE or auth.get("mode") not in ("probe", "light"):
        raise ValueError("requires a fresh study-local Sol/max scope")
    probe = auth["mode"] == "probe"
    fields = BASE_FIELDS if probe else BASE_FIELDS | {"allowed_state_sha256", "route_release_sha256"}
    if (set(auth) != fields or type(auth["expires_unix"]) is not int
            or any(not isinstance(auth[field], str) or not auth[field].strip()
                   for field in ("authorization_reference", "pricing_evidence"))):
        raise ValueError("invalid authorization fields")
    for field in ("credential_binding_sha256", "journal_path_sha256"):
        require_hash(auth[field])
    tariff = auth["tariff"]
    if not isinstance(tariff, dict) or set(tariff) != TARIFF_FIELDS:
        raise ValueError("verified tariff must include cache creation")
    rates = {key: _amount(value) for key, value in tariff.items()}
    if not (0 < rates["uncached_input_per_million"] >= rates["cached_input_per_million"]
            and rates["output_per_million"] > 0 and _amount(auth["max_spend_units"]) > 0):
        raise ValueError("invalid tariff or authorized spend cap")
    if probe:
        limit = 1
    else:
        allowed = auth["allowed_state_sha256"]
        if not isinstance(allowed, list) or not allowed:
            raise ValueError("live scope needs explicit permitted frozen state hashes")
        for value in [auth["route_release_sha256"], *allowed]:
            require_hash(value)
        if len(set(allowed)) != len(allowed):
            raise ValueError("duplicate allowed state hash")
        limit = len(allowed) * MAX_TRANSPORT_ATTEMPTS
    if type(auth["max_physical_attempts"]) is not int or not 1 <= auth["max_physical_attempts"] <= limit:
        raise ValueError("invalid physical attempt limit")
    return auth


def _worst_charge(auth, input_tokens, output_tokens):
    rates = auth["tariff"]
    input_rate = _amount(rates["uncached_input_per_million"]) + _amount(rates["cache_creation_input_per_million"])
    return (input_rate * input_tokens + _amount(rates["output_per_million"]) * output_tokens) / 1_000_000


def _usage_estimate(auth, usage):
    rates = auth["tariff"]
    cached = usage.get("cached_tokens", 0)
    subtotal = ((usage["input_tokens"] - cached) * _amount(rates["uncached_input_per_million"])
                + cached * _amount(rates["cached_input_per_million"])
                + usage["output_tokens"] * _amount(rates["output_per_million"]))
    return subtotal / 1_000_000


def _profile_sha256():
    return digest({"transport": asdict(PROFILE), "timeouts": asdict(TIMEOUTS), "input_limit": INPUT_LIMIT,
                   "credential_slot": KEY_SLOT, "scope": SCOPE})


def _check_route(identity):
    fields = {"provider": "tremend", "requested_model": MODEL, "served_model": MODEL,
              "requested_reasoning_effort": "max", "reported_reasoning_effort": "max"}
    if (not isinstance(identity, dict) or set(identity) != set(fields) | {"reported_model_version"}
            or any(identity[key] != expected for key, expected in fields.items())):
        raise TransportStop("provider did not attest exact Sol/max")


def _fresh_balance(auth):
    _, receipt = capture_balance(BILLING_UNITS, expected_credential=auth["credential_binding_sha256"])
    return receipt


class _Gateway:
    def __init__(self, journal, auth, route_release=None, *, balance=_fresh_balance):
        self.journal = Path(journal)
        info = self.journal.lstat()
        if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.geteuid() or stat.S_IMODE(info.st_mode) != 0o700:
            raise PermissionError("create a dedicated owner-only mode 0700 journal directory")
        if auth["journal_path_sha256"] != digest(str(self.journal.resolve())):
            raise TransportStop("authorization is bound to another journal")
        self.auth, self.balance = auth, balance
        self.lock = self.journal / "provider_model_lock.json"
        with operation_lock(self.journal):
            _atomic_once(self.journal / "authorization.json", auth)
            if auth["mode"] == "light":
                release = _read(Path(route_release))
                if (digest(release) != auth["route_release_sha256"] or release.get("status") != "PASS"
                        or release.get("profile_sha256") != _profile_sha256()
                        or release.get("credential_binding_sha256") != auth["credential_binding_sha256"]
                        or release.get("probe_state_sha256") != _synthetic_state().state_sha256
                        or release.get("probe_request_sha256") != digest(controller_request(_synthetic_state()))):
                    raise TransportStop("live scope does not bind the passing exact-route synthetic probe")
                require_hash(release.get("probe_receipt_sha256"))
                _check_route(release["identity"])
                _atomic_once(self.lock, release["identity"])

    def _reserve(self, directory, key, prepared):
        usage = []
        for path in self.journal.glob("attempts/*/reservation.json"):
            record = _read(path)
            terminal = path.with_name("terminal.json")
            if not terminal.is_file() or _read(terminal)["status"] not in ("COMPLETED", "RETRYABLE_NOT_PROCESSED"):
                raise UnresolvedTransportError("reconcile previous attempt before any new dispatch")
            usage.append(_amount(record["reserved_units"]))
        reserve = _worst_charge(self.auth, INPUT_LIMIT, OUTPUT_LIMIT)
        if (len(usage) >= self.auth["max_physical_attempts"]
                or sum(usage) + reserve > _amount(self.auth["max_spend_units"])):
            raise TransportStop("physical call cap or authorized worst-case budget exhausted")
        evidence = self.balance(self.auth)
        if ((evidence.get("provider"), evidence.get("key_slot"), evidence.get("credential_binding_sha256"),
             evidence.get("billing_units")) != ("tremend", KEY_SLOT, self.auth["credential_binding_sha256"], BILLING_UNITS)
                or type(evidence.get("observed_unix")) is not int
                or not 0 <= int(time()) - evidence["observed_unix"] <= BALANCE_MAX_AGE_SECONDS
                or _amount(evidence["available_balance_units"]) < sum(usage) + reserve):
            raise TransportStop("fresh same-credential balance insufficient or invalid")
        remaining = self.auth["expires_unix"] - time()
        if remaining <= TIMEOUTS.total_seconds + TIMEOUTS.bridge_margin_seconds:
            raise TransportStop("authorization expires before the complete request window")
        record = {"attempt_key": key, "prepared_sha256": digest(prepared), "reserved_units": str(reserve),
                  "balance_receipt_sha256": digest(evidence), "credential_slot": KEY_SLOT,
                  "authorization_sha256": digest(self.auth)}
        _atomic_once(directory / "balance_receipt.json", evidence)
        _atomic_once(directory / "reservation.json", record)
        return record

    def _terminal(self, directory, record, reply, identity):
        _check_route(identity)
        usage = reply.usage
        valid = (reply.status == "completed" and reply.served_model == MODEL and bool(reply.response_id)
                 and {"input_tokens", "output_tokens", "total_tokens"} <= set(usage)
                 and all(type(value) is int and value >= 0 for value in usage.values())
                 and usage["input_tokens"] + usage["output_tokens"] == usage["total_tokens"]
                 and usage["input_tokens"] <= INPUT_LIMIT and usage["output_tokens"] <= OUTPUT_LIMIT
                 and usage.get("cached_tokens", 0) <= usage["input_tokens"]
                 and usage.get("reasoning_tokens", 0) <= usage["output_tokens"])
        status = "COMPLETED" if valid else "USAGE_REQUIRES_RECONCILIATION"
        terminal = {**record, "status": status, "usage": usage, "response_id": reply.response_id,
                    "provider_request_id": reply.provider_request_id, "identity": identity,
                    "text": reply.text if valid else None,
                    "usage_estimate_excluding_cache_creation_units": str(_usage_estimate(self.auth, usage))
                    if valid else None}
        _atomic_once(directory / "terminal.json", terminal)
        return terminal

    def _execute(self, request, key, state, *, recover):
        require_hash(key)
        if self.auth["mode"] == "probe" and state != _synthetic_state():
            raise TransportStop("probe scope permits only the fixed synthetic message")
        if self.auth["mode"] == "light" and state.state_sha256 not in self.auth["allowed_state_sha256"]:
            raise TransportStop("state is outside the authorized live Light worklist")
        directory = self.journal / "attempts" / key
        prepared = _prepare(request, key, state)
        with operation_lock(self.journal):
            directory.mkdir(parents=True, exist_ok=True, mode=0o700)
            _atomic_once(directory / "prepared_request.json", prepared)
            reserve_file = directory / "reservation.json"
            terminal_file = directory / "terminal.json"
            raw, meta = directory / "raw_provider_response.json", directory / "raw_provider_receipt.json"
            if reserve_file.is_file():
                record = _read(reserve_file)
                if (record.get("attempt_key"), record.get("prepared_sha256"), record.get("authorization_sha256")) != (
                    key, digest(prepared), digest(self.auth)
                ):
                    raise TransportStop("existing physical reservation drift")
                if terminal_file.is_file():
                    terminal = _read(terminal_file)
                    if any(terminal.get(field) != value for field, value in record.items()):
                        raise TransportStop("existing terminal receipt drift")
                elif raw.is_file() and meta.is_file():
                    reply, identity = provider.recover_completed_response(_read(raw), PROFILE, model_lock=self.lock,
                                                                           metadata=_read(meta))
                    terminal = self._terminal(directory, record, reply, identity)
                else:
                    raise UnresolvedTransportError("no durable completion; reconcile with provider before resending")
            elif recover:
                # No lease could dispatch before a durable reservation was written.
                terminal = None
            else:
                pool = _pool(self.journal)
                with pool.attempt(prepared, PROFILE, pause=self._expired) as slot:
                    if slot != KEY_SLOT:
                        raise TransportStop("unexpected logical key")
                    record = self._reserve(directory, key, prepared)
                    try:
                        reply = provider.call_responses(prepared, PROFILE, model_lock=self.lock, timeouts=TIMEOUTS,
                            capture_response=lambda value: _atomic_once(raw, value),
                            capture_receipt=lambda value: _atomic_once(meta, value),
                            progress=lambda event: _progress(directory, event))
                    except TransportFailure as error:
                        terminal = _failure(directory, record, error)
                    else:
                        terminal = self._terminal(directory, record, reply, _read(self.lock))
        if terminal is None:
            raise RetryableTransportError("no prior physical reservation")
        if terminal["status"] == "COMPLETED":
            _check_route(terminal["identity"])
            return terminal["text"]
        if terminal["status"] == "RETRYABLE_NOT_PROCESSED":
            raise RetryableTransportError(terminal["provider_error"])
        raise UnresolvedTransportError("provider route stopped; preserve the original reservation and evidence")

    def _expired(self):
        return self.auth["expires_unix"] - time() <= TIMEOUTS.total_seconds + TIMEOUTS.bridge_margin_seconds


def _pool(journal):
    credential_path = load_pool(TREMEND_KEYS).keys.get(KEY_SLOT)
    if credential_path is None:
        raise PermissionError("Tremend key_01 is unavailable")
    pool = KeyPool(journal / "credential_pool", PoolConfig(1, {KEY_SLOT: credential_path}))
    pool.prepare()
    return pool


def _progress(directory, event):
    if event["phase"] == "http_headers":
        _atomic_once(directory / "http_headers.json", event)
    elif event.get("event_type") in provider.SSE_TERMINAL_EVENTS:
        _atomic_once(directory / "sse_terminal.json", event)


def _failure(directory, record, error):
    safe_retry = (error.retryable and not error.ambiguous and not getattr(error, "reply_identity", None)
                  and not any((directory / name).exists() for name in ("http_headers.json", "sse_terminal.json")))
    terminal = {**record, "status": "RETRYABLE_NOT_PROCESSED" if safe_retry else "PROVIDER_STOP",
                "provider_error": error.code, "ambiguous": error.ambiguous,
                "reply_identity": getattr(error, "reply_identity", None)}
    _atomic_once(directory / "terminal.json", terminal)
    return terminal


def _prepare(request, key, state):
    if request != controller_request(state):
        raise TransportStop("provider request differs from the allowed compact state")
    messages = [{"role": "system", "content": request["instructions"]},
                {"role": "user", "content": canonical(request["state"])}]
    if len(canonical(messages).encode()) + 512 > INPUT_LIMIT:
        raise TransportStop("Light message exceeds the conservative input limit")
    return make_request({"seed": state.binding.seed, "round": (state.binding.budget - L0) // BATCH,
                         "state_sha256": state.state_sha256, "attempt_key": key}, 0, messages, PROFILE)


class _BoundTransport:
    def __init__(self, gateway, state):
        self.gateway, self.state = gateway, state

    def send(self, request, key):
        return self.gateway._execute(request, key, self.state, recover=False)

    def recover(self, request, key):
        return self.gateway._execute(request, key, self.state, recover=True)


def admit_live_state(binding, **inputs):
    """Build from explicitly pre-admitted artifacts and the byte-verified canonical role split."""
    base = REPO / SPLITS
    manifest = _read(base / "split_manifest.json")
    expected = next(record["sha256"] for record in manifest["splits"] if record["outer_seed"] == binding.seed)
    raw = (base / f"row_seed_{binding.seed}.csv").read_bytes()
    if sha256(raw).hexdigest() != expected:
        raise TransportStop("canonical partition file drift")
    roles = {row["sample_id"]: row["role"] for row in csv.DictReader(raw.decode().splitlines())}
    if len(roles) != 4163:
        raise TransportStop("canonical partition row count drift")
    return build_light_state(binding, roles=roles, **inputs)


def freeze_live(journal, scope, route_release, decision_ledger, *, binding, **inputs):
    """Freeze a live decision only for inputs admitted against the canonical split."""
    auth = load_scope(scope)
    state = admit_live_state(binding, **inputs)
    if (auth["mode"] != "light" or state.experiment_lane not in ("prospective", "historical-development")
            or state.state_sha256 not in auth["allowed_state_sha256"]):
        raise TransportStop("state is outside the authorized live Light worklist")
    gateway = _Gateway(journal, auth, route_release)
    decision_ledger.freeze_baselines(state)
    return decision_ledger.freeze_llm(state, _BoundTransport(gateway, state))


def _synthetic_state():
    checksum = digest("lmabo-synthetic-no-data-route-check-v1")
    binding = Binding(157, 429, checksum, checksum, checksum, checksum, checksum, checksum, (1.0, 1.0))
    features = {"budget": {"current": 429, "target": 493, "remaining_rounds": 2, "batch_size": 32},
                "policy_history": {"scientific_eligible": True, "latest": "S", "S_rounds": 3, "N_rounds": 0},
                "scientific": None, "feedback": {"recent": []}}
    return LightState(binding, "mock", canonical(features), checksum)


def run_probe(journal, scope):
    auth = load_scope(scope)
    if auth["mode"] != "probe" or auth["max_physical_attempts"] != 1:
        raise TransportStop("synthetic probe requires its own exactly one-call scope")
    gateway = _Gateway(journal, auth)
    state = _synthetic_state()
    ledger = DecisionLedger(gateway.journal / "probe_decision")
    result = ledger.freeze_llm(state, _BoundTransport(gateway, state))["result"]
    reservations = list(gateway.journal.glob("attempts/*/reservation.json"))
    if result["status"] != "SELECTED" or len(reservations) != 1:
        raise TransportStop("synthetic exact-route probe did not return one schema-valid decision")
    attempt = _read(reservations[0].with_name("terminal.json"))
    release = {"status": "PASS", "profile_sha256": _profile_sha256(), "identity": attempt["identity"],
               "probe_receipt_sha256": digest(attempt), "probe_state_sha256": state.state_sha256,
               "probe_request_sha256": digest(controller_request(state)),
               "credential_binding_sha256": auth["credential_binding_sha256"]}
    _atomic_once(gateway.journal / "route_release.json", release)
    return {"status": "PASS", "route_release_sha256": digest(release), "identity": attempt["identity"],
            "reserved_units": attempt["reserved_units"],
            "usage_estimate_excluding_cache_creation_units": attempt["usage_estimate_excluding_cache_creation_units"],
            "usage": attempt["usage"]}


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("probe",))
    parser.add_argument("--scope", type=Path, required=True)
    parser.add_argument("--journal", type=Path, required=True)
    args = parser.parse_args()
    print(canonical(run_probe(args.journal, args.scope)))


if __name__ == "__main__":
    main()
