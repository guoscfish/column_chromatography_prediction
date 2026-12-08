"""Bind Tremend's read-only usage charges to exact local physical requests."""

from collections import defaultdict
from decimal import Decimal, InvalidOperation
import re

from studies.active_learning.pure_llm_v3_20261124.pure_llm_v3.records import file_digest, read

from .provider_jobs import KEY_SLOT, SHA256


LOG_URL = "https://maas.tremend.ai/api/log/token"
QUOTA_PER_UNIT = 500_000
CONSUME = 2
_ORIGINAL_BALANCE = re.compile(r"Same-host /api/usage/token/ returned (\d+) available account quota; "
                               r"/api/status returned 500000 raw units per provider unit")


def quota_units(quota):
    return format(Decimal(quota) / QUOTA_PER_UNIT, "f")


def _request_id(value):
    return isinstance(value, str) and 0 < len(value) <= 128 and not any(c.isspace() for c in value)


def local_requests(journal):
    """Return immutable header/reply anchors for the qualified key only."""
    jobs = journal / "jobs"
    if not jobs.is_dir():
        raise ValueError("cannot find the local physical-call journal")
    requests = defaultdict(list)
    for reservation_path in sorted(jobs.glob("*/reservation.json")):
        attempt = reservation_path.parent
        headers_path = attempt / "http_headers.json"
        reply_path = attempt / "provider_reply.json"
        if not headers_path.is_file() or not reply_path.is_file():
            continue
        reservation, headers, reply = map(read, (reservation_path, headers_path, reply_path))
        request_id = headers.get("oneapi_request_id")
        request_sha = reservation.get("request_sha256")
        if (not _request_id(request_id) or not isinstance(request_sha, str) or not SHA256.fullmatch(request_sha)
                or headers.get("http_status") != 200
                or (headers.get("provider_request_id"), reply.get("provider_request_id")) != (request_id, request_id)
                or (reservation.get("credential_slot"), reply.get("key_slot")) != (KEY_SLOT, KEY_SLOT)
                or (reservation.get("job_id"), reply.get("job_id")) != (attempt.name, attempt.name)
                or reply.get("request_sha256") != request_sha):
            continue
        requests[request_id].append({
            "job_id": attempt.name, "request_sha256": request_sha, "request_id": request_id,
            "upstream_request_id": headers.get("upstream_request_id"),
            "reservation_sha256": file_digest(reservation_path), "http_headers_sha256": file_digest(headers_path),
            "provider_reply_sha256": file_digest(reply_path),
        })
    return requests


def match_debits(envelope, requests, body_sha256, observed):
    """Keep a debit only when one consume row identifies one local physical call."""
    if not isinstance(envelope, dict) or envelope.get("success") is not True or not isinstance(envelope.get("data"), list):
        raise ValueError("Tremend did not return a valid token-scoped usage log")
    by_request = defaultdict(list)
    for row in envelope["data"]:
        if isinstance(row, dict) and _request_id(row.get("request_id")) and row["request_id"] in requests:
            by_request[row["request_id"]].append(row)

    verified = {}
    for request_id, anchors in requests.items():
        rows = by_request[request_id]
        if len(anchors) != 1 or len(rows) != 1:
            continue
        anchor, row = anchors[0], rows[0]
        quota, created = row.get("quota"), row.get("created_at")
        if (type(row.get("type")) is not int or row["type"] != CONSUME
                or type(quota) is not int or not 0 <= quota <= 2**63 - 1
                or type(created) is not int or not 0 < created <= observed
                or (anchor["upstream_request_id"] and row.get("upstream_request_id") != anchor["upstream_request_id"])):
            continue
        verified[anchor["job_id"]] = {
            **anchor, "provider": "tremend", "endpoint": LOG_URL, "observed_unix": observed,
            "log_body_sha256": body_sha256, "log_created_unix": created,
            "log_type": CONSUME, "quota": quota, "posted_units": quota_units(quota),
        }
    return verified


def reconcile_wallet(journal, current_wallet_quota, debits):
    """Independently check that the pre-study wallet lost the amount in the debit rows."""
    from . import recovered_gateway as recovered

    if (journal / recovered.MARKER).is_file():
        recovered.load(journal)
        starting = recovered.OPENING_WALLET_QUOTA
        wallet_debit = starting - current_wallet_quota
        matched_debit = sum(row["quota"] for row in debits.values())
        return {"reconciled": wallet_debit == matched_debit, "opening_archive_sha256": recovered.SOURCE_SHA,
                "opening_wallet_quota": starting, "current_wallet_quota": current_wallet_quota,
                "wallet_debited_quota": wallet_debit, "matched_debit_quota": matched_debit}
    initial = journal / "paid_authorization.json"
    if not initial.is_file():
        return {"reconciled": False, "reason": "opening wallet evidence is unavailable"}
    authorization = read(initial)
    match = _ORIGINAL_BALANCE.fullmatch(str(authorization.get("balance_evidence", "")))
    if match is None:
        return {"reconciled": False, "reason": "opening authorization did not record the raw wallet quota"}
    starting_quota = int(match[1])
    try:
        initial_units = Decimal(authorization["available_balance_units"])
    except (KeyError, TypeError, InvalidOperation):
        return {"reconciled": False, "reason": "opening wallet units are invalid"}
    if initial_units != Decimal(quota_units(starting_quota)):
        return {"reconciled": False, "reason": "opening wallet units and raw quota disagree"}
    wallet_debit = starting_quota - current_wallet_quota
    matched_debit = sum(row["quota"] for row in debits.values())
    return {"reconciled": wallet_debit == matched_debit, "opening_authorization_sha256": file_digest(initial),
            "opening_wallet_quota": starting_quota, "current_wallet_quota": current_wallet_quota,
            "wallet_debited_quota": wallet_debit, "matched_debit_quota": matched_debit}
