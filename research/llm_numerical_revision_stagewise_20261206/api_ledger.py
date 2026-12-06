"""Export the stagewise gateway journal without exporting request or response contents."""

from argparse import ArgumentParser
from collections import Counter
import csv
from datetime import datetime, timezone
from decimal import Decimal
import json
from pathlib import Path

from studies.active_learning.pure_llm_v3_20261124.pure_llm_v3.records import file_digest, read

from .gateway import accounting


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--journal", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    rows, reserved = accounting(args.journal)
    auth = read(args.journal / "paid_authorization.json")
    args.output.mkdir(parents=True, exist_ok=True)
    attempts = []
    for row in rows:
        directory = args.journal / "jobs" / row["job_id"]
        terminal = directory / "provider_reply.json"
        reply = read(terminal) if terminal.is_file() else {}
        event_path = directory / "sse_terminal.json"
        event = read(event_path) if event_path.is_file() else {}
        usage = reply.get("usage") or event
        observed_fee = None
        if (isinstance(usage.get("input_tokens"), int) and isinstance(usage.get("output_tokens"), int)
                and 0 <= usage.get("cached_tokens", 0) <= usage["input_tokens"]):
            cached = usage.get("cached_tokens", 0)
            observed_fee = (
                (usage["input_tokens"] - cached) * Decimal(auth["uncached_input_per_million"])
                + cached * Decimal(auth["cached_input_per_million"])
                + usage["output_tokens"] * Decimal(auth["output_per_million"])
            ) / 1_000_000
        staged_qualification = args.journal / "route_qualifications" / f"{row['job_id']}.json"
        if row["job_id"].endswith("-transport-recheck"):
            attempt_kind = "transport_recheck"
        elif row["kind"] == "formal_transport_retry":
            attempt_kind = "transport_recovery"
        else:
            attempt_kind = "repair" if row["attempt"] else "primary"
        attempt = {
            "job_id": row["job_id"],
            "kind": attempt_kind,
            "status": reply.get("status", "pending"),
            "physically_dispatched": (directory / "request_dispatched.json").is_file(),
            "request_sha256": row["request_sha256"],
            "terminal_sha256": file_digest(terminal) if terminal.is_file() else None,
            "reserved_at_utc": row["reserved_at_utc"],
            "initial_reserve_units": row["reserved_units"],
            "budget_charge_units": row["budget_charge_units"],
            "estimated_fee_units": reply.get("estimated_fee_units"),
            "observed_usage_fee_estimate_units": str(observed_fee) if observed_fee is not None else None,
            "used_for_route_qualification": staged_qualification.is_file(),
            "gateway_ledger_verified": reply.get("gateway_ledger_verified", False),
            "input_tokens": usage.get("input_tokens"),
            "cached_tokens": usage.get("cached_tokens"),
            "output_tokens": usage.get("output_tokens"),
            "reasoning_tokens": usage.get("reasoning_tokens"),
            "reported_reasoning_effort": (reply.get("model_identity") or {}).get("reported_reasoning_effort",
                                                                                event.get("reported_reasoning_effort")),
            "failure_code": reply.get("error"),
        }
        attempts.append(attempt)
    if attempts:
        with (args.output / "api_attempts.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(attempts[0]))
            writer.writeheader()
            writer.writerows(attempts)
    summary = {
        "captured_utc": datetime.now(timezone.utc).isoformat(),
        "authorized_units": auth["max_spend_units"],
        "conservative_spend_and_pending_units": str(reserved),
        "remaining_units": str(Decimal(auth["max_spend_units"]) - reserved),
        "completed_fee_estimate_units": str(sum(
            (Decimal(row["estimated_fee_units"]) for row in attempts if row["estimated_fee_units"]), Decimal(0)
        )),
        "physical_requests": sum(row["physically_dispatched"] for row in attempts),
        "route_qualification_requests": sum(row["used_for_route_qualification"] for row in attempts),
        "status_counts": dict(Counter(row["status"] for row in attempts)),
        "attempt_counts": dict(Counter(row["kind"] for row in attempts)),
    }
    (args.output / "api_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
