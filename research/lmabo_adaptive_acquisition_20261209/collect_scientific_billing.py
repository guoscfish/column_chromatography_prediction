"""Export a private Scientific journal's aggregate cost and attempt identities."""

import argparse
from decimal import Decimal
from hashlib import sha256
import json
from pathlib import Path


def read(path):
    return json.loads(path.read_text()) if path.is_file() else {}


def summarize(journal):
    rows = []
    for reservation in sorted((journal / "jobs").glob("*/reservation.json")):
        folder = reservation.parent
        original = read(reservation)
        outcome = read(folder / "attempt_reply.json")
        debit = read(folder / "debit.json")
        if debit and debit["reservation_sha256"] != sha256(reservation.read_bytes()).hexdigest():
            raise ValueError(f"billing receipt drift at {folder.name}")
        if outcome and outcome["request_sha256"] != original["request_sha256"]:
            raise ValueError(f"attempt request drift at {folder.name}")
        rows.append({
            "physical_job_id": folder.name,
            "job_id": original["job_id"],
            "request_sha256": original["request_sha256"],
            "provider_status": outcome.get("status", "AWAITING_COMPLETION"),
            "transport_error": outcome.get("error"),
            "model": outcome.get("model"),
            "reasoning_effort": (outcome.get("model_identity") or {}).get("reported_reasoning_effort"),
            "usage": outcome.get("usage"),
            "posted_units": debit.get("posted_units"),
            "reserved_units": original["budget_charge_units"],
            "debit_evidence_sha256": debit.get("log_body_sha256"),
        })
    return {
        "physical_scientific_attempts": len(rows),
        "completed_responses": sum(r["provider_status"] == "completed" for r in rows),
        "repair_attempts": sum(r["job_id"].endswith("-repair") for r in rows),
        "transport_recoveries": sum(r["physical_job_id"].endswith("-transport-recovery") for r in rows),
        "settled_scientific_units": str(sum((Decimal(r["posted_units"]) for r in rows if r["posted_units"] is not None),
                                            Decimal(0))),
        "unsettled_scientific_reserve_units": str(sum((Decimal(r["reserved_units"]) for r in rows
                                                     if r["posted_units"] is None), Decimal(0))),
        "rows": rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--journal", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(summarize(args.journal), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
