"""Build an immutable V3 release without copying data, weights, or credentials."""

from __future__ import annotations

import argparse
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import tarfile


ROOT = Path(__file__).resolve().parents[3]
STUDY = Path(__file__).resolve().parent
PREVIOUS = STUDY.parent / "numerical_al_v2_20261127"
QUALIFIED = ROOT / "reports/eit_cuda_three_methods_20261124/evidence/qualification_verified/source_receipt.json"
REFERENCE = PREVIOUS / "receipts/a100_stage_a/full"


def build(output: Path, *, qualification_release: Path | None = None, hardware_parity: Path | None = None) -> str:
    paths = [QUALIFIED, STUDY / "FROZEN_CONFIG.json", *STUDY.glob("*.py")]
    paths.extend(path for path in PREVIOUS.iterdir()
                 if path.is_file() and path.suffix in {".py", ".json", ".sha256"})
    paths.extend(REFERENCE / name for name in (
        "queue_contract.json", "local_response/local_response_audit.json",
    ))
    paths.extend(REFERENCE.glob("windows/*/run_contract.json"))
    paths.extend(REFERENCE.glob("windows/*/completed.json"))
    paths.extend(REFERENCE.glob("windows/*/round_*/round_receipt.json"))
    for name in ("receipt.json", "L333_batches.csv"):
        path = STUDY / "chemical_diagnostics" / name
        if path.is_file():
            paths.append(path)
    payload = {path.relative_to(ROOT).as_posix(): path.read_bytes() for path in sorted(set(paths))}
    if bool(qualification_release) != bool(hardware_parity):
        raise ValueError("bind both the executed qualification release and its passing receipt")
    if hardware_parity is not None:
        receipt = json.loads(hardware_parity.read_text())
        name = (STUDY / "qualify_second_a100.py").relative_to(ROOT).as_posix()
        with tarfile.open(qualification_release) as archive:
            member = archive.getmember(name)
            if not member.isfile():
                raise ValueError("qualification program is not a regular file")
            actual_program = archive.extractfile(member).read()
        if receipt["status"] != "PASS" or sha256(actual_program).hexdigest() != receipt["program_sha256"]:
            raise ValueError("qualification release is not the program behind the passing receipt")
        payload[name] = actual_program
    statement = {name: sha256(data).hexdigest() for name, data in payload.items()}
    payload["release_manifest.json"] = (json.dumps(statement, sort_keys=True, indent=2) + "\n").encode()
    output.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(output, "w") as archive:
        for name, data in payload.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            info.mode = 0o644
            archive.addfile(info, BytesIO(data))
    return sha256(output.read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--qualification-release", type=Path)
    parser.add_argument("--hardware-parity", type=Path)
    args = parser.parse_args()
    print(build(args.output, qualification_release=args.qualification_release, hardware_parity=args.hardware_parity))


if __name__ == "__main__":
    main()
