"""Apply the archived five-seed L685 parity checks to the third physical A100."""

from __future__ import annotations

import argparse
from pathlib import Path
from unittest.mock import patch

from src.qgeognn_al.artifacts import sha256_file

from . import qualify_second_a100 as previous
from .admission import gpu_key, read_json, require


THIRD_A100 = "GPU-ddb75af5-60b6-2a55-cdb6-28a0087f182e"
SHARED_PROGRAM_SHA256 = "8388d613aef831717eb1a16e92ee0e974a447f0fd73a031f670b0eb021bc1b04"


def qualify(args):
    shared = sha256_file(Path(previous.__file__))
    require(shared == SHARED_PROGRAM_SHA256, "archived second-A100 qualifier bytes changed")
    program = sha256_file(Path(__file__))
    contract_path = args.output / "parity_run_contract.json"
    final_path = args.output / "hardware_parity.json"
    if contract_path.is_file():
        existing = read_json(contract_path)
        require(gpu_key(existing["gpu_uuid"]) == gpu_key(THIRD_A100)
                and existing["program_sha256"] == program and existing["shared_program_sha256"] == shared,
                "output already belongs to a different qualification")
    write_original = previous.seq._write_json_once

    def write_bound(path, value):
        if path in (contract_path, final_path):
            require(value["program_sha256"] == shared and gpu_key(value["gpu_uuid"]) == gpu_key(THIRD_A100),
                    "parity output does not bind the shared implementation and third GPU")
            value = {**value, "program_sha256": program, "shared_program_sha256": shared, "formal_main_fits": 0}
        write_original(path, value)

    def print_progress(message, **kwargs):
        if message.startswith("42002 "):
            message = "42035 " + message.removeprefix("42002 ")
        print(message, **kwargs)

    # Alter only routing and receipt provenance in this process. The qualified
    # code, training, source admission and numerical gates retain their bytes.
    with (patch.object(previous, "SECOND_A100", THIRD_A100),
          patch.object(previous, "print", print_progress, create=True),
          patch.object(previous.seq, "_write_json_once", write_bound)):
        return previous.qualify(args)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("run-root", "stage-a", "anchor-root", "lease-root", "output"):
        parser.add_argument(f"--{option}", type=lambda path: Path(path).resolve(), required=True)
    parser.add_argument("--gpu", type=int, required=True)
    return qualify(parser.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
