"""Extract only whitelisted IVR-state arrays and receipts from the V3 cache."""
from __future__ import annotations

import argparse
from pathlib import Path
import re
from shutil import copyfileobj
import tarfile

ROUTE = re.compile(r"trajectories_a100/rounds/gradient_ivr32-(157|887|2357|6101|12203)/round_(0[3-9]|10)/(.+)")
MEMBERS = {
    "fit_receipt.json", "selection_receipt.json", "validation_predictions.npy",
    "validation_indices.npy", "labeled_indices.npy", "unlabeled_indices.npy",
    "latent.npy", "reveal_receipt.json", "acquisition_artifacts/gradient_bank.npy", "acquisition_artifacts/contract.json",
}


def extract(archive, output):
    count = 0
    with tarfile.open(archive, "r|gz") as stream:
        for member in stream:
            match = ROUTE.fullmatch(member.name)
            if not member.isfile() or match is None or match[3] not in MEMBERS:
                continue
            destination = output / member.name
            destination.parent.mkdir(parents=True, exist_ok=True)
            with destination.open("xb") as writer:
                copyfileobj(stream.extractfile(member), writer)
            count += 1
    print(f"{count} whitelisted members written")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    extract(args.archive, args.output)
