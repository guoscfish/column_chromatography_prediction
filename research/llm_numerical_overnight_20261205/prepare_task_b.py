"""Build the Task B input packet from the audited Git archive and numerical checkpoints."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import tarfile
from tempfile import TemporaryDirectory


PROJECT = Path(__file__).resolve().parents[2]
EVIDENCE = PROJECT / "research/purellm_followup_20261205/stagewise_anchor_evidence.json"
V4 = PROJECT / "studies/active_learning/numerical_al_v4_method_improvement_20261202"
HISTORY_L525 = ("best.pt", "predictions.csv.gz", "fit_audit.json", "fit_scope.json",
                "validation_metrics.json", "fit_device.json")


def digest(content):
    return hashlib.sha256(content).hexdigest()


def file_digest(path):
    checksum = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            checksum.update(block)
    return checksum.hexdigest()


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def git_file(evidence, relative):
    name = f"{evidence['archive_commit']}:{evidence['archive_root']}/{relative}"
    return subprocess.check_output(["git", "show", name], cwd=PROJECT)


def history_inputs(root, evidence, seed_record, archive_hashes):
    seed = seed_record["seed"]
    expected = seed_record["historical_purellm_A7_M2_with_external_repairs"]
    member_root = f"seed_{seed}"
    choices_path = f"selections/{member_root}_accepted_rounds.jsonl"
    source_choices = git_file(evidence, choices_path)
    require(digest(source_choices) == archive_hashes[choices_path], f"{seed}: selection archive hash")
    choices = [json.loads(line) for line in source_choices.splitlines()][:15]
    keep = {f"{member_root}/L525/fit/{name}": name for name in HISTORY_L525}
    keep |= {f"{member_root}/L{budget}/{name}": f"L{budget}_{name}"
             for budget in range(365, 526, 32) for name in ("authorized_feedback.json", "batch_freeze.json")}
    archive = f"archives/{member_root}_fits_00-12.tar.gz"
    root.mkdir(parents=True)
    with TemporaryDirectory() as temporary:
        source = Path(temporary) / "history.tar.gz"
        source.write_bytes(git_file(evidence, archive))
        require(file_digest(source) == archive_hashes[archive] == expected["archive_shards"][archive],
                f"{seed}: historical fit archive hash")
        with tarfile.open(source, mode="r|gz") as entries:
            for entry in entries:
                if entry.name in keep:
                    with (root / keep[entry.name]).open("xb") as target:
                        shutil.copyfileobj(entries.extractfile(entry), target)
    require(file_digest(root / "best.pt") == expected["checkpoint_sha256"], f"{seed}: historical weights")
    require(len(choices) == 15, f"{seed}: history must have six incoming and nine continuation batches")
    for index, choice in enumerate(choices):
        budget = 333 + (index + 1) * 32
        require((choice["seed"], choice["labels_after"], choice["provenance"]["split_sha256"])
                == (seed, budget, seed_record["split_file_sha256"]), f"{seed}: history identity L{budget}")
    (root / "choices.json").write_text(json.dumps(choices, indent=2) + "\n")


def numerical_inputs(root, source, seed_record):
    seed = seed_record["seed"]
    expected = seed_record["current_U_gradient_IVR_own_path"]
    window = source / "rounds" / f"gradient_ivr32-{seed}" / "round_06"
    root.mkdir(parents=True)
    shutil.copyfile(PROJECT / expected["phase_A_fit_receipt"], root / "v4_fit_receipt.json")
    files = {
        "model/best.pt": "best.pt",
        "labeled_indices.npy": "labeled_indices.npy",
        "unlabeled_indices.npy": "unlabeled_indices.npy",
        "selection_receipt.json": "v3_selection_receipt.json",
    }
    for origin, target in files.items():
        shutil.copyfile(window / origin, root / target)
    for name, key in (("best.pt", "L525_checkpoint_sha256"),
                      ("v4_fit_receipt.json", "phase_A_fit_receipt_sha256"),
                      ("v3_selection_receipt.json", "L525_B32_selection_receipt_sha256")):
        require(file_digest(root / name) == expected[key], f"{seed}: numerical source {name}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--numerical-source", type=Path, required=True)
    args = parser.parse_args()
    evidence = json.loads(EVIDENCE.read_text())
    archive_hashes = {name.strip("*"): value for value, name in
                      (line.split(maxsplit=1) for line in git_file(evidence, "SHA256SUMS").decode().splitlines())}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    require(not args.output.exists(), "use an unused Task B packet path")
    with TemporaryDirectory(dir=args.output.parent) as stage:
        packet = Path(stage) / "packet"
        packet.mkdir()
        shutil.copyfile(EVIDENCE, packet / "stagewise_anchor_evidence.json")
        shutil.copyfile(V4 / "receipts/phase_A_contract.json", packet / "numerical_v4_contract.json")
        shutil.copyfile(V4 / "results/per_round.csv", packet / "numerical_v4_per_round.csv")
        shutil.copyfile(PROJECT / "reports/PURELLM_A7_EXTERNAL_INTERVENTION_AUDIT_20261130.md",
                        packet / "historical_intervention_audit.md")
        curves = git_file(evidence, "learning_curves.csv")
        require(digest(curves) == archive_hashes["learning_curves.csv"], "historical learning curves hash")
        (packet / "historical_learning_curves.csv").write_bytes(curves)
        for item in evidence["seeds"]:
            folder = packet / f"seed_{item['seed']}"
            history_inputs(folder / "historical", evidence, item, archive_hashes)
            numerical_inputs(folder / "numerical", args.numerical_source, item)
        paths = {str(path.relative_to(packet)): file_digest(path) for path in sorted(packet.rglob("*"))
                 if path.is_file()}
        (packet / "manifest.json").write_text(json.dumps(paths, indent=2) + "\n")
        packet.replace(args.output)
    print(f"Task B input packet sealed at {args.output}")


if __name__ == "__main__":
    main()
