"""Restore and privately stage the first Scientific packet from an archived IVR L429."""

import argparse
import csv
import gzip
from io import StringIO
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

from threadpoolctl import threadpool_limits

from studies.active_learning.pure_llm_v3_20261124.pure_llm_v3.frozen_state import FrozenState

from .numerical_short_window import admitted_device, cuda, history, original, physical_lease, seq
from .scientific_switch import restore_numeric_origin, stage_scientific


def stage_seed(args, gpu):
    base = args.source / "phase_D" / "rounds"
    numeric = base / f"A-{args.seed}"
    archive = history.read(args.admission)
    if archive["archive_contract_sha256"]["task_d"] != history.sha(args.source / "contract.json"):
        raise ValueError("archive admission belongs to a different Task D source")
    entry, = [r for r in archive["states"] if r["seed"] == args.seed and r["origin"] == "N"]
    if entry["archive_status"] != "VERIFIED":
        raise ValueError("numeric origin is absent from the verified archive")

    output = args.output / f"seed_{args.seed}"
    output.mkdir(mode=0o700, parents=True, exist_ok=True)
    if (output / "staged.json").exists():
        receipt = history.read(output / "staged.json")
        if (history.sha(output / "private_request.json") != receipt["request_file_sha256"]
                or history.sha(output / "private_state.json") != receipt["state_file_sha256"]
                or receipt["archive_admission_sha256"] != history.sha(args.admission)):
            raise ValueError("previously staged packet has changed")
        print(receipt, flush=True)
        return

    context = seq.SequentialSeedContext(args.seed, original.admission.formal_partition(args.seed),
                                        output / "context", original.PREREG)
    anchor = FrozenState(**history.read(base / f"B-{args.seed}" / "round_00" / "llm_state.json"))
    terminal = numeric / "round_03"
    fit_path = terminal / "fit_receipt.json"
    fit = history.read(fit_path)
    if history.sha(fit_path) != entry["task_d_fit_nodes"]["429"]["fit_receipt_sha256"]:
        raise ValueError("L429 source fit changed")
    source_pool = original.phase_integrity.checked_array(terminal, fit, "unlabeled_indices")
    order = context.ids(source_pool)
    weights = terminal / "model" / "best.pt"
    checkpoint = history.sha(weights)
    if (checkpoint != fit["fit"]["checkpoint_sha256"]
            or fit["pool_ids_hash"] != original.stable_hash(order)):
        raise ValueError("L429 candidate checkpoint or order changed")

    predictor = original.load_model(weights, fit["fit"]["checkpoint_state_hash"])
    q = cuda.predict(predictor, context, source_pool)
    stream = StringIO(newline="")
    writer = csv.writer(stream)
    writer.writerow(("sample_id", *original.PRED_COLUMNS))
    writer.writerows((key, *values) for key, values in zip(order, q, strict=True))
    predictions = output / "predictions.csv.gz"
    packed = gzip.compress(stream.getvalue().encode(), mtime=0)
    if predictions.exists():
        if predictions.read_bytes() != packed:
            raise ValueError("staged candidate predictions differ on retry")
    else:
        with NamedTemporaryFile(dir=output, delete=False) as temporary:
            temp = Path(temporary.name)
            try:
                temporary.write(packed)
                temporary.flush()
                temp.replace(predictions)
            finally:
                temp.unlink(missing_ok=True)
    store = context.new_method_store()
    revealed = []

    def read_revealed(ids):
        # restore_numeric_origin verifies each archived reveal seal before calling this reader.
        revealed.extend(ids)
        store.freeze_acquisitions(revealed)
        return store.reveal(ids, "after_acquisition_fit")

    binding = {"checkpoint_sha256": checkpoint, "ordered_u_sha256": fit["pool_ids_hash"],
               "predictions_sha256": history.sha(predictions)}
    state, memory = restore_numeric_origin(anchor, numeric, context.data.sample_id.to_numpy(dtype=str),
                                           archive_admission=entry, predictions_path=predictions,
                                           prediction_binding=binding, read_revealed=read_revealed)
    packet = stage_scientific(args.data_root, state, endpoint_scales=context.preprocessing["target_scales"],
                              memory=memory)
    private = output / "private_request.json"
    history.once(private, {"messages": packet.messages, "binding": packet.binding})
    state_path = output / "private_state.json"
    history.once(state_path, {"state": vars(state), "memory": memory})
    receipt = {"status": "STAGED_ONLY", "seed": args.seed, "budget": fit["active_labels"], "physical_gpu_uuid": gpu,
               "source_checkpoint_sha256": checkpoint, "archive_admission_sha256": history.sha(args.admission),
               "request_file_sha256": history.sha(private), "state_file_sha256": history.sha(state_path),
               "schema_version": packet.schema,
               "verified_archive_observations": len(revealed), "new_labels": 0, "new_fits": 0, "api_requests": 0,
               "test_truth_access_count": 0}
    history.once(output / "staged.json", receipt)
    print(receipt, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("source", "data-root", "output", "admission", "parity", "lease-root"):
        parser.add_argument(f"--{field}", type=lambda value: Path(value).resolve(), required=True)
    parser.add_argument("--gpu", type=int, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", choices=history.SEEDS, required=True)
    args = parser.parse_args()
    if (args.output.is_relative_to(args.source) or args.source.is_relative_to(args.output)
            or len(set(args.seeds)) != len(args.seeds)):
        parser.error("seeds must be unique and output must be disjoint from Task D")
    os.umask(0o077)
    gpu = cuda.bind_cuda_before_runtime(args.gpu)
    original.check_inputs()
    legacy = cuda.legacy_adapter()
    _, packages = legacy.frozen_inputs()
    admitted_device(args.source, packages, gpu, args.parity)
    locks = list(args.lease_root.glob("physical-gpu-*.lock"))
    if args.lease_root.name != gpu or len(locks) != 1 or not locks[0].is_file():
        parser.error("the lock must be the canonical physical GPU lock")
    with physical_lease(locks[0], gpu):
        device = legacy.configure_device()
        cuda.verified_cuda_uuid(device, gpu)
        with legacy.cuda_adapter(device), threadpool_limits(2):
            for seed in args.seeds:
                args.seed = seed
                stage_seed(args, gpu)


if __name__ == "__main__":
    main()
