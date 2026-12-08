"""Keep the original study contract and seal qualified hardware transitions."""

import re

from studies.active_learning.pure_llm_v3_20261124.pure_llm_v3.records import digest, file_digest, once, read


def seal_device_contract(output, filename, contract, *, operational_file=None):
    original = output / filename
    if not original.exists():
        once(original, contract)
        return original

    previous = read(original)
    if previous == contract:
        return original

    uuid = contract.get("gpu_uuid", "")
    if not re.fullmatch(r"GPU-[0-9a-f-]{36}", uuid):
        raise ValueError("expected the verified physical GPU UUID")

    def scientific_binding(record):
        binding = {key: value for key, value in record.items()
                   if key not in {"gpu_uuid", "hardware_parity_sha256", "basis"}}
        if operational_file:
            for field in ("code", "software"):
                if field in binding:
                    binding[field] = {key: value for key, value in binding[field].items()
                                      if key != operational_file}
        return binding

    if scientific_binding(previous) != scientific_binding(contract):
        raise RuntimeError(f"scientific protocol differs from the original {filename}")
    path = output / "hardware" / uuid / "contracts" / filename
    record = {**contract, "original_contract_sha256": file_digest(original)}
    if path.is_file():
        device = read(path)
        if device != record:
            if not operational_file or any(device.get(key) != record.get(key) for key in (
                "gpu_uuid", "hardware_parity_sha256", "basis", "original_contract_sha256",
            )) or scientific_binding(device) != scientific_binding(record):
                raise RuntimeError(f"qualification differs from the existing device contract {filename}")
            record["previous_device_contract_sha256"] = file_digest(path)
            path = path.parent / "operational" / digest(record) / filename
    once(path, record)
    return path


def seal_refit_device(output, fit_path, method, seed, round_index, gpu, parity):
    fit = read(fit_path)
    if (fit["seed"], fit["round"], fit["test_truth_access_count"]) != (seed, round_index, 0):
        raise RuntimeError("the newly sealed fit does not match the device receipt scope")
    record = {"method": method, "seed": seed, "round": round_index, "gpu_uuid": gpu,
              "fit_receipt": str(fit_path.relative_to(output)), "fit_receipt_sha256": file_digest(fit_path),
              "hardware_parity_sha256": file_digest(parity) if parity is not None else None,
              "test_truth_access_count": 0}
    once(output / "hardware" / gpu / "refits" / f"{method}-{seed}-r{round_index:02d}.json", record)
