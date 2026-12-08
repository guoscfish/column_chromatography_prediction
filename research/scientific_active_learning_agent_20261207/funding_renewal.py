"""Evidence for renewing the existing prepaid 42030 work after an operational cutoff."""

from hashlib import sha256
import subprocess
from time import time

from studies.active_learning.pure_llm_v3_20261124.pure_llm_v3.records import digest, read
from studies.active_learning.pure_llm_v3_20261124.pure_llm_v3.response_schema import parse_response
from studies.active_learning.pure_llm_v3_20261124.pure_llm_v3.transport_manager import TransportStop

from . import budget_amendments as budget, relay
from .provider_jobs import SEEDS


PORT = 42030
GPU_UUID = "GPU-96f867df-160e-9c31-0c4c-de29195f6d70"
PARITY_SHA = "3b9c8f208f90faf63980563d619ab49890993172543b5b841e7a80414df2cd40"
_PARITY = ("/1/column_chromatography_prediction/scientific_active_learning_agent_20261207/"
           f"experiment/hardware/{GPU_UUID}/hardware_parity.json")
_REMOTE_PYTHON = "/1/column_chromatography_prediction/environment/venv/bin/python"
_ROLLING_SECONDS = 2 * 60 * 60
_APPROVALS = {
    "prepaid_only": {"line": 3175, "utc": "2026-12-08T03:52:11.846Z",
                     "sha256": "ebb20194ecee10f46e5ca18a96f1aa60eb316d707e4460e8974583122a6c42b7"},
    "continue_42030": {"line": 4307, "utc": "2026-12-08T07:35:40.487Z",
                       "sha256": "60ab00ed448f2ef0ad6b27afc102dbcd864d15ea3d901674550f3f787568b510"},
}
_GPU_EVIDENCE = {"host": relay.HOST, "port": PORT, "gpu_index": 0, "gpu_uuid": GPU_UUID,
                 "hardware_parity_sha256": PARITY_SHA, "passed_seeds": list(SEEDS), "test_truth_access_count": 0}
_PROBE = """from hashlib import sha256
import json, subprocess, sys
from pathlib import Path

raw = Path(sys.argv[1]).read_bytes()
parity = json.loads(raw)
uuid = subprocess.run(['nvidia-smi', '--query-gpu=uuid', '--format=csv,noheader', '-i', '0'],
                      timeout=10, check=True, capture_output=True, text=True).stdout.strip()
if parity.get('status') != 'PASS' or parity.get('gpu_uuid') != uuid:
    raise SystemExit('GPU 0 does not match the passed parity receipt')
print(json.dumps({'gpu_uuid': uuid, 'hardware_parity_sha256': sha256(raw).hexdigest(),
                  'passed_seeds': parity['passed_seeds'], 'test_truth_access_count': parity['test_truth_access_count']}))
"""


def _verify_transcript(transcript):
    expected = {entry["line"]: entry for entry in _APPROVALS.values()}
    captured = set()
    with transcript.open("rb") as source:
        for line_number, packet in enumerate(source, 1):
            if line_number in expected:
                entry = expected[line_number]
                if sha256(packet).hexdigest() != entry["sha256"]:
                    raise ValueError("the explicit user approval record is missing or changed")
                captured.add(line_number)
            if line_number == max(expected):
                break
    if captured != expected.keys():
        raise ValueError("the transcript lacks both user approval records")


def capture(previous, transcript, *, platform_cutoff=None):
    """Read the approved scope and freshly check the exact active device over the trusted SSH route."""
    _verify_transcript(transcript)
    try:
        reply = subprocess.run(relay.ssh_command(PORT, [_REMOTE_PYTHON, "-c", _PROBE, _PARITY]),
                               check=True, capture_output=True, text=True, timeout=45).stdout
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as error:
        raise TransportStop(relay._exchange_failure(error)) from None
    observed = int(time())
    device = {"host": relay.HOST, "port": PORT, "gpu_index": 0, **parse_response(reply)}
    if device != _GPU_EVIDENCE:
        raise ValueError("live GPU 0 evidence differs from the qualified 42030 device and parity")
    rolling = observed + _ROLLING_SECONDS
    return {"format": "funded-42030-renewal-v1", "previous_authorization_sha256": digest(previous),
            "user_approvals": _APPROVALS, "gpu": device, "observed_unix": observed,
            "platform_cutoff_unix": platform_cutoff,
            "operational_cutoff_unix": min(rolling, platform_cutoff) if platform_cutoff is not None else rolling}


def validate(proof, new, previous, *, now):
    """Bind only a time renewal inside the existing scientific and cumulative paid limits."""
    if (not isinstance(proof, dict) or proof.keys() != {
        "format", "previous_authorization_sha256", "user_approvals", "gpu", "observed_unix",
        "platform_cutoff_unix", "operational_cutoff_unix",
    } or proof["format"] != "funded-42030-renewal-v1" or proof["user_approvals"] != _APPROVALS
       or proof["gpu"] != _GPU_EVIDENCE or proof["previous_authorization_sha256"] != digest(previous)
       or type(proof["observed_unix"]) is not int
       or not 0 <= now - proof["observed_unix"] <= budget.BALANCE_MAX_AGE_SECONDS):
        raise ValueError("renewal requires explicit user scope and fresh proof for the exact 42030 GPU")
    platform = proof["platform_cutoff_unix"]
    rolling = proof["observed_unix"] + _ROLLING_SECONDS
    if platform is not None and type(platform) is not int:
        raise ValueError("the optional earlier platform cutoff must be a Unix timestamp")
    maximum = min(rolling, platform) if platform is not None else rolling
    if (proof["operational_cutoff_unix"] != maximum or new["authorization_expires_unix"] != maximum
            or maximum <= max(now, previous["authorization_expires_unix"])):
        raise ValueError("the successor must extend the prior cutoff within the verified rolling or platform window")
    if (new["methods"] != previous["methods"] or new["max_physical_attempts"] > previous["max_physical_attempts"]
            or budget._units(new["max_spend_units"]) > budget._units(previous["max_spend_units"])):
        raise ValueError("a time renewal must preserve the worklist and existing cumulative paid limits")


def load(journal, auth):
    identifier = auth[budget.CHECKPOINT][budget.RENEWAL]
    if not budget._is_hash(identifier):
        raise ValueError("renewal proof digest is malformed")
    path = journal / "authorization_renewals" / f"{identifier}.json"
    proof = read(path)
    if digest(proof) != identifier:
        raise ValueError("renewal proof differs from its authorization binding")
    return proof


def validate_link(proof, new, previous, *, now):
    old_identifier = previous.get(budget.CHECKPOINT, {}).get(budget.RENEWAL)
    if old_identifier is not None and old_identifier == digest(proof):
        if (new["authorization_expires_unix"] != previous["authorization_expires_unix"]
                or new["authorization_expires_unix"] != proof["operational_cutoff_unix"]
                or new["methods"] != previous["methods"]):
            raise ValueError("a budget-only amendment must carry the verified runtime and worklist unchanged")
        return
    validate(proof, new, previous, now=now)


def require_runtime(proof, *, port, gpu_uuid, deadline, snapshot=None):
    if (port, gpu_uuid) != (PORT, GPU_UUID) or deadline > proof["operational_cutoff_unix"]:
        raise ValueError("coordinator runtime differs from the exact authorized 42030 device or cutoff")
    if snapshot is not None and snapshot.get("hardware_parity_sha256") != PARITY_SHA:
        raise ValueError("current 42030 GPU parity differs from the renewal proof")
