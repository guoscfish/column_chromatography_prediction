"""Immutable provider job identity and envelope checks shared by the worker and gateway."""

from dataclasses import dataclass
from hashlib import sha256
import re

from studies.active_learning.pure_llm_v3_20261124.pure_llm_v3.frozen_state import SEEDS
from studies.active_learning.pure_llm_v3_20261124.pure_llm_v3.records import digest, dumps
from studies.active_learning.pure_llm_v3_20261124.pure_llm_v3.response_schema import parse_response

KEY_SLOT = "key_01"
WIRE_MODE = "responses_stream"
SERVED_MODEL = "gpt-6.2-astra"
REASONING_EFFORT = "xhigh"
MAX_ROUNDS = {"A1": 10, "P1": 15, "H1": 10}
SHA256 = re.compile(r"[0-9a-f]{64}\Z")
_ADAPTIVE = re.compile(r"a1-adaptive-(\d+)-r(\d+)-(plan|final)(?:-(repair|retry))?\Z")
_SCIENTIFIC = re.compile(r"agent-formal-(P1|H1)-(\d+)-r(\d+)-(plan|submit)(?:-(repair))?\Z")
_JOB_FIELDS = {"job_id", "kind", "binding", "messages", "attempt"}


@dataclass(frozen=True)
class Identity:
    method: str
    seed: int
    round: int
    phase: str
    suffix: str | None

    @property
    def primary(self):
        if self.method == "A1":
            return f"a1-adaptive-{self.seed}-r{self.round}-{self.phase}"
        return f"agent-formal-{self.method}-{self.seed}-r{self.round}-{self.phase}"

    @property
    def name(self):
        return self.primary + (f"-{self.suffix}" if self.suffix else "")

    @property
    def base_message_count(self):
        return 3 if self.phase == "submit" else 2


def job_identity(name):
    adaptive, simple = _ADAPTIVE.fullmatch(name), _SCIENTIFIC.fullmatch(name)
    if adaptive:
        seed, index, phase, suffix = adaptive.groups()
        method = "A1"
    elif simple:
        method, seed, index, phase, suffix = simple.groups()
    else:
        raise ValueError("job is outside the A1/P1/H1 study namespace")
    identity = Identity(method, int(seed), int(index), phase, suffix)
    if identity.name != name or identity.seed not in SEEDS or not 0 <= identity.round < MAX_ROUNDS[method]:
        raise ValueError("job uses an unregistered seed, round or alias")
    return identity


def canonical_bytes(value):
    return (dumps(value, sort_keys=True) + "\n").encode("utf-8")


def load_envelope(name, content, *, canonical=False):
    """Validate scope, roles, declared prompt and packet bytes with no provider imports."""
    identity = job_identity(name)
    request = parse_response(content.decode("utf-8"))
    if (not isinstance(request, dict) or request.keys() != _JOB_FIELDS
            or request["job_id"] != identity.name or request["kind"] != "formal"
            or type(request["attempt"]) is not int or request["attempt"] != int(identity.suffix is not None)):
        raise ValueError("job envelope does not bind its registered physical attempt")
    if canonical and content != canonical_bytes(request):
        raise ValueError("remote job is not an immutable canonical request")
    messages = request["messages"]
    base = identity.base_message_count
    required = base + int(identity.suffix == "repair")
    if (not isinstance(messages, list) or len(messages) != required
            or any(not isinstance(message, dict) or message.keys() != {"role", "content"}
                   or message["role"] != ("system" if i == 0 else "user")
                   or not isinstance(message["content"], str) for i, message in enumerate(messages))):
        raise ValueError("job has unexpected message roles or physical-attempt layout")
    binding = request["binding"]
    packet = parse_response(messages[1]["content"])
    if (not isinstance(packet, dict) or not isinstance(binding, dict)
            or type(binding.get("seed")) is not int or binding["seed"] != identity.seed
            or type(binding.get("round")) is not int or binding["round"] != identity.round
            or binding.get("prompt_sha256") != digest(messages[0]["content"])
            or binding.get("wire_packet_sha256") != digest(packet)
            or binding.get("base_messages_sha256") != digest(messages[:base])):
        raise ValueError("job prompt, wire packet, seed or round differs from its binding")
    if (identity.method == "A1" and binding.get("phase") != identity.phase
            or identity.method != "A1" and binding.get("arm") != identity.method):
        raise ValueError("job method or phase differs from its binding")
    return request, identity, packet, sha256(content).hexdigest()
