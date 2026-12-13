"""Create immutable Sol envelopes from admitted Task D L333 requests. No label store."""
import hashlib
import json
import os
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile

SEEDS = (157,887,2357,6101,12203)
HASHES = {
    157: "c17bd79fc12bf89bd3160e11d13787010abc43985965cd794de9168ed2d96581",
    887: "14b8519e2c7f49227be0938161e448ee350b3ccf929ee192fe2e56c06ab71755",
    2357: "2f65bbba9d92ada313d9cb542204ef30da61909088a0828c400baad3054a06e3",
    6101: "ac5089d49daf2d7036fa73edee376b3f1ee0ccac1192bfb24796b0ff205b4a7a",
    12203: "2bf031933c7c3d659c818daa178d10413acc1cfd51ef3deb2a31fceba2a9d59b",
}


def check(condition, message):
    if not condition:
        raise RuntimeError(message)


def job_id(seed, index):
    check(seed in SEEDS and index in range(10), "out-of-study seed or round")
    draw=os.environ["DRAW"]
    check(draw in ("a","b") and index==0,"only A/B first step")
    return f"sol-pair-{seed}-r0-{draw}"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def encode(value):
    return json.dumps(value, sort_keys=True, separators=(",",":"),allow_nan=False).encode()


def seal(path, value):
    path.parent.mkdir(exist_ok=True, parents=True,mode=0o700)
    data = encode(value)+b"\n"
    with NamedTemporaryFile(dir=path.parent) as temp:
        temp.write(data)
        temp.flush()
        os.fsync(temp.fileno())
        try:
            os.link(temp.name, path)
        except FileExistsError:
            check(path.read_bytes()==data, "immutable packet changed")


def stage_first(seed, dest):
    old_id = f"d-formal-shared-{seed}-r0"
    request = Path(os.environ["SOURCE"])/"outbox"/old_id/"request.json"
    audit = Path(os.environ["R"])/"revision_audit"/"L333"/f"seed_{seed}"/"decision.json"
    archived = json.loads(audit.read_bytes())["source"]
    check(sha(request)==HASHES[seed]==archived["original_request_sha256"], "Task D request hash changed")
    old = json.loads(request.read_bytes())
    binding = old["binding"]
    check(old["job_id"]==old_id and old["attempt"]==0 and old["kind"]=="formal"
          and request.read_bytes()==encode(old)+b"\n" and binding["seed"]==seed and binding["round"]==0
          and binding["schema_version"]==binding["prompt_version"]=="4g-scientific-b32-v1"
          and binding["arm"]=="Task-D-LLM-proposal"
          and binding["checkpoint_sha256"]==archived["start_checkpoint_sha256"]
          and binding["base_messages_sha256"]==hashlib.sha256(encode(old["messages"])).hexdigest()
          and binding["wire_packet_sha256"]==hashlib.sha256(encode(json.loads(old["messages"][1]["content"]))).hexdigest(),
          "Task D scientific prompt or checkpoint mismatch")
    name = job_id(seed,0)
    path = dest/"outbox"/name/"request.json"
    seal(path, {**old,"job_id":name})
    ready = dict(job_id=name, seed=seed, round=0, request_sha256=sha(path),
                 original_request_sha256=sha(request), checkpoint_sha256=binding["checkpoint_sha256"],
                 test_truth_access_count=0)
    seal(path.with_name("ready.json"),ready)
    return ready


if __name__=="__main__":
    os.umask(0o077)
    for seed in (SEEDS if sys.argv[1]=="all" else [int(sys.argv[1])]):
        print(json.dumps(stage_first(seed,Path(os.environ["SOL"])),sort_keys=True))
