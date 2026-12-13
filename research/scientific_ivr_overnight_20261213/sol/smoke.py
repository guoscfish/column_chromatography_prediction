"""Offline smoke. Revalidate the original Astra packets without treating them as Sol replies."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from threadpoolctl import threadpool_limits

from sol_state import (BRIDGE, GPU, GPFS, SEEDS, check, cuda, hist, orig,
                       prior, read, receive, sha, stage_request, transport)


def smoke(seed):
    stage,path,job = stage_request(seed,0)
    p = prior.paths(GPFS,seed,333)
    check(read(p.request)["messages"]==job["messages"] and read(p.request)["binding"]==job["binding"],
          "primary packet is not identical to Task D")
    original = orig._response(p.request.parent,p.request,p.request.parent.name)
    decision = hist.assess(stage,original["text"])
    accepted = read(p.scientific/"proposal_receipt.json")
    with TemporaryDirectory() as temp:
        tmp = Path(temp)/job["job_id"]/"request.json"
        hist.once(tmp,job)
        check(receive(stage,tmp,job)[2]=="WAITING_FOR_PROPOSAL", "empty inbox must stop")
        # Confirm the previous model cannot be accepted on the new route.
        hist.once(tmp.with_name("provider_reply.json"),{**original,"job_id":job["job_id"],"request_sha256":sha(tmp)})
        check(receive(stage,tmp,job)[2]=="UNAVAILABLE_TRANSPORT", "Astra response admitted as Sol")
        if not decision.valid:
            scope,patch_path,patch_job = transport.repair_request(stage,tmp,job,decision,
                {"request_sha256":sha(tmp),"reply_file_sha256":sha(tmp.with_name("provider_reply.json"))})
            archived = p.request.parent.with_name(accepted["job_id"])/"request.json"
            check(patch_job["messages"]==read(archived)["messages"]
                  and patch_job["binding"]["primary_request_sha256"]==sha(tmp), "repair scope drift")
            reply = orig._response(archived.parent,archived,archived.parent.name)
            decision = hist.assess(stage,reply["text"],prior=decision,scope=scope)
    check(decision.valid and all(accepted[k]==v for k,v in decision.receipt().items()),
          "scientific reply validation changed")
    check(hist.llm.memory_after_final(stage,decision,decision.canonical_ids)
          == read(p.scientific/"next_memory.json"), "M2 differs")
    print("PASS",seed,"mirror",sha(path),"archived_repair",accepted["job_id"].endswith("-repair"),
          "zero fits, gradients and API calls",flush=True)


def main(seeds):
    orig.check_inputs()
    _, packages = cuda.legacy_adapter().frozen_inputs()
    transport.admitted_device(prior.paths(GPFS,seeds[0],333).task,packages,GPU,BRIDGE)
    with patch.object(hist.seq.SequentialSeedContext,"fit",side_effect=AssertionError("unexpected fit")), \
         patch.object(cuda,"current_gradient_bank",side_effect=AssertionError("unexpected gradient")),threadpool_limits(2):
        for seed in seeds:
            smoke(seed)


if __name__=="__main__":
    main(SEEDS)
