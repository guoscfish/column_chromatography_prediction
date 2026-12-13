"""One step from true S L397. Reuse the previous audited IVR transition unchanged."""
import argparse
import fcntl
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import time
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from threadpoolctl import threadpool_limits
from research.scientific_ivr_complementarity_20261212 import revision_replay as archive
from research.scientific_ivr_overnight_20261213.s1n import extend as s1
from . import guard
from .guard import require,match,SEEDS,BUDGETS,START,END

orig,hist,seq,v3,v4,cuda = s1.original,s1.history,s1.seq,s1.v3,s1.v4,s1.cuda
sha,read,once = s1.sha,s1.read,s1.once
HERE = Path(__file__).resolve().parent
HOME = archive.GPFS/"scientific_ivr_generalization_20261213/crossover"
TASK = Path(os.environ["SOURCE"])
FORMAL = Path(os.environ["FORMAL"])
OUT = HOME/"results"
GPUS = ("GPU-8e00723b-d322-e0a4-6409-bfadc77bd4d6","GPU-ac1a4c81-6e5d-c41e-1394-218af25c9556")
BRIDGES = ("765814af39a51ca9e8c9e8f3217e39f834cf498cd096208465d0c14ffbc588fa",
           "9a4fdf87f71884f12369a618e13dc85b583b8e9cd1f784468fbc75179b23a09f")


def environment():
    orig.check_inputs()
    guard.prior.isolated(OUT,TASK,FORMAL,Path(os.environ["STAGE"]))
    v3.verify_frozen_config(read(Path(os.environ["STAGE"])/"queue_contract.json"))
    _,packages = cuda.legacy_adapter().frozen_inputs()
    for slot,gpu in enumerate(GPUS):
        bridge = Path(os.environ["R"])/"parity"/gpu/"hardware_parity.json"
        require(sha(bridge)==BRIDGES[slot],"changed device qualification")
        s1.short.admitted_device(TASK,packages,gpu,bridge)
    for file in ("eias.json","idt.json"):
        guard.check_scan(read(HERE/file))
    require(sha(Path(s1.__file__))=="91c8aff5c6dcba0e9b3d590bfa85ca617bd7f88b8bbd19f07297d99e8ea9ee9c"
            and sha(Path(guard.prior.__file__))=="f115c5867d72acf0b4b8cbbebd62627644010438ee10ae408b607cfd9d7cf608",
            "s1n entry point changed")
    return packages


def prefix(seed):
    part = orig.admission.formal_partition(seed)
    ids = part.sample_id.astype(str).to_numpy()
    labeled,pool,val = (part.loc[part.role.eq(k),"canonical_index"].to_numpy(int) for k in ("l0","u0","validation"))
    require((len(labeled),len(pool),len(val))==(333,2997,416),"bad split")
    root = TASK/"phase_D/rounds"/f"B-{seed}"
    frozen = read(HERE/"origins.json")[str(seed)]
    require(len(frozen)==4,"incomplete historical branch")
    route = []
    for i in range(4):
        path = root/f"round_{i:02d}"
        entry = archive.source_node(path,seed,i,hist.METHOD,ids,val,labeled,pool,transition=i<3)
        row = entry[0] if i<3 else entry
        guard.identity(seed,i,frozen[i],row)
        match(frozen[i],fit_receipt_sha256=sha(path/"fit_receipt.json"))
        v3.verify_files(path,row["files"])
        route.append((path,row,labeled,pool))
        if i<3:
            _,sel,labeled,pool = entry
            proposal = read(path/"proposal_receipt.json")
            require(proposal["valid"] and proposal["canonical_ids"]==sel["outgoing_ids"]==ids[labeled[-32:]].tolist(),
                    "not a sealed scientific acquisition")
            match(frozen[i+1],selection_sha256=sha(path/"selection_receipt.json"),
                  reveal_sha256=sha(path/"reveal_receipt.json"))
    return part,route


def admit(seed,out):
    part,route = prefix(seed)
    path,row,labeled,pool = route[START]
    ctx=seq.SequentialSeedContext(seed,part,out/"contexts"/str(seed),orig.PREREG)
    source = read(path.parent/"source.json")
    match(source,training=ctx.training_config(0),target_scales=ctx.preprocessing["target_scales"],
          context_hash=orig.stable_hash(ctx.context_contract))
    # Only L333 and the two observed scientific batches become training responses.
    sam = ctx.new_method_store()
    acquired = ctx.ids(labeled[333:])
    require(len(acquired)==len(set(acquired))==64,"bad prefix")
    sam.freeze_acquisitions(acquired)
    truth = np.vstack((ctx.l0_truth,sam.reveal(acquired,"after_acquisition_fit")))
    for node,fit,l,u in route[1:3]:
        require(ctx.ids(l)==ctx.ids(labeled[:len(l)]),"out-of-order prefix")
        orig.admission._verify_fit(node,ctx,source["context_hash"],l,truth[:len(l)],fit)
        orig.admission._bound_state("S2",node/"model/best.pt",fit["fit"]["checkpoint_state_hash"])
    proof = dict(seed=seed,status="PASS",training=source["training"],target_scales=source["target_scales"],
        task_d_sha256=sha(TASK/"contract.json"),test_truth_access_count=0,api_requests=0,
        prefix=read(HERE/"origins.json")[str(seed)],ivr_source_sha256={n:sha(v4.STUDY/n) for n in v4.SOURCE_FILES},
        files={n:sha(HERE/n) for n in ("CONTRACT.md","origins.json","eias.json","idt.json","train.py","guard.py")})
    once(out/"audit"/f"seed_{seed}.json",proof)
    return ctx,dict(labeled=labeled,pool=pool,fit=row["fit"],checkpoint=path/"model/best.pt",
             origin="scientific_L397",source_receipt_sha256=sha(path/"fit_receipt.json")),row


def smoke():
    require(os.environ.get("CUDA_VISIBLE_DEVICES")=="","CPU only")
    with TemporaryDirectory(dir=HOME) as tmp,patch.object(seq.SequentialSeedContext,"fit",side_effect=AssertionError), \
            patch.object(cuda,"current_gradient_bank",side_effect=AssertionError):
        for seed in SEEDS:
            out = Path(tmp)
            ctx,anchor,fit = admit(seed,out)
            for _ in range(2):
                state = v4.PairedTrajectory("current_ivr",ctx,out/f"branch_{seed}",FORMAL/"trajectories",anchor,START,{})
                before=state.fit_current()
                require(before["fit"]==fit["fit"] and before["reused_stage_a"] and state.main_fits==0 and
                        all(np.array_equal(getattr(state,k),anchor[k]) for k in ("labeled","pool")),
                        "wrong restored state")
            print("PASS",seed,"ordered S L397 reopened twice, no gradients or fits",flush=True)


def train(slot,seed,packages):
    gpu=GPUS[slot]
    require(cuda.bind_cuda_before_runtime(slot)==gpu,"wrong GPU")
    lease=FORMAL/"physical_gpu_leases"/gpu
    lock=lease/f"physical-gpu-{slot}.lock"
    require(list(lease.glob("physical-gpu-*.lock"))==[lock] and lock.is_file(),"bad lock")
    bridge=Path(os.environ["R"])/"parity"/gpu/"hardware_parity.json"
    if seed!=157:
        pilot=read(OUT/"pilot.json")
        match(pilot,seed=157,verified=True,receipt=sha(OUT/"receipts/seed_157_L429.json"))
    OUT.mkdir(exist_ok=True)
    with (OUT/f".seed_{seed}.lock").open("a") as lane:
        fcntl.flock(lane,fcntl.LOCK_EX|fcntl.LOCK_NB)
        ctx,admitted,archived=admit(seed,OUT)
        args=SimpleNamespace(output=OUT,target=429,seed=seed,anchor_root=FORMAL/"trajectories",
                 source=TASK,parity=bridge,deadline=int(time.time())+2700)
        intent = OUT/"intents"/f"seed_{seed}_L429.json"
        if intent.is_file():
            match(read(intent),physical_gpu_uuid=gpu,bridge_sha256=sha(bridge))
            origin=OUT/"continuation/rounds"/f"N-{seed}"/"round_02"
            if not (origin/"selection_receipt.json").is_file():
                keys=[p for p in (OUT/"gradient_cache").glob("*.json")
                      if read(p)["input"]["checkpoint_sha256"]==admitted["fit"]["checkpoint_sha256"]]
                require(len(keys)==1,"no automatic restart of interrupted bank")
        # Scope the previous run loop to exactly one transition. Its source remains unchanged.
        legacy = cuda.legacy_adapter()
        with s1.short.physical_lease(lock,gpu),patch.multiple(s1,START=START,END=END,BUDGETS=BUDGETS,guard=guard):
            start=time.perf_counter()
            device=legacy.configure_device()
            cuda.verified_cuda_uuid(device,gpu)
            with legacy.cuda_adapter(device):
                s1.run(args,ctx,admitted,archived,packages,gpu)
            print("LEASE_SECONDS",seed,time.perf_counter()-start,flush=True)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--fit",type=int,choices=SEEDS)
    parser.add_argument("--slot",type=int,choices=(0,1))
    args=parser.parse_args()
    require((args.fit is None)==(args.slot is None),"supply both seed and GPU for training")
    with threadpool_limits(2):
        packages=environment()
        if args.fit is None:
            smoke()
        else:
            train(args.slot,args.fit,packages)


if __name__=="__main__":
    main()
