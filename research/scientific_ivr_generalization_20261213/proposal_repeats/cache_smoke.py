"""Positive control for member replay. CPU only, with training forbidden on copied archives."""
import fcntl
import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from unittest.mock import patch
from threadpoolctl import threadpool_limits

from binding import ARCHIVE,EVIDENCE,WORK,context,old,qualify
from rules import ERR,ROOT,check,controls,read,sha
from worker import run_contract


def main():
    check(os.environ["CUDA_VISIBLE_DEVICES"]=="","CPU smoke only")
    _,_,packages=qualify()
    check(run_contract(packages)==read(EVIDENCE/"run.json"),"wrong code")
    refs=controls(ARCHIVE,157)
    ctx=context(157,refs["S",0])
    node=old.source(157,365,"S")
    with patch.dict(old.CASES,{(157,365,"a"):old.CASES[157,365,"S"]}), \
         patch.dict(old.METHOD,{"a":old.hist.METHOD}),patch.object(old,"source",return_value=node):
        train,y,_,primary=old.load(ctx,365,"a")
    check(primary["batch"]==refs["S",0]["batch"],"process-local lookup did not preserve signed order")
    for m in (1,2):
        path=ARCHIVE/f"fits/L365/seed_157/S/member_{m}"
        row=refs["S",m]
        check(read(path/"result.json")==row and sha(path/"intent.json")==row["intent"],
              "unaudited cache")
        with TemporaryDirectory(dir=WORK) as temporary:
            runtime=Path(temporary)/"model"
            shutil.copytree(path/"model",runtime)
            fit=old.refit(ctx,train,y,365,"S",m,runtime,"fixed_repeat_S")
            metric=old.metric(ctx,runtime,fit)
            check(row["fit_contract_hash"]==fit["fit_contract_hash"]
                  and row["initialization_hash"]==fit["initialization_hash"]
                  and row["checkpoint_sha256"]==fit["checkpoint_sha256"]
                  and row["training_seed"]==read(runtime/"training_progress.json")["training_seed"]
                  and abs(row[ERR]-metric[ERR])<2e-7,"positive cache control changed")
            print("PASS frozen historical S",157,m,"cached training contract and development replay",flush=True)
    print("No new fits, gradients or API requests",flush=True)


if __name__=="__main__":
    with (ROOT/".worker.lock").open("a") as lock, threadpool_limits(2), \
         patch.object(old.runner,"train_source",side_effect=AssertionError("training forbidden")), \
         patch.object(old.cuda,"current_gradient_bank",side_effect=AssertionError("gradients forbidden")):
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        main()
