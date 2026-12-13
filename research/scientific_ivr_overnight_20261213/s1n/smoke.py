"""Reopen L365 twice on CPU, with fitting and gradient extraction disabled."""
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch
from . import extend as sc

def main():
    sc.require(os.environ['CUDA_VISIBLE_DEVICES']=='','CPU only')
    with TemporaryDirectory() as out, sc.threadpool_limits(2):
        args=SimpleNamespace(seed=157, source=Path(os.environ['SOURCE']), output=Path(out),
                             stage_a=Path(os.environ['STAGE']),anchor_root=Path(os.environ['FORMAL'])/'trajectories')
        _,packages=sc.cuda.legacy_adapter().frozen_inputs()
        with patch.object(sc.seq.SequentialSeedContext,'fit',side_effect=AssertionError('unexpected refit')), \
             patch.object(sc.cuda,'current_gradient_bank',side_effect=AssertionError('unexpected bank')):
            context,admitted,row=sc.admit(args,packages)
            for _ in range(2):
                state=sc.v4.PairedTrajectory('current_ivr',context,args.output/'fresh',args.anchor_root,admitted,1,{})
                anchor=state.fit_current()
                sc.require(anchor['fit']==row['fit'] and anchor['reused_stage_a'] and state.main_fits==0 and
                         all(sc.np.array_equal(getattr(state,k),admitted[k]) for k in ('labeled','pool')),'wrong L365')
            print('PASS frozen S L365 157 re-opened twice, zero fits or gradients.')

if __name__=='__main__':main()
