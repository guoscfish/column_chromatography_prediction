"""One Scientific batch followed by nine IVR batches."""
from pathlib import Path
from research.scientific_ivr_complementarity_20261212.switch_guard import BUDGETS, END, require, match, isolated
START=1
SEEDS=(157,887,2357,6101,12203)


def check_step(source, selection, acquisition):
    index = source["round"]
    require(START <= index < END, "illegal Current-U step")
    match(source, method="current_ivr", active_labels=BUDGETS[index], test_truth_access_count=0)
    match(acquisition, method="current_ivr", source_round=index, outer_seed=source["seed"],
          ordered_labeled_ids_hash=source["labeled_ids_hash"], ordered_pool_ids_hash=source["pool_ids_hash"],
          ordered_reference_ids_hash=source["pool_ids_hash"],
          source_checkpoint_sha256=source["fit"]["checkpoint_sha256"],
          source_checkpoint_state_hash=source["fit"]["checkpoint_state_hash"])
    match(acquisition["audit"], reference="current_u", reference_previously_acquired_rows=0,
          labeled_rows=BUDGETS[index], reference_rows=3330-BUDGETS[index], factor_dimension=512,
          noise_covariance=[[1, 0], [0, 1]], target_loss=[[0.5, 0], [0, 0.5]])
    match(selection, acquisition_contract=acquisition)
    ids = selection["outgoing_ids"]
    require(len(set(ids)) == len(ids) == 32, "expected 32 distinct IDs")
