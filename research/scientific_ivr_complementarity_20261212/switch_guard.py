"""Small, dependency-free controls for the append-only S3→N study."""

from pathlib import Path

# GPFS phase0b_20261211/counterfactual_s_origin/seed_*_complete.json.
# Each receipt commits to the three fitted nodes, not just the shared L429 start.
SHORT_SHA256 = {
    157: "84cbc3b860aa8f63df24af887ac4d7aff08e79c553172eb3fedbc96ece099459",
    887: "5f3b3b2d3bd95682eab3c2e53a3c7faf2fc8d18b396bd499f688664a17f21550",
    2357: "c652df08537201e83a0833d46fbf970f3f0a9a4837017ae2d41d84f18484f9f7",
    6101: "4e0e0c64252bf2402fedb0af81b36a9131872b582feb8d3df99666a3a939da89",
    12203: "c43d6d9e3ddc47c5446601eededc7c9e974ca944c31c46dc91a2551b073a5459",
}
BUDGETS = tuple(range(333, 654, 32))
START, END = 5, 10


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def match(record, **required):
    for key, value in required.items():
        require(key in record and record[key] == value, f"mismatched or missing {key}")


def isolated(output, *archives):
    out = Path(output).resolve()
    for path in archives:
        base = Path(path).resolve()
        require(not out.is_relative_to(base) and not base.is_relative_to(out),
                f"output and historical archive overlap: {base}")


def check_prefix(seed, digest, finish):
    require(digest == SHORT_SHA256[seed], "unrecognized S→N→N short window")
    match(finish["contract"], seed=seed, origin_strategy="S", executed_strategy="N",
          experiment_lane="historical-development", budgets=[429, 461, 493],
          api_requests=0, test_truth_access_count=0)
    require([row["budget"] for row in finish["curve"]] == list(BUDGETS[3:6]), "wrong prefix length")


def check_step(source, selection, acquisition):
    index = source["round"]
    require(3 <= index < END, "illegal Current-U step")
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
