from __future__ import annotations

import torch

from src.qgeognn_al.active_learning_v2.benchmark_protocol import initialization_seed, seed_config, sketch_seed
from src.qgeognn_al.active_learning_v2.gradient_features import state_dict_hash
from src.qgeognn_al.models import build_predictor
from src.qgeognn_al.schemas.conditions import ConditionNormalization
from src.qgeognn_al.training.predictor import seed_everything


def _normalization() -> ConditionNormalization:
    return ConditionNormalization(0, 1, 0, 1, "4g", "source_train", 10, "a" * 64, "b" * 64)


def test_all_arms_get_identical_initial_parameter_hash_within_seed() -> None:
    seed = initialization_seed(73)
    hashes = []
    for _arm in range(7):
        seed_everything(seed)
        hashes.append(state_dict_hash(build_predictor(_normalization())))
    assert len(set(hashes)) == 1


def test_seed_derivations_are_fixed_and_distinct() -> None:
    assert initialization_seed(73) == 2_000_076
    assert seed_config(73)["seed"] == 3_000_090
    assert sketch_seed(73) == 4_000_110
    assert len({initialization_seed(73), seed_config(73)["seed"], sketch_seed(73)}) == 3
