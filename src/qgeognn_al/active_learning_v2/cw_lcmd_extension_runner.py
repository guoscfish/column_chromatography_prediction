"""Choose a batch from center/width gradients in the current candidate pool."""
import numpy as np

from .cw_lcmd_extension_study import BATCH_SIZE, SKETCH_DIMENSION
from .lcmd import lcmd_tp_select


def select_current_cw_lcmd(features: np.ndarray, labeled_count: int) -> dict[str, object]:
    values = np.asarray(features)
    labeled = int(labeled_count)
    if values.ndim != 2 or values.shape[1] != SKETCH_DIMENSION or not 0 < labeled < len(values):
        raise ValueError("ordered current L_t + U_t 512D Center/Width features required")
    result = lcmd_tp_select(values[labeled:], values[:labeled], BATCH_SIZE)
    positions = np.asarray(result.selected_pool_positions, dtype=int)
    if len(positions) != BATCH_SIZE or len(np.unique(positions)) != BATCH_SIZE:
        raise RuntimeError("CW-LCMD must select exactly 32 unique U_t positions")
    if np.any(positions < 0) or np.any(positions >= len(values) - labeled):
        raise RuntimeError("CW-LCMD selected outside current U_t")
    return {"selected_pool_positions": positions, "center_count": labeled, "trace": result.trace}
