"""V5 arm routing for already validated V4 chemical–latent geometries."""
from __future__ import annotations

from ..numerical_al_v4_method_improvement_20261202.facility import select_latent_facility
from ..numerical_al_v4_method_improvement_20261202.fusion import (
    build_fusion_geometry,
    select_from_fusion_geometry,
)

ARMS = {
    "latent_coreset": ("coreset", 1.0),
    "fusion_coreset_075": ("coreset", .75),
    "fusion_coreset_050": ("coreset", .50),
    "latent_facility": ("facility", 1.0),
    "fusion_facility_075": ("facility", .75),
}
GRID = (0.0, .25, .50, .75, 1.0)


def select_fusion_arm(method, frame, latent, labeled, pool, batch_size=32):
    """Take canonical current L/U and member-0 latent, preserving V4's geometry."""
    if method not in ARMS:
        raise ValueError(f"Unsupported V5 representation-fusion method {method}")
    objective, alpha = ARMS[method]
    if method == "latent_facility":
        return select_latent_facility(latent, labeled, pool, batch_size)
    geometry = build_fusion_geometry(frame, latent, labeled, pool)
    return select_from_fusion_geometry(geometry, batch_size, alpha=alpha, selector=objective)


def diagnostic_grid(frame, latent, labeled, pool, batch_size=32):
    """Compare ten geometry/criterion combinations without using any response."""
    geometry = build_fusion_geometry(frame, latent, labeled, pool)
    return {(objective, alpha): select_from_fusion_geometry(geometry, batch_size, alpha=alpha, selector=objective)
            for objective in ("coreset", "facility") for alpha in GRID}
