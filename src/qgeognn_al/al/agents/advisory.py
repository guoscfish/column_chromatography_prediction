"""Reserved extension contract; no baseline calls this interface.

An advisor sees the same label-free representation capability as acquisitions.
It receives neither a label broker nor dataset/runtime handles. A future guided
strategy must register its own profile/config/output before this is executable.
"""
from dataclasses import dataclass
from typing import Protocol
import math

from ..representations import FeatureSnapshot
from ...infra.contracts import content_hash, sample_ids

GUIDED_PROFILE = 'free32_numerical_guided_v1'


@dataclass(frozen=True)
class NumericalAdvice:
    """Candidate-aligned, versioned advice; deliberately not a selection plan."""
    profile: str
    feature_hash: str
    candidate_ids: tuple[str, ...]
    scores: tuple[float, ...]

    def __post_init__(self):
        if self.profile != GUIDED_PROFILE:
            raise ValueError('numerical advice requires its own versioned guided profile')
        if len(self.feature_hash) != 64 or any(c not in '0123456789abcdef' for c in self.feature_hash):
            raise ValueError('advice must bind a representation SHA-256')
        object.__setattr__(self, 'candidate_ids', sample_ids(self.candidate_ids, name='advice candidates'))
        values = tuple(float(v) for v in self.scores)
        if len(values) != len(self.candidate_ids) or not all(math.isfinite(v) for v in values):
            raise ValueError('advice scores must be finite and candidate-aligned')
        object.__setattr__(self, 'scores', values)

    def verify(self, snapshot: FeatureSnapshot):
        snapshot.verify()
        if self.feature_hash != snapshot.sha256 or self.candidate_ids != snapshot.candidate_ids:
            raise ValueError('advice escaped the current representation or ordered U')

    @property
    def sha256(self):
        return content_hash({'profile': self.profile, 'feature_hash': self.feature_hash,
                             'candidate_ids': self.candidate_ids, 'scores': self.scores})


class NumericalAdvisor(Protocol):
    """Pure label-free extension point, unused by all frozen baselines.

    Implementations must return advice bound to the supplied snapshot. The host
    must call advice.verify(snapshot) before a future guided packet builder uses
    it. The existing profile registry intentionally rejects GUIDED_PROFILE.
    """
    def advise(self, *, snapshot: FeatureSnapshot) -> NumericalAdvice: ...
