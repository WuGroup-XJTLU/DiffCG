"""CG models: tabulated terms, priors and their sum (design section 7)."""

from .splines import CubicSpline
from .tables import PairTable, smooth_switch

__all__ = ["CubicSpline", "PairTable", "smooth_switch"]
