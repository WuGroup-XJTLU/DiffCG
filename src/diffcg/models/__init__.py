"""CG models: tabulated terms, priors and their sum (design section 7)."""

from .splines import CubicSpline
from .tables import AngleTable, BondTable, DihedralTable, PairTable, smooth_switch

__all__ = ["AngleTable", "BondTable", "CubicSpline", "DihedralTable", "PairTable", "smooth_switch"]
