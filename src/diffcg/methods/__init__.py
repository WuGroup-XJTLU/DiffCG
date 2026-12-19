"""Coarse-graining methods built on the shared data model (design section 11)."""

from .fm import FMResult, force_match, force_match_sgd
from .ibi import IBI, IBITarget

__all__ = ["IBI", "FMResult", "IBITarget", "force_match", "force_match_sgd"]
