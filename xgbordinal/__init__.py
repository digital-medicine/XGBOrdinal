"""
XGBOrdinal: ordinal classification with XGBoost.

XGBOrdinal    version 2 (PeerJ Computer Science), the default
XGBOrdinalV2  the same class under its name in the PeerJ paper
XGBOrdinalV1  version 1 (MIE 2025)
"""

from .xgbordinal import XGBOrdinal as XGBOrdinalV1
from .xgbordinal_v2 import XGBOrdinal

XGBOrdinalV2 = XGBOrdinal

__all__ = ["XGBOrdinal", "XGBOrdinalV1", "XGBOrdinalV2"]
