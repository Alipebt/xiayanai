from .ct_backbone import CTSliceBackbone
from .ct_3d_backbone import CT3DResNetBackbone
from .wsi_backbone import CTransPathBackbone, ConchV15Backbone

__all__ = [
    "CTSliceBackbone",
    "CT3DResNetBackbone",
    "CTransPathBackbone",
    "ConchV15Backbone",
]

