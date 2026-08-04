from __future__ import annotations

from .base import Intervention
from .downsample import Downsample
from .gene_dropout import GeneDropout
from .local_smoothing import LocalSmoothing
from .poisson_resampling import PoissonResampling

__all__ = [
    "Intervention",
    "Downsample",
    "GeneDropout",
    "LocalSmoothing",
    "PoissonResampling",
    "REGISTRY",
]

REGISTRY = {
    cls.name: cls
    for cls in [
        Downsample,
        GeneDropout,
        LocalSmoothing,
        PoissonResampling,
    ]
}
