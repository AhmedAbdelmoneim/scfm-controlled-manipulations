from __future__ import annotations

from .downsample import Downsample
from .gene_dropout import GeneDropout
from .local_smoothing import LocalSmoothing
from .poisson_resampling import PoissonResampling

REGISTRY = {
    cls.name: cls
    for cls in [
        Downsample,
        GeneDropout,
        LocalSmoothing,
        PoissonResampling,
    ]
}
