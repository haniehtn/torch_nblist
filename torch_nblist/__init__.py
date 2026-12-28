"""Cell-list neighbor lists for PyTorch on CPU and GPU."""

import torch  # noqa: F401  (must be loaded first: the extension links against libtorch)

from . import _C, reference
from .functional import NeighborList, neighbor_list, pair_distances, pair_vectors

__version__ = "0.1.0"

#: True if the extension was built with its CUDA kernels.
WITH_CUDA = bool(_C.with_cuda)

__all__ = [
    "WITH_CUDA",
    "NeighborList",
    "__version__",
    "neighbor_list",
    "pair_distances",
    "pair_vectors",
    "reference",
]
