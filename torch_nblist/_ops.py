"""Registration of the C++/CUDA operator with PyTorch.

The operator itself is defined in ``csrc``. Its output has a data-dependent
size, so the FakeTensor kernel below describes it with a fresh symbolic
dimension; ``torch.compile`` and ``torch.export`` rely on that.
"""

import torch

from . import _C  # noqa: F401  (importing the module loads the shared library)


@torch.library.register_fake("torch_nblist::neighbor_list")
def _neighbor_list_fake(positions, cell, pbc_x, pbc_y, pbc_z, cutoff, half):
    torch._check(positions.dim() == 2)
    torch._check(positions.shape[1] == 3)
    if cell is not None:
        torch._check(cell.shape == (3, 3))
    n_pairs = torch.library.get_ctx().new_dynamic_size()
    edge_index = positions.new_empty((2, n_pairs), dtype=torch.int64)
    shifts = positions.new_empty((n_pairs, 3), dtype=torch.int32)
    return edge_index, shifts
