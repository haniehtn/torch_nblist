"""A brute-force neighbor list written with built-in tensor operations.

It follows the same conventions as the compiled operator (see
:func:`torch_nblist.neighbor_list`) and tests every pair of atoms in every
periodic image that the cutoff can reach. Time and memory grow with ``N^2``;
it is the test oracle and the all-pairs baseline of the benchmarks.
"""

import itertools
import math

import torch
from torch import Tensor

from .functional import (
    CellLike,
    NeighborList,
    PbcLike,
    _as_cell,
    _as_pbc,
    _check_positions,
)

__all__ = ["canonical_order", "neighbor_list_brute_force"]


def neighbor_list_brute_force(
    positions: Tensor,
    cutoff: float,
    *,
    cell: CellLike | None = None,
    pbc: PbcLike = False,
    half: bool = False,
) -> NeighborList:
    """All pairs closer than ``cutoff`` by exhaustive search (pairs in no particular order)."""
    _check_positions(positions)
    flags = _as_pbc(pbc)
    cell = _as_cell(cell, positions)
    if cell is None and any(flags):
        raise ValueError("periodic boundaries need a cell")
    device, dtype = positions.device, positions.dtype
    n_atoms = positions.shape[0]
    periodic = torch.tensor(flags, device=device)
    cell = torch.eye(3, dtype=dtype, device=device) if cell is None else cell.to(device)

    # Wrap the atoms into the cell along the periodic directions.
    inverse = torch.linalg.inv(cell)
    wrap = torch.where(periodic, torch.floor(positions @ inverse), 0.0)
    wrapped = positions - wrap @ cell
    wrap = wrap.to(torch.int32)

    # Images that can hold a neighbor of a wrapped atom: the distance between
    # two planes of constant fractional coordinate d is 1 / |column d of inverse|.
    heights = 1.0 / torch.linalg.vector_norm(inverse, dim=0)
    reach = [
        math.ceil(cutoff / height) if flag else 0
        for height, flag in zip(heights.tolist(), flags, strict=True)
    ]

    index = torch.arange(n_atoms, device=device)
    centers, neighbors, shifts = [], [], []
    for image in itertools.product(*(range(-r, r + 1) for r in reach)):
        image_t = torch.tensor(image, dtype=torch.int32, device=device)
        delta = wrapped[None, :, :] + image_t.to(dtype) @ cell - wrapped[:, None, :]
        inside = (delta * delta).sum(-1) < cutoff * cutoff
        if not any(image):
            inside &= index[None, :] != index[:, None]
        i, j = inside.nonzero(as_tuple=True)
        centers.append(i)
        neighbors.append(j)
        shifts.append(image_t + wrap[i] - wrap[j])
    i, j, shift = torch.cat(centers), torch.cat(neighbors), torch.cat(shifts)

    if half:
        first_nonzero = torch.where(
            shift[:, 0] != 0, shift[:, 0], torch.where(shift[:, 1] != 0, shift[:, 1], shift[:, 2])
        )
        keep = (i < j) | ((i == j) & (first_nonzero > 0))
        i, j, shift = i[keep], j[keep], shift[keep]
    return NeighborList(torch.stack([i, j]), shift)


def canonical_order(neighbors: NeighborList) -> NeighborList:
    """The same pairs sorted by ``(i, j, shift)``, for comparing two lists."""
    edge_index, shifts = neighbors
    order = torch.arange(edge_index.shape[1], device=edge_index.device)
    keys = [shifts[:, 2], shifts[:, 1], shifts[:, 0], edge_index[1], edge_index[0]]
    for key in keys:  # stable sorts, least significant key first
        order = order[torch.argsort(key[order], stable=True)]
    return NeighborList(edge_index[:, order], shifts[order])
