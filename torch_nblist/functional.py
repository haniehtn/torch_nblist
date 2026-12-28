"""Public functional API."""

from collections.abc import Sequence
from typing import NamedTuple

import torch
from torch import Tensor

from . import _ops  # noqa: F401  (registers the operator)

CellLike = Tensor | Sequence[Sequence[float]]
PbcLike = bool | Sequence[bool]

__all__ = ["NeighborList", "neighbor_list", "pair_distances", "pair_vectors"]


class NeighborList(NamedTuple):
    """Pairs of atoms closer than a cutoff.

    Attributes:
        edge_index: ``(2, P)`` int64. ``edge_index[0]`` is the central atom ``i`` and
            ``edge_index[1]`` its neighbor ``j``. The pairs are sorted by ``i``.
        shifts: ``(P, 3)`` int32. Number of lattice vectors to add to atom ``j`` for
            each pair: the pair vector is ``r_j - r_i + shifts @ cell``.
    """

    edge_index: Tensor
    shifts: Tensor


def _as_pbc(pbc: PbcLike) -> tuple[bool, bool, bool]:
    if isinstance(pbc, bool):
        return pbc, pbc, pbc
    flags = tuple(bool(flag) for flag in pbc)
    if len(flags) != 3:
        raise ValueError(f"pbc must be one flag or three, got {len(flags)}")
    return flags


def _as_cell(cell: CellLike | None, positions: Tensor) -> Tensor | None:
    if cell is None:
        return None
    # A cell given as numbers stays on the CPU: the operator needs its values on
    # the host, and reading them from GPU memory would wait for the device.
    cell = torch.as_tensor(cell, dtype=positions.dtype)
    if cell.shape != (3, 3):
        raise ValueError(
            f"cell must have shape (3, 3) with the lattice vectors as rows, got {tuple(cell.shape)}"
        )
    return cell


def _check_positions(positions: Tensor) -> None:
    if positions.dim() != 2 or positions.shape[1] != 3:
        raise ValueError(f"positions must have shape (N, 3), got {tuple(positions.shape)}")
    if positions.dtype not in (torch.float32, torch.float64):
        raise TypeError(f"positions must be float32 or float64, got {positions.dtype}")


def neighbor_list(
    positions: Tensor,
    cutoff: float,
    *,
    cell: CellLike | None = None,
    pbc: PbcLike = False,
    half: bool = False,
) -> NeighborList:
    """All pairs of atoms closer than ``cutoff``, found with a cell list.

    The conventions are those of ``ase.neighborlist.neighbor_list``: a pair is
    listed when its distance is strictly smaller than ``cutoff``; the vector from
    ``i`` to ``j`` is ``positions[j] - positions[i] + shifts @ cell``; an atom is
    never paired with itself, but it is paired with its own periodic images.

    Any cell is accepted: triclinic, periodic along any subset of its three
    lattice vectors, and smaller than the cutoff, in which case an atom has
    several images of the same neighbor. Positions may lie outside the cell.

    The same code path runs on CPU and on CUDA, in float32 or float64, and gives
    the same list on both.

    Args:
        positions: ``(N, 3)`` tensor, float32 or float64.
        cutoff: pair distance limit.
        cell: ``(3, 3)`` tensor or nested sequence with the lattice vectors as rows.
            Required if any direction is periodic. With positions on a GPU, a cell
            kept on the CPU (or given as numbers) avoids a device-to-host copy.
        pbc: one flag, or one per lattice vector.
        half: list each pair once (the direction with ``i < j``; for an atom and
            its own image, the image whose first non-zero shift is positive)
            instead of in both directions.

    Returns:
        A :class:`NeighborList` ``(edge_index, shifts)`` on the device of ``positions``.

    Note:
        The result is not differentiable: it holds indices. Gradients with respect
        to positions and cell flow through :func:`pair_vectors`.
    """
    _check_positions(positions)
    flags = _as_pbc(pbc)
    cell = _as_cell(cell, positions)
    if cell is None and any(flags):
        raise ValueError("periodic boundaries need a cell")
    edge_index, shifts = torch.ops.torch_nblist.neighbor_list(
        positions.detach(),
        None if cell is None else cell.detach(),
        *flags,
        float(cutoff),
        bool(half),
    )
    return NeighborList(edge_index, shifts)


def pair_vectors(
    positions: Tensor,
    edge_index: Tensor,
    shifts: Tensor | None = None,
    cell: CellLike | None = None,
) -> Tensor:
    """Vectors from atom ``i`` to atom ``j`` for every pair, shape ``(P, 3)``.

    Built from ordinary tensor operations, so it is differentiable with respect
    to ``positions`` and ``cell`` (forces and stress).
    """
    vectors = positions[edge_index[1]] - positions[edge_index[0]]
    if cell is not None and shifts is not None:
        cell = torch.as_tensor(cell, dtype=positions.dtype).to(positions.device)
        vectors = vectors + shifts.to(positions.dtype) @ cell
    return vectors


def pair_distances(
    positions: Tensor,
    edge_index: Tensor,
    shifts: Tensor | None = None,
    cell: CellLike | None = None,
) -> Tensor:
    """Pair distances, shape ``(P,)``; see :func:`pair_vectors`."""
    return torch.linalg.vector_norm(pair_vectors(positions, edge_index, shifts, cell), dim=1)
