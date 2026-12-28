import pytest
import torch

import torch_nblist

HAS_CUDA = torch_nblist.WITH_CUDA and torch.cuda.is_available()
DEVICES = ["cpu"] + (["cuda"] if HAS_CUDA else [])


@pytest.fixture(params=DEVICES)
def device(request):
    return torch.device(request.param)


@pytest.fixture(params=[torch.float32, torch.float64], ids=["float32", "float64"])
def dtype(request):
    return request.param


def uniform(n, extent, *, seed, offset=0.0):
    """n points drawn uniformly from the box [offset, offset + extent]^3 (float64, CPU)."""
    generator = torch.Generator().manual_seed(seed)
    extent = torch.as_tensor(extent, dtype=torch.float64)
    return torch.rand(n, 3, generator=generator, dtype=torch.float64) * extent + offset


def in_cell(n, cell, *, seed):
    """n points drawn uniformly inside a (possibly triclinic) cell."""
    generator = torch.Generator().manual_seed(seed)
    return torch.rand(n, 3, generator=generator, dtype=torch.float64) @ cell


def matrix(rows):
    return torch.tensor(rows, dtype=torch.float64)


def cubic(length):
    return torch.eye(3, dtype=torch.float64) * length


# name -> (positions, cell or None, pbc, cutoff); everything float64 on the CPU.
def _geometries():
    triclinic = matrix([[9.0, 0.0, 0.0], [2.5, 8.0, 0.0], [-1.5, 3.0, 7.0]])
    skewed = matrix([[8.0, 0.0, 0.0], [7.0, 4.0, 0.0], [6.0, 5.0, 5.0]])
    small = matrix([[3.0, 0.3, 0.0], [1.2, 2.6, 0.1], [-0.7, 0.9, 2.9]])
    left_handed = matrix([[0.0, 9.0, 0.0], [9.0, 0.0, 0.0], [0.0, 0.0, 9.0]])
    slab = matrix([[8.0, 0.0, 0.0], [3.0, 7.0, 0.0], [0.0, 0.0, 9.0]])
    mixed = matrix([[9.0, 1.0, 0.0], [0.5, 5.0, 0.4], [1.0, 0.0, 8.0]])
    return {
        "open_many_cells": (
            uniform(400, [12.0, 13.0, 14.0], seed=1, offset=-3.0),
            None,
            False,
            2.5,
        ),
        "open_single_cell": (uniform(40, 2.0, seed=2), None, False, 2.5),
        "open_slab": (uniform(300, [20.0, 20.0, 0.0], seed=3, offset=5.0), None, False, 2.5),
        "open_line": (uniform(60, [30.0, 0.0, 0.0], seed=4), None, False, 2.5),
        "open_sparse": (
            uniform(60, [900.0, 700.0, 800.0], seed=5, offset=-400.0),
            None,
            False,
            150.0,
        ),
        "open_dense_cluster": (uniform(320, 2.0, seed=6), None, False, 2.5),
        "cubic_many_cells": (uniform(500, 10.0, seed=7), cubic(10.0), True, 2.5),
        "cubic_two_cells": (uniform(200, 5.5, seed=8), cubic(5.5), True, 2.5),
        "cubic_one_cell": (uniform(150, 4.0, seed=9), cubic(4.0), True, 2.5),
        "cubic_several_images": (uniform(7, 2.2, seed=10), cubic(2.2), True, 5.0),
        "thin_cell": (
            uniform(120, [1.3, 9.0, 11.0], seed=11),
            torch.diag(torch.tensor([1.3, 9.0, 11.0], dtype=torch.float64)),
            True,
            2.5,
        ),
        "triclinic": (in_cell(300, triclinic, seed=12), triclinic, True, 2.7),
        "triclinic_skewed": (in_cell(200, skewed, seed=13), skewed, True, 2.4),
        "triclinic_several_images": (in_cell(11, small, seed=14), small, True, 4.2),
        "left_handed_cell": (in_cell(300, left_handed, seed=15), left_handed, True, 2.5),
        "atoms_outside_cell": (
            uniform(150, 60.0, seed=16, offset=-30.0),
            torch.diag(torch.tensor([6.0, 7.0, 8.0], dtype=torch.float64)),
            True,
            2.5,
        ),
        "slab_periodic_in_plane": (
            uniform(300, [8.0, 8.0, 30.0], seed=17),
            slab,
            (True, True, False),
            2.6,
        ),
        "wire_periodic_along_x": (
            uniform(200, [6.0, 25.0, 25.0], seed=18),
            torch.diag(torch.tensor([6.0, 10.0, 10.0], dtype=torch.float64)),
            (True, False, False),
            2.5,
        ),
        "triclinic_periodic_along_b": (
            uniform(250, [12.0, 12.0, 12.0], seed=19),
            mixed,
            (False, True, False),
            2.5,
        ),
        "single_atom_periodic": (matrix([[0.3, 0.4, 0.5]]), cubic(1.5), True, 3.2),
        "two_atoms_open": (matrix([[0.0, 0.0, 0.0], [0.0, 1.2, 0.0]]), None, False, 2.5),
    }


GEOMETRIES = _geometries()


@pytest.fixture(params=list(GEOMETRIES))
def geometry(request):
    return GEOMETRIES[request.param]


def rows(neighbors):
    """A neighbor list as a (P, 5) int64 tensor of (i, j, Sx, Sy, Sz) on the CPU."""
    edge_index, shifts = neighbors
    return torch.cat([edge_index.T, shifts.to(torch.int64)], dim=1).cpu()


def sort_rows(table):
    order = torch.arange(table.shape[0])
    for column in reversed(range(table.shape[1])):  # stable sorts, least significant first
        order = order[torch.argsort(table[order, column], stable=True)]
    return table[order]


def distances(table, positions, cell):
    """Exact pair distances of (i, j, S) rows, in float64."""
    vectors = positions[table[:, 1]] - positions[table[:, 0]]
    if cell is not None:
        vectors = vectors + table[:, 2:].to(torch.float64) @ cell
    return torch.linalg.vector_norm(vectors, dim=1)


def assert_same_pairs(actual, expected, positions, cell, cutoff, band):
    """Both lists hold the same pairs; pairs within `band` of the cutoff may differ."""
    tables = []
    for neighbors in (actual, expected):
        table = rows(neighbors)
        keep = (distances(table, positions, cell) - cutoff).abs() > band
        tables.append(sort_rows(table[keep]))
    assert tables[0].shape == tables[1].shape
    assert torch.equal(tables[0], tables[1])


def band_for(dtype, cutoff):
    """Width of the zone around the cutoff in which rounding may decide a pair."""
    return (1e-9 if dtype == torch.float64 else 2e-4) * cutoff
