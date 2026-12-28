"""The compiled operator against a brute-force reference, ASE, and its own invariants."""

import math

import pytest
import torch

import torch_nblist
from conftest import (
    GEOMETRIES,
    HAS_CUDA,
    assert_same_pairs,
    band_for,
    cubic,
    distances,
    in_cell,
    matrix,
    rows,
    sort_rows,
    uniform,
)
from torch_nblist.reference import canonical_order, neighbor_list_brute_force

needs_cuda = pytest.mark.skipif(not HAS_CUDA, reason="needs the CUDA kernels and a GPU")


def run(positions, cell, pbc, cutoff, *, device, dtype, half=False):
    """The operator on float64 CPU inputs converted to the requested device and precision."""
    return torch_nblist.neighbor_list(
        positions.to(device=device, dtype=dtype),
        cutoff,
        cell=None if cell is None else cell.to(dtype),
        pbc=pbc,
        half=half,
    )


def exact_inputs(positions, cell, dtype):
    """The float64 values that the operator sees after conversion to `dtype`."""
    return positions.to(dtype).double(), None if cell is None else cell.to(dtype).double()


@pytest.mark.parametrize("half", [False, True], ids=["full", "half"])
def test_matches_brute_force(geometry, half, device, dtype):
    positions, cell, pbc, cutoff = geometry
    actual = run(positions, cell, pbc, cutoff, device=device, dtype=dtype, half=half)
    assert actual.edge_index.dtype == torch.int64 and actual.edge_index.shape[0] == 2
    assert actual.shifts.dtype == torch.int32 and actual.shifts.shape[1] == 3
    assert actual.edge_index.device.type == device.type

    exact_positions, exact_cell = exact_inputs(positions, cell, dtype)
    expected = neighbor_list_brute_force(
        exact_positions, cutoff, cell=exact_cell, pbc=pbc, half=half
    )
    assert expected.edge_index.shape[1] > 0
    band = band_for(dtype, cutoff)
    assert_same_pairs(actual, expected, exact_positions, exact_cell, cutoff, band)


def test_matches_ase(geometry, device):
    neighborlist = pytest.importorskip("ase.neighborlist")
    positions, cell, pbc, cutoff = geometry
    flags = (pbc,) * 3 if isinstance(pbc, bool) else pbc
    ase_cell = torch.eye(3, dtype=torch.float64) if cell is None else cell
    i, j, shifts = neighborlist.primitive_neighbor_list(
        "ijS", flags, ase_cell.numpy(), positions.numpy(), cutoff
    )
    expected = torch_nblist.NeighborList(
        torch.stack([torch.from_numpy(i), torch.from_numpy(j)]).long(), torch.from_numpy(shifts)
    )
    actual = run(positions, cell, pbc, cutoff, device=device, dtype=torch.float64)
    assert_same_pairs(actual, expected, positions, cell, cutoff, band_for(torch.float64, cutoff))


def test_list_properties(geometry, device, dtype):
    positions, cell, pbc, cutoff = geometry
    full = run(positions, cell, pbc, cutoff, device=device, dtype=dtype)
    half = run(positions, cell, pbc, cutoff, device=device, dtype=dtype, half=True)
    table = rows(full)

    # Sorted by the central atom, no pair listed twice, no atom paired with itself.
    assert (table[1:, 0] >= table[:-1, 0]).all()
    assert torch.unique(table, dim=0).shape[0] == table.shape[0]
    assert not ((table[:, 0] == table[:, 1]) & (table[:, 2:] == 0).all(dim=1)).any()

    # Every listed pair is inside the cutoff (up to rounding).
    exact_positions, exact_cell = exact_inputs(positions, cell, dtype)
    assert (distances(table, exact_positions, exact_cell) < cutoff + band_for(dtype, cutoff)).all()

    # The full list is the half list plus its mirror image (j, i, -S).
    half_table = rows(half)
    mirrored = torch.cat([half_table[:, [1, 0]], -half_table[:, 2:]], dim=1)
    assert torch.equal(sort_rows(torch.cat([half_table, mirrored])), sort_rows(table))


@pytest.mark.parametrize("repeat", [1, 3])
@pytest.mark.parametrize(
    "cutoff, neighbors",
    [(0.85, 12), (1.1, 18), (1.3, 42), (1.5, 54), (2.05, 140)],
)
def test_fcc_coordination(repeat, cutoff, neighbors, device):
    """Neighbor counts of an fcc crystal (lattice constant 1): 12, 6, 24, 12, ... per shell."""
    basis = matrix([[0.0, 0.0, 0.0], [0.5, 0.5, 0.0], [0.5, 0.0, 0.5], [0.0, 0.5, 0.5]])
    index = torch.arange(repeat, dtype=torch.float64)
    origins = torch.cartesian_prod(index, index, index).reshape(-1, 3)
    positions = (origins[:, None, :] + basis[None, :, :]).reshape(-1, 3)
    result = run(positions, cubic(float(repeat)), True, cutoff, device=device, dtype=torch.float64)
    counts = torch.bincount(result.edge_index[0], minlength=positions.shape[0])
    assert (counts == neighbors).all()


def test_empty_results(device, dtype):
    empty = torch.zeros(0, 3, dtype=dtype, device=device)
    alone = torch.zeros(1, 3, dtype=dtype, device=device)
    far = torch.tensor([[0.0, 0.0, 0.0], [9.0, 0.0, 0.0]], dtype=dtype, device=device)
    for positions, kwargs in (
        (empty, {}),
        (empty, dict(cell=cubic(5.0), pbc=True)),
        (alone, {}),
        (alone, dict(cell=cubic(5.0), pbc=True)),
        (far, {}),
    ):
        result = torch_nblist.neighbor_list(positions, 2.0, **kwargs)
        assert result.edge_index.shape == (2, 0) and result.edge_index.dtype == torch.int64
        assert result.shifts.shape == (0, 3) and result.shifts.dtype == torch.int32
        assert result.edge_index.device.type == device.type


def test_pair_vectors_follow_the_convention(geometry, device):
    positions, cell, pbc, cutoff = geometry
    positions = positions.to(device)
    result = torch_nblist.neighbor_list(positions, cutoff, cell=cell, pbc=pbc)
    vectors = torch_nblist.pair_vectors(positions, result.edge_index, result.shifts, cell)
    lengths = torch_nblist.pair_distances(positions, result.edge_index, result.shifts, cell)
    assert vectors.shape == (result.edge_index.shape[1], 3)
    torch.testing.assert_close(lengths, torch.linalg.vector_norm(vectors, dim=1))
    assert (lengths < cutoff + 1e-9).all() and (lengths > 0).all()


def lennard_jones(positions, cell, neighbors, cutoff):
    """Energy of a truncated and shifted Lennard-Jones fluid from a full list."""
    r = torch_nblist.pair_distances(positions, neighbors.edge_index, neighbors.shifts, cell)
    shift = 4.0 * (cutoff**-12 - cutoff**-6)
    return 0.5 * (4.0 * (r**-12 - r**-6) - shift).sum()


def test_forces_and_stress_by_autograd(device):
    """Gradients flow through pair_vectors to the positions and to the cell."""
    cell = matrix([[7.0, 0.0, 0.0], [1.0, 6.5, 0.0], [0.5, -0.8, 6.0]]).to(device)
    cutoff = 2.5
    # A perturbed lattice: no two atoms are close enough to make the energy stiff.
    grid = torch.arange(5, dtype=torch.float64)
    fractional = (torch.cartesian_prod(grid, grid, grid) + 0.5) / 5.0
    jitter = uniform(125, 0.04, seed=40, offset=-0.02)
    positions = ((fractional + jitter) @ cell.cpu()).to(device).requires_grad_()
    neighbors = torch_nblist.neighbor_list(positions, cutoff, cell=cell, pbc=True)

    energy = lennard_jones(positions, cell, neighbors, cutoff)
    (gradient,) = torch.autograd.grad(energy, positions)
    assert gradient.abs().max() > 1e-3
    assert gradient.sum(0).abs().max() < 1e-9  # no net force

    # The same gradient from all pairs, without a neighbor list.
    reference = neighbor_list_brute_force(positions.detach(), cutoff, cell=cell, pbc=True)
    (expected,) = torch.autograd.grad(lennard_jones(positions, cell, reference, cutoff), positions)
    torch.testing.assert_close(gradient, expected, rtol=1e-10, atol=1e-10)

    # Derivative with respect to a homogeneous strain, against a finite difference.
    def strained_energy(strain):
        deformation = torch.eye(3, dtype=torch.float64, device=device) + strain
        return lennard_jones(
            positions.detach() @ deformation, cell @ deformation, neighbors, cutoff
        )

    strain = torch.zeros(3, 3, dtype=torch.float64, device=device, requires_grad=True)
    (virial,) = torch.autograd.grad(strained_energy(strain), strain)
    step = torch.zeros(3, 3, dtype=torch.float64, device=device)
    step[0, 1] = 1e-6
    finite_difference = (strained_energy(step) - strained_energy(-step)) / 2e-6
    assert virial[0, 1].item() == pytest.approx(finite_difference.item(), rel=1e-5, abs=1e-7)


def test_cell_may_be_given_in_several_forms(device, dtype):
    positions = uniform(200, 8.0, seed=41).to(device=device, dtype=dtype)
    rows_of_cell = [[8.0, 0.0, 0.0], [1.0, 7.0, 0.0], [0.0, 2.0, 9.0]]
    from_lists = torch_nblist.neighbor_list(positions, 2.5, cell=rows_of_cell, pbc=True)
    from_cpu = torch_nblist.neighbor_list(
        positions, 2.5, cell=torch.tensor(rows_of_cell, dtype=dtype), pbc=(True, True, True)
    )
    from_device = torch_nblist.neighbor_list(
        positions, 2.5, cell=torch.tensor(rows_of_cell, dtype=dtype, device=device), pbc=True
    )
    for other in (from_cpu, from_device):
        assert torch.equal(other.edge_index, from_lists.edge_index)
        assert torch.equal(other.shifts, from_lists.shifts)


def test_gradient_tracking_inputs_are_accepted(device):
    positions = uniform(50, 5.0, seed=42).to(device).requires_grad_()
    cell = cubic(5.0).requires_grad_()
    result = torch_nblist.neighbor_list(positions, 2.0, cell=cell, pbc=True)
    assert not result.edge_index.requires_grad and not result.shifts.requires_grad


@needs_cuda
@pytest.mark.parametrize("half", [False, True], ids=["full", "half"])
def test_cuda_gives_the_same_list_as_cpu(geometry, half, dtype):
    """Same pairs in the same order: both backends run the same arithmetic."""
    positions, cell, pbc, cutoff = geometry
    on_cpu = run(positions, cell, pbc, cutoff, device="cpu", dtype=dtype, half=half)
    on_gpu = run(positions, cell, pbc, cutoff, device="cuda", dtype=dtype, half=half)
    assert torch.equal(on_gpu.edge_index.cpu(), on_cpu.edge_index)
    assert torch.equal(on_gpu.shifts.cpu(), on_cpu.shifts)


@needs_cuda
@pytest.mark.parametrize("kernel", ["atom", "cell"])
@pytest.mark.parametrize("half", [False, True], ids=["full", "half"])
def test_cuda_kernel_variants(kernel, geometry, half, dtype, monkeypatch):
    """Both work decompositions of the CUDA kernels, forced through the override."""
    positions, cell, pbc, cutoff = geometry
    expected = run(positions, cell, pbc, cutoff, device="cpu", dtype=dtype, half=half)
    monkeypatch.setenv("TORCH_NBLIST_KERNEL", kernel)
    actual = run(positions, cell, pbc, cutoff, device="cuda", dtype=dtype, half=half)
    assert torch.equal(actual.edge_index.cpu(), expected.edge_index)
    assert torch.equal(actual.shifts.cpu(), expected.shifts)


@needs_cuda
def test_large_system_on_cuda(dtype):
    cell = matrix([[60.0, 0.0, 0.0], [10.0, 55.0, 0.0], [-5.0, 12.0, 50.0]])
    positions = in_cell(60000, cell, seed=43)
    for half in (False, True):
        on_cpu = run(positions, cell, True, 3.0, device="cpu", dtype=dtype, half=half)
        on_gpu = run(positions, cell, True, 3.0, device="cuda", dtype=dtype, half=half)
        assert on_cpu.edge_index.shape[1] > 1_000_000 // (2 if half else 1)
        assert torch.equal(on_gpu.edge_index.cpu(), on_cpu.edge_index)
        assert torch.equal(on_gpu.shifts.cpu(), on_cpu.shifts)


@needs_cuda
def test_invalid_kernel_override(monkeypatch):
    monkeypatch.setenv("TORCH_NBLIST_KERNEL", "fastest")
    with pytest.raises(RuntimeError, match="TORCH_NBLIST_KERNEL"):
        torch_nblist.neighbor_list(torch.rand(10, 3, device="cuda"), 0.5)


def test_reference_helpers():
    positions, cell, pbc, cutoff = GEOMETRIES["triclinic"]
    result = neighbor_list_brute_force(positions, cutoff, cell=cell, pbc=pbc)
    ordered = canonical_order(result)
    assert torch.equal(rows(ordered), sort_rows(rows(result)))
    longest = distances(rows(ordered), positions, cell).max().item()
    assert math.isclose(longest, cutoff, rel_tol=0.05)


def test_invalid_arguments(device):
    positions = uniform(10, 5.0, seed=44).to(device)
    with pytest.raises(ValueError, match=r"shape \(N, 3\)"):
        torch_nblist.neighbor_list(positions[:, :2], 2.0)
    with pytest.raises(TypeError, match="float32 or float64"):
        torch_nblist.neighbor_list(positions.long(), 2.0)
    with pytest.raises(ValueError, match="need a cell"):
        torch_nblist.neighbor_list(positions, 2.0, pbc=True)
    with pytest.raises(ValueError, match="one flag or three"):
        torch_nblist.neighbor_list(positions, 2.0, cell=cubic(5.0), pbc=(True, False))
    with pytest.raises(ValueError, match=r"shape \(3, 3\)"):
        torch_nblist.neighbor_list(positions, 2.0, cell=[5.0, 5.0, 5.0], pbc=True)
    with pytest.raises(RuntimeError, match="cutoff must be positive"):
        torch_nblist.neighbor_list(positions, -1.0)
    with pytest.raises(RuntimeError, match="must not be singular"):
        torch_nblist.neighbor_list(positions, 2.0, cell=torch.ones(3, 3), pbc=True)
    with pytest.raises(RuntimeError, match="too large for this cell"):
        torch_nblist.neighbor_list(positions, 1e6, cell=cubic(1.0), pbc=True)
