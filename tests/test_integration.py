"""Integration with PyTorch's operator machinery: opcheck, torch.compile, torch.export."""

import pytest
import torch

import torch_nblist
from conftest import cubic, uniform

CUTOFF = 2.5


def sample_inputs(device, dtype):
    positions = uniform(64, 6.0, seed=30).to(device=device, dtype=dtype)
    cell = torch.tensor([[6.0, 0.0, 0.0], [1.0, 6.0, 0.0], [0.0, 0.5, 6.0]], dtype=dtype)
    yield positions, None, False, False, False, CUTOFF, False
    yield positions, cell, True, True, True, CUTOFF, False
    yield positions, cell, True, True, False, CUTOFF, True
    yield positions, cell.to(device), True, False, True, CUTOFF, True


def test_opcheck(device, dtype):
    """Schema, autograd registration, FakeTensor kernel and AOT dispatch of the operator."""
    op = torch.ops.torch_nblist.neighbor_list.default
    for args in sample_inputs(device, dtype):
        torch.library.opcheck(op, args)


def energy(positions, cell):
    """Truncated Lennard-Jones energy; the neighbor list is rebuilt on every call."""
    neighbors = torch_nblist.neighbor_list(positions, CUTOFF, cell=cell, pbc=True)
    r = torch_nblist.pair_distances(positions, neighbors.edge_index, neighbors.shifts, cell)
    return 0.5 * (4.0 * (r**-12 - r**-6)).sum()


def lattice(n_side, spacing, device):
    grid = torch.arange(n_side, dtype=torch.float64)
    sites = torch.cartesian_prod(grid, grid, grid) * spacing
    return (sites + uniform(n_side**3, 0.1, seed=31)).to(device)


def check_compiled(compiled, device):
    for n_side in (4, 5):  # two system sizes, with different numbers of pairs
        cell = cubic(1.2 * n_side).to(device)
        positions = lattice(n_side, 1.2, device).requires_grad_()
        (expected_grad,) = torch.autograd.grad(energy(positions, cell), positions)
        value = compiled(positions, cell)
        (grad,) = torch.autograd.grad(value, positions)
        torch.testing.assert_close(value, energy(positions, cell), rtol=1e-10, atol=1e-10)
        torch.testing.assert_close(grad, expected_grad, rtol=1e-9, atol=1e-9)


@pytest.mark.parametrize("backend", ["aot_eager", "inductor"])
def test_torch_compile(backend, device):
    """With default settings torch.compile splits the graph at the operator, as it does for
    every operator whose output size depends on the data (torch.nonzero, for example)."""
    check_compiled(torch.compile(energy, backend=backend), device)

    cell = cubic(4.8).to(device)
    explanation = torch._dynamo.explain(energy)(lattice(4, 1.2, device), cell)
    assert explanation.graph_break_count == 1
    assert "Dynamic shape operator" in str(explanation.break_reasons[0])


@pytest.mark.parametrize("backend", ["aot_eager", "inductor"])
def test_torch_compile_single_graph(backend, device):
    """With capture_dynamic_output_shape_ops the operator is traced into one graph: its
    FakeTensor kernel gives the number of pairs a symbolic size."""
    with torch._dynamo.config.patch(capture_dynamic_output_shape_ops=True):
        check_compiled(torch.compile(energy, backend=backend, fullgraph=True), device)

        cell = cubic(4.8).to(device)
        explanation = torch._dynamo.explain(energy)(lattice(4, 1.2, device), cell)
        assert explanation.graph_count == 1
        assert explanation.graph_break_count == 0


class Energy(torch.nn.Module):
    def forward(self, positions, cell):
        return energy(positions, cell)


def test_torch_export(device):
    cell = cubic(4.8).to(device)
    positions = lattice(4, 1.2, device)
    exported = torch.export.export(Energy(), (positions, cell))
    targets = [str(node.target) for node in exported.graph.nodes if node.op == "call_function"]
    assert any("torch_nblist.neighbor_list" in target for target in targets)
    torch.testing.assert_close(exported.module()(positions, cell), energy(positions, cell))
