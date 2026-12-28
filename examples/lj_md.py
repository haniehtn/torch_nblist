"""Molecular dynamics of a Lennard-Jones fluid with forces from autograd.

    python examples/lj_md.py --out docs/img/lj_md.png

Every step rebuilds the neighbor list with torch_nblist, evaluates the
potential energy from the pair distances, and takes the forces as the negative
gradient of that energy with respect to the positions. The system starts as an
fcc crystal at reduced density 0.8442 with random velocities, melts, and is
integrated at constant energy with the velocity Verlet scheme, so the total
energy should stay constant. Reduced Lennard-Jones units are used throughout.
"""

import argparse
import time

import torch

import torch_nblist

CUTOFF = 2.5
ENERGY_SHIFT = 4.0 * (CUTOFF**-12 - CUTOFF**-6)


def fcc(n_cells, density, device):
    spacing = (4.0 / density) ** (1.0 / 3.0)
    basis = torch.tensor([[0.0, 0.0, 0.0], [0.5, 0.5, 0.0], [0.5, 0.0, 0.5], [0.0, 0.5, 0.5]])
    index = torch.arange(n_cells, dtype=torch.float32)
    origins = torch.cartesian_prod(index, index, index)
    positions = (origins[:, None, :] + basis[None, :, :]).reshape(-1, 3) * spacing
    return positions.to(device), torch.eye(3) * (spacing * n_cells)


def energy_and_forces(positions, cell, timings):
    """Potential energy of the truncated and shifted fluid, and the forces on all atoms."""
    start = time.perf_counter()
    neighbors = torch_nblist.neighbor_list(positions, CUTOFF, cell=cell, pbc=True)
    timings["neighbor list"] += time.perf_counter() - start

    start = time.perf_counter()
    positions = positions.detach().requires_grad_()
    r = torch_nblist.pair_distances(positions, neighbors.edge_index, neighbors.shifts, cell)
    inv_r6 = r**-6
    energy = 0.5 * (4.0 * (inv_r6 * inv_r6 - inv_r6) - ENERGY_SHIFT).sum()
    (gradient,) = torch.autograd.grad(energy, positions)
    if positions.is_cuda:
        torch.cuda.synchronize()
    timings["energy and forces"] += time.perf_counter() - start
    return energy.detach(), -gradient, neighbors.edge_index.shape[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--cells", type=int, default=20, help="fcc cells per box edge")
    parser.add_argument("--density", type=float, default=0.8442)
    parser.add_argument("--temperature", type=float, default=1.5, help="of the initial velocities")
    parser.add_argument("--dt", type=float, default=0.004)
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--out", default=None, help="write a figure to this file")
    args = parser.parse_args()

    device = torch.device(args.device)
    positions, cell = fcc(args.cells, args.density, device)
    n_atoms = positions.shape[0]
    generator = torch.Generator(device=device).manual_seed(args.seed)
    velocities = torch.randn(n_atoms, 3, generator=generator, device=device)
    velocities = (velocities - velocities.mean(0)) * args.temperature**0.5

    timings = {"neighbor list": 0.0, "energy and forces": 0.0}
    potential, forces, n_pairs = energy_and_forces(positions, cell, timings)
    timings = dict.fromkeys(timings, 0.0)  # do not count the warm-up call
    history = []
    start = time.perf_counter()
    for _ in range(args.steps):
        velocities = velocities + 0.5 * args.dt * forces
        positions = positions + args.dt * velocities
        potential, forces, n_pairs = energy_and_forces(positions, cell, timings)
        velocities = velocities + 0.5 * args.dt * forces
        kinetic = 0.5 * (velocities * velocities).sum()
        history.append(torch.stack([kinetic, potential]))
    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - start

    history = torch.stack(history).double().cpu() / n_atoms  # (steps, 2), per atom
    total = history.sum(1)
    drift = (total - total[0]).abs().max().item()
    print(f"{n_atoms} atoms, {n_pairs} pairs in the last list ({n_pairs / n_atoms:.1f} per atom)")
    print(
        f"device: {device}, {args.steps} steps in {elapsed:.2f} s "
        f"({1e3 * elapsed / args.steps:.2f} ms per step)"
    )
    for name, seconds in timings.items():
        print(f"  {name}: {1e3 * seconds / args.steps:.2f} ms per step")
    print(
        f"energy per atom: kinetic {history[-1, 0]:.4f}, potential {history[-1, 1]:.4f}, "
        f"total {total[-1]:.5f}"
    )
    print(
        f"largest change of the total energy per atom: {drift:.2e} "
        f"({drift / total[0].abs().item():.2e} of its value)"
    )
    settled = total[args.steps // 10 :]
    print(
        f"after the first tenth of the run it stays within "
        f"{(settled - settled.mean()).abs().max().item():.2e} of its mean"
    )

    if args.out:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        plt.rcParams.update(
            {
                "font.size": 9,
                "legend.frameon": False,
                "savefig.dpi": 200,
                "savefig.facecolor": "white",
                "axes.linewidth": 0.8,
            }
        )
        steps = torch.arange(1, args.steps + 1) * args.dt
        fig, (left, right) = plt.subplots(1, 2, figsize=(8.0, 3.2))
        left.plot(steps, history[:, 0], color="#f47230", linewidth=1.8, label="Kinetic")
        left.plot(steps, history[:, 1], color="#00b894", linewidth=1.8, label="Potential")
        left.plot(steps, total, color="#257de0", linewidth=1.8, label="Total")
        left.set_xlabel("Time")
        left.set_ylabel("Energy per atom")
        left.legend(loc="center right")
        right.plot(steps, total - total[0], color="#257de0", linewidth=1.2)
        right.set_xlabel("Time")
        right.set_ylabel("Change of the total energy per atom")
        fig.tight_layout()
        fig.savefig(args.out)
        print(f"figure written to {args.out}")


if __name__ == "__main__":
    main()
