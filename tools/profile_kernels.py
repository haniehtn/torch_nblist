"""One neighbor-list build on the benchmark crystal, for profilers.

    ncu --kernel-name regex:'(count|fill)_(atom|cell)_kernel' --launch-count 2 \\
        --set full -o profile python tools/profile_kernels.py --cells 63

The system is that of benchmarks/bench.py: a perturbed fcc crystal with lattice
constant 3.61 in a cubic periodic box, cutoff 5.0 (42 neighbors per atom).
"""

import argparse
import sys

import torch

import torch_nblist

sys.path.insert(0, "benchmarks")
from bench import fcc_system  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--cells", type=int, default=63, help="fcc cells per box edge")
    parser.add_argument("--cutoff", type=float, default=5.0)
    parser.add_argument("--dtype", choices=["float32", "float64"], default="float32")
    args = parser.parse_args()

    system = fcc_system(args.cells, getattr(torch, args.dtype), "cuda", args.cutoff)
    neighbors = torch_nblist.neighbor_list(
        system.positions, system.cutoff, cell=system.cell, pbc=True
    )
    torch.cuda.synchronize()
    n_atoms = system.positions.shape[0]
    n_pairs = neighbors.edge_index.shape[1]
    print(f"N = {n_atoms}: {n_pairs} pairs ({n_pairs / n_atoms:.1f} per atom)")


if __name__ == "__main__":
    main()
