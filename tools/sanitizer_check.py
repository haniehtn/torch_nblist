"""Small end-to-end run of the CUDA kernels, meant for NVIDIA compute-sanitizer.

    compute-sanitizer --tool memcheck  python tools/sanitizer_check.py
    compute-sanitizer --tool racecheck python tools/sanitizer_check.py

Every case builds a list on the GPU and compares it, pair by pair and in
order, with the list from the CPU backend, so a clean sanitizer report can be
matched to result rows that show the kernels really ran. Covered: both kernel
granularities, float32 and float64, full and half lists, and open, periodic,
triclinic, partly periodic and dense systems, including a cell smaller than
the cutoff.
"""

import os
import sys

import torch

import torch_nblist


def geometries():
    generator = torch.Generator().manual_seed(0)

    def points(n, extent):
        return torch.rand(n, 3, generator=generator, dtype=torch.float64) * torch.tensor(extent)

    triclinic = torch.tensor([[9.0, 0.0, 0.0], [2.5, 8.0, 0.0], [-1.5, 3.0, 7.0]])
    slab = torch.tensor([[8.0, 0.0, 0.0], [3.0, 7.0, 0.0], [0.0, 0.0, 9.0]])
    tiny = torch.eye(3) * 2.2
    return [
        ("open", points(500, [12.0, 12.0, 12.0]), None, False, 2.5),
        ("periodic", points(500, [10.0, 10.0, 10.0]), torch.eye(3) * 10.0, True, 2.5),
        ("triclinic", points(400, [1.0, 1.0, 1.0]) @ triclinic.double(), triclinic, True, 2.7),
        ("slab", points(400, [8.0, 8.0, 30.0]), slab, (True, True, False), 2.6),
        ("images", points(9, [2.2, 2.2, 2.2]), tiny, True, 5.0),
        ("dense", points(400, [3.0, 3.0, 3.0]), None, False, 2.5),
    ]


def main() -> int:
    if not (torch_nblist.WITH_CUDA and torch.cuda.is_available()):
        print("FAIL: this check needs the CUDA kernels and a GPU")
        return 1
    print(f"device: {torch.cuda.get_device_name(0)}, torch {torch.__version__}")

    failures = 0
    for kernel in ("atom", "cell"):
        os.environ["TORCH_NBLIST_KERNEL"] = kernel
        for dtype in (torch.float32, torch.float64):
            for label, positions, cell, pbc, cutoff in geometries():
                for half in (False, True):
                    positions = positions.to(dtype)
                    cell_t = None if cell is None else cell.to(dtype)
                    args = dict(cell=cell_t, pbc=pbc, half=half)
                    on_cpu = torch_nblist.neighbor_list(positions, cutoff, **args)
                    on_gpu = torch_nblist.neighbor_list(positions.cuda(), cutoff, **args)
                    torch.cuda.synchronize()
                    n_pairs = on_cpu.edge_index.shape[1]
                    ok = (
                        n_pairs > 0
                        and torch.equal(on_gpu.edge_index.cpu(), on_cpu.edge_index)
                        and torch.equal(on_gpu.shifts.cpu(), on_cpu.shifts)
                    )
                    failures += not ok
                    print(
                        f"{'ok  ' if ok else 'FAIL'} {kernel} {str(dtype):14s} {label:10s} "
                        f"{'half' if half else 'full'} pairs={n_pairs:7d} "
                        f"gpu_pairs={on_gpu.edge_index.shape[1]:7d}"
                    )
    print("verify_ok" if failures == 0 else f"verify_failed ({failures} cases)")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
