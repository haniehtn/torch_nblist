"""Time and peak memory of building a full neighbor list.

System: an fcc crystal (lattice constant 3.61, as copper in angstrom) with every
atom displaced by up to 0.02 along each axis, in a cubic periodic box. With a
cutoff of 5.0 every atom has 42 neighbors. All contenders return the same
pairs, as central atom, neighbor and periodic shift.

GPU contenders:
    torch_nblist       this package (torch_nblist_atom and torch_nblist_cell force one of
                       its two kernel variants through TORCH_NBLIST_KERNEL)
    nvalchemi_list     NVIDIA ALCHEMI Toolkit-Ops, pair-list output
    nvalchemi_matrix   NVIDIA ALCHEMI Toolkit-Ops, its native neighbor-matrix output
    vesin_cuda         vesin on a CUDA tensor
CPU contenders:
    torch_nblist_cpu   this package, with --cpu-threads threads
    vesin_cpu          vesin, with --cpu-threads threads
    matscipy           matscipy.neighbours.neighbour_list
    ase                ase.neighborlist.primitive_neighbor_list

Protocol per cell: 2 warm-up calls, then repeated calls until --max-repeats or
--cell-seconds is reached (at least --min-repeats), each followed by a device
synchronization. Median, minimum and maximum are written. Peak memory is the
growth of torch.cuda.max_memory_allocated() during one extra call, so it counts
the tensors PyTorch allocates but not a library's own buffers. Once a contender
runs out of memory, fails, or needs more than --max-call-seconds for one call,
it is not run at larger sizes.

Every contender is checked against torch_nblist: the number of pairs always,
and the pairs themselves up to --verify-atoms atoms.

The run stops cleanly between cells when the file given by --stop-file exists.
"""

import argparse
import contextlib
import csv
import json
import os
import platform
import statistics
import subprocess
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
import torch

import torch_nblist

LATTICE_CONSTANT = 3.61
DISPLACEMENT = 0.02
FIELDS = [
    "impl",
    "n_atoms",
    "n_pairs",
    "dtype",
    "status",
    "repeats",
    "median_ms",
    "min_ms",
    "max_ms",
    "peak_mem_mib",
    "check",
]


@dataclass
class System:
    positions: torch.Tensor  # (N, 3) on the contender's device
    cell: torch.Tensor  # (3, 3) on the CPU
    cutoff: float


@dataclass
class Contender:
    device: str
    build: Callable  # System -> (i, j, shifts) as tensors or arrays
    sync: Callable | None = None  # extra synchronization after a call
    env: dict = field(default_factory=dict)  # environment overrides while it runs


def fcc_system(n_cells, dtype, device, cutoff):
    basis = torch.tensor([[0.0, 0.0, 0.0], [0.5, 0.5, 0.0], [0.5, 0.0, 0.5], [0.0, 0.5, 0.5]])
    index = torch.arange(n_cells, dtype=torch.float64)
    origins = torch.cartesian_prod(index, index, index)
    sites = (origins[:, None, :] + basis.double()[None, :, :]).reshape(-1, 3) * LATTICE_CONSTANT
    generator = torch.Generator().manual_seed(n_cells)
    noise = (torch.rand(sites.shape, generator=generator, dtype=torch.float64) - 0.5) * 2.0
    positions = sites + DISPLACEMENT * noise
    cell = torch.eye(3, dtype=torch.float64) * (LATTICE_CONSTANT * n_cells)
    return System(positions.to(device=device, dtype=dtype), cell.to(dtype), cutoff)


def build_contenders(names, cpu_threads, max_neighbors):
    contenders = {}

    def ours(system):
        edge_index, shifts = torch_nblist.neighbor_list(
            system.positions, system.cutoff, cell=system.cell, pbc=True
        )
        return edge_index[0], edge_index[1], shifts

    if "torch_nblist" in names:
        contenders["torch_nblist"] = Contender("cuda", ours)
    for kernel in ("atom", "cell"):
        if f"torch_nblist_{kernel}" in names:
            contenders[f"torch_nblist_{kernel}"] = Contender(
                "cuda", ours, env={"TORCH_NBLIST_KERNEL": kernel}
            )

    if "nvalchemi_list" in names or "nvalchemi_matrix" in names:
        import warp
        from nvalchemiops.torch.neighbors import neighbor_list as nvalchemi_neighbor_list

        def nvalchemi(system, as_list):
            device = system.positions.device
            return nvalchemi_neighbor_list(
                system.positions,
                system.cutoff,
                cell=system.cell.to(device).unsqueeze(0),
                pbc=torch.ones(3, dtype=torch.bool, device=device),
                max_neighbors=max_neighbors,
                return_neighbor_list=as_list,
            )

        def nvalchemi_list(system):
            pairs, _, shifts = nvalchemi(system, as_list=True)
            return pairs[0], pairs[1], shifts

        def nvalchemi_matrix(system):
            matrix, counts, shifts = nvalchemi(system, as_list=False)

            # Not part of the library's output: unpack the matrix so it can be checked.
            def unpack():
                n_atoms, width = matrix.shape
                filled = torch.arange(width, device=matrix.device)[None, :] < counts[:, None]
                i = torch.arange(n_atoms, device=matrix.device)[:, None].expand_as(matrix)[filled]
                return i, matrix[filled], shifts[filled]

            return unpack

        if "nvalchemi_list" in names:
            contenders["nvalchemi_list"] = Contender("cuda", nvalchemi_list, warp.synchronize)
        if "nvalchemi_matrix" in names:
            contenders["nvalchemi_matrix"] = Contender("cuda", nvalchemi_matrix, warp.synchronize)

    if "vesin_cuda" in names or "vesin_cpu" in names:
        import vesin

        def vesin_cuda(system):
            calculator = vesin.NeighborList(cutoff=system.cutoff, full_list=True)
            return calculator.compute(
                system.positions, system.cell.to(system.positions.device), True, "ijS"
            )

        def vesin_cpu(system):
            calculator = vesin.NeighborList(
                cutoff=system.cutoff, full_list=True, n_threads=cpu_threads
            )
            return calculator.compute(system.positions.numpy(), system.cell.numpy(), True, "ijS")

        if "vesin_cuda" in names:
            contenders["vesin_cuda"] = Contender("cuda", vesin_cuda)
        if "vesin_cpu" in names:
            contenders["vesin_cpu"] = Contender("cpu", vesin_cpu)

    if "torch_nblist_cpu" in names:
        contenders["torch_nblist_cpu"] = Contender("cpu", ours)

    if "matscipy" in names:
        from matscipy.neighbours import neighbour_list

        def matscipy(system):
            return neighbour_list(
                "ijS",
                positions=system.positions.numpy(),
                cell=system.cell.numpy(),
                pbc=[True, True, True],
                cutoff=system.cutoff,
            )

        contenders["matscipy"] = Contender("cpu", matscipy)

    if "ase" in names:
        from ase.neighborlist import primitive_neighbor_list

        def ase(system):
            return primitive_neighbor_list(
                "ijS",
                [True, True, True],
                system.cell.numpy(),
                system.positions.numpy(),
                system.cutoff,
            )

        contenders["ase"] = Contender("cpu", ase)
    return contenders


def as_table(result):
    """(i, j, shifts) from any contender as a sorted (P, 5) int64 tensor on the CPU."""
    if callable(result):
        result = result()
    i, j, shifts = (
        torch.as_tensor(np.asarray(x.cpu() if torch.is_tensor(x) else x)) for x in result
    )
    table = torch.cat([i.long()[:, None], j.long()[:, None], shifts.long()], dim=1)
    order = torch.arange(table.shape[0])
    for column in reversed(range(5)):
        order = order[torch.argsort(table[order, column], stable=True)]
    return table[order]


def count_pairs(result):
    if callable(result):
        result = result()
    return int(result[0].shape[0])


def timed(contender, system):
    start = time.perf_counter()
    result = contender.build(system)
    if contender.device == "cuda":
        torch.cuda.synchronize()
    if contender.sync is not None:
        contender.sync()
    return time.perf_counter() - start, result


def run_cell(contender, system, args):
    first, result = timed(contender, system)
    row = {"status": "ok"}
    if first > args.max_call_seconds:
        # Too slow to repeat: report the single call and stop this contender here.
        row.update(
            status="slow", repeats=1, median_ms=first * 1e3, min_ms=first * 1e3, max_ms=first * 1e3
        )
        return row, result
    timed(contender, system)  # second warm-up call

    times, total = [], 0.0
    while len(times) < args.max_repeats and (
        len(times) < args.min_repeats or total < args.cell_seconds
    ):
        elapsed, result = timed(contender, system)
        times.append(elapsed)
        total += elapsed
    row.update(
        repeats=len(times),
        median_ms=statistics.median(times) * 1e3,
        min_ms=min(times) * 1e3,
        max_ms=max(times) * 1e3,
    )
    if contender.device == "cuda":
        del result
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        before = torch.cuda.memory_allocated()
        _, result = timed(contender, system)
        row["peak_mem_mib"] = (torch.cuda.max_memory_allocated() - before) / 2**20
    return row, result


def environment(args):
    info = {
        "date": time.strftime("%Y-%m-%d %H:%M:%S %Z"),
        "command": " ".join(sys.argv),
        "gpu": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "cuda_runtime": torch.version.cuda,
        "torch_nblist": torch_nblist.__version__,
        "python": platform.python_version(),
        "cpu": platform.processor() or platform.machine(),
        "cpu_threads": args.cpu_threads,
        "system": {
            "lattice": "fcc",
            "lattice_constant": LATTICE_CONSTANT,
            "displacement": DISPLACEMENT,
            "cutoff": args.cutoff,
        },
        "dtype": args.dtype,
        "memory_fraction": args.memory_fraction,
        "protocol": {
            "warmup_calls": 2,
            "min_repeats": args.min_repeats,
            "max_repeats": args.max_repeats,
            "cell_seconds": args.cell_seconds,
            "max_call_seconds": args.max_call_seconds,
        },
    }
    with contextlib.suppress(OSError):
        info["driver"] = subprocess.run(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader", "-i", "0"],
            capture_output=True,
            text=True,
        ).stdout.strip()
        with open("/proc/cpuinfo") as f:
            models = [line.split(":", 1)[1].strip() for line in f if line.startswith("model name")]
        info["cpu"] = models[0] if models else info["cpu"]
    for module in ("nvalchemiops", "warp", "vesin", "matscipy", "ase"):
        with contextlib.suppress(Exception):
            info[module] = __import__(module).__version__
    return info


def run(args, contenders, dtype, record):
    """Runs all cells; returns False if the stop file ended the run early."""
    reference_impl = next(iter(contenders))  # the others are compared with its list
    retired = {}  # impl -> why the contender is no longer run
    for n_cells in args.cells:
        reference = None
        for impl, contender in contenders.items():
            if os.path.exists(args.stop_file):
                print(f"stop file {args.stop_file} found, stopping", flush=True)
                return False
            row = dict(impl=impl, n_atoms=4 * n_cells**3, dtype=args.dtype)
            if impl in retired:
                row["status"] = "not_run_" + retired[impl]
                record(row)
                continue
            system = fcc_system(n_cells, dtype, contender.device, args.cutoff)
            os.environ.update(contender.env)
            try:
                result, pairs = run_cell(contender, system, args)
                row.update(result)
                row["n_pairs"] = count_pairs(pairs)
                verify = row["n_atoms"] <= args.verify_atoms
                summary = (row["n_pairs"], as_table(pairs) if verify else None)
                if impl == reference_impl:
                    reference = summary
                elif reference is not None:
                    same = summary[0] == reference[0]
                    if same and verify:
                        same = torch.equal(summary[1], reference[1])
                        row["check"] = "same_pairs" if same else "DIFFERENT_PAIRS"
                    else:
                        row["check"] = "same_count" if same else "DIFFERENT_COUNT"
                if result["status"] == "slow":
                    retired[impl] = "slow"
                del pairs, summary
            except torch.OutOfMemoryError:
                row["status"] = "oom"
                retired[impl] = "oom"
            except Exception as error:  # record the failure and go on with the others
                print(f"{impl} failed at N={row['n_atoms']}: {error!r}", flush=True)
                row["status"] = "error_" + type(error).__name__
                retired[impl] = "error"
            finally:
                for key in contender.env:
                    del os.environ[key]
            del system
            if contender.device == "cuda":
                torch.cuda.empty_cache()
            record(row)
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--cells",
        type=int,
        nargs="+",
        default=[3, 6, 9, 14, 20, 29, 42, 63, 91, 136],
        help="fcc cells per box edge; a box holds 4 * cells^3 atoms",
    )
    parser.add_argument(
        "--impls",
        nargs="+",
        default=[
            "torch_nblist",
            "nvalchemi_list",
            "nvalchemi_matrix",
            "vesin_cuda",
            "torch_nblist_cpu",
            "vesin_cpu",
            "matscipy",
            "ase",
        ],
    )
    parser.add_argument("--dtype", choices=["float32", "float64"], default="float32")
    parser.add_argument("--cutoff", type=float, default=5.0)
    parser.add_argument(
        "--max-neighbors",
        type=int,
        default=64,
        help="row capacity of the NVIDIA toolkit's neighbor matrix",
    )
    parser.add_argument("--min-repeats", type=int, default=5)
    parser.add_argument("--max-repeats", type=int, default=30)
    parser.add_argument("--cell-seconds", type=float, default=10.0)
    parser.add_argument("--max-call-seconds", type=float, default=30.0)
    parser.add_argument("--verify-atoms", type=int, default=120_000)
    parser.add_argument("--cpu-threads", type=int, default=32)
    parser.add_argument(
        "--memory-fraction",
        type=float,
        default=0.5,
        help="cap of PyTorch's share of the GPU memory",
    )
    parser.add_argument("--out", default="benchmarks/results/bench")
    parser.add_argument("--stop-file", default="benchmarks/results/STOP")
    args = parser.parse_args()

    if not (torch_nblist.WITH_CUDA and torch.cuda.is_available()):
        sys.exit("this benchmark needs the CUDA kernels and a GPU")
    torch.cuda.set_per_process_memory_fraction(args.memory_fraction)
    torch.set_num_threads(args.cpu_threads)
    contenders = build_contenders(args.impls, args.cpu_threads, args.max_neighbors)

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out + ".json", "w") as f:
        json.dump(environment(args), f, indent=2)
    with open(args.out + ".csv", "w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=FIELDS)
        writer.writeheader()

        def record(row):
            for key in ("median_ms", "min_ms", "max_ms", "peak_mem_mib"):
                if key in row:
                    row[key] = f"{row[key]:.4f}"
            writer.writerow(row)
            out.flush()
            print(row, flush=True)

        if run(args, contenders, getattr(torch, args.dtype), record):
            print("done", flush=True)


if __name__ == "__main__":
    main()
