# torch_nblist

Neighbor lists for PyTorch on the GPU: a cell-list search implemented as a custom C++/CUDA
operator.

```python
import torch
import torch_nblist

positions = torch.rand(100_000, 3, device="cuda") * 100.0
cell = torch.eye(3) * 100.0

neighbors = torch_nblist.neighbor_list(positions, cutoff=5.0, cell=cell, pbc=True)
vectors = torch_nblist.pair_vectors(positions, neighbors.edge_index, neighbors.shifts, cell)
```

Every model that acts on atoms within a cutoff (machine-learned interatomic potentials, classical
force fields, graph networks on point clouds) starts by finding the pairs. `torch_nblist` does
that on the device where the positions already are:

- **Any cell.** Triclinic cells, periodic along any subset of the lattice vectors, and cells
  smaller than the cutoff, where an atom sees several periodic images of the same neighbor.
- **The same list as ASE.** Pairs, order of the central atoms and shift vectors follow
  `ase.neighborlist.neighbor_list`, and the tests compare against it.
- **Deterministic.** The CPU and the CUDA backend return the same pairs in the same order.
- **A regular PyTorch operator.** Registered with `TORCH_LIBRARY`, with a FakeTensor kernel for
  its data-dependent output size, so it works under `torch.compile` and `torch.export`.

![Time and memory against the number of atoms](docs/img/benchmark.png)

NVIDIA H100 and AMD EPYC 7H12 (32 threads), float32, an fcc crystal with 42 neighbors per atom;
numbers and protocol under [Performance](#performance).

Time to build the full list on the GPU, in ms (fastest repeat):

| Atoms | torch_nblist | NVIDIA ALCHEMI, pair list | NVIDIA ALCHEMI, neighbor matrix | vesin (CUDA) |
|---:|---:|---:|---:|---:|
| 10,976 | 0.23 | 2.64 | 2.28 | 0.71 |
| 1,000,188 | 5.60 | 11.6 | 7.26 | 13.5 |
| 3,014,284 | 17.0 | 29.5 | 17.3 | 39.8 |
| 10,061,824 | 54.9 | 128 | 89.0 | 129 |

- **At 10⁶ atoms** a list takes 5.6 ms: 2.1× faster than the pair list of NVIDIA ALCHEMI
  Toolkit-Ops and 2.4× faster than vesin on the GPU.
- **The toolkit's neighbor matrix is closer.** It is a fixed-width table, a cheaper output than
  a pair list. It is 1.3× slower at 10⁶ atoms and level at 3·10⁶ atoms (17.3 ms against
  17.0 ms).
- **10⁷ atoms**, 4.2·10⁸ pairs, take 55 ms.
- **What the numbers cover.** One GPU model and one system. The libraries were called through
  their documented entry points with default settings, and no contender reused state between
  calls.

## What it returns

`neighbor_list(positions, cutoff, *, cell=None, pbc=False, half=False)` returns a named tuple:

| Field | Shape | Meaning |
|---|---|---|
| `edge_index` | `(2, P)` int64 | `edge_index[0]` is the central atom `i`, `edge_index[1]` its neighbor `j`; sorted by `i` |
| `shifts` | `(P, 3)` int32 | lattice vectors to add to atom `j`: the pair vector is `r_j - r_i + shifts @ cell` |

A pair is listed when its distance is strictly smaller than `cutoff`. An atom is never paired
with itself, but it is paired with its own periodic images. With `half=True` each pair appears
once instead of in both directions. The rows of `cell` are the lattice vectors, and positions may
lie outside the cell.

The list holds indices, so it is not differentiable. Gradients with respect to positions and cell
(forces and stress) flow through `pair_vectors` and `pair_distances`, which are ordinary tensor
operations on the list.

| Function | Purpose |
|---|---|
| `torch_nblist.neighbor_list(positions, cutoff, *, cell=None, pbc=False, half=False)` | the neighbor list |
| `torch_nblist.pair_vectors(positions, edge_index, shifts=None, cell=None)` | vectors from `i` to `j`, shape `(P, 3)`, differentiable |
| `torch_nblist.pair_distances(positions, edge_index, shifts=None, cell=None)` | their lengths, shape `(P,)` |
| `torch_nblist.reference.neighbor_list_brute_force(...)` | the same list by exhaustive search with built-in tensor operations (test oracle) |

## Installation

Requirements: Python ≥ 3.10, PyTorch, a C++17 compiler. For the CUDA kernels also a CUDA toolkit
(`nvcc`) whose major version matches the CUDA version of the installed PyTorch. Developed and
tested with PyTorch 2.16 (CUDA 13.2) on Linux; the build script accepts PyTorch ≥ 2.6, but older
versions were not tested.

```bash
pip install torch
pip install --no-build-isolation -e .      # add ".[test]" for the test dependencies
pytest
```

| Variable | Meaning |
|---|---|
| `CUDA_HOME` | toolkit to compile with (must contain `bin/nvcc`) |
| `USE_CUDA` | `auto` (default): build the CUDA kernels if a matching toolkit is found; `1`: require them; `0`: CPU only |

If the machine has no matching toolkit, the compiler can be installed next to PyTorch with pip.
For a PyTorch build with CUDA 13.2, for example:

```bash
pip install "nvidia-cuda-nvcc==13.2.*" "nvidia-nvvm==13.2.*" "nvidia-cuda-crt==13.2.*"
export CUDA_HOME=$(python -c "import nvidia, os; print(os.path.join(list(nvidia.__path__)[0], 'cu13'))")
```

The three packages must have the same version; `torch_nblist.WITH_CUDA` tells whether the CUDA
kernels were built.

## How it works

**Cell list in fractional coordinates.** Positions are mapped to fractional coordinates of the
cell and binned on a grid. Along each lattice direction the grid cells are at least as wide as
the cutoff, measured perpendicular to the other two lattice vectors, so the neighbors of an atom
lie in the surrounding block of cells. When the cell is narrower than the cutoff the block
extends over several periodic images, and each image contributes its own shift vector. One
kernel assigns the atoms to cells, a stable sort orders them, and a second kernel gathers the
sorted positions and finds the first atom of every cell by binary search.

**Count, prefix sum, fill.** The size of the list is not known in advance. A first kernel counts
the neighbors, a prefix sum turns the counts into offsets, and a second kernel writes every pair
to its final position. No lock, no atomic and no compaction pass is needed, and the output order
is fixed by the offsets instead of by thread scheduling.

**One thread per atom and stencil cell.** Each thread scans one neighboring cell for one atom, so
no thread has much sequential work. A second variant with one thread per atom exists for very
large stencils; both write the pairs in the same order.

**Identical on CPU and GPU.** Both passes and both backends must find exactly the same pairs:
a pair counted but not written would leave a hole in the list. The kernels share one header, the
compilers are told not to fuse multiply-adds, and the fill kernel never writes outside the range
that was counted for it.

## PyTorch integration

| Piece | How |
|---|---|
| Operator schema and kernels | `TORCH_LIBRARY` / `TORCH_LIBRARY_IMPL` for the CPU and CUDA dispatch keys ([`csrc/`](torch_nblist/csrc)) |
| FakeTensor kernel | `torch.library.register_fake`; the number of pairs is a fresh symbolic size |
| `torch.library.opcheck` | passes on CPU and CUDA: schema, autograd registration, FakeTensor, AOT dispatch |
| `torch.compile` | works; by default the graph is split at the operator, as for every operator whose output size depends on the data (`torch.nonzero`, for example). With `torch._dynamo.config.capture_dynamic_output_shape_ops = True` a function that builds the list and differentiates an energy through it compiles into a single graph |
| `torch.export` | the exported program contains the operator and reproduces the eager result |
| CPU threading | `at::parallel_for`, so `torch.set_num_threads` applies |

## Verification

`pytest` runs 193 tests on a machine without a GPU and 640 with one. They cover:

- **Agreement with two independent references** on 21 geometries: a brute-force search written
  with built-in tensor operations (full and half lists, float32 and float64), and
  `ase.neighborlist.primitive_neighbor_list` (full lists, float64).
- **Geometries**: open systems (many cells, a single cell, slabs, lines, sparse and dense
  clusters), cubic boxes with many, two or one cell per direction, cells smaller than the
  cutoff, triclinic and strongly skewed cells, a left-handed cell, atoms far outside the cell,
  cells periodic along one or two lattice vectors only, and a single atom with its own images.
- **Properties of the list**: sorted by the central atom, no duplicate, no self pair, every pair
  inside the cutoff, and the full list equal to the half list plus its mirror image.
- **Crystal coordination**: 12, 18, 42, 54 and 140 neighbors of an fcc lattice for five cutoffs,
  in a supercell and in a single unit cell that is smaller than the cutoff.
- **Gradients**: Lennard-Jones forces by autograd against the same computation on all pairs, zero
  net force, and the strain derivative against a finite difference.
- **Backends**: the CUDA list equal to the CPU list, pair by pair and in the same order, for both
  kernel variants, and on a triclinic system of 60,000 atoms.
- **Integration**: `opcheck`, `torch.compile` with two backends in both modes, and `torch.export`.

The CUDA kernels were also run under NVIDIA compute-sanitizer with
[`tools/sanitizer_check.py`](tools/sanitizer_check.py) (48 cases: both kernel variants, both
precisions, six geometries, full and half lists). `memcheck` reported 0 errors and `racecheck` 0
hazards, with all 48 lists equal to the CPU lists.

## Performance

### Setup

| | |
|---|---|
| GPU | NVIDIA H100 PCIe, 80 GB, driver 580.173.02 |
| CPU | AMD EPYC 7H12 (64 cores per socket), 32 threads used |
| Software | PyTorch 2.16.0 with CUDA 13.2; extension built with nvcc 13.2.86 and GCC 13.3 at `-O3` |
| System | fcc crystal, lattice constant 3.61, every atom displaced by up to 0.02 along each axis, cubic periodic box |
| List | cutoff 5.0, full list: 42 neighbors per atom |
| Precision | float32 |
| Date | 2026-12-28 |

All contenders build the same full list with shift vectors:

- **torch_nblist**: this operator, on the GPU and on the CPU.
- **NVIDIA toolkit**: `neighbor_list` of
  [NVIDIA ALCHEMI Toolkit-Ops](https://pypi.org/project/nvalchemi-toolkit-ops/) 0.6.0 with its
  default method selection and a row capacity of 64, once returning a pair list and once
  returning its native neighbor matrix.
- **vesin** 0.7.0: `NeighborList.compute` on a CUDA tensor, and on the CPU with 32 threads.
- **matscipy** 1.3.1 and **ASE** 3.30.0 on the CPU.

Protocol: two warm-up calls, then up to 30 timed calls (at least 5, within 10 s), each followed
by a device synchronization. The tables give the fastest repeat: the machine was shared, and the
second GPU and most CPU cores were busy with unrelated jobs, which makes the CPU timings in
particular vary between repeats. For the GPU contenders the median is at most 10 % above the
fastest repeat. Peak memory is the growth of `torch.cuda.max_memory_allocated()`
during one call, so it counts the tensors PyTorch allocates; a library's own buffers come on top.

Every contender is compared with `torch_nblist`: the pairs themselves up to 120,000 atoms and
the number of pairs above. All of them return the same list at every size.

### Results

Time (ms) on the GPU:

| Atoms | torch_nblist | NVIDIA toolkit, pair list | NVIDIA toolkit, neighbor matrix | vesin |
|---:|---:|---:|---:|---:|
| 108 | 0.21 | 2.35 | 1.90 | 0.64 |
| 864 | 0.19 | 2.35 | 1.90 | 0.59 |
| 2,916 | 0.19 | 2.43 | 2.10 | 0.69 |
| 10,976 | 0.23 | 2.64 | 2.28 | 0.71 |
| 32,000 | 0.32 | 2.73 | 2.34 | 1.03 |
| 97,556 | 0.70 | 3.23 | 2.64 | 1.73 |
| 296,352 | 1.74 | 4.86 | 3.63 | 4.33 |
| 1,000,188 | 5.60 | 11.6 | 7.26 | 13.5 |
| 3,014,284 | 17.0 | 29.5 | 17.3 | 39.8 |
| 10,061,824 | 54.9 | 128 | 89.0 | 129 |

Time (ms) on the CPU:

| Atoms | torch_nblist | vesin | matscipy | ASE |
|---:|---:|---:|---:|---:|
| 108 | 0.45 | 0.26 | 1.01 | 13.2 |
| 864 | 0.99 | 1.50 | 8.81 | 84.8 |
| 2,916 | 1.30 | 3.03 | 29.5 | 277 |
| 10,976 | 2.12 | 9.89 | 92.8 | 999 |
| 32,000 | 5.80 | 10.8 | 283 | 3,348 |
| 97,556 | 26.7 | 38.2 | 904 | 10,850 |
| 296,352 | 69.7 | 175 | 2,604 | 32,412\* |
| 1,000,188 | 206 | 561 | 8,766 | n/a |
| 3,014,284 | 633 | 1,728 | 26,070 | n/a |
| 10,061,824 | 1,930 | 5,874 | 82,147\* | n/a |

\* one call; calls longer than 30 s are not repeated, and the contender is not run at larger
sizes.

Peak GPU memory (MiB):

| Atoms | torch_nblist | NVIDIA toolkit, pair list | NVIDIA toolkit, neighbor matrix | vesin |
|---:|---:|---:|---:|---:|
| 108 | 0.14 | 0.29 | 0.11 | 0.13 |
| 864 | 1.10 | 2.29 | 0.85 | 0.99 |
| 2,916 | 3.72 | 7.72 | 2.86 | 3.34 |
| 10,976 | 14.0 | 29.9 | 11.1 | 12.6 |
| 32,000 | 40.8 | 86.8 | 32.8 | 37.2 |
| 97,556 | 124 | 263 | 99.0 | 113 |
| 296,352 | 379 | 796 | 300 | 339 |
| 1,000,188 | 1,277 | 2,678 | 1,009 | 1,145 |
| 3,014,284 | 3,843 | 8,065 | 3,040 | 3,450 |
| 10,061,824 | 12,824 | 26,909 | 10,136 | 11,515 |

In plain words:

- On the GPU `torch_nblist` is the fastest of the four at every size except 3·10⁶ atoms, where
  it is level with the toolkit's neighbor matrix (17.0 ms and 17.3 ms).
- Up to 10⁴ atoms a list takes about 0.2 ms: 3× to 4× less than vesin and 9× to 13× less than
  the NVIDIA toolkit.
- At 10⁶ atoms it takes 5.6 ms, against 7.3 ms for the toolkit's neighbor matrix, 11.6 ms for
  its pair list and 13.5 ms for vesin.
- 10⁷ atoms, 4.2·10⁸ pairs, take 55 ms.
- Memory is set by the output, 28 bytes per pair, plus about 4 bytes per pair of working
  storage. vesin needs about 10 % less and the toolkit's neighbor matrix about 20 % less; the
  toolkit's pair list needs twice as much.
- On the CPU with 32 threads it is 1.4× to 4.7× faster than vesin from 10³ atoms upward, and
  slower below.

The contenders differ in what they return. The toolkit's neighbor matrix is a fixed-width int32
table, a cheaper output than a pair list with int64 indices. The libraries were used through
their documented entry points with default settings; the toolkit's prepared state for repeated
calls and vesin's skin option were not used, and `torch_nblist` has no such reuse either.

### The two kernel variants

![The two kernel variants](docs/img/kernels.png)

One thread per atom and stencil cell is 1.3× to 1.9× faster than one thread per atom at every
size measured, so it is the default; `TORCH_NBLIST_KERNEL=atom|cell` forces one variant
([`h100_kernels.csv`](benchmarks/results/h100_kernels.csv)). Design notes with profiler output:
[docs/design.md](docs/design.md).

### Reproducing

```bash
pip install nvalchemi-toolkit-ops vesin matscipy ase matplotlib
python benchmarks/bench.py --out benchmarks/results/my_gpu
python benchmarks/plot.py comparison benchmarks/results/my_gpu.csv benchmark.png
python benchmarks/bench.py --impls torch_nblist_atom torch_nblist_cell --out benchmarks/results/my_gpu_kernels
python benchmarks/plot.py kernels benchmarks/results/my_gpu_kernels.csv kernels.png
```

Every run writes a CSV with all cells (fastest, median and slowest repeat, status, check against
`torch_nblist`) and a JSON file with hardware, software versions and parameters; the files of the
runs above are in [`benchmarks/results`](benchmarks/results).

## Example: molecular dynamics with autograd forces

[`examples/lj_md.py`](examples/lj_md.py) integrates a Lennard-Jones fluid at constant energy.
Every step rebuilds the neighbor list, computes the potential energy from the pair distances,
and takes the forces as the gradient of that energy.

![Energy during the run](docs/img/lj_md.png)

With 32,000 atoms a step takes 2.3 ms on the H100: 0.26 ms for the neighbor list (1.75 million
pairs) and 1.9 ms for the energy and its gradient, which are ordinary tensor operations. After
the first tenth of the run, in which the crystal melts, the total energy per atom stays within
3·10⁻⁵ of its mean for the rest of the 2,000 steps.

## Limitations

- One system per call; there is no batch dimension.
- The neighbor list is rebuilt from scratch on every call; there is no skin distance or reuse
  between steps.
- Building the list reads the number of pairs back from the device, so a call waits for the
  GPU, unlike an operator with a fixed output size.
- A cell stored on the GPU and open boundaries need one more device-to-host copy per call.
- No per-atom or per-pair cutoffs.
- The CUDA kernels were run on one GPU model (NVIDIA H100).
- The GitHub Actions workflow builds and tests the CPU backend only.

## License

MIT, see [LICENSE](LICENSE).
