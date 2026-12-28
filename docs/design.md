# Design notes

Three decisions in this operator were settled by a test or a measurement. All numbers are from
one machine (NVIDIA H100 PCIe, PyTorch 2.16.0 with CUDA 13.2, 2026-12-28) and the benchmark
system of the README: a perturbed fcc crystal, cutoff 5.0, 42 neighbors per atom, float32. The
profiler output is in [`docs/logs`](logs) and the timing tables in
[`benchmarks/results`](../benchmarks/results).

## 1. The two passes, and the two backends, must find exactly the same pairs

The list is built by a count kernel, a prefix sum and a fill kernel. If the two kernels decide
one pair differently, the list has a hole or the fill kernel runs past its range. Three things
prevent that:

- **One source for the arithmetic.** Cell assignment and the pair test live in one header
  ([`common.h`](../torch_nblist/csrc/common.h)) that both kernels and both backends include.
- **No fused multiply-add.** A compiler may contract `a * b + c` in one kernel and not in the
  other, which changes the last bit of a squared distance. The extension is compiled with
  `--fmad=false` (nvcc) and `-ffp-contract=off` (GCC).
- **A bounded fill.** Every thread knows the end of its output range and never writes past it.

The first sanitizer run showed that one more thing was needed: the two backends returned lists
of the same length that were not equal element by element. The sort of the atoms by cell was
not stable, so the order of the atoms inside a cell depended on the backend. With a stable sort
the atoms of a cell keep their original order, and the CUDA list equals the CPU list, pair by
pair, in every test.

## 2. One thread per atom and stencil cell

The first version had one thread per atom, walking the 27 cells of its stencil, and used one
thread per atom and stencil cell only for small systems, where a kernel lasts as long as its
longest thread. Measured against each other, the finer variant is faster at every size
([`h100_kernels.csv`](../benchmarks/results/h100_kernels.csv), fastest repeat):

| Atoms | One thread per atom (ms) | One thread per atom and stencil cell (ms) |
|---:|---:|---:|
| 864 | 0.31 | 0.19 |
| 10,976 | 0.32 | 0.22 |
| 97,556 | 1.04 | 0.71 |
| 1,000,188 | 9.38 | 5.60 |
| 3,014,284 | 27.9 | 17.0 |

It is therefore the default. It needs one int32 counter per atom and stencil cell (108 bytes per
atom for the usual stencil of 27), from which a fill thread finds its own output range by
adding the counters before it. The per-atom variant is kept for stencils larger than 125 cells
and for systems with more than 2³⁰ counters.

## 3. The order of the threads

Nsight Compute on the default kernels at 10⁶ atoms
([`cell_kernels_1e6.txt`](logs/cell_kernels_1e6.txt)):

| | Count kernel | Fill kernel |
|---|---:|---:|
| Duration under the profiler (ms) | 1.87 | 4.63 |
| Active threads per warp | 27.5 | 18.4 |
| Memory throughput (GB/s) | 61 | 412 |
| Sectors beyond the ideal | 83 % | 73 % |

The fill kernel is bound by memory: it writes 28 bytes for each of 4.2·10⁷ pairs. Both kernels
read badly coalesced data, because the 32 threads of a warp belong to about one atom and each
of them reads a different neighboring cell.

**Tried and rejected.** Ordering the threads by stencil cell first makes a warp handle one
stencil cell for 32 consecutive atoms, which mostly share a cell and read the same neighbor
data. It was slower by a wide margin
([`cell_kernels_1e6_stencil_major.txt`](logs/cell_kernels_1e6_stencil_major.txt)): the count
kernel went from 1.87 ms to 3.16 ms and the fill kernel from 4.63 ms to 15.4 ms. A likely
reason, not measured further: in that order the pairs of one atom are written by threads that
are far apart, and neighboring threads write to distant parts of the output. The order by atom
first, in which the threads of one atom write one contiguous range, was kept.

## Reproducing

```bash
ncu --kernel-name "regex:(count|fill)_(atom|cell)_kernel" --launch-count 2 --set full \
    -o profile python tools/profile_kernels.py --cells 63
ncu --import profile.ncu-rep --page details

compute-sanitizer --tool memcheck  python tools/sanitizer_check.py
compute-sanitizer --tool racecheck python tools/sanitizer_check.py
```
