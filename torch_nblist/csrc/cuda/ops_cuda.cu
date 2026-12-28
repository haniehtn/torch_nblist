// CUDA kernels and their registration for the CUDA dispatch key.
//
// The list is built in two passes: a count kernel, a prefix sum, and a fill
// kernel that writes every pair to its final position. Both passes exist in
// two granularities:
//   cell  one thread per (atom, stencil cell); the default. A thread does
//         little sequential work. Needs one counter per atom and stencil cell.
//   atom  one thread per atom walks the whole stencil. Needs one counter per
//         atom; used when the stencil or the system is very large.
// Both write the pairs in the same order, so the result does not depend on
// the choice.
#include <algorithm>
#include <cstdlib>
#include <cstring>

#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/library.h>

#include <cuda_runtime.h>

#include "../cell_list.h"

namespace torch_nblist {

namespace {

constexpr int kBlockSize = 256;
// The cell granularity is used up to this stencil size (two cells in every
// direction) and this many counters (4 bytes each).
constexpr int64_t kCellGranularityMaxStencil = 125;
constexpr int64_t kCellGranularityMaxCounters = int64_t{1} << 30;

enum class Granularity { kAtom, kCell };

// TORCH_NBLIST_KERNEL=atom|cell overrides the size-based choice.
Granularity choose_granularity(const int64_t n_atoms, const int64_t stencil) {
  if (const char* forced = std::getenv("TORCH_NBLIST_KERNEL")) {
    if (std::strcmp(forced, "atom") == 0) return Granularity::kAtom;
    if (std::strcmp(forced, "cell") == 0) return Granularity::kCell;
    TORCH_CHECK(false, "TORCH_NBLIST_KERNEL must be 'atom' or 'cell', got '", forced, "'");
  }
  const bool fits = stencil <= kCellGranularityMaxStencil &&
                    n_atoms * stencil <= kCellGranularityMaxCounters;
  return fits ? Granularity::kCell : Granularity::kAtom;
}

int blocks_for(const int64_t threads) {
  return static_cast<int>((threads + kBlockSize - 1) / kBlockSize);
}

// --- Cell list ----------------------------------------------------------------

template <typename T>
__global__ void assign_cells_kernel(const T* positions, const GridParams<T> g,
                                    const int32_t n_atoms, int32_t* ids) {
  const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n_atoms) ids[i] = cell_of_atom(positions + 3 * i, g);
}

// Thread t gathers the atom of sorted slot t and finds the offset of cell t.
template <typename T>
__global__ void fill_sorted_kernel(const T* positions, const int64_t* perm,
                                   const int32_t* cell_id, const GridParams<T> g,
                                   const int32_t n_atoms, const int32_t n_cells, T* pos,
                                   int32_t* wrap, int32_t* cell_start) {
  const int64_t t = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (t < n_atoms) {
    gather_atom(static_cast<int32_t>(t), positions, perm, g, pos, pos + n_atoms,
                pos + 2 * n_atoms, wrap, wrap + n_atoms, wrap + 2 * n_atoms);
  }
  if (t <= n_cells) {
    cell_start[t] = first_slot_of_cell(cell_id, n_atoms, static_cast<int32_t>(t));
  }
}

template <typename T>
CellList build_cells(const at::Tensor& positions, const Grid& grid) {
  const GridParams<T> g = grid.params<T>();
  const int32_t n_atoms = static_cast<int32_t>(positions.size(0));
  const int32_t n_cells = static_cast<int32_t>(grid.n_cells);
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  return build_cell_list(
      positions, grid,
      [&](const at::Tensor& pos, at::Tensor& ids) {
        assign_cells_kernel<T><<<blocks_for(n_atoms), kBlockSize, 0, stream>>>(
            pos.data_ptr<T>(), g, n_atoms, ids.data_ptr<int32_t>());
        C10_CUDA_KERNEL_LAUNCH_CHECK();
      },
      [&](const at::Tensor& pos, CellList& cells) {
        const int64_t threads = std::max<int64_t>(n_atoms, int64_t{n_cells} + 1);
        fill_sorted_kernel<T><<<blocks_for(threads), kBlockSize, 0, stream>>>(
            pos.data_ptr<T>(), cells.perm.data_ptr<int64_t>(), cells.cell_id.data_ptr<int32_t>(),
            g, n_atoms, n_cells, cells.pos.data_ptr<T>(), cells.wrap.data_ptr<int32_t>(),
            cells.cell_start.data_ptr<int32_t>());
        C10_CUDA_KERNEL_LAUNCH_CHECK();
      });
}

// --- Count and fill -------------------------------------------------------------
//
// ends[i] is the end of the output range of atom i (by original index), so the
// atoms' pairs come out in index order. counts holds one entry per atom, or in
// the cell granularity one per atom and stencil entry, at [i * stencil + m]; a
// thread finds its own range from the counts before it. The fill kernels never
// write outside their range.

template <typename T>
__global__ void count_atom_kernel(const CellView<T> v, const T cutoff2, const bool half,
                                  const int32_t stencil, int32_t* counts) {
  const int64_t s = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (s >= v.n_atoms) return;
  int32_t found = 0;
  for (int32_t m = 0; m < stencil; ++m) {
    for_each_pair_in_cell(static_cast<int32_t>(s), m, v, cutoff2, half,
                          [&](const Pair&) { ++found; });
  }
  counts[v.perm[s]] = found;
}

template <typename T>
__global__ void count_cell_kernel(const CellView<T> v, const T cutoff2, const bool half,
                                  const int32_t stencil, int32_t* counts) {
  const int64_t t = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t s = t / stencil;
  if (s >= v.n_atoms) return;
  const int32_t m = static_cast<int32_t>(t % stencil);
  int32_t found = 0;
  for_each_pair_in_cell(static_cast<int32_t>(s), m, v, cutoff2, half,
                        [&](const Pair&) { ++found; });
  counts[v.perm[s] * stencil + m] = found;
}

template <typename T>
__global__ void fill_atom_kernel(const CellView<T> v, const T cutoff2, const bool half,
                                 const int32_t stencil, const int32_t* counts,
                                 const int64_t* ends, const int64_t n_pairs, int64_t* edge_index,
                                 int32_t* shifts) {
  const int64_t s = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (s >= v.n_atoms) return;
  const int64_t k = v.perm[s];
  const int64_t stop = ends[k];
  int64_t p = stop - counts[k];
  for (int32_t m = 0; m < stencil; ++m) {
    for_each_pair_in_cell(static_cast<int32_t>(s), m, v, cutoff2, half, [&](const Pair& pair) {
      if (p < stop) write_pair(p, n_pairs, static_cast<int32_t>(s), pair, v, edge_index, shifts);
      ++p;
    });
  }
}

template <typename T>
__global__ void fill_cell_kernel(const CellView<T> v, const T cutoff2, const bool half,
                                 const int32_t stencil, const int32_t* counts,
                                 const int64_t* ends, const int64_t n_pairs, int64_t* edge_index,
                                 int32_t* shifts) {
  const int64_t t = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t s = t / stencil;
  if (s >= v.n_atoms) return;
  const int32_t m = static_cast<int32_t>(t % stencil);
  const int64_t i = v.perm[s];
  const int32_t* count = counts + i * stencil;
  int64_t p = (i > 0) ? ends[i - 1] : 0;
  for (int32_t before = 0; before < m; ++before) p += count[before];
  const int64_t stop = p + count[m];
  for_each_pair_in_cell(static_cast<int32_t>(s), m, v, cutoff2, half, [&](const Pair& pair) {
    if (p < stop) write_pair(p, n_pairs, static_cast<int32_t>(s), pair, v, edge_index, shifts);
    ++p;
  });
}

// --- Operator -------------------------------------------------------------------

template <typename T>
std::tuple<at::Tensor, at::Tensor> neighbor_list_impl(const at::Tensor& positions,
                                                      const std::optional<at::Tensor>& cell,
                                                      const bool pbc[3], double cutoff,
                                                      bool half) {
  const Grid grid = make_grid(positions, cell, pbc, cutoff);
  const CellList cells = build_cells<T>(positions, grid);
  const CellView<T> v = cells.view<T>();
  const T cutoff2 = static_cast<T>(cutoff) * static_cast<T>(cutoff);
  const int32_t stencil = stencil_size(v.grid);
  const auto device = positions.device();
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();

  const bool per_cell = choose_granularity(v.n_atoms, stencil) == Granularity::kCell;
  const int64_t entries = per_cell ? int64_t{v.n_atoms} * stencil : int64_t{v.n_atoms};
  const int blocks = blocks_for(entries);

  at::Tensor counts = at::empty({entries}, at::TensorOptions().dtype(at::kInt).device(device));
  if (per_cell) {
    count_cell_kernel<T><<<blocks, kBlockSize, 0, stream>>>(v, cutoff2, half, stencil,
                                                           counts.data_ptr<int32_t>());
  } else {
    count_atom_kernel<T><<<blocks, kBlockSize, 0, stream>>>(v, cutoff2, half, stencil,
                                                           counts.data_ptr<int32_t>());
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();

  // The size of the output is only known now: reading it waits for the device.
  const int64_t n_atoms = positions.size(0);
  at::Tensor per_atom = counts;
  if (per_cell) {
    const int64_t shape[2] = {n_atoms, stencil};
    const int64_t over_stencil[1] = {1};
    per_atom = counts.view(at::IntArrayRef(shape, 2)).sum(at::IntArrayRef(over_stencil, 1));
  }
  const at::Tensor ends = at::cumsum(per_atom, 0, at::kLong);
  const int64_t n_pairs = ends[n_atoms - 1].item<int64_t>();

  at::Tensor edge_index =
      at::empty({2, n_pairs}, at::TensorOptions().dtype(at::kLong).device(device));
  at::Tensor shifts = at::empty({n_pairs, 3}, at::TensorOptions().dtype(at::kInt).device(device));
  if (n_pairs > 0) {
    if (per_cell) {
      fill_cell_kernel<T><<<blocks, kBlockSize, 0, stream>>>(
          v, cutoff2, half, stencil, counts.data_ptr<int32_t>(), ends.data_ptr<int64_t>(),
          n_pairs, edge_index.data_ptr<int64_t>(), shifts.data_ptr<int32_t>());
    } else {
      fill_atom_kernel<T><<<blocks, kBlockSize, 0, stream>>>(
          v, cutoff2, half, stencil, counts.data_ptr<int32_t>(), ends.data_ptr<int64_t>(),
          n_pairs, edge_index.data_ptr<int64_t>(), shifts.data_ptr<int32_t>());
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
  return {edge_index, shifts};
}

std::tuple<at::Tensor, at::Tensor> neighbor_list_cuda(const at::Tensor& positions,
                                                      const std::optional<at::Tensor>& cell,
                                                      bool pbc_x, bool pbc_y, bool pbc_z,
                                                      double cutoff, bool half) {
  const bool pbc[3] = {pbc_x, pbc_y, pbc_z};
  check_arguments(positions, cell, pbc, cutoff);
  TORCH_INTERNAL_ASSERT(positions.device().is_cuda());
  const at::cuda::CUDAGuard device_guard(positions.device());
  if (positions.size(0) == 0) return empty_neighbor_list(positions);
  return (positions.scalar_type() == at::kFloat)
             ? neighbor_list_impl<float>(positions, cell, pbc, cutoff, half)
             : neighbor_list_impl<double>(positions, cell, pbc, cutoff, half);
}

}  // namespace

TORCH_LIBRARY_IMPL(torch_nblist, CUDA, m) { m.impl("neighbor_list", &neighbor_list_cuda); }

}  // namespace torch_nblist
