// Operator schema, CPU kernels, and the Python module whose import loads this
// library and runs the registrations below.
#include <Python.h>

#include <ATen/ATen.h>
#include <ATen/Parallel.h>
#include <torch/library.h>

#include "cell_list.h"

extern "C" {
// Importing this module loads the library and runs the TORCH_LIBRARY
// registrations. Its attribute with_cuda tells whether the CUDA kernels were
// built. Uses the limited C API only.
PyObject* PyInit__C(void) {
  static struct PyModuleDef module_def = {
      PyModuleDef_HEAD_INIT,
      "_C",  // name
      NULL,  // documentation
      -1,    // no per-interpreter state
      NULL,  // methods
  };
  PyObject* module = PyModule_Create(&module_def);
  if (module == NULL) return NULL;
#ifdef TORCH_NBLIST_WITH_CUDA
  const long with_cuda = 1;
#else
  const long with_cuda = 0;
#endif
  if (PyModule_AddIntConstant(module, "with_cuda", with_cuda) < 0) {
    Py_DECREF(module);
    return NULL;
  }
  return module;
}
}

namespace torch_nblist {

namespace {

// Iterations per at::parallel_for task.
constexpr int64_t kPairGrainSize = 256;    // atoms, in the pair loops
constexpr int64_t kBuildGrainSize = 8192;  // atoms or cells, in the cell-list build

template <typename T>
CellList build_cells(const at::Tensor& positions, const Grid& grid) {
  const GridParams<T> g = grid.params<T>();
  const int64_t n_atoms = positions.size(0);
  const int64_t n_cells = grid.n_cells;
  return build_cell_list(
      positions, grid,
      [&](const at::Tensor& pos, at::Tensor& ids) {
        const T* p = pos.data_ptr<T>();
        int32_t* out = ids.data_ptr<int32_t>();
        at::parallel_for(0, n_atoms, kBuildGrainSize, [&](int64_t begin, int64_t end) {
          for (int64_t i = begin; i < end; ++i) out[i] = cell_of_atom(p + 3 * i, g);
        });
      },
      [&](const at::Tensor& pos, CellList& cells) {
        const T* p = pos.data_ptr<T>();
        const int64_t* perm = cells.perm.data_ptr<int64_t>();
        const int32_t* cell_id = cells.cell_id.data_ptr<int32_t>();
        T* x = cells.pos.data_ptr<T>();
        int32_t* w = cells.wrap.data_ptr<int32_t>();
        int32_t* cell_start = cells.cell_start.data_ptr<int32_t>();
        at::parallel_for(0, n_atoms, kBuildGrainSize, [&](int64_t begin, int64_t end) {
          for (int64_t s = begin; s < end; ++s) {
            gather_atom(static_cast<int32_t>(s), p, perm, g, x, x + n_atoms, x + 2 * n_atoms, w,
                        w + n_atoms, w + 2 * n_atoms);
          }
        });
        at::parallel_for(0, n_cells + 1, kBuildGrainSize, [&](int64_t begin, int64_t end) {
          for (int64_t c = begin; c < end; ++c) {
            cell_start[c] = first_slot_of_cell(cell_id, static_cast<int32_t>(n_atoms),
                                               static_cast<int32_t>(c));
          }
        });
      });
}

// Two passes over the pairs: count the neighbors of every atom, turn the
// counts into offsets, then write every atom's pairs into its own range of
// the output. The pairs of atom i come out in the order of the scan, and the
// atoms in the order of their original index.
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

  at::Tensor counts = at::empty({v.n_atoms}, at::TensorOptions().dtype(at::kInt));
  int32_t* count = counts.data_ptr<int32_t>();
  at::parallel_for(0, v.n_atoms, kPairGrainSize, [&](int64_t begin, int64_t end) {
    for (int64_t s = begin; s < end; ++s) {
      int32_t found = 0;
      for (int32_t m = 0; m < stencil; ++m) {
        for_each_pair_in_cell(static_cast<int32_t>(s), m, v, cutoff2, half,
                              [&](const Pair&) { ++found; });
      }
      count[v.perm[s]] = found;
    }
  });

  const at::Tensor ends = at::cumsum(counts, 0, at::kLong);
  const int64_t* end_of = ends.data_ptr<int64_t>();
  const int64_t n_pairs = end_of[v.n_atoms - 1];
  at::Tensor edge_index = at::empty({2, n_pairs}, at::TensorOptions().dtype(at::kLong));
  at::Tensor shifts = at::empty({n_pairs, 3}, at::TensorOptions().dtype(at::kInt));
  int64_t* edges = edge_index.data_ptr<int64_t>();
  int32_t* shift = shifts.data_ptr<int32_t>();
  at::parallel_for(0, v.n_atoms, kPairGrainSize, [&](int64_t begin, int64_t end) {
    for (int64_t s = begin; s < end; ++s) {
      const int64_t i = v.perm[s];
      const int64_t stop = end_of[i];
      int64_t p = stop - count[i];
      for (int32_t m = 0; m < stencil; ++m) {
        for_each_pair_in_cell(static_cast<int32_t>(s), m, v, cutoff2, half,
                              [&](const Pair& pair) {
                                if (p < stop) {
                                  write_pair(p, n_pairs, static_cast<int32_t>(s), pair, v, edges,
                                             shift);
                                }
                                ++p;
                              });
      }
    }
  });
  return {edge_index, shifts};
}

std::tuple<at::Tensor, at::Tensor> neighbor_list_cpu(const at::Tensor& positions,
                                                     const std::optional<at::Tensor>& cell,
                                                     bool pbc_x, bool pbc_y, bool pbc_z,
                                                     double cutoff, bool half) {
  const bool pbc[3] = {pbc_x, pbc_y, pbc_z};
  check_arguments(positions, cell, pbc, cutoff);
  TORCH_INTERNAL_ASSERT(positions.device().is_cpu());
  if (positions.size(0) == 0) return empty_neighbor_list(positions);
  return (positions.scalar_type() == at::kFloat)
             ? neighbor_list_impl<float>(positions, cell, pbc, cutoff, half)
             : neighbor_list_impl<double>(positions, cell, pbc, cutoff, half);
}

}  // namespace

TORCH_LIBRARY(torch_nblist, m) {
  m.def(
      "neighbor_list(Tensor positions, Tensor? cell, bool pbc_x, bool pbc_y, bool pbc_z, "
      "float cutoff, bool half) -> (Tensor, Tensor)");
}

TORCH_LIBRARY_IMPL(torch_nblist, CPU, m) { m.impl("neighbor_list", &neighbor_list_cpu); }

}  // namespace torch_nblist
