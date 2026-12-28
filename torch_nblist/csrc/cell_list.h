// Argument checking, grid sizing and the backend-independent part of the
// cell-list construction.
#pragma once

#include <cstdint>
#include <optional>
#include <tuple>

#include <ATen/ATen.h>

#include "common.h"

namespace torch_nblist {

// Grid description on the host, in double precision (see GridParams).
struct Grid {
  double cell[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
  double inv_cell[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
  double f_lo[3] = {0.0, 0.0, 0.0};
  double scale[3] = {0.0, 0.0, 0.0};
  int32_t n[3] = {1, 1, 1};
  int32_t range[3] = {0, 0, 0};
  bool periodic[3] = {false, false, false};
  int64_t n_cells = 1;

  template <typename T>
  GridParams<T> params() const {
    GridParams<T> g;
    for (int k = 0; k < 9; ++k) {
      g.cell[k] = static_cast<T>(cell[k]);
      g.inv_cell[k] = static_cast<T>(inv_cell[k]);
    }
    for (int d = 0; d < 3; ++d) {
      g.f_lo[d] = static_cast<T>(f_lo[d]);
      g.scale[d] = static_cast<T>(scale[d]);
      g.n[d] = n[d];
      g.range[d] = range[d];
      g.periodic[d] = periodic[d];
    }
    return g;
  }
};

// Owning cell list. All tensors live on the device of the input positions.
struct CellList {
  at::Tensor pos;         // (3, N): positions sorted by cell, wrapped along periodic dimensions
  at::Tensor wrap;        // (3, N) int32: lattice vectors removed by the wrap
  at::Tensor perm;        // (N,) int64: slot -> original atom index
  at::Tensor cell_id;     // (N,) int32: cell of each slot
  at::Tensor cell_start;  // (n_cells + 1,) int32
  Grid grid;

  template <typename T>
  CellView<T> view() const {
    CellView<T> v;
    const int64_t n_atoms = pos.size(1);
    const T* p = pos.data_ptr<T>();
    const int32_t* w = wrap.data_ptr<int32_t>();
    v.x = p;
    v.y = p + n_atoms;
    v.z = p + 2 * n_atoms;
    v.wx = w;
    v.wy = w + n_atoms;
    v.wz = w + 2 * n_atoms;
    v.cell_id = cell_id.data_ptr<int32_t>();
    v.cell_start = cell_start.data_ptr<int32_t>();
    v.perm = perm.data_ptr<int64_t>();
    v.grid = grid.params<T>();
    v.n_atoms = static_cast<int32_t>(n_atoms);
    return v;
  }
};

// Throws a c10::Error (RuntimeError in Python) on invalid arguments.
void check_arguments(const at::Tensor& positions, const std::optional<at::Tensor>& cell,
                     const bool pbc[3], double cutoff);

// Chooses the grid; needs at least one atom. The grid is sized on the host: a
// cell stored on the GPU and the extent of the atoms along open dimensions
// each cost one device-to-host copy.
Grid make_grid(const at::Tensor& positions, const std::optional<at::Tensor>& cell,
               const bool pbc[3], double cutoff);

// Empty result of the operator: edge_index (2, 0) and shifts (0, 3).
std::tuple<at::Tensor, at::Tensor> empty_neighbor_list(const at::Tensor& positions);

// Builds the cell list. The backend supplies the first and the last step:
//   assign(positions, ids)  writes the cell of every atom into the int32 tensor ids;
//   fill(positions, cells)  writes cells.pos and cells.wrap (gather_atom for every slot)
//                           and cells.cell_start (first_slot_of_cell for every cell).
// In between, the atoms are sorted by cell. The sort is stable, so the atoms of a
// cell stay in their original order and the list comes out in the same order
// on every backend.
template <typename Assign, typename Fill>
CellList build_cell_list(const at::Tensor& positions, const Grid& grid, Assign&& assign,
                         Fill&& fill) {
  const int64_t n_atoms = positions.size(0);
  const auto int_options = at::TensorOptions().dtype(at::kInt).device(positions.device());
  const at::Tensor contiguous = positions.contiguous();

  CellList cells;
  cells.grid = grid;
  at::Tensor ids = at::empty({n_atoms}, int_options);
  assign(contiguous, ids);
  std::tie(cells.cell_id, cells.perm) =
      at::sort(ids, /*stable=*/std::optional<bool>(true), /*dim=*/0, /*descending=*/false);
  cells.pos = at::empty({3, n_atoms}, positions.options());
  cells.wrap = at::empty({3, n_atoms}, int_options);
  cells.cell_start = at::empty({grid.n_cells + 1}, int_options);
  fill(contiguous, cells);
  return cells;
}

}  // namespace torch_nblist
