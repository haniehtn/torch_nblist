#include "cell_list.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

namespace torch_nblist {

namespace {

// Relative margin on the cutoff when sizing the grid; it absorbs rounding in
// the cell assignment.
constexpr double kSearchMargin = 1.0 + 1e-6;
constexpr int64_t kMaxCellsPerDim = 1 << 20;
constexpr int64_t kMaxStencilCells = 1 << 20;

// Inverse of a 3x3 matrix (row-major); returns the determinant.
double invert(const double m[9], double inv[9]) {
  inv[0] = m[4] * m[8] - m[5] * m[7];
  inv[1] = m[2] * m[7] - m[1] * m[8];
  inv[2] = m[1] * m[5] - m[2] * m[4];
  inv[3] = m[5] * m[6] - m[3] * m[8];
  inv[4] = m[0] * m[8] - m[2] * m[6];
  inv[5] = m[2] * m[3] - m[0] * m[5];
  inv[6] = m[3] * m[7] - m[4] * m[6];
  inv[7] = m[1] * m[6] - m[0] * m[7];
  inv[8] = m[0] * m[4] - m[1] * m[3];
  const double det = m[0] * inv[0] + m[1] * inv[3] + m[2] * inv[6];
  for (int k = 0; k < 9; ++k) inv[k] /= det;
  return det;
}

}  // namespace

void check_arguments(const at::Tensor& positions, const std::optional<at::Tensor>& cell,
                     const bool pbc[3], double cutoff) {
  TORCH_CHECK(positions.dim() == 2 && positions.size(1) == 3,
              "positions must have shape (N, 3), got ", positions.sizes());
  TORCH_CHECK(positions.scalar_type() == at::kFloat || positions.scalar_type() == at::kDouble,
              "positions must be float32 or float64, got ", positions.scalar_type());
  TORCH_CHECK(positions.size(0) < std::numeric_limits<int32_t>::max() / 8,
              "too many atoms: ", positions.size(0));
  TORCH_CHECK(std::isfinite(cutoff) && cutoff > 0.0, "cutoff must be positive, got ", cutoff);
  if (cell.has_value()) {
    TORCH_CHECK(cell->dim() == 2 && cell->size(0) == 3 && cell->size(1) == 3,
                "cell must have shape (3, 3) with the lattice vectors as rows, got ",
                cell->sizes());
    TORCH_CHECK(cell->is_floating_point(), "cell must be a floating-point tensor");
    TORCH_CHECK(cell->device().is_cpu() || cell->device() == positions.device(),
                "cell must be on the CPU or on the device of positions");
  } else {
    TORCH_CHECK(!(pbc[0] || pbc[1] || pbc[2]), "periodic boundaries need a cell");
  }
}

Grid make_grid(const at::Tensor& positions, const std::optional<at::Tensor>& cell,
               const bool pbc[3], double cutoff) {
  const int64_t n_atoms = positions.size(0);
  TORCH_INTERNAL_ASSERT(n_atoms > 0);
  const double search = cutoff * kSearchMargin;

  Grid grid;
  if (cell.has_value()) {
    const at::Tensor cell_cpu = cell->to(at::kCPU, at::kDouble).contiguous();
    const double* c = cell_cpu.data_ptr<double>();
    for (int k = 0; k < 9; ++k) {
      TORCH_CHECK(std::isfinite(c[k]), "cell must be finite");
      grid.cell[k] = c[k];
    }
    const double det = invert(grid.cell, grid.inv_cell);
    TORCH_CHECK(std::isfinite(det) && det != 0.0, "cell must not be singular");
  }

  // Extent of the atoms along the open dimensions, in fractional coordinates.
  double f_extent[3] = {1.0, 1.0, 1.0};
  std::vector<at::Tensor> bounds;
  for (int d = 0; d < 3; ++d) {
    grid.periodic[d] = pbc[d];
    if (pbc[d]) continue;
    const at::Tensor f = positions.select(1, 0) * grid.inv_cell[d] +
                         positions.select(1, 1) * grid.inv_cell[3 + d] +
                         positions.select(1, 2) * grid.inv_cell[6 + d];
    const auto [lowest, highest] = at::aminmax(f);
    bounds.push_back(lowest);
    bounds.push_back(highest);
  }
  if (!bounds.empty()) {
    const at::Tensor bounds_cpu = at::stack(bounds).to(at::kCPU, at::kDouble).contiguous();
    const double* b = bounds_cpu.data_ptr<double>();
    for (int d = 0; d < 3; ++d) {
      if (pbc[d]) continue;
      grid.f_lo[d] = b[0];
      f_extent[d] = b[1] - b[0];
      b += 2;
    }
  }

  // Width of the system along each dimension, measured perpendicular to the
  // other two lattice vectors.
  double width[3];
  int64_t n[3];
  for (int d = 0; d < 3; ++d) {
    const double* inv = grid.inv_cell;
    const double height = 1.0 / std::sqrt(inv[d] * inv[d] + inv[3 + d] * inv[3 + d] +
                                          inv[6 + d] * inv[6 + d]);
    width[d] = height * f_extent[d];
    const double ratio = width[d] / search;
    n[d] = (ratio >= 1.0) ? static_cast<int64_t>(std::min(ratio, double(kMaxCellsPerDim))) : 1;
  }
  // The number of cells is capped so that a sparse system cannot ask for an
  // unbounded grid; larger cells stay correct.
  const int64_t max_cells = 4 * n_atoms + 64;
  while (n[0] * n[1] * n[2] > max_cells) {
    const int d = static_cast<int>(std::max_element(n, n + 3) - n);
    n[d] = (n[d] + 1) / 2;
  }

  int64_t stencil = 1;
  for (int d = 0; d < 3; ++d) {
    grid.n[d] = static_cast<int32_t>(n[d]);
    grid.scale[d] = (f_extent[d] > 0.0) ? static_cast<double>(n[d]) / f_extent[d] : 0.0;
    if (pbc[d]) {
      // Periodic images make every cell a neighbor once the cutoff exceeds the
      // cell width, so the stencil can be wider than the grid itself.
      const double range = std::ceil(search * static_cast<double>(n[d]) / width[d]);
      TORCH_CHECK(range <= double(kMaxStencilCells),
                  "the cutoff is too large for this cell: ", cutoff);
      grid.range[d] = static_cast<int32_t>(range);
    } else {
      grid.range[d] = (n[d] >= 2) ? 1 : 0;
    }
    stencil *= 2 * grid.range[d] + 1;
    TORCH_CHECK(stencil <= kMaxStencilCells,
                "the cutoff is too large for this cell: it reaches more than ", kMaxStencilCells,
                " periodic images of a cell");
  }
  grid.n_cells = n[0] * n[1] * n[2];
  return grid;
}

std::tuple<at::Tensor, at::Tensor> empty_neighbor_list(const at::Tensor& positions) {
  const auto device = positions.device();
  return {at::empty({2, 0}, at::TensorOptions().dtype(at::kLong).device(device)),
          at::empty({0, 3}, at::TensorOptions().dtype(at::kInt).device(device))};
}

}  // namespace torch_nblist
