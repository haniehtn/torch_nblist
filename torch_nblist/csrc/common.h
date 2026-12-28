// Host/device code shared by the CPU and CUDA backends: cell assignment and
// the pair scan. Header-only, so both backends run the same arithmetic.
#pragma once

#include <cmath>
#include <cstdint>

#if defined(__CUDACC__)
#define TNBL_HOST_DEVICE __host__ __device__
#else
#define TNBL_HOST_DEVICE
#endif

namespace torch_nblist {

// Uniform grid of cells in fractional coordinates. A position r has fractional
// coordinates f = r @ inv_cell; the rows of `cell` are the lattice vectors.
// Along dimension d the cells are at least cutoff / range[d] wide, so all
// neighbors of an atom lie within range[d] cells of its own.
template <typename T>
struct GridParams {
  T cell[9];         // row-major, rows are lattice vectors
  T inv_cell[9];     // row-major inverse of `cell`
  T f_lo[3];         // lower end of the binned fractional range (0 if periodic)
  T scale[3];        // cells per unit of fractional coordinate
  int32_t n[3];      // cells per dimension
  int32_t range[3];  // stencil half-width per dimension
  bool periodic[3];
};

// Number of cells in the stencil of an atom.
template <typename T>
TNBL_HOST_DEVICE inline int32_t stencil_size(const GridParams<T>& g) {
  return (2 * g.range[0] + 1) * (2 * g.range[1] + 1) * (2 * g.range[2] + 1);
}

// Non-owning view of a cell list. Atoms are sorted by cell and stored as a
// structure of arrays; cell c owns the slots [cell_start[c], cell_start[c+1]).
template <typename T>
struct CellView {
  const T* x;  // Cartesian positions, wrapped into the cell along periodic dimensions
  const T* y;
  const T* z;
  const int32_t* wx;  // lattice vectors subtracted by the wrap: r_wrapped = r - w @ cell
  const int32_t* wy;
  const int32_t* wz;
  const int32_t* cell_id;     // cell of each slot
  const int32_t* cell_start;  // n_cells + 1 offsets
  const int64_t* perm;        // slot -> original atom index
  GridParams<T> grid;
  int32_t n_atoms;
};

// --- Building the cell list ---------------------------------------------------

// Fractional coordinates of the position p, reduced to [0, 1) along periodic
// dimensions; `wrap` receives the lattice vectors that were subtracted.
template <typename T>
TNBL_HOST_DEVICE inline void fractional(const T* p, const GridParams<T>& g, T f[3],
                                        int32_t wrap[3]) {
  for (int d = 0; d < 3; ++d) {
    f[d] = p[0] * g.inv_cell[d] + p[1] * g.inv_cell[3 + d] + p[2] * g.inv_cell[6 + d];
    wrap[d] = 0;
    if (g.periodic[d]) {
      const T whole = std::floor(f[d]);
      // A non-finite coordinate keeps wrap = 0; the clamp in cell_of_atom still
      // gives it a valid cell.
      if (whole >= T(-2.0e9) && whole <= T(2.0e9)) {
        wrap[d] = static_cast<int32_t>(whole);
        f[d] -= whole;
      }
    }
  }
}

// Cell of the atom at position p. The clamp is done in floating point, so the
// result is a valid cell for any input.
template <typename T>
TNBL_HOST_DEVICE inline int32_t cell_of_atom(const T* p, const GridParams<T>& g) {
  T f[3];
  int32_t wrap[3];
  fractional(p, g, f, wrap);
  int32_t c[3];
  for (int d = 0; d < 3; ++d) {
    T k = std::floor((f[d] - g.f_lo[d]) * g.scale[d]);
    const T last = static_cast<T>(g.n[d] - 1);
    if (!(k >= T(0))) k = T(0);  // also catches NaN
    if (k > last) k = last;
    c[d] = static_cast<int32_t>(k);
  }
  return (c[2] * g.n[1] + c[1]) * g.n[0] + c[0];
}

// Fills slot s of the sorted arrays from atom perm[s].
template <typename T>
TNBL_HOST_DEVICE inline void gather_atom(const int32_t s, const T* positions, const int64_t* perm,
                                         const GridParams<T>& g, T* x, T* y, T* z, int32_t* wx,
                                         int32_t* wy, int32_t* wz) {
  const T* p = positions + 3 * perm[s];
  T f[3];
  int32_t w[3];
  fractional(p, g, f, w);
  const T a = static_cast<T>(w[0]);
  const T b = static_cast<T>(w[1]);
  const T c = static_cast<T>(w[2]);
  x[s] = p[0] - (a * g.cell[0] + b * g.cell[3] + c * g.cell[6]);
  y[s] = p[1] - (a * g.cell[1] + b * g.cell[4] + c * g.cell[7]);
  z[s] = p[2] - (a * g.cell[2] + b * g.cell[5] + c * g.cell[8]);
  wx[s] = w[0];
  wy[s] = w[1];
  wz[s] = w[2];
}

// Offset of cell c in the sorted arrays: the first slot whose cell is not
// smaller than c (binary search; n_atoms for cells past the last atom).
TNBL_HOST_DEVICE inline int32_t first_slot_of_cell(const int32_t* cell_id, const int32_t n_atoms,
                                                   const int32_t c) {
  int32_t lo = 0;
  int32_t hi = n_atoms;
  while (lo < hi) {
    const int32_t mid = lo + (hi - lo) / 2;
    if (cell_id[mid] < c) {
      lo = mid + 1;
    } else {
      hi = mid;
    }
  }
  return lo;
}

// --- Pair scan ----------------------------------------------------------------

// One pair handed out by the scan: the neighbor's slot and the lattice
// translation S of the pair in the convention r_ij = r_j - r_i + S @ cell,
// with r the positions as given by the caller.
struct Pair {
  int32_t slot;
  int32_t shift[3];
};

// Entry m in [0, stencil_size) of the stencil of the cell with coordinates
// `coords`. Returns the neighbor cell, or -1 if the entry lies outside an
// open boundary. `image` receives the periodic image of that cell, in lattice
// vectors (it can exceed one when the cutoff is larger than the cell).
template <typename T>
TNBL_HOST_DEVICE inline int32_t stencil_cell(const int32_t coords[3], int32_t m,
                                             const GridParams<T>& g, int32_t image[3]) {
  int32_t c[3];
  for (int d = 0; d < 3; ++d) {
    const int32_t width = 2 * g.range[d] + 1;
    const int32_t target = coords[d] + (m % width) - g.range[d];
    m /= width;
    if (g.periodic[d]) {
      // Floor division: the image index is negative below the first cell.
      int32_t q = target / g.n[d];
      if (target % g.n[d] < 0) --q;
      image[d] = q;
      c[d] = target - q * g.n[d];
    } else {
      if (target < 0 || target >= g.n[d]) return -1;
      image[d] = 0;
      c[d] = target;
    }
  }
  return (c[2] * g.n[1] + c[1]) * g.n[0] + c[0];
}

// True for the one direction of a pair that a half list keeps: the smaller
// atom index first; for an atom paired with its own image, the image whose
// first non-zero shift component is positive.
TNBL_HOST_DEVICE inline bool keep_in_half_list(const int64_t i, const int64_t j,
                                               const int32_t shift[3]) {
  if (i != j) return i < j;
  if (shift[0] != 0) return shift[0] > 0;
  if (shift[1] != 0) return shift[1] > 0;
  return shift[2] > 0;
}

// Calls f(pair) for every atom of stencil entry m that lies within the cutoff
// of the atom in slot s. An atom is never paired with itself in the same image.
template <typename T, typename F>
TNBL_HOST_DEVICE inline void for_each_pair_in_cell(const int32_t s, const int32_t m,
                                                   const CellView<T>& v, const T cutoff2,
                                                   const bool half, F&& f) {
  const GridParams<T>& g = v.grid;
  const int32_t cs = v.cell_id[s];
  const int32_t coords[3] = {cs % g.n[0], (cs / g.n[0]) % g.n[1], cs / (g.n[0] * g.n[1])};
  int32_t image[3];
  const int32_t cj = stencil_cell(coords, m, g, image);
  if (cj < 0) return;

  // Position of atom s relative to the image of the neighbor cell.
  const T a = static_cast<T>(image[0]);
  const T b = static_cast<T>(image[1]);
  const T c = static_cast<T>(image[2]);
  const T xs = v.x[s] - (a * g.cell[0] + b * g.cell[3] + c * g.cell[6]);
  const T ys = v.y[s] - (a * g.cell[1] + b * g.cell[4] + c * g.cell[7]);
  const T zs = v.z[s] - (a * g.cell[2] + b * g.cell[5] + c * g.cell[8]);
  const bool same_image = image[0] == 0 && image[1] == 0 && image[2] == 0;

  const int32_t j_end = v.cell_start[cj + 1];
  for (int32_t j = v.cell_start[cj]; j < j_end; ++j) {
    if (same_image && j == s) continue;
    const T dx = v.x[j] - xs;
    const T dy = v.y[j] - ys;
    const T dz = v.z[j] - zs;
    if (dx * dx + dy * dy + dz * dz < cutoff2) {
      Pair pair;
      pair.slot = j;
      pair.shift[0] = image[0] + v.wx[s] - v.wx[j];
      pair.shift[1] = image[1] + v.wy[s] - v.wy[j];
      pair.shift[2] = image[2] + v.wz[s] - v.wz[j];
      if (!half || keep_in_half_list(v.perm[s], v.perm[j], pair.shift)) f(pair);
    }
  }
}

// Writes pair number p of a list with n_pairs entries: edge_index is (2, n_pairs)
// and shifts is (n_pairs, 3), both row-major.
template <typename T>
TNBL_HOST_DEVICE inline void write_pair(const int64_t p, const int64_t n_pairs, const int32_t s,
                                        const Pair& pair, const CellView<T>& v,
                                        int64_t* edge_index, int32_t* shifts) {
  edge_index[p] = v.perm[s];
  edge_index[n_pairs + p] = v.perm[pair.slot];
  shifts[3 * p] = pair.shift[0];
  shifts[3 * p + 1] = pair.shift[1];
  shifts[3 * p + 2] = pair.shift[2];
}

}  // namespace torch_nblist
