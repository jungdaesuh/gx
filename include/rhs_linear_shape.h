#pragma once
// Launch shape of rhs_linear, chosen on the host from the device's limits and the problem's sizes.
// Plain C++ (no CUDA types) so that the choice is testable without a GPU (unit_tests/src/test_rhs_linear_shape.cpp).
#include <algorithm>
#include <cstddef>

// Elements of rhs_linear's tile fill and of its stencil whose global load (g in the fill, rhs in the stencil) one
// thread has in flight: it works on its elements one at a time, with the loads of the next ones already issued.
constexpr int rhs_linear_elements_in_flight = 3;
// Higher-occupancy 64-register specialization (rhs_linear_occ4, __launch_bounds__(256, 4)): 2 elements in flight
// avoids the extra spill pressure of 3 in flight while reaching 32 warps/SM on multi-wave nonlinear grids.
constexpr int rhs_linear_occ4_elements_in_flight = 2;

// Limits that bound how many rhs_linear blocks an SM holds: cudaDeviceProp, and cudaFuncAttributes of rhs_linear.
struct RhsLinearLimits {
  int sm_count;
  int warp_size;
  int max_threads_per_sm;
  int max_blocks_per_sm;
  int regs_per_sm;
  std::size_t shared_per_sm;
  std::size_t shared_per_block;          // opt-in maximum of dynamic shared memory per block
  std::size_t shared_reserved_per_block; // system share of the SM's pool held by every resident block
  int kernel_regs_per_thread;
  int kernel_max_threads_per_block;      // __launch_bounds__ of rhs_linear
};

// Sizes of one rhs_linear launch (one species on this process).
struct RhsLinearProblem {
  int n_columns; // NakyNakxNz compact (kx, ky, z) points, one per thread in x
  int nl;        // Laguerre moments
  int nm;        // Hermite moments owned by this process
  int m_ghost;   // Hermite ghost planes per side; 0 (single process in m) pads the tile with 2 zero planes per side
};

// i_share == 0: no shape fits the device (one (kx, ky, z) column of the tile exceeds the shared memory of a block).
struct RhsLinearShape {
  int i_share;               // (kx, ky, z) columns per block, blockDim.x
  int block_y;               // Laguerre threads, blockDim.y
  int block_z;               // Hermite threads, blockDim.z
  int grid_x;                // blocks, gridDim.x (gridDim.y = gridDim.z = 1)
  std::size_t shared_bytes;  // dynamic shared memory per block: the (l, m) tile of every column
  int blocks_per_sm;         // resident blocks per SM by the occupancy rules below
};

// Hermite planes the tile holds on each side of the nm owned ones: m_ghost, or 2 zero planes without ghosts.
inline int rhs_linear_hermite_pad(const RhsLinearProblem& p) { return p.m_ghost == 0 ? 2 : p.m_ghost; }

// Shared bytes of one (kx, ky, z) column of rhs_linear's tile: (nl+2) x (nm + 2 pad) cuComplex values.
inline std::size_t rhs_linear_column_bytes(const RhsLinearProblem& p)
{
  return 2*sizeof(float) * static_cast<std::size_t>(p.nl + 2)
       * static_cast<std::size_t>(p.nm + 2*rhs_linear_hermite_pad(p));
}

// Resident blocks per SM by the occupancy calculator's rules for sm_80..sm_120: registers are allocated per warp in
// units of 256 within each of the SM's 4 sub-partitions; shared memory in units of 128 B including the reserved share.
inline int rhs_linear_blocks_per_sm(const RhsLinearLimits& d, int threads_per_block, std::size_t tile_bytes)
{
  const int warps = (threads_per_block + d.warp_size - 1)/d.warp_size;
  const int regs_per_warp = (d.kernel_regs_per_thread*d.warp_size + 255)/256*256;
  const int warps_by_regs = d.regs_per_sm/4/regs_per_warp*4;
  const std::size_t shared_per_block = (tile_bytes + d.shared_reserved_per_block + 127)/128*128;
  return std::min({d.max_blocks_per_sm, d.max_threads_per_sm/(warps*d.warp_size), warps_by_regs/warps,
                   static_cast<int>(d.shared_per_sm/shared_per_block)});
}

// Launch shape of rhs_linear: i_share columns x min(nl, 8) Laguerre threads x a split of the Hermite loop over z.
// Picks the shape with the most warps resident on the device in the first wave; ties go to the wider row (i_share 32,
// 16, 8, 4), then to fewer Hermite threads. Rows of 4 columns (one 32-B sector per load) are taken only when the whole
// grid is then resident at once and a block holds at least a full warp (a smaller block would count a partly empty warp
// as a whole one): they add warps to a device the grid under-fills, while a grid of more blocks than slots runs a tail
// of further waves, in which the narrow rows' loads and the doubled threads per column (each reads its column's fields
// and J windows) cost more than the extra warps gain. Below 8 columns otherwise only when 8 does not fit.
// requested_i_share > 0 is kept, lowered only to what fits; 0 lets it choose.
// Output is bitwise independent of the shape: each (column, l, m) element is computed by one thread with the same
// expression over the same tile values; the shape only decides which thread that is.
inline RhsLinearShape choose_rhs_linear_shape(const RhsLinearLimits& d, const RhsLinearProblem& p, int requested_i_share)
{
  const int block_y = std::min(p.nl, 8);
  const std::size_t column_bytes = rhs_linear_column_bytes(p);
  const int i_share_max = static_cast<int>(std::min(d.shared_per_block/column_bytes,
                                                    static_cast<std::size_t>(d.kernel_max_threads_per_block/block_y)));
  RhsLinearShape best = {0, block_y, 1, 0, 0, 0};
  if (i_share_max == 0) return best;

  // candidate widths in order of preference: 256-B rows first; below 8 only when 8 does not fit
  int candidates[3];
  int n_candidates = 0;
  int narrow_row = 0; // the 4-column row, considered last, for a one-wave grid of full-warp blocks (0: none)
  if (requested_i_share > 0) {
    candidates[n_candidates++] = std::min(requested_i_share, i_share_max);
  } else {
    for (const int i_share : {32, 16, 8}) if (i_share <= i_share_max) candidates[n_candidates++] = i_share;
    if (n_candidates == 0) candidates[n_candidates++] = i_share_max;
    if (candidates[n_candidates-1] > 4) narrow_row = 4;
  }

  long long best_resident_warps = 0;
  const auto consider = [&](int i_share, bool one_wave_only) {
    const int grid_x = 1 + (p.n_columns - 1)/i_share;
    const std::size_t tile_bytes = static_cast<std::size_t>(i_share)*column_bytes;
    for (int block_z = 1; block_z <= 8 && block_z <= p.nm && i_share*block_y*block_z <= d.kernel_max_threads_per_block;
         block_z *= 2) {
      const int threads = i_share*block_y*block_z;
      const int blocks_per_sm = rhs_linear_blocks_per_sm(d, threads, tile_bytes);
      const long long slots = static_cast<long long>(blocks_per_sm)*d.sm_count;
      if (one_wave_only && (grid_x > slots || threads < d.warp_size)) continue;
      const long long resident_warps = std::min(static_cast<long long>(grid_x), slots)
                                       * ((threads + d.warp_size - 1)/d.warp_size);
      if (resident_warps > best_resident_warps) {
        best_resident_warps = resident_warps;
        best = {i_share, block_y, block_z, grid_x, tile_bytes, blocks_per_sm};
      }
    }
  };
  for (int c = 0; c < n_candidates; c++) consider(candidates[c], false);
  if (narrow_row > 0) consider(narrow_row, true);
  return best;
}

// Resident warps on the device in the first wave of a launch shape (0 when no shape fits).
inline long long rhs_linear_resident_warps(const RhsLinearLimits& d, const RhsLinearShape& s)
{
  if (s.i_share == 0) return 0;
  const int threads = s.i_share * s.block_y * s.block_z;
  const long long slots = static_cast<long long>(s.blocks_per_sm) * d.sm_count;
  return std::min(static_cast<long long>(s.grid_x), slots) * ((threads + d.warp_size - 1) / d.warp_size);
}

// Chosen kernel instantiation and launch shape for Linear_GK::rhs.
struct RhsLinearDispatch {
  RhsLinearShape shape;
  bool use_occ4; // true: launch rhs_linear_occ4 (__launch_bounds__(256, 4)); false: launch rhs_linear (__launch_bounds__(256, 3))
};

// Choose between the default 0-spill rhs_linear (__launch_bounds__(256, 3)) and the 64-register specialization
// rhs_linear_occ4 (__launch_bounds__(256, 4)): select occ4 only when it places strictly more warps resident on the
// device in the first wave. Grids that already fit in one wave of the default kernel (e.g. small linear decks) or are
// bounded by shared memory keep the default 0-spill kernel unchanged.
inline RhsLinearDispatch choose_rhs_linear_dispatch(const RhsLinearLimits& limits_default,
                                                    const RhsLinearLimits& limits_occ4,
                                                    const RhsLinearProblem& p,
                                                    int requested_i_share)
{
  const RhsLinearShape s_def = choose_rhs_linear_shape(limits_default, p, requested_i_share);
  const RhsLinearShape s_occ4 = choose_rhs_linear_shape(limits_occ4, p, requested_i_share);
  const long long w_def = rhs_linear_resident_warps(limits_default, s_def);
  const long long w_occ4 = rhs_linear_resident_warps(limits_occ4, s_occ4);
  if (s_occ4.i_share > 0 && w_occ4 > w_def) return {s_occ4, true};
  return {s_def, false};
}
