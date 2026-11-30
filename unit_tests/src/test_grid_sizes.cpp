// Host setup arithmetic only: no allocation or GPU. These are the same helpers called by Parameters and Grids.
#include "grid_sizes.h"
#include "kernel_limits.h"

#include <iostream>
#include <string>

namespace {
int checks = 0, failures = 0;
void check(bool ok, const char* name) {
  ++checks;
  if (!ok) { ++failures; std::cerr << "FAIL: " << name << '\n'; }
}
template <typename F> void rejects(F operation, const char* name) {
  bool rejected = false;
  try { operation(); } catch (const GridSizeError&) { rejected = true; }
  check(rejected, name);
}
}

int main() {
  check(grid_ny_from_nky(22) == 64, "nky 22 preserves ny 64");
  check(grid_nx_from_nkx(127) == 190, "nkx 127 preserves nx 190");
  check(grid_nx_from_nkx(128) == 190, "even nkx preserves original rounding");
  check(grid_ny_from_nky(715827883) == INT_MAX, "largest derived ny fits");
  rejects([] { grid_ny_from_nky(715827884); }, "next derived ny rejects before 3*nky overflow");
  check(grid_nx_from_nkx(1431655766) == INT_MAX, "largest rounded derived nx fits");
  rejects([] { grid_nx_from_nkx(1431655767); }, "next derived nx rejects");
  rejects([] { grid_ny_from_nky(INT_MIN); }, "invalid nky rejects before subtraction");
  rejects([] { grid_nx_from_nkx(0); }, "zero nkx rejects");
  check(grid_period_segments(1073741824) == INT_MAX, "largest period segment count fits");
  rejects([] { grid_period_segments(1073741825); }, "next period count rejects before doubling");
  check(grid_parallel_points(3, 2) == 8, "odd ntheta with nperiod preserves original rounding");
  check(grid_parallel_points(1, 2) == 1, "ntheta 1 preserves special case");
  check(grid_parallel_points(INT_MAX, 1) == INT_MAX - 1, "largest odd ntheta rounds down safely");
  rejects([] { grid_parallel_points(INT_MAX, 2); }, "expanded ntheta rejects before intermediate overflow");
  rejects([] { grid_parallel_points(2, 0); }, "invalid period rejects");
  check(grid_laguerre_nodes(1) == 1 && grid_laguerre_nodes(4) == 5 && grid_laguerre_nodes(5) == 7,
        "Laguerre node count preserves singleton even and odd formulas");
  check(grid_laguerre_nodes(1431655765) == INT_MAX, "largest Laguerre node count fits");
  rejects([] { grid_laguerre_nodes(1431655766); }, "next Laguerre node count rejects");
  rejects([] { grid_laguerre_nodes(0); }, "zero Laguerre dimension rejects");
  check(grid_eik_parallel_points(3, 2) == 9, "geometry-file expansion preserves odd points without rounding");
  check(grid_eik_parallel_points(1, 2) == 3, "geometry-file singleton expands every segment");
  check(grid_eik_parallel_points(1, 1073741824) == INT_MAX, "geometry period boundary fits");
  rejects([] { grid_eik_parallel_points(64, INT_MAX); }, "geometry-file period rejects before segment overflow");
  rejects([] { grid_eik_parallel_points(INT_MAX, 2); }, "geometry-file expanded size rejects before product overflow");
  rejects([] { grid_eik_parallel_points(64, 0); }, "geometry-file zero period rejects before assignment");
  rejects([] { grid_eik_parallel_points(0, 1); }, "geometry-file zero ntheta rejects");
  check(grid_geometry_samples(INT_MAX - 1) == INT_MAX, "last geometry endpoint count fits");
  rejects([] { grid_geometry_samples(INT_MAX); }, "geometry endpoint count rejects before Nz+1 overflows");
  check(grid_fft_batch(1, INT_MAX) == INT_MAX, "FFT batch boundary fits");
  rejects([] { grid_fft_batch(2, 1073741824); }, "J0 FFT batch rejects before signed product overflow");
  rejects([] { grid_fft_batch(INT_MAX, INT_MAX, INT_MAX); }, "multi-moment FFT batch rejects without uint64 wrap");
  check(grid_fft_batch(24, 4, 8) == 768, "ordinary full-state FFT batch preserves shape");
  check(grid_laguerre_table_elements(32768, 65535) == 2147450880, "Laguerre table span below signed boundary fits");
  rejects([] { grid_laguerre_table_elements(32768, 65536); }, "Laguerre table signed overflow rejects before allocation");
  check(grid_laguerre_table_elements(4, 5) == 20, "ordinary Laguerre table shape unchanged");
  check(grid_blas_stride(INT_MAX, 2) == 4294967294LL, "BLAS stride beyond signed int stays exact");
  check(grid_blas_stride(INT_MAX, INT_MAX) == 4611686014132420609LL, "largest two-int BLAS stride fits API long long");
  check(grid_blas_stride(294912, 5) == 1474560, "ordinary BLAS stride unchanged");
  const GridDimensions d(192, 64, 24, 4);
  check(d.nyc == 33 && d.naky == 22 && d.nakx == 127 && d.compact_plane == 2794 && d.compact_slab == 67056,
        "ordinary compact layout preserves exact sizes");
  check(d.nxny == 12288 && d.nxnyc == 6336 && d.nxnynz == 294912 && d.nxnycnz == 152064 &&
        d.nxnz == 4608 && d.nycnz == 792 && d.nj == 5, "ordinary padded layout preserves exact sizes");
  check(GridDimensions(1, 1, INT_MAX, 1).compact_slab == INT_MAX, "signed-size boundary stays accepted");
  rejects([] { GridDimensions(65536, 32768, 1, 1); }, "original NxNy overflow case rejects before stored products");
  rejects([] { GridDimensions(INT_MAX, INT_MAX, INT_MAX, 1); }, "arbitrary large products reject without uint64 wrap");
  rejects([] { GridDimensions(INT_MIN, 1, 1, 1); }, "invalid nx rejects before evolved count subtraction");
  const auto max_words = std::numeric_limits<std::size_t>::max() / 8;
  check(grid_size_bytes(8, max_words, "test") == max_words * 8, "largest allocation byte product fits");
  rejects([max_words] { grid_size_bytes(8, max_words + 1, "test"); }, "next allocation byte product rejects");
  check(grid_size_product(INT_MAX, INT_MAX, INT_MAX) == UINT64_MAX, "limit products saturate above uint64");
  check(grid_size_product(1, 3070, 65536) == 201195520, "ordinary product stays exact");
  // The allocation has two ghost blocks, although the kernel guard only bounds the upper block.
  check(state_index_violations(1, 3070, 65536, 8, 1, 2).empty(), "existing large two-ghost layout remains accepted");
  check(grid_size_bytes(8, grid_size_product(67108864, 8, 5), "ghost test") == 21474836480ULL,
        "both ghost blocks retain full 64-bit allocation size");
  std::cout << checks - failures << " of " << checks << " checks passed\n";
  return failures ? 1 : 0;
}
