#pragma once
// Host setup arithmetic. Reject an unrepresentable dimension before narrowing or allocating; kernel-limit checks
// remain responsible for each consumer's supported index span. Plain C++17 for host regression tests.
#include "kperp_min.h"

#include <climits>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <initializer_list>
#include <stdexcept>
#include <string>

class GridSizeError : public std::runtime_error {
 public:
  explicit GridSizeError(const std::string& message) : std::runtime_error("Invalid grid size: " + message) {}
};

inline int positive_grid_size(int value, const char* name)
{
  if (value <= 0) throw GridSizeError(std::string(name) + " must be positive");
  return value;
}

inline int grid_size_int(std::uint64_t value, const char* name)
{
  if (value > INT_MAX) throw GridSizeError(std::string(name) + " exceeds INT_MAX");
  return static_cast<int>(value);
}

// Nonnegative products saturate instead of wrapping, including when the mathematical product exceeds uint64_t.
// Use this only for limit comparisons; exact allocation sizes use grid_size_bytes below.
template <typename... Dims>
constexpr std::uint64_t grid_size_product(Dims... dims)
{
  std::uint64_t product = 1;
  for (const std::uint64_t factor : {static_cast<std::uint64_t>(dims)...}) {
    if (factor != 0 && product > UINT64_MAX / factor) product = UINT64_MAX;
    else product *= factor;
  }
  return product;
}

inline std::size_t grid_size_bytes(std::size_t word_bytes, std::uint64_t elements, const char* name)
{
  if (elements > std::numeric_limits<std::size_t>::max() / word_bytes)
    throw GridSizeError(std::string(name) + " allocation byte count exceeds SIZE_MAX");
  return word_bytes * static_cast<std::size_t>(elements);
}

inline int grid_ny_from_nky(int nky)
{
  positive_grid_size(nky, "nky");
  return grid_size_int(3ULL * (nky - 1) + 1, "ny derived from nky");
}

inline int grid_nx_from_nkx(int nkx)
{
  positive_grid_size(nkx, "nkx");
  return grid_size_int(3ULL * ((nkx - 1) / 2) + 1, "nx derived from nkx");
}

inline int grid_period_segments(int nperiod)
{
  positive_grid_size(nperiod, "nperiod");
  return grid_size_int(2ULL * nperiod - 1, "2*nperiod - 1");
}

inline int grid_parallel_points(int ntheta, int nperiod)
{
  positive_grid_size(ntheta, "ntheta");
  grid_period_segments(nperiod);
  if (ntheta == 1) return 1;
  return grid_size_int(2ULL * (ntheta / 2 + std::uint64_t(nperiod - 1) * ntheta), "expanded ntheta");
}

// Eik files store points per segment, without the input namelist's even rounding or ntheta=1 special case.
inline int grid_eik_parallel_points(int ntheta, int nperiod)
{
  positive_grid_size(ntheta, "geometry ntheta");
  const int segments = grid_period_segments(nperiod);
  return grid_size_int(grid_size_product(ntheta, segments), "geometry expanded ntheta");
}

inline int grid_geometry_samples(int nz)
{
  positive_grid_size(nz, "geometry Nz");
  return grid_size_int(std::uint64_t(nz) + 1, "geometry sample count Nz+1");
}

inline int grid_laguerre_nodes(int nl)
{
  positive_grid_size(nl, "nlaguerre");
  return grid_size_int((3ULL * nl - 1) / 2, "Gauss-Laguerre node count");
}

// These limits belong to the transform consumers, not compact-state eligibility.
inline int grid_fft_batch(int nz, int moments, int hermite = 1)
{
  positive_grid_size(nz, "FFT Nz");
  positive_grid_size(moments, "FFT moment count");
  positive_grid_size(hermite, "FFT Hermite count");
  return grid_size_int(grid_size_product(nz, moments, hermite), "FFT batch count");
}

inline int grid_laguerre_table_elements(int nl, int nj)
{
  positive_grid_size(nl, "Laguerre L");
  positive_grid_size(nj, "Laguerre J");
  return grid_size_int(grid_size_product(nl, nj), "Laguerre table int index span L*J");
}

// cuBLAS's strided-batch API accepts long long strides; two positive int dimensions fit without narrowing.
constexpr long long grid_blas_stride(int points, int moments)
{
  return static_cast<long long>(points) * moments;
}

// The padded/real and compact slab sizes stored by Grids as int. Construction checks before any narrowing or int
// product, so unsupported shapes never execute the initializer products that used to overflow.
struct GridDimensions {
  int nyc, naky, nakx, compact_plane, compact_slab;
  int nxnyc, nxny, nxnycnz, nxnynz, nxnz, nycnz, nj;
  GridDimensions(int nx, int ny, int nz, int nl)
  {
    positive_grid_size(nx, "nx");
    positive_grid_size(ny, "ny");
    positive_grid_size(nz, "ntheta");
    nj = grid_laguerre_nodes(nl);
    nyc = 1 + ny / 2;
    naky = evolved_ky_count(ny);
    nakx = evolved_kx_count(nx);
    nxnynz = grid_size_int(grid_size_product(nx, ny, nz), "Nx Ny Nz");
    nxnycnz = grid_size_int(grid_size_product(nx, nyc, nz), "Nx Nyc Nz");
    nxnyc = grid_size_int(grid_size_product(nx, nyc), "Nx Nyc");
    nxny = grid_size_int(grid_size_product(nx, ny), "Nx Ny");
    nxnz = grid_size_int(grid_size_product(nx, nz), "Nx Nz");
    nycnz = grid_size_int(grid_size_product(nyc, nz), "Nyc Nz");
    compact_plane = grid_size_int(grid_size_product(naky, nakx), "Nakx Naky");
    compact_slab = grid_size_int(grid_size_product(naky, nakx, nz), "Nakx Naky Nz");
  }
};
