#pragma once
// The k_perp bound of the omega_H term of the linear dt bound (FS-43), and the grid's evolved-mode counts it rests on.
// Plain C++ (no CUDA types), tested without a GPU in unit_tests/src/test_kperp_min.cpp. The counts are host-device
// (compact_modes.h runs them in kernels).
#include <algorithm>
#include <cmath>

#if defined(__CUDACC__) || defined(__HIPCC__)
#define GX_KPERP_MIN_HD __host__ __device__
#else
#define GX_KPERP_MIN_HD
#endif

// Evolved kx and ky counts of the dealiased grid (Grids::Nakx, Naky): kx with |ikx| <= (Nx-1)/3, ky with
// iky <= (Ny-1)/3.
GX_KPERP_MIN_HD constexpr int evolved_kx_count(int nx) { return 1 + 2*((nx-1)/3); }
GX_KPERP_MIN_HD constexpr int evolved_ky_count(int ny) { return 1 + (ny-1)/3; }

// Smallest grid wavenumber magnitude along an evolved axis: |kx_h[1]| when nakx > 1, |ky_h[1]| when naky > 1, the
// smaller of the two when both. kx = ky = 0 is not evolved, so element 1 of an axis with a single evolved value is a
// masked mode or past the end of the array (Nx = 1, Ny = 1). This bounds k_perp by the grid spacings, as the base did;
// it is not the geometric k_perp, which depends on gds2, gds21, gds22 and theta0. The base squared the minimum of the
// signed spacings; for positive spacings (every valid grid: x0, y0 > 0) that is the square of this minimum magnitude.
// The two differ only for a negative box length, which is invalid input, where this bound is the tighter one (the
// smaller |k| gives the larger omega_H). Returns 0 when neither axis has an evolved
// nonzero wavenumber (no evolved mode, or a zero spacing); the omega_H term is then not applied (linear.cu).
inline float evolved_kperp_min(int nakx, int naky, const float* kx_h, const float* ky_h)
{
  const bool kx = nakx > 1;
  const bool ky = naky > 1;
  if (kx && ky) return std::min(std::fabs(kx_h[1]), std::fabs(ky_h[1]));
  if (kx) return std::fabs(kx_h[1]);
  if (ky) return std::fabs(ky_h[1]);
  return 0.f;
}
