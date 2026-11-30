#pragma once
// Compact spectral (ky, kx, z) layout for GX's 2/3-dealiased state, field, solver, geometry, and diagnostic arrays
// (ALG-SPACE-06 + B7 / M1).
//
// An evolved spectral slab holds Naky x Nakx x Nz entries in ky-fastest order:
//   compact_idx(iky, iakx, iz) = iky + naky * (iakx + nakx * iz),   0 <= iky < naky, 0 <= iakx < nakx, 0 <= iz < nz,
// where naky = evolved_ky_count(ny) = 1 + (ny - 1)/3 and nakx = evolved_kx_count(nx) = 1 + 2 * ((nx - 1)/3).
// Along ky, compact slot iky equals FFT slot iky. Along kx (with kxmax = nakx / 2 = (nx - 1)/3 and nshift = nx - nakx):
//   - non-negative modes ikx in [0, kxmax] occupy compact slots iakx = ikx in [0, kxmax];
//   - negative modes ikx_signed in [-kxmax, -1] (FFT slots ikx = nx + ikx_signed in [nx - kxmax, nx - 1]) occupy
//     compact slots iakx = ikx - nshift = nakx + ikx_signed in [kxmax + 1, nakx - 1].
// Plain C++17 (no CUDA, HIP, or MPI headers), tested under ASan+UBSan in unit_tests/src/test_compact_modes.cpp.
#include "kperp_min.h"

#include <cstddef>

#if defined(__CUDACC__) || defined(__HIPCC__)
#define GX_COMPACT_HD __host__ __device__
#else
#define GX_COMPACT_HD
#endif

// Compact slot iakx in [0, nakx) -> FFT slot ikx in [0, nx).
GX_COMPACT_HD constexpr int compact_kx_to_fft_kx(int iakx, int nx, int nakx)
{
  return (iakx <= nakx / 2) ? iakx : (iakx + (nx - nakx));
}

// Compact slot iakx in [0, nakx) -> signed wavenumber integer ikx_signed in [-nakx/2, +nakx/2].
GX_COMPACT_HD constexpr int compact_kx_to_signed_kx(int iakx, int nakx)
{
  return (iakx <= nakx / 2) ? iakx : (iakx - nakx);
}

// Signed wavenumber integer ikx_signed in [-nakx/2, +nakx/2] -> compact slot iakx in [0, nakx).
GX_COMPACT_HD constexpr int signed_kx_to_compact_kx(int ikx_signed, int nakx)
{
  return (ikx_signed < 0) ? (ikx_signed + nakx) : ikx_signed;
}

// Whether FFT slot (ikx, iky) in [0, nx) x [0, ny/2 + 1) lies inside the active naky x nakx subspace ((0, 0) included).
GX_COMPACT_HD constexpr bool fft_mode_is_active(int ikx, int iky, int nx, int ny)
{
  const int naky = evolved_ky_count(ny);
  const int kxmax = evolved_kx_count(nx) / 2;
  if (iky < 0 || iky >= naky || ikx < 0 || ikx >= nx) return false;
  return (ikx <= kxmax) || (ikx >= nx - kxmax);
}

// Active FFT slot ikx in [0, kxmax] U [nx - kxmax, nx) -> compact slot iakx in [0, nakx).
GX_COMPACT_HD constexpr int fft_kx_to_compact_kx(int ikx, int nx, int nakx)
{
  return (ikx <= nakx / 2) ? ikx : (ikx - (nx - nakx));
}

// Linear index of compact mode (iky, iakx, iz) inside an naky x nakx x nz 3D slab (ky-fastest):
//   iky + naky * (iakx + nakx * iz).
// compact_idx_as<unsigned int> keeps 32-bit IMADs inside device kernels bounded by state_index_violations;
// compact_idx returns 64-bit std::size_t for host loops and multi-slab batch offsets.
template <typename I>
GX_COMPACT_HD constexpr I compact_idx_as(I iky, I iakx, I iz, int naky, int nakx)
{
  return iky + static_cast<I>(naky) * (iakx + static_cast<I>(nakx) * iz);
}

GX_COMPACT_HD constexpr std::size_t compact_idx(std::size_t iky, std::size_t iakx, std::size_t iz, int naky, int nakx)
{
  return compact_idx_as<std::size_t>(iky, iakx, iz, naky, nakx);
}

// Active mode count per z-plane (naky * nakx) and per 3D slab (naky * nakx * nz).
GX_COMPACT_HD constexpr std::size_t compact_plane_elements(int nx, int ny)
{
  return static_cast<std::size_t>(evolved_kx_count(nx)) * static_cast<std::size_t>(evolved_ky_count(ny));
}

GX_COMPACT_HD constexpr std::size_t compact_slab_elements(int nx, int ny, int nz)
{
  return compact_plane_elements(nx, ny) * static_cast<std::size_t>(nz);
}
