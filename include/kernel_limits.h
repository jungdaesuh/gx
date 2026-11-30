#pragma once
// Problem sizes beyond which GX's kernels launch or index wrongly, checked at setup so that such an input stops with a
// message instead of failing a launch after step 1 or running with wrapped indices (FS-45, FS-46; lifting the limits by
// 64-bit kernel indexing is registry item APP-15). Two kinds of check:
//   - launch grids: each dim3 formed from problem sizes is checked where it is formed, behind the condition under which
//     its launch runs (check_launch_grid, kernel_limits_stop.h), against CUDA's gridDim limits: x <= 2^31 - 1,
//     y and z <= 65535. The check reads the formed dim3, so it follows the launch's own block sizes.
//   - int index products: the element counts that kernels or 32-bit cuFFT plans index with int arithmetic
//     (state_index_violations, grad_perp_plan_violations, species_offset_violations), checked by the object whose
//     kernels or plans index them.
// Thread indices are exact 32-bit products (thread_index.h): exact while blockIdx*blockDim + threadIdx < 2^32, which
// holds for every launch whose elements an int indexes (one thread per element, or a grid-stride loop).
// Plain C++ (no CUDA or MPI types), tested without a GPU in unit_tests/src/test_kernel_limits.cpp.
#include "element_count.h"
#include "grid_sizes.h"
#include "kperp_min.h"

#include <climits>
#include <cstdint>
#include <vector>

struct KernelLimit {
  const char* quantity;  // what is counted
  std::uint64_t value;
  std::uint64_t limit;
  const char* where;     // the launch or index that sets the limit
};

constexpr std::uint64_t kIntIndexMax = INT_MAX;
constexpr std::uint64_t kGridXMax = 2147483647;  // CUDA gridDim.x
constexpr std::uint64_t kGridYZMax = 65535;      // CUDA gridDim.y, gridDim.z (MAX_BLOCK_DIM_YZ, gpu_defs.h; asserted
                                                 // equal in kernel_limits_stop.h)

inline void over_limit(std::vector<KernelLimit>& v, const char* quantity, std::uint64_t value, std::uint64_t limit,
                       const char* where)
{
  if (value > limit) v.push_back({quantity, value, limit, where});
}

constexpr bool launch_grid_fits(std::uint64_t x, std::uint64_t y, std::uint64_t z)
{
  return x <= kGridXMax && y <= kGridYZMax && z <= kGridYZMax;
}

// A launch grid as formed at its launch site; where names the launch.
inline std::vector<KernelLimit> launch_grid_violations(std::uint64_t x, std::uint64_t y, std::uint64_t z,
                                                       const char* where)
{
  std::vector<KernelLimit> v;
  over_limit(v, "gridDim.x", x, kGridXMax, where);
  over_limit(v, "gridDim.y", y, kGridYZMax, where);
  over_limit(v, "gridDim.z", z, kGridYZMax, where);
  return v;
}

// Grids: one species' compact spectral state, which the moment kernels index with int products such as
// idxyz + nakx*naky*nz*(l + nl*m) (device_funcs.cu) relative to MomentsG::G(), past the lower ghost planes; the
// largest is the last element of the upper ghost planes, Nakx Naky Nz Nl (Nm + m_ghost) - 1 (rhs_linear's ghost load).
// Restart I/O counts (Nakx Naky Nz Nl Nm) are 64-bit size_t in MomentsG::restart_read / restart_write. The lower ghost
// planes are negative offsets, and the host offsets beyond (Gm(2) of the Nm = 1 exchange) are 64-bit (MomentsG
// accessors), so the allocation Nakx Naky Nz Nl (Nm + 2 m_ghost) is no int index. And the real-space points,
// Grids::NxNyNz and nx*ny*nz in the kernels, both int (which also bounds Nx Nyc Nz <= Nx Ny Nz for all Ny >= 1). nm
// and m_ghost are this process's (after the Hermite decomposition).
inline std::vector<KernelLimit> state_index_violations(int nx, int ny, int nz, int nl, int nm, int m_ghost)
{
  std::vector<KernelLimit> v;
  if (nx <= 0 || ny <= 0 || nz <= 0 || nl <= 0 || nm <= 0 || m_ghost < 0) {
    v.push_back({"grid dimensions must be positive and m_ghost nonnegative", 1, 0, "Grids setup"});
    return v;
  }
  const int nakx = evolved_kx_count(nx);
  const int naky = evolved_ky_count(ny);
  over_limit(v, "one species' state up to its upper ghost planes, Nakx Naky Nz Nl (Nm + m_ghost)",
             grid_size_product(nakx, naky, nz, nl, std::uint64_t(nm) + m_ghost), kIntIndexMax,
             "int index products of the moment kernels (device_funcs.cu)");
  over_limit(v, "real-space points Nx Ny Nz", grid_size_product(nx, ny, nz), kIntIndexMax,
             "int Grids::NxNyNz and nx*ny*nz in the kernels");
  return v;
}

// GradPerp (grad_perp.cu): 32-bit cufftMakePlanMany plans index the batched 2-D real-space span Nx Ny batch, the
// batched 2-D half-complex span Nx (1 + Ny/2) batch, and the 1-D y-FFT batch count batch * Nx with 32-bit signed int
// parameters and internal strides. Checked in GradPerp's constructor so linear and FusedNL runs (which do not construct
// a full-state GradPerp) keep full compact M1 headroom in state_index_violations.
inline std::vector<KernelLimit> grad_perp_plan_violations(int nx, int ny, int batch_size)
{
  std::vector<KernelLimit> v;
  over_limit(v, "GradPerp 2D real-space cuFFT span, Nx Ny batch",
             element_count(nx, ny, batch_size), kIntIndexMax,
             "32-bit cufftMakePlanMany C2R/R2C real-space span (grad_perp.cu)");
  over_limit(v, "GradPerp 2D half-complex cuFFT span, Nx (1 + Ny/2) batch",
             element_count(nx, 1 + ny / 2, batch_size), kIntIndexMax,
             "32-bit cufftMakePlanMany C2R/R2C half-complex span (grad_perp.cu)");
  over_limit(v, "GradPerp 1D y-FFT batch count, batch Nx",
             element_count(batch_size, nx), kIntIndexMax,
             "int batch = batch_size * Nx in cufftMakePlanMany R2Cy/C2Ry (grad_perp.cu)");
  return v;
}

// GradParallelLinked's chain class arrays (linked_chains.h): the chain producers address word z + stride idlm of a
// chain line as an unsigned int (chain_word), with stride = Nz nLinks nChains of the class (its words per (l, m)
// moment) and idlm below the moments of the class array, Nl (Nm + 2 ghost slabs) with the k_z operator
// (kz_operator_moments, chain_fft_plans.h). The largest word, (Nz - 1) + stride (moments - 1), must fit. Without ghost
// slabs a class array is at most one species' state, which state_index_violations bounds; with nhermite = 1 the k_z
// operator's two ghost slabs triple it (FS-69). class_points: the largest nLinks nChains of a class.
inline std::vector<KernelLimit> chain_word_violations(int nz, int class_points, int class_moments)
{
  std::vector<KernelLimit> v;
  over_limit(v, "largest chain word of a linked class, (Nz - 1) + Nz nLinks nChains (moments - 1)",
             element_count(nz - 1) + element_count(nz, class_points, class_moments - 1), UINT_MAX,
             "unsigned int chain_word of the chain producers (linked_chains.h, device_funcs.cu)");
  return v;
}

// init_m0 (device_funcs.cu, the non-twisting flux tube) reads ftwist at the mid-tube point Nz/2 and the next one,
// Nz/2 + 1, which is a grid point only for Nz >= 3 (FS-69).
inline std::vector<KernelLimit> ntft_twist_violations(int nz)
{
  std::vector<KernelLimit> v;
  over_limit(v, "init_m0's mid-tube twist index Nz/2 + 1", static_cast<std::uint64_t>(nz/2 + 1),
             static_cast<std::uint64_t>(nz - 1), "ftwist[nz/2 + 1] in init_m0 (device_funcs.cu), within [0, Nz - 1]");
  return v;
}

// WgDiagnostic (write_free_energy): the int offset NakyNakxNz*Nmoms*is of species is into tmpG, largest for the last
// local species, is = nspecies - 1 (diagnostic_classes.cu).
inline std::vector<KernelLimit> species_offset_violations(int nakynakxnz, int nmoms, int nspecies)
{
  std::vector<KernelLimit> v;
  over_limit(v, "offset of the last local species, Nakx Naky Nz Nl Nm (Nspecies - 1)",
             element_count(nakynakxnz, nmoms, nspecies - 1), kIntIndexMax,
             "int offset into tmpG of WgDiagnostic (diagnostic_classes.cu)");
  return v;
}
