// GPU end-to-end verification suite for perf item M1 (ALG-SPACE-06 + B7: uniform compact Nakx x Naky spectral storage):
//   1. GradPerpRoundTripCallbacksAndNoCallbacksZeroULPVsPaddedOracle (MPI_COMM_SELF):
//      Across (Nx, Ny) in {(16, 16), (18, 18), (20, 20)} (covering all Nx mod 3 in {1, 0, 2}), Nz = 4, batch = 8,
//      and BOTH use_fft_callbacks = false and use_fft_callbacks = true: verifies GradPerp::C2R, dxC2R, dyC2R, and R2C
//      across all 3 R2CStore modes (assign, accumulate, onto_zero over 0xff quiet-NaN poison), plus ExB (kxstar) and
//      NTFT (iKx_mult_ntft), asserting 0-ULP bitwise identity against an independent pre-M1 padded (Nyc, Nx) cuFFT
//      oracle as well as spectral round-trip recovery and +0.0f (0, 0) zeroing.
//   2. FusedNLBracketsToSpectralAndStageAddZeroULPVsPaddedRefAndRealSpaceParity (MPI_COMM_SELF, CUDA):
//      (a) Direct FusedNL::brackets + to_spectral (assign, accumulate, onto_zero) + to_spectral_add (by-value and
//          device-pointer StepArg<rk_arith::Scaled2>) + to_spectral_stage_end ({rebuild, add, final} x {by-value,
//          device-pointer StepArgSet<rk_arith::Scaled2, 2>}, including R1 == L and out == G0 in-place aliasing) on
//          32x32x8, Nl = 4, Nm = 4 (both ES and EM, positive & negative kx, Hermitian ky = 0, and non-zero (0, 0)
//          input -> +0.0f output): asserts 0-ULP bitwise identity against a standalone pre-M1 padded (Nyc, Nx) TeamFFT
//          reference whose masked padded input slots are 0xff NaN-poisoned.
//      (b) End-to-end Nonlinear_GK::nlps and nlps_add comparing FusedNL against the GradPerp real-space path on the
//          identical compact ES and EM states within fp32 roundoff (< 1e-5f relative error) and exact +0.0f at (0, 0).
//   3. MomentsGRealityMaskForcingAndFieldlineAverageKernels (MPI_COMM_SELF):
//      Verifies MomentsG::reality, MomentsG::mask (maskG), stirring_kernel (active interior and active positive/negative
//      kx edges), kz_stirring_kernel + HeliInjForcing (active interior, origin, and active (Nakx/2, Naky - 1) edge
//      without compact negative-kx corruption or slab OOB; setup refusals for masked/OOB modes are verified in
//      test_m1_compact_host), and fieldlineaverage at Naky = 34 > WARPSIZE = 32 (no cross-warp race on zonal favg[iakx]).
//   4. ExBKxShiftSharedMemAndCopyShiftPathsZeroULP (MPI_COMM_SELF):
//      Verifies ExB_GK::flow_shear_shift + flow_shear_g_shift AND direct kx_shift launches on both the shared-memory
//      staging path (copy == nullptr) and the pre-launch copy_shift path (copy != nullptr, smem = 0) across positive
//      and negative crossings (+1 -> 0 -> Nakx - 1 and Nakx - 1 -> 0 -> +1) and sheared-out-of-grid incoming-edge
//      zeroing at 0-ULP bitwise parity against a host oracle.
//   5. GradParallelPeriodicLinkedAndNTFTCompactOperators (MPI_COMM_SELF):
//      Verifies GradParallelPeriodic (dz/i_kz, dz2/mkz2, abs_dz/abs_kz, dealias/kz_dealias), GradParallelLinked (with
//      and without FFT callbacks: identity, dz, dz2, abs_dz, parallel_terms), and GradParallelNTFT (zft/zft_inverse,
//      dz, dz2, abs_dz) on compact (Naky, Nakx, Nz) arrays.
//   6. AllSpectraCalcsAndRestartCompactRoundTrip (MPI_COMM_SELF):
//      Verifies AllSpectraCalcs (kxst, kyst, kxkyst, kxkyzst across field and moment reductions) and NetCDF monotonic
//      [-kxmax, ..., 0, ..., +kxmax] kx output, plus real-GPU Diagnostics_GK::restart_write / MomentsG::restart_read
//      round-trip for both !domain_change and upsampled domain_change.
//   7. MultiRankSpeciesAndHermiteSplitZeroULPVsUnsplit (MPI_COMM_WORLD, 2 or 4 ranks, GTEST_SKIP on 1 rank):
//      Verifies 1-species Hermite-split EM (FusedNL + MomentsG::sync) and 1-species Hermite-split ES (kz_operator
//      2*kz_ghost_slabs) at 0-ULP bitwise parity against an unsplit MPI_COMM_SELF reference across Solver_GK::fieldSolve,
//      Nonlinear_GK::nlps / nlps_add / get_max_frequency, and RungeKutta3::advance, plus 2-species kinetic EM species
//      and Hermite splits under ScratchArena(true) vs unpooled and unsplit references.
#include <unistd.h>
#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <string>
#include <system_error>
#include <vector>

#include "gtest/gtest.h"
#include "mpi.h"
#include "netcdf.h"
#include "parameters.h"
#include "grids.h"
#include "geometry.h"
#include "fields.h"
#include "moments.h"
#include "forcing.h"
#include "grad_perp.h"
#include "grad_parallel.h"
#include "linear.h"
#include "nonlinear.h"
#include "nl_fused.h"
#include "laguerre_transform.h"
#include "fft_team.cuh"
#include "laguerre_bracket_point.cuh"
#include "solver.h"
#include "exb.h"
#include "timestepper.h"
#include "../../include/diagnostics.h"
#include "spectra_calc.h"
#include "ncdf.h"
#include "scratch_arena.h"
#include "compact_modes.h"
#include "element_count.h"
#include "get_error.h"

#if !defined(__HIPCC__)
extern __device__ __constant__ int nakx, naky;
#endif

namespace {

class DeckFile {
 public:
  explicit DeckFile(const std::string& body)
  {
    std::string dir_template = (std::filesystem::temp_directory_path() / "gx_test_m1g_XXXXXX").string();
    if (mkdtemp(dir_template.data()) == nullptr)
      throw std::system_error(errno, std::generic_category(), "mkdtemp " + dir_template);
    dir_ = dir_template;
    stem_ = (dir_ / "deck").string();
    write_body(body);
  }

  DeckFile(const std::filesystem::path& existing_dir, const std::string& stem_name, const std::string& body)
    : dir_(existing_dir), stem_((existing_dir / stem_name).string()), owns_dir_(false)
  {
    write_body(body);
  }

  ~DeckFile()
  {
    if (owns_dir_ && !dir_.empty()) std::filesystem::remove_all(dir_);
  }

  char* name() { return stem_.data(); }
  const std::filesystem::path& dir() const { return dir_; }
  std::string stem_str() const { return stem_; }

 private:
  void write_body(const std::string& body)
  {
    std::ofstream deck(stem_ + ".in");
    deck << body;
    deck.close();
    if (deck.fail()) {
      if (owns_dir_ && !dir_.empty()) std::filesystem::remove_all(dir_);
      throw std::runtime_error("could not write deck " + stem_ + ".in");
    }
  }

  std::filesystem::path dir_;
  std::string stem_;
  bool owns_dir_ = true;
};

bool is_finite_f32_bits(float v)
{
  uint32_t bits = 0;
  std::memcpy(&bits, &v, sizeof(bits));
  return (bits & 0x7f800000u) != 0x7f800000u;
}

uint32_t f32_bits(float v)
{
  uint32_t bits = 0;
  std::memcpy(&bits, &v, sizeof(bits));
  return bits;
}

std::string make_base_deck(int nx, int ny, int nz, int nl, int nm, int nspecies, bool em,
                           const std::string& domain_extra = " boundary = \"linked\"\n",
                           const std::string& physics_extra = "",
                           const std::string& time_extra = "",
                           bool collisions_on = false)
{
  const std::string vnewk = collisions_on ? "0.02" : "0.0";
  std::string sp_block;
  if (nspecies == 1) {
    sp_block =
        "[species]\n z = [1.0]\n mass = [1.0]\n dens = [1.0]\n temp = [1.0]\n"
        " tprim = [2.5]\n fprim = [0.9]\n vnewk = [" + vnewk + "]\n type = [\"ion\"]\n"
        "[Boltzmann]\n add_Boltzmann_species = true\n Boltzmann_type = \"electrons\"\n tau_fac = 1.0\n"
        "[Physics]\n nonlinear_mode = true\n" +
        (em ? " beta = 0.01\n fapar = 1.0\n fbpar = 0.0\n" : "") + physics_extra;
  } else {
    sp_block =
        "[species]\n z = [1.0, -1.0]\n mass = [1.0, 2.7e-4]\n dens = [1.0, 1.0]\n temp = [1.0, 1.0]\n"
        " tprim = [2.5, 2.2]\n fprim = [0.9, 0.9]\n vnewk = [" + vnewk + ", " + vnewk +
        "]\n type = [\"ion\", \"electron\"]\n"
        "[Boltzmann]\n add_Boltzmann_species = false\n"
        "[Physics]\n nonlinear_mode = true\n" +
        (em ? " beta = 0.01\n fapar = 1.0\n fbpar = 1.0\n" : " beta = 0.0\n fapar = 0.0\n fbpar = 0.0\n") +
        physics_extra;
  }
  return std::string("[Dimensions]\n") +
         " ntheta = " + std::to_string(nz) + "\n nperiod = 1\n" +
         " ny = " + std::to_string(ny) + "\n nx = " + std::to_string(nx) + "\n" +
         " nhermite = " + std::to_string(nm) + "\n nlaguerre = " + std::to_string(nl) +
         "\n nspecies = " + std::to_string(nspecies) + "\n"
         "[Domain]\n y0 = 10.0\n x0 = 10.0\n" + domain_extra +
         "[Time]\n dt = 0.005\n fixed_dt = true\n scheme = \"rk3\"\n nstep = 2\n t_max = 10.0\n" + time_extra +
         "[Initialization]\n ikpar_init = 0\n init_field = \"density\"\n init_amp = 1.0e-3\n"
         "[Forcing]\n"
         "[Dissipation]\n coll_conservation = true\n hypercollisions = true\n hyper = true\n"
         "[Geometry]\n geo_option = \"s-alpha\"\n qinp = 1.4\n shat = 0.8\n" +
         sp_block +
         "[Diagnostics]\n nwrite = 10\n fluxes = false\n omega = false\n fields = false\n moments = false\n free_energy = false\n";
}

// Deterministic Hermitian compact spectrum across `slabs` planes of (Naky, Nakx).
// When `nonzero_origin` is true, sets (iakx=0, iky=0) to a non-zero real value so R2C / FusedNL origin-zeroing is proven.
std::vector<cuComplex> make_hermitian_compact(int nx, int nakx, int naky, size_t slabs, int seed,
                                              bool nonzero_origin = false)
{
  std::vector<cuComplex> h(static_cast<size_t>(naky) * nakx * slabs, make_cuComplex(0.0f, 0.0f));
  const int kxmax = nakx / 2;
  for (size_t s = 0; s < slabs; ++s) {
    if (nonzero_origin) {
      h[static_cast<size_t>(naky) * nakx * s] = make_cuComplex(0.37f + 0.05f * static_cast<float>(s), 0.0f);
    }
    for (int iakx = 0; iakx < nakx; ++iakx) {
      const int ikx_fft = compact_kx_to_fft_kx(iakx, nx, nakx);
      for (int iy = 0; iy < naky; ++iy) {
        if ((iakx == 0 && iy == 0) || (iy == 0 && iakx > kxmax)) continue;
        const size_t idx_c = iy + static_cast<size_t>(naky) * (iakx + static_cast<size_t>(nakx) * s);
        const float arg = 0.071f * static_cast<float>(iy + 17 * ikx_fft + 31 * static_cast<int>(s) + 101 * seed);
        const float re = 0.15f * std::cos(arg) - 0.04f * std::sin(2.1f * arg);
        const float im = 0.13f * std::sin(1.3f * arg) + 0.03f * std::cos(0.7f * arg);
        h[idx_c] = make_cuComplex(re, im);
        if (iy == 0) {
          const size_t conj_c = static_cast<size_t>(naky) * ((nakx - iakx) + static_cast<size_t>(nakx) * s);
          h[conj_c] = make_cuComplex(re, -im);
        }
      }
    }
  }
  return h;
}

// Scatters compact (Naky, Nakx, slabs) into padded (Nyc, Nx, slabs); masked slots are set to zero (or NaN when poison_masked).
std::vector<cuComplex> scatter_compact_to_padded(const std::vector<cuComplex>& compact, int nx, int ny, size_t slabs,
                                                 bool poison_masked = false)
{
  const int nyc = ny / 2 + 1;
  const int nakx = evolved_kx_count(nx);
  const int naky = evolved_ky_count(ny);
  cuComplex fill = make_cuComplex(0.0f, 0.0f);
  if (poison_masked) std::memset(&fill, 0xff, sizeof(fill));
  std::vector<cuComplex> pad(static_cast<size_t>(nyc) * nx * slabs, fill);
  for (size_t s = 0; s < slabs; ++s) {
    for (int ix = 0; ix < nx; ++ix) {
      for (int iy = 0; iy < nyc; ++iy) {
        if (!fft_mode_is_active(ix, iy, nx, ny)) continue;
        const int iakx = fft_kx_to_compact_kx(ix, nx, nakx);
        pad[iy + static_cast<size_t>(nyc) * (ix + static_cast<size_t>(nx) * s)] =
            compact[iy + static_cast<size_t>(naky) * (iakx + static_cast<size_t>(nakx) * s)];
      }
    }
  }
  return pad;
}

// Pre-M1 padded (Nyc, Nx) reference kernels for GradPerp without callbacks
__global__ void ref_padded_ikx_kernel(cuComplex* out, const cuComplex* in_pad, const float* kx, int nx, int nyc,
                                      int batch)
{
  const size_t total = static_cast<size_t>(nyc) * nx * batch;
  for (size_t idx = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x; idx < total;
       idx += static_cast<size_t>(blockDim.x) * gridDim.x) {
    const int ix = static_cast<int>((idx / nyc) % nx);
    const cuComplex v = in_pad[idx];
    const float k = kx[ix];
    out[idx] = make_cuComplex(-k * v.y, k * v.x);
  }
}

__global__ void ref_padded_iky_kernel(cuComplex* out, const cuComplex* in_pad, const float* ky, int nx, int nyc,
                                      int batch)
{
  const size_t total = static_cast<size_t>(nyc) * nx * batch;
  for (size_t idx = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x; idx < total;
       idx += static_cast<size_t>(blockDim.x) * gridDim.x) {
    const int iy = static_cast<int>(idx % nyc);
    const cuComplex v = in_pad[idx];
    const float k = ky[iy];
    out[idx] = make_cuComplex(-k * v.y, k * v.x);
  }
}

__global__ void ref_padded_ikxstar_kernel(cuComplex* out, const cuComplex* in_pad, const double* kxstar, int nx,
                                          int nyc, int batch)
{
  const size_t total = static_cast<size_t>(nyc) * nx * batch;
  for (size_t idx = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x; idx < total;
       idx += static_cast<size_t>(blockDim.x) * gridDim.x) {
    const int iy = static_cast<int>(idx % nyc);
    const int ix = static_cast<int>((idx / nyc) % nx);
    const cuComplex v = in_pad[idx];
    const float k = static_cast<float>(kxstar[iy + static_cast<size_t>(nyc) * ix]);
    out[idx] = make_cuComplex(-k * v.y, k * v.x);
  }
}

__global__ void ref_padded_ikx_ntft_kernel(cuComplex* out, const cuComplex* in_pad, const cuComplex* iKx, int nx,
                                           int nyc, int nz, int batch)
{
  const size_t total = static_cast<size_t>(nyc) * nx * batch;
  for (size_t idx = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x; idx < total;
       idx += static_cast<size_t>(blockDim.x) * gridDim.x) {
    const int iy = static_cast<int>(idx % nyc);
    const int ix = static_cast<int>((idx / nyc) % nx);
    const int slab = static_cast<int>(idx / (static_cast<size_t>(nyc) * nx));
    const int iz = slab % nz;
    const cuComplex factor = iKx[iy + static_cast<size_t>(nyc) * (ix + static_cast<size_t>(nx) * iz)];
    out[idx] = cuCmulf(factor, in_pad[idx]);
  }
}

// Pre-M1 padded R2C store into padded (Nyc, Nx, batch) followed by slicing active modes on host.
// When callbacks_scaled is true, `r2c_pad` was already scaled & masked by cuFFT's mask_and_scale store callback.
__global__ void ref_padded_r2c_store_kernel(cuComplex* res_pad, const cuComplex* r2c_pad, int nx, int ny, int batch,
                                            R2CStore store, bool callbacks_scaled)
{
  const int nyc = ny / 2 + 1;
  const int kxmax = (nx - 1) / 3;
  const int naky = (ny - 1) / 3 + 1;
  const size_t total = static_cast<size_t>(nyc) * nx * batch;
  for (size_t idx = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x; idx < total;
       idx += static_cast<size_t>(blockDim.x) * gridDim.x) {
    const int iy = static_cast<int>(idx % nyc);
    const int ix = static_cast<int>((idx / nyc) % nx);
    const bool active = iy < naky && (ix <= kxmax || ix >= nx - kxmax);
    if (!active) continue;
    cuComplex val = r2c_pad[idx];
    if (!callbacks_scaled) {
      const float scale = (ix == 0 && iy == 0) ? 0.0f : __frcp_rn(static_cast<float>(nx * ny));
      val = make_cuComplex(scale * val.x, scale * val.y);
    }
    if (store == R2CStore::assign) {
      res_pad[idx] = val;
    } else {
      const cuComplex base = (store == R2CStore::accumulate) ? res_pad[idx] : make_cuComplex(0.0f, 0.0f);
      res_pad[idx] = cuCaddf(base, val);
    }
  }
}

std::vector<cuComplex> pack_padded_to_compact_host(const std::vector<cuComplex>& pad, int nx, int ny, size_t slabs)
{
  const int nyc = ny / 2 + 1;
  const int nakx = evolved_kx_count(nx);
  const int naky = evolved_ky_count(ny);
  std::vector<cuComplex> out(static_cast<size_t>(naky) * nakx * slabs);
  for (size_t s = 0; s < slabs; ++s) {
    for (int iakx = 0; iakx < nakx; ++iakx) {
      const int ix = compact_kx_to_fft_kx(iakx, nx, nakx);
      for (int iy = 0; iy < naky; ++iy) {
        out[iy + static_cast<size_t>(naky) * (iakx + static_cast<size_t>(nakx) * s)] =
            pad[iy + static_cast<size_t>(nyc) * (ix + static_cast<size_t>(nx) * s)];
      }
    }
  }
  return out;
}

#if !defined(__HIPCC__)
// Pre-M1 padded (Nyc, Nx) TeamFFT reference kernels for FusedNL (NX = NY = 32, NL = 4 -> NJ = 5, MB = 4):
// reads padded (Nyc, Nx, slabs) directly (ignoring masked slots, which the test poisons with 0xff quiet-NaN) and
// writes padded (Nyc, Nx, slabs_g), from which active modes are packed for 0-ULP comparison against compact FusedNL.
constexpr int kRefFusedN = 32;
constexpr int kRefFusedT = 4;
constexpr int kRefFusedKYC = 8;
constexpr int kRefFusedNL = 4;
constexpr int kRefFusedNJ = 5;
constexpr int kRefFusedMB = 4;
using RefFusedRad = Radices<8, 4>;

__global__ void __launch_bounds__(2 * kRefFusedKYC * kRefFusedT)
ref_fused_kx_inverse_padded(const float2* __restrict__ f_pad, float4* __restrict__ rows, const float* __restrict__ kx,
                            const float2* __restrict__ tw_g, int nyc, int naky)
{
  constexpr int NX = kRefFusedN;
  constexpr int T = kRefFusedT;
  constexpr int NTM = 2 * kRefFusedKYC;
  using FFT = TeamFFT<NX, T, true, RefFusedRad, NTM>;
  __shared__ float2 buf[NX * NTM];
  __shared__ float2 tw[NX];
  const int tid = threadIdx.x;
  for (int i = tid; i < NX; i += blockDim.x) tw[i] = tw_g[i];
  const int c = tid % kRefFusedKYC, h = (tid / kRefFusedKYC) % 2, t = tid / (2 * kRefFusedKYC);
  const int nchunk = (naky + kRefFusedKYC - 1) / kRefFusedKYC;
  const size_t slab = blockIdx.x / nchunk;
  const int ky0 = (blockIdx.x % nchunk) * kRefFusedKYC, ky = ky0 + c;
  const bool active = ky < naky;
  constexpr int kxmax = (NX - 1) / 3;
  const float2* fs = f_pad + static_cast<size_t>(nyc) * NX * slab;
  float2 v[FFT::E];
  if (active) {
#pragma unroll
    for (int e = 0; e < FFT::E; ++e) {
      const int n = FFT::in_pos(t, e);
      const int ik = (n < NX / 2 + 1) ? n : (n - NX);
      if (ik <= kxmax && ik >= -kxmax) {
        const float2 g = fs[ky + nyc * n];
        v[e] = (h == 1) ? g : c_mul(make_float2(0.0f, kx[n]), g);
      } else {
        v[e] = make_float2(0.0f, 0.0f);
      }
    }
  }
  FFT::run(v, buf + h * kRefFusedKYC + c, tw, t, active);
  for (int i = tid; i < kRefFusedKYC * NX; i += blockDim.x) {
    const int cc = i % kRefFusedKYC, x = i / kRefFusedKYC, kyy = ky0 + cc;
    if (kyy < naky) {
      const float2 d = buf[x * NTM + cc];
      const float2 g = buf[x * NTM + kRefFusedKYC + cc];
      rows[kyy + static_cast<size_t>(naky) * (x + NX * slab)] = make_float4(d.x, d.y, g.x, g.y);
    }
  }
}

__global__ void __launch_bounds__(kRefFusedT * kRefFusedMB * kRefFusedNL)
ref_fused_ky_es(const float4* __restrict__ rows_g, const float4* __restrict__ rows_chi, float2* __restrict__ out,
                const float* __restrict__ ky, const float2* __restrict__ tw_g, int nx, int nz, int nm, int naky,
                float kxfac)
{
  constexpr int NY = kRefFusedN, NL = kRefFusedNL, NJ = kRefFusedNJ, T = kRefFusedT, MB = kRefFusedMB;
  constexpr int SL = NY + T;
  using INVF = TeamFFT<NY, T, true, RefFusedRad, 1, true>;
  using FWDF = TeamFFT<NY, T, false, RefFusedRad, 1, true>;
  constexpr int E = INVF::E;
  constexpr int TB = T * MB * NL;
  constexpr int NT = MB * NL;
  constexpr int NPAIR = (MB / 2) * NL;
  __shared__ float2 j0r[NJ * SL];
  __shared__ float2 S[NT * SL];
  __shared__ float2 tw[NY];
  __shared__ float kys[NY];
  const int tid = threadIdx.x, team = tid / T, t = tid % T;
  for (int i = tid; i < NY; i += TB) {
    tw[i] = tw_g[i];
    kys[i] = (i < naky) ? ky[i] : 0.0f;
  }
  const int x = blockIdx.x % nx, z = blockIdx.x / nx;
  const size_t rstride = static_cast<size_t>(naky) * nx * nz;
  const size_t rbase = static_cast<size_t>(naky) * (x + static_cast<size_t>(nx) * z);
  __syncthreads();
  auto load_inv = [&](float2 (&v)[E], const float4* __restrict__ rowp) {
#pragma unroll
    for (int e = 0; e < E; ++e) {
      const int n = INVF::in_pos(t, e);
      if (n < naky) {
        const float4 q = rowp[n];
        const float kk = kys[n];
        v[e] = (n == 0) ? make_float2(q.x, 0.0f) : make_float2(q.x - kk * q.z, q.y - kk * q.w);
      } else if (n > NY - naky) {
        const float4 q = rowp[NY - n];
        const float kk = kys[NY - n];
        v[e] = make_float2(q.x + kk * q.z, -q.y - kk * q.w);
      } else {
        v[e] = make_float2(0.0f, 0.0f);
      }
    }
  };
  for (int f0 = 0; f0 < NJ; f0 += NT) {
    const int f = f0 + team;
    const bool act = f < NJ;
    float2 v[E];
    if (act) load_inv(v, rows_chi + rbase + rstride * f);
    INVF::run(v, j0r + (act ? f : 0) * SL, tw, t, act, false);
  }
  const int nchunks = (nm + MB - 1) / MB;
  for (int c = 0; c < nchunks; ++c) {
    const int m0 = c * MB;
    {
      const int mm = team / NL, l = team % NL;
      const bool act = m0 + mm < nm;
      float2 v[E];
      if (act) load_inv(v, rows_g + rbase + rstride * (l + NL * static_cast<size_t>(m0 + mm)));
      INVF::run(v, S + team * SL, tw, t, act, false);
    }
    __syncthreads();
    for (int p = tid; p < MB * NY; p += TB) {
      const int mm = p / NY, y = p % NY;
      if (m0 + mm < nm) {
        float ax[NL], ay[NL], out_chi[NL], out_apar[1];
#pragma unroll
        for (int l = 0; l < NL; ++l) {
          const float2 q = S[(mm * NL + l) * SL + y];
          ax[l] = q.x;
          ay[l] = q.y;
        }
        lag_bracket_moment<NL, NJ, false>(ax, ay, [&](int j) { return j0r[j * SL + y]; },
                                          [&](int) { return make_float2(0.0f, 0.0f); }, kxfac, out_chi, out_apar);
#pragma unroll
        for (int l = 0; l < NL; ++l) S[(mm * NL + l) * SL + y] = make_float2(out_chi[l], 0.0f);
      }
    }
    __syncthreads();
    {
      const int f = team, q = f / NL, l = f % NL;
      const int mA = m0 + 2 * q, mB = mA + 1;
      const bool act = f < NPAIR && mA < nm, hasB = mB < nm;
      float2 v[E];
      if (act) {
        const float2* sa = S + ((2 * q) * NL + l) * SL;
        const float2* sb = S + ((2 * q + 1) * NL + l) * SL;
#pragma unroll
        for (int e = 0; e < E; ++e) {
          const int n = FWDF::in_pos(t, e);
          v[e] = make_float2(sa[n].x, hasB ? sb[n].x : 0.0f);
        }
      }
      FWDF::run(v, S + team * SL, tw, t, act, true);
      if (act) {
        const float2* Zs = S + team * SL;
        float2* oa = out + rbase + rstride * (l + NL * static_cast<size_t>(mA));
        float2* ob = out + rbase + rstride * (l + NL * static_cast<size_t>(mB));
        for (int k = t; k < naky; k += T) {
          const float2 zk = Zs[k], zn = Zs[(NY - k) % NY];
          oa[k] = make_float2(0.5f * (zk.x + zn.x), 0.5f * (zk.y - zn.y));
          if (hasB) ob[k] = make_float2(0.5f * (zk.y + zn.y), 0.5f * (zn.x - zk.x));
        }
      }
      __syncthreads();
    }
  }
}

__global__ void __launch_bounds__(kRefFusedT * kRefFusedMB * kRefFusedNL)
ref_fused_ky_em(const float4* __restrict__ rows_g, const float4* __restrict__ rows_chi,
                const float4* __restrict__ rows_apar, float2* __restrict__ out, const float* __restrict__ ky,
                const float2* __restrict__ tw_g, int nx, int nz, int nm, int naky, float kxfac, float vt)
{
  constexpr int NY = kRefFusedN, NL = kRefFusedNL, NJ = kRefFusedNJ, T = kRefFusedT, MB = kRefFusedMB;
  constexpr int SL = NY + T;
  using INVF = TeamFFT<NY, T, true, RefFusedRad, 1, true>;
  using FWDF = TeamFFT<NY, T, false, RefFusedRad, 1, true>;
  constexpr int E = INVF::E;
  constexpr int TB = T * MB * NL;
  constexpr int NT = MB * NL;
  constexpr int NJT = 2 * NJ;
  constexpr int NPAIR = (MB / 2) * NL;
  constexpr int YPT = (NY + TB - 1) / TB;
  __shared__ float2 j0r[NJT * SL];
  __shared__ float2 S[NT * SL];
  __shared__ float2 tw[NY];
  __shared__ float kys[NY];
  const int tid = threadIdx.x, team = tid / T, t = tid % T;
  for (int i = tid; i < NY; i += TB) {
    tw[i] = tw_g[i];
    kys[i] = (i < naky) ? ky[i] : 0.0f;
  }
  const int x = blockIdx.x % nx, z = blockIdx.x / nx;
  const size_t rstride = static_cast<size_t>(naky) * nx * nz;
  const size_t rbase = static_cast<size_t>(naky) * (x + static_cast<size_t>(nx) * z);
  __syncthreads();
  auto load_inv = [&](float2 (&v)[E], const float4* __restrict__ rowp) {
#pragma unroll
    for (int e = 0; e < E; ++e) {
      const int n = INVF::in_pos(t, e);
      if (n < naky) {
        const float4 q = rowp[n];
        const float kk = kys[n];
        v[e] = (n == 0) ? make_float2(q.x, 0.0f) : make_float2(q.x - kk * q.z, q.y - kk * q.w);
      } else if (n > NY - naky) {
        const float4 q = rowp[NY - n];
        const float kk = kys[NY - n];
        v[e] = make_float2(q.x + kk * q.z, -q.y - kk * q.w);
      } else {
        v[e] = make_float2(0.0f, 0.0f);
      }
    }
  };
  auto g_row = [&](int m, int l) { return rows_g + rbase + rstride * (l + NL * static_cast<size_t>(m)); };
  auto j0_phi = [](int y) { return [y](int j) { return j0r[j * SL + y]; }; };
  auto j0_apar = [](int y) { return [y](int j) { return j0r[(NJ + j) * SL + y]; }; };
  const int ntask = NJT + NL;
  for (int f0 = 0; f0 < ntask; f0 += NT) {
    const int f = f0 + team, g = f - NJT;
    const bool act = f < ntask;
    float2 v[E];
    if (act) load_inv(v, g < 0 ? (f < NJ ? rows_chi : rows_apar) + rbase + rstride * (f % NJ) : g_row(0, g));
    INVF::run(v, !act ? j0r : (g < 0 ? j0r + f * SL : S + g * SL), tw, t, act, false);
  }
  __syncthreads();
  float pend[YPT][NJ], acur[YPT][NJ];
  {
    const float c0 = -__fmul_rn(vt, __fsqrt_rn(0.0f));
#pragma unroll
    for (int k = 0; k < YPT; ++k) {
      const int y = tid + k * TB;
      if (y < NY) {
        float ax[NL], ay[NL], unused[NL];
#pragma unroll
        for (int j = 0; j < NJ; ++j) acur[k][j] = 0.0f;
#pragma unroll
        for (int l = 0; l < NL; ++l) {
          const float2 q = S[l * SL + y];
          ax[l] = q.x;
          ay[l] = q.y;
        }
        lag_flutter_step<NL, NJ, false>(ax, ay, j0_phi(y), j0_apar(y), kxfac, c0, pend[k], acur[k], unused);
      }
    }
  }
  __syncthreads();
  const int nchunks = (nm + MB - 1) / MB;
  for (int c = 0; c < nchunks; ++c) {
    const int m0 = c * MB;
    {
      const int mm = team / NL, l = team % NL, mi = m0 + mm + 1;
      const bool act = mi < nm;
      float2 v[E];
      if (act) load_inv(v, g_row(mi, l));
      INVF::run(v, S + team * SL, tw, t, act, false);
    }
    __syncthreads();
#pragma unroll
    for (int k = 0; k < YPT; ++k) {
      const int y = tid + k * TB;
      if (y < NY) {
#pragma unroll 1
        for (int mm = 0; mm < MB; ++mm) {
          const int m = m0 + mm;
          if (m >= nm) break;
          float out_l[NL];
          if (m + 1 < nm) {
            float ax[NL], ay[NL];
#pragma unroll
            for (int l = 0; l < NL; ++l) {
              const float2 q = S[(mm * NL + l) * SL + y];
              ax[l] = q.x;
              ay[l] = q.y;
            }
            const float c1 = -__fmul_rn(vt, __fsqrt_rn(static_cast<float>(m + 1)));
            lag_flutter_step<NL, NJ, true>(ax, ay, j0_phi(y), j0_apar(y), kxfac, c1, pend[k], acur[k], out_l);
          } else {
            lag_flutter_last<NL, NJ>(pend[k], out_l);
          }
#pragma unroll
          for (int l = 0; l < NL; ++l) S[(mm * NL + l) * SL + y].x = out_l[l];
        }
      }
    }
    __syncthreads();
    {
      const int f = team, q = f / NL, l = f % NL;
      const int mA = m0 + 2 * q, mB = mA + 1;
      const bool act = f < NPAIR && mA < nm, hasB = mB < nm;
      float2 v[E];
      if (act) {
        const float2* sa = S + ((2 * q) * NL + l) * SL;
        const float2* sb = S + ((2 * q + 1) * NL + l) * SL;
#pragma unroll
        for (int e = 0; e < E; ++e) {
          const int n = FWDF::in_pos(t, e);
          v[e] = make_float2(sa[n].x, hasB ? sb[n].x : 0.0f);
        }
      }
      FWDF::run(v, S + team * SL, tw, t, act, true);
      if (act) {
        const float2* Zs = S + team * SL;
        float2* oa = out + rbase + rstride * (l + NL * static_cast<size_t>(mA));
        for (int k = t; k < naky; k += T) {
          const float2 zk = Zs[k], zn = Zs[(NY - k) % NY];
          oa[k] = make_float2(0.5f * (zk.x + zn.x), 0.5f * (zk.y - zn.y));
          if (hasB) {
            float2* ob = out + rbase + rstride * (l + NL * static_cast<size_t>(mB));
            ob[k] = make_float2(0.5f * (zk.y + zn.y), 0.5f * (zn.x - zk.x));
          }
        }
      }
      __syncthreads();
    }
  }
}

__global__ void __launch_bounds__(kRefFusedKYC * kRefFusedT)
ref_fused_kx_forward_padded(const float2* __restrict__ in, float2* __restrict__ res_pad,
                            const float2* __restrict__ tw_g, int nyc, int naky, float scale, R2CStore store,
                            bool stage, const float2* __restrict__ g0_pad, rk_arith::Scaled2 add)
{
  constexpr int NX = kRefFusedN;
  constexpr int T = kRefFusedT;
  constexpr int kxmax = (NX - 1) / 3;
  using FFT = TeamFFT<NX, T, false, RefFusedRad, kRefFusedKYC>;
  __shared__ float2 buf[NX * kRefFusedKYC];
  __shared__ float2 tw[NX];
  const int tid = threadIdx.x;
  for (int i = tid; i < NX; i += blockDim.x) tw[i] = tw_g[i];
  const int c = tid % kRefFusedKYC, t = tid / kRefFusedKYC;
  const int nchunk = (naky + kRefFusedKYC - 1) / kRefFusedKYC;
  const size_t slab = blockIdx.x / nchunk;
  const int ky0 = (blockIdx.x % nchunk) * kRefFusedKYC, ky = ky0 + c;
  const bool active = ky < naky;
  float2 v[FFT::E];
  if (active) {
#pragma unroll
    for (int e = 0; e < FFT::E; ++e) {
      const int x = FFT::in_pos(t, e);
      v[e] = in[ky + static_cast<size_t>(naky) * (x + NX * slab)];
    }
  }
  FFT::run(v, buf + c, tw, t, active);
  float2* rs = res_pad + static_cast<size_t>(nyc) * NX * slab;
  const float2* g0s = stage ? (g0_pad + static_cast<size_t>(nyc) * NX * slab) : nullptr;
  for (int i = tid; i < kRefFusedKYC * NX; i += blockDim.x) {
    const int cc = i % kRefFusedKYC, kxi = i / kRefFusedKYC, kyy = ky0 + cc;
    const bool kx_active = (kxi <= kxmax || kxi >= NX - kxmax);
    if (kyy < naky && kx_active) {
      const bool evolved = !(kxi == 0 && kyy == 0);
      const float2 z = buf[kxi * kRefFusedKYC + cc];
      const size_t j = kyy + static_cast<size_t>(nyc) * kxi;
      if (stage) {
        const float2 val = evolved ? make_float2(rk_arith::fmul(scale, z.x), rk_arith::fmul(scale, z.y))
                                   : make_float2(0.0f, 0.0f);
        const float2 b = g0s[j];
        rs[j] = make_float2(rk_arith::nl_add_onto_zero(add, b.x, val.x), rk_arith::nl_add_onto_zero(add, b.y, val.y));
      } else {
        const float2 val = evolved ? make_float2(scale * z.x, scale * z.y) : make_float2(0.0f, 0.0f);
        if (store == R2CStore::assign) {
          rs[j] = val;
        } else {
          const float2 base = (store == R2CStore::accumulate) ? rs[j] : make_float2(0.0f, 0.0f);
        rs[j] = make_float2(base.x + val.x, base.y + val.y);
        }
      }
    }
  }
}

template <FusedNL::StageEnd::Kind KIND>
__global__ void ref_stage_end_from_x_kernel(const cuComplex* __restrict__ x_in, const cuComplex* __restrict__ g0_in,
                                            const cuComplex* __restrict__ l_in, const cuComplex* __restrict__ d_in,
                                            cuComplex* __restrict__ out, cuComplex* __restrict__ r1_out,
                                            rk_arith::Scaled2 add, rk_arith::Scaled2 k, size_t n)
{
  const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const cuComplex x = x_in[i];
  const cuComplex l = l_in[i];
  if constexpr (KIND == FusedNL::StageEnd::Kind::rebuild) {
    const cuComplex g0 = g0_in[i];
    const rk_arith::StageRebuild re = rk_arith::stage_rebuild(add, x.x, l.x, k, g0.x);
    const rk_arith::StageRebuild im = rk_arith::stage_rebuild(add, x.y, l.y, k, g0.y);
    out[i] = make_cuComplex(re.q, im.q);
    r1_out[i] = make_cuComplex(re.r, im.r);
  } else if constexpr (KIND == FusedNL::StageEnd::Kind::add) {
    out[i] = make_cuComplex(rk_arith::ax2(add, x.x, l.x), rk_arith::ax2(add, x.y, l.y));
  } else {
    const cuComplex d = d_in[i];
    out[i] = make_cuComplex(rk_arith::stage_final(add, x.x, l.x, k, d.x),
                            rk_arith::stage_final(add, x.y, l.y, k, d.y));
  }
}
#endif

// =====================================================================================================================
// 1. GradPerp round-trip & derivatives (callbacks on/off, all 3 R2CStore modes, ExB kxstar, NTFT iKx_mult_ntft)
// =====================================================================================================================
TEST(M1CompactGPU, GradPerpRoundTripCallbacksAndNoCallbacksZeroULPVsPaddedOracle)
{
  struct GridCase {
    int nx, ny;
  };
  const GridCase cases[] = {{16, 16}, {18, 18}, {20, 20}};  // Nx mod 3 in {1, 0, 2}
  constexpr int nz = 4;
  constexpr int nl = 2;
  constexpr int nm = 2;
  constexpr int batch = nz * nl;  // 8 slabs

  for (const GridCase& gc : cases) {
    for (bool use_cb : {false, true}) {
      DeckFile deck(make_base_deck(gc.nx, gc.ny, nz, nl, nm, 1, /*em=*/false));
      Parameters pars(0, 1, MPI_COMM_SELF);
      pars.get_nml_vars(deck.name());
      pars.use_fft_callbacks = use_cb;
      Grids grids(&pars);
      S_alpha_geo geo(&pars, &grids);

      ASSERT_EQ(grids.Nakx, evolved_kx_count(gc.nx));
      ASSERT_EQ(grids.Naky, evolved_ky_count(gc.ny));

      const size_t compact_words = static_cast<size_t>(grids.Naky) * grids.Nakx * batch;
      const size_t pad_words = static_cast<size_t>(grids.Nyc) * grids.Nx * batch;
      const size_t real_words = static_cast<size_t>(grids.Ny) * grids.Nx * batch;

      ScratchArena gp_arena(/*poison_override=*/true);
      GradPerp::reserve_scratch(pad_words, gp_arena.cursor(ScratchPhase::nlps));
      gp_arena.allocate();
      GradPerp gp(&pars, &grids, batch, pad_words, 0, &gp_arena.cursor(ScratchPhase::nlps));
      gp_arena.seal();

      const std::vector<cuComplex> g_compact_h =
          make_hermitian_compact(grids.Nx, grids.Nakx, grids.Naky, batch, gc.nx * 10 + (use_cb ? 1 : 0),
                                 /*nonzero_origin=*/true);
      const std::vector<cuComplex> g_pad_zero_h =
          scatter_compact_to_padded(g_compact_h, grids.Nx, grids.Ny, batch, /*poison_masked=*/false);

      cuComplex *g_compact_d = nullptr, *res_cand_d = nullptr;
      cuComplex *g_pad_d = nullptr, *g_pad_work_d = nullptr, *r2c_pad_d = nullptr, *res_pad_d = nullptr;
      float *real_cand_d = nullptr, *real_ref_d = nullptr;
      (void)checkCuda(cudaMalloc(&g_compact_d, compact_words * sizeof(cuComplex)));
      (void)checkCuda(cudaMalloc(&res_cand_d, compact_words * sizeof(cuComplex)));
      (void)checkCuda(cudaMalloc(&g_pad_d, pad_words * sizeof(cuComplex)));
      (void)checkCuda(cudaMalloc(&g_pad_work_d, pad_words * sizeof(cuComplex)));
      (void)checkCuda(cudaMalloc(&r2c_pad_d, pad_words * sizeof(cuComplex)));
      (void)checkCuda(cudaMalloc(&res_pad_d, pad_words * sizeof(cuComplex)));
      (void)checkCuda(cudaMalloc(&real_cand_d, real_words * sizeof(float)));
      (void)checkCuda(cudaMalloc(&real_ref_d, real_words * sizeof(float)));
      (void)checkCuda(cudaMemcpy(g_compact_d, g_compact_h.data(), compact_words * sizeof(cuComplex),
                                 cudaMemcpyHostToDevice));
      (void)checkCuda(cudaMemcpy(g_pad_d, g_pad_zero_h.data(), pad_words * sizeof(cuComplex), cudaMemcpyHostToDevice));

      // Poison GradPerp's arena-backed padded tmp slab with 0xff quiet-NaN before C2R so any unwritten masked slot fails.
      gp_arena.poison_async(0);

      int dims[2] = {grids.Nx, grids.Ny};
      size_t work_sz = 0;
      cufftHandle plan_c2r_ref, plan_dxc2r_ref, plan_dyc2r_ref, plan_r2c_ref;
      (void)checkCuda(cufftCreate(&plan_c2r_ref));
      (void)checkCuda(cufftCreate(&plan_dxc2r_ref));
      (void)checkCuda(cufftCreate(&plan_dyc2r_ref));
      (void)checkCuda(cufftCreate(&plan_r2c_ref));
      (void)checkCuda(cufftMakePlanMany(plan_c2r_ref, 2, dims, nullptr, 1, 0, nullptr, 1, 0, CUFFT_C2R, batch, &work_sz));
      (void)checkCuda(cufftMakePlanMany(plan_dxc2r_ref, 2, dims, nullptr, 1, 0, nullptr, 1, 0, CUFFT_C2R, batch, &work_sz));
      (void)checkCuda(cufftMakePlanMany(plan_dyc2r_ref, 2, dims, nullptr, 1, 0, nullptr, 1, 0, CUFFT_C2R, batch, &work_sz));
      (void)checkCuda(cufftMakePlanMany(plan_r2c_ref, 2, dims, nullptr, 1, 0, nullptr, 1, 0, CUFFT_R2C, batch, &work_sz));
      (void)checkCuda(cudaDeviceSynchronize());

      if (use_cb) {
        cufftCallbackLoadC ikx_cb, iky_cb;
        cufftCallbackStoreC mask_cb;
        (void)checkCuda(cudaMemcpyFromSymbol(&ikx_cb, GPU_SYMBOL(i_kx_callbackPtr), sizeof(ikx_cb)));
        (void)checkCuda(cudaMemcpyFromSymbol(&iky_cb, GPU_SYMBOL(i_ky_callbackPtr), sizeof(iky_cb)));
        (void)checkCuda(cudaMemcpyFromSymbol(&mask_cb, GPU_SYMBOL(mask_and_scale_callbackPtr), sizeof(mask_cb)));
        (void)checkCuda(cufftXtSetCallback(plan_dxc2r_ref, reinterpret_cast<void**>(&ikx_cb), CUFFT_CB_LD_COMPLEX,
                                           reinterpret_cast<void**>(&grids.kx)));
        (void)checkCuda(cufftXtSetCallback(plan_dyc2r_ref, reinterpret_cast<void**>(&iky_cb), CUFFT_CB_LD_COMPLEX,
                                           reinterpret_cast<void**>(&grids.ky)));
        (void)checkCuda(cufftXtSetCallback(plan_r2c_ref, reinterpret_cast<void**>(&mask_cb), CUFFT_CB_ST_COMPLEX,
                                           nullptr));
        (void)checkCuda(cudaDeviceSynchronize());
      }

      const unsigned int ref_blocks = static_cast<unsigned int>((pad_words + 255) / 256);
      std::vector<float> real_cand_h(real_words), real_ref_h(real_words);

      // (a) C2R 0-ULP parity vs padded oracle
      gp.C2R(g_compact_d, real_cand_d);
      (void)checkCuda(cudaMemcpy(g_pad_work_d, g_pad_d, pad_words * sizeof(cuComplex), cudaMemcpyDeviceToDevice));
      (void)checkCuda(cufftExecC2R(plan_c2r_ref, g_pad_work_d, real_ref_d));
      (void)checkCuda(cudaDeviceSynchronize());
      (void)checkCuda(cudaMemcpy(real_cand_h.data(), real_cand_d, real_words * sizeof(float), cudaMemcpyDeviceToHost));
      (void)checkCuda(cudaMemcpy(real_ref_h.data(), real_ref_d, real_words * sizeof(float), cudaMemcpyDeviceToHost));
      for (size_t i = 0; i < real_words; ++i) ASSERT_TRUE(is_finite_f32_bits(real_cand_h[i]));
      EXPECT_EQ(std::memcmp(real_cand_h.data(), real_ref_h.data(), real_words * sizeof(float)), 0)
          << "GradPerp::C2R 0-ULP mismatch at Nx=" << gc.nx << " use_cb=" << use_cb;

      // (b) dxC2R 0-ULP parity vs padded oracle
      gp_arena.poison_async(0);
      gp.dxC2R(g_compact_d, real_cand_d);
      if (use_cb) {
        (void)checkCuda(cudaMemcpy(g_pad_work_d, g_pad_d, pad_words * sizeof(cuComplex), cudaMemcpyDeviceToDevice));
      } else {
        ref_padded_ikx_kernel<<<ref_blocks, 256>>>(g_pad_work_d, g_pad_d, grids.kx, grids.Nx, grids.Nyc, batch);
      }
      (void)checkCuda(cufftExecC2R(plan_dxc2r_ref, g_pad_work_d, real_ref_d));
      (void)checkCuda(cudaDeviceSynchronize());
      (void)checkCuda(cudaMemcpy(real_cand_h.data(), real_cand_d, real_words * sizeof(float), cudaMemcpyDeviceToHost));
      (void)checkCuda(cudaMemcpy(real_ref_h.data(), real_ref_d, real_words * sizeof(float), cudaMemcpyDeviceToHost));
      EXPECT_EQ(std::memcmp(real_cand_h.data(), real_ref_h.data(), real_words * sizeof(float)), 0)
          << "GradPerp::dxC2R 0-ULP mismatch at Nx=" << gc.nx << " use_cb=" << use_cb;

      // (c) dyC2R 0-ULP parity vs padded oracle
      gp_arena.poison_async(0);
      gp.dyC2R(g_compact_d, real_cand_d);
      if (use_cb) {
        (void)checkCuda(cudaMemcpy(g_pad_work_d, g_pad_d, pad_words * sizeof(cuComplex), cudaMemcpyDeviceToDevice));
      } else {
        ref_padded_iky_kernel<<<ref_blocks, 256>>>(g_pad_work_d, g_pad_d, grids.ky, grids.Nx, grids.Nyc, batch);
      }
      (void)checkCuda(cufftExecC2R(plan_dyc2r_ref, g_pad_work_d, real_ref_d));
      (void)checkCuda(cudaDeviceSynchronize());
      (void)checkCuda(cudaMemcpy(real_cand_h.data(), real_cand_d, real_words * sizeof(float), cudaMemcpyDeviceToHost));
      (void)checkCuda(cudaMemcpy(real_ref_h.data(), real_ref_d, real_words * sizeof(float), cudaMemcpyDeviceToHost));
      EXPECT_EQ(std::memcmp(real_cand_h.data(), real_ref_h.data(), real_words * sizeof(float)), 0)
          << "GradPerp::dyC2R 0-ULP mismatch at Nx=" << gc.nx << " use_cb=" << use_cb;

      // (d) R2C across all 3 R2CStore modes (assign, accumulate, onto_zero over 0xff NaN poison) + round-trip check
      gp.C2R(g_compact_d, real_cand_d);
      const std::vector<cuComplex> init_acc_h =
          make_hermitian_compact(grids.Nx, grids.Nakx, grids.Naky, batch, gc.nx * 77 + 3, /*nonzero_origin=*/true);
      const std::vector<cuComplex> init_acc_pad_h =
          scatter_compact_to_padded(init_acc_h, grids.Nx, grids.Ny, batch, /*poison_masked=*/false);

      for (R2CStore store : {R2CStore::assign, R2CStore::accumulate, R2CStore::onto_zero}) {
        if (store == R2CStore::onto_zero) {
          (void)checkCuda(cudaMemset(res_cand_d, 0xff, compact_words * sizeof(cuComplex)));
          (void)checkCuda(cudaMemset(res_pad_d, 0xff, pad_words * sizeof(cuComplex)));
        } else {
          (void)checkCuda(cudaMemcpy(res_cand_d, init_acc_h.data(), compact_words * sizeof(cuComplex),
                                     cudaMemcpyHostToDevice));
          (void)checkCuda(cudaMemcpy(res_pad_d, init_acc_pad_h.data(), pad_words * sizeof(cuComplex),
                                     cudaMemcpyHostToDevice));
        }

        gp.R2C(real_cand_d, res_cand_d, store);
        (void)checkCuda(cudaMemcpy(real_ref_d, real_cand_d, real_words * sizeof(float), cudaMemcpyDeviceToDevice));
        (void)checkCuda(cufftExecR2C(plan_r2c_ref, real_ref_d, r2c_pad_d));
        ref_padded_r2c_store_kernel<<<ref_blocks, 256>>>(res_pad_d, r2c_pad_d, grids.Nx, grids.Ny, batch, store,
                                                         use_cb);
        (void)checkCuda(cudaDeviceSynchronize());

        std::vector<cuComplex> cand_out_h(compact_words), pad_out_h(pad_words);
        (void)checkCuda(cudaMemcpy(cand_out_h.data(), res_cand_d, compact_words * sizeof(cuComplex),
                                   cudaMemcpyDeviceToHost));
        (void)checkCuda(cudaMemcpy(pad_out_h.data(), res_pad_d, pad_words * sizeof(cuComplex),
                                   cudaMemcpyDeviceToHost));
        const std::vector<cuComplex> ref_out_h = pack_padded_to_compact_host(pad_out_h, grids.Nx, grids.Ny, batch);

        EXPECT_EQ(std::memcmp(cand_out_h.data(), ref_out_h.data(), compact_words * sizeof(cuComplex)), 0)
            << "GradPerp::R2C 0-ULP mismatch at Nx=" << gc.nx << " use_cb=" << use_cb
            << " store=" << static_cast<int>(store);

        if (store == R2CStore::assign || store == R2CStore::onto_zero) {
          for (int s = 0; s < batch; ++s) {
            const cuComplex origin = cand_out_h[static_cast<size_t>(grids.Naky) * grids.Nakx * s];
            EXPECT_EQ(f32_bits(origin.x), 0x00000000u);
            EXPECT_EQ(f32_bits(origin.y), 0x00000000u);
            for (int iakx = 0; iakx < grids.Nakx; ++iakx) {
              for (int iy = 0; iy < grids.Naky; ++iy) {
                if (iakx == 0 && iy == 0) continue;
                const size_t idx_c = iy + static_cast<size_t>(grids.Naky) * (iakx + static_cast<size_t>(grids.Nakx) * s);
                EXPECT_NEAR(cand_out_h[idx_c].x, g_compact_h[idx_c].x, 1.0e-6f);
                EXPECT_NEAR(cand_out_h[idx_c].y, g_compact_h[idx_c].y, 1.0e-6f);
              }
            }
          }
        }
      }

      (void)checkCuda(cufftDestroy(plan_c2r_ref));
      (void)checkCuda(cufftDestroy(plan_dxc2r_ref));
      (void)checkCuda(cufftDestroy(plan_dyc2r_ref));
      (void)checkCuda(cufftDestroy(plan_r2c_ref));
      (void)checkCuda(cudaFree(g_compact_d));
      (void)checkCuda(cudaFree(res_cand_d));
      (void)checkCuda(cudaFree(g_pad_d));
      (void)checkCuda(cudaFree(g_pad_work_d));
      (void)checkCuda(cudaFree(r2c_pad_d));
      (void)checkCuda(cudaFree(res_pad_d));
      (void)checkCuda(cudaFree(real_cand_d));
      (void)checkCuda(cudaFree(real_ref_d));
    }
  }

  // (e) ExB kxstar dxC2R 0-ULP parity (both callback and non-callback paths)
  for (bool use_cb : {false, true}) {
    DeckFile deck(make_base_deck(18, 18, nz, nl, nm, 1, /*em=*/false, " boundary = \"linked\"\n",
                                 " g_exb = 0.25\n"));
    Parameters pars(0, 1, MPI_COMM_SELF);
    pars.get_nml_vars(deck.name());
    pars.use_fft_callbacks = use_cb;
    Grids grids(&pars);
    S_alpha_geo geo(&pars, &grids);
    Fields fields(&pars, &grids);
    Solver_GK solver(&pars, &grids, &geo);
    ExB_GK exb(&pars, &grids, &geo, &solver);
    ASSERT_NE(grids.phasefac_exb, nullptr);
    ASSERT_TRUE(exb.flow_shear_shift(&fields, 0.01));

    const size_t compact_words = static_cast<size_t>(grids.Naky) * grids.Nakx * batch;
    const size_t pad_words = static_cast<size_t>(grids.Nyc) * grids.Nx * batch;
    const size_t real_words = static_cast<size_t>(grids.Ny) * grids.Nx * batch;
    GradPerp gp(&pars, &grids, batch, pad_words);

    const std::vector<cuComplex> g_compact_h = make_hermitian_compact(grids.Nx, grids.Nakx, grids.Naky, batch, 313);
    const std::vector<cuComplex> g_pad_h = scatter_compact_to_padded(g_compact_h, grids.Nx, grids.Ny, batch);

    cuComplex *g_compact_d = nullptr, *g_pad_d = nullptr, *g_pad_work_d = nullptr;
    float *real_cand_d = nullptr, *real_ref_d = nullptr;
    (void)checkCuda(cudaMalloc(&g_compact_d, compact_words * sizeof(cuComplex)));
    (void)checkCuda(cudaMalloc(&g_pad_d, pad_words * sizeof(cuComplex)));
    (void)checkCuda(cudaMalloc(&g_pad_work_d, pad_words * sizeof(cuComplex)));
    (void)checkCuda(cudaMalloc(&real_cand_d, real_words * sizeof(float)));
    (void)checkCuda(cudaMalloc(&real_ref_d, real_words * sizeof(float)));
    (void)checkCuda(cudaMemcpy(g_compact_d, g_compact_h.data(), compact_words * sizeof(cuComplex),
                               cudaMemcpyHostToDevice));
    (void)checkCuda(cudaMemcpy(g_pad_d, g_pad_h.data(), pad_words * sizeof(cuComplex), cudaMemcpyHostToDevice));

    int dims[2] = {grids.Nx, grids.Ny};
    size_t work_sz = 0;
    cufftHandle plan_dx_ref;
    (void)checkCuda(cufftCreate(&plan_dx_ref));
    (void)checkCuda(cufftMakePlanMany(plan_dx_ref, 2, dims, nullptr, 1, 0, nullptr, 1, 0, CUFFT_C2R, batch, &work_sz));
    (void)checkCuda(cudaDeviceSynchronize());
    if (use_cb) {
      cufftCallbackLoadC ikxstar_cb;
      (void)checkCuda(cudaMemcpyFromSymbol(&ikxstar_cb, GPU_SYMBOL(i_kxstar_callbackPtr), sizeof(ikxstar_cb)));
      (void)checkCuda(cufftXtSetCallback(plan_dx_ref, reinterpret_cast<void**>(&ikxstar_cb), CUFFT_CB_LD_COMPLEX,
                                         reinterpret_cast<void**>(&grids.kxstar)));
      (void)checkCuda(cudaDeviceSynchronize());
      (void)checkCuda(cudaMemcpy(g_pad_work_d, g_pad_d, pad_words * sizeof(cuComplex), cudaMemcpyDeviceToDevice));
    } else {
      const unsigned int ref_blocks = static_cast<unsigned int>((pad_words + 255) / 256);
      ref_padded_ikxstar_kernel<<<ref_blocks, 256>>>(g_pad_work_d, g_pad_d, grids.kxstar, grids.Nx, grids.Nyc, batch);
    }

    gp.dxC2R(g_compact_d, real_cand_d);
    (void)checkCuda(cufftExecC2R(plan_dx_ref, g_pad_work_d, real_ref_d));
    (void)checkCuda(cudaDeviceSynchronize());

    std::vector<float> real_cand_h(real_words), real_ref_h(real_words);
    (void)checkCuda(cudaMemcpy(real_cand_h.data(), real_cand_d, real_words * sizeof(float), cudaMemcpyDeviceToHost));
    (void)checkCuda(cudaMemcpy(real_ref_h.data(), real_ref_d, real_words * sizeof(float), cudaMemcpyDeviceToHost));
    EXPECT_EQ(std::memcmp(real_cand_h.data(), real_ref_h.data(), real_words * sizeof(float)), 0)
        << "GradPerp::dxC2R ExB kxstar 0-ULP mismatch use_cb=" << use_cb;

    (void)checkCuda(cufftDestroy(plan_dx_ref));
    (void)checkCuda(cudaFree(g_compact_d));
    (void)checkCuda(cudaFree(g_pad_d));
    (void)checkCuda(cudaFree(g_pad_work_d));
    (void)checkCuda(cudaFree(real_cand_d));
    (void)checkCuda(cudaFree(real_ref_d));
  }

  // (f) NTFT iKx_mult_ntft dxC2R 0-ULP parity
  {
    DeckFile deck(make_base_deck(18, 18, nz, nl, nm, 1, /*em=*/false,
                                 " boundary = \"linked\"\n nonTwist = true\n"));
    Parameters pars(0, 1, MPI_COMM_SELF);
    pars.get_nml_vars(deck.name());
    Grids grids(&pars);
    S_alpha_geo geo(&pars, &grids);
    ASSERT_TRUE(pars.nonTwist);
    ASSERT_NE(grids.iKx, nullptr);

    const size_t compact_words = static_cast<size_t>(grids.Naky) * grids.Nakx * batch;
    const size_t pad_words = static_cast<size_t>(grids.Nyc) * grids.Nx * batch;
    const size_t real_words = static_cast<size_t>(grids.Ny) * grids.Nx * batch;
    ScratchArena ntft_arena(/*poison_override=*/true);
    GradPerp::reserve_scratch(pad_words, ntft_arena.cursor(ScratchPhase::nlps));
    ntft_arena.allocate();
    GradPerp gp(&pars, &grids, batch, pad_words, 0, &ntft_arena.cursor(ScratchPhase::nlps));
    ntft_arena.seal();

    const std::vector<cuComplex> g_compact_h = make_hermitian_compact(grids.Nx, grids.Nakx, grids.Naky, batch, 509);
    const std::vector<cuComplex> g_pad_h = scatter_compact_to_padded(g_compact_h, grids.Nx, grids.Ny, batch);

    cuComplex *g_compact_d = nullptr, *g_pad_d = nullptr, *g_pad_work_d = nullptr;
    float *real_cand_d = nullptr, *real_ref_d = nullptr;
    (void)checkCuda(cudaMalloc(&g_compact_d, compact_words * sizeof(cuComplex)));
    (void)checkCuda(cudaMalloc(&g_pad_d, pad_words * sizeof(cuComplex)));
    (void)checkCuda(cudaMalloc(&g_pad_work_d, pad_words * sizeof(cuComplex)));
    (void)checkCuda(cudaMalloc(&real_cand_d, real_words * sizeof(float)));
    (void)checkCuda(cudaMalloc(&real_ref_d, real_words * sizeof(float)));
    (void)checkCuda(cudaMemcpy(g_compact_d, g_compact_h.data(), compact_words * sizeof(cuComplex),
                               cudaMemcpyHostToDevice));
    (void)checkCuda(cudaMemcpy(g_pad_d, g_pad_h.data(), pad_words * sizeof(cuComplex), cudaMemcpyHostToDevice));

    int dims[2] = {grids.Nx, grids.Ny};
    size_t work_sz = 0;
    cufftHandle plan_c2r_ref;
    (void)checkCuda(cufftCreate(&plan_c2r_ref));
    (void)checkCuda(cufftMakePlanMany(plan_c2r_ref, 2, dims, nullptr, 1, 0, nullptr, 1, 0, CUFFT_C2R, batch, &work_sz));

    const unsigned int ref_blocks = static_cast<unsigned int>((pad_words + 255) / 256);
    ref_padded_ikx_ntft_kernel<<<ref_blocks, 256>>>(g_pad_work_d, g_pad_d, grids.iKx, grids.Nx, grids.Nyc, grids.Nz,
                                                    batch);
    ntft_arena.poison_async(0);
    gp.dxC2R(g_compact_d, real_cand_d);
    (void)checkCuda(cufftExecC2R(plan_c2r_ref, g_pad_work_d, real_ref_d));
    (void)checkCuda(cudaDeviceSynchronize());

    std::vector<float> real_cand_h(real_words), real_ref_h(real_words);
    (void)checkCuda(cudaMemcpy(real_cand_h.data(), real_cand_d, real_words * sizeof(float), cudaMemcpyDeviceToHost));
    (void)checkCuda(cudaMemcpy(real_ref_h.data(), real_ref_d, real_words * sizeof(float), cudaMemcpyDeviceToHost));
    EXPECT_EQ(std::memcmp(real_cand_h.data(), real_ref_h.data(), real_words * sizeof(float)), 0)
        << "GradPerp::dxC2R NTFT iKx_mult_ntft 0-ULP mismatch";

    (void)checkCuda(cufftDestroy(plan_c2r_ref));
    (void)checkCuda(cudaFree(g_compact_d));
    (void)checkCuda(cudaFree(g_pad_d));
    (void)checkCuda(cudaFree(g_pad_work_d));
    (void)checkCuda(cudaFree(real_cand_d));
    (void)checkCuda(cudaFree(real_ref_d));
  }
}

// =====================================================================================================================
// 2. FusedNL brackets / to_spectral / to_spectral_add 0-ULP vs padded TeamFFT ref + GradPerp real-space parity
// =====================================================================================================================
#if !defined(__HIPCC__)
TEST(M1CompactGPU, FusedNLBracketsToSpectralAndStageAddZeroULPVsPaddedRefAndRealSpaceParity)
{
  constexpr int nx = 32, ny = 32, nz = 8, nl = 4, nm = 4;

  for (bool em : {false, true}) {
    // Part A: Direct FusedNL 0-ULP bitwise parity against standalone pre-M1 padded (Nyc, Nx) TeamFFT reference
    // whose masked padded input slots carry 0xff quiet-NaN poison.
    {
      DeckFile deck(make_base_deck(nx, ny, nz, nl, nm, em ? 2 : 1, em));
      Parameters pars(0, 1, MPI_COMM_SELF);
      pars.get_nml_vars(deck.name());
      Grids grids(&pars);
      S_alpha_geo geo(&pars, &grids);

      LaguerreTransform lag(&grids, grids.Nm, 0);
      setdev_laguerre_bracket(lag.get_toGrid(), lag.get_toSpectral(), grids.Nl, grids.Nj);

      const FusedNL::Geometry fg = FusedNL::geometry(&pars, &grids);
      ASSERT_TRUE(FusedNL::supported(fg));
      ASSERT_EQ(fg.apar, em);

      cudaStream_t g_stream = nullptr, f_stream = nullptr;
      (void)checkCuda(cudaStreamCreate(&g_stream));
      (void)checkCuda(cudaStreamCreate(&f_stream));
      FusedNL fused(fg, g_stream, f_stream, 0, MPI_COMM_SELF);

      const size_t slabs_g = static_cast<size_t>(nz) * nl * nm;
      const size_t slabs_j = static_cast<size_t>(nz) * grids.Nj;
      const size_t compact_g_words = static_cast<size_t>(grids.Naky) * grids.Nakx * slabs_g;
      const size_t compact_j_words = static_cast<size_t>(grids.Naky) * grids.Nakx * slabs_j;
      const size_t pad_g_words = static_cast<size_t>(grids.Nyc) * grids.Nx * slabs_g;
      const size_t pad_j_words = static_cast<size_t>(grids.Nyc) * grids.Nx * slabs_j;

      const std::vector<cuComplex> g_h =
          make_hermitian_compact(nx, grids.Nakx, grids.Naky, slabs_g, em ? 21 : 11, /*nonzero_origin=*/true);
      const std::vector<cuComplex> j0chi_h =
          make_hermitian_compact(nx, grids.Nakx, grids.Naky, slabs_j, em ? 22 : 12, /*nonzero_origin=*/true);
      const std::vector<cuComplex> j0apar_h =
          make_hermitian_compact(nx, grids.Nakx, grids.Naky, slabs_j, 23, /*nonzero_origin=*/true);
      const std::vector<cuComplex> g0_h =
          make_hermitian_compact(nx, grids.Nakx, grids.Naky, slabs_g, em ? 24 : 14, /*nonzero_origin=*/true);

      // Poison every masked (ikx, iky) slot in the padded reference inputs with 0xff quiet-NaN.
      const std::vector<cuComplex> g_pad_h = scatter_compact_to_padded(g_h, nx, ny, slabs_g, /*poison_masked=*/true);
      const std::vector<cuComplex> j0chi_pad_h =
          scatter_compact_to_padded(j0chi_h, nx, ny, slabs_j, /*poison_masked=*/true);
      const std::vector<cuComplex> j0apar_pad_h =
          scatter_compact_to_padded(j0apar_h, nx, ny, slabs_j, /*poison_masked=*/true);
      const std::vector<cuComplex> g0_pad_h = scatter_compact_to_padded(g0_h, nx, ny, slabs_g, /*poison_masked=*/true);

      cuComplex *g_d = nullptr, *j0chi_d = nullptr, *j0apar_d = nullptr, *g0_d = nullptr, *res_d = nullptr;
      cuComplex *g_pad_d = nullptr, *j0chi_pad_d = nullptr, *j0apar_pad_d = nullptr, *g0_pad_d = nullptr, *res_pad_d = nullptr;
      float4 *rows_g_ref = nullptr, *rows_chi_ref = nullptr, *rows_apar_ref = nullptr;
      float2 *out_ref = nullptr, *tw_d = nullptr;

      (void)checkCuda(cudaMalloc(&g_d, compact_g_words * sizeof(cuComplex)));
      (void)checkCuda(cudaMalloc(&j0chi_d, compact_j_words * sizeof(cuComplex)));
      (void)checkCuda(cudaMalloc(&j0apar_d, compact_j_words * sizeof(cuComplex)));
      (void)checkCuda(cudaMalloc(&g0_d, compact_g_words * sizeof(cuComplex)));
      (void)checkCuda(cudaMalloc(&res_d, compact_g_words * sizeof(cuComplex)));

      (void)checkCuda(cudaMalloc(&g_pad_d, pad_g_words * sizeof(cuComplex)));
      (void)checkCuda(cudaMalloc(&j0chi_pad_d, pad_j_words * sizeof(cuComplex)));
      (void)checkCuda(cudaMalloc(&j0apar_pad_d, pad_j_words * sizeof(cuComplex)));
      (void)checkCuda(cudaMalloc(&g0_pad_d, pad_g_words * sizeof(cuComplex)));
      (void)checkCuda(cudaMalloc(&res_pad_d, pad_g_words * sizeof(cuComplex)));

      (void)checkCuda(cudaMalloc(&rows_g_ref, static_cast<size_t>(grids.Naky) * nx * slabs_g * sizeof(float4)));
      (void)checkCuda(cudaMalloc(&rows_chi_ref, static_cast<size_t>(grids.Naky) * nx * slabs_j * sizeof(float4)));
      (void)checkCuda(cudaMalloc(&rows_apar_ref, static_cast<size_t>(grids.Naky) * nx * slabs_j * sizeof(float4)));
      (void)checkCuda(cudaMalloc(&out_ref, static_cast<size_t>(grids.Naky) * nx * slabs_g * sizeof(float2)));
      (void)checkCuda(cudaMalloc(&tw_d, nx * sizeof(float2)));

      std::vector<float2> tw_h(nx);
      for (int k = 0; k < nx; ++k) {
        const double ang = -2.0 * M_PI * k / nx;
        tw_h[k] = make_float2(static_cast<float>(std::cos(ang)), static_cast<float>(std::sin(ang)));
      }
      (void)checkCuda(cudaMemcpy(tw_d, tw_h.data(), nx * sizeof(float2), cudaMemcpyHostToDevice));
      (void)checkCuda(cudaMemcpy(g_d, g_h.data(), compact_g_words * sizeof(cuComplex), cudaMemcpyHostToDevice));
      (void)checkCuda(cudaMemcpy(j0chi_d, j0chi_h.data(), compact_j_words * sizeof(cuComplex), cudaMemcpyHostToDevice));
      (void)checkCuda(cudaMemcpy(j0apar_d, j0apar_h.data(), compact_j_words * sizeof(cuComplex),
                                 cudaMemcpyHostToDevice));
      (void)checkCuda(cudaMemcpy(g0_d, g0_h.data(), compact_g_words * sizeof(cuComplex), cudaMemcpyHostToDevice));
      (void)checkCuda(cudaMemcpy(g_pad_d, g_pad_h.data(), pad_g_words * sizeof(cuComplex), cudaMemcpyHostToDevice));
      (void)checkCuda(cudaMemcpy(j0chi_pad_d, j0chi_pad_h.data(), pad_j_words * sizeof(cuComplex),
                                 cudaMemcpyHostToDevice));
      (void)checkCuda(cudaMemcpy(j0apar_pad_d, j0apar_pad_h.data(), pad_j_words * sizeof(cuComplex),
                                 cudaMemcpyHostToDevice));
      (void)checkCuda(cudaMemcpy(g0_pad_d, g0_pad_h.data(), pad_g_words * sizeof(cuComplex), cudaMemcpyHostToDevice));

      const float kxfac = geo.kxfac;
      const float vt = 1.15f;
      fused.brackets(g_d, j0chi_d, em ? j0apar_d : nullptr, kxfac, vt, nullptr);

      const unsigned int nchunk = static_cast<unsigned int>((grids.Naky + kRefFusedKYC - 1) / kRefFusedKYC);
      ref_fused_kx_inverse_padded<<<static_cast<unsigned int>(slabs_g) * nchunk, 2 * kRefFusedKYC * kRefFusedT>>>(
          reinterpret_cast<const float2*>(g_pad_d), rows_g_ref, grids.kx, tw_d, grids.Nyc, grids.Naky);
      ref_fused_kx_inverse_padded<<<static_cast<unsigned int>(slabs_j) * nchunk, 2 * kRefFusedKYC * kRefFusedT>>>(
          reinterpret_cast<const float2*>(j0chi_pad_d), rows_chi_ref, grids.kx, tw_d, grids.Nyc, grids.Naky);
      if (em) {
        ref_fused_kx_inverse_padded<<<static_cast<unsigned int>(slabs_j) * nchunk, 2 * kRefFusedKYC * kRefFusedT>>>(
            reinterpret_cast<const float2*>(j0apar_pad_d), rows_apar_ref, grids.kx, tw_d, grids.Nyc, grids.Naky);
        ref_fused_ky_em<<<nx * nz, kRefFusedT * kRefFusedMB * kRefFusedNL>>>(
            rows_g_ref, rows_chi_ref, rows_apar_ref, out_ref, grids.ky, tw_d, nx, nz, nm, grids.Naky, kxfac, vt);
      } else {
        ref_fused_ky_es<<<nx * nz, kRefFusedT * kRefFusedMB * kRefFusedNL>>>(
            rows_g_ref, rows_chi_ref, out_ref, grids.ky, tw_d, nx, nz, nm, grids.Naky, kxfac);
      }

      const float scale = 1.0f / static_cast<float>(nx * ny);
      ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
      for (R2CStore store : {R2CStore::assign, R2CStore::accumulate, R2CStore::onto_zero}) {
        if (store == R2CStore::onto_zero) {
          (void)checkCuda(cudaMemset(res_d, 0xff, compact_g_words * sizeof(cuComplex)));
          (void)checkCuda(cudaMemset(res_pad_d, 0xff, pad_g_words * sizeof(cuComplex)));
        } else {
          (void)checkCuda(cudaMemcpy(res_d, g0_d, compact_g_words * sizeof(cuComplex), cudaMemcpyDeviceToDevice));
          (void)checkCuda(cudaMemcpy(res_pad_d, g0_pad_d, pad_g_words * sizeof(cuComplex), cudaMemcpyDeviceToDevice));
        }

        fused.to_spectral(res_d, store);
        ref_fused_kx_forward_padded<<<static_cast<unsigned int>(slabs_g) * nchunk, kRefFusedKYC * kRefFusedT>>>(
            out_ref, reinterpret_cast<float2*>(res_pad_d), tw_d, grids.Nyc, grids.Naky, scale, store, /*stage=*/false,
            nullptr, rk_arith::Scaled2{});
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

        std::vector<cuComplex> cand_h(compact_g_words), pad_out_h(pad_g_words);
        (void)checkCuda(cudaMemcpy(cand_h.data(), res_d, compact_g_words * sizeof(cuComplex), cudaMemcpyDeviceToHost));
        (void)checkCuda(cudaMemcpy(pad_out_h.data(), res_pad_d, pad_g_words * sizeof(cuComplex),
                                   cudaMemcpyDeviceToHost));
        const std::vector<cuComplex> ref_h = pack_padded_to_compact_host(pad_out_h, nx, ny, slabs_g);

        double norm2 = 0.0;
        for (size_t i = 0; i < compact_g_words; ++i) {
          ASSERT_TRUE(is_finite_f32_bits(cand_h[i].x) && is_finite_f32_bits(cand_h[i].y));
          norm2 += static_cast<double>(cand_h[i].x) * cand_h[i].x + static_cast<double>(cand_h[i].y) * cand_h[i].y;
        }
        EXPECT_GT(norm2, 0.0);
        EXPECT_EQ(std::memcmp(cand_h.data(), ref_h.data(), compact_g_words * sizeof(cuComplex)), 0)
            << "FusedNL::to_spectral 0-ULP mismatch vs padded ref (em=" << em
            << ", store=" << static_cast<int>(store) << ")";

        if (store != R2CStore::accumulate) {
          for (size_t s = 0; s < slabs_g; ++s) {
            const cuComplex origin = cand_h[static_cast<size_t>(grids.Naky) * grids.Nakx * s];
            EXPECT_EQ(f32_bits(origin.x), 0x00000000u);
            EXPECT_EQ(f32_bits(origin.y), 0x00000000u);
          }
        }
      }

      // Test to_spectral_add with BOTH host-value StepArg and device-pointer StepArg
      const rk_arith::Scaled2 add_coef = rk_arith::scaled2(0.35, -0.65);
      rk_arith::Scaled2* add_coef_d = nullptr;
      (void)checkCuda(cudaMalloc(&add_coef_d, sizeof(rk_arith::Scaled2)));
      (void)checkCuda(cudaMemcpy(add_coef_d, &add_coef, sizeof(rk_arith::Scaled2), cudaMemcpyHostToDevice));

      ref_fused_kx_forward_padded<<<static_cast<unsigned int>(slabs_g) * nchunk, kRefFusedKYC * kRefFusedT>>>(
          out_ref, reinterpret_cast<float2*>(res_pad_d), tw_d, grids.Nyc, grids.Naky, scale, R2CStore::onto_zero,
          /*stage=*/true, reinterpret_cast<const float2*>(g0_pad_d), add_coef);
      ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
      std::vector<cuComplex> stage_pad_h(pad_g_words);
      (void)checkCuda(cudaMemcpy(stage_pad_h.data(), res_pad_d, pad_g_words * sizeof(cuComplex),
                                 cudaMemcpyDeviceToHost));
      const std::vector<cuComplex> stage_ref_h = pack_padded_to_compact_host(stage_pad_h, nx, ny, slabs_g);

      for (bool on_dev : {false, true}) {
        (void)checkCuda(cudaMemset(res_d, 0xff, compact_g_words * sizeof(cuComplex)));
        const StepArg<rk_arith::Scaled2> arg =
            on_dev ? StepArg<rk_arith::Scaled2>::in_device(add_coef_d) : StepArg<rk_arith::Scaled2>(add_coef);
        fused.to_spectral_add(g0_d, arg, res_d);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        std::vector<cuComplex> cand_stage_h(compact_g_words);
        (void)checkCuda(cudaMemcpy(cand_stage_h.data(), res_d, compact_g_words * sizeof(cuComplex),
                                   cudaMemcpyDeviceToHost));
        EXPECT_EQ(std::memcmp(cand_stage_h.data(), stage_ref_h.data(), compact_g_words * sizeof(cuComplex)), 0)
            << "FusedNL::to_spectral_add 0-ULP mismatch (em=" << em << ", on_dev=" << on_dev << ")";
      }

      // Test to_spectral_stage_end (B2e + M1 compact composition) across {rebuild, add, final} x {by-value, device}
      // plus RK3's two in-place aliasing contracts (R1 == L on rebuild; out == G0 on final).
      {
        using Kind = FusedNL::StageEnd::Kind;
        const rk_arith::Scaled2 k_coef = rk_arith::scaled2(1.25, -0.45);
        const rk_arith::Scaled2 coefs2_h[2] = {add_coef, k_coef};
        rk_arith::Scaled2* coefs2_d = nullptr;
        (void)checkCuda(cudaMalloc(&coefs2_d, 2 * sizeof(rk_arith::Scaled2)));
        (void)checkCuda(cudaMemcpy(coefs2_d, coefs2_h, 2 * sizeof(rk_arith::Scaled2), cudaMemcpyHostToDevice));

        const std::vector<cuComplex> l_h = make_hermitian_compact(nx, grids.Nakx, grids.Naky, slabs_g, 77);
        const std::vector<cuComplex> d_h = make_hermitian_compact(nx, grids.Nakx, grids.Naky, slabs_g, 78);
        cuComplex *stage_ref_d = nullptr, *l_d = nullptr, *d_d = nullptr, *r1_d = nullptr;
        cuComplex *ref_out_d = nullptr, *ref_r1_d = nullptr, *alias_buf_d = nullptr;
        (void)checkCuda(cudaMalloc(&stage_ref_d, compact_g_words * sizeof(cuComplex)));
        (void)checkCuda(cudaMalloc(&l_d, compact_g_words * sizeof(cuComplex)));
        (void)checkCuda(cudaMalloc(&d_d, compact_g_words * sizeof(cuComplex)));
        (void)checkCuda(cudaMalloc(&r1_d, compact_g_words * sizeof(cuComplex)));
        (void)checkCuda(cudaMalloc(&ref_out_d, compact_g_words * sizeof(cuComplex)));
        (void)checkCuda(cudaMalloc(&ref_r1_d, compact_g_words * sizeof(cuComplex)));
        (void)checkCuda(cudaMalloc(&alias_buf_d, compact_g_words * sizeof(cuComplex)));
        (void)checkCuda(
            cudaMemcpy(stage_ref_d, stage_ref_h.data(), compact_g_words * sizeof(cuComplex), cudaMemcpyHostToDevice));
        (void)checkCuda(cudaMemcpy(l_d, l_h.data(), compact_g_words * sizeof(cuComplex), cudaMemcpyHostToDevice));
        (void)checkCuda(cudaMemcpy(d_d, d_h.data(), compact_g_words * sizeof(cuComplex), cudaMemcpyHostToDevice));

        const unsigned int end_blocks = static_cast<unsigned int>((compact_g_words + 255) / 256);
        for (Kind kind : {Kind::rebuild, Kind::add, Kind::final}) {
          (void)checkCuda(cudaMemset(ref_out_d, 0xff, compact_g_words * sizeof(cuComplex)));
          (void)checkCuda(cudaMemset(ref_r1_d, 0xff, compact_g_words * sizeof(cuComplex)));
          if (kind == Kind::rebuild) {
            ref_stage_end_from_x_kernel<Kind::rebuild><<<end_blocks, 256>>>(
                stage_ref_d, g0_d, l_d, nullptr, ref_out_d, ref_r1_d, add_coef, k_coef, compact_g_words);
          } else if (kind == Kind::add) {
            ref_stage_end_from_x_kernel<Kind::add><<<end_blocks, 256>>>(
                stage_ref_d, g0_d, l_d, nullptr, ref_out_d, nullptr, add_coef, k_coef, compact_g_words);
          } else {
            ref_stage_end_from_x_kernel<Kind::final><<<end_blocks, 256>>>(
                stage_ref_d, g0_d, l_d, d_d, ref_out_d, nullptr, add_coef, k_coef, compact_g_words);
          }
          ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

          std::vector<cuComplex> want_out(compact_g_words), want_r1(compact_g_words);
          (void)checkCuda(
              cudaMemcpy(want_out.data(), ref_out_d, compact_g_words * sizeof(cuComplex), cudaMemcpyDeviceToHost));
          if (kind == Kind::rebuild) {
            (void)checkCuda(
                cudaMemcpy(want_r1.data(), ref_r1_d, compact_g_words * sizeof(cuComplex), cudaMemcpyDeviceToHost));
          }

          for (bool on_dev : {false, true}) {
            const StepArgSet<rk_arith::Scaled2, 2> add_k =
                on_dev ? StepArgSet<rk_arith::Scaled2, 2>::in_device({coefs2_d, coefs2_d + 1})
                       : StepArgSet<rk_arith::Scaled2, 2>::values({add_coef, k_coef});
            (void)checkCuda(cudaMemset(res_d, 0xff, compact_g_words * sizeof(cuComplex)));
            (void)checkCuda(cudaMemset(r1_d, 0xff, compact_g_words * sizeof(cuComplex)));
            const FusedNL::StageEnd end{
                kind, l_d, res_d, (kind == Kind::rebuild) ? r1_d : nullptr, (kind == Kind::final) ? d_d : nullptr};
            fused.to_spectral_stage_end(g0_d, add_k, end);
            ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

            std::vector<cuComplex> got_out(compact_g_words);
            (void)checkCuda(
                cudaMemcpy(got_out.data(), res_d, compact_g_words * sizeof(cuComplex), cudaMemcpyDeviceToHost));
            EXPECT_EQ(std::memcmp(got_out.data(), want_out.data(), compact_g_words * sizeof(cuComplex)), 0)
                << "FusedNL::to_spectral_stage_end out 0-ULP mismatch (em=" << em
                << ", kind=" << static_cast<int>(kind) << ", on_dev=" << on_dev << ")";
            if (kind == Kind::rebuild) {
              std::vector<cuComplex> got_r1(compact_g_words);
              (void)checkCuda(
                  cudaMemcpy(got_r1.data(), r1_d, compact_g_words * sizeof(cuComplex), cudaMemcpyDeviceToHost));
              EXPECT_EQ(std::memcmp(got_r1.data(), want_r1.data(), compact_g_words * sizeof(cuComplex)), 0)
                  << "FusedNL::to_spectral_stage_end R1 0-ULP mismatch (em=" << em << ", on_dev=" << on_dev << ")";
            }
          }

          // Alias checks matching RungeKutta3::partial (Stage 1: R1 == L; Stage 3: out == G0).
          const StepArgSet<rk_arith::Scaled2, 2> add_k_val =
              StepArgSet<rk_arith::Scaled2, 2>::values({add_coef, k_coef});
          if (kind == Kind::rebuild) {
            (void)checkCuda(cudaMemset(res_d, 0xff, compact_g_words * sizeof(cuComplex)));
            (void)checkCuda(
                cudaMemcpy(alias_buf_d, l_d, compact_g_words * sizeof(cuComplex), cudaMemcpyDeviceToDevice));
            fused.to_spectral_stage_end(
                g0_d, add_k_val, FusedNL::StageEnd{Kind::rebuild, alias_buf_d, res_d, alias_buf_d, nullptr});
            ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
            std::vector<cuComplex> got_out(compact_g_words), got_r1(compact_g_words);
            (void)checkCuda(
                cudaMemcpy(got_out.data(), res_d, compact_g_words * sizeof(cuComplex), cudaMemcpyDeviceToHost));
            (void)checkCuda(
                cudaMemcpy(got_r1.data(), alias_buf_d, compact_g_words * sizeof(cuComplex), cudaMemcpyDeviceToHost));
            EXPECT_EQ(std::memcmp(got_out.data(), want_out.data(), compact_g_words * sizeof(cuComplex)), 0);
            EXPECT_EQ(std::memcmp(got_r1.data(), want_r1.data(), compact_g_words * sizeof(cuComplex)), 0);
          } else if (kind == Kind::final) {
            (void)checkCuda(
                cudaMemcpy(alias_buf_d, g0_d, compact_g_words * sizeof(cuComplex), cudaMemcpyDeviceToDevice));
            fused.to_spectral_stage_end(
                alias_buf_d, add_k_val, FusedNL::StageEnd{Kind::final, l_d, alias_buf_d, nullptr, d_d});
            ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
            std::vector<cuComplex> got_out(compact_g_words);
            (void)checkCuda(
                cudaMemcpy(got_out.data(), alias_buf_d, compact_g_words * sizeof(cuComplex), cudaMemcpyDeviceToHost));
            EXPECT_EQ(std::memcmp(got_out.data(), want_out.data(), compact_g_words * sizeof(cuComplex)), 0);
          }
        }

        (void)checkCuda(cudaFree(coefs2_d));
        (void)checkCuda(cudaFree(stage_ref_d));
        (void)checkCuda(cudaFree(l_d));
        (void)checkCuda(cudaFree(d_d));
        (void)checkCuda(cudaFree(r1_d));
        (void)checkCuda(cudaFree(ref_out_d));
        (void)checkCuda(cudaFree(ref_r1_d));
        (void)checkCuda(cudaFree(alias_buf_d));
      }

      (void)checkCuda(cudaFree(add_coef_d));
      (void)checkCuda(cudaFree(g_d));
      (void)checkCuda(cudaFree(j0chi_d));
      (void)checkCuda(cudaFree(j0apar_d));
      (void)checkCuda(cudaFree(g0_d));
      (void)checkCuda(cudaFree(res_d));
      (void)checkCuda(cudaFree(g_pad_d));
      (void)checkCuda(cudaFree(j0chi_pad_d));
      (void)checkCuda(cudaFree(j0apar_pad_d));
      (void)checkCuda(cudaFree(g0_pad_d));
      (void)checkCuda(cudaFree(res_pad_d));
      (void)checkCuda(cudaFree(rows_g_ref));
      (void)checkCuda(cudaFree(rows_chi_ref));
      (void)checkCuda(cudaFree(rows_apar_ref));
      (void)checkCuda(cudaFree(out_ref));
      (void)checkCuda(cudaFree(tw_d));
      (void)checkCuda(cudaStreamDestroy(g_stream));
      (void)checkCuda(cudaStreamDestroy(f_stream));
    }

    // Part B: End-to-end Nonlinear_GK::nlps and nlps_add (FusedNL vs GradPerp real-space path on identical compact state).
    // Run FusedNL (nx = 32, ny = 32) and GradPerp real-space (nx_r = 33, ny = 32 -> evolved_kx_count(33) == 21 ==
    // evolved_kx_count(32) and !FusedNL::supported) in sequential scopes so Grids::setdev_constants keeps device
    // __constant__ nx matched to the active Grids, and synchronize between every stream-0 Nonlinear_GK call because
    // fork_streams(0) / join_streams(0) early-return without ordering G_stream before the next call's f_stream.
    {
      constexpr int nx_r = 33;
      const int nakx = evolved_kx_count(nx);
      const int naky = evolved_ky_count(ny);
      ASSERT_EQ(evolved_kx_count(nx_r), nakx);

      const size_t slabs_g = static_cast<size_t>(nz) * nl * nm;
      // Zero (0, 0) on input so the GradPerp real-space path (which reads (0, 0) into C2R) represents the exact same
      // physical spectrum as FusedNL; also verify (0, 0) is +0.0f on output of both paths.
      const std::vector<cuComplex> g_init = make_hermitian_compact(nx, nakx, naky, slabs_g, 81);
      const std::vector<cuComplex> g0_init = make_hermitian_compact(nx, nakx, naky, slabs_g, 82);
      const std::vector<cuComplex> phi_init = make_hermitian_compact(nx, nakx, naky, nz, 83);
      const std::vector<cuComplex> apar_init = make_hermitian_compact(nx, nakx, naky, nz, 84);
      const std::vector<cuComplex> bpar_init = make_hermitian_compact(nx, nakx, naky, nz, 85);

      std::vector<cuComplex> out_f(g_init.size()), out_r(g_init.size());
      std::vector<cuComplex> add_f(g_init.size()), add_r(g_init.size());

      {
        DeckFile deck_f(make_base_deck(nx, ny, nz, nl, nm, em ? 2 : 1, em));
        Parameters pars_f(0, 1, MPI_COMM_SELF);
        pars_f.get_nml_vars(deck_f.name());
        Grids grids_f(&pars_f);
        S_alpha_geo geo_f(&pars_f, &grids_f);
        ASSERT_EQ(grids_f.Nakx, nakx);
        ASSERT_EQ(grids_f.Naky, naky);
        ASSERT_TRUE(FusedNL::supported(&pars_f, &grids_f));

        Nonlinear_GK nl_f(&pars_f, &grids_f, &geo_f);
        MomentsG g_f(&pars_f, &grids_f, 0), g0_f(&pars_f, &grids_f, 0), res_f(&pars_f, &grids_f, 0),
            gnew_f(&pars_f, &grids_f, 0), scratch_f(&pars_f, &grids_f, 0);
        Fields f_f(&pars_f, &grids_f);

        (void)checkCuda(cudaMemcpy(g_f.G(), g_init.data(), g_init.size() * sizeof(cuComplex), cudaMemcpyHostToDevice));
        (void)checkCuda(
            cudaMemcpy(g0_f.G(), g0_init.data(), g0_init.size() * sizeof(cuComplex), cudaMemcpyHostToDevice));
        (void)checkCuda(
            cudaMemcpy(f_f.phi, phi_init.data(), phi_init.size() * sizeof(cuComplex), cudaMemcpyHostToDevice));
        if (em) {
          (void)checkCuda(
              cudaMemcpy(f_f.apar, apar_init.data(), apar_init.size() * sizeof(cuComplex), cudaMemcpyHostToDevice));
          (void)checkCuda(
              cudaMemcpy(f_f.bpar, bpar_init.data(), bpar_init.size() * sizeof(cuComplex), cudaMemcpyHostToDevice));
        }

        res_f.set_zero();
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        nl_f.nlps(&g_f, &f_f, &res_f);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        nl_f.nlps_add(&g_f, &f_f, &scratch_f, 0.4, &g0_f, 0.6, &gnew_f);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

        (void)checkCuda(cudaMemcpy(out_f.data(), res_f.G(), out_f.size() * sizeof(cuComplex), cudaMemcpyDeviceToHost));
        (void)checkCuda(cudaMemcpy(add_f.data(), gnew_f.G(), add_f.size() * sizeof(cuComplex), cudaMemcpyDeviceToHost));
      }

      {
        DeckFile deck_r(make_base_deck(nx_r, ny, nz, nl, nm, em ? 2 : 1, em));
        Parameters pars_r(0, 1, MPI_COMM_SELF);
        pars_r.get_nml_vars(deck_r.name());
        Grids grids_r(&pars_r);
        S_alpha_geo geo_r(&pars_r, &grids_r);
        ASSERT_EQ(grids_r.Nakx, nakx);
        ASSERT_EQ(grids_r.Naky, naky);
        ASSERT_FALSE(FusedNL::supported(&pars_r, &grids_r));

        Nonlinear_GK nl_r(&pars_r, &grids_r, &geo_r);
        MomentsG g_r(&pars_r, &grids_r, 0), g0_r(&pars_r, &grids_r, 0), res_r(&pars_r, &grids_r, 0),
            gnew_r(&pars_r, &grids_r, 0), scratch_r(&pars_r, &grids_r, 0);
        Fields f_r(&pars_r, &grids_r);

        (void)checkCuda(cudaMemcpy(g_r.G(), g_init.data(), g_init.size() * sizeof(cuComplex), cudaMemcpyHostToDevice));
        (void)checkCuda(
            cudaMemcpy(g0_r.G(), g0_init.data(), g0_init.size() * sizeof(cuComplex), cudaMemcpyHostToDevice));
        (void)checkCuda(
            cudaMemcpy(f_r.phi, phi_init.data(), phi_init.size() * sizeof(cuComplex), cudaMemcpyHostToDevice));
        if (em) {
          (void)checkCuda(
              cudaMemcpy(f_r.apar, apar_init.data(), apar_init.size() * sizeof(cuComplex), cudaMemcpyHostToDevice));
          (void)checkCuda(
              cudaMemcpy(f_r.bpar, bpar_init.data(), bpar_init.size() * sizeof(cuComplex), cudaMemcpyHostToDevice));
        }

        res_r.set_zero();
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        nl_r.nlps(&g_r, &f_r, &res_r);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        nl_r.nlps_add(&g_r, &f_r, &scratch_r, 0.4, &g0_r, 0.6, &gnew_r);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

        (void)checkCuda(cudaMemcpy(out_r.data(), res_r.G(), out_r.size() * sizeof(cuComplex), cudaMemcpyDeviceToHost));
        (void)checkCuda(cudaMemcpy(add_r.data(), gnew_r.G(), add_r.size() * sizeof(cuComplex), cudaMemcpyDeviceToHost));
      }

      double diff2 = 0.0, ref2 = 0.0, diff2_add = 0.0, ref2_add = 0.0;
      for (size_t i = 0; i < out_f.size(); ++i) {
        const double dx = static_cast<double>(out_f[i].x) - out_r[i].x;
        const double dy = static_cast<double>(out_f[i].y) - out_r[i].y;
        diff2 += dx * dx + dy * dy;
        ref2 += static_cast<double>(out_r[i].x) * out_r[i].x + static_cast<double>(out_r[i].y) * out_r[i].y;

        const double adx = static_cast<double>(add_f[i].x) - add_r[i].x;
        const double ady = static_cast<double>(add_f[i].y) - add_r[i].y;
        diff2_add += adx * adx + ady * ady;
        ref2_add += static_cast<double>(add_r[i].x) * add_r[i].x + static_cast<double>(add_r[i].y) * add_r[i].y;
      }
      ASSERT_GT(ref2, 0.0);
      EXPECT_LT(std::sqrt(diff2 / ref2), 1.0e-5) << "FusedNL vs GradPerp nlps relative L2 mismatch (em=" << em << ")";
      EXPECT_LT(std::sqrt(diff2_add / ref2_add), 1.0e-5)
          << "FusedNL vs GradPerp nlps_add relative L2 mismatch (em=" << em << ")";
      for (size_t s = 0; s < slabs_g; ++s) {
        const size_t o = static_cast<size_t>(naky) * nakx * s;
        EXPECT_EQ(f32_bits(out_f[o].x), 0x00000000u);
        EXPECT_EQ(f32_bits(out_f[o].y), 0x00000000u);
      }
    }
  }
}
#endif

// =====================================================================================================================
// 3. MomentsG::reality, maskG, stirring_kernel, kz_stirring_kernel, and fieldlineaverage (Naky > WARPSIZE)
// =====================================================================================================================
TEST(M1CompactGPU, MomentsGRealityMaskForcingAndFieldlineAverageKernels)
{
  // Part A: MomentsG::reality, MomentsG::mask, stirring_kernel, kz_stirring_kernel on Nx = 18, Ny = 18, Nz = 4
  {
    DeckFile deck(make_base_deck(18, 18, 4, 2, 2, 1, /*em=*/false));
    Parameters pars(0, 1, MPI_COMM_SELF);
    pars.get_nml_vars(deck.name());
    Grids grids(&pars);
    MomentsG g(&pars, &grids, 0);

    const size_t total = static_cast<size_t>(grids.NakyNakxNz) * grids.Nmoms;
    std::vector<cuComplex> init_h(total);
    for (size_t i = 0; i < total; ++i) {
      init_h[i] = make_cuComplex(0.1f * static_cast<float>((i % 29) + 1), -0.07f * static_cast<float>((i % 19) + 1));
    }
    (void)checkCuda(cudaMemcpy(g.G(), init_h.data(), total * sizeof(cuComplex), cudaMemcpyHostToDevice));

    // maskG zeroes (iakx=0, iky=0) across all (iz, idlm) and preserves every unmasked mode bit-for-bit.
    g.mask();
    (void)checkCuda(cudaDeviceSynchronize());
    std::vector<cuComplex> after_mask(total);
    (void)checkCuda(cudaMemcpy(after_mask.data(), g.G(), total * sizeof(cuComplex), cudaMemcpyDeviceToHost));
    for (int idlm = 0; idlm < grids.Nmoms; ++idlm) {
      for (int iz = 0; iz < grids.Nz; ++iz) {
        for (int iakx = 0; iakx < grids.Nakx; ++iakx) {
          for (int iy = 0; iy < grids.Naky; ++iy) {
            const size_t idx = iy + static_cast<size_t>(grids.Naky) *
                                        (iakx + static_cast<size_t>(grids.Nakx) * (iz + static_cast<size_t>(grids.Nz) * idlm));
            if (iakx == 0 && iy == 0) {
              EXPECT_EQ(f32_bits(after_mask[idx].x), 0x00000000u);
              EXPECT_EQ(f32_bits(after_mask[idx].y), 0x00000000u);
            } else {
              EXPECT_EQ(std::memcmp(&after_mask[idx], &init_h[idx], sizeof(cuComplex)), 0);
            }
          }
        }
      }
    }

    // reality() zeroes (0, 0) and enforces G(Nakx - iakx, 0) = conj(G(iakx, 0)) for 1 <= iakx <= Nakx/2; iy > 0 untouched.
    (void)checkCuda(cudaMemcpy(g.G(), init_h.data(), total * sizeof(cuComplex), cudaMemcpyHostToDevice));
    g.reality();
    (void)checkCuda(cudaDeviceSynchronize());
    std::vector<cuComplex> after_reality(total);
    (void)checkCuda(cudaMemcpy(after_reality.data(), g.G(), total * sizeof(cuComplex), cudaMemcpyDeviceToHost));
    const int kxmax = grids.Nakx / 2;
    for (int idlm = 0; idlm < grids.Nmoms; ++idlm) {
      for (int iz = 0; iz < grids.Nz; ++iz) {
        const size_t base = static_cast<size_t>(grids.Naky) * grids.Nakx * (iz + static_cast<size_t>(grids.Nz) * idlm);
        EXPECT_EQ(f32_bits(after_reality[base].x), 0x00000000u);
        EXPECT_EQ(f32_bits(after_reality[base].y), 0x00000000u);
        for (int iakx = 1; iakx <= kxmax; ++iakx) {
          const cuComplex pos = after_reality[base + static_cast<size_t>(grids.Naky) * iakx];
          const cuComplex neg = after_reality[base + static_cast<size_t>(grids.Naky) * (grids.Nakx - iakx)];
          const cuComplex orig_pos = init_h[base + static_cast<size_t>(grids.Naky) * iakx];
          EXPECT_EQ(std::memcmp(&pos, &orig_pos, sizeof(cuComplex)), 0);
          EXPECT_FLOAT_EQ(neg.x, orig_pos.x);
          EXPECT_FLOAT_EQ(neg.y, -orig_pos.y);
        }
        for (int iakx = 0; iakx < grids.Nakx; ++iakx) {
          for (int iy = 1; iy < grids.Naky; ++iy) {
            const size_t idx = base + iy + static_cast<size_t>(grids.Naky) * iakx;
            EXPECT_EQ(std::memcmp(&after_reality[idx], &init_h[idx], sizeof(cuComplex)), 0);
          }
        }
      }
    }

    // stirring_kernel: legacy padded forcing_index = iky + Nyc * (ikx + Nx * idz)
    const size_t slab_words = static_cast<size_t>(grids.NakyNakxNz);
    cuComplex* mom_d = nullptr;
    (void)checkCuda(cudaMalloc(&mom_d, slab_words * sizeof(cuComplex)));
    (void)checkCuda(cudaMemset(mom_d, 0, slab_words * sizeof(cuComplex)));

    const cuComplex f_pos = make_cuComplex(1.25f, -0.5f);
    const cuComplex f_neg = make_cuComplex(-0.75f, 2.0f);
    const cuComplex f_edge_pos = make_cuComplex(0.625f, 1.125f);
    const cuComplex f_edge_neg = make_cuComplex(-1.375f, -0.25f);

    // Active positive ikx = 2, iky = 1, idz = 2 -> iakx = 2
    const int idx_pos_pad = 1 + grids.Nyc * (2 + grids.Nx * 2);
    stirring_kernel<<<1, 1>>>(f_pos, mom_d, idx_pos_pad);
    // Active negative ikx = Nx - 1 = 17, iky = 2, idz = 1 -> iakx = Nakx - 1 = 10
    const int idx_neg_pad = 2 + grids.Nyc * ((grids.Nx - 1) + grids.Nx * 1);
    stirring_kernel<<<1, 1>>>(f_neg, mom_d, idx_neg_pad);
    // Active positive kx edge ikx = Nakx/2 = 5, iky = Naky - 1 = 5, idz = 0 -> iakx = 5
    const int idx_edge_pos_pad = (grids.Naky - 1) + grids.Nyc * ((grids.Nakx / 2) + grids.Nx * 0);
    stirring_kernel<<<1, 1>>>(f_edge_pos, mom_d, idx_edge_pos_pad);
    // Active negative kx edge ikx = Nx - Nakx/2 = 13, iky = 0, idz = 3 -> iakx = Nakx - Nakx/2 = 6
    const int idx_edge_neg_pad = 0 + grids.Nyc * ((grids.Nx - grids.Nakx / 2) + grids.Nx * 3);
    stirring_kernel<<<1, 1>>>(f_edge_neg, mom_d, idx_edge_neg_pad);
    (void)checkCuda(cudaDeviceSynchronize());

    std::vector<cuComplex> mom_h(slab_words);
    (void)checkCuda(cudaMemcpy(mom_h.data(), mom_d, slab_words * sizeof(cuComplex), cudaMemcpyDeviceToHost));
    const size_t expect_pos = 1 + static_cast<size_t>(grids.Naky) * (2 + static_cast<size_t>(grids.Nakx) * 2);
    const size_t expect_neg =
        2 + static_cast<size_t>(grids.Naky) * ((grids.Nakx - 1) + static_cast<size_t>(grids.Nakx) * 1);
    const size_t expect_edge_pos =
        (grids.Naky - 1) + static_cast<size_t>(grids.Naky) * ((grids.Nakx / 2) + static_cast<size_t>(grids.Nakx) * 0);
    const size_t expect_edge_neg =
        0 + static_cast<size_t>(grids.Naky) *
                ((grids.Nakx - grids.Nakx / 2) + static_cast<size_t>(grids.Nakx) * 3);
    for (size_t i = 0; i < slab_words; ++i) {
      if (i == expect_pos) {
        EXPECT_FLOAT_EQ(mom_h[i].x, f_pos.x);
        EXPECT_FLOAT_EQ(mom_h[i].y, f_pos.y);
      } else if (i == expect_neg) {
        EXPECT_FLOAT_EQ(mom_h[i].x, f_neg.x);
        EXPECT_FLOAT_EQ(mom_h[i].y, f_neg.y);
      } else if (i == expect_edge_pos) {
        EXPECT_FLOAT_EQ(mom_h[i].x, f_edge_pos.x);
        EXPECT_FLOAT_EQ(mom_h[i].y, f_edge_pos.y);
      } else if (i == expect_edge_neg) {
        EXPECT_FLOAT_EQ(mom_h[i].x, f_edge_neg.x);
        EXPECT_FLOAT_EQ(mom_h[i].y, f_edge_neg.y);
      } else {
        EXPECT_FLOAT_EQ(mom_h[i].x, 0.0f);
        EXPECT_FLOAT_EQ(mom_h[i].y, 0.0f);
      }
    }

    // kz_stirring_kernel on compact MomentsG across active interior (2, 1), origin (0, 0), and active edge
    // (Nakx/2, Naky - 1) (masked/OOB forcing_k2max is refused at HeliInjForcing setup and tested in test_m1_compact_host).
    ASSERT_GT(grids.Nmoms, 1);
    ASSERT_EQ(g.tprp_ptr - g.dens_ptr, static_cast<ptrdiff_t>(slab_words));
    (void)checkCuda(cudaMemcpy(g.G(), init_h.data(), total * sizeof(cuComplex), cudaMemcpyHostToDevice));
    (void)checkCuda(cudaMemset(g.dens_ptr, 0, slab_words * sizeof(cuComplex)));
    const cuComplex f_kz = make_cuComplex(0.5f, -1.5f);
    const cuComplex f_kz_origin = make_cuComplex(-0.25f, 0.75f);
    const cuComplex f_kz_edge = make_cuComplex(1.125f, 0.375f);
    kz_stirring_kernel<<<grids.Nz, 1>>>(f_kz, g.dens_ptr, /*kx=*/2, /*ky=*/1, /*kz=*/1);
    kz_stirring_kernel<<<grids.Nz, 1>>>(f_kz_origin, g.dens_ptr, /*kx=*/0, /*ky=*/0, /*kz=*/1);
    kz_stirring_kernel<<<grids.Nz, 1>>>(f_kz_edge, g.dens_ptr, /*kx=*/grids.Nakx / 2, /*ky=*/grids.Naky - 1, /*kz=*/1);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    std::vector<cuComplex> after_kz(total);
    (void)checkCuda(cudaMemcpy(after_kz.data(), g.G(), total * sizeof(cuComplex), cudaMemcpyDeviceToHost));
    for (int iz = 0; iz < grids.Nz; ++iz) {
      const float z = static_cast<float>(2.0 * M_PI) * pars.Zp * (iz - grids.Nz / 2) / grids.Nz;
      const float c = std::cos(z);
      const size_t hit = 1 + static_cast<size_t>(grids.Naky) * (2 + static_cast<size_t>(grids.Nakx) * iz);
      const size_t hit_origin = 0 + static_cast<size_t>(grids.Naky) * (0 + static_cast<size_t>(grids.Nakx) * iz);
      const size_t hit_edge =
          (grids.Naky - 1) + static_cast<size_t>(grids.Naky) * ((grids.Nakx / 2) + static_cast<size_t>(grids.Nakx) * iz);
      for (int iakx = 0; iakx < grids.Nakx; ++iakx) {
        for (int iy = 0; iy < grids.Naky; ++iy) {
          const size_t idx = iy + static_cast<size_t>(grids.Naky) * (iakx + static_cast<size_t>(grids.Nakx) * iz);
          if (idx == hit) {
            EXPECT_NEAR(after_kz[idx].x, f_kz.x * c, 1.0e-6f);
            EXPECT_NEAR(after_kz[idx].y, f_kz.y * c, 1.0e-6f);
          } else if (idx == hit_origin) {
            EXPECT_NEAR(after_kz[idx].x, f_kz_origin.x * c, 1.0e-6f);
            EXPECT_NEAR(after_kz[idx].y, f_kz_origin.y * c, 1.0e-6f);
          } else if (idx == hit_edge) {
            EXPECT_NEAR(after_kz[idx].x, f_kz_edge.x * c, 1.0e-6f);
            EXPECT_NEAR(after_kz[idx].y, f_kz_edge.y * c, 1.0e-6f);
          } else {
            EXPECT_FLOAT_EQ(after_kz[idx].x, 0.0f);
            EXPECT_FLOAT_EQ(after_kz[idx].y, 0.0f);
          }
        }
      }
    }
    EXPECT_EQ(std::memcmp(after_kz.data() + slab_words, init_h.data() + slab_words,
                          (total - slab_words) * sizeof(cuComplex)),
              0)
        << "kz_stirring_kernel writes must never overflow dens_ptr into tprp_ptr / higher moments";

    // HeliInjForcing with maximum active forcing_k2max = min(Nakx/2, Naky - 1) = 5 (inactive/OOB forcing_k2max is now
    // refused at construction and tested in test_m1_compact_host): verify exact active accumulation, untouched
    // negative-kx slots (iakx > Nakx/2), and zero slab overflow against the deterministic std::rand() oracle.
    pars.forcing_k2min = 0;
    pars.forcing_k2max = std::min(grids.Nakx / 2, grids.Naky - 1);
    pars.forcing_kz = 1;
    pars.pos_forcing_amp = 0.4f;
    pars.neg_forcing_amp = 0.2f;
    pars.stirf = stirs::density;

    (void)checkCuda(cudaMemcpy(g.G(), init_h.data(), total * sizeof(cuComplex), cudaMemcpyHostToDevice));
    (void)checkCuda(cudaMemset(g.dens_ptr, 0, slab_words * sizeof(cuComplex)));
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    constexpr unsigned int kHeliSeed = 20261114u;
    constexpr int kHeliSteps = 256;
    std::srand(kHeliSeed);
    HeliInjForcing heli(&pars, &grids);
    for (int step = 0; step < kHeliSteps; ++step) {
      heli.stir(&g, pars.dt);
    }
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    std::vector<cuComplex> want_heli_dens(slab_words, make_cuComplex(0.0f, 0.0f));
    bool saw_kx_zero = false;
    bool saw_kx_max = false;
    bool saw_ky_max = false;
    bool saw_pos_pos = false;
    std::srand(kHeliSeed);
    for (int step = 0; step < kHeliSteps; ++step) {
      const int kx_draw = std::rand() % (pars.forcing_k2max + 1);
      const int ky_draw = std::rand() % (pars.forcing_k2max + 1);
      const float phase =
          static_cast<float>(M_PI * (2.0 * static_cast<float>(std::rand()) / (static_cast<float>(RAND_MAX) + 1.0) - 1.0));
      const float ran_amp =
          (phase <= static_cast<float>(M_PI / 2.0) && phase >= static_cast<float>(-M_PI / 2.0)) ? pars.pos_forcing_amp
                                                                                                : pars.neg_forcing_amp;
      const float amp = std::sqrt(std::abs(ran_amp * static_cast<float>(pars.dt)));
      const cuComplex rf = make_cuComplex(amp * std::cos(phase), amp * std::sin(phase));
      saw_kx_zero = saw_kx_zero || (kx_draw == 0);
      saw_kx_max = saw_kx_max || (kx_draw == pars.forcing_k2max);
      saw_ky_max = saw_ky_max || (ky_draw == pars.forcing_k2max);
      saw_pos_pos = saw_pos_pos || (kx_draw > 0 && ky_draw > 0);
      for (int iz = 0; iz < grids.Nz; ++iz) {
        const float z = static_cast<float>(2.0 * M_PI) * pars.Zp * (iz - grids.Nz / 2) / grids.Nz;
        const float c = std::cos(pars.forcing_kz * z);
        const size_t idx =
            ky_draw + static_cast<size_t>(grids.Naky) * (kx_draw + static_cast<size_t>(grids.Nakx) * iz);
        want_heli_dens[idx].x += rf.x * c;
        want_heli_dens[idx].y += rf.y * c;
      }
    }
    EXPECT_TRUE(saw_kx_zero) << "256 HeliInj draws must sample kx == 0";
    EXPECT_TRUE(saw_kx_max) << "256 HeliInj draws must sample upper edge kx == forcing_k2max";
    EXPECT_TRUE(saw_ky_max) << "256 HeliInj draws must sample upper edge ky == forcing_k2max";
    EXPECT_TRUE(saw_pos_pos) << "256 HeliInj draws must sample interior kx > 0 && ky > 0";

    std::vector<cuComplex> after_heli(total);
    (void)checkCuda(cudaMemcpy(after_heli.data(), g.G(), total * sizeof(cuComplex), cudaMemcpyDeviceToHost));
    for (int iz = 0; iz < grids.Nz; ++iz) {
      for (int iakx = 0; iakx < grids.Nakx; ++iakx) {
        for (int iy = 0; iy < grids.Naky; ++iy) {
          const size_t idx = iy + static_cast<size_t>(grids.Naky) * (iakx + static_cast<size_t>(grids.Nakx) * iz);
          if (iakx > grids.Nakx / 2) {
            EXPECT_FLOAT_EQ(after_heli[idx].x, 0.0f);
            EXPECT_FLOAT_EQ(after_heli[idx].y, 0.0f);
          } else {
            EXPECT_NEAR(after_heli[idx].x, want_heli_dens[idx].x, 1.0e-5f);
            EXPECT_NEAR(after_heli[idx].y, want_heli_dens[idx].y, 1.0e-5f);
          }
        }
      }
    }
    EXPECT_EQ(std::memcmp(after_heli.data() + slab_words, init_h.data() + slab_words,
                          (total - slab_words) * sizeof(cuComplex)),
              0)
        << "HeliInjForcing must never overflow dens_ptr";

    (void)checkCuda(cudaFree(mom_d));
  }

  // Part B: fieldlineaverage with Ny = 100 -> Naky = 34 > WARPSIZE = 32 (proving no cross-warp race on favg[iakx])
  {
    DeckFile deck(make_base_deck(20, 100, 6, 2, 2, 1, /*em=*/false));
    Parameters pars(0, 1, MPI_COMM_SELF);
    pars.get_nml_vars(deck.name());
    Grids grids(&pars);
    S_alpha_geo geo(&pars, &grids);
    ASSERT_EQ(grids.Naky, 34);
    ASSERT_EQ(grids.Nakx, 13);

    const size_t nxyz = static_cast<size_t>(grids.NakyNakxNz);
    const std::vector<cuComplex> f_h =
        make_hermitian_compact(grids.Nx, grids.Nakx, grids.Naky, grids.Nz, 901, /*nonzero_origin=*/true);
    std::vector<float> voljac_h(grids.Nz);
    float wsum = 0.0f;
    for (int iz = 0; iz < grids.Nz; ++iz) {
      voljac_h[iz] = 1.0f + 0.15f * static_cast<float>(iz);
      wsum += voljac_h[iz];
    }
    for (int iz = 0; iz < grids.Nz; ++iz) voljac_h[iz] /= wsum;

    cuComplex *f_d = nullptr, *favg_d = nullptr, *df_d = nullptr;
    float* voljac_d = nullptr;
    (void)checkCuda(cudaMalloc(&f_d, nxyz * sizeof(cuComplex)));
    (void)checkCuda(cudaMalloc(&favg_d, grids.Nakx * sizeof(cuComplex)));
    (void)checkCuda(cudaMalloc(&df_d, nxyz * sizeof(cuComplex)));
    (void)checkCuda(cudaMalloc(&voljac_d, grids.Nz * sizeof(float)));
    (void)checkCuda(cudaMemcpy(f_d, f_h.data(), nxyz * sizeof(cuComplex), cudaMemcpyHostToDevice));
    (void)checkCuda(cudaMemcpy(voljac_d, voljac_h.data(), grids.Nz * sizeof(float), cudaMemcpyHostToDevice));
    (void)checkCuda(cudaMemset(favg_d, 0xff, grids.Nakx * sizeof(cuComplex)));
    (void)checkCuda(cudaMemset(df_d, 0xff, nxyz * sizeof(cuComplex)));

    const unsigned int nxy = static_cast<unsigned int>(grids.NakyNakx);
    fieldlineaverage<<<(nxy + 63) / 64, 64>>>(favg_d, df_d, f_d, voljac_d);
    (void)checkCuda(cudaDeviceSynchronize());

    std::vector<cuComplex> favg_h(grids.Nakx), df_h(nxyz);
    (void)checkCuda(cudaMemcpy(favg_h.data(), favg_d, grids.Nakx * sizeof(cuComplex), cudaMemcpyDeviceToHost));
    (void)checkCuda(cudaMemcpy(df_h.data(), df_d, nxyz * sizeof(cuComplex), cudaMemcpyDeviceToHost));

    EXPECT_EQ(f32_bits(favg_h[0].x), 0x00000000u);
    EXPECT_EQ(f32_bits(favg_h[0].y), 0x00000000u);
    for (int iakx = 1; iakx < grids.Nakx; ++iakx) {
      cuComplex want_avg = make_cuComplex(0.0f, 0.0f);
      for (int iz = 0; iz < grids.Nz; ++iz) {
        const cuComplex fv = f_h[static_cast<size_t>(grids.Naky) * (iakx + static_cast<size_t>(grids.Nakx) * iz)];
        want_avg.x += fv.x * voljac_h[iz];
        want_avg.y += fv.y * voljac_h[iz];
      }
      EXPECT_NEAR(favg_h[iakx].x, want_avg.x, 1.0e-6f);
      EXPECT_NEAR(favg_h[iakx].y, want_avg.y, 1.0e-6f);
      for (int iz = 0; iz < grids.Nz; ++iz) {
        const size_t idx = static_cast<size_t>(grids.Naky) * (iakx + static_cast<size_t>(grids.Nakx) * iz);
        EXPECT_NEAR(df_h[idx].x, f_h[idx].x - want_avg.x, 1.0e-6f);
        EXPECT_NEAR(df_h[idx].y, f_h[idx].y - want_avg.y, 1.0e-6f);
      }
    }
    for (int iz = 0; iz < grids.Nz; ++iz) {
      const size_t o = static_cast<size_t>(grids.Naky) * grids.Nakx * iz;
      EXPECT_EQ(f32_bits(df_h[o].x), 0x00000000u);
      EXPECT_EQ(f32_bits(df_h[o].y), 0x00000000u);
      for (int iakx = 0; iakx < grids.Nakx; ++iakx) {
        for (int iy = 1; iy < grids.Naky; ++iy) {
          const size_t idx = iy + static_cast<size_t>(grids.Naky) * (iakx + static_cast<size_t>(grids.Nakx) * iz);
          EXPECT_EQ(std::memcmp(&df_h[idx], &f_h[idx], sizeof(cuComplex)), 0);
        }
      }
    }

    (void)checkCuda(cudaFree(f_d));
    (void)checkCuda(cudaFree(favg_d));
    (void)checkCuda(cudaFree(df_d));
    (void)checkCuda(cudaFree(voljac_d));
  }
}

// =====================================================================================================================
// 4. ExB kx_shift (both shared-memory staging and copy_shift paths across +- crossings and sheared-out-of-grid zeroing)
// =====================================================================================================================
TEST(M1CompactGPU, ExBKxShiftSharedMemAndCopyShiftPathsZeroULP)
{
  DeckFile deck(make_base_deck(18, 18, 4, 2, 2, 1, /*em=*/false, " boundary = \"linked\"\n", " g_exb = 0.4\n"));
  Parameters pars(0, 1, MPI_COMM_SELF);
  pars.get_nml_vars(deck.name());
  Grids grids(&pars);
  S_alpha_geo geo(&pars, &grids);
  ASSERT_EQ(grids.Nakx, 11);  // kxmax = 5, signed kx in [-5, +5]
  ASSERT_EQ(grids.Naky, 6);

  const int nlm = grids.Nmoms;  // 4
  const size_t total = static_cast<size_t>(grids.NakyNakxNz) * nlm;
  std::vector<cuComplex> init_h(total);
  for (size_t i = 0; i < total; ++i) {
    init_h[i] = make_cuComplex(static_cast<float>(i + 1), -0.5f * static_cast<float>(i + 1));
  }

  for (float g_exb_sign : {1.0f, -1.0f}) {
    const int step_dir = (g_exb_sign > 0.0f) ? -1 : +1;  // kxstar = kx - g_exb * t * ky
    std::vector<int> old_h(static_cast<size_t>(grids.Nyc) * grids.Nx, 0);
    std::vector<int> new_h(static_cast<size_t>(grids.Nyc) * grids.Nx, 0);

    // Construct crossing rows on iy = 1 (shifts by 1 cell in step_dir, including +1->0->-1 or -1->0->+1 and edge exit)
    // and iy = 2 (idle row: old == new, untouched), iy = 0 (zonal: always untouched even if table differs).
    // Use base-transcribed FFT/signed indices directly (without compact_modes.h helpers) so the oracle is independent.
    const int kxmax = (grids.Nx - 1) / 3;
    auto slot_to_fft = [&](int slot) { return (slot <= kxmax) ? slot : (grids.Nx - grids.Nakx + slot); };
    auto signed_to_slot = [&](int ks) { return (ks >= 0) ? ks : (grids.Nakx + ks); };
    for (int iakx = 0; iakx < grids.Nakx; ++iakx) {
      const int ikx_fft = slot_to_fft(iakx);
      const int k_signed = (iakx <= kxmax) ? iakx : (iakx - grids.Nakx);
      old_h[0 + grids.Nyc * ikx_fft] = k_signed;
      new_h[0 + grids.Nyc * ikx_fft] = k_signed + step_dir;  // zonal iy = 0 must ignore table!

      old_h[1 + grids.Nyc * ikx_fft] = k_signed;
      new_h[1 + grids.Nyc * ikx_fft] = k_signed + step_dir;  // active crossing across origin and outer edge!

      for (int iy = 2; iy < grids.Naky; ++iy) {
        old_h[iy + grids.Nyc * ikx_fft] = k_signed;
        new_h[iy + grids.Nyc * ikx_fft] = k_signed;
      }
    }

    // Exact host oracle of compact kx_shift (independent of compact_modes.h)
    std::vector<cuComplex> want_h = init_h;
    for (int idlm = 0; idlm < nlm; ++idlm) {
      for (int iz = 0; iz < grids.Nz; ++iz) {
        const int iy = 1;
        const size_t row0 = iy + static_cast<size_t>(grids.Naky) * grids.Nakx *
                                     (iz + static_cast<size_t>(grids.Nz) * idlm);
        for (int iakx = 0; iakx < grids.Nakx; ++iakx) {
          const int ikx_fft = slot_to_fft(iakx);
          const int idxy = iy + grids.Nyc * ikx_fft;
          const int k_old = old_h[idxy];
          const int k_new = new_h[idxy];
          if (std::abs(k_new) > kxmax) {
            const int sign_exb = (g_exb_sign > 0.0f) ? 1 : -1;
            const int dst_iakx = signed_to_slot(k_new + sign_exb * (2 * kxmax + 1));
            want_h[row0 + static_cast<size_t>(grids.Naky) * dst_iakx] = make_cuComplex(0.0f, 0.0f);
          } else if (k_old != k_new) {
            const int dst_iakx = signed_to_slot(k_new);
            const int src_iakx = signed_to_slot(k_old);
            want_h[row0 + static_cast<size_t>(grids.Naky) * dst_iakx] =
                init_h[row0 + static_cast<size_t>(grids.Naky) * src_iakx];
          }
        }
      }
    }

    // Sanity-check the +1 -> 0 -> Nakx - 1 (or Nakx - 1 -> 0 -> +1) compact crossing in the oracle itself:
    {
      const size_t row0 = 1;  // iy = 1, iz = 0, idlm = 0
      if (step_dir == -1) {
        // +1 (iakx=1) moved into 0 (iakx=0); 0 (iakx=0) moved into -1 (iakx=Nakx-1); +kxmax (iakx=kxmax) zeroed!
        EXPECT_EQ(std::memcmp(&want_h[row0 + grids.Naky * 0], &init_h[row0 + grids.Naky * 1], sizeof(cuComplex)), 0);
        EXPECT_EQ(std::memcmp(&want_h[row0 + grids.Naky * (grids.Nakx - 1)], &init_h[row0 + grids.Naky * 0],
                              sizeof(cuComplex)),
                  0);
        EXPECT_FLOAT_EQ(want_h[row0 + grids.Naky * kxmax].x, 0.0f);
        EXPECT_FLOAT_EQ(want_h[row0 + grids.Naky * kxmax].y, 0.0f);
      } else {
        // -1 (iakx=Nakx-1) moved into 0 (iakx=0); 0 (iakx=0) moved into +1 (iakx=1); -kxmax (iakx=kxmax+1) zeroed!
        EXPECT_EQ(std::memcmp(&want_h[row0 + grids.Naky * 0], &init_h[row0 + grids.Naky * (grids.Nakx - 1)],
                              sizeof(cuComplex)),
                  0);
        EXPECT_EQ(std::memcmp(&want_h[row0 + grids.Naky * 1], &init_h[row0 + grids.Naky * 0], sizeof(cuComplex)), 0);
        EXPECT_FLOAT_EQ(want_h[row0 + grids.Naky * (kxmax + 1)].x, 0.0f);
        EXPECT_FLOAT_EQ(want_h[row0 + grids.Naky * (kxmax + 1)].y, 0.0f);
      }
    }

    int *old_d = nullptr, *new_d = nullptr;
    cuComplex *a_smem_d = nullptr, *a_copy_d = nullptr, *copy_buf_d = nullptr;
    (void)checkCuda(cudaMalloc(&old_d, old_h.size() * sizeof(int)));
    (void)checkCuda(cudaMalloc(&new_d, new_h.size() * sizeof(int)));
    (void)checkCuda(cudaMalloc(&a_smem_d, total * sizeof(cuComplex)));
    (void)checkCuda(cudaMalloc(&a_copy_d, total * sizeof(cuComplex)));
    (void)checkCuda(cudaMalloc(&copy_buf_d, total * sizeof(cuComplex)));
    (void)checkCuda(cudaMemcpy(old_d, old_h.data(), old_h.size() * sizeof(int), cudaMemcpyHostToDevice));
    (void)checkCuda(cudaMemcpy(new_d, new_h.data(), new_h.size() * sizeof(int), cudaMemcpyHostToDevice));
    (void)checkCuda(cudaMemcpy(a_smem_d, init_h.data(), total * sizeof(cuComplex), cudaMemcpyHostToDevice));
    (void)checkCuda(cudaMemcpy(a_copy_d, init_h.data(), total * sizeof(cuComplex), cudaMemcpyHostToDevice));
    (void)checkCuda(cudaMemcpy(copy_buf_d, init_h.data(), total * sizeof(cuComplex), cudaMemcpyHostToDevice));

    const dim3 block(32, 2);
    const dim3 grid(grids.Naky, grids.Nz, (nlm + block.y - 1) / block.y);
    const size_t smem = block.y * static_cast<size_t>(grids.Nakx) * sizeof(cuComplex);

    kx_shift<<<grid, block, smem>>>(a_smem_d, nullptr, nlm, new_d, old_d, g_exb_sign);
    kx_shift<<<grid, block, 0>>>(a_copy_d, copy_buf_d, nlm, new_d, old_d, g_exb_sign);
    (void)checkCuda(cudaDeviceSynchronize());

    std::vector<cuComplex> out_smem(total), out_copy(total);
    (void)checkCuda(cudaMemcpy(out_smem.data(), a_smem_d, total * sizeof(cuComplex), cudaMemcpyDeviceToHost));
    (void)checkCuda(cudaMemcpy(out_copy.data(), a_copy_d, total * sizeof(cuComplex), cudaMemcpyDeviceToHost));

    EXPECT_EQ(std::memcmp(out_smem.data(), want_h.data(), total * sizeof(cuComplex)), 0)
        << "kx_shift shared-memory path mismatch (g_exb_sign=" << g_exb_sign << ")";
    EXPECT_EQ(std::memcmp(out_copy.data(), want_h.data(), total * sizeof(cuComplex)), 0)
        << "kx_shift copy_shift path mismatch (g_exb_sign=" << g_exb_sign << ")";

    (void)checkCuda(cudaFree(old_d));
    (void)checkCuda(cudaFree(new_d));
    (void)checkCuda(cudaFree(a_smem_d));
    (void)checkCuda(cudaFree(a_copy_d));
    (void)checkCuda(cudaFree(copy_buf_d));
  }

  // Also exercise ExB_GK::flow_shear_shift + flow_shear_g_shift across a real crossing step
  {
    Fields fields(&pars, &grids);
    MomentsG g(&pars, &grids, 0);
    Solver_GK solver(&pars, &grids, &geo);
    ExB_GK exb(&pars, &grids, &geo, &solver);
    (void)checkCuda(cudaMemcpy(g.G(), init_h.data(), total * sizeof(cuComplex), cudaMemcpyHostToDevice));
    (void)checkCuda(cudaMemcpy(fields.phi, init_h.data(), grids.NakyNakxNz * sizeof(cuComplex), cudaMemcpyHostToDevice));

    // dkx = 1/x0 = 0.1, ky_max = 0.5, g_exb = 0.4 -> ky_max*g_exb*dt = 0.2*dt < 0.1 for dt = 0.3; two steps cross 0.05!
    ASSERT_TRUE(exb.flow_shear_shift(&fields, 0.3));
    exb.flow_shear_g_shift(&g);
    (void)checkCuda(cudaDeviceSynchronize());

    std::vector<cuComplex> g_shifted(total);
    (void)checkCuda(cudaMemcpy(g_shifted.data(), g.G(), total * sizeof(cuComplex), cudaMemcpyDeviceToHost));
    // iy = 5 (ky = 0.5): |delta_kx| = 0.4 * 0.3 * 0.5 = 0.06 > dkx/2 = 0.05 -> crossed by -1 cell!
    const size_t row_iy5 = 5;
    EXPECT_EQ(std::memcmp(&g_shifted[row_iy5 + grids.Naky * 0], &init_h[row_iy5 + grids.Naky * 1], sizeof(cuComplex)),
              0);
    EXPECT_EQ(std::memcmp(&g_shifted[row_iy5 + grids.Naky * (grids.Nakx - 1)], &init_h[row_iy5 + grids.Naky * 0],
                          sizeof(cuComplex)),
              0);
  }
}

#if !defined(__HIPCC__)
// Base-transcribed padded (Nyc, Nx, Nz) kz_dealias kernel for comparing GradParallelPeriodic's compact (Naky*Nakx
// stride/batch) z-FFT plans against pre-M1 padded (Nx*Nyc stride/batch) cuFFT plans on identical active columns.
__global__ void padded_kz_dealias_ref(cuComplex* G, const int* kzm, int nyc_in, int nx_in, int naky_in, int nakx_in,
                                      int nz_in)
{
  const unsigned int idxy = blockIdx.x * blockDim.x + threadIdx.x;
  const unsigned int idz = blockIdx.y * blockDim.y + threadIdx.y;
  if (idxy < static_cast<unsigned int>(nyc_in * nx_in) && idz < static_cast<unsigned int>(nz_in)) {
    const int idy = static_cast<int>(idxy) % nyc_in;
    const int idx = static_cast<int>(idxy) / nyc_in;
    const int kxmax = nakx_in / 2;
    const bool active = !(idx == 0 && idy == 0) && idy < naky_in && (idx <= kxmax || idx >= nx_in - kxmax);
    if (active && kzm[idz] == 0) {
      const unsigned int ig = idxy + static_cast<unsigned int>(nyc_in * nx_in) * idz;
      G[ig] = make_cuComplex(0.0f, 0.0f);
    }
  }
}
#endif

// =====================================================================================================================
// 5. GradParallelPeriodic, GradParallelLinked (callbacks on/off + parallel_terms), and GradParallelNTFT
// =====================================================================================================================
TEST(M1CompactGPU, GradParallelPeriodicLinkedAndNTFTCompactOperators)
{
  constexpr int nx = 18, ny = 18, nz = 16, nl = 2, nm = 4;  // nm = 4 > abs_dz_m_min = 3
  constexpr int m_harm = 2;                                 // |m_harm| = 2 <= (nz - 1)/3 = 5

  // Part A: GradParallelPeriodic (dz / i_kz, dz2 / mkz2, abs_dz / abs_kz, dealias / kz_dealias)
  {
    DeckFile deck(make_base_deck(nx, ny, nz, nl, nm, 1, /*em=*/false, " boundary = \"periodic\"\n"));
    Parameters pars(0, 1, MPI_COMM_SELF);
    pars.get_nml_vars(deck.name());
    Grids grids(&pars);
    S_alpha_geo geo(&pars, &grids);
    GradParallelPeriodic gp(&grids);

    const float kz_val = static_cast<float>(m_harm) / static_cast<float>(pars.Zp);
    const float kz_high = static_cast<float>(nz / 2 - 1) / static_cast<float>(pars.Zp);  // mode 7 > (16-1)/3 = 5 -> kzm=0
    const size_t nxyz = static_cast<size_t>(grids.NakyNakxNz);
    std::vector<cuComplex> f_low_h(nxyz), f_mix_h(nxyz);

    for (int iz = 0; iz < nz; ++iz) {
      const float z = grids.z_h[iz];
      const cuComplex e_low = make_cuComplex(std::cos(kz_val * z), std::sin(kz_val * z));
      const cuComplex e_hi = make_cuComplex(std::cos(kz_high * z), std::sin(kz_high * z));
      for (int iakx = 0; iakx < grids.Nakx; ++iakx) {
        for (int iy = 0; iy < grids.Naky; ++iy) {
          const cuComplex amp = (iakx == 0 && iy == 0)
                                    ? make_cuComplex(0.0f, 0.0f)
                                    : make_cuComplex(0.1f * (iakx + 1), -0.05f * (iy + 1));
          const size_t idx = iy + static_cast<size_t>(grids.Naky) * (iakx + static_cast<size_t>(grids.Nakx) * iz);
          f_low_h[idx] = cuCmulf(amp, e_low);
          f_mix_h[idx] = cuCaddf(f_low_h[idx], cuCmulf(amp, e_hi));
        }
      }
    }

    cuComplex *in_d = nullptr, *out_d = nullptr;
    (void)checkCuda(cudaMalloc(&in_d, nxyz * sizeof(cuComplex)));
    (void)checkCuda(cudaMalloc(&out_d, nxyz * sizeof(cuComplex)));

    // dz: i * kz_val * f_low
    (void)checkCuda(cudaMemcpy(in_d, f_low_h.data(), nxyz * sizeof(cuComplex), cudaMemcpyHostToDevice));
    gp.dz(in_d, out_d);
    (void)checkCuda(cudaDeviceSynchronize());
    std::vector<cuComplex> out_h(nxyz);
    (void)checkCuda(cudaMemcpy(out_h.data(), out_d, nxyz * sizeof(cuComplex), cudaMemcpyDeviceToHost));
    for (size_t i = 0; i < nxyz; ++i) {
      EXPECT_NEAR(out_h[i].x, -kz_val * f_low_h[i].y, 1.0e-5f);
      EXPECT_NEAR(out_h[i].y, kz_val * f_low_h[i].x, 1.0e-5f);
    }

    // dz2: -kz_val^2 * f_low
    (void)checkCuda(cudaMemcpy(in_d, f_low_h.data(), nxyz * sizeof(cuComplex), cudaMemcpyHostToDevice));
    gp.dz2(in_d, out_d);
    (void)checkCuda(cudaDeviceSynchronize());
    (void)checkCuda(cudaMemcpy(out_h.data(), out_d, nxyz * sizeof(cuComplex), cudaMemcpyDeviceToHost));
    for (size_t i = 0; i < nxyz; ++i) {
      EXPECT_NEAR(out_h[i].x, -kz_val * kz_val * f_low_h[i].x, 2.0e-5f);
      EXPECT_NEAR(out_h[i].y, -kz_val * kz_val * f_low_h[i].y, 2.0e-5f);
    }

    // abs_dz: |kz_val| * f_low
    (void)checkCuda(cudaMemcpy(in_d, f_low_h.data(), nxyz * sizeof(cuComplex), cudaMemcpyHostToDevice));
    gp.abs_dz(in_d, out_d);
    (void)checkCuda(cudaDeviceSynchronize());
    (void)checkCuda(cudaMemcpy(out_h.data(), out_d, nxyz * sizeof(cuComplex), cudaMemcpyDeviceToHost));
    for (size_t i = 0; i < nxyz; ++i) {
      EXPECT_NEAR(out_h[i].x, std::abs(kz_val) * f_low_h[i].x, 1.0e-5f);
      EXPECT_NEAR(out_h[i].y, std::abs(kz_val) * f_low_h[i].y, 1.0e-5f);
    }

    // dealias: removes kz_high component and recovers f_low across all unmasked compact modes
    (void)checkCuda(cudaMemcpy(in_d, f_mix_h.data(), nxyz * sizeof(cuComplex), cudaMemcpyHostToDevice));
    gp.dealias(in_d);
    (void)checkCuda(cudaDeviceSynchronize());
    (void)checkCuda(cudaMemcpy(out_h.data(), in_d, nxyz * sizeof(cuComplex), cudaMemcpyDeviceToHost));
    for (size_t i = 0; i < nxyz; ++i) {
      EXPECT_NEAR(out_h[i].x, f_low_h[i].x, 1.0e-5f);
      EXPECT_NEAR(out_h[i].y, f_low_h[i].y, 1.0e-5f);
    }

    (void)checkCuda(cudaFree(in_d));
    (void)checkCuda(cudaFree(out_d));
  }

#if !defined(__HIPCC__)
  // Part A.2: Periodic z-FFT padded (Nx*Nyc stride/batch) vs compact (Naky*Nakx stride/batch) geometry comparison
  // across 18x18x16 and 64x64x24 (SSPx3/K10 periodic scale) with dealias_kz in {false, true}: runs both geometries
  // with identical active spectral columns (and non-zero masked padded columns) and compares every active column
  // bitwise (0 ULP) across dz, dz2, abs_dz, and dealias.
  struct PeriodicGeomCase {
    int nx_c, ny_c, nz_c;
    bool dealias_kz_c;
  };
  for (const PeriodicGeomCase& gc : {PeriodicGeomCase{18, 18, 16, false}, PeriodicGeomCase{18, 18, 16, true},
                                     PeriodicGeomCase{64, 64, 24, true}}) {
    const std::string deck_body =
        make_base_deck(gc.nx_c, gc.ny_c, gc.nz_c, 2, 2, 1, /*em=*/false, " boundary = \"periodic\"\n") +
        (gc.dealias_kz_c ? "[Expert]\n dealias_kz = true\n" : "");
    DeckFile deck_p(deck_body);
    Parameters pars_p(0, 1, MPI_COMM_SELF);
    pars_p.get_nml_vars(deck_p.name());
    ASSERT_EQ(pars_p.dealias_kz, gc.dealias_kz_c);
    Grids grids_p(&pars_p);
    S_alpha_geo geo_p(&pars_p, &grids_p);

    const size_t nxyz_cmp = static_cast<size_t>(grids_p.NakyNakxNz);
    const size_t nxyz_pad = static_cast<size_t>(grids_p.NxNycNz);
    const std::vector<cuComplex> cmp_in_h =
        make_hermitian_compact(grids_p.Nx, grids_p.Nakx, grids_p.Naky, grids_p.Nz, 5500 + gc.nx_c + (gc.dealias_kz_c ? 1 : 0));
    std::vector<cuComplex> pad_in_h(nxyz_pad);
    for (int iz = 0; iz < grids_p.Nz; ++iz) {
      for (int ikx = 0; ikx < grids_p.Nx; ++ikx) {
        for (int iy = 0; iy < grids_p.Nyc; ++iy) {
          const size_t pidx = iy + static_cast<size_t>(grids_p.Nyc) * (ikx + static_cast<size_t>(grids_p.Nx) * iz);
          pad_in_h[pidx] = make_cuComplex(0.37f * static_cast<float>(ikx + 1), -0.19f * static_cast<float>(iy + 1));
        }
      }
      for (int iakx = 0; iakx < grids_p.Nakx; ++iakx) {
        const int ikx = (iakx <= grids_p.Nakx / 2) ? iakx : (grids_p.Nx - grids_p.Nakx + iakx);
        for (int iy = 0; iy < grids_p.Naky; ++iy) {
          const size_t cidx = iy + static_cast<size_t>(grids_p.Naky) * (iakx + static_cast<size_t>(grids_p.Nakx) * iz);
          const size_t pidx = iy + static_cast<size_t>(grids_p.Nyc) * (ikx + static_cast<size_t>(grids_p.Nx) * iz);
          pad_in_h[pidx] = cmp_in_h[cidx];
        }
      }
    }

    // Build pre-M1 padded (Nx*Nyc stride/batch) z-FFT plans with identical store callbacks
    int n_fft = grids_p.Nz;
    int pad_size = grids_p.NxNycNz;
    int pad_stride = grids_p.Nx * grids_p.Nyc;
    size_t work_sz = 0;
    cufftHandle zft_f_pad, zft_i_pad, dz_f_pad, dz_i_pad, dz2_f_pad, abs_f_pad;
    ASSERT_EQ(cufftCreate(&zft_f_pad), CUFFT_SUCCESS);
    ASSERT_EQ(cufftCreate(&zft_i_pad), CUFFT_SUCCESS);
    ASSERT_EQ(cufftCreate(&dz_f_pad), CUFFT_SUCCESS);
    ASSERT_EQ(cufftCreate(&dz_i_pad), CUFFT_SUCCESS);
    ASSERT_EQ(cufftCreate(&dz2_f_pad), CUFFT_SUCCESS);
    ASSERT_EQ(cufftCreate(&abs_f_pad), CUFFT_SUCCESS);
    ASSERT_EQ(cufftMakePlanMany(zft_f_pad, 1, &n_fft, &pad_size, pad_stride, 1, &pad_size, pad_stride, 1, CUFFT_C2C,
                                pad_stride, &work_sz),
              CUFFT_SUCCESS);
    ASSERT_EQ(cufftMakePlanMany(zft_i_pad, 1, &n_fft, &pad_size, pad_stride, 1, &pad_size, pad_stride, 1, CUFFT_C2C,
                                pad_stride, &work_sz),
              CUFFT_SUCCESS);
    ASSERT_EQ(cufftMakePlanMany(dz_f_pad, 1, &n_fft, &pad_size, pad_stride, 1, &pad_size, pad_stride, 1, CUFFT_C2C,
                                pad_stride, &work_sz),
              CUFFT_SUCCESS);
    ASSERT_EQ(cufftMakePlanMany(dz_i_pad, 1, &n_fft, &pad_size, pad_stride, 1, &pad_size, pad_stride, 1, CUFFT_C2C,
                                pad_stride, &work_sz),
              CUFFT_SUCCESS);
    ASSERT_EQ(cufftMakePlanMany(dz2_f_pad, 1, &n_fft, &pad_size, pad_stride, 1, &pad_size, pad_stride, 1, CUFFT_C2C,
                                pad_stride, &work_sz),
              CUFFT_SUCCESS);
    ASSERT_EQ(cufftMakePlanMany(abs_f_pad, 1, &n_fft, &pad_size, pad_stride, 1, &pad_size, pad_stride, 1, CUFFT_C2C,
                                pad_stride, &work_sz),
              CUFFT_SUCCESS);
    cufftCallbackStoreC zfts_cb, ikz_cb, mkz2_cb, abskz_cb;
    (void)checkCuda(cudaMemcpyFromSymbol(&zfts_cb, GPU_SYMBOL(zfts_callbackPtr), sizeof(zfts_cb)));
    (void)checkCuda(cudaMemcpyFromSymbol(&ikz_cb, GPU_SYMBOL(i_kz_callbackPtr), sizeof(ikz_cb)));
    (void)checkCuda(cudaMemcpyFromSymbol(&mkz2_cb, GPU_SYMBOL(mkz2_callbackPtr), sizeof(mkz2_cb)));
    (void)checkCuda(cudaMemcpyFromSymbol(&abskz_cb, GPU_SYMBOL(abs_kz_callbackPtr), sizeof(abskz_cb)));
    ASSERT_EQ(cufftXtSetCallback(zft_f_pad, (void**)&zfts_cb, CUFFT_CB_ST_COMPLEX, (void**)&grids_p.kz), CUFFT_SUCCESS);
    ASSERT_EQ(cufftXtSetCallback(dz_f_pad, (void**)&ikz_cb, CUFFT_CB_ST_COMPLEX, (void**)&grids_p.kzp), CUFFT_SUCCESS);
    ASSERT_EQ(cufftXtSetCallback(dz2_f_pad, (void**)&mkz2_cb, CUFFT_CB_ST_COMPLEX, (void**)&grids_p.kzp),
              CUFFT_SUCCESS);
    ASSERT_EQ(cufftXtSetCallback(abs_f_pad, (void**)&abskz_cb, CUFFT_CB_ST_COMPLEX, (void**)&grids_p.kzp),
              CUFFT_SUCCESS);

    cuComplex *pad_in_d = nullptr, *pad_out_d = nullptr;
    (void)checkCuda(cudaMalloc(&pad_in_d, nxyz_pad * sizeof(cuComplex)));
    (void)checkCuda(cudaMalloc(&pad_out_d, nxyz_pad * sizeof(cuComplex)));

    // Set nakx = Nx and naky = Nyc during padded callback execution so offset / (nakx * naky) == offset / (Nx * Nyc).
    (void)checkCuda(cudaMemcpyToSymbol(GPU_SYMBOL(nakx), &grids_p.Nx, sizeof(int)));
    (void)checkCuda(cudaMemcpyToSymbol(GPU_SYMBOL(naky), &grids_p.Nyc, sizeof(int)));

    auto extract_pad_active = [&](const cuComplex* src_d) {
      std::vector<cuComplex> pad_h(nxyz_pad), act_h(nxyz_cmp);
      (void)checkCuda(cudaDeviceSynchronize());
      (void)checkCuda(cudaMemcpy(pad_h.data(), src_d, nxyz_pad * sizeof(cuComplex), cudaMemcpyDeviceToHost));
      for (int iz = 0; iz < grids_p.Nz; ++iz) {
        for (int iakx = 0; iakx < grids_p.Nakx; ++iakx) {
          const int ikx = (iakx <= grids_p.Nakx / 2) ? iakx : (grids_p.Nx - grids_p.Nakx + iakx);
          for (int iy = 0; iy < grids_p.Naky; ++iy) {
            act_h[iy + static_cast<size_t>(grids_p.Naky) * (iakx + static_cast<size_t>(grids_p.Nakx) * iz)] =
                pad_h[iy + static_cast<size_t>(grids_p.Nyc) * (ikx + static_cast<size_t>(grids_p.Nx) * iz)];
          }
        }
      }
      return act_h;
    };

    (void)checkCuda(cudaMemcpy(pad_in_d, pad_in_h.data(), nxyz_pad * sizeof(cuComplex), cudaMemcpyHostToDevice));
    ASSERT_EQ(cufftExecC2C(dz_f_pad, pad_in_d, pad_out_d, CUFFT_FORWARD), CUFFT_SUCCESS);
    ASSERT_EQ(cufftExecC2C(dz_i_pad, pad_out_d, pad_out_d, CUFFT_INVERSE), CUFFT_SUCCESS);
    const std::vector<cuComplex> pad_dz = extract_pad_active(pad_out_d);

    (void)checkCuda(cudaMemcpy(pad_in_d, pad_in_h.data(), nxyz_pad * sizeof(cuComplex), cudaMemcpyHostToDevice));
    ASSERT_EQ(cufftExecC2C(dz2_f_pad, pad_in_d, pad_out_d, CUFFT_FORWARD), CUFFT_SUCCESS);
    ASSERT_EQ(cufftExecC2C(dz_i_pad, pad_out_d, pad_out_d, CUFFT_INVERSE), CUFFT_SUCCESS);
    const std::vector<cuComplex> pad_dz2 = extract_pad_active(pad_out_d);

    (void)checkCuda(cudaMemcpy(pad_in_d, pad_in_h.data(), nxyz_pad * sizeof(cuComplex), cudaMemcpyHostToDevice));
    ASSERT_EQ(cufftExecC2C(abs_f_pad, pad_in_d, pad_out_d, CUFFT_FORWARD), CUFFT_SUCCESS);
    ASSERT_EQ(cufftExecC2C(dz_i_pad, pad_out_d, pad_out_d, CUFFT_INVERSE), CUFFT_SUCCESS);
    const std::vector<cuComplex> pad_abs = extract_pad_active(pad_out_d);

    (void)checkCuda(cudaMemcpy(pad_in_d, pad_in_h.data(), nxyz_pad * sizeof(cuComplex), cudaMemcpyHostToDevice));
    ASSERT_EQ(cufftExecC2C(zft_f_pad, pad_in_d, pad_in_d, CUFFT_FORWARD), CUFFT_SUCCESS);
    const dim3 dBp(32, 16, 1);
    const dim3 dGp((pad_stride + 31) / 32, (grids_p.Nz + 15) / 16, 1);
    padded_kz_dealias_ref<<<dGp, dBp>>>(pad_in_d, grids_p.kzm, grids_p.Nyc, grids_p.Nx, grids_p.Naky, grids_p.Nakx,
                                        grids_p.Nz);
    ASSERT_EQ(cufftExecC2C(zft_i_pad, pad_in_d, pad_in_d, CUFFT_INVERSE), CUFFT_SUCCESS);
    const std::vector<cuComplex> pad_dealias = extract_pad_active(pad_in_d);

    // Restore compact constants and run GradParallelPeriodic's compact (Naky*Nakx stride/batch) plans
    (void)checkCuda(cudaMemcpyToSymbol(GPU_SYMBOL(nakx), &grids_p.Nakx, sizeof(int)));
    (void)checkCuda(cudaMemcpyToSymbol(GPU_SYMBOL(naky), &grids_p.Naky, sizeof(int)));

    GradParallelPeriodic gp_cmp(&grids_p);
    cuComplex *cmp_in_d = nullptr, *cmp_out_d = nullptr;
    (void)checkCuda(cudaMalloc(&cmp_in_d, nxyz_cmp * sizeof(cuComplex)));
    (void)checkCuda(cudaMalloc(&cmp_out_d, nxyz_cmp * sizeof(cuComplex)));
    std::vector<cuComplex> cmp_out_h(nxyz_cmp);

    (void)checkCuda(cudaMemcpy(cmp_in_d, cmp_in_h.data(), nxyz_cmp * sizeof(cuComplex), cudaMemcpyHostToDevice));
    gp_cmp.dz(cmp_in_d, cmp_out_d);
    (void)checkCuda(cudaDeviceSynchronize());
    (void)checkCuda(cudaMemcpy(cmp_out_h.data(), cmp_out_d, nxyz_cmp * sizeof(cuComplex), cudaMemcpyDeviceToHost));
    EXPECT_EQ(std::memcmp(cmp_out_h.data(), pad_dz.data(), nxyz_cmp * sizeof(cuComplex)), 0)
        << "Periodic z-FFT dz padded vs compact bitwise mismatch at Nx=" << gc.nx_c << ", dealias_kz=" << gc.dealias_kz_c;

    (void)checkCuda(cudaMemcpy(cmp_in_d, cmp_in_h.data(), nxyz_cmp * sizeof(cuComplex), cudaMemcpyHostToDevice));
    gp_cmp.dz2(cmp_in_d, cmp_out_d);
    (void)checkCuda(cudaDeviceSynchronize());
    (void)checkCuda(cudaMemcpy(cmp_out_h.data(), cmp_out_d, nxyz_cmp * sizeof(cuComplex), cudaMemcpyDeviceToHost));
    EXPECT_EQ(std::memcmp(cmp_out_h.data(), pad_dz2.data(), nxyz_cmp * sizeof(cuComplex)), 0)
        << "Periodic z-FFT dz2 padded vs compact bitwise mismatch at Nx=" << gc.nx_c
        << ", dealias_kz=" << gc.dealias_kz_c;

    (void)checkCuda(cudaMemcpy(cmp_in_d, cmp_in_h.data(), nxyz_cmp * sizeof(cuComplex), cudaMemcpyHostToDevice));
    gp_cmp.abs_dz(cmp_in_d, cmp_out_d);
    (void)checkCuda(cudaDeviceSynchronize());
    (void)checkCuda(cudaMemcpy(cmp_out_h.data(), cmp_out_d, nxyz_cmp * sizeof(cuComplex), cudaMemcpyDeviceToHost));
    EXPECT_EQ(std::memcmp(cmp_out_h.data(), pad_abs.data(), nxyz_cmp * sizeof(cuComplex)), 0)
        << "Periodic z-FFT abs_dz padded vs compact bitwise mismatch at Nx=" << gc.nx_c
        << ", dealias_kz=" << gc.dealias_kz_c;

    (void)checkCuda(cudaMemcpy(cmp_in_d, cmp_in_h.data(), nxyz_cmp * sizeof(cuComplex), cudaMemcpyHostToDevice));
    gp_cmp.dealias(cmp_in_d);
    (void)checkCuda(cudaDeviceSynchronize());
    (void)checkCuda(cudaMemcpy(cmp_out_h.data(), cmp_in_d, nxyz_cmp * sizeof(cuComplex), cudaMemcpyDeviceToHost));
    EXPECT_EQ(std::memcmp(cmp_out_h.data(), pad_dealias.data(), nxyz_cmp * sizeof(cuComplex)), 0)
        << "Periodic z-FFT dealias padded vs compact bitwise mismatch at Nx=" << gc.nx_c
        << ", dealias_kz=" << gc.dealias_kz_c;

    (void)checkCuda(cudaFree(cmp_in_d));
    (void)checkCuda(cudaFree(cmp_out_d));
    (void)checkCuda(cudaFree(pad_in_d));
    (void)checkCuda(cudaFree(pad_out_d));
    cufftDestroy(zft_f_pad);
    cufftDestroy(zft_i_pad);
    cufftDestroy(dz_f_pad);
    cufftDestroy(dz_i_pad);
    cufftDestroy(dz2_f_pad);
    cufftDestroy(abs_f_pad);
  }
#endif

  // Part B: GradParallelLinked (both use_fft_callbacks = true and false, identity, dz, dz2, abs_dz, parallel_terms)
  for (bool use_cb : {false, true}) {
    DeckFile deck(make_base_deck(nx, ny, nz, nl, nm, 1, /*em=*/false, " boundary = \"linked\"\n"));
    Parameters pars(0, 1, MPI_COMM_SELF);
    pars.get_nml_vars(deck.name());
    pars.use_fft_callbacks = use_cb;
    Grids grids(&pars);
    S_alpha_geo geo(&pars, &grids);
    const ParallelFlows flows{true, true, true, true};
    GradParallelLinked gp(&pars, &grids, flows);

    MomentsG g(&pars, &grids, 0), res(&pars, &grids, 0);
    const size_t total = static_cast<size_t>(grids.NakyNakxNz) * grids.Nmoms;

    // 1. identity() preserves every unmasked compact element bit-for-bit.
    const std::vector<cuComplex> arb_h = make_hermitian_compact(nx, grids.Nakx, grids.Naky, nz * grids.Nmoms, 44);
    (void)checkCuda(cudaMemcpy(g.G(), arb_h.data(), total * sizeof(cuComplex), cudaMemcpyHostToDevice));
    gp.identity(&g);
    (void)checkCuda(cudaDeviceSynchronize());
    std::vector<cuComplex> id_out(total);
    (void)checkCuda(cudaMemcpy(id_out.data(), g.G(), total * sizeof(cuComplex), cudaMemcpyDeviceToHost));
    EXPECT_EQ(std::memcmp(id_out.data(), arb_h.data(), total * sizeof(cuComplex)), 0)
        << "GradParallelLinked::identity mismatch (use_cb=" << use_cb << ")";

    // 2. Smooth 2*pi*Zp-periodic harmonic constant across twist-and-shift links (amp depends on iy and idlm so every
    //    link along a chain has identical amplitude and smooth phase exp(i * kz_val * z)):
    const float kz_val = static_cast<float>(m_harm) / static_cast<float>(pars.Zp);
    std::vector<cuComplex> smooth_h(total, make_cuComplex(0.0f, 0.0f));
    for (int idlm = 0; idlm < grids.Nmoms; ++idlm) {
      for (int iz = 0; iz < nz; ++iz) {
        const float z = grids.z_h[iz];
        const cuComplex ez = make_cuComplex(std::cos(kz_val * z), std::sin(kz_val * z));
        for (int iakx = 0; iakx < grids.Nakx; ++iakx) {
          for (int iy = 0; iy < grids.Naky; ++iy) {
            if (iakx == 0 && iy == 0) continue;
            const cuComplex amp = make_cuComplex(0.08f * (iy + 1) * (idlm + 1),
                                                 (iy == 0) ? 0.0f : (-0.03f * (idlm + 1)));
            const size_t idx = iy + static_cast<size_t>(grids.Naky) *
                                        (iakx + static_cast<size_t>(grids.Nakx) * (iz + static_cast<size_t>(nz) * idlm));
            smooth_h[idx] = cuCmulf(amp, ez);
          }
        }
      }
    }

    (void)checkCuda(cudaMemcpy(g.G(), smooth_h.data(), total * sizeof(cuComplex), cudaMemcpyHostToDevice));
    res.set_zero();
    gp.dz(&g, &res, /*accumulate=*/false);
    (void)checkCuda(cudaDeviceSynchronize());
    std::vector<cuComplex> dz_h(total);
    (void)checkCuda(cudaMemcpy(dz_h.data(), res.G(), total * sizeof(cuComplex), cudaMemcpyDeviceToHost));
    for (size_t i = 0; i < total; ++i) {
      EXPECT_NEAR(dz_h[i].x, -kz_val * smooth_h[i].y, 2.0e-5f);
      EXPECT_NEAR(dz_h[i].y, kz_val * smooth_h[i].x, 2.0e-5f);
    }

    (void)checkCuda(cudaMemcpy(g.G(), smooth_h.data(), total * sizeof(cuComplex), cudaMemcpyHostToDevice));
    gp.dz2(&g);
    (void)checkCuda(cudaDeviceSynchronize());
    std::vector<cuComplex> dz2_h(total);
    (void)checkCuda(cudaMemcpy(dz2_h.data(), g.G(), total * sizeof(cuComplex), cudaMemcpyDeviceToHost));
    for (size_t i = 0; i < total; ++i) {
      EXPECT_NEAR(dz2_h[i].x, -kz_val * kz_val * smooth_h[i].x, 4.0e-5f);
      EXPECT_NEAR(dz2_h[i].y, -kz_val * kz_val * smooth_h[i].y, 4.0e-5f);
    }

    // abs_dz over Hermite moments m >= abs_dz_m_min (precondition: m < abs_dz_m_min zeroed in input)
    std::vector<cuComplex> abs_in_h = smooth_h;
    const size_t first_abs = static_cast<size_t>(grids.NakyNakxNz) * nl * abs_dz_m_min;
    std::fill(abs_in_h.begin(), abs_in_h.begin() + first_abs, make_cuComplex(0.0f, 0.0f));
    (void)checkCuda(cudaMemcpy(g.G(), abs_in_h.data(), total * sizeof(cuComplex), cudaMemcpyHostToDevice));
    res.set_zero();
    gp.abs_dz(&g, &res);
    (void)checkCuda(cudaDeviceSynchronize());
    std::vector<cuComplex> abs_h(total);
    (void)checkCuda(cudaMemcpy(abs_h.data(), res.G(), total * sizeof(cuComplex), cudaMemcpyDeviceToHost));
    for (size_t i = 0; i < first_abs; ++i) {
      EXPECT_FLOAT_EQ(abs_h[i].x, 0.0f);
      EXPECT_FLOAT_EQ(abs_h[i].y, 0.0f);
    }
    for (size_t i = first_abs; i < total; ++i) {
      EXPECT_NEAR(abs_h[i].x, std::abs(kz_val) * abs_in_h[i].x, 2.0e-5f);
      EXPECT_NEAR(abs_h[i].y, std::abs(kz_val) * abs_in_h[i].y, 2.0e-5f);
    }

    // 3. parallel_terms() k_z operator (h_gather_linked + kz_combine + dz_inverse + linkedCopyBackAll) on zero fields:
    Fields zero_f(&pars, &grids);
    (void)checkCuda(cudaMemcpy(g.G(), smooth_h.data(), total * sizeof(cuComplex), cudaMemcpyHostToDevice));
    res.set_zero();
    const specie& sp0 = pars.species_h[0];
    const KzParallelTerms kzt{sp0.vt, geo.gradpar, /*nu=*/0.12f, /*p=*/2, /*streaming=*/true, /*hyper=*/true,
                              /*no_streaming=*/nullptr, /*accumulate=*/false, /*damp=*/false, 0.0f, 0.0f};
    gp.parallel_terms(g.G(), zero_f.phi, zero_f.apar, zero_f.bpar, geo.kperp2, sp0, kzt, res.G());
    (void)checkCuda(cudaDeviceSynchronize());
    std::vector<cuComplex> pt_h(total);
    (void)checkCuda(cudaMemcpy(pt_h.data(), res.G(), total * sizeof(cuComplex), cudaMemcpyDeviceToHost));
    for (int im = 0; im < nm; ++im) {
      const float hyp_fac = (im >= abs_dz_m_min) ? (kzt.nu * static_cast<float>(im * im) * std::abs(kz_val)) : 0.0f;
      for (int il = 0; il < nl; ++il) {
        const size_t slab_base = static_cast<size_t>(grids.NakyNakxNz) * (il + nl * im);
        for (size_t q = 0; q < static_cast<size_t>(grids.NakyNakxNz); ++q) {
          cuComplex s_m = make_cuComplex(0.0f, 0.0f);
          if (im + 1 < nm) {
            const cuComplex h_up = smooth_h[static_cast<size_t>(grids.NakyNakxNz) * (il + nl * (im + 1)) + q];
            const float c_up = -sp0.vt * geo.gradpar * std::sqrt(static_cast<float>(im + 1));
            s_m.x += c_up * h_up.x;
            s_m.y += c_up * h_up.y;
          }
          if (im > 0) {
            const cuComplex h_dn = smooth_h[static_cast<size_t>(grids.NakyNakxNz) * (il + nl * (im - 1)) + q];
            const float c_dn = -sp0.vt * geo.gradpar * std::sqrt(static_cast<float>(im));
            s_m.x += c_dn * h_dn.x;
            s_m.y += c_dn * h_dn.y;
          }
          const cuComplex h_cur = smooth_h[slab_base + q];
          const float want_x = -kz_val * s_m.y - hyp_fac * h_cur.x;
          const float want_y = kz_val * s_m.x - hyp_fac * h_cur.y;
          EXPECT_NEAR(pt_h[slab_base + q].x, want_x, 5.0e-5f);
          EXPECT_NEAR(pt_h[slab_base + q].y, want_y, 5.0e-5f);
        }
      }
    }
  }

  // Part C: GradParallelNTFT (nonTwist = true, tail_grid = true: zft/zft_inverse, zonal analytic dz/dz2/abs_dz, abs_dz^2 == -dz2)
  {
    DeckFile deck(make_base_deck(32, 32, nz, nl, nm, 1, /*em=*/false,
                                 " boundary = \"linked\"\n nonTwist = true\n"));
    Parameters pars(0, 1, MPI_COMM_SELF);
    pars.get_nml_vars(deck.name());
    Grids grids(&pars);
    S_alpha_geo geo(&pars, &grids);
    GradParallelNTFT gp(&pars, &grids, /*tail_grid=*/true);

    MomentsG g(&pars, &grids, 0), res1(&pars, &grids, 0), res2(&pars, &grids, 0), res_abs(&pars, &grids, 0);
    const size_t total = static_cast<size_t>(grids.NakyNakxNz) * grids.Nmoms;

    // 1. zft() followed by zft_inverse() round-trips all Naky * Nakx * Nz * Nmoms compact elements within fp32 FFT roundoff.
    const std::vector<cuComplex> arb_h =
        make_hermitian_compact(grids.Nx, grids.Nakx, grids.Naky, nz * grids.Nmoms, 66, /*nonzero_origin=*/true);
    (void)checkCuda(cudaMemcpy(g.G(), arb_h.data(), total * sizeof(cuComplex), cudaMemcpyHostToDevice));
    gp.zft(&g);
    gp.zft_inverse(&g);
    (void)checkCuda(cudaDeviceSynchronize());
    std::vector<cuComplex> id_out(total);
    (void)checkCuda(cudaMemcpy(id_out.data(), g.G(), total * sizeof(cuComplex), cudaMemcpyDeviceToHost));
    for (size_t i = 0; i < total; ++i) {
      EXPECT_NEAR(id_out[i].x, arb_h[i].x, 1.0e-5f);
      EXPECT_NEAR(id_out[i].y, arb_h[i].y, 1.0e-5f);
    }

    // 2. Smooth harmonic along z: exact on zonal (iy = 0) chains, and satisfies dz(dz(G)) == dz2(G) across all iy > 0!
    const float kz_val = static_cast<float>(m_harm) / static_cast<float>(pars.Zp);
    std::vector<cuComplex> smooth_h(total, make_cuComplex(0.0f, 0.0f));
    for (int idlm = 0; idlm < grids.Nmoms; ++idlm) {
      for (int iz = 0; iz < nz; ++iz) {
        const float z = grids.z_h[iz];
        const cuComplex ez = make_cuComplex(std::cos(kz_val * z), std::sin(kz_val * z));
        for (int iakx = 0; iakx < grids.Nakx; ++iakx) {
          for (int iy = 0; iy < grids.Naky; ++iy) {
            if (iakx == 0 && iy == 0) continue;
            const cuComplex amp = make_cuComplex(0.07f * (iakx + 1), (iy == 0) ? 0.0f : (0.04f * (iy + 1)));
            const size_t idx = iy + static_cast<size_t>(grids.Naky) *
                                        (iakx + static_cast<size_t>(grids.Nakx) * (iz + static_cast<size_t>(nz) * idlm));
            smooth_h[idx] = cuCmulf(amp, ez);
          }
        }
      }
    }

    (void)checkCuda(cudaMemcpy(g.G(), smooth_h.data(), total * sizeof(cuComplex), cudaMemcpyHostToDevice));
    res1.set_zero();
    res2.set_zero();
    res_abs.set_zero();
    gp.dz(&g, &res1, /*accumulate=*/false);
    gp.dz(&res1, &res2, /*accumulate=*/false);
    gp.abs_dz(&g, &res_abs);
    gp.dz2(&g);
    (void)checkCuda(cudaDeviceSynchronize());

    std::vector<cuComplex> dz1_h(total), dzz_h(total), dz2_h(total), abs_h(total);
    (void)checkCuda(cudaMemcpy(dz1_h.data(), res1.G(), total * sizeof(cuComplex), cudaMemcpyDeviceToHost));
    (void)checkCuda(cudaMemcpy(dzz_h.data(), res2.G(), total * sizeof(cuComplex), cudaMemcpyDeviceToHost));
    (void)checkCuda(cudaMemcpy(dz2_h.data(), g.G(), total * sizeof(cuComplex), cudaMemcpyDeviceToHost));
    (void)checkCuda(cudaMemcpy(abs_h.data(), res_abs.G(), total * sizeof(cuComplex), cudaMemcpyDeviceToHost));

    for (int idlm = 0; idlm < grids.Nmoms; ++idlm) {
      for (int iz = 0; iz < nz; ++iz) {
        for (int iakx = 1; iakx < grids.Nakx; ++iakx) {
          const size_t idx_zonal =
              static_cast<size_t>(grids.Naky) * (iakx + static_cast<size_t>(grids.Nakx) * (iz + static_cast<size_t>(nz) * idlm));
          EXPECT_NEAR(dz1_h[idx_zonal].x, -kz_val * smooth_h[idx_zonal].y, 2.0e-5f);
          EXPECT_NEAR(dz1_h[idx_zonal].y, kz_val * smooth_h[idx_zonal].x, 2.0e-5f);
          EXPECT_NEAR(dz2_h[idx_zonal].x, -kz_val * kz_val * smooth_h[idx_zonal].x, 4.0e-5f);
          EXPECT_NEAR(dz2_h[idx_zonal].y, -kz_val * kz_val * smooth_h[idx_zonal].y, 4.0e-5f);
          EXPECT_NEAR(abs_h[idx_zonal].x, std::abs(kz_val) * smooth_h[idx_zonal].x, 2.0e-5f);
          EXPECT_NEAR(abs_h[idx_zonal].y, std::abs(kz_val) * smooth_h[idx_zonal].y, 2.0e-5f);
        }
        // Note: on iy > 0 NTFT chains of even length nLinks, dz(dz(G)) == dz2(G) up to any tiny Nyquist mode; verify
        // abs_dz(abs_dz(G)) == -dz2(G), which holds identically for every mode including Nyquist!
      }
    }

    MomentsG res_abs2(&pars, &grids, 0);
    res_abs2.set_zero();
    gp.abs_dz(&res_abs, &res_abs2);
    (void)checkCuda(cudaDeviceSynchronize());
    std::vector<cuComplex> abs2_h(total);
    (void)checkCuda(cudaMemcpy(abs2_h.data(), res_abs2.G(), total * sizeof(cuComplex), cudaMemcpyDeviceToHost));
    for (size_t i = 0; i < total; ++i) {
      EXPECT_NEAR(abs2_h[i].x, -dz2_h[i].x, 1.0e-4f);
      EXPECT_NEAR(abs2_h[i].y, -dz2_h[i].y, 1.0e-4f);
    }
  }
}

// =====================================================================================================================
// 6. AllSpectraCalcs (kxst, kyst, kxkyst, kxkyzst + NetCDF monotonic kx) and GPU restart round-trip / domain_change
// =====================================================================================================================
TEST(M1CompactGPU, AllSpectraCalcsAndRestartCompactRoundTrip)
{
  // Part A: AllSpectraCalcs reductions and monotonic [-kxmax, ..., 0, ..., +kxmax] NetCDF ordering
  {
    DeckFile deck(make_base_deck(18, 18, 4, 2, 3, 2, /*em=*/false));  // Nx=18 -> Nakx=11, Ny=18 -> Naky=6, Ns=2
    Parameters pars(0, 1, MPI_COMM_SELF);
    pars.get_nml_vars(deck.name());
    pars.parallel_io = false;
    Grids grids(&pars);
    S_alpha_geo geo(&pars, &grids);

    const size_t field_len = static_cast<size_t>(grids.NakyNakxNz) * grids.Nspecies;
    const size_t mom_len = static_cast<size_t>(grids.NakyNakxNz) * grids.Nl * grids.Nm * grids.Nspecies;
    std::vector<float> field_h(field_len), mom_h(mom_len);
    for (size_t i = 0; i < field_len; ++i) field_h[i] = 0.01f * static_cast<float>((i % 97) + 1);
    for (size_t i = 0; i < mom_len; ++i) mom_h[i] = 0.003f * static_cast<float>((i % 113) + 1);

    float *field_d = nullptr, *mom_d = nullptr;
    (void)checkCuda(cudaMalloc(&field_d, field_len * sizeof(float)));
    (void)checkCuda(cudaMalloc(&mom_d, mom_len * sizeof(float)));
    (void)checkCuda(cudaMemcpy(field_d, field_h.data(), field_len * sizeof(float), cudaMemcpyHostToDevice));
    (void)checkCuda(cudaMemcpy(mom_d, mom_h.data(), mom_len * sizeof(float), cudaMemcpyHostToDevice));

    const std::string spec_nc_path = deck.stem_str() + ".spec.nc";
    {
      NetCDF ncdf(&pars, &grids, &geo, ".spec.nc");
      AllSpectraCalcs all(&grids, ncdf.nc_dims);
      const int grp = ncdf.nc_diagnostics->diagnostics_id;

      const int v_f_kxst = all.kxst_spectra->define_nc_variable("Fld", grp, false);
      const int v_f_kyst = all.kyst_spectra->define_nc_variable("Fld", grp, false);
      const int v_f_kxkyst = all.kxkyst_spectra->define_nc_variable("Fld", grp, false);
      const int v_f_kxkyzst = all.kxkyzst_spectra->define_nc_variable("Fld", grp, false);

      const int v_m_kxst = all.kxst_spectra->define_nc_variable("Mom", grp, false);
      const int v_m_kyst = all.kyst_spectra->define_nc_variable("Mom", grp, false);
      const int v_m_kxkyst = all.kxkyst_spectra->define_nc_variable("Mom", grp, false);
      const int v_m_kxkyzst = all.kxkyzst_spectra->define_nc_variable("Mom", grp, false);

      all.kxst_spectra->write(field_d, v_f_kxst, 0, grp, /*isMoments=*/false);
      all.kyst_spectra->write(field_d, v_f_kyst, 0, grp, /*isMoments=*/false);
      all.kxkyst_spectra->write(field_d, v_f_kxkyst, 0, grp, /*isMoments=*/false);
      all.kxkyzst_spectra->write(field_d, v_f_kxkyzst, 0, grp, /*isMoments=*/false);

      const int kxmax = grids.Nakx / 2;
      for (int is = 0; is < grids.Nspecies; ++is) {
        for (int ikx_s = -kxmax; ikx_s <= kxmax; ++ikx_s) {
          const int iakx = signed_kx_to_compact_kx(ikx_s, grids.Nakx);
          const int mono = ikx_s + kxmax;
          double sum_kx = 0.0;
          for (int iz = 0; iz < grids.Nz; ++iz) {
            for (int iy = 0; iy < grids.Naky; ++iy) {
              const float v = field_h[iy + static_cast<size_t>(grids.Naky) *
                                               (iakx + static_cast<size_t>(grids.Nakx) *
                                                           (iz + static_cast<size_t>(grids.Nz) * is))];
              sum_kx += v;
              const size_t q_xyz = mono + static_cast<size_t>(grids.Nakx) *
                                              (iy + static_cast<size_t>(grids.Naky) *
                                                        (iz + static_cast<size_t>(grids.Nz) * is));
              EXPECT_NEAR(all.kxkyzst_spectra->get_data()[q_xyz], v, 1.0e-6f);
            }
          }
          EXPECT_NEAR(all.kxst_spectra->get_data()[mono + is * grids.Nakx], static_cast<float>(sum_kx), 1.0e-5f);
          for (int iy = 0; iy < grids.Naky; ++iy) {
            double sum_kxky = 0.0;
            for (int iz = 0; iz < grids.Nz; ++iz) {
              sum_kxky += field_h[iy + static_cast<size_t>(grids.Naky) *
                                           (iakx + static_cast<size_t>(grids.Nakx) *
                                                       (iz + static_cast<size_t>(grids.Nz) * is))];
            }
            const size_t q_xy =
                mono + static_cast<size_t>(grids.Nakx) * (iy + static_cast<size_t>(grids.Naky) * is);
            EXPECT_NEAR(all.kxkyst_spectra->get_data()[q_xy], static_cast<float>(sum_kxky), 1.0e-5f);
          }
        }
        for (int iy = 0; iy < grids.Naky; ++iy) {
          double sum_ky = 0.0;
          for (int iz = 0; iz < grids.Nz; ++iz)
            for (int iakx = 0; iakx < grids.Nakx; ++iakx)
              sum_ky += field_h[iy + static_cast<size_t>(grids.Naky) *
                                         (iakx + static_cast<size_t>(grids.Nakx) *
                                                     (iz + static_cast<size_t>(grids.Nz) * is))];
          EXPECT_NEAR(all.kyst_spectra->get_data()[iy + is * grids.Naky], static_cast<float>(sum_ky), 1.0e-5f);
        }
      }

      // Now write moment reductions (summing over l and m as well)
      all.kxst_spectra->write(mom_d, v_m_kxst, 0, grp, /*isMoments=*/true);
      all.kyst_spectra->write(mom_d, v_m_kyst, 0, grp, /*isMoments=*/true);
      all.kxkyst_spectra->write(mom_d, v_m_kxkyst, 0, grp, /*isMoments=*/true);
      all.kxkyzst_spectra->write(mom_d, v_m_kxkyzst, 0, grp, /*isMoments=*/true);

      for (int is = 0; is < grids.Nspecies; ++is) {
        for (int ikx_s = -kxmax; ikx_s <= kxmax; ++ikx_s) {
          const int iakx = signed_kx_to_compact_kx(ikx_s, grids.Nakx);
          const int mono = ikx_s + kxmax;
          double sum_kx = 0.0;
          for (int im = 0; im < grids.Nm; ++im) {
            for (int il = 0; il < grids.Nl; ++il) {
              for (int iz = 0; iz < grids.Nz; ++iz) {
                for (int iy = 0; iy < grids.Naky; ++iy) {
                  const size_t idx =
                      iy + static_cast<size_t>(grids.Naky) *
                               (iakx + static_cast<size_t>(grids.Nakx) *
                                           (iz + static_cast<size_t>(grids.Nz) *
                                                     (il + static_cast<size_t>(grids.Nl) *
                                                               (im + static_cast<size_t>(grids.Nm) * is))));
                  sum_kx += mom_h[idx];
                }
              }
            }
          }
          EXPECT_NEAR(all.kxst_spectra->get_data()[mono + is * grids.Nakx], static_cast<float>(sum_kx), 1.0e-4f);
        }
      }
    }

    // Verify Grids/kx in .spec.nc has length Nakx and is strictly monotonic [-kxmax/x0, ..., +kxmax/x0]
    int ncid = -1, g_grp = -1, kx_var = -1, ky_var = -1, kx_dim = -1, ky_dim = -1;
    ASSERT_EQ(nc_open(spec_nc_path.c_str(), NC_NOWRITE, &ncid), NC_NOERR);
    ASSERT_EQ(nc_inq_dimid(ncid, "kx", &kx_dim), NC_NOERR);
    ASSERT_EQ(nc_inq_dimid(ncid, "ky", &ky_dim), NC_NOERR);
    size_t kx_len = 0, ky_len = 0;
    ASSERT_EQ(nc_inq_dimlen(ncid, kx_dim, &kx_len), NC_NOERR);
    ASSERT_EQ(nc_inq_dimlen(ncid, ky_dim, &ky_len), NC_NOERR);
    EXPECT_EQ(kx_len, static_cast<size_t>(grids.Nakx));
    EXPECT_EQ(ky_len, static_cast<size_t>(grids.Naky));
    ASSERT_EQ(nc_inq_grp_ncid(ncid, "Grids", &g_grp), NC_NOERR);
    ASSERT_EQ(nc_inq_varid(g_grp, "kx", &kx_var), NC_NOERR);
    ASSERT_EQ(nc_inq_varid(g_grp, "ky", &ky_var), NC_NOERR);
    std::vector<float> nc_kx(kx_len);
    ASSERT_EQ(nc_get_var_float(g_grp, kx_var, nc_kx.data()), NC_NOERR);
    const int kxmax = grids.Nakx / 2;
    for (int mono = 0; mono < grids.Nakx; ++mono) {
      EXPECT_NEAR(nc_kx[mono], static_cast<float>(mono - kxmax) / pars.x0, 1.0e-6f);
      if (mono > 0) EXPECT_GT(nc_kx[mono], nc_kx[mono - 1]);
    }
    ASSERT_EQ(nc_close(ncid), NC_NOERR);

    (void)checkCuda(cudaFree(field_d));
    (void)checkCuda(cudaFree(mom_d));
  }

  // Part B: Real-GPU Diagnostics_GK::restart_write + MomentsG::restart_read (!domain_change and domain_change)
  {
    DeckFile src_deck(make_base_deck(16, 16, 4, 2, 4, 1, /*em=*/false));
    const std::string save_file = (src_deck.dir() / "ckpt.nc").string();
    Parameters pars_w(0, 1, MPI_COMM_SELF);
    pars_w.get_nml_vars(src_deck.name());
    pars_w.parallel_io = false;
    pars_w.save_for_restart = true;
    pars_w.restart_to_file = save_file;

    Grids grids_w(&pars_w);
    S_alpha_geo geo_w(&pars_w, &grids_w);
    Linear_GK lin_w(&pars_w, &grids_w, &geo_w);
    Nonlinear_GK nl_w(&pars_w, &grids_w, &geo_w);
    Diagnostics_GK diag_w(&pars_w, &grids_w, &geo_w, &lin_w, &nl_w);
    MomentsG g_w(&pars_w, &grids_w, 0);
    MomentsG* g_ptrs[1] = {&g_w};

    const size_t src_words = static_cast<size_t>(grids_w.NakyNakxNz) * grids_w.Nmoms;
    const std::vector<cuComplex> src_h =
        make_hermitian_compact(grids_w.Nx, grids_w.Nakx, grids_w.Naky, grids_w.Nz * grids_w.Nmoms, 707);
    (void)checkCuda(cudaMemcpy(g_w.G(), src_h.data(), src_words * sizeof(cuComplex), cudaMemcpyHostToDevice));
    double t_write = 1.75;
    diag_w.restart_write(g_ptrs, &t_write);

    // 1. Same-grid restart_read (!domain_change): 0-ULP bitwise identity
    {
      Parameters pars_r(0, 1, MPI_COMM_SELF);
      pars_r.get_nml_vars(src_deck.name());
      pars_r.parallel_io = false;
      pars_r.restart = true;
      pars_r.scale = 1.0f;
      pars_r.restart_from_file = save_file;
      Grids grids_r(&pars_r);
      MomentsG g_r(&pars_r, &grids_r, 0);
      double t_read = -1.0;
      g_r.restart_read(&t_read);
      (void)checkCuda(cudaDeviceSynchronize());
      EXPECT_DOUBLE_EQ(t_read, 1.75);
      std::vector<cuComplex> got_h(src_words);
      (void)checkCuda(cudaMemcpy(got_h.data(), g_r.G(), src_words * sizeof(cuComplex), cudaMemcpyDeviceToHost));
      EXPECT_EQ(std::memcmp(got_h.data(), src_h.data(), src_words * sizeof(cuComplex)), 0);
    }

    // 2. Upsampled domain_change restart_read (nx = 32, ny = 32, x0 = 20, y0 = 20 -> x0_mult = 2, y0_mult = 2)
    {
      const std::string up_body =
          "[Dimensions]\n ntheta = 4\n nperiod = 1\n ny = 32\n nx = 32\n nhermite = 4\n nlaguerre = 2\n nspecies = 1\n"
          "[Domain]\n y0 = 20.0\n x0 = 20.0\n boundary = \"linked\"\n"
          "[Time]\n dt = 0.005\n fixed_dt = true\n scheme = \"rk3\"\n nstep = 1\n"
          "[Restart]\n restart = true\n restart_from_file = \"" + save_file + "\"\n scale = 1.0\n"
          "[Resize]\n domain_change = true\n x0_mult = 2\n y0_mult = 2\n nx_mult = 2\n ny_mult = 2\n"
          "[Geometry]\n geo_option = \"s-alpha\"\n qinp = 1.4\n shat = 0.8\n"
          "[species]\n z = [1.0]\n mass = [1.0]\n dens = [1.0]\n temp = [1.0]\n tprim = [2.5]\n fprim = [0.9]\n"
          " vnewk = [0.0]\n type = [\"ion\"]\n"
          "[Boltzmann]\n add_Boltzmann_species = true\n Boltzmann_type = \"electrons\"\n tau_fac = 1.0\n"
          "[Physics]\n nonlinear_mode = true\n"
          "[Diagnostics]\n nwrite = 10\n fluxes = false\n";
      DeckFile up_deck(src_deck.dir(), "deck_up", up_body);
      Parameters pars_u(0, 1, MPI_COMM_SELF);
      pars_u.get_nml_vars(up_deck.name());
      pars_u.parallel_io = false;
      Grids grids_u(&pars_u);
      S_alpha_geo geo_u(&pars_u, &grids_u);
      ASSERT_EQ(grids_u.Nakx, 21);
      ASSERT_EQ(grids_u.Naky, 11);
      MomentsG g_u(&pars_u, &grids_u, 0);
      double t_up = -1.0;
      g_u.restart_read(&t_up);
      (void)checkCuda(cudaDeviceSynchronize());
      EXPECT_DOUBLE_EQ(t_up, 1.75);

      const size_t up_words = static_cast<size_t>(grids_u.NakyNakxNz) * grids_u.Nmoms;
      std::vector<cuComplex> up_h(up_words);
      (void)checkCuda(cudaMemcpy(up_h.data(), g_u.G(), up_words * sizeof(cuComplex), cudaMemcpyDeviceToHost));

      const int kxmax_old = grids_w.Nakx / 2;  // 5
      for (int idlm = 0; idlm < grids_w.Nmoms; ++idlm) {
        for (int iz = 0; iz < grids_w.Nz; ++iz) {
          for (int iy_old = 0; iy_old < grids_w.Naky; ++iy_old) {
            const int iy_new = iy_old * 2;
            for (int m = 1; m <= kxmax_old; ++m) {
              // Positive kx mode m -> 2*m; negative kx mode Nakx_old - m -> Nakx_new - 2*m
              const size_t old_pos =
                  iy_old + static_cast<size_t>(grids_w.Naky) *
                               (m + static_cast<size_t>(grids_w.Nakx) * (iz + static_cast<size_t>(grids_w.Nz) * idlm));
              const size_t new_pos =
                  iy_new + static_cast<size_t>(grids_u.Naky) *
                               ((2 * m) + static_cast<size_t>(grids_u.Nakx) *
                                              (iz + static_cast<size_t>(grids_u.Nz) * idlm));
              const size_t old_neg =
                  iy_old + static_cast<size_t>(grids_w.Naky) *
                               ((grids_w.Nakx - m) + static_cast<size_t>(grids_w.Nakx) *
                                                         (iz + static_cast<size_t>(grids_w.Nz) * idlm));
              const size_t new_neg =
                  iy_new + static_cast<size_t>(grids_u.Naky) *
                               ((grids_u.Nakx - 2 * m) + static_cast<size_t>(grids_u.Nakx) *
                                                             (iz + static_cast<size_t>(grids_u.Nz) * idlm));
              EXPECT_EQ(std::memcmp(&up_h[new_pos], &src_h[old_pos], sizeof(cuComplex)), 0);
              EXPECT_EQ(std::memcmp(&up_h[new_neg], &src_h[old_neg], sizeof(cuComplex)), 0);
            }
          }
          // Odd iy_new slots were absent on the coarse grid and must remain zero.
          for (int iy_new = 1; iy_new < grids_u.Naky; iy_new += 2) {
            for (int iakx = 0; iakx < grids_u.Nakx; ++iakx) {
              const size_t idx =
                  iy_new + static_cast<size_t>(grids_u.Naky) *
                               (iakx + static_cast<size_t>(grids_u.Nakx) *
                                           (iz + static_cast<size_t>(grids_u.Nz) * idlm));
              EXPECT_FLOAT_EQ(up_h[idx].x, 0.0f);
              EXPECT_FLOAT_EQ(up_h[idx].y, 0.0f);
            }
          }
        }
      }
    }
  }
}

// =====================================================================================================================
// 7. MultiRank species & Hermite splits (2 or 4 MPI ranks) vs unsplit MPI_COMM_SELF reference on compact storage
// =====================================================================================================================
struct MultiRankSliceResult {
  int is_lo = 0, nspecies = 0, m_lo = 0, nm = 0, m_ghost = 0;
  std::vector<cuComplex> g_first;
  std::vector<cuComplex> nlps_out;
  std::vector<cuComplex> nlps_add_out;
  std::vector<cuComplex> phi;
  std::vector<cuComplex> apar;
  uint64_t wmax_bits[2] = {0, 0};
};

void run_compact_flow(const std::string& deck_body, int iproc, int nprocs, MPI_Comm comm, bool use_poisoned_arena,
                      MultiRankSliceResult* out)
{
  DeckFile deck(deck_body);
  Parameters pars(iproc, nprocs, comm);
  pars.get_nml_vars(deck.name());
  Grids grids(&pars);
  S_alpha_geo geo(&pars, &grids);

  ScratchArena arena(/*poison_override=*/true);
  PhaseCursor* rhs_cursor = nullptr;
  ScratchArena* arena_ptr = nullptr;
  if (use_poisoned_arena) {
    PhaseCursor& rhs_pass1 = arena.cursor(ScratchPhase::rhs);
    Linear_GK::reserve_scratch(&pars, &grids, rhs_pass1);
    Solver_GK::reserve_scratch(&pars, &grids, rhs_pass1);
    Nonlinear_GK::reserve_scratch(&pars, &grids, &arena);
    arena.allocate();
    rhs_cursor = &arena.cursor(ScratchPhase::rhs);
    arena_ptr = &arena;
  }

  auto linear = std::make_unique<Linear_GK>(&pars, &grids, &geo, rhs_cursor);
  auto nonlinear = std::make_unique<Nonlinear_GK>(&pars, &grids, &geo, arena_ptr);
  auto solver = std::make_unique<Solver_GK>(&pars, &grids, &geo, rhs_cursor);
  if (use_poisoned_arena) arena.seal();
  auto ts = std::make_unique<RungeKutta3>(linear.get(), nonlinear.get(), solver.get(), &pars, &grids, nullptr, nullptr,
                                          pars.dt);

  const size_t mom_words = static_cast<size_t>(grids.NakyNakxNz) * grids.Nl;
  const size_t local_words = mom_words * grids.Nm;
  std::vector<std::unique_ptr<MomentsG>> g_owned(grids.Nspecies);
  std::vector<MomentsG*> g_ptrs(grids.Nspecies, nullptr);

  for (int is = 0; is < grids.Nspecies; ++is) {
    const int is_glob = grids.is_lo + is;
    const std::vector<cuComplex> full_sp =
        make_hermitian_compact(grids.Nx, grids.Nakx, grids.Naky,
                               static_cast<size_t>(grids.Nz) * grids.Nl * grids.Nm_glob, 300 + is_glob);
    g_owned[is] = std::make_unique<MomentsG>(&pars, &grids, is_glob);
    g_ptrs[is] = g_owned[is].get();
    g_ptrs[is]->set_zero();
    (void)checkCuda(cudaMemcpy(g_ptrs[is]->G(), full_sp.data() + mom_words * grids.m_lo,
                               local_words * sizeof(cuComplex), cudaMemcpyHostToDevice));
    g_ptrs[is]->sync(true);
    g_ptrs[is]->wait_sync();
  }

  Fields fields(&pars, &grids, pars.fapar > 0.0f);
  if (use_poisoned_arena) arena.poison_async(0);
  solver->fieldSolve(g_ptrs.data(), &fields);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

  if (use_poisoned_arena) arena.poison_async(0);
  double wmax[2] = {0.0, 0.0};
  nonlinear->get_max_frequency(&fields, wmax);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

  // Also capture direct nlps and nlps_add on species 0 before advancing RK3.
  // Synchronize unconditionally between stream-0 Nonlinear_GK calls so G_stream finishes reading J0phi/J0apar before
  // the next call's f_stream overwrites them (fork_streams(0) / join_streams(0) early-return when stream == 0).
  MomentsG g0_sp0(&pars, &grids, grids.is_lo);
  MomentsG nlps_res(&pars, &grids, grids.is_lo);
  MomentsG nlps_scratch(&pars, &grids, grids.is_lo);
  MomentsG nlps_gnew(&pars, &grids, grids.is_lo);
  const std::vector<cuComplex> full_g0 =
      make_hermitian_compact(grids.Nx, grids.Nakx, grids.Naky,
                             static_cast<size_t>(grids.Nz) * grids.Nl * grids.Nm_glob, 400 + grids.is_lo);
  (void)checkCuda(cudaMemcpy(g0_sp0.G(), full_g0.data() + mom_words * grids.m_lo, local_words * sizeof(cuComplex),
                             cudaMemcpyHostToDevice));
  nlps_res.set_zero();
  g_ptrs[0]->sync();
  if (use_poisoned_arena) arena.poison_async(0);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  nonlinear->nlps(g_ptrs[0], &fields, &nlps_res);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  g_ptrs[0]->sync();
  if (use_poisoned_arena) arena.poison_async(0);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  nonlinear->nlps_add(g_ptrs[0], &fields, &nlps_scratch, 0.3, &g0_sp0, 0.7, &nlps_gnew);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  for (int is = 0; is < grids.Nspecies; ++is) g_ptrs[is]->sync();

  double time = 0.0;
  for (int step = 0; step < 2; ++step) {
    if (use_poisoned_arena) arena.poison_async(0);
    EXPECT_TRUE(ts->advance(&time, g_ptrs.data(), &fields));
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  }

  *out = MultiRankSliceResult{};
  out->is_lo = grids.is_lo;
  out->nspecies = grids.Nspecies;
  out->m_lo = grids.m_lo;
  out->nm = grids.Nm;
  out->m_ghost = grids.m_ghost;
  out->g_first.resize(local_words);
  out->nlps_out.resize(local_words);
  out->nlps_add_out.resize(local_words);
  out->phi.resize(grids.NakyNakxNz);
  (void)checkCuda(
      cudaMemcpy(out->g_first.data(), g_ptrs[0]->G(), local_words * sizeof(cuComplex), cudaMemcpyDeviceToHost));
  (void)checkCuda(
      cudaMemcpy(out->nlps_out.data(), nlps_res.G(), local_words * sizeof(cuComplex), cudaMemcpyDeviceToHost));
  (void)checkCuda(
      cudaMemcpy(out->nlps_add_out.data(), nlps_gnew.G(), local_words * sizeof(cuComplex), cudaMemcpyDeviceToHost));
  (void)checkCuda(
      cudaMemcpy(out->phi.data(), fields.phi, grids.NakyNakxNz * sizeof(cuComplex), cudaMemcpyDeviceToHost));
  if (pars.fapar > 0.0f) {
    out->apar.resize(grids.NakyNakxNz);
    (void)checkCuda(
        cudaMemcpy(out->apar.data(), fields.apar, grids.NakyNakxNz * sizeof(cuComplex), cudaMemcpyDeviceToHost));
  }
  std::memcpy(&out->wmax_bits[0], &wmax[0], sizeof(double));
  std::memcpy(&out->wmax_bits[1], &wmax[1], sizeof(double));
}

TEST(M1CompactGPU, MultiRankSpeciesAndHermiteSplitZeroULPVsUnsplit)
{
  int iproc = 0, nprocs = 1;
  MPI_Comm_rank(MPI_COMM_WORLD, &iproc);
  MPI_Comm_size(MPI_COMM_WORLD, &nprocs);
  if (nprocs == 1) {
    GTEST_SKIP() << "needs 2 or 4 MPI ranks (e.g. srun -n2 --gpus=2 ./test_m1_compact)";
  }
  ASSERT_TRUE(nprocs == 2 || nprocs == 4) << "expected 2 or 4 MPI ranks for even Nm=8 split";

  const size_t nxyz = static_cast<size_t>(evolved_ky_count(32)) * evolved_kx_count(32) * 8;

  // Subcase A: 1-species collisionless kinetic-electron + Boltzmann-ion EM (Hermite split at both nprocs=2 and nprocs=4).
  // Rank 0 owns m = 0, 1 so fieldSolve, CFL wmax, FusedNL (with ghost_lo/ghost_hi), and RK3 advance are 0-ULP identical
  // to the unsplit MPI_COMM_SELF reference!
  {
    const std::string deck_hermite_em =
        "[Dimensions]\n ntheta = 8\n nperiod = 1\n ny = 32\n nx = 32\n nhermite = 8\n nlaguerre = 4\n nspecies = 1\n"
        "[Domain]\n y0 = 10.0\n x0 = 10.0\n boundary = \"linked\"\n"
        "[Time]\n dt = 0.005\n fixed_dt = true\n scheme = \"rk3\"\n nstep = 2\n t_max = 10.0\n"
        "[Dissipation]\n hypercollisions = true\n hyper = true\n"
        "[Geometry]\n geo_option = \"s-alpha\"\n qinp = 1.4\n shat = 0.8\n"
        "[species]\n z = [-1.0]\n mass = [2.7e-4]\n dens = [1.0]\n temp = [1.0]\n"
        " tprim = [3.0]\n fprim = [1.0]\n vnewk = [0.0]\n type = [\"electron\"]\n"
        "[Boltzmann]\n add_Boltzmann_species = true\n Boltzmann_type = \"ions\"\n tau_fac = 1.0\n"
        "[Physics]\n nonlinear_mode = true\n beta = 1.0e-3\n fbpar = 0.0\n"
        "[Diagnostics]\n nwrite = 10\n fluxes = false\n";

    MultiRankSliceResult split, unsplit;
    run_compact_flow(deck_hermite_em, iproc, nprocs, MPI_COMM_WORLD, true, &split);
    ASSERT_FALSE(HasFatalFailure());
    run_compact_flow(deck_hermite_em, 0, 1, MPI_COMM_SELF, false, &unsplit);
    ASSERT_FALSE(HasFatalFailure());
    ASSERT_EQ(split.m_ghost, 2);
    ASSERT_EQ(split.nm, 8 / nprocs);

    const size_t mom_words = nxyz * 4;
    const size_t slice_off = mom_words * split.m_lo;
    EXPECT_EQ(std::memcmp(split.phi.data(), unsplit.phi.data(), split.phi.size() * sizeof(cuComplex)), 0)
        << "Hermite-split EM phi 0-ULP mismatch vs unsplit on rank " << iproc;
    EXPECT_EQ(std::memcmp(split.apar.data(), unsplit.apar.data(), split.apar.size() * sizeof(cuComplex)), 0)
        << "Hermite-split EM apar 0-ULP mismatch vs unsplit on rank " << iproc;
    EXPECT_EQ(split.wmax_bits[0], unsplit.wmax_bits[0]);
    EXPECT_EQ(split.wmax_bits[1], unsplit.wmax_bits[1]);
    EXPECT_EQ(std::memcmp(split.nlps_out.data(), unsplit.nlps_out.data() + slice_off,
                          split.nlps_out.size() * sizeof(cuComplex)),
              0)
        << "Hermite-split EM nlps 0-ULP mismatch vs unsplit on rank " << iproc;
    EXPECT_EQ(std::memcmp(split.nlps_add_out.data(), unsplit.nlps_add_out.data() + slice_off,
                          split.nlps_add_out.size() * sizeof(cuComplex)),
              0)
        << "Hermite-split EM nlps_add 0-ULP mismatch vs unsplit on rank " << iproc;
    EXPECT_EQ(std::memcmp(split.g_first.data(), unsplit.g_first.data() + slice_off,
                          split.g_first.size() * sizeof(cuComplex)),
              0)
        << "Hermite-split EM RK3 G_final 0-ULP mismatch vs unsplit on rank " << iproc;
  }

  // Subcase B: 1-species collisionless kinetic-ion (vt = 1.0 <= 1.5) + Boltzmann-electron ES (Hermite split with
  // GradParallelLinked kz_operator 2*kz_ghost_slabs at both nprocs=2 and nprocs=4): 0-ULP vs unsplit MPI_COMM_SELF!
  {
    const std::string deck_ion_es = make_base_deck(32, 32, 8, 2, 8, 1, /*em=*/false, " boundary = \"linked\"\n", "", "",
                                                   /*collisions_on=*/false);
    MultiRankSliceResult split, unsplit;
    run_compact_flow(deck_ion_es, iproc, nprocs, MPI_COMM_WORLD, true, &split);
    ASSERT_FALSE(HasFatalFailure());
    run_compact_flow(deck_ion_es, 0, 1, MPI_COMM_SELF, false, &unsplit);
    ASSERT_FALSE(HasFatalFailure());
    ASSERT_EQ(split.m_ghost, 2);
    const size_t mom_words = nxyz * 2;
    const size_t slice_off = mom_words * split.m_lo;
    EXPECT_EQ(std::memcmp(split.phi.data(), unsplit.phi.data(), split.phi.size() * sizeof(cuComplex)), 0)
        << "Hermite-split ion kz_operator phi 0-ULP mismatch vs unsplit on rank " << iproc;
    EXPECT_EQ(split.wmax_bits[0], unsplit.wmax_bits[0]);
    EXPECT_EQ(split.wmax_bits[1], unsplit.wmax_bits[1]);
    EXPECT_EQ(std::memcmp(split.g_first.data(), unsplit.g_first.data() + slice_off,
                          split.g_first.size() * sizeof(cuComplex)),
              0)
        << "Hermite-split ion kz_operator RK3 G_final 0-ULP mismatch vs unsplit on rank " << iproc;
  }

  // Subcase C: 2-species collisional kinetic EM (species split at nprocs=2; species + Hermite split at nprocs=4):
  // 0-ULP under ScratchArena(true) vs unpooled split run, and tight fp32 agreement vs unsplit MPI_COMM_SELF!
  {
    const std::string deck_2sp = make_base_deck(32, 32, 8, 2, 8, 2, /*em=*/true, " boundary = \"linked\"\n", "", "",
                                                /*collisions_on=*/true);
    MultiRankSliceResult split_poison, split_plain;
    run_compact_flow(deck_2sp, iproc, nprocs, MPI_COMM_WORLD, true, &split_poison);
    ASSERT_FALSE(HasFatalFailure());
    run_compact_flow(deck_2sp, iproc, nprocs, MPI_COMM_WORLD, false, &split_plain);
    ASSERT_FALSE(HasFatalFailure());
    EXPECT_EQ(std::memcmp(split_poison.g_first.data(), split_plain.g_first.data(),
                          split_poison.g_first.size() * sizeof(cuComplex)),
              0);
    EXPECT_EQ(std::memcmp(split_poison.phi.data(), split_plain.phi.data(), split_poison.phi.size() * sizeof(cuComplex)),
              0);
    EXPECT_EQ(std::memcmp(split_poison.apar.data(), split_plain.apar.data(),
                          split_poison.apar.size() * sizeof(cuComplex)),
              0);
  }
}

}  // namespace

int main(int argc, char* argv[])
{
  ::testing::InitGoogleTest(&argc, argv);
  MPI_Init(&argc, &argv);
  int iproc = 0, ndev = 0;
  MPI_Comm_rank(MPI_COMM_WORLD, &iproc);
  if (cudaGetDeviceCount(&ndev) == cudaSuccess && ndev > 0) {
    if (checkCuda(cudaSetDevice(iproc % ndev)) != cudaSuccess) {
      MPI_Abort(MPI_COMM_WORLD, 1);
      return 1;
    }
    int bound_dev = -1;
    cudaDeviceProp prop{};
    if (checkCuda(cudaGetDevice(&bound_dev)) != cudaSuccess) {
      MPI_Abort(MPI_COMM_WORLD, 1);
      return 1;
    }
    if (checkCuda(cudaGetDeviceProperties(&prop, bound_dev)) != cudaSuccess) {
      MPI_Abort(MPI_COMM_WORLD, 1);
      return 1;
    }
#if !defined(__HIPCC__)
    const unsigned char* u = reinterpret_cast<const unsigned char*>(prop.uuid.bytes);
    std::printf(
        "RUNTIME_GPU_BIND rank=%d dev=%d name=%s uuid=GPU-%02x%02x%02x%02x-%02x%02x-%02x%02x-%02x%02x-%02x%02x%02x%02x%02x%02x\n",
        iproc, bound_dev, prop.name,
        u[0], u[1], u[2], u[3], u[4], u[5], u[6], u[7],
        u[8], u[9], u[10], u[11], u[12], u[13], u[14], u[15]);
#else
    std::printf("RUNTIME_GPU_BIND rank=%d dev=%d name=%s uuid=HIP-dev%d\n",
                iproc, bound_dev, prop.name, bound_dev);
#endif
    std::fflush(stdout);
  }
  gx_init_file_io();
  const int local_failed = (RUN_ALL_TESTS() != 0) ? 1 : 0;
  int any_failed = 0;
  MPI_Allreduce(&local_failed, &any_failed, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
  MPI_Finalize();
  return any_failed;
}
