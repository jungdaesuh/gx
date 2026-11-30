// The end damping of the linked boundary (dampEnds_linked until B3; now damp_ends_nu_linked through its launcher
// damp_ends_nu_linked_launch, which caches the profile in the chain grid's damp_nu, and chain_grid_tail with
// ChainGridTail::damp alone), the tail launched with the stock shape of
// GradParallelLinked's dB_all/dG_all (one (ky, kx) plane per block, z grid clamped to 65535 blocks) and with the shape
// ChainGrid chooses (choose_kxky_stride_shape, the grid-stride loop split over blockDim.z). With G = 1 and zero fields
// the tail must leave GRhs = -nu(z) amp on every unmasked ky > 0 point of every (z, l, m) plane, where nu is the
// end-damping profile. Four cases:
//   PlanesPastGridLimit: Nz 96, Nm 48, Nl 16 (73,728 planes, as itg_salpha_adiabatic_electrons); the planes past
//     65535 were left undamped before the grid-stride loop.
//   PlanesChosenShape: the same grid under the chosen shape.
//   ShortChainWidth: Nz 4, widthfrac 1/8 on single-link chains, so nz nLinks widthfrac < 1; a width of 0 gave NaN.
//   ZPastGridLimit: Nz 70000, Nx 1, Ny 4, Nl = Nm = 1 (B3 round 3): the profile's launcher covers z in chunks of at
//     most 65535 planes (z0 > 0 in the second), as the base's grid-stride loop did; the planes past 65535 are z there.
// Tolerance 1e-6: the kernel evaluates the profile in float from exact small integers, |nu amp| <= 0.5.
#include <algorithm>
#include <cmath>
#include <vector>
#include "gtest/gtest.h"
#include "device_funcs.h"
#include "species.h"
#include "kxky_stride_shape.h"
#include "grad_parallel.h"

namespace {

double expected_nu(int idzp, int nz_links, float widthfrac)
{
  int width = static_cast<int>(nz_links*widthfrac);
  if (width == 0) width = 1;
  if (idzp <= width) { double x = static_cast<double>(idzp)/width; return 1 - 2*x*x/(1 + x*x*x*x); }
  if (idzp >= nz_links - width) { double x = static_cast<double>(nz_links - idzp)/width; return 1 - 2*x*x/(1 + x*x*x*x); }
  return 0;
}

struct DampResult { cudaError_t err; long nan_entries; double worst; double worst_past_limit; };

DampResult run_damp_ends(int Nx, int Ny, int Nz, int Nm, int Nl, float widthfrac, bool chosen_shape)
{
  const int Nyc = Ny/2 + 1, nMoms = Nm*Nl;
  const int naky = 1 + (Ny - 1)/3, nakx = 1 + 2*((Nx - 1)/3);
  const float amp = 0.5f;
  setdev_constants(Nx, Ny, Nyc, Nz, 1, Nm, Nl, 1, 1, 0, 1, 0, Nm, 0, Nm);

  const size_t nF = static_cast<size_t>(naky)*nakx*Nz, nG = nF*nMoms;
  const std::vector<cuComplex> G(nG, make_cuComplex(1.f, 0.f));
  const std::vector<int> p_map(naky*nakx, 0), n_links(naky*nakx, 1);
  specie sp = {};
  sp.zt = 1.f; sp.vt = 1.f; sp.rho2 = 1.f;

  cuComplex *G_d, *GRhs_d, *phi_d; float* kperp2_d; int *p_d, *n_d; ChainGridPoint* points_d;
  cudaMalloc(&G_d, sizeof(cuComplex)*nG); cudaMalloc(&GRhs_d, sizeof(cuComplex)*nG); cudaMalloc(&phi_d, sizeof(cuComplex)*nF);
  cudaMalloc(&points_d, sizeof(ChainGridPoint)*nF);
  cudaMalloc(&kperp2_d, sizeof(float)*nF); cudaMalloc(&p_d, sizeof(int)*naky*nakx); cudaMalloc(&n_d, sizeof(int)*naky*nakx);
  cudaMemcpy(G_d, G.data(), sizeof(cuComplex)*nG, cudaMemcpyHostToDevice);
  cudaMemset(GRhs_d, 0, sizeof(cuComplex)*nG);
  cudaMemset(phi_d, 0, sizeof(cuComplex)*nF);
  cudaMemset(kperp2_d, 0, sizeof(float)*nF);
  cudaMemcpy(p_d, p_map.data(), sizeof(int)*naky*nakx, cudaMemcpyHostToDevice);
  cudaMemcpy(n_d, n_links.data(), sizeof(int)*naky*nakx, cudaMemcpyHostToDevice);
  // the chain grid without chains (line null everywhere: no scatter), damp_nu 0 until damp_ends_nu_linked fills it
  cudaMemset(points_d, 0, sizeof(ChainGridPoint)*nF);

  // launch dimensions of GradParallelLinked (dB_all, dG_all): stock, or as chosen for this device
  const int nt1 = std::min(naky, 32), nt2 = std::min(nakx, 512/32), nb3 = Nz*Nm*Nl;
  dim3 dB(nt1, nt2, 1), dG((naky - 1)/nt1 + 1, (nakx - 1)/nt2 + 1, std::min(65535, nb3));
  if (chosen_shape) {
    int dev;
    cudaDeviceProp prop;
    cudaGetDevice(&dev);
    cudaGetDeviceProperties(&prop, dev);
    const KxKyStrideShape s = choose_kxky_stride_shape(
      {prop.multiProcessorCount, prop.warpSize, prop.maxThreadsDim[2], MAX_BLOCK_DIM_YZ}, {naky, nakx, nb3});
    dB = dim3(s.block_x, s.block_y, s.block_z);
    dG = dim3(s.grid_x, s.grid_y, s.grid_z);
  }
  damp_ends_nu_linked_launch(points_d, p_d, n_d, widthfrac, dim3(dG.x, dG.y, 1), dim3(dB.x, dB.y, 1), Nz, 0,
                             MPI_COMM_WORLD);
  ChainGridTail t = {};
  t.chains_first = nMoms;
  t.damp = true;
  t.amp = amp;
  chain_grid_tail<<<dG, dB>>>(points_d, t, G_d, phi_d, phi_d, phi_d, kperp2_d, sp, nMoms, GRhs_d);
  DampResult r = {cudaDeviceSynchronize(), 0, 0., 0.};

  std::vector<cuComplex> GRhs(nG);
  cudaMemcpy(GRhs.data(), GRhs_d, sizeof(cuComplex)*nG, cudaMemcpyDeviceToHost);
  for (int plane = 0; plane < Nz*nMoms; plane++) {
    const int idz = plane % Nz;
    for (int idx = 0; idx < nakx; idx++) {
      for (int idy = 1; idy < naky; idy++) {
        const cuComplex v = GRhs[idy + naky*(idx + static_cast<size_t>(nakx)*plane)];
        if (std::isnan(v.x) || std::isnan(v.y)) { r.nan_entries++; continue; }
        const double e = std::fabs(v.x + expected_nu(idz, Nz, widthfrac)*amp) + std::fabs(v.y);
        r.worst = std::fmax(r.worst, e);
        if (plane >= 65535) r.worst_past_limit = std::fmax(r.worst_past_limit, e);
      }
    }
  }
  cudaFree(G_d); cudaFree(GRhs_d); cudaFree(phi_d); cudaFree(kperp2_d); cudaFree(p_d); cudaFree(n_d); cudaFree(points_d);
  return r;
}

}  // namespace

TEST(DampEndsLinked, PlanesPastGridLimit) {
  const DampResult r = run_damp_ends(4, 4, 96, 48, 16, 0.125f, false);
  ASSERT_EQ(r.err, cudaSuccess) << cudaGetErrorString(r.err);
  EXPECT_EQ(r.nan_entries, 0);
  EXPECT_LT(r.worst_past_limit, 1e-6) << "planes past 65535 not damped";
  EXPECT_LT(r.worst, 1e-6);
}

TEST(DampEndsLinked, PlanesChosenShape) {
  const DampResult r = run_damp_ends(4, 4, 96, 48, 16, 0.125f, true);
  ASSERT_EQ(r.err, cudaSuccess) << cudaGetErrorString(r.err);
  EXPECT_EQ(r.nan_entries, 0);
  EXPECT_LT(r.worst_past_limit, 1e-6) << "planes past 65535 not damped";
  EXPECT_LT(r.worst, 1e-6);
}

TEST(DampEndsLinked, ShortChainWidth) {
  const DampResult r = run_damp_ends(4, 4, 4, 2, 2, 0.125f, false);
  ASSERT_EQ(r.err, cudaSuccess) << cudaGetErrorString(r.err);
  EXPECT_EQ(r.nan_entries, 0);
  EXPECT_LT(r.worst, 1e-6);
}

TEST(DampEndsLinked, ZPastGridLimit) {
  const DampResult r = run_damp_ends(1, 4, 70000, 1, 1, 0.125f, true);
  ASSERT_EQ(r.err, cudaSuccess) << cudaGetErrorString(r.err);
  EXPECT_EQ(r.nan_entries, 0);
  EXPECT_LT(r.worst_past_limit, 1e-6) << "z planes past 65535 not damped";
  EXPECT_LT(r.worst, 1e-6);
}
