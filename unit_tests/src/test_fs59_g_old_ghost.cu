// FS-59: TurbulentHeating's previous-state snapshot (GOldMoments::capture) on a Hermite split whose ranks own one moment
// each (nhermite = 2 on 2 ranks: Nm = 1, m_ghost = 2). On the m_lo == 0 rank the snapshot's m = 1 plane is the upper
// ghost Gm(1). A step changes only the interior planes (RK3's final update; its ghost exchange ran at the step's
// start), so at the snapshot the ghost holds the neighbour's m = 1 of the step before. The heating's definition differences
// h at two consecutive steps, every Hermite moment at the same two steps, so capture must copy the current m = 1 plane.
// Two checks, each on both exchange paths (use_NCCL = true and false; the MPI path needs CUDA-aware MPI, as
// test_moments_mpi):
//   CaptureCopiesTheCurrentM1Plane: every snapshot value against its global Hermite label and epoch;
//   HeatingWithElectromagneticFieldsReadsTheCurrentM1Plane: the heating itself (turbulent_heating_summand, the kernel
//     TurbulentHeatingDiagnostic launches) on manufactured nonzero phi, apar, bpar and previous fields, from capture's
//     snapshot, must equal bit for bit the heating from the current state's planes, and the heating from the stale plane
//     must differ (else the case could not see the plane). The m = 1 plane enters the heating only through apar
//     (src/device_funcs.cu turbulent_heating_summand: u_bar multiplies dA/dt and apar_old only), so a deck with beta = 0
//     cannot show this fix; the line FS59_INFO reports the same comparison with apar = apar_old = 0 (0 elements differ
//     expected).
// Run this standalone binary on exactly 2 MPI ranks, one GPU each (e.g. srun -n 2 --gpus-per-task=1); Grids also
// initializes real NCCL communicators. Each rank prints its RUNTIME_GPU_BIND line (runtime_gpu_bind.h).
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>
#include "gtest/gtest.h"
#include "moments.h"
#include "g_old_moments.h"
#include "device_funcs.h"
#include "runtime_gpu_bind.h"

namespace {

cuComplex interior_value(int epoch, int global_m, int l, int xyz)
{
  const float label = static_cast<float>(epoch*100000 + (global_m+1)*10000 + l*1000 + xyz+1);
  return make_cuComplex(label, -label-0.5f);
}

cuComplex ghost_poison(int rank, int local_m)
{
  const float label = static_cast<float>(900000 + rank*10 + local_m+3);
  return make_cuComplex(-label, label+0.25f);
}

// A device copy of a host vector, freed with the object
template <typename T>
class DeviceCopy {
 public:
  explicit DeviceCopy(const std::vector<T>& h) : bytes_(h.size()*sizeof(T))
  {
    checkCuda(cudaMalloc(reinterpret_cast<void**>(&d_), bytes_));
    checkCuda(cudaMemcpy(d_, h.data(), bytes_, cudaMemcpyHostToDevice));
  }
  ~DeviceCopy() { cudaFree(d_); }
  DeviceCopy(const DeviceCopy&) = delete;
  DeviceCopy& operator=(const DeviceCopy&) = delete;
  T* get() const { return d_; }

 private:
  T* d_ = nullptr;
  std::size_t bytes_;
};

// The two Hermite planes (m = 0, 1) of one state, every Laguerre index, as the snapshot holds them
std::vector<cuComplex> planes(const Grids& grids, int epoch_m0, int epoch_m1)
{
  const size_t s = static_cast<size_t>(grids.NakyNakxNz);
  std::vector<cuComplex> h(2*grids.Nl*s);
  for (int m = 0; m < 2; ++m)
    for (int l = 0; l < grids.Nl; ++l)
      for (size_t xyz = 0; xyz < s; ++xyz)
        h[(static_cast<size_t>(m)*grids.Nl + l)*s + xyz] = interior_value(m == 0 ? epoch_m0 : epoch_m1, m, l,
                                                                          static_cast<int>(xyz));
  return h;
}

std::vector<cuComplex> field(size_t n, float amplitude, float phase)
{
  std::vector<cuComplex> f(n);
  for (size_t k = 0; k < n; ++k) {
    const float x = static_cast<float>(k);
    f[k] = make_cuComplex(amplitude*std::sin(0.31f*x + phase), amplitude*std::cos(0.17f*x - phase));
  }
  return f;
}

// turbulent_heating_summand with TurbulentHeatingDiagnostic's launch shape (SpectraDiagnostic::set_kernel_dims), one
// species, on manufactured fields; g is the live state's two planes, g_old the snapshot's
std::vector<float> heating(const Grids& grids, bool electromagnetic, const cuComplex* g, const cuComplex* g_old)
{
  const size_t n = static_cast<size_t>(grids.NakyNakxNz);
  const std::vector<cuComplex> zero(n, make_cuComplex(0.f, 0.f));
  const DeviceCopy<cuComplex> phi(field(n, 0.8f, 0.1f)), phi_old(field(n, 0.7f, 0.2f));
  const DeviceCopy<cuComplex> apar(electromagnetic ? field(n, 0.5f, 0.7f) : zero);
  const DeviceCopy<cuComplex> apar_old(electromagnetic ? field(n, 0.45f, 0.9f) : zero);
  const DeviceCopy<cuComplex> bpar(field(n, 0.3f, 1.3f)), bpar_old(field(n, 0.25f, 1.1f));
  std::vector<float> kperp2(n), vol(grids.Nz);
  for (size_t k = 0; k < n; ++k) kperp2[k] = 0.05f + 0.02f*static_cast<float>(k % 11);
  for (int z = 0; z < grids.Nz; ++z) vol[z] = (1.f + 0.1f*static_cast<float>(z))/static_cast<float>(grids.Nz);
  const DeviceCopy<float> kperp2_d(kperp2), vol_d(vol);
  specie sp{};
  sp.z = 1.f; sp.mass = 1.f; sp.dens = 1.f; sp.temp = 1.f;
  sp.rho2 = 1.f; sp.tz = 1.f; sp.zt = 1.f; sp.vt = 1.f; sp.nt = 1.f; sp.nz = 1.f;
  const DeviceCopy<float> heat_d(std::vector<float>(n, -1.f));
  const dim3 dB(std::min(8, grids.Naky), std::min(8, grids.Nakx), std::min(8, grids.Nz));
  const dim3 dG(1 + (grids.Naky-1)/dB.x, 1 + (grids.Nakx-1)/dB.y, 1 + (grids.Nz-1)/dB.z);
  turbulent_heating_summand<<<dG, dB>>>(heat_d.get(), phi.get(), apar.get(), bpar.get(), phi_old.get(), apar_old.get(),
                                         bpar_old.get(), g, g_old, vol_d.get(), kperp2_d.get(), sp, 0.05f);
  checkCuda(cudaGetLastError());
  std::vector<float> heat(n);
  checkCuda(cudaMemcpy(heat.data(), heat_d.get(), n*sizeof(float), cudaMemcpyDeviceToHost));
  return heat;
}

int differing(const std::vector<float>& a, const std::vector<float>& b, bool bitwise)
{
  int d = 0;
  for (size_t i = 0; i < a.size(); ++i)
    d += bitwise ? std::memcmp(&a[i], &b[i], sizeof(float)) != 0 : a[i] != b[i];
  return d;
}

enum class Check { snapshot, heating };

// One step on the split (epoch 1 at the step's start, its ghost exchange, epoch 2 written to the interior only), then
// capture on every rank, as Diagnostics_GK::loop calls it; then the check on the m_lo == 0 rank.
void capture_after_a_step(bool use_nccl, Check check)
{
  int rank, ranks;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &ranks);
  ASSERT_EQ(ranks, 2) << "Run with exactly 2 MPI ranks";

  // Only the parameters consumed by Grids and MomentsG construction (test_moments_mpi's set)
  Parameters pars(rank, ranks, MPI_COMM_WORLD);
  pars.nx_in = 4;
  pars.ny_in = 4;
  pars.nz_in = 4;
  pars.nl_in = 3;
  pars.nm_in = 2;
  pars.nspec_in = 1;
  pars.Zp = 1;
  pars.slab = false;
  pars.nonTwist = false;
  pars.ExBshear = false;
  pars.debug = false;
  pars.use_NCCL = use_nccl;
  Grids grids(&pars);
  ASSERT_EQ(grids.Nm, 1);
  ASSERT_EQ(grids.m_ghost, 2);
  ASSERT_EQ(grids.m_lo, rank);
  ASSERT_TRUE(g_old_copies_ghost_plane(grids.Nm, grids.m_ghost));
  MomentsG moments(&pars, &grids);
  MomentsG* G[1] = {&moments};
  GOldMoments g_old(&grids);
  ASSERT_EQ(g_old.active(), rank == 0);

  const size_t plane = static_cast<size_t>(grids.NakyNakxNz)*grids.Nl;
  const int planes_g = grids.Nm + 2*grids.m_ghost;
  std::vector<cuComplex> h(plane*planes_g);
  auto fill_interior = [&](int epoch) {
    for (int l = 0; l < grids.Nl; ++l)
      for (int xyz = 0; xyz < grids.NakyNakxNz; ++xyz)
        h[static_cast<size_t>(grids.m_ghost)*plane + l*grids.NakyNakxNz + xyz] = interior_value(epoch, rank, l, xyz);
  };

  // the step's start: epoch 1 in the interior, poison in the ghosts, then the stage's ghost exchange
  for (int p = 0; p < planes_g; ++p)
    for (size_t k = 0; k < plane; ++k) h[p*plane + k] = ghost_poison(rank, p - grids.m_ghost);
  fill_interior(1);
  ASSERT_EQ(cudaMemcpy(moments.Gghost(), h.data(), grids.size_G, cudaMemcpyHostToDevice), cudaSuccess);
  moments.sync(true);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

  // the step's final update writes the interior only: epoch 2
  fill_interior(2);
  ASSERT_EQ(cudaMemcpy(moments.G(), h.data() + static_cast<size_t>(grids.m_ghost)*plane, plane*sizeof(cuComplex),
                       cudaMemcpyHostToDevice), cudaSuccess);

  g_old.capture(G);  // every rank calls it, as Diagnostics_GK::loop does
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  if (rank != 0) return;

  const char* path = use_nccl ? "NCCL" : "MPI";
  if (check == Check::snapshot) {
    std::vector<cuComplex> snap(2*plane);
    ASSERT_EQ(cudaMemcpy(snap.data(), g_old.species_data(0), snap.size()*sizeof(cuComplex), cudaMemcpyDeviceToHost),
              cudaSuccess);
    int wrong = 0;
    for (int m = 0; m < 2; ++m)
      for (int l = 0; l < grids.Nl; ++l)
        for (int xyz = 0; xyz < grids.NakyNakxNz; ++xyz) {
          const cuComplex got = snap[m*plane + l*grids.NakyNakxNz + xyz];
          const cuComplex want = interior_value(2, m, l, xyz);
          if (got.x != want.x || got.y != want.y) {
            if (++wrong <= 4) {
              ADD_FAILURE() << path << ": snapshot plane m = " << m << ", l = " << l
                            << ", xyz = " << xyz << " is (" << got.x << ", " << got.y << "), want the step's state ("
                            << want.x << ", " << want.y << ")" << (got.x == interior_value(1, m, l, xyz).x
                               ? ": the m = 1 plane of the step before (the stale ghost)" : "");
            }
          }
        }
    EXPECT_EQ(wrong, 0) << "snapshot elements that are not the current state";
    return;
  }

  // the heating at the next write: the live state (epoch 3) against the snapshot; references from the planes of the
  // current state (epoch 2, the definition's) and of the stale ghost (m = 1 at epoch 1, what the base copied)
  const DeviceCopy<cuComplex> live(planes(grids, 3, 3)), current(planes(grids, 2, 2)), stale(planes(grids, 2, 1));
  const std::vector<float> from_capture = heating(grids, true, live.get(), g_old.species_data(0));
  const std::vector<float> want = heating(grids, true, live.get(), current.get());
  const std::vector<float> from_stale = heating(grids, true, live.get(), stale.get());
  const int wrong = differing(from_capture, want, true);
  EXPECT_EQ(wrong, 0) << path << ": heating elements from capture's snapshot that are not the current state's (bit for "
                      << "bit); " << differing(from_capture, from_stale, true)
                      << " differ from the stale-ghost heating (0: capture copied the stale m = 1 plane)";
  const int seen = differing(from_stale, want, false);
  EXPECT_GT(seen, 0) << path << ": the stale m = 1 plane gives the same heating; the case cannot see the plane";
  const int seen_es = differing(heating(grids, false, live.get(), stale.get()),
                                heating(grids, false, live.get(), current.get()), false);
  std::printf("FS59_INFO path=%s electromagnetic_stale_vs_current_differing=%d of %zu; apar=0 control: %d differing "
              "(0 expected: the m = 1 plane enters only through apar)\n", path, seen, want.size(), seen_es);
  std::fflush(stdout);
}

TEST(Fs59GOldGhost, NcclCaptureCopiesTheCurrentM1Plane) { capture_after_a_step(true, Check::snapshot); }
TEST(Fs59GOldGhost, MpiCaptureCopiesTheCurrentM1Plane) { capture_after_a_step(false, Check::snapshot); }
TEST(Fs59GOldGhost, NcclHeatingWithElectromagneticFieldsReadsTheCurrentM1Plane)
{
  capture_after_a_step(true, Check::heating);
}
TEST(Fs59GOldGhost, MpiHeatingWithElectromagneticFieldsReadsTheCurrentM1Plane)
{
  capture_after_a_step(false, Check::heating);
}

} // namespace

int main(int argc, char* argv[])
{
  MPI_Init(&argc, &argv);
  ::testing::InitGoogleTest(&argc, argv);
  int rank;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm node_comm;
  int local_rank;
  MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, 0, MPI_INFO_NULL, &node_comm);
  MPI_Comm_rank(node_comm, &local_rank);
  MPI_Comm_free(&node_comm);
  // Schedulers may expose just this rank's GPU; otherwise use the node-local rank's device.
  int visible_devices;
  checkCuda(cudaGetDeviceCount(&visible_devices));
  checkCuda(cudaSetDevice(visible_devices == 1 ? 0 : local_rank));
  print_runtime_gpu_bind(rank);
  const int local_status = RUN_ALL_TESTS();
  int global_status;
  MPI_Allreduce(&local_status, &global_status, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
  MPI_Finalize();
  return global_status;
}
