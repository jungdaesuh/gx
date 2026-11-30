// Real Grids/MomentsG decomposition and exchange, followed by the production rhs_linear kernel.
// Run with 1, 2 and 3 ranks on a GPU host (one GPU per local rank), under compute-sanitizer memcheck.
// Two ranks give the FS-38 layout: global Nm=16, local Nm=8, Nl=7, explicit legacy slab=true before Grids.
// Zero curvature is deliberate: slab arithmetic must stay finite even though its stencil still loads m +/- 2.
#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>
#include "gtest/gtest.h"
#include "grids.h"
#include "moments.h"
#include "rhs_linear_shape.h"

namespace {

template <class T> class DeviceArray {
 public:
  explicit DeviceArray(const std::vector<T>& values) {
    checkCuda(cudaMalloc(&data, values.size()*sizeof(T)));
    checkCuda(cudaMemcpy(data, values.data(), values.size()*sizeof(T), cudaMemcpyHostToDevice));
  }
  ~DeviceArray() { cudaFree(data); }
  DeviceArray(const DeviceArray&) = delete;
  DeviceArray& operator=(const DeviceArray&) = delete;
  T* data = nullptr;
};

cuComplex moment_value(int species, int m, int l, int column, int epoch)
{
  const float value = static_cast<float>(1 + 1000*epoch + 100*species + 8*m + l) + (column%7)*0.03125f;
  return make_cuComplex(value, -0.5f*value);
}

// With all fields, curvature, mirror gradient and drives zero, only the diagonal collision damping survives.
// This analytic oracle does not depend on a second copy of rhs_linear or on a defective baseline binary.
void check_slab_rhs(const Grids& grids, MomentsG& g, int epoch)
{
  const int nr = grids.NakyNakxNz;
  const size_t owned = static_cast<size_t>(nr)*grids.Nl*grids.Nm;
  DeviceArray<cuComplex> zero_field(std::vector<cuComplex>(nr, make_cuComplex(0.f, 0.f)));
  DeviceArray<float> zero_geometry(std::vector<float>(nr, 0.f));
  DeviceArray<float> bmag(std::vector<float>(grids.Nz, 1.f));
  DeviceArray<cuComplex> rhs(std::vector<cuComplex>(owned, make_cuComplex(0.f, 0.f)));
  specie sp{};
  sp.vt = sp.zt = sp.tz = sp.rho2 = sp.nz = 1.f;
  sp.nu_ss = 0.125f;

  int device;
  cudaDeviceProp prop;
  cudaFuncAttributes attr;
  checkCuda(cudaGetDevice(&device));
  checkCuda(cudaGetDeviceProperties(&prop, device));
  checkCuda(cudaFuncGetAttributes(&attr, reinterpret_cast<const void*>(rhs_linear)));
  const RhsLinearLimits limits = {prop.multiProcessorCount, prop.warpSize, prop.maxThreadsPerMultiProcessor,
    prop.maxBlocksPerMultiProcessor, prop.regsPerMultiprocessor, prop.sharedMemPerMultiprocessor,
    prop.sharedMemPerBlockOptin, prop.reservedSharedMemPerBlock, attr.numRegs, attr.maxThreadsPerBlock};
  const RhsLinearProblem problem = {nr, grids.Nl, grids.Nm, grids.m_ghost};
  const RhsLinearShape shape = choose_rhs_linear_shape(limits, problem, 0);
  ASSERT_GT(shape.i_share, 0) << "slab stencil tile must fit this device";
  checkCuda(cudaFuncSetAttribute(reinterpret_cast<const void*>(rhs_linear), cudaFuncAttributeMaxDynamicSharedMemorySize,
    std::max(attr.maxDynamicSharedSizeBytes, static_cast<int>(shape.shared_bytes))));
  rhs_linear<<<dim3(shape.grid_x), dim3(shape.i_share, shape.block_y, shape.block_z), shape.shared_bytes>>>(
    g.G(), zero_field.data, zero_field.data, zero_field.data, zero_field.data, zero_field.data, zero_field.data,
    zero_geometry.data, zero_geometry.data, zero_geometry.data, bmag.data, zero_geometry.data, grids.ky,
    sp, sp, false, rhs.data, false, 1.f, 0.f, 1.f, 1.f);
  ASSERT_EQ(cudaGetLastError(), cudaSuccess);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  std::vector<cuComplex> out(owned);
  ASSERT_EQ(cudaMemcpy(out.data(), rhs.data, owned*sizeof(cuComplex), cudaMemcpyDeviceToHost), cudaSuccess);
  for (int m = 0; m < grids.Nm; ++m) for (int l = 0; l < grids.Nl; ++l) for (int column = 0; column < nr; ++column) {
    const int iy = column%grids.Naky, ix = column/grids.Naky%grids.Nakx;
    const bool evolved = (ix != 0 || iy != 0);
    const cuComplex value = moment_value(grids.is_lo, m+grids.m_lo, l, column, epoch);
    const float damping = evolved ? -sp.nu_ss*(2*l + m+grids.m_lo) : 0.f;
    const cuComplex actual = out[column + static_cast<size_t>(nr)*(l + grids.Nl*m)];
    ASSERT_TRUE(std::isfinite(actual.x) && std::isfinite(actual.y)) << "m=" << m << " l=" << l << " column=" << column;
    ASSERT_FLOAT_EQ(actual.x, damping*value.x) << "global m=" << m+grids.m_lo << " l=" << l << " column=" << column;
    ASSERT_FLOAT_EQ(actual.y, damping*value.y) << "global m=" << m+grids.m_lo << " l=" << l << " column=" << column;
  }
}

void check_layout(bool species_only, int local_nm, bool slab, bool use_nccl)
{
  int rank, ranks;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &ranks);
  Parameters pars(rank, ranks, MPI_COMM_WORLD);
  // Construct exactly the parameters these objects consume; no input parser or output files are needed.
  pars.nx_in = 4; pars.ny_in = 10; pars.nz_in = 48; pars.nl_in = 7;
  pars.nspec_in = species_only ? ranks : 1;
  pars.nm_in = species_only ? local_nm : local_nm*ranks;
  pars.Zp = 1; pars.slab = slab; pars.nonTwist = false; pars.ExBshear = false;
  pars.debug = false; pars.use_NCCL = use_nccl;
  Grids grids(&pars);
  const int expected_ghosts = !species_only && ranks > 1 ? 2 : 0;
  ASSERT_EQ(grids.m_ghost, expected_ghosts) << "the full m +/- 2 stencil must be allocated and exchanged";
  ASSERT_EQ(grids.Nm, local_nm);
  ASSERT_EQ(grids.m_lo, species_only ? 0 : rank*local_nm);
  ASSERT_EQ(grids.size_G, sizeof(cuComplex)*static_cast<size_t>(grids.NakyNakxNz)*grids.Nl*(local_nm+2*expected_ghosts));
  MomentsG g(&pars, &grids);
  const int nr = grids.NakyNakxNz;
  const float poison = std::numeric_limits<float>::quiet_NaN();
  std::vector<cuComplex> storage(grids.size_G/sizeof(cuComplex));
  for (int epoch = 0; epoch < 2; ++epoch) {
    std::fill(storage.begin(), storage.end(), make_cuComplex(poison, poison));
    for (int m = 0; m < grids.Nm; ++m) for (int l = 0; l < grids.Nl; ++l) for (int column = 0; column < nr; ++column)
      storage[column + static_cast<size_t>(nr)*(l + grids.Nl*(m+grids.m_ghost))] =
        moment_value(grids.is_lo, m+grids.m_lo, l, column, epoch);
    ASSERT_EQ(cudaMemcpy(g.Gghost(), storage.data(), grids.size_G, cudaMemcpyHostToDevice), cudaSuccess);
    g.sync(true); // Default width is part of the regression: allocating two ghosts alone is insufficient.
    ASSERT_EQ(cudaMemcpy(storage.data(), g.Gghost(), grids.size_G, cudaMemcpyDeviceToHost), cudaSuccess);
    size_t mismatches = 0;
    for (int m = -grids.m_ghost; m < grids.Nm+grids.m_ghost; ++m) {
      const int global_m = m+grids.m_lo;
      if (global_m < 0 || global_m >= grids.Nm_glob) continue; // Physical end planes are zeroed by the kernel's tile fill.
      for (int l = 0; l < grids.Nl; ++l) for (int column = 0; column < nr; ++column) {
        const cuComplex expected = moment_value(grids.is_lo, global_m, l, column, epoch);
        const cuComplex actual = storage[column + static_cast<size_t>(nr)*(l + grids.Nl*(m+grids.m_ghost))];
        if (actual.x != expected.x || actual.y != expected.y) ++mismatches;
      }
    }
    EXPECT_EQ(mismatches, 0u) << "rank=" << rank << " epoch=" << epoch << ": owned and valid ghost planes must match global moments";
    check_slab_rhs(grids, g, epoch);
    // A failure on one rank must not leave its peers entering the next collective exchange alone.
    const int failed = ::testing::Test::HasFatalFailure() ? 1 : 0;
    int any_failed;
    MPI_Allreduce(&failed, &any_failed, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
    if (any_failed) return;
  }
}

TEST(SlabHermiteGhosts, SplitSlabPopulatesFullStencilMPI) { check_layout(false, 8, true, false); }
TEST(SlabHermiteGhosts, SplitSlabPopulatesFullStencilNCCL) { check_layout(false, 8, true, true); }
TEST(SlabHermiteGhosts, OneOwnedMomentMPI) { check_layout(false, 1, true, false); }
TEST(SlabHermiteGhosts, OneOwnedMomentNCCL) { check_layout(false, 1, true, true); }
TEST(SlabHermiteGhosts, NonSlabTwoGhostControl) { check_layout(false, 8, false, false); }
TEST(SlabHermiteGhosts, SpeciesOnlyZeroGhostControl) { check_layout(true, 16, true, false); }
TEST(SlabHermiteGhosts, SpeciesOnlyOneMomentZeroGhostControl) { check_layout(true, 1, true, false); }

} // namespace

int main(int argc, char** argv)
{
  MPI_Init(&argc, &argv);
  MPI_Comm local_comm;
  MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, 0, MPI_INFO_NULL, &local_comm);
  int local_rank;
  MPI_Comm_rank(local_comm, &local_rank);
  MPI_Comm_free(&local_comm);
  int devices;
  checkCuda(cudaGetDeviceCount(&devices));
  // Schedulers may expose only the rank's assigned GPU; otherwise select by node-local rank.
  checkCuda(cudaSetDevice(devices == 1 ? 0 : local_rank));
  ::testing::InitGoogleTest(&argc, argv);
  const int result = RUN_ALL_TESTS();
  MPI_Finalize();
  return result;
}
