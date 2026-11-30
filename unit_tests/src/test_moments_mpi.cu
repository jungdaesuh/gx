// FS-36: run this standalone binary with 2, 3 and 4 MPI ranks and CUDA-aware MPI.
// Grids also initializes real NCCL communicators, so assign one GPU to each local rank.
// NCCL never supplies expected data: every component is checked against its global Hermite label.
#include <vector>
#include "gtest/gtest.h"
#include "moments.h"

namespace {

cuComplex interior_value(int epoch, int global_m, int l, int xyz)
{
  const float label = static_cast<float>(epoch*100000 + (global_m+1)*10000 + l*1000 + xyz+1);
  return make_cuComplex(label, -label-0.5f);
}

cuComplex ghost_poison(int epoch, int rank, int local_m)
{
  const float label = static_cast<float>(epoch*1000 + rank*10 + local_m+3);
  return make_cuComplex(-label, label+0.25f);
}

TEST(MomentsMPI, SingleOwnedPlaneRefreshesEveryValidGhost)
{
  int rank, ranks;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &ranks);
  ASSERT_GE(ranks, 2) << "Run with mpiexec -n 2, -n 3 or -n 4";
  ASSERT_LE(ranks, 4) << "Run with mpiexec -n 2, -n 3 or -n 4";

  // Only the parameters consumed by Grids construction are needed; no input parser or output files.
  Parameters pars(rank, ranks, MPI_COMM_WORLD);
  pars.nx_in = 4;
  pars.ny_in = 4;
  pars.nz_in = 4;
  pars.nl_in = 3;
  pars.nm_in = ranks;
  pars.nspec_in = 1;
  pars.Zp = 1;
  pars.slab = false;
  pars.nonTwist = false;
  pars.ExBshear = false;
  pars.debug = false;
  pars.use_NCCL = false;
  Grids grids(&pars);
  ASSERT_EQ(grids.Nm, 1);
  ASSERT_EQ(grids.m_ghost, 2);
  ASSERT_EQ(grids.m_lo, rank);
  ASSERT_EQ(grids.nprocs_m, ranks);
  MomentsG moments(&pars, &grids);

  const size_t plane_elements = static_cast<size_t>(grids.NakyNakxNz)*grids.Nl;
  std::vector<cuComplex> before(grids.size_G/sizeof(cuComplex));
  std::vector<cuComplex> after(before.size());
  for (int epoch = 1; epoch <= 2; ++epoch) {
    for (int m = -2; m <= 2; ++m)
      for (int l = 0; l < grids.Nl; ++l)
        for (int xyz = 0; xyz < grids.NakyNakxNz; ++xyz) {
          const size_t index = static_cast<size_t>(m+2)*plane_elements + l*grids.NakyNakxNz + xyz;
          before[index] = m == 0 ? interior_value(epoch, rank, l, xyz) : ghost_poison(epoch, rank, m);
        }
    ASSERT_EQ(cudaMemcpy(moments.Gghost(), before.data(), grids.size_G, cudaMemcpyHostToDevice), cudaSuccess);

    // Call the production MPI exchange on device allocations, including the distance-two messages at >=3 ranks.
    moments.syncMPI(2);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(after.data(), moments.Gghost(), grids.size_G, cudaMemcpyDeviceToHost), cudaSuccess);

    for (int m = -2; m <= 2; ++m) {
      const int global_m = grids.m_lo + m;
      for (int l = 0; l < grids.Nl; ++l)
        for (int xyz = 0; xyz < grids.NakyNakxNz; ++xyz) {
          SCOPED_TRACE(::testing::Message() << "rank " << rank << " epoch " << epoch << " local m " << m
                                          << " l " << l << " xyz " << xyz);
          const size_t index = static_cast<size_t>(m+2)*plane_elements + l*grids.NakyNakxNz + xyz;
          const cuComplex expected = global_m >= 0 && global_m < grids.Nm_glob
            ? interior_value(epoch, global_m, l, xyz) : before[index];
          EXPECT_EQ(after[index].x, expected.x);
          EXPECT_EQ(after[index].y, expected.y);
        }
    }
  }
}

} // namespace

int main(int argc, char* argv[])
{
  MPI_Init(&argc, &argv);
  ::testing::InitGoogleTest(&argc, argv);
  MPI_Comm node_comm;
  int local_rank;
  MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, 0, MPI_INFO_NULL, &node_comm);
  MPI_Comm_rank(node_comm, &local_rank);
  MPI_Comm_free(&node_comm);
  // Schedulers may expose just this rank's GPU; otherwise use the node-local rank's device.
  int visible_devices;
  checkCuda(cudaGetDeviceCount(&visible_devices));
  checkCuda(cudaSetDevice(visible_devices == 1 ? 0 : local_rank));
  const int local_status = RUN_ALL_TESTS();
  int global_status;
  MPI_Allreduce(&local_status, &global_status, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
  MPI_Finalize();
  return global_status;
}
