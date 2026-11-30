// Real MPI/CUDA setup test for Beer 4+2 decomposition handling; no RHS is evaluated.
// Run under an external timeout:
//   mpirun -n R ./test_beer_decomposition INPUT_STEM EXPECTED_HERMITE_RANKS
// INPUT_STEM.in selects beer4+2, global Nm=4 and Nl=2. Test slab=false/true, with
// (R, nspecies) = (1,1), (2,1), (4,1), (2,2), (4,2), (4,4).
// Unsplit/species-only cases must return 0. Hermite splits must return nonzero with
// the Beer42 setup diagnostic after BEER42_SETUP_READY. Status 3 means setup
// erroneously accepted the split (the pre-fix behavior). Repeat with -DNDEBUG.
#include <cstdio>
#include <cstdlib>
#include <mpi.h>
#include "closures.h"

namespace {

int check_setup(char* input_stem, int expected_hermite_ranks, int rank, int ranks)
{
  int devices;
  checkCuda(cudaGetDeviceCount(&devices));
  checkCuda(cudaSetDevice(rank % devices));
  Parameters pars(rank, ranks, MPI_COMM_WORLD);
  pars.get_nml_vars(input_stem);
  if (pars.closure_model_opt != Closure::beer42 || pars.nm_in != 4 || pars.nl_in != 2) {
    if (rank == 0) std::fprintf(stderr, "Beer42 test: input must select beer4+2 with Nm=4 and Nl=2\n");
    MPI_Abort(pars.mpcom, 2);
  }

  Grids grids(&pars);
  grids.init_ks_and_coords();
  S_alpha_geo geo(&pars, &grids);
  if (grids.nprocs_m != expected_hermite_ranks) {
    if (rank == 0) std::fprintf(stderr, "Beer42 test: expected %d Hermite ranks, got %d\n",
                                expected_hermite_ranks, grids.nprocs_m);
    MPI_Abort(pars.mpcom, 2);
  }
  checkCuda(cudaDeviceSynchronize());
  if (rank == 0) {
    std::printf("BEER42_SETUP_READY hermite_ranks=%d species=%d slab=%d\n",
                grids.nprocs_m, pars.nspec_in, pars.slab);
    std::fflush(stdout);
  }
  MPI_Barrier(pars.mpcom);

  Beer42 closure(&pars, &grids, &geo, nullptr);
  checkCuda(cudaDeviceSynchronize());
  if (grids.nprocs_m > 1) {
    if (rank == 0) std::fprintf(stderr, "Beer42 test: Beer42 erroneously accepted a Hermite split\n");
    return 3;
  }
  if (rank == 0) std::printf("BEER42_SUPPORTED_SETUP_PASS\n");
  return 0;
}

} // namespace

int main(int argc, char** argv)
{
  MPI_Init(&argc, &argv);
  int rank, ranks;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &ranks);
  if (argc != 3) {
    if (rank == 0) std::fprintf(stderr, "usage: test_beer_decomposition INPUT_STEM EXPECTED_HERMITE_RANKS\n");
    MPI_Abort(MPI_COMM_WORLD, 2);
  }
  const int result = check_setup(argv[1], std::atoi(argv[2]), rank, ranks);
  MPI_Finalize();
  return result;
}
