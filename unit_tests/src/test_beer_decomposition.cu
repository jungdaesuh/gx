// Real MPI/CUDA setup probe for FS-52; no RHS is evaluated. Run under an external timeout:
//   mpirun -n R ./test_beer_decomposition INPUT_STEM EXPECTED_HERMITE_RANKS
// INPUT_STEM.in selects beer4+2, global Nm=4 and Nl=2. Test slab=false/true, with
// (R, nspecies) = (1,1), (2,1), (4,1), (2,2), (4,2), (4,4).
// Unsplit/species-only cases must return 0. Hermite splits must return exactly 1 with
// the Beer42 setup diagnostic after FS52_SETUP_READY. Status 3 means setup erroneously
// accepted the split (the pre-fix behavior). Other exits/timeouts are harness failures.
// Repeat with libgx.a, not just this driver, built with -DNDEBUG.
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <mpi.h>
#include "closures.h"

namespace {

int check_setup(char* input_stem, int expected_hermite_ranks, int rank, int ranks)
{
  int devices;
  checkCuda(cudaGetDeviceCount(&devices));
  checkCuda(cudaSetDevice(rank % devices)); // same assignment as GX's standalone main
  Parameters pars(rank, ranks, MPI_COMM_WORLD);
  pars.get_nml_vars(input_stem);
  if (pars.closure_model_opt != Closure::beer42 || pars.nm_in != 4 || pars.nl_in != 2) {
    if (rank == 0) std::fprintf(stderr, "FS52: input must select beer4+2 with Nm=4 and Nl=2\n");
    MPI_Abort(pars.mpcom, 2);
  }

  Grids grids(&pars);
  grids.init_ks_and_coords();
  S_alpha_geo geo(&pars, &grids);
  if (grids.nprocs_m != expected_hermite_ranks) {
    if (rank == 0) std::fprintf(stderr, "FS52: expected %d Hermite ranks, got %d\n",
                                expected_hermite_ranks, grids.nprocs_m);
    MPI_Abort(pars.mpcom, 2);
  }
  checkCuda(cudaDeviceSynchronize());
  if (rank == 0) {
    std::printf("FS52_SETUP_READY hermite_ranks=%d species=%d slab=%d\n",
                grids.nprocs_m, pars.nspec_in, pars.slab);
    std::fflush(stdout);
  }
  MPI_Barrier(pars.mpcom);

  // The constructor does not use GradParallel; no transform or RHS fixture is needed.
  Beer42 closure(&pars, &grids, &geo, nullptr);
  checkCuda(cudaDeviceSynchronize());
  if (grids.nprocs_m > 1) {
    if (rank == 0) std::fprintf(stderr, "FS52: Beer42 erroneously accepted a Hermite split\n");
    return 3;
  }
  const std::vector<int> expected_replacements = {5, 7};
  const int local_failed = closure.replaced_moments() != expected_replacements;
  int failed;
  MPI_Allreduce(&local_failed, &failed, 1, MPI_INT, MPI_MAX, pars.mpcom);
  if (rank == 0) std::printf("FS52_SUPPORTED_SETUP_%s\n", failed ? "FAIL" : "PASS");
  return failed ? 3 : 0;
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
