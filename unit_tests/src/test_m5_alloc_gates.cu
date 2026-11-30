// GPU allocation and initialization contract tests for perf item M5:
//   1. LaguerreTransform creates no cuBLAS handle at construction (including inside Grids::init_ks_and_coords),
//      uploads its quadrature tables to device memory synchronized on stream 0 so non-blocking streams read valid
//      roots immediately, and creates/destroys one handle bound to its configured stream on the first transform call.
//   2. Fields leaves apar_ext and apar_ext_h null on GK runs and on snapshot Fields (allocate_apar_ext = false,
//      used by Diagnostics_GK::fields_old and Diagnostics_KREHM::fields_old), while preserving exact base std::rand()
//      draws on non-restart random_gaussian runs so Forcing::stir sees the identical RNG stream, and while allocating
//      and populating finite nonzero apar_ext modes on every KREHM equilibrium path (harris_sheet, periodic_equilibrium,
//      island_coalesce, gaussian_tube, random_gaussian) and leaving apar_ext zero on krehm-only and restart = true runs.
//   3. Solver_GK leaves nbar_tmp null when nprocs == 1 or use_NCCL = false (FS-27), allocates it when nprocs > 1 with
//      NCCL, and frees nbar and nbar_tmp with the allocator latched at construction (cudaFree vs cudaFreeHost) with no
//      CUDA runtime error.
//
// Like test_nccl_gate, this binary interposes NCCL and cuBLAS/hipBLAS entry points to count calls and verify handles,
// so build it standalone (make test_m5_alloc_gates), never into unit_tests.
#include <unistd.h>
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cerrno>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <system_error>
#include <vector>
#include <cstdint>
#include "gtest/gtest.h"
#include "mpi.h"
#include "parameters.h"
#include "grids.h"
#include "geometry.h"
#include "fields.h"
#include "moments.h"
#include "solver.h"
// Explicit relative path avoids shadowing by conda binutils's <env>/include/diagnostics.h in CFLAGS.
#include "../../include/diagnostics.h"
#include "ncdf.h"
#include "laguerre_transform.h"
#include "compact_modes.h"

#if !defined(__CUDA_ARCH__) && !defined(__HIP_DEVICE_COMPILE__)
namespace {

struct NcclCalls {
  int unique_ids = 0;
  std::vector<ncclComm_t> created, destroyed;
};

struct BlasCalls {
  std::vector<cublasHandle_t> created, destroyed;
  std::vector<cublasHandle_t> stream_handles;
  std::vector<cudaStream_t> streams_set;
  std::vector<cublasHandle_t> sgemm_handles;
};

NcclCalls nccl_calls;
BlasCalls blas_calls;
uintptr_t next_fake_handle = 0x20000;

}  // namespace

extern "C" {

ncclResult_t ncclGetUniqueId(ncclUniqueId* uniqueId) {
  nccl_calls.unique_ids++;
  *uniqueId = ncclUniqueId{};
  return ncclSuccess;
}

ncclResult_t ncclCommInitRank(ncclComm_t* comm, int, ncclUniqueId, int) {
  next_fake_handle += 8;
  *comm = reinterpret_cast<ncclComm_t>(next_fake_handle);
  nccl_calls.created.push_back(*comm);
  return ncclSuccess;
}

#ifdef NCCL_CONFIG_INITIALIZER
ncclResult_t ncclCommInitRankConfig(ncclComm_t* comm, int, ncclUniqueId, int, ncclConfig_t*) {
  next_fake_handle += 8;
  *comm = reinterpret_cast<ncclComm_t>(next_fake_handle);
  nccl_calls.created.push_back(*comm);
  return ncclSuccess;
}
#endif

#ifdef NCCL_SPLIT_NOCOLOR
ncclResult_t ncclCommSplit(ncclComm_t, int color, int, ncclComm_t* newcomm, ncclConfig_t*) {
  if (color == NCCL_SPLIT_NOCOLOR) {
    *newcomm = nullptr;
    return ncclSuccess;
  }
  next_fake_handle += 8;
  *newcomm = reinterpret_cast<ncclComm_t>(next_fake_handle);
  nccl_calls.created.push_back(*newcomm);
  return ncclSuccess;
}
#endif

ncclResult_t ncclCommDestroy(ncclComm_t comm) {
  if (comm != nullptr) nccl_calls.destroyed.push_back(comm);
  return ncclSuccess;
}

}  // extern "C"

#if defined(__HIPCC__)
extern "C" hipblasStatus_t hipblasCreate(hipblasHandle_t* handle) {
  next_fake_handle += 8;
  *handle = reinterpret_cast<hipblasHandle_t>(next_fake_handle);
  blas_calls.created.push_back(*handle);
  return HIPBLAS_STATUS_SUCCESS;
}

extern "C" hipblasStatus_t hipblasDestroy(hipblasHandle_t handle) {
  blas_calls.destroyed.push_back(handle);
  return HIPBLAS_STATUS_SUCCESS;
}

extern "C" hipblasStatus_t hipblasSetStream(hipblasHandle_t handle, hipStream_t streamId) {
  blas_calls.stream_handles.push_back(handle);
  blas_calls.streams_set.push_back(streamId);
  return HIPBLAS_STATUS_SUCCESS;
}

extern "C" hipblasStatus_t hipblasSgemmStridedBatched(
    hipblasHandle_t handle, hipblasOperation_t, hipblasOperation_t,
    int, int, int, const float*, const float*, int, long long,  // hipBLAS 3 (ROCm 7): long long strides
    const float*, int, long long, const float*, float*, int, long long, int) {
  blas_calls.sgemm_handles.push_back(handle);
  return HIPBLAS_STATUS_SUCCESS;
}
#else
extern "C" CUBLASAPI cublasStatus_t CUBLASWINAPI cublasCreate_v2(cublasHandle_t* handle) {
  next_fake_handle += 8;
  *handle = reinterpret_cast<cublasHandle_t>(next_fake_handle);
  blas_calls.created.push_back(*handle);
  return CUBLAS_STATUS_SUCCESS;
}

extern "C" CUBLASAPI cublasStatus_t CUBLASWINAPI cublasDestroy_v2(cublasHandle_t handle) {
  blas_calls.destroyed.push_back(handle);
  return CUBLAS_STATUS_SUCCESS;
}

extern "C" CUBLASAPI cublasStatus_t CUBLASWINAPI cublasSetStream_v2(cublasHandle_t handle, cudaStream_t streamId) {
  blas_calls.stream_handles.push_back(handle);
  blas_calls.streams_set.push_back(streamId);
  return CUBLAS_STATUS_SUCCESS;
}

extern "C" CUBLASAPI cublasStatus_t CUBLASWINAPI cublasSgemmStridedBatched(
    cublasHandle_t handle, cublasOperation_t, cublasOperation_t,
    int, int, int, const float*, const float*, int, long long int,
    const float*, int, long long int, const float*, float*, int, long long int, int) {
  blas_calls.sgemm_handles.push_back(handle);
  return CUBLAS_STATUS_SUCCESS;
}
#endif

namespace {

const std::string ONE_ION =
    "[species]\n z = [1.0]\n mass = [1.0]\n dens = [1.0]\n temp = [1.0]\n tprim = [2.0]\n"
    " fprim = [0.8]\n vnewk = [0.0]\n type = [\"ion\"]\n[Boltzmann]\n add_Boltzmann_species = true\n";

const std::string ION_ELECTRON =
    "[species]\n z = [1.0, -1.0]\n mass = [1.0, 2.7e-4]\n dens = [1.0, 1.0]\n"
    " temp = [1.0, 1.0]\n tprim = [2.0, 2.0]\n fprim = [0.8, 0.8]\n vnewk = [0.0, 0.0]\n"
    " type = [\"ion\", \"electron\"]\n[Boltzmann]\n add_Boltzmann_species = false\n";

class DeckFile {
 public:
  explicit DeckFile(const std::string& body) {
    std::string dir_template = (std::filesystem::temp_directory_path() / "gx_test_m5_XXXXXX").string();
    if (mkdtemp(dir_template.data()) == nullptr)
      throw std::system_error(errno, std::generic_category(), "mkdtemp " + dir_template);
    dir_ = dir_template;
    stem_ = (dir_ / "deck").string();
    std::ofstream deck(stem_ + ".in");
    deck << body;
    deck.close();
    if (deck.fail()) {
      std::filesystem::remove_all(dir_);
      throw std::runtime_error("could not write the deck " + stem_ + ".in");
    }
  }
  ~DeckFile() { std::filesystem::remove_all(dir_); }
  char* name() { return stem_.data(); }

 private:
  std::filesystem::path dir_;
  std::string stem_;
};

std::string make_deck(int nspecies, const std::string& species_block, const std::string& extra = "",
                      int nx = 8, int ny = 8) {
  return "[Dimensions]\n ntheta = 8\n nperiod = 1\n ny = " + std::to_string(ny) +
         "\n nx = " + std::to_string(nx) + "\n nhermite = 4\n nlaguerre = 3\n"
         " nspecies = " + std::to_string(nspecies) + "\n"
         "[Domain]\n y0 = 10.0\n x0 = 10.0\n boundary = \"linked\"\n"
         "[Time]\n dt = 0.05\n nstep = 4\n"
         "[Initialization]\n"
         "[Forcing]\n"
         "[Geometry]\n geo_option = \"s-alpha\"\n" + species_block + extra;
}

float verify_finite_and_max_norm(const cuComplex* d_buf, int count) {
  std::vector<cuComplex> h_buf(count);
  EXPECT_EQ(cudaMemcpy(h_buf.data(), d_buf, sizeof(cuComplex) * count, cudaMemcpyDeviceToHost), cudaSuccess);
  float max_norm = 0.0f;
  for (int i = 0; i < count; i++) {
    EXPECT_TRUE(std::isfinite(h_buf[i].x) && std::isfinite(h_buf[i].y)) << "non-finite mode at index " << i;
    max_norm = std::max(max_norm, std::hypot(h_buf[i].x, h_buf[i].y));
  }
  return max_norm;
}

TEST(M5AllocGates, GridsAndIdleLaguerreCreateZeroCublasHandles) {
  (void)cudaGetLastError();
  DeckFile file(make_deck(1, ONE_ION));
  Parameters pars(0, 1, MPI_COMM_WORLD);
  pars.get_nml_vars(file.name());

  blas_calls = BlasCalls{};
  Grids* grids = new Grids(&pars);
  // S_alpha_geo invokes Grids::init_ks_and_coords(), which constructs Grids's temporary LaguerreTransform(this, 1)
  // and populates muB_max and muB_maxJ.
  S_alpha_geo geo(&pars, grids);
  EXPECT_EQ(blas_calls.created.size(), 0u) << "Grids::init_ks_and_coords must not eagerly create a cuBLAS handle";
  EXPECT_EQ(blas_calls.destroyed.size(), 0u) << "Grids::init_ks_and_coords must not call cublasDestroy";
  ASSERT_TRUE(std::isfinite(grids->muB_max) && std::isfinite(grids->muB_maxJ));
  EXPECT_GT(grids->muB_max, 0.0f);
  EXPECT_GT(grids->muB_maxJ, grids->muB_max);

  cudaStream_t custom_stream = nullptr;
  ASSERT_EQ(cudaStreamCreateWithFlags(&custom_stream, cudaStreamNonBlocking), cudaSuccess);
  LaguerreTransform* idle_lag = new LaguerreTransform(grids, 2, custom_stream);
  EXPECT_EQ(blas_calls.created.size(), 0u) << "idle LaguerreTransform must not create a cuBLAS handle";
  std::vector<float> roots_h(grids->Nj, 0.0f);
  ASSERT_EQ(cudaMemcpyAsync(roots_h.data(), idle_lag->get_roots(),
                            sizeof(float) * grids->Nj, cudaMemcpyDeviceToHost, custom_stream), cudaSuccess);
  ASSERT_EQ(cudaStreamSynchronize(custom_stream), cudaSuccess);
  EXPECT_GT(roots_h[0], 0.0f);
  EXPECT_LT(roots_h[0], roots_h[1]);
  delete idle_lag;
  EXPECT_EQ(blas_calls.destroyed.size(), 0u) << "destroying an unused LaguerreTransform must not call cublasDestroy";

  LaguerreTransform* active_lag = new LaguerreTransform(grids, 2, custom_stream);
  float* G_d = nullptr;
  float* g_d = nullptr;
  ASSERT_EQ(cudaMalloc(&G_d, sizeof(float) * grids->NxNyNz * grids->Nl * 2), cudaSuccess);
  ASSERT_EQ(cudaMalloc(&g_d, sizeof(float) * grids->NxNyNz * grids->Nj * 2), cudaSuccess);

  active_lag->transformToGrid(G_d, g_d);
  active_lag->transformToSpectral(g_d, G_d);
  ASSERT_EQ(blas_calls.created.size(), 1u) << "transform calls must create one cuBLAS handle lazily and reuse it";
  EXPECT_NE(blas_calls.created[0], nullptr);
  ASSERT_EQ(blas_calls.streams_set.size(), 1u);
  EXPECT_EQ(blas_calls.stream_handles[0], blas_calls.created[0]);
  EXPECT_EQ(blas_calls.streams_set[0], custom_stream) << "lazy handle must bind the stream passed at construction";
  ASSERT_EQ(blas_calls.sgemm_handles.size(), 2u);
  EXPECT_EQ(blas_calls.sgemm_handles[0], blas_calls.created[0]);
  EXPECT_EQ(blas_calls.sgemm_handles[1], blas_calls.created[0]);

  delete active_lag;
  EXPECT_EQ(blas_calls.destroyed, blas_calls.created);

  cudaFree(g_d);
  cudaFree(G_d);
  cudaStreamDestroy(custom_stream);
  delete grids;
  EXPECT_EQ(blas_calls.destroyed.size(), 1u);
  EXPECT_EQ(cudaGetLastError(), cudaSuccess);
}

TEST(M5AllocGates, FieldsSkipsAparExtOnGkAndSnapshotsAndPopulatesAllEquilibria) {
  (void)cudaGetLastError();
  {
    DeckFile gk_file(make_deck(2, ION_ELECTRON, "[Physics]\n beta = 0.01\n fapar = 1.0\n fbpar = 1.0\n"));
    Parameters pars(0, 1, MPI_COMM_WORLD);
    pars.get_nml_vars(gk_file.name());
    Grids grids(&pars);
    S_alpha_geo geo(&pars, &grids);
    Fields fields(&pars, &grids);
    EXPECT_NE(fields.phi, nullptr);
    EXPECT_NE(fields.apar, nullptr);
    EXPECT_NE(fields.bpar, nullptr);
    EXPECT_EQ(fields.apar_ext, nullptr) << "GK electromagnetic run must not allocate apar_ext";
    EXPECT_EQ(fields.apar_ext_h, nullptr) << "GK electromagnetic run must not allocate apar_ext_h";
    EXPECT_EQ(cudaGetLastError(), cudaSuccess);
  }

  for (const char* eq_flag : {"harris_sheet", "periodic_equilibrium", "island_coalesce", "gaussian_tube"}) {
    SCOPED_TRACE(eq_flag);
    DeckFile eq_file(make_deck(1, ONE_ION,
                               std::string("[KREHM]\n krehm = true\n ") + eq_flag + " = true\n k0 = 1.0\n",
                               16, 16));
    Parameters pars(0, 1, MPI_COMM_WORLD);
    pars.get_nml_vars(eq_file.name());
    pars.fapar = 1.0f;
    Grids grids(&pars);
    S_alpha_geo geo(&pars, &grids);

    Fields primary(&pars, &grids, true);
    ASSERT_NE(primary.apar_ext, nullptr);
    ASSERT_NE(primary.apar_ext_h, nullptr);
    EXPECT_GT(verify_finite_and_max_norm(primary.apar_ext, grids.NakyNakxNz), 0.0f)
        << eq_flag << " initialization must populate finite nonzero Fourier modes in apar_ext";

    Fields snapshot(&pars, &grids, false);
    EXPECT_EQ(snapshot.apar_ext, nullptr) << "snapshot Fields (fields_old) must leave apar_ext null";
    EXPECT_EQ(snapshot.apar_ext_h, nullptr) << "snapshot Fields (fields_old) must leave apar_ext_h null";

    pars.restart = true;
    Fields restarted(&pars, &grids, true);
    ASSERT_NE(restarted.apar_ext, nullptr);
    EXPECT_EQ(verify_finite_and_max_norm(restarted.apar_ext, grids.NakyNakxNz), 0.0f)
        << "restart = true must allocate zeroed apar_ext without running equilibrium R2C";
    EXPECT_EQ(cudaGetLastError(), cudaSuccess);
  }

  auto sample_draws = [](int count = 8) {
    std::vector<int> out(count);
    for (int i = 0; i < count; i++) out[i] = std::rand();
    return out;
  };
  auto advance_random_gaussian_oracle = [](const Grids& grids) {
    const int expected_draw_count = (grids.Nx + 1) * grids.Nyc;
    for (int i = 0; i < expected_draw_count; i++) (void)std::rand();
  };

  {
    // random_gaussian populates modes with |kx| == 10 and ky == 10, requiring nx >= 32 and ny >= 32.
    DeckFile rg_file(make_deck(1, ONE_ION, "[KREHM]\n krehm = true\n random_gaussian = true\n", 32, 32));
    Parameters pars(0, 1, MPI_COMM_WORLD);
    pars.get_nml_vars(rg_file.name());
    Grids grids(&pars);
    S_alpha_geo geo(&pars, &grids);

    std::srand(4242);
    advance_random_gaussian_oracle(grids);
    const std::vector<int> expected_after_primary = sample_draws();

    std::srand(4242);
    Fields primary(&pars, &grids, true);
    EXPECT_EQ(sample_draws(), expected_after_primary)
        << "primary random_gaussian Fields must consume exactly (Nx + 1) * Nyc std::rand() draws";
    ASSERT_NE(primary.apar_ext, nullptr);
    std::vector<cuComplex> host(grids.NakyNakxNz);
    ASSERT_EQ(cudaMemcpy(host.data(), primary.apar_ext, sizeof(cuComplex) * host.size(), cudaMemcpyDeviceToHost), cudaSuccess);
    float max_target = 0.0f;
    for (int idz = 0; idz < grids.Nz; idz++) {
      for (int iakx = 0; iakx < grids.Nakx; iakx++) {
        const int kx = compact_kx_to_signed_kx(iakx, grids.Nakx);
        for (int iky = 0; iky < grids.Naky; iky++) {
          const cuComplex c = host[iky + iakx * grids.Naky + grids.NakyNakx * idz];
          ASSERT_TRUE(std::isfinite(c.x) && std::isfinite(c.y));
          if (std::abs(kx) == 10 && iky == 10) {
            max_target = std::max(max_target, std::hypot(c.x, c.y));
          } else {
            EXPECT_EQ(c.x, 0.0f) << "off-target mode must be zeroed at idz=" << idz << " iakx=" << iakx << " iky=" << iky;
            EXPECT_EQ(c.y, 0.0f) << "off-target mode must be zeroed at idz=" << idz << " iakx=" << iakx << " iky=" << iky;
          }
        }
      }
    }
    EXPECT_GT(max_target, 0.0f)
        << "random_gaussian must populate finite nonzero |kx|=10, ky=10 modes without copying uninitialized garbage";
  }

  {
    DeckFile krehm_only_file(make_deck(1, ONE_ION, "[KREHM]\n krehm = true\n"));
    Parameters pars(0, 1, MPI_COMM_WORLD);
    pars.get_nml_vars(krehm_only_file.name());
    Grids grids(&pars);
    S_alpha_geo geo(&pars, &grids);
    Fields primary(&pars, &grids, true);
    ASSERT_NE(primary.apar_ext, nullptr);
    EXPECT_EQ(verify_finite_and_max_norm(primary.apar_ext, grids.NakyNakxNz), 0.0f);
  }

  {
    DeckFile diag_gk_file(make_deck(
        1, ONE_ION,
        "[Diagnostics]\n fluxes = false\n omega = false\n fields = false\n moments = false\n free_energy = false\n"
        "[KREHM]\n random_gaussian = true\n",
        32, 32));
    Parameters pars(0, 1, MPI_COMM_WORLD);
    pars.parallel_io = false;
    pars.get_nml_vars(diag_gk_file.name());
    ASSERT_TRUE(Fields::needs_apar_ext(&pars));
    Grids grids(&pars);
    S_alpha_geo geo(&pars, &grids);

    std::srand(4242);
    const std::vector<int> unadvanced = sample_draws();
    std::srand(4242);
    advance_random_gaussian_oracle(grids);
    const std::vector<int> expected_base = sample_draws();
    ASSERT_NE(expected_base, unadvanced);

    {
      std::srand(4242);
      Fields base_fields_old(&pars, &grids, true);
      ASSERT_EQ(sample_draws(), expected_base)
          << "Fields(allocate_apar_ext=true) must consume exactly (Nx + 1) * Nyc draws";
    }
    {
      std::srand(4242);
      Diagnostics_GK diag_gk(&pars, &grids, &geo, nullptr, nullptr);
      EXPECT_EQ(sample_draws(), expected_base)
          << "Diagnostics_GK::fields_old must consume exactly (Nx + 1) * Nyc draws without allocating apar_ext";
    }
    EXPECT_EQ(cudaGetLastError(), cudaSuccess);
  }

  {
    DeckFile diag_krehm_file(make_deck(
        1, ONE_ION,
        "[Diagnostics]\n fluxes = false\n omega = true\n fields = false\n moments = false\n free_energy = false\n"
        "[KREHM]\n krehm = true\n random_gaussian = true\n",
        32, 32));
    Parameters pars(0, 1, MPI_COMM_WORLD);
    pars.parallel_io = false;
    pars.get_nml_vars(diag_krehm_file.name());
    ASSERT_TRUE(pars.write_omega) << "precondition: [Diagnostics] omega = true must enable write_omega";
    Grids grids(&pars);
    S_alpha_geo geo(&pars, &grids);

    std::srand(4242);
    const std::vector<int> unadvanced = sample_draws();
    std::srand(4242);
    advance_random_gaussian_oracle(grids);
    const std::vector<int> expected_base = sample_draws();
    ASSERT_NE(expected_base, unadvanced);

    {
      std::srand(4242);
      Diagnostics_KREHM diag_krehm(&pars, &grids, &geo, nullptr, nullptr);
      EXPECT_EQ(sample_draws(), expected_base)
          << "Diagnostics_KREHM::fields_old must consume exactly (Nx + 1) * Nyc draws without allocating apar_ext";
    }
    EXPECT_EQ(cudaGetLastError(), cudaSuccess);
  }

  {
    DeckFile diag_krehm_restart_file(make_deck(
        1, ONE_ION,
        "[Diagnostics]\n fluxes = false\n omega = true\n fields = false\n moments = false\n free_energy = false\n"
        "[KREHM]\n krehm = true\n random_gaussian = true\n",
        32, 32));
    Parameters pars(0, 1, MPI_COMM_WORLD);
    pars.parallel_io = false;
    pars.get_nml_vars(diag_krehm_restart_file.name());
    pars.restart = true;
    Grids grids(&pars);
    S_alpha_geo geo(&pars, &grids);

    std::srand(4242);
    const std::vector<int> unadvanced = sample_draws();
    std::srand(4242);
    Diagnostics_KREHM diag_krehm_restart(&pars, &grids, &geo, nullptr, nullptr);
    EXPECT_EQ(sample_draws(), unadvanced)
        << "restart = true must skip random_gaussian RNG draws on Diagnostics_KREHM::fields_old";
    EXPECT_EQ(cudaGetLastError(), cudaSuccess);
  }
}

TEST(M5AllocGates, SolverGkGatesNbarTmpOnSingleRankAndLatchesAllocatorMode) {
  for (bool use_nccl : {true, false}) {
    const std::string expert = std::string("[Physics]\n beta = 0.01\n fapar = 1.0\n fbpar = 1.0\n[Expert]\n use_NCCL = ") +
                               (use_nccl ? "true\n" : "false\n");
    {
      (void)cudaGetLastError();
      DeckFile file(make_deck(2, ION_ELECTRON, expert));
      Parameters pars(0, 1, MPI_COMM_WORLD);
      pars.get_nml_vars(file.name());
      ASSERT_EQ(pars.use_NCCL, use_nccl);
      Grids grids(&pars);
      S_alpha_geo geo(&pars, &grids);
      MomentsG g0(&pars, &grids, 0);
      MomentsG g1(&pars, &grids, 1);
      MomentsG* G_arr[2] = {&g0, &g1};
      Fields fields(&pars, &grids);
      Solver_GK* solver = new Solver_GK(&pars, &grids, &geo);
      EXPECT_NE(solver->nbar, nullptr) << "use_NCCL=" << use_nccl;
      EXPECT_EQ(solver->nbar_tmp, nullptr) << "single-rank Solver_GK must not allocate nbar_tmp (use_NCCL=" << use_nccl << ")";
      EXPECT_EQ(cudaGetLastError(), cudaSuccess)
          << "Solver_GK::Solver_GK left a CUDA error on nbar zeroing (use_NCCL=" << use_nccl << ")";
      solver->fieldSolve(G_arr, &fields);
      ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
      EXPECT_EQ(cudaGetLastError(), cudaSuccess)
          << "single-rank Solver_GK::fieldSolve left a CUDA error (use_NCCL=" << use_nccl << ")";
      // Flipping pars.use_NCCL after construction must not mismatch the deallocator in ~Solver_GK().
      pars.use_NCCL = !use_nccl;
      delete solver;
      EXPECT_EQ(cudaGetLastError(), cudaSuccess)
          << "~Solver_GK() left a CUDA error when freeing nbar (use_NCCL=" << use_nccl << ")";
    }
    for (int iproc : {0, 1}) {
      (void)cudaGetLastError();
      DeckFile file(make_deck(2, ION_ELECTRON, expert));
      Parameters pars(iproc, 2, MPI_COMM_WORLD);
      pars.get_nml_vars(file.name());
      ASSERT_EQ(pars.use_NCCL, use_nccl);
      Grids grids(&pars);
      ASSERT_EQ(grids.Nspecies, 1);
      S_alpha_geo geo(&pars, &grids);
      Solver_GK* solver = new Solver_GK(&pars, &grids, &geo);
      EXPECT_NE(solver->nbar, nullptr) << "nprocs=2 iproc=" << iproc << " use_NCCL=" << use_nccl;
      // FS-27: only the NCCL path stages its reduction in nbar_tmp; the host MPI path sums nbar in place
      if (use_nccl) {
        EXPECT_NE(solver->nbar_tmp, nullptr)
            << "multi-rank NCCL Solver_GK must allocate nbar_tmp (iproc=" << iproc << ")";
      } else {
        EXPECT_EQ(solver->nbar_tmp, nullptr)
            << "multi-rank use_NCCL = false Solver_GK must not allocate nbar_tmp (iproc=" << iproc << ")";
      }
      EXPECT_EQ(cudaGetLastError(), cudaSuccess)
          << "multi-rank Solver_GK::Solver_GK left a CUDA error (iproc=" << iproc << ", use_NCCL=" << use_nccl << ")";
      pars.use_NCCL = !use_nccl;
      delete solver;
      EXPECT_EQ(cudaGetLastError(), cudaSuccess)
          << "~Solver_GK() left a CUDA error on multi-rank teardown (iproc=" << iproc << ", use_NCCL=" << use_nccl << ")";
    }
  }
}

}  // namespace

int main(int argc, char* argv[]) {
  ::testing::InitGoogleTest(&argc, argv);
  MPI_Init(&argc, &argv);
  gx_init_file_io();
  const int status = RUN_ALL_TESTS();
  MPI_Finalize();
  return status;
}
#endif  // !__CUDA_ARCH__ && !__HIP_DEVICE_COMPILE__
