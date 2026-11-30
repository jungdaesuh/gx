// Standalone GPU + MPI 0-ULP oracle test for FS-61 (Forcing::stir step dt + Hermite-split moment ownership):
//   1. Unsplit GPU test (runs at np = 1 and np >= 2): all 5 production steppers (RungeKutta3, RungeKutta4, SSPx2,
//      SSPx3, Ketcheson10) with adaptive dt (pars.dt != dt_step) produce 0-ULP identical state and field trajectories
//      across two runs that differ only in unused [Time] dt = 0.05 vs dt = 0.25 (while sharing dt_max = 1.0 and cfl),
//      across KzForcing, HeliInjForcing, genForcing, and KzForcingImpulse.
//   2. Multi-rank Hermite-split GPU test (runs at np = 2 with nspecies = 1 -> nprocs_m = 2, skipped at np = 1):
//      for all 8 stir_field modes (density, upar, tpar, tperp, qpar, qperp, ppar, pperp) and all 4 Forcing classes,
//      a multi-step forced nonlinear GK trajectory under nprocs_m = 2 matches an independent np = 1 (MPI_COMM_SELF)
//      trajectory bit-for-bit (0 ULP) on every interior (l, m, z, kx, ky) mode of MomentsG and Fields::phi.
#include <mpi.h>
#include <unistd.h>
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
#include <utility>
#include <vector>
#include "gtest/gtest.h"
#include "parameters.h"
#include "grids.h"
#include "geometry.h"
#include "moments.h"
#include "fields.h"
#include "linear.h"
#include "nonlinear.h"
#include "solver.h"
#include "forcing.h"
#include "timestepper.h"
#include "scratch_arena.h"
#include "ncdf.h"

namespace {

class DeckFile {
 public:
  explicit DeckFile(const std::string& body)
  {
    std::string dir_template = (std::filesystem::temp_directory_path() / "gx_test_fs61_gpu_XXXXXX").string();
    if (mkdtemp(dir_template.data()) == nullptr) {
      throw std::system_error(errno, std::generic_category(), "mkdtemp " + dir_template);
    }
    dir_ = dir_template;
    stem_ = (dir_ / "deck").string();
    std::ofstream deck(stem_ + ".in");
    deck << body;
    deck.close();
    if (deck.fail()) {
      std::filesystem::remove_all(dir_);
      throw std::runtime_error("could not write deck " + stem_ + ".in");
    }
  }
  ~DeckFile() { std::filesystem::remove_all(dir_); }
  char* name() { return stem_.data(); }

 private:
  std::filesystem::path dir_;
  std::string stem_;
};

std::string fmt_double(double v)
{
  char buf[64];
  const int n = std::snprintf(buf, sizeof(buf), "%.17g", v);
  if (n <= 0 || static_cast<size_t>(n) >= sizeof(buf)) {
    throw std::runtime_error("fmt_double snprintf failed");
  }
  std::string s(buf);
  if (std::isfinite(v) && s.find_first_of(".eE") == std::string::npos) {
    s += ".0";
  }
  return s;
}

std::string make_forced_deck(const std::string& scheme, double dt_in, const std::string& forcing_type,
                             const std::string& stir_field, bool fixed_dt = false)
{
  return "[Dimensions]\n ntheta = 8\n nperiod = 1\n ny = 10\n nx = 10\n nhermite = 4\n nlaguerre = 2\n nspecies = 1\n"
         "[Domain]\n y0 = 10.0\n x0 = 10.0\n boundary = \"linked\"\n"
         "[Physics]\n nonlinear_mode = true\n"
         "[Time]\n scheme = \"" +
         scheme + "\"\n dt = " + fmt_double(dt_in) + "\n dt_max = 1.0\n dt_min = 1.0e-7\n cfl = 0.9\n fixed_dt = " +
         (fixed_dt ? "true" : "false") +
         "\n[Initialization]\n init_single = false\n random_init = true\n random_seed = 20261115\n"
         " init_field = \"density\"\n init_amp = 1.0e-2\n"
         "[Forcing]\n forcing_init = true\n forcing_type = \"" +
         forcing_type + "\"\n stir_field = \"" + stir_field +
         "\"\n forcing_amp = 0.5\n pos_forcing_amp = 0.45\n neg_forcing_amp = 0.25\n"
         " forcing_index = 1\n forcing_k2min = 0\n forcing_k2max = 2\n forcing_kz = 1\n"
         "[Geometry]\n geo_option = \"s-alpha\"\n eps = 0.18\n rmaj = 2.77778\n qinp = 1.4\n shat = 0.8\n"
         "[species]\n z = [1.0]\n mass = [1.0]\n dens = [1.0]\n temp = [1.0]\n"
         " tprim = [2.49]\n fprim = [0.8]\n vnewk = [0.01]\n type = [\"ion\"]\n"
         "[Boltzmann]\n add_Boltzmann_species = true\n Boltzmann_type = \"electrons\"\n tau_fac = 1.0\n";
}

std::unique_ptr<Forcing> build_forcing(Parameters* pars, Grids* grids)
{
  if (pars->forcing_type == "Kz") return std::make_unique<KzForcing>(pars, grids);
  if (pars->forcing_type == "KzImpulse") return std::make_unique<KzForcingImpulse>(pars, grids);
  if (pars->forcing_type == "general") return std::make_unique<genForcing>(pars, grids);
  if (pars->forcing_type == "HeliInj") return std::make_unique<HeliInjForcing>(pars, grids);
  throw std::runtime_error("unexpected forcing_type " + pars->forcing_type);
}

std::unique_ptr<Timestepper> build_stepper(Linear* linear, Nonlinear* nonlinear, Solver* solver, Parameters* pars,
                                           Grids* grids, Forcing* forcing)
{
  switch (pars->scheme_opt) {
    case Tmethod::rk3: return std::make_unique<RungeKutta3>(linear, nonlinear, solver, pars, grids, forcing, nullptr, pars->dt);
    case Tmethod::rk4: return std::make_unique<RungeKutta4>(linear, nonlinear, solver, pars, grids, forcing, nullptr, pars->dt);
    case Tmethod::sspx2: return std::make_unique<SSPx2>(linear, nonlinear, solver, pars, grids, forcing, nullptr, pars->dt);
    case Tmethod::sspx3: return std::make_unique<SSPx3>(linear, nonlinear, solver, pars, grids, forcing, nullptr, pars->dt);
    case Tmethod::k10: return std::make_unique<Ketcheson10>(linear, nonlinear, solver, pars, grids, forcing, nullptr, pars->dt);
  }
  throw std::runtime_error("unexpected scheme_opt");
}

struct TrajectorySnapshot {
  double t = 0.0;
  double last_dt = 0.0;
  std::vector<cuComplex> g_interior;  // [Nl * Nm_glob * NakyNakxNz]
  std::vector<cuComplex> phi;         // [NakyNakxNz]
};

TrajectorySnapshot run_trajectory_on_comm(const std::string& deck_body, MPI_Comm comm, int nsteps)
{
  int iproc = 0, nprocs = 1;
  MPI_Comm_rank(comm, &iproc);
  MPI_Comm_size(comm, &nprocs);

  DeckFile deck(deck_body);
  Parameters pars(iproc, nprocs, comm);
  pars.parallel_io = false;
  if (nprocs == 1) pars.use_NCCL = false;
  pars.get_nml_vars(deck.name());

  Grids grids(&pars);
  S_alpha_geo geo(&pars, &grids);
  ScratchArena arena;
  Linear_GK::reserve_scratch(&pars, &grids, arena.cursor(ScratchPhase::rhs));
  Nonlinear_GK::reserve_scratch(&pars, &grids, &arena);
  Solver_GK::reserve_scratch(&pars, &grids, arena.cursor(ScratchPhase::rhs));
  arena.allocate();

  std::srand(20261115u);
  Fields fields(&pars, &grids);
  Linear_GK linear(&pars, &grids, &geo, &arena.cursor(ScratchPhase::rhs));
  Nonlinear_GK nonlinear(&pars, &grids, &geo, &arena);
  Solver_GK solver(&pars, &grids, &geo, &arena.cursor(ScratchPhase::rhs));
  arena.seal();

  auto forcing = build_forcing(&pars, &grids);
  MomentsG* g_arr[1] = {new MomentsG(&pars, &grids, grids.is_lo)};
  double t = 0.0;
  g_arr[0]->set_zero();
  g_arr[0]->initialConditions(&t);
  g_arr[0]->sync(true);
  solver.fieldSolve(g_arr, &fields);

  auto stepper = build_stepper(&linear, &nonlinear, &solver, &pars, &grids, forcing.get());
  for (int step = 0; step < nsteps; ++step) {
    if (!stepper->advance(&t, g_arr, &fields)) {
      throw std::runtime_error("unexpected refused step");
    }
  }
  (void)checkCuda(cudaDeviceSynchronize());

  const size_t slab = static_cast<size_t>(grids.NakyNakxNz);
  TrajectorySnapshot snap;
  snap.t = t;
  snap.last_dt = stepper->get_dt();
  snap.phi.resize(slab);
  (void)checkCuda(cudaMemcpy(snap.phi.data(), fields.phi, slab * sizeof(cuComplex), cudaMemcpyDeviceToHost));

  std::vector<cuComplex> local_lm(static_cast<size_t>(grids.Nl * grids.Nm) * slab);
  for (int l = 0; l < grids.Nl; ++l) {
    for (int m_loc = 0; m_loc < grids.Nm; ++m_loc) {
      const size_t dst_off = static_cast<size_t>(l * grids.Nm + m_loc) * slab;
      (void)checkCuda(
          cudaMemcpy(local_lm.data() + dst_off, g_arr[0]->G(l, m_loc), slab * sizeof(cuComplex), cudaMemcpyDeviceToHost));
    }
  }
  delete g_arr[0];

  if (nprocs == 1) {
    snap.g_interior = std::move(local_lm);
  } else {
    if (iproc == 0) {
      snap.g_interior.resize(static_cast<size_t>(grids.Nl * grids.Nm_glob) * slab);
    }
    for (int l = 0; l < grids.Nl; ++l) {
      const cuComplex* send_ptr = local_lm.data() + static_cast<size_t>(l * grids.Nm) * slab;
      cuComplex* recv_ptr =
          (iproc == 0) ? (snap.g_interior.data() + static_cast<size_t>(l * grids.Nm_glob) * slab) : nullptr;
      const int send_bytes = static_cast<int>(static_cast<size_t>(grids.Nm) * slab * sizeof(cuComplex));
      MPI_Gather(send_ptr, send_bytes, MPI_BYTE, recv_ptr, send_bytes, MPI_BYTE, 0, comm);
    }
  }
  return snap;
}

TEST(FS61ForcingGpu, AdaptiveStepDtIndependentOfUnusedInputDtAcrossSteppersAndForcingTypes)
{
  int iproc = 0;
  MPI_Comm_rank(MPI_COMM_WORLD, &iproc);
  if (iproc != 0) {
    GTEST_SKIP() << "Single-rank GPU oracle runs on rank 0 via MPI_COMM_SELF";
  }

  for (const char* scheme : {"rk3", "rk4", "sspx2", "sspx3", "k10"}) {
    const TrajectorySnapshot arm_a =
        run_trajectory_on_comm(make_forced_deck(scheme, 0.05, "Kz", "tpar"), MPI_COMM_SELF, /*nsteps=*/4);
    const TrajectorySnapshot arm_b =
        run_trajectory_on_comm(make_forced_deck(scheme, 0.25, "Kz", "tpar"), MPI_COMM_SELF, /*nsteps=*/4);
    EXPECT_NE(arm_a.last_dt, 0.05) << "scheme=" << scheme;
    EXPECT_NE(arm_b.last_dt, 0.25) << "scheme=" << scheme;
    EXPECT_DOUBLE_EQ(arm_a.t, arm_b.t) << "scheme=" << scheme;
    ASSERT_EQ(arm_a.g_interior.size(), arm_b.g_interior.size()) << "scheme=" << scheme;
    EXPECT_EQ(std::memcmp(arm_a.g_interior.data(), arm_b.g_interior.data(), arm_a.g_interior.size() * sizeof(cuComplex)),
              0)
        << "G mismatch between dt_in=0.05 and dt_in=0.25 on scheme=" << scheme;
    EXPECT_EQ(std::memcmp(arm_a.phi.data(), arm_b.phi.data(), arm_a.phi.size() * sizeof(cuComplex)), 0)
        << "phi mismatch between dt_in=0.05 and dt_in=0.25 on scheme=" << scheme;
  }

  for (const char* ftype : {"Kz", "KzImpulse", "general", "HeliInj"}) {
    const TrajectorySnapshot arm_a =
        run_trajectory_on_comm(make_forced_deck("rk3", 0.05, ftype, "ppar"), MPI_COMM_SELF, /*nsteps=*/4);
    const TrajectorySnapshot arm_b =
        run_trajectory_on_comm(make_forced_deck("rk3", 0.25, ftype, "ppar"), MPI_COMM_SELF, /*nsteps=*/4);
    EXPECT_EQ(std::memcmp(arm_a.g_interior.data(), arm_b.g_interior.data(), arm_a.g_interior.size() * sizeof(cuComplex)),
              0)
        << "G mismatch on forcing_type=" << ftype;
    EXPECT_EQ(std::memcmp(arm_a.phi.data(), arm_b.phi.data(), arm_a.phi.size() * sizeof(cuComplex)), 0)
        << "phi mismatch on forcing_type=" << ftype;
  }
}

TEST(FS61ForcingGpu, HermiteSplitNp2BitwiseEqualsUnsplitNp1AcrossAllStirFieldsAndForcingTypes)
{
  int iproc = 0, nprocs = 1;
  MPI_Comm_rank(MPI_COMM_WORLD, &iproc);
  MPI_Comm_size(MPI_COMM_WORLD, &nprocs);
  if (nprocs != 2) {
    GTEST_SKIP() << "Hermite-split np2 vs np1 0-ULP GPU test runs under -n 2 (got nprocs=" << nprocs << ")";
  }

  const char* stir_fields[] = {"density", "upar", "tpar", "tperp", "qpar", "qperp", "ppar", "pperp"};
  const char* forcing_types[] = {"Kz", "KzImpulse", "general", "HeliInj"};

  for (const char* ftype : forcing_types) {
    for (const char* sfield : stir_fields) {
      SCOPED_TRACE(std::string(ftype) + "/" + sfield);
      const std::string deck = make_forced_deck("rk3", 0.05, ftype, sfield);
      const TrajectorySnapshot split = run_trajectory_on_comm(deck, MPI_COMM_WORLD, /*nsteps=*/5);
      MPI_Barrier(MPI_COMM_WORLD);
      if (iproc == 0) {
        const TrajectorySnapshot unsplit = run_trajectory_on_comm(deck, MPI_COMM_SELF, /*nsteps=*/5);
        EXPECT_DOUBLE_EQ(split.t, unsplit.t);
        EXPECT_DOUBLE_EQ(split.last_dt, unsplit.last_dt);
        ASSERT_EQ(split.g_interior.size(), unsplit.g_interior.size());
        EXPECT_EQ(
            std::memcmp(split.g_interior.data(), unsplit.g_interior.data(), unsplit.g_interior.size() * sizeof(cuComplex)),
            0)
            << "Hermite-split np2 vs np1 MomentsG 0-ULP mismatch for " << ftype << "/" << sfield;
        EXPECT_EQ(std::memcmp(split.phi.data(), unsplit.phi.data(), unsplit.phi.size() * sizeof(cuComplex)), 0)
            << "Hermite-split np2 vs np1 phi 0-ULP mismatch for " << ftype << "/" << sfield;
      }
      MPI_Barrier(MPI_COMM_WORLD);
    }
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
    if (checkCuda(cudaGetDevice(&bound_dev)) != cudaSuccess ||
        checkCuda(cudaGetDeviceProperties(&prop, bound_dev)) != cudaSuccess) {
      MPI_Abort(MPI_COMM_WORLD, 1);
      return 1;
    }
#if !defined(__HIPCC__)
    const unsigned char* u = reinterpret_cast<const unsigned char*>(prop.uuid.bytes);
    std::printf(
        "RUNTIME_GPU_BIND rank=%d dev=%d name=%s uuid=GPU-%02x%02x%02x%02x-%02x%02x-%02x%02x-%02x%02x-%02x%02x%02x%02x%02x%02x\n",
        iproc, bound_dev, prop.name, u[0], u[1], u[2], u[3], u[4], u[5], u[6], u[7], u[8], u[9], u[10], u[11], u[12],
        u[13], u[14], u[15]);
#else
    std::printf("RUNTIME_GPU_BIND rank=%d dev=%d name=%s uuid=HIP-dev%d\n", iproc, bound_dev, prop.name, bound_dev);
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
