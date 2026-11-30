// Standalone GPU trajectory test for FS-63 (SSPx2 and Ketcheson10 honour [Time] fixed_dt = true):
//   1. With fixed_dt = true and dyadic dt = 0.00390625 (strictly smaller than CFL dt and dt_max), SSPx2 and Ketcheson10
//      step by exact dt at every step, and trajectories with distinct unused cfl (0.9 vs 0.4) and dt_max (1.0 vs 0.5)
//      are 0-ULP bitwise identical on MomentsG and Fields::phi.
//   2. With fixed_dt = false, SSPx2 and Ketcheson10 adapt dt via CFL (get_dt() != dt_in) as before.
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
#include "timestepper.h"
#include "scratch_arena.h"
#include "ncdf.h"

namespace {

class DeckFile {
 public:
  explicit DeckFile(const std::string& body)
  {
    std::string dir_template = (std::filesystem::temp_directory_path() / "gx_test_fs63_gpu_XXXXXX").string();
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

std::string make_deck(const std::string& scheme, bool fixed_dt, double dt_in, double dt_max, double cfl)
{
  return "[Dimensions]\n ntheta = 8\n nperiod = 1\n ny = 10\n nx = 10\n nhermite = 4\n nlaguerre = 2\n nspecies = 1\n"
         "[Domain]\n y0 = 10.0\n x0 = 10.0\n boundary = \"linked\"\n"
         "[Physics]\n nonlinear_mode = true\n"
         "[Time]\n scheme = \"" +
         scheme + "\"\n dt = " + fmt_double(dt_in) + "\n dt_max = " + fmt_double(dt_max) +
         "\n dt_min = 1.0e-7\n cfl = " + fmt_double(cfl) + "\n fixed_dt = " + (fixed_dt ? "true" : "false") +
         "\n[Initialization]\n init_single = false\n random_init = true\n random_seed = 20261115\n"
         " init_field = \"density\"\n init_amp = 1.0e-2\n"
         "[Geometry]\n geo_option = \"s-alpha\"\n eps = 0.18\n rmaj = 2.77778\n qinp = 1.4\n shat = 0.8\n"
         "[species]\n z = [1.0]\n mass = [1.0]\n dens = [1.0]\n temp = [1.0]\n"
         " tprim = [2.49]\n fprim = [0.8]\n vnewk = [0.01]\n type = [\"ion\"]\n"
         "[Boltzmann]\n add_Boltzmann_species = true\n Boltzmann_type = \"electrons\"\n tau_fac = 1.0\n";
}

struct Snapshot {
  std::vector<double> step_dts;
  double t = 0.0;
  std::vector<cuComplex> g_interior;
  std::vector<cuComplex> phi;
};

Snapshot run_steps(const std::string& scheme, bool fixed_dt, double dt_in, double dt_max, double cfl, int nsteps)
{
  DeckFile deck(make_deck(scheme, fixed_dt, dt_in, dt_max, cfl));
  Parameters pars(0, 1, MPI_COMM_SELF);
  pars.parallel_io = false;
  pars.use_NCCL = false;
  pars.get_nml_vars(deck.name());

  Grids grids(&pars);
  S_alpha_geo geo(&pars, &grids);
  ScratchArena arena;
  Linear_GK::reserve_scratch(&pars, &grids, arena.cursor(ScratchPhase::rhs));
  Nonlinear_GK::reserve_scratch(&pars, &grids, &arena);
  Solver_GK::reserve_scratch(&pars, &grids, arena.cursor(ScratchPhase::rhs));
  arena.allocate();

  Fields fields(&pars, &grids);
  Linear_GK linear(&pars, &grids, &geo, &arena.cursor(ScratchPhase::rhs));
  Nonlinear_GK nonlinear(&pars, &grids, &geo, &arena);
  Solver_GK solver(&pars, &grids, &geo, &arena.cursor(ScratchPhase::rhs));
  arena.seal();

  MomentsG* g_arr[1] = {new MomentsG(&pars, &grids, 0)};
  double t = 0.0;
  g_arr[0]->set_zero();
  g_arr[0]->initialConditions(&t);
  g_arr[0]->sync(true);
  solver.fieldSolve(g_arr, &fields);

  std::unique_ptr<Timestepper> stepper =
      (scheme == "sspx2")
          ? std::unique_ptr<Timestepper>(new SSPx2(&linear, &nonlinear, &solver, &pars, &grids, nullptr, nullptr, pars.dt))
          : std::unique_ptr<Timestepper>(
                new Ketcheson10(&linear, &nonlinear, &solver, &pars, &grids, nullptr, nullptr, pars.dt));

  Snapshot snap;
  for (int s = 0; s < nsteps; ++s) {
    if (!stepper->advance(&t, g_arr, &fields)) {
      throw std::runtime_error("unexpected refused step");
    }
    snap.step_dts.push_back(stepper->get_dt());
  }
  (void)checkCuda(cudaDeviceSynchronize());
  snap.t = t;

  const size_t slab = static_cast<size_t>(grids.NakyNakxNz);
  snap.phi.resize(slab);
  (void)checkCuda(cudaMemcpy(snap.phi.data(), fields.phi, slab * sizeof(cuComplex), cudaMemcpyDeviceToHost));
  snap.g_interior.resize(static_cast<size_t>(grids.Nl * grids.Nm) * slab);
  for (int l = 0; l < grids.Nl; ++l) {
    for (int m = 0; m < grids.Nm; ++m) {
      (void)checkCuda(cudaMemcpy(snap.g_interior.data() + static_cast<size_t>(l * grids.Nm + m) * slab,
                                 g_arr[0]->G(l, m), slab * sizeof(cuComplex), cudaMemcpyDeviceToHost));
    }
  }
  delete g_arr[0];
  return snap;
}

TEST(FS63FixedDtGpu, SSPx2AndKetcheson10StepAtConstantFixedDtAndPreserveAdaptiveCfl)
{
  int iproc = 0;
  MPI_Comm_rank(MPI_COMM_WORLD, &iproc);
  if (iproc != 0) {
    GTEST_SKIP() << "Single-GPU FS-63 test runs on rank 0";
  }

  constexpr double kFixedDt = 0.00390625;  // 2^-8, exact in float32 and double
  for (const char* scheme : {"sspx2", "k10"}) {
    SCOPED_TRACE(scheme);
    const Snapshot fix_a = run_steps(scheme, /*fixed_dt=*/true, kFixedDt, /*dt_max=*/1.0, /*cfl=*/0.9, /*nsteps=*/4);
    const Snapshot fix_b = run_steps(scheme, /*fixed_dt=*/true, kFixedDt, /*dt_max=*/0.5, /*cfl=*/0.4, /*nsteps=*/4);
    ASSERT_EQ(fix_a.step_dts.size(), 4u);
    for (int s = 0; s < 4; ++s) {
      EXPECT_DOUBLE_EQ(fix_a.step_dts[s], kFixedDt) << "step=" << s;
      EXPECT_DOUBLE_EQ(fix_b.step_dts[s], kFixedDt) << "step=" << s;
    }
    EXPECT_DOUBLE_EQ(fix_a.t, 4.0 * kFixedDt);
    EXPECT_DOUBLE_EQ(fix_b.t, 4.0 * kFixedDt);
    EXPECT_EQ(std::memcmp(fix_a.g_interior.data(), fix_b.g_interior.data(), fix_a.g_interior.size() * sizeof(cuComplex)),
              0);
    EXPECT_EQ(std::memcmp(fix_a.phi.data(), fix_b.phi.data(), fix_a.phi.size() * sizeof(cuComplex)), 0);

    const Snapshot adap = run_steps(scheme, /*fixed_dt=*/false, /*dt_in=*/0.25, /*dt_max=*/1.0, /*cfl=*/0.9, /*nsteps=*/4);
    ASSERT_EQ(adap.step_dts.size(), 4u);
    EXPECT_NE(adap.step_dts[0], 0.25);
    EXPECT_LT(adap.step_dts[0], 1.0);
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
