// GPU correctness test for perf item M3 (shared RhsScratch in RungeKutta3 and shared non-ExB GStar in RungeKutta4):
//   1. On a 2-species (two distinct kinetic ion species spanning both kz_operator and base_streaming parallel paths)
//      run with prescribed fixed fields (FixedFieldSolver, linear, nonlinear, and nonlinear + ExBshear = true with a
//      discrete kx cell crossing), advancing both species together in a single RungeKutta3 or RungeKutta4 instance
//      (sharing RhsScratch[0] / GStar[0]) reproduces two independent 1-species runs bit-for-bit (0 ULP across every
//      moment of both species). Using two ion species (sp.type == 0) avoids e-i collision coupling through main_ion
//      while exercising distinct thermal speeds (vt = 1.0 <= 1.5 and vt = 2.0 > 1.5), charges, masses, and gradients.
//   2. Coupled 2-species ion + kinetic-electron electromagnetic runs (Solver_GK, beta = 0.01, fapar = fbpar = 1.0,
//      including ExBshear = true across a discrete kx cell jump on RK3 and RK4) advance multiple steps with finite,
//      non-zero, evolved, distinct species states and zero CUDA errors.
#include <unistd.h>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <system_error>
#include <vector>
#include "gtest/gtest.h"
#include "mpi.h"
#include "parameters.h"
#include "grids.h"
#include "geometry.h"
#include "moments.h"
#include "fields.h"
#include "solver.h"
#include "linear.h"
#include "nonlinear.h"
#include "exb.h"
#include "timestepper.h"

namespace {

// With y0 = 10 (ky_max = 0.2), x0 = 10 (quantized by set_jtwist_x0 on linked shat = 0.8 to x0 = 9.947184,
// dkx = 0.100531, or dkx = 0.100000 on periodic), g_exb = 14.0, and dt = 0.01:
//   - per step: ky_max * g_exb * dt = 0.2 * 14.0 * 0.01 = 0.028 < dkx (~3.6x under single-cell CFL limit);
//   - RK3 crosses -0.5 * dkx on step 2 (t = 0.020: -0.028 -> -0.056), and RK4's 6 half-step remaps (0.5 * dt = 0.005:
//     -0.014, -0.028, -0.042, -0.056, -0.070, -0.084) cross -0.5 * dkx strictly on EVEN half-step 4 (step 2's second
//     remap after stage 3, which calls flow_shear_g_shift(GStar[is])) under both linked and periodic x0.
constexpr float kExBG = 14.0f;

class DeckFile {
 public:
  explicit DeckFile(const std::string& body) {
    std::string dir_template = (std::filesystem::temp_directory_path() / "gx_test_m3_XXXXXX").string();
    if (mkdtemp(dir_template.data()) == nullptr)
      throw std::system_error(errno, std::generic_category(), "mkdtemp " + dir_template);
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

std::string make_deck(int nspecies, const std::string& species_block, bool nonlinear_mode,
                      const std::string& physics_extra) {
  return std::string("[Dimensions]\n ntheta = 8\n nperiod = 1\n ny = 8\n nx = 8\n nhermite = 4\n nlaguerre = 2\n") +
         " nspecies = " + std::to_string(nspecies) + "\n"
         "[Domain]\n y0 = 10.0\n x0 = 10.0\n boundary = \"linked\"\n"
         "[Physics]\n nonlinear_mode = " + (nonlinear_mode ? "true\n" : "false\n") + physics_extra +
         "[Time]\n dt = 0.01\n fixed_dt = true\n nstep = 3\n"
         "[Initialization]\n ikpar_init = 0\n init_field = \"density\"\n init_amp = 1.0e-3\n"
         "[Forcing]\n"
         "[Geometry]\n geo_option = \"s-alpha\"\n qinp = 1.4\n shat = 0.8\n" +
         species_block;
}

// Two kinetic ion species with vt_0 = 1.0 <= 1.5 (kz_operator path) and vt_1 = 2.0 > 1.5 (base_streaming path);
// both have type = "ion" (sp.type == 0) so neither reads main_ion e-i collision parameters under FixedFieldSolver.
const std::string TWO_ION_SPECIES =
    "[species]\n z = [1.0, 2.0]\n mass = [1.0, 0.25]\n dens = [0.8, 0.1]\n"
    " temp = [1.0, 1.0]\n tprim = [2.5, 1.8]\n fprim = [0.9, 0.6]\n vnewk = [0.01, 0.02]\n"
    " type = [\"ion\", \"ion\"]\n[Boltzmann]\n add_Boltzmann_species = false\n";

const std::string SPECIES_0_ONLY =
    "[species]\n z = [1.0]\n mass = [1.0]\n dens = [0.8]\n"
    " temp = [1.0]\n tprim = [2.5]\n fprim = [0.9]\n vnewk = [0.01]\n"
    " type = [\"ion\"]\n[Boltzmann]\n add_Boltzmann_species = false\n";

const std::string SPECIES_1_ONLY =
    "[species]\n z = [2.0]\n mass = [0.25]\n dens = [0.1]\n"
    " temp = [1.0]\n tprim = [1.8]\n fprim = [0.6]\n vnewk = [0.02]\n"
    " type = [\"ion\"]\n[Boltzmann]\n add_Boltzmann_species = false\n";

const std::string TWO_SPECIES_ION_ELECTRON =
    "[species]\n z = [1.0, -1.0]\n mass = [1.0, 2.7e-4]\n dens = [1.0, 1.0]\n"
    " temp = [1.0, 0.8]\n tprim = [2.5, 1.7]\n fprim = [0.9, 0.6]\n vnewk = [0.01, 0.02]\n"
    " type = [\"ion\", \"electron\"]\n[Boltzmann]\n add_Boltzmann_species = false\n";

void seed_species_state(MomentsG* G, Grids* grids, int species_tag) {
  const size_t n = static_cast<size_t>(grids->NakyNakxNz) * grids->Nmoms;
  std::vector<cuComplex> host(n, make_cuComplex(0.0f, 0.0f));
  for (int m = 0; m < grids->Nm; ++m) {
    for (int l = 0; l < grids->Nl; ++l) {
      for (int iz = 0; iz < grids->Nz; ++iz) {
        for (int ikx = 0; ikx < grids->Nakx / 2 + 1; ++ikx) {
          for (int iky = 1; iky < grids->Naky; ++iky) {
            const size_t idx = static_cast<size_t>(iky) + grids->Naky * (ikx + grids->Nakx *
                               (iz + grids->Nz * (l + grids->Nl * m)));
            const float phase = 0.13f * (iky + 1) + 0.07f * (ikx + 1) + 0.19f * iz +
                                0.31f * l + 0.23f * m + 1.1f * species_tag;
            const float amp = (species_tag == 0 ? 1.0e-3f : 2.3e-3f) / static_cast<float>(1 + l + m);
            host[idx] = make_cuComplex(amp * std::cos(phase), amp * std::sin(phase));
          }
        }
      }
    }
  }
  ASSERT_EQ(cudaMemcpy(G->G(), host.data(), sizeof(cuComplex) * n, cudaMemcpyHostToDevice), cudaSuccess);
}

void seed_prescribed_fields(Fields* fields, Grids* grids, bool em_on) {
  std::vector<cuComplex> phi_h(grids->NakyNakxNz, make_cuComplex(0.0f, 0.0f));
  std::vector<cuComplex> apar_h(grids->NakyNakxNz, make_cuComplex(0.0f, 0.0f));
  std::vector<cuComplex> bpar_h(grids->NakyNakxNz, make_cuComplex(0.0f, 0.0f));
  for (int iz = 0; iz < grids->Nz; ++iz) {
    for (int ikx = 0; ikx < grids->Nakx / 2 + 1; ++ikx) {
      for (int iky = 1; iky < grids->Naky; ++iky) {
        const int idx = iky + grids->Naky * (ikx + grids->Nakx * iz);
        const float th = 0.21f * iky + 0.11f * ikx + 0.17f * iz;
        phi_h[idx] = make_cuComplex(1.5e-3f * std::cos(th), 1.5e-3f * std::sin(th));
        apar_h[idx] = make_cuComplex(0.9e-3f * std::sin(th + 0.3f), 0.9e-3f * std::cos(th + 0.3f));
        bpar_h[idx] = make_cuComplex(0.7e-3f * std::cos(th + 0.6f), -0.7e-3f * std::sin(th + 0.6f));
      }
    }
  }
  ASSERT_EQ(cudaMemcpy(fields->phi, phi_h.data(), sizeof(cuComplex) * grids->NakyNakxNz, cudaMemcpyHostToDevice),
            cudaSuccess);
  if (em_on) {
    ASSERT_EQ(cudaMemcpy(fields->apar, apar_h.data(), sizeof(cuComplex) * grids->NakyNakxNz, cudaMemcpyHostToDevice),
              cudaSuccess);
    ASSERT_EQ(cudaMemcpy(fields->bpar, bpar_h.data(), sizeof(cuComplex) * grids->NakyNakxNz, cudaMemcpyHostToDevice),
              cudaSuccess);
  }
}

// No-op Solver leaving prescribed fields untouched so species 0 and species 1 evolve through identical linear +
// nonlinear operators in both the 2-species shared-scratch run and the isolated 1-species reference runs.
class FixedFieldSolver : public Solver {
 public:
  void fieldSolve(MomentsG**, Fields*, cudaStream_t) override {}
};

std::vector<cuComplex> run_single_species_ref(const std::string& species_block, int species_tag,
                                              bool nonlinear_mode, bool use_rk4, bool exb_on, bool em_on) {
  const std::string physics_extra =
      (em_on ? std::string(" beta = 0.01\n fapar = 1.0\n fbpar = 1.0\n") : std::string("")) +
      (exb_on ? std::string(" ExBshear = true\n g_exb = 14.0\n") : std::string(""));
  DeckFile file(make_deck(1, species_block, nonlinear_mode, physics_extra));
  Parameters pars(0, 1, MPI_COMM_WORLD);
  pars.get_nml_vars(file.name());
  EXPECT_EQ(pars.ExBshear, exb_on);
  if (exb_on) EXPECT_FLOAT_EQ(pars.g_exb, kExBG);
  if (em_on) EXPECT_FLOAT_EQ(pars.fapar, 1.0f);
  Grids grids(&pars);
  S_alpha_geo geo(&pars, &grids);
  Linear_GK linear(&pars, &grids, &geo);
  Nonlinear* nonlinear = nonlinear_mode ? new Nonlinear_GK(&pars, &grids, &geo) : nullptr;
  FixedFieldSolver solver;
  ExB* exb = exb_on ? new ExB_GK(&pars, &grids, &geo, &solver) : nullptr;
  Fields fields(&pars, &grids);
  seed_prescribed_fields(&fields, &grids, em_on);

  MomentsG* G[1] = {new MomentsG(&pars, &grids, 0)};
  seed_species_state(G[0], &grids, species_tag);

  Timestepper* ts = use_rk4
      ? static_cast<Timestepper*>(new RungeKutta4(&linear, nonlinear, &solver, &pars, &grids, nullptr, exb, pars.dt))
      : static_cast<Timestepper*>(new RungeKutta3(&linear, nonlinear, &solver, &pars, &grids, nullptr, exb, pars.dt));

  double t = 0.0;
  for (int step = 0; step < 3; ++step) {
    EXPECT_TRUE(ts->advance(&t, G, &fields));
  }
  EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);

  const size_t n = static_cast<size_t>(grids.NakyNakxNz) * grids.Nmoms;
  std::vector<cuComplex> out(n);
  EXPECT_EQ(cudaMemcpy(out.data(), G[0]->G(), sizeof(cuComplex) * n, cudaMemcpyDeviceToHost), cudaSuccess);

  delete ts;
  delete G[0];
  delete exb;
  delete nonlinear;
  return out;
}

void verify_two_species_matches_isolated_bitwise(bool nonlinear_mode, bool use_rk4, bool exb_on = false,
                                                 bool em_on = false) {
  const std::vector<cuComplex> ref0 = run_single_species_ref(SPECIES_0_ONLY, 0, nonlinear_mode, use_rk4, exb_on, em_on);
  const std::vector<cuComplex> ref1 = run_single_species_ref(SPECIES_1_ONLY, 1, nonlinear_mode, use_rk4, exb_on, em_on);

  const std::string physics_extra =
      (em_on ? std::string(" beta = 0.01\n fapar = 1.0\n fbpar = 1.0\n") : std::string("")) +
      (exb_on ? std::string(" ExBshear = true\n g_exb = 14.0\n") : std::string(""));
  DeckFile file(make_deck(2, TWO_ION_SPECIES, nonlinear_mode, physics_extra));
  Parameters pars(0, 1, MPI_COMM_WORLD);
  pars.get_nml_vars(file.name());
  ASSERT_EQ(pars.ExBshear, exb_on);
  if (exb_on) ASSERT_FLOAT_EQ(pars.g_exb, kExBG);
  if (em_on) ASSERT_FLOAT_EQ(pars.fapar, 1.0f);
  Grids grids(&pars);
  S_alpha_geo geo(&pars, &grids);
  Linear_GK linear(&pars, &grids, &geo);
  Nonlinear* nonlinear = nonlinear_mode ? new Nonlinear_GK(&pars, &grids, &geo) : nullptr;
  FixedFieldSolver solver;
  ExB* exb = exb_on ? new ExB_GK(&pars, &grids, &geo, &solver) : nullptr;
  Fields fields(&pars, &grids);
  seed_prescribed_fields(&fields, &grids, em_on);

  MomentsG* G[2] = {new MomentsG(&pars, &grids, 0), new MomentsG(&pars, &grids, 1)};
  seed_species_state(G[0], &grids, 0);
  seed_species_state(G[1], &grids, 1);

  Timestepper* ts = use_rk4
      ? static_cast<Timestepper*>(new RungeKutta4(&linear, nonlinear, &solver, &pars, &grids, nullptr, exb, pars.dt))
      : static_cast<Timestepper*>(new RungeKutta3(&linear, nonlinear, &solver, &pars, &grids, nullptr, exb, pars.dt));

  double t = 0.0;
  for (int step = 0; step < 3; ++step) {
    ASSERT_TRUE(ts->advance(&t, G, &fields));
  }
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

  const size_t n = static_cast<size_t>(grids.NakyNakxNz) * grids.Nmoms;
  std::vector<cuComplex> got0(n), got1(n);
  ASSERT_EQ(cudaMemcpy(got0.data(), G[0]->G(), sizeof(cuComplex) * n, cudaMemcpyDeviceToHost), cudaSuccess);
  ASSERT_EQ(cudaMemcpy(got1.data(), G[1]->G(), sizeof(cuComplex) * n, cudaMemcpyDeviceToHost), cudaSuccess);

  double norm0 = 0.0, norm1 = 0.0;
  for (size_t i = 0; i < n; ++i) {
    ASSERT_TRUE(std::isfinite(got0[i].x) && std::isfinite(got0[i].y));
    ASSERT_TRUE(std::isfinite(got1[i].x) && std::isfinite(got1[i].y));
    norm0 += static_cast<double>(got0[i].x) * got0[i].x + static_cast<double>(got0[i].y) * got0[i].y;
    norm1 += static_cast<double>(got1[i].x) * got1[i].x + static_cast<double>(got1[i].y) * got1[i].y;
  }
  EXPECT_GT(norm0, 0.0);
  EXPECT_GT(norm1, 0.0);

  ASSERT_EQ(got0.size(), ref0.size());
  ASSERT_EQ(got1.size(), ref1.size());
  EXPECT_EQ(std::memcmp(got0.data(), ref0.data(), sizeof(cuComplex) * n), 0)
      << "species 0 diverged from isolated 1-species oracle (nonlinear=" << nonlinear_mode << ", rk4=" << use_rk4
      << ", exb=" << exb_on << ", em=" << em_on << ")";
  EXPECT_EQ(std::memcmp(got1.data(), ref1.data(), sizeof(cuComplex) * n), 0)
      << "species 1 diverged from isolated 1-species oracle (nonlinear=" << nonlinear_mode << ", rk4=" << use_rk4
      << ", exb=" << exb_on << ", em=" << em_on << ")";
  EXPECT_NE(std::memcmp(got0.data(), got1.data(), sizeof(cuComplex) * n), 0)
      << "sanity check: species 0 and species 1 must evolve to distinct states";

  delete ts;
  delete G[0];
  delete G[1];
  delete exb;
  delete nonlinear;
  EXPECT_EQ(cudaGetLastError(), cudaSuccess);
}

TEST(M3RkScratchGpu, RungeKutta3BitwiseMatchesIsolatedSpeciesLinearNonlinearAndExB) {
  verify_two_species_matches_isolated_bitwise(false, false, false, false);
  verify_two_species_matches_isolated_bitwise(true, false, false, false);
  verify_two_species_matches_isolated_bitwise(true, false, false, true);
  verify_two_species_matches_isolated_bitwise(true, false, true, true);
}

TEST(M3RkScratchGpu, RungeKutta4BitwiseMatchesIsolatedSpeciesLinearNonlinearAndExB) {
  verify_two_species_matches_isolated_bitwise(false, true, false, false);
  verify_two_species_matches_isolated_bitwise(true, true, false, false);
  verify_two_species_matches_isolated_bitwise(true, true, false, true);
  verify_two_species_matches_isolated_bitwise(true, true, true, true);
}

TEST(M3RkScratchGpu, CoupledElectromagneticAndExBShearAdvanceCleanly) {
  for (bool exb_on : {false, true}) {
    for (bool use_rk4 : {false, true}) {
      const std::string physics_extra = std::string(" beta = 0.01\n fapar = 1.0\n fbpar = 1.0\n") +
                                        (exb_on ? " ExBshear = true\n g_exb = 14.0\n" : "");
      DeckFile file(make_deck(2, TWO_SPECIES_ION_ELECTRON, true, physics_extra));
      Parameters pars(0, 1, MPI_COMM_WORLD);
      pars.get_nml_vars(file.name());
      ASSERT_FLOAT_EQ(pars.beta, 0.01f);
      ASSERT_FLOAT_EQ(pars.fapar, 1.0f);
      ASSERT_FLOAT_EQ(pars.fbpar, 1.0f);
      ASSERT_EQ(pars.ExBshear, exb_on);
      if (exb_on) ASSERT_FLOAT_EQ(pars.g_exb, kExBG);
      Grids grids(&pars);
      S_alpha_geo geo(&pars, &grids);
      Linear_GK linear(&pars, &grids, &geo);
      Nonlinear_GK nonlinear(&pars, &grids, &geo);
      Solver_GK solver(&pars, &grids, &geo);
      ExB* exb = exb_on ? new ExB_GK(&pars, &grids, &geo, &solver) : nullptr;
      Fields fields(&pars, &grids);

      MomentsG* G[2] = {new MomentsG(&pars, &grids, 0), new MomentsG(&pars, &grids, 1)};
      seed_species_state(G[0], &grids, 0);
      seed_species_state(G[1], &grids, 1);
      solver.fieldSolve(G, &fields);

      const size_t n = static_cast<size_t>(grids.NakyNakxNz) * grids.Nmoms;
      std::vector<cuComplex> init0(n), init1(n);
      ASSERT_EQ(cudaMemcpy(init0.data(), G[0]->G(), sizeof(cuComplex) * n, cudaMemcpyDeviceToHost), cudaSuccess);
      ASSERT_EQ(cudaMemcpy(init1.data(), G[1]->G(), sizeof(cuComplex) * n, cudaMemcpyDeviceToHost), cudaSuccess);

      Timestepper* ts = use_rk4
          ? static_cast<Timestepper*>(new RungeKutta4(&linear, &nonlinear, &solver, &pars, &grids, nullptr, exb, pars.dt))
          : static_cast<Timestepper*>(new RungeKutta3(&linear, &nonlinear, &solver, &pars, &grids, nullptr, exb, pars.dt));

      double t = 0.0;
      for (int step = 0; step < 3; ++step) {
        ASSERT_TRUE(ts->advance(&t, G, &fields));
      }
      ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
      EXPECT_NEAR(t, 3.0 * pars.dt, 1e-12);

      std::vector<cuComplex> got0(n), got1(n);
      ASSERT_EQ(cudaMemcpy(got0.data(), G[0]->G(), sizeof(cuComplex) * n, cudaMemcpyDeviceToHost), cudaSuccess);
      ASSERT_EQ(cudaMemcpy(got1.data(), G[1]->G(), sizeof(cuComplex) * n, cudaMemcpyDeviceToHost), cudaSuccess);

      double norm0 = 0.0, norm1 = 0.0;
      for (size_t i = 0; i < n; ++i) {
        ASSERT_TRUE(std::isfinite(got0[i].x) && std::isfinite(got0[i].y));
        ASSERT_TRUE(std::isfinite(got1[i].x) && std::isfinite(got1[i].y));
        norm0 += static_cast<double>(got0[i].x) * got0[i].x + static_cast<double>(got0[i].y) * got0[i].y;
        norm1 += static_cast<double>(got1[i].x) * got1[i].x + static_cast<double>(got1[i].y) * got1[i].y;
      }
      EXPECT_GT(norm0, 0.0);
      EXPECT_GT(norm1, 0.0);
      EXPECT_NE(std::memcmp(got0.data(), init0.data(), sizeof(cuComplex) * n), 0)
          << "species 0 must evolve away from initial state (exb=" << exb_on << ", rk4=" << use_rk4 << ")";
      EXPECT_NE(std::memcmp(got1.data(), init1.data(), sizeof(cuComplex) * n), 0)
          << "species 1 must evolve away from initial state (exb=" << exb_on << ", rk4=" << use_rk4 << ")";
      EXPECT_NE(std::memcmp(got0.data(), got1.data(), sizeof(cuComplex) * n), 0)
          << "coupled 2-species EM states must remain distinct (exb=" << exb_on << ", rk4=" << use_rk4 << ")";

      delete ts;
      delete G[0];
      delete G[1];
      delete exb;
      EXPECT_EQ(cudaGetLastError(), cudaSuccess);
    }
  }
}

}  // namespace

int main(int argc, char* argv[]) {
  ::testing::InitGoogleTest(&argc, argv);
  MPI_Init(&argc, &argv);
  const int status = RUN_ALL_TESTS();
  MPI_Finalize();
  return status;
}
