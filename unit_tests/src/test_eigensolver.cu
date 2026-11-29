// Standalone GPU unit + physics tests for LinearEigensolver (src/eigensolver.cu):
//   1. Analytic 3x3 uniform electrostatic slab benchmark executed through the full GPU batched
//      per-ky LinearEigensolver + RungeKutta4 pipeline (3 distinct unstable parameter triples
//      across ky = 1, 2, 3 simultaneously; ky = 0 stays zero), matching exact dense eigenvalues < 1e-5.
//   2. Real GX linear gyrokinetic ITG s-alpha problem comparing LinearEigensolver against
//      RungeKutta4 time-marching and verifying direct operator residuals < 2e-5 per ky.
//   3. Negative test verifying max_restarts/tiny-subspace cap honestly reports converged = false.

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>
#include <vector>

#include "gtest/gtest.h"
#include "diagnostics.h"
#include "eigensolver.h"
#include "fields.h"
#include "geometry.h"
#include "grids.h"
#include "linear.h"
#include "moments.h"
#include "netcdf.h"
#include "parameters.h"
#include "run_gx.h"
#include "solver.h"
#include "timestepper.h"

namespace {

using gx_eig::c64;
using gx_eig::ComplexMatrix;

class TempDeck {
 public:
  explicit TempDeck(const std::string& content) {
    std::string tmpl = (std::filesystem::temp_directory_path() / "gx_eig_test_XXXXXX").string();
    dir_ = mkdtemp(tmpl.data());
    stem_ = (dir_ / "deck").string();
    std::ofstream(stem_ + ".in") << content;
  }
  ~TempDeck() { std::filesystem::remove_all(dir_); }
  char* stem() { return stem_.data(); }

 private:
  std::filesystem::path dir_;
  std::string stem_;
};

// GPU kernel applying a distinct 3x3 uniform electrostatic slab matrix A(alpha_ky, D_ky, nu_ky)
// independently to each ky slice (Nm = 3, Nl = 1, Nz = 1, Nakx = 1):
//   A01 = -i*alpha, A10 = -i*alpha*(1 + 1/D), A12 = A21 = -i*alpha*sqrt(2), A20 = i*nu.
__global__ void slab3x3_rhs_kernel(const cuComplex* __restrict__ G_in,
                                   cuComplex* __restrict__ G_out,
                                   const float* __restrict__ alpha_ky,
                                   const float* __restrict__ D_ky,
                                   const float* __restrict__ nu_ky,
                                   int Naky) {
  const int iky = static_cast<int>(threadIdx.x + blockIdx.x * blockDim.x);
  if (iky >= Naky) return;
  if (iky == 0) {
    G_out[0] = make_cuComplex(0.0f, 0.0f);
    G_out[Naky] = make_cuComplex(0.0f, 0.0f);
    G_out[2 * Naky] = make_cuComplex(0.0f, 0.0f);
    return;
  }
  const float a = alpha_ky[iky];
  const float invD = 1.0f / D_ky[iky];
  const float nu = nu_ky[iky];
  const float s2 = 1.4142135623730950488f;

  const cuComplex g0 = G_in[iky];
  const cuComplex g1 = G_in[iky + Naky];
  const cuComplex g2 = G_in[iky + 2 * Naky];

  // (-i * c) * (x + i y) = (c * y, -c * x)
  // (+i * c) * (x + i y) = (-c * y, +c * x)
  const float c01 = a;
  const float c10 = a * (1.0f + invD);
  const float c12 = a * s2;

  G_out[iky] = make_cuComplex(c01 * g1.y, -c01 * g1.x);
  G_out[iky + Naky] = make_cuComplex(c10 * g0.y + c12 * g2.y, -c10 * g0.x - c12 * g2.x);
  G_out[iky + 2 * Naky] = make_cuComplex(-nu * g0.y + c12 * g1.y, nu * g0.x - c12 * g1.x);
}

class Slab3x3Linear : public Linear {
 public:
  Slab3x3Linear(const std::vector<float>& alpha, const std::vector<float>& D, const std::vector<float>& nu,
                double wmax_z)
      : naky_(static_cast<int>(alpha.size())), wmax_z_(wmax_z) {
    checkCuda(cudaMalloc(&alpha_d_, sizeof(float) * naky_));
    checkCuda(cudaMalloc(&D_d_, sizeof(float) * naky_));
    checkCuda(cudaMalloc(&nu_d_, sizeof(float) * naky_));
    CP_TO_GPU(alpha_d_, alpha.data(), sizeof(float) * naky_);
    CP_TO_GPU(D_d_, D.data(), sizeof(float) * naky_);
    CP_TO_GPU(nu_d_, nu.data(), sizeof(float) * naky_);
  }
  ~Slab3x3Linear() override {
    cudaFree(alpha_d_);
    cudaFree(D_d_);
    cudaFree(nu_d_);
  }
  void rhs(MomentsG* G, Fields*, MomentsG* GRhs, StepArg<double>, cudaStream_t stream = 0) override {
    slab3x3_rhs_kernel<<<1, std::max(32, naky_), 0, stream>>>(G->G(), GRhs->G(), alpha_d_, D_d_, nu_d_, naky_);
  }
  bool rhs_capturable() const override { return true; }
  void get_max_frequency(double* wmax) override {
    wmax[0] = 0.0;
    wmax[1] = 0.0;
    wmax[2] = wmax_z_;
  }

 private:
  int naky_ = 0;
  double wmax_z_ = 10.0;
  float *alpha_d_ = nullptr, *D_d_ = nullptr, *nu_d_ = nullptr;
};

class NoopSolver : public Solver {
 public:
  void fieldSolve(MomentsG**, Fields*, cudaStream_t = 0) override {}
  bool field_solve_capturable() const override { return true; }
};

TEST(EigensolverGPU, AnalyticUniformElectrostaticSlab3x3BatchedPerKy) {
  const std::string deck_str =
      "[Dimensions]\n"
      " ntheta = 1\n nperiod = 1\n nky = 4\n nkx = 1\n nhermite = 3\n nlaguerre = 1\n nspecies = 1\n"
      "[Domain]\n y0 = 10.0\n boundary = \"periodic\"\n"
      "[Physics]\n beta = 0.0\n nonlinear_mode = false\n"
      "[Time]\n dt = 0.02\n fixed_dt = true\n scheme = \"eigensolver\"\n"
      "[Eigensolver]\n tol = 1.0e-5\n krylov_dim = 3\n max_restarts = 3\n tau = 0.08\n"
      "[Initialization]\n init_field = \"all\"\n init_amp = 1.0\n"
      "[Geometry]\n geo_option = \"slab\"\n shat = 0.0\n"
      "[species]\n z = [1.0]\n mass = [1.0]\n dens = [1.0]\n temp = [1.0]\n"
      " tprim = [0.0]\n fprim = [0.0]\n vnewk = [0.0]\n type = [\"ion\"]\n"
      "[Boltzmann]\n add_Boltzmann_species = true\n Boltzmann_type = \"electrons\"\n tau_fac = 1.0\n";

  TempDeck deck(deck_str);
  Parameters pars(0, 1, MPI_COMM_WORLD);
  pars.parallel_io = false;
  pars.get_nml_vars(deck.stem());
  Grids grids(&pars);
  grids.init_ks_and_coords();

  // Three distinct unstable 3x3 slab systems batched simultaneously across ky = 1, 2, 3.
  const std::vector<float> alpha = {0.0f, 1.0f, 1.5f, 0.8f};
  const std::vector<float> D = {1.0f, 1.0f, 0.5f, 2.0f};
  const std::vector<float> nu = {0.0f, 5.0f, 9.0f, 4.5f};

  Slab3x3Linear linear(alpha, D, nu, 20.0);
  NoopSolver solver;
  MomentsG G_sp(&pars, &grids, 0);
  MomentsG* G_arr[1] = {&G_sp};
  Fields fields(&pars, &grids);

  // Non-degenerate initial state spanning all 3 moments across ky = 1..3.
  std::vector<cuComplex> init_h(static_cast<std::size_t>(grids.Naky * 3), make_cuComplex(0.0f, 0.0f));
  for (int iky = 1; iky < grids.Naky; ++iky) {
    init_h[iky + 0 * grids.Naky] = make_cuComplex(1.0f, 0.25f * iky);
    init_h[iky + 1 * grids.Naky] = make_cuComplex(-0.4f * iky, 0.6f);
    init_h[iky + 2 * grids.Naky] = make_cuComplex(0.3f, -0.7f);
  }
  CP_TO_GPU(G_sp.G(), init_h.data(), init_h.size() * sizeof(cuComplex));

  LinearEigensolver eig(&linear, &solver, &pars, &grids);
  const EigensolverReport report = eig.solve(G_arr, &fields);

  EXPECT_EQ(report.active_modes, 3);
  EXPECT_EQ(report.converged_modes, 3);
  EXPECT_TRUE(report.all_converged);
  EXPECT_FALSE(report.modes[0].active);

  for (int iky = 1; iky < grids.Naky; ++iky) {
    ComplexMatrix T = gx_eig::uniform_es_slab_3x3(alpha[iky], D[iky], nu[iky]);
    ComplexMatrix Z;
    ASSERT_TRUE(gx_eig::complex_schur(T, Z));
    gx_eig::reorder_schur(T, Z, 1, false);  // Largest Re(lambda) = most unstable mode.
    const c64 exact = T(0, 0);
    const double exact_gamma = exact.real();
    const double exact_omega = -exact.imag();

    const auto& m = report.modes[iky];
    EXPECT_TRUE(m.converged) << "iky=" << iky;
    EXPECT_LT(m.rel_residual, 1.0e-5) << "iky=" << iky;
    EXPECT_LT(m.abs_residual, 1.0e-5) << "iky=" << iky;
    EXPECT_NEAR(m.gamma, exact_gamma, 1.0e-5) << "iky=" << iky;
    EXPECT_NEAR(m.omega, exact_omega, 1.0e-5) << "iky=" << iky;
  }

  // Verify ky = 0 slice in output G remained strictly zero.
  std::vector<cuComplex> out_h(static_cast<std::size_t>(grids.Naky * 3));
  CP_TO_CPU(out_h.data(), G_sp.G(), out_h.size() * sizeof(cuComplex));
  for (int im = 0; im < 3; ++im) {
    EXPECT_EQ(out_h[im * grids.Naky].x, 0.0f);
    EXPECT_EQ(out_h[im * grids.Naky].y, 0.0f);
  }
}

TEST(EigensolverGPU, LinearSAlphaITGMatchesRK4AndSelfVerifiesResidual) {
  const std::string deck_str =
      "[Dimensions]\n"
      " ntheta = 16\n nperiod = 1\n nky = 4\n nkx = 1\n nhermite = 16\n nlaguerre = 6\n nspecies = 1\n"
      "[Domain]\n y0 = 10.0\n boundary = \"linked\"\n"
      "[Physics]\n beta = 0.0\n nonlinear_mode = false\n"
      "[Time]\n t_max = 100.0\n scheme = \"eigensolver\"\n"
      "[Eigensolver]\n tol = 2.0e-5\n krylov_dim = 28\n max_restarts = 16\n"
      "[Initialization]\n gaussian_init = true\n init_field = \"density\"\n init_amp = 1.0e-6\n"
      "[Geometry]\n geo_option = \"s-alpha\"\n eps = 0.18\n Rmaj = 2.77778\n qinp = 1.4\n shat = 0.8\n shift = 0.0\n"
      "[species]\n z = [1.0]\n mass = [1.0]\n dens = [1.0]\n temp = [1.0]\n"
      " tprim = [2.49]\n fprim = [0.8]\n vnewk = [0.0]\n type = [\"ion\"]\n"
      "[Boltzmann]\n add_Boltzmann_species = true\n Boltzmann_type = \"electrons\"\n tau_fac = 1.0\n"
      "[Dissipation]\n closure_model = \"none\"\n hypercollisions = true\n";

  TempDeck deck(deck_str);
  Parameters pars(0, 1, MPI_COMM_WORLD);
  pars.parallel_io = false;
  pars.get_nml_vars(deck.stem());
  Grids grids(&pars);
  Geometry* geo = init_geo(&pars, &grids);
  Linear_GK linear(&pars, &grids, geo);
  Solver_GK solver(&pars, &grids, geo);

  MomentsG G_eig(&pars, &grids, 0);
  MomentsG* G_eig_arr[1] = {&G_eig};
  Fields fields_eig(&pars, &grids);
  double t0 = 0.0;
  G_eig.set_zero();
  G_eig.initialConditions(&t0);
  solver.fieldSolve(G_eig_arr, &fields_eig);

  LinearEigensolver eig(&linear, &solver, &pars, &grids, geo);
  const EigensolverReport report = eig.solve(G_eig_arr, &fields_eig);

  EXPECT_EQ(report.active_modes, 3);
  EXPECT_TRUE(report.all_converged);
  for (int iky = 1; iky < grids.Naky; ++iky) {
    const auto& m = report.modes[iky];
    EXPECT_TRUE(m.converged) << "ky=" << m.ky;
    EXPECT_LT(std::min(m.rel_residual, m.abs_residual), 2.0e-5) << "ky=" << m.ky;
    EXPECT_GT(m.gamma, 0.01) << "ITG mode should be unstable at ky=" << m.ky;
    EXPECT_GT(m.omega, 0.01) << "ITG mode should propagate in ion direction at ky=" << m.ky;
  }

  // Independent check: advance the converged eigenmode by 10 RK4 steps and verify
  // phi(t + dT) / phi(t) == exp((gamma - i*omega) * dT) for every active ky!
  std::vector<cuComplex> phi_before(grids.NakyNakxNz), phi_after(grids.NakyNakxNz);
  CP_TO_CPU(phi_before.data(), fields_eig.phi, sizeof(cuComplex) * grids.NakyNakxNz);

  RungeKutta4 rk4(&linear, nullptr, &solver, &pars, &grids, nullptr, nullptr, pars.dt);
  double t_adv = 0.0;
  const int n_check_steps = 10;
  for (int s = 0; s < n_check_steps; ++s) {
    ASSERT_TRUE(rk4.advance(&t_adv, G_eig_arr, &fields_eig));
  }
  CP_TO_CPU(phi_after.data(), fields_eig.phi, sizeof(cuComplex) * grids.NakyNakxNz);

  for (int iky = 1; iky < grids.Naky; ++iky) {
    // Pick the z index with largest |phi_before| for this ky (avoids nodes).
    int best_iz = 0;
    double best_mag = -1.0;
    for (int iz = 0; iz < grids.Nz; ++iz) {
      const std::size_t idx = compact_idx(iky, 0, iz, grids.Naky, grids.Nakx);
      const double mag = std::hypot(phi_before[idx].x, phi_before[idx].y);
      if (mag > best_mag) {
        best_mag = mag;
        best_iz = iz;
      }
    }
    ASSERT_GT(best_mag, 0.0);
    const std::size_t idx = compact_idx(iky, 0, best_iz, grids.Naky, grids.Nakx);
    const c64 p0(phi_before[idx].x, phi_before[idx].y);
    const c64 p1(phi_after[idx].x, phi_after[idx].y);
    const c64 lam_rk4 = std::log(p1 / p0) / t_adv;
    const double gamma_rk4 = lam_rk4.real();
    const double omega_rk4 = -lam_rk4.imag();
    EXPECT_NEAR(report.modes[iky].gamma, gamma_rk4, 1.0e-4) << "ky=" << report.modes[iky].ky;
    EXPECT_NEAR(report.modes[iky].omega, omega_rk4, 1.0e-4) << "ky=" << report.modes[iky].ky;
  }

  // Negative cap check: tiny subspace + 1 restart + tight tol must honestly report not converged.
  pars.eig_krylov_dim = 2;
  pars.eig_keep_dim = 1;
  pars.eig_max_restarts = 1;
  pars.eig_tol = 1.0e-7f;
  G_eig.set_zero();
  G_eig.initialConditions(&t0);
  solver.fieldSolve(G_eig_arr, &fields_eig);
  const EigensolverReport capped = eig.solve(G_eig_arr, &fields_eig);
  EXPECT_FALSE(capped.all_converged);
  EXPECT_GT(capped.max_restarts_modes, 0);

  delete geo;
}

// GPU kernel for 2x2 diagonal operator across ky = 1, 2:
//   ky = 1: Codex #2 counterexample diag(0.25 - 200i, 0.08 - 0.22i)
//   ky = 2: injects NaN in RHS (must be marked FAILED, never CONVERGED).
__global__ void diag2x2_and_nan_rhs_kernel(const cuComplex* __restrict__ G_in,
                                           cuComplex* __restrict__ G_out,
                                           int Naky) {
  const int iky = static_cast<int>(threadIdx.x + blockIdx.x * blockDim.x);
  if (iky >= Naky) return;
  if (iky == 0) {
    G_out[0] = make_cuComplex(0.0f, 0.0f);
    G_out[Naky] = make_cuComplex(0.0f, 0.0f);
    return;
  }
  const cuComplex g0 = G_in[iky];
  const cuComplex g1 = G_in[iky + Naky];
  if (iky == 1) {
    // lam0 = 0.25 - 200i, lam1 = 0.08 - 0.22i
    G_out[iky] = make_cuComplex(0.25f * g0.x + 200.0f * g0.y, 0.25f * g0.y - 200.0f * g0.x);
    G_out[iky + Naky] = make_cuComplex(0.08f * g1.x + 0.22f * g1.y, 0.08f * g1.y - 0.22f * g1.x);
  } else {
    const float qnan = nanf("");
    G_out[iky] = make_cuComplex(qnan, qnan);
    G_out[iky + Naky] = make_cuComplex(qnan, qnan);
  }
}

class Diag2x2AndNaNLinear : public Linear {
 public:
  explicit Diag2x2AndNaNLinear(int naky) : naky_(naky) {}
  void rhs(MomentsG* G, Fields*, MomentsG* GRhs, StepArg<double>, cudaStream_t stream = 0) override {
    diag2x2_and_nan_rhs_kernel<<<1, std::max(32, naky_), 0, stream>>>(G->G(), GRhs->G(), naky_);
  }
  bool rhs_capturable() const override { return true; }
  void get_max_frequency(double* wmax) override {
    wmax[0] = 0.0;
    wmax[1] = 0.0;
    wmax[2] = 200.0;
  }

 private:
  int naky_ = 0;
};

TEST(EigensolverGPU, PhysicalRayleighDominanceAndNaNRejection) {
  const std::string deck_str =
      "[Dimensions]\n"
      " ntheta = 1\n nperiod = 1\n nky = 3\n nkx = 1\n nhermite = 2\n nlaguerre = 1\n nspecies = 1\n"
      "[Domain]\n y0 = 10.0\n boundary = \"periodic\"\n"
      "[Physics]\n beta = 0.0\n nonlinear_mode = false\n"
      "[Time]\n dt = 0.01\n fixed_dt = true\n scheme = \"eigensolver\"\n"
      "[Eigensolver]\n tol = 1.0e-5\n krylov_dim = 2\n max_restarts = 2\n tau = 0.01\n"
      "[Initialization]\n init_field = \"all\"\n init_amp = 1.0\n"
      "[Geometry]\n geo_option = \"slab\"\n shat = 0.0\n"
      "[species]\n z = [1.0]\n mass = [1.0]\n dens = [1.0]\n temp = [1.0]\n"
      " tprim = [0.0]\n fprim = [0.0]\n vnewk = [0.0]\n type = [\"ion\"]\n"
      "[Boltzmann]\n add_Boltzmann_species = true\n Boltzmann_type = \"electrons\"\n tau_fac = 1.0\n";

  TempDeck deck(deck_str);
  Parameters pars(0, 1, MPI_COMM_WORLD);
  pars.parallel_io = false;
  pars.get_nml_vars(deck.stem());
  Grids grids(&pars);
  grids.init_ks_and_coords();

  Diag2x2AndNaNLinear linear(grids.Naky);
  NoopSolver solver;
  MomentsG G_sp(&pars, &grids, 0);
  MomentsG* G_arr[1] = {&G_sp};
  Fields fields(&pars, &grids);

  std::vector<cuComplex> init_h(static_cast<std::size_t>(grids.Naky * 2), make_cuComplex(0.0f, 0.0f));
  for (int iky = 1; iky < grids.Naky; ++iky) {
    init_h[iky + 0 * grids.Naky] = make_cuComplex(1.0f, 0.0f);
    init_h[iky + 1 * grids.Naky] = make_cuComplex(1.0f, 0.0f);
  }
  CP_TO_GPU(G_sp.G(), init_h.data(), init_h.size() * sizeof(cuComplex));

  LinearEigensolver eig(&linear, &solver, &pars, &grids);
  const EigensolverReport report = eig.solve(G_arr, &fields);

  EXPECT_EQ(report.active_modes, 2);
  EXPECT_EQ(report.converged_modes, 1);
  EXPECT_EQ(report.failed_modes, 1);
  EXPECT_FALSE(report.all_converged);

  // ky=1: must pick lambda_1 = 0.25 - 200i despite |P_4(0.01*lam1)| < |P_4(0.01*lam2)|.
  EXPECT_EQ(report.modes[1].status, gx_eig::EigenModeStatus::CONVERGED);
  EXPECT_TRUE(report.modes[1].converged);
  EXPECT_NEAR(report.modes[1].gamma, 0.25, 1.0e-4);
  EXPECT_NEAR(report.modes[1].omega, 200.0, 1.0e-3);

  // ky=2: NaN operator must be rejected as FAILED, never CONVERGED.
  EXPECT_EQ(report.modes[2].status, gx_eig::EigenModeStatus::FAILED);
  EXPECT_FALSE(report.modes[2].converged);
  EXPECT_TRUE(report.modes[2].failed);
}

TEST(EigensolverGPU, RoundoffLimitedStatusSeparatedInStructAndNetCDF) {
  // Stiff s-alpha deck with tol = 1e-7 (strictly below FP32 operator roundoff floor ~2e-5)
  // triggers propagator convergence at FP32 floor without meeting direct residual <= tol.
  // Must be reported as ROUNDOFF_LIMITED (status=2, converged=0, roundoff_limited=1, prop_converged=1),
  // NEVER CONVERGED, in both EigensolverReport and NetCDF output.
  const std::string deck_str =
      "[Dimensions]\n"
      " ntheta = 16\n nperiod = 1\n nky = 2\n nkx = 1\n nhermite = 16\n nlaguerre = 6\n nspecies = 1\n"
      "[Domain]\n y0 = 5.0\n boundary = \"linked\"\n"
      "[Physics]\n beta = 0.0\n nonlinear_mode = false\n"
      "[Time]\n t_max = 100.0\n scheme = \"eigensolver\"\n"
      "[Eigensolver]\n tol = 1.0e-7\n krylov_dim = 28\n max_restarts = 16\n"
      "[Diagnostics]\n fluxes = true\n"
      "[Initialization]\n gaussian_init = true\n init_field = \"density\"\n init_amp = 1.0e-6\n"
      "[Geometry]\n geo_option = \"s-alpha\"\n eps = 0.18\n Rmaj = 2.77778\n qinp = 1.4\n shat = 0.8\n shift = 0.0\n"
      "[species]\n z = [1.0]\n mass = [1.0]\n dens = [1.0]\n temp = [1.0]\n"
      " tprim = [2.49]\n fprim = [0.8]\n vnewk = [0.0]\n type = [\"ion\"]\n"
      "[Boltzmann]\n add_Boltzmann_species = true\n Boltzmann_type = \"electrons\"\n tau_fac = 1.0\n"
      "[Dissipation]\n closure_model = \"none\"\n hypercollisions = true\n";

  TempDeck deck(deck_str);
  Parameters pars(0, 1, MPI_COMM_WORLD);
  pars.parallel_io = false;
  pars.get_nml_vars(deck.stem());
  Grids grids(&pars);
  Geometry* geo = init_geo(&pars, &grids);
  Linear_GK linear(&pars, &grids, geo);
  Solver_GK solver(&pars, &grids, geo);
  Diagnostics_GK diagnostics(&pars, &grids, geo, &linear, nullptr);

  MomentsG G_eig(&pars, &grids, 0);
  MomentsG* G_arr[1] = {&G_eig};
  Fields fields(&pars, &grids);
  double t0 = 0.0;
  G_eig.set_zero();
  G_eig.initialConditions(&t0);
  solver.fieldSolve(G_arr, &fields);

  LinearEigensolver eig(&linear, &solver, &pars, &grids, geo);
  const EigensolverReport report = eig.solve(G_arr, &fields);

  ASSERT_EQ(report.active_modes, 1);
  EXPECT_FALSE(report.all_converged);
  EXPECT_EQ(report.converged_modes, 0);
  EXPECT_EQ(report.roundoff_limited_modes, 1);
  const auto& m = report.modes[1];
  EXPECT_EQ(m.status, gx_eig::EigenModeStatus::ROUNDOFF_LIMITED);
  EXPECT_FALSE(m.converged);
  EXPECT_TRUE(m.roundoff_limited);
  EXPECT_TRUE(m.prop_converged);
  EXPECT_GT(std::min(m.rel_residual, m.abs_residual), 1.0e-7);

  diagnostics.write_eigenvalues(G_arr, &fields, report, t0);
  delete geo;

  // Read back NetCDF Diagnostics group and verify separated status fields and suppressed TurbulentHeating.
  const std::string nc_path = std::string(deck.stem()) + ".out.nc";
  int ncid = -1, diag_grp = -1;
  ASSERT_EQ(nc_open(nc_path.c_str(), NC_NOWRITE, &ncid), NC_NOERR);
  ASSERT_EQ(nc_inq_ncid(ncid, "Diagnostics", &diag_grp), NC_NOERR);

  int status_nc[2] = {-1, -1}, conv_nc[2] = {-1, -1}, ro_nc[2] = {-1, -1}, prop_nc[2] = {-1, -1};
  float abs_nc[2] = {-1.0f, -1.0f}, rel_nc[2] = {-1.0f, -1.0f};
  int vid = -1;
  ASSERT_EQ(nc_inq_varid(diag_grp, "eig_status", &vid), NC_NOERR);
  ASSERT_EQ(nc_get_var_int(diag_grp, vid, status_nc), NC_NOERR);
  ASSERT_EQ(nc_inq_varid(diag_grp, "eig_converged", &vid), NC_NOERR);
  ASSERT_EQ(nc_get_var_int(diag_grp, vid, conv_nc), NC_NOERR);
  ASSERT_EQ(nc_inq_varid(diag_grp, "eig_roundoff_limited", &vid), NC_NOERR);
  ASSERT_EQ(nc_get_var_int(diag_grp, vid, ro_nc), NC_NOERR);
  ASSERT_EQ(nc_inq_varid(diag_grp, "eig_prop_converged", &vid), NC_NOERR);
  ASSERT_EQ(nc_get_var_int(diag_grp, vid, prop_nc), NC_NOERR);
  ASSERT_EQ(nc_inq_varid(diag_grp, "eig_abs_res", &vid), NC_NOERR);
  ASSERT_EQ(nc_get_var_float(diag_grp, vid, abs_nc), NC_NOERR);
  ASSERT_EQ(nc_inq_varid(diag_grp, "eig_rel_res", &vid), NC_NOERR);
  ASSERT_EQ(nc_get_var_float(diag_grp, vid, rel_nc), NC_NOERR);

  EXPECT_EQ(status_nc[1], static_cast<int>(gx_eig::EigenModeStatus::ROUNDOFF_LIMITED));
  EXPECT_EQ(conv_nc[1], 0);
  EXPECT_EQ(ro_nc[1], 1);
  EXPECT_EQ(prop_nc[1], 1);
  EXPECT_GT(std::min(abs_nc[1], rel_nc[1]), 1.0e-7f);

  // Verify write_fluxes = true wrote HeatFlux_st but suppressed bogus time-difference TurbulentHeating_st.
  int heat_flux_vid = -1, heating_vid = -1;
  EXPECT_EQ(nc_inq_varid(diag_grp, "HeatFlux_st", &heat_flux_vid), NC_NOERR);
  EXPECT_EQ(nc_inq_varid(diag_grp, "TurbulentHeating_st", &heating_vid), NC_ENOTVAR);
  nc_close(ncid);
}

TEST(EigensolverGPU, RunGxExitCodesAndRestartPreservation) {
  // 1. Incomplete solve with save_for_restart = true must return exit code 2,
  //    retain partial NetCDF diagnostics, and NOT overwrite an existing restart file.
  {
    const std::string deck_str =
        "[Dimensions]\n"
        " ntheta = 16\n nperiod = 1\n nky = 2\n nkx = 1\n nhermite = 16\n nlaguerre = 6\n nspecies = 1\n"
        "[Domain]\n y0 = 5.0\n boundary = \"linked\"\n"
        "[Physics]\n beta = 0.0\n nonlinear_mode = false\n"
        "[Time]\n t_max = 100.0\n scheme = \"eigensolver\"\n"
        "[Eigensolver]\n tol = 1.0e-7\n krylov_dim = 2\n keep_dim = 1\n max_restarts = 1\n"
        "[Restart]\n save_for_restart = true\n"
        "[Diagnostics]\n fluxes = true\n"
        "[Initialization]\n gaussian_init = true\n init_field = \"density\"\n init_amp = 1.0e-6\n"
        "[Geometry]\n geo_option = \"s-alpha\"\n eps = 0.18\n Rmaj = 2.77778\n qinp = 1.4\n shat = 0.8\n shift = 0.0\n"
        "[species]\n z = [1.0]\n mass = [1.0]\n dens = [1.0]\n temp = [1.0]\n"
        " tprim = [2.49]\n fprim = [0.8]\n vnewk = [0.0]\n type = [\"ion\"]\n"
        "[Boltzmann]\n add_Boltzmann_species = true\n Boltzmann_type = \"electrons\"\n tau_fac = 1.0\n"
        "[Dissipation]\n closure_model = \"none\"\n hypercollisions = true\n";

    TempDeck deck(deck_str);
    const std::string rst_path = std::string(deck.stem()) + ".restart.nc";
    const std::string sentinel = "SENTINEL_PRIOR_CHECKPOINT_DO_NOT_OVERWRITE";
    {
      std::ofstream out(rst_path, std::ios::binary);
      out << sentinel;
    }

    Parameters pars(0, 1, MPI_COMM_WORLD);
    pars.parallel_io = false;
    pars.get_nml_vars(deck.stem());
    Grids grids(&pars);
    Geometry* geo = init_geo(&pars, &grids);
    const int rc = run_gx(&pars, &grids, geo);
    delete geo;

    EXPECT_EQ(rc, 2);
    // Sentinel restart file must remain byte-for-byte intact.
    std::ifstream in(rst_path, std::ios::binary);
    const std::string after((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    EXPECT_EQ(after, sentinel);

    // Partial NetCDF diagnostics must still be present, and TurbulentHeating must be absent.
    const std::string nc_path = std::string(deck.stem()) + ".out.nc";
    int ncid = -1, diag_grp = -1, vid = -1;
    ASSERT_EQ(nc_open(nc_path.c_str(), NC_NOWRITE, &ncid), NC_NOERR);
    ASSERT_EQ(nc_inq_ncid(ncid, "Diagnostics", &diag_grp), NC_NOERR);
    EXPECT_EQ(nc_inq_varid(diag_grp, "eig_status", &vid), NC_NOERR);
    EXPECT_EQ(nc_inq_varid(diag_grp, "TurbulentHeating_st", &vid), NC_ENOTVAR);
    nc_close(ncid);
  }

  // 2. Incomplete solve with save_for_restart = true AND allow_partial_restart = true must:
  //    (a) keep ordinary checkpoint sentinel byte-for-byte untouched,
  //    (b) write a separate <stem>.partial.restart.nc checkpoint,
  //    (c) refuse if restart_to_file aliases <stem>.partial.restart.nc!
  {
    const std::string deck_str =
        "[Dimensions]\n"
        " ntheta = 16\n nperiod = 1\n nky = 2\n nkx = 1\n nhermite = 16\n nlaguerre = 6\n nspecies = 1\n"
        "[Domain]\n y0 = 5.0\n boundary = \"linked\"\n"
        "[Physics]\n beta = 0.0\n nonlinear_mode = false\n"
        "[Time]\n t_max = 100.0\n scheme = \"eigensolver\"\n"
        "[Eigensolver]\n tol = 1.0e-7\n krylov_dim = 2\n keep_dim = 1\n max_restarts = 1\n allow_partial_restart = true\n"
        "[Restart]\n save_for_restart = true\n"
        "[Initialization]\n gaussian_init = true\n init_field = \"density\"\n init_amp = 1.0e-6\n"
        "[Geometry]\n geo_option = \"s-alpha\"\n eps = 0.18\n Rmaj = 2.77778\n qinp = 1.4\n shat = 0.8\n shift = 0.0\n"
        "[species]\n z = [1.0]\n mass = [1.0]\n dens = [1.0]\n temp = [1.0]\n"
        " tprim = [2.49]\n fprim = [0.8]\n vnewk = [0.0]\n type = [\"ion\"]\n"
        "[Boltzmann]\n add_Boltzmann_species = true\n Boltzmann_type = \"electrons\"\n tau_fac = 1.0\n"
        "[Dissipation]\n closure_model = \"none\"\n hypercollisions = true\n";

    TempDeck deck(deck_str);
    const std::string ord_rst = std::string(deck.stem()) + ".restart.nc";
    const std::string part_rst = std::string(deck.stem()) + ".partial.restart.nc";
    const std::string sentinel = "ORDINARY_CHECKPOINT_SENTINEL_UNTOUCHED";
    {
      std::ofstream out(ord_rst, std::ios::binary);
      out << sentinel;
    }

    Parameters pars(0, 1, MPI_COMM_WORLD);
    pars.parallel_io = false;
    pars.get_nml_vars(deck.stem());
    Grids grids(&pars);
    Geometry* geo = init_geo(&pars, &grids);
    const int rc = run_gx(&pars, &grids, geo);
    delete geo;

    EXPECT_EQ(rc, 2);
    // Ordinary checkpoint must remain byte-for-byte untouched.
    {
      std::ifstream in(ord_rst, std::ios::binary);
      const std::string after((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
      EXPECT_EQ(after, sentinel);
    }
    // Separate partial restart file must exist and be a valid NetCDF checkpoint with G and time.
    ASSERT_TRUE(std::filesystem::exists(part_rst));
    int ncid = -1, gid = -1, tid = -1;
    ASSERT_EQ(nc_open(part_rst.c_str(), NC_NOWRITE, &ncid), NC_NOERR);
    EXPECT_EQ(nc_inq_varid(ncid, "G", &gid), NC_NOERR);
    EXPECT_EQ(nc_inq_varid(ncid, "time", &tid), NC_NOERR);
    nc_close(ncid);

    // Alias refusal 1: if restart_to_file points to <stem>.partial.restart.nc, must refuse without overwriting!
    const std::string alias_sentinel = "ALIAS_CHECKPOINT_DO_NOT_OVERWRITE";
    {
      std::ofstream out(part_rst, std::ios::binary);
      out << alias_sentinel;
    }
    Parameters pars_alias(0, 1, MPI_COMM_WORLD);
    pars_alias.parallel_io = false;
    pars_alias.get_nml_vars(deck.stem());
    pars_alias.restart_to_file = part_rst;
    Grids grids_alias(&pars_alias);
    Geometry* geo_alias = init_geo(&pars_alias, &grids_alias);
    const int rc_alias = run_gx(&pars_alias, &grids_alias, geo_alias);
    delete geo_alias;
    EXPECT_EQ(rc_alias, 1);
    ASSERT_TRUE(std::filesystem::exists(part_rst));
    {
      std::ifstream in(part_rst, std::ios::binary);
      const std::string after((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
      EXPECT_EQ(after, alias_sentinel);
    }

    // Temp-name safety (Codex Round-3 High #1): restart_to_file == <stem>.partial.restart.nc.partial
    // must NOT be truncated or removed by partial restart temp creation (exclusive mkstemp used).
    const std::string old_tmp_path = part_rst + ".partial";
    const std::string tmp_sentinel = "ORDINARY_AT_PFILE_DOT_PARTIAL_MUST_SURVIVE";
    {
      std::ofstream out(old_tmp_path, std::ios::binary);
      out << tmp_sentinel;
    }
    std::filesystem::remove(part_rst);
    Parameters pars_tmpsafe(0, 1, MPI_COMM_WORLD);
    pars_tmpsafe.parallel_io = false;
    pars_tmpsafe.get_nml_vars(deck.stem());
    pars_tmpsafe.restart_to_file = old_tmp_path;
    Grids grids_tmpsafe(&pars_tmpsafe);
    Geometry* geo_tmpsafe = init_geo(&pars_tmpsafe, &grids_tmpsafe);
    const int rc_tmpsafe = run_gx(&pars_tmpsafe, &grids_tmpsafe, geo_tmpsafe);
    delete geo_tmpsafe;
    EXPECT_EQ(rc_tmpsafe, 2);
    ASSERT_TRUE(std::filesystem::exists(old_tmp_path));
    {
      std::ifstream in(old_tmp_path, std::ios::binary);
      const std::string after((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
      EXPECT_EQ(after, tmp_sentinel);
    }
    ASSERT_TRUE(std::filesystem::exists(part_rst));

    // Active restart input alias refusal (Codex Round-3 High #1): resuming from restart_from_file == part_rst
    // with distinct restart_to_file == ord_rst must refuse without modifying part_rst or ord_rst.
    const std::string valid_part_bytes = [&]() {
      std::ifstream in(part_rst, std::ios::binary);
      return std::string((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    }();
    ASSERT_FALSE(valid_part_bytes.empty());
    Parameters pars_in_alias(0, 1, MPI_COMM_WORLD);
    pars_in_alias.parallel_io = false;
    pars_in_alias.get_nml_vars(deck.stem());
    pars_in_alias.restart = true;
    pars_in_alias.restart_from_file = part_rst;
    pars_in_alias.restart_to_file = ord_rst;
    Grids grids_in_alias(&pars_in_alias);
    Geometry* geo_in_alias = init_geo(&pars_in_alias, &grids_in_alias);
    const int rc_in_alias = run_gx(&pars_in_alias, &grids_in_alias, geo_in_alias);
    delete geo_in_alias;
    EXPECT_EQ(rc_in_alias, 1);
    ASSERT_TRUE(std::filesystem::exists(part_rst));
    ASSERT_TRUE(std::filesystem::exists(ord_rst));
    {
      std::ifstream in(part_rst, std::ios::binary);
      const std::string after((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
      EXPECT_EQ(after, valid_part_bytes);
    }
    {
      std::ifstream in(ord_rst, std::ios::binary);
      const std::string after((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
      EXPECT_EQ(after, sentinel);
    }

    // Pre-existing symlink at part_rst -> ord_rst must be refused, preserving both ord_rst bytes and symlink.
    std::filesystem::remove(part_rst);
    std::filesystem::create_symlink(ord_rst, part_rst);
    Parameters pars_sym(0, 1, MPI_COMM_WORLD);
    pars_sym.parallel_io = false;
    pars_sym.get_nml_vars(deck.stem());
    Grids grids_sym(&pars_sym);
    Geometry* geo_sym = init_geo(&pars_sym, &grids_sym);
    const int rc_sym = run_gx(&pars_sym, &grids_sym, geo_sym);
    delete geo_sym;
    EXPECT_EQ(rc_sym, 1);
    ASSERT_TRUE(std::filesystem::is_symlink(part_rst));
    ASSERT_TRUE(std::filesystem::exists(ord_rst));
    {
      std::ifstream in(ord_rst, std::ios::binary);
      const std::string after((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
      EXPECT_EQ(after, sentinel);
    }
  }

  // 3. Empty active ky set (nky = 1, nkx = 1) must return exit code 3.
  {
    const std::string deck_str =
        "[Dimensions]\n"
        " ntheta = 8\n nperiod = 1\n nky = 1\n nkx = 1\n nhermite = 4\n nlaguerre = 2\n nspecies = 1\n"
        "[Domain]\n y0 = 10.0\n boundary = \"periodic\"\n"
        "[Physics]\n beta = 0.0\n nonlinear_mode = false\n"
        "[Time]\n dt = 0.02\n fixed_dt = true\n scheme = \"eigensolver\"\n"
        "[Initialization]\n init_field = \"density\"\n init_amp = 1.0e-5\n"
        "[Geometry]\n geo_option = \"slab\"\n shat = 0.0\n"
        "[species]\n z = [1.0]\n mass = [1.0]\n dens = [1.0]\n temp = [1.0]\n"
        " tprim = [0.0]\n fprim = [0.0]\n vnewk = [0.0]\n type = [\"ion\"]\n"
        "[Boltzmann]\n add_Boltzmann_species = true\n Boltzmann_type = \"electrons\"\n tau_fac = 1.0\n";

    TempDeck deck(deck_str);
    Parameters pars(0, 1, MPI_COMM_WORLD);
    pars.parallel_io = false;
    pars.get_nml_vars(deck.stem());
    Grids grids(&pars);
    Geometry* geo = init_geo(&pars, &grids);
    const int rc = run_gx(&pars, &grids, geo);
    delete geo;
    EXPECT_EQ(rc, 3);
  }
}

// GPU kernel for Codex Round-3 Medium #4 9-mode counterexample (Nm = 9) that exercises the
// candidate selector at full dimension d == 9 (eval_candidates == 9):
//   m = 0:     lambda_0 = 0.25 - 200i         (|P_4(0.01*lam_0)| = 0.74797, 9th by |mu|)
//   m = 1..8:  lambda_m = (0.080 - 0.001*(m-1)) - (0.22 + 14.0*(m-1))i
//              (|P_4(0.01*lam_m)| > 0.996 for all 8 modes, spread across 56 deg in phase so
//               the 8D mid-check cannot span all 9 modes and the selector runs at d == 9!)
__global__ void diag9x9_rhs_kernel(const cuComplex* __restrict__ G_in,
                                   cuComplex* __restrict__ G_out,
                                   int Naky) {
  const int iky = static_cast<int>(threadIdx.x + blockIdx.x * blockDim.x);
  if (iky >= Naky) return;
  if (iky == 0) {
    for (int m = 0; m < 9; ++m) G_out[m * Naky] = make_cuComplex(0.0f, 0.0f);
    return;
  }
  for (int m = 0; m < 9; ++m) {
    const cuComplex g = G_in[iky + m * Naky];
    const float re = (m == 0) ? 0.25f : (0.080f - 0.001f * static_cast<float>(m - 1));
    const float im = (m == 0) ? -200.0f : -(0.22f + 14.0f * static_cast<float>(m - 1));
    // (re + i*im) * (gx + i*gy) = (re*gx - im*gy, re*gy + im*gx)
    G_out[iky + m * Naky] = make_cuComplex(re * g.x - im * g.y, re * g.y + im * g.x);
  }
}

class Diag9x9Linear : public Linear {
 public:
  explicit Diag9x9Linear(int naky) : naky_(naky) {}
  void rhs(MomentsG* G, Fields*, MomentsG* GRhs, StepArg<double>, cudaStream_t stream = 0) override {
    diag9x9_rhs_kernel<<<1, std::max(32, naky_), 0, stream>>>(G->G(), GRhs->G(), naky_);
  }
  bool rhs_capturable() const override { return true; }
  void get_max_frequency(double* wmax) override {
    wmax[0] = 0.0;
    wmax[1] = 0.0;
    wmax[2] = 200.0;
  }

 private:
  int naky_ = 0;
};

TEST(EigensolverGPU, NineModeRK4DampedSelectsPhysicalLeader) {
  // Codex Round-2 Priority #1: 9D complete basis where top-4 |P_4| modes are all 0.080..0.077 - 0.22i,
  // while the physical leader 0.25 - 200i has |P_4| = 0.748 (9th by |mu|). GPU must evaluate all 9
  // Schur Ritz vectors and select 0.25 - 200i.
  const std::string deck_str =
      "[Dimensions]\n"
      " ntheta = 1\n nperiod = 1\n nky = 2\n nkx = 1\n nhermite = 9\n nlaguerre = 1\n nspecies = 1\n"
      "[Domain]\n y0 = 10.0\n boundary = \"periodic\"\n"
      "[Physics]\n beta = 0.0\n nonlinear_mode = false\n"
      "[Time]\n dt = 0.01\n fixed_dt = true\n scheme = \"eigensolver\"\n"
      "[Eigensolver]\n tol = 1.0e-6\n krylov_dim = 9\n max_restarts = 2\n tau = 0.01\n"
      "[Initialization]\n init_field = \"all\"\n init_amp = 1.0\n"
      "[Geometry]\n geo_option = \"slab\"\n shat = 0.0\n"
      "[species]\n z = [1.0]\n mass = [1.0]\n dens = [1.0]\n temp = [1.0]\n"
      " tprim = [0.0]\n fprim = [0.0]\n vnewk = [0.0]\n type = [\"ion\"]\n"
      "[Boltzmann]\n add_Boltzmann_species = true\n Boltzmann_type = \"electrons\"\n tau_fac = 1.0\n";

  TempDeck deck(deck_str);
  Parameters pars(0, 1, MPI_COMM_WORLD);
  pars.parallel_io = false;
  pars.get_nml_vars(deck.stem());
  Grids grids(&pars);
  grids.init_ks_and_coords();

  Diag9x9Linear linear(grids.Naky);
  NoopSolver solver;
  MomentsG G_sp(&pars, &grids, 0);
  MomentsG* G_arr[1] = {&G_sp};
  Fields fields(&pars, &grids);

  std::vector<cuComplex> init_h(static_cast<std::size_t>(grids.Naky * 9), make_cuComplex(0.0f, 0.0f));
  // Seed mode 0 (0.25-200i) smaller than the 8 slower modes so mid-checks at d = 6, 8 do not
  // prematurely resolve mode 0 before the full 9D basis d == 9 is evaluated.
  init_h[1 + 0 * grids.Naky] = make_cuComplex(1.0e-3f, 0.0f);
  for (int m = 1; m < 9; ++m) {
    init_h[1 + m * grids.Naky] = make_cuComplex(1.0f, 0.0f);
  }
  CP_TO_GPU(G_sp.G(), init_h.data(), init_h.size() * sizeof(cuComplex));

  LinearEigensolver eig(&linear, &solver, &pars, &grids);
  const EigensolverReport report = eig.solve(G_arr, &fields);

  EXPECT_EQ(report.active_modes, 1);
  EXPECT_TRUE(report.all_converged);
  EXPECT_EQ(report.modes[1].status, gx_eig::EigenModeStatus::CONVERGED);
  EXPECT_EQ(report.modes[1].eval_dim, 9) << "must genuinely evaluate selector at d == 9 (beyond old d<=8 cutoff)";
  EXPECT_EQ(report.modes[1].eval_candidates, 9) << "must evaluate all 9 Schur Ritz candidates";
  EXPECT_NEAR(report.modes[1].gamma, 0.25, 1.0e-4);
  EXPECT_NEAR(report.modes[1].omega, 200.0, 1.0e-3);
}

// GPU kernel for Codex Round-2 #1 tight-tolerance counterexample:
//   Stored FP32 g = (0.6f, 0.8f), Lg = float32(float32(0.08f) * g).
//   Reported FP64 Rayleigh quotient is 0.08000000077486033; true residuals against it are
//   abs_res = 2.44379039e-9, rel_res = 1.52736898e-8, so tol = 1e-10 MUST NOT falsely pass!
__global__ void scalar008_fp32_rhs_kernel(const cuComplex* __restrict__ G_in,
                                          cuComplex* __restrict__ G_out,
                                          int Naky) {
  const int iky = static_cast<int>(threadIdx.x + blockIdx.x * blockDim.x);
  if (iky >= Naky) return;
  if (iky == 0) {
    G_out[0] = make_cuComplex(0.0f, 0.0f);
    G_out[Naky] = make_cuComplex(0.0f, 0.0f);
    return;
  }
  const float c = 0.08f;
  const cuComplex g0 = G_in[iky];
  const cuComplex g1 = G_in[iky + Naky];
  G_out[iky] = make_cuComplex(c * g0.x, c * g0.y);
  G_out[iky + Naky] = make_cuComplex(c * g1.x, c * g1.y);
}

class Scalar008Linear : public Linear {
 public:
  explicit Scalar008Linear(int naky) : naky_(naky) {}
  void rhs(MomentsG* G, Fields*, MomentsG* GRhs, StepArg<double>, cudaStream_t stream = 0) override {
    scalar008_fp32_rhs_kernel<<<1, std::max(32, naky_), 0, stream>>>(G->G(), GRhs->G(), naky_);
  }
  bool rhs_capturable() const override { return true; }
  void get_max_frequency(double* wmax) override {
    wmax[0] = 0.0;
    wmax[1] = 0.0;
    wmax[2] = 1.0;
  }

 private:
  int naky_ = 0;
};

TEST(EigensolverGPU, TightTolDoubleFloatResidualRejectsFalseZero) {
  // Choose dt = tau = 1e-7 so RK4(dt) leaves unit FP32 vector V[0] = (0.6f, 0.8f) invariant,
  // driving direct verification on the literal Codex vector g = (0.6f, 0.8f), Lg = f32(0.08f * g).
  const std::string deck_str =
      "[Dimensions]\n"
      " ntheta = 1\n nperiod = 1\n nky = 2\n nkx = 1\n nhermite = 2\n nlaguerre = 1\n nspecies = 1\n"
      "[Domain]\n y0 = 10.0\n boundary = \"periodic\"\n"
      "[Physics]\n beta = 0.0\n nonlinear_mode = false\n"
      "[Time]\n dt = 1.0e-7\n fixed_dt = true\n scheme = \"eigensolver\"\n"
      "[Eigensolver]\n tol = 1.0e-10\n krylov_dim = 2\n max_restarts = 1\n tau = 1.0e-7\n"
      "[Initialization]\n init_field = \"all\"\n init_amp = 1.0\n"
      "[Geometry]\n geo_option = \"slab\"\n shat = 0.0\n"
      "[species]\n z = [1.0]\n mass = [1.0]\n dens = [1.0]\n temp = [1.0]\n"
      " tprim = [0.0]\n fprim = [0.0]\n vnewk = [0.0]\n type = [\"ion\"]\n"
      "[Boltzmann]\n add_Boltzmann_species = true\n Boltzmann_type = \"electrons\"\n tau_fac = 1.0\n";

  TempDeck deck(deck_str);
  Parameters pars(0, 1, MPI_COMM_WORLD);
  pars.parallel_io = false;
  pars.get_nml_vars(deck.stem());
  Grids grids(&pars);
  grids.init_ks_and_coords();

  Scalar008Linear linear(grids.Naky);
  NoopSolver solver;
  MomentsG G_sp(&pars, &grids, 0);
  MomentsG* G_arr[1] = {&G_sp};
  Fields fields(&pars, &grids);

  // Exact stored FP32 vector g = (0.6f, 0.8f) (unit norm: 0.6^2 + 0.8^2 = 1.0).
  std::vector<cuComplex> init_h(static_cast<std::size_t>(grids.Naky * 2), make_cuComplex(0.0f, 0.0f));
  init_h[1 + 0 * grids.Naky] = make_cuComplex(0.6f, 0.0f);
  init_h[1 + 1 * grids.Naky] = make_cuComplex(0.8f, 0.0f);
  CP_TO_GPU(G_sp.G(), init_h.data(), init_h.size() * sizeof(cuComplex));

  // 1. Direct GPU kernel check on Codex's literal FP32 vector g = (0.6f, 0.8f), Lg = float32(0.08f * g):
  //    must match exact FP64 Rayleigh quotient 0.08000000077486033 and residuals
  //    abs_res = 2.44379039e-9, rel_res = 1.52736898e-8 (rejecting tol = 1e-10).
  {
    const float c = 0.08f;
    const cuComplex g_h[2] = {make_cuComplex(0.6f, 0.0f), make_cuComplex(0.8f, 0.0f)};
    const cuComplex Lg_h[2] = {make_cuComplex(c * g_h[0].x, 0.0f), make_cuComplex(c * g_h[1].x, 0.0f)};
    cuComplex *g_d = nullptr, *Lg_d = nullptr;
    checkCuda(cudaMalloc(&g_d, sizeof(g_h)));
    checkCuda(cudaMalloc(&Lg_d, sizeof(Lg_h)));
    CP_TO_GPU(g_d, g_h, sizeof(g_h));
    CP_TO_GPU(Lg_d, Lg_h, sizeof(Lg_h));
    const gx_eig::RayleighValidation rv = LinearEigensolver::evaluate_rayleigh_gpu(g_d, Lg_d, 2);
    cudaFree(g_d);
    cudaFree(Lg_d);
    ASSERT_TRUE(rv.valid);
    EXPECT_NEAR(rv.lambda.real(), 0.08000000077486033, 1.0e-15);
    EXPECT_NEAR(rv.abs_residual, 2.44379039e-9, 1.0e-13);
    EXPECT_NEAR(rv.rel_residual, 1.52736898e-8, 1.0e-12);
    EXPECT_GT(rv.abs_residual, 1.0e-10);
    EXPECT_GT(rv.rel_residual, 1.0e-10);
  }

  // 1b. Codex Round-3 High #3 (tiny FTZ witness): g = (1, 0), Lg = (0, 2^-70).
  //     Without power-of-two scaling before squaring, (2^-70)^2 = 2^-140 flushes to 0 under FTZ
  //     and falsely passes tol = 1e-23. Scaled GPU kernel must recover abs_res = 2^-70, rel_res = 1.0.
  {
    const float tiny = std::ldexp(1.0f, -70);
    const cuComplex g_h[2] = {make_cuComplex(1.0f, 0.0f), make_cuComplex(0.0f, 0.0f)};
    const cuComplex Lg_h[2] = {make_cuComplex(0.0f, 0.0f), make_cuComplex(tiny, 0.0f)};
    cuComplex *g_d = nullptr, *Lg_d = nullptr;
    checkCuda(cudaMalloc(&g_d, sizeof(g_h)));
    checkCuda(cudaMalloc(&Lg_d, sizeof(Lg_h)));
    CP_TO_GPU(g_d, g_h, sizeof(g_h));
    CP_TO_GPU(Lg_d, Lg_h, sizeof(Lg_h));
    const gx_eig::RayleighValidation rv = LinearEigensolver::evaluate_rayleigh_gpu(g_d, Lg_d, 2);
    cudaFree(g_d);
    cudaFree(Lg_d);
    ASSERT_TRUE(rv.valid);
    EXPECT_NEAR(rv.lambda.real(), 0.0, 1.0e-30);
    EXPECT_NEAR(rv.lambda.imag(), 0.0, 1.0e-30);
    const double expected_abs = std::ldexp(1.0, -70);
    EXPECT_NEAR(rv.abs_residual, expected_abs, expected_abs * 1.0e-6);
    EXPECT_NEAR(rv.rel_residual, 1.0, 1.0e-6);
    EXPECT_GT(rv.abs_residual, 1.0e-23);
    EXPECT_GT(rv.rel_residual, 1.0e-23);
  }

  // 1c. Codex Round-3 High #3 (huge overflow witness): g = (1, 0), Lg = (0, 2^70).
  //     Without power-of-two scaling before squaring, (2^70)^2 = 2^140 overflows FP32 to +Inf.
  //     Scaled GPU kernel must remain finite and recover abs_res = 2^70, rel_res = 1.0.
  {
    const float huge = std::ldexp(1.0f, 70);
    const cuComplex g_h[2] = {make_cuComplex(1.0f, 0.0f), make_cuComplex(0.0f, 0.0f)};
    const cuComplex Lg_h[2] = {make_cuComplex(0.0f, 0.0f), make_cuComplex(huge, 0.0f)};
    cuComplex *g_d = nullptr, *Lg_d = nullptr;
    checkCuda(cudaMalloc(&g_d, sizeof(g_h)));
    checkCuda(cudaMalloc(&Lg_d, sizeof(Lg_h)));
    CP_TO_GPU(g_d, g_h, sizeof(g_h));
    CP_TO_GPU(Lg_d, Lg_h, sizeof(Lg_h));
    const gx_eig::RayleighValidation rv = LinearEigensolver::evaluate_rayleigh_gpu(g_d, Lg_d, 2);
    cudaFree(g_d);
    cudaFree(Lg_d);
    ASSERT_TRUE(rv.valid);
    const double expected_abs = std::ldexp(1.0, 70);
    EXPECT_NEAR(rv.abs_residual, expected_abs, expected_abs * 1.0e-6);
    EXPECT_NEAR(rv.rel_residual, 1.0, 1.0e-6);
  }

  // 1d. Codex Round-4 High #1 (subnormal-difference witness at m = 2^-126):
  //     16-component g = (1/4, ..., 1/4), Lg = (8*m, 8*2m) => lam = 6*m, every residual entry
  //     (Lg - lam*g)_i = +-m/2 = +-2^-127 is subnormal and FTZ-flushes to 0 if subtracted unscaled!
  //     Pre-scaled GPU kernel must recover abs_res = 2*m (~2.3509887e-38), rel_res = 2/(sqrt(40)+6)
  //     (~0.16227766), and reject strict convergence at tol = m.
  {
    const float m = std::ldexp(1.0f, -126);
    cuComplex g_h[16], Lg_h[16];
    for (int i = 0; i < 16; ++i) {
      g_h[i] = make_cuComplex(0.25f, 0.0f);
      Lg_h[i] = make_cuComplex((i < 8) ? m : (2.0f * m), 0.0f);
    }
    cuComplex *g_d = nullptr, *Lg_d = nullptr;
    checkCuda(cudaMalloc(&g_d, sizeof(g_h)));
    checkCuda(cudaMalloc(&Lg_d, sizeof(Lg_h)));
    CP_TO_GPU(g_d, g_h, sizeof(g_h));
    CP_TO_GPU(Lg_d, Lg_h, sizeof(Lg_h));
    const gx_eig::RayleighValidation rv = LinearEigensolver::evaluate_rayleigh_gpu(g_d, Lg_d, 16);
    cudaFree(g_d);
    cudaFree(Lg_d);
    ASSERT_TRUE(rv.valid);
    const double md = std::ldexp(1.0, -126);
    const double expected_lam = 6.0 * md;
    const double expected_abs = 2.0 * md;
    const double expected_rel = 2.0 / (std::sqrt(40.0) + 6.0);
    EXPECT_NEAR(rv.lambda.real(), expected_lam, expected_lam * 1.0e-6);
    EXPECT_NEAR(rv.lambda.imag(), 0.0, 1.0e-45);
    EXPECT_NEAR(rv.abs_residual, expected_abs, expected_abs * 1.0e-6);
    EXPECT_NEAR(rv.rel_residual, expected_rel, 1.0e-6);
    EXPECT_GT(rv.abs_residual, md) << "tol = 2^-126 must NOT falsely pass";
    EXPECT_GT(rv.rel_residual, md) << "tol = 2^-126 must NOT falsely pass";
    EXPECT_FALSE(rv.certifies_tolerance(md));
  }

  // 1e. Codex Round-5 High #1 (17-component mixed-scale witness at tol = m = 2^-126):
  //     g = (1, 16 * 2^-103), Lg = (1, 16 * (2^-103 + m)), op_scale = 1 =>
  //     err_bound = sqrt(17) * 1e-12 * 1.0 >> m => strict certification MUST be declined!
  {
    const float m = std::ldexp(1.0f, -126);
    const float s = std::ldexp(1.0f, -103);
    cuComplex g_h[17], Lg_h[17];
    g_h[0] = make_cuComplex(1.0f, 0.0f);
    Lg_h[0] = make_cuComplex(1.0f, 0.0f);
    for (int i = 1; i < 17; ++i) {
      g_h[i] = make_cuComplex(s, 0.0f);
      Lg_h[i] = make_cuComplex(s + m, 0.0f);
    }
    cuComplex *g_d = nullptr, *Lg_d = nullptr;
    checkCuda(cudaMalloc(&g_d, sizeof(g_h)));
    checkCuda(cudaMalloc(&Lg_d, sizeof(Lg_h)));
    CP_TO_GPU(g_d, g_h, sizeof(g_h));
    CP_TO_GPU(Lg_d, Lg_h, sizeof(Lg_h));
    const gx_eig::RayleighValidation rv = LinearEigensolver::evaluate_rayleigh_gpu(g_d, Lg_d, 17);
    cudaFree(g_d);
    cudaFree(Lg_d);
    ASSERT_TRUE(rv.valid);
    const double md = std::ldexp(1.0, -126);
    EXPECT_GT(rv.abs_err_bound, md);
    EXPECT_GT(rv.rel_err_bound, md);
    EXPECT_FALSE(rv.certifies_tolerance(md)) << "17-component mixed-scale witness must NOT certify tol = 2^-126";
  }

  // 1f. Codex Round-5 High #1 (collinear witness at tol = 1e-20):
  //     g = 0x1.6a09e6p-1f, Lg = 0x1.000002p-5f => DF/FTZ uncertainty ~1e-13 >> 1e-20 =>
  //     strict certification at tol = 1e-20 MUST be declined (while tol = 1e-6 certifies cleanly).
  {
    const cuComplex g_h[1] = {make_cuComplex(0x1.6a09e6p-1f, 0.0f)};
    const cuComplex Lg_h[1] = {make_cuComplex(0x1.000002p-5f, 0.0f)};
    cuComplex *g_d = nullptr, *Lg_d = nullptr;
    checkCuda(cudaMalloc(&g_d, sizeof(g_h)));
    checkCuda(cudaMalloc(&Lg_d, sizeof(Lg_h)));
    CP_TO_GPU(g_d, g_h, sizeof(g_h));
    CP_TO_GPU(Lg_d, Lg_h, sizeof(Lg_h));
    const gx_eig::RayleighValidation rv = LinearEigensolver::evaluate_rayleigh_gpu(g_d, Lg_d, 1);
    cudaFree(g_d);
    cudaFree(Lg_d);
    ASSERT_TRUE(rv.valid);
    EXPECT_GT(rv.abs_err_bound, 1.0e-20);
    EXPECT_GT(rv.rel_err_bound, 1.0e-20);
    EXPECT_FALSE(rv.certifies_tolerance(1.0e-20)) << "collinear witness must NOT certify tol = 1e-20";
    EXPECT_TRUE(rv.certifies_tolerance(1.0e-6)) << "collinear witness should certify realistic tol = 1e-6";
  }

  // 1f2. Codex Round-6 High #1 (17-component input-subnormal witness at tol = m = 2^-126):
  //      g = (1, 0..0), Lg = (m, 16 * m/2) where m/2 = 2^-127 is binary32 subnormal (flushed by FTZ).
  //      Input-subnormal FTZ term sqrt(2*N) * FLT_MIN * (1 + |lam|) bounds the flush error >= 5.83*m,
  //      declining strict certification at tol = m (and similarly when Lg = (0, 16 * m/2)).
  {
    const float m = std::ldexp(1.0f, -126);
    const float half_m = std::ldexp(1.0f, -127);
    cuComplex g_h[17], Lg_h[17];
    g_h[0] = make_cuComplex(1.0f, 0.0f);
    Lg_h[0] = make_cuComplex(m, 0.0f);
    for (int i = 1; i < 17; ++i) {
      g_h[i] = make_cuComplex(0.0f, 0.0f);
      Lg_h[i] = make_cuComplex(half_m, 0.0f);
    }
    cuComplex *g_d = nullptr, *Lg_d = nullptr;
    checkCuda(cudaMalloc(&g_d, sizeof(g_h)));
    checkCuda(cudaMalloc(&Lg_d, sizeof(Lg_h)));
    CP_TO_GPU(g_d, g_h, sizeof(g_h));
    CP_TO_GPU(Lg_d, Lg_h, sizeof(Lg_h));
    const gx_eig::RayleighValidation rv = LinearEigensolver::evaluate_rayleigh_gpu(g_d, Lg_d, 17);
    ASSERT_TRUE(rv.valid);
    const double md = std::ldexp(1.0, -126);
    EXPECT_GT(rv.abs_err_bound, 4.0 * md);
    EXPECT_GT(rv.rel_err_bound, 2.0);
    EXPECT_FALSE(rv.certifies_tolerance(md)) << "17-component m/2 subnormal witness must NOT certify tol = 2^-126";

    // Also test all-subnormal Lg = (0, 16 * m/2) where FTZ flushes max|Lg| to 0.
    Lg_h[0] = make_cuComplex(0.0f, 0.0f);
    CP_TO_GPU(Lg_d, Lg_h, sizeof(Lg_h));
    const gx_eig::RayleighValidation rv0 = LinearEigensolver::evaluate_rayleigh_gpu(g_d, Lg_d, 17);
    cudaFree(g_d);
    cudaFree(Lg_d);
    ASSERT_TRUE(rv0.valid);
    EXPECT_GT(rv0.abs_err_bound, 4.0 * md);
    EXPECT_FALSE(rv0.certifies_tolerance(md)) << "all-subnormal Lg witness must NOT certify tol = 2^-126";
  }

  // 1g. End-to-end LinearEigensolver::solve at ultra-tight tol = 1e-20 on exact unit eigenvector (1, 0):
  //     even with raw residual == 0 and ritz_res == 0, DF/FTZ uncertainty exceeds tol = 1e-20 so the
  //     solver must classify ROUNDOFF_LIMITED (NEVER CONVERGED).
  {
    Parameters pars20(0, 1, MPI_COMM_WORLD);
    pars20.parallel_io = false;
    pars20.get_nml_vars(deck.stem());
    pars20.eig_tol = 1.0e-20f;
    Grids grids20(&pars20);
    grids20.init_ks_and_coords();
    Scalar008Linear lin20(grids20.Naky);
    NoopSolver solv20;
    MomentsG G20(&pars20, &grids20, 0);
    MomentsG* G20_arr[1] = {&G20};
    Fields f20(&pars20, &grids20);
    std::vector<cuComplex> init20(static_cast<std::size_t>(grids20.Naky * 2), make_cuComplex(0.0f, 0.0f));
    init20[1 + 0 * grids20.Naky] = make_cuComplex(1.0f, 0.0f);
    CP_TO_GPU(G20.G(), init20.data(), init20.size() * sizeof(cuComplex));
    LinearEigensolver eig20(&lin20, &solv20, &pars20, &grids20);
    const EigensolverReport rep20 = eig20.solve(G20_arr, &f20);
    ASSERT_EQ(rep20.active_modes, 1);
    EXPECT_FALSE(rep20.all_converged);
    EXPECT_EQ(rep20.converged_modes, 0);
    EXPECT_EQ(rep20.roundoff_limited_modes, 1);
    EXPECT_EQ(rep20.modes[1].status, gx_eig::EigenModeStatus::ROUNDOFF_LIMITED);
    EXPECT_FALSE(rep20.modes[1].converged);
    EXPECT_TRUE(rep20.modes[1].roundoff_limited);
  }

  // 2. End-to-end LinearEigensolver at tol = 1e-10 on Scalar008Linear:
  //    must NOT falsely report CONVERGED, and reported residuals must match exact FP64 residuals
  //    of the stored FP32 output eigenvector G_sp.
  LinearEigensolver eig(&linear, &solver, &pars, &grids);
  const EigensolverReport report = eig.solve(G_arr, &fields);

  ASSERT_EQ(report.active_modes, 1);
  const auto& m = report.modes[1];
  EXPECT_FALSE(m.converged) << "FP32 quantization residual must NOT falsely pass tol=1e-10";
  EXPECT_FALSE(report.all_converged);

  std::vector<cuComplex> out_h(static_cast<std::size_t>(grids.Naky * 2));
  CP_TO_CPU(out_h.data(), G_sp.G(), out_h.size() * sizeof(cuComplex));
  const float c = 0.08f;
  c64 gLg(0.0, 0.0);
  double gg = 0.0, ll = 0.0;
  std::vector<c64> gv(2), Lgv(2);
  for (int i = 0; i < 2; ++i) {
    const cuComplex gi = out_h[1 + i * grids.Naky];
    const cuComplex lgi = make_cuComplex(c * gi.x, c * gi.y);
    gv[i] = c64(gi.x, gi.y);
    Lgv[i] = c64(lgi.x, lgi.y);
    gLg += std::conj(gv[i]) * Lgv[i];
    gg += std::norm(gv[i]);
    ll += std::norm(Lgv[i]);
  }
  const c64 lam_exact = gLg / gg;
  double diff2 = 0.0;
  for (int i = 0; i < 2; ++i) diff2 += std::norm(Lgv[i] - lam_exact * gv[i]);
  const gx_eig::RayleighValidation exact_rv =
      gx_eig::validate_rayleigh_reductions(gLg.real(), gLg.imag(), gg, ll, diff2);
  ASSERT_TRUE(exact_rv.valid);
  EXPECT_NEAR(m.abs_residual, exact_rv.abs_residual, 1.0e-13);
  EXPECT_NEAR(m.rel_residual, exact_rv.rel_residual, 1.0e-12);
}

}  // namespace

int main(int argc, char** argv) {
  ::testing::InitGoogleTest(&argc, argv);
  MPI_Init(&argc, &argv);
  gx_init_file_io();
  int nGPUs = 0;
  checkCuda(cudaGetDeviceCount(&nGPUs));
  checkCuda(cudaSetDevice(0));
  const int rc = RUN_ALL_TESTS();
  MPI_Finalize();
  return rc;
}
