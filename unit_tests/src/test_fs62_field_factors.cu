// GPU test for FS-62 (audit A12): with ExB flow shear, ExB_GK::flow_shear_shift rewrites geo->kperp2 from kxstar on
// every call, and Solver_GK's field-solve factors (the denominators of quasineutrality and Ampere's law) must follow
// it: the call ends with Solver::set_kperp2_factors, in Solver_GK the function its constructor uses. On s-alpha decks
// with Boltzmann electrons (iphi00 = 2), Boltzmann ions with a kinetic electron and A_par (iphi00 = 1), two kinetic
// species electrostatic and electromagnetic (A_par, B_par), Boltzmann electrons and the electromagnetic deck again on
// the non-twisting flux tube (nonTwist), and two ion species with Boltzmann electrons:
//   1. FactorsEqualAFreshSolverAfterEveryShearCall: after every flow_shear_shift call (crossings included, counted),
//      every factor array of the solver the ExB object refreshes equals bit for bit that of a Solver_GK constructed
//      fresh on the same kperp2, and kperp2's ky = 0 row is the one at t = 0 bit for bit;
//   2. FactorsAreTheDerivationsAtTheCurrentKperp2: kperp2 is the metric expression at kxstar, and the factors (and
//      phiavgdenom) are the derived denominators at that kperp2 (FS-62 IMPLEMENTATION.md section 3), both against a
//      double host evaluation to fp32 round-off; the masked mode is 0 in every array;
//   3. FieldsEqualAFreshSolversOnTheSameG: phi, A_par and B_par of that solver equal a fresh solver's on the same g bit
//      for bit; the error of a solver frozen at t = 0 (the base) is recorded as properties stale_phi_*;
//   4. SteppersLeaveTheFactorsFreshAfterEveryStep: RungeKutta4 (two shifts per step, dt/2 each) and RungeKutta3 (one)
//      on linear runs leave the factors equal to a fresh solver's after every flow_shear_shift call (inside the step,
//      through the test's ExB wrapper, so a refresh missed at RK4's first half step is caught) and after every step.
//   5. DensitySumEqualsAnIndependentHostSum (field-sum test, gx-notes evidence/fieldsum_test_2026-11-20): fieldSolve's
//      density sum, read from the solver's nbar straight after the call, equals a double host sum over the species
//      and Laguerre moments to 1e-5 of the summed term magnitudes, on an ion and a kinetic electron (nlaguerre 4,
//      electrostatic and electromagnetic, nonlinear: the per-species kernels a nonlinear W7-X solve runs).
// Solver_GK computes every species on every rank (no reduction), so a split run takes the same path per rank.
// Run on one GPU: ./test_fs62_field_factors
#include <unistd.h>
#include <cerrno>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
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
#include "exb.h"
#include "linear.h"
#include "timestepper.h"
#include "compact_modes.h"

namespace {

class DeckFile {
 public:
  explicit DeckFile(const std::string& body) {
    std::string dir_template = (std::filesystem::temp_directory_path() / "gx_test_fs62_XXXXXX").string();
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

const std::string IONS_BOLTZMANN_ELECTRONS =
    "[species]\n z = [1.0]\n mass = [1.0]\n dens = [1.0]\n temp = [1.0]\n tprim = [2.49]\n fprim = [0.8]\n"
    " vnewk = [0.0]\n type = [\"ion\"]\n"
    "[Boltzmann]\n add_Boltzmann_species = true\n Boltzmann_type = \"electrons\"\n tau_fac = 1.0\n";
const std::string TWO_IONS_BOLTZMANN_ELECTRONS =
    "[species]\n z = [1.0, 2.0]\n mass = [1.0, 4.0]\n dens = [0.8, 0.1]\n temp = [1.0, 1.3]\n tprim = [2.49, 2.0]\n"
    " fprim = [0.8, 0.8]\n vnewk = [0.0, 0.0]\n type = [\"ion\", \"ion\"]\n"
    "[Boltzmann]\n add_Boltzmann_species = true\n Boltzmann_type = \"electrons\"\n tau_fac = 1.0\n";
const std::string ELECTRONS_BOLTZMANN_IONS =
    "[species]\n z = [-1.0]\n mass = [2.7e-4]\n dens = [1.0]\n temp = [1.0]\n tprim = [2.49]\n fprim = [0.8]\n"
    " vnewk = [0.0]\n type = [\"electron\"]\n"
    "[Boltzmann]\n add_Boltzmann_species = true\n Boltzmann_type = \"ions\"\n tau_fac = 1.0\n";
const std::string ION_ELECTRON =
    "[species]\n z = [1.0, -1.0]\n mass = [1.0, 2.7e-4]\n dens = [1.0, 1.0]\n temp = [1.0, 1.0]\n"
    " tprim = [2.49, 2.49]\n fprim = [0.8, 0.8]\n vnewk = [0.0, 0.0]\n type = [\"ion\", \"electron\"]\n"
    "[Boltzmann]\n add_Boltzmann_species = false\n";
// test 5 (field-sum test): an ion and a kinetic electron of mass 1, so that the electron's l = 3 Laguerre term is above
// float rounding at these wavenumbers (with mass 2.7e-4, b_e < 1e-3 and that term is about 1e-12 of the l = 0 one)
const std::string ION_HEAVY_ELECTRON =
    "[species]\n z = [1.0, -1.0]\n mass = [1.0, 1.0]\n dens = [1.0, 1.0]\n temp = [1.0, 1.0]\n"
    " tprim = [2.49, 2.49]\n fprim = [0.8, 0.8]\n vnewk = [0.0, 0.0]\n type = [\"ion\", \"electron\"]\n"
    "[Boltzmann]\n add_Boltzmann_species = false\n";
const std::string ES = " beta = 0.0\n";
const std::string EM = " beta = 0.01\n fapar = 1.0\n fbpar = 1.0\n";
const std::string NTFT = " nonTwist = true\n";

struct Config {
  const char* name;
  int nspecies;
  std::string species, physics, domain;
};

const std::vector<Config> CONFIGS = {
    {"boltzmann_electrons", 1, IONS_BOLTZMANN_ELECTRONS, ES, ""},
    {"two_ions_boltzmann_electrons", 2, TWO_IONS_BOLTZMANN_ELECTRONS, ES, ""},
    {"boltzmann_ions_apar", 1, ELECTRONS_BOLTZMANN_IONS, " beta = 0.01\n fapar = 1.0\n", ""},
    {"kinetic_electrons_es", 2, ION_ELECTRON, ES, ""},
    {"kinetic_electrons_em", 2, ION_ELECTRON, EM, ""},
    {"boltzmann_electrons_ntft", 1, IONS_BOLTZMANN_ELECTRONS, ES, NTFT},
    {"kinetic_electrons_em_ntft", 2, ION_ELECTRON, EM, NTFT},
};

// ny = 16 (Naky 6, ky_max = 0.5 with y0 = 10), nx = 16 (Nakx 11). The deck's x0 = 10 is not the x0 GX runs with: the
// linked boundary sets x0 from twist and shift (Parameters::set_jtwist_x0; 9.94718 here, jtwist 5, shat 0.8), so every
// kx-cell quantity below is taken from pars.x0 after setup (dkx = 1/pars.x0). pvg_factor = 0: the shear rates of the
// stepper runs would make the parallel-velocity-gradient drive their fastest frequency
std::string make_deck(const Config& c, bool nonlinear, double g_exb, const std::string& time, int nlaguerre = 3)
{
  return "[Dimensions]\n ntheta = 8\n nperiod = 1\n ny = 16\n nx = 16\n nhermite = 4\n nlaguerre = " +
         std::to_string(nlaguerre) + "\n nspecies = " + std::to_string(c.nspecies) + "\n"
         "[Domain]\n y0 = 10.0\n x0 = 10.0\n boundary = \"linked\"\n" + c.domain +
         "[Physics]\n nonlinear_mode = " + (nonlinear ? "true" : "false") + "\n g_exb = " + std::to_string(g_exb) +
         "\n pvg_factor = 0.0\n" + c.physics +
         "[Time]\n" + time +
         "[Initialization]\n ikpar_init = 0\n init_field = \"density\"\n init_amp = 1.0e-3\n"
         "[Dissipation]\n hypercollisions = true\n"
         "[Geometry]\n geo_option = \"s-alpha\"\n qinp = 1.4\n shat = 0.8\n" + c.species;
}

template <typename T>
std::vector<T> to_host(const T* d, size_t n)
{
  std::vector<T> h(n);
  EXPECT_EQ(cudaMemcpy(h.data(), d, sizeof(T) * n, cudaMemcpyDeviceToHost), cudaSuccess);
  return h;
}

template <typename T>
bool same_bits(const std::vector<T>& a, const std::vector<T>& b)
{
  return a.size() == b.size() && std::memcmp(a.data(), b.data(), sizeof(T) * a.size()) == 0;
}

struct FactorCopy {
  // qneutFacPhi, qneutFacBpar, ampereParFac, amperePerpFacPhi, amperePerpFacBpar, phiavgdenom
  std::vector<std::vector<float>> arrays;
  std::vector<bool> present;
};

const char* const FACTOR_NAMES[] = {"qneutFacPhi", "qneutFacBpar", "ampereParFac", "amperePerpFacPhi",
                                    "amperePerpFacBpar", "phiavgdenom"};

FactorCopy copy_factors(const Solver_GK& s, const Grids& grids)
{
  const Solver_GK::FieldFactors f = s.field_factors();
  const float* p[6] = {f.qneutFacPhi, f.qneutFacBpar, f.ampereParFac, f.amperePerpFacPhi, f.amperePerpFacBpar,
                       f.phiavgdenom};
  FactorCopy c;
  for (int i = 0; i < 6; ++i) {
    const size_t n = i == 5 ? static_cast<size_t>(grids.Nakx) : static_cast<size_t>(grids.NakyNakxNz);
    c.present.push_back(p[i] != nullptr);
    c.arrays.push_back(p[i] ? to_host(p[i], n) : std::vector<float>());
  }
  return c;
}

// Bit for bit, array by array; the message names the first differing array and element
::testing::AssertionResult same_factors(const FactorCopy& a, const FactorCopy& b)
{
  for (int i = 0; i < 6; ++i) {
    if (a.present[i] != b.present[i])
      return ::testing::AssertionFailure() << FACTOR_NAMES[i] << " allocated in one solver only";
    if (!same_bits(a.arrays[i], b.arrays[i])) {
      size_t k = 0;
      while (std::memcmp(&a.arrays[i][k], &b.arrays[i][k], sizeof(float)) == 0) ++k;
      return ::testing::AssertionFailure() << FACTOR_NAMES[i] << "[" << k << "]: " << a.arrays[i][k] << " vs "
                                           << b.arrays[i][k];
    }
  }
  return ::testing::AssertionSuccess();
}

// The objects of one deck. g_exb = 0.4; shear_dt(): the dt per flow_shear_shift call that moves the fastest de-aliased
// ky by 0.6 kx cells, below the refusal's one cell (exb_crossing.h)
struct ShearDeck {
  DeckFile deck;
  Parameters pars;
  std::unique_ptr<Grids> grids;
  std::unique_ptr<S_alpha_geo> geo;
  explicit ShearDeck(const Config& c, bool nonlinear = true, double g_exb = 0.4,
                 const std::string& time = " dt = 0.05\n fixed_dt = true\n scheme = \"rk4\"\n nstep = 6\n",
                 int nlaguerre = 3)
      : deck(make_deck(c, nonlinear, g_exb, time, nlaguerre)), pars(0, 1, MPI_COMM_WORLD)
  {
    pars.get_nml_vars(deck.name());
    grids = std::make_unique<Grids>(&pars);
    geo = std::make_unique<S_alpha_geo>(&pars, grids.get());
  }
  double shear_dt() const { return 0.6 / (pars.x0 * grids->ky_max * std::fabs(pars.g_exb)); }
};

// Whether the last flow_shear_shift call remapped a ky > 0 slot of the de-aliased grid
bool crossed(const Grids& grids)
{
  const size_t n = static_cast<size_t>(grids.Nx) * grids.Nyc;
  const std::vector<int> knew = to_host(grids.kxbar_ikx_new, n), kold = to_host(grids.kxbar_ikx_old, n);
  for (int iakx = 0; iakx < grids.Nakx; ++iakx) {
    const int ikx = compact_kx_to_fft_kx(iakx, grids.Nx, grids.Nakx);
    for (int iky = 1; iky < grids.Naky; ++iky) {
      const size_t i = iky + static_cast<size_t>(grids.Nyc) * ikx;
      if (knew[i] != kold[i]) return true;
    }
  }
  return false;
}

std::vector<float> zonal_row(const std::vector<float>& kperp2, const Grids& grids)
{
  std::vector<float> row;
  for (int iz = 0; iz < grids.Nz; ++iz)
    for (int iakx = 0; iakx < grids.Nakx; ++iakx)
      row.push_back(kperp2[compact_idx_as<size_t>(0, iakx, iz, grids.Naky, grids.Nakx)]);
  return row;
}

constexpr int kShearCalls = 8;  // 4.8 cells at ky_max, 0.96 at the lowest ky > 0 (first crossing at 0.5)

TEST(FS62Factors, FactorsEqualAFreshSolverAfterEveryShearCall) {
  for (const Config& c : CONFIGS) {
    SCOPED_TRACE(c.name);
    ShearDeck s(c);
    ASSERT_TRUE(s.pars.ExBshear);
    ASSERT_EQ(s.pars.nonTwist, !c.domain.empty());
    Solver_GK solver(&s.pars, s.grids.get(), s.geo.get());
    Fields fields(&s.pars, s.grids.get());
    ExB_GK exb(&s.pars, s.grids.get(), s.geo.get(), &solver);
    const size_t n = static_cast<size_t>(s.grids->NakyNakxNz);
    const std::vector<float> zonal0 = zonal_row(to_host(s.geo->kperp2, n), *s.grids);
    const std::vector<float> kperp2_0 = to_host(s.geo->kperp2, n);
    int crossings = 0;
    for (int call = 0; call < kShearCalls; ++call) {
      SCOPED_TRACE("call " + std::to_string(call));
      ASSERT_TRUE(exb.flow_shear_shift(&fields, s.shear_dt()));
      ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
      crossings += crossed(*s.grids);
      const std::vector<float> kperp2 = to_host(s.geo->kperp2, n);
      EXPECT_FALSE(same_bits(kperp2, kperp2_0)) << "flow_shear_shift left kperp2 at its t = 0 value";
      EXPECT_TRUE(same_bits(zonal_row(kperp2, *s.grids), zonal0)) << "the ky = 0 row of kperp2 changed";
      Solver_GK fresh(&s.pars, s.grids.get(), s.geo.get());
      EXPECT_TRUE(same_factors(copy_factors(solver, *s.grids), copy_factors(fresh, *s.grids)));
    }
    EXPECT_GE(crossings, 1) << "no remap: the decks must cross a kx cell";
    ::testing::Test::RecordProperty(std::string("crossing_calls_") + c.name, crossings);
    EXPECT_EQ(cudaGetLastError(), cudaSuccess);
  }
}

double jl(int l, double b)
{
  double j = std::exp(-0.5 * b);
  for (int k = 1; k <= l; ++k) j *= -0.5 * b / k;
  return j;
}

// |a - want| <= 1e-5 (|want| + scale): scale is the sum of the magnitudes of the terms
::testing::AssertionResult close(double a, double want, double scale, const char* what, size_t i)
{
  if (std::fabs(a - want) <= 1.0e-5 * (std::fabs(want) + scale)) return ::testing::AssertionSuccess();
  return ::testing::AssertionFailure() << what << "[" << i << "] = " << a << ", derivation " << want << " (scale "
                                       << scale << ")";
}

TEST(FS62Factors, FactorsAreTheDerivationsAtTheCurrentKperp2) {
  for (const Config& c : CONFIGS) {
    SCOPED_TRACE(c.name);
    ShearDeck s(c);
    Solver_GK solver(&s.pars, s.grids.get(), s.geo.get());
    Fields fields(&s.pars, s.grids.get());
    ExB_GK exb(&s.pars, s.grids.get(), s.geo.get(), &solver);
    const size_t n = static_cast<size_t>(s.grids->NakyNakxNz);
    const std::vector<float> kperp2_0 = to_host(s.geo->kperp2, n);
    for (int call = 0; call < kShearCalls; ++call) ASSERT_TRUE(exb.flow_shear_shift(&fields, s.shear_dt()));
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    const Grids& g = *s.grids;
    const int nz = g.Nz, nakx = g.Nakx, naky = g.Naky, nyc = g.Nyc;
    const std::vector<float> kperp2 = to_host(s.geo->kperp2, n);
    const std::vector<double> kxstar = to_host(g.kxstar, static_cast<size_t>(g.Nx) * nyc);
    const std::vector<float> gds2 = to_host(s.geo->gds2, nz), gds21 = to_host(s.geo->gds21, nz),
                             gds22 = to_host(s.geo->gds22, nz), bmag = to_host(s.geo->bmag, nz),
                             bmagInv = to_host(s.geo->bmagInv, nz), jac = to_host(s.geo->jacobian, nz);
    std::vector<float> ftwist, deltaKx;
    if (s.pars.nonTwist) {
      ftwist = to_host(s.geo->ftwist, nz);
      deltaKx = to_host(s.geo->deltaKx, static_cast<size_t>(nyc) * nz);
    }
    const double shat = s.pars.shat;

    // kperp2 = |ky grad(alpha) + kx* grad(x)|^2 / B^2 at the current kx* (IMPLEMENTATION.md 3.3)
    for (int iz = 0; iz < nz; ++iz)
      for (int iakx = 0; iakx < nakx; ++iakx)
        for (int iky = 0; iky < naky; ++iky) {
          if (iakx == 0 && iky == 0) continue;
          const size_t i = compact_idx_as<size_t>(iky, iakx, iz, naky, nakx);
          const double ky = g.ky_h[iky];
          const double kxs = kxstar[iky + static_cast<size_t>(nyc) * compact_kx_to_fft_kx(iakx, g.Nx, nakx)];
          double want, scale;
          const double bI2 = static_cast<double>(bmagInv[iz]) * bmagInv[iz];
          if (s.pars.nonTwist) {
            if (iky == 0) {  // geo_shift_ntft leaves ky = 0 to init_kperp2_ntft
              EXPECT_EQ(std::memcmp(&kperp2[i], &kperp2_0[i], sizeof(float)), 0) << "NTFT ky = 0 at " << i;
              continue;
            }
            const double f = ftwist[iz], K = kxs + deltaKx[iky + static_cast<size_t>(nyc) * iz];
            const double t1 = ky * ky * (gds2[iz] - 2.0 * f * gds21[iz] / shat + f * f * gds22[iz] / (shat * shat));
            const double t2 = K * K * gds22[iz] / (shat * shat);
            want = (t1 + t2) * bI2;
            scale = (ky * ky * (std::fabs(gds2[iz]) + std::fabs(2.0 * f * gds21[iz] / shat) +
                                f * f * gds22[iz] / (shat * shat)) + t2) * bI2;
          } else {
            const double kx = kxs / shat;
            want = (ky * ky * gds2[iz] + 2.0 * ky * kx * gds21[iz] + kx * kx * gds22[iz]) * bI2;
            scale = (ky * ky * std::fabs(gds2[iz]) + std::fabs(2.0 * ky * kx * gds21[iz]) + kx * kx * gds22[iz]) * bI2;
          }
          EXPECT_TRUE(close(kperp2[i], want, scale, "kperp2", i));
        }

    // the denominators at that kperp2 (IMPLEMENTATION.md 3.1-3.2)
    const FactorCopy f = copy_factors(solver, g);
    std::vector<double> ref[6], mag[6];
    for (int a = 0; a < 6; ++a) {
      ref[a].assign(f.arrays[a].size(), 0.0);
      mag[a].assign(f.arrays[a].size(), 0.0);
    }
    for (size_t i = 0; i < n; ++i) {
      const int iky = static_cast<int>(i % naky), iakx = static_cast<int>((i / naky) % nakx);
      const int iz = static_cast<int>(i / (static_cast<size_t>(naky) * nakx));
      if (iakx == 0 && iky == 0) continue;
      const double bI2 = static_cast<double>(bmagInv[iz]) * bmagInv[iz];
      for (int is = 0; is < g.Nspecies_glob; ++is) {
        const specie& sp = s.pars.species_h[is];
        const float rho2 = s.pars.long_wavelength_GK ? sp.rho2_long_wavelength_GK : sp.rho2;
        const double b = kperp2[i] * static_cast<double>(rho2);
        double g0 = 0., tail = 0., g01 = 0., g11 = 0.;
        for (int l = 0; l < g.Nl; ++l) {
          const double J = jl(l, b), JB = J + (l > 0 ? jl(l - 1, b) : 0.);
          g0 += J * J; if (l > 0) tail += J * J; g01 += J * JB; g11 += JB * JB;
        }
        const double qphi = sp.nz * sp.zt * (s.pars.long_wavelength_GK ? b : -std::expm1(-b) - tail);
        ref[0][i] += qphi; mag[0][i] += std::fabs(qphi);
        if (s.pars.fbpar > 0.) {
          ref[1][i] += -sp.nz * g01; mag[1][i] += std::fabs(sp.nz * g01);
          const double aphi = sp.nz * s.pars.beta / 2. * bI2 * g01, ab = sp.nt * s.pars.beta / 2. * bI2 * g11;
          ref[3][i] += aphi; mag[3][i] += std::fabs(aphi);
          ref[4][i] += ab; mag[4][i] += std::fabs(ab);
        }
        if (s.pars.fapar > 0.) {
          const double apar = sp.nz * sp.z / sp.mass * s.pars.beta / 2. * g0;
          ref[2][i] += apar; mag[2][i] += std::fabs(apar);
        }
      }
      if (s.pars.fapar > 0.) {
        const double k2 = kperp2[i] * static_cast<double>(bmag[iz]) * bmag[iz];
        ref[2][i] += k2; mag[2][i] += k2;
      }
      if (s.pars.fbpar > 0.) { ref[4][i] += 1.; mag[4][i] += 1.; }
    }
    if (f.present[5]) {  // phiavgdenom[kx] = sum_z J(z) Q(ky=0) / (tau_fac + Q(ky=0))
      for (int iakx = 1; iakx < nakx; ++iakx)
        for (int iz = 0; iz < nz; ++iz) {
          const double q = f.arrays[0][compact_idx_as<size_t>(0, iakx, iz, naky, nakx)];
          ref[5][iakx] += jac[iz] * q / (s.pars.tau_fac + q);
          mag[5][iakx] += std::fabs(jac[iz] * q / (s.pars.tau_fac + q));
        }
    }
    for (int a = 0; a < 6; ++a) {
      const bool want = a == 0 || (a == 2 && s.pars.fapar > 0.) || ((a == 1 || a == 3 || a == 4) && s.pars.fbpar > 0.)
                        || (a == 5 && !s.pars.all_kinetic && s.pars.Boltzmann_opt == BOLTZMANN_ELECTRONS);
      ASSERT_EQ(f.present[a], want)
          << FACTOR_NAMES[a];
      if (!f.present[a]) continue;
      EXPECT_EQ(f.arrays[a][0], 0.f) << FACTOR_NAMES[a] << " at the masked mode";
      int bad = 0;
      for (size_t i = 0; i < f.arrays[a].size() && bad < 5; ++i)
        if (!close(f.arrays[a][i], ref[a][i], mag[a][i], FACTOR_NAMES[a], i)) {
          ADD_FAILURE() << close(f.arrays[a][i], ref[a][i], mag[a][i], FACTOR_NAMES[a], i).message();
          ++bad;
        }
    }
    EXPECT_EQ(cudaGetLastError(), cudaSuccess);
  }
}

void seed_g(MomentsG* G, const Grids& g, int species)
{
  const size_t n = static_cast<size_t>(g.NakyNakxNz) * g.Nmoms;
  std::vector<cuComplex> h(n);
  for (size_t i = 0; i < n; ++i) {
    const float ph = 0.37f * static_cast<float>(i % 9973) + 1.3f * species;
    const float amp = 1.0e-3f * (1.f + 0.5f * std::sin(0.11f * static_cast<float>(i % 7919)));
    h[i] = make_cuComplex(amp * std::cos(ph), amp * std::sin(ph));
  }
  ASSERT_EQ(cudaMemcpy(G->G(), h.data(), sizeof(cuComplex) * n, cudaMemcpyHostToDevice), cudaSuccess);
}

TEST(FS62Fields, FieldsEqualAFreshSolversOnTheSameG) {
  for (const Config& c : CONFIGS) {
    SCOPED_TRACE(c.name);
    ShearDeck s(c);
    const Grids& g = *s.grids;
    Solver_GK stale(&s.pars, s.grids.get(), s.geo.get());  // the base: factors of t = 0
    Solver_GK solver(&s.pars, s.grids.get(), s.geo.get());
    Fields shifted(&s.pars, s.grids.get());
    ExB_GK exb(&s.pars, s.grids.get(), s.geo.get(), &solver);
    for (int call = 0; call < kShearCalls; ++call) ASSERT_TRUE(exb.flow_shear_shift(&shifted, s.shear_dt()));

    std::vector<std::unique_ptr<MomentsG>> moments;
    std::vector<MomentsG*> G;
    for (int is = 0; is < g.Nspecies; ++is) {
      moments.push_back(std::make_unique<MomentsG>(&s.pars, s.grids.get(), is));
      seed_g(moments.back().get(), g, is);
      G.push_back(moments.back().get());
    }
    Solver_GK fresh(&s.pars, s.grids.get(), s.geo.get());
    Fields a(&s.pars, s.grids.get()), b(&s.pars, s.grids.get()), z(&s.pars, s.grids.get());
    solver.fieldSolve(G.data(), &a);
    fresh.fieldSolve(G.data(), &b);
    stale.fieldSolve(G.data(), &z);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    const size_t n = static_cast<size_t>(g.NakyNakxNz);
    const char* names[3] = {"phi", "apar", "bpar"};
    const bool on[3] = {s.pars.fphi > 0., s.pars.fapar > 0., s.pars.fbpar > 0.};
    cuComplex* pa[3] = {a.phi, a.apar, a.bpar};
    cuComplex* pb[3] = {b.phi, b.apar, b.bpar};
    cuComplex* pz[3] = {z.phi, z.apar, z.bpar};
    for (int k = 0; k < 3; ++k) {
      if (!on[k]) continue;
      const std::vector<cuComplex> ha = to_host(pa[k], n), hb = to_host(pb[k], n), hz = to_host(pz[k], n);
      EXPECT_TRUE(same_bits(ha, hb)) << names[k] << " of the shifted solver differs from a fresh solver's";
      double norm = 0.;
      for (const cuComplex& v : hb) norm += static_cast<double>(v.x) * v.x + static_cast<double>(v.y) * v.y;
      EXPECT_GT(norm, 0.) << names[k] << " is zero: the check is empty";
      // the base's error: max |stale - fresh| / max |fresh| over the lowest ky > 0 and over every ky > 0
      double dmax1 = 0., fmax1 = 0., dmax = 0., fmax = 0.;
      for (size_t i = 0; i < n; ++i) {
        const int iky = static_cast<int>(i % g.Naky);
        if (iky == 0) continue;
        const double d = std::hypot(hz[i].x - hb[i].x, hz[i].y - hb[i].y), fv = std::hypot(hb[i].x, hb[i].y);
        dmax = std::max(dmax, d); fmax = std::max(fmax, fv);
        if (iky == 1) { dmax1 = std::max(dmax1, d); fmax1 = std::max(fmax1, fv); }
      }
      ::testing::Test::RecordProperty(std::string("stale_") + names[k] + "_lowest_ky_" + c.name,
                                      std::to_string(dmax1 / fmax1));
      ::testing::Test::RecordProperty(std::string("stale_") + names[k] + "_all_ky_" + c.name,
                                      std::to_string(dmax / fmax));
    }
    EXPECT_EQ(cudaGetLastError(), cudaSuccess);
  }
}

// 5. fieldSolve's density sum (field-sum test): nbar = sum_s sum_l J_l(kperp2 rho2_s) g_s(l, m = 0) n_s Z_s, read from
// the solver's nbar straight after the call (its first packed field), against a double host sum with jl() and the
// deck's rho2_s = T_s m_s / Z_s^2 and n_s Z_s: every unmasked mode within close()'s 1e-5 of the summed term
// magnitudes, and the masked mode zero. Nonlinear, so that both decks take the per-species kernels a nonlinear W7-X
// solve runs (one rank's linear electromagnetic solve sums every species in one fused kernel instead). A dropped
// species, Laguerre term or factor moves most modes by far more than 1e-5.
TEST(FS62Fields, DensitySumEqualsAnIndependentHostSum) {
  const Config configs[] = {{"heavy_electron_es", 2, ION_HEAVY_ELECTRON, ES, ""},
                            {"heavy_electron_em", 2, ION_HEAVY_ELECTRON, EM, ""}};
  const double rho2[2] = {1.0, 1.0}, nz[2] = {1.0, -1.0};  // T m / Z^2 and n Z of ION_HEAVY_ELECTRON
  for (const Config& c : configs) {
    SCOPED_TRACE(c.name);
    ShearDeck s(c, true, 0.0, " dt = 0.05\n fixed_dt = true\n scheme = \"rk4\"\n nstep = 6\n", 4);
    const Grids& g = *s.grids;
    ASSERT_EQ(g.Nspecies, 2);
    ASSERT_EQ(g.Nl, 4);
    ASSERT_EQ(g.m_lo, 0);
    ASSERT_FALSE(s.pars.linear);
    Solver_GK solver(&s.pars, s.grids.get(), s.geo.get());
    std::vector<std::unique_ptr<MomentsG>> moments;
    std::vector<MomentsG*> G;
    for (int is = 0; is < g.Nspecies; ++is) {
      moments.push_back(std::make_unique<MomentsG>(&s.pars, s.grids.get(), is));
      seed_g(moments.back().get(), g, is);
      G.push_back(moments.back().get());
      ASSERT_EQ(G.back()->species->rho2, static_cast<float>(rho2[is]));
      ASSERT_EQ(G.back()->species->nz, static_cast<float>(nz[is]));
    }
    Fields fields(&s.pars, s.grids.get());
    solver.fieldSolve(G.data(), &fields);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    const size_t n = static_cast<size_t>(g.NakyNakxNz);
    const std::vector<cuComplex> nbar = to_host(solver.nbar, n);
    const std::vector<float> kperp2 = to_host(s.geo->kperp2, n);
    std::vector<std::vector<cuComplex>> gh;
    for (MomentsG* m : G) gh.push_back(to_host(m->G(), n * g.Nmoms));
    int bad = 0;
    double worst = 0.;
    for (size_t i = 0; i < n; ++i) {
      if (i % g.Naky == 0 && (i / g.Naky) % g.Nakx == 0) {  // the masked mode, ky = 0 and kx = 0
        EXPECT_TRUE(nbar[i].x == 0.f && nbar[i].y == 0.f) << "masked mode " << i << " is not zero";
        continue;
      }
      double re = 0., im = 0., scale = 0.;
      for (int is = 0; is < g.Nspecies; ++is)
        for (int l = 0; l < g.Nl; ++l) {
          const double w = jl(l, static_cast<double>(kperp2[i]) * rho2[is]) * nz[is];
          const cuComplex v = gh[is][i + n * static_cast<size_t>(l)];  // m = 0: plane l of the first Hermite block
          re += w * v.x;
          im += w * v.y;
          scale += std::fabs(w) * std::hypot(static_cast<double>(v.x), static_cast<double>(v.y));
        }
      worst = std::max(worst, std::max(std::fabs(nbar[i].x - re) / (std::fabs(re) + scale),
                                       std::fabs(nbar[i].y - im) / (std::fabs(im) + scale)));
      const ::testing::AssertionResult r = close(nbar[i].x, re, scale, "nbar.re", i);
      const ::testing::AssertionResult q = close(nbar[i].y, im, scale, "nbar.im", i);
      if (!r || !q) {
        if (bad < 5) ADD_FAILURE() << (!r ? r.message() : q.message());
        ++bad;
      }
    }
    ::testing::Test::RecordProperty(std::string("density_worst_") + c.name, std::to_string(worst));
    ::testing::Test::RecordProperty(std::string("density_outside_") + c.name, bad);
    std::printf("%s: %zu modes, %d outside 1e-5, worst |nbar - host| / (|host| + scale) = %.3g\n", c.name, n, bad,
                worst);
    EXPECT_EQ(bad, 0) << c.name << ": nbar differs from the independent host sum on " << bad << " modes";
    EXPECT_EQ(cudaGetLastError(), cudaSuccess);
  }
}

// The stepper's ExB: ExB_GK's calls, with the refreshed factors checked against a fresh Solver_GK after every
// flow_shear_shift, inside the step
class CheckedExB : public ExB {
 public:
  CheckedExB(ExB_GK& exb, Solver_GK& solver, ShearDeck& s) : exb_(exb), solver_(solver), s_(s) {}
  bool flow_shear_shift(Fields* f, double dt) override {
    const bool shifted = exb_.flow_shear_shift(f, dt);
    EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    Solver_GK fresh(&s_.pars, s_.grids.get(), s_.geo.get());
    EXPECT_TRUE(same_factors(copy_factors(solver_, *s_.grids), copy_factors(fresh, *s_.grids)))
        << "after flow_shear_shift call " << calls;
    ++calls;
    return shifted;
  }
  void flow_shear_g_shift(MomentsG* G) override { exb_.flow_shear_g_shift(G); }
  int calls = 0;

 private:
  ExB_GK& exb_;
  Solver_GK& solver_;
  ShearDeck& s_;
};

// RungeKutta4 (scheme rk4: two flow_shear_shift calls per step, dt/2 each) and RungeKutta3 (one per step) on linear
// runs (dt 0.05 with ions; 0.005 electromagnetic). The deck turns the shear on (g_exb = 1); g_exb is then set, before
// any object reads it, so that a call moves ky_max by 0.6 kx cells of the x0 GX set (dkx = 1/pars.x0)
TEST(FS62Steppers, SteppersLeaveTheFactorsFreshAfterEveryStep) {
  struct Run { const Config* c; const char* scheme; double dt; };
  const Run runs[] = {{&CONFIGS[0], "rk4", 0.05}, {&CONFIGS[0], "rk3", 0.05}, {&CONFIGS[4], "rk4", 0.005},
                      {&CONFIGS[4], "rk3", 0.005}};
  for (const Run& r : runs) {
    SCOPED_TRACE(std::string(r.c->name) + " " + r.scheme);
    const bool rk4 = std::string(r.scheme) == "rk4";
    const double call_dt = rk4 ? 0.5 * r.dt : r.dt;
    ShearDeck s(*r.c, false, 1.0, " dt = " + std::to_string(r.dt) + "\n fixed_dt = true\n scheme = \"" + r.scheme +
                                  "\"\n nstep = 6\n");
    ASSERT_TRUE(s.pars.ExBshear);
    const double dkx = 1. / static_cast<double>(s.pars.x0);  // kxstar_phase_shift's dkx
    s.pars.g_exb = static_cast<float>(0.6 * dkx / (s.grids->ky_max * call_dt));
    Linear_GK linear(&s.pars, s.grids.get(), s.geo.get());
    Solver_GK solver(&s.pars, s.grids.get(), s.geo.get());
    Fields fields(&s.pars, s.grids.get());
    ExB_GK exb_gk(&s.pars, s.grids.get(), s.geo.get(), &solver);
    CheckedExB exb(exb_gk, solver, s);
    std::vector<std::unique_ptr<MomentsG>> moments;
    std::vector<MomentsG*> G;
    for (int is = 0; is < s.grids->Nspecies; ++is) {
      moments.push_back(std::make_unique<MomentsG>(&s.pars, s.grids.get(), is));
      seed_g(moments.back().get(), *s.grids, is);
      G.push_back(moments.back().get());
    }
    solver.fieldSolve(G.data(), &fields);
    std::unique_ptr<Timestepper> stepper;
    Grids* grids = s.grids.get();
    const double dt = s.pars.dt;
    if (rk4) stepper = std::make_unique<RungeKutta4>(&linear, nullptr, &solver, &s.pars, grids, nullptr, &exb, dt);
    else     stepper = std::make_unique<RungeKutta3>(&linear, nullptr, &solver, &s.pars, grids, nullptr, &exb, dt);
    double t = 0.;
    const std::vector<double> kxstar0 = to_host(s.grids->kxstar, static_cast<size_t>(s.grids->Nx) * s.grids->Nyc);
    for (int step = 0; step < 6; ++step) {
      SCOPED_TRACE("step " + std::to_string(step));
      ASSERT_TRUE(stepper->advance(&t, G.data(), &fields));
      ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
      Solver_GK fresh(&s.pars, s.grids.get(), s.geo.get());
      EXPECT_TRUE(same_factors(copy_factors(solver, *s.grids), copy_factors(fresh, *s.grids)));
    }
    // the shear of the six steps: kxstar of the ky_max row moved by ky_max g_exb t, crossings undone by +- dkx
    const std::vector<double> kxstar = to_host(s.grids->kxstar, static_cast<size_t>(s.grids->Nx) * s.grids->Nyc);
    const size_t i = (s.grids->Naky - 1) + static_cast<size_t>(s.grids->Nyc) * 1;
    const double moved = kxstar0[i] - kxstar[i];
    const double want = static_cast<double>(s.grids->ky_max) * static_cast<double>(s.pars.g_exb) * t;
    EXPECT_NEAR(std::remainder(moved - want, dkx), 0., 1e-9) << "kxstar moved " << moved << ", want " << want;
    EXPECT_GT(want, 2.5 * dkx) << "fewer than 2.5 cells of shear";
    EXPECT_EQ(exb.calls, rk4 ? 12 : 6) << "flow_shear_shift calls in six steps";
    EXPECT_EQ(cudaGetLastError(), cudaSuccess);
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
