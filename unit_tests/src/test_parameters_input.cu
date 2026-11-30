// Input contracts of Parameters, read through get_nml_vars from a deck as in a run. Host code only: it runs without
// a GPU (the CUDA calls in Parameters just return an error there).
//   JtwistSign (patch 17): Parameters::set_jtwist_x0 with the generalized twist-and-shift factor
//     F = shat (gds21/gds22 at the left end - gds21/gds22 at the right end) and its sign rule:
//       no jtwist, no x0:  jtwist = round(F), or sign(F) when that rounds to 0; x0 = y0 |jtwist| / |F|
//       jtwist, no x0:     the input magnitude with the sign of F; x0 = y0 |jtwist| / |F|
//       x0 given:          jtwist = round(F x0 / y0), or sign(F) when that rounds to 0; x0 = y0 |jtwist| / |F|
//     Tolerance on x0: 1e-6 relative, as F is formed in double from float end values and stored as float.
//   InputRejects: an invalid input stops the run with exit status 1 and a one-line message on rank 0 instead of
//     running with a default (patch 22: scheme, init_field, stir_field, a missing [species] table; patch 21: a value
//     of the wrong TOML type, a missing required key; KER-03: a negative i_share). RBzetaOnlyInASlab (review round 4,
//     C4 and R1): RBzeta is accepted in a slab, also the legacy [Geometry] slab = true with geo_option "s-alpha" or
//     "const-curv" (which init_geo runs in S_alpha_geo as a slab and then asks for RBzeta when g_exb != 0), and
//     rejected outside a slab: s-alpha without slab = true, and slab = true with a geometry that is not S_alpha_geo
//     ("miller", "eik"), where RBzeta would be ignored.
//   TrinityFlowShear (patch 11b): ExBshear defaults to g_exb != 0. Unless [Physics] sets ExBshear, set_from_trinity
//     re-derives it from Trinity's g_exb, and ExBshear_phase from the input's value, so that Trinity's flow shear
//     never drives the parallel-velocity-gradient term without the ExB shearing. EveryInputCombination: the rule
//     (ExBshear = the input's value, else g_exb != 0; ExBshear_phase = ExBshear && the input's value, default true)
//     after get_nml_vars and after set_from_trinity, for every ExBshear and ExBshear_phase (unset, true, false) and
//     input and Trinity g_exb (0, 0.1).
//   FieldsAparExtGate (perf item M5): Fields::needs_apar_ext is false on electrostatic and 2-species kinetic
//     electromagnetic GK decks, and true when any [KREHM] flag that allocates or reads apar_ext (krehm, harris_sheet,
//     periodic_equilibrium, island_coalesce, gaussian_tube, random_gaussian) is enabled; Fields::needs_realspace_apar_ext
//     is true iff one of the four real-space equilibrium flags is enabled.
//   BgradOptionInput: [Geometry] bgrad_option defaults to "spectral" (BgradOption::spectral, matching stock GX),
//     accepts "analytic" (BgradOption::analytic), and rejects unknown values or wrong TOML types with exit status 1.
#include <unistd.h>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>
#include "gtest/gtest.h"
#include "fields.h"
#include "parameters.h"
#include "trinity_interface.h"

namespace {

const std::string SPECIES = "[species]\n z = [1.0]\n mass = [1.0]\n dens = [1.0]\n temp = [1.0]\n tprim = [2.0]\n"
  " fprim = [0.8]\n vnewk = [0.0]\n type = [\"ion\"]\n";

// A linked s-alpha deck with y0 = 10, one kinetic ion species and Boltzmann electrons; each argument is appended to
// its section (species replaces the [species] table).
std::string deck(const std::string& domain = "", const std::string& time = "", const std::string& init = "",
                 const std::string& forcing = "", const std::string& species = SPECIES,
                 const std::string& physics = "", const std::string& geometry = "")
{
  return "[Dimensions]\n ntheta = 16\n nperiod = 1\n ny = 16\n nx = 16\n nhermite = 4\n nlaguerre = 2\n nspecies = 1\n"
    "[Domain]\n y0 = 10.0\n boundary = \"linked\"\n" + domain +
    "[Time]\n dt = 0.05\n nstep = 10\n" + time +
    "[Initialization]\n" + init +
    "[Forcing]\n" + forcing +
    "[Geometry]\n geo_option = \"s-alpha\"\n" + geometry + species +
    "[Boltzmann]\n add_Boltzmann_species = true\n"
    "[Physics]\n" + physics;
}

// The deck with geo_option = "s-alpha" replaced by geo_option = option.
std::string with_geo_option(std::string text, const std::string& option) {
  const std::string s_alpha = "geo_option = \"s-alpha\"";
  return text.replace(text.find(s_alpha), s_alpha.size(), "geo_option = \"" + option + "\"");
}

// The deck written to <new temporary directory>/deck.in, removed with this object.
class DeckFile {
public:
  explicit DeckFile(const std::string& text) {
    std::string dir_template = (std::filesystem::temp_directory_path() / "gx_test_input_XXXXXX").string();
    dir_ = mkdtemp(dir_template.data());
    stem_ = (dir_ / "deck").string();
    std::ofstream(stem_ + ".in") << text;
  }
  ~DeckFile() { std::filesystem::remove_all(dir_); }
  char* name() { return stem_.data(); }
private:
  std::filesystem::path dir_;
  std::string stem_;
};

struct Twist { int jtwist; float x0; };

Twist twist(const std::string& domain_extra, float shat,
            float g21_left, float g22_left, float g21_right, float g22_right)
{
  DeckFile file(deck(domain_extra));
  Parameters pars(0, 1, MPI_COMM_WORLD);
  pars.get_nml_vars(file.name());
  pars.set_jtwist_x0(&shat, g21_left, g22_left, g21_right, g22_right);
  return {pars.jtwist, pars.x0};
}

void expect_x0(float x0, double expected) { EXPECT_NEAR(x0/expected, 1., 1e-6) << "x0 = " << x0; }

// Run in the death-test child: reads the deck, with stdout (where GX prints input errors) joined to stderr, which
// the matcher reads; exit status 0 if the deck is accepted.
void read_deck(char* name) {
  dup2(STDERR_FILENO, STDOUT_FILENO);
  Parameters pars(0, 1, MPI_COMM_WORLD);
  pars.get_nml_vars(name);
  std::exit(0);
}

// The deck must stop the run with exit status 1 and a message matching the regex.
void expect_reject(const std::string& text, const std::string& message) {
  DeckFile file(text);
  EXPECT_EXIT(read_deck(file.name()), ::testing::ExitedWithCode(1), message);
}

struct ExB { bool shear; bool phase; };
struct ExBReads { ExB input; ExB trinity; };

// ExBshear and ExBshear_phase after get_nml_vars reads [Physics] physics, and after set_from_trinity, as
// gx_get_fluxes_ calls it, sets Trinity's g_exb. Trinity's species are its electrons (index 0, dropped for Boltzmann
// electrons) and the deck's ion.
ExBReads exb_reads(const std::string& physics, double trinity_g_exb)
{
  DeckFile file(deck("", "", "", "", SPECIES, physics));
  Parameters pars(0, 1, MPI_COMM_WORLD);
  pars.get_nml_vars(file.name());
  const ExB input = {pars.ExBshear, pars.ExBshear_phase};
  trin_parameters_struct tpars {};
  tpars.nstep = pars.nstep;
  tpars.navg = pars.navg;
  tpars.rhoc = 0.5;
  tpars.g_exb = trinity_g_exb;
  tpars.ntspec = 2;
  for (int s = 0; s < 2; s++) {
    tpars.z[s] = (s == 0) ? -1. : 1.;
    tpars.mass[s] = (s == 0) ? 2.7e-4 : 1.;
    tpars.dens[s] = tpars.temp[s] = 1.;
  }
  set_from_trinity(&pars, &tpars);
  return {input, {pars.ExBshear, pars.ExBshear_phase}};
}

ExB exb_after_trinity(const std::string& physics, double trinity_g_exb) {
  return exb_reads(physics, trinity_g_exb).trinity;
}

void expect_exb(const ExB& got, bool shear, bool phase) {
  EXPECT_EQ(got.shear, shear) << "ExBshear";
  EXPECT_EQ(got.phase, phase) << "ExBshear_phase";
}

}  // namespace

// F = 0.8 (1.6875 + 1.6875) = 2.7 with ends of opposite value, and -2.7 for shat < 0.
TEST(JtwistSign, FromGeometryBothSignsOfShat) {
  Twist t = twist("", 0.8f, 1.6875f, 1.f, -1.6875f, 1.f);
  EXPECT_EQ(t.jtwist, 3);
  expect_x0(t.x0, 10.*3/2.7);
  t = twist("", -0.8f, 1.6875f, 1.f, -1.6875f, 1.f);
  EXPECT_EQ(t.jtwist, -3);
  expect_x0(t.x0, 10.*3/2.7);
}

// Negative gds22 at both ends flips the ratios: F = 0.8 (-1.6875 - 1.6875) = -2.7.
TEST(JtwistSign, FromGeometryNegativeGds22) {
  const Twist t = twist("", 0.8f, 1.6875f, -1.f, -1.6875f, -1.f);
  EXPECT_EQ(t.jtwist, -3);
  expect_x0(t.x0, 10.*3/2.7);
}

// Ends that are not opposite: F = 1 (2.0 - (-0.4)) = 2.4, jtwist 2. Stock's 2 shat gds21/gds22(left) gives 4.
TEST(JtwistSign, GeneralizedShiftAsymmetricEnds) {
  const Twist t = twist("", 1.f, 2.f, 1.f, -0.4f, 1.f);
  EXPECT_EQ(t.jtwist, 2);
  expect_x0(t.x0, 10.*2/2.4);
}

// |F| = 0.2 rounds to 0: jtwist = sign(F) = +1 or -1, x0 = y0/|F| = 50.
TEST(JtwistSign, SmallTwistTakesSignOfF) {
  Twist t = twist("", 1.f, 0.1f, 1.f, -0.1f, 1.f);
  EXPECT_EQ(t.jtwist, 1);
  expect_x0(t.x0, 50.);
  t = twist("", -1.f, 0.1f, 1.f, -0.1f, 1.f);
  EXPECT_EQ(t.jtwist, -1);
  expect_x0(t.x0, 50.);
}

// An input jtwist keeps its magnitude and takes the sign of F, whichever sign the user wrote.
TEST(JtwistSign, InputJtwistTakesSignOfF) {
  Twist t = twist(" jtwist = 2\n", -0.8f, 1.6875f, 1.f, -1.6875f, 1.f);
  EXPECT_EQ(t.jtwist, -2);
  expect_x0(t.x0, 10.*2/2.7);
  t = twist(" jtwist = -2\n", 0.8f, 1.6875f, 1.f, -1.6875f, 1.f);
  EXPECT_EQ(t.jtwist, 2);
  expect_x0(t.x0, 10.*2/2.7);
}

// An input x0: jtwist = round(F x0/y0) = round(-5.4) = -5; with |F x0/y0| < 0.5 it is sign(F).
TEST(JtwistSign, InputX0) {
  Twist t = twist(" x0 = 20.0\n", -0.8f, 1.6875f, 1.f, -1.6875f, 1.f);
  EXPECT_EQ(t.jtwist, -5);
  expect_x0(t.x0, 10.*5/2.7);
  t = twist(" x0 = 20.0\n", -1.f, 0.1f, 1.f, -0.1f, 1.f);
  EXPECT_EQ(t.jtwist, -1);
  expect_x0(t.x0, 50.);
}

// The base deck is valid, so each reject below is caused by its one change.
TEST(InputRejects, BaseDeckIsAccepted) {
  DeckFile file(deck());
  EXPECT_EXIT(read_deck(file.name()), ::testing::ExitedWithCode(0), "");
}

TEST(InputRejects, UnknownScheme) {
  expect_reject(deck("", " scheme = \"rk5\"\n"),
                "Error: scheme = \"rk5\" is invalid");
  expect_reject(deck("", " scheme = \"rk3_2s\"\n"),
                "Error: scheme = \"rk3_2s\" is invalid");
  expect_reject(deck("", " scheme = \"rk4_2s\"\n"),
                "Error: scheme = \"rk4_2s\" is invalid");
}

TEST(EigensolverInput, ValidAndRejectedConfigurations) {
  // Valid opt-in linear eigensolver deck with defaults and explicit [Eigensolver] values.
  {
    DeckFile file(deck("", " scheme = \"eigensolver\"\n"));
    Parameters pars(0, 1, MPI_COMM_WORLD);
    pars.get_nml_vars(file.name());
    EXPECT_EQ(pars.scheme_opt, Tmethod::eigensolver);
    EXPECT_FLOAT_EQ(pars.eig_tol, 1.0e-5f);
    EXPECT_FLOAT_EQ(pars.eig_tau, 0.0f);
    EXPECT_EQ(pars.eig_krylov_dim, 0);
    EXPECT_EQ(pars.eig_max_restarts, 20);
    EXPECT_EQ(pars.eig_nev, 1);
  }
  {
    DeckFile file(deck("", " scheme = \"eigensolver\"\n[Eigensolver]\n tol = 2.0e-5\n tau = 0.25\n"
                           " krylov_dim = 24\n keep_dim = 8\n max_restarts = 15\n nev = 1\n"
                           " allow_partial_restart = true\n"));
    Parameters pars(0, 1, MPI_COMM_WORLD);
    pars.get_nml_vars(file.name());
    EXPECT_EQ(pars.scheme_opt, Tmethod::eigensolver);
    EXPECT_FLOAT_EQ(pars.eig_tol, 2.0e-5f);
    EXPECT_FLOAT_EQ(pars.eig_tau, 0.25f);
    EXPECT_EQ(pars.eig_krylov_dim, 24);
    EXPECT_EQ(pars.eig_keep_dim, 8);
    EXPECT_EQ(pars.eig_max_restarts, 15);
    EXPECT_EQ(pars.eig_nev, 1);
    EXPECT_TRUE(pars.eig_allow_partial_restart);
  }

  // Unsupported physics / invalid eigensolver options must fail loudly with exit(1).
  expect_reject(deck("", " scheme = \"eigensolver\"\n", "", "", SPECIES, " nonlinear_mode = true\n"),
                "Error: scheme = \"eigensolver\" requires a linear simulation");
  expect_reject(deck("", " scheme = \"eigensolver\"\n", "", "", SPECIES, " g_exb = 0.1\n"),
                "Error: scheme = \"eigensolver\" does not support ExBshear = true");
  expect_reject(deck("", " scheme = \"eigensolver\"\n", "", " forcing_init = true\n"),
                "Error: scheme = \"eigensolver\" does not support forcing_init = true");
  expect_reject(deck("", " scheme = \"eigensolver\"\n", "", "", SPECIES, "[Dissipation]\n HB_hyper = true\n"),
                "Error: scheme = \"eigensolver\" does not support HB_hyper = true");
  expect_reject(deck("", " scheme = \"eigensolver\"\n", "", "", SPECIES, "[Expert]\n source = \"phiext_full\"\n"),
                "Error: scheme = \"eigensolver\" does not support external field sources");
  expect_reject(deck("", " scheme = \"eigensolver\"\n", "", "", SPECIES, "[KREHM]\n krehm = true\n"),
                "Error: scheme = \"eigensolver\" supports gyrokinetic");
  expect_reject(deck("", " scheme = \"eigensolver\"\n[Eigensolver]\n tol = 0.0\n"),
                "Error: \\[Eigensolver\\] tol = 0 is invalid");
  expect_reject(deck("", " scheme = \"eigensolver\"\n[Eigensolver]\n tau = -0.5\n"),
                "Error: \\[Eigensolver\\] tau = -0.5 is invalid");
  expect_reject(deck("", " scheme = \"eigensolver\"\n[Eigensolver]\n krylov_dim = 1\n"),
                "Error: \\[Eigensolver\\] krylov_dim = 1 is invalid");
  expect_reject(deck("", " scheme = \"eigensolver\"\n[Eigensolver]\n krylov_dim = 200\n"),
                "Error: \\[Eigensolver\\] krylov_dim = 200 exceeds maximum");
  expect_reject(deck("", " scheme = \"eigensolver\"\n[Eigensolver]\n max_restarts = 0\n"),
                "Error: \\[Eigensolver\\] max_restarts = 0 is invalid");
  expect_reject(deck("", " scheme = \"eigensolver\"\n[Eigensolver]\n nev = 2\n"),
                "Error: \\[Eigensolver\\] nev = 2 is not supported");
  expect_reject(deck("", " scheme = \"eigensolver\"\n[Eigensolver]\n nev = 0\n"),
                "Error: \\[Eigensolver\\] nev = 0 is not supported");
  {
    std::string zero_dt_deck = deck("", " scheme = \"eigensolver\"\n fixed_dt = true\n");
    const std::size_t pos = zero_dt_deck.find(" dt = 0.05\n");
    ASSERT_NE(pos, std::string::npos);
    zero_dt_deck.replace(pos, std::string(" dt = 0.05\n").size(), " dt = 0.0\n");
    expect_reject(zero_dt_deck,
                  "Error: scheme = \"eigensolver\" with fixed_dt = true requires finite dt > 0");
  }
  {
    std::string ovf_deck = deck("", " scheme = \"eigensolver\"\n fixed_dt = true\n[Eigensolver]\n tau = 4194304.0\n");
    const std::size_t pos = ovf_deck.find(" dt = 0.05\n");
    ASSERT_NE(pos, std::string::npos);
    ovf_deck.replace(pos, std::string(" dt = 0.05\n").size(), " dt = 0.0009765625\n");
    expect_reject(ovf_deck,
                  "Error: \\[Eigensolver\\] tau / dt = .* exceeds valid 32-bit substep range");
  }
}

TEST(InputRejects, UnknownInitField) {
  expect_reject(deck("", "", " init_field = \"dens\"\n"),
                "Error: init_field = \"dens\" is invalid");
}

TEST(InputRejects, UnknownStirField) {
  expect_reject(deck("", "", "", " stir_field = \"phi\"\n"),
                "Error: stir_field = \"phi\" is invalid");
}

TEST(InputRejects, UnknownBgradOption) {
  expect_reject(deck("", "", "", "", SPECIES, "", " bgrad_option = \"spline\"\n"),
                "Error: bgrad_option = \"spline\" is invalid; use spectral or analytic\\.");
}

TEST(InputRejects, BgradOptionWrongTomlType) {
  expect_reject(deck("", "", "", "", SPECIES, "", " bgrad_option = true\n"),
                "input parameter \\[Geometry\\] bgrad_option must be a string, but the input file gives the boolean true");
}

TEST(BgradOptionInput, DefaultAndValidValues) {
  {
    DeckFile file(deck());
    Parameters pars(0, 1, MPI_COMM_WORLD);
    pars.get_nml_vars(file.name());
    EXPECT_EQ(pars.bgrad_option, "spectral");
    EXPECT_EQ(pars.bgrad_opt, BgradOption::spectral);
  }
  {
    DeckFile file(deck("", "", "", "", SPECIES, "", " bgrad_option = \"spectral\"\n"));
    Parameters pars(0, 1, MPI_COMM_WORLD);
    pars.get_nml_vars(file.name());
    EXPECT_EQ(pars.bgrad_option, "spectral");
    EXPECT_EQ(pars.bgrad_opt, BgradOption::spectral);
  }
  {
    DeckFile file(deck("", "", "", "", SPECIES, "", " bgrad_option = \"analytic\"\n"));
    Parameters pars(0, 1, MPI_COMM_WORLD);
    pars.get_nml_vars(file.name());
    EXPECT_EQ(pars.bgrad_option, "analytic");
    EXPECT_EQ(pars.bgrad_opt, BgradOption::analytic);
  }
}

TEST(InputRejects, MissingSpeciesTable) {
  expect_reject(deck("", "", "", "", ""),
                "Error: the input has no \\[species\\] table");
}

TEST(InputRejects, WrongTomlType) {
  expect_reject(deck("", " t_max = \"200\"\n"),
                "input parameter \\[Time\\] t_max must be a real number, but the input file gives the string \"200\"");
}

TEST(InputRejects, NegativeIshare) {
  expect_reject(deck("", "", "", "", SPECIES, "[Expert]\n i_share = -1\n"),
                "Error: i_share = -1 is invalid; it must be 0 \\(chosen automatically\\) or a positive integer");
}

TEST(InputRejects, RBzetaOnlyInASlab) {
  const std::string legacy_slab = deck("", "", "", "", SPECIES, " g_exb = 0.1\n", " slab = true\n RBzeta = 0.0\n");
  const std::string not_slab = "ERROR: R B_zeta has been set explicitly, but this is only legal in a slab";
  for (const std::string& option : {"s-alpha", "const-curv"}) {
    DeckFile accepted(with_geo_option(legacy_slab, option));
    EXPECT_EXIT(read_deck(accepted.name()), ::testing::ExitedWithCode(0), "") << "geo_option " << option;
  }
  expect_reject(deck("", "", "", "", SPECIES, " g_exb = 0.1\n", " RBzeta = 0.0\n"), not_slab);
  expect_reject(with_geo_option(legacy_slab, "miller"), not_slab);
  expect_reject(with_geo_option(legacy_slab, "eik"), not_slab);
}

TEST(InputRejects, MissingRequiredKey) {
  const std::string species_without_type = SPECIES.substr(0, SPECIES.find(" type"));
  expect_reject(deck("", "", "", "", species_without_type),
                "input parameter \\[species\\] type is required, but the input file does not give it");
}

// The input leaves ExBshear unset: it follows Trinity's g_exb, and ExBshear_phase keeps the input's value.
TEST(TrinityFlowShear, DefaultFollowsTrinityGexb) {
  expect_exb(exb_after_trinity("", 0.1), true, true);
  expect_exb(exb_after_trinity(" ExBshear_phase = false\n", 0.1), true, false);
  expect_exb(exb_after_trinity(" g_exb = 0.1\n", 0.0), false, false);
}

// An ExBshear given in the input is kept, whatever g_exb Trinity sets.
TEST(TrinityFlowShear, InputExBshearIsKept) {
  expect_exb(exb_after_trinity(" ExBshear = false\n", 0.1), false, false);
  expect_exb(exb_after_trinity(" g_exb = 0.1\n ExBshear = true\n", 0.0), true, true);
}

// Every combination of the inputs against the rule, after the input read and after Trinity sets its g_exb.
TEST(TrinityFlowShear, EveryInputCombination) {
  const char* given[] = {nullptr, "true", "false"};
  for (const char* shear : given) {
    for (const char* phase : given) {
      for (const double input_g_exb : {0.0, 0.1}) {
        for (const double trinity_g_exb : {0.0, 0.1}) {
          std::string physics = " g_exb = " + std::to_string(input_g_exb) + "\n";
          if (shear) physics += std::string(" ExBshear = ") + shear + "\n";
          if (phase) physics += std::string(" ExBshear_phase = ") + phase + "\n";
          const bool phase_input = !phase || std::string(phase) == "true";
          const bool shear_input = shear ? std::string(shear) == "true" : input_g_exb != 0.0;
          const bool shear_trinity = shear ? std::string(shear) == "true" : trinity_g_exb != 0.0;
          SCOPED_TRACE("[Physics]\n" + physics + "Trinity g_exb = " + std::to_string(trinity_g_exb));
          const ExBReads got = exb_reads(physics, trinity_g_exb);
          expect_exb(got.input, shear_input, shear_input && phase_input);
          expect_exb(got.trinity, shear_trinity, shear_trinity && phase_input);
        }
      }
    }
  }
}

TEST(FieldsAparExtGate, OnlyKrehmAndEquilibriumDecksNeedAparExt) {
  {
    DeckFile es_gk(deck());
    Parameters pars(0, 1, MPI_COMM_WORLD);
    pars.get_nml_vars(es_gk.name());
    EXPECT_FALSE(Fields::needs_apar_ext(&pars)) << "electrostatic GK deck must not request apar_ext";
    EXPECT_FALSE(Fields::needs_realspace_apar_ext(&pars)) << "electrostatic GK deck must not request realspace apar_ext";
  }
  {
    // Two kinetic species with add_Boltzmann_species = false so Parameters::get_nml_vars preserves nonzero beta/fapar/fbpar.
    const std::string two_species_em =
        "[Dimensions]\n ntheta = 16\n nperiod = 1\n ny = 16\n nx = 16\n nhermite = 4\n nlaguerre = 2\n nspecies = 2\n"
        "[Domain]\n y0 = 10.0\n boundary = \"linked\"\n"
        "[Time]\n dt = 0.05\n nstep = 10\n"
        "[Initialization]\n"
        "[Forcing]\n"
        "[Geometry]\n geo_option = \"s-alpha\"\n"
        "[species]\n z = [1.0, -1.0]\n mass = [1.0, 2.7e-4]\n dens = [1.0, 1.0]\n temp = [1.0, 1.0]\n"
        " tprim = [2.0, 2.0]\n fprim = [0.8, 0.8]\n vnewk = [0.0, 0.0]\n type = [\"ion\", \"electron\"]\n"
        "[Boltzmann]\n add_Boltzmann_species = false\n"
        "[Physics]\n beta = 0.01\n fapar = 1.0\n fbpar = 1.0\n";
    DeckFile em_gk(two_species_em);
    Parameters pars(0, 1, MPI_COMM_WORLD);
    pars.get_nml_vars(em_gk.name());
    ASSERT_GT(pars.beta, 0.0) << "precondition: 2-species kinetic EM deck must retain beta > 0";
    ASSERT_GT(pars.fapar, 0.0) << "precondition: 2-species kinetic EM deck must retain fapar > 0";
    ASSERT_GT(pars.fbpar, 0.0) << "precondition: 2-species kinetic EM deck must retain fbpar > 0";
    EXPECT_FALSE(Fields::needs_apar_ext(&pars)) << "electromagnetic GK deck must not request apar_ext";
    EXPECT_FALSE(Fields::needs_realspace_apar_ext(&pars)) << "electromagnetic GK deck must not request realspace apar_ext";
  }
  struct KrehmFlagExpectation {
    const char* flag;
    bool expects_realspace;
  };
  const KrehmFlagExpectation cases[] = {
      {"krehm", false},
      {"harris_sheet", true},
      {"periodic_equilibrium", true},
      {"island_coalesce", true},
      {"gaussian_tube", true},
      {"random_gaussian", false},
  };
  for (const KrehmFlagExpectation& c : cases) {
    SCOPED_TRACE(c.flag);
    DeckFile krehm_deck(deck() + "\n[KREHM]\n " + c.flag + " = true\n");
    Parameters pars(0, 1, MPI_COMM_WORLD);
    pars.get_nml_vars(krehm_deck.name());
    EXPECT_TRUE(Fields::needs_apar_ext(&pars)) << "[KREHM] " << c.flag << " = true must request apar_ext";
    EXPECT_EQ(Fields::needs_realspace_apar_ext(&pars), c.expects_realspace)
        << "[KREHM] " << c.flag << " realspace predicate mismatch";
  }
}
