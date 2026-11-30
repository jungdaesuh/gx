// CPU-only unit test of FusedNL::supported (include/nl_fused.h) under M1's compact (Naky, Nakx, Nz) spectral storage.
// Neither MomentsG nor GradPerp stores or reads dealias-masked (kx, ky) modes: MomentsG::initialConditions and the
// forcing constructors (KzForcing, KzForcingImpulse, genForcing, HeliInjForcing) refuse masked and out-of-range
// modes at setup, so FusedNL and GradPerp share identical direct-write semantics. Host code only: supported() makes no
// CUDA call, and Parameters::get_nml_vars parses the decks as in a run.
//   HarnessDecks: the grids of the seven harness gate decks (cyc, cyc_exb, cyc_exb_rk4, cyc_exb_sspx3, cyc_exb_neg,
//     cyc_ntft: 192 x 64, Nl 4, electrostatic; w7x: 96 x 96, Nl 4, A_par) are supported, while unsupported (Nx, Ny, Nl)
//     shapes and static-shared-memory overflows return false.
//   CodexReproducer, ForcingIndex, HeliInj, InitSingle: decks with active, dealias-masked, and out-of-range
//     init_single, forcing_index, and forcing_k2max parse cleanly via Parameters and keep FusedNL::supported(g) == true
//     on supported (Nx, Ny, Nl) grids, while unsupported (Nx, Ny, Nl) shapes remain false.
//   StaleLowerGhostFs36: stale_lower_ghost's cases (MPI exchange, one Hermite moment per rank, m_ghost 2: FS-36's
//     configuration; FS-36 is fixed in perf patch 52 and the refusal kept as conservative scope) and supported()
//     refusing A_par, and only A_par, there (C3 round 2).
//   AparWithoutMoments: supported() refuses A_par with nm <= 0 (ky_fused_em_kernel reads moment 0 unconditionally).
#include <unistd.h>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>
#include "gtest/gtest.h"
#include "parameters.h"
#include "nl_fused.h"

namespace {

FusedNL::Geometry grid(int nx, int ny, int nz, int nl, int nm, bool apar)
{
  FusedNL::Geometry g{};
  g.nx = nx;  g.ny = ny;  g.nz = nz;  g.nl = nl;  g.nm = nm;  g.apar = apar;
  return g;
}

struct ParsedDeck {
  FusedNL::Geometry g;
  bool init_single = false;
  int ikx_single = 0;
  int iky_single = 0;
  bool forcing_init = false;
  std::string forcing_type;
  int forcing_index = 0;
  int forcing_k2max = 0;
};

std::string deck(int nx, int ny, int nl, bool apar, const std::string& expert, const std::string& forcing)
{
  return "[Dimensions]\n ntheta = 16\n nperiod = 1\n ny = " + std::to_string(ny)
    + "\n nx = " + std::to_string(nx)
    + "\n nhermite = 4\n nlaguerre = " + std::to_string(nl) + "\n nspecies = 1\n"
    "[Domain]\n y0 = 10.0\n boundary = \"linked\"\n"
    "[Time]\n dt = 0.05\n nstep = 10\n scheme = \"rk3\"\n"
    "[Expert]\n" + expert +
    "[Forcing]\n" + forcing +
    "[Geometry]\n geo_option = \"s-alpha\"\n"
    "[species]\n z = [1.0]\n mass = [1.0]\n dens = [1.0]\n temp = [1.0]\n tprim = [2.0]\n"
    " fprim = [0.8]\n vnewk = [0.0]\n type = [\"ion\"]\n"
    "[Boltzmann]\n add_Boltzmann_species = true\n"
    "[Physics]\n nonlinear_mode = true\n fapar = " + std::string(apar ? "1.0" : "0.0") + "\n";
}

ParsedDeck from_deck(const std::string& expert, const std::string& forcing,
                     int nx = 32, int ny = 32, int nl = 4, bool apar = false)
{
  std::string dir_template = (std::filesystem::temp_directory_path() / "gx_test_nl_fused_XXXXXX").string();
  const std::filesystem::path dir = mkdtemp(dir_template.data());
  std::string stem = (dir / "deck").string();
  std::ofstream(stem + ".in") << deck(nx, ny, nl, apar, expert, forcing);
  ParsedDeck out{};
  {
    Parameters pars(0, 1, MPI_COMM_WORLD);
    pars.get_nml_vars(stem.data());
    Grids grids{};
    grids.Nx = pars.nx_in;
    grids.Ny = pars.ny_in;
    grids.Nz = pars.nz_in;
    grids.Nl = pars.nl_in;
    grids.Nm = pars.nm_in;
    grids.Nm_glob = pars.nm_in;
    grids.m_lo = 0;
    grids.nprocs = 1;
    grids.nprocs_m = 1;
    grids.nprocs_s = 1;
    grids.m_ghost = 2;
    out.g = FusedNL::geometry(&pars, &grids);
    EXPECT_EQ(FusedNL::supported(&pars, &grids), FusedNL::supported(out.g));
    out.init_single = pars.init_single;
    out.ikx_single = pars.ikx_single;
    out.iky_single = pars.iky_single;
    out.forcing_init = pars.forcing_init;
    out.forcing_type = pars.forcing_type;
    out.forcing_index = pars.forcing_index;
    out.forcing_k2max = pars.forcing_k2max;
  }
  std::filesystem::remove_all(dir);
  return out;
}

}  // namespace

TEST(FusedNLSupported, HarnessDecks)
{
  const FusedNL::Geometry cyc = grid(192, 64, 24, 4, 8, false), w7x = grid(96, 96, 48, 4, 16, true);
  EXPECT_TRUE(FusedNL::supported(cyc));
  EXPECT_TRUE(FusedNL::supported(w7x));
  // Unsupported Nx, Ny, Nl, and static-shared-memory shapes remain false.
  EXPECT_FALSE(FusedNL::supported(grid(40, 64, 24, 4, 8, false)));
  EXPECT_FALSE(FusedNL::supported(grid(192, 40, 24, 4, 8, false)));
  EXPECT_FALSE(FusedNL::supported(grid(192, 64, 24, 3, 8, false)));
  EXPECT_FALSE(FusedNL::supported(grid(192, 64, 24, 10, 8, false)));
  EXPECT_TRUE(FusedNL::supported(grid(256, 256, 16, 4, 4, false)));
  EXPECT_FALSE(FusedNL::supported(grid(256, 256, 16, 8, 4, true)));
}

TEST(FusedNLSupported, CodexReproducer)
{
  const std::string density = " forcing_init = true\n stir_field = \"density\"\n";
  const ParsedDeck masked = from_deck("", density + " forcing_index = 188\n");
  EXPECT_TRUE(masked.forcing_init);
  EXPECT_EQ(masked.forcing_index, 188);
  EXPECT_TRUE(FusedNL::supported(masked.g));
  EXPECT_TRUE(FusedNL::supported(from_deck("", density + " forcing_index = 1\n").g));
  EXPECT_TRUE(FusedNL::supported(from_deck("", " forcing_index = 188\n").g));
  EXPECT_TRUE(FusedNL::supported(from_deck("", density + " forcing_type = \"KzImpulse\"\n forcing_index = 188\n").g));
  EXPECT_TRUE(FusedNL::supported(from_deck("", density + " forcing_type = \"general\"\n forcing_index = 188\n").g));
  EXPECT_TRUE(FusedNL::supported(from_deck("", density + " forcing_type = \"none\"\n forcing_index = 188\n").g));
  const ParsedDeck heli = from_deck("", density + " forcing_type = \"HeliInj\"\n forcing_k2max = 11\n");
  EXPECT_EQ(heli.forcing_type, "HeliInj");
  EXPECT_EQ(heli.forcing_k2max, 11);
  EXPECT_TRUE(FusedNL::supported(heli.g));
  EXPECT_TRUE(FusedNL::supported(from_deck("", density + " forcing_type = \"HeliInj\"\n forcing_k2max = 10\n").g));
  EXPECT_TRUE(FusedNL::supported(from_deck(" init_single = true\n ikx_single = 0\n iky_single = 11\n", "").g));
  EXPECT_TRUE(FusedNL::supported(from_deck(" init_single = true\n ikx_single = 0\n iky_single = 10\n", "").g));
  // Unsupported (Nx, Ny, Nl) shapes still reject cleanly on parsed decks.
  EXPECT_FALSE(FusedNL::supported(from_deck("", density + " forcing_index = 1\n", 40, 32, 4).g));
  EXPECT_FALSE(FusedNL::supported(from_deck("", density + " forcing_index = 1\n", 32, 32, 3).g));
}

TEST(FusedNLSupported, ForcingIndex)
{
  const std::string density = " forcing_init = true\n stir_field = \"density\"\n";
  // 32 x 32, Nz 16: FusedNL::geometry no longer depends on forcing_index under compact storage (setup validation in
  // Forcing constructors separately refuses dealias-masked and out-of-range indices).
  const int nyc = 17, slab = 8704;
  const int indices_32[] = {
      10 + nyc * 10, 1 + nyc * 22, 0, 1 + nyc * (22 + 32 * 15), slab - nyc * 10,
      188, 1 + nyc * 21, 11, 16 + nyc * 31, 11 + nyc * 32 * 15, -1, slab};
  for (int idx : indices_32) {
    const ParsedDeck d = from_deck("", density + " forcing_index = " + std::to_string(idx) + "\n");
    EXPECT_EQ(d.forcing_index, idx);
    EXPECT_TRUE(FusedNL::supported(d.g));
  }
  // cyc 192 x 64: active and dealias-masked indices stay supported; unsupported Ny rejects.
  const int indices_cyc[] = {21 + 33 * 63, 22 + 33 * 63, 1 + 33 * 64, 1 + 33 * 129, 1 + 33 * 128};
  for (int idx : indices_cyc) {
    const ParsedDeck d = from_deck("", density + " forcing_index = " + std::to_string(idx) + "\n", 192, 64, 4);
    EXPECT_EQ(d.forcing_index, idx);
    EXPECT_TRUE(FusedNL::supported(d.g));
  }
  EXPECT_FALSE(FusedNL::supported(from_deck("", density + " forcing_index = 1\n", 192, 40, 4).g));
}

TEST(FusedNLSupported, HeliInj)
{
  const std::string heli_base = " forcing_init = true\n stir_field = \"density\"\n forcing_type = \"HeliInj\"\n";
  // FusedNL::geometry no longer depends on forcing_k2max under compact storage (HeliInjForcing constructor separately
  // refuses k2max outside [0, min(Nakx/2, Naky - 1)] at setup).
  for (int k2max : {10, 11, -1}) {
    const ParsedDeck d = from_deck("", heli_base + " forcing_k2max = " + std::to_string(k2max) + "\n", 32, 32, 4);
    EXPECT_EQ(d.forcing_type, "HeliInj");
    EXPECT_EQ(d.forcing_k2max, k2max);
    EXPECT_TRUE(FusedNL::supported(d.g));
  }
  for (int k2max : {21, 22}) {
    EXPECT_TRUE(FusedNL::supported(
        from_deck("", heli_base + " forcing_k2max = " + std::to_string(k2max) + "\n", 192, 64, 4).g));
    EXPECT_TRUE(FusedNL::supported(
        from_deck("", heli_base + " forcing_k2max = " + std::to_string(k2max) + "\n", 64, 192, 4).g));
  }
  for (int k2max : {31, 32}) {
    EXPECT_TRUE(FusedNL::supported(
        from_deck("", heli_base + " forcing_k2max = " + std::to_string(k2max) + "\n", 96, 96, 4, true).g));
  }
  EXPECT_FALSE(FusedNL::supported(from_deck("", heli_base + " forcing_k2max = 10\n", 100, 96, 4, true).g));
}

TEST(FusedNLSupported, InitSingle)
{
  // FusedNL::geometry no longer depends on (ikx_single, iky_single) under compact storage (MomentsG::initialConditions
  // separately refuses inactive/out-of-range init_single modes at setup).
  const std::pair<int, int> modes[] = {
      {0, 1}, {0, 0}, {63, 21}, {129, 21},
      {0, 25}, {0, 22}, {64, 1}, {128, 1},
      {192, 1}, {-1, 1}, {0, 33}, {0, -1}};
  for (const auto& [ikx, iky] : modes) {
    const std::string exp = " init_single = true\n ikx_single = " + std::to_string(ikx)
                          + "\n iky_single = " + std::to_string(iky) + "\n";
    const ParsedDeck d = from_deck(exp, "", 192, 64, 4);
    EXPECT_TRUE(d.init_single);
    EXPECT_EQ(d.ikx_single, ikx);
    EXPECT_EQ(d.iky_single, iky);
    EXPECT_TRUE(FusedNL::supported(d.g));
  }
  // Combined init_single + forcing also stays supported on supported (Nx, Ny, Nl) grids and false on unsupported ones.
  const std::string density = " forcing_init = true\n stir_field = \"density\"\n forcing_index = 22\n";
  EXPECT_TRUE(FusedNL::supported(
      from_deck(" init_single = true\n ikx_single = 0\n iky_single = 22\n", density, 192, 64, 4).g));
  EXPECT_FALSE(FusedNL::supported(
      from_deck(" init_single = true\n ikx_single = 0\n iky_single = 1\n", density, 192, 64, 5).g));
}

TEST(FusedNLSupported, StaleLowerGhostFs36)
{
  // stale_lower_ghost(use_nccl, nprocs_m, nm_glob, m_ghost): only syncMPI's one-moment-per-rank case with m_ghost 2
  EXPECT_TRUE(FusedNL::stale_lower_ghost(false, 2, 2, 2));
  EXPECT_TRUE(FusedNL::stale_lower_ghost(false, 4, 4, 2));
  EXPECT_FALSE(FusedNL::stale_lower_ghost(true, 2, 2, 2));    // syncNCCL sends Gm(0)
  EXPECT_FALSE(FusedNL::stale_lower_ghost(false, 2, 4, 2));   // two moments per rank: the general exchange
  EXPECT_FALSE(FusedNL::stale_lower_ghost(false, 2, 16, 2));
  EXPECT_FALSE(FusedNL::stale_lower_ghost(false, 2, 2, 1));   // m_ghost 1 (NL_apar's exchange): the general exchange
  EXPECT_FALSE(FusedNL::stale_lower_ghost(false, 1, 1, 2));   // one rank: no exchange
  EXPECT_FALSE(FusedNL::stale_lower_ghost(false, 1, 16, 0));
  // w7x's grid at one Hermite moment per rank: A_par refused, electrostatic unaffected (both via Geometry and via
  // FusedNL::geometry(pars, grids) / FusedNL::supported(pars, grids)).
  FusedNL::Geometry em = grid(96, 96, 48, 4, 1, true), es = grid(96, 96, 48, 4, 1, false);
  EXPECT_TRUE(FusedNL::supported(em));
  EXPECT_TRUE(FusedNL::supported(es));
  em.stale_lower_ghost = es.stale_lower_ghost = true;
  EXPECT_FALSE(FusedNL::supported(em));
  EXPECT_TRUE(FusedNL::supported(es));

  Parameters pars(0, 2, MPI_COMM_WORLD);
  Grids grids{};
  grids.Nx = 96;
  grids.Ny = 96;
  grids.Nz = 48;
  grids.Nl = 4;
  grids.Nm = 1;
  grids.Nm_glob = 2;
  grids.m_lo = 0;
  grids.nprocs = 1;  // keep ~Grids() free of NCCL communicator teardown while testing nprocs_m == Nm_glob
  grids.nprocs_m = 2;
  grids.nprocs_s = 1;
  grids.m_ghost = 2;

  pars.use_NCCL = false;
  pars.fapar = 1.0f;
  const FusedNL::Geometry g_mpi_em = FusedNL::geometry(&pars, &grids);
  EXPECT_TRUE(g_mpi_em.apar);
  EXPECT_TRUE(g_mpi_em.stale_lower_ghost);
  EXPECT_FALSE(FusedNL::supported(&pars, &grids));

  pars.use_NCCL = true;
  const FusedNL::Geometry g_nccl_em = FusedNL::geometry(&pars, &grids);
  EXPECT_FALSE(g_nccl_em.stale_lower_ghost);
  EXPECT_TRUE(FusedNL::supported(&pars, &grids));

  pars.use_NCCL = false;
  pars.fapar = 0.0f;
  const FusedNL::Geometry g_mpi_es = FusedNL::geometry(&pars, &grids);
  EXPECT_FALSE(g_mpi_es.apar);
  EXPECT_TRUE(g_mpi_es.stale_lower_ghost);
  EXPECT_TRUE(FusedNL::supported(&pars, &grids));

  // Verify FusedNL::geometry pointer forwarding for NTFT vs ExB phase factors without touching device memory.
  struct ScopedResetGrids {
    Grids& g;
    ~ScopedResetGrids() { g = Grids{}; }
  } reset_guard{grids};
  float dummy_kx = 0.0f, dummy_ky = 0.0f;
  double dummy_kxstar = 0.0;
  cuComplex dummy_ikx{}, dummy_ntft{}, dummy_ntft_m{}, dummy_exb{}, dummy_exb_m{};
  grids.kx = &dummy_kx;
  grids.ky = &dummy_ky;
  grids.kxstar = &dummy_kxstar;
  grids.iKx = &dummy_ikx;
  grids.phasefac_ntft = &dummy_ntft;
  grids.phasefacminus_ntft = &dummy_ntft_m;
  grids.phasefac_exb = &dummy_exb;
  grids.phasefacminus_exb = &dummy_exb_m;

  pars.nonTwist = false;
  pars.ExBshear_phase = true;
  const FusedNL::Geometry g_exb = FusedNL::geometry(&pars, &grids);
  EXPECT_EQ(g_exb.kx, &dummy_kx);
  EXPECT_EQ(g_exb.ky, &dummy_ky);
  EXPECT_EQ(g_exb.kxstar, &dummy_kxstar);
  EXPECT_EQ(g_exb.iKx, nullptr);
  EXPECT_EQ(g_exb.phase_exb, &dummy_exb);
  EXPECT_EQ(g_exb.phaseminus_exb, &dummy_exb_m);
  EXPECT_EQ(g_exb.phase_ntft, nullptr);

  pars.nonTwist = true;
  pars.ExBshear_phase = false;
  const FusedNL::Geometry g_ntft = FusedNL::geometry(&pars, &grids);
  EXPECT_EQ(g_ntft.iKx, &dummy_ikx);
  EXPECT_EQ(g_ntft.kxstar, nullptr);
  EXPECT_EQ(g_ntft.phase_ntft, &dummy_ntft);
  EXPECT_EQ(g_ntft.phaseminus_ntft, &dummy_ntft_m);
  EXPECT_EQ(g_ntft.phase_exb, nullptr);

  // Clear stack-dummy pointers before ~Grids() runs so free/cudaFree stay no-ops.
  grids = Grids{};
}

TEST(FusedNLSupported, AparWithoutMoments)
{
  EXPECT_FALSE(FusedNL::supported(grid(96, 96, 48, 4, 0, true)));
  EXPECT_FALSE(FusedNL::supported(grid(96, 96, 48, 4, -1, true)));
  EXPECT_TRUE(FusedNL::supported(grid(96, 96, 48, 4, 1, true)));

  Parameters pars(0, 1, MPI_COMM_WORLD);
  pars.fapar = 1.0f;
  pars.use_NCCL = true;
  Grids grids{};
  grids.Nx = 96;
  grids.Ny = 96;
  grids.Nz = 48;
  grids.Nl = 4;
  grids.Nm_glob = 1;
  grids.Nm = 0;
  EXPECT_FALSE(FusedNL::supported(&pars, &grids));
  grids.Nm = -1;
  EXPECT_FALSE(FusedNL::supported(&pars, &grids));
  grids.Nm = 1;
  EXPECT_TRUE(FusedNL::supported(&pars, &grids));
}
