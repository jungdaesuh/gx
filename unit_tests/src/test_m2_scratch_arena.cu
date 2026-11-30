// GPU 0-ULP bitwise + 0xff quiet-NaN poison oracle test for perf item M2 (U7-03, ScratchArena):
//   1. FusedEMCollisionalFullCycleZeroULPUnderPoison (MPI_COMM_SELF):
//      2-species kinetic electromagnetic GK (nx = 32, ny = 32, nz = 8, nm = 8, nl = 4, beta = 0.01, fapar = fbpar = 1,
//      collisional conserving vnewk = [0.02, 0.02], fluxes = fields = moments = true, nwrite = nwrite_big = 1):
//      runs Solver_GK::fieldSolve, Diagnostics_GK::loop (step 0 + step 1 writing .out.nc and .big.nc),
//      Nonlinear_GK::get_max_frequency, Nonlinear_GK::nlps, Nonlinear_GK::nlps_add, and Linear_GK::rhs with
//      ScratchArena(/*poison_override=*/true) (0xff quiet-NaN byte poisoning between every phase) against an
//      independent unpooled (arena = nullptr) reference run, asserting 0-ULP bitwise identity across all moments,
//      fields, CFL frequencies, and NetCDF outputs.
//   2. CollisionlessBoltzmannExBRk3ZeroULPUnderPoison (MPI_COMM_SELF):
//      1-species collisionless adiabatic-electron GK with ExB shear (g_exb = 0.2): exercises Linear_GK's persistent
//      zero_conservation_bar_ alias, Solver_GK::tmp, FusedNL::kx_exb_, and multi-step RungeKutta3::advance +
//      Diagnostics_GK::loop under ScratchArena(true) vs unpooled reference at 0 ULP.
//   3. FallbackRealSpaceNonlinearEMZeroULPUnderPoison (MPI_COMM_SELF):
//      2-species electromagnetic GK on nx = 16, ny = 16 (!FusedNL::supported real-space fallback): exercises pooled
//      grad_perp_G, grad_perp_J0f, dG*, dJ0*, J0phi, J0apar, grad_perp_f, dphi, dchi alongside persistent NL_apar
//      under ScratchArena(true) vs unpooled reference at 0 ULP across both nlps and CFL wmax[0..1].
//   4. NTFTGradParallelAndHypercollisionsZeroULPUnderPoison (MPI_COMM_SELF):
//      1-species GK with nonTwist = true and hypercollisions = true: exercises GradParallelNTFT::G_linked in rhs
//      arena, persistent Linear_GK::tmpG (m < 3 constructor-zero invariant across abs_dz_transform), FusedNL NTFT
//      phase factors, Solver_GK::fieldSolve, RungeKutta3::advance, and Diagnostics_GK::loop at 0 ULP.
//   5. LinearRK4StepGraphAndDiagnosticsZeroULPUnderPoison (MPI_COMM_SELF, CUDA):
//      Exercises B6 Part-1 StepGraph capture + replay (RungeKutta4::advance, step_captures() == 1) interleaved with
//      ScratchArena(true)::poison_async(0) and Diagnostics_GK::loop (cfl_write sharing the slab with rhs) against an
//      unpooled + uncaptured reference run at 0 ULP across state, fields, time, .out.nc, and .big.nc on:
//        (a) 2-species collisionless electromagnetic adaptive-dt (zero_conservation_bar_ + kz_operator + chain_tail),
//        (b) 2-species collisional electromagnetic fixed-dt (upar_bar/uperp_bar/t_bar pooled in rhs arena), and
//        (c) 1-species collisionless Boltzmann-electron electrostatic fixed-dt (Solver_GK::nbar + tmp pooled in rhs).
//   6. NonlinearFixedDtStepGraphAndDiagnosticsZeroULPUnderPoison (MPI_COMM_SELF, CUDA):
//      Exercises B6 Part-2a nonlinear fixed-dt StepGraph capture + replay (RungeKutta3 / RungeKutta4, step_captures() == 1)
//      interleaved with ScratchArena(true)::poison_async(0) and Diagnostics_GK::loop (nlps, rhs, and cfl_write all
//      sharing one slab) against an unpooled + uncaptured reference run at 0 ULP across state, fields, time, .out.nc,
//      and .big.nc on:
//        (a) rk3, FusedNL (nx = ny = 32), 1-species Boltzmann-electron electrostatic (dt = 0.005),
//        (b) rk3, FusedNL (nx = ny = 32), 2-species collisional electromagnetic (beta = 0.01, dt = 0.005), and
//        (c) rk4, !FusedNL real-space fallback (nx = ny = 16), 2-species collisionless electromagnetic (beta = 0.01, dt = 0.005).
//   7. NonlinearAdaptiveDtStepGraphAndDiagnosticsZeroULPUnderPoison (MPI_COMM_SELF, CUDA, H-01):
//      Exercises B6 Part-2b nonlinear adaptive-dt StepDt + StepGraph capture + replay (RungeKutta3 / RungeKutta4,
//      step_captures() == 1 across 4 adapting steps with dt_min < dt < dt_max and dt[0] != dt[1]) interleaved with
//      ScratchArena(true)::poison_async(0) and Diagnostics_GK::loop (including PhiXY / DensityXY fXY = dphi writes)
//      against an unpooled + host-CFL uncaptured reference run at 0 ULP across state, fields, dt history, time,
//      .out.nc, and .big.nc on FusedNL ES rk3, FusedNL collisional EM rk3, FusedNL EM rk4, and !FusedNL fallback EM rk4.
//   8. MultiRankSpeciesAndHermiteSplitEMZeroULPUnderPoison (MPI_COMM_WORLD, 2 or 4 ranks, GTEST_SKIP on 1 rank):
//      Exercises real multi-GPU NCCL communication under ScratchArena(true) vs unpooled reference at 0 ULP on:
//        (a) 2-species kinetic EM (species split at 2 ranks; species + Hermite split at 4 ranks),
//        (b) 1-species kinetic-electron + Boltzmann-ion EM (Hermite split at 2 or 4 ranks: MomentsG::sync + FusedNL
//            ghost_lo/ghost_hi + Solver_GK::nbar_tmp + RungeKutta3::advance), and
//        (c) 1-species kinetic-ion (vt = 1.0 <= 1.5) + Boltzmann-electron ES (Hermite split at 2 or 4 ranks:
//            GradParallelLinked 2*kz_ghost_slabs + Solver_GK::nbar_tmp + Solver_GK::tmp + RungeKutta3::advance).
#include <unistd.h>
#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <system_error>
#include <vector>
#include "gtest/gtest.h"
#include "mpi.h"
#include "netcdf.h"
#include "parameters.h"
#include "grids.h"
#include "geometry.h"
#include "fields.h"
#include "moments.h"
#include "linear.h"
#include "nonlinear.h"
#include "solver.h"
#include "exb.h"
#include "timestepper.h"
#include "../../include/diagnostics.h"
#include "scratch_arena.h"
#include "element_count.h"
#include "compact_modes.h"

namespace {

class DeckFile {
 public:
  explicit DeckFile(const std::string& body)
  {
    std::string dir_template = (std::filesystem::temp_directory_path() / "gx_test_m2g_XXXXXX").string();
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

  ~DeckFile()
  {
    if (!dir_.empty()) std::filesystem::remove_all(dir_);
  }

  char* name() { return stem_.data(); }
  std::string out_nc_path() const { return stem_ + ".out.nc"; }
  std::string big_nc_path() const { return stem_ + ".big.nc"; }

 private:
  std::filesystem::path dir_;
  std::string stem_;
};

std::string make_gpu_deck(int nx, int ny, int nz, int nl, int nm, int nspecies, bool collisions_on,
                          bool boltzmann_elec, bool write_fields, bool write_moms, bool write_fluxes,
                          const std::string& physics_extra = "")
{
  const std::string vnewk_str = collisions_on ? "0.02" : "0.0";
  std::string sp_block;
  if (nspecies == 1) {
    sp_block =
        "[species]\n z = [1.0]\n mass = [1.0]\n dens = [1.0]\n temp = [1.0]\n"
        " tprim = [2.5]\n fprim = [0.9]\n vnewk = [" + vnewk_str + "]\n type = [\"ion\"]\n"
        "[Boltzmann]\n add_Boltzmann_species = " + std::string(boltzmann_elec ? "true" : "false") +
        "\n Boltzmann_type = \"electrons\"\n tau_fac = 1.0\n"
        "[Physics]\n nonlinear_mode = true\n" + physics_extra;
  } else {
    sp_block =
        "[species]\n z = [1.0, -1.0]\n mass = [1.0, 2.7e-4]\n dens = [1.0, 1.0]\n temp = [1.0, 1.0]\n"
        " tprim = [2.5, 2.2]\n fprim = [0.9, 0.9]\n vnewk = [" + vnewk_str + ", " + vnewk_str +
        "]\n type = [\"ion\", \"electron\"]\n"
        "[Boltzmann]\n add_Boltzmann_species = false\n"
        "[Physics]\n nonlinear_mode = true\n beta = 0.01\n fapar = 1.0\n fbpar = 1.0\n" + physics_extra;
  }
  return std::string("[Dimensions]\n") +
         " ntheta = " + std::to_string(nz) + "\n nperiod = 1\n" +
         " ny = " + std::to_string(ny) + "\n nx = " + std::to_string(nx) + "\n" +
         " nhermite = " + std::to_string(nm) + "\n nlaguerre = " + std::to_string(nl) +
         "\n nspecies = " + std::to_string(nspecies) + "\n"
         "[Domain]\n y0 = 10.0\n x0 = 10.0\n boundary = \"linked\"\n"
         "[Time]\n dt = 0.01\n fixed_dt = true\n scheme = \"rk3\"\n nstep = 3\n t_max = 10.0\n"
         "[Initialization]\n ikpar_init = 0\n init_field = \"density\"\n init_amp = 1.0e-3\n"
         "[Forcing]\n"
         "[Dissipation]\n coll_conservation = true\n hypercollisions = true\n hyper = true\n"
         "[Geometry]\n geo_option = \"s-alpha\"\n qinp = 1.4\n shat = 0.8\n" +
         sp_block +
         "[Diagnostics]\n nwrite = 1\n nwrite_big = 1\n"
         " fluxes = " + std::string(write_fluxes ? "true" : "false") +
         "\n omega = false\n fields = " + std::string(write_fields ? "true" : "false") +
         "\n moments = " + std::string(write_moms ? "true" : "false") + "\n free_energy = true\n";
}

std::string make_hermite_split_em_deck(int nx, int ny, int nz, int nl, int nm)
{
  return std::string("[Dimensions]\n") +
         " ntheta = " + std::to_string(nz) + "\n nperiod = 1\n" +
         " ny = " + std::to_string(ny) + "\n nx = " + std::to_string(nx) + "\n" +
         " nhermite = " + std::to_string(nm) + "\n nlaguerre = " + std::to_string(nl) +
         "\n nspecies = 1\n"
         "[Domain]\n y0 = 10.0\n x0 = 10.0\n boundary = \"linked\"\n"
         "[Time]\n dt = 0.01\n fixed_dt = true\n scheme = \"rk3\"\n nstep = 2\n t_max = 10.0\n"
         "[Initialization]\n"
         "[Forcing]\n"
         "[Dissipation]\n coll_conservation = true\n hypercollisions = true\n hyper = true\n"
         "[Geometry]\n geo_option = \"s-alpha\"\n qinp = 1.4\n shat = 0.8\n"
         "[species]\n z = [-1.0]\n mass = [2.7e-4]\n dens = [1.0]\n temp = [1.0]\n"
         " tprim = [3.0]\n fprim = [1.0]\n vnewk = [0.02]\n type = [\"electron\"]\n"
         "[Boltzmann]\n add_Boltzmann_species = true\n Boltzmann_type = \"ions\"\n tau_fac = 1.0\n"
         "[Physics]\n nonlinear_mode = true\n beta = 1.0e-3\n fbpar = 0.0\n"
         "[Diagnostics]\n nwrite = 10\n fluxes = false\n omega = false\n fields = false\n moments = false\n free_energy = false\n";
}

// Initializes evolved unmasked Hermitian spectral modes in compact (ky, kx, z) layout (zeroing ky = kx = 0) and syncs ghosts.
void init_masked_evolved_state(MomentsG* g, const Grids& grids, int seed_offset, float amp_scale = 1.0f)
{
  const size_t interior = element_count(grids.NakyNakxNz, grids.Nl, grids.Nm);
  std::vector<cuComplex> h(interior, make_cuComplex(0.0f, 0.0f));
  const int kxmax = grids.Nakx / 2;
  for (int im = 0; im < grids.Nm; ++im) {
    const int m_glob = grids.m_lo + im;
    for (int il = 0; il < grids.Nl; ++il) {
      for (int iz = 0; iz < grids.Nz; ++iz) {
        for (int iakx = 0; iakx < grids.Nakx; ++iakx) {
          const int ix = compact_kx_to_fft_kx(iakx, grids.Nx, grids.Nakx);
          for (int iy = 0; iy < grids.Naky; ++iy) {
            if ((iakx == 0 && iy == 0) || (iy == 0 && iakx > kxmax)) continue;
            const size_t idx_local =
                static_cast<size_t>(iy) +
                static_cast<size_t>(grids.Naky) *
                    (static_cast<size_t>(iakx) +
                     static_cast<size_t>(grids.Nakx) *
                         (static_cast<size_t>(iz) +
                          static_cast<size_t>(grids.Nz) *
                              (static_cast<size_t>(il) + static_cast<size_t>(grids.Nl) * static_cast<size_t>(im))));
            const size_t idx_glob =
                static_cast<size_t>(iy) +
                static_cast<size_t>(grids.Nyc) *
                    (static_cast<size_t>(ix) +
                     static_cast<size_t>(grids.Nx) *
                         (static_cast<size_t>(iz) +
                          static_cast<size_t>(grids.Nz) *
                              (static_cast<size_t>(il) + static_cast<size_t>(grids.Nl) * static_cast<size_t>(m_glob))));
            const float arg = 0.013f * static_cast<float>(idx_glob + 97u * static_cast<size_t>(seed_offset));
            const float re = (1.0e-2f * amp_scale) * std::cos(arg);
            const float im_part = (1.0e-2f * amp_scale) * std::sin(1.3f * arg);
            h[idx_local] = make_cuComplex(re, im_part);
            if (iy == 0) {
              const size_t conj_local =
                  static_cast<size_t>(grids.Naky) *
                  (static_cast<size_t>(grids.Nakx - iakx) +
                   static_cast<size_t>(grids.Nakx) *
                       (static_cast<size_t>(iz) +
                        static_cast<size_t>(grids.Nz) *
                            (static_cast<size_t>(il) + static_cast<size_t>(grids.Nl) * static_cast<size_t>(im))));
              h[conj_local] = make_cuComplex(re, -im_part);
            }
          }
        }
      }
    }
  }
  g->set_zero();
  (void)checkCuda(cudaMemcpy(g->G(), h.data(), interior * sizeof(cuComplex), cudaMemcpyHostToDevice));
  g->sync(true);
  g->wait_sync();
}

std::vector<cuComplex> copy_interior(MomentsG* g, const Grids& grids)
{
  const size_t n = element_count(grids.NakyNakxNz, grids.Nl, grids.Nm);
  std::vector<cuComplex> out(n);
  (void)checkCuda(cudaMemcpy(out.data(), g->G(), n * sizeof(cuComplex), cudaMemcpyDeviceToHost));
  return out;
}

std::vector<cuComplex> copy_field(const cuComplex* dev, const Grids& grids)
{
  const size_t n = element_count(grids.NakyNakxNz);
  std::vector<cuComplex> out(n);
  (void)checkCuda(cudaMemcpy(out.data(), dev, n * sizeof(cuComplex), cudaMemcpyDeviceToHost));
  return out;
}

// Bit-exact IEEE-754 finiteness predicates so ROCm/hipcc -ffast-math (-ffinite-math-only) neither folds NaN checks
// to true nor emits -Wnan-infinity-disabled.
bool is_finite_f32_bits(float v)
{
  uint32_t bits = 0;
  std::memcpy(&bits, &v, sizeof(bits));
  return (bits & 0x7f800000u) != 0x7f800000u;
}

bool is_finite_f64_bits(double v)
{
  uint64_t bits = 0;
  std::memcpy(&bits, &v, sizeof(bits));
  return (bits & 0x7ff0000000000000ULL) != 0x7ff0000000000000ULL;
}

void assert_finite_nonzero_and_bitwise_eq(const std::vector<cuComplex>& cand, const std::vector<cuComplex>& ref,
                                          const char* label)
{
  ASSERT_EQ(cand.size(), ref.size()) << label;
  double norm = 0.0;
  for (size_t i = 0; i < cand.size(); ++i) {
    ASSERT_TRUE(is_finite_f32_bits(cand[i].x) && is_finite_f32_bits(cand[i].y))
        << label << " non-finite at i=" << i << " (" << cand[i].x << ", " << cand[i].y << ")";
    norm += static_cast<double>(cand[i].x) * cand[i].x + static_cast<double>(cand[i].y) * cand[i].y;
  }
  EXPECT_GT(norm, 0.0) << label << " unexpectedly all-zero";
  EXPECT_EQ(std::memcmp(cand.data(), ref.data(), cand.size() * sizeof(cuComplex)), 0)
      << label << " 0-ULP mismatch under 0xff NaN arena poisoning";
}

std::vector<uint32_t> read_nc_float_var_bits(const std::string& path, const char* group_name, const char* var_name)
{
  int ncid = -1;
  if (nc_open(path.c_str(), NC_NOWRITE, &ncid) != NC_NOERR)
    throw std::runtime_error("nc_open failed: " + path);
  int grp = ncid;
  if (group_name != nullptr && group_name[0] != '\0') {
    if (nc_inq_grp_ncid(ncid, group_name, &grp) != NC_NOERR) {
      nc_close(ncid);
      throw std::runtime_error(std::string("nc_inq_grp_ncid failed: ") + group_name);
    }
  }
  int varid = -1, ndims = 0;
  if (nc_inq_varid(grp, var_name, &varid) != NC_NOERR || nc_inq_varndims(grp, varid, &ndims) != NC_NOERR) {
    nc_close(ncid);
    throw std::runtime_error(std::string("nc_inq_var failed: ") + var_name);
  }
  std::vector<int> dimids(static_cast<size_t>(ndims), 0);
  if (ndims > 0 && nc_inq_vardimid(grp, varid, dimids.data()) != NC_NOERR) {
    nc_close(ncid);
    throw std::runtime_error("nc_inq_vardimid failed");
  }
  size_t total = 1;
  for (int d : dimids) {
    size_t len = 0;
    if (nc_inq_dimlen(grp, d, &len) != NC_NOERR) {
      nc_close(ncid);
      throw std::runtime_error("nc_inq_dimlen failed");
    }
    total *= len;
  }
  std::vector<float> vals(total, 0.0f);
  if (total > 0 && nc_get_var_float(grp, varid, vals.data()) != NC_NOERR) {
    nc_close(ncid);
    throw std::runtime_error(std::string("nc_get_var_float failed: ") + var_name);
  }
  nc_close(ncid);
  for (size_t i = 0; i < total; ++i) {
    EXPECT_TRUE(is_finite_f32_bits(vals[i])) << var_name << "[" << i << "] is non-finite";
  }
  std::vector<uint32_t> bits(total, 0u);
  if (total > 0) std::memcpy(bits.data(), vals.data(), total * sizeof(float));
  return bits;
}

struct FullCycleOutputs {
  std::vector<cuComplex> nlps0;
  std::vector<cuComplex> nlps1;
  std::vector<cuComplex> nlps_add0;
  std::vector<cuComplex> rhs0;
  std::vector<cuComplex> rhs1;
  std::vector<cuComplex> phi;
  std::vector<cuComplex> apar;
  std::vector<cuComplex> bpar;
  uint64_t wmax_bits[2]{};
  std::vector<uint32_t> phi2_t_bits;
  std::vector<uint32_t> heat_st_bits;
  std::vector<uint32_t> wg_st_bits;
  std::vector<uint32_t> big_phi_bits;
  std::vector<uint32_t> big_density_bits;
  std::vector<uint32_t> big_tpar_bits;
  std::vector<uint32_t> big_pdens_bits;
};

FullCycleOutputs run_em_cycle_self(bool use_poisoned_arena)
{
  DeckFile file(make_gpu_deck(32, 32, 8, 4, 8, 2, /*collisions=*/true, /*boltz=*/false,
                              /*fields=*/true, /*moms=*/true, /*fluxes=*/true));
  Parameters pars(0, 1, MPI_COMM_SELF);
  pars.parallel_io = false;
  pars.get_nml_vars(file.name());
  Grids grids(&pars);
  S_alpha_geo geo(&pars, &grids);
#if !defined(__HIPCC__)
  EXPECT_TRUE(FusedNL::supported(&pars, &grids));
#endif

  ScratchArena arena(/*poison_override=*/true);
  PhaseCursor* rhs_cursor = nullptr;
  PhaseCursor* cw_cursor = nullptr;
  ScratchArena* arena_ptr = nullptr;
  if (use_poisoned_arena) {
    Linear_GK::reserve_scratch(&pars, &grids, arena.cursor(ScratchPhase::rhs));
    Nonlinear_GK::reserve_scratch(&pars, &grids, &arena);
    Solver_GK::reserve_scratch(&pars, &grids, arena.cursor(ScratchPhase::rhs));
    Diagnostics_GK::reserve_scratch(&pars, &grids, arena.cursor(ScratchPhase::cfl_write));
    arena.allocate();
    rhs_cursor = &arena.cursor(ScratchPhase::rhs);
    cw_cursor = &arena.cursor(ScratchPhase::cfl_write);
    arena_ptr = &arena;
  }

  auto* linear = new Linear_GK(&pars, &grids, &geo, rhs_cursor);
  auto* nonlinear = new Nonlinear_GK(&pars, &grids, &geo, arena_ptr);
  auto* solver = new Solver_GK(&pars, &grids, &geo, rhs_cursor);
  auto* diagnostics = new Diagnostics_GK(&pars, &grids, &geo, linear, nonlinear, cw_cursor);
  if (use_poisoned_arena) arena.seal();

  MomentsG g0(&pars, &grids, 0);
  MomentsG g1(&pars, &grids, 1);
  MomentsG res0(&pars, &grids, 0);
  MomentsG res1(&pars, &grids, 1);
  MomentsG gnew0(&pars, &grids, 0);
  MomentsG* G_arr[2] = {&g0, &g1};
  Fields fields(&pars, &grids, true);

  init_masked_evolved_state(&g0, grids, 1);
  init_masked_evolved_state(&g1, grids, 2);

  if (use_poisoned_arena) arena.poison_async(0);
  solver->fieldSolve(G_arr, &fields);

  if (use_poisoned_arena) arena.poison_async(0);
  diagnostics->loop(G_arr, &fields, 0.01, 0, 0.0);

  if (use_poisoned_arena) arena.poison_async(0);
  double wmax[2] = {0.0, 0.0};
  nonlinear->get_max_frequency(&fields, wmax);

  g0.sync(true);
  g1.sync(true);
  // Standalone nlps/nlps_add calls bypass Timestepper's inter-species stream-0 set_zero/rhs fences, so drain G_stream
  // and f_stream unconditionally between calls in both reference and poisoned-arena runs.
  (void)checkCuda(cudaDeviceSynchronize());
  FullCycleOutputs out;
  if (use_poisoned_arena) arena.poison_async(0);
  nonlinear->nlps(&g0, &fields, &res0);
  (void)checkCuda(cudaDeviceSynchronize());
  if (use_poisoned_arena) arena.poison_async(0);
  nonlinear->nlps(&g1, &fields, &res1);
  (void)checkCuda(cudaDeviceSynchronize());
  out.nlps0 = copy_interior(&res0, grids);
  out.nlps1 = copy_interior(&res1, grids);
  if (use_poisoned_arena) arena.poison_async(0);
  nonlinear->nlps_add(&g0, &fields, &res1, 0.75, &g0, 0.25 * 0.01, &gnew0);
  (void)checkCuda(cudaDeviceSynchronize());
  out.nlps_add0 = copy_interior(&gnew0, grids);

  res0.set_zero();
  res1.set_zero();
  if (use_poisoned_arena) arena.poison_async(0);
  linear->rhs(&g0, &fields, &res0, 0.01);
  linear->rhs(&g1, &fields, &res1, 0.01);
  (void)checkCuda(cudaDeviceSynchronize());
  out.rhs0 = copy_interior(&res0, grids);
  out.rhs1 = copy_interior(&res1, grids);

  // Advance G deterministically so step-1 diagnostics see non-zero dG/dt for TurbulentHeating_st.
  g0.add_scaled(1.0, &g0, 0.01, &res0);
  g1.add_scaled(1.0, &g1, 0.01, &res1);
  g0.sync(true);
  g1.sync(true);
  g0.wait_sync();
  g1.wait_sync();

  if (use_poisoned_arena) arena.poison_async(0);
  solver->fieldSolve(G_arr, &fields);
  (void)checkCuda(cudaDeviceSynchronize());
  out.phi = copy_field(fields.phi, grids);
  out.apar = copy_field(fields.apar, grids);
  out.bpar = copy_field(fields.bpar, grids);
  std::memcpy(&out.wmax_bits[0], &wmax[0], sizeof(double));
  std::memcpy(&out.wmax_bits[1], &wmax[1], sizeof(double));

  if (use_poisoned_arena) arena.poison_async(0);
  diagnostics->loop(G_arr, &fields, 0.01, 1, 0.01);
  (void)checkCuda(cudaDeviceSynchronize());

  delete diagnostics;
  delete linear;
  delete nonlinear;
  delete solver;

  out.phi2_t_bits = read_nc_float_var_bits(file.out_nc_path(), "Diagnostics", "Phi2_t");
  out.heat_st_bits = read_nc_float_var_bits(file.out_nc_path(), "Diagnostics", "TurbulentHeating_st");
  out.wg_st_bits = read_nc_float_var_bits(file.out_nc_path(), "Diagnostics", "Wg_st");
  out.big_phi_bits = read_nc_float_var_bits(file.big_nc_path(), "Diagnostics", "Phi");
  out.big_density_bits = read_nc_float_var_bits(file.big_nc_path(), "Diagnostics", "Density");
  out.big_tpar_bits = read_nc_float_var_bits(file.big_nc_path(), "Diagnostics", "Tpar");
  out.big_pdens_bits = read_nc_float_var_bits(file.big_nc_path(), "Diagnostics", "ParticleDensity");
  return out;
}

TEST(M2ScratchArenaGPU, FusedEMCollisionalFullCycleZeroULPUnderPoison)
{
  const FullCycleOutputs ref = run_em_cycle_self(/*use_poisoned_arena=*/false);
  const FullCycleOutputs cand = run_em_cycle_self(/*use_poisoned_arena=*/true);

  assert_finite_nonzero_and_bitwise_eq(cand.nlps0, ref.nlps0, "FusedEM nlps species 0");
  assert_finite_nonzero_and_bitwise_eq(cand.nlps1, ref.nlps1, "FusedEM nlps species 1");
  assert_finite_nonzero_and_bitwise_eq(cand.nlps_add0, ref.nlps_add0, "FusedEM nlps_add species 0");
  assert_finite_nonzero_and_bitwise_eq(cand.rhs0, ref.rhs0, "FusedEM Linear_GK::rhs species 0");
  assert_finite_nonzero_and_bitwise_eq(cand.rhs1, ref.rhs1, "FusedEM Linear_GK::rhs species 1");
  assert_finite_nonzero_and_bitwise_eq(cand.phi, ref.phi, "FusedEM Solver_GK phi");
  assert_finite_nonzero_and_bitwise_eq(cand.apar, ref.apar, "FusedEM Solver_GK apar");
  assert_finite_nonzero_and_bitwise_eq(cand.bpar, ref.bpar, "FusedEM Solver_GK bpar");
  EXPECT_EQ(cand.wmax_bits[0], ref.wmax_bits[0]);
  EXPECT_EQ(cand.wmax_bits[1], ref.wmax_bits[1]);
  EXPECT_EQ(cand.phi2_t_bits, ref.phi2_t_bits) << "NetCDF Phi2_t 0-ULP mismatch";
  EXPECT_EQ(cand.heat_st_bits, ref.heat_st_bits) << "NetCDF TurbulentHeating_st 0-ULP mismatch";
  EXPECT_EQ(cand.wg_st_bits, ref.wg_st_bits) << "NetCDF Wg_st 0-ULP mismatch";
  EXPECT_EQ(cand.big_phi_bits, ref.big_phi_bits) << "NetCDF big.nc Phi 0-ULP mismatch";
  EXPECT_EQ(cand.big_density_bits, ref.big_density_bits) << "NetCDF big.nc Density 0-ULP mismatch";
  EXPECT_EQ(cand.big_tpar_bits, ref.big_tpar_bits) << "NetCDF big.nc Tpar 0-ULP mismatch";
  EXPECT_EQ(cand.big_pdens_bits, ref.big_pdens_bits) << "NetCDF big.nc ParticleDensity 0-ULP mismatch";
}

TEST(M2ScratchArenaGPU, CollisionlessBoltzmannExBRk3ZeroULPUnderPoison)
{
  auto run_case = [&](bool use_poisoned_arena) -> std::pair<std::vector<cuComplex>, std::vector<cuComplex>> {
    DeckFile file(make_gpu_deck(32, 32, 8, 2, 8, 1, /*collisions=*/false, /*boltz=*/true,
                                /*fields=*/true, /*moms=*/true, /*fluxes=*/true,
                                " ExBshear = true\n g_exb = 0.2\n"));
    Parameters pars(0, 1, MPI_COMM_SELF);
    pars.parallel_io = false;
    pars.get_nml_vars(file.name());
    Grids grids(&pars);
    S_alpha_geo geo(&pars, &grids);

    ScratchArena arena(/*poison_override=*/true);
    PhaseCursor* rhs_cursor = nullptr;
    PhaseCursor* cw_cursor = nullptr;
    ScratchArena* arena_ptr = nullptr;
    if (use_poisoned_arena) {
      Linear_GK::reserve_scratch(&pars, &grids, arena.cursor(ScratchPhase::rhs));
      Nonlinear_GK::reserve_scratch(&pars, &grids, &arena);
      Solver_GK::reserve_scratch(&pars, &grids, arena.cursor(ScratchPhase::rhs));
      Diagnostics_GK::reserve_scratch(&pars, &grids, arena.cursor(ScratchPhase::cfl_write));
      arena.allocate();
      rhs_cursor = &arena.cursor(ScratchPhase::rhs);
      cw_cursor = &arena.cursor(ScratchPhase::cfl_write);
      arena_ptr = &arena;
    }

    auto* linear = new Linear_GK(&pars, &grids, &geo, rhs_cursor);
    auto* nonlinear = new Nonlinear_GK(&pars, &grids, &geo, arena_ptr);
    auto* solver = new Solver_GK(&pars, &grids, &geo, rhs_cursor);
    auto* exb = new ExB_GK(&pars, &grids, &geo, solver);
    auto* diagnostics = new Diagnostics_GK(&pars, &grids, &geo, linear, nonlinear, cw_cursor);
    if (use_poisoned_arena) arena.seal();
    auto* ts = new RungeKutta3(linear, nonlinear, solver, &pars, &grids, nullptr, exb, pars.dt);

    MomentsG g0(&pars, &grids, 0);
    MomentsG* G_arr[1] = {&g0};
    Fields fields(&pars, &grids, false);
    init_masked_evolved_state(&g0, grids, 5);

    if (use_poisoned_arena) arena.poison_async(0);
    solver->fieldSolve(G_arr, &fields);

    double time = 0.0;
    for (int step = 0; step < 2; ++step) {
      if (use_poisoned_arena) arena.poison_async(0);
      diagnostics->loop(G_arr, &fields, ts->get_dt(), step, time);
      if (use_poisoned_arena) arena.poison_async(0);
      EXPECT_TRUE(ts->advance(&time, G_arr, &fields));
    }
    if (use_poisoned_arena) arena.poison_async(0);
    diagnostics->loop(G_arr, &fields, ts->get_dt(), 2, time);
    (void)checkCuda(cudaDeviceSynchronize());

    std::pair<std::vector<cuComplex>, std::vector<cuComplex>> res{
        copy_interior(&g0, grids),
        copy_field(fields.phi, grids),
    };
    delete ts;
    delete diagnostics;
    delete exb;
    delete linear;
    delete nonlinear;
    delete solver;
    return res;
  };

  const auto ref = run_case(false);
  const auto cand = run_case(true);
  assert_finite_nonzero_and_bitwise_eq(cand.first, ref.first, "Collisionless Boltzmann ExB RK3 G[0]");
  assert_finite_nonzero_and_bitwise_eq(cand.second, ref.second, "Collisionless Boltzmann ExB RK3 phi");
}

TEST(M2ScratchArenaGPU, FallbackRealSpaceNonlinearEMZeroULPUnderPoison)
{
  struct FallbackOutputs {
    std::vector<cuComplex> nlps_out;
    double wmax[2]{};
    uint64_t wmax_bits[2]{};
  };

  auto run_fallback = [&](bool use_poisoned_arena) -> FallbackOutputs {
    DeckFile file(make_gpu_deck(16, 16, 8, 2, 8, 2, /*collisions=*/false, /*boltz=*/false,
                                /*fields=*/false, /*moms=*/false, /*fluxes=*/false));
    Parameters pars(0, 1, MPI_COMM_SELF);
    pars.parallel_io = false;
    pars.get_nml_vars(file.name());
    Grids grids(&pars);
    S_alpha_geo geo(&pars, &grids);
    EXPECT_FALSE(FusedNL::supported(&pars, &grids));

    ScratchArena arena(/*poison_override=*/true);
    PhaseCursor* rhs_cursor = nullptr;
    ScratchArena* arena_ptr = nullptr;
    if (use_poisoned_arena) {
      Linear_GK::reserve_scratch(&pars, &grids, arena.cursor(ScratchPhase::rhs));
      Nonlinear_GK::reserve_scratch(&pars, &grids, &arena);
      Solver_GK::reserve_scratch(&pars, &grids, arena.cursor(ScratchPhase::rhs));
      arena.allocate();
      rhs_cursor = &arena.cursor(ScratchPhase::rhs);
      arena_ptr = &arena;
    }

    auto* linear = new Linear_GK(&pars, &grids, &geo, rhs_cursor);
    auto* nonlinear = new Nonlinear_GK(&pars, &grids, &geo, arena_ptr);
    auto* solver = new Solver_GK(&pars, &grids, &geo, rhs_cursor);
    if (use_poisoned_arena) arena.seal();

    MomentsG g0(&pars, &grids, 0);
    MomentsG g1(&pars, &grids, 1);
    MomentsG res0(&pars, &grids, 0);
    MomentsG* G_arr[2] = {&g0, &g1};
    Fields fields(&pars, &grids, true);
    init_masked_evolved_state(&g0, grids, 11);
    init_masked_evolved_state(&g1, grids, 13);

    if (use_poisoned_arena) arena.poison_async(0);
    solver->fieldSolve(G_arr, &fields);

    FallbackOutputs out;
    if (use_poisoned_arena) arena.poison_async(0);
    nonlinear->get_max_frequency(&fields, out.wmax);
    std::memcpy(&out.wmax_bits[0], &out.wmax[0], sizeof(double));
    std::memcpy(&out.wmax_bits[1], &out.wmax[1], sizeof(double));

    g0.sync(true);
    if (use_poisoned_arena) arena.poison_async(0);
    nonlinear->nlps(&g0, &fields, &res0);
    (void)checkCuda(cudaDeviceSynchronize());
    out.nlps_out = copy_interior(&res0, grids);

    delete linear;
    delete nonlinear;
    delete solver;
    return out;
  };

  const FallbackOutputs ref = run_fallback(false);
  const FallbackOutputs cand = run_fallback(true);
  assert_finite_nonzero_and_bitwise_eq(cand.nlps_out, ref.nlps_out, "Fallback !FusedNL EM nlps");
  EXPECT_TRUE(is_finite_f64_bits(cand.wmax[0]) && cand.wmax[0] > 0.0);
  EXPECT_TRUE(is_finite_f64_bits(cand.wmax[1]) && cand.wmax[1] > 0.0);
  EXPECT_EQ(cand.wmax_bits[0], ref.wmax_bits[0]) << "Fallback !FusedNL wmax[0] 0-ULP mismatch";
  EXPECT_EQ(cand.wmax_bits[1], ref.wmax_bits[1]) << "Fallback !FusedNL wmax[1] 0-ULP mismatch";
}

TEST(M2ScratchArenaGPU, NTFTGradParallelAndHypercollisionsZeroULPUnderPoison)
{
  struct NtftOutputs {
    std::vector<cuComplex> g_final;
    std::vector<cuComplex> phi_final;
    std::vector<uint32_t> phi2_t_bits;
    std::vector<uint32_t> wg_st_bits;
  };

  const std::string ntft_deck =
      "[Dimensions]\n ntheta = 8\n nperiod = 1\n ny = 32\n nx = 32\n nhermite = 8\n nlaguerre = 2\n nspecies = 1\n"
      "[Domain]\n y0 = 10.0\n x0 = 10.0\n boundary = \"linked\"\n nonTwist = true\n"
      "[Time]\n dt = 0.005\n fixed_dt = true\n scheme = \"rk3\"\n nstep = 2\n t_max = 10.0\n"
      "[Initialization]\n ikpar_init = 0\n init_field = \"density\"\n init_amp = 1.0e-3\n"
      "[Forcing]\n"
      "[Dissipation]\n coll_conservation = true\n hypercollisions = true\n hyper = true\n"
      "[Geometry]\n geo_option = \"s-alpha\"\n qinp = 1.4\n shat = 0.8\n"
      "[species]\n z = [1.0]\n mass = [1.0]\n dens = [1.0]\n temp = [1.0]\n"
      " tprim = [2.5]\n fprim = [0.9]\n vnewk = [0.0]\n type = [\"ion\"]\n"
      "[Boltzmann]\n add_Boltzmann_species = true\n Boltzmann_type = \"electrons\"\n tau_fac = 1.0\n"
      "[Physics]\n nonlinear_mode = true\n"
      "[Diagnostics]\n nwrite = 1\n nwrite_big = 10\n fluxes = false\n omega = false\n"
      " fields = false\n moments = false\n free_energy = true\n";

  auto run_ntft = [&](bool use_poisoned_arena) -> NtftOutputs {
    DeckFile file(ntft_deck);
    Parameters pars(0, 1, MPI_COMM_SELF);
    pars.parallel_io = false;
    pars.get_nml_vars(file.name());
    Grids grids(&pars);
    S_alpha_geo geo(&pars, &grids);
    EXPECT_TRUE(pars.nonTwist);
    EXPECT_TRUE(pars.hypercollisions_kz);

    ScratchArena arena(/*poison_override=*/true);
    PhaseCursor* rhs_cursor = nullptr;
    PhaseCursor* cw_cursor = nullptr;
    ScratchArena* arena_ptr = nullptr;
    if (use_poisoned_arena) {
      Linear_GK::reserve_scratch(&pars, &grids, arena.cursor(ScratchPhase::rhs));
      Nonlinear_GK::reserve_scratch(&pars, &grids, &arena);
      Solver_GK::reserve_scratch(&pars, &grids, arena.cursor(ScratchPhase::rhs));
      Diagnostics_GK::reserve_scratch(&pars, &grids, arena.cursor(ScratchPhase::cfl_write));
      arena.allocate();
      rhs_cursor = &arena.cursor(ScratchPhase::rhs);
      cw_cursor = &arena.cursor(ScratchPhase::cfl_write);
      arena_ptr = &arena;
    }

    auto* linear = new Linear_GK(&pars, &grids, &geo, rhs_cursor);
    auto* nonlinear = new Nonlinear_GK(&pars, &grids, &geo, arena_ptr);
    auto* solver = new Solver_GK(&pars, &grids, &geo, rhs_cursor);
    auto* diagnostics = new Diagnostics_GK(&pars, &grids, &geo, linear, nonlinear, cw_cursor);
    if (use_poisoned_arena) arena.seal();
    auto* ts = new RungeKutta3(linear, nonlinear, solver, &pars, &grids, nullptr, nullptr, pars.dt);

    MomentsG g0(&pars, &grids, 0);
    MomentsG* G_arr[1] = {&g0};
    Fields fields(&pars, &grids, false);
    init_masked_evolved_state(&g0, grids, 19);

    if (use_poisoned_arena) arena.poison_async(0);
    solver->fieldSolve(G_arr, &fields);

    double time = 0.0;
    for (int step = 0; step < 2; ++step) {
      if (use_poisoned_arena) arena.poison_async(0);
      diagnostics->loop(G_arr, &fields, ts->get_dt(), step, time);
      if (use_poisoned_arena) arena.poison_async(0);
      EXPECT_TRUE(ts->advance(&time, G_arr, &fields));
    }
    if (use_poisoned_arena) arena.poison_async(0);
    diagnostics->loop(G_arr, &fields, ts->get_dt(), 2, time);
    (void)checkCuda(cudaDeviceSynchronize());

    NtftOutputs out;
    out.g_final = copy_interior(&g0, grids);
    out.phi_final = copy_field(fields.phi, grids);

    delete ts;
    delete diagnostics;
    delete linear;
    delete nonlinear;
    delete solver;

    out.phi2_t_bits = read_nc_float_var_bits(file.out_nc_path(), "Diagnostics", "Phi2_t");
    out.wg_st_bits = read_nc_float_var_bits(file.out_nc_path(), "Diagnostics", "Wg_st");
    return out;
  };

  const NtftOutputs ref = run_ntft(false);
  const NtftOutputs cand = run_ntft(true);
  assert_finite_nonzero_and_bitwise_eq(cand.g_final, ref.g_final, "NTFT GradParallelNTFT+hypercollisions G[0]");
  assert_finite_nonzero_and_bitwise_eq(cand.phi_final, ref.phi_final, "NTFT GradParallelNTFT+hypercollisions phi");
  EXPECT_EQ(cand.phi2_t_bits, ref.phi2_t_bits) << "NTFT Phi2_t 0-ULP mismatch";
  EXPECT_EQ(cand.wg_st_bits, ref.wg_st_bits) << "NTFT Wg_st 0-ULP mismatch";
}

#if !defined(__HIPCC__)
class UncapturedSolverWrapper : public Solver {
 public:
  explicit UncapturedSolverWrapper(Solver& inner) : inner_(inner) {}
  void fieldSolve(MomentsG** G, Fields* f, cudaStream_t stream = 0) override { inner_.fieldSolve(G, f, stream); }

 private:
  Solver& inner_;
};

std::string make_linear_rk4_gpu_deck(int nspecies, bool collisions_on, bool boltzmann_elec, bool em, bool fixed_dt)
{
  const std::string vnewk_str = collisions_on ? "0.02" : "0.0";
  const std::string time_block =
      fixed_dt ? "[Time]\n dt = 0.005\n fixed_dt = true\n scheme = \"rk4\"\n nstep = 4\n t_max = 10.0\n"
               : "[Time]\n dt = 0.005\n dt_max = 0.005\n fixed_dt = false\n scheme = \"rk4\"\n nstep = 4\n t_max = 10.0\n";
  std::string sp_block;
  if (nspecies == 1) {
    sp_block =
        "[species]\n z = [1.0]\n mass = [1.0]\n dens = [1.0]\n temp = [1.0]\n"
        " tprim = [2.5]\n fprim = [0.9]\n vnewk = [" + vnewk_str + "]\n type = [\"ion\"]\n"
        "[Boltzmann]\n add_Boltzmann_species = " + std::string(boltzmann_elec ? "true" : "false") +
        "\n Boltzmann_type = \"electrons\"\n tau_fac = 1.0\n"
        "[Physics]\n nonlinear_mode = false\n beta = 0.0\n";
  } else {
    sp_block =
        "[species]\n z = [1.0, -1.0]\n mass = [1.0, 2.7e-4]\n dens = [1.0, 1.0]\n temp = [1.0, 1.0]\n"
        " tprim = [2.5, 2.2]\n fprim = [0.9, 0.9]\n vnewk = [" + vnewk_str + ", " + vnewk_str +
        "]\n type = [\"ion\", \"electron\"]\n"
        "[Boltzmann]\n add_Boltzmann_species = false\n"
        "[Physics]\n nonlinear_mode = false\n" +
        std::string(em ? " beta = 0.01\n fapar = 1.0\n fbpar = 1.0\n" : " beta = 0.0\n");
  }
  return std::string("[Dimensions]\n ntheta = 8\n nperiod = 1\n ny = 16\n nx = 16\n nhermite = 8\n nlaguerre = 2\n") +
         " nspecies = " + std::to_string(nspecies) + "\n"
         "[Domain]\n y0 = 10.0\n x0 = 10.0\n boundary = \"linked\"\n" +
         time_block +
         "[Initialization]\n ikpar_init = 0\n init_field = \"density\"\n init_amp = 1.0e-3\n"
         "[Forcing]\n"
         "[Dissipation]\n coll_conservation = true\n hypercollisions = true\n hyper = true\n"
         "[Geometry]\n geo_option = \"s-alpha\"\n qinp = 1.4\n shat = 0.8\n" +
         sp_block +
         "[Diagnostics]\n nwrite = 1\n nwrite_big = 1\n fluxes = true\n omega = false\n"
         " fields = true\n moments = true\n free_energy = true\n";
}

struct LinearGraphOutputs {
  std::vector<std::vector<cuComplex>> g_final;
  std::vector<cuComplex> phi;
  std::vector<cuComplex> apar;
  std::vector<cuComplex> bpar;
  uint64_t time_bits = 0;
  int captures = -1;
  std::vector<uint32_t> phi2_t_bits;
  std::vector<uint32_t> heat_st_bits;
  std::vector<uint32_t> wg_st_bits;
  std::vector<uint32_t> big_phi_bits;
  std::vector<uint32_t> big_density_bits;
  std::vector<uint32_t> big_tpar_bits;
  std::vector<uint32_t> big_pdens_bits;
};

LinearGraphOutputs run_linear_rk4_graph_case(const std::string& deck_body, bool use_poisoned_arena_and_graph)
{
  DeckFile file(deck_body);
  Parameters pars(0, 1, MPI_COMM_SELF);
  pars.parallel_io = false;
  pars.get_nml_vars(file.name());
  Grids grids(&pars);
  S_alpha_geo geo(&pars, &grids);

  ScratchArena arena(/*poison_override=*/true);
  PhaseCursor* rhs_cursor = nullptr;
  PhaseCursor* cw_cursor = nullptr;
  if (use_poisoned_arena_and_graph) {
    Linear_GK::reserve_scratch(&pars, &grids, arena.cursor(ScratchPhase::rhs));
    Solver_GK::reserve_scratch(&pars, &grids, arena.cursor(ScratchPhase::rhs));
    Diagnostics_GK::reserve_scratch(&pars, &grids, arena.cursor(ScratchPhase::cfl_write));
    arena.allocate();
    rhs_cursor = &arena.cursor(ScratchPhase::rhs);
    cw_cursor = &arena.cursor(ScratchPhase::cfl_write);
  }

  auto* linear = new Linear_GK(&pars, &grids, &geo, rhs_cursor);
  auto* solver_gk = new Solver_GK(&pars, &grids, &geo, rhs_cursor);
  UncapturedSolverWrapper uncaptured_solver(*solver_gk);
  Solver* solver_for_rk4 =
      use_poisoned_arena_and_graph ? static_cast<Solver*>(solver_gk) : static_cast<Solver*>(&uncaptured_solver);
  auto* diagnostics = new Diagnostics_GK(&pars, &grids, &geo, linear, nullptr, cw_cursor);
  if (use_poisoned_arena_and_graph) arena.seal();
  auto* rk4 = new RungeKutta4(linear, nullptr, solver_for_rk4, &pars, &grids, nullptr, nullptr, pars.dt);

  EXPECT_TRUE(linear->rhs_capturable());
  EXPECT_TRUE(solver_gk->field_solve_capturable());

  std::vector<std::unique_ptr<MomentsG>> g_owned(static_cast<size_t>(grids.Nspecies));
  std::vector<MomentsG*> g_ptrs(static_cast<size_t>(grids.Nspecies), nullptr);
  for (int is = 0; is < grids.Nspecies; ++is) {
    g_owned[static_cast<size_t>(is)] = std::make_unique<MomentsG>(&pars, &grids, is);
    g_ptrs[static_cast<size_t>(is)] = g_owned[static_cast<size_t>(is)].get();
    init_masked_evolved_state(g_ptrs[static_cast<size_t>(is)], grids, is + 31);
  }
  Fields fields(&pars, &grids, false);

  if (use_poisoned_arena_and_graph) arena.poison_async(0);
  solver_gk->fieldSolve(g_ptrs.data(), &fields);

  double time = 0.0;
  for (int step = 0; step < 3; ++step) {
    if (use_poisoned_arena_and_graph) arena.poison_async(0);
    diagnostics->loop(g_ptrs.data(), &fields, rk4->get_dt(), step, time);
    if (use_poisoned_arena_and_graph) arena.poison_async(0);
    EXPECT_TRUE(rk4->advance(&time, g_ptrs.data(), &fields));
  }
  if (use_poisoned_arena_and_graph) arena.poison_async(0);
  diagnostics->loop(g_ptrs.data(), &fields, rk4->get_dt(), 3, time);
  (void)checkCuda(cudaDeviceSynchronize());

  LinearGraphOutputs out;
  for (int is = 0; is < grids.Nspecies; ++is) {
    out.g_final.push_back(copy_interior(g_ptrs[static_cast<size_t>(is)], grids));
  }
  out.phi = copy_field(fields.phi, grids);
  out.apar = copy_field(fields.apar, grids);
  out.bpar = copy_field(fields.bpar, grids);
  std::memcpy(&out.time_bits, &time, sizeof(double));
  out.captures = rk4->step_captures();

  delete rk4;
  delete diagnostics;
  delete linear;
  delete solver_gk;

  out.phi2_t_bits = read_nc_float_var_bits(file.out_nc_path(), "Diagnostics", "Phi2_t");
  out.heat_st_bits = read_nc_float_var_bits(file.out_nc_path(), "Diagnostics", "TurbulentHeating_st");
  out.wg_st_bits = read_nc_float_var_bits(file.out_nc_path(), "Diagnostics", "Wg_st");
  out.big_phi_bits = read_nc_float_var_bits(file.big_nc_path(), "Diagnostics", "Phi");
  out.big_density_bits = read_nc_float_var_bits(file.big_nc_path(), "Diagnostics", "Density");
  out.big_tpar_bits = read_nc_float_var_bits(file.big_nc_path(), "Diagnostics", "Tpar");
  out.big_pdens_bits = read_nc_float_var_bits(file.big_nc_path(), "Diagnostics", "ParticleDensity");
  return out;
}
#endif

TEST(M2ScratchArenaGPU, LinearRK4StepGraphAndDiagnosticsZeroULPUnderPoison)
{
#if defined(__HIPCC__)
  GTEST_SKIP() << "StepGraph capture is CUDA-only until ROCm receipt (ts_rk4.cu)";
#else
  auto verify_case = [](const char* label, const std::string& deck_body, bool em) {
    const LinearGraphOutputs ref = run_linear_rk4_graph_case(deck_body, false);
    const LinearGraphOutputs cand = run_linear_rk4_graph_case(deck_body, true);
    EXPECT_EQ(ref.captures, 0) << label;
    EXPECT_EQ(cand.captures, 1) << label;
    EXPECT_EQ(cand.time_bits, ref.time_bits) << label;
    ASSERT_EQ(cand.g_final.size(), ref.g_final.size()) << label;
    for (size_t is = 0; is < cand.g_final.size(); ++is) {
      assert_finite_nonzero_and_bitwise_eq(cand.g_final[is], ref.g_final[is], label);
    }
    assert_finite_nonzero_and_bitwise_eq(cand.phi, ref.phi, label);
    if (em) {
      assert_finite_nonzero_and_bitwise_eq(cand.apar, ref.apar, label);
      assert_finite_nonzero_and_bitwise_eq(cand.bpar, ref.bpar, label);
    } else {
      EXPECT_EQ(std::memcmp(cand.apar.data(), ref.apar.data(), cand.apar.size() * sizeof(cuComplex)), 0) << label;
      EXPECT_EQ(std::memcmp(cand.bpar.data(), ref.bpar.data(), cand.bpar.size() * sizeof(cuComplex)), 0) << label;
    }
    EXPECT_EQ(cand.phi2_t_bits, ref.phi2_t_bits) << label << " Phi2_t";
    EXPECT_EQ(cand.heat_st_bits, ref.heat_st_bits) << label << " TurbulentHeating_st";
    EXPECT_EQ(cand.wg_st_bits, ref.wg_st_bits) << label << " Wg_st";
    EXPECT_EQ(cand.big_phi_bits, ref.big_phi_bits) << label << " Phi";
    EXPECT_EQ(cand.big_density_bits, ref.big_density_bits) << label << " Density";
    EXPECT_EQ(cand.big_tpar_bits, ref.big_tpar_bits) << label << " Tpar";
    EXPECT_EQ(cand.big_pdens_bits, ref.big_pdens_bits) << label << " ParticleDensity";
  };

  verify_case("LinearRK4+StepGraph collisionless EM adaptive-dt",
              make_linear_rk4_gpu_deck(2, /*collisions_on=*/false, /*boltzmann_elec=*/false, /*em=*/true, /*fixed_dt=*/false),
              /*em=*/true);
  verify_case("LinearRK4+StepGraph collisional EM fixed-dt",
              make_linear_rk4_gpu_deck(2, /*collisions_on=*/true, /*boltzmann_elec=*/false, /*em=*/true, /*fixed_dt=*/true),
              /*em=*/true);
  verify_case("LinearRK4+StepGraph Boltzmann-electron ES fixed-dt",
              make_linear_rk4_gpu_deck(1, /*collisions_on=*/false, /*boltzmann_elec=*/true, /*em=*/false, /*fixed_dt=*/true),
              /*em=*/false);
#endif
}

#if !defined(__HIPCC__)
std::string make_nonlinear_fixed_dt_gpu_deck(const char* scheme, int nxy, int nspecies, bool collisions_on,
                                             bool boltzmann_elec, bool em)
{
  const std::string vnewk_str = collisions_on ? "0.02" : "0.0";
  std::string sp_block;
  if (nspecies == 1) {
    sp_block =
        "[species]\n z = [1.0]\n mass = [1.0]\n dens = [1.0]\n temp = [1.0]\n"
        " tprim = [2.5]\n fprim = [0.9]\n vnewk = [" + vnewk_str + "]\n type = [\"ion\"]\n"
        "[Boltzmann]\n add_Boltzmann_species = " + std::string(boltzmann_elec ? "true" : "false") +
        "\n Boltzmann_type = \"electrons\"\n tau_fac = 1.0\n"
        "[Physics]\n nonlinear_mode = true\n beta = 0.0\n";
  } else {
    sp_block =
        "[species]\n z = [1.0, -1.0]\n mass = [1.0, 2.7e-4]\n dens = [1.0, 1.0]\n temp = [1.0, 1.0]\n"
        " tprim = [2.5, 2.2]\n fprim = [0.9, 0.9]\n vnewk = [" + vnewk_str + ", " + vnewk_str +
        "]\n type = [\"ion\", \"electron\"]\n"
        "[Boltzmann]\n add_Boltzmann_species = false\n"
        "[Physics]\n nonlinear_mode = true\n" +
        std::string(em ? " beta = 0.01\n fapar = 1.0\n fbpar = 1.0\n" : " beta = 0.0\n");
  }
  return std::string("[Dimensions]\n ntheta = 8\n nperiod = 1\n ny = ") + std::to_string(nxy) +
         "\n nx = " + std::to_string(nxy) + "\n nhermite = 4\n nlaguerre = 2\n nspecies = " +
         std::to_string(nspecies) + "\n"
         "[Domain]\n y0 = 10.0\n x0 = 10.0\n boundary = \"linked\"\n"
         "[Time]\n dt = 0.005\n fixed_dt = true\n scheme = \"" + std::string(scheme) + "\"\n nstep = 4\n t_max = 10.0\n"
         "[Initialization]\n ikpar_init = 0\n init_field = \"density\"\n init_amp = 1.0e-3\n"
         "[Forcing]\n"
         "[Dissipation]\n coll_conservation = true\n hypercollisions = true\n hyper = true\n D_hyper = 0.05\n"
         "[Geometry]\n geo_option = \"s-alpha\"\n qinp = 1.4\n shat = 0.8\n" +
         sp_block +
         "[Diagnostics]\n nwrite = 1\n nwrite_big = 1\n fluxes = true\n omega = false\n"
         " fields = true\n moments = true\n free_energy = true\n";
}

LinearGraphOutputs run_nonlinear_fixed_dt_graph_case(const std::string& deck_body, bool use_poisoned_arena_and_graph,
                                                     bool expect_fused)
{
  DeckFile file(deck_body);
  Parameters pars(0, 1, MPI_COMM_SELF);
  pars.parallel_io = false;
  pars.get_nml_vars(file.name());
  EXPECT_TRUE(pars.fixed_dt);
  Grids grids(&pars);
  S_alpha_geo geo(&pars, &grids);

  ScratchArena arena(/*poison_override=*/true);
  PhaseCursor* rhs_cursor = nullptr;
  PhaseCursor* cw_cursor = nullptr;
  ScratchArena* arena_ptr = nullptr;
  if (use_poisoned_arena_and_graph) {
    Linear_GK::reserve_scratch(&pars, &grids, arena.cursor(ScratchPhase::rhs));
    Nonlinear_GK::reserve_scratch(&pars, &grids, &arena);
    Solver_GK::reserve_scratch(&pars, &grids, arena.cursor(ScratchPhase::rhs));
    Diagnostics_GK::reserve_scratch(&pars, &grids, arena.cursor(ScratchPhase::cfl_write));
    arena.allocate();
    rhs_cursor = &arena.cursor(ScratchPhase::rhs);
    cw_cursor = &arena.cursor(ScratchPhase::cfl_write);
    arena_ptr = &arena;
  }

  auto* linear = new Linear_GK(&pars, &grids, &geo, rhs_cursor);
  auto* nonlinear = new Nonlinear_GK(&pars, &grids, &geo, arena_ptr);
  auto* solver_gk = new Solver_GK(&pars, &grids, &geo, rhs_cursor);
  UncapturedSolverWrapper uncaptured_solver(*solver_gk);
  Solver* solver_for_stepper =
      use_poisoned_arena_and_graph ? static_cast<Solver*>(solver_gk) : static_cast<Solver*>(&uncaptured_solver);
  auto* diagnostics = new Diagnostics_GK(&pars, &grids, &geo, linear, nonlinear, cw_cursor);
  if (use_poisoned_arena_and_graph) arena.seal();

  EXPECT_EQ(FusedNL::supported(&pars, &grids), expect_fused);
  EXPECT_TRUE(linear->rhs_capturable());
  EXPECT_TRUE(nonlinear->nlps_capturable());
  EXPECT_TRUE(solver_gk->field_solve_capturable());

  RungeKutta3* rk3 = (pars.scheme_opt == Tmethod::rk3)
                         ? new RungeKutta3(linear, nonlinear, solver_for_stepper, &pars, &grids, nullptr, nullptr, pars.dt)
                         : nullptr;
  RungeKutta4* rk4 = (pars.scheme_opt != Tmethod::rk3)
                         ? new RungeKutta4(linear, nonlinear, solver_for_stepper, &pars, &grids, nullptr, nullptr, pars.dt)
                         : nullptr;

  std::vector<std::unique_ptr<MomentsG>> g_owned(static_cast<size_t>(grids.Nspecies));
  std::vector<MomentsG*> g_ptrs(static_cast<size_t>(grids.Nspecies), nullptr);
  for (int is = 0; is < grids.Nspecies; ++is) {
    g_owned[static_cast<size_t>(is)] = std::make_unique<MomentsG>(&pars, &grids, is);
    g_ptrs[static_cast<size_t>(is)] = g_owned[static_cast<size_t>(is)].get();
    init_masked_evolved_state(g_ptrs[static_cast<size_t>(is)], grids, is + 41);
  }
  Fields fields(&pars, &grids, pars.fapar > 0.0f);

  if (use_poisoned_arena_and_graph) arena.poison_async(0);
  solver_gk->fieldSolve(g_ptrs.data(), &fields);

  auto step_dt = [&]() { return rk3 ? rk3->get_dt() : rk4->get_dt(); };
  auto step_adv = [&](double* t) { return rk3 ? rk3->advance(t, g_ptrs.data(), &fields) : rk4->advance(t, g_ptrs.data(), &fields); };

  double time = 0.0;
  for (int step = 0; step < 3; ++step) {
    if (use_poisoned_arena_and_graph) arena.poison_async(0);
    diagnostics->loop(g_ptrs.data(), &fields, step_dt(), step, time);
    if (use_poisoned_arena_and_graph) arena.poison_async(0);
    EXPECT_TRUE(step_adv(&time));
  }
  if (use_poisoned_arena_and_graph) arena.poison_async(0);
  diagnostics->loop(g_ptrs.data(), &fields, step_dt(), 3, time);
  (void)checkCuda(cudaDeviceSynchronize());

  LinearGraphOutputs out;
  for (int is = 0; is < grids.Nspecies; ++is) {
    out.g_final.push_back(copy_interior(g_ptrs[static_cast<size_t>(is)], grids));
  }
  out.phi = copy_field(fields.phi, grids);
  out.apar = copy_field(fields.apar, grids);
  out.bpar = copy_field(fields.bpar, grids);
  std::memcpy(&out.time_bits, &time, sizeof(double));
  out.captures = rk3 ? rk3->step_captures() : rk4->step_captures();

  delete rk3;
  delete rk4;
  delete diagnostics;
  delete linear;
  delete nonlinear;
  delete solver_gk;

  out.phi2_t_bits = read_nc_float_var_bits(file.out_nc_path(), "Diagnostics", "Phi2_t");
  out.heat_st_bits = read_nc_float_var_bits(file.out_nc_path(), "Diagnostics", "TurbulentHeating_st");
  out.wg_st_bits = read_nc_float_var_bits(file.out_nc_path(), "Diagnostics", "Wg_st");
  out.big_phi_bits = read_nc_float_var_bits(file.big_nc_path(), "Diagnostics", "Phi");
  out.big_density_bits = read_nc_float_var_bits(file.big_nc_path(), "Diagnostics", "Density");
  out.big_tpar_bits = read_nc_float_var_bits(file.big_nc_path(), "Diagnostics", "Tpar");
  out.big_pdens_bits = read_nc_float_var_bits(file.big_nc_path(), "Diagnostics", "ParticleDensity");
  return out;
}
#endif

TEST(M2ScratchArenaGPU, NonlinearFixedDtStepGraphAndDiagnosticsZeroULPUnderPoison)
{
#if defined(__HIPCC__)
  GTEST_SKIP() << "StepGraph capture is CUDA-only until ROCm receipt (timestepper.h)";
#else
  auto verify_case = [](const char* label, const std::string& deck_body, bool expect_fused, bool em) {
    const LinearGraphOutputs ref = run_nonlinear_fixed_dt_graph_case(deck_body, false, expect_fused);
    const LinearGraphOutputs cand = run_nonlinear_fixed_dt_graph_case(deck_body, true, expect_fused);
    EXPECT_EQ(ref.captures, 0) << label;
    EXPECT_EQ(cand.captures, 1) << label;
    EXPECT_EQ(cand.time_bits, ref.time_bits) << label;
    ASSERT_EQ(cand.g_final.size(), ref.g_final.size()) << label;
    for (size_t is = 0; is < cand.g_final.size(); ++is) {
      assert_finite_nonzero_and_bitwise_eq(cand.g_final[is], ref.g_final[is], label);
    }
    assert_finite_nonzero_and_bitwise_eq(cand.phi, ref.phi, label);
    if (em) {
      assert_finite_nonzero_and_bitwise_eq(cand.apar, ref.apar, label);
      assert_finite_nonzero_and_bitwise_eq(cand.bpar, ref.bpar, label);
    } else {
      EXPECT_EQ(std::memcmp(cand.apar.data(), ref.apar.data(), cand.apar.size() * sizeof(cuComplex)), 0) << label;
      EXPECT_EQ(std::memcmp(cand.bpar.data(), ref.bpar.data(), cand.bpar.size() * sizeof(cuComplex)), 0) << label;
    }
    EXPECT_EQ(cand.phi2_t_bits, ref.phi2_t_bits) << label << " Phi2_t";
    EXPECT_EQ(cand.heat_st_bits, ref.heat_st_bits) << label << " TurbulentHeating_st";
    EXPECT_EQ(cand.wg_st_bits, ref.wg_st_bits) << label << " Wg_st";
    EXPECT_EQ(cand.big_phi_bits, ref.big_phi_bits) << label << " Phi";
    EXPECT_EQ(cand.big_density_bits, ref.big_density_bits) << label << " Density";
    EXPECT_EQ(cand.big_tpar_bits, ref.big_tpar_bits) << label << " Tpar";
    EXPECT_EQ(cand.big_pdens_bits, ref.big_pdens_bits) << label << " ParticleDensity";
  };

  verify_case("NonlinearFixedDt+StepGraph rk3 FusedNL Boltzmann-electron ES",
              make_nonlinear_fixed_dt_gpu_deck("rk3", 32, 1, /*collisions_on=*/false, /*boltzmann_elec=*/true, /*em=*/false),
              /*expect_fused=*/true, /*em=*/false);
  verify_case("NonlinearFixedDt+StepGraph rk3 FusedNL collisional EM",
              make_nonlinear_fixed_dt_gpu_deck("rk3", 32, 2, /*collisions_on=*/true, /*boltzmann_elec=*/false, /*em=*/true),
              /*expect_fused=*/true, /*em=*/true);
  verify_case("NonlinearFixedDt+StepGraph rk4 real-space fallback collisionless EM",
              make_nonlinear_fixed_dt_gpu_deck("rk4", 16, 2, /*collisions_on=*/false, /*boltzmann_elec=*/false, /*em=*/true),
              /*expect_fused=*/false, /*em=*/true);
#endif
}

#if !defined(__HIPCC__)
std::string make_nonlinear_adaptive_dt_gpu_deck(const char* scheme, int nxy, int nspecies, bool collisions_on,
                                                bool boltzmann_elec, bool em)
{
  const std::string vnewk_str = collisions_on ? "0.02" : "0.0";
  std::string sp_block;
  if (nspecies == 1) {
    sp_block =
        "[species]\n z = [1.0]\n mass = [1.0]\n dens = [1.0]\n temp = [1.0]\n"
        " tprim = [2.5]\n fprim = [0.9]\n vnewk = [" + vnewk_str + "]\n type = [\"ion\"]\n"
        "[Boltzmann]\n add_Boltzmann_species = " + std::string(boltzmann_elec ? "true" : "false") +
        "\n Boltzmann_type = \"electrons\"\n tau_fac = 1.0\n"
        "[Physics]\n nonlinear_mode = true\n beta = 0.0\n";
  } else {
    sp_block =
        "[species]\n z = [1.0, -1.0]\n mass = [1.0, 2.7e-4]\n dens = [1.0, 1.0]\n temp = [1.0, 1.0]\n"
        " tprim = [2.5, 2.2]\n fprim = [0.9, 0.9]\n vnewk = [" + vnewk_str + ", " + vnewk_str +
        "]\n type = [\"ion\", \"electron\"]\n"
        "[Boltzmann]\n add_Boltzmann_species = false\n"
        "[Physics]\n nonlinear_mode = true\n" +
        std::string(em ? " beta = 0.01\n fapar = 1.0\n fbpar = 1.0\n" : " beta = 0.0\n");
  }
  return std::string("[Dimensions]\n ntheta = 8\n nperiod = 1\n ny = ") + std::to_string(nxy) +
         "\n nx = " + std::to_string(nxy) + "\n nhermite = 4\n nlaguerre = 2\n nspecies = " +
         std::to_string(nspecies) + "\n"
         "[Domain]\n y0 = 10.0\n x0 = 10.0\n boundary = \"linked\"\n"
         "[Time]\n dt = 0.05\n dt_min = 1.0e-7\n dt_max = 1.0\n cfl = 0.5\n fixed_dt = false\n scheme = \"" +
         std::string(scheme) + "\"\n nstep = 4\n t_max = 100.0\n"
         "[Initialization]\n ikpar_init = 0\n init_field = \"density\"\n init_amp = 1.0e-3\n"
         "[Forcing]\n"
         "[Dissipation]\n coll_conservation = true\n hypercollisions = true\n hyper = true\n D_hyper = 0.05\n"
         "[Geometry]\n geo_option = \"s-alpha\"\n qinp = 1.4\n shat = 0.8\n" +
         sp_block +
         "[Diagnostics]\n nwrite = 1\n nwrite_big = 1\n fluxes = true\n omega = false\n"
         " fields = true\n moments = true\n free_energy = true\n";
}

struct AdaptiveNonlinearGraphOutputs {
  LinearGraphOutputs base;
  std::vector<double> dt_history;
  std::vector<uint64_t> dt_history_bits;
  std::vector<uint32_t> big_phixy_bits;
  std::vector<uint32_t> big_densityxy_bits;
};

AdaptiveNonlinearGraphOutputs run_nonlinear_adaptive_dt_graph_case(const std::string& deck_body,
                                                                   bool use_poisoned_arena_and_graph,
                                                                   bool expect_fused)
{
  DeckFile file(deck_body);
  Parameters pars(0, 1, MPI_COMM_SELF);
  pars.parallel_io = false;
  pars.get_nml_vars(file.name());
  EXPECT_FALSE(pars.fixed_dt);
  Grids grids(&pars);
  S_alpha_geo geo(&pars, &grids);

  ScratchArena arena(/*poison_override=*/true);
  PhaseCursor* rhs_cursor = nullptr;
  PhaseCursor* cw_cursor = nullptr;
  ScratchArena* arena_ptr = nullptr;
  if (use_poisoned_arena_and_graph) {
    Linear_GK::reserve_scratch(&pars, &grids, arena.cursor(ScratchPhase::rhs));
    Nonlinear_GK::reserve_scratch(&pars, &grids, &arena);
    Solver_GK::reserve_scratch(&pars, &grids, arena.cursor(ScratchPhase::rhs));
    Diagnostics_GK::reserve_scratch(&pars, &grids, arena.cursor(ScratchPhase::cfl_write));
    arena.allocate();
    rhs_cursor = &arena.cursor(ScratchPhase::rhs);
    cw_cursor = &arena.cursor(ScratchPhase::cfl_write);
    arena_ptr = &arena;
  }

  auto* linear = new Linear_GK(&pars, &grids, &geo, rhs_cursor);
  auto* nonlinear = new Nonlinear_GK(&pars, &grids, &geo, arena_ptr);
  auto* solver_gk = new Solver_GK(&pars, &grids, &geo, rhs_cursor);
  UncapturedSolverWrapper uncaptured_solver(*solver_gk);
  Solver* solver_for_stepper =
      use_poisoned_arena_and_graph ? static_cast<Solver*>(solver_gk) : static_cast<Solver*>(&uncaptured_solver);
  auto* diagnostics = new Diagnostics_GK(&pars, &grids, &geo, linear, nonlinear, cw_cursor);
  if (use_poisoned_arena_and_graph) arena.seal();

  EXPECT_EQ(FusedNL::supported(&pars, &grids), expect_fused);
  EXPECT_TRUE(linear->rhs_capturable());
  EXPECT_TRUE(nonlinear->nlps_capturable());
  EXPECT_TRUE(nonlinear->cfl_capturable());
  EXPECT_TRUE(solver_gk->field_solve_capturable());

  RungeKutta3* rk3 = (pars.scheme_opt == Tmethod::rk3)
                         ? new RungeKutta3(linear, nonlinear, solver_for_stepper, &pars, &grids, nullptr, nullptr, pars.dt)
                         : nullptr;
  RungeKutta4* rk4 = (pars.scheme_opt != Tmethod::rk3)
                         ? new RungeKutta4(linear, nonlinear, solver_for_stepper, &pars, &grids, nullptr, nullptr, pars.dt)
                         : nullptr;

  std::vector<std::unique_ptr<MomentsG>> g_owned(static_cast<size_t>(grids.Nspecies));
  std::vector<MomentsG*> g_ptrs(static_cast<size_t>(grids.Nspecies), nullptr);
  // Use amp_scale = 25.0f so real-space nonlinear ExB/flutter velocities dominate omega_linear and dt adapts
  // dynamically inside (dt_min, dt_max) on every step.
  for (int is = 0; is < grids.Nspecies; ++is) {
    g_owned[static_cast<size_t>(is)] = std::make_unique<MomentsG>(&pars, &grids, is);
    g_ptrs[static_cast<size_t>(is)] = g_owned[static_cast<size_t>(is)].get();
    init_masked_evolved_state(g_ptrs[static_cast<size_t>(is)], grids, is + 61, 25.0f);
  }
  Fields fields(&pars, &grids, pars.fapar > 0.0f);

  if (use_poisoned_arena_and_graph) arena.poison_async(0);
  solver_gk->fieldSolve(g_ptrs.data(), &fields);

  auto step_dt = [&]() { return rk3 ? rk3->get_dt() : rk4->get_dt(); };
  auto step_adv = [&](double* t) { return rk3 ? rk3->advance(t, g_ptrs.data(), &fields) : rk4->advance(t, g_ptrs.data(), &fields); };

  AdaptiveNonlinearGraphOutputs out;
  double time = 0.0;
  for (int step = 0; step < 4; ++step) {
    if (use_poisoned_arena_and_graph) arena.poison_async(0);
    diagnostics->loop(g_ptrs.data(), &fields, step_dt(), step, time);
    if (use_poisoned_arena_and_graph) arena.poison_async(0);
    EXPECT_TRUE(step_adv(&time));
    const double cur_dt = step_dt();
    uint64_t dt_bits = 0;
    std::memcpy(&dt_bits, &cur_dt, sizeof(double));
    out.dt_history.push_back(cur_dt);
    out.dt_history_bits.push_back(dt_bits);
  }
  if (use_poisoned_arena_and_graph) arena.poison_async(0);
  diagnostics->loop(g_ptrs.data(), &fields, step_dt(), 4, time);
  (void)checkCuda(cudaDeviceSynchronize());

  for (int is = 0; is < grids.Nspecies; ++is) {
    out.base.g_final.push_back(copy_interior(g_ptrs[static_cast<size_t>(is)], grids));
  }
  out.base.phi = copy_field(fields.phi, grids);
  out.base.apar = copy_field(fields.apar, grids);
  out.base.bpar = copy_field(fields.bpar, grids);
  std::memcpy(&out.base.time_bits, &time, sizeof(double));
  out.base.captures = rk3 ? rk3->step_captures() : rk4->step_captures();

  delete rk3;
  delete rk4;
  delete diagnostics;
  delete linear;
  delete nonlinear;
  delete solver_gk;

  out.base.phi2_t_bits = read_nc_float_var_bits(file.out_nc_path(), "Diagnostics", "Phi2_t");
  out.base.heat_st_bits = read_nc_float_var_bits(file.out_nc_path(), "Diagnostics", "TurbulentHeating_st");
  out.base.wg_st_bits = read_nc_float_var_bits(file.out_nc_path(), "Diagnostics", "Wg_st");
  out.base.big_phi_bits = read_nc_float_var_bits(file.big_nc_path(), "Diagnostics", "Phi");
  out.big_phixy_bits = read_nc_float_var_bits(file.big_nc_path(), "Diagnostics", "PhiXY");
  out.base.big_density_bits = read_nc_float_var_bits(file.big_nc_path(), "Diagnostics", "Density");
  out.big_densityxy_bits = read_nc_float_var_bits(file.big_nc_path(), "Diagnostics", "DensityXY");
  out.base.big_tpar_bits = read_nc_float_var_bits(file.big_nc_path(), "Diagnostics", "Tpar");
  out.base.big_pdens_bits = read_nc_float_var_bits(file.big_nc_path(), "Diagnostics", "ParticleDensity");
  return out;
}
#endif

TEST(M2ScratchArenaGPU, NonlinearAdaptiveDtStepGraphAndDiagnosticsZeroULPUnderPoison)
{
#if defined(__HIPCC__)
  GTEST_SKIP() << "StepGraph capture is CUDA-only until ROCm receipt (timestepper.h)";
#else
  // dt_varies: whether the deck's ExB term sets dt within the four steps, so dt changes between replays. In the
  // electrostatic Boltzmann-electron deck the linear CFL terms bound dt at all four steps (init_amp 1e-3; A100 job
  // 61261707: dt 1.563e-02 at steps 1-4), so its dt stays constant; the three electromagnetic decks cover a dt that
  // changes between replays.
  auto verify_case = [](const char* label, const std::string& deck_body, bool expect_fused, bool em, bool dt_varies) {
    const AdaptiveNonlinearGraphOutputs ref = run_nonlinear_adaptive_dt_graph_case(deck_body, false, expect_fused);
    const AdaptiveNonlinearGraphOutputs cand = run_nonlinear_adaptive_dt_graph_case(deck_body, true, expect_fused);
    EXPECT_EQ(ref.base.captures, 0) << label;
    EXPECT_EQ(cand.base.captures, 1) << label;
    ASSERT_EQ(cand.dt_history.size(), 4u) << label;
    EXPECT_EQ(cand.dt_history_bits, ref.dt_history_bits) << label << " adaptive dt_history 0-ULP mismatch";
    for (size_t s = 0; s < cand.dt_history.size(); ++s) {
      EXPECT_TRUE(is_finite_f64_bits(cand.dt_history[s])) << label << " non-finite dt at step " << s;
      EXPECT_GT(cand.dt_history[s], 1.0e-7) << label << " dt clamped to dt_min at step " << s;
      EXPECT_LT(cand.dt_history[s], 1.0) << label << " dt clamped to dt_max at step " << s;
    }
    if (dt_varies) {
      EXPECT_NE(cand.dt_history_bits[0], cand.dt_history_bits[1])
          << label << " adaptive dt did not vary dynamically across steps";
    }
    EXPECT_EQ(cand.base.time_bits, ref.base.time_bits) << label;
    ASSERT_EQ(cand.base.g_final.size(), ref.base.g_final.size()) << label;
    for (size_t is = 0; is < cand.base.g_final.size(); ++is) {
      assert_finite_nonzero_and_bitwise_eq(cand.base.g_final[is], ref.base.g_final[is], label);
    }
    assert_finite_nonzero_and_bitwise_eq(cand.base.phi, ref.base.phi, label);
    if (em) {
      assert_finite_nonzero_and_bitwise_eq(cand.base.apar, ref.base.apar, label);
      assert_finite_nonzero_and_bitwise_eq(cand.base.bpar, ref.base.bpar, label);
    } else {
      EXPECT_EQ(std::memcmp(cand.base.apar.data(), ref.base.apar.data(), cand.base.apar.size() * sizeof(cuComplex)), 0)
          << label;
      EXPECT_EQ(std::memcmp(cand.base.bpar.data(), ref.base.bpar.data(), cand.base.bpar.size() * sizeof(cuComplex)), 0)
          << label;
    }
    EXPECT_EQ(cand.base.phi2_t_bits, ref.base.phi2_t_bits) << label << " Phi2_t";
    EXPECT_EQ(cand.base.heat_st_bits, ref.base.heat_st_bits) << label << " TurbulentHeating_st";
    EXPECT_EQ(cand.base.wg_st_bits, ref.base.wg_st_bits) << label << " Wg_st";
    EXPECT_EQ(cand.base.big_phi_bits, ref.base.big_phi_bits) << label << " Phi";
    EXPECT_EQ(cand.big_phixy_bits, ref.big_phixy_bits) << label << " PhiXY";
    EXPECT_EQ(cand.base.big_density_bits, ref.base.big_density_bits) << label << " Density";
    EXPECT_EQ(cand.big_densityxy_bits, ref.big_densityxy_bits) << label << " DensityXY";
    EXPECT_EQ(cand.base.big_tpar_bits, ref.base.big_tpar_bits) << label << " Tpar";
    EXPECT_EQ(cand.base.big_pdens_bits, ref.base.big_pdens_bits) << label << " ParticleDensity";
  };

  verify_case("NonlinearAdaptiveDt+StepGraph rk3 FusedNL Boltzmann-electron ES",
              make_nonlinear_adaptive_dt_gpu_deck("rk3", 32, 1, /*collisions_on=*/false, /*boltzmann_elec=*/true, /*em=*/false),
              /*expect_fused=*/true, /*em=*/false, /*dt_varies=*/false);
  verify_case("NonlinearAdaptiveDt+StepGraph rk3 FusedNL collisional EM",
              make_nonlinear_adaptive_dt_gpu_deck("rk3", 32, 2, /*collisions_on=*/true, /*boltzmann_elec=*/false, /*em=*/true),
              /*expect_fused=*/true, /*em=*/true, /*dt_varies=*/true);
  verify_case("NonlinearAdaptiveDt+StepGraph rk4 FusedNL collisionless EM",
              make_nonlinear_adaptive_dt_gpu_deck("rk4", 32, 2, /*collisions_on=*/false, /*boltzmann_elec=*/false, /*em=*/true),
              /*expect_fused=*/true, /*em=*/true, /*dt_varies=*/true);
  verify_case("NonlinearAdaptiveDt+StepGraph rk4 real-space fallback collisionless EM",
              make_nonlinear_adaptive_dt_gpu_deck("rk4", 16, 2, /*collisions_on=*/false, /*boltzmann_elec=*/false, /*em=*/true),
              /*expect_fused=*/false, /*em=*/true, /*dt_varies=*/true);
#endif
}

struct SplitRunOutputs {
  std::vector<cuComplex> g_final;
  std::vector<cuComplex> phi_final;
  std::vector<cuComplex> apar_final;
  uint64_t wmax_bits[2]{};
};

SplitRunOutputs run_multi_rank_deck(const std::string& deck_body, bool use_poisoned_arena, int iproc, int nprocs,
                                    int expect_m_ghost, bool expect_kz_ghost_slabs = false)
{
  DeckFile file(deck_body);
  Parameters pars(iproc, nprocs, MPI_COMM_WORLD);
  pars.parallel_io = false;
  pars.get_nml_vars(file.name());
  Grids grids(&pars);
  EXPECT_EQ(grids.m_ghost, expect_m_ghost);
  S_alpha_geo geo(&pars, &grids);
#if !defined(__HIPCC__)
  EXPECT_TRUE(FusedNL::supported(&pars, &grids));
#endif

  ScratchArena arena(/*poison_override=*/true);
  PhaseCursor* rhs_cursor = nullptr;
  ScratchArena* arena_ptr = nullptr;
  if (use_poisoned_arena) {
    Linear_GK::reserve_scratch(&pars, &grids, arena.cursor(ScratchPhase::rhs));
    Nonlinear_GK::reserve_scratch(&pars, &grids, &arena);
    Solver_GK::reserve_scratch(&pars, &grids, arena.cursor(ScratchPhase::rhs));
    if (expect_kz_ghost_slabs) {
      PhaseCursor unghosted;
      GradParallelLinked::reserve_scratch(&pars, &grids, ParallelFlows{false, true, true, true}, unghosted);
      if (pars.collisions && pars.coll_conservation) {
        const size_t spec = element_count(grids.NakyNakxNz);
        unghosted.reserve<cuComplex>(spec);
        unghosted.reserve<cuComplex>(spec);
        unghosted.reserve<cuComplex>(spec);
      }
      Solver_GK::reserve_scratch(&pars, &grids, unghosted);
      EXPECT_GT(arena.phase_bytes(ScratchPhase::rhs), unghosted.used())
          << "expected 2*kz_ghost_slabs extra Hermite slabs in GradParallelLinked::G_linked_kz";
    }
    arena.allocate();
    rhs_cursor = &arena.cursor(ScratchPhase::rhs);
    arena_ptr = &arena;
  }

  auto* linear = new Linear_GK(&pars, &grids, &geo, rhs_cursor);
  auto* nonlinear = new Nonlinear_GK(&pars, &grids, &geo, arena_ptr);
  auto* solver = new Solver_GK(&pars, &grids, &geo, rhs_cursor);
  if (use_poisoned_arena) arena.seal();
  auto* ts = new RungeKutta3(linear, nonlinear, solver, &pars, &grids, nullptr, nullptr, pars.dt);

  std::vector<std::unique_ptr<MomentsG>> g_owned(static_cast<size_t>(grids.Nspecies));
  std::vector<MomentsG*> g_ptrs(static_cast<size_t>(grids.Nspecies), nullptr);
  for (int is = 0; is < grids.Nspecies; ++is) {
    const int is_glob = grids.is_lo + is;
    g_owned[static_cast<size_t>(is)] = std::make_unique<MomentsG>(&pars, &grids, is_glob);
    g_ptrs[static_cast<size_t>(is)] = g_owned[static_cast<size_t>(is)].get();
    init_masked_evolved_state(g_ptrs[static_cast<size_t>(is)], grids, is_glob + 21);
  }
  Fields fields(&pars, &grids, pars.fapar > 0.0f);

  if (use_poisoned_arena) arena.poison_async(0);
  solver->fieldSolve(g_ptrs.data(), &fields);

  if (use_poisoned_arena) arena.poison_async(0);
  double wmax[2] = {0.0, 0.0};
  nonlinear->get_max_frequency(&fields, wmax);

  double time = 0.0;
  for (int step = 0; step < 2; ++step) {
    if (use_poisoned_arena) arena.poison_async(0);
    EXPECT_TRUE(ts->advance(&time, g_ptrs.data(), &fields));
  }
  (void)checkCuda(cudaDeviceSynchronize());

  SplitRunOutputs out;
  out.g_final = copy_interior(g_ptrs[0], grids);
  out.phi_final = copy_field(fields.phi, grids);
  out.apar_final = copy_field(fields.apar, grids);
  std::memcpy(&out.wmax_bits[0], &wmax[0], sizeof(double));
  std::memcpy(&out.wmax_bits[1], &wmax[1], sizeof(double));

  delete ts;
  delete linear;
  delete nonlinear;
  delete solver;
  return out;
}

TEST(M2ScratchArenaGPU, MultiRankSpeciesAndHermiteSplitEMZeroULPUnderPoison)
{
  int iproc = 0, nprocs = 1;
  MPI_Comm_rank(MPI_COMM_WORLD, &iproc);
  MPI_Comm_size(MPI_COMM_WORLD, &nprocs);
  if (nprocs == 1) {
    GTEST_SKIP() << "needs 2 or 4 MPI ranks (e.g. srun -n2 --gpus=2 ./test_m2_scratch_arena)";
  }
  ASSERT_TRUE(nprocs == 2 || nprocs == 4) << "expected 2 or 4 MPI ranks for even Nm=8 split";

  // Subcase A: 2-species kinetic EM (species split at nprocs=2; species + Hermite split at nprocs=4).
  {
    const std::string deck_2sp =
        make_gpu_deck(32, 32, 8, 2, 8, 2, /*collisions=*/true, /*boltz=*/false,
                      /*fields=*/false, /*moms=*/false, /*fluxes=*/false);
    const int expect_ghost = (nprocs > 2) ? 2 : 0;
    const SplitRunOutputs ref = run_multi_rank_deck(deck_2sp, false, iproc, nprocs, expect_ghost);
    const SplitRunOutputs cand = run_multi_rank_deck(deck_2sp, true, iproc, nprocs, expect_ghost);
    assert_finite_nonzero_and_bitwise_eq(cand.g_final, ref.g_final, "MultiRank 2sp EM G_final");
    assert_finite_nonzero_and_bitwise_eq(cand.phi_final, ref.phi_final, "MultiRank 2sp EM phi");
    assert_finite_nonzero_and_bitwise_eq(cand.apar_final, ref.apar_final, "MultiRank 2sp EM apar");
    EXPECT_EQ(cand.wmax_bits[0], ref.wmax_bits[0]);
    EXPECT_EQ(cand.wmax_bits[1], ref.wmax_bits[1]);
  }

  // Subcase B: 1-species kinetic-electron + Boltzmann-ion EM (Hermite split at both nprocs=2 and nprocs=4).
  {
    const std::string deck_hermite = make_hermite_split_em_deck(32, 32, 8, 2, 8);
    const SplitRunOutputs ref = run_multi_rank_deck(deck_hermite, false, iproc, nprocs, /*expect_m_ghost=*/2);
    const SplitRunOutputs cand = run_multi_rank_deck(deck_hermite, true, iproc, nprocs, /*expect_m_ghost=*/2);
    assert_finite_nonzero_and_bitwise_eq(cand.g_final, ref.g_final, "MultiRank Hermite-split EM G_final");
    assert_finite_nonzero_and_bitwise_eq(cand.phi_final, ref.phi_final, "MultiRank Hermite-split EM phi");
    assert_finite_nonzero_and_bitwise_eq(cand.apar_final, ref.apar_final, "MultiRank Hermite-split EM apar");
    EXPECT_EQ(cand.wmax_bits[0], ref.wmax_bits[0]);
    EXPECT_EQ(cand.wmax_bits[1], ref.wmax_bits[1]);
  }

  // Subcase C: 1-species kinetic-ion (mass = 1.0, vt = 1.0 <= 1.5) + Boltzmann-electron ES (Hermite split at both
  // nprocs=2 and nprocs=4: exercises GradParallelLinked 2*kz_ghost_slabs + Solver_GK::nbar_tmp + Solver_GK::tmp).
  {
    const std::string deck_ion_hermite =
        make_gpu_deck(32, 32, 8, 2, 8, 1, /*collisions=*/true, /*boltz=*/true,
                      /*fields=*/false, /*moms=*/false, /*fluxes=*/false);
    const SplitRunOutputs ref =
        run_multi_rank_deck(deck_ion_hermite, false, iproc, nprocs, /*expect_m_ghost=*/2, /*expect_kz_ghost_slabs=*/true);
    const SplitRunOutputs cand =
        run_multi_rank_deck(deck_ion_hermite, true, iproc, nprocs, /*expect_m_ghost=*/2, /*expect_kz_ghost_slabs=*/true);
    assert_finite_nonzero_and_bitwise_eq(cand.g_final, ref.g_final, "MultiRank Hermite-split kz_operator ion G_final");
    assert_finite_nonzero_and_bitwise_eq(cand.phi_final, ref.phi_final, "MultiRank Hermite-split kz_operator ion phi");
    EXPECT_EQ(cand.wmax_bits[0], ref.wmax_bits[0]);
    EXPECT_EQ(cand.wmax_bits[1], ref.wmax_bits[1]);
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
    (void)checkCuda(cudaSetDevice(iproc % ndev));
  }
  gx_init_file_io();
  const int status = RUN_ALL_TESTS();
  MPI_Finalize();
  return status;
}
