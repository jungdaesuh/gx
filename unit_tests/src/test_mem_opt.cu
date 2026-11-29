// GPU 0-ULP bitwise oracle test for Track 1A memory optimizations:
//   1. FusedNL Hermite-chunk tiling vs untiled (0 ULP, memcmp == 0):
//      - Direct FusedNL::brackets + to_spectral ({assign, accumulate, onto_zero}), to_spectral_add (value & device
//        StepArg), and to_spectral_stage_end ({rebuild, add, final} x {value, device}), including RK3's in-place
//        aliasing contracts: R1 == L (Stage 1), out == G (Stage 2 in-place G_q1 update!), and out == G0 (Stage 3).
//      - Covers ES and EM (A_par flutter), even Nm (8) and odd Nm (5 -> trailing len=1 tile), MB=4 (ny=32, nl=4) and
//        MB=2 (ny=128, nl=8), NTFT PHASED geometry, and simulated Hermite-split ghost configurations (ghost_lo only,
//        ghost_hi only, both ghost_lo and ghost_hi).
//   2. End-to-end RungeKutta3::advance with B2e G_q2 elimination + forced FusedNL Hermite-chunk tiling vs untiled
//      B2e and vs base-order RK3 (separate G_q2), across fixed/adaptive dt, captured (StepGraph + StepDt) and
//      uncaptured steps, standalone and ScratchArena(/*poison_override=*/true) 0xff quiet-NaN poisoning:
//      - 1-species ES (Nm=8, tile_nm=2 and 4), 2-species collisional EM (Nm=6 and odd Nm=5, tile_nm=2), and NTFT ES.
//      - Asserts 0 ULP across every species' G, phi, apar, bpar, t, and every step's dt, plus non-vacuity checks.
#include <unistd.h>
#include <cerrno>
#include <cmath>
#include <cstddef>
#include <cstdint>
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
#include "mpi.h"
#include "parameters.h"
#include "grids.h"
#include "geometry.h"
#include "moments.h"
#include "fields.h"
#include "solver.h"
#include "linear.h"
#include "nonlinear.h"
#include "nl_fused.h"
#include "laguerre_transform.h"
#include "timestepper.h"
#include "step_dt.h"
#include "scratch_arena.h"
#include "element_count.h"

namespace {

class ScopedEnvVar {
 public:
  ScopedEnvVar(const char* name, const char* value) : name_(name)
  {
    const char* cur = std::getenv(name);
    if (cur != nullptr) {
      had_old_ = true;
      old_val_ = cur;
    }
    if (value == nullptr) unsetenv(name);
    else setenv(name, value, 1);
  }
  ~ScopedEnvVar()
  {
    if (had_old_) setenv(name_.c_str(), old_val_.c_str(), 1);
    else unsetenv(name_.c_str());
  }
  ScopedEnvVar(const ScopedEnvVar&) = delete;
  ScopedEnvVar& operator=(const ScopedEnvVar&) = delete;

 private:
  std::string name_;
  bool had_old_ = false;
  std::string old_val_;
};

class DeckFile {
 public:
  explicit DeckFile(const std::string& body)
  {
    std::string dir_template = (std::filesystem::temp_directory_path() / "gx_test_mem_opt_gpu_XXXXXX").string();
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

const std::string ION_ELECTRON_COLLISIONS =
    "[species]\n z = [1.0, -1.0]\n mass = [1.0, 2.7e-4]\n dens = [1.0, 1.0]\n temp = [1.0, 1.0]\n"
    " tprim = [2.49, 2.49]\n fprim = [0.8, 0.8]\n vnewk = [0.01, 0.01]\n type = [\"ion\", \"electron\"]\n"
    "[Boltzmann]\n add_Boltzmann_species = false\n";
const std::string ION_BOLTZMANN_ELECTRONS =
    "[species]\n z = [1.0]\n mass = [1.0]\n dens = [1.0]\n temp = [1.0]\n tprim = [2.49]\n fprim = [0.8]\n"
    " vnewk = [0.0]\n type = [\"ion\"]\n"
    "[Boltzmann]\n add_Boltzmann_species = true\n Boltzmann_type = \"electrons\"\n tau_fac = 1.0\n";
const std::string EM_PHYSICS = " beta = 0.01\n fapar = 1.0\n fbpar = 1.0\n";
const std::string ES_PHYSICS = " beta = 0.0\n";
const std::string FIXED_DT = " dt = 0.005\n fixed_dt = true\n";
const std::string ADAPTIVE_DT = " dt = 10.0\n fixed_dt = false\n cfl = 0.9\n";
const std::string WEAK_DRIFTS = " Rmaj = 100.0\n eps = 0.01\n";
const std::string NTFT_DOMAIN = " jtwist = 1\n nonTwist = true\n";

std::string make_deck(int nx, int ny, int nz, int nl, int nm, int nspecies, const std::string& physics,
                      const std::string& species, const std::string& time, const std::string& domain = "",
                      const std::string& rmaj = "")
{
  return "[Dimensions]\n ntheta = " + std::to_string(nz) + "\n nperiod = 1\n ny = " + std::to_string(ny) +
         "\n nx = " + std::to_string(nx) + "\n nhermite = " + std::to_string(nm) +
         "\n nlaguerre = " + std::to_string(nl) + "\n nspecies = " + std::to_string(nspecies) + "\n"
         "[Domain]\n y0 = 10.0\n x0 = 10.0\n boundary = \"linked\"\n" + domain +
         "[Physics]\n nonlinear_mode = true\n" + physics +
         "[Time]\n scheme = \"rk3\"\n nstep = 5\n" + time +
         "[Initialization]\n ikpar_init = 0\n init_field = \"density\"\n init_amp = 1.0e-3\n"
         "[Dissipation]\n hypercollisions = true\n hyper = true\n D_hyper = 0.05\n"
         "[Geometry]\n geo_option = \"s-alpha\"\n qinp = 1.4\n shat = 0.8\n" + rmaj + species;
}

bool all_finite(const std::vector<cuComplex>& a)
{
  for (const cuComplex& c : a) {
    for (float x : {c.x, c.y}) {
      uint32_t u = 0;
      std::memcpy(&u, &x, sizeof(u));
      if ((u & 0x7f800000u) == 0x7f800000u) return false;
    }
  }
  return true;
}

bool same_bits(const std::vector<cuComplex>& a, const std::vector<cuComplex>& b)
{
  return a.size() == b.size() && std::memcmp(a.data(), b.data(), sizeof(cuComplex) * a.size()) == 0;
}

std::string first_diff(const std::vector<cuComplex>& a, const std::vector<cuComplex>& b)
{
  for (size_t i = 0; i < a.size() && i < b.size(); ++i) {
    if (std::memcmp(&a[i], &b[i], sizeof(cuComplex)) != 0) {
      return "idx " + std::to_string(i) + ": got (" + std::to_string(a[i].x) + ", " + std::to_string(a[i].y) +
             ") vs ref (" + std::to_string(b[i].x) + ", " + std::to_string(b[i].y) + ")";
    }
  }
  return "size mismatch " + std::to_string(a.size()) + " vs " + std::to_string(b.size());
}

std::vector<cuComplex> copy_back(const cuComplex* d, size_t n)
{
  std::vector<cuComplex> h(n);
  EXPECT_EQ(cudaMemcpy(h.data(), d, sizeof(cuComplex) * n, cudaMemcpyDeviceToHost), cudaSuccess);
  return h;
}

std::vector<cuComplex> make_seeded_compact(int naky, int nakx, size_t slabs, int tag)
{
  const size_t n = static_cast<size_t>(naky) * static_cast<size_t>(nakx) * slabs;
  std::vector<cuComplex> h(n, make_cuComplex(0.0f, 0.0f));
  const int kxmax = nakx / 2;
  for (size_t s = 0; s < slabs; ++s) {
    for (int iakx = 0; iakx < nakx; ++iakx) {
      for (int iky = 0; iky < naky; ++iky) {
        if (iky == 0 && iakx == 0) continue;
        // Keep ky = 0 Hermitian in kx (iakx <-> nakx - iakx) so real-space signals are physical.
        if (iky == 0 && iakx > kxmax) {
          const cuComplex c = h[static_cast<size_t>(naky) * (static_cast<size_t>(nakx - iakx) + nakx * s)];
          h[static_cast<size_t>(naky) * (static_cast<size_t>(iakx) + nakx * s)] = make_cuComplex(c.x, -c.y);
          continue;
        }
        const float ph = 0.17f * (iky + 1) + 0.11f * (iakx + 1) + 0.29f * static_cast<float>((s % 37) + 1) +
                         0.73f * static_cast<float>(tag);
        const float amp = 0.03f / (1.0f + 0.15f * static_cast<float>(s % 19));
        h[static_cast<size_t>(iky) + static_cast<size_t>(naky) * (static_cast<size_t>(iakx) + nakx * s)] =
            make_cuComplex(amp * std::cos(ph), amp * std::sin(ph));
      }
    }
  }
  return h;
}

void seed_species_state(MomentsG* G, Grids* grids, int species_tag)
{
  const size_t n = element_count(grids->NakyNakxNz, grids->Nmoms);
  const std::vector<cuComplex> host = make_seeded_compact(grids->Naky, grids->Nakx,
                                                          element_count(grids->Nz, grids->Nmoms), species_tag + 11);
  ASSERT_EQ(host.size(), n);
  ASSERT_EQ(cudaMemcpy(G->G(), host.data(), sizeof(cuComplex) * n, cudaMemcpyHostToDevice), cudaSuccess);
}

void verify_direct_fused_tiled_case(const char* label, int nx, int ny, int nz, int nl, int nm, bool em, bool ntft,
                                    int m_lo, int nm_glob, const std::vector<int>& tile_sizes)
{
  DeckFile file(make_deck(nx, ny, nz, nl, nm, em ? 2 : 1, em ? EM_PHYSICS : ES_PHYSICS,
                          em ? ION_ELECTRON_COLLISIONS : ION_BOLTZMANN_ELECTRONS, FIXED_DT,
                          ntft ? NTFT_DOMAIN : ""));
  Parameters pars(0, 1, MPI_COMM_WORLD);
  pars.get_nml_vars(file.name());
  ASSERT_EQ(pars.fapar > 0.f, em) << label << ": EM deck must keep fapar > 0";
  Grids grids(&pars);
  S_alpha_geo geo(&pars, &grids);
  LaguerreTransform lag(&grids, grids.Nm, 0);
  setdev_laguerre_bracket(lag.get_toGrid(), lag.get_toSpectral(), grids.Nl, grids.Nj);

  FusedNL::Geometry fg = FusedNL::geometry(&pars, &grids);
  fg.m_lo = m_lo;
  fg.nm_glob = nm_glob;
  ASSERT_EQ(fg.apar, em) << label << ": FusedNL::Geometry::apar must match em";
  ASSERT_TRUE(FusedNL::supported(fg)) << label << ": geometry must be supported by FusedNL";

  const bool has_lo = fg.apar && fg.m_lo > 0;
  const bool has_hi = fg.apar && fg.m_lo + fg.nm < fg.nm_glob;
  const size_t moment_g = element_count(grids.Nakx, grids.Naky, grids.Nz, grids.Nl);
  const size_t interior_words = static_cast<size_t>(nm) * moment_g;
  const size_t total_g_moms = static_cast<size_t>(nm) + (has_lo ? 1u : 0u) + (has_hi ? 1u : 0u);
  const size_t total_g_words = total_g_moms * moment_g;
  const size_t j_words = element_count(grids.NakyNakxNz, grids.Nj);

  const std::vector<cuComplex> g_all_h =
      make_seeded_compact(grids.Naky, grids.Nakx, element_count(grids.Nz, grids.Nl) * total_g_moms, 1);
  const std::vector<cuComplex> j0chi_h = make_seeded_compact(grids.Naky, grids.Nakx, element_count(grids.Nz, grids.Nj), 2);
  const std::vector<cuComplex> j0apar_h = make_seeded_compact(grids.Naky, grids.Nakx, element_count(grids.Nz, grids.Nj), 3);
  const std::vector<cuComplex> g0_h = make_seeded_compact(grids.Naky, grids.Nakx, element_count(grids.Nz, grids.Nl, nm), 4);
  const std::vector<cuComplex> l_h = make_seeded_compact(grids.Naky, grids.Nakx, element_count(grids.Nz, grids.Nl, nm), 5);
  const std::vector<cuComplex> d_h = make_seeded_compact(grids.Naky, grids.Nakx, element_count(grids.Nz, grids.Nl, nm), 6);

  cuComplex *g_all_d = nullptr, *g_work_d = nullptr, *j0chi_d = nullptr, *j0apar_d = nullptr;
  cuComplex *g0_d = nullptr, *l_d = nullptr, *d_d = nullptr, *out_d = nullptr, *r1_d = nullptr;
  rk_arith::Scaled2* coefs_d = nullptr;
  ASSERT_EQ(cudaMalloc(&g_all_d, total_g_words * sizeof(cuComplex)), cudaSuccess);
  ASSERT_EQ(cudaMalloc(&g_work_d, total_g_words * sizeof(cuComplex)), cudaSuccess);
  ASSERT_EQ(cudaMalloc(&j0chi_d, j_words * sizeof(cuComplex)), cudaSuccess);
  ASSERT_EQ(cudaMalloc(&j0apar_d, j_words * sizeof(cuComplex)), cudaSuccess);
  ASSERT_EQ(cudaMalloc(&g0_d, interior_words * sizeof(cuComplex)), cudaSuccess);
  ASSERT_EQ(cudaMalloc(&l_d, interior_words * sizeof(cuComplex)), cudaSuccess);
  ASSERT_EQ(cudaMalloc(&d_d, interior_words * sizeof(cuComplex)), cudaSuccess);
  ASSERT_EQ(cudaMalloc(&out_d, interior_words * sizeof(cuComplex)), cudaSuccess);
  ASSERT_EQ(cudaMalloc(&r1_d, interior_words * sizeof(cuComplex)), cudaSuccess);
  ASSERT_EQ(cudaMalloc(&coefs_d, 2 * sizeof(rk_arith::Scaled2)), cudaSuccess);

  ASSERT_EQ(cudaMemcpy(g_all_d, g_all_h.data(), total_g_words * sizeof(cuComplex), cudaMemcpyHostToDevice), cudaSuccess);
  ASSERT_EQ(cudaMemcpy(j0chi_d, j0chi_h.data(), j_words * sizeof(cuComplex), cudaMemcpyHostToDevice), cudaSuccess);
  ASSERT_EQ(cudaMemcpy(j0apar_d, j0apar_h.data(), j_words * sizeof(cuComplex), cudaMemcpyHostToDevice), cudaSuccess);
  ASSERT_EQ(cudaMemcpy(g0_d, g0_h.data(), interior_words * sizeof(cuComplex), cudaMemcpyHostToDevice), cudaSuccess);
  ASSERT_EQ(cudaMemcpy(l_d, l_h.data(), interior_words * sizeof(cuComplex), cudaMemcpyHostToDevice), cudaSuccess);
  ASSERT_EQ(cudaMemcpy(d_d, d_h.data(), interior_words * sizeof(cuComplex), cudaMemcpyHostToDevice), cudaSuccess);

  const rk_arith::Scaled2 c_add = rk_arith::scaled2(1.0, 0.02 / 3.0);
  const rk_arith::Scaled2 c_k = rk_arith::scaled2(1.5, -0.5);
  const rk_arith::Scaled2 coefs_h[2] = {c_add, c_k};
  ASSERT_EQ(cudaMemcpy(coefs_d, coefs_h, sizeof(coefs_h), cudaMemcpyHostToDevice), cudaSuccess);

  cudaStream_t g_stream = nullptr, f_stream = nullptr;
  cudaEvent_t ghosts_ready = nullptr;
  ASSERT_EQ(cudaStreamCreateWithFlags(&g_stream, cudaStreamDefault), cudaSuccess);
  ASSERT_EQ(cudaStreamCreateWithFlags(&f_stream, cudaStreamDefault), cudaSuccess);
  ASSERT_EQ(cudaEventCreateWithFlags(&ghosts_ready, cudaEventDisableTiming), cudaSuccess);
  ASSERT_EQ(cudaEventRecord(ghosts_ready, 0), cudaSuccess);

  const cuComplex* const g_interior = has_lo ? g_all_d + moment_g : g_all_d;
  const float kxfac = geo.kxfac;
  const float vt = 1.35f;

  auto run_all_modes = [&](int force_tile, std::vector<std::vector<cuComplex>>& outs) {
    outs.clear();
    const std::string tile_str = std::to_string(force_tile);
    ScopedEnvVar env("GX_FUSED_NL_TILE_NM", tile_str.c_str());

    ScratchArena arena(/*poison_override=*/true);
    FusedNL::reserve_scratch(fg, arena.cursor(ScratchPhase::nlps));
    arena.allocate();
    FusedNL fused(fg, g_stream, f_stream, 0, MPI_COMM_SELF, &arena.cursor(ScratchPhase::nlps));
    arena.seal();
    if (force_tile == 0) EXPECT_EQ(fused.tile_nm(), nm) << label;
    else EXPECT_EQ(fused.tile_nm(), std::min(force_tile, nm)) << label;

    cudaEvent_t ev = (has_lo || has_hi) ? ghosts_ready : nullptr;

    // 1. to_spectral (assign, accumulate, onto_zero) after a single brackets() call (multi-call reuse contract).
    arena.poison_async(0);
    fused.brackets(g_interior, j0chi_d, em ? j0apar_d : nullptr, kxfac, vt, ev);
    for (R2CStore st : {R2CStore::assign, R2CStore::accumulate, R2CStore::onto_zero}) {
      if (st == R2CStore::accumulate) {
        ASSERT_EQ(cudaMemcpy(out_d, g0_d, interior_words * sizeof(cuComplex), cudaMemcpyDeviceToDevice), cudaSuccess);
      } else {
        ASSERT_EQ(cudaMemset(out_d, 0xff, interior_words * sizeof(cuComplex)), cudaSuccess);
      }
      fused.to_spectral(out_d, st);
      ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
      outs.push_back(copy_back(out_d, interior_words));
    }

    // 2. to_spectral_add (value & device pointer).
    for (bool dev : {false, true}) {
      ASSERT_EQ(cudaMemset(out_d, 0xff, interior_words * sizeof(cuComplex)), cudaSuccess);
      const StepArg<rk_arith::Scaled2> arg =
          dev ? StepArg<rk_arith::Scaled2>::in_device(coefs_d) : StepArg<rk_arith::Scaled2>(c_add);
      fused.to_spectral_add(g0_d, arg, out_d);
      ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
      outs.push_back(copy_back(out_d, interior_words));
    }

    // 3. to_spectral_stage_end ({rebuild, add, final} x {value, device}) with RK3's exact aliasing:
    //    - rebuild: R1 == L (in-place over Rhs)
    //    - add:     out == G (Stage 2 in-place G_q1 update — the critical aliasing test with EM + tiling!)
    //    - final:   out == G0 (Stage 3 in-place G update)
    using Kind = FusedNL::StageEnd::Kind;
    for (bool dev : {false, true}) {
      const StepArgSet<rk_arith::Scaled2, 2> add_k =
          dev ? StepArgSet<rk_arith::Scaled2, 2>::in_device({coefs_d, coefs_d + 1})
              : StepArgSet<rk_arith::Scaled2, 2>::values({c_add, c_k});

      // Stage 1: rebuild with R1 == L
      arena.poison_async(0);
      ASSERT_EQ(cudaMemcpy(r1_d, l_d, interior_words * sizeof(cuComplex), cudaMemcpyDeviceToDevice), cudaSuccess);
      ASSERT_EQ(cudaMemset(out_d, 0xff, interior_words * sizeof(cuComplex)), cudaSuccess);
      fused.brackets(g_interior, j0chi_d, em ? j0apar_d : nullptr, kxfac, vt, ev);
      fused.to_spectral_stage_end(g0_d, add_k, FusedNL::StageEnd{Kind::rebuild, r1_d, out_d, r1_d, nullptr});
      ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
      outs.push_back(copy_back(out_d, interior_words));
      outs.push_back(copy_back(r1_d, interior_words));

      // Stage 2: add with out == G (in-place over g_work_interior!)
      arena.poison_async(0);
      ASSERT_EQ(cudaMemcpy(g_work_d, g_all_d, total_g_words * sizeof(cuComplex), cudaMemcpyDeviceToDevice), cudaSuccess);
      cuComplex* const g_work_interior = has_lo ? g_work_d + moment_g : g_work_d;
      fused.brackets(g_work_interior, j0chi_d, em ? j0apar_d : nullptr, kxfac, vt, ev);
      fused.to_spectral_stage_end(g0_d, add_k, FusedNL::StageEnd{Kind::add, l_d, g_work_interior, nullptr, nullptr});
      ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
      outs.push_back(copy_back(g_work_interior, interior_words));

      // Stage 3: final with out == G0
      arena.poison_async(0);
      ASSERT_EQ(cudaMemcpy(out_d, g0_d, interior_words * sizeof(cuComplex), cudaMemcpyDeviceToDevice), cudaSuccess);
      fused.brackets(g_interior, j0chi_d, em ? j0apar_d : nullptr, kxfac, vt, ev);
      fused.to_spectral_stage_end(out_d, add_k, FusedNL::StageEnd{Kind::final, l_d, out_d, nullptr, d_d});
      ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
      outs.push_back(copy_back(out_d, interior_words));
    }
  };

  std::vector<std::vector<cuComplex>> ref_outs;
  run_all_modes(/*force_tile=*/0, ref_outs);
  ASSERT_FALSE(ref_outs.empty());
  for (size_t i = 0; i < ref_outs.size(); ++i) {
    ASSERT_TRUE(all_finite(ref_outs[i])) << label << " ref output " << i << " non-finite";
  }

  for (int tile : tile_sizes) {
    std::vector<std::vector<cuComplex>> cand_outs;
    run_all_modes(tile, cand_outs);
    ASSERT_EQ(cand_outs.size(), ref_outs.size());
    for (size_t i = 0; i < ref_outs.size(); ++i) {
      EXPECT_TRUE(same_bits(cand_outs[i], ref_outs[i]))
          << label << " tile=" << tile << " mode=" << i << " 0-ULP mismatch: " << first_diff(cand_outs[i], ref_outs[i]);
    }
  }

  // Negative control: perturbing one element of g0_d changes to_spectral_add output (checks are non-vacuous).
  ASSERT_FALSE(same_bits(ref_outs[0], g0_h)) << label << ": to_spectral output unexpectedly equals g0";

  cudaEventDestroy(ghosts_ready);
  cudaStreamDestroy(f_stream);
  cudaStreamDestroy(g_stream);
  cudaFree(coefs_d);
  cudaFree(r1_d);
  cudaFree(out_d);
  cudaFree(d_d);
  cudaFree(l_d);
  cudaFree(g0_d);
  cudaFree(j0apar_d);
  cudaFree(j0chi_d);
  cudaFree(g_work_d);
  cudaFree(g_all_d);
  EXPECT_EQ(cudaGetLastError(), cudaSuccess);
}

TEST(MemOptGPU, FusedNLTiledMatchesUntiledBitwiseESAndEM)
{
#if defined(__HIPCC__)
  GTEST_SKIP() << "FusedNL is CUDA only";
#endif
  // MB=4 ES & EM, even Nm=8 (tile=2, 4) and odd Nm=5 (tile=2 -> trailing len=1 tile)
  verify_direct_fused_tiled_case("ES 32x32 L4 M8 (MB=4)", 32, 32, 8, 4, 8, false, false, 0, 8, {2, 4});
  verify_direct_fused_tiled_case("EM 32x32 L4 M8 (MB=4)", 32, 32, 8, 4, 8, true, false, 0, 8, {2, 4});
  verify_direct_fused_tiled_case("ES 32x32 L4 M5 odd (MB=4)", 32, 32, 8, 4, 5, false, false, 0, 5, {2});
  verify_direct_fused_tiled_case("EM 32x32 L4 M5 odd (MB=4)", 32, 32, 8, 4, 5, true, false, 0, 5, {2});

  // NTFT (PHASED = true) ES & EM
  verify_direct_fused_tiled_case("ES NTFT 32x32 L4 M6", 32, 32, 8, 4, 6, false, true, 0, 6, {2, 4});
  verify_direct_fused_tiled_case("EM NTFT 32x32 L4 M6", 32, 32, 8, 4, 6, true, true, 0, 6, {2, 4});

  // Simulated multi-rank Hermite splits (ghost_lo only, ghost_hi only, both ghost_lo and ghost_hi; even & odd local Nm)
  verify_direct_fused_tiled_case("EM split ghost_hi only (m_lo=0, nm=6/12)", 32, 32, 8, 4, 6, true, false, 0, 12, {2, 4});
  verify_direct_fused_tiled_case("EM split ghost_lo only (m_lo=6, nm=6/12)", 32, 32, 8, 4, 6, true, false, 6, 12, {2, 4});
  verify_direct_fused_tiled_case("EM split both ghosts (m_lo=4, nm=5/13 odd)", 32, 32, 8, 4, 5, true, false, 4, 13, {2});

  // MB=2 shape: Ny=128, Nl=8, EM (matches 256x128x64 L8 M16 large-grid MB=2 kernel instantiation)
  verify_direct_fused_tiled_case("EM 32x128 L8 M6 (MB=2)", 32, 128, 4, 8, 6, true, false, 0, 6, {2, 4});
}

// ---------- 2. End-to-end RungeKutta3 (G_q2 omitted + tiled FusedNL) under poisoned ScratchArena ----------

class UncapturedSolver : public Solver {
 public:
  explicit UncapturedSolver(Solver& s) : s_(s) {}
  void fieldSolve(MomentsG** G, Fields* f, cudaStream_t stream) override { s_.fieldSolve(G, f, stream); }
 private:
  Solver& s_;
};

struct Rk3Result {
  std::vector<std::vector<cuComplex>> g, g_seed;
  std::vector<cuComplex> phi, apar, bpar;
  std::vector<double> dts;
  double t = 0.0;
  int captures = -1;
  bool stage_end_in_nl = false;
  size_t nlps_bytes = 0;
};

Rk3Result run_rk3(const std::string& deck, bool captured, const char* tile_env, int nsteps)
{
  ScopedEnvVar env("GX_FUSED_NL_TILE_NM", tile_env);
  Rk3Result o;
  DeckFile file(deck);
  Parameters pars(0, 1, MPI_COMM_WORLD);
  pars.get_nml_vars(file.name());
  Grids grids(&pars);
  S_alpha_geo geo(&pars, &grids);

  ScratchArena arena(/*poison_override=*/true);
  Linear_GK::reserve_scratch(&pars, &grids, arena.cursor(ScratchPhase::rhs));
  Nonlinear_GK::reserve_scratch(&pars, &grids, &arena);
  Solver_GK::reserve_scratch(&pars, &grids, arena.cursor(ScratchPhase::rhs));
  arena.allocate();
  o.nlps_bytes = arena.phase_bytes(ScratchPhase::nlps);

  Linear_GK linear(&pars, &grids, &geo, &arena.cursor(ScratchPhase::rhs));
  Nonlinear_GK nonlinear(&pars, &grids, &geo, &arena);
  Solver_GK solver(&pars, &grids, &geo, &arena.cursor(ScratchPhase::rhs));
  arena.seal();

  std::vector<std::unique_ptr<MomentsG>> G_own;
  std::vector<MomentsG*> G;
  const size_t ng = element_count(grids.NakyNakxNz, grids.Nmoms);
  for (int is = 0; is < grids.Nspecies; ++is) {
    G_own.push_back(std::make_unique<MomentsG>(&pars, &grids, is));
    seed_species_state(G_own.back().get(), &grids, is);
    G.push_back(G_own.back().get());
    o.g_seed.push_back(copy_back(G_own.back()->G(), ng));
  }
  Fields fields(&pars, &grids);
  solver.fieldSolve(G.data(), &fields);

  UncapturedSolver uncap(solver);
  Solver* sol = captured ? static_cast<Solver*>(&solver) : &uncap;
  RungeKutta3 rk3(&linear, &nonlinear, sol, &pars, &grids, nullptr, nullptr, pars.dt);
  o.stage_end_in_nl = rk3.stage_end_in_nl();

  for (int k = 0; k < nsteps; ++k) {
    arena.poison_async(0);
    EXPECT_TRUE(rk3.advance(&o.t, G.data(), &fields));
    o.dts.push_back(rk3.get_dt());
  }
  EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  o.captures = rk3.step_captures();
  for (MomentsG* m : G) o.g.push_back(copy_back(m->G(), ng));
  o.phi = copy_back(fields.phi, grids.NakyNakxNz);
  o.apar = copy_back(fields.apar, grids.NakyNakxNz);
  o.bpar = copy_back(fields.bpar, grids.NakyNakxNz);
  EXPECT_EQ(cudaGetLastError(), cudaSuccess);
  return o;
}

void expect_rk3_tiled_matches_untiled(const char* label, const std::string& deck, bool captured,
                                      const char* tile_env)
{
  constexpr int kSteps = 5;
  const Rk3Result ref = run_rk3(deck, captured, "0", kSteps);
  const Rk3Result cand = run_rk3(deck, captured, tile_env, kSteps);
  ASSERT_TRUE(ref.stage_end_in_nl) << label << ": must run B2e (G_q2 omitted)";
  ASSERT_TRUE(cand.stage_end_in_nl) << label << ": must run B2e (G_q2 omitted)";
  EXPECT_LT(cand.nlps_bytes, ref.nlps_bytes) << label << ": tiled ScratchArena::nlps must be smaller than untiled";
  if (captured) {
    EXPECT_EQ(ref.captures, 1) << label;
    EXPECT_EQ(cand.captures, 1) << label;
  } else {
    EXPECT_EQ(ref.captures, 0) << label;
    EXPECT_EQ(cand.captures, 0) << label;
  }
  ASSERT_EQ(cand.dts.size(), ref.dts.size());
  for (int k = 0; k < kSteps; ++k) {
    EXPECT_EQ(std::memcmp(&cand.dts[k], &ref.dts[k], sizeof(double)), 0) << label << " dt step " << k;
  }
  EXPECT_EQ(std::memcmp(&cand.t, &ref.t, sizeof(double)), 0) << label << " t";
  for (size_t is = 0; is < ref.g.size(); ++is) {
    ASSERT_TRUE(all_finite(ref.g[is])) << label << " species " << is << " non-finite";
    EXPECT_FALSE(same_bits(ref.g[is], ref.g_seed[is])) << label << " species " << is << " did not evolve";
    EXPECT_TRUE(same_bits(cand.g[is], ref.g[is]))
        << label << " G[" << is << "] 0-ULP mismatch: " << first_diff(cand.g[is], ref.g[is]);
  }
  EXPECT_TRUE(same_bits(cand.phi, ref.phi)) << label << " phi: " << first_diff(cand.phi, ref.phi);
  EXPECT_TRUE(same_bits(cand.apar, ref.apar)) << label << " apar: " << first_diff(cand.apar, ref.apar);
  EXPECT_TRUE(same_bits(cand.bpar, ref.bpar)) << label << " bpar: " << first_diff(cand.bpar, ref.bpar);
}

TEST(MemOptGPU, RungeKutta3NoGq2AndTiledEndToEndZeroULPUnderPoison)
{
#if defined(__HIPCC__)
  GTEST_SKIP() << "FusedNL is CUDA only";
#endif
  for (bool captured : {true, false}) {
    expect_rk3_tiled_matches_untiled(
        "ES 1-sp fixed-dt Nm=8 tile=4",
        make_deck(32, 32, 8, 4, 8, 1, ES_PHYSICS, ION_BOLTZMANN_ELECTRONS, FIXED_DT), captured, "4");
    expect_rk3_tiled_matches_untiled(
        "ES 1-sp adaptive-dt Nm=8 tile=2",
        make_deck(32, 32, 8, 4, 8, 1, ES_PHYSICS, ION_BOLTZMANN_ELECTRONS, ADAPTIVE_DT, "", WEAK_DRIFTS),
        captured, "2");
    expect_rk3_tiled_matches_untiled(
        "EM 2-sp collisional fixed-dt Nm=6 tile=2",
        make_deck(32, 32, 8, 4, 6, 2, EM_PHYSICS, ION_ELECTRON_COLLISIONS, FIXED_DT), captured, "2");
    expect_rk3_tiled_matches_untiled(
        "EM 2-sp collisional adaptive-dt Nm=6 tile=2",
        make_deck(32, 32, 8, 4, 6, 2, EM_PHYSICS, ION_ELECTRON_COLLISIONS, ADAPTIVE_DT, "", WEAK_DRIFTS),
        captured, "2");
    expect_rk3_tiled_matches_untiled(
        "EM 2-sp collisional adaptive-dt odd Nm=5 tile=2",
        make_deck(32, 32, 8, 4, 5, 2, EM_PHYSICS, ION_ELECTRON_COLLISIONS, ADAPTIVE_DT, "", WEAK_DRIFTS),
        captured, "2");
  }
  // NTFT (PHASED, uncaptured)
  expect_rk3_tiled_matches_untiled(
      "ES 1-sp NTFT adaptive-dt Nm=6 tile=2",
      make_deck(32, 32, 8, 4, 6, 1, ES_PHYSICS, ION_BOLTZMANN_ELECTRONS, ADAPTIVE_DT, NTFT_DOMAIN, WEAK_DRIFTS),
      /*captured=*/false, "2");
}

}  // namespace

int main(int argc, char* argv[])
{
  ::testing::InitGoogleTest(&argc, argv);
  MPI_Init(&argc, &argv);
  const int status = RUN_ALL_TESTS();
  MPI_Finalize();
  return status;
}
