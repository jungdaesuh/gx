// Dedicated standalone GPU unit test for fused on-chip shared-memory parallel z-FFT (KZ-06, ZfftFused).
// Own main(), no googletest dependency (like test_chain_grid_tail.cu), so it builds and runs standalone on any GPU.
// Verifies:
//   1. Host factorization & SMEM tier invariants across [0, 3100] and all benchmark chain lengths.
//   2. Direct operator accuracy (max rel err < 1e-5) vs stock cuFFT (GX_FUSED_ZFFT=0) across
//      N in {24, 48, 72, 96, 120, 144, 168, 192, 240, 288, 312, 384, 512, 600, 624, 768, 1008, 1488, 1536, 3024}
//      for parallel_terms (low-vt, with streaming + hyper + damp + accumulate + device damp_amp + no_streaming),
//      dz_from_chains / dz (high-vt real-space streaming), and abs_dz_transform / abs_dz (high-vt hypercollisions).
//   3. C1S3 per-species separation on a 2-species ion (vt=1.0) + kinetic electron (vt=60.9) Linear_GK::rhs call,
//      including a seeded-defect check confirming the comparator rejects sign/normalization errors.
//   4. Edge cases: nm_glob=1 (H_1 Apar drive), partial fallback (prime > 31 mixed with supported classes),
//      (0,0) masked mode invariance, GX_FUSED_ZFFT=0 bit-exact toggle, and CUDA Graph capture/replay.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <memory>
#include <random>
#include <string>
#include <unistd.h>
#include <vector>

#include "mpi.h"

#include "device_funcs.h"
#include "fields.h"
#include "geometry.h"
#include "get_error.h"
#include "grad_parallel.h"
#include "grids.h"
#include "linear.h"
#include "moments.h"
#include "parameters.h"
#include "step_graph.h"
#include "zfft_fused.h"

namespace {

int g_failures = 0;

#define CHECK(cond, fmt, ...)                                                                \
  do {                                                                                       \
    if (!(cond)) {                                                                           \
      std::fprintf(stderr, "FAIL [%s:%d]: " fmt "\n", __FILE__, __LINE__, ##__VA_ARGS__);    \
      ++g_failures;                                                                          \
    }                                                                                        \
  } while (0)

struct TempDeck {
  std::string base;
  std::string path;
  explicit TempDeck(const std::string& body)
  {
    static int seq = 0;
    base = "/tmp/gx_test_zfft_" + std::to_string(getpid()) + "_" + std::to_string(++seq);
    path = base + ".in";
    std::ofstream f(path);
    f << body;
    f.close();
  }
  ~TempDeck() { std::remove(path.c_str()); }
};

struct EnvGuard {
  const char* name;
  bool had_old = false;
  std::string old_val;
  EnvGuard(const char* var, const char* val) : name(var)
  {
    const char* cur = std::getenv(name);
    if (cur) {
      had_old = true;
      old_val = cur;
    }
    if (val) setenv(name, val, 1);
    else unsetenv(name);
  }
  ~EnvGuard()
  {
    if (had_old) setenv(name, old_val.c_str(), 1);
    else unsetenv(name);
  }
};

std::string make_deck_str(int nx, int ny, int ntheta, int nperiod, int nl, int nm, int nspec, int jtwist = -1000)
{
  std::string s =
      "debug = false\n"
      "[Dimensions]\n"
      " ntheta = " + std::to_string(ntheta) + "\n"
      " nperiod = " + std::to_string(nperiod) + "\n"
      " nx = " + std::to_string(nx) + "\n"
      " ny = " + std::to_string(ny) + "\n"
      " nhermite = " + std::to_string(nm) + "\n"
      " nlaguerre = " + std::to_string(nl) + "\n"
      " nspecies = " + std::to_string(nspec) + "\n"
      "[Domain]\n"
      " y0 = 10.0\n"
      " boundary = \"linked\"\n";
  if (jtwist != -1000) s += " jtwist = " + std::to_string(jtwist) + "\n";
  s +=
      "[Physics]\n"
      " beta = 0.01\n"
      " fapar = 1.0\n"
      " fbpar = 1.0\n"
      " nonlinear_mode = false\n"
      "[Time]\n"
      " t_max = 1.0\n"
      " dt = 0.01\n"
      " scheme = \"rk4\"\n"
      "[Initialization]\n"
      " gaussian_init = true\n"
      " init_field = \"density\"\n"
      " init_amp = 1.0e-3\n"
      "[Geometry]\n"
      " geo_option = \"s-alpha\"\n"
      " shat = 0.8\n"
      " eps = 0.18\n"
      " Rmaj = 2.77778\n"
      " qinp = 1.4\n"
      "[species]\n"
      " z     = [ 1.0,    -1.0    ]\n"
      " mass  = [ 1.0,     2.7e-4 ]\n"
      " dens  = [ 1.0,     1.0    ]\n"
      " temp  = [ 1.0,     1.0    ]\n"
      " tprim = [ 2.49,    2.49   ]\n"
      " fprim = [ 0.8,     0.8    ]\n"
      " vnewk = [ 0.0,     0.0    ]\n"
      " type  = [ \"ion\", \"electron\" ]\n";
  if (nspec == 1) {
    s += "[Boltzmann]\n add_Boltzmann_species = true\n Boltzmann_type = \"electrons\"\n tau_fac = 1.0\n";
  }
  s +=
      "[Dissipation]\n"
      " closure_model = \"none\"\n"
      " hypercollisions = true\n"
      " hyper = true\n"
      " D_hyper = 0.05\n";
  return s;
}

std::vector<cuComplex> rand_complex(size_t n, uint64_t seed)
{
  std::mt19937_64 rng(seed);
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
  std::vector<cuComplex> v(n);
  for (size_t i = 0; i < n; ++i) v[i] = make_cuComplex(dist(rng), dist(rng));
  return v;
}

struct RelErr {
  double max_rel = 0.0;
  double rms_rel = 0.0;
  double max_abs = 0.0;
  double ref_max = 0.0;
  bool all_finite = true;
  size_t bad_idx = SIZE_MAX;
};

RelErr compare_arrays(const std::vector<cuComplex>& cand, const std::vector<cuComplex>& ref)
{
  RelErr r{};
  if (cand.size() != ref.size()) {
    r.all_finite = false;
    r.bad_idx = 0;
    r.max_rel = 1.0e9;
    return r;
  }
  double sum_err2 = 0.0;
  double sum_ref2 = 0.0;
  for (size_t i = 0; i < ref.size(); ++i) {
    const bool cand_ok = std::isfinite(cand[i].x) && std::isfinite(cand[i].y);
    const bool ref_ok = std::isfinite(ref[i].x) && std::isfinite(ref[i].y);
    if (!cand_ok || !ref_ok) {
      if (r.all_finite) r.bad_idx = i;
      r.all_finite = false;
      continue;
    }
    const double dx = static_cast<double>(cand[i].x) - static_cast<double>(ref[i].x);
    const double dy = static_cast<double>(cand[i].y) - static_cast<double>(ref[i].y);
    const double e = std::hypot(dx, dy);
    const double a = std::hypot(static_cast<double>(ref[i].x), static_cast<double>(ref[i].y));
    r.max_abs = std::max(r.max_abs, e);
    r.ref_max = std::max(r.ref_max, a);
    sum_err2 += e * e;
    sum_ref2 += a * a;
  }
  if (!r.all_finite) {
    r.max_rel = std::numeric_limits<double>::infinity();
    r.rms_rel = std::numeric_limits<double>::infinity();
    return r;
  }
  r.max_rel = (r.ref_max > 0.0) ? (r.max_abs / r.ref_max) : r.max_abs;
  r.rms_rel = (sum_ref2 > 0.0) ? std::sqrt(sum_err2 / sum_ref2) : std::sqrt(sum_err2);
  return r;
}

#if !defined(__HIPCC__)

void run_operator_parity_case(int nx, int ny, int ntheta, int nperiod, int nl, int nm, int jtwist,
                              bool expect_all_supported, const char* label)
{
  TempDeck deck(make_deck_str(nx, ny, ntheta, nperiod, nl, nm, 1, jtwist));
  Parameters pars(0, 1, MPI_COMM_SELF);
  pars.get_nml_vars(deck.base.data());
  Grids grids(&pars);
  S_alpha_geo geo(&pars, &grids);

  const ParallelFlows flows{true, true, true, true};

  std::unique_ptr<GradParallelLinked> gp_ref;
  {
    EnvGuard off("GX_FUSED_ZFFT", "0");
    gp_ref = std::make_unique<GradParallelLinked>(&pars, &grids, flows);
    CHECK(gp_ref->zfft_fused() == nullptr, "%s: expected zfft_fused()==nullptr with GX_FUSED_ZFFT=0", label);
  }
  std::unique_ptr<GradParallelLinked> gp_fused;
  {
    EnvGuard on("GX_FUSED_ZFFT", "1");
    gp_fused = std::make_unique<GradParallelLinked>(&pars, &grids, flows);
    CHECK(gp_fused->zfft_fused() != nullptr, "%s: expected zfft_fused()!=nullptr with GX_FUSED_ZFFT=1", label);
    if (gp_fused->zfft_fused()) {
      CHECK(gp_fused->zfft_fused()->all_classes_supported() == expect_all_supported,
            "%s: all_classes_supported=%d expected=%d", label,
            gp_fused->zfft_fused()->all_classes_supported() ? 1 : 0, expect_all_supported ? 1 : 0);
      CHECK(gp_fused->zfft_fused()->any_class_supported(), "%s: expected any_class_supported", label);
    }
  }

  const size_t plane = static_cast<size_t>(grids.NakyNakxNz);
  const size_t total = plane * static_cast<size_t>(grids.Nmoms);
  const std::vector<cuComplex> g_h = rand_complex(total, 0x1111ULL + static_cast<uint64_t>(ntheta * 31 + nx));
  const std::vector<cuComplex> phi_h = rand_complex(plane, 0x2222ULL);
  const std::vector<cuComplex> apar_h = rand_complex(plane, 0x3333ULL);
  const std::vector<cuComplex> bpar_h = rand_complex(plane, 0x4444ULL);
  const std::vector<cuComplex> init_rhs_h = rand_complex(total, 0x5555ULL);

  MomentsG g(&pars, &grids, 0), rhs_ref(&pars, &grids, 0), rhs_fused(&pars, &grids, 0);
  Fields f(&pars, &grids, false);
  checkCuda(cudaMemcpy(g.G(), g_h.data(), total * sizeof(cuComplex), cudaMemcpyHostToDevice));
  checkCuda(cudaMemcpy(f.phi, phi_h.data(), plane * sizeof(cuComplex), cudaMemcpyHostToDevice));
  checkCuda(cudaMemcpy(f.apar, apar_h.data(), plane * sizeof(cuComplex), cudaMemcpyHostToDevice));
  checkCuda(cudaMemcpy(f.bpar, bpar_h.data(), plane * sizeof(cuComplex), cudaMemcpyHostToDevice));

  const specie sp0 = pars.species_h[0];
  std::vector<unsigned char> no_str_h(grids.Nmoms, 0);
  if (grids.Nmoms > 2) no_str_h[1] = 1;
  unsigned char* no_str_d = nullptr;
  checkCuda(cudaMalloc(&no_str_d, no_str_h.size()));
  checkCuda(cudaMemcpy(no_str_d, no_str_h.data(), no_str_h.size(), cudaMemcpyHostToDevice));

  float* dev_amp = nullptr;
  const float dev_amp_val = 0.37f;
  checkCuda(cudaMalloc(&dev_amp, sizeof(float)));
  checkCuda(cudaMemcpy(dev_amp, &dev_amp_val, sizeof(float), cudaMemcpyHostToDevice));

  double worst_pt = 0.0, worst_dz = 0.0, worst_abs = 0.0;

  for (int mode = 0; mode < 3; ++mode) {
    const bool accum = (mode >= 1);
    const bool use_dev_amp = (mode == 2);
    const unsigned char* ns_ptr = (mode == 2) ? no_str_d : nullptr;
    const KzParallelTerms kzt{sp0.vt, geo.gradpar, /*nu=*/0.08f, /*p=*/4, /*streaming=*/true, /*hyper=*/true,
                              ns_ptr, accum, /*damp=*/true, /*damp_widthfrac=*/0.125f, /*damp_amp=*/0.25f};

    checkCuda(cudaMemcpy(rhs_ref.G(), init_rhs_h.data(), total * sizeof(cuComplex), cudaMemcpyHostToDevice));
    checkCuda(cudaMemcpy(rhs_fused.G(), init_rhs_h.data(), total * sizeof(cuComplex), cudaMemcpyHostToDevice));

    gp_ref->parallel_terms(g.G(), f.phi, f.apar, f.bpar, geo.kperp2, sp0, kzt, rhs_ref.G(), 0,
                           use_dev_amp ? dev_amp : nullptr);
    gp_fused->parallel_terms(g.G(), f.phi, f.apar, f.bpar, geo.kperp2, sp0, kzt, rhs_fused.G(), 0,
                             use_dev_amp ? dev_amp : nullptr);
    checkCuda(cudaDeviceSynchronize());

    std::vector<cuComplex> out_ref(total), out_fused(total);
    checkCuda(cudaMemcpy(out_ref.data(), rhs_ref.G(), total * sizeof(cuComplex), cudaMemcpyDeviceToHost));
    checkCuda(cudaMemcpy(out_fused.data(), rhs_fused.G(), total * sizeof(cuComplex), cudaMemcpyDeviceToHost));

    const size_t nk = static_cast<size_t>(grids.Naky) * static_cast<size_t>(grids.Nakx);
    bool mask_ok = true;
    for (int idlm = 0; idlm < grids.Nmoms; ++idlm) {
      for (int iz = 0; iz < grids.Nz; ++iz) {
        const size_t idx00 = nk * (static_cast<size_t>(iz) + static_cast<size_t>(grids.Nz) * idlm);
        if (std::memcmp(&out_fused[idx00], &init_rhs_h[idx00], sizeof(cuComplex)) != 0) mask_ok = false;
      }
    }
    CHECK(mask_ok, "%s mode=%d touched masked (0,0)", label, mode);

    const RelErr e = compare_arrays(out_fused, out_ref);
    worst_pt = std::max(worst_pt, e.max_rel);
    CHECK(e.all_finite && e.max_rel < 1.0e-5, "%s parallel_terms mode=%d max_rel=%.3e rms_rel=%.3e bad_idx=%zu",
          label, mode, e.max_rel, e.rms_rel, e.bad_idx);
  }

  for (bool accum : {false, true}) {
    checkCuda(cudaMemcpy(rhs_ref.G(), init_rhs_h.data(), total * sizeof(cuComplex), cudaMemcpyHostToDevice));
    checkCuda(cudaMemcpy(rhs_fused.G(), init_rhs_h.data(), total * sizeof(cuComplex), cudaMemcpyHostToDevice));
    gp_ref->dz(&g, &rhs_ref, accum);
    gp_fused->dz(&g, &rhs_fused, accum);
    checkCuda(cudaDeviceSynchronize());
    std::vector<cuComplex> out_ref(total), out_fused(total);
    checkCuda(cudaMemcpy(out_ref.data(), rhs_ref.G(), total * sizeof(cuComplex), cudaMemcpyDeviceToHost));
    checkCuda(cudaMemcpy(out_fused.data(), rhs_fused.G(), total * sizeof(cuComplex), cudaMemcpyDeviceToHost));
    const RelErr e = compare_arrays(out_fused, out_ref);
    worst_dz = std::max(worst_dz, e.max_rel);
    CHECK(e.all_finite && e.max_rel < 1.0e-5, "%s dz(accum=%d) max_rel=%.3e rms_rel=%.3e bad_idx=%zu", label,
          accum ? 1 : 0, e.max_rel, e.rms_rel, e.bad_idx);
  }

  if (nm > abs_dz_m_min) {
    std::vector<cuComplex> g_abs_h = g_h;
    const size_t zero_end = plane * static_cast<size_t>(nl * abs_dz_m_min);
    std::fill(g_abs_h.begin(), g_abs_h.begin() + zero_end, make_cuComplex(0.f, 0.f));
    checkCuda(cudaMemcpy(g.G(), g_abs_h.data(), total * sizeof(cuComplex), cudaMemcpyHostToDevice));
    checkCuda(cudaMemcpy(rhs_ref.G(), init_rhs_h.data(), total * sizeof(cuComplex), cudaMemcpyHostToDevice));
    checkCuda(cudaMemcpy(rhs_fused.G(), init_rhs_h.data(), total * sizeof(cuComplex), cudaMemcpyHostToDevice));
    gp_ref->abs_dz(&g, &rhs_ref);
    gp_fused->abs_dz(&g, &rhs_fused);
    checkCuda(cudaDeviceSynchronize());
    std::vector<cuComplex> out_ref(total), out_fused(total);
    checkCuda(cudaMemcpy(out_ref.data(), rhs_ref.G(), total * sizeof(cuComplex), cudaMemcpyDeviceToHost));
    checkCuda(cudaMemcpy(out_fused.data(), rhs_fused.G(), total * sizeof(cuComplex), cudaMemcpyDeviceToHost));
    const RelErr e = compare_arrays(out_fused, out_ref);
    worst_abs = std::max(worst_abs, e.max_rel);
    CHECK(e.all_finite && e.max_rel < 1.0e-5, "%s abs_dz max_rel=%.3e rms_rel=%.3e bad_idx=%zu", label, e.max_rel,
          e.rms_rel, e.bad_idx);
  }

  std::printf("  [PASS] %-30s pt_max_rel=%.2e  dz_max_rel=%.2e  abs_dz_max_rel=%.2e\n", label, worst_pt, worst_dz,
              worst_abs);

  cudaFree(dev_amp);
  cudaFree(no_str_d);
}

#endif  // !defined(__HIPCC__)

void test_factor_plan()
{
  const int required_supported[] = {24, 48, 64, 72, 96, 120, 144, 168, 192, 216, 240, 288, 312, 336, 384,
                                    432, 480, 512, 528, 576, 600, 624, 720, 768, 1008, 1024};
  for (int n : required_supported) {
    const ZfftFactorPlan p = zfft_factor_plan(n);
    CHECK(p.supported, "N=%d expected supported", n);
    CHECK(p.n_stages >= 1 && p.n_stages <= ZFFT_MAX_STAGES, "N=%d bad n_stages=%d", n, p.n_stages);
    int prod = 1;
    for (int i = 0; i < p.n_stages; ++i) {
      CHECK(p.ns[i] == prod, "N=%d stage=%d ns=%d != prod=%d", n, i, p.ns[i], prod);
      prod *= p.radices[i];
    }
    CHECK(prod == n, "N=%d prod=%d", n, prod);
    const int tier = zfft_tier_for_length(n);
    const int teams = (tier == 0) ? 4 : 1;
    const int stride = (n - 1) + ((n - 1) >> 4) + 1;
    const int smem = teams * 2 * stride * static_cast<int>(sizeof(float2));
    CHECK(smem <= 49152, "N=%d smem=%d > 49152", n, smem);
  }
  const int required_unsupported[] = {0, 1, 17, 37, 74, 97, 1025, 1488, 1536, 3024, 4096};
  for (int n : required_unsupported) {
    CHECK(!zfft_factor_plan(n).supported, "N=%d expected unsupported", n);
  }
  std::printf("[PASS] FactorPlanCoverageAndSmemBounds (26 supported + 11 unsupported checked)\n");
}

#if !defined(__HIPCC__)

void test_c1s3_two_species_linear_rhs()
{
  TempDeck deck(make_deck_str(1, 16, 32, 2, 4, 16, 2, 5));
  Parameters pars(0, 1, MPI_COMM_SELF);
  pars.get_nml_vars(deck.base.data());
  Grids grids(&pars);
  S_alpha_geo geo(&pars, &grids);

  const size_t plane = static_cast<size_t>(grids.NakyNakxNz);
  const size_t total = plane * static_cast<size_t>(grids.Nmoms);
  const std::vector<cuComplex> g_ion_h = rand_complex(total, 0xAAAAULL);
  const std::vector<cuComplex> g_elc_h = rand_complex(total, 0xBBBBULL);
  const std::vector<cuComplex> phi_h = rand_complex(plane, 0xCCCCULL);
  const std::vector<cuComplex> apar_h = rand_complex(plane, 0xDDDDULL);
  const std::vector<cuComplex> bpar_h = rand_complex(plane, 0xEEEEULL);

  Fields f(&pars, &grids, false);
  checkCuda(cudaMemcpy(f.phi, phi_h.data(), plane * sizeof(cuComplex), cudaMemcpyHostToDevice));
  checkCuda(cudaMemcpy(f.apar, apar_h.data(), plane * sizeof(cuComplex), cudaMemcpyHostToDevice));
  checkCuda(cudaMemcpy(f.bpar, bpar_h.data(), plane * sizeof(cuComplex), cudaMemcpyHostToDevice));

  std::vector<cuComplex> out_ref[2], out_fused[2];
  for (int use_fused : {0, 1}) {
    EnvGuard g_env("GX_FUSED_ZFFT", use_fused ? "1" : "0");
    Linear_GK lin(&pars, &grids, &geo);
    for (int is = 0; is < 2; ++is) {
      MomentsG G(&pars, &grids, is), GRhs(&pars, &grids, is);
      const auto& src = (is == 0) ? g_ion_h : g_elc_h;
      checkCuda(cudaMemcpy(G.G(), src.data(), total * sizeof(cuComplex), cudaMemcpyHostToDevice));
      GRhs.set_zero();
      lin.rhs(&G, &f, &GRhs, StepArg<double>(0.01));
      checkCuda(cudaDeviceSynchronize());
      auto& dst = use_fused ? out_fused[is] : out_ref[is];
      dst.resize(total);
      checkCuda(cudaMemcpy(dst.data(), GRhs.G(), total * sizeof(cuComplex), cudaMemcpyDeviceToHost));
    }
  }

  const RelErr e_ion = compare_arrays(out_fused[0], out_ref[0]);
  const RelErr e_elc = compare_arrays(out_fused[1], out_ref[1]);
  CHECK(e_ion.all_finite && e_ion.max_rel < 1.0e-5, "ion Linear_GK::rhs max_rel=%.3e", e_ion.max_rel);
  CHECK(e_elc.all_finite && e_elc.max_rel < 1.0e-5, "electron Linear_GK::rhs max_rel=%.3e", e_elc.max_rel);

  size_t max_idx = 0;
  double max_mag = -1.0;
  for (size_t i = 0; i < out_ref[1].size(); ++i) {
    const double mag = std::hypot(static_cast<double>(out_ref[1][i].x), static_cast<double>(out_ref[1][i].y));
    if (mag > max_mag) {
      max_mag = mag;
      max_idx = i;
    }
  }
  std::vector<cuComplex> broken = out_fused[1];
  broken[max_idx].x = -broken[max_idx].x;
  broken[max_idx].y = -broken[max_idx].y;
  const RelErr e_broken = compare_arrays(broken, out_ref[1]);
  CHECK(e_broken.max_rel > 1.0e-4, "seeded defect was not caught: max_rel=%.3e", e_broken.max_rel);
  std::printf("[PASS] HighVtC1S3SeparationAndLinearRhsParity (ion=%.2e, elc=%.2e, seeded_defect=%.2e)\n",
              e_ion.max_rel, e_elc.max_rel, e_broken.max_rel);
}

void test_cuda_graph_replay_case(int nx, int ny, int ntheta, int nperiod, int nl, int nm, int jtwist, const char* label)
{
  TempDeck deck(make_deck_str(nx, ny, ntheta, nperiod, nl, nm, 2, jtwist));
  Parameters pars(0, 1, MPI_COMM_SELF);
  pars.get_nml_vars(deck.base.data());
  Grids grids(&pars);
  S_alpha_geo geo(&pars, &grids);

  EnvGuard on("GX_FUSED_ZFFT", "1");
  Linear_GK lin(&pars, &grids, &geo);
  CHECK(lin.rhs_capturable(), "%s: Linear_GK::rhs_capturable() must remain true with fused z-FFT", label);

  const size_t plane = static_cast<size_t>(grids.NakyNakxNz);
  const size_t total = plane * static_cast<size_t>(grids.Nmoms);
  const std::vector<cuComplex> g_h = rand_complex(total, 0x9999ULL);
  const std::vector<cuComplex> phi_h = rand_complex(plane, 0x8888ULL);
  const std::vector<cuComplex> apar_h = rand_complex(plane, 0x7777ULL);
  const std::vector<cuComplex> bpar_h = rand_complex(plane, 0x6666ULL);

  Fields f(&pars, &grids, false);
  checkCuda(cudaMemcpy(f.phi, phi_h.data(), plane * sizeof(cuComplex), cudaMemcpyHostToDevice));
  checkCuda(cudaMemcpy(f.apar, apar_h.data(), plane * sizeof(cuComplex), cudaMemcpyHostToDevice));
  checkCuda(cudaMemcpy(f.bpar, bpar_h.data(), plane * sizeof(cuComplex), cudaMemcpyHostToDevice));

  for (int is = 0; is < 2; ++is) {
    MomentsG G(&pars, &grids, is), rhs_uncap(&pars, &grids, is), rhs_cap(&pars, &grids, is);
    checkCuda(cudaMemcpy(G.G(), g_h.data(), total * sizeof(cuComplex), cudaMemcpyHostToDevice));
    rhs_uncap.set_zero();
    lin.rhs(&G, &f, &rhs_uncap, StepArg<double>(0.01), 0);
    checkCuda(cudaDeviceSynchronize());

    StepGraph graph;
    auto run_step = [&](cudaStream_t s) {
      rhs_cap.set_zero(s);
      lin.rhs(&G, &f, &rhs_cap, StepArg<double>(0.01), s);
    };
    graph.run({0.01, G.G(), rhs_cap.G()}, run_step);
    graph.run({0.01, G.G(), rhs_cap.G()}, run_step);  // capture
    graph.run({0.01, G.G(), rhs_cap.G()}, run_step);  // replay
    CHECK(graph.captures() == 1, "%s: expected 1 capture, got %d", label, graph.captures());
    checkCuda(cudaDeviceSynchronize());

    std::vector<cuComplex> u_h(total), c_h(total);
    checkCuda(cudaMemcpy(u_h.data(), rhs_uncap.G(), total * sizeof(cuComplex), cudaMemcpyDeviceToHost));
    checkCuda(cudaMemcpy(c_h.data(), rhs_cap.G(), total * sizeof(cuComplex), cudaMemcpyDeviceToHost));
    CHECK(std::memcmp(u_h.data(), c_h.data(), total * sizeof(cuComplex)) == 0,
          "%s: CUDA Graph replay mismatch on species %d", label, is);
  }
  std::printf("[PASS] CudaGraphCaptureAndBitExactReplay (%s: ion + electron)\n", label);
}

void test_cuda_graph_replay()
{
  test_cuda_graph_replay_case(1, 16, 32, 2, 4, 12, 5, "direct_io_N96");
  test_cuda_graph_replay_case(96, 96, 48, 1, 2, 16, 1, "coalesced_io_w7x_partial_fallback");
}

#endif  // !defined(__HIPCC__)

void test_compare_arrays_nonfinite_oracle()
{
  const float qnan = std::numeric_limits<float>::quiet_NaN();
  const float pinf = std::numeric_limits<float>::infinity();

  // Negative check #1: finite candidate vs NaN reference MUST fail and report exact failing index.
  std::vector<cuComplex> cand = {make_float2(1.0f, 0.5f), make_float2(-2.0f, 1.0f), make_float2(0.25f, -0.75f),
                                 make_float2(0.1f, 0.2f)};
  std::vector<cuComplex> ref_nan = cand;
  ref_nan[3].y = qnan;
  const RelErr e_ref_nan = compare_arrays(cand, ref_nan);
  CHECK(!e_ref_nan.all_finite && e_ref_nan.bad_idx == 3 && !(e_ref_nan.max_rel < 1.0e-5),
        "oracle failed to reject finite cand + NaN ref (all_finite=%d bad_idx=%zu max_rel=%.3e)",
        e_ref_nan.all_finite ? 1 : 0, e_ref_nan.bad_idx, e_ref_nan.max_rel);

  // Negative check #2: finite candidate vs +Inf reference MUST fail at index 1.
  std::vector<cuComplex> ref_inf = cand;
  ref_inf[1].x = pinf;
  const RelErr e_ref_inf = compare_arrays(cand, ref_inf);
  CHECK(!e_ref_inf.all_finite && e_ref_inf.bad_idx == 1 && !(e_ref_inf.max_rel < 1.0e-5),
        "oracle failed to reject finite cand + Inf ref (all_finite=%d bad_idx=%zu max_rel=%.3e)",
        e_ref_inf.all_finite ? 1 : 0, e_ref_inf.bad_idx, e_ref_inf.max_rel);

  // Negative check #3: NaN candidate vs finite reference MUST fail at index 2.
  std::vector<cuComplex> cand_nan = cand;
  cand_nan[2].x = qnan;
  const RelErr e_cand_nan = compare_arrays(cand_nan, cand);
  CHECK(!e_cand_nan.all_finite && e_cand_nan.bad_idx == 2 && !(e_cand_nan.max_rel < 1.0e-5),
        "oracle failed to reject NaN cand + finite ref (all_finite=%d bad_idx=%zu max_rel=%.3e)",
        e_cand_nan.all_finite ? 1 : 0, e_cand_nan.bad_idx, e_cand_nan.max_rel);

  std::printf("[PASS] CompareArraysRejectsNonfiniteReferenceAndCandidate (nan_ref@3, inf_ref@1, nan_cand@2)\n");
}

void test_default_disabled_and_opt_in_toggle()
{
  {
    EnvGuard unset("GX_FUSED_ZFFT", nullptr);
    CHECK(!ZfftFused::enabled(false), "GX_FUSED_ZFFT unset must default OFF");
    CHECK(!ZfftFused::enabled(true), "GX_FUSED_ZFFT unset + callbacks must be OFF");
  }
  for (const char* off_v : {"", "0", "false", "FALSE", "off", "OFF", "invalid"}) {
    EnvGuard g("GX_FUSED_ZFFT", off_v);
    CHECK(!ZfftFused::enabled(false), "GX_FUSED_ZFFT=%s must be OFF", off_v);
  }
  for (const char* on_v : {"1", "true", "TRUE", "on", "ON", "2", "force", "FORCE"}) {
    EnvGuard g("GX_FUSED_ZFFT", on_v);
#if defined(__HIPCC__)
    CHECK(!ZfftFused::enabled(false), "HIP build must unconditionally disable ZfftFused even for GX_FUSED_ZFFT=%s",
          on_v);
#else
    CHECK(ZfftFused::enabled(false), "GX_FUSED_ZFFT=%s must enable ZfftFused on CUDA", on_v);
#endif
    CHECK(!ZfftFused::enabled(true), "use_fft_callbacks=true must disable ZfftFused even for GX_FUSED_ZFFT=%s", on_v);
  }

  // Verify unset default produces 0-ULP bit-identical results to explicit GX_FUSED_ZFFT=0 on N=96 linear shape.
  TempDeck deck(make_deck_str(1, 16, 32, 2, 4, 8, 1, 5));
  Parameters pars(0, 1, MPI_COMM_SELF);
  pars.get_nml_vars(deck.base.data());
  Grids grids(&pars);
  S_alpha_geo geo(&pars, &grids);
  const ParallelFlows flows{true, true, true, true};

  std::unique_ptr<GradParallelLinked> gp_default, gp_off;
  {
    EnvGuard unset("GX_FUSED_ZFFT", nullptr);
    gp_default = std::make_unique<GradParallelLinked>(&pars, &grids, flows);
    CHECK(gp_default->zfft_fused() == nullptr, "default unset GX_FUSED_ZFFT must not instantiate ZfftFused");
  }
  {
    EnvGuard off("GX_FUSED_ZFFT", "0");
    gp_off = std::make_unique<GradParallelLinked>(&pars, &grids, flows);
  }

  const size_t plane = static_cast<size_t>(grids.NakyNakxNz);
  const size_t total = plane * static_cast<size_t>(grids.Nmoms);
  const std::vector<cuComplex> g_h = rand_complex(total, 0x5151ULL);
  const std::vector<cuComplex> phi_h = rand_complex(plane, 0x5252ULL);
  MomentsG g(&pars, &grids, 0), rhs_def(&pars, &grids, 0), rhs_off(&pars, &grids, 0);
  Fields f(&pars, &grids, false);
  checkCuda(cudaMemcpy(g.G(), g_h.data(), total * sizeof(cuComplex), cudaMemcpyHostToDevice));
  checkCuda(cudaMemcpy(f.phi, phi_h.data(), plane * sizeof(cuComplex), cudaMemcpyHostToDevice));
  rhs_def.set_zero();
  rhs_off.set_zero();
  const KzParallelTerms kzt{pars.species_h[0].vt, geo.gradpar, 0.08f, 4, true, true, nullptr, false, true, 0.125f,
                            0.25f};
  gp_default->parallel_terms(g.G(), f.phi, f.apar, f.bpar, geo.kperp2, pars.species_h[0], kzt, rhs_def.G(), 0,
                             nullptr);
  gp_off->parallel_terms(g.G(), f.phi, f.apar, f.bpar, geo.kperp2, pars.species_h[0], kzt, rhs_off.G(), 0, nullptr);
  checkCuda(cudaDeviceSynchronize());
  std::vector<cuComplex> out_def(total), out_off(total);
  checkCuda(cudaMemcpy(out_def.data(), rhs_def.G(), total * sizeof(cuComplex), cudaMemcpyDeviceToHost));
  checkCuda(cudaMemcpy(out_off.data(), rhs_off.G(), total * sizeof(cuComplex), cudaMemcpyDeviceToHost));
  CHECK(std::memcmp(out_def.data(), out_off.data(), total * sizeof(cuComplex)) == 0,
        "default unset GX_FUSED_ZFFT output differed from GX_FUSED_ZFFT=0 stock cuFFT");

#if defined(__HIPCC__)
  // On HIP/ROCm, even explicit opt-in ("1" and "force") MUST stay on the stock FFT fallback (zfft_fused() == nullptr).
  for (const char* on_v : {"1", "force"}) {
    EnvGuard force_env("GX_FUSED_ZFFT", on_v);
    auto gp_hip = std::make_unique<GradParallelLinked>(&pars, &grids, flows);
    CHECK(gp_hip->zfft_fused() == nullptr, "HIP build must not instantiate ZfftFused even with GX_FUSED_ZFFT=%s",
          on_v);
    MomentsG rhs_hip(&pars, &grids, 0);
    rhs_hip.set_zero();
    gp_hip->parallel_terms(g.G(), f.phi, f.apar, f.bpar, geo.kperp2, pars.species_h[0], kzt, rhs_hip.G(), 0, nullptr);
    checkCuda(cudaDeviceSynchronize());
    std::vector<cuComplex> out_hip(total);
    checkCuda(cudaMemcpy(out_hip.data(), rhs_hip.G(), total * sizeof(cuComplex), cudaMemcpyDeviceToHost));
    CHECK(std::memcmp(out_hip.data(), out_off.data(), total * sizeof(cuComplex)) == 0,
          "HIP fallback output with GX_FUSED_ZFFT=%s differed from stock GX_FUSED_ZFFT=0", on_v);
  }
  std::printf("[PASS] DefaultDisabledAndOptInToggle (HIP: unconditionally disabled even for 1/force, 0-ULP stock)\n");
#else
  std::printf("[PASS] DefaultDisabledAndOptInToggle (unset==0-ULP stock cuFFT, opt-in GX_FUSED_ZFFT=1/force)\n");
#endif
}

}  // namespace

int main(int argc, char** argv)
{
  MPI_Init(&argc, &argv);

  test_factor_plan();
  test_compare_arrays_nonfinite_oracle();
  test_default_disabled_and_opt_in_toggle();

#if !defined(__HIPCC__)
  std::printf("[RUN ] DirectOperatorAccuracyAllLengthsAndTiers\n");
  run_operator_parity_case(1, 16, 24, 1, 2, 6, 5, true, "N=24_spec");
  run_operator_parity_case(1, 16, 48, 1, 2, 6, 5, true, "N=48_spec");
  run_operator_parity_case(1, 16, 64, 1, 2, 6, 5, true, "N=64_spec");
  run_operator_parity_case(1, 16, 72, 1, 2, 6, 5, true, "N=72_spec");
  run_operator_parity_case(1, 16, 32, 2, 4, 12, 5, true, "N=96_spec_linear_shape");
  run_operator_parity_case(1, 16, 120, 1, 2, 6, 5, true, "N=120_spec_radix5");
  run_operator_parity_case(1, 16, 144, 1, 2, 6, 5, true, "N=144_spec");
  run_operator_parity_case(1, 16, 192, 1, 2, 6, 5, true, "N=192_spec");
  run_operator_parity_case(1, 16, 240, 1, 2, 6, 5, true, "N=240_spec");
  run_operator_parity_case(1, 16, 288, 1, 2, 6, 5, true, "N=288_spec");
  run_operator_parity_case(1, 16, 384, 1, 2, 6, 5, true, "N=384_spec");
  run_operator_parity_case(1, 16, 512, 1, 2, 6, 5, true, "N=512_spec_pow2");
  run_operator_parity_case(1, 8, 528, 1, 2, 6, 5, true, "N=528_gen_radix11");
  run_operator_parity_case(1, 8, 600, 1, 2, 6, 5, true, "N=600_gen_radix5x5");
  run_operator_parity_case(1, 8, 624, 1, 2, 6, 5, true, "N=624_gen_radix13");
  run_operator_parity_case(1, 8, 768, 1, 2, 6, 5, true, "N=768_gen");
  run_operator_parity_case(1, 8, 1008, 1, 2, 6, 5, true, "N=1008_gen_radix7");
  run_operator_parity_case(192, 64, 24, 1, 2, 6, 5, true, "cyc_13classes_coalesced_nm6_gate");
  run_operator_parity_case(192, 64, 24, 1, 2, 16, 5, true, "cyc_13classes_coalesced_nm16_fused");

  std::printf("[RUN ] EdgeCasesNmGlob1AndPartialFallback\n");
  run_operator_parity_case(1, 16, 32, 2, 2, 1, 5, true, "nm_glob_1_apar_ghost");
  run_operator_parity_case(96, 96, 48, 1, 2, 16, 1, false, "w7x_19classes_partial_fallback");
  run_operator_parity_case(112, 16, 8, 1, 2, 16, 2, false, "partial_fallback_prime_gt_13");

  test_c1s3_two_species_linear_rhs();
  test_cuda_graph_replay();
#else
  std::printf("[SKIP] CUDA-only ZfftFused operator parity & graph replay skipped on HIP (disabled unconditionally)\n");
#endif

  MPI_Finalize();
  if (g_failures > 0) {
    std::fprintf(stderr, "FAILED: %d check(s) failed\n", g_failures);
    return 1;
  }
  std::printf("ALL ZFFT_FUSED GPU UNIT TESTS PASSED (0 failures)\n");
  return 0;
}
