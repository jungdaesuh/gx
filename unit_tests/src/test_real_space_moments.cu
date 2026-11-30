// Field-solve moment kernels (perf item KER-12): real_space_density, real_space_par_current and
// real_space_perp_current walk the J_l recurrence once per point (for_each_jflr_g) and keep the moment in a register.
// The result must equal, word for word, the former form: one Jflr(l, b) (JflrB(l, b) in perp_current) call per l and a
// read-modify-write of the moment per l. The reference kernels below spell that form's arithmetic as the base's SASS
// executes it (sm_80, sm_90, sm_120; SASS form comparison in the gx-notes KER-12 evidence): the products J*g, then per
// component acc = fma(J*g, factor, acc), and in perp_current ((JflrB*bI)*bI)*g before the fma. Jflr and JflrB are
// libgx's.
//   MomentsEqualPerLForm: grid nx 4, ny 94 (95 unmasked (x, y) columns per z), nz 32, solver launch shape. Two species,
//     rho2 = 2^-2 (species 0) and 2^-12 (species 1), are applied in turn, as fieldSolve's species loop; powers of 2
//     make b_s = kperp2*rho2 exact. Column r (the flat index y + nyc*(x + nx*z)) is assigned to species r % 2 and to
//     b_s set (r/2) % 4: set 0, b_s = 10^(-6 + 10u) (u uniform in [0, 1)), or 0 where r % 997 < 2; set 1, b_s = 150 +
//     470u (Jflr's 2^S band); set 2, b_s = kLoSensitive[(r/8) % 8], the eight values below whose exp_mantissa exp2
//     argument depends on contracting x*L2E_LO into an FMA (from the probe's 695-value band in [1e-3, 600] in the
//     gx-notes KER-12 evidence; checked here by a host fp32 emulation); set 3, b_s = 30u. kperp2 = b_s/rho2 of the
//     assigned species, so that species sees exactly this b_s, and the other species sees b_s*2^-10 (assigned species
//     0) or b_s*2^10 (assigned species 1). So every set gives each species its exact b_s on the columns assigned to it.
//     nl in {1, 2, 7, 16, 64} with a random initial moment; nl 16 and 64 also with a zero initial moment, where the
//     first species' terms are not absorbed by an O(1) initial value (the second species' terms still add onto the
//     first species' sum and are absorbed where they are below half an ulp of it). Random g; all three kernels at m_lo
//     0, and par_current at m_lo 1 (random initial moment). Every output word (masked columns included) must match, and
//     more than half of the unmasked words must differ from the initial moment (the kernels wrote). A failed
//     allocation, copy or launch stops the test.
//   ShiftMutantFails: the same comparison against a reference that passes J_{l+1} for J_l (the defect of a cursor
//     stepped once too often) must report mismatches on every kernel.
// Needs a GPU. CI does not build it: bitbucket-pipelines.yml builds test_jflr_window but not this binary, and the
// default target builds no STANDALONE_TESTS (follow-up FOLLOWUPS "KER-12 test"). Build it with
// make test_real_space_moments and run it on a GPU machine.
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>
#include "gtest/gtest.h"
#include "device_funcs.h"
#include "species.h"

#define ASSERT_CUDA(call) ASSERT_EQ((call), cudaSuccess) << #call

namespace {

constexpr int kNx = 4, kNy = 94, kNyc = kNy/2 + 1, kNz = 32;
constexpr int kNaky = 1 + (kNy - 1)/3, kNakx = 1 + 2*((kNx - 1)/3);
constexpr size_t kNr = static_cast<size_t>(kNakx)*kNaky*kNz;
enum Kernel { kDensity, kParCurrent, kPerpCurrent };
const char* const kKernelNames[3] = {"density", "par_current", "perp_current"};

// The former per-l form of the three kernels; shift = 1 reads J_{l+1} (JflrB(l+1)) in place of J_l (JflrB(l))
__global__ void reference_moment(const int kernel, cuComplex* mom, const cuComplex* g, const float* kperp2,
                                 const float* bmagInv, const specie sp, const int nl_, const int m_lo_, const int shift)
{
  idXYZ;
  if (unmasked(idx, idy) && idz < kNz) {
    const unsigned int idxyz = get_idxyz(idx, idy, idz);
    const float b_s = kperp2[idxyz] * sp.rho2;
    const unsigned int m_local = (kernel == kParCurrent ? 1u : 0u) - static_cast<unsigned int>(m_lo_);
    for (int l = 0; l < nl_; l++) {
      const cuComplex gl = g[idxyz + static_cast<unsigned int>(kNr)*(l + nl_*m_local)];
      cuComplex acc = mom[idxyz];
      if (kernel == kPerpCurrent) {
        const float bI = bmagInv[idz];
        const float p = __fmul_rn(__fmul_rn(JflrB(l + shift, b_s), bI), bI);
        acc.x = __fmaf_rn(__fmul_rn(p, gl.x), sp.jperpfac, acc.x);
        acc.y = __fmaf_rn(__fmul_rn(p, gl.y), sp.jperpfac, acc.y);
      } else {
        const float J = Jflr(l + shift, b_s);
        const float fac = kernel == kDensity ? sp.nz : sp.jparfac;
        acc.x = __fmaf_rn(__fmul_rn(J, gl.x), fac, acc.x);
        acc.y = __fmaf_rn(__fmul_rn(J, gl.y), fac, acc.y);
      }
      mom[idxyz] = acc;
    }
  }
}

// Reproducible uniform floats in [0, 1) (64-bit LCG), one generator per case
struct Rng {
  uint64_t state;
  float operator()()
  {
    state = state*6364136223846793005ull + 1442695040888963407ull;
    return static_cast<float>(state >> 40) * 0x1p-24f;
  }
};

specie make_species(const float rho2, const float nzf, const float jpar, const float jperp)
{
  specie sp;
  std::memset(&sp, 0, sizeof sp);
  sp.rho2 = rho2; sp.nz = nzf; sp.jparfac = jpar; sp.jperpfac = jperp;
  sp.z = sp.mass = sp.dens = sp.temp = sp.tz = sp.zt = sp.vt = sp.nt = 1.f;
  return sp;
}

struct Case { int nl, m_lo; bool zero_m0; };
const Case kCases[] = {{1, 0, false}, {2, 0, false}, {7, 0, false}, {16, 0, false}, {64, 0, false}, {16, 1, false},
                       {16, 0, true}, {64, 0, true}};
const float kRho2[2] = {0x1p-2f, 0x1p-12f};

// exp_mantissa's exp2 argument (t - n) + e at x = -b/2 with x*L2E_LO rounded on its own (contracted = false) or
// contracted into the FMA; the volatile keeps the host compiler from contracting the first form
float exp2_arg(const float b, const bool contracted)
{
  const float HI = 1.44269502162933349609375f, LO = 1.925963033500011079e-08f;
  const float x = -0.5f*b, t = x*HI, A = std::fmaf(x, HI, -t);
  volatile float p = x*LO;
  const float e = contracted ? std::fmaf(x, LO, A) : A + p;
  return (t - std::rint(t)) + e;
}
// b_s in the probe's jv_lo band (the exhaustive fp32 emulation in the gx-notes KER-12 evidence)
const float kLoSensitive[8] = {1.3860082626342773f, 1.3862943649291992f, 1.3863283395767212f, 1.3864797353744507f,
                               5.544033050537109f, 5.545177459716797f, 5.545313358306885f, 5.545918941497803f};

// Mismatching words of the kernel kernel against the reference (with shift) on one case, and the unmasked words the
// kernel changed from the initial moment; report holds the first few mismatches
struct Result { long mismatches = 0, words = 0, unmasked_words = 0, changed = 0; std::string report; };

// Fills res; a CUDA failure is fatal (the caller checks HasFatalFailure)
void run_case(const Case& c, const Kernel kernel, const int shift, Result& res)
{
  constexpr int nm = 2;
  setdev_constants(kNx, kNy, kNyc, kNz, 1, nm, c.nl, 1, 1, 0, 1, c.m_lo, c.m_lo + nm, 0, c.m_lo + nm);
  ASSERT_CUDA(cudaGetLastError());
  Rng urand{0x9e3779b97f4a7c15ull ^ static_cast<uint64_t>(c.nl*131 + c.m_lo*7 + c.zero_m0)};
  std::vector<float> kp(kNr), bi(kNz);
  for (size_t r = 0; r < kNr; r++) {
    // column r: species r % 2 gets b_s from set (r/2) % 4; kperp2 = b_s/rho2 (exact)
    float bs;
    switch ((r/2) % 4) {
      case 0: bs = r % 997 < 2 ? 0.f : std::pow(10.f, -6.f + 10.f*urand()); break;
      case 1: bs = 150.f + 470.f*urand(); break;
      case 2: bs = kLoSensitive[(r/8) % 8]; break;
      default: bs = 30.f*urand(); break;
    }
    kp[r] = bs/kRho2[r % 2];
  }
  for (float& v : bi) v = 0.5f + 1.5f*urand();
  std::vector<float2> gh(kNr*c.nl*nm), m0(kNr);
  for (float2& v : gh) v = make_float2(2.f*urand() - 1.f, 2.f*urand() - 1.f);
  for (float2& v : m0) v = c.zero_m0 ? make_float2(0.f, 0.f) : make_float2(4.f*urand() - 2.f, 4.f*urand() - 2.f);
  const specie species[2] = {make_species(kRho2[0], 1.3f, 0.21f, -0.17f), make_species(kRho2[1], -1.1f, -6.3f, 0.043f)};

  float2 *g, *mom, *ref;
  float *kperp2, *bmagInv;
  ASSERT_CUDA(cudaMalloc(&g, sizeof(float2)*gh.size()));
  ASSERT_CUDA(cudaMalloc(&mom, sizeof(float2)*kNr));
  ASSERT_CUDA(cudaMalloc(&ref, sizeof(float2)*kNr));
  ASSERT_CUDA(cudaMalloc(&kperp2, sizeof(float)*kNr));
  ASSERT_CUDA(cudaMalloc(&bmagInv, sizeof(float)*kNz));
  ASSERT_CUDA(cudaMemcpy(g, gh.data(), sizeof(float2)*gh.size(), cudaMemcpyHostToDevice));
  ASSERT_CUDA(cudaMemcpy(mom, m0.data(), sizeof(float2)*kNr, cudaMemcpyHostToDevice));
  ASSERT_CUDA(cudaMemcpy(ref, m0.data(), sizeof(float2)*kNr, cudaMemcpyHostToDevice));
  ASSERT_CUDA(cudaMemcpy(kperp2, kp.data(), sizeof(float)*kNr, cudaMemcpyHostToDevice));
  ASSERT_CUDA(cudaMemcpy(bmagInv, bi.data(), sizeof(float)*kNz, cudaMemcpyHostToDevice));

  // the solver's launch shape (src/solver.cu): min(naky, 32) x min(nakx, 4) x min(nz, 4)
  const dim3 dB(kNaky < 32 ? kNaky : 32, kNakx < 4 ? kNakx : 4, kNz < 4 ? kNz : 4);
  const dim3 dG(1 + (kNaky - 1)/dB.x, 1 + (kNakx - 1)/dB.y, 1 + (kNz - 1)/dB.z);
  for (const specie& sp : species) {
    if (kernel == kDensity) real_space_density<<<dG, dB>>>(mom, g, kperp2, sp);
    else if (kernel == kParCurrent) real_space_par_current<<<dG, dB>>>(mom, g, kperp2, sp);
    else real_space_perp_current<<<dG, dB>>>(mom, g, kperp2, bmagInv, sp);
    ASSERT_CUDA(cudaGetLastError());
    reference_moment<<<dG, dB>>>(kernel, ref, g, kperp2, bmagInv, sp, c.nl, c.m_lo, shift);
    ASSERT_CUDA(cudaGetLastError());
  }
  ASSERT_CUDA(cudaDeviceSynchronize());
  std::vector<uint32_t> a(2*kNr), b(2*kNr), w0(2*kNr);
  ASSERT_CUDA(cudaMemcpy(a.data(), mom, sizeof(float2)*kNr, cudaMemcpyDeviceToHost));
  ASSERT_CUDA(cudaMemcpy(b.data(), ref, sizeof(float2)*kNr, cudaMemcpyDeviceToHost));
  std::memcpy(w0.data(), m0.data(), sizeof(float2)*kNr);
  ASSERT_CUDA(cudaFree(g)); ASSERT_CUDA(cudaFree(mom)); ASSERT_CUDA(cudaFree(ref));
  ASSERT_CUDA(cudaFree(kperp2)); ASSERT_CUDA(cudaFree(bmagInv));

  char line[240];
  for (size_t w = 0; w < a.size(); w++) {
    const size_t r = w/2;
    const int x = static_cast<int>((r/kNaky) % kNakx), y = static_cast<int>(r % kNaky);
    const bool unmasked = !(x == 0 && y == 0);
    res.words++;
    res.unmasked_words += unmasked;
    res.changed += unmasked && a[w] != w0[w];
    if (a[w] != b[w] && res.mismatches++ < 3) {
      std::snprintf(line, sizeof line,
                    "nl %d m_lo %d m0 %s %s word %zu (b_s %g / %g): kernel 0x%08x, reference 0x%08x\n", c.nl, c.m_lo,
                    c.zero_m0 ? "zero" : "random", kKernelNames[kernel], w, kp[r]*kRho2[0], kp[r]*kRho2[1], a[w], b[w]);
      res.report += line;
    }
  }
}

// fieldSolve calls density and perp_current only where m_lo == 0, par_current where m_lo <= 1
bool called(const Case& c, const Kernel k) { return c.m_lo == 0 || k == kParCurrent; }

TEST(RealSpaceMoments, MomentsEqualPerLForm)
{
  for (const float b : kLoSensitive)
    ASSERT_NE(exp2_arg(b, false), exp2_arg(b, true)) << "b_s " << b << " is not contraction-sensitive";
  for (const Case& c : kCases)
    for (const Kernel k : {kDensity, kParCurrent, kPerpCurrent}) {
      if (!called(c, k)) continue;
      Result r;
      run_case(c, k, 0, r);
      ASSERT_FALSE(HasFatalFailure());
      EXPECT_EQ(r.mismatches, 0) << r.report;
      EXPECT_GT(r.changed, r.unmasked_words/2) << "nl " << c.nl << " " << kKernelNames[k]
                                               << ": the kernel left most unmasked words at their initial value";
      std::printf("nl %2d m_lo %d m0 %-6s %-12s: %ld words, %ld unmasked, %ld changed, %ld mismatches\n", c.nl, c.m_lo,
                  c.zero_m0 ? "zero" : "random", kKernelNames[k], r.words, r.unmasked_words, r.changed, r.mismatches);
    }
}

TEST(RealSpaceMoments, ShiftMutantFails)
{
  for (const Kernel k : {kDensity, kParCurrent, kPerpCurrent}) {
    Result r;
    run_case({16, 0, false}, k, 1, r);
    ASSERT_FALSE(HasFatalFailure());
    EXPECT_GT(r.mismatches, 0) << kKernelNames[k] << ": the comparison does not detect J_{l+1} passed for J_l";
    std::printf("shift mutant, nl 16 %-12s: %ld mismatching words\n", kKernelNames[k], r.mismatches);
  }
}

}
