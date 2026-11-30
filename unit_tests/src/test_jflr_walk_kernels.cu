// The time-step kernels that read J_l from one walk of its recurrence (perf item KER-07b): conservation_terms
// (for_each_jflr_window, the moments in registers, stored once) and the kernels of h_moment (jflr_window at m = 0):
// h_gather_linked, scatter_damp_linked and chain_grid_tail's end damping. Each must equal, word for word, the former
// form: one Jflr(l, b), JflrB(l, b) or JflrA(l, b) call per term and, in conservation_terms, a read-modify-write of the
// three moments per l. The reference kernels below spell that form's arithmetic as the base's sm_80 SASS executes it
// (the FP sites of each kernel in the gx-notes KER-07b evidence), with libgx's Jflr and JflrB (out-of-line calls here,
// so no multiply-add pair crosses them). The references are therefore an oracle of the sm_80 (A100) build: on another
// architecture or compiler the base may contract differently, and the test can then fail without a defect.
//   conservation_terms, per l in increasing order: JB = J_l + J_{l-1}; H = fma(J_l phi, zt, g) then fma(bpar, JB, H);
//     uperp = fma(JB, H_{l,0}, uperp); upar = fma(J_l, fma(-(J_l apar) zt, vt, g_{l,1}), upar); t_bar = fma((sqrt2/3)
//     J_l, g_{l,m2}, t_bar) then fma((2/3) JA, H_{l,m0}, t_bar), JA = fma(l+1, J_{l+1}, fma(l, J_{l-1}, (2l) J_l)); for
//     nl = 1, t_bar = fma(sqrt2 J_0, g_{0,2}, t_bar); uperp times sqrtf(b) at the end;
//   H (h_moment): m = 0, fma(JB, bpar, fma(zt J_l, phi, g)); m = 1, fma(-((zt vt) J_l), apar, g); g otherwise;
//   scatter_damp_linked: v = GRhs + chain word; where nu != 0, v = fma(-(nu amp), H, v), with nu the end-damping
//     profile as scatter_damp_linked's SASS has it (the far end's (float) nz nLinks rounded before the subtraction);
//   chain_grid_tail (damping alone): v = fma(-(damp_nu amp), H, v) at ky > 0, damp_nu as damp_ends_nu_linked wrote it.
// Cases: grid nx 4, ny 16 (nyc 9), nz 16; b_s = kperp2 rho2 (rho2 = 2^-2, exact) cycles over five bands: 0 and
// 10^-6..10^4, Jflr's 2^S band 150..620 (the 2^S lift of J_0; its in-loop 2^64 rescale is out of reach at nl <= 8),
// 0..30, 10^-2..10, and kLoSensitive (b whose exp_mantissa exp2 argument depends on contracting x*L2E_LO, from
// test_real_space_moments, checked here as there). g, the fields and the initial outputs are seeded, with -0 and
// subnormals mixed in. nl in {1, 2, 4, 8}; conservation_terms on Hermite ranks m_lo 0..3 (nm 4, m_ghost 2): uperp and
// upar at m_lo 0 only; t_bar for nl > 1 at m_lo 0, 1, 2 (from the ghost slabs at 1 and 2), for nl = 1 at m_lo 0 only;
// nothing at m_lo 3 or at nl = 1, m_lo > 0 (the ranks that skip the walk). The H kernels at m_lo 0 and 1 (nm 3).
//   RescaleBandEqualPerLForm: nl 96, every b_s in 360..500, where S > 0 and the walk passes the in-loop rescale
//     (J scaled > 2^64) at l ~ 68 (b_s 360) to 53 (b_s 500), and J_l >= FLT_MIN from l ~ 37 (b_s 360) to 76 (b_s 500)
//     on, so coefficients after the rescale are nonzero; checked on the host for every b_s step of 1 (double estimate,
//     margin e^2) before the kernels run. conservation_terms at m_lo 0 and 1, the H kernels at m_lo 0. There
//     scatter_damp_linked is compared only: its H terms (J of about 1e-12) are absorbed in v of order 1, so a wrong J
//     need not change a word; the conservation moments start from +0 and keep them.
// Every output word must match, masked ones included, and the kernels must have computed something: of the unmasked
// words of the conservation moments that are nonzero at that m_lo, more than half are nonzero, and the others are
// zero; more than half of the words h_gather_linked and scatter_damp_linked write differ from their initial value, and
// more than an eighth of chain_grid_tail's (its damping profile is 0 in the middle of each chain).
//   ShiftMutantFails: the same comparison against references that read every J one l higher (a window walked once too
//     often) must report mismatches on every kernel, and on conservation_terms in the rescale band.
// Needs a GPU. Build: make test_jflr_walk_kernels (googletest at the tree's pinned commit). CI does not build it, as
// test_real_space_moments.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>
#include "gtest/gtest.h"
#include "device_funcs.h"
#include "species.h"
#include "linked_chains.h"
#include "chain_fft_plans.h"
#include "grad_parallel.h"

#define ASSERT_CUDA(call) ASSERT_EQ((call), cudaSuccess) << #call

namespace {

constexpr int kNx = 4, kNy = 16, kNyc = kNy/2 + 1, kNz = 16;
constexpr int kNaky = 1 + (kNy - 1)/3, kNakx = 1 + 2*((kNx - 1)/3);
constexpr unsigned int kNf = static_cast<unsigned int>(kNakx)*kNaky*kNz;
constexpr float kRho2 = 0x1p-2f;
constexpr float kSqrt2Over3 = 0x1.e2b7dep-2f; // sqrtf(2.f)/3.f
constexpr float kTwoThirds = 0x1.555556p-1f;  // 2.f/3.f
constexpr float kSqrt2 = 0x1.6a09e6p+0f;      // sqrtf(2.)
constexpr float kWidthfrac = 0.25f, kAmp = 0.3f;

// H of one point in the former form (the header); shift reads J one l higher
__device__ cuComplex ref_h(cuComplex g, int m, int l, float b, const cuComplex phi, const cuComplex apar,
                           const cuComplex bpar, const specie sp, int shift)
{
  if (m == 0) {
    const float s = __fmul_rn(sp.zt, Jflr(l + shift, b)), jb = JflrB(l + shift, b);
    g.x = __fmaf_rn(s, phi.x, g.x); g.y = __fmaf_rn(s, phi.y, g.y);
    g.x = __fmaf_rn(jb, bpar.x, g.x); g.y = __fmaf_rn(jb, bpar.y, g.y);
  }
  if (m == 1) {
    const float s = __fmul_rn(__fmul_rn(sp.zt, sp.vt), Jflr(l + shift, b));
    g.x = __fmaf_rn(-s, apar.x, g.x); g.y = __fmaf_rn(-s, apar.y, g.y);
  }
  return g;
}

// g + J_l phi zt + JB bpar, the former Hc_ of conservation_terms
__device__ cuComplex ref_hc(cuComplex g, float J, float JB, const cuComplex phi, const cuComplex bpar, float zt)
{
  g.x = __fmaf_rn(__fmul_rn(phi.x, J), zt, g.x); g.y = __fmaf_rn(__fmul_rn(phi.y, J), zt, g.y);
  g.x = __fmaf_rn(bpar.x, JB, g.x); g.y = __fmaf_rn(bpar.y, JB, g.y);
  return g;
}

// conservation_terms in the former per-l form (the header); g points at local moment 0 (ghost slabs before it)
__global__ void ref_conservation(cuComplex* upar_bar, cuComplex* uperp_bar, cuComplex* t_bar, const cuComplex* g,
                                 const cuComplex* phi, const cuComplex* apar, const cuComplex* bpar,
                                 const float* kperp2, const specie sp, int nl_, int nm_, int m_lo_, int m_ghost_,
                                 int shift)
{
  const unsigned int idxyz = blockIdx.x*blockDim.x + threadIdx.x;
  if (idxyz >= kNf) return;
  const unsigned int idy = idxyz % kNaky, idx = (idxyz / kNaky) % kNakx;
  if (!unmasked(idx, idy)) return;
  const cuComplex phi_ = phi[idxyz], apar_ = apar[idxyz], bpar_ = bpar[idxyz];
  const float b = __fmul_rn(kperp2[idxyz], sp.rho2);
  const int m2 = 2 - m_lo_, m0 = -m_lo_;
  const auto G = [&](int l, int m) { return g[static_cast<int>(idxyz) + static_cast<int>(kNf)*(l + nl_*m)]; };
  upar_bar[idxyz] = make_cuComplex(0.f, 0.f);
  uperp_bar[idxyz] = make_cuComplex(0.f, 0.f);
  t_bar[idxyz] = make_cuComplex(0.f, 0.f);
  for (int l = 0; l < nl_; l++) {
    const float J = Jflr(l + shift, b), Jm1 = Jflr(l - 1 + shift, b), Jp1 = Jflr(l + 1 + shift, b);
    const float JB = __fadd_rn(J, Jm1);
    if (m_lo_ == 0) {
      const cuComplex H = ref_hc(G(l, 0), J, JB, phi_, bpar_, sp.zt);
      cuComplex u = uperp_bar[idxyz];
      u.x = __fmaf_rn(JB, H.x, u.x); u.y = __fmaf_rn(JB, H.y, u.y);
      uperp_bar[idxyz] = u;
      const cuComplex g1 = G(l, 1);
      const float ax = __fmul_rn(__fmul_rn(apar_.x, J), sp.zt), ay = __fmul_rn(__fmul_rn(apar_.y, J), sp.zt);
      const float hx = __fmaf_rn(-ax, sp.vt, g1.x), hy = __fmaf_rn(-ay, sp.vt, g1.y);
      cuComplex p = upar_bar[idxyz];
      p.x = __fmaf_rn(J, hx, p.x); p.y = __fmaf_rn(J, hy, p.y);
      upar_bar[idxyz] = p;
    }
    cuComplex t = t_bar[idxyz];
    if (nl_ == 1 && m_lo_ == 0) {
      const float c = __fmul_rn(J, kSqrt2);
      const cuComplex g2 = G(l, 2);
      t.x = __fmaf_rn(c, g2.x, t.x); t.y = __fmaf_rn(c, g2.y, t.y);
    } else if (nl_ > 1 && m0 >= -m_ghost_ && m2 < nm_ + m_ghost_) {
      const float c1 = __fmul_rn(J, kSqrt2Over3);
      const cuComplex g2 = G(l, m2);
      t.x = __fmaf_rn(c1, g2.x, t.x); t.y = __fmaf_rn(c1, g2.y, t.y);
      const float JA = __fmaf_rn(static_cast<float>(l + 1), Jp1,
                                 __fmaf_rn(static_cast<float>(l), Jm1, __fmul_rn(static_cast<float>(2*l), J)));
      const float c2 = __fmul_rn(JA, kTwoThirds);
      const cuComplex H = ref_hc(G(l, m0), J, JB, phi_, bpar_, sp.zt);
      t.x = __fmaf_rn(c2, H.x, t.x); t.y = __fmaf_rn(c2, H.y, t.y);
    }
    t_bar[idxyz] = t;
  }
  const float sb = sqrtf(b);
  cuComplex u = uperp_bar[idxyz];
  u.x = __fmul_rn(u.x, sb); u.y = __fmul_rn(u.y, sb);
  uperp_bar[idxyz] = u;
}

// h_gather_linked in the former form, out.first = 0: chain word (z, j) of map index k = H of (l, m) moment j
__global__ void ref_h_gather(const cuComplex* g, const cuComplex* phi, const cuComplex* apar, const cuComplex* bpar,
                             const float* kperp2, const specie sp, LinkedChainsOut out, int nl_, int m_lo_,
                             int nm_glob_, int shift)
{
  const unsigned int k = blockIdx.x*blockDim.x + threadIdx.x, idz = blockIdx.y;
  const unsigned int j = blockIdx.z;
  if (k >= static_cast<unsigned int>(kNaky*kNakx) || static_cast<int>(j) >= out.count) return;
  const ChainLine line = chain_line(kNz, out.p_map[k], out.nLinks_map[k], out.n_map[k], out.nChains_map[k]);
  const unsigned int idxyz = k + static_cast<unsigned int>(kNaky*kNakx)*idz;
  const float b = __fmul_rn(sp.rho2, kperp2[idxyz]);
  const int l = static_cast<int>(j) % nl_, m = static_cast<int>(j)/nl_ + m_lo_;
  cuComplex H = make_cuComplex(0.f, 0.f);
  if (m < kz_operator_h_moments(nm_glob_)) {
    const cuComplex g_ = m < nm_glob_ ? g[idxyz + kNf*j] : make_cuComplex(0.f, 0.f);
    H = ref_h(g_, m, l, b, phi[idxyz], apar[idxyz], bpar[idxyz], sp, shift);
  }
  out.G_linked[out.c_map[k]][line.offset + chain_word(line, idz, j)] = H;
}

// scatter_damp_linked in the former form (accumulate), its profile as its SASS evaluates it (the header)
__global__ void ref_scatter_damp(cuComplex* const* G_linked, cuComplex* GRhs, const cuComplex* G, const cuComplex* phi,
                                 const cuComplex* apar, const cuComplex* bpar, const float* kperp2, const specie sp,
                                 const int* p_map, const int* n_map, const int* c_map, const int* nLinks_map,
                                 const int* nChains_map, int nmoms, int nl_, int m_lo_, int shift)
{
  const unsigned int idy = blockIdx.x*blockDim.x + threadIdx.x, idx = blockIdx.y, idzlm = blockIdx.z;
  if (idy >= static_cast<unsigned int>(kNaky) || idx >= static_cast<unsigned int>(kNakx) || !unmasked(idx, idy)) return;
  const unsigned int idz = idzlm % kNz, idlm = idzlm / kNz;
  const unsigned int idxy = idy + kNaky*idx;
  const unsigned int globalIdx = idy + kNaky*(idx + kNakx*idzlm);
  const int idlink = idz + kNz*(p_map[idxy] + nLinks_map[idxy]*(n_map[idxy] + nChains_map[idxy]*idlm));
  const cuComplex w = G_linked[c_map[idxy]][idlink], r = GRhs[globalIdx];
  cuComplex v = make_cuComplex(__fadd_rn(r.x, w.x), __fadd_rn(r.y, w.y));
  float nu = 0.f;
  if (idy > 0) {
    const unsigned int idzp = idz + kNz*p_map[idxy], nLinks = nLinks_map[idxy];
    int width = static_cast<int>(__fmul_rn(static_cast<float>(kNz*nLinks), kWidthfrac));
    if (width == 0) width = 1;
    float x = -1.f;
    if (idzp <= static_cast<unsigned int>(width)) x = static_cast<float>(idzp)/width;
    else if (idzp >= kNz*nLinks - width)
      x = __fadd_rn(__fmul_rn(static_cast<float>(kNz), static_cast<float>(nLinks)), -static_cast<float>(idzp))/width;
    if (x != -1.f) {
      const float x3 = __fmul_rn(x, __fmul_rn(x, x));
      const float den = __fmaf_rn(x, x3, 1.f);
      const float num = __fmul_rn(x, __fadd_rn(x, x));
      nu = __fmaf_rn(-num, 1.f/den, 1.f);
    }
  }
  if (nu != 0.f) {
    const unsigned int idxyz = idy + kNaky*(idx + kNakx*idz);
    const float b = __fmul_rn(kperp2[idxyz], sp.rho2);
    const cuComplex H = ref_h(G[globalIdx], static_cast<int>(idlm)/nl_ + m_lo_, static_cast<int>(idlm) % nl_, b,
                              phi[idxyz], apar[idxyz], bpar[idxyz], sp, shift);
    const float sa = __fmul_rn(nu, kAmp);
    v.x = __fmaf_rn(-sa, H.x, v.x); v.y = __fmaf_rn(-sa, H.y, v.y);
  }
  GRhs[globalIdx] = v;
}

// chain_grid_tail with the damping alone in the former form: v = v - damp_nu amp H at ky > 0
__global__ void ref_tail_damp(const ChainGridPoint* points, const cuComplex* G, const cuComplex* phi,
                              const cuComplex* apar, const cuComplex* bpar, const float* kperp2, const specie sp,
                              int nl_, int m_lo_, cuComplex* GRhs, int shift)
{
  const unsigned int idy = blockIdx.x*blockDim.x + threadIdx.x, idx = blockIdx.y, idzlm = blockIdx.z;
  if (idy >= static_cast<unsigned int>(kNaky) || idx >= static_cast<unsigned int>(kNakx) || idy == 0 ||
      !unmasked(idx, idy)) return;
  const unsigned int idz = idzlm % kNz, idlm = idzlm / kNz;
  const unsigned int globalIdx = idy + kNaky*(idx + kNakx*idzlm), idxyz = idy + kNaky*(idx + kNakx*idz);
  const float b = __fmul_rn(kperp2[idxyz], sp.rho2);
  const cuComplex H = ref_h(G[globalIdx], static_cast<int>(idlm)/nl_ + m_lo_, static_cast<int>(idlm) % nl_, b,
                            phi[idxyz], apar[idxyz], bpar[idxyz], sp, shift);
  const float sa = __fmul_rn(points[idxyz].damp_nu, kAmp);
  cuComplex v = GRhs[globalIdx];
  v.x = __fmaf_rn(-sa, H.x, v.x); v.y = __fmaf_rn(-sa, H.y, v.y);
  GRhs[globalIdx] = v;
}

// Reproducible uniform floats in [-1, 1) (64-bit LCG), with -0 every 89th and a subnormal every 997th word
struct Rng {
  uint64_t state;
  float operator()()
  {
    state = state*6364136223846793005ull + 1442695040888963407ull;
    return static_cast<float>(state >> 40) * 0x1p-23f - 1.f;
  }
};

std::vector<cuComplex> seeded(std::size_t n, Rng& u)
{
  std::vector<cuComplex> v(n);
  for (std::size_t i = 0; i < n; i++) {
    v[i] = make_cuComplex(u(), u());
    if (i % 89 == 7) v[i].x = -0.f;
    if (i % 997 == 13) v[i].y = 1e-40f;
  }
  return v;
}

// exp_mantissa's exp2 argument (t - n) + e at x = -b/2 with x*L2E_LO rounded on its own (contracted = false) or
// contracted into the FMA; the volatile keeps the host compiler from contracting the first form (as in
// test_real_space_moments)
float exp2_arg(const float b, const bool contracted)
{
  const float HI = 1.44269502162933349609375f, LO = 1.925963033500011079e-08f;
  const float x = -0.5f*b, t = x*HI, A = std::fmaf(x, HI, -t);
  volatile float p = x*LO;
  const float e = contracted ? std::fmaf(x, LO, A) : A + p;
  return (t - std::rint(t)) + e;
}
// b_s in KER-12's contraction-sensitive band (test_real_space_moments' kLoSensitive)
const float kLoSensitive[8] = {1.3860082626342773f, 1.3862943649291992f, 1.3863283395767212f, 1.3864797353744507f,
                               5.544033050537109f, 5.545177459716797f, 5.545313358306885f, 5.545918941497803f};
constexpr float kRescaleLo = 360.f, kRescaleHi = 500.f;
enum class Bands { kMixed, kRescale };

// kperp2 of each (ky, kx, z) point: b_s = kperp2 rho2 cycles over the five bands of the header (kMixed), or lies in
// kRescaleLo..kRescaleHi (kRescale)
std::vector<float> seeded_kperp2(Rng& u, const Bands bands)
{
  std::vector<float> kp(kNf);
  for (unsigned int r = 0; r < kNf; r++) {
    const float v = 0.5f*(u() + 1.f);
    float bs;
    if (bands == Bands::kRescale) bs = kRescaleLo + (kRescaleHi - kRescaleLo)*v;
    else switch (r % 5) {
      case 0: bs = r % 61 == 0 ? 0.f : std::pow(10.f, -6.f + 10.f*v); break;
      case 1: bs = 150.f + 470.f*v; break;
      case 2: bs = 30.f*v; break;
      case 3: bs = std::pow(10.f, -2.f + 3.f*v); break;
      default: bs = kLoSensitive[(r/5) % 8]; break;
    }
    kp[r] = bs/kRho2;
  }
  return kp;
}

// Whether the walk at b_s takes JflrRecurrence's in-loop rescale before row n - 1 and J_{n-1} is a normal float
// (double estimate of ln J: -b/2 + l ln(b/2) - ln l!, the scaled J = J 2^S, S = -125 - round(-b/2 log2 e)), with a
// margin of 2 in ln on both conditions
bool reaches_rescale(const float bs, const int n)
{
  const double x = 0.5*bs, ln2 = std::log(2.0);
  const int S = std::max(0, -125 - static_cast<int>(std::lrint(-x/ln2)));
  if (S == 0) return false;
  bool rescaled = false;
  for (int l = 1; l < n; l++)
    if (-x + l*std::log(x) - std::lgamma(l + 1.0) + S*ln2 > 64*ln2 + 2) rescaled = true;
  const double ln_last = -x + (n - 1)*std::log(x) - std::lgamma(static_cast<double>(n));
  return rescaled && ln_last > -126*ln2 + 2;
}

specie make_species()
{
  specie sp;
  std::memset(&sp, 0, sizeof sp);
  sp.rho2 = kRho2; sp.zt = 1.7f; sp.vt = 0.8f;
  return sp;
}

template <typename T> void upload(T** d, const std::vector<T>& h, bool& ok)
{
  ok = ok && cudaMalloc(d, sizeof(T)*h.size()) == cudaSuccess &&
       cudaMemcpy(*d, h.data(), sizeof(T)*h.size(), cudaMemcpyHostToDevice) == cudaSuccess;
}

// Words of a and b that differ (report: the first few) and words of a that differ from w0
struct Compare { long mismatches = 0, words = 0, changed = 0; std::string report; };

void compare(const char* what, const std::vector<cuComplex>& a, const std::vector<cuComplex>& b,
             const std::vector<cuComplex>& w0, Compare& c)
{
  std::vector<uint32_t> wa(2*a.size()), wb(2*b.size()), wi(2*w0.size());
  std::memcpy(wa.data(), a.data(), sizeof(cuComplex)*a.size());
  std::memcpy(wb.data(), b.data(), sizeof(cuComplex)*b.size());
  std::memcpy(wi.data(), w0.data(), sizeof(cuComplex)*w0.size());
  char line[200];
  for (std::size_t w = 0; w < wa.size(); w++) {
    c.words++;
    c.changed += wa[w] != wi[w];
    if (wa[w] != wb[w] && c.mismatches++ < 3) {
      std::snprintf(line, sizeof line, "%s word %zu: kernel 0x%08x, reference 0x%08x\n", what, w, wa[w], wb[w]);
      c.report += line;
    }
  }
}

template <typename T> std::vector<T> download(const T* d, std::size_t n, bool& ok)
{
  std::vector<T> h(n);
  ok = ok && cudaMemcpy(h.data(), d, sizeof(T)*n, cudaMemcpyDeviceToHost) == cudaSuccess;
  return h;
}

// conservation_terms against ref_conservation at nl, m_lo (nm 4, m_ghost 2); the three moments compared as one word
// list. writable: the unmasked words of the moments that are nonzero at this m_lo; nonzero: the unmasked words of the
// kernel's three moments that are not +-0.
void run_conservation(int nl_, int m_lo_, int shift, Bands bands, Compare& c, long& writable, long& nonzero)
{
  constexpr int nm_ = 4, m_ghost_ = 2;
  setdev_constants(kNx, kNy, kNyc, kNz, 1, nm_, nl_, 1, 1, 0, 1, m_lo_, m_lo_ + nm_, m_ghost_, m_lo_ + nm_);
  ASSERT_CUDA(cudaGetLastError());
  Rng u{0x9e3779b97f4a7c15ull ^ static_cast<uint64_t>(nl_*131 + m_lo_*7)};
  const std::vector<float> kp = seeded_kperp2(u, bands);
  const std::vector<cuComplex> gh = seeded(static_cast<std::size_t>(kNf)*nl_*(nm_ + 2*m_ghost_), u);
  const std::vector<cuComplex> phi = seeded(kNf, u), apar = seeded(kNf, u), bpar = seeded(kNf, u);
  const std::vector<cuComplex> m0 = seeded(3*static_cast<std::size_t>(kNf), u);
  bool ok = true;
  cuComplex *g, *phi_d, *apar_d, *bpar_d, *out, *ref;
  float* kp_d;
  upload(&g, gh, ok); upload(&phi_d, phi, ok); upload(&apar_d, apar, ok); upload(&bpar_d, bpar, ok);
  upload(&out, m0, ok); upload(&ref, m0, ok); upload(&kp_d, kp, ok);
  ASSERT_TRUE(ok) << "allocation or copy failed";
  const specie sp = make_species();
  const cuComplex* g0 = g + static_cast<std::size_t>(kNf)*nl_*m_ghost_;
  // Linear_GK::rhs's launch
  const int nt1 = std::min(static_cast<int>(kNf), 256), nb1 = 1 + (static_cast<int>(kNf) - 1)/nt1;
  conservation_terms<<<nb1, nt1>>>(out, out + kNf, out + 2*kNf, g0, phi_d, apar_d, bpar_d, kp_d, sp);
  ASSERT_CUDA(cudaGetLastError());
  ref_conservation<<<nb1, nt1>>>(ref, ref + kNf, ref + 2*kNf, g0, phi_d, apar_d, bpar_d, kp_d, sp, nl_, nm_, m_lo_,
                                 m_ghost_, shift);
  ASSERT_CUDA(cudaGetLastError());
  ASSERT_CUDA(cudaDeviceSynchronize());
  const std::vector<cuComplex> a = download(out, 3*kNf, ok), b = download(ref, 3*kNf, ok);
  ASSERT_TRUE(ok) << "copy failed";
  for (void* p : {static_cast<void*>(g), static_cast<void*>(phi_d), static_cast<void*>(apar_d),
                  static_cast<void*>(bpar_d), static_cast<void*>(out), static_cast<void*>(ref),
                  static_cast<void*>(kp_d)}) ASSERT_CUDA(cudaFree(p));
  compare("conservation_terms", a, b, m0, c);
  long unmasked_points = 0;
  nonzero = 0;
  for (unsigned int r = 0; r < kNf; r++) {
    const int x = static_cast<int>((r/kNaky) % kNakx), y = static_cast<int>(r % kNaky);
    if (x == 0 && y == 0) continue;
    unmasked_points++;
    for (int k = 0; k < 3; k++) nonzero += (a[r + k*kNf].x != 0.f) + (a[r + k*kNf].y != 0.f);
  }
  const bool t_written = (nl_ == 1 && m_lo_ == 0) || (nl_ > 1 && m_lo_ <= m_ghost_);
  writable = 2*unmasked_points*((m_lo_ == 0 ? 2 : 0) + (t_written ? 1 : 0));
}

// The kernels of h_moment against their references at nl, m_lo (nm 3) on one class of single-link chains (chain n =
// map index k), with the damping profile of damp_ends_nu_linked in a chain grid without chains
struct HResult { Compare gather, scatter, tail; long gather_writable = 0, damp_writable = 0; };

void run_h_kernels(int nl_, int m_lo_, int shift, Bands bands, HResult& res)
{
  constexpr int nm_ = 3;
  const int nmoms = nl_*nm_, nm_glob_ = m_lo_ + nm_, nk = kNaky*kNakx;
  setdev_constants(kNx, kNy, kNyc, kNz, 1, nm_, nl_, 1, 1, 0, 1, m_lo_, m_lo_ + nm_, 0, nm_glob_);
  ASSERT_CUDA(cudaGetLastError());
  Rng u{0x2545f4914f6cdd1dull ^ static_cast<uint64_t>(nl_*131 + m_lo_*7)};
  const std::size_t nG = static_cast<std::size_t>(kNf)*nmoms, nC = static_cast<std::size_t>(kNz)*nk*nmoms;
  const std::vector<float> kp = seeded_kperp2(u, bands);
  const std::vector<cuComplex> gh = seeded(nG, u), phi = seeded(kNf, u), apar = seeded(kNf, u), bpar = seeded(kNf, u);
  const std::vector<cuComplex> chains0 = seeded(nC, u), rhs0 = seeded(nG, u);
  std::vector<int> p_map(nk, 0), n_map(nk), c_map(nk, 0), nl_map(nk, 1), nc_map(nk, nk);
  for (int k = 0; k < nk; k++) n_map[k] = k;
  bool ok = true;
  cuComplex *g, *phi_d, *apar_d, *bpar_d, *ch_k, *ch_r, *rhs_k, *rhs_r;
  float* kp_d;
  int *p_d, *n_d, *c_d, *nl_d, *nc_d;
  upload(&g, gh, ok); upload(&phi_d, phi, ok); upload(&apar_d, apar, ok); upload(&bpar_d, bpar, ok);
  upload(&kp_d, kp, ok); upload(&ch_k, chains0, ok); upload(&ch_r, chains0, ok);
  upload(&p_d, p_map, ok); upload(&n_d, n_map, ok); upload(&c_d, c_map, ok); upload(&nl_d, nl_map, ok);
  upload(&nc_d, nc_map, ok);
  cuComplex **cl_k, **cl_r;
  upload(&cl_k, std::vector<cuComplex*>{ch_k}, ok); upload(&cl_r, std::vector<cuComplex*>{ch_r}, ok);
  ASSERT_TRUE(ok) << "allocation or copy failed";
  const specie sp = make_species();

  // h_gather_linked (a chain_producer_launch-like shape: chain points on x, z on y, moments on z)
  const LinkedChainsOut out_k = {cl_k, p_d, n_d, c_d, nl_d, nc_d, 0, nmoms};
  const LinkedChainsOut out_r = {cl_r, p_d, n_d, c_d, nl_d, nc_d, 0, nmoms};
  h_gather_linked<<<dim3(1 + (nk - 1)/32, kNz, 2), dim3(32, 1, 2)>>>(g, phi_d, apar_d, bpar_d, kp_d, sp, out_k);
  ASSERT_CUDA(cudaGetLastError());
  ref_h_gather<<<dim3(1 + (nk - 1)/32, kNz, nmoms), dim3(32, 1, 1)>>>(g, phi_d, apar_d, bpar_d, kp_d, sp, out_r, nl_,
                                                                      m_lo_, nm_glob_, shift);
  ASSERT_CUDA(cudaGetLastError());
  ASSERT_CUDA(cudaDeviceSynchronize());
  compare("h_gather_linked", download(ch_k, nC, ok), download(ch_r, nC, ok), chains0, res.gather);

  // scatter_damp_linked (accumulate) from the seeded chains into a seeded GRhs
  ASSERT_CUDA(cudaMemcpy(ch_k, chains0.data(), sizeof(cuComplex)*nC, cudaMemcpyHostToDevice));
  upload(&rhs_k, rhs0, ok); upload(&rhs_r, rhs0, ok);
  ASSERT_TRUE(ok) << "allocation or copy failed";
  const dim3 dB(32, 1, 4), dG(1, kNakx, 1 + (kNz*nmoms - 1)/4);
  scatter_damp_linked<<<dG, dB>>>(cl_k, rhs_k, g, phi_d, apar_d, bpar_d, kp_d, sp, p_d, n_d, c_d, nl_d, nc_d, nmoms,
                                  true, kWidthfrac, kAmp);
  ASSERT_CUDA(cudaGetLastError());
  ref_scatter_damp<<<dim3(1, kNakx, kNz*nmoms), dim3(32, 1, 1)>>>(cl_k, rhs_r, g, phi_d, apar_d, bpar_d, kp_d, sp, p_d,
                                                                   n_d, c_d, nl_d, nc_d, nmoms, nl_, m_lo_, shift);
  ASSERT_CUDA(cudaGetLastError());
  ASSERT_CUDA(cudaDeviceSynchronize());
  compare("scatter_damp_linked", download(rhs_k, nG, ok), download(rhs_r, nG, ok), rhs0, res.scatter);

  // chain_grid_tail, the damping alone, on a chain grid without chains (test_dampends_linked's setup)
  ChainGridPoint* points;
  ASSERT_CUDA(cudaMalloc(&points, sizeof(ChainGridPoint)*kNf));
  ASSERT_CUDA(cudaMemset(points, 0, sizeof(ChainGridPoint)*kNf));
  damp_ends_nu_linked_launch(points, p_d, nl_d, kWidthfrac, dim3(1, kNakx, 1), dim3(32, 1, 1), kNz, 0, MPI_COMM_WORLD);
  ASSERT_CUDA(cudaGetLastError());
  ASSERT_CUDA(cudaMemcpy(rhs_k, rhs0.data(), sizeof(cuComplex)*nG, cudaMemcpyHostToDevice));
  ASSERT_CUDA(cudaMemcpy(rhs_r, rhs0.data(), sizeof(cuComplex)*nG, cudaMemcpyHostToDevice));
  ChainGridTail t = {};
  t.chains_first = nmoms; t.damp = true; t.amp = kAmp;
  chain_grid_tail<<<dG, dB>>>(points, t, g, phi_d, apar_d, bpar_d, kp_d, sp, nmoms, rhs_k);
  ASSERT_CUDA(cudaGetLastError());
  ref_tail_damp<<<dim3(1, kNakx, kNz*nmoms), dim3(32, 1, 1)>>>(points, g, phi_d, apar_d, bpar_d, kp_d, sp, nl_, m_lo_,
                                                                rhs_r, shift);
  ASSERT_CUDA(cudaGetLastError());
  ASSERT_CUDA(cudaDeviceSynchronize());
  compare("chain_grid_tail", download(rhs_k, nG, ok), download(rhs_r, nG, ok), rhs0, res.tail);
  ASSERT_TRUE(ok) << "copy failed";

  for (void* p : {static_cast<void*>(g), static_cast<void*>(phi_d), static_cast<void*>(apar_d),
                  static_cast<void*>(bpar_d), static_cast<void*>(kp_d), static_cast<void*>(ch_k),
                  static_cast<void*>(ch_r), static_cast<void*>(rhs_k), static_cast<void*>(rhs_r),
                  static_cast<void*>(p_d), static_cast<void*>(n_d), static_cast<void*>(c_d), static_cast<void*>(nl_d),
                  static_cast<void*>(nc_d), static_cast<void*>(cl_k), static_cast<void*>(cl_r),
                  static_cast<void*>(points)}) ASSERT_CUDA(cudaFree(p));
  // words each kernel can change: every chain word (h_gather_linked); the unmasked ky > 0 points of every moment
  // (the damping), where the chain word or the damping changes GRhs
  res.gather_writable = 2*static_cast<long>(nC);
  const long damp_points = static_cast<long>(kNakx)*(kNaky - 1);
  res.damp_writable = 2*damp_points*kNz*nmoms;
}

const int kNl[] = {1, 2, 4, 8};

TEST(JflrWalkKernels, ConservationTermsEqualPerLForm)
{
  for (const float b : kLoSensitive)
    ASSERT_NE(exp2_arg(b, false), exp2_arg(b, true)) << "b_s " << b << " is not contraction-sensitive";
  for (const int nl_ : kNl)
    for (int m_lo_ = 0; m_lo_ <= 3; m_lo_++) {
      Compare c;
      long writable = 0, nonzero = 0;
      run_conservation(nl_, m_lo_, 0, Bands::kMixed, c, writable, nonzero);
      ASSERT_FALSE(HasFatalFailure());
      EXPECT_EQ(c.mismatches, 0) << c.report;
      if (writable > 0)
        EXPECT_GT(nonzero, writable/2) << "nl " << nl_ << " m_lo " << m_lo_ << ": most computed words are zero";
      else
        EXPECT_EQ(nonzero, 0) << "nl " << nl_ << " m_lo " << m_lo_ << ": no moment is computed here";
      std::printf("conservation_terms nl %d m_lo %d: %ld words, %ld computed, %ld nonzero, %ld mismatches\n", nl_,
                  m_lo_, c.words, writable, nonzero, c.mismatches);
    }
}

TEST(JflrWalkKernels, HMomentKernelsEqualPerLForm)
{
  for (const int nl_ : kNl)
    for (int m_lo_ = 0; m_lo_ <= 1; m_lo_++) {
      HResult r;
      run_h_kernels(nl_, m_lo_, 0, Bands::kMixed, r);
      ASSERT_FALSE(HasFatalFailure());
      EXPECT_EQ(r.gather.mismatches, 0) << r.gather.report;
      EXPECT_EQ(r.scatter.mismatches, 0) << r.scatter.report;
      EXPECT_EQ(r.tail.mismatches, 0) << r.tail.report;
      EXPECT_GT(r.gather.changed, r.gather_writable/2) << "h_gather_linked nl " << nl_ << " m_lo " << m_lo_;
      EXPECT_GT(r.scatter.changed, r.damp_writable/2) << "scatter_damp_linked nl " << nl_ << " m_lo " << m_lo_;
      EXPECT_GT(r.tail.changed, r.damp_writable/8) << "chain_grid_tail nl " << nl_ << " m_lo " << m_lo_;
      std::printf("nl %d m_lo %d: h_gather_linked %ld words %ld changed %ld mismatches; scatter_damp_linked %ld changed "
                  "%ld mismatches; chain_grid_tail %ld changed (of %ld damped) %ld mismatches\n", nl_, m_lo_,
                  r.gather.words, r.gather.changed, r.gather.mismatches, r.scatter.changed, r.scatter.mismatches,
                  r.tail.changed, r.damp_writable, r.tail.mismatches);
    }
}

TEST(JflrWalkKernels, RescaleBandEqualPerLForm)
{
  constexpr int nl_ = 96;
  for (float b = kRescaleLo; b <= kRescaleHi; b += 1.f)
    ASSERT_TRUE(reaches_rescale(b, nl_)) << "b_s " << b << " does not reach the in-loop rescale with J_" << nl_ - 1
                                         << " normal";
  for (int m_lo_ = 0; m_lo_ <= 1; m_lo_++) {
    Compare c;
    long writable = 0, nonzero = 0;
    run_conservation(nl_, m_lo_, 0, Bands::kRescale, c, writable, nonzero);
    ASSERT_FALSE(HasFatalFailure());
    EXPECT_EQ(c.mismatches, 0) << c.report;
    EXPECT_GT(nonzero, writable/2) << "nl " << nl_ << " m_lo " << m_lo_ << ": most computed words are zero";
    std::printf("rescale band, conservation_terms nl %d m_lo %d: %ld words, %ld computed, %ld nonzero, "
                "%ld mismatches\n", nl_, m_lo_, c.words, writable, nonzero, c.mismatches);
  }
  HResult r;
  run_h_kernels(nl_, 0, 0, Bands::kRescale, r);
  ASSERT_FALSE(HasFatalFailure());
  EXPECT_EQ(r.gather.mismatches, 0) << r.gather.report;
  EXPECT_EQ(r.scatter.mismatches, 0) << r.scatter.report;
  EXPECT_EQ(r.tail.mismatches, 0) << r.tail.report;
  EXPECT_GT(r.gather.changed, r.gather_writable/2) << "h_gather_linked, rescale band";
  std::printf("rescale band, nl %d m_lo 0: h_gather_linked %ld mismatches, scatter_damp_linked %ld, "
              "chain_grid_tail %ld\n", nl_, r.gather.mismatches, r.scatter.mismatches, r.tail.mismatches);
}

TEST(JflrWalkKernels, ShiftMutantFails)
{
  Compare c;
  long writable = 0, nonzero = 0;
  run_conservation(4, 0, 1, Bands::kMixed, c, writable, nonzero);
  ASSERT_FALSE(HasFatalFailure());
  EXPECT_GT(c.mismatches, 0) << "conservation_terms: the comparison does not detect J_{l+1} read for J_l";
  HResult r;
  run_h_kernels(4, 0, 1, Bands::kMixed, r);
  ASSERT_FALSE(HasFatalFailure());
  EXPECT_GT(r.gather.mismatches, 0) << "h_gather_linked: the comparison does not detect J_{l+1} read for J_l";
  EXPECT_GT(r.scatter.mismatches, 0) << "scatter_damp_linked: the comparison does not detect J_{l+1} read for J_l";
  EXPECT_GT(r.tail.mismatches, 0) << "chain_grid_tail: the comparison does not detect J_{l+1} read for J_l";
  std::printf("shift mutant, nl 4: conservation_terms %ld, h_gather_linked %ld, scatter_damp_linked %ld, "
              "chain_grid_tail %ld mismatching words\n", c.mismatches, r.gather.mismatches, r.scatter.mismatches,
              r.tail.mismatches);
  Compare cr;
  run_conservation(96, 0, 1, Bands::kRescale, cr, writable, nonzero);
  ASSERT_FALSE(HasFatalFailure());
  EXPECT_GT(cr.mismatches, 0) << "conservation_terms, rescale band: the comparison does not detect J_{l+1} for J_l";
  std::printf("shift mutant, rescale band nl 96: conservation_terms %ld mismatching words\n", cr.mismatches);
}

}
