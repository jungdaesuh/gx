// Fused on-chip shared-memory 1D z-FFT + parallel kz-operators for GradParallelLinked (KZ-06).
//
// Two-layer Stockham autosort DIT mixed-radix engine (natural order in and out, exact cuFFT sign/normalization):
//   1. 12 compile-time specialized warp-synchronous engines (T divides 32, __syncwarp only, zero integer divisions,
//      conflict-free SMEM layouts, multi-chain-per-warp packing):
//        TeamFFT (single-buffer in-place, fft_team.cuh):
//          N=48  (T=4,  Rad<12,4>),   N=64  (T=8, Rad<8,8> SKEW8),
//          N=96  (T=8,  Rad<4,4,6> LAYOUT96),  N=192 (T=16, Rad<12,4,4>)
//        StockhamCT (padded ping-pong, compile-time radices):
//          N=24  (T=4,  Rad<6,4>),    N=72  (T=8, Rad<9,8>),
//          N=120 (T=8,  Rad<5,3,8>),  N=144 (T=16, Rad<12,12>),
//          N=240 (T=16, Rad<8,5,6>),  N=288 (T=32, Rad<12,6,4>),
//          N=384 (T=32, Rad<12,8,4>), N=512 (T=32, Rad<8,8,8>)
//   2. 3 general fast-div Stockham fallback tiers (radices 2, 3, 4, 5, 6, 7, 8, 9 + exact prime stages 11, 13,
//      FastDivU32 throughout) covering all remaining lengths in [2, 1024] within the 48 KiB SMEM limit.
//
// Every FFT kernel is 100% (chain, l, m)-parallel (zero Hermite serialization, ~44-64 regs, 0 spills):
//   - Low-vt species (vt <= 1.5, kz_operator):
//       * Small-nk linear decks (nk <= 128): 2-pass direct fusion (H-gather + fwd SMEM FFT -> G_linked_kz, then
//         L2-hot kz_combine + inv SMEM FFT + scatter_damp -> rhs).
//       * Large-nk nonlinear decks (nk > 128): coalesced 100%-parallel fwd SMEM FFT -> 1-launch 0-SMEM
//         kz_combine_all -> coalesced 100%-parallel inv SMEM FFT between GX's coalesced h_gather_linked and
//         scatter_damp_linked_coalesced (overlapped with cuFFT fallback streams for N > 1024).
//   - High-vt species (vt > 1.5, electrons — C1S3 separation preserved unconditionally):
//       * dz_from_chains / dz_chains_inplace / abs_dz_transform fuse fwd SMEM FFT -> (i*kz/N or |kz|/N) -> inv SMEM
//         FFT per chain (+ direct scatter to res when nk <= 128).

#include "zfft_fused.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <numeric>

#include "chain_fft_plans.h"
#include "compact_modes.h"
#include "get_error.h"

#if defined(__HIPCC__)

// HIP/ROCm backend: unconditionally disable fused z-FFT until wavefront-64 team synchronization is implemented.
// Keeps zfft_fused.o warning-free under hipcc without substituting __syncthreads() for warp barriers.
bool ZfftFused::enabled(bool /*use_fft_callbacks*/) { return false; }

ZfftFused::ZfftFused(int nClasses, const int* /*nLinks*/, const int* /*nChains*/, const int* const* /*ikxLinked_h*/,
                     const int* const* /*ikyLinked_h*/, float* const* /*kzLinked*/, cuComplex* const* /*g_linked*/,
                     cuComplex* const* /*g_linked_kz*/, cuComplex* const* /*g_linked_abs_dz*/, int /*nx*/,
                     ZfftGridDims dims, int /*num_sms*/)
    : dims_(dims), nz_div_(make_fast_div_u32(static_cast<unsigned int>(std::max(1, dims.nz)))),
      class_supported_(nClasses, false)
{
  fallback_classes_.reserve(nClasses);
  for (int c = 0; c < nClasses; ++c) fallback_classes_.push_back(c);
}

ZfftFused::~ZfftFused() = default;

void ZfftFused::join_work_streams(int /*used_streams*/, cudaStream_t /*main_stream*/) const {}

void ZfftFused::parallel_terms_direct(const cuComplex* /*g*/, const cuComplex* /*phi*/, const cuComplex* /*apar*/,
                                      const cuComplex* /*bpar*/, const float* /*kperp2*/, const specie& /*sp*/,
                                      const KzParallelTerms& /*t*/, cuComplex* /*rhs*/, cudaStream_t /*main_stream*/,
                                      const float* /*damp_amp*/) const
{}

int ZfftFused::kz_fused_chains(const KzParallelTerms& /*t*/, cudaStream_t /*main_stream*/, bool /*defer_join*/) const
{
  return 0;
}

int ZfftFused::launch_chain_op(cuComplex* /*res*/, bool /*accumulate*/, int /*n_moms*/, int /*op_mode*/,
                               cudaStream_t /*main_stream*/, bool /*defer_join*/) const
{
  return 0;
}

void ZfftFused::dz_from_chains(cuComplex* /*res*/, bool /*accumulate*/, cudaStream_t /*main_stream*/) const {}

int ZfftFused::dz_chains_inplace(cudaStream_t /*main_stream*/, bool /*defer_join*/) const { return 0; }

int ZfftFused::abs_dz_transform(int /*abs_dz_count*/, cudaStream_t /*main_stream*/, bool /*defer_join*/) const
{
  return 0;
}

#else  // !defined(__HIPCC__)

#include "fft_team.cuh"

namespace {

constexpr int ZFFT_TIER0_WARPS_PER_BLOCK = 4;
constexpr double ZFFT_TWO_PI = 6.283185307179586476925286766559005768;

constexpr float ZFFT_SIN60 = 0.866025403784438646763723170752936183f;   // sin(2*pi/3)
constexpr float ZFFT_RSQRT2 = 0.707106781186547524400844362104849039f;  // cos(pi/4)
constexpr float ZFFT_COS72 = 0.309016994374947424102293417182819059f;   // cos(2*pi/5)
constexpr float ZFFT_COS144 = -0.809016994374947424102293417182819059f; // cos(4*pi/5)
constexpr float ZFFT_SIN72 = 0.951056516295153572116439333379382143f;   // sin(2*pi/5)
constexpr float ZFFT_SIN144 = 0.587785252292473129168705954639072769f;  // sin(4*pi/5)

constexpr float ZFFT_C7_1 = 0.62348980185873353053f;   // cos(2*pi/7)
constexpr float ZFFT_C7_2 = -0.22252093395631440429f;  // cos(4*pi/7)
constexpr float ZFFT_C7_3 = -0.90096886790241912624f;  // cos(6*pi/7)
constexpr float ZFFT_S7_1 = 0.78183148246802980871f;   // sin(2*pi/7)
constexpr float ZFFT_S7_2 = 0.97492791218182360702f;   // sin(4*pi/7)
constexpr float ZFFT_S7_3 = 0.43388373911755812048f;   // sin(6*pi/7)

constexpr float ZFFT_C9_1 = 0.76604444311897803520f;   // cos(2*pi/9)
constexpr float ZFFT_S9_1 = 0.64278760968653932632f;   // sin(2*pi/9)
constexpr float ZFFT_C9_2 = 0.17364817766693034885f;   // cos(4*pi/9)
constexpr float ZFFT_S9_2 = 0.98480775301220805937f;   // sin(4*pi/9)
constexpr float ZFFT_C9_4 = -0.93969262078590838405f;  // cos(8*pi/9)
constexpr float ZFFT_S9_4 = 0.34202014332566873304f;   // sin(8*pi/9)

__device__ __forceinline__ float2 zc_add(float2 a, float2 b) { return make_float2(a.x + b.x, a.y + b.y); }
__device__ __forceinline__ float2 zc_sub(float2 a, float2 b) { return make_float2(a.x - b.x, a.y - b.y); }
__device__ __forceinline__ float2 zc_scale(float2 a, float s) { return make_float2(a.x * s, a.y * s); }
__device__ __forceinline__ float2 zc_conj(float2 a) { return make_float2(a.x, -a.y); }

__device__ __forceinline__ float2 zc_mul(float2 a, float2 b)
{
  return make_float2(fmaf(a.x, b.x, -a.y * b.y), fmaf(a.x, b.y, a.y * b.x));
}

template <bool INV>
__device__ __forceinline__ float2 zc_rot(float2 a)
{
  return INV ? make_float2(-a.y, a.x) : make_float2(a.y, -a.x);
}

__device__ __forceinline__ unsigned int zfft_fast_div(unsigned int x, FastDivU32 fd)
{
  const unsigned int t = __umulhi(x, fd.mul);
  return (t + ((x - t) >> fd.sh1)) >> fd.sh2;
}

__host__ __device__ __forceinline__ int zfft_pad(int idx) { return idx + (idx >> 4); }

template <bool WARP_SYNC>
__device__ __forceinline__ void sync_team()
{
  if constexpr (WARP_SYNC) {
    __syncwarp(0xffffffffu);
  } else {
    __syncthreads();
  }
}

// ---- Exact FP32 device helpers matching device_funcs.cu (zero FP64 SASS, compact I-cache footprint) ----

__device__ __forceinline__ float zfft_exp_mantissa(float x, int* E)
{
  const float L2E_HI = 1.44269502162933349609375f;
  const float L2E_LO = 1.925963033500011079e-08f;
  const float t = x * L2E_HI;
  const float e = fmaf(x, L2E_HI, -t) + x * L2E_LO;
  const float n = rintf(t);
  *E = static_cast<int>(n);
  return exp2f((t - n) + e);
}

__device__ __forceinline__ float zfft_ipowf(float x, int n)
{
  if (n < 0) return powf(x, static_cast<float>(n));
  float result = 1.f;
  float base = x;
  for (unsigned int k = static_cast<unsigned int>(n); k > 0u; k >>= 1u) {
    if (k & 1u) result *= base;
    base *= base;
  }
  return result;
}

// Exact FP32 Laguerre FLR pair (J_l, J_{l-1}), hoisting ldexpf out of the k=1..l loop.
__device__ __forceinline__ void zfft_jflr_pair(int l, float b, float* j_l, float* j_lm1)
{
  const float mhb = -0.5f * b;
  int E = 0;
  const float m0 = zfft_exp_mantissa(mhb, &E);
  int S = max(0, -125 - E);
  float j_scaled = (E + S == 0) ? m0 : ldexpf(m0, E + S);
  float prev_scaled = 0.f;
  int prev_S = 0;
  for (int k = 1; k <= l; ++k) {
    prev_scaled = j_scaled;
    prev_S = S;
    j_scaled *= mhb * __frcp_rn(static_cast<float>(k));
    if (S > 0 && fabsf(j_scaled) > 0x1p64f) {
      j_scaled *= 0x1p-64f;
      S -= 64;
    }
  }
  *j_l = (S == 0) ? j_scaled : ldexpf(j_scaled, -S);
  *j_lm1 = (l == 0) ? 0.f : ((prev_S == 0) ? prev_scaled : ldexpf(prev_scaled, -prev_S));
}

__device__ __forceinline__ float2 zfft_h_moment(float2 g, int m_glob, int l, float b, unsigned int idxyz,
                                                const cuComplex* __restrict__ phi, const cuComplex* __restrict__ apar,
                                                const cuComplex* __restrict__ bpar, float zt, float vt)
{
  if (m_glob == 0) {
    float jl = 0.f;
    float jlm1 = 0.f;
    zfft_jflr_pair(l, b, &jl, &jlm1);
    const float jb = jl + jlm1;
    const float c_phi = zt * jl;
    if (phi) {
      const float2 p = phi[idxyz];
      g.x = fmaf(c_phi, p.x, g.x);
      g.y = fmaf(c_phi, p.y, g.y);
    }
    if (bpar) {
      const float2 bp = bpar[idxyz];
      g.x = fmaf(jb, bp.x, g.x);
      g.y = fmaf(jb, bp.y, g.y);
    }
  } else if (m_glob == 1) {
    if (apar) {
      float jl = 0.f;
      float jlm1 = 0.f;
      zfft_jflr_pair(l, b, &jl, &jlm1);
      const float c_ap = -zt * vt * jl;
      const float2 ap = apar[idxyz];
      g.x = fmaf(c_ap, ap.x, g.x);
      g.y = fmaf(c_ap, ap.y, g.y);
    }
  }
  return g;
}

__device__ __forceinline__ float zfft_damp_ends_profile(unsigned int idzp, unsigned int nz_val, unsigned int n_links,
                                                        float widthfrac)
{
  float nu = 0.f;
  const unsigned int n = nz_val * n_links;
  int width = static_cast<int>(static_cast<float>(n) * widthfrac);
  if (width == 0) width = 1;
  const unsigned int uwidth = static_cast<unsigned int>(width);
  if (idzp <= uwidth) {
    const float x = static_cast<float>(idzp) / static_cast<float>(width);
    const float x2 = x * x;
    nu = 1.f - (2.f * x2) / (1.f + x2 * x2);
  } else if (idzp >= n - uwidth) {
    const float x = static_cast<float>(n - idzp) / static_cast<float>(width);
    const float x2 = x * x;
    nu = 1.f - (2.f * x2) / (1.f + x2 * x2);
  }
  return nu;
}

// ---- Radix-2/3/4/5/6/7/8/9/12 DFT butterflies ----

template <bool INV>
__device__ __forceinline__ void zfft_dft2(float2& a, float2& b)
{
  const float2 t = a;
  a = zc_add(t, b);
  b = zc_sub(t, b);
}

template <bool INV>
__device__ __forceinline__ void zfft_dft3(float2& a, float2& b, float2& c)
{
  const float2 s = zc_add(b, c);
  const float2 m = zc_sub(a, zc_scale(s, 0.5f));
  const float2 d = zc_scale(zc_rot<INV>(zc_sub(b, c)), ZFFT_SIN60);
  a = zc_add(a, s);
  b = zc_add(m, d);
  c = zc_sub(m, d);
}

template <bool INV>
__device__ __forceinline__ void zfft_dft4(float2& a, float2& b, float2& c, float2& d)
{
  const float2 t0 = zc_add(a, c);
  const float2 t1 = zc_sub(a, c);
  const float2 t2 = zc_add(b, d);
  const float2 t3 = zc_rot<INV>(zc_sub(b, d));
  a = zc_add(t0, t2);
  b = zc_add(t1, t3);
  c = zc_sub(t0, t2);
  d = zc_sub(t1, t3);
}

template <bool INV>
__device__ __forceinline__ void zfft_dft5(float2& w0, float2& w1, float2& w2, float2& w3, float2& w4)
{
  const float2 t1 = zc_add(w1, w4);
  const float2 t2 = zc_add(w2, w3);
  const float2 d1 = zc_sub(w1, w4);
  const float2 d2 = zc_sub(w2, w3);

  const float2 y0 = zc_add(w0, zc_add(t1, t2));
  const float2 m1 = make_float2(fmaf(ZFFT_COS72, t1.x, fmaf(ZFFT_COS144, t2.x, w0.x)),
                                fmaf(ZFFT_COS72, t1.y, fmaf(ZFFT_COS144, t2.y, w0.y)));
  const float2 m2 = make_float2(fmaf(ZFFT_COS144, t1.x, fmaf(ZFFT_COS72, t2.x, w0.x)),
                                fmaf(ZFFT_COS144, t1.y, fmaf(ZFFT_COS72, t2.y, w0.y)));

  const float2 s1 = make_float2(fmaf(ZFFT_SIN72, d1.x, ZFFT_SIN144 * d2.x),
                                fmaf(ZFFT_SIN72, d1.y, ZFFT_SIN144 * d2.y));
  const float2 s2 = make_float2(fmaf(ZFFT_SIN144, d1.x, -ZFFT_SIN72 * d2.x),
                                fmaf(ZFFT_SIN144, d1.y, -ZFFT_SIN72 * d2.y));

  const float2 u1 = zc_rot<INV>(s1);
  const float2 u2 = zc_rot<INV>(s2);

  w0 = y0;
  w1 = zc_add(m1, u1);
  w4 = zc_sub(m1, u1);
  w2 = zc_add(m2, u2);
  w3 = zc_sub(m2, u2);
}

template <bool INV>
__device__ __forceinline__ void zfft_dft6(float2* w)
{
  float2 a0 = w[0], a1 = w[3], b0 = w[2], b1 = w[5], e0 = w[4], e1 = w[1];
  zfft_dft2<INV>(a0, a1);
  zfft_dft2<INV>(b0, b1);
  zfft_dft2<INV>(e0, e1);
  zfft_dft3<INV>(a0, b0, e0);
  zfft_dft3<INV>(a1, b1, e1);
  w[0] = a0;
  w[4] = b0;
  w[2] = e0;
  w[3] = a1;
  w[1] = b1;
  w[5] = e1;
}

template <bool INV>
__device__ __forceinline__ void zfft_dft7(float2* w)
{
  const float2 x0 = w[0];
  const float2 s1 = zc_add(w[1], w[6]);
  const float2 s2 = zc_add(w[2], w[5]);
  const float2 s3 = zc_add(w[3], w[4]);
  const float2 d1 = zc_rot<INV>(zc_sub(w[1], w[6]));
  const float2 d2 = zc_rot<INV>(zc_sub(w[2], w[5]));
  const float2 d3 = zc_rot<INV>(zc_sub(w[3], w[4]));

  w[0] = zc_add(x0, zc_add(s1, zc_add(s2, s3)));

  const float2 m1 = make_float2(fmaf(ZFFT_C7_1, s1.x, fmaf(ZFFT_C7_2, s2.x, fmaf(ZFFT_C7_3, s3.x, x0.x))),
                                fmaf(ZFFT_C7_1, s1.y, fmaf(ZFFT_C7_2, s2.y, fmaf(ZFFT_C7_3, s3.y, x0.y))));
  const float2 o1 = make_float2(fmaf(ZFFT_S7_1, d1.x, fmaf(ZFFT_S7_2, d2.x, ZFFT_S7_3 * d3.x)),
                                fmaf(ZFFT_S7_1, d1.y, fmaf(ZFFT_S7_2, d2.y, ZFFT_S7_3 * d3.y)));

  const float2 m2 = make_float2(fmaf(ZFFT_C7_2, s1.x, fmaf(ZFFT_C7_3, s2.x, fmaf(ZFFT_C7_1, s3.x, x0.x))),
                                fmaf(ZFFT_C7_2, s1.y, fmaf(ZFFT_C7_3, s2.y, fmaf(ZFFT_C7_1, s3.y, x0.y))));
  const float2 o2 = make_float2(fmaf(ZFFT_S7_2, d1.x, fmaf(-ZFFT_S7_3, d2.x, -ZFFT_S7_1 * d3.x)),
                                fmaf(ZFFT_S7_2, d1.y, fmaf(-ZFFT_S7_3, d2.y, -ZFFT_S7_1 * d3.y)));

  const float2 m3 = make_float2(fmaf(ZFFT_C7_3, s1.x, fmaf(ZFFT_C7_1, s2.x, fmaf(ZFFT_C7_2, s3.x, x0.x))),
                                fmaf(ZFFT_C7_3, s1.y, fmaf(ZFFT_C7_1, s2.y, fmaf(ZFFT_C7_2, s3.y, x0.y))));
  const float2 o3 = make_float2(fmaf(ZFFT_S7_3, d1.x, fmaf(-ZFFT_S7_1, d2.x, ZFFT_S7_2 * d3.x)),
                                fmaf(ZFFT_S7_3, d1.y, fmaf(-ZFFT_S7_1, d2.y, ZFFT_S7_2 * d3.y)));

  w[1] = zc_add(m1, o1);
  w[6] = zc_sub(m1, o1);
  w[2] = zc_add(m2, o2);
  w[5] = zc_sub(m2, o2);
  w[3] = zc_add(m3, o3);
  w[4] = zc_sub(m3, o3);
}

template <bool INV>
__device__ __forceinline__ void zfft_dft8(float2* w)
{
  float2 e0 = w[0], e1 = w[2], e2 = w[4], e3 = w[6];
  float2 o0 = w[1], o1 = w[3], o2 = w[5], o3 = w[7];
  zfft_dft4<INV>(e0, e1, e2, e3);
  zfft_dft4<INV>(o0, o1, o2, o3);
  const float2 r2 = zc_rot<INV>(o2);
  const float2 q1 = zc_scale(zc_add(o1, zc_rot<INV>(o1)), ZFFT_RSQRT2);
  const float2 q3 = zc_scale(zc_sub(zc_rot<INV>(o3), o3), ZFFT_RSQRT2);
  w[0] = zc_add(e0, o0);
  w[4] = zc_sub(e0, o0);
  w[1] = zc_add(e1, q1);
  w[5] = zc_sub(e1, q1);
  w[2] = zc_add(e2, r2);
  w[6] = zc_sub(e2, r2);
  w[3] = zc_add(e3, q3);
  w[7] = zc_sub(e3, q3);
}

template <bool INV>
__device__ __forceinline__ void zfft_dft9(float2* w)
{
  float2 a0 = w[0], a1 = w[3], a2 = w[6];
  float2 b0 = w[1], b1 = w[4], b2 = w[7];
  float2 c0 = w[2], c1 = w[5], c2 = w[8];
  zfft_dft3<INV>(a0, a1, a2);
  zfft_dft3<INV>(b0, b1, b2);
  zfft_dft3<INV>(c0, c1, c2);

  const float2 t1 = INV ? make_float2(ZFFT_C9_1, ZFFT_S9_1) : make_float2(ZFFT_C9_1, -ZFFT_S9_1);
  const float2 t2 = INV ? make_float2(ZFFT_C9_2, ZFFT_S9_2) : make_float2(ZFFT_C9_2, -ZFFT_S9_2);
  const float2 t4 = INV ? make_float2(ZFFT_C9_4, ZFFT_S9_4) : make_float2(ZFFT_C9_4, -ZFFT_S9_4);

  b1 = zc_mul(b1, t1);
  b2 = zc_mul(b2, t2);
  c1 = zc_mul(c1, t2);
  c2 = zc_mul(c2, t4);

  zfft_dft3<INV>(a0, b0, c0);
  zfft_dft3<INV>(a1, b1, c1);
  zfft_dft3<INV>(a2, b2, c2);

  w[0] = a0;
  w[3] = b0;
  w[6] = c0;
  w[1] = a1;
  w[4] = b1;
  w[7] = c1;
  w[2] = a2;
  w[5] = b2;
  w[8] = c2;
}

template <bool INV>
__device__ __forceinline__ void zfft_dft12(float2* w)
{
  float2 u[3][4];
#pragma unroll
  for (int n2 = 0; n2 < 3; ++n2) {
#pragma unroll
    for (int n1 = 0; n1 < 4; ++n1) u[n2][n1] = w[(3 * n1 + 4 * n2) % 12];
  }
#pragma unroll
  for (int n2 = 0; n2 < 3; ++n2) zfft_dft4<INV>(u[n2][0], u[n2][1], u[n2][2], u[n2][3]);
#pragma unroll
  for (int k1 = 0; k1 < 4; ++k1) zfft_dft3<INV>(u[0][k1], u[1][k1], u[2][k1]);
#pragma unroll
  for (int k1 = 0; k1 < 4; ++k1) {
#pragma unroll
    for (int k2 = 0; k2 < 3; ++k2) w[(9 * k1 + 4 * k2) % 12] = u[k2][k1];
  }
}

template <int R, bool INV>
__device__ __forceinline__ void zfft_dft_ct(float2* w)
{
  if constexpr (R == 2) {
    zfft_dft2<INV>(w[0], w[1]);
  } else if constexpr (R == 3) {
    zfft_dft3<INV>(w[0], w[1], w[2]);
  } else if constexpr (R == 4) {
    zfft_dft4<INV>(w[0], w[1], w[2], w[3]);
  } else if constexpr (R == 5) {
    zfft_dft5<INV>(w[0], w[1], w[2], w[3], w[4]);
  } else if constexpr (R == 6) {
    zfft_dft6<INV>(w);
  } else if constexpr (R == 7) {
    zfft_dft7<INV>(w);
  } else if constexpr (R == 8) {
    zfft_dft8<INV>(w);
  } else if constexpr (R == 9) {
    zfft_dft9<INV>(w);
  } else if constexpr (R == 12) {
    zfft_dft12<INV>(w);
  } else {
    static_assert(R == 0, "unsupported compile-time radix");
  }
}

template <bool INV>
__device__ __forceinline__ float2 load_tw(const float2* __restrict__ tw, int idx)
{
  const float2 tf = tw[idx];
  return INV ? zc_conj(tf) : tf;
}

// ---- Compile-time warp-synchronous ping-pong Stockham engine (zero divisions, padded bank-conflict-free SMEM) ----

template <int N, int T, class Rad, bool INV>
struct StockhamCT {
  static_assert(Rad::product() == N, "radices must multiply to N");
  static_assert(N % T == 0, "T must divide N");
  static_assert(32 % T == 0, "T must divide warp size 32");

  template <int P>
  static __device__ __forceinline__ void pass(float2* bufA, float2* bufB, const float2* tw, int t, bool active)
  {
    if constexpr (P < Rad::count) {
      constexpr int R = Rad::r[P];
      constexpr int NS = Rad::ns(P);
      constexpr int M = N / R;
      constexpr int STEP = M / NS;
      constexpr int ITERS = (M + T - 1) / T;
      const float2* src = (P % 2 == 0) ? bufA : bufB;
      float2* dst = (P % 2 == 0) ? bufB : bufA;

      if (active) {
#pragma unroll
        for (int it = 0; it < ITERS; ++it) {
          const int b = t + T * it;
          if (it < M / T || b < M) {
            float2 w[R];
#pragma unroll
            for (int r = 0; r < R; ++r) w[r] = src[zfft_pad(b + r * M)];
            if constexpr (NS > 1) {
              const int k = b % NS;
              const int ks = k * STEP;
#pragma unroll
              for (int r = 1; r < R; ++r) w[r] = zc_mul(w[r], load_tw<INV>(tw, r * ks));
            }
            zfft_dft_ct<R, INV>(w);
            const int k = (NS == 1) ? 0 : (b % NS);
            const int j = (NS == 1) ? b : (b / NS);
            const int out_base = (j * R) * NS + k;
#pragma unroll
            for (int q = 0; q < R; ++q) dst[zfft_pad(out_base + q * NS)] = w[q];
          }
        }
      }
      sync_team<true>();
      pass<P + 1>(bufA, bufB, tw, t, active);
    }
  }

  static __device__ __forceinline__ float2* run(float2* bufA, float2* bufB, const float2* tw, int t, bool active)
  {
    pass<0>(bufA, bufB, tw, t, active);
    return ((Rad::count % 2) == 0) ? bufA : bufB;
  }
};

// ---- Compile-time specialization descriptors for the 12 hot lengths ----

template <int N_>
struct SpecCfg;

template <>
struct SpecCfg<24> {
  static constexpr int N = 24, T = 4, E = 6, WARPS_C = 2, BUF_STRIDE = 36, K_TEAMS = 16;
  static constexpr bool USE_TEAM = false;
  using Rad = Radices<6, 4>;
};
template <>
struct SpecCfg<48> {
  static constexpr int N = 48, T = 4, E = 12, WARPS_C = 2, BUF_STRIDE = 52, K_TEAMS = 16;
  static constexpr bool USE_TEAM = true;
  using Rad = Radices<12, 4>;
};
template <>
struct SpecCfg<64> {
  static constexpr int N = 64, T = 8, E = 8, WARPS_C = 2, BUF_STRIDE = 72, K_TEAMS = 16;
  static constexpr bool USE_TEAM = true;
  using Rad = Radices<8, 8>;
};
template <>
struct SpecCfg<72> {
  static constexpr int N = 72, T = 8, E = 9, WARPS_C = 2, BUF_STRIDE = 88, K_TEAMS = 16;
  static constexpr bool USE_TEAM = false;
  using Rad = Radices<9, 8>;
};
template <>
struct SpecCfg<96> {
  static constexpr int N = 96, T = 8, E = 12, WARPS_C = 2, BUF_STRIDE = 104, K_TEAMS = 16;
  static constexpr bool USE_TEAM = true;
  using Rad = Radices<4, 4, 6>;
};
template <>
struct SpecCfg<120> {
  static constexpr int N = 120, T = 8, E = 15, WARPS_C = 2, BUF_STRIDE = 136, K_TEAMS = 16;
  static constexpr bool USE_TEAM = false;
  using Rad = Radices<5, 3, 8>;
};
template <>
struct SpecCfg<144> {
  static constexpr int N = 144, T = 16, E = 9, WARPS_C = 2, BUF_STRIDE = 160, K_TEAMS = 16;
  static constexpr bool USE_TEAM = false;
  using Rad = Radices<12, 12>;
};
template <>
struct SpecCfg<192> {
  static constexpr int N = 192, T = 16, E = 12, WARPS_C = 2, BUF_STRIDE = 208, K_TEAMS = 16;
  static constexpr bool USE_TEAM = true;
  using Rad = Radices<12, 4, 4>;
};
template <>
struct SpecCfg<240> {
  static constexpr int N = 240, T = 16, E = 15, WARPS_C = 1, BUF_STRIDE = 256, K_TEAMS = 8;
  static constexpr bool USE_TEAM = false;
  using Rad = Radices<8, 5, 6>;
};
template <>
struct SpecCfg<288> {
  static constexpr int N = 288, T = 32, E = 9, WARPS_C = 1, BUF_STRIDE = 320, K_TEAMS = 8;
  static constexpr bool USE_TEAM = false;
  using Rad = Radices<12, 6, 4>;
};
template <>
struct SpecCfg<384> {
  static constexpr int N = 384, T = 32, E = 12, WARPS_C = 1, BUF_STRIDE = 416, K_TEAMS = 6;
  static constexpr bool USE_TEAM = false;
  using Rad = Radices<12, 8, 4>;
};
template <>
struct SpecCfg<512> {
  static constexpr int N = 512, T = 32, E = 16, WARPS_C = 1, BUF_STRIDE = 544, K_TEAMS = 4;
  static constexpr bool USE_TEAM = false;
  using Rad = Radices<8, 8, 8>;
};

// ---- Direct-IO tiny m_glob <= 1 H-gather pre-pass (1 thread per (pos, item, l, m01): zero serial Jflr loop) ----

__global__ void __launch_bounds__(128)
zfft_h_gather_m01_kernel(ZfftClassDesc desc, const int* __restrict__ chain_order, int n_items, int mg_lo, int n_m01,
                         ZfftGridDims dims, FastDivU32 nz_div, const cuComplex* __restrict__ g,
                         const cuComplex* __restrict__ phi, const cuComplex* __restrict__ apar,
                         const cuComplex* __restrict__ bpar, const float* __restrict__ kperp2, specie sp)
{
  const int n = desc.n;
  const int pos = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (pos >= n) return;
  const int item_idx = static_cast<int>(blockIdx.y);
  const int lm = static_cast<int>(blockIdx.z);
  const int l = lm % dims.nl;
  const int m_glob = mg_lo + (lm / dims.nl);
  if (item_idx >= n_items || m_glob >= mg_lo + n_m01) return;

  const int chain_idx = chain_order[item_idx];
  const int chain_base = chain_idx * desc.n_links;
  const unsigned int idp = zfft_fast_div(static_cast<unsigned int>(pos), nz_div);
  const unsigned int idz = static_cast<unsigned int>(pos) - idp * static_cast<unsigned int>(dims.nz);
  const int k_idx = desc.k_compact[chain_base + static_cast<int>(idp)];
  const int nk = dims.naky * dims.nakx;
  const unsigned int idxyz = static_cast<unsigned int>(k_idx) + static_cast<unsigned int>(nk) * idz;
  const size_t grid_stride = static_cast<size_t>(nk) * static_cast<size_t>(dims.nz);

  const int mi = m_glob - dims.m_lo;
  const int idlm = l + dims.nl * mi;
  const float2 gv = (m_glob < dims.nm_glob)
                        ? g[static_cast<ptrdiff_t>(idxyz) + static_cast<ptrdiff_t>(grid_stride) * static_cast<ptrdiff_t>(idlm)]
                        : make_float2(0.f, 0.f);
  const float2 hv = zfft_h_moment(gv, m_glob, l, sp.rho2 * kperp2[idxyz], idxyz, phi, apar, bpar, sp.zt, sp.vt);

  const int j = l + dims.nl * (mi + dims.ghost_slabs);
  const size_t dst_idx =
      static_cast<size_t>(n) * (static_cast<size_t>(chain_idx) + static_cast<size_t>(desc.n_chains) * static_cast<size_t>(j)) +
      static_cast<size_t>(pos);
  desc.g_linked_kz[dst_idx] = hv;
}

// ---- Single-kernel m-tiled on-chip fused (Forward SMEM FFT -> SMEM kz_combine -> Inverse SMEM FFT) ----
// Each block processes one (chain, l, m-tile) with K_TEAMS concurrent Hermite moment teams:
//   - When dims.nm <= K_TEAMS and single-rank (ghost_slabs == 0, m_lo == 0, nm == nm_glob): 1 tile, ZERO halo.
//   - Otherwise: tiles of M_OUT = K_TEAMS - 2 interior moments + 2 halo neighbor slots.
//   - Unconditional 3-barrier block protocol (__syncthreads): (1) table load, (2) post-FWD visibility, (3) post-combine
//     visibility before in-place INV. Zero Jflr / phi / apar / bpar code (m <= 1 pre-computed in g_linked_kz for DIRECT_IO).

template <class Spec, bool DIRECT_IO>
__global__ void __launch_bounds__(Spec::K_TEAMS* Spec::T)
zfft_spec_kz_tiled(ZfftClassDesc desc, const int* __restrict__ chain_order, bool single_tile, ZfftGridDims dims,
                   FastDivU32 nz_div, const cuComplex* __restrict__ g, KzParallelTerms t, cuComplex* __restrict__ rhs,
                   const float* __restrict__ damp_amp_ptr)
{
  constexpr int N = Spec::N;
  constexpr int T = Spec::T;
  constexpr int E = Spec::E;
  constexpr int K_TEAMS = Spec::K_TEAMS;
  constexpr int THREADS = K_TEAMS * T;
  constexpr int NBUFS = Spec::USE_TEAM ? 1 : 2;
  constexpr int FWD_BUF = Spec::USE_TEAM ? 0 : (Spec::Rad::count % 2);
  constexpr int M_OUT = K_TEAMS - 2;

  __shared__ float2 s_fft[K_TEAMS * NBUFS * Spec::BUF_STRIDE];
  __shared__ float2 s_tw[N];
  __shared__ float s_kz[N];
  __shared__ float s_damp[DIRECT_IO ? N : 1];

  const int flat_tid = static_cast<int>(threadIdx.x);
  const int lane = flat_tid & 31;
  const int team_in_warp = lane / T;
  const int slot = flat_tid / T;
  const int tid = flat_tid - slot * T;
  const float amp = (DIRECT_IO && damp_amp_ptr) ? *damp_amp_ptr : t.damp_amp;

  for (int i = flat_tid; i < N; i += THREADS) {
    s_tw[i] = desc.tw[i];
    s_kz[i] = desc.kz[i];
    if constexpr (DIRECT_IO) {
      s_damp[i] = t.damp ? (zfft_damp_ends_profile(static_cast<unsigned int>(i), static_cast<unsigned int>(dims.nz),
                                                   static_cast<unsigned int>(desc.n_links), t.damp_widthfrac) *
                            amp)
                         : 0.f;
    }
  }
  __syncthreads();  // Barrier 1: s_tw, s_kz (, s_damp) visible to all teams.

  const int item_idx = static_cast<int>(blockIdx.x);
  const int l = static_cast<int>(blockIdx.y);
  const int tile_idx = static_cast<int>(blockIdx.z);
  const int chain_idx = chain_order ? chain_order[item_idx] : item_idx;

  const int out_lo = single_tile ? 0 : (tile_idx * M_OUT);
  const int out_hi = single_tile ? (dims.nm - 1) : min(dims.nm - 1, out_lo + M_OUT - 1);
  const int mi = single_tile ? slot : (out_lo - 1 + slot);
  const int m_glob = mi + dims.m_lo;
  const int m_h = kz_operator_h_moments(dims.nm_glob);

  const bool slot_in_window = single_tile ? (slot < dims.nm) : (mi <= out_hi + 1);
  const bool valid_fwd = slot_in_window && (m_glob >= 0) && (m_glob < m_h) && (mi >= -dims.ghost_slabs) &&
                         (mi < dims.nm + dims.ghost_slabs);
  const bool is_out = (mi >= out_lo) && (mi <= out_hi);

  const int nk = dims.naky * dims.nakx;
  const size_t grid_stride = static_cast<size_t>(nk) * static_cast<size_t>(dims.nz);
  const int chain_base = chain_idx * desc.n_links;
  const int j_kz = l + dims.nl * (mi + dims.ghost_slabs);
  const size_t kz_off =
      static_cast<size_t>(N) * (static_cast<size_t>(chain_idx) + static_cast<size_t>(desc.n_chains) * static_cast<size_t>(j_kz));
  const int idlm = l + dims.nl * mi;
  const ptrdiff_t g_mom_off = static_cast<ptrdiff_t>(grid_stride) * static_cast<ptrdiff_t>(idlm);

  float2* bufA = s_fft + slot * (NBUFS * Spec::BUF_STRIDE);
  float2* bufB = Spec::USE_TEAM ? bufA : (bufA + Spec::BUF_STRIDE);

  auto load_fwd_at = [&](int pos) -> float2 {
    if constexpr (DIRECT_IO) {
      if (m_glob <= 1) {
        return desc.g_linked_kz[kz_off + static_cast<size_t>(pos)];
      }
      const unsigned int idp = zfft_fast_div(static_cast<unsigned int>(pos), nz_div);
      const unsigned int idz = static_cast<unsigned int>(pos) - idp * static_cast<unsigned int>(dims.nz);
      const int k_idx = desc.k_compact[chain_base + static_cast<int>(idp)];
      const unsigned int idxyz = static_cast<unsigned int>(k_idx) + static_cast<unsigned int>(nk) * idz;
      return (m_glob < dims.nm_glob) ? g[static_cast<ptrdiff_t>(idxyz) + g_mom_off] : make_float2(0.f, 0.f);
    } else {
      return desc.g_linked_kz[kz_off + static_cast<size_t>(pos)];
    }
  };

  if constexpr (Spec::USE_TEAM) {
    using FWDF = TeamFFT<N, T, false, typename Spec::Rad, 1, true, (N == 64), (N == 96)>;
    float2 v[E];
    if (valid_fwd) {
#pragma unroll
      for (int e = 0; e < E; ++e) v[e] = load_fwd_at(FWDF::in_pos(tid, e));
    }
    FWDF::run(v, bufA, s_tw, tid, valid_fwd, false, team_in_warp);
  } else {
    if (valid_fwd) {
#pragma unroll
      for (int e = 0; e < E; ++e) {
        const int pos = tid + T * e;
        bufA[zfft_pad(pos)] = load_fwd_at(pos);
      }
    }
    sync_team<true>();
    StockhamCT<N, T, typename Spec::Rad, false>::run(bufA, bufB, s_tw, tid, valid_fwd);
  }

  __syncthreads();  // Barrier 2: every slot's forward FFT output at FWD_BUF is visible to neighbors.

  const bool do_stream = is_out && t.streaming && !(t.no_streaming && t.no_streaming[idlm]);
  const bool do_hyper = is_out && t.hyper && (m_glob >= abs_dz_m_min);
  const bool active_inv = do_stream || do_hyper;
  const bool has_hm1 = do_stream && (m_glob > 0) && (mi > 0 || dims.ghost_slabs > 0);
  const bool has_hp1 = do_stream && (m_glob < m_h - 1) && (mi + 1 < dims.nm || dims.ghost_slabs > 0);

  constexpr float norm = 1.f / static_cast<float>(N);
  const float c_str = -t.vt * t.gradpar * norm;
  const float sqrt_m = do_stream ? sqrtf(static_cast<float>(m_glob)) : 0.f;
  const float sqrt_mp1 = do_stream ? sqrtf(static_cast<float>(m_glob + 1)) : 0.f;
  const float c_hyp_base = do_hyper ? (-t.nu * zfft_ipowf(static_cast<float>(m_glob), t.p) * norm) : 0.f;

  const float2* s_fwd_curr = s_fft + slot * (NBUFS * Spec::BUF_STRIDE) + FWD_BUF * Spec::BUF_STRIDE;
  const float2* s_fwd_prev = has_hm1 ? (s_fwd_curr - NBUFS * Spec::BUF_STRIDE) : nullptr;
  const float2* s_fwd_next = has_hp1 ? (s_fwd_curr + NBUFS * Spec::BUF_STRIDE) : nullptr;

  auto combine_smem = [&](int pos) -> float2 {
    const int idx = Spec::USE_TEAM ? pos : zfft_pad(pos);
    const float kz = s_kz[pos];
    float2 res = make_float2(0.f, 0.f);
    if (do_stream) {
      const float2 hp1 = s_fwd_next ? s_fwd_next[idx] : make_float2(0.f, 0.f);
      const float2 hm1 = s_fwd_prev ? s_fwd_prev[idx] : make_float2(0.f, 0.f);
      const float sx = c_str * fmaf(sqrt_mp1, hp1.x, sqrt_m * hm1.x);
      const float sy = c_str * fmaf(sqrt_mp1, hp1.y, sqrt_m * hm1.y);
      res.x = -sy * kz;
      res.y = sx * kz;
    }
    if (do_hyper) {
      const float2 h0 = s_fwd_curr[idx];
      const float ch = c_hyp_base * fabsf(kz);
      res.x = fmaf(ch, h0.x, res.x);
      res.y = fmaf(ch, h0.y, res.y);
    }
    return res;
  };

  float2* inv_out = bufA;
  if constexpr (Spec::USE_TEAM) {
    using INVF = TeamFFT<N, T, true, typename Spec::Rad, 1, true, (N == 64), (N == 96)>;
    float2 v[E];
    if (active_inv) {
#pragma unroll
      for (int e = 0; e < E; ++e) v[e] = combine_smem(INVF::in_pos(tid, e));
    }
    __syncthreads();  // Barrier 3: all neighbor reads of bufA complete before in-place inverse FFT.
    INVF::run(v, bufA, s_tw, tid, active_inv, false, team_in_warp);
    inv_out = bufA;
  } else {
    float2* inv_in = (FWD_BUF == 0) ? bufB : bufA;
    float2* inv_scratch = (FWD_BUF == 0) ? bufA : bufB;
    if (active_inv) {
#pragma unroll
      for (int e = 0; e < E; ++e) {
        const int pos = tid + T * e;
        inv_in[zfft_pad(pos)] = combine_smem(pos);
      }
    }
    __syncthreads();  // Barrier 3: all neighbor reads of inv_scratch (FWD_BUF) complete before inverse FFT writes it.
    inv_out = StockhamCT<N, T, typename Spec::Rad, true>::run(inv_in, inv_scratch, s_tw, tid, active_inv);
  }

  if (is_out) {
    if constexpr (DIRECT_IO) {
      const bool chain_has_damp = t.damp && ((desc.k_compact[chain_base] % dims.naky) > 0);
      const size_t out_mom_off = grid_stride * static_cast<size_t>(idlm);
#pragma unroll
      for (int e = 0; e < E; ++e) {
        const int pos = tid + T * e;
        const unsigned int idp = zfft_fast_div(static_cast<unsigned int>(pos), nz_div);
        const unsigned int idz = static_cast<unsigned int>(pos) - idp * static_cast<unsigned int>(dims.nz);
        const int k_idx = desc.k_compact[chain_base + static_cast<int>(idp)];
        if (k_idx > 0) {
          const unsigned int idxyz = static_cast<unsigned int>(k_idx) + static_cast<unsigned int>(nk) * idz;
          const size_t gidx = static_cast<size_t>(idxyz) + out_mom_off;
          const int read_idx = Spec::USE_TEAM ? pos : zfft_pad(pos);
          float2 val = active_inv ? inv_out[read_idx] : make_float2(0.f, 0.f);
          if (t.accumulate) val = zc_add(rhs[gidx], val);
          if (chain_has_damp) {
            const float nu_amp = s_damp[pos];
            if (nu_amp != 0.f) {
              const float2 H = (m_glob <= 1) ? desc.g_linked_kz[kz_off + static_cast<size_t>(pos)] : g[gidx];
              val.x = fmaf(-nu_amp, H.x, val.x);
              val.y = fmaf(-nu_amp, H.y, val.y);
            }
          }
          rhs[gidx] = val;
        }
      }
    } else {
      const size_t out_off = static_cast<size_t>(N) *
                             (static_cast<size_t>(chain_idx) + static_cast<size_t>(desc.n_chains) * static_cast<size_t>(idlm));
      cuComplex* dst = desc.g_linked + out_off;
#pragma unroll
      for (int e = 0; e < E; ++e) {
        const int pos = tid + T * e;
        const int read_idx = Spec::USE_TEAM ? pos : zfft_pad(pos);
        dst[pos] = active_inv ? inv_out[read_idx] : make_float2(0.f, 0.f);
      }
    }
  }
}

// ---- Per-tier 0-SMEM kz_combine across generic-tier classes (runs on the tier's own stream) ----

__global__ void __launch_bounds__(64)
zfft_kz_combine_all_kernel(const ZfftClassDesc* __restrict__ classes, const int* __restrict__ sup_class_ids,
                           const unsigned int* __restrict__ sup_pos_prefix, int n_sup_classes,
                           unsigned int total_sup_pos, ZfftGridDims dims, KzParallelTerms t)
{
  const unsigned int gpos = blockIdx.x * blockDim.x + threadIdx.x;
  const int l = static_cast<int>(blockIdx.y);
  if (gpos >= total_sup_pos || l >= dims.nl) return;

  // Binary search over <= 20 supported classes (uniform across almost every warp).
  int lo = 0;
  int hi = n_sup_classes - 1;
  while (lo < hi) {
    const int mid = (lo + hi + 1) >> 1;
    if (sup_pos_prefix[mid] <= gpos) lo = mid;
    else hi = mid - 1;
  }

  const ZfftClassDesc& desc = classes[sup_class_ids[lo]];
  const unsigned int local_pos = gpos - sup_pos_prefix[lo];
  const unsigned int n = static_cast<unsigned int>(desc.n);
  const unsigned int n_pos = n * static_cast<unsigned int>(desc.n_chains);
  const unsigned int ch = zfft_fast_div(local_pos, desc.n_div);
  const unsigned int z_idx = local_pos - ch * n;

  const float kz = desc.kz[z_idx];
  const float norm = 1.f / static_cast<float>(desc.n);
  const float c_str = -t.vt * t.gradpar * norm;
  const int m_h = kz_operator_h_moments(dims.nm_glob);

  const ptrdiff_t mom_stride = static_cast<ptrdiff_t>(n_pos) * static_cast<ptrdiff_t>(dims.nl);
  cuComplex* col = desc.g_linked + static_cast<size_t>(local_pos) + static_cast<size_t>(n_pos) * static_cast<size_t>(l);

  const bool has_m_neg1 = (dims.ghost_slabs > 0) && (dims.m_lo > 0);
  float2 hm1 = has_m_neg1 ? col[-mom_stride] : make_float2(0.f, 0.f);
  float2 h0 = col[0];

#pragma unroll 1
  for (int mi = 0; mi < dims.nm; ++mi) {
    const int m_glob = mi + dims.m_lo;
    const bool has_hp1 = (m_glob < m_h - 1) && (mi + 1 < dims.nm || dims.ghost_slabs > 0);
    const float2 hp1 = has_hp1 ? col[mom_stride * static_cast<ptrdiff_t>(mi + 1)] : make_float2(0.f, 0.f);

    const bool do_stream = t.streaming && !(t.no_streaming && t.no_streaming[l + dims.nl * mi]);
    const bool do_hyper = t.hyper && (m_glob >= abs_dz_m_min);

    float2 res = make_float2(0.f, 0.f);
    if (do_stream) {
      const float sqrt_m = sqrtf(static_cast<float>(m_glob));
      const float sqrt_mp1 = sqrtf(static_cast<float>(m_glob + 1));
      const float2 p1 = (m_glob < m_h - 1) ? hp1 : make_float2(0.f, 0.f);
      const float2 m1 = (m_glob > 0) ? hm1 : make_float2(0.f, 0.f);
      const float sx = c_str * fmaf(sqrt_mp1, p1.x, sqrt_m * m1.x);
      const float sy = c_str * fmaf(sqrt_mp1, p1.y, sqrt_m * m1.y);
      res.x = -sy * kz;
      res.y = sx * kz;
    }
    if (do_hyper) {
      const float ch_fac = -t.nu * zfft_ipowf(static_cast<float>(m_glob), t.p) * norm * fabsf(kz);
      res.x = fmaf(ch_fac, h0.x, res.x);
      res.y = fmaf(ch_fac, h0.y, res.y);
    }
    col[mom_stride * static_cast<ptrdiff_t>(mi)] = res;
    hm1 = h0;
    h0 = hp1;
  }
}

// ---- Specialized high-vt chain_op kernel (dz_from_chains / dz_inplace / abs_dz_inplace) ----

template <class Spec>
__global__ void __launch_bounds__(32 * Spec::WARPS_C)
zfft_spec_chain_op(ZfftClassDesc desc, const int* __restrict__ chain_order, int n_items, int n_moms,
                   ZfftGridDims dims, FastDivU32 nz_div, cuComplex* __restrict__ res, bool accumulate, int op_mode)
{
  constexpr int N = Spec::N;
  constexpr int T = Spec::T;
  constexpr int E = Spec::E;
  constexpr int TEAMS_PER_WARP = 32 / T;
  constexpr int TEAMS = TEAMS_PER_WARP * Spec::WARPS_C;
  constexpr int THREADS = 32 * Spec::WARPS_C;
  constexpr int NBUFS = Spec::USE_TEAM ? 1 : 2;

  __shared__ float2 s_fft[TEAMS * NBUFS * Spec::BUF_STRIDE];
  __shared__ float2 s_tw[N];
  __shared__ float s_kz[N];

  const int flat_tid = static_cast<int>(threadIdx.x);
  const int warp_id = flat_tid >> 5;
  const int lane = flat_tid & 31;
  const int team_in_warp = lane / T;
  const int team_in_block = warp_id * TEAMS_PER_WARP + team_in_warp;
  const int tid = lane - team_in_warp * T;

  for (int i = flat_tid; i < N; i += THREADS) {
    s_tw[i] = desc.tw[i];
    s_kz[i] = desc.kz[i];
  }
  if constexpr (Spec::WARPS_C > 1) {
    __syncthreads();
  } else {
    sync_team<true>();
  }

  const int team_id = static_cast<int>(blockIdx.x) * TEAMS + team_in_block;
  const int total_teams = n_items * n_moms;
  const bool active = (team_id < total_teams);

  int chain_idx = 0;
  int mom_idx = 0;
  cuComplex* chain_ptr = nullptr;
  if (active) {
    const int item_idx = team_id % n_items;
    mom_idx = team_id / n_items;
    chain_idx = chain_order ? chain_order[item_idx] : item_idx;
    const size_t chain_offset = static_cast<size_t>(N) *
                                (static_cast<size_t>(chain_idx) +
                                 static_cast<size_t>(desc.n_chains) * static_cast<size_t>(mom_idx));
    chain_ptr = ((op_mode == 2) ? desc.g_linked_abs_dz : desc.g_linked) + chain_offset;
  }

  float2* bufA = s_fft + team_in_block * (NBUFS * Spec::BUF_STRIDE);
  float2* bufB = Spec::USE_TEAM ? bufA : (bufA + Spec::BUF_STRIDE);
  constexpr float norm = 1.f / static_cast<float>(N);

  if constexpr (Spec::USE_TEAM) {
    using FWDF = TeamFFT<N, T, false, typename Spec::Rad, 1, true, (N == 64), (N == 96)>;
    using INVF = TeamFFT<N, T, true, typename Spec::Rad, 1, true, (N == 64), (N == 96)>;

    float2 v[E];
    if (active) {
#pragma unroll
      for (int e = 0; e < E; ++e) v[e] = chain_ptr[FWDF::in_pos(tid, e)];
    }
    FWDF::run(v, bufA, s_tw, tid, active, false, team_in_warp);

    if (active) {
#pragma unroll
      for (int e = 0; e < E; ++e) {
        const int pos = INVF::in_pos(tid, e);
        const float2 x = bufA[pos];
        const float kz = s_kz[pos];
        if (op_mode == 2) {
          const float fac = fabsf(kz) * norm;
          v[e] = make_float2(x.x * fac, x.y * fac);
        } else {
          const float fac = kz * norm;
          v[e] = make_float2(-x.y * fac, x.x * fac);
        }
      }
    }
    INVF::run(v, bufA, s_tw, tid, active, false, team_in_warp);

    if (active) {
      if (op_mode == 0) {
        const int nk = dims.naky * dims.nakx;
        const size_t out_mom_off = static_cast<size_t>(nk) * static_cast<size_t>(dims.nz) * static_cast<size_t>(mom_idx);
        const int chain_base = chain_idx * desc.n_links;
#pragma unroll
        for (int e = 0; e < E; ++e) {
          const int pos = tid + T * e;
          const unsigned int idp = zfft_fast_div(static_cast<unsigned int>(pos), nz_div);
          const unsigned int idz = static_cast<unsigned int>(pos) - idp * static_cast<unsigned int>(dims.nz);
          const int k_idx = desc.k_compact[chain_base + static_cast<int>(idp)];
          if (k_idx > 0) {
            const size_t gidx =
                static_cast<size_t>(k_idx) + static_cast<size_t>(nk) * static_cast<size_t>(idz) + out_mom_off;
            float2 val = bufA[pos];
            if (accumulate) val = zc_add(res[gidx], val);
            res[gidx] = val;
          }
        }
      } else {
#pragma unroll
        for (int e = 0; e < E; ++e) {
          const int pos = tid + T * e;
          chain_ptr[pos] = bufA[pos];
        }
      }
    }
  } else {
    if (active) {
#pragma unroll
      for (int e = 0; e < E; ++e) {
        const int pos = tid + T * e;
        bufA[zfft_pad(pos)] = chain_ptr[pos];
      }
    }
    sync_team<true>();
    float2* fwd_out = StockhamCT<N, T, typename Spec::Rad, false>::run(bufA, bufB, s_tw, tid, active);

    if (active) {
#pragma unroll
      for (int e = 0; e < E; ++e) {
        const int pos = tid + T * e;
        const int ppos = zfft_pad(pos);
        const float2 x = fwd_out[ppos];
        const float kz = s_kz[pos];
        if (op_mode == 2) {
          const float fac = fabsf(kz) * norm;
          bufA[ppos] = make_float2(x.x * fac, x.y * fac);
        } else {
          const float fac = kz * norm;
          bufA[ppos] = make_float2(-x.y * fac, x.x * fac);
        }
      }
    }
    sync_team<true>();
    float2* inv_out = StockhamCT<N, T, typename Spec::Rad, true>::run(bufA, bufB, s_tw, tid, active);

    if (active) {
      if (op_mode == 0) {
        const int nk = dims.naky * dims.nakx;
        const size_t out_mom_off = static_cast<size_t>(nk) * static_cast<size_t>(dims.nz) * static_cast<size_t>(mom_idx);
        const int chain_base = chain_idx * desc.n_links;
#pragma unroll
        for (int e = 0; e < E; ++e) {
          const int pos = tid + T * e;
          const unsigned int idp = zfft_fast_div(static_cast<unsigned int>(pos), nz_div);
          const unsigned int idz = static_cast<unsigned int>(pos) - idp * static_cast<unsigned int>(dims.nz);
          const int k_idx = desc.k_compact[chain_base + static_cast<int>(idp)];
          if (k_idx > 0) {
            const size_t gidx =
                static_cast<size_t>(k_idx) + static_cast<size_t>(nk) * static_cast<size_t>(idz) + out_mom_off;
            float2 val = inv_out[zfft_pad(pos)];
            if (accumulate) val = zc_add(res[gidx], val);
            res[gidx] = val;
          }
        }
      } else {
#pragma unroll
        for (int e = 0; e < E; ++e) {
          const int pos = tid + T * e;
          chain_ptr[pos] = inv_out[zfft_pad(pos)];
        }
      }
    }
  }
}

// ---- Generic fast-div Stockham fallback engine (all remaining lengths in [2, 1024], prime factors <= 13) ----

template <int T, bool WARP_SYNC, bool INV>
__device__ __forceinline__ float2* zfft_stockham_gen(float2* buf0, float2* buf1, const ZfftClassDesc& desc, int tid)
{
  const int N = desc.n;
  const float2* __restrict__ tw = desc.tw;
  float2* src = buf0;
  float2* dst = buf1;

#pragma unroll 1
  for (int stage = 0; stage < desc.n_stages; ++stage) {
    const int R = desc.radices[stage];
    const int Ns = desc.ns[stage];
    const int M = desc.m_stage[stage];
    const int step = desc.step_stage[stage];
    const FastDivU32 ns_div = desc.ns_div[stage];

    if (R == 8) {
      for (int b = tid; b < M; b += T) {
        const int j = (Ns == 1) ? b : static_cast<int>(zfft_fast_div(static_cast<unsigned int>(b), ns_div));
        const int k = (Ns == 1) ? 0 : (b - j * Ns);
        float2 w[8];
#pragma unroll
        for (int r = 0; r < 8; ++r) w[r] = src[zfft_pad(b + r * M)];
        if (Ns > 1) {
          const int ks = k * step;
#pragma unroll
          for (int r = 1; r < 8; ++r) w[r] = zc_mul(w[r], load_tw<INV>(tw, r * ks));
        }
        zfft_dft8<INV>(w);
        const int out_base = (j * 8) * Ns + k;
#pragma unroll
        for (int q = 0; q < 8; ++q) dst[zfft_pad(out_base + q * Ns)] = w[q];
      }
    } else if (R == 6) {
      for (int b = tid; b < M; b += T) {
        const int j = (Ns == 1) ? b : static_cast<int>(zfft_fast_div(static_cast<unsigned int>(b), ns_div));
        const int k = (Ns == 1) ? 0 : (b - j * Ns);
        float2 w[6];
#pragma unroll
        for (int r = 0; r < 6; ++r) w[r] = src[zfft_pad(b + r * M)];
        if (Ns > 1) {
          const int ks = k * step;
#pragma unroll
          for (int r = 1; r < 6; ++r) w[r] = zc_mul(w[r], load_tw<INV>(tw, r * ks));
        }
        zfft_dft6<INV>(w);
        const int out_base = (j * 6) * Ns + k;
#pragma unroll
        for (int q = 0; q < 6; ++q) dst[zfft_pad(out_base + q * Ns)] = w[q];
      }
    } else if (R == 4) {
      for (int b = tid; b < M; b += T) {
        const int j = (Ns == 1) ? b : static_cast<int>(zfft_fast_div(static_cast<unsigned int>(b), ns_div));
        const int k = (Ns == 1) ? 0 : (b - j * Ns);
        float2 w0 = src[zfft_pad(b)];
        float2 w1 = src[zfft_pad(b + M)];
        float2 w2 = src[zfft_pad(b + 2 * M)];
        float2 w3 = src[zfft_pad(b + 3 * M)];
        if (Ns > 1) {
          const int ks = k * step;
          w1 = zc_mul(w1, load_tw<INV>(tw, ks));
          w2 = zc_mul(w2, load_tw<INV>(tw, 2 * ks));
          w3 = zc_mul(w3, load_tw<INV>(tw, 3 * ks));
        }
        zfft_dft4<INV>(w0, w1, w2, w3);
        const int out_base = (j * 4) * Ns + k;
        dst[zfft_pad(out_base)] = w0;
        dst[zfft_pad(out_base + Ns)] = w1;
        dst[zfft_pad(out_base + 2 * Ns)] = w2;
        dst[zfft_pad(out_base + 3 * Ns)] = w3;
      }
    } else if (R == 9) {
      for (int b = tid; b < M; b += T) {
        const int j = (Ns == 1) ? b : static_cast<int>(zfft_fast_div(static_cast<unsigned int>(b), ns_div));
        const int k = (Ns == 1) ? 0 : (b - j * Ns);
        float2 w[9];
#pragma unroll
        for (int r = 0; r < 9; ++r) w[r] = src[zfft_pad(b + r * M)];
        if (Ns > 1) {
          const int ks = k * step;
#pragma unroll
          for (int r = 1; r < 9; ++r) w[r] = zc_mul(w[r], load_tw<INV>(tw, r * ks));
        }
        zfft_dft9<INV>(w);
        const int out_base = (j * 9) * Ns + k;
#pragma unroll
        for (int q = 0; q < 9; ++q) dst[zfft_pad(out_base + q * Ns)] = w[q];
      }
    } else if (R == 7) {
      for (int b = tid; b < M; b += T) {
        const int j = (Ns == 1) ? b : static_cast<int>(zfft_fast_div(static_cast<unsigned int>(b), ns_div));
        const int k = (Ns == 1) ? 0 : (b - j * Ns);
        float2 w[7];
#pragma unroll
        for (int r = 0; r < 7; ++r) w[r] = src[zfft_pad(b + r * M)];
        if (Ns > 1) {
          const int ks = k * step;
#pragma unroll
          for (int r = 1; r < 7; ++r) w[r] = zc_mul(w[r], load_tw<INV>(tw, r * ks));
        }
        zfft_dft7<INV>(w);
        const int out_base = (j * 7) * Ns + k;
#pragma unroll
        for (int q = 0; q < 7; ++q) dst[zfft_pad(out_base + q * Ns)] = w[q];
      }
    } else if (R == 5) {
      for (int b = tid; b < M; b += T) {
        const int j = (Ns == 1) ? b : static_cast<int>(zfft_fast_div(static_cast<unsigned int>(b), ns_div));
        const int k = (Ns == 1) ? 0 : (b - j * Ns);
        float2 w0 = src[zfft_pad(b)];
        float2 w1 = src[zfft_pad(b + M)];
        float2 w2 = src[zfft_pad(b + 2 * M)];
        float2 w3 = src[zfft_pad(b + 3 * M)];
        float2 w4 = src[zfft_pad(b + 4 * M)];
        if (Ns > 1) {
          const int ks = k * step;
          w1 = zc_mul(w1, load_tw<INV>(tw, ks));
          w2 = zc_mul(w2, load_tw<INV>(tw, 2 * ks));
          w3 = zc_mul(w3, load_tw<INV>(tw, 3 * ks));
          w4 = zc_mul(w4, load_tw<INV>(tw, 4 * ks));
        }
        zfft_dft5<INV>(w0, w1, w2, w3, w4);
        const int out_base = (j * 5) * Ns + k;
        dst[zfft_pad(out_base)] = w0;
        dst[zfft_pad(out_base + Ns)] = w1;
        dst[zfft_pad(out_base + 2 * Ns)] = w2;
        dst[zfft_pad(out_base + 3 * Ns)] = w3;
        dst[zfft_pad(out_base + 4 * Ns)] = w4;
      }
    } else if (R == 3) {
      for (int b = tid; b < M; b += T) {
        const int j = (Ns == 1) ? b : static_cast<int>(zfft_fast_div(static_cast<unsigned int>(b), ns_div));
        const int k = (Ns == 1) ? 0 : (b - j * Ns);
        float2 w0 = src[zfft_pad(b)];
        float2 w1 = src[zfft_pad(b + M)];
        float2 w2 = src[zfft_pad(b + 2 * M)];
        if (Ns > 1) {
          const int ks = k * step;
          w1 = zc_mul(w1, load_tw<INV>(tw, ks));
          w2 = zc_mul(w2, load_tw<INV>(tw, 2 * ks));
        }
        zfft_dft3<INV>(w0, w1, w2);
        const int out_base = (j * 3) * Ns + k;
        dst[zfft_pad(out_base)] = w0;
        dst[zfft_pad(out_base + Ns)] = w1;
        dst[zfft_pad(out_base + 2 * Ns)] = w2;
      }
    } else if (R == 2) {
      for (int b = tid; b < M; b += T) {
        const int j = (Ns == 1) ? b : static_cast<int>(zfft_fast_div(static_cast<unsigned int>(b), ns_div));
        const int k = (Ns == 1) ? 0 : (b - j * Ns);
        float2 w0 = src[zfft_pad(b)];
        float2 w1 = src[zfft_pad(b + M)];
        if (Ns > 1) w1 = zc_mul(w1, load_tw<INV>(tw, k * step));
        zfft_dft2<INV>(w0, w1);
        const int out_base = (j * 2) * Ns + k;
        dst[zfft_pad(out_base)] = w0;
        dst[zfft_pad(out_base + Ns)] = w1;
      }
    } else {
      const FastDivU32 r_div = desc.r_div[stage];
      for (int idx = tid; idx < N; idx += T) {
        const int b = static_cast<int>(zfft_fast_div(static_cast<unsigned int>(idx), r_div));
        const int q = idx - b * R;
        const int j = (Ns == 1) ? b : static_cast<int>(zfft_fast_div(static_cast<unsigned int>(b), ns_div));
        const int k = (Ns == 1) ? 0 : (b - j * Ns);
        const int kq_step = (k + q * Ns) * step;
        float2 acc = src[zfft_pad(b)];
        int tw_idx = kq_step;
        for (int r = 1; r < R; ++r) {
          const float2 xr = src[zfft_pad(b + r * M)];
          const float2 tf = load_tw<INV>(tw, tw_idx);
          acc.x = fmaf(xr.x, tf.x, fmaf(-xr.y, tf.y, acc.x));
          acc.y = fmaf(xr.x, tf.y, fmaf(xr.y, tf.x, acc.y));
          tw_idx += kq_step;
          if (tw_idx >= N) tw_idx -= N;
        }
        dst[zfft_pad((j * R) * Ns + k + q * Ns)] = acc;
      }
    }

    sync_team<WARP_SYNC>();
    float2* tmp = src;
    src = dst;
    dst = tmp;
  }

  return src;
}

// ---- Generic fallback kernels (100% (chain, l, m)-parallel) ----

template <int T, bool WARP_SYNC>
__device__ __forceinline__ void gen_fwd_h_gather_body(
    const ZfftClassDesc* __restrict__ classes, const ZfftChainItem* __restrict__ items, int n_items, int buf_stride,
    ZfftGridDims dims, FastDivU32 nz_div, const cuComplex* __restrict__ g, const cuComplex* __restrict__ phi,
    const cuComplex* __restrict__ apar, const cuComplex* __restrict__ bpar, const float* __restrict__ kperp2, specie sp)
{
  extern __shared__ float2 smem[];
  const int tid = static_cast<int>(threadIdx.x);
  const int team_in_block = WARP_SYNC ? static_cast<int>(threadIdx.y) : 0;
  const int team_id = WARP_SYNC ? (static_cast<int>(blockIdx.x) * ZFFT_TIER0_WARPS_PER_BLOCK + team_in_block)
                                : static_cast<int>(blockIdx.x);
  const int kz_moms = dims.nl * (dims.nm + 2 * dims.ghost_slabs);
  if (team_id >= n_items * kz_moms) return;

  const int item_idx = team_id % n_items;
  const int j = team_id / n_items;
  const ZfftChainItem item = items[item_idx];
  const ZfftClassDesc& desc = classes[item.class_idx];
  const int N = desc.n;
  const int chain_base = item.chain_idx * desc.n_links;
  const int nk = dims.naky * dims.nakx;
  const size_t grid_stride = static_cast<size_t>(nk) * static_cast<size_t>(dims.nz);
  const int idlm = -dims.nl * dims.ghost_slabs + j;
  const int l = j % dims.nl;
  const int m_glob = (idlm - l) / dims.nl + dims.m_lo;
  const int m_h = kz_operator_h_moments(dims.nm_glob);

  cuComplex* dst = desc.g_linked_kz +
                   static_cast<size_t>(N) *
                       (static_cast<size_t>(item.chain_idx) + static_cast<size_t>(desc.n_chains) * static_cast<size_t>(j));

  if (m_glob < 0 || m_glob >= m_h) {
    for (int pos = tid; pos < N; pos += T) dst[pos] = make_float2(0.f, 0.f);
    return;
  }

  float2* buf0 = smem + team_in_block * (2 * buf_stride);
  float2* buf1 = buf0 + buf_stride;
  const ptrdiff_t mom_off = static_cast<ptrdiff_t>(grid_stride) * static_cast<ptrdiff_t>(idlm);

  for (int pos = tid; pos < N; pos += T) {
    const unsigned int idp = zfft_fast_div(static_cast<unsigned int>(pos), nz_div);
    const unsigned int idz = static_cast<unsigned int>(pos) - idp * static_cast<unsigned int>(dims.nz);
    const int k_idx = desc.k_compact[chain_base + static_cast<int>(idp)];
    const unsigned int idxyz = static_cast<unsigned int>(k_idx) + static_cast<unsigned int>(nk) * idz;
    float2 val = (m_glob < dims.nm_glob) ? g[static_cast<ptrdiff_t>(idxyz) + mom_off] : make_float2(0.f, 0.f);
    if (m_glob <= 1) {
      val = zfft_h_moment(val, m_glob, l, sp.rho2 * kperp2[idxyz], idxyz, phi, apar, bpar, sp.zt, sp.vt);
    }
    buf0[zfft_pad(pos)] = val;
  }
  sync_team<WARP_SYNC>();
  float2* fwd = zfft_stockham_gen<T, WARP_SYNC, false>(buf0, buf1, desc, tid);
  for (int pos = tid; pos < N; pos += T) dst[pos] = fwd[zfft_pad(pos)];
}

template <int T, bool WARP_SYNC>
__device__ __forceinline__ void gen_kz_combine_inv_scatter_body(
    const ZfftClassDesc* __restrict__ classes, const ZfftChainItem* __restrict__ items, int n_items, int buf_stride,
    ZfftGridDims dims, FastDivU32 nz_div, const cuComplex* __restrict__ g, const cuComplex* __restrict__ phi,
    const cuComplex* __restrict__ apar, const cuComplex* __restrict__ bpar, const float* __restrict__ kperp2, specie sp,
    KzParallelTerms t, cuComplex* __restrict__ rhs, const float* __restrict__ damp_amp_ptr)
{
  extern __shared__ float2 smem[];
  const int tid = static_cast<int>(threadIdx.x);
  const int team_in_block = WARP_SYNC ? static_cast<int>(threadIdx.y) : 0;
  const int team_id = WARP_SYNC ? (static_cast<int>(blockIdx.x) * ZFFT_TIER0_WARPS_PER_BLOCK + team_in_block)
                                : static_cast<int>(blockIdx.x);
  const int nmoms = dims.nl * dims.nm;
  if (team_id >= n_items * nmoms) return;

  const int item_idx = team_id % n_items;
  const int idlm = team_id / n_items;
  const ZfftChainItem item = items[item_idx];
  const ZfftClassDesc& desc = classes[item.class_idx];
  const int N = desc.n;
  const int chain_base = item.chain_idx * desc.n_links;
  const int l = idlm % dims.nl;
  const int mi = idlm / dims.nl;
  const int m_glob = mi + dims.m_lo;
  const int nk = dims.naky * dims.nakx;
  const size_t grid_stride = static_cast<size_t>(nk) * static_cast<size_t>(dims.nz);
  const float norm = 1.f / static_cast<float>(N);
  const float amp = damp_amp_ptr ? *damp_amp_ptr : t.damp_amp;
  const int m_h = kz_operator_h_moments(dims.nm_glob);
  const bool chain_has_damp = t.damp && ((desc.k_compact[chain_base] % dims.naky) > 0);
  const bool do_stream = t.streaming && !(t.no_streaming && t.no_streaming[idlm]);
  const bool do_hyper = t.hyper && (m_glob >= abs_dz_m_min);

  float2* inv_out = nullptr;
  if (do_stream || do_hyper) {
    float2* buf0 = smem + team_in_block * (2 * buf_stride);
    float2* buf1 = buf0 + buf_stride;
    const size_t mom_stride = static_cast<size_t>(N) * static_cast<size_t>(desc.n_chains) * static_cast<size_t>(dims.nl);
    const size_t j_curr = static_cast<size_t>(l + dims.nl * (mi + dims.ghost_slabs));
    const cuComplex* ptr_curr =
        desc.g_linked_kz +
        static_cast<size_t>(N) * (static_cast<size_t>(item.chain_idx) + static_cast<size_t>(desc.n_chains) * j_curr);
    const bool has_hm1 = do_stream && (m_glob > 0) && (mi > 0 || dims.ghost_slabs > 0);
    const bool has_hp1 = do_stream && (m_glob < m_h - 1) && (mi + 1 < dims.nm || dims.ghost_slabs > 0);
    const cuComplex* ptr_prev = has_hm1 ? (ptr_curr - mom_stride) : nullptr;
    const cuComplex* ptr_next = has_hp1 ? (ptr_curr + mom_stride) : nullptr;

    const float c_str = -t.vt * t.gradpar * norm;
    const float sqrt_m = do_stream ? sqrtf(static_cast<float>(m_glob)) : 0.f;
    const float sqrt_mp1 = do_stream ? sqrtf(static_cast<float>(m_glob + 1)) : 0.f;
    const float c_hyp_base = do_hyper ? (-t.nu * zfft_ipowf(static_cast<float>(m_glob), t.p) * norm) : 0.f;

    for (int pos = tid; pos < N; pos += T) {
      const float kz = desc.kz[pos];
      float2 res = make_float2(0.f, 0.f);
      if (do_stream) {
        const float2 hp1 = ptr_next ? ptr_next[pos] : make_float2(0.f, 0.f);
        const float2 hm1 = ptr_prev ? ptr_prev[pos] : make_float2(0.f, 0.f);
        const float sx = c_str * fmaf(sqrt_mp1, hp1.x, sqrt_m * hm1.x);
        const float sy = c_str * fmaf(sqrt_mp1, hp1.y, sqrt_m * hm1.y);
        res.x = -sy * kz;
        res.y = sx * kz;
      }
      if (do_hyper) {
        const float2 h0 = ptr_curr[pos];
        const float ch = c_hyp_base * fabsf(kz);
        res.x = fmaf(ch, h0.x, res.x);
        res.y = fmaf(ch, h0.y, res.y);
      }
      buf0[zfft_pad(pos)] = res;
    }
    sync_team<WARP_SYNC>();
    inv_out = zfft_stockham_gen<T, WARP_SYNC, true>(buf0, buf1, desc, tid);
  }

  const size_t out_mom_off = grid_stride * static_cast<size_t>(idlm);
  for (int pos = tid; pos < N; pos += T) {
    const unsigned int idp = zfft_fast_div(static_cast<unsigned int>(pos), nz_div);
    const unsigned int idz = static_cast<unsigned int>(pos) - idp * static_cast<unsigned int>(dims.nz);
    const int k_idx = desc.k_compact[chain_base + static_cast<int>(idp)];
    if (k_idx > 0) {
      const unsigned int idxyz = static_cast<unsigned int>(k_idx) + static_cast<unsigned int>(nk) * idz;
      const size_t gidx = static_cast<size_t>(idxyz) + out_mom_off;
      float2 v = inv_out ? inv_out[zfft_pad(pos)] : make_float2(0.f, 0.f);
      if (t.accumulate) v = zc_add(rhs[gidx], v);
      if (chain_has_damp) {
        const float nu = zfft_damp_ends_profile(static_cast<unsigned int>(pos), static_cast<unsigned int>(dims.nz),
                                                static_cast<unsigned int>(desc.n_links), t.damp_widthfrac);
        if (nu != 0.f) {
          float2 H = g[gidx];
          if (m_glob <= 1) {
            H = zfft_h_moment(H, m_glob, l, sp.rho2 * kperp2[idxyz], idxyz, phi, apar, bpar, sp.zt, sp.vt);
          }
          const float nu_amp = nu * amp;
          v.x = fmaf(-nu_amp, H.x, v.x);
          v.y = fmaf(-nu_amp, H.y, v.y);
        }
      }
      rhs[gidx] = v;
    }
  }
}

template <int T, bool WARP_SYNC, bool INV>
__device__ __forceinline__ void gen_fft_1d_body(const ZfftClassDesc* __restrict__ classes,
                                                const ZfftChainItem* __restrict__ items, int n_items, int n_moms,
                                                int buf_stride)
{
  extern __shared__ float2 smem[];
  const int tid = static_cast<int>(threadIdx.x);
  const int team_in_block = WARP_SYNC ? static_cast<int>(threadIdx.y) : 0;
  const int team_id = WARP_SYNC ? (static_cast<int>(blockIdx.x) * ZFFT_TIER0_WARPS_PER_BLOCK + team_in_block)
                                : static_cast<int>(blockIdx.x);
  if (team_id >= n_items * n_moms) return;

  const int item_idx = team_id % n_items;
  const int mom_idx = team_id / n_items;
  const ZfftChainItem item = items[item_idx];
  const ZfftClassDesc& desc = classes[item.class_idx];
  const int N = desc.n;

  float2* buf0 = smem + team_in_block * (2 * buf_stride);
  float2* buf1 = buf0 + buf_stride;

  const size_t chain_offset = static_cast<size_t>(N) *
                              (static_cast<size_t>(item.chain_idx) +
                               static_cast<size_t>(desc.n_chains) * static_cast<size_t>(mom_idx));
  cuComplex* chain_ptr = (INV ? desc.g_linked : desc.g_linked_kz) + chain_offset;

  for (int pos = tid; pos < N; pos += T) buf0[zfft_pad(pos)] = chain_ptr[pos];
  sync_team<WARP_SYNC>();

  float2* out = zfft_stockham_gen<T, WARP_SYNC, INV>(buf0, buf1, desc, tid);
  for (int pos = tid; pos < N; pos += T) chain_ptr[pos] = out[zfft_pad(pos)];
}

template <int T, bool WARP_SYNC>
__device__ __forceinline__ void chain_op_gen_body(
    const ZfftClassDesc* __restrict__ classes, const ZfftChainItem* __restrict__ items, int n_items, int n_moms,
    int buf_stride, ZfftGridDims dims, FastDivU32 nz_div, cuComplex* __restrict__ res, bool accumulate, int op_mode)
{
  extern __shared__ float2 smem[];
  const int tid = static_cast<int>(threadIdx.x);
  const int team_in_block = WARP_SYNC ? static_cast<int>(threadIdx.y) : 0;
  const int team_id = WARP_SYNC ? (static_cast<int>(blockIdx.x) * ZFFT_TIER0_WARPS_PER_BLOCK + team_in_block)
                                : static_cast<int>(blockIdx.x);
  if (team_id >= n_items * n_moms) return;

  const int item_idx = team_id % n_items;
  const int mom_idx = team_id / n_items;
  const ZfftChainItem item = items[item_idx];
  const ZfftClassDesc& desc = classes[item.class_idx];
  const int N = desc.n;

  float2* buf0 = smem + team_in_block * (2 * buf_stride);
  float2* buf1 = buf0 + buf_stride;

  const size_t chain_offset = static_cast<size_t>(N) *
                              (static_cast<size_t>(item.chain_idx) +
                               static_cast<size_t>(desc.n_chains) * static_cast<size_t>(mom_idx));
  cuComplex* chain_ptr = ((op_mode == 2) ? desc.g_linked_abs_dz : desc.g_linked) + chain_offset;

  for (int pos = tid; pos < N; pos += T) buf0[zfft_pad(pos)] = chain_ptr[pos];
  sync_team<WARP_SYNC>();

  float2* fwd = zfft_stockham_gen<T, WARP_SYNC, false>(buf0, buf1, desc, tid);

  const float norm = 1.f / static_cast<float>(N);
  for (int pos = tid; pos < N; pos += T) {
    const int ppos = zfft_pad(pos);
    const float2 x = fwd[ppos];
    const float kz = desc.kz[pos];
    if (op_mode == 2) {
      const float fac = fabsf(kz) * norm;
      buf0[ppos] = make_float2(x.x * fac, x.y * fac);
    } else {
      const float fac = kz * norm;
      buf0[ppos] = make_float2(-x.y * fac, x.x * fac);
    }
  }
  sync_team<WARP_SYNC>();

  float2* inv = zfft_stockham_gen<T, WARP_SYNC, true>(buf0, buf1, desc, tid);

  if (op_mode == 0) {
    const int nk = dims.naky * dims.nakx;
    const size_t out_mom_off = static_cast<size_t>(nk) * static_cast<size_t>(dims.nz) * static_cast<size_t>(mom_idx);
    const int chain_base = item.chain_idx * desc.n_links;
    for (int pos = tid; pos < N; pos += T) {
      const unsigned int idp = zfft_fast_div(static_cast<unsigned int>(pos), nz_div);
      const unsigned int idz = static_cast<unsigned int>(pos) - idp * static_cast<unsigned int>(dims.nz);
      const int k_idx = desc.k_compact[chain_base + static_cast<int>(idp)];
      if (k_idx > 0) {
        const size_t gidx =
            static_cast<size_t>(k_idx) + static_cast<size_t>(nk) * static_cast<size_t>(idz) + out_mom_off;
        float2 v = inv[zfft_pad(pos)];
        if (accumulate) v = zc_add(res[gidx], v);
        res[gidx] = v;
      }
    }
  } else {
    for (int pos = tid; pos < N; pos += T) chain_ptr[pos] = inv[zfft_pad(pos)];
  }
}

// ---- Generic tier __global__ wrappers ----

__global__ void __launch_bounds__(32 * ZFFT_TIER0_WARPS_PER_BLOCK, 8)
zfft_gen_fwd_h_gather_t0(const ZfftClassDesc* __restrict__ classes, const ZfftChainItem* __restrict__ items, int n_items,
                         int buf_stride, ZfftGridDims dims, FastDivU32 nz_div, const cuComplex* __restrict__ g,
                         const cuComplex* __restrict__ phi, const cuComplex* __restrict__ apar,
                         const cuComplex* __restrict__ bpar, const float* __restrict__ kperp2, specie sp)
{
  gen_fwd_h_gather_body<32, true>(classes, items, n_items, buf_stride, dims, nz_div, g, phi, apar, bpar, kperp2, sp);
}

__global__ void __launch_bounds__(128, 8)
zfft_gen_fwd_h_gather_t1(const ZfftClassDesc* __restrict__ classes, const ZfftChainItem* __restrict__ items, int n_items,
                         int buf_stride, ZfftGridDims dims, FastDivU32 nz_div, const cuComplex* __restrict__ g,
                         const cuComplex* __restrict__ phi, const cuComplex* __restrict__ apar,
                         const cuComplex* __restrict__ bpar, const float* __restrict__ kperp2, specie sp)
{
  gen_fwd_h_gather_body<128, false>(classes, items, n_items, buf_stride, dims, nz_div, g, phi, apar, bpar, kperp2, sp);
}

__global__ void __launch_bounds__(256, 4)
zfft_gen_fwd_h_gather_t2(const ZfftClassDesc* __restrict__ classes, const ZfftChainItem* __restrict__ items, int n_items,
                         int buf_stride, ZfftGridDims dims, FastDivU32 nz_div, const cuComplex* __restrict__ g,
                         const cuComplex* __restrict__ phi, const cuComplex* __restrict__ apar,
                         const cuComplex* __restrict__ bpar, const float* __restrict__ kperp2, specie sp)
{
  gen_fwd_h_gather_body<256, false>(classes, items, n_items, buf_stride, dims, nz_div, g, phi, apar, bpar, kperp2, sp);
}

__global__ void __launch_bounds__(32 * ZFFT_TIER0_WARPS_PER_BLOCK, 8)
zfft_gen_kz_combine_inv_scatter_t0(const ZfftClassDesc* __restrict__ classes, const ZfftChainItem* __restrict__ items,
                                   int n_items, int buf_stride, ZfftGridDims dims, FastDivU32 nz_div,
                                   const cuComplex* __restrict__ g, const cuComplex* __restrict__ phi,
                                   const cuComplex* __restrict__ apar, const cuComplex* __restrict__ bpar,
                                   const float* __restrict__ kperp2, specie sp, KzParallelTerms t,
                                   cuComplex* __restrict__ rhs, const float* __restrict__ damp_amp_ptr)
{
  gen_kz_combine_inv_scatter_body<32, true>(classes, items, n_items, buf_stride, dims, nz_div, g, phi, apar, bpar,
                                            kperp2, sp, t, rhs, damp_amp_ptr);
}

__global__ void __launch_bounds__(128, 8)
zfft_gen_kz_combine_inv_scatter_t1(const ZfftClassDesc* __restrict__ classes, const ZfftChainItem* __restrict__ items,
                                   int n_items, int buf_stride, ZfftGridDims dims, FastDivU32 nz_div,
                                   const cuComplex* __restrict__ g, const cuComplex* __restrict__ phi,
                                   const cuComplex* __restrict__ apar, const cuComplex* __restrict__ bpar,
                                   const float* __restrict__ kperp2, specie sp, KzParallelTerms t,
                                   cuComplex* __restrict__ rhs, const float* __restrict__ damp_amp_ptr)
{
  gen_kz_combine_inv_scatter_body<128, false>(classes, items, n_items, buf_stride, dims, nz_div, g, phi, apar, bpar,
                                              kperp2, sp, t, rhs, damp_amp_ptr);
}

__global__ void __launch_bounds__(256, 4)
zfft_gen_kz_combine_inv_scatter_t2(const ZfftClassDesc* __restrict__ classes, const ZfftChainItem* __restrict__ items,
                                   int n_items, int buf_stride, ZfftGridDims dims, FastDivU32 nz_div,
                                   const cuComplex* __restrict__ g, const cuComplex* __restrict__ phi,
                                   const cuComplex* __restrict__ apar, const cuComplex* __restrict__ bpar,
                                   const float* __restrict__ kperp2, specie sp, KzParallelTerms t,
                                   cuComplex* __restrict__ rhs, const float* __restrict__ damp_amp_ptr)
{
  gen_kz_combine_inv_scatter_body<256, false>(classes, items, n_items, buf_stride, dims, nz_div, g, phi, apar, bpar,
                                              kperp2, sp, t, rhs, damp_amp_ptr);
}

template <bool INV>
__global__ void __launch_bounds__(32 * ZFFT_TIER0_WARPS_PER_BLOCK, 8)
zfft_gen_fft_1d_t0(const ZfftClassDesc* __restrict__ classes, const ZfftChainItem* __restrict__ items, int n_items,
                   int n_moms, int buf_stride)
{
  gen_fft_1d_body<32, true, INV>(classes, items, n_items, n_moms, buf_stride);
}

template <bool INV>
__global__ void __launch_bounds__(128, 8)
zfft_gen_fft_1d_t1(const ZfftClassDesc* __restrict__ classes, const ZfftChainItem* __restrict__ items, int n_items,
                   int n_moms, int buf_stride)
{
  gen_fft_1d_body<128, false, INV>(classes, items, n_items, n_moms, buf_stride);
}

template <bool INV>
__global__ void __launch_bounds__(256, 4)
zfft_gen_fft_1d_t2(const ZfftClassDesc* __restrict__ classes, const ZfftChainItem* __restrict__ items, int n_items,
                   int n_moms, int buf_stride)
{
  gen_fft_1d_body<256, false, INV>(classes, items, n_items, n_moms, buf_stride);
}

__global__ void __launch_bounds__(32 * ZFFT_TIER0_WARPS_PER_BLOCK, 8)
zfft_chain_op_t0(const ZfftClassDesc* __restrict__ classes, const ZfftChainItem* __restrict__ items, int n_items,
                 int n_moms, int buf_stride, ZfftGridDims dims, FastDivU32 nz_div, cuComplex* __restrict__ res,
                 bool accumulate, int op_mode)
{
  chain_op_gen_body<32, true>(classes, items, n_items, n_moms, buf_stride, dims, nz_div, res, accumulate, op_mode);
}

__global__ void __launch_bounds__(128, 8)
zfft_chain_op_t1(const ZfftClassDesc* __restrict__ classes, const ZfftChainItem* __restrict__ items, int n_items,
                 int n_moms, int buf_stride, ZfftGridDims dims, FastDivU32 nz_div, cuComplex* __restrict__ res,
                 bool accumulate, int op_mode)
{
  chain_op_gen_body<128, false>(classes, items, n_items, n_moms, buf_stride, dims, nz_div, res, accumulate, op_mode);
}

__global__ void __launch_bounds__(256, 4)
zfft_chain_op_t2(const ZfftClassDesc* __restrict__ classes, const ZfftChainItem* __restrict__ items, int n_items,
                 int n_moms, int buf_stride, ZfftGridDims dims, FastDivU32 nz_div, cuComplex* __restrict__ res,
                 bool accumulate, int op_mode)
{
  chain_op_gen_body<256, false>(classes, items, n_items, n_moms, buf_stride, dims, nz_div, res, accumulate, op_mode);
}

template <class F>
void dispatch_spec(int spec_idx, F&& fn)
{
  switch (spec_idx) {
    case 0:  fn(SpecCfg<24>{});  break;
    case 1:  fn(SpecCfg<48>{});  break;
    case 2:  fn(SpecCfg<64>{});  break;
    case 3:  fn(SpecCfg<72>{});  break;
    case 4:  fn(SpecCfg<96>{});  break;
    case 5:  fn(SpecCfg<120>{}); break;
    case 6:  fn(SpecCfg<144>{}); break;
    case 7:  fn(SpecCfg<192>{}); break;
    case 8:  fn(SpecCfg<240>{}); break;
    case 9:  fn(SpecCfg<288>{}); break;
    case 10: fn(SpecCfg<384>{}); break;
    case 11: fn(SpecCfg<512>{}); break;
    default: break;
  }
}

}  // namespace

bool zfft_force_coalesced_kz_env()
{
  const char* env = std::getenv("GX_FUSED_ZFFT");
  if (!env || env[0] == '\0') return false;
  return (std::strcmp(env, "2") == 0 || std::strcmp(env, "force") == 0 || std::strcmp(env, "FORCE") == 0);
}

bool ZfftFused::enabled(bool use_fft_callbacks)
{
  if (use_fft_callbacks) return false;
  const char* env = std::getenv("GX_FUSED_ZFFT");
  if (!env || env[0] == '\0') return false;
  return (std::strcmp(env, "1") == 0 || std::strcmp(env, "true") == 0 || std::strcmp(env, "TRUE") == 0 ||
          std::strcmp(env, "on") == 0 || std::strcmp(env, "ON") == 0 || std::strcmp(env, "2") == 0 ||
          std::strcmp(env, "force") == 0 || std::strcmp(env, "FORCE") == 0);
}

ZfftFused::ZfftFused(int nClasses, const int* nLinks, const int* nChains, const int* const* ikxLinked_h,
                     const int* const* ikyLinked_h, float* const* kzLinked, cuComplex* const* g_linked,
                     cuComplex* const* g_linked_kz, cuComplex* const* g_linked_abs_dz, int nx, ZfftGridDims dims,
                     int /*num_sms*/)
    : dims_(dims), nz_div_(make_fast_div_u32(static_cast<unsigned int>(std::max(1, dims.nz)))),
      direct_io_(dims.nakx * dims.naky <= ZFFT_DIRECT_IO_MAX_NK),
      coalesced_kz_enabled_(dims.nm >= ZFFT_COALESCED_KZ_MIN_NM || zfft_force_coalesced_kz_env()),
      class_supported_(nClasses, false)
{
  std::vector<ZfftFactorPlan> plans(nClasses);
  size_t total_tw = 0;
  size_t total_k = 0;
  std::vector<size_t> tw_offsets(nClasses, 0);
  std::vector<size_t> k_offsets(nClasses, 0);

  int n_sup = 0;
  for (int c = 0; c < nClasses; ++c) {
    const int n = dims_.nz * nLinks[c];
    plans[c] = zfft_factor_plan(n);
    class_supported_[c] = plans[c].supported;
    if (plans[c].supported) {
      ++n_sup;
      tw_offsets[c] = total_tw;
      total_tw += static_cast<size_t>(n);
    } else {
      fallback_classes_.push_back(c);
    }
    k_offsets[c] = total_k;
    total_k += static_cast<size_t>(nLinks[c]) * static_cast<size_t>(nChains[c]);
  }

  any_supported_ = (n_sup > 0);
  all_supported_ = (n_sup == nClasses);
  if (!any_supported_) return;

  // Compute host twiddles in FP64 with single rounding to FP32, matching cuFFT table accuracy.
  std::vector<float2> tw_h(total_tw);
  for (int c = 0; c < nClasses; ++c) {
    if (!class_supported_[c]) continue;
    const int n = plans[c].n;
    const double inv_n = 1.0 / static_cast<double>(n);
    for (int k = 0; k < n; ++k) {
      const double angle = -ZFFT_TWO_PI * static_cast<double>(k) * inv_n;
      tw_h[tw_offsets[c] + static_cast<size_t>(k)] =
          make_float2(static_cast<float>(std::cos(angle)), static_cast<float>(std::sin(angle)));
    }
  }
  if (total_tw > 0) {
    checkCuda(cudaMalloc(reinterpret_cast<void**>(&twiddles_d_), sizeof(float2) * total_tw));
    checkCuda(cudaMemcpy(twiddles_d_, tw_h.data(), sizeof(float2) * total_tw, cudaMemcpyHostToDevice));
  }

  // Build flat compact chain-to-grid mode index table k_compact = iky + naky * iakx.
  std::vector<int> k_compact_h(total_k);
  for (int c = 0; c < nClasses; ++c) {
    const int nL = nLinks[c];
    const int nC = nChains[c];
    const size_t base = k_offsets[c];
    for (int idk = 0; idk < nL * nC; ++idk) {
      const int iakx = fft_kx_to_compact_kx(ikxLinked_h[c][idk], nx, dims_.nakx);
      k_compact_h[base + static_cast<size_t>(idk)] = ikyLinked_h[c][idk] + dims_.naky * iakx;
    }
  }
  if (total_k > 0) {
    checkCuda(cudaMalloc(reinterpret_cast<void**>(&k_compact_d_), sizeof(int) * total_k));
    checkCuda(cudaMemcpy(k_compact_d_, k_compact_h.data(), sizeof(int) * total_k, cudaMemcpyHostToDevice));
  }

  std::vector<ZfftClassDesc> classes_h(nClasses);
  for (int c = 0; c < nClasses; ++c) {
    ZfftClassDesc& d = classes_h[c];
    d = ZfftClassDesc{};
    d.n = dims_.nz * nLinks[c];
    d.n_links = nLinks[c];
    d.n_chains = nChains[c];
    d.n_stages = plans[c].n_stages;
    d.n_div = make_fast_div_u32(static_cast<unsigned int>(std::max(1, d.n)));
    for (int s = 0; s < plans[c].n_stages; ++s) {
      const int R = plans[c].radices[s];
      const int Ns = plans[c].ns[s];
      d.radices[s] = R;
      d.ns[s] = Ns;
      d.m_stage[s] = d.n / R;
      d.step_stage[s] = d.m_stage[s] / Ns;
      d.ns_div[s] = make_fast_div_u32(static_cast<unsigned int>(Ns));
      d.r_div[s] = make_fast_div_u32(static_cast<unsigned int>(R));
    }
    d.tw = class_supported_[c] ? (twiddles_d_ + tw_offsets[c]) : nullptr;
    d.kz = kzLinked[c];
    d.k_compact = k_compact_d_ + k_offsets[c];
    d.g_linked = g_linked[c];
    d.g_linked_kz = g_linked_kz ? g_linked_kz[c] : nullptr;
    d.g_linked_abs_dz = g_linked_abs_dz ? g_linked_abs_dz[c] : nullptr;
  }
  checkCuda(cudaMalloc(reinterpret_cast<void**>(&classes_d_), sizeof(ZfftClassDesc) * static_cast<size_t>(nClasses)));
  checkCuda(cudaMemcpy(classes_d_, classes_h.data(), sizeof(ZfftClassDesc) * static_cast<size_t>(nClasses),
                       cudaMemcpyHostToDevice));

  std::vector<ZfftChainItem> tier_unmasked[ZFFT_NUM_TIERS];
  std::vector<ZfftChainItem> tier_all[ZFFT_NUM_TIERS];
  std::vector<ZfftChainItem> kz_tier_all[ZFFT_NUM_TIERS];
  std::vector<int> kz_tier_class_ids[ZFFT_NUM_TIERS];
  std::vector<unsigned int> kz_tier_pos_prefix[ZFFT_NUM_TIERS];
  unsigned int kz_tier_pos_acc[ZFFT_NUM_TIERS] = {0u, 0u, 0u};

  for (int c = 0; c < nClasses; ++c) {
    if (!class_supported_[c]) continue;
    const int nL = nLinks[c];
    const int nC = nChains[c];
    const size_t base = k_offsets[c];
    const int n = dims_.nz * nL;

    std::vector<int> all_order(nC);
    std::iota(all_order.begin(), all_order.end(), 0);
    std::sort(all_order.begin(), all_order.end(), [&](int a, int b) {
      const int ka = k_compact_h[base + static_cast<size_t>(a) * static_cast<size_t>(nL)];
      const int kb = k_compact_h[base + static_cast<size_t>(b) * static_cast<size_t>(nL)];
      return (ka != kb) ? (ka < kb) : (a < b);
    });
    std::vector<int> unmasked_order;
    unmasked_order.reserve(nC);
    for (int ch : all_order) {
      const bool is_masked_zero = (nL == 1 && k_compact_h[base + static_cast<size_t>(ch)] == 0);
      if (!is_masked_zero) unmasked_order.push_back(ch);
    }

    const int si = zfft_spec_index(n);
    bool handled_by_single_tile_kz = false;
    if (si >= 0 && specs_[si].class_idx < 0) {
      SpecBucket& sb = specs_[si];
      sb.class_idx = c;
      sb.desc = classes_h[c];
      sb.n_all = static_cast<int>(all_order.size());
      sb.n_unmasked = static_cast<int>(unmasked_order.size());
      // Single-tile in-place coalesced kz_fused_chains is alias-free iff one block owns all moments [0..nm-1].
      sb.can_single_tile = (dims_.nm <= ZFFT_SPEC_K_TEAMS[si] && dims_.ghost_slabs == 0 && dims_.m_lo == 0 &&
                            dims_.nm == dims_.nm_glob);
      handled_by_single_tile_kz = sb.can_single_tile;
      if (sb.n_unmasked > 0) {
        checkCuda(cudaMalloc(reinterpret_cast<void**>(&sb.unmasked_chains_d),
                             sizeof(int) * static_cast<size_t>(sb.n_unmasked)));
        checkCuda(cudaMemcpy(sb.unmasked_chains_d, unmasked_order.data(),
                             sizeof(int) * static_cast<size_t>(sb.n_unmasked), cudaMemcpyHostToDevice));
        ++active_buckets_unmasked_;
      }
      if (sb.n_all > 0) {
        checkCuda(cudaMalloc(reinterpret_cast<void**>(&sb.all_chains_d), sizeof(int) * static_cast<size_t>(sb.n_all)));
        checkCuda(cudaMemcpy(sb.all_chains_d, all_order.data(), sizeof(int) * static_cast<size_t>(sb.n_all),
                             cudaMemcpyHostToDevice));
        ++active_buckets_all_;
        if (sb.can_single_tile) ++active_buckets_kz_;
      }
    } else {
      const int tier = zfft_tier_for_length(n);
      tiers_[tier].max_n = std::max(tiers_[tier].max_n, n);
      for (int ch : all_order) tier_all[tier].push_back(ZfftChainItem{c, ch});
      for (int ch : unmasked_order) tier_unmasked[tier].push_back(ZfftChainItem{c, ch});
    }

    if (!handled_by_single_tile_kz) {
      const int tier = zfft_tier_for_length(n);
      kz_tiers_[tier].max_n = std::max(kz_tiers_[tier].max_n, n);
      kz_tier_class_ids[tier].push_back(c);
      kz_tier_pos_prefix[tier].push_back(kz_tier_pos_acc[tier]);
      kz_tier_pos_acc[tier] += static_cast<unsigned int>(n) * static_cast<unsigned int>(nC);
      for (int ch : all_order) kz_tier_all[tier].push_back(ZfftChainItem{c, ch});
    }
  }

  for (int tier = 0; tier < ZFFT_NUM_TIERS; ++tier) {
    TierData& td = tiers_[tier];
    td.n_unmasked = static_cast<int>(tier_unmasked[tier].size());
    td.n_all = static_cast<int>(tier_all[tier].size());
    if (td.n_all > 0) {
      const int teams_per_block = (tier == 0) ? ZFFT_TIER0_WARPS_PER_BLOCK : 1;
      td.buf_stride = zfft_pad(td.max_n - 1) + 1;
      td.smem_bytes = teams_per_block * 2 * td.buf_stride * static_cast<int>(sizeof(float2));
      if (td.n_unmasked > 0) {
        checkCuda(cudaMalloc(reinterpret_cast<void**>(&td.unmasked_items_d),
                             sizeof(ZfftChainItem) * static_cast<size_t>(td.n_unmasked)));
        checkCuda(cudaMemcpy(td.unmasked_items_d, tier_unmasked[tier].data(),
                             sizeof(ZfftChainItem) * static_cast<size_t>(td.n_unmasked), cudaMemcpyHostToDevice));
        ++active_buckets_unmasked_;
      }
      checkCuda(
          cudaMalloc(reinterpret_cast<void**>(&td.all_items_d), sizeof(ZfftChainItem) * static_cast<size_t>(td.n_all)));
      checkCuda(cudaMemcpy(td.all_items_d, tier_all[tier].data(),
                           sizeof(ZfftChainItem) * static_cast<size_t>(td.n_all), cudaMemcpyHostToDevice));
      ++active_buckets_all_;
    }

    TierData& kd = kz_tiers_[tier];
    kd.n_all = static_cast<int>(kz_tier_all[tier].size());
    kd.n_classes = static_cast<int>(kz_tier_class_ids[tier].size());
    kd.total_pos = kz_tier_pos_acc[tier];
    if (kd.n_all > 0) {
      const int teams_per_block = (tier == 0) ? ZFFT_TIER0_WARPS_PER_BLOCK : 1;
      kd.buf_stride = zfft_pad(kd.max_n - 1) + 1;
      kd.smem_bytes = teams_per_block * 2 * kd.buf_stride * static_cast<int>(sizeof(float2));
      checkCuda(
          cudaMalloc(reinterpret_cast<void**>(&kd.all_items_d), sizeof(ZfftChainItem) * static_cast<size_t>(kd.n_all)));
      checkCuda(cudaMemcpy(kd.all_items_d, kz_tier_all[tier].data(),
                           sizeof(ZfftChainItem) * static_cast<size_t>(kd.n_all), cudaMemcpyHostToDevice));
      checkCuda(cudaMalloc(reinterpret_cast<void**>(&kd.class_ids_d), sizeof(int) * static_cast<size_t>(kd.n_classes)));
      checkCuda(cudaMemcpy(kd.class_ids_d, kz_tier_class_ids[tier].data(),
                           sizeof(int) * static_cast<size_t>(kd.n_classes), cudaMemcpyHostToDevice));
      checkCuda(cudaMalloc(reinterpret_cast<void**>(&kd.pos_prefix_d),
                           sizeof(unsigned int) * static_cast<size_t>(kd.n_classes)));
      checkCuda(cudaMemcpy(kd.pos_prefix_d, kz_tier_pos_prefix[tier].data(),
                           sizeof(unsigned int) * static_cast<size_t>(kd.n_classes), cudaMemcpyHostToDevice));
      ++active_buckets_kz_;
    }
  }

  if (!all_supported_ || active_buckets_unmasked_ > 1 || active_buckets_all_ > 1 || active_buckets_kz_ > 1) {
    checkCuda(cudaEventCreateWithFlags(&ready_ev_, cudaEventDisableTiming));
    for (int s = 0; s < kNumWorkStreams; ++s) {
      checkCuda(cudaStreamCreateWithFlags(&work_streams_[s], cudaStreamNonBlocking));
      checkCuda(cudaEventCreateWithFlags(&done_evs_[s], cudaEventDisableTiming));
    }
    has_work_streams_ = true;
  }
}

ZfftFused::~ZfftFused()
{
  if (has_work_streams_) {
    for (int s = 0; s < kNumWorkStreams; ++s) {
      cudaEventDestroy(done_evs_[s]);
      cudaStreamDestroy(work_streams_[s]);
    }
    cudaEventDestroy(ready_ev_);
  }
  if (classes_d_) cudaFree(classes_d_);
  if (twiddles_d_) cudaFree(twiddles_d_);
  if (k_compact_d_) cudaFree(k_compact_d_);
  for (int i = 0; i < ZFFT_NUM_SPECS; ++i) {
    if (specs_[i].unmasked_chains_d) cudaFree(specs_[i].unmasked_chains_d);
    if (specs_[i].all_chains_d) cudaFree(specs_[i].all_chains_d);
  }
  for (int tier = 0; tier < ZFFT_NUM_TIERS; ++tier) {
    if (tiers_[tier].unmasked_items_d) cudaFree(tiers_[tier].unmasked_items_d);
    if (tiers_[tier].all_items_d) cudaFree(tiers_[tier].all_items_d);
    if (tiers_[tier].class_ids_d) cudaFree(tiers_[tier].class_ids_d);
    if (tiers_[tier].pos_prefix_d) cudaFree(tiers_[tier].pos_prefix_d);
    if (kz_tiers_[tier].all_items_d) cudaFree(kz_tiers_[tier].all_items_d);
    if (kz_tiers_[tier].class_ids_d) cudaFree(kz_tiers_[tier].class_ids_d);
    if (kz_tiers_[tier].pos_prefix_d) cudaFree(kz_tiers_[tier].pos_prefix_d);
  }
}

void ZfftFused::join_work_streams(int used_streams, cudaStream_t main_stream) const
{
  if (!has_work_streams_ || used_streams <= 0) return;
  const int n_join = std::min(used_streams, kNumWorkStreams);
  for (int s = 0; s < n_join; ++s) {
    checkCuda(cudaEventRecord(done_evs_[s], work_streams_[s]));
    checkCuda(cudaStreamWaitEvent(main_stream, done_evs_[s], 0));
  }
}

void ZfftFused::parallel_terms_direct(const cuComplex* g, const cuComplex* phi, const cuComplex* apar,
                                      const cuComplex* bpar, const float* kperp2, const specie& sp,
                                      const KzParallelTerms& t, cuComplex* rhs, cudaStream_t main_stream,
                                      const float* damp_amp) const
{
  if (!any_supported_ || dims_.nl <= 0 || dims_.nm <= 0) return;

  const int kz_moms = dims_.nl * (dims_.nm + 2 * dims_.ghost_slabs);
  const int nmoms = dims_.nl * dims_.nm;
  const int m_h = kz_operator_h_moments(dims_.nm_glob);
  const int mg_lo = std::max(0, dims_.m_lo - dims_.ghost_slabs);
  const int mg_hi = std::min(std::min(1, m_h - 1), dims_.m_lo + dims_.nm + dims_.ghost_slabs - 1);
  const int n_m01 = (mg_hi >= mg_lo) ? (mg_hi - mg_lo + 1) : 0;

  const bool use_multi = has_work_streams_ && (active_buckets_unmasked_ > 1);
  int used_streams = 0;
  if (use_multi) {
    checkCuda(cudaEventRecord(ready_ev_, main_stream));
  }

  auto next_stream = [&]() -> cudaStream_t {
    if (!use_multi) return main_stream;
    const int idx = used_streams % kNumWorkStreams;
    if (used_streams < kNumWorkStreams) {
      checkCuda(cudaStreamWaitEvent(work_streams_[idx], ready_ev_, 0));
    }
    ++used_streams;
    return work_streams_[idx];
  };

  for (int tier = ZFFT_NUM_TIERS - 1; tier >= 0; --tier) {
    const TierData& td = tiers_[tier];
    if (td.n_unmasked <= 0) continue;
    const cudaStream_t st = next_stream();
    if (tier == 0) {
      const dim3 g1((td.n_unmasked * kz_moms + ZFFT_TIER0_WARPS_PER_BLOCK - 1) / ZFFT_TIER0_WARPS_PER_BLOCK, 1, 1);
      const dim3 g2((td.n_unmasked * nmoms + ZFFT_TIER0_WARPS_PER_BLOCK - 1) / ZFFT_TIER0_WARPS_PER_BLOCK, 1, 1);
      const dim3 blk(32, ZFFT_TIER0_WARPS_PER_BLOCK, 1);
      zfft_gen_fwd_h_gather_t0<<<g1, blk, td.smem_bytes, st>>>(
          classes_d_, td.unmasked_items_d, td.n_unmasked, td.buf_stride, dims_, nz_div_, g, phi, apar, bpar, kperp2, sp);
      zfft_gen_kz_combine_inv_scatter_t0<<<g2, blk, td.smem_bytes, st>>>(
          classes_d_, td.unmasked_items_d, td.n_unmasked, td.buf_stride, dims_, nz_div_, g, phi, apar, bpar, kperp2, sp,
          t, rhs, damp_amp);
    } else if (tier == 1) {
      zfft_gen_fwd_h_gather_t1<<<dim3(td.n_unmasked * kz_moms, 1, 1), dim3(128, 1, 1), td.smem_bytes, st>>>(
          classes_d_, td.unmasked_items_d, td.n_unmasked, td.buf_stride, dims_, nz_div_, g, phi, apar, bpar, kperp2, sp);
      zfft_gen_kz_combine_inv_scatter_t1<<<dim3(td.n_unmasked * nmoms, 1, 1), dim3(128, 1, 1), td.smem_bytes, st>>>(
          classes_d_, td.unmasked_items_d, td.n_unmasked, td.buf_stride, dims_, nz_div_, g, phi, apar, bpar, kperp2, sp,
          t, rhs, damp_amp);
    } else {
      zfft_gen_fwd_h_gather_t2<<<dim3(td.n_unmasked * kz_moms, 1, 1), dim3(256, 1, 1), td.smem_bytes, st>>>(
          classes_d_, td.unmasked_items_d, td.n_unmasked, td.buf_stride, dims_, nz_div_, g, phi, apar, bpar, kperp2, sp);
      zfft_gen_kz_combine_inv_scatter_t2<<<dim3(td.n_unmasked * nmoms, 1, 1), dim3(256, 1, 1), td.smem_bytes, st>>>(
          classes_d_, td.unmasked_items_d, td.n_unmasked, td.buf_stride, dims_, nz_div_, g, phi, apar, bpar, kperp2, sp,
          t, rhs, damp_amp);
    }
  }

  for (int si = ZFFT_NUM_SPECS - 1; si >= 0; --si) {
    const SpecBucket& sb = specs_[si];
    if (sb.n_unmasked <= 0) continue;
    const cudaStream_t st = next_stream();
    if (n_m01 > 0) {
      const dim3 gm((sb.desc.n + 127) / 128, sb.n_unmasked, dims_.nl * n_m01);
      zfft_h_gather_m01_kernel<<<gm, dim3(128, 1, 1), 0, st>>>(
          sb.desc, sb.unmasked_chains_d, sb.n_unmasked, mg_lo, n_m01, dims_, nz_div_, g, phi, apar, bpar, kperp2, sp);
    }
    dispatch_spec(si, [&](auto cfg) {
      using Spec = decltype(cfg);
      constexpr int K_TEAMS = Spec::K_TEAMS;
      constexpr int M_OUT = K_TEAMS - 2;
      const bool single_tile =
          (dims_.nm <= K_TEAMS && dims_.ghost_slabs == 0 && dims_.m_lo == 0 && dims_.nm == dims_.nm_glob);
      const int n_tiles = single_tile ? 1 : ((dims_.nm + M_OUT - 1) / M_OUT);
      const dim3 grid(sb.n_unmasked, dims_.nl, n_tiles);
      const dim3 blk(K_TEAMS * Spec::T, 1, 1);
      zfft_spec_kz_tiled<Spec, true><<<grid, blk, 0, st>>>(
          sb.desc, sb.unmasked_chains_d, single_tile, dims_, nz_div_, g, t, rhs, damp_amp);
    });
  }

  if (use_multi) join_work_streams(used_streams, main_stream);
}

int ZfftFused::kz_fused_chains(const KzParallelTerms& t, cudaStream_t main_stream, bool defer_join) const
{
  if (!any_supported_ || dims_.nl <= 0 || dims_.nm <= 0) return 0;
  const int kz_moms = dims_.nl * (dims_.nm + 2 * dims_.ghost_slabs);
  const int nmoms = dims_.nl * dims_.nm;
  const bool use_multi = has_work_streams_ && (active_buckets_kz_ > 1 || defer_join);
  int used_streams = 0;
  if (use_multi) {
    checkCuda(cudaEventRecord(ready_ev_, main_stream));
  }

  auto next_stream = [&]() -> cudaStream_t {
    if (!use_multi) return main_stream;
    const int idx = used_streams % kNumWorkStreams;
    if (used_streams < kNumWorkStreams) {
      checkCuda(cudaStreamWaitEvent(work_streams_[idx], ready_ev_, 0));
    }
    ++used_streams;
    return work_streams_[idx];
  };

  for (int tier = ZFFT_NUM_TIERS - 1; tier >= 0; --tier) {
    const TierData& td = kz_tiers_[tier];
    if (td.n_all <= 0) continue;
    const cudaStream_t st = next_stream();
    if (tier == 0) {
      const dim3 g1((td.n_all * kz_moms + ZFFT_TIER0_WARPS_PER_BLOCK - 1) / ZFFT_TIER0_WARPS_PER_BLOCK, 1, 1);
      const dim3 g2((td.n_all * nmoms + ZFFT_TIER0_WARPS_PER_BLOCK - 1) / ZFFT_TIER0_WARPS_PER_BLOCK, 1, 1);
      const dim3 blk(32, ZFFT_TIER0_WARPS_PER_BLOCK, 1);
      zfft_gen_fft_1d_t0<false><<<g1, blk, td.smem_bytes, st>>>(classes_d_, td.all_items_d, td.n_all, kz_moms,
                                                                td.buf_stride);
      if (td.total_pos > 0u) {
        const dim3 gc((td.total_pos + 63u) / 64u, static_cast<unsigned int>(dims_.nl), 1u);
        zfft_kz_combine_all_kernel<<<gc, dim3(64, 1, 1), 0, st>>>(
            classes_d_, td.class_ids_d, td.pos_prefix_d, td.n_classes, td.total_pos, dims_, t);
      }
      zfft_gen_fft_1d_t0<true><<<g2, blk, td.smem_bytes, st>>>(classes_d_, td.all_items_d, td.n_all, nmoms,
                                                               td.buf_stride);
    } else if (tier == 1) {
      zfft_gen_fft_1d_t1<false><<<dim3(td.n_all * kz_moms, 1, 1), dim3(128, 1, 1), td.smem_bytes, st>>>(
          classes_d_, td.all_items_d, td.n_all, kz_moms, td.buf_stride);
      if (td.total_pos > 0u) {
        const dim3 gc((td.total_pos + 63u) / 64u, static_cast<unsigned int>(dims_.nl), 1u);
        zfft_kz_combine_all_kernel<<<gc, dim3(64, 1, 1), 0, st>>>(
            classes_d_, td.class_ids_d, td.pos_prefix_d, td.n_classes, td.total_pos, dims_, t);
      }
      zfft_gen_fft_1d_t1<true><<<dim3(td.n_all * nmoms, 1, 1), dim3(128, 1, 1), td.smem_bytes, st>>>(
          classes_d_, td.all_items_d, td.n_all, nmoms, td.buf_stride);
    } else {
      zfft_gen_fft_1d_t2<false><<<dim3(td.n_all * kz_moms, 1, 1), dim3(256, 1, 1), td.smem_bytes, st>>>(
          classes_d_, td.all_items_d, td.n_all, kz_moms, td.buf_stride);
      if (td.total_pos > 0u) {
        const dim3 gc((td.total_pos + 63u) / 64u, static_cast<unsigned int>(dims_.nl), 1u);
        zfft_kz_combine_all_kernel<<<gc, dim3(64, 1, 1), 0, st>>>(
            classes_d_, td.class_ids_d, td.pos_prefix_d, td.n_classes, td.total_pos, dims_, t);
      }
      zfft_gen_fft_1d_t2<true><<<dim3(td.n_all * nmoms, 1, 1), dim3(256, 1, 1), td.smem_bytes, st>>>(
          classes_d_, td.all_items_d, td.n_all, nmoms, td.buf_stride);
    }
  }

  for (int si = ZFFT_NUM_SPECS - 1; si >= 0; --si) {
    const SpecBucket& sb = specs_[si];
    if (sb.n_all <= 0 || !sb.can_single_tile) continue;
    const cudaStream_t st = next_stream();
    dispatch_spec(si, [&](auto cfg) {
      using Spec = decltype(cfg);
      constexpr int K_TEAMS = Spec::K_TEAMS;
      const dim3 grid(sb.desc.n_chains, dims_.nl, 1);
      const dim3 blk(K_TEAMS * Spec::T, 1, 1);
      zfft_spec_kz_tiled<Spec, false><<<grid, blk, 0, st>>>(
          sb.desc, nullptr, /*single_tile=*/true, dims_, nz_div_, nullptr, t, nullptr, nullptr);
    });
  }

  if (!use_multi) return 0;
  if (!defer_join) {
    join_work_streams(used_streams, main_stream);
    return 0;
  }
  return used_streams;
}

int ZfftFused::launch_chain_op(cuComplex* res, bool accumulate, int n_moms, int op_mode, cudaStream_t main_stream,
                               bool defer_join) const
{
  if (!any_supported_ || n_moms <= 0) return 0;
  const bool unmasked = (op_mode == 0);
  const int n_buckets = unmasked ? active_buckets_unmasked_ : active_buckets_all_;
  const bool use_multi = has_work_streams_ && (n_buckets > 1 || defer_join);
  int used_streams = 0;
  if (use_multi) {
    checkCuda(cudaEventRecord(ready_ev_, main_stream));
  }

  auto next_stream = [&]() -> cudaStream_t {
    if (!use_multi) return main_stream;
    const int idx = used_streams % kNumWorkStreams;
    if (used_streams < kNumWorkStreams) {
      checkCuda(cudaStreamWaitEvent(work_streams_[idx], ready_ev_, 0));
    }
    ++used_streams;
    return work_streams_[idx];
  };

  for (int tier = ZFFT_NUM_TIERS - 1; tier >= 0; --tier) {
    const TierData& td = tiers_[tier];
    const int n_items = unmasked ? td.n_unmasked : td.n_all;
    const ZfftChainItem* items_d = unmasked ? td.unmasked_items_d : td.all_items_d;
    if (n_items <= 0) continue;
    const cudaStream_t st = next_stream();
    if (tier == 0) {
      const int total_teams = n_items * n_moms;
      const dim3 grid((total_teams + ZFFT_TIER0_WARPS_PER_BLOCK - 1) / ZFFT_TIER0_WARPS_PER_BLOCK, 1, 1);
      zfft_chain_op_t0<<<grid, dim3(32, ZFFT_TIER0_WARPS_PER_BLOCK, 1), td.smem_bytes, st>>>(
          classes_d_, items_d, n_items, n_moms, td.buf_stride, dims_, nz_div_, res, accumulate, op_mode);
    } else if (tier == 1) {
      zfft_chain_op_t1<<<dim3(n_items * n_moms, 1, 1), dim3(128, 1, 1), td.smem_bytes, st>>>(
          classes_d_, items_d, n_items, n_moms, td.buf_stride, dims_, nz_div_, res, accumulate, op_mode);
    } else {
      zfft_chain_op_t2<<<dim3(n_items * n_moms, 1, 1), dim3(256, 1, 1), td.smem_bytes, st>>>(
          classes_d_, items_d, n_items, n_moms, td.buf_stride, dims_, nz_div_, res, accumulate, op_mode);
    }
  }

  for (int si = ZFFT_NUM_SPECS - 1; si >= 0; --si) {
    const SpecBucket& sb = specs_[si];
    const int n_items = unmasked ? sb.n_unmasked : sb.n_all;
    const int* chains_d = unmasked ? sb.unmasked_chains_d : nullptr;
    if (n_items <= 0) continue;
    const cudaStream_t st = next_stream();
    dispatch_spec(si, [&](auto cfg) {
      using Spec = decltype(cfg);
      constexpr int TEAMS = (32 / Spec::T) * Spec::WARPS_C;
      const int total_teams = n_items * n_moms;
      const dim3 grid((total_teams + TEAMS - 1) / TEAMS, 1, 1);
      zfft_spec_chain_op<Spec><<<grid, dim3(32 * Spec::WARPS_C, 1, 1), 0, st>>>(
          sb.desc, chains_d, n_items, n_moms, dims_, nz_div_, res, accumulate, op_mode);
    });
  }

  if (!use_multi) return 0;
  if (!defer_join) {
    join_work_streams(used_streams, main_stream);
    return 0;
  }
  return used_streams;
}

void ZfftFused::dz_from_chains(cuComplex* res, bool accumulate, cudaStream_t main_stream) const
{
  launch_chain_op(res, accumulate, dims_.nl * dims_.nm, 0, main_stream, false);
}

int ZfftFused::dz_chains_inplace(cudaStream_t main_stream, bool defer_join) const
{
  return launch_chain_op(nullptr, false, dims_.nl * dims_.nm, 1, main_stream, defer_join);
}

int ZfftFused::abs_dz_transform(int abs_dz_count, cudaStream_t main_stream, bool defer_join) const
{
  return launch_chain_op(nullptr, false, abs_dz_count, 2, main_stream, defer_join);
}

#endif  // !defined(__HIPCC__)
