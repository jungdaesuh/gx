// The fused nonlinear path (nl_fused.h; ALG-SPACE-09 design, gx-notes ab/ALG-SPACE-09/DESIGN.md sections 3-5).
//
// Per species call, three kernels; the real-space gradients of today's path are never stored:
//   kx_inverse  spectral f(kx, ky) -> mixed rows {IFFT_x(i Kx f), IFFT_x(f)}(x, ky) for ky < Naky (float4), from the
//               evolved kx rows only; Kx = kx, kxstar (ExB) or the NTFT's iKx, as GradPerp::dxC2R; times the NTFT /
//               ExB phase factors (x, ky[, z]) on store, the multiply phase_mult does in (x, ky) after a C2R. G, then
//               J0 chi (J0 A_par).
//   ky_fused    one block per (x, z) row: one inverse y-FFT per (j, field) of the J0 rows and per (l, m) of the G rows,
//               of Z = X + i Y with X the d/dx row and Y = i ky (the d/dy row), extended by Hermitian symmetry; the
//               brackets at every (m, y) with lag_bracket_moment (ky_fused_kernel, electrostatic) or, with A_par, the
//               nonlinear term with the flutter on the j grid with lag_flutter_step (ky_fused_em_kernel: one thread per
//               y walking m upwards, ALG-SPACE-02); one forward y-FFT per pair of Hermite moments and l
//               (z = b_m + i b_{m+1}, separated by symmetry).
//   kx_forward  times the conjugate phase factors on load (phase_mult before an R2C), forward x-FFT of each mixed
//               column, 1/(Nx Ny) on the evolved (kx, ky) and +0 on (0, 0), stored in compact (Naky, Nakx) per R2CStore
//               (mask_and_scale_kernel's contract).
// Mixed rows: element (ky, x, slab) at ky + Naky (x + Nx slab), slab = z + Nz (l + Nl m) for G, z + Nz j for J0.
// With A_par and a Hermite split, G's rows also hold its ghost moments -1 and Nm where a neighbour holds them (m from -1).
#include "nl_fused.h"
#include "compact_modes.h"
#include "element_count.h"
#include "fft_team.cuh"
#include "laguerre_bracket_point.cuh"
#include "get_error.h"
#include "kernel_limits_stop.h"
#include "kperp_min.h"

#include <algorithm>
#include <cerrno>
#include <climits>
#include <cmath>
#include <cstdint>
#include <type_traits>
#include <vector>

namespace {

template <int E, int I = 0, class F>
__device__ __forceinline__ void unroll_idx(F&& f)
{
  if constexpr (I < E) {
    f(std::integral_constant<int, I>{});
    unroll_idx<E, I + 1>(f);
  }
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ void cp_async_cg_16(void* smem_dst, const void* gmem_src)
{
  const unsigned smem_addr = static_cast<unsigned>(__cvta_generic_to_shared(smem_dst));
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(smem_addr), "l"(gmem_src) : "memory");
}

__device__ __forceinline__ void cp_async_commit()
{
  asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int N>
__device__ __forceinline__ void cp_async_wait()
{
  asm volatile("cp.async.wait_group %0;\n" ::"n"(N) : "memory");
}

template <int NAKY, int T>
__device__ __forceinline__ void cp_async_row(float4* dst, const float4* src, int t)
{
  constexpr int ITERS = (NAKY + T - 1)/T;
  unroll_idx<ITERS>([&](auto ii) {
    constexpr int k0 = decltype(ii)::value*T;
    if constexpr (k0 + T <= NAKY) {
      cp_async_cg_16(dst + k0 + t, src + k0 + t);
    } else {
      if (k0 + t < NAKY) cp_async_cg_16(dst + k0 + t, src + k0 + t);
    }
  });
}
#endif

// ---- team configurations: T threads per team (E = N/T values each) and the radix passes of each length

// x-passes, and ky_fused's default (prototype fft_cfg.h; every radix divides N/T)
template <int N> struct TeamCfg;
template <> struct TeamCfg<32>  { static constexpr int T = 4;  using Rad = Radices<8, 4>; };
template <> struct TeamCfg<48>  { static constexpr int T = 4;  using Rad = Radices<12, 4>; };
template <> struct TeamCfg<64>  { static constexpr int T = 8;  using Rad = Radices<8, 8>; };
template <> struct TeamCfg<96>  { static constexpr int T = 8;  using Rad = Radices<12, 4, 2>; };
template <> struct TeamCfg<128> { static constexpr int T = 16; using Rad = Radices<8, 4, 4>; };
template <> struct TeamCfg<192> { static constexpr int T = 16; using Rad = Radices<12, 4, 4>; };
template <> struct TeamCfg<256> { static constexpr int T = 32; using Rad = Radices<8, 8, 4>; };

// ky_fused: the measured best where one was measured (A100, prototype run 2: Ny 96, 4.4.6 575.5 us per w7x call
// against 12.4.2's 616.8; Ny 64, 8.8 = the default), else the default
template <int N> struct KyCfg : TeamCfg<N> {};
template <> struct KyCfg<96> { static constexpr int T = 8; using Rad = Radices<4, 4, 6>; };

// ky_fused's team FFTs with the pass-0 to pass-1 exchange skewed across the shared-memory banks (fft_team.cuh SKEW8):
// the lengths whose first radix is 8 with T <= 8; their slot padding T = NY/8 holds the skew
template <int N> constexpr bool kKySkew8 = (N == 32 || N == 64);

// Enable the measured 96-point exchange layout only for the qualified Laguerre/mode shapes.
template <int NY, int NL, bool EM>
constexpr bool kKyLayout96 = NY == 96 &&
    ((!EM && (NL == 4 || NL == 6 || NL == 8)) || (EM && (NL == 2 || NL == 4 || NL == 6 || NL == 8)));

constexpr int KYC = 8;                      // ky columns per block of the x-pass kernels
constexpr size_t kStaticSmemMax = 48*1024;  // static shared memory of one block

__host__ __device__ constexpr int laguerre_nj(int nl) { return (3*nl - 1)/2; }  // Nj of the register bracket (device_funcs.cu)

// static shared memory of a ky_fused block with MB moments per chunk: the J0 slots, the MB NL moment slots (each
// NY + T float2: padded by T so the T-lane teams of a warp fall on different banks), the twiddles and ky
template <int NY, int NL, bool EM, int MB>
__host__ __device__ constexpr size_t ky_smem_bytes()
{
  constexpr size_t sl = NY + KyCfg<NY>::T;
  return sizeof(float2)*(sl*((EM ? 2 : 1)*laguerre_nj(NL) + MB*NL) + NY) + sizeof(float)*NY;
}

// The shape of one ky_fused instantiation. MB: Hermite moments per chunk (even: two per forward FFT), 4 up to Ny 128
// and 2 above (prototype; 4 measured best on both decks), 2 when 4 does not fit, 0 when no chunk fits (unsupported).
// MINB: blocks per SM asked of ptxas, 512 resident threads per SM (a 128-register cap; measured best on both decks).
template <int NY_, int NL_, bool EM_>
struct KyShape {
  static constexpr int NY = NY_, NL = NL_, NJ = laguerre_nj(NL_), T = KyCfg<NY_>::T;
  static constexpr bool EM = EM_;
  static constexpr int MB = NY <= 128 && ky_smem_bytes<NY, NL, EM, 4>() <= kStaticSmemMax ? 4
                          : ky_smem_bytes<NY, NL, EM, 2>() <= kStaticSmemMax ? 2 : 0;
  static constexpr int THREADS = T*(MB > 0 ? MB : 2)*NL;
  static constexpr int MINB = 512/THREADS > 1 ? 512/THREADS : 1;
  static_assert(NJ <= LAG_BRACKET_NJ_REG && NL <= LAG_BRACKET_NL_REG, "the bracket matrices are LAG_BRACKET_*_REG");
  static_assert(MB == 0 || THREADS <= 1024, "one block per row");
  static_assert(MINB >= 1, "at least one resident block");
};

// Calls f(std::integral_constant<int, N>()) for a supported length n; false otherwise.
template <class F> bool with_length(int n, F&& f)
{
  switch (n) {
    case 32:  f(std::integral_constant<int, 32>());  return true;
    case 48:  f(std::integral_constant<int, 48>());  return true;
    case 64:  f(std::integral_constant<int, 64>());  return true;
    case 96:  f(std::integral_constant<int, 96>());  return true;
    case 128: f(std::integral_constant<int, 128>()); return true;
    case 192: f(std::integral_constant<int, 192>()); return true;
    case 256: f(std::integral_constant<int, 256>()); return true;
    default:  return false;
  }
}
// Calls f(KyShape<ny, nl, em>()) for a supported length ny and nl in {2, 4, 6, 8}; false otherwise.
template <class F> bool with_ky_shape(int ny, int nl, bool em, F&& f)
{
  bool nl_ok = true;
  const bool ny_ok = with_length(ny, [&](auto n) {
    constexpr int NY = decltype(n)::value;
    auto em_case = [&](auto l) {
      constexpr int NL = decltype(l)::value;
      if (em) f(KyShape<NY, NL, true>()); else f(KyShape<NY, NL, false>());
    };
    switch (nl) {
      case 2: em_case(std::integral_constant<int, 2>()); break;
      case 4: em_case(std::integral_constant<int, 4>()); break;
      case 6: em_case(std::integral_constant<int, 6>()); break;
      case 8: em_case(std::integral_constant<int, 8>()); break;
      default: nl_ok = false;
    }
  });
  return ny_ok && nl_ok;
}

std::vector<float2> twiddles(int n)
{
  std::vector<float2> w(n);
  for (int k = 0; k < n; k++) {
    const double a = -2.0*M_PI*k/n;
    w[k] = make_float2(static_cast<float>(cos(a)), static_cast<float>(sin(a)));
  }
  return w;
}

size_t chunks_of(int naky) { return (naky + KYC - 1)/KYC; }

// ---- kernels

// The d/dx factor of kx_inverse_kernel: i kx[idx], i kx_exb[idy + nyc idx] (ExB) or iKx[idy + nyc (idx + nx z)] (NTFT)
enum class KxFrom { kx, kx_exb, iKx };
struct KxFactor {
  const float* kx;
  const float* kx_exb;
  const float2* iKx;
};

// phase_mult's factors of mixed (x, ky) values (nullptr: none): NTFT at ky + nyc (x + nx z), ExB at ky + nyc x; the
// NTFT's first (phase_mult's order)
struct PhaseFold {
  const float2* ntft;
  const float2* exb;
  __device__ __forceinline__ float2 apply(float2 v, int ky, int x, int z, int nx, int nyc) const
  {
    if (ntft) v = c_mul(v, ntft[ky + (size_t) nyc*(x + (size_t) nx*z)]);
    if (exb)  v = c_mul(v, exb[ky + (size_t) nyc*x]);
    return v;
  }
};

// compact spectral f (ky + naky (iakx + nakx slab)) -> rows (ky + naky (x + NX slab)) = {IFFT_x(i Kx f), IFFT_x(f)},
// ky < naky. Block (chunk of KYC columns, slab_y, slab_z); 2 KYC teams: thread -> column c = tid % KYC,
// h = (tid / KYC) % 2 (0: i Kx f, 1: f), t = tid / (2 KYC), so a warp reads 8 consecutive ky of a kx row. Dealiased
// kx rows are zero.
// Target occupancy hint for kx_inverse / kx_forward (sm_80: <= 40 regs gives 1536 threads/SM = 75% occupancy;
// sm_120 caps resident blocks per SM at 24 rather than 32).
constexpr int kx_min_blocks(int threads, int target_threads)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
  constexpr int kMaxBlocks = 24;
#else
  constexpr int kMaxBlocks = 32;
#endif
  const int b = target_threads / threads;
  return b > kMaxBlocks ? kMaxBlocks : (b < 1 ? 1 : b);
}

template <int NX, KxFrom SRC, bool PHASED>
__global__ void __launch_bounds__(2*KYC*TeamCfg<NX>::T, kx_min_blocks(2*KYC*TeamCfg<NX>::T, 1536))
kx_inverse_kernel(const float2* __restrict__ f, float4* __restrict__ rows, KxFactor k,
                  [[maybe_unused]] PhaseFold phase, const float2* __restrict__ tw_g, [[maybe_unused]] int nyc,
                  int naky, [[maybe_unused]] int nz, unsigned int total_slabs)
{
  const unsigned int slab = blockIdx.y + blockIdx.z*gridDim.y;
  if (slab >= total_slabs) return;
  constexpr int T = TeamCfg<NX>::T;
  constexpr int NTM = 2*KYC;  // teams; scratch interleaved, position p of team k at buf[p NTM + k], so the teams of a
                              // warp (which access the same p) fall on different banks
  using FFT = TeamFFT<NX, T, true, typename TeamCfg<NX>::Rad, NTM>;
  __shared__ float2 buf[NX*NTM];
  __shared__ float2 tw[NX];
  const int tid = threadIdx.x;
  for (int i = tid; i < NX; i += blockDim.x) tw[i] = tw_g[i];
  const int c = tid % KYC, h = (tid/KYC) % 2, t = tid/(2*KYC);
  const int ky = static_cast<int>(blockIdx.x)*KYC + c;
  const bool active = ky < naky;
  constexpr int nakx = evolved_kx_count(NX);
  constexpr int kxmax = nakx / 2;
  constexpr int R0 = TeamCfg<NX>::Rad::r[0];
  float2 v[FFT::E];
  if (active) {
    const float2* fs = f + ky + static_cast<size_t>(naky)*nakx*slab;
    auto load_kx = [&](int n, int ckx) -> float2 {
      const float2 g = fs[naky*ckx];
      if (h == 1)                               return g;
      else if constexpr (SRC == KxFrom::kx)     return c_mul(make_float2(0.f, k.kx[n]), g);
      else if constexpr (SRC == KxFrom::kx_exb) return c_mul(make_float2(0.f, k.kx_exb[ky + nyc*n]), g);
      else                                      return c_mul(k.iKx[ky + (size_t) nyc*(n + NX*(slab % nz))], g);
    };
    unroll_idx<FFT::E>([&](auto ei) {
      constexpr int e = decltype(ei)::value;
      constexpr int n_lo = T*(e/R0) + (e % R0)*(NX/R0);
      constexpr int n_hi = n_lo + T - 1;
      const int n = n_lo + t;
      if constexpr (n_hi <= kxmax) {
        v[e] = load_kx(n, n);
      } else if constexpr (n_lo >= NX - kxmax) {
        v[e] = load_kx(n, n - (NX - nakx));
      } else if constexpr (n_lo > kxmax && n_hi < NX - kxmax) {
        v[e] = make_float2(0.f, 0.f);
      } else {
        if (n <= kxmax)            v[e] = load_kx(n, n);
        else if (n >= NX - kxmax)  v[e] = load_kx(n, n - (NX - nakx));
        else                       v[e] = make_float2(0.f, 0.f);
      }
    });
  }
  FFT::run(v, buf + h*KYC + c, tw, t, active);
  if (active) {
    [[maybe_unused]] const int z = PHASED ? static_cast<int>(slab % nz) : 0;
    float4* rslab = rows + ky + static_cast<size_t>(naky)*NX*slab;
#pragma unroll 1
    for (int x = tid/KYC; x < NX; x += 2*T) {
      float2 d = buf[x*NTM + c];
      float2 g = buf[x*NTM + KYC + c];
      if constexpr (PHASED) {
        d = phase.apply(d, ky, x, z, NX, nyc);
        g = phase.apply(g, ky, x, z, NX, nyc);
      }
      rslab[naky*x] = make_float4(d.x, d.y, g.x, g.y);
    }
  }
}

// ky_fused_kernel's arguments. Its A_par fields (rows_apar, out_apar) and branches date from before ALG-SPACE-02 and
// are not instantiated (A_par runs ky_fused_em_kernel): they stay as written so that the electrostatic instantiations
// compile to the series base's SASS (checked), which changing them does not (C3/IMPLEMENTATION.md).
struct KyArgs {
  const float4* rows_g;      // G rows (slab z + nz (l + NL m))
  const float4* rows_chi;    // J0 chi rows (slab z + nz j)
  const float4* rows_apar;   // J0 A_par rows (EM)
  float2* out_chi;           // forward y-FFT of {g, J0 chi}, ky < naky, G's mixed layout
  float2* out_apar;          // ... of {g, J0 A_par} (EM)
  const float* ky;           // ky[k], k < naky
  const float2* tw;          // W_NY^k
  int nx, nz, nm, naky;
  float kxfac;
};

// Static shared memory block for ky_fused / ky_fused_em: omits gbuf completely when !USE_CPASYNC so even shapes
// sitting at 48 KiB exactly (KyShape<256, 6, false> == 49,152 B) stay <= kStaticSmemMax without relying on -O3 DCE.
// Descending member alignment (float4, float2, float) guarantees zero internal padding for every supported NY.
template <int NJT, int NT, int SL, int NY, int NAKY, bool USE_CPASYNC>
struct KySmem {
  float4 gbuf[NT*NAKY];  // sm_80+ cp.async staging buffer for rows_g
  float2 j0r[NJT*SL];    // slot j: real-space {dJ0 chi/dx, dJ0 chi/dy} of the row; slot NJ + j: J0 A_par's
  float2 S[NT*SL];       // slot (mm, l): {dg/dx, dg/dy}, then the brackets / nonlinear term; FFT scratch
  float2 tw[NY];
  float kys[NY];
};

template <int NJT, int NT, int SL, int NY, int NAKY>
struct KySmem<NJT, NT, SL, NY, NAKY, false> {
  float2 j0r[NJT*SL];
  float2 S[NT*SL];
  float2 tw[NY];
  float kys[NY];
};

// Electrostatic. One block per (x, z) row, all Hermite m of the row in chunks of MB; NT = MB NL teams of T consecutive
// threads (team = tid / T), each FFT on one slot of S (team scratch = its slot; warp-level barriers inside a team).
template <class SH>
__global__ void __launch_bounds__(SH::THREADS, SH::MINB)
ky_fused_kernel(KyArgs a)
{
  static_assert(!SH::EM, "A_par runs ky_fused_em_kernel");
  constexpr int NY = SH::NY, NL = SH::NL, NJ = SH::NJ, T = SH::T, MB = SH::MB;
  constexpr bool EM = SH::EM;
  constexpr int SL = NY + T;  // slot stride (float2)
  using INVF = TeamFFT<NY, T, true, typename KyCfg<NY>::Rad, 1, true, kKySkew8<NY>, kKyLayout96<NY, NL, SH::EM>>;
  using FWDF = TeamFFT<NY, T, false, typename KyCfg<NY>::Rad, 1, true, kKySkew8<NY>, kKyLayout96<NY, NL, SH::EM>>;
  static_assert(SL >= INVF::scratch_positions, "the slot holds the mapped exchanges");
  constexpr int E = INVF::E;
  constexpr int TB = SH::THREADS;
  constexpr int NT = MB*NL;
  constexpr int NJT = (EM ? 2 : 1)*NJ;
  constexpr int NPAIR = MB/2*NL;
  constexpr int NFT = (EM ? 2 : 1)*NPAIR;
  static_assert(MB % 2 == 0 && NFT <= NT && TB == T*NT, "two moments per forward FFT; one forward FFT per team");
  constexpr int naky = evolved_ky_count(NY);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  constexpr bool USE_CPASYNC = ky_smem_bytes<NY, NL, EM, MB>() + sizeof(float4)*NT*naky <= kStaticSmemMax;
#else
  constexpr bool USE_CPASYNC = false;
#endif
  __shared__ KySmem<NJT, NT, SL, NY, naky, USE_CPASYNC> smem;
  static_assert(sizeof(smem) <= kStaticSmemMax, "ky_fused static shared memory must fit within 48 KiB");
  const int tid = threadIdx.x, team = tid/T, t = tid % T;
  for (int i = tid; i < NY; i += TB) { smem.tw[i] = a.tw[i]; smem.kys[i] = i < naky ? a.ky[i] : 0.f; }
  const size_t rstride = (size_t) naky*a.nx*a.nz;
  const size_t rbase = (size_t) naky*blockIdx.x;
  __syncthreads();
  // inverse-FFT input Z_n = X_n + i Y_n of the two real signals X = d/dx (q.xy), Y = i ky q.zw (d/dy), extended by
  // Hermitian symmetry; Z_0 = Re X_0 (+ i Re Y_0 = 0)
  auto load_inv = [&](float2 (&v)[E], const float4* __restrict__ rowp) {
    constexpr int R0 = KyCfg<NY>::Rad::r[0];
    unroll_idx<E>([&](auto ei) {
      constexpr int e = decltype(ei)::value;
      constexpr int n_lo = T*(e/R0) + (e % R0)*(NY/R0);
      constexpr int n_hi = n_lo + T - 1;
      const int n = n_lo + t;
      if constexpr (n_hi < naky) {
        const float4 q = rowp[n];
        const float kk = smem.kys[n];
        if constexpr (n_lo == 0)
          v[e] = n == 0 ? make_float2(q.x, 0.f) : make_float2(q.x - kk*q.z, q.y - kk*q.w);
        else
          v[e] = make_float2(q.x - kk*q.z, q.y - kk*q.w);
      } else if constexpr (n_lo > NY - naky) {
        const float4 q = rowp[NY - n];
        const float kk = smem.kys[NY - n];
        v[e] = make_float2(q.x + kk*q.z, -q.y - kk*q.w);
      } else if constexpr (n_lo >= naky && n_hi <= NY - naky) {
        v[e] = make_float2(0.f, 0.f);
      } else {
        if (n < naky) {
          const float4 q = rowp[n];
          const float kk = smem.kys[n];
          v[e] = n == 0 ? make_float2(q.x, 0.f) : make_float2(q.x - kk*q.z, q.y - kk*q.w);
        } else if (n > NY - naky) {
          const float4 q = rowp[NY - n];
          const float kk = smem.kys[NY - n];
          v[e] = make_float2(q.x + kk*q.z, -q.y - kk*q.w);
        } else {
          v[e] = make_float2(0.f, 0.f);
        }
      }
    });
  };

  auto prefetch_chunk = [&](int m0_pf) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    if constexpr (USE_CPASYNC) {
      int t_pf = t, team_pf = team;
      asm("" : "+r"(t_pf), "+r"(team_pf));
      const int m = m0_pf + team_pf/NL, l = team_pf % NL;
      if (m < a.nm)
        cp_async_row<naky, T>(smem.gbuf + team_pf*naky, a.rows_g + rbase + rstride*(l + NL*(size_t) m), t_pf);
      cp_async_commit();
    }
#else
    (void) m0_pf;
#endif
  };
  if constexpr (USE_CPASYNC) {
    if (a.nm > 0) prefetch_chunk(0);
  }

  // J0 gradients of the row: one inverse FFT per (field, j)
  for (int f0 = 0; f0 < NJT; f0 += NT) {
    const int f = f0 + team;
    const bool act = f < NJT;
    float2 v[E];
    if (act) load_inv(v, (f < NJ ? a.rows_chi : a.rows_apar) + rbase + rstride*(f % NJ));
    int t_p = t, team_p = team;
#if defined(__CUDA_ARCH__)
    asm("" : "+r"(t_p), "+r"(team_p));
#endif
    INVF::run(v, smem.j0r + (act ? f : 0)*SL, smem.tw, t_p, act, false, team_p);
  }

  for (int m0 = 0; m0 < a.nm; m0 += MB) {
    // inverse: team (mm, l) -> S[team] = {dg/dx, dg/dy}(y)
    {
      int t_inv = t, team_inv = team;
#if defined(__CUDA_ARCH__)
      asm("" : "+r"(t_inv), "+r"(team_inv));
#endif
      const int mm = team_inv/NL, l = team_inv % NL;
      const bool act = m0 + mm < a.nm;
      float2 v[E];
      if constexpr (USE_CPASYNC) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        cp_async_wait<0>();
        __syncwarp();
        if (act) load_inv(v, smem.gbuf + team_inv*naky);
#endif
      } else {
        if (act) load_inv(v, a.rows_g + rbase + rstride*(l + NL*(size_t) (m0 + mm)));
      }
      INVF::run(v, smem.S + team_inv*SL, smem.tw, t_inv, act, false, team_inv);
      if constexpr (USE_CPASYNC) {
        if (m0 + MB < a.nm) prefetch_chunk(m0 + MB);
      }
    }
    __syncthreads();  // the brackets read every team's slot and the J0 slots
    // the brackets at every (mm, y), in place: lag_bracket_moment, laguerre_bracket's arithmetic
    for (int p = tid; p < MB*NY; p += TB) {
      const int mm = p/NY, y = p % NY;
      if (m0 + mm < a.nm) {
        float ax[NL], ay[NL], out_chi[NL], out_apar[EM ? NL : 1];
#pragma unroll
        for (int l = 0; l < NL; l++) { const float2 q = smem.S[(mm*NL + l)*SL + y]; ax[l] = q.x; ay[l] = q.y; }
        lag_bracket_moment<NL, NJ, EM>(ax, ay, [&](int j) { return smem.j0r[j*SL + y]; },
                                       [&](int j) { return smem.j0r[(NJ + j)*SL + y]; }, a.kxfac, out_chi, out_apar);
#pragma unroll
        for (int l = 0; l < NL; l++) smem.S[(mm*NL + l)*SL + y] = make_float2(out_chi[l], EM ? out_apar[l] : 0.f);
      }
    }
    __syncthreads();
    // forward: task f = (field, pair q, l): z = b(l, m0 + 2q) + i b(l, m0 + 2q + 1); scratch S[team]
    {
      int t_fwd = t, team_fwd = team;
#if defined(__CUDA_ARCH__)
      asm("" : "+r"(t_fwd), "+r"(team_fwd));
#endif
      const int f = team_fwd, field = f/NPAIR, q = (f % NPAIR)/NL, l = f % NL;
      const int mA = m0 + 2*q, mB = mA + 1;
      const bool act = f < NFT && mA < a.nm, hasB = mB < a.nm;
      float2 v[E];
      if (act) {
        const float2* sa = smem.S + ((2*q)*NL + l)*SL;
        const float2* sb = smem.S + ((2*q + 1)*NL + l)*SL;
#pragma unroll
        for (int e = 0; e < E; e++) {
          const int n = FWDF::in_pos(t_fwd, e);
          const float va = field ? sa[n].y : sa[n].x;
          const float vb = hasB ? (field ? sb[n].y : sb[n].x) : 0.f;
          v[e] = make_float2(va, vb);
        }
      }
      FWDF::run(v, smem.S + team_fwd*SL, smem.tw, t_fwd, act, true, team_fwd);  // block-wide first barrier: every read of S above before any write
      if (act) {
        const float2* Zs = smem.S + team_fwd*SL;
        float2* base = field ? a.out_apar : a.out_chi;
        float2* oa = base + rbase + rstride*(l + NL*(size_t) mA);
        float2* ob = hasB ? base + rbase + rstride*(l + NL*(size_t) mB) : nullptr;
#pragma unroll 1
        for (int k = t_fwd; k < naky; k += T) {
          const float2 zk = Zs[k], zn = Zs[k ? NY - k : 0];
          oa[k] = make_float2(0.5f*(zk.x + zn.x), 0.5f*(zk.y - zn.y));             // (Z_k + conj Z_{N-k}) / 2
          if (hasB) ob[k] = make_float2(0.5f*(zk.y + zn.y), 0.5f*(zn.x - zk.x));  // (Z_k - conj Z_{N-k}) / 2i
        }
      }
      __syncthreads();
    }
  }
}

struct KyEmArgs {
  const float4* rows_g;      // G rows (slab z + nz (l + NL m)) of local moment m = 0; m = -1 (has_lo) at a negative offset
  const float4* rows_chi;    // J0 chi rows (slab z + nz j)
  const float4* rows_apar;   // J0 A_par rows
  float2* out;               // forward y-FFT of the nonlinear term, ky < naky, G's mixed layout
  const float* ky;           // ky[k], k < naky
  const float2* tw;          // W_NY^k
  int nx, nz, nm, naky;
  int m_lo;                  // the global Hermite index of local moment 0
  float kxfac;
  float vt;                  // the species' vt: the flutter's coefficients c_k = -(vt sqrt(m_lo + k))
  bool has_lo, has_hi;       // G's moment -1 (nm) is a Hermite neighbour's, read; else b_apar there is 0
};

// With A_par (ALG-SPACE-02): the nonlinear term with the flutter, formed on the Laguerre j grid by the window of
// lag_flutter_step (laguerre_bracket_point.cuh). One block per (x, z) row; teams, slots and FFTs as ky_fused_kernel's.
// The J0 phase also inverse-transforms G's moment 0 (and the ghost -1), which start each y's window. Chunk c (m0 =
// c MB) inverse-transforms moments m0 + 1 .. m0 + MB (moment nm: the ghost above, or nothing), one thread per y walks
// them and finalizes NL_m, m = m0 .. m0 + MB - 1, into slot m - m0; then one forward FFT per pair of moments and l.
template <class SH>
__global__ void __launch_bounds__(SH::THREADS, (SH::NY == 96 && SH::NL == 4) ? 5 : SH::MINB)
ky_fused_em_kernel(KyEmArgs a)
{
  static_assert(SH::EM, "the electrostatic term runs ky_fused_kernel");
  constexpr int NY = SH::NY, NL = SH::NL, NJ = SH::NJ, T = SH::T, MB = SH::MB;
  constexpr int SL = NY + T;  // slot stride (float2)
  using INVF = TeamFFT<NY, T, true, typename KyCfg<NY>::Rad, 1, true, kKySkew8<NY>, kKyLayout96<NY, NL, SH::EM>>;
  using FWDF = TeamFFT<NY, T, false, typename KyCfg<NY>::Rad, 1, true, kKySkew8<NY>, kKyLayout96<NY, NL, SH::EM>>;
  static_assert(SL >= INVF::scratch_positions, "the slot holds the mapped exchanges");
  constexpr int E = INVF::E;
  constexpr int TB = SH::THREADS;
  constexpr int NT = MB*NL;
  constexpr int NJT = 2*NJ;
  constexpr int NPAIR = MB/2*NL;
  constexpr int YPT = (NY + TB - 1)/TB;  // y's per thread in the bracket phase: y = tid + k TB
  static_assert(MB % 2 == 0 && NPAIR <= NT && TB == T*NT, "two moments per forward FFT; one forward FFT per team");
  static_assert(2*NL <= NT, "the window's start (moments 0 and -1) fits the chunk's slots");
  constexpr int naky = evolved_ky_count(NY);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  constexpr bool USE_CPASYNC = ky_smem_bytes<NY, NL, true, MB>() + sizeof(float4)*NT*naky <= kStaticSmemMax;
#else
  constexpr bool USE_CPASYNC = false;
#endif
  __shared__ KySmem<NJT, NT, SL, NY, naky, USE_CPASYNC> smem;
  static_assert(sizeof(smem) <= kStaticSmemMax, "ky_fused_em static shared memory must fit within 48 KiB");
  const int tid = threadIdx.x, team = tid/T, t = tid % T;
  for (int i = tid; i < NY; i += TB) { smem.tw[i] = a.tw[i]; smem.kys[i] = i < naky ? a.ky[i] : 0.f; }
  const size_t rstride = (size_t) naky*a.nx*a.nz;
  const size_t rbase = (size_t) naky*blockIdx.x;
  __syncthreads();
  // inverse-FFT input Z_n = X_n + i Y_n of the two real signals X = d/dx (q.xy), Y = i ky q.zw (d/dy), extended by
  // Hermitian symmetry; Z_0 = Re X_0 (+ i Re Y_0 = 0) (ky_fused_kernel's)
  auto load_inv = [&](float2 (&v)[E], const float4* __restrict__ rowp) {
    constexpr int R0 = KyCfg<NY>::Rad::r[0];
    unroll_idx<E>([&](auto ei) {
      constexpr int e = decltype(ei)::value;
      constexpr int n_lo = T*(e/R0) + (e % R0)*(NY/R0);
      constexpr int n_hi = n_lo + T - 1;
      const int n = n_lo + t;
      if constexpr (n_hi < naky) {
        const float4 q = rowp[n];
        const float kk = smem.kys[n];
        if constexpr (n_lo == 0)
          v[e] = n == 0 ? make_float2(q.x, 0.f) : make_float2(q.x - kk*q.z, q.y - kk*q.w);
        else
          v[e] = make_float2(q.x - kk*q.z, q.y - kk*q.w);
      } else if constexpr (n_lo > NY - naky) {
        const float4 q = rowp[NY - n];
        const float kk = smem.kys[NY - n];
        v[e] = make_float2(q.x + kk*q.z, -q.y - kk*q.w);
      } else if constexpr (n_lo >= naky && n_hi <= NY - naky) {
        v[e] = make_float2(0.f, 0.f);
      } else {
        if (n < naky) {
          const float4 q = rowp[n];
          const float kk = smem.kys[n];
          v[e] = n == 0 ? make_float2(q.x, 0.f) : make_float2(q.x - kk*q.z, q.y - kk*q.w);
        } else if (n > NY - naky) {
          const float4 q = rowp[NY - n];
          const float kk = smem.kys[NY - n];
          v[e] = make_float2(q.x + kk*q.z, -q.y - kk*q.w);
        } else {
          v[e] = make_float2(0.f, 0.f);
        }
      }
    });
  };
  // G's row of local moment m (-1 <= m <= nm) and Laguerre l
  auto g_row = [&](int m, int l) {
    return a.rows_g + rbase + static_cast<long long>(rstride)*(l + NL*static_cast<long long>(m));
  };
  auto prefetch_chunk = [&](int m0_pf) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    if constexpr (USE_CPASYNC) {
      int t_pf = t, team_pf = team;
      asm("" : "+r"(t_pf), "+r"(team_pf));
      const int mm = team_pf/NL, l = team_pf % NL, mi = m0_pf + mm + 1;
      if (mi < a.nm || (mi == a.nm && a.has_hi))
        cp_async_row<naky, T>(smem.gbuf + team_pf*naky, g_row(mi, l), t_pf);
      cp_async_commit();
    }
#else
    (void) m0_pf;
#endif
  };
  if constexpr (USE_CPASYNC) {
    if (a.nm > 0) prefetch_chunk(0);
  }
  // the row's J0 gradients at y, lag_flutter_step's accessors
  auto j0_phi = [](int y) { return [y](int j) { return smem.j0r[j*SL + y]; }; };
  auto j0_apar = [](int y) { return [y](int j) { return smem.j0r[(NJ + j)*SL + y]; }; };

  // J0 gradients of the row: one inverse FFT per (field, j); and the window's start: G's moment 0 into S slots
  // [0, NL) and, with a neighbour below, the ghost -1 into [NL, 2 NL) (teams the J0 transforms leave idle)
  const int ntask = NJT + (a.has_lo ? 2 : 1)*NL;
  for (int f0 = 0; f0 < ntask; f0 += NT) {
    const int f = f0 + team, g = f - NJT;
    const bool act = f < ntask;
    float2 v[E];
    if (act) load_inv(v, g < 0 ? (f < NJ ? a.rows_chi : a.rows_apar) + rbase + rstride*(f % NJ)
                               : g_row(g < NL ? 0 : -1, g % NL));
    int t_p = t, team_p = team;
#if defined(__CUDA_ARCH__)
    asm("" : "+r"(t_p), "+r"(team_p));
#endif
    INVF::run(v, !act ? smem.j0r : g < 0 ? smem.j0r + f*SL : smem.S + g*SL, smem.tw, t_p, act, false, team_p);
  }
  __syncthreads();

  // the window of each owned y, carried across the chunks: pend_j = b_phi_j(m) + c_m b_apar_j(m - 1),
  // acur_j = b_apar_j(m), m the next moment to finalize (from 0)
  float pend[YPT][NJ], acur[YPT][NJ];
  {
    const float c0 = -__fmul_rn(a.vt, __fsqrt_rn(static_cast<float>(a.m_lo)));
#pragma unroll
    for (int k = 0; k < YPT; k++) {
      const int y = tid + k*TB;
      if (y < NY) {
        float ax[NL], ay[NL], unused[NL];
        if (a.has_lo) {
#pragma unroll
          for (int l = 0; l < NL; l++) { const float2 q = smem.S[(NL + l)*SL + y]; ax[l] = q.x; ay[l] = q.y; }
          lag_flutter_ghost_below<NL, NJ>(ax, ay, j0_apar(y), a.kxfac, acur[k]);
        } else {
#pragma unroll
          for (int j = 0; j < NJ; j++) acur[k][j] = 0.f;
        }
#pragma unroll
        for (int l = 0; l < NL; l++) { const float2 q = smem.S[l*SL + y]; ax[l] = q.x; ay[l] = q.y; }
        lag_flutter_step<NL, NJ, false>(ax, ay, j0_phi(y), j0_apar(y), a.kxfac, c0, pend[k], acur[k], unused);
      }
    }
  }
  __syncthreads();  // the first chunk's inverse FFTs overwrite the window's slots

  for (int m0 = 0; m0 < a.nm; m0 += MB) {
    // inverse: team (mm, l) -> S[team] = {dg/dx, dg/dy}(y) of moment m0 + mm + 1, one ahead of the moment it finalizes
    {
      int t_inv = t, team_inv = team;
#if defined(__CUDA_ARCH__)
      asm("" : "+r"(t_inv), "+r"(team_inv));
#endif
      const int mm = team_inv/NL, l = team_inv % NL, mi = m0 + mm + 1;
      const bool act = mi < a.nm || (mi == a.nm && a.has_hi);
      float2 v[E];
      if constexpr (USE_CPASYNC) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        cp_async_wait<0>();
        __syncwarp();
        if (act) load_inv(v, smem.gbuf + team_inv*naky);
#endif
      } else {
        if (act) load_inv(v, g_row(mi, l));
      }
      INVF::run(v, smem.S + team_inv*SL, smem.tw, t_inv, act, false, team_inv);
      if constexpr (USE_CPASYNC) {
        if (m0 + MB < a.nm) prefetch_chunk(m0 + MB);
      }
    }
    __syncthreads();  // the window reads every team's slot and the J0 slots
    // NL_m, m = m0 + mm, at every y: one thread per y walks mm upwards (the window's step to moment m + 1, whose
    // gradients are in slot mm) and writes NL_m in place into slot mm's .x
#pragma unroll
    for (int k = 0; k < YPT; k++) {
      const int y = tid + k*TB;
      if (y < NY) {
#pragma unroll 1
        for (int mm = 0; mm < MB; mm++) {
          const int m = m0 + mm;
          if (m >= a.nm) break;
          float out[NL];
          if (m + 1 < a.nm || a.has_hi) {
            float ax[NL], ay[NL];
#pragma unroll
            for (int l = 0; l < NL; l++) { const float2 q = smem.S[(mm*NL + l)*SL + y]; ax[l] = q.x; ay[l] = q.y; }
            const float c1 = -__fmul_rn(a.vt, __fsqrt_rn(static_cast<float>(a.m_lo + m + 1)));
            lag_flutter_step<NL, NJ, true>(ax, ay, j0_phi(y), j0_apar(y), a.kxfac, c1, pend[k], acur[k], out);
          } else {
            lag_flutter_last<NL, NJ>(pend[k], out);
          }
#pragma unroll
          for (int l = 0; l < NL; l++) smem.S[(mm*NL + l)*SL + y].x = out[l];
        }
      }
    }
    __syncthreads();
    // forward: task f = (pair q, l), f < NPAIR: z = NL(l, m0 + 2q) + i NL(l, m0 + 2q + 1); scratch S[team]
    {
      int t_fwd = t, team_fwd = team;
#if defined(__CUDA_ARCH__)
      asm("" : "+r"(t_fwd), "+r"(team_fwd));
#endif
      const int f = team_fwd, q = f/NL, l = f % NL;
      const int mA = m0 + 2*q, mB = mA + 1;
      const bool act = f < NPAIR && mA < a.nm, hasB = mB < a.nm;
      float2 v[E];
      if (act) {
        const float2* sa = smem.S + ((2*q)*NL + l)*SL;
        const float2* sb = smem.S + ((2*q + 1)*NL + l)*SL;
#pragma unroll
        for (int e = 0; e < E; e++) {
          const int n = FWDF::in_pos(t_fwd, e);
          v[e] = make_float2(sa[n].x, hasB ? sb[n].x : 0.f);
        }
      }
      FWDF::run(v, smem.S + team_fwd*SL, smem.tw, t_fwd, act, true, team_fwd);  // block-wide first barrier: every read of S above before any write
      if (act) {
        const float2* Zs = smem.S + team_fwd*SL;
        float2* oa = a.out + rbase + rstride*(l + NL*(size_t) mA);
        float2* ob = hasB ? a.out + rbase + rstride*(l + NL*(size_t) mB) : nullptr;
#pragma unroll 1
        for (int k = t_fwd; k < naky; k += T) {
          const float2 zk = Zs[k], zn = Zs[k ? NY - k : 0];
          oa[k] = make_float2(0.5f*(zk.x + zn.x), 0.5f*(zk.y - zn.y));             // (Z_k + conj Z_{N-k}) / 2
          if (hasB) {  // moment mB exists: only then is its row inside out_ (local nm odd: mB = nm on the last pair)
            ob[k] = make_float2(0.5f*(zk.y + zn.y), 0.5f*(zn.x - zk.x));          // (Z_k - conj Z_{N-k}) / 2i
          }
        }
      }
      __syncthreads();
    }
  }
}

// kx_forward_kernel's Add for a stage store with an RK3 stage end (FusedNL::to_spectral_stage_end): the coefficients
// add and k as Coef (rk_arith::Scaled2, or const rk_arith::Scaled2* in device memory, read once per thread) and the
// stage's other arrays, indexed as res
template <FusedNL::StageEnd::Kind END, class Coef>
struct StageEndArg {
  Coef add, k;
  const float2* l;
  float2* r1;       // END rebuild
  const float2* d;  // END final
};
template <class Add> struct IsStageEnd : std::false_type {};
template <FusedNL::StageEnd::Kind END, class Coef> struct IsStageEnd<StageEndArg<END, Coef>> : std::true_type {};

// The stage end at element j (FusedNL::StageEnd), from x = the NL stage add's value at j and g0 = G0's element j: the
// rk_arith recipes of the stage-end kernels (device_funcs.cu: stage_rebuild<false>, add_scaled2, stage_final) on the
// operands they read, with x in place of their load of Gnew
template <FusedNL::StageEnd::Kind END, class Coef>
__device__ __forceinline__ void stage_end_store(const StageEndArg<END, Coef>& e, rk_arith::Scaled2 add,
                                                rk_arith::Scaled2 k, size_t j, float2* out, float2 x, float2 g0)
{
  using Kind = FusedNL::StageEnd::Kind;
  const float2 l = e.l[j];
  if constexpr (END == Kind::rebuild) {
    const rk_arith::StageRebuild re = rk_arith::stage_rebuild(add, x.x, l.x, k, g0.x);
    const rk_arith::StageRebuild im = rk_arith::stage_rebuild(add, x.y, l.y, k, g0.y);
    out[j] = make_float2(re.q, im.q);
    e.r1[j] = make_float2(re.r, im.r);
  } else if constexpr (END == Kind::add) {
    out[j] = make_float2(rk_arith::ax2(add, x.x, l.x), rk_arith::ax2(add, x.y, l.y));
  } else {
    const float2 d = e.d[j];
    out[j] = make_float2(rk_arith::stage_final(add, x.x, l.x, k, d.x), rk_arith::stage_final(add, x.y, l.y, k, d.y));
  }
}

// mixed in (ky + naky (x + NX slab)) -> compact res (ky + naky (iakx + nakx slab)): scale FFT_x(in) on the evolved
// (kx, ky) and +0 on (0, 0) (every compact element), stored per R2CStore as mask_and_scale_kernel. Block (slab, chunk
// of KYC columns), KYC teams (c = tid % KYC), interleaved scratch as kx_inverse_kernel. PHASED: in times phase on
// load (a template argument: the multiply's registers would otherwise cap the occupancy of the runs without phase
// factors). STAGE: the time steppers' NL stage add folded into the store (FusedNL::to_spectral_add): each element's
// value is x = add.c1*g0 + add.c2*R, R the value R2CStore::onto_zero would store (store is not read); res is Gnew and
// gets x.
// Add: rk_arith::Scaled2, or const rk_arith::Scaled2* (STAGE only: add in device memory, a step whose dt is on the
// device, StepDt), read once per thread; a template parameter, so that the by-value kernel keeps its code. Or (STAGE
// only, B2e) StageEndArg: x stays in a register and an RK3 stage end follows (stage_end_store): res is the stage end's
// out (Gnew, or G in stage 3) and gets the stage end's value, and R1 (stage 1) its derivative; x is not stored.
template <int NX, bool PHASED, bool STAGE, class Add>
__global__ void __launch_bounds__(KYC*TeamCfg<NX>::T, kx_min_blocks(KYC*TeamCfg<NX>::T, 1536))
kx_forward_kernel(const float2* __restrict__ in, float2* res, PhaseFold phase, const float2* __restrict__ tw_g,
                  [[maybe_unused]] int nyc, int naky, [[maybe_unused]] int nz, unsigned int total_slabs, float scale,
                  R2CStore store, const float2* g0, Add add_arg)
{
  const unsigned int slab = blockIdx.y + blockIdx.z*gridDim.y;
  if (slab >= total_slabs) return;
  constexpr bool END = IsStageEnd<Add>::value;
  static_assert(STAGE || !END, "a stage end follows the stage add");
  constexpr int T = TeamCfg<NX>::T;
  using FFT = TeamFFT<NX, T, false, typename TeamCfg<NX>::Rad, KYC>;
  __shared__ float2 buf[NX*KYC];
  __shared__ float2 tw[NX];
  const int tid = threadIdx.x;
  for (int i = tid; i < NX; i += blockDim.x) tw[i] = tw_g[i];
  const int c = tid % KYC, t = tid/KYC;
  const int ky = static_cast<int>(blockIdx.x)*KYC + c;
  const bool active = ky < naky;
  constexpr int nakx = evolved_kx_count(NX);
  float2 v[FFT::E];
  if (active) {
    [[maybe_unused]] const int z = PHASED ? static_cast<int>(slab % nz) : 0;
    const float2* in_ky = in + ky + static_cast<size_t>(naky)*NX*slab;
#pragma unroll
    for (int e = 0; e < FFT::E; e++) {
      const int x = FFT::in_pos(t, e);
      v[e] = in_ky[naky*x];
      if constexpr (PHASED) v[e] = phase.apply(v[e], ky, x, z, NX, nyc);
    }
  }
  FFT::run(v, buf + c, tw, t, active);
  if (active) {
    const rk_arith::Scaled2 add = [&] {
      if constexpr (END) return coef_value(add_arg.add); else return coef_value(add_arg);
    }();
    [[maybe_unused]] const rk_arith::Scaled2 k_end = [&] {
      if constexpr (END) return coef_value(add_arg.k); else return rk_arith::Scaled2{};
    }();
    const size_t base_ky = static_cast<size_t>(naky)*nakx*slab + ky;
    float2* rs = res + base_ky;
    // assign: res = value; onto_zero: res = (+0) + value; accumulate: res = res + value
    auto put = [&](float2& r, float2 value) {
      if (store == R2CStore::assign) { r = value; return; }
      const float2 base = store == R2CStore::accumulate ? r : make_float2(0.f, 0.f);
      r = make_float2(base.x + value.x, base.y + value.y);
    };
    // STAGE: x = add(g0, (+0) + value) at element j of the slab; res = x, or with a stage end (END) its outputs from x
    const float2* g0s = STAGE ? g0 + base_ky : nullptr;
    auto stage_put = [&](int off, float2 value) {
      const float2 b = g0s[off];
      if constexpr (END) {  // the stage end's arrays at the slab of res
        const size_t at = base_ky + off;
        stage_end_store(add_arg, add, k_end, at, res,
                        make_float2(rk_arith::nl_add_onto_zero(add, b.x, value.x),
                                    rk_arith::nl_add_onto_zero(add, b.y, value.y)), b);
      } else {
        rs[off] = make_float2(rk_arith::nl_add_onto_zero(add, b.x, value.x),
                              rk_arith::nl_add_onto_zero(add, b.y, value.y));
      }
    };
#pragma unroll 1
    for (int iakx = t; iakx < nakx; iakx += T) {
      const int kxi = compact_kx_to_fft_kx(iakx, NX, nakx);
      const bool evolved = !(iakx == 0 && ky == 0);
      const float2 z = buf[kxi*KYC + c];
      const int off = naky*iakx;
      if constexpr (STAGE)  // the multiply as the onto_zero store computes it (FMUL, not contracted across the select)
        stage_put(off, evolved ? make_float2(rk_arith::fmul(scale, z.x), rk_arith::fmul(scale, z.y))
                               : make_float2(0.f, 0.f));
      else
        put(rs[off], evolved ? make_float2(scale*z.x, scale*z.y) : make_float2(0.f, 0.f));
    }
  }
}

// A launch grid in 64 bits, checked before it narrows to the launch's unsigned int (check_launch_grid)
struct LaunchGrid64 { std::uint64_t x, y, z; };

// 2D/3D grid for kx_inverse / kx_forward: blockIdx.x = ky chunk (fastest, keeping same-slab chunks adjacent in L2),
// blockIdx.y + blockIdx.z * gridDim.y = slab (avoids runtime 32-bit blockIdx.x / nchunk division).
LaunchGrid64 kx_grid_64(size_t slabs, size_t columns)
{
  static_assert(kGridYZMax * kGridYZMax <= UINT_MAX, "slab index blockIdx.y + blockIdx.z * gridDim.y fits uint32");
  if (slabs <= kGridYZMax) return LaunchGrid64{columns, slabs, 1};
  const size_t gz = (slabs + kGridYZMax - 1)/kGridYZMax;
  const size_t gy = (slabs + gz - 1)/gz;
  return LaunchGrid64{columns, gy, gz};
}

dim3 to_dim3(LaunchGrid64 g)
{
  return dim3(static_cast<unsigned int>(g.x), static_cast<unsigned int>(g.y), static_cast<unsigned int>(g.z));
}

[[noreturn]] void fused_nl_abort(const char* msg)
{
  std::fprintf(stderr, "FusedNL fatal configuration error: %s\n", msg);
  std::fflush(stderr);
  int mpi_initialized = 0;
  int mpi_finalized = 0;
  if (MPI_Initialized(&mpi_initialized) == MPI_SUCCESS && mpi_initialized &&
      MPI_Finalized(&mpi_finalized) == MPI_SUCCESS && !mpi_finalized) {
    int mpi_size = 1;
    if (MPI_Comm_size(MPI_COMM_WORLD, &mpi_size) == MPI_SUCCESS && mpi_size > 1) {
      MPI_Abort(MPI_COMM_WORLD, 1);
    }
  }
  std::abort();
}

struct TileNmOverride {
  enum class Mode { auto_select, off, fixed };
  Mode mode = Mode::auto_select;
  int value = 0;
};

TileNmOverride parse_tile_nm_override(const char* env_val)
{
  if (env_val == nullptr || env_val[0] == '\0' || scratch_ascii_iequals(env_val, "auto")) {
    return TileNmOverride{TileNmOverride::Mode::auto_select, 0};
  }
  if (scratch_ascii_iequals(env_val, "off")) {
    return TileNmOverride{TileNmOverride::Mode::off, 0};
  }
  if (env_val[0] < '0' || env_val[0] > '9') {
    fused_nl_abort("invalid GX_FUSED_NL_TILE_NM (expected auto, off, 0, or an even integer >= 2)");
  }
  errno = 0;
  char* end = nullptr;
  const long long v = std::strtoll(env_val, &end, 10);
  if (errno != 0 || end == env_val || *end != '\0' || v < 0 || v > INT_MAX) {
    fused_nl_abort("invalid GX_FUSED_NL_TILE_NM (expected auto, off, 0, or an even integer >= 2)");
  }
  if (v == 0) return TileNmOverride{TileNmOverride::Mode::off, 0};
  if (v < 2 || (v % 2) != 0) {
    fused_nl_abort("GX_FUSED_NL_TILE_NM must be 0/off, auto, or an even integer >= 2 to preserve 0-ULP FFT pairing");
  }
  return TileNmOverride{TileNmOverride::Mode::fixed, static_cast<int>(v)};
}

int ky_chunk_mb(const FusedNL::Geometry& g)
{
  int mb = 0;
  with_ky_shape(g.ny, g.nl, g.apar, [&](auto s) { mb = decltype(s)::MB; });
  return mb;
}

int rows_g_moments(const FusedNL::Geometry& g, int tile_nm)
{
  if (tile_nm < g.nm) return tile_nm + (g.apar ? 2 : 0);
  const bool ghost_lo = g.apar && g.m_lo > 0;
  const bool ghost_hi = g.apar && g.m_lo + g.nm < g.nm_glob;
  return g.nm + (ghost_lo ? 1 : 0) + (ghost_hi ? 1 : 0);
}

size_t checked_mul_size(size_t a, size_t b, const char* what)
{
  if (a > 0 && b > std::numeric_limits<size_t>::max() / a) fused_nl_abort(what);
  return a * b;
}

size_t checked_add_size(size_t a, size_t b, const char* what)
{
  if (a > std::numeric_limits<size_t>::max() - b) fused_nl_abort(what);
  return a + b;
}

template <class Add>
Add offset_add(Add add, size_t elem_off)
{
  if constexpr (IsStageEnd<Add>::value) {
    if (add.l)  add.l  += elem_off;
    if (add.r1) add.r1 += elem_off;
    if (add.d)  add.d  += elem_off;
  }
  return add;
}

}  // namespace

// kxstar (Grids::kxstar, double) to float, the value ikxstar_kernel multiplies by: one conversion per element (the
// FP64 SASS guard's allowlist names it). Outside the anonymous namespace so the guard sees its plain name.
__global__ void fused_kxstar_to_float(const double* __restrict__ kxstar, float* __restrict__ kx_f, int n)
{
  const int i = blockIdx.x*blockDim.x + threadIdx.x;
  if (i < n) kx_f[i] = static_cast<float>(kxstar[i]);
}

constexpr unsigned int kConvertThreads = 256;

FusedNL::Geometry FusedNL::geometry(const Parameters* pars, const Grids* grids)
{
  Geometry g{};
  g.nx = grids->Nx;  g.ny = grids->Ny;  g.nz = grids->Nz;  g.nl = grids->Nl;  g.nm = grids->Nm;
  g.m_lo = grids->m_lo;  g.nm_glob = grids->Nm_glob;
  g.apar = pars->fapar > 0.;
  g.stale_lower_ghost = stale_lower_ghost(pars->use_NCCL, grids->nprocs_m, grids->Nm_glob, grids->m_ghost);
  g.kx = grids->kx;
  g.ky = grids->ky;
  // GradPerp::dxC2R's factor and phase_mult's phase factors
  if (pars->nonTwist)          g.iKx = grids->iKx;
  else if (grids->phasefac_exb) g.kxstar = grids->kxstar;
  if (pars->nonTwist) { g.phase_ntft = grids->phasefac_ntft;  g.phaseminus_ntft = grids->phasefacminus_ntft; }
  if (pars->ExBshear_phase) { g.phase_exb = grids->phasefac_exb;  g.phaseminus_exb = grids->phasefacminus_exb; }
  return g;
}

bool FusedNL::supported(const Geometry& g)
{
#if defined(__HIPCC__)
  return false;  // today's path until a HIP run validates the team FFTs
#else
  // A_par: ky_fused_em_kernel reads G's moment 0 (and the ghost planes of a split) before its chunk loop
  if (g.apar && (g.nm <= 0 || g.stale_lower_ghost)) return false;
  bool fits = false;
  const bool sizes = with_length(g.nx, [](auto) {})
                     && with_ky_shape(g.ny, g.nl, g.apar, [&](auto s) { fits = decltype(s)::MB > 0; });
  return sizes && fits;
#endif
}

int FusedNL::select_tile_nm(const Geometry& g)
{
  const TileNmOverride ov = parse_tile_nm_override(std::getenv("GX_FUSED_NL_TILE_NM"));
  if (g.nm <= 0) return 0;
  if (ov.mode == TileNmOverride::Mode::off) return g.nm;
  if (ov.mode == TileNmOverride::Mode::fixed) return std::min(ov.value, g.nm);

  // Auto mode: keep standard grids untiled until Hermite-dependent scratch exceeds kTileAutoThresholdBytes.
  const int mb = ky_chunk_mb(g);
  if (mb <= 0 || g.nm <= mb || g.nx <= 0 || g.nz <= 0 || g.nl <= 0) return g.nm;
  const int naky = evolved_ky_count(g.ny);
  if (naky <= 0) return g.nm;
  const bool ghost_lo = g.apar && g.m_lo > 0;
  const bool ghost_hi = g.apar && g.m_lo >= 0 && g.nm_glob > g.m_lo && g.nm < (g.nm_glob - g.m_lo);
  const char* const ov_msg = "FusedNL::select_tile_nm byte count overflow";
  const size_t moment_rows = checked_mul_size(
      checked_mul_size(static_cast<size_t>(naky), static_cast<size_t>(g.nx), ov_msg),
      checked_mul_size(static_cast<size_t>(g.nz), static_cast<size_t>(g.nl), ov_msg), ov_msg);
  auto hermite_scratch_bytes = [&](size_t rows_m, size_t out_m) -> size_t {
    const size_t rows_bytes = scratch_checked_bytes(checked_mul_size(moment_rows, rows_m, ov_msg), sizeof(float4));
    const size_t out_bytes = scratch_checked_bytes(checked_mul_size(moment_rows, out_m, ov_msg), sizeof(float2));
    return checked_add_size(rows_bytes, out_bytes, ov_msg);
  };
  const size_t untiled_rows_m = static_cast<size_t>(g.nm) + (ghost_lo ? 1u : 0u) + (ghost_hi ? 1u : 0u);
  const size_t untiled_bytes = hermite_scratch_bytes(untiled_rows_m, static_cast<size_t>(g.nm));
  if (untiled_bytes <= kTileAutoThresholdBytes) return g.nm;

  auto tiled_bytes = [&](int t) -> size_t {
    const size_t rows_m = static_cast<size_t>(t) + (g.apar ? 2u : 0u);
    return hermite_scratch_bytes(rows_m, static_cast<size_t>(t));
  };

  int chosen = mb;
  for (int cand = mb; cand < g.nm; cand += mb) {
    if (tiled_bytes(cand) <= kTileTargetBytes) chosen = cand;
    else break;
  }
  return (chosen < g.nm && tiled_bytes(chosen) < untiled_bytes) ? chosen : g.nm;
}

struct FusedScratchCounts {
  size_t rows_g;
  size_t mixed_j;
  size_t mixed_g;
  size_t kx_exb;
};

static FusedScratchCounts fused_scratch_counts(const FusedNL::Geometry& g, int tile_nm)
{
  const int nyc = g.ny/2 + 1;
  const int naky = evolved_ky_count(g.ny);
  const size_t slabs_out = element_count(g.nz, g.nl, tile_nm);
  const size_t slabs_j = element_count(g.nz, laguerre_nj(g.nl));
  const size_t slabs_rows_g = element_count(g.nz, g.nl, rows_g_moments(g, tile_nm));
  const size_t naky_nx = element_count(naky, g.nx);
  return FusedScratchCounts{
      naky_nx * slabs_rows_g,
      naky_nx * slabs_j,
      naky_nx * slabs_out,
      g.kxstar ? element_count(g.nx, nyc) : 0,
  };
}

void FusedNL::reserve_scratch(const Geometry& g, PhaseCursor& scratch)
{
  const int tile_nm = select_tile_nm(g);
  const FusedScratchCounts c = fused_scratch_counts(g, tile_nm);
  scratch.reserve<float4>(c.rows_g);
  scratch.reserve<float4>(c.mixed_j);
  scratch.reserve<float2>(c.mixed_g);
  if (g.apar) scratch.reserve<float4>(c.mixed_j);
  if (g.kxstar) scratch.reserve<float>(c.kx_exb);
}

FusedNL::FusedNL(const Geometry& g, cudaStream_t G_stream, cudaStream_t f_stream, int iproc, MPI_Comm comm,
                 PhaseCursor* scratch)
  : g_(g), nyc_(g.ny/2 + 1), naky_(evolved_ky_count(g.ny)), nakx_(evolved_kx_count(g.nx)),
    ghost_lo_(g.apar && g.m_lo > 0), ghost_hi_(g.apar && g.m_lo + g.nm < g.nm_glob),
    tile_nm_(select_tile_nm(g)),
    slabs_g_(element_count(g.nz, g.nl, g.nm)), slabs_j_(element_count(g.nz, laguerre_nj(g.nl))),
    slabs_out_(element_count(g.nz, g.nl, tile_nm_)),
    slabs_rows_g_(element_count(g.nz, g.nl, rows_g_moments(g, tile_nm_))), G_stream_(G_stream),
    f_stream_(f_stream), kx_exb_(nullptr), rows_g_(nullptr), rows_chi_(nullptr), rows_apar_(nullptr), out_(nullptr),
    tw_x_(nullptr), tw_y_(nullptr), scratch_owned_(scratch != nullptr), pending_{}
{
  const size_t columns = chunks_of(naky_);
  check_launch_grid(kx_grid_64(slabs_out_, columns),
                    "FusedNL kx_forward_kernel (nl_fused.cu): G slabs x ky column chunks", iproc, comm);
  check_launch_grid(kx_grid_64(slabs_rows_g_, columns),
                    "FusedNL kx_inverse_kernel (nl_fused.cu): G slabs (with A_par's ghosts) x ky column chunks", iproc,
                    comm);
  check_launch_grid(kx_grid_64(slabs_j_, columns),
                    "FusedNL kx_inverse_kernel (nl_fused.cu): J0 slabs x ky column chunks", iproc, comm);
  check_launch_grid(LaunchGrid64{element_count(g.nx, g.nz), 1, 1}, "FusedNL ky_fused_kernel (nl_fused.cu): (x, z) rows",
                    iproc, comm);
  if (g.kxstar)
    check_launch_grid(LaunchGrid64{blocks_covering(element_count(g.nx, nyc_), kConvertThreads), 1, 1},
                      "FusedNL fused_kxstar_to_float (nl_fused.cu)", iproc, comm);

  const FusedScratchCounts c = fused_scratch_counts(g, tile_nm_);
  rows_g_ = alloc_scratch_or_device<float4>(scratch, c.rows_g);
  rows_chi_ = alloc_scratch_or_device<float4>(scratch, c.mixed_j);
  out_ = alloc_scratch_or_device<float2>(scratch, c.mixed_g);
  if (g.apar) rows_apar_ = alloc_scratch_or_device<float4>(scratch, c.mixed_j);
  if (g.kxstar) kx_exb_ = alloc_scratch_or_device<float>(scratch, c.kx_exb);
  const std::vector<float2> twx = twiddles(g.nx), twy = twiddles(g.ny);
  checkCuda(cudaMalloc(&tw_x_, sizeof(float2)*g.nx));
  checkCuda(cudaMalloc(&tw_y_, sizeof(float2)*g.ny));
  checkCuda(cudaMemcpy(tw_x_, twx.data(), sizeof(float2)*g.nx, cudaMemcpyHostToDevice));
  checkCuda(cudaMemcpy(tw_y_, twy.data(), sizeof(float2)*g.ny, cudaMemcpyHostToDevice));
  checkCuda(cudaEventCreateWithFlags(&kx_exb_ready_, cudaEventDisableTiming));
  checkCuda(cudaEventCreateWithFlags(&j0_rows_done_, cudaEventDisableTiming));
}

FusedNL::~FusedNL()
{
  free_if_unowned(kx_exb_, scratch_owned_);
  free_if_unowned(rows_g_, scratch_owned_);
  free_if_unowned(rows_chi_, scratch_owned_);
  free_if_unowned(rows_apar_, scratch_owned_);
  free_if_unowned(out_, scratch_owned_);
  for (void* p : {(void*) tw_x_, (void*) tw_y_})
    if (p) cudaFree(p);
  cudaEventDestroy(kx_exb_ready_);
  cudaEventDestroy(j0_rows_done_);
}

void FusedNL::rows_of(const cuComplex* f, float4* rows, size_t slabs, cudaStream_t stream)
{
  const KxFactor k{g_.kx, kx_exb_, reinterpret_cast<const float2*>(g_.iKx)};
  const PhaseFold phase{reinterpret_cast<const float2*>(g_.phase_ntft), reinterpret_cast<const float2*>(g_.phase_exb)};
  const float2* fs = reinterpret_cast<const float2*>(f);
  const dim3 blocks = to_dim3(kx_grid_64(slabs, chunks_of(naky_)));
  with_length(g_.nx, [&](auto n) {
    constexpr int NX = decltype(n)::value;
    constexpr unsigned int threads = 2*KYC*TeamCfg<NX>::T;
    const auto launch = [&](auto src, auto phased) {
      kx_inverse_kernel<NX, decltype(src)::value, decltype(phased)::value><<<blocks, threads, 0, stream>>>(
        fs, rows, k, phase, tw_x_, nyc_, naky_, g_.nz, static_cast<unsigned int>(slabs));
    };
    const auto launch_src = [&](auto src) {
      if (phase.ntft || phase.exb) launch(src, std::true_type());
      else                         launch(src, std::false_type());
    };
    if (g_.iKx)         launch_src(std::integral_constant<KxFrom, KxFrom::iKx>());
    else if (g_.kxstar) launch_src(std::integral_constant<KxFrom, KxFrom::kx_exb>());
    else                launch_src(std::integral_constant<KxFrom, KxFrom::kx>());
  });
}

void FusedNL::launch_ky_fused(const float4* rows_g_m0, int tile_len, int m_lo, bool has_lo, bool has_hi, float kxfac,
                              float vt)
{
  const unsigned int rows = static_cast<unsigned int>(element_count(g_.nx, g_.nz));
  with_ky_shape(g_.ny, g_.nl, g_.apar, [&](auto s) {
    using SH = decltype(s);
    if constexpr (SH::MB > 0 && SH::EM) {
      const KyEmArgs a{rows_g_m0, rows_chi_, rows_apar_, out_, g_.ky, tw_y_, g_.nx,
                       g_.nz, tile_len, naky_, m_lo, kxfac, vt, has_lo, has_hi};
      ky_fused_em_kernel<SH><<<rows, SH::THREADS, 0, G_stream_>>>(a);
    } else if constexpr (SH::MB > 0) {
      const KyArgs a{rows_g_m0, rows_chi_, nullptr, out_, nullptr, g_.ky, tw_y_, g_.nx, g_.nz, tile_len, naky_, kxfac};
      ky_fused_kernel<SH><<<rows, SH::THREADS, 0, G_stream_>>>(a);
    }
  });
}

void FusedNL::brackets(const cuComplex* G, const cuComplex* J0chi, const cuComplex* J0apar, float kxfac, float vt,
                       cudaEvent_t ghosts_ready)
{
  // kxstar changes every step (exb.cu, on the default stream: ordered before both streams' work). Issued before the
  // wait for G's ghost exchange below, so that f_stream's J0 transforms, which wait for it, do not wait for the exchange
  if (g_.kxstar) {
    const int n = static_cast<int>(element_count(g_.nx, nyc_));
    const unsigned int blocks = static_cast<unsigned int>(blocks_covering(n, kConvertThreads));
    fused_kxstar_to_float<<<blocks, kConvertThreads, 0, G_stream_>>>(g_.kxstar, kx_exb_, n);
    checkCuda(cudaEventRecord(kx_exb_ready_, G_stream_));
    checkCuda(cudaStreamWaitEvent(f_stream_, kx_exb_ready_, 0));
  }
  if (tile_nm_ < g_.nm) {
    // Tiled mode: run J0 transforms on f_stream_ now; forward_tiled() streams Hermite tiles of G on G_stream_
    // (overlapping tile 0's kx_inverse with f_stream_ before waiting on j0_rows_done_).
    rows_of(J0chi, rows_chi_, slabs_j_, f_stream_);
    if (g_.apar) rows_of(J0apar, rows_apar_, slabs_j_, f_stream_);
    checkCuda(cudaEventRecord(j0_rows_done_, f_stream_));
    pending_ = PendingBrackets{G, kxfac, vt, ghosts_ready, true};
    return;
  }
  // rows_g_ holds G's moments from -1 when its lower ghost is read (moment m at (m + ghost_lo_) moment_rows). The
  // interior moments first, then the wait for the ghost exchange, then the ghost planes: separate launches of the same
  // per-slab kernel over whole moments (Nz Nl slabs each), so every row gets the bits of one launch over all moments
  // (kx_inverse_kernel reads the slab's z as slab % Nz, which a moment offset keeps)
  const size_t moment_g = element_count(nakx_, naky_, g_.nz, g_.nl), moment_rows = element_count(naky_, g_.nx, g_.nz, g_.nl);
  const size_t moment_slabs = element_count(g_.nz, g_.nl);
  float4* const rows_interior = ghost_lo_ ? rows_g_ + moment_rows : rows_g_;
  rows_of(G, rows_interior, slabs_g_, G_stream_);
  if (ghosts_ready) checkCuda(cudaStreamWaitEvent(G_stream_, ghosts_ready, 0));
  if (ghost_lo_) rows_of(G - moment_g, rows_g_, moment_slabs, G_stream_);
  if (ghost_hi_) rows_of(G + g_.nm*moment_g, rows_interior + g_.nm*moment_rows, moment_slabs, G_stream_);
  rows_of(J0chi, rows_chi_, slabs_j_, f_stream_);
  if (g_.apar) rows_of(J0apar, rows_apar_, slabs_j_, f_stream_);
  checkCuda(cudaEventRecord(j0_rows_done_, f_stream_));
  checkCuda(cudaStreamWaitEvent(G_stream_, j0_rows_done_, 0));
  launch_ky_fused(rows_interior, g_.nm, g_.m_lo, ghost_lo_, ghost_hi_, kxfac, vt);
}

template <bool STAGE, class Add>
void FusedNL::launch_kx_forward(const float2* in, cuComplex* res, size_t slabs, R2CStore store, const cuComplex* G0,
                                Add add)
{
  const PhaseFold phase{reinterpret_cast<const float2*>(g_.phaseminus_ntft),
                        reinterpret_cast<const float2*>(g_.phaseminus_exb)};
  const dim3 blocks = to_dim3(kx_grid_64(slabs, chunks_of(naky_)));
  const float scale = 1.f/static_cast<float>(g_.nx*g_.ny);  // mask_and_scale_kernel's __frcp_rn(nx ny): nx ny < 2^24
  const float2* g0 = reinterpret_cast<const float2*>(G0);
  with_length(g_.nx, [&](auto n) {
    constexpr int NX = decltype(n)::value;
    constexpr unsigned int threads = KYC*TeamCfg<NX>::T;
    float2* out = reinterpret_cast<float2*>(res);
    const auto launch = [&](auto phased) {
      kx_forward_kernel<NX, decltype(phased)::value, STAGE, Add><<<blocks, threads, 0, G_stream_>>>(
        in, out, phase, tw_x_, nyc_, naky_, g_.nz, static_cast<unsigned int>(slabs), scale, store, g0, add);
    };
    if (phase.ntft || phase.exb) launch(std::true_type());
    else                         launch(std::false_type());
  });
}

template <bool STAGE, class Add>
void FusedNL::forward_tiled(cuComplex* res, R2CStore store, const cuComplex* G0, Add add)
{
  if (!pending_.valid) {
    fused_nl_abort("tiled FusedNL::to_spectral* called before FusedNL::brackets()");
  }
  const size_t moment_g = element_count(nakx_, naky_, g_.nz, g_.nl);
  const size_t moment_rows = element_count(naky_, g_.nx, g_.nz, g_.nl);
  const size_t moment_slabs = element_count(g_.nz, g_.nl);
  float4* const rows_interior = g_.apar ? rows_g_ + moment_rows : rows_g_;
  bool waited_ghosts = false;

  for (int m0 = 0; m0 < g_.nm; m0 += tile_nm_) {
    const int len = std::min(tile_nm_, g_.nm - m0);
    const bool is_first = (m0 == 0);
    const bool is_last = (m0 + len == g_.nm);
    const bool has_lo = g_.apar && (!is_first || ghost_lo_);
    const bool has_hi = g_.apar && (!is_last || ghost_hi_);

    if (!g_.apar) {
      rows_of(pending_.G + static_cast<size_t>(m0)*moment_g, rows_g_,
              static_cast<size_t>(len)*moment_slabs, G_stream_);
      if (is_first && pending_.ghosts_ready) {
        checkCuda(cudaStreamWaitEvent(G_stream_, pending_.ghosts_ready, 0));
        waited_ghosts = true;
      }
    } else if (is_first) {
      // Tile 0: tile_nm_ < g_.nm so moment len is interior; transform [0, len] in one launch.
      rows_of(pending_.G, rows_interior, static_cast<size_t>(len + 1)*moment_slabs, G_stream_);
      if (ghost_lo_) {
        if (pending_.ghosts_ready) {
          checkCuda(cudaStreamWaitEvent(G_stream_, pending_.ghosts_ready, 0));
          waited_ghosts = true;
        }
        rows_of(pending_.G - moment_g, rows_g_, moment_slabs, G_stream_);
      } else if (!ghost_hi_ && pending_.ghosts_ready) {
        checkCuda(cudaStreamWaitEvent(G_stream_, pending_.ghosts_ready, 0));
        waited_ghosts = true;
      }
    } else {
      // Tile k >= 1 (A_par): carry the two boundary mixed rows (m0 - 1, m0) from the prior tile's slots
      // [tile_nm_, tile_nm_ + 1] into [0, 1]. Because tile_nm_ >= 2, the ranges are disjoint, no kx_inverse
      // work is duplicated, and an in-place res == pending_.G store on tile k - 1 never clobbers halo m0 - 1.
      checkCuda(cudaMemcpyAsync(rows_g_, rows_g_ + static_cast<size_t>(tile_nm_)*moment_rows,
                                2*moment_rows*sizeof(float4), cudaMemcpyDeviceToDevice, G_stream_));
      const int interior_rem = (len - 1) + (is_last ? 0 : 1);
      if (interior_rem > 0) {
        rows_of(pending_.G + static_cast<size_t>(m0 + 1)*moment_g, rows_g_ + 2*moment_rows,
                static_cast<size_t>(interior_rem)*moment_slabs, G_stream_);
      }
      if (is_last && ghost_hi_) {
        if (pending_.ghosts_ready && !waited_ghosts) {
          checkCuda(cudaStreamWaitEvent(G_stream_, pending_.ghosts_ready, 0));
          waited_ghosts = true;
        }
        rows_of(pending_.G + static_cast<size_t>(g_.nm)*moment_g,
                rows_g_ + static_cast<size_t>(len + 1)*moment_rows, moment_slabs, G_stream_);
      }
    }

    if (is_first) {
      checkCuda(cudaStreamWaitEvent(G_stream_, j0_rows_done_, 0));
    }

    launch_ky_fused(rows_interior, len, g_.m_lo + m0, has_lo, has_hi, pending_.kxfac, pending_.vt);

    const size_t elem_off = static_cast<size_t>(m0)*moment_g;
    const cuComplex* const g0_tile = G0 ? G0 + elem_off : nullptr;
    launch_kx_forward<STAGE>(out_, res + elem_off, static_cast<size_t>(len)*moment_slabs, store,
                             g0_tile, offset_add(add, elem_off));
  }
}

template <bool STAGE, class Add>
void FusedNL::forward(cuComplex* res, R2CStore store, const cuComplex* G0, Add add)
{
  if (tile_nm_ < g_.nm) {
    forward_tiled<STAGE>(res, store, G0, add);
    return;
  }
  launch_kx_forward<STAGE>(out_, res, slabs_g_, store, G0, add);
}

void FusedNL::to_spectral(cuComplex* res, R2CStore store)
{
  forward<false>(res, store, nullptr, rk_arith::Scaled2{});
}

void FusedNL::to_spectral_add(const cuComplex* G0, StepArg<rk_arith::Scaled2> add, cuComplex* Gnew)
{
  if (add.on_device()) forward<true>(Gnew, R2CStore::onto_zero, G0, add.at);
  else                 forward<true>(Gnew, R2CStore::onto_zero, G0, add.value);
}

void FusedNL::to_spectral_stage_end(const cuComplex* G0, const StepArgSet<rk_arith::Scaled2, 2>& add_k,
                                    const StageEnd& end)
{
  const float2* l = reinterpret_cast<const float2*>(end.L);
  float2* r1 = reinterpret_cast<float2*>(end.R1);
  const float2* d = reinterpret_cast<const float2*>(end.D);
  const auto launch = [&](auto add, auto k) {
    using Coef = decltype(add);
    using Kind = StageEnd::Kind;
    switch (end.kind) {
      case Kind::rebuild:
        forward<true>(end.out, R2CStore::onto_zero, G0, StageEndArg<Kind::rebuild, Coef>{add, k, l, r1, d});
        break;
      case Kind::add:
        forward<true>(end.out, R2CStore::onto_zero, G0, StageEndArg<Kind::add, Coef>{add, k, l, r1, d});
        break;
      case Kind::final:
        forward<true>(end.out, R2CStore::onto_zero, G0, StageEndArg<Kind::final, Coef>{add, k, l, r1, d});
        break;
    }
  };
  if (add_k.on_device()) launch(add_k.at(0), add_k.at(1));
  else                   launch(add_k.value(0), add_k.value(1));
}
