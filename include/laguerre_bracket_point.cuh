#pragma once
#include "gpu_defs.h"

// The Laguerre bracket of one point and one local Hermite m: the arithmetic of laguerre_bracket (device_funcs.h),
// shared by its register kernel laguerre_bracket_reg (device_funcs.cu) and by the fused nonlinear path (nl_fused.cu),
// so the two paths give the same bits from the same inputs. Every product and sum is an explicit round-to-nearest
// intrinsic, so the order of the arithmetic is fixed by the source (no compiler contraction).

constexpr int LAG_BRACKET_NL_REG = 16;                            // largest Nl of the register kernels
constexpr int LAG_BRACKET_NJ_REG = (3*LAG_BRACKET_NL_REG - 1)/2;  // its Nj

// Quadrature matrices in LaguerreTransform's layout, toGrid[l + Nl*j], toSpectral[j + Nj*l] (Nl <= LAG_BRACKET_NL_REG;
// defined in device_funcs.cu, set by setdev_laguerre_bracket)
extern __constant__ float c_lag_toGrid[LAG_BRACKET_NL_REG*LAG_BRACKET_NJ_REG];
extern __constant__ float c_lag_toSpectral[LAG_BRACKET_NL_REG*LAG_BRACKET_NJ_REG];

__device__ __forceinline__ float lag_bracket_point(float vx, float vy, float dJ0_dx, float dJ0_dy, float kxfac)
{
  return __fmul_rn(__fmaf_rn(vx, dJ0_dy, -__fmul_rn(vy, dJ0_dx)), kxfac);
}

// {vx_j, vy_j}: the gradients ax[l], ay[l] of g on the l grid at j-grid point j, sum_l toGrid[l + NL j] a[l] ascending
template <int NL>
__device__ __forceinline__ float2 lag_grad_to_grid(const float (&ax)[NL], const float (&ay)[NL], int j)
{
  float vx = __fmul_rn(c_lag_toGrid[NL*j], ax[0]);
  float vy = __fmul_rn(c_lag_toGrid[NL*j], ay[0]);
#pragma unroll
  for (int l = 1; l < NL; l++) {
    vx = __fmaf_rn(c_lag_toGrid[l + NL*j], ax[l], vx);
    vy = __fmaf_rn(c_lag_toGrid[l + NL*j], ay[l], vy);
  }
  return make_float2(vx, vy);
}

// Term j of the toSpectral sums out_l = sum_j toSpectral[j + NJ l] b_j, ascending j: j == 0 starts each sum
template <int NL, int NJ>
__device__ __forceinline__ void lag_to_spectral_add(int j, float b, float (&out)[NL])
{
#pragma unroll
  for (int l = 0; l < NL; l++)
    out[l] = j == 0 ? __fmul_rn(c_lag_toSpectral[NJ*l], b) : __fmaf_rn(c_lag_toSpectral[j + NJ*l], b, out[l]);
}

// ax[l], ay[l]: d/dx and d/dy of g_l at the point; phi(j), apar(j): {d/dx, d/dy} of J0 phi (J0 A_par) at j-grid point j
// as a float2, read where used (any storage). out_phi[l] <- {g, J0 phi}_l and, with EM, out_apar[l] <- {g, J0 A_par}_l:
//   vx_j = sum_l toGrid[l + NL j] ax[l] (vy_j from ay), b_j = kxfac (vx_j dJ0_dy_j - vy_j dJ0_dx_j),
//   out_l = sum_j toSpectral[j + NJ l] b_j, both sums in ascending order.
template <int NL, int NJ, bool EM, class J0Phi, class J0Apar>
__device__ __forceinline__ void lag_bracket_moment(const float (&ax)[NL], const float (&ay)[NL], const J0Phi& phi,
                                                   const J0Apar& apar, float kxfac, float (&out_phi)[NL],
                                                   float (&out_apar)[EM ? NL : 1])
{
#pragma unroll
  for (int j = 0; j < NJ; j++) {
    const float2 v = lag_grad_to_grid<NL>(ax, ay, j);
    const float2 dphi = phi(j);
    lag_to_spectral_add<NL, NJ>(j, lag_bracket_point(v.x, v.y, dphi.x, dphi.y, kxfac), out_phi);
    if constexpr (EM) {
      const float2 dapar = apar(j);
      lag_to_spectral_add<NL, NJ>(j, lag_bracket_point(v.x, v.y, dapar.x, dapar.y, kxfac), out_apar);
    }
  }
}

// ---- The electromagnetic nonlinear term with the A_par flutter, formed on the j grid (FusedNL, ALG-SPACE-02):
//   NL_m = b_phi(m) + c_m b_apar(m - 1) + c_{m+1} b_apar(m + 1),   c_k = -(vt sqrt(global Hermite index of k)),
// b_phi(m), b_apar(m) the j-grid brackets {g_m, J0 phi}, {g_m, J0 A_par} (b_j above), then one toSpectral. A thread
// walks m upwards at one point, carrying per j the window pend_j = b_phi_j(m) + c_m b_apar_j(m - 1) and
// acur_j = b_apar_j(m).

// The window's step to moment m + 1 at one point: ax, ay are the gradients of g_{m+1}, c = c_{m+1}. With FINAL,
// out_l <- sum_j toSpectral[j + NJ l] fma(c, b_apar_j(m + 1), pend_j), NL_m on the l grid (out is not touched
// otherwise). Then pend_j <- fma(c, acur_j, b_phi_j(m + 1)) and acur_j <- b_apar_j(m + 1). Per j in ascending order.
template <int NL, int NJ, bool FINAL, class J0Phi, class J0Apar>
__device__ __forceinline__ void lag_flutter_step(const float (&ax)[NL], const float (&ay)[NL], const J0Phi& phi,
                                                 const J0Apar& apar, float kxfac, float c, float (&pend)[NJ],
                                                 float (&acur)[NJ], float (&out)[NL])
{
#pragma unroll
  for (int j = 0; j < NJ; j++) {
    const float2 v = lag_grad_to_grid<NL>(ax, ay, j);
    const float2 dphi = phi(j), dapar = apar(j);
    const float b_phi = lag_bracket_point(v.x, v.y, dphi.x, dphi.y, kxfac);
    const float b_apar = lag_bracket_point(v.x, v.y, dapar.x, dapar.y, kxfac);
    if constexpr (FINAL) lag_to_spectral_add<NL, NJ>(j, __fmaf_rn(c, b_apar, pend[j]), out);
    pend[j] = __fmaf_rn(c, acur[j], b_phi);
    acur[j] = b_apar;
  }
}

// The window's start below moment 0 at one point: acur_j <- b_apar_j of the gradients ax, ay (of g_{-1}, a ghost)
template <int NL, int NJ, class J0Apar>
__device__ __forceinline__ void lag_flutter_ghost_below(const float (&ax)[NL], const float (&ay)[NL],
                                                        const J0Apar& apar, float kxfac, float (&acur)[NJ])
{
#pragma unroll
  for (int j = 0; j < NJ; j++) {
    const float2 v = lag_grad_to_grid<NL>(ax, ay, j);
    const float2 dapar = apar(j);
    acur[j] = lag_bracket_point(v.x, v.y, dapar.x, dapar.y, kxfac);
  }
}

// The window's last moment with no moment above it (b_apar(m + 1) = 0): out_l <- sum_j toSpectral[j + NJ l] pend_j,
// the bits of lag_flutter_step's FINAL sum with b_apar_j(m + 1) = 0 (fma(c, 0, p) = p for c < 0, signed zeros included)
template <int NL, int NJ>
__device__ __forceinline__ void lag_flutter_last(const float (&pend)[NJ], float (&out)[NL])
{
#pragma unroll
  for (int j = 0; j < NJ; j++) lag_to_spectral_add<NL, NJ>(j, pend[j], out);
}
