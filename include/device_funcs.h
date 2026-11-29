#pragma once
#include <stdio.h>
#include <cmath>
#include "gpu_defs.h"
#include "species.h"
#include "rk_stage_arith.h"

// How the perpendicular R2C (GradPerp::R2C) stores its masked, scaled transform t into res:
//   assign:     res = t
//   accumulate: res = res + t
//   onto_zero:  res = (+0) + t, the bits accumulate stores into a +0-filled res, without reading res or needing it
//               zeroed first. Not assign: an exact -0 term stores +0; FTZ flushes a negative subnormal result to -0, as accumulate does.
enum class R2CStore { assign, accumulate, onto_zero };

#define idXYZ unsigned int idy = get_id1(); unsigned int idx = get_id2(); unsigned int idz = get_id3();


__device__ unsigned int get_id1(void);
__device__ unsigned int get_id2(void);
__device__ unsigned int get_id3(void);
__device__ unsigned int get_idxyz(unsigned int idx, unsigned int idy, unsigned int idz);

__host__ __device__ double inv_factorial(int m);
__device__ float Jflr(int l, float b, bool enforce_JL_0=false);
__device__ float JflrA(int l, float b);
__device__ float JflrB(int l, float b, bool enforce_JL_0=false);
__device__ float Jfac(int l, float b);

// JflrB(l) = J_l + J_{l-1} and JflrA(l) = l J_{l-1} + 2l J_l + (l+1) J_{l+1}: the one definition of both, for
// JflrB/JflrA (arguments Jflr(l+d, b)) and JflrWindow (stored values). Macros, not functions: with the Jflr calls as
// arguments they expand to JflrB's and JflrA's former inline expressions, so every caller compiles to the same PTX
// (a function boundary changes the inlining of the three Jflr calls and the PTX of ~20 kernels on sm_120).
#define JFLR_B(J, Jm1) ((J) + (Jm1))
#define JFLR_A(l, Jm1, J, Jp1) ((l)*(Jm1) + 2*(l)*(J) + ((l)+1)*(Jp1))

// Jflr(k, b) for k = l-2 .. l+1 (0 for k < 0) from one walk of Jflr's recurrence, for a kernel that uses several
// neighbouring J per l row: rhs_linear and h_moment (jflr_window), conservation_terms (for_each_jflr_window,
// device_funcs.cu). The members are bitwise Jflr's values; JB*, JA are JflrB/JflrA over them and may round differently
// from JflrB/JflrA calls, as the compiler contracts their sums in the caller's context (rhs_linear's do, KER-07; for
// h_moment and conservation_terms the contraction of every site was checked equal to the base's in SASS, KER-07b).
struct JflrWindow {
  int l;                                                              // >= 0
  float Jm2, Jm1, J, Jp1;                                             // J_{l-2}, J_{l-1}, J_l, J_{l+1}
  __device__ float JBm1() const { return JFLR_B(Jm1, Jm2); }         // JflrB(l-1)
  __device__ float JB() const { return JFLR_B(J, Jm1); }              // JflrB(l)
  __device__ float JBp1() const { return JFLR_B(Jp1, J); }            // JflrB(l+1)
  __device__ float JA() const { return JFLR_A(l, Jm1, J, Jp1); }      // JflrA(l)
};
__device__ JflrWindow jflr_window(int l, float b); // l >= 0

__host__ __device__ float g0(float b);
__host__ __device__ float one_minus_g0(float b);
__host__ __device__ float g1(float b);
__host__ __device__ float sgam0 (float b);

// [[nodiscard]]: a complex expression whose value is dropped (e.g. a term cut off by a stray ";") is a build
// error on CUDA builds (Makefile: -Werror=unused-result, nvcc --diag-error=2809) instead of code the optimizer
// silently deletes (audit 2026-10-20, section 3.4); HIP builds keep -Wno-unused-result and do not diagnose it.
[[nodiscard]] __host__ __device__ bool operator>(cuComplex f, cuComplex g);
[[nodiscard]] __host__ __device__ bool operator<(cuComplex f, cuComplex g);

[[nodiscard]] __host__ __device__ cuComplex operator+(cuComplex f, cuComplex g);
[[nodiscard]] __host__ __device__ cuComplex operator+(cuComplex g, float f);
[[nodiscard]] __host__ __device__ cuComplex operator+(float f, cuComplex g);
[[nodiscard]] __host__ __device__ cuComplex operator-(cuComplex f, cuComplex g);
[[nodiscard]] __host__ __device__ cuComplex operator-(cuComplex f);

[[nodiscard]] __host__ __device__ cuComplex operator*(float scaler, cuComplex f) ;
[[nodiscard]] __host__ __device__ cuComplex operator*(cuComplex f, float scaler);
[[nodiscard]] __host__ __device__ cuComplex operator*(double scaler, cuComplex f);
[[nodiscard]] __host__ __device__ cuComplex operator*(cuComplex f, double scaler);
[[nodiscard]] __host__ __device__ cuComplex operator*(int scaler, cuComplex f);
[[nodiscard]] __host__ __device__ cuComplex operator*(cuComplex f, int scaler);
[[nodiscard]] __host__ __device__ cuDoubleComplex operator*(float scaler, cuDoubleComplex f);
[[nodiscard]] __host__ __device__ cuDoubleComplex operator*(cuDoubleComplex f, float scaler);
[[nodiscard]] __host__ __device__ cuDoubleComplex operator*(double scaler, cuDoubleComplex f);
[[nodiscard]] __host__ __device__ cuDoubleComplex operator*(cuDoubleComplex f, double scaler);
[[nodiscard]] __host__ __device__ cuDoubleComplex operator*(int scaler, cuDoubleComplex f);
[[nodiscard]] __host__ __device__ cuDoubleComplex operator*(cuDoubleComplex f, int scaler);
#ifndef __HIPCC__
[[nodiscard]] __host__ __device__ cuComplex operator*(cuComplex f, cuComplex g);
[[nodiscard]] __host__ __device__ cuDoubleComplex operator*(cuDoubleComplex f, cuDoubleComplex g);
#endif

[[nodiscard]] __host__ __device__ cuComplex operator/(cuComplex f, float scaler);
[[nodiscard]] __host__ __device__ cuComplex operator/(cuComplex f, double scaler);
[[nodiscard]] __host__ __device__ cuComplex operator/(cuComplex f, int scaler);
[[nodiscard]] __host__ __device__ cuDoubleComplex operator/(cuDoubleComplex f, float scaler);
[[nodiscard]] __host__ __device__ cuDoubleComplex operator/(cuDoubleComplex f, double scaler);
[[nodiscard]] __host__ __device__ cuDoubleComplex operator/(cuDoubleComplex f, int scaler);
#ifndef __HIPCC__
[[nodiscard]] __host__ __device__ cuComplex operator/(cuComplex f, cuComplex g) ;
[[nodiscard]] __host__ __device__ cuDoubleComplex operator/(cuDoubleComplex f, cuDoubleComplex g) ;
#endif

__global__ void maskG(cuComplex* g);

void setdev_constants(int Nx, int Ny, int Nyc, int Nz, int Nspecies, int Nm, int Nl, int Nj, int Zp,
		      int is_lo_in, int is_up_in, int m_lo_in, int m_up_in, int m_ghost_in, int Nm_glob);


__global__ void abs(float *f, int N);

__global__ void add_scaled_singlemom_kernel(float* res,
					    float c1, const float* m1,
					    float c2, const float* m2);

__global__ void add_scaled_kernel(cuComplex* res,
				  float c1, const cuComplex* m1,
				  float c2, const cuComplex* m2);

__global__ void add_scaled_kernel(cuComplex* res,
				  float c1, const cuComplex* m1,
				  float c2, const cuComplex* m2,
				  float c3, const cuComplex* m3);

// The 2- and 3-term forms with their coefficients in device memory (a time step whose dt kernel stored them, StepDt):
// the same computation on the values read there
__global__ void add_scaled_kernel(cuComplex* res, const rk_arith::Scaled2* c, const cuComplex* m1, const cuComplex* m2);
__global__ void add_scaled_kernel(cuComplex* res, const rk_arith::Scaled3* c, const cuComplex* m1, const cuComplex* m2,
                                  const cuComplex* m3);

__global__ void add_scaled_kernel(cuComplex* res, 
				  float c1, const cuComplex* m1,
				  float c2, const cuComplex* m2,
				  float c3, const cuComplex* m3,
				  float c4, const cuComplex* m4);

__global__ void add_scaled_kernel(cuComplex* res,
				  float c1, const cuComplex* m1,
				  float c2, const cuComplex* m2,
				  float c3, const cuComplex* m3,
				  float c4, const cuComplex* m4,
				  float c5, const cuComplex* m5);

// A kernel coefficient given by value or by its address in device memory (StepArg's two forms, step_arg.h): its
// value, read once by each thread that calls this
template <class T>
__device__ __forceinline__ T coef_value(T v) { return v; }
template <class T>
__device__ __forceinline__ T coef_value(const T* at) { return *at; }

// RK stage ends fused with the vector operations that follow them (rk_stage_arith.h; MomentsG's methods of the same
// names launch them on add_scaled_kernel's grid and elements). COPY: the stage state X is the base's copy
// add.c1*G + add.c2*(+0) of g; otherwise X = gnew, read before it is overwritten.
//   stage_rebuild_kernel:     gnew = add(X, l); r = rebuild(gnew, g)            (r may alias l)
//   stage_rebuild_acc_kernel: gnew = add(X, l); a = acc(a, rebuild(gnew, g))
//   stage_final_kernel:       out = fin(add(x, l), d)                          (out may alias x or d)
//   final_through_zero_kernel: g = add(ax3(sum, g, grhs, c3, +0), l)
template <bool COPY>
__global__ void stage_rebuild_kernel(cuComplex* gnew, const cuComplex* g, const cuComplex* l, cuComplex* r,
                                     rk_arith::Scaled2 add, rk_arith::Scaled2 rebuild);
template <bool COPY>
__global__ void stage_rebuild_acc_kernel(cuComplex* gnew, const cuComplex* g, const cuComplex* l, cuComplex* a,
                                         rk_arith::Scaled2 add, rk_arith::Scaled2 rebuild, rk_arith::Scaled2 acc);
__global__ void stage_final_kernel(cuComplex* out, const cuComplex* x, const cuComplex* l, const cuComplex* d,
                                   rk_arith::Scaled2 add, rk_arith::Scaled2 fin);
__global__ void final_through_zero_kernel(cuComplex* g, const cuComplex* grhs, const cuComplex* l,
                                          rk_arith::Scaled2 sum, float c3, rk_arith::Scaled2 add);
// The stage ends with their coefficients in device memory (StepDt), as add_scaled_kernel's pointer forms
template <bool COPY>
__global__ void stage_rebuild_kernel(cuComplex* gnew, const cuComplex* g, const cuComplex* l, cuComplex* r,
                                     const rk_arith::Scaled2* add, const rk_arith::Scaled2* rebuild);
template <bool COPY>
__global__ void stage_rebuild_acc_kernel(cuComplex* gnew, const cuComplex* g, const cuComplex* l, cuComplex* a,
                                         const rk_arith::Scaled2* add, const rk_arith::Scaled2* rebuild,
                                         const rk_arith::Scaled2* acc);
__global__ void stage_final_kernel(cuComplex* out, const cuComplex* x, const cuComplex* l, const cuComplex* d,
                                   const rk_arith::Scaled2* add, const rk_arith::Scaled2* fin);

__global__ void setval(float* f, float val, int N);
__global__ void setval(double* f, double val, int N);
__global__ void setval(cuComplex* f, cuComplex val, int N);
  
__global__ void scale_kernel(cuComplex* res, float s);
__global__ void scale_kernel(cuComplex* res, cuComplex s);
__global__ void scale_singlemom_kernel(cuComplex* res, cuComplex* m, cuComplex s);
__global__ void scale_singlemom_kernel(cuComplex* res, cuComplex* m, float scalar);

__global__ void add_scaled_singlemom_kernel(cuComplex* res,
					    float c1, const cuComplex* m1,
					    float c2, const cuComplex* m2);
__global__ void add_scaled_singlemom_kernel(cuComplex* res, 
					    float c1, const cuComplex* m1,
					    float c2, const cuComplex* m2,
					    float c3, const cuComplex* m3);
__global__ void add_scaled_singlemom_kernel(cuComplex* res,
					    cuComplex c1, cuComplex* m1,
					    cuComplex c2, cuComplex* m2);

__global__ void reality_kernel(cuComplex* g, int N);

__device__ int get_ikx(int idx);
__device__ int get_idx(int ikx);
__device__ bool unmasked(int idx, int idy);
__device__ bool   masked(int idx, int idy);

		     
__global__ void growthRates(const cuComplex *phi, const cuComplex *phiOld, const float inv_dt, cuComplex *omega);

__global__ void J0fToGrid(cuComplex* J0f, const cuComplex* f, const float* kperp2,
			    const float* muB, const float rho2_s, const float fac);

__global__ void J0phiAndBparToGrid(cuComplex* J0phiB, const cuComplex* phi, const cuComplex* bpar, const float* kperp2,
			    const float* muB, const float rho2_s, const float tz, const float fphi, const float fbpar);

__global__ void iKx_mult_ntft(cuComplex* res, const cuComplex* f, const cuComplex* iKx, int nslabs);
__global__ void iKxJ0ftoGrid(cuComplex* iKxf, const cuComplex* f, const cuComplex* iKx, bool exb_flag, bool normalise,
                             bool project);
__global__ void iKxgtoGrid(cuComplex* iKxg, const cuComplex* g, const cuComplex* iKx, bool exb_flag, bool normalise,
                           bool project);
__global__ void iKxgsingletoGrid(cuComplex* iKxg_single, const cuComplex* g_single, const cuComplex* iKx,
                                 bool exb_flag, bool normalise, bool project);
__global__ void iKxphitoGrid(cuComplex* iKxphi, const cuComplex* phi, const cuComplex* iKx,
                             bool exb_flag, bool normalise, bool project);

__global__ void bracket(float* __restrict__ g_res,
			const float* __restrict__ dg_dx, const float* __restrict__ dJ0phi_dy,
			const float* __restrict__ dg_dy, const float* __restrict__ dJ0Phi_dx, float kxfac);

// The Laguerre bracket of the gyrokinetic nonlinear term, in place on the real-space l grid. For every point and
// local Hermite m, with vx_j = sum_l toGrid[l + Nl j] g_dx_l and vy_j likewise from g_dy (sums over ascending l, j):
//   g_dx_l <- sum_j toSpectral[j + Nj l] kxfac (vx_j dJ0phi_dy_j - vy_j dJ0phi_dx_j)    ({g, J0 phi})
//   g_dy_l <- the same with J0 Apar, when dJ0apar_dx != nullptr                         ({g, J0 Apar})
// This is LaguerreTransform's toGrid, bracket and toSpectral without the j-grid arrays; the arithmetic is fixed
// (explicit fma), so every Nl gives the same bits on either kernel. setdev_laguerre_bracket once, before any call.
void setdev_laguerre_bracket(const float* toGrid, const float* toSpectral, int Nl, int Nj);
void laguerre_bracket(float* g_dx, float* g_dy, const float* dJ0phi_dx, const float* dJ0phi_dy,
		      const float* dJ0apar_dx, const float* dJ0apar_dy, const float* toGrid, const float* toSpectral,
		      float kxfac, int Nl, int Nj, int Nxyz, int Nm, cudaStream_t stream);
// laguerre_bracket's kernel for Nl > 16 (any Nl): block (WARPSIZE), grid (ceil(Nxyz/WARPSIZE), Nm), dynamic shared
// memory laguerre_bracket_smem_bytes(Nj, em).
__global__ void laguerre_bracket_smem(float* g_dx, float* g_dy,
				      const float* __restrict__ dJ0phi_dx, const float* __restrict__ dJ0phi_dy,
				      const float* __restrict__ dJ0apar_dx, const float* __restrict__ dJ0apar_dy,
				      const float* __restrict__ toGrid, const float* __restrict__ toSpectral, float kxfac);
size_t laguerre_bracket_smem_bytes(int Nj, bool em);


__global__ void nl_flutter(cuComplex* __restrict__ rhs, const cuComplex* __restrict__ NL, const float vt_);

__global__ void castDoubleToFloat (const cuDoubleComplex *array_d, cuComplex *array_f, int size);

__global__ void beer_toroidal_closures(const cuComplex* g, cuComplex* gRhs,
				       const float* omegad, const cuComplex* nu, const float tz);

__global__ void smith_perp_toroidal_closures(const cuComplex* g, cuComplex* gRhs,
					     const float* omegad, const cuComplex* Aclos, int q, const float tz);

__global__ void stirring_kernel(const cuComplex force, cuComplex *moments, int forcing_index);
__global__ void kz_stirring_kernel(const cuComplex force, cuComplex *moments, int kx, int ky, int kz);

__global__ void fieldlineaverage(cuComplex *favg, cuComplex *df, const cuComplex *f, const float *volJac);

__global__ void Wg_summand(float *G2, const cuComplex* g, const float* volJac, const float nt);

__global__ void Phi2_summand(float *p2, const cuComplex *phi, const float *volJac);
__global__ void Phi2_zonal_summand(float *p2, const cuComplex *phi, const float *volJac);
  
__global__ void Wphi_summand(float* p2, const cuComplex* phi, const float* volJac, const float* kperp2, float rho2_s);
__global__ void Wphi_summand_krehm(float* p2, const cuComplex* phi, const float* volJac, const float* kx, const float* ky, float rho_i);
__global__ void Wapar_summand(float* p2, const cuComplex* apar, const float* volJac, const float* kperp2, const float* bmag);
__global__ void Wapar_summand_krehm(float* p2, const cuComplex* apar, const cuComplex* apar_ext, const float* volJac, const float* kx, const float* ky, float rho_i);
  
__global__ void heat_flux_summand(float* qflux, const cuComplex* phi, const cuComplex* apar, const cuComplex* bpar, const cuComplex* g, const float* ky, 
				  const float* flxJac, const float *kperp2, float rho2_s, float p_s, float vts, float tzs);

__global__ void heat_flux_ES_summand(float* qflux, const cuComplex* phi, const cuComplex* g, const float* ky, 
				  const float* flxJac, const float *kperp2, float rho2_s, float p_s, float vts);
__global__ void heat_flux_Apar_summand(float* qflux, const cuComplex* apar, const cuComplex* g, const float* ky, 
				  const float* flxJac, const float *kperp2, float rho2_s, float pres, float vts);
__global__ void heat_flux_Bpar_summand(float* qflux, const cuComplex* bpar, const cuComplex* g, const float* ky, 
				  const float* flxJac, const float *kperp2, float rho2_s, float pres, float tzs);

__global__ void particle_flux_summand(float* pflux, const cuComplex* phi, const cuComplex* apar, const cuComplex* bpar, const cuComplex* g, const float* ky, 

				  const float* flxJac, const float *kperp2, float rho2_s, float n_s, float vts, float tzs);

__global__ void particle_flux_ES_summand(float* pflux, const cuComplex* phi, const cuComplex* g, const float* ky, 
				  const float* flxJac, const float *kperp2, float rho2_s, float n_s, float vts, float tzs);
__global__ void particle_flux_Apar_summand(float* pflux, const cuComplex* apar, const cuComplex* g, const float* ky, 
				  const float* flxJac, const float *kperp2, float rho2_s, float n_s, float vts, float tzs);
__global__ void particle_flux_Bpar_summand(float* pflux, const cuComplex* bpar, const cuComplex* g, const float* ky, 
				  const float* flxJac, const float *kperp2, float rho2_s, float n_s, float vts, float tzs);

__global__ void init_ftwist(float* ftwist, const float* gds21, const float* gds22, float shat);
__global__ void init_m0(int* m0, const float x0, const float* ky, const float* ftwist, const float f_right_end);
__global__ void init_deltaKx(float* deltaKx, const int* m0, const float x0, const float* ky, const float* ftwist);

__global__ void init_kperp2_ntft(float* kperp2, const float* kx, const float* ky, 
				 const float* gds2, const float* gds21, const float* gds22, 
				 const float* ftwist, const float* bmagInv, float shat, const float* deltaKx);
__global__ void init_omegad_ntft(float* omegad, float* cv_d, float* gb_d, const float* kx, const float* ky,
			         const float* cv, const float* gb, const float* cv0, const float* gb0,
				 float shat, const int* m0, const float x0);
__global__ void init_iKx(cuComplex* iKx, const float* kx, const float* deltaKx);
__global__ void init_phasefac_ntft(cuComplex* phasefac, const float* x, const float* deltaKx, bool sign);
__global__ void calc_n_bar(cuComplex* n_bar, cuComplex* g, const cuComplex* phi, const cuComplex* bpar, const float *kperp2, const specie sp);
__global__ void calc_upar_bar(cuComplex* upar_bar, cuComplex* g, const cuComplex* apar, const float *kperp2, const specie sp);
__global__ void calc_uperp_bar(cuComplex* uperp_bar, cuComplex* g, const cuComplex* phi, const cuComplex* bpar, const float *kperp2, const specie sp);
__global__ void calc_T_bar(cuComplex* T_bar, cuComplex* g, const cuComplex* phi, const cuComplex* bpar, const float *kperp2, const specie sp);

__global__ void turbulent_heating_summand(float* heat, const cuComplex* phi, const cuComplex* apar, const cuComplex* bpar, 
                                          const cuComplex* phi_old, const cuComplex* apar_old, const cuComplex* bpar_old, 
                                          const cuComplex* g, const cuComplex* g_old, const float* volJac, const float* kperp2, const specie sp, float dt);

__global__ void init_kperp2(float* kperp2, const float* kx, const float* ky,
			    const float* gds2, const float* gds21, const float* gds22,
			    const float* bmagInv, const float shat);

__global__ void init_omegad(float* omegad, float* cv_d, float* gb_d, const float* kx, const float* ky,
			    const float* cv, const float* gb, const float* cv0, const float* gb0, const float shat);

__global__ void calc_bgrad(float* bgrad, const float* bgrad_temp, const float* bmag, float scale);
__global__ void flag_nonfinite(const cuComplex* __restrict__ f, size_t n, unsigned int* flag);
  
__device__ cuComplex i_kxstar(void *dataIn, size_t offset, void *kxstarData, void *sharedPtr);

__device__ cuComplex i_kx(void *dataIn, size_t offset, void *kxData, void *sharedPtr);
__device__ cuComplex i_ky(void *dataIn, size_t offset, void *kyData, void *sharedPtr);
__device__ void mask_and_scale(void *dataOut, size_t offset, cufftComplex element, void *data, void * sharedPtr);
// Perpendicular pad/pack and spectral derivative/mask kernels (GradPerp): idy and idx on x and y, batch planes in a
// grid-stride loop over [0, batchsize) on z (gridDim.z <= MAX_BLOCK_DIM_YZ).
__global__ void iky_kernel(cuComplex *res, const cuComplex *f, const float *ky, const int batchsize);
__global__ void ikx_kernel(cuComplex *res, const cuComplex *f, const float *kx, const int batchsize);
__global__ void ikxstar_kernel(cuComplex *res, const cuComplex *f, const double *kxstar, const int batchsize);
__global__ void mask_and_scale_kernel(cuComplex *res, const cuComplex *f, const int batchsize, R2CStore store);
__global__ void grad_perp_pad_c2r(cuComplex* __restrict__ tmp, const cuComplex* __restrict__ f, int batchsize);
__global__ void grad_perp_pack_r2c(cuComplex* __restrict__ res, const cuComplex* __restrict__ tmp, int batchsize, R2CStore store);

// The ky = 0 column of the batch padded (nx, nyc) half-spectra in f (GradPerp's tmp) made Hermitian in kx, in place:
// f(kx) <- h = ((Re f(kx) + Re f(-kx))/2, (Im f(kx) - Im f(-kx))/2), f(-kx) <- conj h, so Im = 0 at kx = 0 and, for
// even nx, at nx/2. ky > 0 is untouched. A Hermitian column keeps its values; only signs of zero may change, in Re and
// Im, and a second pass changes no bit. One thread per (batch, pair {kx, -kx}), ky0_project_threads per block (FS-51R).
constexpr unsigned int ky0_project_threads = 256;
__global__ void ky0_hermitian_project(cuComplex* f, size_t batch);

extern __device__ cufftCallbackLoadC i_kxstar_callbackPtr;
extern __device__ cufftCallbackLoadC i_kx_callbackPtr;
extern __device__ cufftCallbackLoadC i_ky_callbackPtr;
//extern __device__ cufftCallbackLoadC phasefac_exb_callbackPtr;
//extern __device__ cufftCallbackLoadC phasefacminus_exb_callbackPtr;
extern __device__ cufftCallbackStoreC mask_and_scale_callbackPtr;
extern __device__ cufftCallbackStoreC scale_ky_callbackPtr;
  
__device__ void    zfts(void *dataOut, size_t offset, cufftComplex element, void *data,   void *sharedPtr);
__device__ void    i_kz(void *dataOut, size_t offset, cufftComplex element, void *kzData, void *sharedPtr);
__device__ void    mkz2(void *dataOut, size_t offset, cufftComplex element, void *kzData, void *sharedPtr);
__device__ void  abs_kz(void *dataOut, size_t offset, cufftComplex element, void *kzData, void *sharedPtr);
__device__ void i_kz_1d(void *dataOut, size_t offset, cufftComplex element, void *kzData, void *sharedPtr);

extern __device__ cufftCallbackStoreC zfts_callbackPtr;
extern __device__ cufftCallbackStoreC i_kz_callbackPtr;
extern __device__ cufftCallbackStoreC mkz2_callbackPtr;
extern __device__ cufftCallbackStoreC i_kz_1d_callbackPtr;
extern __device__ cufftCallbackStoreC mkz2_1d_callbackPtr;
extern __device__ cufftCallbackStoreC abs_kz_callbackPtr;

__global__ void kInit(float* kx, float* ky, float* kz, int* kzm, float* kzp, const float X0, const float Y0, const int Zp, bool dealias_kz);  

__global__ void rhs_linear_krehm(const cuComplex* g, const cuComplex* phi, const cuComplex* apar, const cuComplex* apar_ext,
			  const float nu_ei, const float rhos, const float de, const float gradpar, cuComplex* rhs);
__global__ void krehm_collisions(const cuComplex* g, const cuComplex* apar, const cuComplex* apar_ext, const float* kx, const float* ky,
			  const float nu_ei, const float rhos, const float de, cuComplex* rhs);
__global__ void phiSolve_krehm (cuComplex *phi, cuComplex *G0, float* kx, float* ky, float rho_i);
__global__ void aparSolve_krehm (cuComplex *apar, cuComplex *G1, float* kx, float* ky, float rho_s, float d_e);
__global__ void equilibrium_current_krehm (cuComplex *G1, float* kx, float* ky, float rho_s, float d_e, cuComplex* apar_ext);


__global__ void real_space_density(cuComplex* nbar, const cuComplex* g, const float *kperp2, const specie sp);
__global__ void real_space_par_current(cuComplex* jbar, const cuComplex* g, const float *kperp2, const specie sp);
__global__ void real_space_perp_current(cuComplex* jbar, const cuComplex* g, const float *kperp2, const float *bmagInv, const specie sp);
// The same ordered moments with a shared FLR recurrence; m=0 must be local. Null current pointers disable their
// moments; a non-null jparbar additionally requires local m=1. All outputs retain their incoming species sum.
__global__ void real_space_field_moments(cuComplex* nbar, cuComplex* jparbar, cuComplex* jperpbar,
                                       const cuComplex* g, const float* kperp2, const float* bmagInv, const specie sp);

__global__ void sum_solverFacs(float* qneutFacPhi, float* qneutFacBpar, float* ampereParFac, float* amperePerpFacPhi, float* amperePerpFacBpar,
                               const float* kperp2, const float* bmag, const float* bmagInv, const specie sp,
			       const float beta, const bool first, const float fapar, const float fbpar, bool long_wavelength_GK);

__global__ void qneut(cuComplex* Phi, const cuComplex* nbar, const float* denom, float fphi);
__global__ void ampere_apar(cuComplex* apar, cuComplex* jbar, float* denom, float fapar);
__global__ void qneut_and_ampere_perp(cuComplex* Phi, cuComplex* Bpar, const cuComplex* SQ, const cuComplex* SA, 
		      const float* QPhi, const float* QB, const float* APhi, const float* AB, const float fphi, const float fbpar);

//__global__ void qneut_fieldlineaveraged(cuComplex *Phi, const cuComplex *nbar, const float *PhiAvgDenom, 
//					const float *kperp2, const float *jacobian,
//					const specie *species, const float ti_ov_te, float *work);

__global__ void qneutAdiab_part1(cuComplex* PhiAvgNum_tmp, const cuComplex* nbar,
				 const float* jacobian, const float* qneutDenom, float tau_fac);

__global__ void qneutAdiab_part2(cuComplex* Phi, const cuComplex* PhiAvgNum_tmp, const cuComplex* nbar,
				 const float* PhiAvgDenom, const float* qneutDenom, float tau_fac, float fphi);

__global__ void calc_phiavgdenom(float* PhiAvgDenom, const float* jacobian,
				 const float* qneutDenom, float tau_fac);

__global__ void add_source(cuComplex* f, const float source);

__global__ void qneutAdiab(cuComplex* Phi, const cuComplex* nbar, const float* qneutDenom, float tau_fac, float fphi);

// One compact (ky, kx, z) grid point of the chains of a GradParallelLinked or GradParallelNTFT, as the compact layout
// sees them (ChainGrid, grad_parallel.h: one record per idxyz = idy + naky (idx + nakx z)). The point's (l, m) moment
// idlm is the word line[stride idlm] of its class array, the word the gathers (linkedCopy, linkedCopyNTFT) write for
// it; line is null where the scatters write nothing: (0, 0) on the linked path, which linkedCopyBackAll's `unmasked`
// skips. damp_nu is the end-damping profile at the point's position in its chain (damp_ends_profile,
// damp_ends_profile_ntft), computed once at construction; 0 where no chain point is.
struct __align__(16) ChainGridPoint {
  const cuComplex* line;
  unsigned int stride;
  float damp_nu;
};

// What chain_grid_tail does to each element v of rhs at the chain points ((ky, kx) unmasked, or (0, 0)), in this order,
// which is the order of the separate passes it replaces (the tail of Linear_GK::rhs):
//   chains (chains_first < nMoms): v = v + scale word (accumulate; linkedAccumulateBackAll's), or v = word (a copy:
//          linkedCopyBackNTFT's), word = line[stride idlm], where line is set and idlm >= chains_first;
//   hyper: v = v - Dfac g at the unmasked points, Dfac = D_hyper ((kx^2 + ky^2)/(kx_max^2 + ky_max^2))^p_hyper
//          (hyperdiff's);
//   damp:  v = v - damp_nu amp H at ky > 0, H = g, plus the field parts at m <= 1 (the end damping of the linked
//          boundary; dampEnds_linked's and dampEnds_linkedNTFT's until B3), amp = damp_ends_amp/dt.
// An element none of them reaches is not read or written.
struct ChainGridTail {
  int chains_first;
  bool accumulate;
  float scale;
  bool hyper;
  const float* kx;
  const float* ky;
  float p_hyper;
  float D_hyper;
  bool damp;
  float amp;
};

// The tail t on rhs (the local moments of a species, nMoms of them) at every chain point of `points` (nakx naky nz
// records), in one pass: (ky, kx) on threads x and y, the (z, l, m) elements in a grid-stride loop over z (launch:
// choose_kxky_stride_shape over Nz nMoms, grid z cut by cut_kxky_stride_grid_z, ChainGrid). g is G()
// of the species and phi, apar, bpar, kperp2 the fields and geometry H reads (read only with t.hyper or t.damp, sp only
// with t.damp).
// tail: a ChainGridTail, or a ChainGridTailAt, whose amp the kernel reads from device memory (a step whose dt is on the
// device: Linear_GK's dt terms)
struct ChainGridTailAt {
  ChainGridTail tail;  // amp unused
  const float* amp;
};
template <class Tail>
__global__ void chain_grid_tail(const ChainGridPoint* __restrict__ points, const Tail tail,
                                const cuComplex* __restrict__ g, const cuComplex* __restrict__ phi,
                                const cuComplex* __restrict__ apar, const cuComplex* __restrict__ bpar,
                                const float* __restrict__ kperp2, const specie sp, int nMoms,
                                cuComplex* __restrict__ rhs);

// Coalesced chain-producer-shape (8 k x min(Nz, 4) z x 8 moments) counterpart of chain_grid_tail:
// bitwise identical per element, hoisting ChainGridPoint, Dfac and damp_nu*amp per (k, z) and coalescing chain reads.
template <class Tail>
__global__ void chain_grid_tail_coalesced(const ChainGridPoint* __restrict__ points, const Tail tail,
                                          const cuComplex* __restrict__ g, const cuComplex* __restrict__ phi,
                                          const cuComplex* __restrict__ apar, const cuComplex* __restrict__ bpar,
                                          const float* __restrict__ kperp2, const specie sp, int nMoms,
                                          cuComplex* __restrict__ rhs);

// damp_nu of the linked chain points with ky > 0 (unmasked): damp_ends_profile at z + nz p_map in a chain of nLinks_map
// links. Launch: ky, kx, z on x, y, z, one thread per point of the z planes [z0, z0 + gridDim.z) (block z 1; points
// with z >= Nz do nothing); damp_ends_nu_linked_launch (grad_parallel.h) covers every z in chunks of at most
// MAX_BLOCK_DIM_YZ planes. Straight-line, as each (z, l, m) iteration of dampEnds_linked was: in a z loop the compiler
// hoists (float) nz nLinks out of the loop and rounds it before the subtraction, where dampEnds_linked fused it (FFMA).
__global__ void damp_ends_nu_linked(ChainGridPoint* points, const int* __restrict__ p_map,
                                    const int* __restrict__ nLinks_map, float widthfrac, unsigned int z0);

// damp_nu of every point of the nChains NTFT chains of nLinks points of one class: damp_ends_profile_ntft at its
// position in its chain. Launch: chain positions on x, chains on y (GradParallelNTFT's per-class launches, grid z 1).
__global__ void damp_ends_nu_ntft(ChainGridPoint* points, int nLinks, int nChains, const int* __restrict__ ikx,
                                  const int* __restrict__ iky, float widthfrac);

// The chains of GradParallelLinked (dz_chains, abs_dz_chains) as the target of a producer that writes them directly
// instead of the grid layout linkedCopy gathers from. They hold the (l, m) moments [first, first + count) of the rank,
// idlm = l + Nl m_local. Element (ky, kx, z, idlm) of compact mode k = idy + naky * iakx in [0, naky * nakx) is
// G_linked[c_map[k]][offset + z + stride (idlm - first)], {offset, stride} =
// chain_line(nz, p_map[k], nLinks_map[k], n_map[k], nChains_map[k]): the word linkedCopy writes for that element.
struct LinkedChainsOut {
  cuComplex* const* G_linked; // device array of the class arrays, each from (l, m) moment `first` on
  const int* p_map;           // device maps of the naky x nakx chain modes (kFill; p_map is its linksL)
  const int* n_map;
  const int* c_map;
  const int* nLinks_map;
  const int* nChains_map;
  int first;
  int count;
};

// The i kz first derivative of one twist-shift class (the data of i_kzLinked, i_kzLinkedNTFT and kz_combine): kz of
// each of the n points of a chain FFT, the same on every chain of the class. Every chain keeps i kz_N at the z Nyquist
// (index n/2 of an even n), as stock GX (3865a537). On a ky = 0 chain that is the continuum streaming of the zonal
// field's cos(k_N z) part into its sin(k_N z) partner, which the grid holds as the anti-Hermitian part of the ky = 0
// plane (gx-notes ab/LATE_QI, FS-51R); GradPerp keeps that part out of its 2-D C2Rs (ky0_hermitian_project).
struct IkzChains {
  const float* kz;       // device, n entries (kzLinked)
  unsigned int n;        // points per chain: nz*nLinks (linked), nLinks (NTFT)
  unsigned int nChains;
};

__global__ void ikzLinked_kernel(cuComplex* __restrict__ G_linked, 
		          const float* __restrict__ kzLinked,
			  const int nLinks, const int nChains, const int nMoms, const float norm);

__global__ void abskzLinked_kernel(cuComplex* __restrict__ G_linked, 
		          const float* __restrict__ kzLinked,
			  const int nLinks, const int nChains, const int nMoms, const float norm);

__global__ void mkz2Linked_kernel(cuComplex* __restrict__ G_linked, 
		          const float* __restrict__ kzLinked,
			  const int nLinks, const int nChains, const int nMoms, const float norm);

__global__ void hyperkzLinked_kernel(cuComplex* __restrict__ G_linked, 
		          const float* __restrict__ kzLinked,
			  const int nLinks, const int nChains, const int nMoms, const float norm, const int p_hyper_z);

__global__ void linkedCopy(const cuComplex* __restrict__ G, cuComplex* __restrict__ G_linked, int nLinks, int nChains,
			   const int* __restrict__ ikx, const int* __restrict__ iky, int nMoms, float scalar=1.0);

__global__ void linkedCopyBackAll(cuComplex* G_linked[],
			       cuComplex* __restrict__ G,
			       const int* __restrict__ p_map,
			       const int* __restrict__ n_map,
			       const int* __restrict__ c_map,
			       const int* __restrict__ nLinks_map,
			       const int* __restrict__ nChains_map,
			       int nMoms);

// linkedCopyBackAll with the end damping folded in (KZ-07, the k_z operator's scatter with KzParallelTerms::damp):
// GRhs = chains - nu amp H at the unmasked points (accumulate: GRhs = (GRhs + chains) - nu amp H), nu the end-damping
// profile of ky > 0 chains (damp_ends_widthfrac), amp = damp_ends_amp/dt and H chain_grid_tail's;
// G and the fields are read only where nu != 0. Launch dG_all, dB_all of GradParallelLinked.
// amp: a float, or a const float* to it in device memory (a step whose dt is on the device: Linear_GK's dt terms)
template <class Amp>
__global__ void scatter_damp_linked(cuComplex* const* G_linked, cuComplex* __restrict__ GRhs, const cuComplex* __restrict__ G,
                                    const cuComplex* __restrict__ phi, const cuComplex* __restrict__ apar,
                                    const cuComplex* __restrict__ bpar, const float* __restrict__ kperp2, const specie sp,
                                    const int* __restrict__ p_map, const int* __restrict__ n_map,
                                    const int* __restrict__ c_map, const int* __restrict__ nLinks_map,
                                    const int* __restrict__ nChains_map, int nMoms, bool accumulate, float widthfrac,
                                    Amp amp);

__global__ void linkedAccumulateBackAll(cuComplex* G_linked[],
			       cuComplex* __restrict__ G,
			       const int* __restrict__ p_map,
			       const int* __restrict__ n_map,
			       const int* __restrict__ c_map,
			       const int* __restrict__ nLinks_map,
			       const int* __restrict__ nChains_map,
			       int nMoms, float scale);

// Coalesced chain-producer-shape (8 k x min(Nz, 4) z x 8 moments) counterparts of linkedCopyBackAll,
// scatter_damp_linked, and linkedAccumulateBackAll: bitwise identical per element with full 32-byte L2 sector
// coalescing along z on G_linked and 64-byte coalescing along k on G/GRhs, hoisting per-(k, z) chain maps and nu.
__global__ void linkedCopyBackAll_coalesced(cuComplex* const* G_linked,
                                            cuComplex* __restrict__ G,
                                            const int* __restrict__ p_map,
                                            const int* __restrict__ n_map,
                                            const int* __restrict__ c_map,
                                            const int* __restrict__ nLinks_map,
                                            const int* __restrict__ nChains_map,
                                            int nMoms);

template <class Amp>
__global__ void scatter_damp_linked_coalesced(cuComplex* const* G_linked, cuComplex* __restrict__ GRhs,
                                              const cuComplex* __restrict__ G, const cuComplex* __restrict__ phi,
                                              const cuComplex* __restrict__ apar, const cuComplex* __restrict__ bpar,
                                              const float* __restrict__ kperp2, const specie sp,
                                              const int* __restrict__ p_map, const int* __restrict__ n_map,
                                              const int* __restrict__ c_map, const int* __restrict__ nLinks_map,
                                              const int* __restrict__ nChains_map, int nMoms, bool accumulate,
                                              float widthfrac, Amp amp);

__global__ void linkedAccumulateBackAll_coalesced(cuComplex* const* G_linked,
                                                  cuComplex* __restrict__ G,
                                                  const int* __restrict__ p_map,
                                                  const int* __restrict__ n_map,
                                                  const int* __restrict__ c_map,
                                                  const int* __restrict__ nLinks_map,
                                                  const int* __restrict__ nChains_map,
                                                  int nMoms, float scale);

__global__ void linkedCopyNTFT(const cuComplex* __restrict__ G, cuComplex* __restrict__ G_linked, int nLinks, int nChains,
			   const int* __restrict__ ikx, const int* __restrict__ iky, int nMoms);

__global__ void linkedCopyBackNTFT(const cuComplex* __restrict__ G_linked, cuComplex* __restrict__ G, int nLinks, int nChains,
			       const int* __restrict__ ikx, const int* __restrict__ iky, int nMoms);

__global__ void linkedAccumulateBackNTFT(const cuComplex* __restrict__ G_linked, cuComplex* __restrict__ G, int nLinks, int nChains,
			       const int* __restrict__ ikx, const int* __restrict__ iky, int nMoms, float scale);

__device__ void   zfts_Linked(void *dataOut, size_t offset, cufftComplex element, void *kzData, void *sharedPtr);
__device__ void zfts_LinkedNTFT(void *dataOut, size_t offset, cufftComplex element, void *kzData, void *sharedPtr);
__device__ void    i_kzLinked(void *dataOut, size_t offset, cufftComplex element, void *data, void *sharedPtr);
__device__ void i_kzLinkedNTFT(void *dataOut, size_t offset, cufftComplex element, void *data, void *sharedPtr);
__device__ void   mkz2_Linked(void *dataOut, size_t offset, cufftComplex element, void *kzData, void *sharedPtr);
__device__ void   mkz2_LinkedNTFT(void *dataOut, size_t offset, cufftComplex element, void *kzData, void *sharedPtr);
__device__ void  abs_kzLinked(void *dataOut, size_t offset, cufftComplex element, void *kzData, void *sharedPtr);
__device__ void  abs_kzLinkedNTFT(void *dataOut, size_t offset, cufftComplex element, void *kzData, void *sharedPtr);
__global__ void init_kzLinked(float* kz, int nLinks, bool dealias);
__global__ void init_kzLinkedNTFT(float* kz, int nLinks, bool dealias);

extern __device__ cufftCallbackStoreC zfts_Linked_callbackPtr;
extern __device__ cufftCallbackStoreC zfts_LinkedNTFT_callbackPtr;
extern __device__ cufftCallbackStoreC i_kzLinked_callbackPtr;
extern __device__ cufftCallbackStoreC i_kzLinkedNTFT_callbackPtr;
extern __device__ cufftCallbackStoreC hyperkzLinked_callbackPtr;
extern __device__ cufftCallbackStoreC hyperkzLinkedNTFT_callbackPtr;
extern __device__ cufftCallbackStoreC mkz2_Linked_callbackPtr;
extern __device__ cufftCallbackStoreC mkz2_LinkedNTFT_callbackPtr;
extern __device__ cufftCallbackStoreC abs_kzLinked_callbackPtr;
extern __device__ cufftCallbackStoreC abs_kzLinkedNTFT_callbackPtr;

__global__ void kz_dealias (cuComplex *G, int *kzm, int LMS);
__global__ void streaming_rhs(const cuComplex* __restrict__ g,
			      const cuComplex* __restrict__ phi,
			      const cuComplex* __restrict__ apar,
			      const cuComplex* __restrict__ bpar,
			      const float* __restrict__ kperp2, 
			      const float gradpar,
			      const specie sp,
			      cuComplex* __restrict__ rhs_par);

__global__ void rhs_linear(const cuComplex* __restrict__ g,
			   const cuComplex* __restrict__ phi,
			   const cuComplex* __restrict__ apar,
			   const cuComplex* __restrict__ bpar,
			   const cuComplex* __restrict__ upar_bar,
			   const cuComplex* __restrict__ uperp_bar,
			   const cuComplex* __restrict__ t_bar,
			   const float* __restrict__ kperp2,
			   const float* __restrict__ cv_d,
			   const float* __restrict__ gb_d,
			   const float* __restrict__ bmag,
			   const float* __restrict__ bgrad,
			   const float* __restrict__ ky,
			   const specie sp,
			   const specie sp_i,
			   const bool has_main_ion,
			   cuComplex* __restrict__ rhs,
			   bool ei_colls,
                           float rhoc,
                           float g_pvg,
                           float RBzeta,
                           float qsf); 

__global__ void rhs_linear_occ4(const cuComplex* __restrict__ g,
                                const cuComplex* __restrict__ phi,
                                const cuComplex* __restrict__ apar,
                                const cuComplex* __restrict__ bpar,
                                const cuComplex* __restrict__ upar_bar,
                                const cuComplex* __restrict__ uperp_bar,
                                const cuComplex* __restrict__ t_bar,
                                const float* __restrict__ kperp2,
                                const float* __restrict__ cv_d,
                                const float* __restrict__ gb_d,
                                const float* __restrict__ bmag,
                                const float* __restrict__ bgrad,
                                const float* __restrict__ ky,
                                const specie sp,
                                const specie sp_i,
                                const bool has_main_ion,
                                cuComplex* __restrict__ rhs,
                                bool ei_colls,
                                float rhoc,
                                float g_pvg,
                                float RBzeta,
                                float qsf);

__global__ void rhs_linear_hyper(const cuComplex* __restrict__ g,
                                 const cuComplex* __restrict__ phi,
                                 const cuComplex* __restrict__ apar,
                                 const cuComplex* __restrict__ bpar,
                                 const cuComplex* __restrict__ upar_bar,
                                 const cuComplex* __restrict__ uperp_bar,
                                 const cuComplex* __restrict__ t_bar,
                                 const float* __restrict__ kperp2,
                                 const float* __restrict__ cv_d,
                                 const float* __restrict__ gb_d,
                                 const float* __restrict__ bmag,
                                 const float* __restrict__ bgrad,
                                 const float* __restrict__ ky,
                                 const specie sp,
                                 const specie sp_i,
                                 const bool has_main_ion,
                                 cuComplex* __restrict__ rhs,
                                 bool ei_colls,
                                 float rhoc,
                                 float g_pvg,
                                 float RBzeta,
                                 float qsf,
                                 const float* __restrict__ kx,
                                 float nu_hyper,
                                 float D_hyper);

__global__ void rhs_linear_occ4_hyper(const cuComplex* __restrict__ g,
                                      const cuComplex* __restrict__ phi,
                                      const cuComplex* __restrict__ apar,
                                      const cuComplex* __restrict__ bpar,
                                      const cuComplex* __restrict__ upar_bar,
                                      const cuComplex* __restrict__ uperp_bar,
                                      const cuComplex* __restrict__ t_bar,
                                      const float* __restrict__ kperp2,
                                      const float* __restrict__ cv_d,
                                      const float* __restrict__ gb_d,
                                      const float* __restrict__ bmag,
                                      const float* __restrict__ bgrad,
                                      const float* __restrict__ ky,
                                      const specie sp,
                                      const specie sp_i,
                                      const bool has_main_ion,
                                      cuComplex* __restrict__ rhs,
                                      bool ei_colls,
                                      float rhoc,
                                      float g_pvg,
                                      float RBzeta,
                                      float qsf,
                                      const float* __restrict__ kx,
                                      float nu_hyper,
                                      float D_hyper);

__global__ void get_s1 (float* s10, float* s11, const float* kx, const float* ky, const cuComplex* df, float w_osc);
__global__ void get_s01 (float* s01, const cuComplex* favg, const float* kx, const float w_osc);
__global__ void HB_hyper (const cuComplex* G, const float* s01, const float* s10, const float* s11,
			  const float* kx, const float* ky, const float D_HB, const int p_HB, cuComplex* RHS);

__global__ void conservation_terms(cuComplex* upar_bar,
				   cuComplex* uperp_bar,
				   cuComplex* t_bar,
				   const cuComplex* g,
				   const cuComplex* phi,
				   const cuComplex* apar,
				   const cuComplex* bpar,
				   const float *kperp2,
				   const specie sp);

// streaming_rhs into GradParallelLinked's chains of every (l, m) moment (out = dz_chains(): first 0, count Nl Nm), for
// a GRhs the caller zeroed: the words linkedCopy gathered from that GRhs after streaming_rhs, i.e. the streaming term
// at the unmasked (ky, kx) and +0 at (0, 0), the one masked mode on a chain. One thread per (chain point, z) on x and
// y, the (l, m) moments in a grid-stride loop on z: chain_producer_launch(Naky Nakx, Nz, Nl Nm) (linked_chains.h).
__global__ void streaming_rhs_linked(const cuComplex* __restrict__ g,
			      const cuComplex* __restrict__ phi,
			      const cuComplex* __restrict__ apar,
			      const cuComplex* __restrict__ bpar,
			      const float* __restrict__ kperp2,
			      const float gradpar,
			      const specie sp,
			      LinkedChainsOut out);

// The k_z operator of GradParallelLinked::parallel_terms (one transform pair per right-hand side for the streaming term
// and the kz hypercollision term). Per class c of chains with n = Nz nLinks[c] points per chain, on the transform of
// H = G + the field parts of m = 0, 1 (h_gather_linked), its combine (kz_combine) writes in place
//   R_m = [ i kz S_m - nu m^p |kz| H_m [hyper, m >= abs_dz_m_min] ] / n,  S_m = -vt (sqrt(m+1) H_{m+1} + sqrt(m) H_{m-1}) gradpar
// with S only when `streaming` (Nz > 1), kz the class's table with i kz_N kept at the z Nyquist (IkzChains), |kz| as
// abskzLinked_kernel takes it, H_{m+1} = 0 above the moments that hold H (kz_operator_h_moments) and
// H_{m-1} = 0 at m = 0 (as streaming_term reads g_{m+-1}). nu and p are hypercollisions_kz's arguments
// (Linear_GK::rhs). no_streaming (device, Nl Nm flags by local (l, m) index, or nullptr) drops S_m on the moments a
// closure replaces (Beer42), whose streaming term the base erased. accumulate: the scatter adds R to rhs instead of
// writing it (the order Linear_GK::rhs takes with such a closure).
// With `damp` (KZ-07: the linked boundary's end damping, which Linear_GK::rhs then leaves out of its dissipation tail,
// chain_grid_tail) the scatter also subtracts the end-damping term: scatter_damp_linked with damp_widthfrac and
// damp_amp = damp_ends_amp/dt.
struct KzParallelTerms {
  float vt;
  float gradpar;
  float nu;
  int p;
  bool streaming;
  bool hyper;
  const unsigned char* no_streaming;
  bool accumulate;
  bool damp;
  float damp_widthfrac;
  float damp_amp;
};


// H of the (l, m) moments [out.first, out.first + out.count) of G (idlm = l + Nl m_local; with ghost slabs first =
// -Nl and count = Nl (Nm + 2): the ghost slabs of G on both sides, kz_operator_moments) into GradParallelLinked's
// chains: h_moment of g, with g = 0 for m >= nm_glob, for the moments that hold H (0 <= m < kz_operator_h_moments), and
// 0 for a slab beyond them. G is read only for 0 <= m < nm_glob. Every chain point, (0, 0) included. One
// thread per (chain point, z) on x and y, the moments in a grid-stride loop on z: chain_producer_launch(Naky Nakx,
// Nz, out.count) (linked_chains.h).
__global__ void h_gather_linked(const cuComplex* __restrict__ g,
                                const cuComplex* __restrict__ phi,
                                const cuComplex* __restrict__ apar,
                                const cuComplex* __restrict__ bpar,
                                const float* __restrict__ kperp2,
                                const specie sp,
                                LinkedChainsOut out);

// Exact branchless unsigned 32-bit division by d in [1, 2^31] for all uint32_t x (Hacker's Delight, Fig. 10-2).
struct FastDivU32 {
  unsigned int mul;
  unsigned int sh1;
  unsigned int sh2;
};

inline FastDivU32 make_fast_div_u32(unsigned int d)
{
  if (d <= 1u) return {0u, 0u, 0u};
  unsigned int l = 0u;
  unsigned int v = d - 1u;
  while (v > 0u) { v >>= 1u; ++l; }
  const unsigned long long diff = (1ULL << l) - static_cast<unsigned long long>(d);
  const unsigned int mul = static_cast<unsigned int>(((1ULL << 32) * diff) / d + 1ULL);
  return {mul, 1u, l - 1u};
}

// kz_combine on class array `chains` (from local moment 0 on; with ghost_slabs = 1 the slabs of local moments -1 and
// Nm lie before and after it, as kz_operator_moments lays them out), in place, using a 0-SMEM 3-element register
// sliding window (hm1, h0, hp1) per independent (pos, l) column and warp-shared sqrtf/powf tables (0 ULP identical).
//   kz_combine:         block (kz_combine_regwin_threads, 1, 1); 1 thread per (pos, l) walks m = 0..Nm-1 with 0 SMEM
//                       and 0 barriers (used when total (pos, l) columns across classes already saturate the GPU).
//   kz_combine_chunked: block (32, rows, 1), rows in [2, kz_combine_max_rows]; splits Nm into contiguous chunks across
//                       threadIdx.y, preloading each chunk's boundary moments into registers before a single
//                       __syncthreads() (0 SMEM, 1 barrier; keeps full occupancy on small-grid high-Nm linear decks).
constexpr int kz_combine_regwin_threads = 64;
constexpr int kz_combine_chunk_positions = 32;
constexpr int kz_combine_max_rows = 8;
__global__ void kz_combine(cuComplex* __restrict__ chains, IkzChains q, FastDivU32 div_n, int ghost_slabs,
                           KzParallelTerms t, float norm);
__global__ void kz_combine_chunked(cuComplex* __restrict__ chains, IkzChains q, FastDivU32 div_n, int ghost_slabs,
                                   KzParallelTerms t, float norm);

__global__ void hyperdiff(const cuComplex* g, const float* kx, const float* ky,
			  float nu_hyper, float D_hyper, cuComplex* rhs);

__global__ void hypercollisions(const cuComplex* g, const float nu_hyper_l, const float nu_hyper_m, const float nu_hyper_lm,
				const int p_hyper_l, const int p_hyper_m, const int p_hyper_lm, cuComplex* rhs, const float vt);
// The same with nu_hyper_lm in device memory (a step whose dt is on the device: Linear_GK's dt terms)
__global__ void hypercollisions(const cuComplex* g, const float nu_hyper_l, const float nu_hyper_m,
                                const float* nu_hyper_lm, const int p_hyper_l, const int p_hyper_m,
                                const int p_hyper_lm, cuComplex* rhs, const float vt);
__global__ void hypercollisions_kz(const cuComplex* g, const float nu, const int p, cuComplex* res);
// hypercollisions_kz's term of the (l, m) moments [out.first, out.first + out.count) into GradParallelLinked's chains
// (out = abs_dz_chains(): the moments m >= abs_dz_m_min), the words linkedCopy gathered from hypercollisions_kz's
// output. One thread per (chain point, z) on x and y, the moments in a grid-stride loop on z:
// chain_producer_launch(Naky Nakx, Nz, out.count) (linked_chains.h); out.count = 0 writes nothing.
__global__ void hypercollisions_kz_linked(const cuComplex* g, const float nu, const int p, LinkedChainsOut out);

__global__ void init_kxstar_kxbar_phasefac(double* kxstar, int* kxbar_ikx_new, int* kxbar_ikx_old, cuComplex* phasefac, cuComplex* phasefac_minus, const float* kx);
__global__ void geo_shift(const double* kxstar, const float* ky, float* cv_d, float* gb_d, float* kperp2,
                           const float* cv, const float* cv0, const float* gb, const float* gb0, float* omegad,
                           const float* gds2, const float* gds21, const float* gds22, const float* bmagInv, const float shat);
__global__ void geo_shift_ntft(const double* kxstar, const float* ky, float* cv_d, float* gb_d, float* kperp2,
                               const float* cv, const float* cv0, const float* gb, const float* gb0, float* omegad,
                               const float* gds2, const float* gds21, const float* gds22, const float* bmagInv, const float shat,
			       const float* ftwist, float* deltaKx, const int* m0, const float x0);
__global__ void iKx_ntft_exb(cuComplex* iKx, const double* kxstar, const float* deltaKx);

__global__ void kxstar_phase_shift(double* kxstar, int* kxbar_ikx_new, int* kxbar_ikx_old, const float* ky, const float* x, cuComplex* phasefac, cuComplex* phasefac_minus, const float g_exb, const double dt, const float x0, const bool ExBshear_phase);
// kxstar_phase_shift's launch (ExB_GK and the tests): one block per ky row, since the row's kx crossing is decided
// once for all its slots; at most 8 warps stride over the row's Nx kx slots
inline dim3 kxstar_phase_shift_grid(int /* nx */, int nyc) { return dim3(nyc); }
inline dim3 kxstar_phase_shift_block(int nx, int /* nyc */) { return dim3(32 * ((nx + 31) / 32 < 8 ? (nx + 31) / 32 : 8)); }
__global__ void kx_shift(cuComplex* a, const cuComplex* copy, const int nlm, const int* kxbar_ikx_new, const int* kxbar_ikx_old,
                         const float g_exb);
