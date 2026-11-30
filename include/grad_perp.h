#pragma once
#include "gpu_defs.h"
#include "grids.h"
#include "parameters.h"
#include "device_funcs.h"
#include "scratch_arena.h"

class GradPerp {
 public:
  // Two-pass scratch contract (scratch_arena.h): Pass 1 reserves tmp (mem cuComplex); Pass 2 slices from scratch
  // (must outlive GradPerp) or allocates standalone device memory when scratch == nullptr.
  static void reserve_scratch(size_t mem, PhaseCursor& scratch) { scratch.reserve<cuComplex>(mem); }

  // batch: the 2D transforms per call; mem: the padded FFT complex elements of one call (NxNycNz * slabs, 64-bit)
  GradPerp(Parameters* pars, Grids* grids, int batch, size_t mem, cudaStream_t stream=0, PhaseCursor* scratch=nullptr);
  ~GradPerp();

  void phase_mult (float* G, bool nonTwist, bool ExBshear, bool positive_phase=true);
  // The 2-D C2Rs of the batch. C2R and dxC2R make the ky = 0 column of tmp, the padded (Nx, Nyc) C2R input, Hermitian
  // (ky0_hermitian_project, P) after the pad or the i kx (i kxstar, i Kx) multiply and before the exec, on the call's
  // stream; G is not changed. dxC2R without callbacks and the NTFT dxC2R so transform P(i kx G), which equals
  // i kx P(G) up to rounding at ky = 0 (FS-51R). dyC2R needs no projection: its ky = 0 input is i ky G = 0.
  void dxC2R (cuComplex* G, float* dxG);
  void dyC2R (cuComplex* G, float* g);
  // The same on stream instead of the instance's: the transform's plan is bound to stream for the call and back to
  // the instance's stream after it (a time step's work on the step's stream, Nonlinear_GK::reduce_cfl_maxima)
  void dxC2R (cuComplex* G, float* dxG, cudaStream_t stream);
  void dyC2R (cuComplex* G, float* g, cudaStream_t stream);
  void C2R   (cuComplex* G, float* Gy);
  void R2C   (float* G, cuComplex* res, R2CStore store); // writes every compact element of res[0, Naky*Nakx*batch)
  void qvar  (cuComplex* G, int N);
  void qvar  (float* G, int N);
  
 private:
  const int batch_size_;
  const size_t mem_size_;
  dim3 dGk, dBk, dGk_compact, dBk_compact;
  dim3 dGx_single_ntft, dBx_single_ntft, dGx_ntft, dBx_ntft, dGphi_ntft, dBphi_ntft, dGk_ntft, dBk_ntft;
  dim3 dG_dx_ntft, dB_dx_ntft;
  dim3 dG_ky0;                            // ky0_hermitian_project over the batch (block ky0_project_threads)
  void project_ky0(cudaStream_t stream); // ky0_hermitian_project on tmp
  Parameters * pars_ ;
  Grids     * grids_ ;
  cuComplex * tmp    ;
  bool scratch_owned_ = false;
  cudaStream_t stream_;
  cufftHandle gradperp_plan_R2C;
  cufftHandle gradperp_plan_C2R;
  cufftHandle gradperp_plan_dxC2R;
  cufftHandle gradperp_plan_dyC2R;
  cufftHandle gradperp_plan_R2Cy;
  cufftHandle gradperp_plan_C2Ry;
};
