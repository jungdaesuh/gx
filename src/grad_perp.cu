#include "grad_perp.h"
#include "device_funcs.h"
#include "get_error.h"
#include "element_count.h"
#include "kernel_limits_stop.h"

#include <algorithm>
#define GBK_ntft <<< dGk_ntft, dBk_ntft >>>
#define GBX_ntft <<< dGx_ntft, dBx_ntft >>>
#define GBX_single_ntft <<< dGx_single_ntft, dBx_single_ntft >>>
#define GBPhi_ntft <<<dGphi_ntft, dBphi_ntft>>>


GradPerp::GradPerp(Parameters* pars, Grids* grids, int batch_size, size_t mem_size, cudaStream_t stream,
                   PhaseCursor* scratch)
  : batch_size_(batch_size), mem_size_(mem_size), pars_(pars), grids_(grids), tmp(nullptr),
    scratch_owned_(scratch != nullptr), stream_(stream)
{
  stop_on_kernel_limits(grad_perp_plan_violations(grids_->Nx, grids_->Ny, batch_size_), pars_->iproc, pars_->mpcom);

  checkCuda(cufftCreate(&gradperp_plan_R2C));
  checkCuda(cufftCreate(&gradperp_plan_C2R));
  checkCuda(cufftCreate(&gradperp_plan_dxC2R));
  checkCuda(cufftCreate(&gradperp_plan_dyC2R));
  checkCuda(cufftCreate(&gradperp_plan_R2Cy));
  checkCuda(cufftCreate(&gradperp_plan_C2Ry));

  // Use MakePlanMany to enable callbacks
  // Order of Nx, Ny is correct here

  tmp = alloc_scratch_or_device<cuComplex>(scratch, mem_size_);
  
  int NLPSfftdims[2] = {grids->Nx, grids->Ny};
  int NLPSfftdimy = grids->Ny;
  size_t workSize;
  checkCuda(cufftMakePlanMany(gradperp_plan_C2R,    2, NLPSfftdims, NULL, 1, 0, NULL, 1, 0, CUFFT_C2R, batch_size_, &workSize));
  checkCuda(cufftMakePlanMany(gradperp_plan_R2C,    2, NLPSfftdims, NULL, 1, 0, NULL, 1, 0, CUFFT_R2C, batch_size_, &workSize));
  checkCuda(cufftMakePlanMany(gradperp_plan_dxC2R,  2, NLPSfftdims, NULL, 1, 0, NULL, 1, 0, CUFFT_C2R, batch_size_, &workSize));
  checkCuda(cufftMakePlanMany(gradperp_plan_dyC2R,  2, NLPSfftdims, NULL, 1, 0, NULL, 1, 0, CUFFT_C2R, batch_size_, &workSize));
  checkCuda(cufftMakePlanMany(gradperp_plan_R2Cy,   1, &NLPSfftdimy, NULL, 1, 0, NULL, 1, 0, CUFFT_R2C, static_cast<int>(element_count(batch_size_, grids_->Nx)), &workSize));
  checkCuda(cufftMakePlanMany(gradperp_plan_C2Ry,   1, &NLPSfftdimy, NULL, 1, 0, NULL, 1, 0, CUFFT_C2R, static_cast<int>(element_count(batch_size_, grids_->Nx)), &workSize));

  checkCuda(cufftSetStream(gradperp_plan_C2R, stream_));
  checkCuda(cufftSetStream(gradperp_plan_dxC2R, stream_));
  checkCuda(cufftSetStream(gradperp_plan_dyC2R, stream_));
  checkCuda(cufftSetStream(gradperp_plan_R2C, stream_));

  checkCuda(cudaStreamSynchronize(stream_));
  checkCuda(cudaDeviceSynchronize());
  cufftCallbackLoadC i_kxstar_callbackPtr_h;
  cufftCallbackLoadC i_kx_callbackPtr_h; 
  cufftCallbackLoadC i_ky_callbackPtr_h; 
  cufftCallbackStoreC mask_and_scale_callbackPtr_h;
  cufftCallbackStoreC scale_ky_callbackPtr_h;


  checkCuda(cudaMemcpyFromSymbol(&i_kxstar_callbackPtr_h, 
                     GPU_SYMBOL(i_kxstar_callbackPtr), 
                     sizeof(i_kxstar_callbackPtr_h)));
  checkCuda(cudaMemcpyFromSymbol(&i_kx_callbackPtr_h, 
                     GPU_SYMBOL(i_kx_callbackPtr), 
                     sizeof(i_kx_callbackPtr_h)));
  checkCuda(cudaMemcpyFromSymbol(&i_ky_callbackPtr_h, 
                     GPU_SYMBOL(i_ky_callbackPtr), 
                     sizeof(i_ky_callbackPtr_h)));
  checkCuda(cudaMemcpyFromSymbol(&mask_and_scale_callbackPtr_h, 
                     GPU_SYMBOL(mask_and_scale_callbackPtr), 
                     sizeof(mask_and_scale_callbackPtr_h)));
  checkCuda(cudaMemcpyFromSymbol(&scale_ky_callbackPtr_h, 
                     GPU_SYMBOL(scale_ky_callbackPtr), 
                     sizeof(scale_ky_callbackPtr_h)));

  if (pars_->use_fft_callbacks) {
    if (grids_->phasefac_exb) { 
            checkCuda(cufftXtSetCallback(gradperp_plan_dxC2R, (void**) &i_kxstar_callbackPtr_h, 
                       CUFFT_CB_LD_COMPLEX, 
                       (void**)&grids_->kxstar));
    } else {
            checkCuda(cufftXtSetCallback(gradperp_plan_dxC2R, (void**) &i_kx_callbackPtr_h, 
                       CUFFT_CB_LD_COMPLEX, 
                       (void**)&grids_->kx));
    }

    checkCuda(cufftXtSetCallback(gradperp_plan_dyC2R, (void**) &i_ky_callbackPtr_h, 
                       CUFFT_CB_LD_COMPLEX, 
                       (void**)&grids_->ky));

    checkCuda(cufftXtSetCallback(gradperp_plan_R2C,   (void**) &mask_and_scale_callbackPtr_h, 
                       CUFFT_CB_ST_COMPLEX, 
                       NULL));
    
  }
 
  checkCuda(cudaDeviceSynchronize());
 
  // these are needed for NTFT/flow shear phase factor multiplication 
  int nx = grids_->Nx;
  int nyc = grids_->Nyc;
  int nlag = grids_->Nj;
  int nher = grids_->Nm;
  int nxkyz = grids_->NxNycNz;

  int nbx_ntft = min(32, grids_->NxNycNz);  int ngx_ntft = 1 + (grids_->NxNycNz-1)/nbx_ntft;
  int nby_ntft = min(4, grids_->Nl);        int ngy_ntft = 1 + (grids_->Nl-1)/nby_ntft;
  int nbz_ntft =      min(4, nher);         int ngz_ntft = 1 + (nher-1)/nbz_ntft;
  
  dBx_ntft = dim3(nbx_ntft, nby_ntft, nbz_ntft);
  dGx_ntft = dim3(ngx_ntft, ngy_ntft, ngz_ntft);

  dBx_single_ntft= dim3(nbx_ntft, nby_ntft, 1);
  dGx_single_ntft= dim3(ngx_ntft, ngy_ntft, 1);

  int nbx = min(32, nyc);   int ngx = 1 + (nyc-1)/nbx;
  int nby = min(16, nx);    int ngy = 1 + (nx-1)/nby;
  int nbz = 1;
  int ngz = batch_size_ > 0
              ? static_cast<int>(std::min<size_t>(1 + (static_cast<size_t>(batch_size_) - 1) / nbz, MAX_BLOCK_DIM_YZ))
              : 1;

  dBk = dim3(nbx, nby, nbz);
  dGk = dim3(ngx, ngy, ngz);

  int nbx_c = min(32, grids_->Naky);  int ngx_c = 1 + (grids_->Naky-1)/nbx_c;
  int nby_c = min(16, grids_->Nakx);  int ngy_c = 1 + (grids_->Nakx-1)/nby_c;

  dBk_compact = dim3(nbx_c, nby_c, nbz);
  dGk_compact = dim3(ngx_c, ngy_c, ngz);

  nbx = min(32, nxkyz);      ngx = 1 + (nxkyz-1)/nbx;
  nby = min(16, nlag);       ngy = 1 + (nlag-1)/nby;

  dBk_ntft = dim3(nbx, nby, 1);
  dGk_ntft = dim3(ngx, ngy, 1);

  dBphi_ntft = dim3(nbx, 1, 1);
  dGphi_ntft = dim3(ngx, 1, 1);

  // NTFT d/dx: one thread per padded (kx, ky, z) point, looping over the mem_size_/NxNycNz slabs of the batch
  const size_t nslabs = mem_size_/nxkyz;
  dB_dx_ntft = dim3(256, 1, 1);
  dG_dx_ntft = dim3(1 + (nxkyz-1)/256, static_cast<unsigned int>(std::min<size_t>(nslabs, MAX_BLOCK_DIM_YZ)), 1);

  // dGk pads compact inputs into tmp (and runs ikx/ikxstar/iky without callbacks); dGk_compact packs/masks R2C outputs
  // into compact res on both callback and non-callback paths. Both clamp gridDim.z to MAX_BLOCK_DIM_YZ and grid-stride
  // over batch_size_ on both callback and non-callback paths. The NTFT/ExB shapes carry phase_mult (nonTwist or ExB
  // phase) and the NTFT d/dx.
  check_launch_grid(dGk, "GradPerp dGk (grad_perp.cu): grad_perp_pad_c2r, ikx, ikxstar, iky",
                    pars_->iproc, pars_->mpcom);
  check_launch_grid(dGk_compact,
                    "GradPerp dGk_compact (grad_perp.cu): mask_and_scale, grad_perp_pack_r2c",
                    pars_->iproc, pars_->mpcom);
  if (pars_->nonTwist || pars_->ExBshear_phase) {
    check_launch_grid(dGx_ntft, "GradPerp dGx_ntft (grad_perp.cu): iKxgtoGrid", pars_->iproc, pars_->mpcom);
    check_launch_grid(dGx_single_ntft, "GradPerp dGx_single_ntft (grad_perp.cu): iKxgsingletoGrid", pars_->iproc, pars_->mpcom);
    check_launch_grid(dGk_ntft, "GradPerp dGk_ntft (grad_perp.cu): iKxJ0ftoGrid", pars_->iproc, pars_->mpcom);
    check_launch_grid(dGphi_ntft, "GradPerp dGphi_ntft (grad_perp.cu): iKxphitoGrid", pars_->iproc, pars_->mpcom);
  }
  if (pars_->nonTwist) check_launch_grid(dG_dx_ntft, "GradPerp dG_dx_ntft (grad_perp.cu): iKx_mult_ntft", pars_->iproc, pars_->mpcom);

  dG_ky0 = dim3(static_cast<unsigned int>(blocks_covering(element_count(batch_size_, nx/2 + 1), ky0_project_threads)), 1, 1);
  check_launch_grid(dG_ky0, "GradPerp dG_ky0 (grad_perp.cu): ky0_hermitian_project", pars_->iproc, pars_->mpcom);
}

GradPerp::~GradPerp()
{
  free_if_unowned(tmp, scratch_owned_);
  cufftDestroy ( gradperp_plan_R2C    );
  cufftDestroy ( gradperp_plan_C2R    );
  cufftDestroy ( gradperp_plan_dxC2R  );
  cufftDestroy ( gradperp_plan_dyC2R  );
  cufftDestroy ( gradperp_plan_R2Cy);
  cufftDestroy ( gradperp_plan_C2Ry);
}

// note: out-of-place 2D transforms in cufft overwrite the input data, so we need to do an on-gpu copy to a tmp array

// exec(stream) on plan with the plan bound to stream for the call, then back to bound (no cuFFT call when they agree)
template <class Exec>
static void on_stream(cufftHandle plan, cudaStream_t stream, cudaStream_t bound, Exec&& exec)
{
  if (stream != bound) checkCuda(cufftSetStream(plan, stream));
  exec();
  if (stream != bound) checkCuda(cufftSetStream(plan, bound));
}

void GradPerp::project_ky0(cudaStream_t stream)
{
  ky0_hermitian_project <<< dG_ky0, ky0_project_threads, 0, stream >>> (tmp, static_cast<size_t>(batch_size_));
}

void GradPerp::dxC2R(cuComplex* G, float* dxG)
{
  dxC2R(G, dxG, stream_);
}

void GradPerp::dxC2R(cuComplex* G, float* dxG, cudaStream_t stream)
{
  if (pars_->nonTwist) {
    // NTFT (with or without ExB): mode (kx, ky, z) has radial wavenumber Kx = kx + deltaKx(ky, z) (+ the ExB shift),
    // held in grids_->iKx = i*Kx; the C2R plan carries no callback
    iKx_mult_ntft <<<dG_dx_ntft, dB_dx_ntft, 0, stream>>> (tmp, G, grids_->iKx, mem_size_/grids_->NxNycNz);
    project_ky0(stream);
    on_stream(gradperp_plan_C2R, stream, stream_, [&] { checkCuda(cufftExecC2R(gradperp_plan_C2R, tmp, dxG)); });
    return;
  }
  if(!pars_->use_fft_callbacks) {
    if (grids_->phasefac_exb) {
      ikxstar_kernel <<<dGk, dBk, 0, stream>>> (tmp, G, grids_->kxstar, batch_size_);
    } else {
      ikx_kernel <<<dGk, dBk, 0, stream>>> (tmp, G, grids_->kx, batch_size_);
    }
  }
  else {
    grad_perp_pad_c2r <<<dGk, dBk, 0, stream>>> (tmp, G, batch_size_);
  }
  project_ky0(stream);
  on_stream(gradperp_plan_dxC2R, stream, stream_, [&] { checkCuda(cufftExecC2R(gradperp_plan_dxC2R, tmp, dxG)); });
}

void GradPerp::phase_mult(float* G, bool nonTwist, bool ExBshear, bool positive_phase)
{
  // this function is called if you are using the NTFT and/or ExB shear, there are different cases for each
  // NTFT: phasefac_ntft = exp(i*deltaKx(idx, idy, idz)*x(idx))
  // ExB:  phasefac_exb  = exp(i*(kxstar(idx,idy) - kxbar(idy,idy))*x(idx))

  checkCuda(cufftExecR2C(gradperp_plan_R2Cy, G, tmp)); //1D FFT in y

  // all phase factors done via grid multiplication
  if (nonTwist) {
    const cuComplex* phasefac = positive_phase ? grids_->phasefac_ntft : grids_->phasefacminus_ntft;
    const bool project_ntft = !ExBshear; // the last kernel makes the C2R input Hermitian (device_funcs.cu, y_pair_out)

    if (batch_size_ == grids_->Nz*grids_->Nl*grids_->Nm) { // if multiplying G
      iKxgtoGrid GBX_ntft (tmp, tmp, phasefac, false, true, project_ntft);
    } else if (batch_size_ == grids_->Nz*grids_->Nj) { // if multiplying J0phi or J0apar
      iKxJ0ftoGrid GBK_ntft (tmp, tmp, phasefac, false, true, project_ntft);
    } else if (batch_size_ == grids_->Nz*grids_->Nl) { // if multiplying G_single
      iKxgsingletoGrid GBX_single_ntft (tmp, tmp, phasefac, false, true, project_ntft);
    } else if (batch_size_ == grids_->Nz) { // if multiplying phi (can delete this if I don't need timestep correction)
      iKxphitoGrid GBPhi_ntft (tmp, tmp, phasefac, false, true, project_ntft);
    }
  }

  if (ExBshear) {
    const cuComplex* phasefac = positive_phase ? grids_->phasefac_exb : grids_->phasefacminus_exb;
    const bool normalise_exb = !nonTwist; // the y pair's 1/ny is applied once, by the NTFT kernel when it ran
    const bool project_exb = true;        // the ExB kernel runs last, so it makes the C2R input Hermitian

    if (batch_size_ == grids_->Nz*grids_->Nl*grids_->Nm) { // if multiplying G
      iKxgtoGrid GBX_ntft (tmp, tmp, phasefac, true, normalise_exb, project_exb);
    } else if (batch_size_ == grids_->Nz*grids_->Nj) { // if multiplying J0phi or J0apar
      iKxJ0ftoGrid GBK_ntft (tmp, tmp, phasefac, true, normalise_exb, project_exb);
    } else if (batch_size_ == grids_->Nz*grids_->Nl) { // if multiplying G_single
      iKxgsingletoGrid GBX_single_ntft (tmp, tmp, phasefac, true, normalise_exb, project_exb);
    } else if (batch_size_ == grids_->Nz) { // if multiplying phi (can delete this if I don't need timestep correction)
      iKxphitoGrid GBPhi_ntft (tmp, tmp, phasefac, true, normalise_exb, project_exb);
    }
  }

  checkCuda(cufftExecC2R(gradperp_plan_C2Ry, tmp, G));
}

void GradPerp::qvar (cuComplex* G, int N)
{
  cuComplex* G_h;
  int Nk = grids_->Naky*grids_->Nakx;
  G_h = (cuComplex*) malloc (sizeof(cuComplex)*N);
  for (int i=0; i<N; i++) {G_h[i].x = 0.; G_h[i].y = 0.;}
  CP_TO_CPU (G_h, G, N*sizeof(cuComplex));

  printf("\n");
  for (int i=0; i<N; i++) printf("grad_perp: var(%d,%d,%d) = (%e, %e)  \n", i%grids_->Naky, i/grids_->Naky%grids_->Nakx, i/Nk, G_h[i].x, G_h[i].y);
  printf("\n");

  free (G_h);
}

void GradPerp::qvar (float* G, int N)
{
  float* G_h;
  int Nx = grids_->Ny*grids_->Nx;
  G_h = (float*) malloc (sizeof(float)*N);
  for (int i=0; i<N; i++) G_h[i] = 0.;
  CP_TO_CPU (G_h, G, N*sizeof(float));

  printf("\n");
  for (int i=0; i<N; i++) printf("grad_perp: var(%d,%d,%d) = %e \n", i%grids_->Ny, i/grids_->Ny%grids_->Nx, i/Nx, G_h[i]);
  printf("\n");

  free (G_h);
}

void GradPerp::dyC2R(cuComplex* G, float* dyG)
{
  dyC2R(G, dyG, stream_);
}

void GradPerp::dyC2R(cuComplex* G, float* dyG, cudaStream_t stream)
{
  if(!pars_->use_fft_callbacks) {
    iky_kernel <<<dGk, dBk, 0, stream>>> (tmp, G, grids_->ky, batch_size_);
  }
  else {
    grad_perp_pad_c2r <<<dGk, dBk, 0, stream>>> (tmp, G, batch_size_);
  }
  on_stream(gradperp_plan_dyC2R, stream, stream_, [&] { checkCuda(cufftExecC2R(gradperp_plan_dyC2R, tmp, dyG)); });
}

void GradPerp::C2R(cuComplex* G, float* Gy)
{
  grad_perp_pad_c2r <<<dGk, dBk, 0, stream_>>> (tmp, G, batch_size_);
  project_ky0(stream_);
  checkCuda(cufftExecC2R(gradperp_plan_C2R, tmp, Gy));
}

// The masked, scaled R2C of G, stored into compact res as store says
void GradPerp::R2C(float* G, cuComplex* res, R2CStore store)
{
  checkCuda(cufftExecR2C(gradperp_plan_R2C, G, tmp));
  if(!pars_->use_fft_callbacks) {
    mask_and_scale_kernel <<< dGk_compact, dBk_compact, 0, stream_ >>> (res, tmp, batch_size_, store);
  } else {
    grad_perp_pack_r2c <<< dGk_compact, dBk_compact, 0, stream_ >>> (res, tmp, batch_size_, store);
  }
}


