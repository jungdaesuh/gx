#include <algorithm>
#include "exb.h"
#include "solver.h"
#include "exb_crossing.h"
#include "kernel_limits_stop.h"
//=======================================
// exb
// object for handling flow shear terms.
//=======================================
ExB_GK::ExB_GK(Parameters* pars_, Grids* grids, Geometry* geo, Solver* solver) :
  pars_(pars_), grids_(grids), geo_(geo), solver_(solver), copy_shift(nullptr)
{ 
  // kxstar_phase_shift: one block per ky row (Nyc), threads over the row's Nx kx slots
  dimBlock_rows = kxstar_phase_shift_block(grids->Nx, grids->Nyc);
  dimGrid_rows  = kxstar_phase_shift_grid(grids->Nx, grids->Nyc);
  
  // Nx*Nyc*Nz kernel (iKx_ntft_exb, launched when nonTwist && !linear)
  dimBlock_xyz = dim3(32, 4, 4);
  dimGrid_xyz  = dim3(1+(grids->Nyc-1)/dimBlock_xyz.x, 1+(grids->Nx-1)/dimBlock_xyz.y, 1+(grids->Nz-1)/dimBlock_xyz.z);

  // Naky*Nakx*Nz compact kernels (geo_shift, geo_shift_ntft)
  dBk = dim3(32, 4, 4);
  dGk = dim3(1+(grids->Naky-1)/dBk.x, 1+(grids->Nakx-1)/dBk.y, 1+(grids->Nz-1)/dBk.z);

  // kx_shift: up to 4 (z, lm) compact Nakx rows of one ky and z per block, each staged in shared memory within the default
  // per-block limit; a single larger row uses the opt-in on CUDA, and with no row fitting the kernel reads a pre-launch copy
  // instead. Threads per row: enough for at most 32 slots per thread and for 32 warps per SM at the shared-memory residency;
  // small rows keep a warp per row.
  int dev;
  cudaDeviceProp prop;
  checkCuda( cudaGetDevice(&dev) );
  checkCuda( cudaGetDeviceProperties(&prop, dev) );
  const size_t row_bytes = sizeof(cuComplex) * grids_->Nakx;
  size_t smem_max = prop.sharedMemPerBlock;
#ifdef __CUDACC__
  smem_max = prop.sharedMemPerBlockOptin;
#endif
  int rows = static_cast<int>(std::min<size_t>(4, prop.sharedMemPerBlock / row_bytes));
  if (rows == 0 && row_bytes <= smem_max) rows = 1;
  if (rows == 0) {
    checkCuda( cudaMalloc((void**) &copy_shift, sizeof(cuComplex) * element_count(grids_->NakyNakxNz, grids_->Nmoms)) );
  }
  const int rows_eff = std::max(rows, 1);
  smem_shift = copy_shift ? 0 : rows * row_bytes;
  // 32 is the resident-block cap per SM of sm_80/sm_90 and an upper bound for sm_120 (24) and HIP; it only sizes tx_occ
  const size_t resident = smem_shift ? std::min<size_t>(32, prop.sharedMemPerMultiprocessor / smem_shift) : 32;
  const int tx_work = 32 * (((grids_->Nakx + 31) / 32 + 31) / 32);  // at most 32 slots per thread
  const int tx_occ = static_cast<int>(32 * ((32 + rows_eff * resident - 1) / (rows_eff * resident)));
  const int tx_cap = 32 * (prop.maxThreadsPerBlock / rows_eff / 32);
  dimBlock_shift = dim3(std::max(32, std::min(std::max(tx_work, tx_occ), tx_cap)), rows_eff);
  check_launch_grid(dimGrid_rows, "ExB_GK dimGrid_rows (exb.cu): kxstar_phase_shift", pars_->iproc, pars_->mpcom);
  if (pars_->nonTwist && !pars_->linear)
    check_launch_grid(dimGrid_xyz, "ExB_GK dimGrid_xyz (exb.cu): iKx_ntft_exb", pars_->iproc, pars_->mpcom);
  check_launch_grid(dGk, "ExB_GK dGk (exb.cu)", pars_->iproc, pars_->mpcom);
  // the largest kx_shift grid: G's Nmoms moments (the fields shift one)
  check_launch_grid(shift_grid(grids_->Nmoms), "ExB_GK kx_shift (exb.cu): gridDim.y = Nz", pars_->iproc, pars_->mpcom);
#ifdef __CUDACC__
  if (smem_shift > prop.sharedMemPerBlock) {
    // function-wide limit: raise only, so a launch with the current limit stays legal
    cudaFuncAttributes kx_shift_attr;
    checkCuda( cudaFuncGetAttributes(&kx_shift_attr, reinterpret_cast<const void*>(kx_shift)) );
    checkCuda( cudaFuncSetAttribute(kx_shift, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                    std::max(kx_shift_attr.maxDynamicSharedSizeBytes, static_cast<int>(smem_shift))) );
  }
#endif
  checkCuda(cudaGetLastError());

  CP_TO_GPU (grids_->x, grids_->x_h, sizeof(float)*grids_->Nx); //find a better place for this? only need to do it once for exb/ntft // JMH

}

ExB_GK::~ExB_GK()
{
  cudaFree(copy_shift);
}

bool ExB_GK::flow_shear_shift(Fields* f, double dt) // once per step (rk4: twice, each with dt/2)
{
  if (exb_shear_exceeds_one_cell(grids_->ky_max, pars_->g_exb, dt, pars_->x0)) {
    // the predicate is the same on every rank, so every rank returns false and only rank 0 reports
    if (pars_->iproc == 0)
      fprintf(stderr, "Error: ExB shear per remap call moves the highest de-aliased ky by ky_max*|g_exb|*dt = %.9g "
              "(ky_max = %.9g, g_exb = %.9g, dt per remap call = %.9g), not less than one kx cell dkx = 1/x0 = %.9g. "
              "The kx remap moves a mode by at most one cell per call: reduce dt (or cfl, dt_max) or |g_exb|.\n",
              exb_kx_shear_per_call(grids_->ky_max, pars_->g_exb, dt), grids_->ky_max, pars_->g_exb, dt,
              exb_dkx(pars_->x0));
    return false;
  }

  // update kxstar terms and phasefactor
  kxstar_phase_shift<<<dimGrid_rows, dimBlock_rows>>>(grids_->kxstar, grids_->kxbar_ikx_new, grids_->kxbar_ikx_old, grids_->ky, grids_->x, grids_->phasefac_exb, grids_->phasefacminus_exb, pars_->g_exb, dt, pars_->x0, pars_->ExBshear_phase);

  //printf("dt is %f \n", dt)
  // update geometry
  if (pars_->nonTwist) {
    geo_shift_ntft<<<dGk, dBk>>>(grids_->kxstar, grids_->ky, geo_->cv_d, geo_->gb_d, geo_->kperp2,
                             geo_->cvdrift, geo_->cvdrift0, geo_->gbdrift, geo_->gbdrift0, geo_->omegad,
                             geo_->gds2, geo_->gds21, geo_->gds22, geo_->bmagInv, pars_->shat,
                             geo_->ftwist, geo_->deltaKx, geo_->m0, pars_->x0);
    if (!pars_->linear) iKx_ntft_exb <<<dimGrid_xyz, dimBlock_xyz>>>(grids_->iKx, grids_->kxstar, geo_->deltaKx);
  } else {
    geo_shift<<<dGk, dBk>>>(grids_->kxstar, grids_->ky, geo_->cv_d, geo_->gb_d, geo_->kperp2,
                             geo_->cvdrift, geo_->cvdrift0, geo_->gbdrift, geo_->gbdrift0, geo_->omegad,
                             geo_->gds2, geo_->gds21, geo_->gds22, geo_->bmagInv, pars_->shat);
  }
  // kperp2 moved with kxstar: the field solve's denominators must follow it, as its moments do (FS-62)
  solver_->set_kperp2_factors();

  // The fields move with g on a crossing (GS2's exb_shear remaps phi, apar and bpar with g), so that the stage after
  // the call pairs the remapped g with fields in the same slots, before the next fieldSolve.
  shift(f->phi, 1);
  if (pars_->fapar > 0.0) shift(f->apar, 1);
  if (pars_->fbpar > 0.0) shift(f->bpar, 1);
  return true;
}

void ExB_GK::flow_shear_g_shift(MomentsG* G) // this is called for each G used in the timestepping scheme per timestep
{
  shift(G->G(), grids_->Nmoms);
}

dim3 ExB_GK::shift_grid(int nlm) const
{
  return dim3(grids_->Naky, grids_->Nz, 1 + (nlm-1)/dimBlock_shift.y);
}

void ExB_GK::shift(cuComplex* a, int nlm)
{
  if (copy_shift)
    cudaMemcpyAsync(copy_shift, a, sizeof(cuComplex) * element_count(grids_->NakyNakxNz, nlm), cudaMemcpyDeviceToDevice, 0);
  kx_shift <<< shift_grid(nlm), dimBlock_shift, smem_shift >>> (a, copy_shift, nlm, grids_->kxbar_ikx_new, grids_->kxbar_ikx_old,
                                                              pars_->g_exb);
}
