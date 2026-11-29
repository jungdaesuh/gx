#include "linear.h"
#include "rhs_linear_shape.h"
#include "kxky_stride_shape.h"
#include "kernel_limits_stop.h"
#include "linked_chains.h"
#include "element_count.h"

namespace {
struct LinearFlowSetup {
  MainIon main_ion;
  ParallelFlows flows;
};

LinearFlowSetup compute_linear_parallel_flows(const Parameters* pars, const Grids* grids)
{
  // the paths the species of this rank take for their parallel terms (parallel_flows.h): the k_z operator runs for a
  // species that takes it whenever rhs has a parallel term (streaming or the kz hypercollision term)
  std::vector<float> vt(grids->Nspecies);
  for (int is = 0; is < grids->Nspecies; is++) vt[is] = pars->species_h[is + grids->is_lo].vt;
  // the main ion of the criterion's second clause: GX's main ion (the first ion species of the input), read from
  // the input's species list, not the rank's
  const bool ion_kinetic = pars->main_ion >= 0;
  const MainIon main_ion = {ion_kinetic, ion_kinetic ? pars->species_h[pars->main_ion].vt : 0.f};
  const ParallelFlows flows = parallel_flows(vt.data(), grids->Nspecies, main_ion, grids->Nz > 1,
                                             pars->hypercollisions_kz);
  return {main_ion, flows};
}

bool pools_conservation_bars(const Parameters* pars)
{
  return pars->collisions && pars->coll_conservation;
}
} // namespace

//=======================================
// Linear_GK
// object for handling linear terms in GK
//=======================================
void Linear_GK::reserve_scratch(const Parameters* pars, const Grids* grids, PhaseCursor& scratch)
{
  if (!pars->local_limit) {
    if (pars->nonTwist) {
      GradParallelNTFT::reserve_scratch(pars, grids, scratch);
    } else {
      const LinearFlowSetup setup = compute_linear_parallel_flows(pars, grids);
      GradParallelLinked::reserve_scratch(pars, grids, setup.flows, scratch);
    }
  }
  if (pools_conservation_bars(pars)) {
    const size_t spec = element_count(grids->NakyNakxNz);
    scratch.reserve<cuComplex>(spec);
    scratch.reserve<cuComplex>(spec);
    scratch.reserve<cuComplex>(spec);
  }
}

Linear_GK::Linear_GK(Parameters* pars, Grids* grids, Geometry* geo, PhaseCursor* scratch) :
  pars_(pars), grids_(grids), geo_(geo), 
  closures(nullptr), grad_par(nullptr), linked_par(nullptr), ntft_par(nullptr), tail_grid(nullptr),
  kz_no_streaming(nullptr), kz_operator(false), flows{}, kz_main_ion{}
{
  ks = false;
  vp = false;
  upar_bar  = nullptr;           uperp_bar = nullptr;            t_bar     = nullptr;
  favg = nullptr;
  df   = nullptr;
  s01  = nullptr;
  s10  = nullptr;
  s11  = nullptr;
  vol_fac = nullptr;
  tmpG = nullptr;
  
  // set up parallel ffts
  if(pars_->local_limit) {
    DEBUGPRINT("Using local limit for grad parallel.\n");
    grad_par = new GradParallelLocal(grids_);
  }
  /* There is deliberately no GradParallelPeriodic branch: the GradParallelLinked implementation
     with nLinks = 1 is faster than GradParallelPeriodic and gives the same results. So when
     boundary_option_periodic is requested, we set jtwist = 2*nx (in Parameters::set_jtwist_x0) to
     give nLinks = 1 for all modes and use GradParallelLinked. */
  else if(pars_->nonTwist) {
    ntft_par = new GradParallelNTFT(pars_, grids_, true, scratch);
    grad_par = ntft_par;
    tail_grid = ntft_par->chain_grid();
  }
  else {
    const LinearFlowSetup setup = compute_linear_parallel_flows(pars_, grids_);
    kz_main_ion = setup.main_ion;
    flows = setup.flows;
    kz_operator = flows.kz_operator;
    linked_par = new GradParallelLinked(pars_, grids_, flows, scratch);
    grad_par = linked_par;
    tail_grid = linked_par->chain_grid(); // built exactly when a species of the rank takes the tail (flows.tail)
  }

  switch (pars_->closure_model_opt)
    {
    case Closure::none      :
      break;
    case Closure::beer42    :
      DEBUGPRINT("Initializing Beer 4+2 closures\n");
      closures = new Beer42(pars_, grids_, geo_, grad_par);
      break;
    case Closure::smithperp :
      DEBUGPRINT("Initializing Smith perpendicular toroidal closures\n");
      closures = new SmithPerp(pars_, grids_, geo_);
      break;
    case Closure::smithpar  :
      DEBUGPRINT("Initializing Smith parallel closures\n");
      closures = new SmithPar(pars_, grids_, geo_, grad_par);
      break;
    }
  
  // a closure that replaces moments: the k_z operator drops their streaming term, as the base's zero erased it
  if (kz_operator && closures && !closures->replaced_moments().empty()) {
    std::vector<unsigned char> flags(grids_->Nmoms, 0);
    for (const int idlm : closures->replaced_moments()) flags[idlm] = 1;
    checkCuda( cudaMalloc((void**) &kz_no_streaming, grids_->Nmoms) );
    CP_TO_GPU(kz_no_streaming, flags.data(), grids_->Nmoms);
  }

  if (pars_->HB_hyper) {
    checkCuda(cudaMalloc((void**) &favg, sizeof(cuComplex)*grids_->Nakx));
    checkCuda(cudaMalloc((void**) &df,  sizeof(cuComplex)*element_count(grids_->NakyNakxNz)));
    checkCuda(cudaMalloc((void**) &s01, sizeof(float)));
    checkCuda(cudaMalloc((void**) &s10, sizeof(float)*grids_->Nz));
    checkCuda(cudaMalloc((void**) &s11, sizeof(float)*grids_->Nz));
    checkCuda(cudaMalloc((void**) &vol_fac, sizeof(float)*grids_->Nz));
    
    volDenom = 0.;  
    float *vol_fac_h;
    vol_fac_h = (float*) malloc (sizeof(float) * grids_->Nz);
    for (int i=0; i < grids_->Nz; i++) volDenom   += geo_->jacobian_h[i]; 
    for (int i=0; i < grids_->Nz; i++) vol_fac_h[i]  = geo_->jacobian_h[i] / volDenom;
    CP_TO_GPU(vol_fac, vol_fac_h, sizeof(float)*grids_->Nz);
    free(vol_fac_h);
  }
  
  // allocate conservation terms for collision operator
  const size_t spec = element_count(grids_->NakyNakxNz);
  if (scratch != nullptr && !pools_conservation_bars(pars_)) {
    // rhs_linear loads upar_bar/uperp_bar/t_bar unconditionally and multiplies by nu_ (0.f * NaN == NaN): share one
    // persistent zeroed array across all three read-only pointers so collisionless runs need no per-stage memset.
    zero_conservation_bar_ = alloc_scratch_or_device<cuComplex>(nullptr, spec, true);
    upar_bar = zero_conservation_bar_;
    uperp_bar = zero_conservation_bar_;
    t_bar = zero_conservation_bar_;
  } else {
    upar_bar = alloc_scratch_or_device<cuComplex>(scratch, spec, true);
    uperp_bar = alloc_scratch_or_device<cuComplex>(scratch, spec, true);
    t_bar = alloc_scratch_or_device<cuComplex>(scratch, spec, true);
    bars_scratch_owned_ = (scratch != nullptr);
  }

  if(pars_->hypercollisions_kz && !linked_par) {
    tmpG = new MomentsG (pars_, grids_);
  }

  int nn1 = grids_->Naky;            int nt1 = min(nn1, 16);    int nb1 = (nn1-1)/nt1 + 1;
  int nn2 = grids_->Nakx*grids_->Nz; int nt2 = min(nn2, 16);    int nb2 = (nn2-1)/nt2 + 1;
  int nn3 = grids_->Nm*grids_->Nl;   int nt3 = min(nn3,  4);    int nb3 = (nn3-1)/nt3 + 1;
  
  dB_all = dim3(nt1, nt2, nt3);
  dG_all = dim3(nb1, nb2, nb3);	 
  if (pars_->HB_hyper) check_launch_grid(dG_all, "Linear_GK dG_all (linear.cu): HB_hyper", pars_->iproc, pars_->mpcom);

  // launch shape of the main linear kernel, chosen for this device (see choose_rhs_linear_dispatch)
  int dev;
  cudaDeviceProp prop;
  cudaFuncAttributes rhs_linear_attr, rhs_linear_occ4_attr;
  checkCuda( cudaGetDevice(&dev) );
  checkCuda( cudaGetDeviceProperties(&prop, dev) );
  checkCuda( cudaFuncGetAttributes(&rhs_linear_attr, reinterpret_cast<const void*>(rhs_linear)) );
  checkCuda( cudaFuncGetAttributes(&rhs_linear_occ4_attr, reinterpret_cast<const void*>(rhs_linear_occ4)) );
  const RhsLinearLimits limits = {prop.multiProcessorCount, prop.warpSize, prop.maxThreadsPerMultiProcessor,
    prop.maxBlocksPerMultiProcessor, prop.regsPerMultiprocessor, prop.sharedMemPerMultiprocessor,
    prop.sharedMemPerBlockOptin, prop.reservedSharedMemPerBlock, rhs_linear_attr.numRegs,
    rhs_linear_attr.maxThreadsPerBlock};
  const RhsLinearLimits limits_occ4 = {prop.multiProcessorCount, prop.warpSize, prop.maxThreadsPerMultiProcessor,
    prop.maxBlocksPerMultiProcessor, prop.regsPerMultiprocessor, prop.sharedMemPerMultiprocessor,
    prop.sharedMemPerBlockOptin, prop.reservedSharedMemPerBlock, rhs_linear_occ4_attr.numRegs,
    rhs_linear_occ4_attr.maxThreadsPerBlock};
  const RhsLinearProblem problem = {grids_->NakyNakxNz, grids_->Nl, grids_->Nm, grids_->m_ghost};
  const RhsLinearDispatch dispatch = choose_rhs_linear_dispatch(limits, limits_occ4, problem, pars_->i_share);
  const RhsLinearShape shape = dispatch.shape;
  rhs_linear_use_occ4_ = dispatch.use_occ4;

  if (shape.i_share == 0) {
    const int m_pad = rhs_linear_hermite_pad(problem);
    const size_t column_bytes = rhs_linear_column_bytes(problem);
    if (column_bytes > prop.sharedMemPerBlockOptin)
      printf("Error: currently cannot support this velocity resolution: one (kx, ky, z) point of the linear kernel needs "
             "%zu bytes of shared memory, (nlaguerre+2) x (nhermite+2*%d) = %d x %d complex values, more than the %zu "
             "bytes of a block on this GPU.\n",
             column_bytes, m_pad, grids_->Nl+2, grids_->Nm+2*m_pad, prop.sharedMemPerBlockOptin);
    else
      printf("Error: no launch shape of the linear kernel keeps a block resident on this GPU: %zu bytes of shared memory "
             "per (kx, ky, z) point (%zu per SM, %zu reserved per block), %d registers per thread (%d per SM), "
             "%d threads per SM.\n",
             column_bytes, prop.sharedMemPerMultiprocessor, prop.reservedSharedMemPerBlock, rhs_linear_attr.numRegs,
             prop.regsPerMultiprocessor, prop.maxThreadsPerMultiProcessor);
    exit(1);
  }
  if (pars_->i_share > shape.i_share && pars_->iproc == 0)
    printf("Using i_share = %d would exceed the shared memory or thread limits of this GPU. Setting i_share = %d instead.\n",
           pars_->i_share, shape.i_share);

  dimBlock = dim3(shape.i_share, shape.block_y, shape.block_z);
  dimGrid  = dim3(shape.grid_x, 1, 1);
  check_launch_grid(dimGrid, "Linear_GK dimGrid (linear.cu): rhs_linear", pars_->iproc, pars_->mpcom);
  sharedSize = shape.shared_bytes;
#ifdef __CUDACC__
  // function-wide limit: raise only, so the launch of every other Linear_GK instance stays legal
  if (rhs_linear_use_occ4_) {
    checkCuda( cudaFuncSetAttribute(rhs_linear_occ4, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                    std::max(rhs_linear_occ4_attr.maxDynamicSharedSizeBytes, static_cast<int>(sharedSize))) );
  } else {
    checkCuda( cudaFuncSetAttribute(rhs_linear, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                    std::max(rhs_linear_attr.maxDynamicSharedSizeBytes, static_cast<int>(sharedSize))) );
  }
#endif

  if (pars_->iproc == 0)
    printf("Linear kernel launch shape: block (%d, %d, %d), %d blocks, %.1f KB of shared memory per block, %d blocks per SM%s\n",
           shape.i_share, shape.block_y, shape.block_z, shape.grid_x, sharedSize/1024., shape.blocks_per_sm,
           rhs_linear_use_occ4_ ? " (occ4)" : "");

  // Launch shape for the fused rhs_linear + hyperdiff specialization (used when hyperdiffusion follows rhs_linear
  // with no intervening write to GRhs).
  if (pars_->hyper) {
    cudaFuncAttributes hyper_attr, hyper_occ4_attr;
    checkCuda( cudaFuncGetAttributes(&hyper_attr, reinterpret_cast<const void*>(rhs_linear_hyper)) );
    checkCuda( cudaFuncGetAttributes(&hyper_occ4_attr, reinterpret_cast<const void*>(rhs_linear_occ4_hyper)) );
    const RhsLinearLimits lim_h = {prop.multiProcessorCount, prop.warpSize, prop.maxThreadsPerMultiProcessor,
      prop.maxBlocksPerMultiProcessor, prop.regsPerMultiprocessor, prop.sharedMemPerMultiprocessor,
      prop.sharedMemPerBlockOptin, prop.reservedSharedMemPerBlock, hyper_attr.numRegs, hyper_attr.maxThreadsPerBlock};
    const RhsLinearLimits lim_h_occ4 = {prop.multiProcessorCount, prop.warpSize, prop.maxThreadsPerMultiProcessor,
      prop.maxBlocksPerMultiProcessor, prop.regsPerMultiprocessor, prop.sharedMemPerMultiprocessor,
      prop.sharedMemPerBlockOptin, prop.reservedSharedMemPerBlock, hyper_occ4_attr.numRegs,
      hyper_occ4_attr.maxThreadsPerBlock};
    const RhsLinearDispatch h_dispatch = choose_rhs_linear_dispatch(lim_h, lim_h_occ4, problem, pars_->i_share);
    const RhsLinearShape h_shape = h_dispatch.shape;
    if (h_shape.i_share == 0) {
      printf("Error: no launch shape of the fused hyperdiff linear kernel keeps a block resident on this GPU.\n");
      exit(1);
    }
    rhs_linear_hyper_use_occ4_ = h_dispatch.use_occ4;
    dimBlock_hyper = dim3(h_shape.i_share, h_shape.block_y, h_shape.block_z);
    dimGrid_hyper  = dim3(h_shape.grid_x, 1, 1);
    check_launch_grid(dimGrid_hyper, "Linear_GK dimGrid_hyper (linear.cu): rhs_linear_hyper", pars_->iproc, pars_->mpcom);
    sharedSize_hyper = h_shape.shared_bytes;
#ifdef __CUDACC__
    if (rhs_linear_hyper_use_occ4_) {
      checkCuda( cudaFuncSetAttribute(rhs_linear_occ4_hyper, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                      std::max(hyper_occ4_attr.maxDynamicSharedSizeBytes, static_cast<int>(sharedSize_hyper))) );
    } else {
      checkCuda( cudaFuncSetAttribute(rhs_linear_hyper, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                      std::max(hyper_attr.maxDynamicSharedSizeBytes, static_cast<int>(sharedSize_hyper))) );
    }
#endif
  }

  // launch shape of streaming_rhs: (ky, kx) on threads x and y, its grid-stride loop over (z, l) split over z
  const KxKyStrideShape s_shape = choose_kxky_stride_shape(
    {prop.multiProcessorCount, prop.warpSize, prop.maxThreadsDim[2], MAX_BLOCK_DIM_YZ},
    {grids_->Naky, grids_->Nakx, grids_->Nz*grids_->Nl});
  dBs = dim3(s_shape.block_x, s_shape.block_y, s_shape.block_z);
  dGs = dim3(s_shape.grid_x, s_shape.grid_y, s_shape.grid_z);

  nn1 = grids_->NakyNakxNz;      nt1 = min(grids_->NakyNakxNz, WARPSIZE) ;   nb1 = 1 + (nn1-1)/nt1;
  nn2 = grids_->Nl;              nt2 = min(grids_->Nl, 8 )      ;   nb2 = 1 + (nn2-1)/nt2;
  nn3 = grids_->Nm;              nt3 = 1      ;   nb3 = 1 + (nn3-1)/nt3;

  dimBlockh = dim3(nt1, nt2, nt3);
  dimGridh  = dim3(nb1, nb2, nb3);
  // hypercollisions_kz runs on dimGridh only without GradParallelLinked (with it, hypercollisions_kz_linked runs on dGh_l
  // or the term is in its k_z operator)
  const bool kz_on_h = pars_->hypercollisions_kz && !linked_par;
  if (pars_->hypercollisions_const || kz_on_h || pars_->hyper)
    check_launch_grid(dimGridh, kz_on_h ? "Linear_GK dimGridh (linear.cu): hypercollisions, hypercollisions_kz, hyperdiff"
                                        : "Linear_GK dimGridh (linear.cu): hypercollisions, hyperdiff",
                      pars_->iproc, pars_->mpcom);

  if (!linked_par) {
    if (grids_->Nz > 1) check_launch_grid(dGs, "Linear_GK dGs (linear.cu): streaming_rhs", pars_->iproc, pars_->mpcom);
  } else {
    // the chain producers of the base's path, for a species of this rank that takes it (parallel_flows.h): chain
    // points x z x their moments (chain_producer_launch, linked_chains.h). The k_z operator's launches are
    // GradParallelLinked's, which checks them.
    const auto producer = [&](int n_moments, int max_moments_per_thread, dim3& grid, dim3& block) {
      const ChainProducerLaunch c = chain_producer_launch(grids_->Naky*grids_->Nakx, grids_->Nz, n_moments,
        max_moments_per_thread, prop.multiProcessorCount*prop.maxThreadsPerMultiProcessor, MAX_BLOCK_DIM_YZ);
      block = dim3(c.block_x, c.block_y, c.block_z);
      grid = dim3(c.grid_x, c.grid_y, c.grid_z);
    };
    if (flows.base_streaming) {
      producer(grids_->Nmoms, streaming_rhs_linked_moments_per_thread, dGs_l, dBs_l);
      check_launch_grid(dGs_l, "Linear_GK dGs_l (linear.cu): streaming_rhs_linked", pars_->iproc, pars_->mpcom);
      const HermiteInteriorRange range = hermite_interior_range(grids_->m_lo, grids_->Nm, grids_->Nm_glob, 1);
      if (!range.empty() && range.count() < grids_->Nm) {
        producer(range.count() * grids_->Nl, streaming_rhs_linked_moments_per_thread, dGs_l_int, dBs_l_int);
        producer((grids_->Nm - range.count()) * grids_->Nl, streaming_rhs_linked_moments_per_thread,
                 dGs_l_bnd, dBs_l_bnd);
      }
    }
    if (flows.base_hyper_kz) {
      producer(linked_par->abs_dz_chains().count, hypercollisions_kz_linked_moments_per_thread, dGh_l, dBh_l);
      check_launch_grid(dGh_l, "Linear_GK dGh_l (linear.cu): hypercollisions_kz_linked", pars_->iproc, pars_->mpcom);
    }
  }
}

Linear_GK::~Linear_GK()
{
  if (closures) delete closures;
  if (grad_par) delete grad_par;

  if (favg)       cudaFree(favg);
  if (df)         cudaFree(df);
  if (s01)        cudaFree(s01);
  if (s10)        cudaFree(s10);
  if (s11)        cudaFree(s11);
  if (zero_conservation_bar_) {
    free_if_unowned(zero_conservation_bar_, false);
  } else {
    free_if_unowned(upar_bar, bars_scratch_owned_);
    free_if_unowned(uperp_bar, bars_scratch_owned_);
    free_if_unowned(t_bar, bars_scratch_owned_);
  }
  if (vol_fac)    cudaFree(vol_fac);
  if (tmpG) delete tmpG;
  if (kz_no_streaming) cudaFree(kz_no_streaming);
}

// nu of the kz hypercollision term -nu m^p |kz| g (p = p_hyper_m) of a species of thermal speed vt
float Linear_GK::nu_hyper_kz(float vt) const
{
  float M = (float) grids_->Nm_glob-1;
  float p = (float) pars_->p_hyper_m;
  return pars_->nu_hyper_m*(p + 0.5)/powf(M, p + 0.5)*2.3*vt*abs(geo_->gradpar);
}

// rhs's dt terms (LinearDtTerms) from the dt a step's dt kernel stored in device memory: one thread
__global__ void linear_dt_terms_kernel(const double* dt, float damp_ends_amp, float nu, LinearDtTerms* out)
{
  *out = linear_dt_terms(damp_ends_amp, nu, *dt);
}

namespace {

// Inline FP32 complex arithmetic matching device_funcs.cu's inlined operators so NVCC emits the exact same FMUL/FFMA
// contraction as device_funcs.cu::streaming_term (0-ULP bit-identical, verified by GPU memcmp test).
__device__ __forceinline__ cuComplex stream_cadd(cuComplex a, cuComplex b)
{
  return make_cuComplex(a.x + b.x, a.y + b.y);
}

__device__ __forceinline__ cuComplex stream_csub(cuComplex a, cuComplex b)
{
  return make_cuComplex(a.x - b.x, a.y - b.y);
}

__device__ __forceinline__ cuComplex stream_cmul(float s, cuComplex a)
{
  return make_cuComplex(s * a.x, s * a.y);
}

__device__ __forceinline__ cuComplex stream_cmul(cuComplex a, float s)
{
  return make_cuComplex(a.x * s, a.y * s);
}

__device__ __forceinline__ cuComplex streaming_term_exact(
    cuComplex rhs, const cuComplex* __restrict__ g, int m, int nm_glob_val, std::ptrdiff_t mp1, std::ptrdiff_t mm1,
    unsigned int l, cuComplex phi_, cuComplex apar_, cuComplex bpar_, float b_s, float zt_, float vt_, float gradpar)
{
  cuComplex gmp1 = make_cuComplex(0.f, 0.f);
  cuComplex gmm1 = make_cuComplex(0.f, 0.f);
  if (m > 0) gmm1 = g[mm1];
  if (m < nm_glob_val - 1) gmp1 = g[mp1];

  rhs = stream_csub(rhs, stream_cmul(stream_cmul(vt_, stream_cadd(stream_cmul(sqrtf(static_cast<float>(m + 1)), gmp1),
                                                                  stream_cmul(sqrtf(static_cast<float>(m)), gmm1))),
                                     gradpar));

  if (m == 1) {
    rhs = stream_csub(
        stream_csub(rhs, stream_cmul(stream_cmul(stream_cmul(stream_cmul(Jflr(static_cast<int>(l), b_s), phi_), zt_), vt_), gradpar)),
        stream_cmul(stream_cmul(stream_cmul(JflrB(static_cast<int>(l), b_s), bpar_), vt_), gradpar));
  }
  if (m == 0) {
    rhs = stream_cadd(
        rhs, stream_cmul(stream_cmul(stream_cmul(stream_cmul(stream_cmul(Jflr(static_cast<int>(l), b_s), apar_), zt_), vt_), vt_), gradpar));
  }
  if (m == 2) {
    rhs = stream_cadd(
        rhs, stream_cmul(stream_cmul(stream_cmul(stream_cmul(stream_cmul(sqrtf(2.f) * Jflr(static_cast<int>(l), b_s), apar_), zt_), vt_), vt_), gradpar));
  }
  return rhs;
}

}  // namespace

__global__ void __launch_bounds__(256) streaming_rhs_linked_interior(
    const cuComplex* __restrict__ g, const cuComplex* __restrict__ phi, const cuComplex* __restrict__ apar,
    const cuComplex* __restrict__ bpar, const float* __restrict__ kperp2, float gradpar, specie sp,
    LinkedChainsOut out, int naky, int nakx, int nz, int nl, int m_lo, int nm_glob, int m_local_lo, int m_local_hi)
{
  const unsigned int k = threadIdx.x + blockIdx.x * blockDim.x;
  const unsigned int idz = threadIdx.y + blockIdx.y * blockDim.y;
  if (k < static_cast<unsigned int>(naky * nakx) && idz < static_cast<unsigned int>(nz)) {
    const unsigned int idy = k % static_cast<unsigned int>(naky);
    const unsigned int idx = k / static_cast<unsigned int>(naky);
    const ChainLine line = chain_line(nz, out.p_map[k], out.nLinks_map[k], out.n_map[k], out.nChains_map[k]);
    cuComplex* __restrict__ chain = out.G_linked[out.c_map[k]] + line.offset;
    const bool streams = !(idx == 0 && idy == 0);
    const unsigned int idxyz = idy + static_cast<unsigned int>(naky) * (idx + static_cast<unsigned int>(nakx) * idz);
    const cuComplex phi_ = phi[idxyz];
    const cuComplex apar_ = apar[idxyz];
    const cuComplex bpar_ = bpar[idxyz];
    const float b_s = sp.rho2 * kperp2[idxyz];
    const float zt_ = sp.zt;
    const float vt_ = sp.vt;

    const unsigned int n_moms = static_cast<unsigned int>((m_local_hi - m_local_lo) * nl);
    const unsigned int idlm_base = static_cast<unsigned int>(m_local_lo * nl);
    const std::ptrdiff_t mom_stride = static_cast<std::ptrdiff_t>(naky) * nakx * nz * nl;
    for (unsigned int off = threadIdx.z + blockIdx.z * blockDim.z; off < n_moms; off += blockDim.z * gridDim.z) {
      const unsigned int idlm = idlm_base + off;
      const MomentLM lm = moment_lm(idlm, nl);
      const unsigned int l = lm.l;
      const int m_local = static_cast<int>(lm.m_local);
      const int m = m_local + m_lo;
      const unsigned int idzl = idz + static_cast<unsigned int>(nz) * l;
      const std::ptrdiff_t base = static_cast<std::ptrdiff_t>(idy) +
          static_cast<std::ptrdiff_t>(naky) * (static_cast<std::ptrdiff_t>(idx) +
              static_cast<std::ptrdiff_t>(nakx) * static_cast<std::ptrdiff_t>(idzl));
      const std::ptrdiff_t cur = base + mom_stride * m_local;
      cuComplex rhs = make_cuComplex(0.f, 0.f);
      if (streams) rhs = streaming_term_exact(rhs, g, m, nm_glob, cur + mom_stride, cur - mom_stride, l, phi_, apar_, bpar_, b_s, zt_, vt_, gradpar);
      chain[chain_word(line, idz, idlm)] = rhs;
    }
  }
}

__global__ void __launch_bounds__(256) streaming_rhs_linked_boundary(
    const cuComplex* __restrict__ g, const cuComplex* __restrict__ phi, const cuComplex* __restrict__ apar,
    const cuComplex* __restrict__ bpar, const float* __restrict__ kperp2, float gradpar, specie sp,
    LinkedChainsOut out, int naky, int nakx, int nz, int nl, int m_lo, int nm_glob,
    int m_first, int m_second, int n_bnd)
{
  const unsigned int k = threadIdx.x + blockIdx.x * blockDim.x;
  const unsigned int idz = threadIdx.y + blockIdx.y * blockDim.y;
  if (k < static_cast<unsigned int>(naky * nakx) && idz < static_cast<unsigned int>(nz)) {
    const unsigned int idy = k % static_cast<unsigned int>(naky);
    const unsigned int idx = k / static_cast<unsigned int>(naky);
    const ChainLine line = chain_line(nz, out.p_map[k], out.nLinks_map[k], out.n_map[k], out.nChains_map[k]);
    cuComplex* __restrict__ chain = out.G_linked[out.c_map[k]] + line.offset;
    const bool streams = !(idx == 0 && idy == 0);
    const unsigned int idxyz = idy + static_cast<unsigned int>(naky) * (idx + static_cast<unsigned int>(nakx) * idz);
    const cuComplex phi_ = phi[idxyz];
    const cuComplex apar_ = apar[idxyz];
    const cuComplex bpar_ = bpar[idxyz];
    const float b_s = sp.rho2 * kperp2[idxyz];
    const float zt_ = sp.zt;
    const float vt_ = sp.vt;

    const unsigned int unl = static_cast<unsigned int>(nl);
    const unsigned int n_moms = static_cast<unsigned int>(n_bnd * nl);
    const std::ptrdiff_t mom_stride = static_cast<std::ptrdiff_t>(naky) * nakx * nz * nl;
    for (unsigned int off = threadIdx.z + blockIdx.z * blockDim.z; off < n_moms; off += blockDim.z * gridDim.z) {
      const unsigned int l = off % unl;
      const int m_local = (off < unl) ? m_first : m_second;
      const unsigned int idlm = l + unl * static_cast<unsigned int>(m_local);
      const int m = m_local + m_lo;
      const unsigned int idzl = idz + static_cast<unsigned int>(nz) * l;
      const std::ptrdiff_t base = static_cast<std::ptrdiff_t>(idy) +
          static_cast<std::ptrdiff_t>(naky) * (static_cast<std::ptrdiff_t>(idx) +
              static_cast<std::ptrdiff_t>(nakx) * static_cast<std::ptrdiff_t>(idzl));
      const std::ptrdiff_t cur = base + mom_stride * m_local;
      cuComplex rhs = make_cuComplex(0.f, 0.f);
      if (streams) rhs = streaming_term_exact(rhs, g, m, nm_glob, cur + mom_stride, cur - mom_stride, l, phi_, apar_, bpar_, b_s, zt_, vt_, gradpar);
      chain[chain_word(line, idz, idlm)] = rhs;
    }
  }
}

__global__ void __launch_bounds__(512) streaming_rhs_interior(
    const cuComplex* __restrict__ g, const cuComplex* __restrict__ phi, const cuComplex* __restrict__ apar,
    const cuComplex* __restrict__ bpar, const float* __restrict__ kperp2, float gradpar, specie sp,
    cuComplex* __restrict__ rhs_par, int naky, int nakx, int nz, int nl, int m_lo, int nm_glob,
    int m_local_lo, int m_local_hi)
{
  const unsigned int idy = threadIdx.x + blockIdx.x * blockDim.x;
  const unsigned int idx = threadIdx.y + blockIdx.y * blockDim.y;
  if (idx < static_cast<unsigned int>(nakx) && idy < static_cast<unsigned int>(naky) && !(idx == 0 && idy == 0)) {
    const unsigned int nzl = static_cast<unsigned int>(nz * nl);
    const std::ptrdiff_t mom_stride = static_cast<std::ptrdiff_t>(naky) * nakx * nz * nl;
    for (unsigned int idzl = threadIdx.z + blockIdx.z * blockDim.z; idzl < nzl; idzl += blockDim.z * gridDim.z) {
      const unsigned int idz = idzl % static_cast<unsigned int>(nz);
      const unsigned int l = idzl / static_cast<unsigned int>(nz);
      const unsigned int idxyz = idy + static_cast<unsigned int>(naky) * (idx + static_cast<unsigned int>(nakx) * idz);

      const cuComplex phi_ = phi[idxyz];
      const cuComplex apar_ = apar[idxyz];
      const cuComplex bpar_ = bpar[idxyz];
      const float b_s = sp.rho2 * kperp2[idxyz];
      const float zt_ = sp.zt;
      const float vt_ = sp.vt;

      const std::ptrdiff_t base = static_cast<std::ptrdiff_t>(idy) +
          static_cast<std::ptrdiff_t>(naky) * (static_cast<std::ptrdiff_t>(idx) +
              static_cast<std::ptrdiff_t>(nakx) * static_cast<std::ptrdiff_t>(idzl));
      for (int m_local = m_local_lo; m_local < m_local_hi; ++m_local) {
        const int m = m_local + m_lo;
        const std::ptrdiff_t cur = base + mom_stride * m_local;
        rhs_par[cur] = streaming_term_exact(rhs_par[cur], g, m, nm_glob, cur + mom_stride, cur - mom_stride, l, phi_, apar_, bpar_, b_s, zt_, vt_, gradpar);
      }
    }
  }
}

__global__ void __launch_bounds__(512) streaming_rhs_boundary(
    const cuComplex* __restrict__ g, const cuComplex* __restrict__ phi, const cuComplex* __restrict__ apar,
    const cuComplex* __restrict__ bpar, const float* __restrict__ kperp2, float gradpar, specie sp,
    cuComplex* __restrict__ rhs_par, int naky, int nakx, int nz, int nl, int m_lo, int nm_glob,
    int m_first, int m_second, int n_bnd)
{
  const unsigned int idy = threadIdx.x + blockIdx.x * blockDim.x;
  const unsigned int idx = threadIdx.y + blockIdx.y * blockDim.y;
  if (idx < static_cast<unsigned int>(nakx) && idy < static_cast<unsigned int>(naky) && !(idx == 0 && idy == 0)) {
    const unsigned int nzl = static_cast<unsigned int>(nz * nl);
    const std::ptrdiff_t mom_stride = static_cast<std::ptrdiff_t>(naky) * nakx * nz * nl;
    for (unsigned int idzl = threadIdx.z + blockIdx.z * blockDim.z; idzl < nzl; idzl += blockDim.z * gridDim.z) {
      const unsigned int idz = idzl % static_cast<unsigned int>(nz);
      const unsigned int l = idzl / static_cast<unsigned int>(nz);
      const unsigned int idxyz = idy + static_cast<unsigned int>(naky) * (idx + static_cast<unsigned int>(nakx) * idz);

      const cuComplex phi_ = phi[idxyz];
      const cuComplex apar_ = apar[idxyz];
      const cuComplex bpar_ = bpar[idxyz];
      const float b_s = sp.rho2 * kperp2[idxyz];
      const float zt_ = sp.zt;
      const float vt_ = sp.vt;

      const std::ptrdiff_t base = static_cast<std::ptrdiff_t>(idy) +
          static_cast<std::ptrdiff_t>(naky) * (static_cast<std::ptrdiff_t>(idx) +
              static_cast<std::ptrdiff_t>(nakx) * static_cast<std::ptrdiff_t>(idzl));
      for (int b = 0; b < n_bnd; ++b) {
        const int m_local = (b == 0) ? m_first : m_second;
        const int m = m_local + m_lo;
        const std::ptrdiff_t cur = base + mom_stride * m_local;
        rhs_par[cur] = streaming_term_exact(rhs_par[cur], g, m, nm_glob, cur + mom_stride, cur - mom_stride, l, phi_, apar_, bpar_, b_s, zt_, vt_, gradpar);
      }
    }
  }
}

// GRhs = the linear terms. Precondition: GRhs is zero on entry (the time steppers zero it right before the call); the
// streaming term and its kz derivative start from that zero. With GradParallelLinked, a species that takes the k_z
// operator (parallel_flows.h) gets the parallel terms from it, written without reading GRhs (order A) or, after a
// closure that replaces moments, added to GRhs (order B); every other species takes the base's path, which writes the
// streaming term's chains without reading GRhs. Every launch of rhs itself is on stream, and so are its calls into
// GradParallelLinked and the chain grid's tail; the helpers that take no stream (closures, hyperz, the NTFT and local
// paths) run on the legacy default stream, which is why rhs_capturable() excludes them.
void Linear_GK::rhs(MomentsG* G, Fields* f, MomentsG* GRhs, StepArg<double> dt, cudaStream_t stream) {

  // the floats that depend on dt, as the kernels below take them: by value, or (dt in device memory) computed from it
  // on stream into dt_terms_ when a kernel reads one (the end damping, the const hypercollisions), and read there
  const bool damp_ends = !pars_->boundary_option_periodic && !pars_->local_limit;
  const float nu_lm = G->species->vt/pars_->vtmax*pars_->nu_hyper_lm;
  const LinearDtTerms terms = dt.on_device() ? LinearDtTerms{} : linear_dt_terms(pars_->damp_ends_amp, nu_lm, dt.value);
  const LinearDtTerms* terms_at = dt.on_device() ? dt_terms_.get() : nullptr;

  const bool streaming = grids_->Nz > 1;
  const bool kz_species = kz_operator && kz_operator_species(G->species->vt, kz_main_ion);
  const bool kz_after_closure = kz_species && kz_no_streaming != nullptr;
  const bool chain_tail = (linked_par || ntft_par) && !kz_species;
  const bool hyper_kz = pars_->hypercollisions_kz && !kz_species;

  // Bit-identical interior/ghost overlap: when an async NCCL ghost exchange is still in flight on G->syncStream and
  // overlap is enabled, issue all ghost-free work (Phase 1) before waiting on G->finished_sync on `stream` (zero host
  // blocking, graph-capturable), then issue boundary and ghost-dependent work (Phase 2). When GX_MGPU_OVERLAP=0, wait
  // immediately before any linear work so the kernel order matches baseline identically.
  const bool overlap_pending = G->sync_pending();
  const bool overlap_active = overlap_pending && grids_->mgpu_overlap_enabled;
  if (overlap_pending && !overlap_active) {
    G->wait_sync(stream);
  }

  // Phase 1 (ghost-free): dt terms
  if (terms_at && (damp_ends || pars_->hypercollisions_const))
    linear_dt_terms_kernel <<< 1, 1, 0, stream >>> (dt.at, pars_->damp_ends_amp, nu_lm, dt_terms_.get());

  // Phase 1 (ghost-free) or Phase 2 (deferred if conservation_terms reads ghost slabs): conservation terms
  int nn1 = grids_->NakyNakxNz;  int nt1 = min(nn1, 256);  int nb1 = 1 + (nn1-1)/nt1;
  const bool do_conservation = pars_->collisions && pars_->coll_conservation;
  const bool defer_conservation = do_conservation && overlap_active
      && conservation_terms_reads_ghosts(grids_->m_lo, grids_->Nm, grids_->m_ghost, grids_->Nl);
  if (do_conservation && !defer_conservation)
    conservation_terms <<< nb1, nt1, 0, stream >>>
        (upar_bar, uperp_bar, t_bar, G->G(), f->phi, f->apar, f->bpar, geo_->kperp2, *(G->species));

  // Phase 1 (ghost-free): HB_hyper field-only precompute (reads f->phi only; writes Linear_GK's own buffers)
  bool hb_precomputed = false;
  if (pars_->HB_hyper && overlap_active) {
    int nt_hb = min(128, grids_->Nakx);
    int nb_hb = 1 + (grids_->NakyNakx - 1) / nt_hb;
    fieldlineaverage <<< nb_hb, nt_hb, 0, stream >>> (favg, df, f->phi, vol_fac);
    get_s01 <<< 1, 1, 0, stream >>> (s01, favg, grids_->kx, pars_->w_osc);
    nt_hb = min(128, grids_->Nz);
    nb_hb = 1 + (grids_->Nz - 1) / nt_hb;
    get_s1 <<< nb_hb, nt_hb, 0, stream >>> (s10, s11, grids_->kx, grids_->ky, df, pars_->w_osc);
    hb_precomputed = true;
  }

  // Phase 1 (ghost-free): interior Hermite moments of free-streaming (radius 1 stencil strictly inside [0, Nm))
  const HermiteInteriorRange stream_interior =
      (overlap_active && !kz_species && streaming)
          ? hermite_interior_range(grids_->m_lo, grids_->Nm, grids_->Nm_glob, 1)
          : HermiteInteriorRange{0, 0};
  const bool split_streaming = !stream_interior.empty() && stream_interior.count() < grids_->Nm;
  if (split_streaming) {
    if (linked_par) {
      streaming_rhs_linked_interior <<< dGs_l_int, dBs_l_int, 0, stream >>> (
          G->G(), f->phi, f->apar, f->bpar, geo_->kperp2, geo_->gradpar, *(G->species),
          linked_par->dz_chains(), grids_->Naky, grids_->Nakx, grids_->Nz, grids_->Nl,
          grids_->m_lo, grids_->Nm_glob, stream_interior.lo, stream_interior.hi);
    } else {
      streaming_rhs_interior <<< dGs, dBs, 0, stream >>> (
          G->G(), f->phi, f->apar, f->bpar, geo_->kperp2, geo_->gradpar, *(G->species),
          GRhs->G(), grids_->Naky, grids_->Nakx, grids_->Nz, grids_->Nl,
          grids_->m_lo, grids_->Nm_glob, stream_interior.lo, stream_interior.hi);
    }
  }

  // Phase 1 (ghost-free): !linked_par hypercollisions_kz reads interior G only and writes dedicated tmpG
  bool hyper_kz_precomputed = false;
  if (hyper_kz && !linked_par && overlap_active) {
    const float p = static_cast<float>(pars_->p_hyper_m);
    const float nu_hyp_m = nu_hyper_kz(G->species->vt);
    hypercollisions_kz <<< dimGridh, dimBlockh, 0, stream >>> (G->G(), nu_hyp_m, p, tmpG->G());
    hyper_kz_precomputed = true;
  }

  // Device-side event wait joining syncStream into `stream` before any ghost-dependent Phase 2 kernel runs
  if (overlap_active) {
    G->wait_sync(stream);
  }

  // Phase 2 (ghost-dependent): deferred conservation_terms
  if (defer_conservation)
    conservation_terms <<< nb1, nt1, 0, stream >>>
        (upar_bar, uperp_bar, t_bar, G->G(), f->phi, f->apar, f->bpar, geo_->kperp2, *(G->species));

  // Free-streaming requires parallel FFTs, so do that first. With GradParallelLinked, for a species that takes it
  // (kz_species), the streaming term and the kz hypercollision term are one k_z-space operator (one transform pair per
  // class), with the end damping of the linked boundary folded into its scatter (KZ-07), which writes GRhs here (order
  // A). With a closure that replaces moments (Beer 4+2) it runs after the closure instead and adds to GRhs (order B), so
  // that the closure's zero erases only what the base's erased: the operator drops those moments' streaming term, and
  // their kz hypercollision term and end damping survive, as in the base, which added both after the closure. Every
  // other species takes the base's path: the term goes straight into the chains that dz transforms, with no
  // grid-layout copy, and the dissipation tail damps the ends at the end.
  const auto kz_parallel_terms = [&](bool accumulate) {
    const float vt = G->species->vt;
    // amp as the dissipation tail takes it (LinearDtTerms)
    const KzParallelTerms t = {vt, geo_->gradpar, pars_->hypercollisions_kz ? nu_hyper_kz(vt) : 0.f,
                               pars_->p_hyper_m, streaming, pars_->hypercollisions_kz, kz_no_streaming, accumulate,
                               damp_ends, pars_->damp_ends_widthfrac, terms.damp_amp};
    linked_par->parallel_terms(G->G(), f->phi, f->apar, f->bpar, geo_->kperp2, *(G->species), t, GRhs->G(), stream,
                               terms_at && damp_ends ? &terms_at->damp_amp : nullptr);
  };
  if (kz_species) {
    if (!kz_after_closure) kz_parallel_terms(false);
  } else if(streaming) {
    if (split_streaming) {
      const bool has_lo = stream_interior.lo > 0;
      const bool has_hi = stream_interior.hi < grids_->Nm;
      const int m_first = has_lo ? 0 : (grids_->Nm - 1);
      const int m_second = has_hi ? (grids_->Nm - 1) : 0;
      const int n_bnd = (has_lo ? 1 : 0) + (has_hi ? 1 : 0);
      if (linked_par) {
        streaming_rhs_linked_boundary <<< dGs_l_bnd, dBs_l_bnd, 0, stream >>> (
            G->G(), f->phi, f->apar, f->bpar, geo_->kperp2, geo_->gradpar, *(G->species),
            linked_par->dz_chains(), grids_->Naky, grids_->Nakx, grids_->Nz, grids_->Nl,
            grids_->m_lo, grids_->Nm_glob, m_first, m_second, n_bnd);
        linked_par->dz_from_chains(GRhs, false, stream);
      } else {
        streaming_rhs_boundary <<< dGs, dBs, 0, stream >>> (
            G->G(), f->phi, f->apar, f->bpar, geo_->kperp2, geo_->gradpar, *(G->species),
            GRhs->G(), grids_->Naky, grids_->Nakx, grids_->Nz, grids_->Nl,
            grids_->m_lo, grids_->Nm_glob, m_first, m_second, n_bnd);
        grad_par->dz(GRhs, GRhs, false);
      }
    } else if (linked_par) {
      streaming_rhs_linked <<< dGs_l, dBs_l, 0, stream >>> (G->G(), f->phi, f->apar, f->bpar, geo_->kperp2, geo_->gradpar,
                                                            *(G->species), linked_par->dz_chains());
      linked_par->dz_from_chains(GRhs, false, stream);
    } else {
      streaming_rhs <<< dGs, dBs, 0, stream >>> (G->G(), f->phi, f->apar, f->bpar, geo_->kperp2, geo_->gradpar, *(G->species), GRhs->G());
      grad_par->dz(GRhs, GRhs, false);
    }
  }
  
  // main ion species for e-i collisions (global index, independent of species order and decomposition);
  // the kernel does not read sp_i when there is no kinetic ion species
  const bool has_main_ion = pars_->main_ion >= 0;
  const specie& sp_i = pars_->species_h[has_main_ion ? pars_->main_ion : 0];

  // Fuse k-space hyperdiffusion directly into the end of rhs_linear (bit-for-bit identical order) whenever nothing
  // writes GRhs between rhs_linear and the trailing hyperdiff pass: no HB_hyper, no closures (which also rules out
  // kz_after_closure), no hypercollisions_const, no chain_tail (which already fuses hyperdiff), and no local abs_dz.
  const bool fuse_hyper = pars_->hyper && !pars_->HB_hyper && pars_->closure_model_opt == Closure::none
                          && !pars_->hypercollisions_const && !chain_tail && !hyper_kz;

  // calculate most of the RHS
  if (fuse_hyper) {
    const float nu_hyper = static_cast<float>(pars_->p_hyper);
    if (rhs_linear_hyper_use_occ4_) {
      rhs_linear_occ4_hyper<<<dimGrid_hyper, dimBlock_hyper, sharedSize_hyper, stream>>>
          (G->G(), f->phi, f->apar, f->bpar, upar_bar, uperp_bar, t_bar,
           geo_->kperp2, geo_->cv_d, geo_->gb_d, geo_->bmag, geo_->bgrad,
           grids_->ky, *(G->species), sp_i, has_main_ion, GRhs->G(), pars_->ei_colls,
           pars_->rhoc, pars_->g_pvg(), geo_->RBzeta, geo_->qsf,
           grids_->kx, nu_hyper, pars_->D_hyper);
    } else {
      rhs_linear_hyper<<<dimGrid_hyper, dimBlock_hyper, sharedSize_hyper, stream>>>
          (G->G(), f->phi, f->apar, f->bpar, upar_bar, uperp_bar, t_bar,
           geo_->kperp2, geo_->cv_d, geo_->gb_d, geo_->bmag, geo_->bgrad,
           grids_->ky, *(G->species), sp_i, has_main_ion, GRhs->G(), pars_->ei_colls,
           pars_->rhoc, pars_->g_pvg(), geo_->RBzeta, geo_->qsf,
           grids_->kx, nu_hyper, pars_->D_hyper);
    }
  } else if (rhs_linear_use_occ4_) {
    rhs_linear_occ4<<<dimGrid, dimBlock, sharedSize, stream>>>
        (G->G(), f->phi, f->apar, f->bpar, upar_bar, uperp_bar, t_bar,
         geo_->kperp2, geo_->cv_d, geo_->gb_d, geo_->bmag, geo_->bgrad,
         grids_->ky, *(G->species), sp_i, has_main_ion, GRhs->G(), pars_->ei_colls,
         pars_->rhoc, pars_->g_pvg(), geo_->RBzeta, geo_->qsf);
  } else {
    rhs_linear<<<dimGrid, dimBlock, sharedSize, stream>>>
        (G->G(), f->phi, f->apar, f->bpar, upar_bar, uperp_bar, t_bar,
         geo_->kperp2, geo_->cv_d, geo_->gb_d, geo_->bmag, geo_->bgrad,
         grids_->ky, *(G->species), sp_i, has_main_ion, GRhs->G(), pars_->ei_colls,
         pars_->rhoc, pars_->g_pvg(), geo_->RBzeta, geo_->qsf);
  }

  // hyper model by Hammett and Belli
  if (pars_->HB_hyper) {
    if (!hb_precomputed) {
      int nt_hb = min(128, grids_->Nakx);
      int nb_hb = 1 + (grids_->NakyNakx-1)/nt_hb;
      fieldlineaverage <<< nb_hb, nt_hb, 0, stream >>> (favg, df, f->phi, vol_fac);
      get_s01 <<< 1, 1, 0, stream >>> (s01, favg, grids_->kx, pars_->w_osc);
      nt_hb = min(128, grids_->Nz);
      nb_hb = 1 + (grids_->Nz-1)/nt_hb;
      get_s1 <<< nb_hb, nt_hb, 0, stream >>> (s10, s11, grids_->kx, grids_->ky, df, pars_->w_osc);
    }
    HB_hyper <<< dG_all, dB_all, 0, stream >>> (G->G(), s01, s10, s11,
				     grids_->kx, grids_->ky, pars_->D_HB, pars_->p_HB, GRhs->G());
  }
  
  // closures
  switch (pars_->closure_model_opt) {
  case Closure::none : break;
  case Closure::beer42 : closures->apply_closures(G, GRhs); break;
  case Closure::smithperp : closures->apply_closures(G, GRhs); break;
  case Closure::smithpar : closures->apply_closures(G, GRhs); break;
  }

  // hypercollisions with const coefficient
  if(pars_->hypercollisions_const) {
    if (terms_at) hypercollisions<<<dimGridh,dimBlockh,0,stream>>>(G->G(), pars_->nu_hyper_l, pars_->nu_hyper_m,
                                                                   &terms_at->nu_hyper_lm, pars_->p_hyper_l,
                                                                   pars_->p_hyper_m, pars_->p_hyper_lm, GRhs->G(),
                                                                   G->species->vt);
    else hypercollisions<<<dimGridh,dimBlockh,0,stream>>>(G->G(), pars_->nu_hyper_l, pars_->nu_hyper_m,
                                                          terms.nu_hyper_lm, pars_->p_hyper_l, pars_->p_hyper_m,
                                                          pars_->p_hyper_lm, GRhs->G(), G->species->vt);
  }

  // order B: the k_z operator after the closure, added to GRhs
  if (kz_after_closure) kz_parallel_terms(true);

  // hypercollisions with coefficient propto kz (for a species that takes the k_z operator: in it, above). With
  // chain_tail, |d/dz| of the source stays in the chains, and the dissipation tail adds it to GRhs.
  if(hyper_kz) {
    float p = (float) pars_->p_hyper_m;
    float nu_hyp_m = nu_hyper_kz(G->species->vt);
    if (linked_par) {
      // the source of the moments m >= abs_dz_m_min (chain_fft_plans.h), the only ones abs_dz transforms, straight into
      // the chains
      hypercollisions_kz_linked<<<dGh_l, dBh_l, 0, stream>>>(G->G(), nu_hyp_m, p, linked_par->abs_dz_chains());
      linked_par->abs_dz_transform(stream);
    } else {
      // hypercollisions_kz overwrites every element of the moments m >= abs_dz_m_min and nothing else writes tmpG, so
      // its lower moments (and ghosts) keep the zeros of its construction, which GradParallelNTFT's abs_dz reads
      if (!hyper_kz_precomputed) {
        hypercollisions_kz<<<dimGridh, dimBlockh, 0, stream>>>(G->G(), nu_hyp_m, p, tmpG->G());
      }
      if (ntft_par) ntft_par->abs_dz_transform(tmpG);
      else grad_par->abs_dz(tmpG, GRhs);
    }
  }

  if (chain_tail) {
    // In the order of the separate passes it replaces (ChainGridTail): the chains' |d/dz| of the kz hypercollision
    // source (its moments from abs_dz_chains().first on, linked; every moment, NTFT), hyperdiffusion in k-space, and
    // the end damping of the linked boundary near the ends of the extended domain.
    ChainGridTail t = {};
    t.chains_first = !hyper_kz ? grids_->Nmoms : linked_par ? linked_par->abs_dz_chains().first : 0;
    t.accumulate = true;
    t.scale = 1.0;
    t.hyper = pars_->hyper;
    t.kx = grids_->kx;
    t.ky = grids_->ky;
    t.p_hyper = pars_->p_hyper;
    t.D_hyper = pars_->D_hyper;
    t.damp = damp_ends;
    t.amp = terms.damp_amp;
    if (pars_->hyperz) {
      // hyperz's accumulate lies between hyperdiffusion and the end damping: two passes around it. dt is a value here:
      // hyperz makes rhs_capturable() false, so step_parts_capturable() is false and no StepDt exists to pass a device
      // dt (with one, t.amp would be terms' zero)
      tail_grid->tail_around(t, [&]() { grad_par->hyperz(G, GRhs, pars_->nu_hyper_z, true); }, G->G(), f->phi,
                             f->apar, f->bpar, geo_->kperp2, *(G->species), GRhs->G());
    } else {
      tail_grid->tail(t, G->G(), f->phi, f->apar, f->bpar, geo_->kperp2, *(G->species), GRhs->G(), stream,
                      terms_at && damp_ends ? &terms_at->damp_amp : nullptr);
    }
  } else {
    // a species on the k_z operator (its |d/dz| and end damping are in parallel_terms, above) or the local limit (no
    // chains, no end damping): hyper in k-space (already fused into rhs_linear when fuse_hyper is true)
    if(pars_->hyper && !fuse_hyper) hyperdiff <<<dimGridh,dimBlockh,0,stream>>>(G->G(), grids_->kx, grids_->ky,
                                                                                pars_->p_hyper, pars_->D_hyper, GRhs->G());

    if(pars_->hyperz) grad_par->hyperz(G, GRhs, pars_->nu_hyper_z, true);
  }
}

bool Linear_GK::rhs_capturable() const
{
  // use_fft_callbacks: cuFFT refuses graphs of legacy load callbacks on out-of-place transforms from CUDA 11.8 on
  // (cuFFT docs, "CUDA Graphs Support"). GX's linked callbacks are in-place store callbacks, but a refused capture
  // would end the run at cudaStreamEndCapture, so callbacks keep the uncaptured step. Read here, after
  // GradParallelLinked may have turned the flag off (a class with a prime factor >= 127).
  return linked_par != nullptr && closures == nullptr && !pars_->hyperz && !pars_->use_fft_callbacks;
}

void Linear_GK::get_max_frequency(double *omega_max)
{
  // estimate max linear frequency from kz_max*vpar_max*vt_max + omegad_max, with omegad_max ~ 2*tz_max*(kx_max+ky_max)*vpar_max^2/R

  if (geo_->shat == 0.0) {
    omega_max[0] = pars_->tzmax*grids_->kx_max
      * (grids_->vpar_max*grids_->vpar_max*abs(geo_->cvdrift0_max) + grids_->muB_max*abs(geo_->gbdrift0_max));
  } else {
    if (pars_->nonTwist) {
      omega_max[0] = pars_->tzmax*(grids_->kx_max + grids_->m0_max / pars_->x0)
        * (grids_->vpar_max*grids_->vpar_max*abs(geo_->cvdrift0_max) + grids_->muB_max*abs(geo_->gbdrift0_max));
    } else {
      omega_max[0] = pars_->tzmax*grids_->kx_max/abs(geo_->shat)
        * (grids_->vpar_max*grids_->vpar_max*abs(geo_->cvdrift0_max) + grids_->muB_max*abs(geo_->gbdrift0_max));
    }
  }
  omega_max[1] = pars_->tzmax*grids_->ky_max*
    (grids_->vpar_max*grids_->vpar_max*geo_->cvdrift_max + grids_->muB_max*geo_->gbdrift_max);
  if(pars_->linear && pars_->etamax < 1e5) {omega_max[1] = (omega_max[1] + grids_->ky_max*
	     (1 + pars_->etamax*(grids_->vpar_max*grids_->vpar_max/2 + grids_->muB_max - 1.5)));}
  // parallel-velocity-gradient drive: frequency ky |P| x with P = I |q| g_pvg/(rhoc vt B) (see rhs_linear)
  if(pars_->g_pvg() != 0.0) omega_max[1] += grids_->ky_max*grids_->vpar_max
    * abs(geo_->RBzeta*geo_->qsf*pars_->g_pvg())/(pars_->rhoc*pars_->vtmin*geo_->bmag_min);
  float beta = pars_->beta;
  float nte = pars_->ne*pars_->Te;
  float mime = pars_->vtmax*pars_->vtmax/pars_->vtmin/pars_->vtmin;
  float kperprho2 = grids_->kperp_min*grids_->kperp_min/geo_->bmag_max/geo_->bmag_max;
  // omega_H needs more than one species and a nonzero k_perp bound (kperp_min = 0: no evolved axis, or a zero spacing)
  const bool omega_H = pars_->nspec_in > 1 && grids_->kperp_min > 0;
  omega_max[2] = pars_->vtmax*grids_->kz_max*abs(geo_->gradpar) * 
                 fmax(grids_->vpar_max, omega_H ? 1/sqrt(beta*nte/2*mime + kperprho2): 0.);
}

//==========================================
// Linear_KREHM
// object for handling linear terms in KREHM
//==========================================
Linear_KREHM::Linear_KREHM(Parameters* pars, Grids* grids, Geometry* geo) :
  pars_(pars), grids_(grids), geo_(geo),
  closures(nullptr), grad_par(nullptr)
{
  // set up parallel ffts
  if(pars_->local_limit) {
    DEBUGPRINT("Using local limit for grad parallel.\n");
    grad_par = new GradParallelLocal(grids_);
  }
  // No GradParallelPeriodic branch here: see the note in Linear_GK's constructor above --
  // boundary_option_periodic is served by GradParallelLinked with nLinks = 1.
  else {
    DEBUGPRINT("Using twist-and-shift for grad parallel.\n");
    grad_par = new GradParallelLinked(pars_, grids_);
  }
 
  switch (pars_->closure_model_opt)
  {
    case Closure::none      :
      // OK, no closure specified, no need to print anything
      break;
    default:
      // A closure was specified, but we aren't using it, best to inform the user.
      fprintf(stderr, "Ignoring closure option. Closures not supported for KREHM");
      break;
    case Closure::smithpar  :
      DEBUGPRINT("Initializing Smith parallel closures\n");
      //closures = new SmithPar(pars_, grids_, geo_, grad_par);
      break;
  }
  
  int nn1 = grids_->Naky;  int nt1 = min(nn1, 16);   int nb1 = 1 + (nn1-1)/nt1;
  int nn2 = grids_->Nakx;  int nt2 = min(nn2,  4);   int nb2 = 1 + (nn2-1)/nt2;
  int nn3 = grids_->Nz;    int nt3 = min(nn3,  4);   int nb3 = 1 + (nn3-1)/nt3;
  
  dBs = dim3(nt1, nt2, nt3);
  dGs = dim3(nb1, nb2, nb3);
  check_launch_grid(dGs, "Linear_KREHM dGs (linear.cu): rhs_linear_krehm, krehm_collisions", pars_->iproc, pars_->mpcom);
  
  nn1 = grids_->NakyNakxNz;      nt1 = min(grids_->NakyNakxNz, WARPSIZE) ;   nb1 = 1 + (nn1-1)/nt1;
  nn2 = 1;                       nt2 = 1;   nb2 = 1;
  nn3 = grids_->Nm;              nt3 = min(grids_->Nm, 4 );   nb3 = 1 + (nn3-1)/nt3;

  dimBlockh = dim3(nt1, nt2, nt3);
  dimGridh  = dim3(nb1, nb2, nb3);
  if (pars_->hypercollisions_const || pars_->hyper)
    check_launch_grid(dimGridh, "Linear_KREHM dimGridh (linear.cu): hypercollisions, hyperdiff", pars_->iproc, pars_->mpcom);
  
  rho_s = pars->rho_s;
  d_e = pars->d_e;
  nu_ei = pars->nu_ei;
}

Linear_KREHM::~Linear_KREHM()
{
  if (closures) delete closures;
  if (grad_par) delete grad_par;
}

void Linear_KREHM::rhs(MomentsG* G, Fields* f, MomentsG* GRhs, StepArg<double> dt_arg, cudaStream_t stream) {
  // a value: rhs_capturable() is false (Linear's default), so step_parts_capturable() is false and no StepDt exists to
  // pass a device dt (with one, this would read value's zero)
  const double dt = dt_arg.value;

  if (G->sync_pending()) G->wait_sync(stream);

  if(grids_->Nz>1) {
    rhs_linear_krehm <<< dGs, dBs >>> (G->G(), f->phi, f->apar, f->apar_ext, nu_ei, rho_s, d_e, geo_->gradpar, GRhs->G());
    grad_par->dz(GRhs, GRhs, false);
  }
  
  // closures
  switch (pars_->closure_model_opt) {
  case Closure::none : break;
  case Closure::beer42 : closures->apply_closures(G, GRhs); break;
  case Closure::smithperp : closures->apply_closures(G, GRhs); break;
  case Closure::smithpar : closures->apply_closures(G, GRhs); break;
  }

  krehm_collisions <<< dGs, dBs >>> (G->G(), f->apar, f->apar_ext, grids_->kx, grids_->ky, nu_ei, rho_s, d_e, GRhs->G());

  // hypercollisions
  if(pars_->hypercollisions_const) hypercollisions<<<dimGridh,dimBlockh>>>(G->G(),
								   0., 1./dt/pars_->nm_in, 0.,
								   1, pars_->p_hyper_m, 1, 
								   GRhs->G(), 1.);
  // hyper in k-space
  if(pars_->hyper) hyperdiff <<<dimGridh,dimBlockh>>>(G->G(), grids_->kx, grids_->ky,
						      pars_->p_hyper, pars_->D_hyper/dt, GRhs->G());

}

void Linear_KREHM::get_max_frequency(double *omega_max)
{
  // estimate max linear frequency from kz_max*vpar_max
  omega_max[0] = 0.0;
  omega_max[1] = 0.0;
  omega_max[2] = fmax(rho_s/d_e*grids_->vpar_max*grids_->kz_max, pars_->nm_in*nu_ei);
}

