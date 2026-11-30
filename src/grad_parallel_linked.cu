#include "grad_parallel.h"
#include <vector>
#include <stdlib.h>
#include "get_error.h"
#define GCHAINS <<< dG[c], dB[c], 0, stream[c] >>>

// For std::max_element
#include <algorithm>

// For std::cerr
#include <iostream>

// Included for prime factorization, needed for checking if primes > 127 are present
#include "util.h"

// The chain construction and layout
#include "linked_chains.h"

// Launch shape of the (ky, kx) x grid-stride kernels
#include "kxky_stride_shape.h"
#include "thread_index.h"
#include "kernel_limits_stop.h"
#include "element_count.h"
#include "zfft_fused.h"
#include <cstring>

namespace {
// The run's class dimensions (linked_chains::class_dims), with the k_z operator's ghost slabs on each class array for
// an instance that runs it; stops the run on a class array whose chain words pass 2^32 (FS-69)
linked_chains::ClassDims compute_linked_class_dims(const Parameters* pars, const Grids* grids, ParallelFlows flows)
{
  const int ghost_slabs = flows.kz_operator ? kz_operator_ghost_slabs(grids->m_ghost, grids->Nm_glob) : 0;
  linked_chains::ClassDims d = linked_chains::class_dims(grids->Naky, grids->Nakx, pars->jtwist, grids->Nz, grids->Nl,
                                                         grids->Nm, ghost_slabs);
  stop_on_kernel_limits(d.chain_word_limits, pars->iproc, pars->mpcom);
  return d;
}
} // namespace

void GradParallelLinked::reserve_scratch(const Parameters* pars, const Grids* grids, ParallelFlows flows,
                                         PhaseCursor& scratch)
{
  const linked_chains::ClassDims dims = compute_linked_class_dims(pars, grids, flows);
  for (int c = 0; c < dims.classes; ++c) {
    scratch.reserve<cuComplex>(dims.class_elems[c]);
  }
}

GradParallelLinked::GradParallelLinked(Parameters* pars, Grids* grids, ParallelFlows flows, PhaseCursor* scratch)
 : pars_(pars), grids_(grids), kz_operator_(flows.kz_operator), scratch_owned_(scratch != nullptr)
{
  nLinks       = nullptr;  nChains      = nullptr;
  ikxLinked_h  = nullptr;  ikyLinked_h  = nullptr;
  ikxLinked    = nullptr;  ikyLinked    = nullptr;
  kzLinked     = nullptr;  G_linked     = nullptr;  G_linked_d = nullptr;
  ikz_chains_h = nullptr;  ikz_chains   = nullptr;
  G_linked_abs_dz = nullptr;  G_linked_abs_dz_d = nullptr;
  G_linked_kz = nullptr;  G_linked_kz_d = nullptr;  dG_combine = nullptr;
  kz_combine_div = nullptr;  kz_combine_use_chunked = false;
  use_coalesced_scatter = false;  use_coalesced_abs_dz_scatter = false;
  dG           = nullptr;  dB           = nullptr;  dG_abs_dz = nullptr;
  dG_back      = nullptr;  dB_back      = nullptr;
  p_map = nullptr; n_map = nullptr; c_map = nullptr; nLinks_map = nullptr; nChains_map = nullptr;
  hyperz_cb_data = nullptr;
  chain_grid_ = nullptr;
  zfft_fused_ = nullptr;
 
  fft_plans = nullptr;

  int naky = grids_->Naky;
  int nakx = grids_->Nakx;

  linked_chains::ClassDims dims = compute_linked_class_dims(pars_, grids_, flows);
  nClasses = dims.classes;

  int *nLinks_map_h = (int*) malloc(sizeof(int)*naky*nakx);
  int *nChains_map_h = (int*) malloc(sizeof(int)*naky*nakx);
  int *n_map_h = (int*) malloc(sizeof(int)*naky*nakx);
  int *c_map_h = (int*) malloc(sizeof(int)*naky*nakx);

  nLinks   = (int*) malloc(sizeof(int)*nClasses);
  nChains  = (int*) malloc(sizeof(int)*nClasses);
  std::memcpy(nLinks, dims.links.data(), sizeof(int) * nClasses);
  std::memcpy(nChains, dims.chains.data(), sizeof(int) * nClasses);

  if (pars_->use_fft_callbacks) {
    for( int c=0; c < nClasses; c++ ) {
      std::vector<int> factors = factorize<int>( nLinks[ c ] );
      int max_prime_factor = *( std::max_element( factors.begin(), factors.end() ) );
      if( max_prime_factor >= 127 ) {
        if( pars_->iproc == 0 ) {
          std::cerr << std::endl;
          std::cerr << "WARNING: In constructing the extended flux tubes, nLinks[" << c << "] = " << nLinks[c] << " which has prime factors larger than 127." << std::endl;
          std::cerr << "WARNING: cuFFT callbacks do not support fourier transforms with large prime factors. Setting use_fft_callbacks = false." << std::endl << std::endl;
        }
        // on every rank: nLinks is the grid's, the same on all ranks, and so must be the plans built from it (FS-28)
        pars_->use_fft_callbacks = false;
      }
    }
  }

  ikxLinked_h = (int**) malloc(sizeof(int*)*nClasses);
  ikyLinked_h = (int**) malloc(sizeof(int*)*nClasses);

  for(int c=0; c<nClasses; c++) {
    ikxLinked_h[c] = (int*) malloc(sizeof(int)*nLinks[c]*nChains[c]);
    ikyLinked_h[c] = (int*) malloc(sizeof(int)*nLinks[c]*nChains[c]);
  }

  linked_chains::kFill(nClasses, nChains, nLinks, ikyLinked_h, ikxLinked_h, dims.linksL.data(), dims.linksR.data(),
                       dims.idxRight.data(), nLinks_map_h, nChains_map_h, n_map_h, c_map_h, naky, nakx, grids_->Nx);

  dG = (dim3*) malloc(sizeof(dim3)*nClasses);
  dB = (dim3*) malloc(sizeof(dim3)*nClasses);
  dG_abs_dz = (dim3*) malloc(sizeof(dim3)*nClasses);

  // abs_dz's batch of the moments m >= abs_dz_m_min only for a species on the base's path with the kz term (its
  // caller, Linear_GK::rhs), the k_z operator's only for an instance that runs it (parallel_flows.h)
  abs_dz_range = linked_abs_dz_moments(grids_->Nl, grids_->m_lo, grids_->Nm, flows);
  // the k_z operator's ghost slabs and plan only for an instance that runs it (Linear_GK's with a species that takes
  // it, see the header)
  kz_ghost_slabs = dims.ghost_slabs;
  const ChainMomentCounts moment_counts = linked_moment_counts(grids_->Nl, grids_->m_lo, grids_->Nm, grids_->m_ghost,
                                                              grids_->Nm_glob, flows);
  const int kz_moments = moment_counts.kz_operator;
  fft_map = pars_->use_fft_callbacks ? chain_fft_plans(linked_callback_roles, moment_counts)
                                     : chain_fft_plans(nullptr, 0, moment_counts);
  fft_plans = (cufftHandle*) malloc(sizeof(cufftHandle)*nClasses*fft_map.n_plans);

  // these are (host) arrays of pointers to device memory
  ikxLinked = (int**) malloc(sizeof(int*)*nClasses);
  ikyLinked = (int**) malloc(sizeof(int*)*nClasses);
  kzLinked = (float**) malloc(sizeof(float*)*nClasses);

  // each class array with the k_z operator's ghost slabs (none on one rank), G_linked[c] from local moment 0 on
  G_linked = (cuComplex**) malloc(sizeof(cuComplex*)*nClasses);
  G_linked_kz = (cuComplex**) malloc(sizeof(cuComplex*)*nClasses);
  for(int c=0; c<nClasses; c++) {
    G_linked_kz[c] = alloc_scratch_or_device<cuComplex>(scratch, dims.class_elems[c], true);
    G_linked[c] = G_linked_kz[c] + chain_moment_offset(grids_->Nz, nLinks[c], nChains[c], grids_->Nl*kz_ghost_slabs);
  }
  // device arrays of pointers to device memory
  checkCuda(cudaMalloc((void***) &G_linked_d, sizeof(cuComplex*)*nClasses));
  CP_TO_GPU(G_linked_d, G_linked, sizeof(cuComplex*)*nClasses);
  checkCuda(cudaMalloc((void***) &G_linked_kz_d, sizeof(cuComplex*)*nClasses));
  CP_TO_GPU(G_linked_kz_d, G_linked_kz, sizeof(cuComplex*)*nClasses);
  // abs_dz's chain view for a species on the base's path with the kz term, also on a rank without a moment
  // m >= abs_dz_m_min (count 0: the view then starts past the local moments and nothing is written through it), as at
  // 51baad82 (linked_abs_dz_chain_view, parallel_flows.h)
  if (linked_abs_dz_chain_view(flows)) {
    G_linked_abs_dz = (cuComplex**) malloc(sizeof(cuComplex*)*nClasses);
    for(int c=0; c<nClasses; c++) {
      G_linked_abs_dz[c] = G_linked[c] + chain_moment_offset(grids_->Nz, nLinks[c], nChains[c], abs_dz_range.first);
    }
    checkCuda(cudaMalloc((void***) &G_linked_abs_dz_d, sizeof(cuComplex*)*nClasses));
    CP_TO_GPU(G_linked_abs_dz_d, G_linked_abs_dz, sizeof(cuComplex*)*nClasses);
  }

  stream = (cudaStream_t*) malloc(sizeof(cudaStream_t)*nClasses);
  checkCuda( cudaEventCreateWithFlags(&main_ready_, cudaEventDisableTiming) );
  checkCuda( cudaEventCreateWithFlags(&class_done_, cudaEventDisableTiming) );

  // blocks of a chain launch's z dimension (dG): nt3 threads each over n_moments (l, m) moments
  const auto chain_moment_blocks = [](int n_moments, int nt3) { return 1 + (n_moments-1)/nt3; };

  for(int c=0; c<nClasses; c++) {

    // allocate and copy into device memory
    int nLC = nLinks[c]*nChains[c];
    checkCuda(cudaMalloc((void**) &ikxLinked[c], sizeof(int)*nLC));
    checkCuda(cudaMalloc((void**) &ikyLinked[c], sizeof(int)*nLC));

    CP_TO_GPU(ikxLinked[c], ikxLinked_h[c], sizeof(int)*nLC);
    CP_TO_GPU(ikyLinked[c], ikyLinked_h[c], sizeof(int)*nLC);

    checkCuda( cudaMalloc((void**) &kzLinked[c], sizeof(float)*grids_->Nz*nLinks[c]) );
    checkCuda( cudaMemset(kzLinked[c], 0,        sizeof(float)*grids_->Nz*nLinks[c]) );

    // set up streams
    checkCuda( cudaStreamCreateWithFlags(&stream[c], cudaStreamDefault) );


    // initialize kzLinked
    init_kzLinked <<<1,1>>> (kzLinked[c], nLinks[c], false);

    int nn1, nn2, nn3, nt1, nt2, nt3, nb1, nb2, nb3;

    // kernel launch dims for linkedCopy kernel
    // max thread block is 512 threads (WARPSIZE x 512/WARPSIZE x 1)
    // y: the chain points, in a grid-stride loop in the kernels, so the grid stops at the y limit (round-3 audit F3: a
    // periodic run has Naky Nakx chains of one link, beyond 65535 blocks of 16 from 1048561 chains on)
    nn1 = grids_->Nz;                   nt1 = min( nn1, WARPSIZE );    nb1 = 1 + (nn1-1)/nt1;
    nn2 = nLinks[c]*nChains[c];         nt2 = min( nn2,  512/WARPSIZE );    nb2 = grid_stride_blocks(nn2, nt2, MAX_BLOCK_DIM_YZ);
    nn3 = grids_->Nmoms;                nt3 = min( nn3,  1 );    nb3 = chain_moment_blocks(nn3, nt3);
    dB[c] = dim3(nt1, nt2, nt3);
    dG[c] = dim3(nb1, nb2, nb3);

    //    dG[c] = dim3(1 + (grids_->Nz-1)/dB[c].x,
    //		 1 + (nLinks[c]*nChains[c]-1)/dB[c].y,
  }

  // launch shape of linkedCopyBackAll, linkedAccumulateBackAll and scatter_damp_linked: (ky, kx) on threads x and y,
  // their grid-stride loop over (z, l, m) split over z
  int dev;
  cudaDeviceProp prop;
  checkCuda( cudaGetDevice(&dev) );
  checkCuda( cudaGetDeviceProperties(&prop, dev) );
  const auto back_shape = [&](int n_moments, dim3& grid, dim3& block) {
    const KxKyStrideShape shape = choose_kxky_stride_shape(
      {prop.multiProcessorCount, prop.warpSize, prop.maxThreadsDim[2], MAX_BLOCK_DIM_YZ},
      {grids_->Naky, grids_->Nakx, grids_->Nz*n_moments});
    block = dim3(shape.block_x, shape.block_y, shape.block_z);
    grid = dim3(shape.grid_x, shape.grid_y, shape.grid_z);
  };
  back_shape(grids_->Nmoms, dG_all, dB_all);
  const int resident_threads = prop.multiProcessorCount * prop.maxThreadsPerMultiProcessor;
  {
    const ChainProducerLaunch scatter = chain_producer_launch(grids_->Naky * grids_->Nakx, grids_->Nz, grids_->Nmoms,
      scatter_linked_moments_per_thread, resident_threads, MAX_BLOCK_DIM_YZ);
    use_coalesced_scatter = (scatter.grid_x <= static_cast<unsigned int>(prop.maxGridSize[0]) &&
                             scatter.grid_y <= static_cast<unsigned int>(MAX_BLOCK_DIM_YZ) &&
                             scatter.grid_z <= static_cast<unsigned int>(MAX_BLOCK_DIM_YZ));
    if (use_coalesced_scatter) {
      dB_scatter = dim3(scatter.block_x, scatter.block_y, scatter.block_z);
      dG_scatter = dim3(scatter.grid_x, scatter.grid_y, scatter.grid_z);
    }
  }

  // abs_dz's launches over its moments; a rank without any (abs_dz_range.count = 0) launches nothing in abs_dz
  if (abs_dz_range.count > 0) {
    for(int c=0; c<nClasses; c++) {
      dG_abs_dz[c] = dim3(dG[c].x, dG[c].y, chain_moment_blocks(abs_dz_range.count, dB[c].z));
    }
    back_shape(abs_dz_range.count, dG_abs_dz_all, dB_abs_dz_all);
    const ChainProducerLaunch abs_scatter = chain_producer_launch(grids_->Naky * grids_->Nakx, grids_->Nz,
      abs_dz_range.count, scatter_linked_moments_per_thread, resident_threads, MAX_BLOCK_DIM_YZ);
    use_coalesced_abs_dz_scatter = (abs_scatter.grid_x <= static_cast<unsigned int>(prop.maxGridSize[0]) &&
                                    abs_scatter.grid_y <= static_cast<unsigned int>(MAX_BLOCK_DIM_YZ) &&
                                    abs_scatter.grid_z <= static_cast<unsigned int>(MAX_BLOCK_DIM_YZ));
    if (use_coalesced_abs_dz_scatter) {
      dB_abs_dz_scatter = dim3(abs_scatter.block_x, abs_scatter.block_y, abs_scatter.block_z);
      dG_abs_dz_scatter = dim3(abs_scatter.grid_x, abs_scatter.grid_y, abs_scatter.grid_z);
    }
  }

  // the k_z operator: h_gather_linked over every chain point, z and the kz_moments of the chains; kz_combine per class.
  // Built, and its grids checked, only for an instance that runs it (its launches run exactly then).
  if (kz_operator_) {
    const ChainProducerLaunch gather = chain_producer_launch(grids_->Naky*grids_->Nakx, grids_->Nz, kz_moments,
      h_gather_linked_moments_per_thread, prop.multiProcessorCount*prop.maxThreadsPerMultiProcessor, MAX_BLOCK_DIM_YZ);
    dB_gather = dim3(gather.block_x, gather.block_y, gather.block_z);
    dG_gather = dim3(gather.grid_x, gather.grid_y, gather.grid_z);
    check_launch_grid(dG_gather, "GradParallelLinked dG_gather (grad_parallel_linked.cu): h_gather_linked", pars_->iproc,
                      pars_->mpcom);
    // Choose barrier-free 0-SMEM kz_combine (1 thread per (pos, l)) when the total (pos, l) columns across classes
    // already supply >= 24 warps/SM; otherwise use 0-SMEM 1-barrier kz_combine_chunked to split Nm across threadIdx.y
    // and maintain full occupancy on small-grid high-Nm linear decks.
    long long total_warps_single = 0;
    for (int c = 0; c < nClasses; c++) {
      const unsigned int positions = grids_->Nz * nLinks[c] * nChains[c];
      total_warps_single += static_cast<long long>((positions + 31u) / 32u) * grids_->Nl;
    }
    const long long target_warps = static_cast<long long>(prop.multiProcessorCount) * 24LL;
    int rows = 1;
    while (rows < kz_combine_max_rows && rows * 2 <= grids_->Nm && total_warps_single * rows < target_warps) {
      rows *= 2;
    }
    kz_combine_use_chunked = (rows > 1);
    const unsigned int combine_block_x = kz_combine_use_chunked ? kz_combine_chunk_positions : kz_combine_regwin_threads;
    dB_combine = dim3(combine_block_x, rows, 1);
    dG_combine = (dim3*) malloc(sizeof(dim3)*nClasses);
    kz_combine_div = (FastDivU32*) malloc(sizeof(FastDivU32)*nClasses);
    for(int c=0; c<nClasses; c++) {
      const unsigned int n_per_chain = static_cast<unsigned int>(grids_->Nz * nLinks[c]);
      const unsigned int positions = n_per_chain * static_cast<unsigned int>(nChains[c]);
      kz_combine_div[c] = make_fast_div_u32(n_per_chain);
      dG_combine[c] = dim3(1 + (positions - 1) / combine_block_x, grids_->Nl, 1);
      check_launch_grid(dG_combine[c], "GradParallelLinked dG_combine (grad_parallel_linked.cu): kz_combine", pars_->iproc,
                        pars_->mpcom);
    }
  }

  // all plans of a class run on its stream, so that the classes proceed in parallel
  for(int c=0; c<nClasses; c++) {
    int size = nLinks[c]*grids_->Nz;
    for(int p=0; p<fft_map.n_plans; p++) {
      cufftHandle& fft_plan = fft_plans[c*fft_map.n_plans + p];
      size_t workSize;
      checkCuda( cufftCreate(&fft_plan) );
      checkCuda( cufftMakePlanMany(fft_plan, 1, &size, NULL, 1, 0, NULL, 1, 0, CUFFT_C2C,
                                   nChains[c]*fft_map.moments[p], &workSize) );
      checkCuda( cufftSetStream(fft_plan, stream[c]) );
    }
  }

  make_ikz_chains(nClasses, nLinks, nChains, grids_->Nz, kzLinked, &ikz_chains_h, &ikz_chains);

  if(pars_->use_fft_callbacks) {
    set_callbacks();
  }

  // linksL gives p(iaky, iakx), the link index
  // nLinks_map gives nLinks(iaky, iakx)
  // create device copies
  checkCuda( cudaMalloc ((void**) &p_map, sizeof(int)*naky*nakx) );
  checkCuda( cudaMalloc ((void**) &n_map, sizeof(int)*naky*nakx) );
  checkCuda( cudaMalloc ((void**) &c_map, sizeof(int)*naky*nakx) );
  checkCuda( cudaMalloc ((void**) &nLinks_map, sizeof(int)*naky*nakx) );
  checkCuda( cudaMalloc ((void**) &nChains_map, sizeof(int)*naky*nakx) );
  CP_TO_GPU(p_map, dims.linksL.data(), sizeof(int)*naky*nakx);
  CP_TO_GPU(n_map, n_map_h, sizeof(int)*naky*nakx);
  CP_TO_GPU(c_map, c_map_h, sizeof(int)*naky*nakx);
  CP_TO_GPU(nLinks_map, nLinks_map_h, sizeof(int)*naky*nakx);
  CP_TO_GPU(nChains_map, nChains_map_h, sizeof(int)*naky*nakx);

  // the chains seen from the grid layout, and the end-damping profile of each chain point (damp_ends_nu_linked_launch:
  // (ky, kx) on threads x and y as back_shape puts them, z on the grid's z in chunks), only for an instance whose
  // species take the dissipation tail (flows.tail: Linear_GK's with a species not on the k_z operator)
  if (flows.tail) {
    chain_grid_ = new ChainGrid(grids_->Nakx, grids_->Naky, grids_->Nz, grids_->Nmoms,
                                linked_chains::chain_grid_words(nClasses, nLinks, nChains, ikyLinked_h, ikxLinked_h,
                                                                grids_->Nx, grids_->Nakx, grids_->Naky, grids_->Nz),
                                G_linked, linked_chains::chain_grid_strides(nClasses, nLinks, nChains, grids_->Nz));
    dim3 grid, block;
    back_shape(1, grid, block);
    damp_ends_nu_linked_launch(chain_grid_->points(), p_map, nLinks_map, pars_->damp_ends_widthfrac, grid, block,
                               grids_->Nz, pars_->iproc, pars_->mpcom);
  }

  if (ZfftFused::enabled(pars_->use_fft_callbacks)) {
    const ZfftGridDims zdims{grids_->Nakx, grids_->Naky, grids_->Nz, grids_->Nl,
                             grids_->Nm, grids_->m_lo, grids_->Nm_glob, kz_ghost_slabs};
    zfft_fused_ = new ZfftFused(nClasses, nLinks, nChains, ikxLinked_h, ikyLinked_h, kzLinked,
                                G_linked, G_linked_kz, G_linked_abs_dz, grids_->Nx, zdims,
                                prop.multiProcessorCount);
  }

  if(pars_->debug && pars_->iproc == 0)  this->linkPrint();
  free(nLinks_map_h);
  free(nChains_map_h);
  free(n_map_h);
  free(c_map_h);
}

GradParallelLinked::~GradParallelLinked()
{
  if (nLinks)  free(nLinks);
  if (nChains) free(nChains);
  if (dB)      free(dB);
  if (dG)      free(dG);
  if (dG_abs_dz) free(dG_abs_dz);
  if (dG_combine) free(dG_combine);
  if (kz_combine_div) free(kz_combine_div);
  if (dB_back)      free(dB_back);
  if (dG_back)      free(dG_back);

  for(int c=0; c<nClasses; c++) {
    if (ikxLinked_h[c])       free(ikxLinked_h[c]);
    if (ikyLinked_h[c])       free(ikyLinked_h[c]);
    if (ikxLinked[c])         cudaFree(ikxLinked[c]);
    if (ikyLinked[c])         cudaFree(ikyLinked[c]);
    if (kzLinked[c])          cudaFree(kzLinked[c]);
    free_if_unowned(G_linked_kz[c], scratch_owned_);
  }
  if (fft_plans) {
    for(int p=0; p<nClasses*fft_map.n_plans; p++) cufftDestroy(fft_plans[p]);
    free(fft_plans);
  }
  // the class streams, after the plans bound to them (FS-31)
  for(int c=0; c<nClasses; c++) cudaStreamDestroy(stream[c]);
  free(stream);

  if (ikxLinked_h)         free(ikxLinked_h);
  if (ikyLinked_h)         free(ikyLinked_h);

  if (ikxLinked)           free(ikxLinked);
  if (ikyLinked)           free(ikyLinked);
  if (G_linked)            free(G_linked);
  if (G_linked_kz)         free(G_linked_kz);
  if (G_linked_d)          cudaFree(G_linked_d);
  if (G_linked_kz_d)       cudaFree(G_linked_kz_d);
  if (G_linked_abs_dz)     free(G_linked_abs_dz);
  if (G_linked_abs_dz_d)   cudaFree(G_linked_abs_dz_d);
  if (kzLinked)            free(kzLinked);
  if (p_map)  cudaFree(p_map);
  if (n_map)  cudaFree(n_map);
  if (c_map)  cudaFree(c_map);
  if (nLinks_map)  cudaFree(nLinks_map);
  if (nChains_map)  cudaFree(nChains_map);
  if (hyperz_cb_data) cudaFree(hyperz_cb_data);
  if (ikz_chains_h) free(ikz_chains_h);
  if (ikz_chains)   cudaFree(ikz_chains);
  if (chain_grid_)  delete chain_grid_;
  if (zfft_fused_)  delete zfft_fused_;
  cudaEventDestroy(main_ready_);
  cudaEventDestroy(class_done_);
}

void damp_ends_nu_linked_launch(ChainGridPoint* points, const int* p_map, const int* nLinks_map, float widthfrac,
                                dim3 grid_xy, dim3 block_xy, int nz, int iproc, MPI_Comm comm)
{
  for (int z0 = 0; z0 < nz; z0 += MAX_BLOCK_DIM_YZ) {
    const dim3 grid(grid_xy.x, grid_xy.y, std::min(nz - z0, MAX_BLOCK_DIM_YZ)), block(block_xy.x, block_xy.y, 1);
    check_launch_grid(grid, "damp_ends_nu_linked_launch grid (grad_parallel_linked.cu): damp_ends_nu_linked", iproc,
                      comm);
    damp_ends_nu_linked <<< grid, block >>> (points, p_map, nLinks_map, widthfrac, z0);
  }
}

ChainGrid::ChainGrid(int nakx, int naky, int nz, int n_moments, const std::vector<ChainGridWord>& words,
                     cuComplex* const* chains, const std::vector<std::size_t>& stride)
 : use_coalesced_(false), n_moments_(n_moments)
{
  std::vector<ChainGridPoint> points(words.size(), ChainGridPoint{nullptr, 0, 0.f});
  for (std::size_t i = 0; i < words.size(); i++) {
    const int c = words[i].c;
    if (c >= 0) points[i] = ChainGridPoint{chains[c] + words[i].word, static_cast<unsigned int>(stride[c]), 0.f};
  }
  checkCuda( cudaMalloc((void**) &points_, sizeof(ChainGridPoint)*points.size()) );
  CP_TO_GPU(points_, points.data(), sizeof(ChainGridPoint)*points.size());

  int dev;
  cudaDeviceProp prop;
  checkCuda( cudaGetDevice(&dev) );
  checkCuda( cudaGetDeviceProperties(&prop, dev) );
  const int n_outer = nz*n_moments;
  const KxKyStrideShape shape = cut_kxky_stride_grid_z(choose_kxky_stride_shape(
    {prop.multiProcessorCount, prop.warpSize, prop.maxThreadsDim[2], MAX_BLOCK_DIM_YZ}, {naky, nakx, n_outer}),
    n_outer, chain_grid_tail_elements_per_thread);
  block_ = dim3(shape.block_x, shape.block_y, shape.block_z);
  grid_ = dim3(shape.grid_x, shape.grid_y, shape.grid_z);

  const ChainProducerLaunch coalesced = chain_producer_launch(naky * nakx, nz, n_moments,
    chain_grid_tail_moments_per_thread, prop.multiProcessorCount * prop.maxThreadsPerMultiProcessor, MAX_BLOCK_DIM_YZ);
  use_coalesced_ = (coalesced.grid_x <= static_cast<unsigned int>(prop.maxGridSize[0]) &&
                    coalesced.grid_y <= static_cast<unsigned int>(MAX_BLOCK_DIM_YZ) &&
                    coalesced.grid_z <= static_cast<unsigned int>(MAX_BLOCK_DIM_YZ));
  if (use_coalesced_) {
    coalesced_block_ = dim3(coalesced.block_x, coalesced.block_y, coalesced.block_z);
    coalesced_grid_ = dim3(coalesced.grid_x, coalesced.grid_y, coalesced.grid_z);
  }
}

ChainGrid::~ChainGrid()
{
  cudaFree(points_);
}

void ChainGrid::tail_around(const ChainGridTail& t, const std::function<void()>& between, const cuComplex* g,
                            const cuComplex* phi, const cuComplex* apar, const cuComplex* bpar, const float* kperp2,
                            const specie& sp, cuComplex* rhs) const
{
  ChainGridTail before = t, after = {};
  before.damp = false;
  after.chains_first = n_moments_;
  after.damp = t.damp;
  after.amp = t.amp;
  tail(before, g, phi, apar, bpar, kperp2, sp, rhs);
  between();
  tail(after, g, phi, apar, bpar, kperp2, sp, rhs);
}

void ChainGrid::tail(const ChainGridTail& t, const cuComplex* g, const cuComplex* phi, const cuComplex* apar,
                     const cuComplex* bpar, const float* kperp2, const specie& sp, cuComplex* rhs,
                     cudaStream_t stream, const float* amp) const
{
  if (t.chains_first >= n_moments_ && !t.hyper && !t.damp) return; // no term: no element would be read or written
  if (use_coalesced_) {
    if (amp) chain_grid_tail_coalesced <<< coalesced_grid_, coalesced_block_, 0, stream >>> (
               points_, ChainGridTailAt{t, amp}, g, phi, apar, bpar, kperp2, sp, n_moments_, rhs);
    else     chain_grid_tail_coalesced <<< coalesced_grid_, coalesced_block_, 0, stream >>> (
               points_, t, g, phi, apar, bpar, kperp2, sp, n_moments_, rhs);
  } else {
    if (amp) chain_grid_tail <<< grid_, block_, 0, stream >>> (points_, ChainGridTailAt{t, amp}, g, phi, apar, bpar, kperp2,
                                                               sp, n_moments_, rhs);
    else     chain_grid_tail <<< grid_, block_, 0, stream >>> (points_, t, g, phi, apar, bpar, kperp2, sp, n_moments_, rhs);
  }
}

void make_ikz_chains(int nClasses, const int* nLinks, const int* nChains, int points_per_link, float* const* kzLinked,
                     IkzChains** host, IkzChains** device)
{
  *host = (IkzChains*) malloc(sizeof(IkzChains)*nClasses);
  for(int c=0; c<nClasses; c++)
    (*host)[c] = {kzLinked[c], static_cast<unsigned int>(nLinks[c]*points_per_link), static_cast<unsigned int>(nChains[c])};
  checkCuda(cudaMalloc((void**) device, sizeof(IkzChains)*nClasses));
  CP_TO_GPU(*device, *host, sizeof(IkzChains)*nClasses);
}

void GradParallelLinked::dealias(MomentsG* G)
{
  // not yet implemented
}

void GradParallelLinked::dealias(cuComplex* f)
{
  // not yet implemented
}

// simple copy / copy back for testing
void GradParallelLinked::identity(MomentsG* G) 
{
  for(int c=0; c<nClasses; c++) {
    linkedCopy GCHAINS (G->G(), G_linked[c], nLinks[c], nChains[c], ikxLinked[c], ikyLinked[c], grids_->Nmoms);
  }
  linkedCopyBackAll <<< dG_all, dB_all>>> (G_linked_d, G->G(), p_map, n_map, c_map, nLinks_map, nChains_map, grids_->Nmoms);
}

void GradParallelLinked::zft(MomentsG* G) 
{
  for(int c=0; c<nClasses; c++) {
    linkedCopy GCHAINS (G->G(), G_linked[c], nLinks[c], nChains[c], ikxLinked[c], ikyLinked[c], grids_->Nmoms, 1./(grids_->Nz*nLinks[c]));

    checkCuda(cufftExecC2C (plan(ChainFFT::zft_forward, c), G_linked[c], G_linked[c], CUFFT_FORWARD)); // normalization included in linkedCopy
  }
  linkedCopyBackAll <<< dG_all, dB_all >>> (G_linked_d, G->G(), p_map, n_map, c_map, nLinks_map, nChains_map, grids_->Nmoms);
}

void GradParallelLinked::zft_inverse(MomentsG* G) 
{
  for(int c=0; c<nClasses; c++) {
    linkedCopy GCHAINS (G->G(), G_linked[c], nLinks[c], nChains[c], ikxLinked[c], ikyLinked[c], grids_->Nmoms);

    checkCuda(cufftExecC2C (plan(ChainFFT::zft_inverse, c), G_linked[c], G_linked[c], CUFFT_INVERSE));
  }
  linkedCopyBackAll <<< dG_all, dB_all >>> (G_linked_d, G->G(), p_map, n_map, c_map, nLinks_map, nChains_map, grids_->Nmoms);
}

// for a single moment m 
void GradParallelLinked::zft(cuComplex* m, cuComplex* res)
{
  int nMoms=1;

  for(int c=0; c<nClasses; c++) {  // these only use the G(0,0) part of G_linked
    linkedCopy GCHAINS (m, G_linked[c], nLinks[c], nChains[c], ikxLinked[c], ikyLinked[c], nMoms, 1./(grids_->Nz*nLinks[c]));

    checkCuda(cufftExecC2C(plan(ChainFFT::zft_forward_singlemom, c), G_linked[c], G_linked[c], CUFFT_FORWARD)); // normalization included in linkedCopy
  }
  linkedCopyBackAll <<< dG_all, dB_all >>> (G_linked_d, res, p_map, n_map, c_map, nLinks_map, nChains_map, grids_->Nmoms);
}

// d/dz of class c's chains in place, over every (l, m) moment (G_linked[c]), on the class's stream
void GradParallelLinked::dz_chain_transform(int c)
{
  checkCuda( cufftExecC2C (plan(ChainFFT::dz_forward, c), G_linked[c], G_linked[c], CUFFT_FORWARD) );
  if(!pars_->use_fft_callbacks) {
    ikzLinked_kernel GCHAINS (G_linked[c], kzLinked[c], nLinks[c], nChains[c], grids_->Nmoms, 1./(grids_->Nz*nLinks[c]));
  }
  checkCuda( cufftExecC2C (plan(ChainFFT::dz_inverse, c), G_linked[c], G_linked[c], CUFFT_INVERSE) );
}

void GradParallelLinked::dz(MomentsG* G, MomentsG* res, bool accumulate) 
{
  for(int c=0; c<nClasses; c++) {
    // each "class" has a different number of links in the chains, and a different number of chains.
    linkedCopy GCHAINS (G->G(), G_linked[c], nLinks[c], nChains[c], ikxLinked[c], ikyLinked[c], grids_->Nmoms);
  }
  dz_from_chains(res, accumulate);
}

void GradParallelLinked::dz2(MomentsG* G) 
{
  for(int c=0; c<nClasses; c++) {
    // each "class" has a different number of links in the chains, and a different number of chains.
    linkedCopy GCHAINS (G->G(), G_linked[c], nLinks[c], nChains[c], ikxLinked[c], ikyLinked[c], grids_->Nmoms);

    checkCuda( cufftExecC2C (plan(ChainFFT::dz2_forward, c), G_linked[c], G_linked[c], CUFFT_FORWARD) );
    if(!pars_->use_fft_callbacks) {
      mkz2Linked_kernel GCHAINS (G_linked[c], kzLinked[c], nLinks[c], nChains[c], grids_->Nmoms, 1./(grids_->Nz*nLinks[c]));
    }
    checkCuda( cufftExecC2C (plan(ChainFFT::dz_inverse, c), G_linked[c], G_linked[c], CUFFT_INVERSE) );
  }
  linkedCopyBackAll <<< dG_all, dB_all >>> (G_linked_d, G->G(), p_map, n_map, c_map, nLinks_map, nChains_map, grids_->Nmoms);
}

// for a single moment m 
void GradParallelLinked::dz(cuComplex* m, cuComplex* res, bool accumulate)
{
  int nMoms=1;

  for(int c=0; c<nClasses; c++) {
    // these only use the G(0,0) part of G_linked
    linkedCopy GCHAINS (m, G_linked[c], nLinks[c], nChains[c], ikxLinked[c], ikyLinked[c], nMoms);

    checkCuda( cufftExecC2C(plan(ChainFFT::dz_forward_singlemom, c), G_linked[c], G_linked[c], CUFFT_FORWARD) );
    if(!pars_->use_fft_callbacks) {
      ikzLinked_kernel GCHAINS (G_linked[c], kzLinked[c], nLinks[c], nChains[c], nMoms, 1./(grids_->Nz*nLinks[c]));
    }
    checkCuda( cufftExecC2C(plan(ChainFFT::dz_inverse_singlemom, c), G_linked[c], G_linked[c], CUFFT_INVERSE) );
  }
  if(accumulate) {
    linkedAccumulateBackAll <<< dG_all, dB_all >>> (G_linked_d, res, p_map, n_map, c_map, nLinks_map, nChains_map, nMoms, 1.0);
  } else {
    linkedCopyBackAll <<< dG_all, dB_all >>> (G_linked_d, res, p_map, n_map, c_map, nLinks_map, nChains_map, nMoms);
  }
}

void GradParallelLinked::hyperz(MomentsG* G, MomentsG* res, float nu, bool accumulate) 
{
  for(int c=0; c<nClasses; c++) {
    // each "class" has a different number of links in the chains, and a different number of chains.
    linkedCopy GCHAINS (G->G(), G_linked[c], nLinks[c], nChains[c], ikxLinked[c], ikyLinked[c], grids_->Nmoms);

    checkCuda( cufftExecC2C (plan(ChainFFT::hyperz_forward, c), G_linked[c], G_linked[c], CUFFT_FORWARD) );
    if(!pars_->use_fft_callbacks) {
      hyperkzLinked_kernel GCHAINS (G_linked[c], kzLinked[c], nLinks[c], nChains[c], grids_->Nmoms, 1./(grids_->Nz*nLinks[c]), pars_->p_hyper_z);
    }
    checkCuda( cufftExecC2C (plan(ChainFFT::hyperz_inverse, c), G_linked[c], G_linked[c], CUFFT_INVERSE) );
  }
  if(accumulate) {
    linkedAccumulateBackAll <<< dG_all, dB_all >>> (G_linked_d, res->G(), p_map, n_map, c_map, nLinks_map, nChains_map, grids_->Nmoms, nu);
  } else {
    linkedCopyBackAll <<< dG_all, dB_all >>> (G_linked_d, res->G(), p_map, n_map, c_map, nLinks_map, nChains_map, grids_->Nmoms);
  }
}

// res += |d/dz| G over the Hermite moments m >= abs_dz_m_min only (chain_fft_plans.h). Precondition (grad_parallel.h):
// G is zero below abs_dz_m_min; those moments of G are not read and those of res are not written. The lower moments
// are the leading slabs of G, res and the chains (idlm = l + Nl m), so the gather and abs_dz_from_chains run on the
// trailing abs_dz_range slabs. Each chain line is transformed on its own, so the lines kept see the same arithmetic as
// in the transform over all moments when cuFFT runs the smaller batch with the same kernels (as on the gated decks); a
// batch for which it picks another kernel differs from it by round-off.
void GradParallelLinked::abs_dz(MomentsG* G, MomentsG* res) 
{
  if (abs_dz_range.count == 0) return; // dG_abs_dz is not set: no gather
  for(int c=0; c<nClasses; c++) {
    // each "class" has a different number of links in the chains, and a different number of chains.
    linkedCopy <<< dG_abs_dz[c], dB[c], 0, stream[c] >>> (G->G(abs_dz_range.first), G_linked_abs_dz[c], nLinks[c], nChains[c], ikxLinked[c], ikyLinked[c], abs_dz_range.count);
  }
  abs_dz_from_chains(res);
}

// |d/dz| of class c's chains in place, over the abs_dz_range moments (G_linked_abs_dz[c]), on the class's stream
void GradParallelLinked::abs_dz_chain_transform(int c)
{
  cuComplex* G_lc = G_linked_abs_dz[c];
  checkCuda( cufftExecC2C (plan(ChainFFT::abs_dz_forward, c), G_lc, G_lc, CUFFT_FORWARD) );
  if(!pars_->use_fft_callbacks) {
    abskzLinked_kernel <<< dG_abs_dz[c], dB[c], 0, stream[c] >>> (G_lc, kzLinked[c], nLinks[c], nChains[c], abs_dz_range.count, 1./(grids_->Nz*nLinks[c]));
  }
  checkCuda( cufftExecC2C (plan(ChainFFT::abs_dz_inverse, c), G_lc, G_lc, CUFFT_INVERSE) );
}

LinkedChainsOut GradParallelLinked::dz_chains() const
{
  return {G_linked_d, p_map, n_map, c_map, nLinks_map, nChains_map, 0, grids_->Nmoms};
}

LinkedChainsOut GradParallelLinked::abs_dz_chains() const
{
  return {G_linked_abs_dz_d, p_map, n_map, c_map, nLinks_map, nChains_map, abs_dz_range.first, abs_dz_range.count};
}

void GradParallelLinked::fork_classes(cudaStream_t main_stream)
{
  if (main_stream == 0) return;
  checkCuda( cudaEventRecord(main_ready_, main_stream) );
  for(int c=0; c<nClasses; c++) checkCuda( cudaStreamWaitEvent(stream[c], main_ready_, 0) );
}

void GradParallelLinked::join_classes(cudaStream_t main_stream)
{
  if (main_stream == 0) return;
  for(int c=0; c<nClasses; c++) {
    checkCuda( cudaEventRecord(class_done_, stream[c]) );
    checkCuda( cudaStreamWaitEvent(main_stream, class_done_, 0) );
  }
}

void GradParallelLinked::fork_class_list(const std::vector<int>& classes, cudaStream_t main_stream)
{
  if (main_stream == 0 || classes.empty()) return;
  checkCuda( cudaEventRecord(main_ready_, main_stream) );
  for (int c : classes) checkCuda( cudaStreamWaitEvent(stream[c], main_ready_, 0) );
}

void GradParallelLinked::join_class_list(const std::vector<int>& classes, cudaStream_t main_stream)
{
  if (main_stream == 0 || classes.empty()) return;
  for (int c : classes) {
    checkCuda( cudaEventRecord(class_done_, stream[c]) );
    checkCuda( cudaStreamWaitEvent(main_stream, class_done_, 0) );
  }
}

// The producer of the chains ran on main_stream (stream contract, grad_parallel.h)
void GradParallelLinked::dz_from_chains(MomentsG* res, bool accumulate, cudaStream_t main_stream)
{
  if (zfft_fused_ && zfft_fused_->all_classes_supported() && zfft_fused_->direct_io()) {
    zfft_fused_->dz_from_chains(res->G(), accumulate, main_stream);
    return;
  }
  if (zfft_fused_ && zfft_fused_->any_class_supported()) {
    const auto& fb = zfft_fused_->fallback_classes();
    const bool has_fb = !fb.empty();
    const int zfft_streams = zfft_fused_->dz_chains_inplace(main_stream, has_fb);
    if (has_fb) {
      fork_class_list(fb, main_stream);
      for (int c : fb) dz_chain_transform(c);
      zfft_fused_->join_work_streams(zfft_streams, main_stream);
      join_class_list(fb, main_stream);
    }
  } else {
    fork_classes(main_stream);
    for(int c=0; c<nClasses; c++) dz_chain_transform(c);
    join_classes(main_stream);
  }
  if (use_coalesced_scatter) {
    if(accumulate) {
      linkedAccumulateBackAll_coalesced <<< dG_scatter, dB_scatter, 0, main_stream >>> (G_linked_d, res->G(), p_map, n_map, c_map, nLinks_map, nChains_map, grids_->Nmoms, 1.0);
    } else {
      linkedCopyBackAll_coalesced <<< dG_scatter, dB_scatter, 0, main_stream >>> (G_linked_d, res->G(), p_map, n_map, c_map, nLinks_map, nChains_map, grids_->Nmoms);
    }
  } else {
    if(accumulate) {
      linkedAccumulateBackAll <<< dG_all, dB_all, 0, main_stream >>> (G_linked_d, res->G(), p_map, n_map, c_map, nLinks_map, nChains_map, grids_->Nmoms, 1.0);
    } else {
      linkedCopyBackAll <<< dG_all, dB_all, 0, main_stream >>> (G_linked_d, res->G(), p_map, n_map, c_map, nLinks_map, nChains_map, grids_->Nmoms);
    }
  }
}

LinkedChainsOut GradParallelLinked::kz_chains() const
{
  return {G_linked_kz_d, p_map, n_map, c_map, nLinks_map, nChains_map, -grids_->Nl*kz_ghost_slabs,
          grids_->Nl*(grids_->Nm + 2*kz_ghost_slabs)};
}

// The k_z operator (grad_parallel.h). h_gather_linked and the scatter run on main_stream, the class transforms on the
// class streams, ordered as for dz_from_chains' producers.
void GradParallelLinked::parallel_terms(const cuComplex* g, const cuComplex* phi, const cuComplex* apar,
                                        const cuComplex* bpar, const float* kperp2, const specie& sp,
                                        const KzParallelTerms& t, cuComplex* rhs, cudaStream_t main_stream,
                                        const float* damp_amp)
{
  if (zfft_fused_ && zfft_fused_->all_classes_supported() && zfft_fused_->direct_io()) {
    zfft_fused_->parallel_terms_direct(g, phi, apar, bpar, kperp2, sp, t, rhs, main_stream, damp_amp);
    return;
  }
  h_gather_linked <<< dG_gather, dB_gather, 0, main_stream >>> (g, phi, apar, bpar, kperp2, sp, kz_chains());
  if (zfft_fused_ && zfft_fused_->any_class_supported() && zfft_fused_->coalesced_kz_enabled()) {
    const auto& fb = zfft_fused_->fallback_classes();
    const bool has_fb = !fb.empty();
    const int zfft_streams = zfft_fused_->kz_fused_chains(t, main_stream, has_fb);
    if (has_fb) {
      fork_class_list(fb, main_stream);
      for (int c : fb) {
        checkCuda( cufftExecC2C (plan(ChainFFT::kz_operator_forward, c), G_linked_kz[c], G_linked_kz[c], CUFFT_FORWARD) );
        const float norm = static_cast<float>(1. / (grids_->Nz * nLinks[c]));
        if (kz_combine_use_chunked) {
          kz_combine_chunked <<< dG_combine[c], dB_combine, 0, stream[c] >>> (G_linked[c], ikz_chains_h[c],
                                                                              kz_combine_div[c], kz_ghost_slabs, t, norm);
        } else {
          kz_combine <<< dG_combine[c], dB_combine, 0, stream[c] >>> (G_linked[c], ikz_chains_h[c], kz_combine_div[c],
                                                                      kz_ghost_slabs, t, norm);
        }
        checkCuda( cufftExecC2C (plan(ChainFFT::dz_inverse, c), G_linked[c], G_linked[c], CUFFT_INVERSE) );
      }
      zfft_fused_->join_work_streams(zfft_streams, main_stream);
      join_class_list(fb, main_stream);
    }
  } else {
    fork_classes(main_stream);
    for(int c=0; c<nClasses; c++) {
      checkCuda( cufftExecC2C (plan(ChainFFT::kz_operator_forward, c), G_linked_kz[c], G_linked_kz[c], CUFFT_FORWARD) );
      const float norm = static_cast<float>(1. / (grids_->Nz * nLinks[c]));
      if (kz_combine_use_chunked) {
        kz_combine_chunked <<< dG_combine[c], dB_combine, 0, stream[c] >>> (G_linked[c], ikz_chains_h[c],
                                                                            kz_combine_div[c], kz_ghost_slabs, t, norm);
      } else {
        kz_combine <<< dG_combine[c], dB_combine, 0, stream[c] >>> (G_linked[c], ikz_chains_h[c], kz_combine_div[c],
                                                                    kz_ghost_slabs, t, norm);
      }
      checkCuda( cufftExecC2C (plan(ChainFFT::dz_inverse, c), G_linked[c], G_linked[c], CUFFT_INVERSE) );
    }
    join_classes(main_stream);
  }
  if (use_coalesced_scatter) {
    if (t.damp && damp_amp) {
      scatter_damp_linked_coalesced <<< dG_scatter, dB_scatter, 0, main_stream >>> (G_linked_d, rhs, g, phi, apar, bpar, kperp2, sp, p_map,
                                                                                    n_map, c_map, nLinks_map, nChains_map, grids_->Nmoms,
                                                                                    t.accumulate, t.damp_widthfrac, damp_amp);
    } else if (t.damp) {
      scatter_damp_linked_coalesced <<< dG_scatter, dB_scatter, 0, main_stream >>> (G_linked_d, rhs, g, phi, apar, bpar, kperp2, sp, p_map,
                                                                                    n_map, c_map, nLinks_map, nChains_map, grids_->Nmoms,
                                                                                    t.accumulate, t.damp_widthfrac, t.damp_amp);
    } else if (t.accumulate) {
      linkedAccumulateBackAll_coalesced <<< dG_scatter, dB_scatter, 0, main_stream >>> (G_linked_d, rhs, p_map, n_map, c_map, nLinks_map,
                                                                                        nChains_map, grids_->Nmoms, 1.0);
    } else {
      linkedCopyBackAll_coalesced <<< dG_scatter, dB_scatter, 0, main_stream >>> (G_linked_d, rhs, p_map, n_map, c_map, nLinks_map,
                                                                                  nChains_map, grids_->Nmoms);
    }
  } else {
    if (t.damp && damp_amp) {
      scatter_damp_linked <<< dG_all, dB_all, 0, main_stream >>> (G_linked_d, rhs, g, phi, apar, bpar, kperp2, sp, p_map,
                                                                  n_map, c_map, nLinks_map, nChains_map, grids_->Nmoms,
                                                                  t.accumulate, t.damp_widthfrac, damp_amp);
    } else if (t.damp) {
      scatter_damp_linked <<< dG_all, dB_all, 0, main_stream >>> (G_linked_d, rhs, g, phi, apar, bpar, kperp2, sp, p_map,
                                                                  n_map, c_map, nLinks_map, nChains_map, grids_->Nmoms,
                                                                  t.accumulate, t.damp_widthfrac, t.damp_amp);
    } else if (t.accumulate) {
      linkedAccumulateBackAll <<< dG_all, dB_all, 0, main_stream >>> (G_linked_d, rhs, p_map, n_map, c_map, nLinks_map,
                                                                      nChains_map, grids_->Nmoms, 1.0);
    } else {
      linkedCopyBackAll <<< dG_all, dB_all, 0, main_stream >>> (G_linked_d, rhs, p_map, n_map, c_map, nLinks_map,
                                                                nChains_map, grids_->Nmoms);
    }
  }
}

// The producer of the chains ran on main_stream, where the dissipation tail that scatters them follows (stream
// contract, grad_parallel.h)
void GradParallelLinked::abs_dz_transform(cudaStream_t main_stream)
{
  if (abs_dz_range.count == 0) return;
  if (zfft_fused_ && zfft_fused_->any_class_supported()) {
    const auto& fb = zfft_fused_->fallback_classes();
    const bool has_fb = !fb.empty();
    const int zfft_streams = zfft_fused_->abs_dz_transform(abs_dz_range.count, main_stream, has_fb);
    if (has_fb) {
      fork_class_list(fb, main_stream);
      for (int c : fb) abs_dz_chain_transform(c);
      zfft_fused_->join_work_streams(zfft_streams, main_stream);
      join_class_list(fb, main_stream);
    }
    return;
  }
  fork_classes(main_stream);
  for(int c=0; c<nClasses; c++) abs_dz_chain_transform(c);
  join_classes(main_stream);
}

// The producer of the chains must run on a stream that synchronises with the class streams (grad_parallel.h)
void GradParallelLinked::abs_dz_from_chains(MomentsG* res)
{
  if (abs_dz_range.count == 0) return;
  abs_dz_transform();
  if (use_coalesced_abs_dz_scatter) {
    linkedAccumulateBackAll_coalesced <<< dG_abs_dz_scatter, dB_abs_dz_scatter >>> (G_linked_abs_dz_d, res->G(abs_dz_range.first), p_map, n_map, c_map, nLinks_map, nChains_map, abs_dz_range.count, 1.0);
  } else {
    linkedAccumulateBackAll <<< dG_abs_dz_all, dB_abs_dz_all >>> (G_linked_abs_dz_d, res->G(abs_dz_range.first), p_map, n_map, c_map, nLinks_map, nChains_map, abs_dz_range.count, 1.0);
  }
}

// for a single moment m 
void GradParallelLinked::dz2(cuComplex* m, cuComplex* res)
{
  int nMoms=1;

  for(int c=0; c<nClasses; c++) {
    // these only use the G(0,0) part of G_linked
    linkedCopy GCHAINS (m, G_linked[c], nLinks[c], nChains[c], ikxLinked[c], ikyLinked[c], nMoms);

    checkCuda( cufftExecC2C(plan(ChainFFT::dz2_forward_singlemom, c), G_linked[c], G_linked[c], CUFFT_FORWARD) );
    if(!pars_->use_fft_callbacks) {
      mkz2Linked_kernel GCHAINS (G_linked[c], kzLinked[c], nLinks[c], nChains[c], nMoms, 1./(grids_->Nz*nLinks[c]));
    }
    checkCuda( cufftExecC2C(plan(ChainFFT::dz_inverse_singlemom, c), G_linked[c], G_linked[c], CUFFT_INVERSE) );
  }
  linkedCopyBackAll <<< dG_all, dB_all >>> (G_linked_d, res, p_map, n_map, c_map, nLinks_map, nChains_map, nMoms);
}

// for a single moment m
void GradParallelLinked::abs_dz(cuComplex* m, cuComplex* res, bool accumulate)
{
  int nMoms=1;

  for(int c=0; c<nClasses; c++) {
    // these only use the G(0,0) part of G_linked
    linkedCopy GCHAINS (m, G_linked[c], nLinks[c], nChains[c], ikxLinked[c], ikyLinked[c], nMoms);

    checkCuda( cufftExecC2C(plan(ChainFFT::abs_dz_forward_singlemom, c), G_linked[c], G_linked[c], CUFFT_FORWARD) );
    if(!pars_->use_fft_callbacks) {
      abskzLinked_kernel GCHAINS (G_linked[c], kzLinked[c], nLinks[c], nChains[c], nMoms, 1./(grids_->Nz*nLinks[c]));
    }
    checkCuda( cufftExecC2C(    plan(ChainFFT::dz_inverse_singlemom, c), G_linked[c], G_linked[c], CUFFT_INVERSE) );
  }
  linkedCopyBackAll <<< dG_all, dB_all >>> (G_linked_d, res, p_map, n_map, c_map, nLinks_map, nChains_map, nMoms);
}

void GradParallelLinked::linkPrint() {
  printf("Printing links...\n");

  for(int c=0; c<nClasses; c++) {
    for(int n=0; n<nChains[c]; n++) {
      for(int p=0; p<nLinks[c]; p++) {
	if(ikxLinked_h[c][p+nLinks[c]*n]<(grids_->Nx-1)/3+1) {
          printf("(%d,%d) ", ikyLinked_h[c][p+nLinks[c]*n], ikxLinked_h[c][p+nLinks[c]*n]);
        }
        else {
          printf("(%d,%d) ",ikyLinked_h[c][p+nLinks[c]*n], ikxLinked_h[c][p+nLinks[c]*n]-grids_->Nx);	
        }
        if(ikxLinked_h[c][p+nLinks[c]*n]>(grids_->Nx-1)/3 && ikxLinked_h[c][p+nLinks[c]*n]<2*(grids_->Nx/3)+1) {
          printf("->DEALIASING ERROR");
        }	
        /* *counter= *counter+1; */
      }
      printf("\n");
    }
    printf("\n\n");
  }
}

void GradParallelLinked::set_callbacks()
{
  checkCuda(cudaDeviceSynchronize());
  cufftCallbackStoreC  zfts_Linked_callbackPtr_h;
  cufftCallbackStoreC   i_kzLinked_callbackPtr_h;
  cufftCallbackStoreC  mkz2_Linked_callbackPtr_h;
  cufftCallbackStoreC abs_kzLinked_callbackPtr_h;
  cufftCallbackStoreC   hyperkzLinked_callbackPtr_h;
  checkCuda(cudaMemcpyFromSymbol(&zfts_Linked_callbackPtr_h, 
                     GPU_SYMBOL(zfts_Linked_callbackPtr), 
                     sizeof(zfts_Linked_callbackPtr_h)));
  checkCuda(cudaMemcpyFromSymbol(&i_kzLinked_callbackPtr_h, 
                     GPU_SYMBOL(i_kzLinked_callbackPtr), 
                     sizeof(i_kzLinked_callbackPtr_h)));
  checkCuda(cudaMemcpyFromSymbol(&hyperkzLinked_callbackPtr_h, 
                     GPU_SYMBOL(hyperkzLinked_callbackPtr), 
                     sizeof(hyperkzLinked_callbackPtr_h)));
  checkCuda(cudaMemcpyFromSymbol(&mkz2_Linked_callbackPtr_h, 
                     GPU_SYMBOL(mkz2_Linked_callbackPtr), 
                     sizeof(mkz2_Linked_callbackPtr_h)));
  checkCuda(cudaMemcpyFromSymbol(&abs_kzLinked_callbackPtr_h, 
                     GPU_SYMBOL(abs_kzLinked_callbackPtr), 
                     sizeof(abs_kzLinked_callbackPtr_h)));

  // the hyperz callback reads its class's {nLinks, p_hyper_z} at run time, so every class needs its own pair
  std::vector<int> hyperz_cb_data_h(2*nClasses);
  for(int c=0; c<nClasses; c++) {
    hyperz_cb_data_h[2*c]   = nLinks[c];
    hyperz_cb_data_h[2*c+1] = pars_->p_hyper_z;
  }
  checkCuda(cudaMalloc((void**) &hyperz_cb_data, sizeof(int)*2*nClasses));
  CP_TO_GPU(hyperz_cb_data, hyperz_cb_data_h.data(), sizeof(int)*2*nClasses);

  // the store callback of each transform in linked_callback_roles, and the data it reads
  struct StoreCallback { cufftCallbackStoreC routine; void* info; };
  auto store_callback = [&](ChainFFT role, int c) -> StoreCallback {
    switch (role) {
    case ChainFFT::dz_forward:
    case ChainFFT::dz_forward_singlemom:     return {i_kzLinked_callbackPtr_h, ikz_chains + c};
    case ChainFFT::hyperz_forward:           return {hyperkzLinked_callbackPtr_h, hyperz_cb_data + 2*c};
    case ChainFFT::abs_dz_forward:
    case ChainFFT::abs_dz_forward_singlemom: return {abs_kzLinked_callbackPtr_h, kzLinked[c]};
    case ChainFFT::dz2_forward:
    case ChainFFT::dz2_forward_singlemom:    return {mkz2_Linked_callbackPtr_h, kzLinked[c]};
    case ChainFFT::zft_forward:
    case ChainFFT::zft_inverse:
    case ChainFFT::zft_forward_singlemom:
    case ChainFFT::dz_inverse:
    case ChainFFT::dz_inverse_singlemom:
    case ChainFFT::hyperz_inverse:
    case ChainFFT::abs_dz_inverse:
    case ChainFFT::kz_operator_forward:
    case ChainFFT::count:
      break;
    }
    printf("Error: linked_callback_roles lists chain transform %d, which has no store callback.\n", static_cast<int>(role));
    exit(1);
  };

  for(int c=0; c<nClasses; c++) {
    for(ChainFFT role : linked_callback_roles) {
      if (!fft_map.has_plan(role)) continue; // abs_dz on a rank holding no moment m >= abs_dz_m_min
      StoreCallback cb = store_callback(role, c);
      checkCuda(cufftXtSetCallback(plan(role, c), (void**) &cb.routine, CUFFT_CB_ST_COMPLEX, &cb.info));
    }
  }
  checkCuda(cudaDeviceSynchronize());
  checkCuda(cudaGetLastError());
}

void GradParallelLinked::clear_callbacks()
{
  for(int c=0; c<nClasses; c++) {
    cudaDeviceSynchronize();
    for(ChainFFT role : linked_callback_roles) {
      if (fft_map.has_plan(role)) cufftXtClearCallback(plan(role, c), CUFFT_CB_ST_COMPLEX);
    }
    cudaDeviceSynchronize();
    checkCuda(cudaGetLastError());
  }
}
          

