#include "grad_parallel.h"
#include <stdlib.h>
#include <vector>
#include "get_error.h"
#include "thread_index.h"
#include "element_count.h"
#include <cstring>

// Largest prime factor of n >= 1 (1 for n = 1), by trial division; chain lengths are at most naky*nakx*nz.
static int largest_prime_factor(int n)
{
  int largest = 1;
  for (int f = 2; f*f <= n; f++) {
    while (n % f == 0) { largest = f; n /= f; }
  }
  return n > 1 ? n : largest;
}

// Private layout helper shared by GradParallelNTFT::reserve_scratch and GradParallelNTFT::GradParallelNTFT.
struct GradParallelNTFT::NtftClassDims {
  int nmodes = 0;
  int classes = 0;
  std::vector<int> mode_nums;     // chain number (1-based) of every (ky, kx, z) point
  std::vector<int> mode_size;     // points per chain, sorted into increasing order: classes and nChains
  std::vector<int> mode_size_ref; // points per chain, indexed by chain number - 1: filling the kx/ky maps
  std::vector<int> links;
  std::vector<int> chains;
  std::vector<size_t> class_elems;
};

// Chain (ballooning mode) structure. The construction relies on zero-initialised storage, and the arrays scale
// with the grid (naky*nakx*nz ints), so they live on the heap. Every grid point belongs to exactly one chain,
// however long: cuFFT transforms any chain length, so no chain is trimmed (trimming left the trimmed points in no
// chain, where dz, hyperz and the end damping never reached them).
GradParallelNTFT::NtftClassDims GradParallelNTFT::compute_ntft_class_dims(const Parameters* pars, const Grids* grids)
{
  NtftClassDims d;
  d.mode_nums.assign(element_count(grids->Naky, grids->Nakx, grids->Nz), 0);
  d.nmodes = get_mode_nums_ntft(d.mode_nums.data(), grids->Nz, grids->Naky, grids->Nakx, pars->jtwist, grids->m0_h,
                                grids->Nyc, grids->ky_h);
  d.mode_size.assign(d.nmodes, 0);
  d.mode_size_ref.assign(d.nmodes, 0);
  d.classes = get_nClasses_ntft(d.mode_size.data(), d.mode_size_ref.data(), d.mode_nums.data(), grids->Naky,
                                grids->Nakx, grids->Nz, d.nmodes);
  d.links.resize(d.classes);
  d.chains.resize(d.classes);
  get_nChains_nLinks_ntft(d.mode_size.data(), d.links.data(), d.chains.data(), d.classes, d.nmodes);
  d.class_elems.resize(d.classes);
  for (int c = 0; c < d.classes; ++c) {
    d.class_elems[c] = element_count(d.links[c], d.chains[c], grids->Nl, grids->Nm);
  }
  return d;
}

void GradParallelNTFT::reserve_scratch(const Parameters* pars, const Grids* grids, PhaseCursor& scratch)
{
  const NtftClassDims dims = compute_ntft_class_dims(pars, grids);
  for (int c = 0; c < dims.classes; ++c) {
    scratch.reserve<cuComplex>(dims.class_elems[c]);
  }
}

GradParallelNTFT::GradParallelNTFT(Parameters* pars, Grids* grids, bool tail_grid, PhaseCursor* scratch)
 : pars_(pars), grids_(grids), scratch_owned_(scratch != nullptr)
{
  int jtwist = pars_->jtwist;
  nLinks       = nullptr;  nChains      = nullptr;
  ikxLinked_h  = nullptr;  ikyLinked_h  = nullptr;
  ikxLinked    = nullptr;  ikyLinked    = nullptr;
  kzLinked     = nullptr;  G_linked     = nullptr;
  ikz_chains_h = nullptr;  ikz_chains   = nullptr;
  dG           = nullptr;  dB           = nullptr;
  hyperz_cb_data = nullptr;
  chain_grid_ = nullptr;
 
  fft_plans = nullptr;

  int naky = grids_->Naky;
  int nakx = grids_->Nakx;
  int nz = grids_->Nz;

  const NtftClassDims dims = compute_ntft_class_dims(pars_, grids_);
  mode = dims.nmodes;
  nClasses = dims.classes;

  nChains = (int*) malloc(sizeof(int)*nClasses);
  nLinks = (int*) malloc(sizeof(int)*nClasses); //this is number of grid points, not 2pi segments
  std::memcpy(nLinks, dims.links.data(), sizeof(int) * nClasses);
  std::memcpy(nChains, dims.chains.data(), sizeof(int) * nClasses);

  // The NTFT chain transforms always run with cuFFT callbacks, and cuFFT documents callbacks as unsupported for sizes
  // with a prime factor >= 127. Such chain lengths are common on production grids and were verified to give correct
  // results on cuFFT 11.4.1, so they are reported, not refused. The plan creations, callback settings and executions of
  // these transforms are checked, so a size cuFFT rejects stops the run with the cuFFT error.
  if (pars_->iproc == 0) {
    bool header_printed = false;
    for(int c=0; c<nClasses; c++) {
      const int max_prime_factor = largest_prime_factor(nLinks[c]);
      if (max_prime_factor < 127) continue;
      if (!header_printed) {
        printf("WARNING: nonTwist = true gives chain lengths with a prime factor >= 127:\n");
        header_printed = true;
      }
      printf("WARNING:   %d chain(s) of %d grid points (largest prime factor %d)\n", nChains[c], nLinks[c], max_prime_factor);
    }
    if (header_printed) {
      printf("WARNING: The NTFT parallel derivatives use cuFFT callbacks on these transforms. NVIDIA's cuFFT documentation, section 2.9.1\n"
             "WARNING: (https://docs.nvidia.com/cuda/cufft/index.html) says: \"Callback functions are not supported on transforms with a\n"
             "WARNING: dimension size that does not factor into primes smaller than 127.\" Chain lengths 137 and 229 were verified on\n"
             "WARNING: cuFFT 11.4.1 (dz and hyperz correct to about 1e-7). To avoid such lengths, change nx, ny or ntheta in [Dimensions]\n"
             "WARNING: (or jtwist in [Domain]).\n");
    }
  }
  
  // ikxLinked for NTFT stores both ikx and idz via combined index
  ikxLinked_h = (int**) malloc(sizeof(int*)*nClasses); 
  ikyLinked_h = (int**) malloc(sizeof(int*)*nClasses);

  for(int c=0; c<nClasses; c++) {
    ikxLinked_h[c] = (int*) malloc(sizeof(int)*nLinks[c]*nChains[c]);
    ikyLinked_h[c] = (int*) malloc(sizeof(int)*nLinks[c]*nChains[c]);
  }

  kFill_ntft(nClasses, nChains, nLinks, ikyLinked_h, ikxLinked_h, naky, nakx, jtwist, nz, mode,
             dims.mode_size_ref.data(), dims.mode_nums.data(), grids_->m0_h, grids_->Nyc);

  dG = (dim3*) malloc(sizeof(dim3)*nClasses);
  dB = (dim3*) malloc(sizeof(dim3)*nClasses);
  chain_launches.resize(nClasses);

  // abs_dz's MomentsG overload runs over every moment here (only GradParallelLinked skips those below abs_dz_m_min),
  // so its transforms share the all-moment plans and the plan map is the one without that skip; there is no k_z
  // operator (GradParallelLinked::parallel_terms) here, so its forward transform has no plan
  fft_map = chain_fft_plans(ntft_callback_roles, {grids_->Nmoms, grids_->Nmoms, 0});
  fft_plans = (cufftHandle*) malloc(sizeof(cufftHandle)*nClasses*fft_map.n_plans);

  // these are arrays of pointers to device memory
  ikxLinked = (int**) malloc(sizeof(int*)*nClasses);
  ikyLinked = (int**) malloc(sizeof(int*)*nClasses);
  G_linked = (cuComplex**) malloc(sizeof(cuComplex*)*nClasses);
  kzLinked = (float**) malloc(sizeof(float*)*nClasses);

  for(int c=0; c<nClasses; c++) {

    // The NTFT treats nLinks as the number of grid points per chain because it is not always a
    // a multiple of Nz, so this section is the same as the linked version without multiplying by Nz
    // JMH  

    // allocate and copy into device memory
    int nLC = nLinks[c]*nChains[c];
    checkCuda(cudaMalloc((void**) &ikxLinked[c], sizeof(int)*nLC));
    checkCuda(cudaMalloc((void**) &ikyLinked[c], sizeof(int)*nLC));

    CP_TO_GPU(ikxLinked[c], ikxLinked_h[c], sizeof(int)*nLC);
    CP_TO_GPU(ikyLinked[c], ikyLinked_h[c], sizeof(int)*nLC);

    G_linked[c] = alloc_scratch_or_device<cuComplex>(scratch, dims.class_elems[c], true);

    checkCuda(cudaMalloc((void**) &kzLinked[c], sizeof(float)*nLinks[c]));
    checkCuda(cudaMemset(kzLinked[c], 0,        sizeof(float)*nLinks[c]));


    int size = nLinks[c];
    for(int p=0; p<fft_map.n_plans; p++) {
      cufftHandle& fft_plan = fft_plans[c*fft_map.n_plans + p];
      size_t workSize;
      checkCuda(cufftCreate(&fft_plan));
      checkCuda(cufftMakePlanMany(fft_plan, 1, &size, NULL, 1, 0, NULL, 1, 0, CUFFT_C2C,
                                  nChains[c]*fft_map.moments[p], &workSize));
    }

    // initialize kzLinked
    init_kzLinkedNTFT <<<1,1>>> (kzLinked[c], nLinks[c], false);

    int nn1, nn2, nn3, nt1, nt2, nt3, nb1, nb2, nb3;

    nn1 = nLinks[c];                    nt1 = min( nn1, 32 );    nb1 = 1 + (nn1-1)/nt1;
    nn2 = nChains[c];                   nt2 = min( nn2,  4 );    nb2 = 1 + (nn2-1)/nt2; 
    nn3 = grids_->Nmoms;                nt3 = min( nn3,  4 );    nb3 = 1 + (nn3-1)/nt3;
    
    dB[c] = dim3(nt1, nt2, nt3);
    dG[c] = dim3(nb1, nb2, nb3);
    // y: the chains. One launch of dG[c] while nb2 <= 65535, as always; a class of more chains is launched in chunks
    // (round-3 audit F3), so that the one-pass kernels stay as they are
    chain_launches[c] = y_launches(nn2, nt2, MAX_BLOCK_DIM_YZ);
    
    //    dG[c] = dim3(1 + (grids_->Nz-1)/dB[c].x,
    //		 1 + (nLinks[c]*nChains[c]-1)/dB[c].y,
  }
  make_ikz_chains(nClasses, nLinks, nChains, 1, kzLinked, &ikz_chains_h, &ikz_chains);
  set_callbacks();

  // the chains seen from the grid layout (linked_chains::ntft_chain_grid_words: every grid point lies on exactly one
  // chain, (0, 0) included), then the end-damping profile of each chain point, per class over its chain launches
  // (grid z 1: no moments), for Linear_GK's instance (every NTFT species takes the dissipation tail), not K10's
  if (tail_grid) {
    chain_grid_ = new ChainGrid(nakx, naky, nz, grids_->Nmoms,
                                linked_chains::ntft_chain_grid_words(nClasses, nLinks, nChains, ikyLinked_h,
                                                                     ikxLinked_h, nakx, naky, nz),
                                G_linked, linked_chains::chain_grid_strides(nClasses, nLinks, nChains, 1));
    for(int c=0; c<nClasses; c++) {
      for_each_chain_launch(c, [&](dim3 grid, dim3 block, int offset) {
        damp_ends_nu_ntft <<< dim3(grid.x, grid.y, 1), dim3(block.x, block.y, 1) >>>
          (chain_grid_->points(), nLinks[c], nChains[c], ikxLinked[c] + offset, ikyLinked[c] + offset,
           pars_->damp_ends_widthfrac);
      });
    }
  }
  
  if(pars_->debug) this->linkPrint();
}

template <typename Launch> void GradParallelNTFT::for_each_chain_launch(int c, Launch launch) const
{
  for (const YLaunch& l : chain_launches[c])
    launch(dim3(dG[c].x, l.grid_y, dG[c].z), dim3(dB[c].x, l.block_y, dB[c].z), nLinks[c]*static_cast<int>(l.first));
}

GradParallelNTFT::~GradParallelNTFT()
{
  if (nLinks)  free(nLinks);
  if (nChains) free(nChains);
  if (dB)      free(dB);
  if (dG)      free(dG);

  for(int c=0; c<nClasses; c++) {
    if (ikxLinked_h[c])       free(ikxLinked_h[c]);
    if (ikyLinked_h[c])       free(ikyLinked_h[c]);
    if (ikxLinked[c])         cudaFree(ikxLinked[c]);
    if (ikyLinked[c])         cudaFree(ikyLinked[c]);
    if (kzLinked[c])          cudaFree(kzLinked[c]);
    free_if_unowned(G_linked[c], scratch_owned_);
  }
  if (fft_plans) {
    for(int p=0; p<nClasses*fft_map.n_plans; p++) cufftDestroy(fft_plans[p]);
    free(fft_plans);
  }

  if (ikxLinked_h)         free(ikxLinked_h);
  if (ikyLinked_h)         free(ikyLinked_h);

  if (ikxLinked)           free(ikxLinked);
  if (ikyLinked)           free(ikyLinked);
  if (G_linked)            free(G_linked);
  if (kzLinked)            free(kzLinked);
  if (hyperz_cb_data)      cudaFree(hyperz_cb_data);
  if (ikz_chains_h)        free(ikz_chains_h);
  if (ikz_chains)          cudaFree(ikz_chains);
  if (chain_grid_)         delete chain_grid_;
}

void GradParallelNTFT::dealias(MomentsG* G)
{
  // not yet implemented
}

void GradParallelNTFT::dealias(cuComplex* f)
{
  // not yet implemented
}

void GradParallelNTFT::zft(MomentsG* G) 
{
  for(int c=0; c<nClasses; c++) {
    for_each_chain_launch(c, [&](dim3 grid, dim3 block, int offset) {
      linkedCopyNTFT <<< grid, block >>> (G->G(), G_linked[c] + offset, nLinks[c], nChains[c], ikxLinked[c] + offset, ikyLinked[c] + offset, grids_->Nmoms);
    });

    checkCuda(cufftExecC2C (plan(ChainFFT::zft_forward, c), G_linked[c], G_linked[c], CUFFT_FORWARD));

    for_each_chain_launch(c, [&](dim3 grid, dim3 block, int offset) {
      linkedCopyBackNTFT <<< grid, block >>> (G_linked[c] + offset, G->G(), nLinks[c], nChains[c], ikxLinked[c] + offset, ikyLinked[c] + offset, grids_->Nmoms);
    });
  }
}

void GradParallelNTFT::zft_inverse(MomentsG* G) 
{
  for(int c=0; c<nClasses; c++) {
    for_each_chain_launch(c, [&](dim3 grid, dim3 block, int offset) {
      linkedCopyNTFT <<< grid, block >>> (G->G(), G_linked[c] + offset, nLinks[c], nChains[c], ikxLinked[c] + offset, ikyLinked[c] + offset, grids_->Nmoms);
    });

    checkCuda(cufftExecC2C (plan(ChainFFT::zft_inverse, c), G_linked[c], G_linked[c], CUFFT_INVERSE));

    for_each_chain_launch(c, [&](dim3 grid, dim3 block, int offset) {
      linkedCopyBackNTFT <<< grid, block >>> (G_linked[c] + offset, G->G(), nLinks[c], nChains[c], ikxLinked[c] + offset, ikyLinked[c] + offset, grids_->Nmoms);
    });
  }
}

// for a single moment m 
void GradParallelNTFT::zft(cuComplex* m, cuComplex* res)
{
  int nMoms=1;

  for(int c=0; c<nClasses; c++) {  // these only use the G(0,0) part of G_linked
    for_each_chain_launch(c, [&](dim3 grid, dim3 block, int offset) {
      linkedCopyNTFT <<< grid, block >>> (m, G_linked[c] + offset, nLinks[c], nChains[c], ikxLinked[c] + offset, ikyLinked[c] + offset, nMoms);
    });

    checkCuda(cufftExecC2C(plan(ChainFFT::zft_forward_singlemom, c), G_linked[c], G_linked[c], CUFFT_FORWARD));

    for_each_chain_launch(c, [&](dim3 grid, dim3 block, int offset) {
      linkedCopyBackNTFT <<< grid, block >>> (G_linked[c] + offset, res, nLinks[c], nChains[c], ikxLinked[c] + offset, ikyLinked[c] + offset, nMoms);
    });
  }
}
/*
// for a single moment m 
void GradParallelNTFT::zft_inverse(cuComplex* m, cuComplex* res)
{
  int nMoms=1;

  for(int c=0; c<nClasses; c++) {  // these only use the G(0,0) part of G_linked
    for_each_chain_launch(c, [&](dim3 grid, dim3 block, int offset) {
      linkedCopyNTFT <<< grid, block >>> (m, G_linked[c] + offset, nLinks[c], nChains[c], ikxLinked[c] + offset, ikyLinked[c] + offset, nMoms);
    });


    for_each_chain_launch(c, [&](dim3 grid, dim3 block, int offset) {
      linkedCopyBackNTFT <<< grid, block >>> (G_linked[c] + offset, res, nLinks[c], nChains[c], ikxLinked[c] + offset, ikyLinked[c] + offset, nMoms);
    });
  }
}
*/

// Every class's gather and transforms first, then one scatter of every class (chain_grid). The chains partition the grid
// points, so a class's gather never reads an element another class's scatter writes, even with G = res, and deferring
// the scatters changes no element.
void GradParallelNTFT::transform_chains(MomentsG* G, ChainFFT forward, ChainFFT inverse)
{
  for(int c=0; c<nClasses; c++) {
    // each "class" has a different number of links in the chains, and a different number of chains.
    for_each_chain_launch(c, [&](dim3 grid, dim3 block, int offset) {
      linkedCopyNTFT <<< grid, block >>> (G->G(), G_linked[c] + offset, nLinks[c], nChains[c], ikxLinked[c] + offset, ikyLinked[c] + offset, grids_->Nmoms);
    });

    checkCuda(cufftExecC2C (plan(forward, c), G_linked[c], G_linked[c], CUFFT_FORWARD));
    checkCuda(cufftExecC2C (plan(inverse, c), G_linked[c], G_linked[c], CUFFT_INVERSE));
  }
}

void GradParallelNTFT::dz(MomentsG* G, MomentsG* res, bool accumulate) 
{
  transform_chains(G, ChainFFT::dz_forward, ChainFFT::dz_inverse);
  ChainGridTail t = {};
  t.chains_first = 0;
  t.accumulate = accumulate;
  t.scale = 1.0;
  chain_grid_->tail(t, nullptr, nullptr, nullptr, nullptr, nullptr, specie{}, res->G());
}

void GradParallelNTFT::dz2(MomentsG* G) 
{
  for(int c=0; c<nClasses; c++) {
    // each "class" has a different number of links in the chains, and a different number of chains.
    for_each_chain_launch(c, [&](dim3 grid, dim3 block, int offset) {
      linkedCopyNTFT <<< grid, block >>> (G->G(), G_linked[c] + offset, nLinks[c], nChains[c], ikxLinked[c] + offset, ikyLinked[c] + offset, grids_->Nmoms);
    });

    checkCuda(cufftExecC2C (plan(ChainFFT::dz2_forward, c), G_linked[c], G_linked[c], CUFFT_FORWARD));
    checkCuda(cufftExecC2C (plan(ChainFFT::dz_inverse, c), G_linked[c], G_linked[c], CUFFT_INVERSE));

    for_each_chain_launch(c, [&](dim3 grid, dim3 block, int offset) {
      linkedCopyBackNTFT <<< grid, block >>> (G_linked[c] + offset, G->G(), nLinks[c], nChains[c], ikxLinked[c] + offset, ikyLinked[c] + offset, grids_->Nmoms);
    });
  }
}

// for a single moment m 
void GradParallelNTFT::dz(cuComplex* m, cuComplex* res, bool accumulate)
{
  int nMoms=1;

  for(int c=0; c<nClasses; c++) {
    // these only use the G(0,0) part of G_linked
    for_each_chain_launch(c, [&](dim3 grid, dim3 block, int offset) {
      linkedCopyNTFT <<< grid, block >>> (m, G_linked[c] + offset, nLinks[c], nChains[c], ikxLinked[c] + offset, ikyLinked[c] + offset, nMoms);
    });

    checkCuda(cufftExecC2C(plan(ChainFFT::dz_forward_singlemom, c), G_linked[c], G_linked[c], CUFFT_FORWARD));
    checkCuda(cufftExecC2C(plan(ChainFFT::dz_inverse_singlemom, c), G_linked[c], G_linked[c], CUFFT_INVERSE));

    if(accumulate) {
      for_each_chain_launch(c, [&](dim3 grid, dim3 block, int offset) {
        linkedAccumulateBackNTFT <<< grid, block >>> (G_linked[c] + offset, res, nLinks[c], nChains[c], ikxLinked[c] + offset, ikyLinked[c] + offset, nMoms, 1.0);
      });
    } else {
      for_each_chain_launch(c, [&](dim3 grid, dim3 block, int offset) {
        linkedCopyBackNTFT <<< grid, block >>> (G_linked[c] + offset, res, nLinks[c], nChains[c], ikxLinked[c] + offset, ikyLinked[c] + offset, nMoms);
      });
    }
  }
}

void GradParallelNTFT::hyperz(MomentsG* G, MomentsG* res, float nu, bool accumulate) 
{
  for(int c=0; c<nClasses; c++) {
    // each "class" has a different number of links in the chains, and a different number of chains.
    for_each_chain_launch(c, [&](dim3 grid, dim3 block, int offset) {
      linkedCopyNTFT <<< grid, block >>> (G->G(), G_linked[c] + offset, nLinks[c], nChains[c], ikxLinked[c] + offset, ikyLinked[c] + offset, grids_->Nmoms);
    });

    checkCuda(cufftExecC2C (plan(ChainFFT::hyperz_forward, c), G_linked[c], G_linked[c], CUFFT_FORWARD));
    checkCuda(cufftExecC2C (plan(ChainFFT::hyperz_inverse, c), G_linked[c], G_linked[c], CUFFT_INVERSE));

    if(accumulate) {
      for_each_chain_launch(c, [&](dim3 grid, dim3 block, int offset) {
        linkedAccumulateBackNTFT <<< grid, block >>> (G_linked[c] + offset, res->G(), nLinks[c], nChains[c], ikxLinked[c] + offset, ikyLinked[c] + offset, grids_->Nmoms, nu);
      });
    } else {
      for_each_chain_launch(c, [&](dim3 grid, dim3 block, int offset) {
        linkedCopyBackNTFT <<< grid, block >>> (G_linked[c] + offset, res->G(), nLinks[c], nChains[c], ikxLinked[c] + offset, ikyLinked[c] + offset, grids_->Nmoms);
      });
    }
  }
}

void GradParallelNTFT::abs_dz_transform(MomentsG* G)
{
  transform_chains(G, ChainFFT::abs_dz_forward, ChainFFT::dz_inverse);
}

void GradParallelNTFT::abs_dz(MomentsG* G, MomentsG* res) 
{
  abs_dz_transform(G);
  ChainGridTail t = {};
  t.chains_first = 0;
  t.accumulate = true;
  t.scale = 1.0;
  chain_grid_->tail(t, nullptr, nullptr, nullptr, nullptr, nullptr, specie{}, res->G());
}

void GradParallelNTFT::dz2(cuComplex* m, cuComplex* res)
{
  int nMoms=1;
  for(int c=0; c<nClasses; c++) {
    // these only use the G(0,0) part of G_linked
    for_each_chain_launch(c, [&](dim3 grid, dim3 block, int offset) {
      linkedCopyNTFT <<< grid, block >>> (m, G_linked[c] + offset, nLinks[c], nChains[c], ikxLinked[c] + offset, ikyLinked[c] + offset, nMoms);
    });

    checkCuda(cufftExecC2C(plan(ChainFFT::dz2_forward_singlemom, c), G_linked[c], G_linked[c], CUFFT_FORWARD));
    checkCuda(cufftExecC2C(plan(ChainFFT::dz_inverse_singlemom, c), G_linked[c], G_linked[c], CUFFT_INVERSE));

    for_each_chain_launch(c, [&](dim3 grid, dim3 block, int offset) {
      linkedCopyBackNTFT <<< grid, block >>> (G_linked[c] + offset, res, nLinks[c], nChains[c], ikxLinked[c] + offset, ikyLinked[c] + offset, nMoms);
    });
  }
}

// for a single moment m
void GradParallelNTFT::abs_dz(cuComplex* m, cuComplex* res, bool accumulate)
{
  int nMoms=1;

  for(int c=0; c<nClasses; c++) {
    // these only use the G(0,0) part of G_linked
    for_each_chain_launch(c, [&](dim3 grid, dim3 block, int offset) {
      linkedCopyNTFT <<< grid, block >>> (m, G_linked[c] + offset, nLinks[c], nChains[c], ikxLinked[c] + offset, ikyLinked[c] + offset, nMoms);
    });

    checkCuda(cufftExecC2C(plan(ChainFFT::abs_dz_forward_singlemom, c), G_linked[c], G_linked[c], CUFFT_FORWARD));
    checkCuda(cufftExecC2C(    plan(ChainFFT::dz_inverse_singlemom, c), G_linked[c], G_linked[c], CUFFT_INVERSE));

    for_each_chain_launch(c, [&](dim3 grid, dim3 block, int offset) {
      linkedCopyBackNTFT <<< grid, block >>> (G_linked[c] + offset, res, nLinks[c], nChains[c], ikxLinked[c] + offset, ikyLinked[c] + offset, nMoms);
    });
  }
}

int compare_ntft (const void * a, const void * b)
{
  return ( *(int*)a - *(int*)b );
}

int GradParallelNTFT::get_mode_nums_ntft(int *mode_nums, int nz, int naky, int nakx, int jtwist, const int *m0, int nyc, const float *ky) // JMH
{
  // this function assigns every grid point in the 3D array mode_nums to a corresponding NTFT ballooning mode
  // also identifies total number of ballooning modes "mode"
  // for jtwist > 0, we start search for new modes in bottom left, but piece together modes 
  // from right to left
  int idz_prime, idx_constant, idx_prime, idz_start; 
  int mode = 0;
  
  for(int idy=0; idy<naky; idy++) { 
    if (ky[idy] < 1e-10) { // special case for zonal mode
      for(int idx=0; idx<nakx; idx++) {
	 mode++;
	 for (int idz=0; idz<nz; idz++) {
	    mode_nums[compact_idx(idy, idx, idz, naky, nakx)] = mode;
	 }
      }
    } else {
      for(int idx=0; idx<nakx; idx++) {
        for(int idz=0; idz<nz; idz++) {
          if (mode_nums[compact_idx(idy, idx, idz, naky, nakx)] == 0) { //if you find a grid point not assigned to a mode
  	    
  	    // once new mode is found, need to find farthest -z point to start assembling
            idz_start = idz;
  	    idx_constant = idx + m0[idy + nyc * idz];
  	    while (idx_constant - m0[idy + nyc * ((idz_start-1+nz)%nz)] - floor((idz_start-1)/(1.0*nz))*jtwist*idy >= 0 && idx_constant - m0[idy + nyc * ((idz_start-1+nz) %nz)] - floor((idz_start-1)/(1.0*nz))*jtwist*idy < nakx) {
  	      if (idz_start == 0) {
  	        idx_constant = idx_constant + jtwist * idy;
  	        idz_start = nz - 1;
  	      } else {
  	        idz_start--;
  	      }
  	    }
  	     
  	    mode++; // increment the mode number once you find start of mode
    	    idz_prime = idz_start;
  	    while(idx_constant - m0[idy + nyc * idz_prime] < nakx && idx_constant - m0[idy + nyc * idz_prime] >= 0) {
  	      idx_prime = idx_constant - m0[idy+ nyc * idz_prime];
  	      mode_nums[compact_idx(idy, idx_prime, idz_prime, naky, nakx)] = mode;
  	      if (idz_prime == nz - 1) { // if at end of row, shift upwards and restart from right
  		idx_constant = idx_constant - jtwist * idy;
  		idz_prime = 0;
              } else { 
  		idz_prime++;
  	      }
  	    }
  	  }
  	}
      }
    } 
  }
  return mode;
}
int GradParallelNTFT::get_nClasses_ntft(int *mode_size, int *mode_size_ref, const int *mode_nums, int naky, int nakx, int nz, int mode)
{ // JMH

  // this uses the data from the get mode nums function to identify the number of classes
  // loop through grid and count how many grid points in each ballooning mode
  for(int idy=0; idy<naky; idy++) {
    for(int idx=nakx-1; idx>=0; idx--) {
       for(int idz=0; idz<nz; idz++) {
	 // add one to the mode length corresponding to that grid point, this is analagous to n_k
	 mode_size[mode_nums[compact_idx(idy, idx, idz, naky, nakx)]-1]++;
       	 mode_size_ref[mode_nums[compact_idx(idy, idx, idz, naky, nakx)]-1]++; //should be identical arrays
       }
    }
  }

  qsort(mode_size, mode, sizeof(int), compare_ntft); //sort mode_size into increasing order

  // count how many different classes
  int nClasses = 1;
  for(int k=0; k<mode-1; k++){
    if(mode_size[k] != mode_size[k+1]) {
      nClasses++;
    }
  }
  return nClasses;
}
void GradParallelNTFT::get_nChains_nLinks_ntft(const int *mode_size, int *nLinks, int *nChains, int nClasses, int mode) // JMH
{
  // this function fills nLinks and nChains arrays for each class (where a class represents a ballooning mode of different size)
  // nLinks[c] = number of GRID POINTS (not 2pi segments) in a ballooning mode of class c
  // nChains[c] = number of ballooning modes with length nLinks[c] in class c
  for(int c=0; c<nClasses; c++) {
    nChains[c] = 1;
    nLinks[c] = 0;
  }
  int c=0;
  for(int k=1; k<mode; k++) {
    if(mode_size[k] == mode_size[k-1]) {
      nChains[c]++;
    } else {
      nLinks[c] = mode_size[k-1];
      c++;
    }
  }
  nLinks[nClasses-1] = mode_size[mode-1];
}

void GradParallelNTFT::kFill_ntft(int nClasses, const int *nChains, const int *nLinks, int **ikyNTFT, int **ikxdzNTFT, int naky, int nakx, int jtwist, int nz, int mode, const int *mode_size_ref, const int *mode_nums, const int* m0, int nyc) // JMH
{
 
  // this function fills the ky and kx index arrays corresponding to each class c
  // fill order in kx depends on sign of jtwist, but will always fill from -z to +z
 
  int n, p, idx0;
  int idz_prime, idx_constant, idx_prime, idz_start;
  for(int ic=0; ic<nClasses; ic++) {
    n = -1; //keeps track of number of chains with same nLinks for indexing purposes
    for(int i=0; i<mode; i++) { 
      //check if the # of grid points at that class index is = to the # of grid points of the mode
      if (nLinks[ic] == mode_size_ref[i]) {
	n++; //chain number index
	p=0; //grid point number in chain index
        for(int idy=0; idy<naky; idy++) {
          if (idy == 0) { // special case for zonal mode
            for(int idx=0; idx<nakx; idx++) {
              if (mode_nums[compact_idx(idy, idx, 0, naky, nakx)] == i + 1) {
		idx0 = calc_idx0(idx, nakx);
	        for (int idz=0; idz<nz; idz++) {
	          ikxdzNTFT[ic][p + nLinks[ic] * n] = idx0 + nakx * idz;
	          ikyNTFT[ic][p+ nLinks[ic] * n] = idy;
	          p++;
	        }
              }
            }
	  } else {
            for(int idx=0; idx<nakx; idx++) {
              for(int idz=0; idz<nz; idz++) {
                if (mode_nums[compact_idx(idy, idx, idz, naky, nakx)] == i + 1) { //if you find a grid point assigned to the mode number you're looking for

                  // find the start of the mode
                  idz_start = idz;
                  idx_constant = idx + m0[idy + nyc * idz];
                  while (idx_constant - m0[idy + nyc * ((idz_start-1+nz)%nz)] - floor((idz_start-1)/(1.0*nz))*jtwist*idy >= 0 && idx_constant - m0[idy + nyc * ((idz_start-1+nz) %nz)] - floor((idz_start-1)/(1.0*nz))*jtwist*idy < nakx) {
                    if (idz_start == 0) {
  	              idx_constant = idx_constant + jtwist * idy;
                      idz_start = nz - 1;
                    } else {
  	              idz_start--;
                    }
                  }
        
                  //assemble ikxdz and iky grids from -z to +z
  	          idz_prime = idz_start;
              	  while(idx_constant - m0[idy + nyc * idz_prime] < nakx && idx_constant - m0[idy + nyc * idz_prime] >= 0 && p < nLinks[ic]) {
                    idx_prime = idx_constant - m0[idy+ nyc * idz_prime];
		    idx0 = calc_idx0(idx_prime, nakx);
                    ikxdzNTFT[ic][p + nLinks[ic] * n] = idx0 + nakx * idz_prime;
                    ikyNTFT[ic][p + nLinks[ic] * n] = idy;
                    p++;
                    if (idz_prime == nz - 1) { // if at end of row, shift upwards and restart from right
  	              idx_constant = idx_constant - jtwist * idy;
  	      	      idz_prime = 0;
  	      	     } else { 
  	              idz_prime++;
  	      	    }
                  }
                  idx = nakx - 1; //terminate for loops after you find a mode once
                  idz = nz - 1; 
                }
              }
            }
	  }
        }
      }  
    }
  }
}

int GradParallelNTFT::calc_idx0(int idx, int nakx) {
  // Convert sequential NTFT idx in [0, nakx) (ordered negative to positive) to compact slot iakx in [0, nakx).
  return signed_kx_to_compact_kx(idx - (nakx / 2), nakx);
}

void GradParallelNTFT::linkPrint() {
  printf("Printing links...\n");

  for(int c=0; c<nClasses; c++) {
    for(int n=0; n<nChains[c]; n++) {
      for(int p=0; p<nLinks[c]; p++) {
        const int iakx = ikxLinked_h[c][p+nLinks[c]*n] % grids_->Nakx;
        printf("(%d,%d) ", ikyLinked_h[c][p+nLinks[c]*n], compact_kx_to_signed_kx(iakx, grids_->Nakx));
      }
      printf("\n");
    }
    printf("\n\n");
  }
}

void GradParallelNTFT::set_callbacks()
{
  checkCuda(cudaDeviceSynchronize());
  cufftCallbackStoreC   zfts_LinkedNTFT_callbackPtr_h;
  cufftCallbackStoreC    i_kzLinkedNTFT_callbackPtr_h;
  cufftCallbackStoreC  abs_kzLinkedNTFT_callbackPtr_h;
  cufftCallbackStoreC   mkz2_LinkedNTFT_callbackPtr_h;
  cufftCallbackStoreC hyperkzLinkedNTFT_callbackPtr_h;


  checkCuda(cudaMemcpyFromSymbol(&zfts_LinkedNTFT_callbackPtr_h, 
                     GPU_SYMBOL(zfts_LinkedNTFT_callbackPtr), 
                     sizeof(zfts_LinkedNTFT_callbackPtr_h)));
  checkCuda(cudaMemcpyFromSymbol(&i_kzLinkedNTFT_callbackPtr_h, 
                     GPU_SYMBOL(i_kzLinkedNTFT_callbackPtr), 
                     sizeof(i_kzLinkedNTFT_callbackPtr_h)));
  checkCuda(cudaMemcpyFromSymbol(&hyperkzLinkedNTFT_callbackPtr_h, 
                     GPU_SYMBOL(hyperkzLinkedNTFT_callbackPtr), 
                     sizeof(hyperkzLinkedNTFT_callbackPtr_h)));
  checkCuda(cudaMemcpyFromSymbol(&mkz2_LinkedNTFT_callbackPtr_h, 
                     GPU_SYMBOL(mkz2_LinkedNTFT_callbackPtr), 
                     sizeof(i_kzLinkedNTFT_callbackPtr_h)));
  checkCuda(cudaMemcpyFromSymbol(&abs_kzLinkedNTFT_callbackPtr_h, 
                     GPU_SYMBOL(abs_kzLinkedNTFT_callbackPtr), 
                     sizeof(abs_kzLinkedNTFT_callbackPtr_h)));

  // the hyperz callback reads its class's {nLinks, p_hyper_z} at run time, so every class needs its own pair
  std::vector<int> hyperz_cb_data_h(2*nClasses);
  for(int c=0; c<nClasses; c++) {
    hyperz_cb_data_h[2*c]   = nLinks[c];
    hyperz_cb_data_h[2*c+1] = pars_->p_hyper_z;
  }
  checkCuda(cudaMalloc((void**) &hyperz_cb_data, sizeof(int)*2*nClasses));
  CP_TO_GPU(hyperz_cb_data, hyperz_cb_data_h.data(), sizeof(int)*2*nClasses);

  // the store callback of each transform in ntft_callback_roles, and the data it reads
  struct StoreCallback { cufftCallbackStoreC routine; void* info; };
  auto store_callback = [&](ChainFFT role, int c) -> StoreCallback {
    switch (role) {
    case ChainFFT::zft_forward:              return {zfts_LinkedNTFT_callbackPtr_h, kzLinked[c]};
    case ChainFFT::dz_forward:
    case ChainFFT::dz_forward_singlemom:     return {i_kzLinkedNTFT_callbackPtr_h, ikz_chains + c};
    case ChainFFT::hyperz_forward:           return {hyperkzLinkedNTFT_callbackPtr_h, hyperz_cb_data + 2*c};
    case ChainFFT::abs_dz_forward:
    case ChainFFT::abs_dz_forward_singlemom: return {abs_kzLinkedNTFT_callbackPtr_h, kzLinked[c]};
    case ChainFFT::dz2_forward:
    case ChainFFT::dz2_forward_singlemom:    return {mkz2_LinkedNTFT_callbackPtr_h, kzLinked[c]};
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
    printf("Error: ntft_callback_roles lists chain transform %d, which has no store callback.\n", static_cast<int>(role));
    exit(1);
  };

  for(int c=0; c<nClasses; c++) {
    for(ChainFFT role : ntft_callback_roles) {
      StoreCallback cb = store_callback(role, c);
      checkCuda(cufftXtSetCallback(plan(role, c), (void**) &cb.routine, CUFFT_CB_ST_COMPLEX, &cb.info));
    }
  }
  checkCuda(cudaDeviceSynchronize());
  checkCuda(cudaGetLastError());
}

void GradParallelNTFT::clear_callbacks()
{
  for(int c=0; c<nClasses; c++) {
    cudaDeviceSynchronize();
    for(ChainFFT role : ntft_callback_roles) cufftXtClearCallback(plan(role, c), CUFFT_CB_ST_COMPLEX);
    cudaDeviceSynchronize();
    checkCuda(cudaGetLastError());
  }
}
          

