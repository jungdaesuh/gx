#pragma once
// The chain layout of GradParallelLinked (the twist-and-shift linked boundary): which (ky, kx) modes form the chains of
// each class, and where element (ky, kx, z, (l, m)) of a field lies in the class arrays G_linked[c] that the chain
// transforms run on. Plain C++ with host-device index functions, so that the CPU test
// (unit_tests/src/test_linked_chains.cpp) runs the production construction and the producers' scatter index.
#include <algorithm>
#include <climits>
#include <cstdlib>
#include <vector>

#include "chain_fft_plans.h" // chain_moment_offset
#include "compact_modes.h"
#include "element_count.h"
#include "kernel_limits.h" // chain_word_violations
#include "kperp_min.h" // evolved_kx_count, evolved_ky_count: the 2/3-rule mode counts

#if defined(__CUDACC__) || defined(__HIPCC__)
#define GX_LINKED_CHAINS_HD __host__ __device__
#else
#define GX_LINKED_CHAINS_HD
#endif

// Where a chain point's elements lie in its class array: (z, idlm) at offset + z + stride idlm, for link p of chain n
// of a class of n_links links of nz points and n_chains chains (p_map, n_map, nLinks_map, nChains_map at the point).
// That is linkedCopy's idlink = z + nz (idk + nLinks nChains idlm) with idk = p + nLinks n.
struct ChainLine {
  unsigned int offset; // nz (p + n_links n)
  unsigned int stride; // nz n_links n_chains: one (l, m) moment of the class
};

GX_LINKED_CHAINS_HD inline ChainLine chain_line(int nz, int p, int n_links, int n, int n_chains)
{
  const unsigned int z = nz, links = n_links;
  return {z*(p + links*n), z*links*n_chains};
}

// The word of (z, idlm) of a chain point in its class array, relative to the line's offset: z + stride idlm.
GX_LINKED_CHAINS_HD inline unsigned int chain_word(ChainLine line, unsigned int z, unsigned int idlm)
{
  return z + line.stride*idlm;
}

// The chains of a GradParallelLinked or GradParallelNTFT seen from the compact spectral grid layout, as indices
// (ChainGrid, grad_parallel.h, makes them the device records ChainGridPoint): per compact (ky, kx, z) grid point
// idxyz = idy + naky (iakx + nakx z), the class of the point's chain and the word of its (l, m) moment 0 in the class
// array (moment idlm: word + the class's words per moment x idlm); class -1 where the scatters write nothing ((0, 0) on
// GradParallelLinked).
struct ChainGridWord {
  int c;
  unsigned int word;
};

// Laguerre l and local Hermite m_local of (l, m) moment index idlm (G, the chains: idlm = l + nl m_local)
struct MomentLM {
  unsigned int l;
  unsigned int m_local;
};

GX_LINKED_CHAINS_HD inline MomentLM moment_lm(unsigned int idlm, int nl)
{
  return {idlm % nl, idlm / nl};
}

// The global Hermite moment of (l, m) moment index idlm on a rank holding the global moments from m_lo on
GX_LINKED_CHAINS_HD inline unsigned int hermite_moment(unsigned int idlm, int nl, int m_lo)
{
  return idlm / nl + m_lo;
}

// Launch of the chain producers (streaming_rhs_linked, hypercollisions_kz_linked, h_gather_linked) over n_points chain
// points (map indices k), nz points z and n_moments (l, m) moments: k on x, z on y, the moments on z in a grid-stride
// loop.
//   - Block (8, min(nz, 4), 8). With nz >= 4 a warp is 8 consecutive k (mostly consecutive ky: adjacent words of the
//     grid layout, 64 bytes per load) by 4 consecutive z (32 contiguous bytes of a chain line per store) of one moment;
//     with nz < 4 it holds several moments of its 8 k.
//   - Grid: every k and z, and on z the fewest blocks of moments that give the device resident_threads threads (its
//     SMs x threads per SM) and leave no thread more than max_moments_per_thread moments to walk, never more than one
//     thread per moment or max_grid_z blocks. A producer over no moment gets grid z = 1, a valid launch that writes
//     nothing.
struct ChainProducerLaunch {
  unsigned int block_x, block_y, block_z;
  unsigned int grid_x, grid_y, grid_z;
};

// max_moments_per_thread of the two producers.
// streaming_rhs_linked: no bound. Its term reads g_{m-1} and g_{m+1}, so each word of g is read for two moments; when
// the k-z plane fills the device, grid z is 1, each block holds every moment of its points and both reads come from
// one block (A100, w7x: 151 us with the moments split over two blocks, 123 us in one).
constexpr int streaming_rhs_linked_moments_per_thread = INT_MAX;
// hypercollisions_kz_linked reads each word of g once, and is slower when a thread walks more than a few moments
// (A100, w7x: 78, 75, 75 and 85 us with at most 1, 2, 4 and 7 moments per thread).
constexpr int hypercollisions_kz_linked_moments_per_thread = 4;
// h_gather_linked reads each word of g once, as hypercollisions_kz_linked does, so it takes that producer's bound.
constexpr int h_gather_linked_moments_per_thread = 4;
// Coalesced chain-to-grid scatters (scatter_damp_linked_coalesced, linkedCopyBackAll_coalesced,
// linkedAccumulateBackAll_coalesced) and chain_grid_tail_coalesced read each chain word once and write each grid
// element once, sharing the same 8 k x min(Nz, 4) z warp coalescing shape and 4-moment bound.
constexpr int scatter_linked_moments_per_thread = 4;
constexpr int chain_grid_tail_moments_per_thread = 4;

inline ChainProducerLaunch chain_producer_launch(int n_points, int nz, int n_moments, int max_moments_per_thread,
                                                 int resident_threads, int max_grid_z)
{
  const long long bx = 8, by = nz < 4 ? nz : 4, bz = 8;
  const long long gx = 1 + (n_points - 1)/bx, gy = 1 + (nz - 1)/by;
  const long long gz_one_thread_per_moment = n_moments < 1 ? 1 : 1 + (n_moments - 1)/bz;
  const long long gz_resident = 1 + (resident_threads - 1)/(gx*gy*bx*by*bz);
  const long long gz_moments_per_thread = n_moments < 1 ? 1 : 1 + (n_moments - 1)/(bz*max_moments_per_thread);
  const long long gz = std::min({std::max(gz_resident, gz_moments_per_thread), gz_one_thread_per_moment,
                                 static_cast<long long>(max_grid_z)});
  return {static_cast<unsigned int>(bx), static_cast<unsigned int>(by), static_cast<unsigned int>(bz),
          static_cast<unsigned int>(gx), static_cast<unsigned int>(gy), static_cast<unsigned int>(gz)};
}

// The chain construction (Mike Beer's thesis): get_nClasses counts the classes (chain lengths) and fills the links to
// the left and right of each mode, get_nLinks_nChains the links and chains per class, and kFill the modes of every
// chain (ky, kx: grid indices, kx shifted by nshift = nx - nakx above (nakx+1)/2) and the maps from a mode to its class,
// chain and class sizes. Indexing of the per-mode arrays: idy + naky*idx over the naky x nakx unaliased modes.
namespace linked_chains {

inline int compare (const void * a, const void * b)
{
  return ( *(int*)a - *(int*)b );
}

inline int get_nClasses(int *idxRight, int *idxLeft, int *linksR, int *linksL,
				     int *n_k, int naky, int nakx, int jshift0)
{  
  int idx0, idxL, idxR;

  
  for(int idx=0; idx<nakx; idx++) {
    for(int idy=0; idy<naky; idy++) {
      
      //map indices to kx indices
      if(idx < (nakx+1)/2 ) {
        idx0 = idx;     
      } else {
        idx0 = idx - nakx;
      }       
              
      if(idy == 0) {                 
        idxL = idx0;
	idxR = idx0;
      } else {
        // signs here are correct according to Mike Beer's thesis
        idxL = idx0 + idy*jshift0;
	idxR = idx0 - idy*jshift0;
      }
      
      //remap to usual indices
      if(idxL >= 0 && idxL < (nakx+1)/2) {
        idxLeft[idy + naky*idx] = idxL;
      } else if( idxL+nakx >= (nakx+1)/2 && idxL+nakx < nakx ) {
        idxLeft[idy + naky*idx] = idxL + nakx;                   //nshift
      } else {
        idxLeft[idy + naky*idx] = -1;
      }
      
      if(idxR >= 0 && idxR < (nakx+1)/2) {
        idxRight[idy + naky*idx] = idxR;
      } else if( idxR+nakx >= (nakx+1)/2 && idxR+nakx <nakx ) {
        idxRight[idy + naky*idx] = idxR + nakx;
      } else {
        idxRight[idy + naky*idx] = -1;
      }
    }
  }

  
  for(int idx=0; idx<nakx; idx++) {
    for(int idy=0; idy<naky; idy++) {
      
      
      //count the links for each region
      //linksL = number of links to the left of current position
      
      linksL[idy + naky*idx] = 0;     
      
      int idx_star = idx;
      
      while(idx_star != idxLeft[idy + naky*idx_star] && idxLeft[idy + naky*(idx_star)] >= 0) {
        //increment left links counter, and move to next link to left
	//until idx of link to left is negative or same as current idx
	linksL[idy + naky*idx]++;
	idx_star = idxLeft[idy + naky*(idx_star)];
      }	  
     
      //linksR = number of links to the right
      linksR[idy + naky*idx] = 0;     
      idx_star = idx;
      while(idx_star != idxRight[idy + naky*idx_star] && idxRight[idy + naky*idx_star] >= 0) {
        linksR[idy + naky*idx]++;
        idx_star = idxRight[idy + naky*idx_star];
      }	       
    }
  }

  
  //now we set up class array
  //nClasses = # of classes  
  
  //first count number of links for each (kx,ky)
  int k = 0;
  
  for(int idx=0; idx<nakx; idx++) {
    for(int idy=0; idy<naky; idy++) {
      n_k[k] = 1 + linksL[idy + naky*idx] + linksR[idy + naky*idx];
      k++;
    }
  }

  
  //count how many unique values of n_k there are, which is the number of classes
  
  //sort...
  qsort(n_k, naky*nakx, sizeof(int), compare);   
  
  //then count
  int nClasses = 1;
  for(int k=0; k<naky*nakx-1; k++) {
    if(n_k[k] != n_k[k+1])
      nClasses= nClasses + 1;
  }
  return nClasses;  
}

inline void get_nLinks_nChains(int *nLinks, int *nChains, int *n_k, int nClasses, int naky, int nakx)
{
  for(int c=0; c<nClasses; c++) {
    nChains[c] = 1;
    nLinks[c] = 0;
  }
  
  //fill the nChains and nLinks arrays
  int c = 0;
  for(int k=1; k<naky*nakx; k++) {
    if(n_k[k] == n_k[k-1])
      nChains[c]++;
    else {
      nLinks[c] = n_k[k-1];
      nChains[c] = nChains[c]/nLinks[c];
      c++;
    }
  }
  c = nClasses-1;
  nLinks[c] = n_k[naky*nakx-1];
  nChains[c] = nChains[c]/nLinks[c];
  
}  


inline void kt2ki(int idy, int idx, int *c, int *p, int* linksL, int* linksR, int nClasses, int* nLinks, int naky)
{
  //get nLinks in the current chain
  int np_k = 1 + linksL[idy + naky*idx] + linksR[idy + naky*idx];
  
  //find which class corresponds to this nLinks
  for(int i=0; i<nClasses; i++) {
    if(nLinks[i] == np_k) {
      *c= i;
      break;
    }
  }
  
  *p = linksL[idy + naky*idx];
} 


// map (p, n) -> (iky, ikx) for class c
// where p is the link index, and n is the chain index
inline void fill(int *ky, int *kx, int idy, int idx, int *idxRight,
	  [[maybe_unused]] int c, int p, int n, int naky, int nakx, int nshift, int nLinks) {
  int idx0;
  if(idx < (nakx+1)/2)
    idx0=idx;
  else  
    idx0=idx+nshift;
    
  ky[p+nLinks*n] = idy;
  kx[p+nLinks*n] = idx0;
  int idxR=idx;
  
  for(p=1; p<nLinks; p++) {
    idxR = idxRight[idy + naky*idxR];
    
    ky[p + nLinks*n] = idy;
    if(idxR < (nakx+1)/2) {      
      kx[p + nLinks*n] = idxR;
    } else {
      kx[p + nLinks*n] = idxR+nshift;
    }   
  }
}
  
inline void kFill(int nClasses, int *nChains, int *nLinks,
			       int **ky, int **kx, int *linksL, int *linksR, int *idxRight, int *nLinks_map, int *nChains_map, int *n_map, int *c_map, int naky, int nakx, int nx) 
{
  int nshift = nx-nakx;
  //fill the kx and ky arrays
  for(int ic=0; ic<nClasses; ic++) {
    int n = 0;
    int  p, c = -1; // kt2ki sets c for every mode (its chain length is a class's)
    for(int idy=0; idy<naky; idy++) {
      for(int idx=0; idx<nakx; idx++) {
        kt2ki(idy, idx, &c, &p, linksL, linksR, nClasses, nLinks, naky);
     	if(c==ic) {	  
	  if(p==0) {	 
	    fill(ky[c], kx[c], idy, idx, idxRight, c, p, n, naky, nakx, nshift, nLinks[c]);
	    n++;
	  }
	}
      }
    }
  }

  for (int c=0; c<nClasses; c++) {
    for(int n=0; n<nChains[c]; n++) {
      for(int p=0; p<nLinks[c]; p++) {
        int iky = ky[c][p+nLinks[c]*n];
        int ikx = kx[c][p+nLinks[c]*n];
        if(ikx >= (nakx+1)/2) ikx -= nshift;
        c_map[iky + ikx*naky] = c;
        n_map[iky + ikx*naky] = n;
        nLinks_map[iky + ikx*naky] = nLinks[c];
        nChains_map[iky + ikx*naky] = nChains[c];
      }
    }
  }
}      	

// The compact grid view (ChainGridWord) of the linked chains of kFill: chain point idk = p + nLinks n of class c, at
// FFT grid point (ky[c][idk], kx[c][idk]), maps to compact slot (iky, iakx = fft_kx_to_compact_kx(ikx, nx, nakx)) and
// holds (z, idlm) at linkedCopy's word z + nz (idk + nLinks nChains idlm), so its word for (z, moment 0) is z + nz idk.
// (0, 0) stays at class -1: linkedCopyBackAll and linkedAccumulateBackAll skip it (`unmasked`), and the grid view's
// scatters do the same. nakx naky nz entries.
inline std::vector<ChainGridWord> chain_grid_words(int nClasses, const int* nLinks, const int* nChains,
                                                   const int* const* ky, const int* const* kx, int nx, int nakx,
                                                   int naky, int nz)
{
  std::vector<ChainGridWord> words(element_count(nakx, naky, nz), ChainGridWord{-1, 0});
  for (int c = 0; c < nClasses; c++) {
    for (int idk = 0; idk < nLinks[c]*nChains[c]; idk++) {
      const int iky = ky[c][idk], ikx = kx[c][idk];
      if (iky == 0 && ikx == 0) continue;
      const int iakx = fft_kx_to_compact_kx(ikx, nx, nakx);
      for (int z = 0; z < nz; z++) {
        words[iky + static_cast<std::size_t>(naky)*(iakx + static_cast<std::size_t>(nakx)*z)] =
          {c, static_cast<unsigned int>(z + nz*idk)};
      }
    }
  }
  return words;
}

// The words of one (l, m) moment in each class array of a grid view (ChainGrid's stride): points_per_link nLinks nChains,
// points_per_link = nz for GradParallelLinked (a link is nz points; linkedCopy's z + nz (idk + nLinks nChains idlm)),
// 1 for GradParallelNTFT (nLinks counts grid points; linkedCopyNTFT's idpn + nLinks nChains idlm).
inline std::vector<std::size_t> chain_grid_strides(int nClasses, const int* nLinks, const int* nChains,
                                                   int points_per_link)
{
  std::vector<std::size_t> stride(nClasses);
  for (int c = 0; c < nClasses; c++)
    stride[c] = static_cast<std::size_t>(points_per_link)*nLinks[c]*static_cast<std::size_t>(nChains[c]);
  return stride;
}

// The compact grid view (ChainGridWord) of GradParallelNTFT's chains (kFill_ntft): chain point idpn = p + nLinks n of
// class c lies at compact grid point (iky[c][idpn], ikxdz[c][idpn] % nakx, ikxdz[c][idpn] / nakx) (compact kx index and
// z in one combined index) and holds moment idlm at linkedCopyNTFT's word idpn + nLinks nChains idlm, so its word for
// moment 0 is idpn. Every compact grid point lies on one chain, (0, 0) included: linkedCopyBackNTFT and
// linkedAccumulateBackNTFT write it. nakx naky nz entries.
inline std::vector<ChainGridWord> ntft_chain_grid_words(int nClasses, const int* nLinks, const int* nChains,
                                                        const int* const* iky, const int* const* ikxdz, int nakx,
                                                        int naky, int nz)
{
  std::vector<ChainGridWord> words(element_count(nakx, naky, nz), ChainGridWord{-1, 0});
  for (int c = 0; c < nClasses; c++) {
    for (int idpn = 0; idpn < nLinks[c]*nChains[c]; idpn++) {
      const int iakx = ikxdz[c][idpn] % nakx, z = ikxdz[c][idpn] / nakx;
      words[iky[c][idpn] + static_cast<std::size_t>(naky)*(iakx + static_cast<std::size_t>(nakx)*z)] =
        {c, static_cast<unsigned int>(idpn)};
    }
  }
  return words;
}

// The class dimensions of GradParallelLinked on the (naky, nakx) unaliased modes with twist jtwist (get_nClasses,
// get_nLinks_nChains): per mode the links to its right and left (idxRight, idxLeft, linksR, linksL) and its chain
// length n_k; per class its links, chains, and the elements of its class array, nz-point links over nl (nm +
// 2 ghost_slabs) moments (ghost_slabs: the k_z operator's on each side, 0 without it). chain_word_limits holds the
// refusal of a class array whose largest chain word passes 2^32 (chain_word_violations, FS-69), on which
// GradParallelLinked's setup stops the run; it is empty when the words fit.
struct ClassDims {
  int classes = 0;
  int ghost_slabs = 0;
  std::vector<int> idxRight;
  std::vector<int> idxLeft;
  std::vector<int> linksR;
  std::vector<int> linksL;
  std::vector<int> n_k;
  std::vector<int> links;
  std::vector<int> chains;
  std::vector<size_t> class_elems;
  std::vector<KernelLimit> chain_word_limits;
};

inline ClassDims class_dims(int naky, int nakx, int jtwist, int nz, int nl, int nm, int ghost_slabs)
{
  ClassDims d;
  const size_t naky_nakx = element_count(naky, nakx);
  d.idxRight.resize(naky_nakx);
  d.idxLeft.resize(naky_nakx);
  d.linksR.resize(naky_nakx);
  d.linksL.resize(naky_nakx);
  d.n_k.resize(naky_nakx);
  d.classes = get_nClasses(d.idxRight.data(), d.idxLeft.data(), d.linksR.data(), d.linksL.data(), d.n_k.data(), naky,
                           nakx, jtwist);
  d.links.resize(d.classes);
  d.chains.resize(d.classes);
  get_nLinks_nChains(d.links.data(), d.chains.data(), d.n_k.data(), d.classes, naky, nakx);
  d.ghost_slabs = ghost_slabs;
  const int chain_moms = nl * (nm + 2 * ghost_slabs);
  // the chain producers' 32-bit words over the largest class array (FS-69)
  int class_points = 0;
  for (int c = 0; c < d.classes; ++c) class_points = std::max(class_points, d.links[c] * d.chains[c]);
  d.chain_word_limits = chain_word_violations(nz, class_points, chain_moms);
  d.class_elems.resize(d.classes);
  for (int c = 0; c < d.classes; ++c) {
    d.class_elems[c] = chain_moment_offset(nz, d.links[c], d.chains[c], chain_moms);
  }
  return d;
}

}  // namespace linked_chains
