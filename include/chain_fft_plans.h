#pragma once
// Which cuFFT plan runs each transform of the linked and NTFT parallel derivatives, chosen on the host.
// Plain C++ (no CUDA types) so that the choice is testable without a GPU (unit_tests/src/test_chain_fft_plans.cpp).
#include <algorithm>
#include <cstddef>

#include "element_count.h"

#if defined(__CUDACC__) || defined(__HIPCC__)
#define GX_CHAIN_FFT_PLANS_HD __host__ __device__
#else
#define GX_CHAIN_FFT_PLANS_HD
#endif

// The transforms GradParallelLinked and GradParallelNTFT run on each twist-shift class. Every one is the same
// in-place 1-D C2C FFT along the class's chains; they differ only in the batch (the moments they run over, see
// ChainMoments; "singlemom" is GX's existing name for the single-moment overloads) and in the store callback a plan
// may carry.
enum class ChainFFT {
  zft_forward, zft_inverse, zft_forward_singlemom,
  dz_forward, dz_inverse, dz_forward_singlemom, dz_inverse_singlemom,
  hyperz_forward, hyperz_inverse,
  abs_dz_forward, abs_dz_inverse, abs_dz_forward_singlemom,
  dz2_forward, dz2_forward_singlemom,
  kz_operator_forward, // GradParallelLinked::parallel_terms: the forward transform of H, ghost slabs included
  count
};
constexpr int n_chain_ffts = static_cast<int>(ChainFFT::count);

// The transforms that carry a store callback, per class: the constructor's plan map, set_callbacks and clear_callbacks
// of each class all read these, so a transform gets a callback exactly when it gets a plan of its own.
constexpr ChainFFT linked_callback_roles[] = {   // with use_fft_callbacks; none without
  ChainFFT::dz_forward, ChainFFT::dz_forward_singlemom, ChainFFT::hyperz_forward,
  ChainFFT::abs_dz_forward, ChainFFT::abs_dz_forward_singlemom, ChainFFT::dz2_forward, ChainFFT::dz2_forward_singlemom};
constexpr ChainFFT ntft_callback_roles[] = {     // always
  ChainFFT::zft_forward, ChainFFT::dz_forward, ChainFFT::dz_forward_singlemom, ChainFFT::hyperz_forward,
  ChainFFT::abs_dz_forward, ChainFFT::abs_dz_forward_singlemom, ChainFFT::dz2_forward, ChainFFT::dz2_forward_singlemom};

// The lowest global Hermite moment that the kz hypercollision source hypercollisions_kz (device_funcs.cu) writes; the
// kernel reads this constant. The MomentsG overload of GradParallelLinked::abs_dz and its abs_dz_from_chains
// transform only the moments from it on: their user, the kz hypercollision term of Linear_GK::rhs (linear.cu), has a
// source that is zero below abs_dz_m_min.
constexpr int abs_dz_m_min = 3;

// The local Hermite moments below m_min on a rank holding the global moments [m_lo, m_lo + nm).
inline int hermite_moments_below(int m_min, int m_lo, int nm) { return std::clamp(m_min - m_lo, 0, nm); }

// The (l, m) moments the MomentsG overload of GradParallelLinked::abs_dz runs over on a rank holding the global Hermite
// moments [m_lo, m_lo + nm) of nl Laguerre moments each: the moments m >= abs_dz_m_min. G, the result and a class's
// chains are m-major (idlm = l + nl m), so these are the trailing `count` (l, m) moments, from index `first` on.
struct AbsDzMoments {
  int first; // nl k, k = hermite_moments_below(abs_dz_m_min, m_lo, nm): the leading local moments skipped
  int count; // nl (nm - k); 0 on a rank holding only moments m < abs_dz_m_min
};

inline AbsDzMoments abs_dz_moment_range(int nl, int m_lo, int nm)
{
  const int k = hermite_moments_below(abs_dz_m_min, m_lo, nm);
  return {nl*k, nl*(nm - k)};
}

// The element offset of (l, m) moment index idlm in the chains of a class with n_links links of nz points and n_chains
// chains: idlink = z + nz (chain point + n_links n_chains idlm) (linkedCopy, abskzLinked_kernel,
// linkedAccumulateBackAll).
inline std::size_t chain_moment_offset(int nz, int n_links, int n_chains, int idlm)
{
  return element_count(nz, n_links, n_chains, idlm);
}

// The moments of each chain point a transform runs over: one (the cuComplex* overloads), all the (l, m) moments of
// the rank (the other MomentsG overloads), the (l, m) moments of abs_dz's MomentsG overload (m >= abs_dz_m_min), or
// the moments of the k_z operator's forward transform: all of the rank's and, on a Hermite split, one ghost slab of Nl
// moments on each side (kz_operator_moments).
enum class ChainMoments { one, all, abs_dz, kz_operator };

inline ChainMoments chain_fft_moments(ChainFFT t)
{
  switch (t) {
  case ChainFFT::zft_forward_singlemom:
  case ChainFFT::dz_forward_singlemom:
  case ChainFFT::dz_inverse_singlemom:
  case ChainFFT::abs_dz_forward_singlemom:
  case ChainFFT::dz2_forward_singlemom:
    return ChainMoments::one;
  case ChainFFT::abs_dz_forward:
  case ChainFFT::abs_dz_inverse:
    return ChainMoments::abs_dz;
  case ChainFFT::kz_operator_forward:
    return ChainMoments::kz_operator;
  case ChainFFT::zft_forward:
  case ChainFFT::zft_inverse:
  case ChainFFT::dz_forward:
  case ChainFFT::dz_inverse:
  case ChainFFT::hyperz_forward:
  case ChainFFT::hyperz_inverse:
  case ChainFFT::dz2_forward:
  case ChainFFT::count:
    return ChainMoments::all;
  }
  return ChainMoments::all;
}

// The (l, m) moment counts of a rank: all of them (Nl Nm), those of abs_dz's MomentsG overload
// (abs_dz_moment_range(Nl, m_lo, Nm).count in GradParallelLinked; all of them in GradParallelNTFT, which transforms
// every moment) and those of the k_z operator's forward transform (kz_operator_moments in GradParallelLinked; 0 in
// GradParallelNTFT, which has no such operator).
struct ChainMomentCounts {
  int all;
  int abs_dz;
  int kz_operator;
};

// The Hermite moments that hold H (h_gather_linked): the global moments, and with nm_glob = 1 also m = 1, whose g is
// absent but whose H_1 = -zt vt J A_par still drives the m = 0 streaming term (streaming_term's m = 0 A_par term).
GX_CHAIN_FFT_PLANS_HD inline int kz_operator_h_moments(int nm_glob) { return nm_glob > 2 ? nm_glob : 2; }

// The ghost slabs of Nl moments the k_z operator (GradParallelLinked::parallel_terms) transforms on each side of a
// rank's moments: its coupling reaches one Hermite moment beyond each end, so a rank of a Hermite split (m_ghost > 0,
// ghost planes in G) needs one slab each side, and so does a run of one Hermite moment (nm_glob = 1), whose upper slab
// holds H_1's field part; a rank holding every moment of nm_glob >= 2 needs none.
inline int kz_operator_ghost_slabs(int m_ghost, int nm_glob) { return m_ghost > 0 || nm_glob == 1 ? 1 : 0; }

// The (l, m) moments of the k_z operator's forward transform: Nl (Nm + 2 ghost slabs)
inline int kz_operator_moments(int nl, int nm, int m_ghost, int nm_glob)
{
  return nl*(nm + 2*kz_operator_ghost_slabs(m_ghost, nm_glob));
}

inline int chain_fft_moment_count(ChainFFT t, ChainMomentCounts n)
{
  switch (chain_fft_moments(t)) {
  case ChainMoments::one:    return 1;
  case ChainMoments::all:    return n.all;
  case ChainMoments::abs_dz: return n.abs_dz;
  case ChainMoments::kz_operator: return n.kz_operator;
  }
  return n.all;
}

// The plans of one class. A transform with a store callback has a plan of its own, because cuFFT attaches a callback
// to a plan, not to one execution; all other transforms share one plan per batch (moment count). Every plan has the
// same parameters apart from the batch, and cuFFT is bitwise reproducible for equal plan parameters, so sharing changes
// no result. Batches whose moment counts coincide share a plan: on a rank with one (l, m) moment the one- and
// all-moment transforms do (GradParallelNTFT then has 9 plans, not 10), and so does abs_dz over one moment with the
// one-moment transforms. A transform over no moment (abs_dz on a rank holding only m < abs_dz_m_min) has no plan and
// never runs.
struct ChainFFTPlans {
  int plan_of[n_chain_ffts];        // plan that runs each transform, in [0, n_plans), or -1 when it has no plan
  ChainFFT built_for[n_chain_ffts]; // plan p (< n_plans) is built for transform built_for[p]
  int moments[n_chain_ffts];        // plan p's batch is nChains*moments[p]
  int n_plans;
  bool has_plan(ChainFFT t) const { return plan_of[static_cast<int>(t)] >= 0; }
};

inline ChainFFTPlans chain_fft_plans(const ChainFFT* with_callback, int n_with_callback, ChainMomentCounts n)
{
  ChainFFTPlans plans {};
  bool shared[n_chain_ffts] = {};   // plan p is the shared plan of its moment count
  for (int i = 0; i < n_chain_ffts; i++) {
    const ChainFFT t = static_cast<ChainFFT>(i);
    const int moments = chain_fft_moment_count(t, n);
    plans.plan_of[i] = -1;
    if (moments == 0) continue;
    bool callback = false;
    for (int k = 0; k < n_with_callback; k++) callback = callback || with_callback[k] == t;

    if (!callback) {
      for (int p = 0; p < plans.n_plans; p++) {
        if (shared[p] && plans.moments[p] == moments) plans.plan_of[i] = p;
      }
      if (plans.plan_of[i] >= 0) continue;
    }
    plans.plan_of[i] = plans.n_plans;
    plans.built_for[plans.n_plans] = t;
    plans.moments[plans.n_plans] = moments;
    shared[plans.n_plans] = !callback;
    plans.n_plans++;
  }
  return plans;
}

template <std::size_t N> ChainFFTPlans chain_fft_plans(const ChainFFT (&with_callback)[N], ChainMomentCounts n)
{
  return chain_fft_plans(with_callback, static_cast<int>(N), n);
}
