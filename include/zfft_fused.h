#pragma once
// Fused on-chip shared-memory 1D z-FFT + parallel kz-operators for GradParallelLinked (KZ-06).
// Covers composite chain lengths N in [2, 1024] with prime factors <= 13:
//   - 12 compile-time warp-synchronous specialized engines (N in {24, 48, 64, 72, 96, 120, 144, 192, 240, 288, 384,
//     512}) with zero integer divisions, conflict-free SMEM layouts, and multi-chain-per-warp teams.
//   - 3 general fast-div Stockham fallback tiers (radices 2, 3, 4, 5, 6, 7, 8, 9 + exact prime stages 11, 13,
//     FastDivU32 throughout) covering all remaining lengths in [2, 1024], cleanly falling back per-class to cuFFT
//     for huge/large-prime chain lengths (e.g. N > 1024 or prime > 13), when use_fft_callbacks=true, under HIP,
//     or by default (opt-in via GX_FUSED_ZFFT=1 / true / on / force / 2).
//
// Regime-aware I/O + unconditional C1S3 separation:
//   - Small-(ky,kx) linear decks (nk = naky * nakx <= 128, L1-resident grid planes): direct fused H-gather/scatter
//     with full (chain, l, m) parallelism (2 kernels for parallel_terms, 1 kernel for dz_from_chains).
//   - Large-(ky,kx) nonlinear 3D decks (nk > 128, strided z-planes): keeps GX's 8k x 4z coalesced grid gather/scatter
//     and runs 100%-coalesced on-chip SMEM FFT + kz-operator fusion on G_linked/G_linked_kz, overlapped with cuFFT
//     fallback streams for any N > 1024 classes.
//   - High-vt electrons (vt > 1.5) ALWAYS keep real-space Hermite streaming/hypercollision separation (dz_from_chains
//     and abs_dz_transform only; never kz-space Hermite fusion).

#include <cstddef>
#include <vector>

#include "device_funcs.h"
#include "gpu_defs.h"
#include "species.h"

constexpr int ZFFT_MAX_N = 1024;
constexpr int ZFFT_MAX_PRIME = 13;
constexpr int ZFFT_MAX_STAGES = 10;

// Direct grid gather/scatter threshold (naky * nakx <= 128 fits z-planes in L1 cache without sector amplification).
constexpr int ZFFT_DIRECT_IO_MAX_NK = 128;

// Minimum local Hermite moment count for coalesced-IO (!direct_io) kz_fused_chains.
// Specialized m-tiled blocks allocate K_TEAMS = 16 concurrent moment teams for N in {24..192}; when dims.nm < 16
// (e.g. 8-moment adiabatic nonlinear decks), half of every block's warps and SMEM sit idle, making cuFFT's
// multi-stream per-class graph faster. Coalesced-IO high-vt dz/abs_dz and direct-IO linear paths remain active for
// all nm; set GX_FUSED_ZFFT=force (or 2) to force coalesced-IO kz_fused_chains even for nm < 16.
constexpr int ZFFT_COALESCED_KZ_MIN_NM = 16;

// Generic fallback shared-memory tier bounds: Tier 0 uses 1 warp (__syncwarp), Tiers 1..2 use 1 block (__syncthreads).
constexpr int ZFFT_TIER0_MAX_N = 128;   // T = 32,  E_MAX = 4, 4 warps/block
constexpr int ZFFT_TIER1_MAX_N = 512;   // T = 128, E_MAX = 4, 1 team/block
constexpr int ZFFT_TIER2_MAX_N = 1024;  // T = 256, E_MAX = 4, 1 team/block
constexpr int ZFFT_NUM_TIERS = 3;

// Compile-time specialized warp-team lengths (ordered ascending) and their m-tiled block concurrency K_TEAMS.
constexpr int ZFFT_NUM_SPECS = 12;
constexpr int ZFFT_SPEC_LENGTHS[ZFFT_NUM_SPECS] = {24, 48, 64, 72, 96, 120, 144, 192, 240, 288, 384, 512};
constexpr int ZFFT_SPEC_K_TEAMS[ZFFT_NUM_SPECS] = {16, 16, 16, 16, 16, 16, 16, 16, 8, 8, 6, 4};

inline int zfft_spec_index(int n)
{
  for (int i = 0; i < ZFFT_NUM_SPECS; ++i) {
    if (ZFFT_SPEC_LENGTHS[i] == n) return i;
  }
  return -1;
}

// Plain C++ factorization plan for a 1D C2C Stockham FFT of length n (host-testable without GPU).
struct ZfftFactorPlan {
  int n;
  int n_stages;
  int radices[ZFFT_MAX_STAGES];  // product == n; each in {2, 3, 4, 5, 6, 7, 8, 9, 11, 13}
  int ns[ZFFT_MAX_STAGES];       // ns[0] = 1, ns[p] = prod_{q < p} radices[q]
  bool supported;                // true iff 2 <= n <= ZFFT_MAX_N and every prime factor <= ZFFT_MAX_PRIME
};

// Computes the Stockham radix factorization for length n.
inline ZfftFactorPlan zfft_factor_plan(int n)
{
  ZfftFactorPlan plan{};
  plan.n = n;
  if (n < 2 || n > ZFFT_MAX_N) return plan;

  int rem = n;
  int n_stages = 0;

  int pow2 = 0;
  while ((rem & 1) == 0) {
    rem >>= 1;
    ++pow2;
  }
  int pow3 = 0;
  while (rem % 3 == 0) {
    rem /= 3;
    ++pow3;
  }

  // Peel power-of-2 and radix-6/9 factors to minimize total Stockham stages, putting largest power-of-2 first.
  while (pow2 >= 5 || pow2 == 3) {
    if (n_stages >= ZFFT_MAX_STAGES) return plan;
    plan.radices[n_stages++] = 8;
    pow2 -= 3;
  }
  if (pow2 == 4 && pow3 >= 1) {
    if (n_stages + 2 > ZFFT_MAX_STAGES) return plan;
    plan.radices[n_stages++] = 8;
    plan.radices[n_stages++] = 6;
    pow2 = 0;
    --pow3;
  }
  while (pow2 >= 2) {
    if (n_stages >= ZFFT_MAX_STAGES) return plan;
    plan.radices[n_stages++] = 4;
    pow2 -= 2;
  }
  if (pow2 == 1 && pow3 >= 1) {
    if (n_stages >= ZFFT_MAX_STAGES) return plan;
    plan.radices[n_stages++] = 6;
    pow2 = 0;
    --pow3;
  } else if (pow2 == 1) {
    if (n_stages >= ZFFT_MAX_STAGES) return plan;
    plan.radices[n_stages++] = 2;
    pow2 = 0;
  }
  while (pow3 >= 2) {
    if (n_stages >= ZFFT_MAX_STAGES) return plan;
    plan.radices[n_stages++] = 9;
    pow3 -= 2;
  }
  if (pow3 == 1) {
    if (n_stages >= ZFFT_MAX_STAGES) return plan;
    plan.radices[n_stages++] = 3;
    pow3 = 0;
  }

  constexpr int kOddPrimes[] = {5, 7, 11, 13};
  for (int p : kOddPrimes) {
    while (rem % p == 0) {
      if (n_stages >= ZFFT_MAX_STAGES) return plan;
      plan.radices[n_stages++] = p;
      rem /= p;
    }
  }
  if (rem != 1 || n_stages == 0) return plan;

  int s = 1;
  for (int i = 0; i < n_stages; ++i) {
    plan.ns[i] = s;
    s *= plan.radices[i];
  }
  plan.n_stages = n_stages;
  plan.supported = (s == n);
  return plan;
}

inline int zfft_tier_for_length(int n)
{
  if (n <= ZFFT_TIER0_MAX_N) return 0;
  if (n <= ZFFT_TIER1_MAX_N) return 1;
  return 2;
}

// Dimensions passed by value to fused z-FFT device kernels (avoids cross-TU __constant__ dependencies).
struct ZfftGridDims {
  int nakx;
  int naky;
  int nz;
  int nl;
  int nm;
  int m_lo;
  int nm_glob;
  int ghost_slabs;
};

// Device metadata for one twist-shift class handled by ZfftFused.
struct ZfftClassDesc {
  int n;                               // nz * n_links
  int n_links;
  int n_chains;
  int n_stages;
  int radices[ZFFT_MAX_STAGES];
  int ns[ZFFT_MAX_STAGES];
  int m_stage[ZFFT_MAX_STAGES];        // n / radices[s]
  int step_stage[ZFFT_MAX_STAGES];     // m_stage[s] / ns[s]
  FastDivU32 n_div;                    // fast unsigned divider for n
  FastDivU32 ns_div[ZFFT_MAX_STAGES];  // fast unsigned divider for ns[s]
  FastDivU32 r_div[ZFFT_MAX_STAGES];   // fast unsigned divider for radices[s]
  const float2* tw;                    // device pointer to n twiddles W_n^k = exp(-2*pi*i*k/n), or nullptr for fallback
  const float* kz;                     // device pointer to kzLinked[c] (length n)
  const int* k_compact;                // device pointer to n_links * n_chains entries: iky + naky * iakx
  cuComplex* g_linked;                 // G_linked[c] (local moment 0 on)
  cuComplex* g_linked_kz;              // G_linked_kz[c] (leading ghost slab on)
  cuComplex* g_linked_abs_dz;          // G_linked_abs_dz[c] (m >= abs_dz_m_min; may be nullptr)
};

// One work item in a generic tier's flat chain schedule.
struct ZfftChainItem {
  int class_idx;
  int chain_idx;
};

class ZfftFused {
 public:
  // Returns true iff on CUDA (unconditionally false under HIP), !use_fft_callbacks, and explicitly opted in via
  // GX_FUSED_ZFFT in {"1", "true", "TRUE", "on", "ON", "2", "force", "FORCE"}. Defaults to false (stock cuFFT).
  static bool enabled(bool use_fft_callbacks);

  // Builds device twiddles, compact chain-to-grid maps, and per-length/per-tier schedules for GradParallelLinked.
  ZfftFused(int nClasses, const int* nLinks, const int* nChains, const int* const* ikxLinked_h,
            const int* const* ikyLinked_h, float* const* kzLinked, cuComplex* const* g_linked,
            cuComplex* const* g_linked_kz, cuComplex* const* g_linked_abs_dz, int nx, ZfftGridDims dims,
            int num_sms);
  ~ZfftFused();

  ZfftFused(const ZfftFused&) = delete;
  ZfftFused& operator=(const ZfftFused&) = delete;

  bool any_class_supported() const { return any_supported_; }
  bool all_classes_supported() const { return all_supported_; }
  bool direct_io() const { return direct_io_; }
  bool coalesced_kz_enabled() const { return coalesced_kz_enabled_; }
  bool class_supported(int c) const { return class_supported_[c]; }
  const std::vector<int>& fallback_classes() const { return fallback_classes_; }

  // Low-vt kz_operator direct-IO path (used when direct_io() && all_classes_supported()):
  //   - Specialized lengths: tiny 1-thread/point m<=1 H-gather + single-kernel m-tiled on-chip
  //     (gather -> Forward SMEM FFT -> __syncthreads -> SMEM kz_combine -> Inverse SMEM FFT -> scatter+damp).
  //   - Generic fallback lengths: 2-pass direct-IO forward/inverse via G_linked_kz.
  void parallel_terms_direct(const cuComplex* g, const cuComplex* phi, const cuComplex* apar, const cuComplex* bpar,
                             const float* kperp2, const specie& sp, const KzParallelTerms& t, cuComplex* rhs,
                             cudaStream_t main_stream, const float* damp_amp) const;

  // Low-vt kz_operator coalesced-chain path (used when !direct_io() || !all_classes_supported()):
  // Runs m-tiled single-kernel on-chip (Forward SMEM FFT -> SMEM kz_combine -> Inverse SMEM FFT) for all specialized
  // classes concurrently with per-tier generic pipelines on G_linked_kz -> G_linked.
  // When defer_join is true, returns the number of active work streams to be joined via join_work_streams() so callers
  // can overlap cuFFT fallback classes concurrently without legacy null-stream serialization.
  int kz_fused_chains(const KzParallelTerms& t, cudaStream_t main_stream, bool defer_join = false) const;

  // High-vt base streaming path (and GradParallelLinked::dz): Forward SMEM FFT -> i*kz/N -> Inverse SMEM FFT
  // reading G_linked[c] and scattering directly to res (used when direct_io() && all_classes_supported()).
  void dz_from_chains(cuComplex* res, bool accumulate, cudaStream_t main_stream) const;

  // Coalesced-chain variant: Forward SMEM FFT -> i*kz/N -> Inverse SMEM FFT in-place on G_linked[c] for all
  // supported classes (followed by GradParallelLinked's coalesced scatter across all classes).
  int dz_chains_inplace(cudaStream_t main_stream, bool defer_join = false) const;

  // High-vt base hypercollisions_kz path (and GradParallelLinked::abs_dz): Forward SMEM FFT -> |kz|/N -> Inverse SMEM
  // FFT in-place on G_linked_abs_dz[c] across all supported classes for abs_dz_count trailing moments.
  int abs_dz_transform(int abs_dz_count, cudaStream_t main_stream, bool defer_join = false) const;

  // Joins deferred work streams back onto main_stream (no-op when used_streams <= 0).
  void join_work_streams(int used_streams, cudaStream_t main_stream) const;

 private:
  static constexpr int kNumWorkStreams = 8;

  struct SpecBucket {
    int class_idx = -1;
    int n_unmasked = 0;
    int n_all = 0;
    bool can_single_tile = false;
    ZfftClassDesc desc{};
    int* unmasked_chains_d = nullptr;
    int* all_chains_d = nullptr;
  };

  struct TierData {
    int max_n = 0;
    int buf_stride = 0;
    int smem_bytes = 0;
    int n_unmasked = 0;
    int n_all = 0;
    int n_classes = 0;
    unsigned int total_pos = 0;
    ZfftChainItem* unmasked_items_d = nullptr;
    ZfftChainItem* all_items_d = nullptr;
    int* class_ids_d = nullptr;
    unsigned int* pos_prefix_d = nullptr;
  };

  int launch_chain_op(cuComplex* res, bool accumulate, int n_moms, int op_mode, cudaStream_t main_stream,
                      bool defer_join) const;

  ZfftGridDims dims_;
  FastDivU32 nz_div_{};
  bool any_supported_ = false;
  bool all_supported_ = false;
  bool direct_io_ = false;
  bool coalesced_kz_enabled_ = false;
  int active_buckets_unmasked_ = 0;
  int active_buckets_all_ = 0;
  int active_buckets_kz_ = 0;
  std::vector<bool> class_supported_;
  std::vector<int> fallback_classes_;

  ZfftClassDesc* classes_d_ = nullptr;
  float2* twiddles_d_ = nullptr;
  int* k_compact_d_ = nullptr;

  SpecBucket specs_[ZFFT_NUM_SPECS];
  TierData tiers_[ZFFT_NUM_TIERS];
  // Coalesced-IO kz_fused_chains fallback tiers (generic lengths + any specialized class where !can_single_tile,
  // avoiding cross-tile in-place aliasing when G_linked_kz == G_linked).
  TierData kz_tiers_[ZFFT_NUM_TIERS];

  // Internal concurrency streams used only when > 1 bucket/tier is active (100% CUDA-Graph capturable).
  cudaStream_t work_streams_[kNumWorkStreams]{};
  cudaEvent_t ready_ev_ = nullptr;
  cudaEvent_t done_evs_[kNumWorkStreams]{};
  bool has_work_streams_ = false;
};
