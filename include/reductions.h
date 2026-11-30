#pragma once
#include <stdio.h>
#include <stdlib.h>
#include <unordered_map>
#include <vector>
#include <iterator>
#include "grids.h"

namespace reduction_detail {
constexpr int kMaxModes = 9;

// Where the leaves of one result element lie in a packed input: the kept modes in result order and the reduced modes
// in leaf order, each with its extent and its stride in the input (element offset = sum of digit * stride).
struct LeafMap {
  int n_keep, n_red;
  int64_t keep_extent[kMaxModes], keep_stride[kMaxModes];
  int64_t red_extent[kMaxModes], red_stride[kMaxModes];
};

// One kernel launch of a reduction: each group of leaves_per_thread * threads_per_group consecutive leaves of a result
// element (an aligned subtree of its canonical tree) becomes one partial; a 256-thread block covers one group of
// outputs_per_block result elements. The last stage has one group per element and writes the result.
struct Stage {
  LeafMap map;             // the stage's input: the full tensor (first stage) or the previous stage's partials
  int64_t n_out;           // result elements
  int64_t n_in;            // leaves per result element
  int64_t n_groups;        // partials per result element
  int leaves_per_thread, threads_per_group, outputs_per_block;
  int64_t partial_offset;  // offset of this stage's partials in the partials buffer (not used by the last stage)
};
}  // namespace reduction_detail

// Reduction<T>: Sum or Max of a packed tensor over the modes it does not keep, in one fixed order.
// The full tensor is packed over modeFull and the result over modeReduced (a subset of modeFull, in any order), first
// mode fastest. Mode letters and extents: y Naky, r Ny, x Nakx (compact spectral kx; changed in M1 from M6-T's Nx),
// X Nx (real-space x, added in M1 for real-space (r, X, z) spectra), z Nz, l Nl, m Nm, s Nspecies, a the constructor's N.
// Each result element combines its n leaves (its slice of the full tensor, the reduced modes in modeFull order, first
// fastest) along the perfect binary tree over the next power of two >= n leaves, padded with the operation's
// identity, every node combining its left half with its right half: bitwise the same result on every run and launch.
// That guarantee is proven for CUDA builds (unit_tests/src/test_m6t_reductions.cu on the A100). Sum adds in
// round-to-nearest; CUDA builds flush fp32 subnormal operands and results to zero (Reduction<float>; -use_fast_math),
// while Reduction<double>'s Sum adds with DADD and keeps subnormals. HIP builds (-ffast-math) write the add with
// reassociation off, which keeps the tree in clang's IR, but no AMD GPU has run the test: there the Sum (spectra
// diagnostics only) is deterministic per binary while every partial sum is finite (its adds keep -ffast-math's nnan
// and ninf flags, so a NaN or infinity, input or overflow, leaves the result undefined); a zero may carry either sign.
// On each rank, Max gives the largest element in IEEE total order (+0 over -0), or the quiet NaN 0x7fff...f if any
// element is a NaN, in every build. That equals cuTENSOR's Max bitwise on what KREHM's CFL Max can see (the A100 oracle
// in unit_tests/src/test_m6t_reductions.cu: non-negative finite values, +0, +inf and NaNs made by GPU arithmetic, at the
// first, a middle and the last element and several at once); negative values, -0, -inf, other NaN payloads and
// one-leaf results follow GX's rule above.
// Results over m or s are then all-reduced across ranks (NCCL on stream 0; a Max over m or s applies NCCL's ncclMax,
// which need not follow that order or NaN rule); T is float or double. Both run on stream 0;
// res must not overlap f. An unknown or repeated mode, a kept mode missing from modeFull or an extent below 1 stops the
// program with a message.
template <class T> class Reduction {
 public:
  Reduction(Grids *grids, std::vector<int32_t> modeFull, std::vector<int32_t> modeReduced, int N=0);
  ~Reduction();
  // not copyable: a copy would free the partials buffer twice
  Reduction(const Reduction&) = delete;
  Reduction& operator=(const Reduction&) = delete;
  void Sum(T* f, T* res);
  void Max(T* f, T* res);
 private:
  template <class Op> void reduce(const T* dataFull, T* dataReduced) const;

  Grids *grids_;
  std::vector<reduction_detail::Stage> stages_;
  T *partials_ = nullptr;  // device buffer of the non-final stages' partials (none for a one-stage reduction)
  bool reduce_m, reduce_s;
  int64_t nelementsReduced;
};
