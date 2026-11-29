#pragma once
#include "gpu_defs.h"
#include "grids.h"
#include "moments.h"
#include "parameters.h"
#include "fields.h"
#include "device_funcs.h"
#include "chain_fft_plans.h"
#include "parallel_flows.h"
#include "thread_index.h"
#include "linked_chains.h" // ChainGridWord
#include "scratch_arena.h"

#include <functional>
#include <vector>

class ZfftFused;

class GradParallel {
 public:
  GradParallel() {};
  virtual ~GradParallel() {};

  virtual void dz(MomentsG* G, MomentsG* res, bool accumulate=false)=0;
  virtual void dz(cuComplex* m, cuComplex* res, bool accumulate=false)=0;
  virtual void hyperz(MomentsG* G, MomentsG* res, float nu, bool accumulate=false) {printf("hyperz not yet implemented for this class\n"); exit(1);};
  virtual void dz2(MomentsG* G) {printf("dz2 not yet implemented for this class\n"); exit(1);};
  virtual void dz2(cuComplex* m, cuComplex* res) {printf("dz2 not yet implemented for this class\n"); exit(1);};
  virtual void zft(MomentsG* G)=0;
  virtual void zft(cuComplex* m, cuComplex* res)=0;
  virtual void dealias(MomentsG* G) {};
  virtual void dealias(cuComplex* f) {};
  // whether the GradParallel built for this boundary dealiases in kz: only GradParallelPeriodic implements dealias
  static bool dealiases(bool boundary_option_periodic, bool local_limit) { return boundary_option_periodic && !local_limit; }

  virtual void zft_inverse(MomentsG* G)=0;
  //  virtual void zft_inverse(cuComplex* m, cuComplex* res)=0;
  // res += |d/dz| G. It always accumulates. Its one caller is the kz hypercollision term of Linear_GK::rhs in the local
  // limit (GradParallelLocal, whose override is empty, as GradParallelPeriodic's). With GradParallelLinked and
  // GradParallelNTFT that term instead runs abs_dz_transform (the transforms into the chains) and its scatter is part
  // of the dissipation tail (ChainGrid::tail) for a species not on the k_z operator; for a species on it, the term is
  // part of parallel_terms (parallel_flows.h). Their overrides (GradParallelLinked's over the Hermite moments
  // m >= abs_dz_m_min only) are the transform and the scatter in one call, which nothing calls today.
  virtual void abs_dz(MomentsG* G, MomentsG* res)=0;
  virtual void abs_dz(cuComplex* m, cuComplex* res, bool accumulate=false)=0;
  virtual void fft_only(cuComplex* m, cuComplex* res, int dir) {};
};

// The IkzChains of every class of a GradParallelLinked (points_per_link = nz) or GradParallelNTFT (points_per_link = 1;
// its nLinks counts grid points): *host and *device, nClasses each.
void make_ikz_chains(int nClasses, const int* nLinks, const int* nChains, int points_per_link, float* const* kzLinked,
                     IkzChains** host, IkzChains** device);

// The end-damping profile of GradParallelLinked's chain points into points[].damp_nu: damp_ends_nu_linked over the
// (ky, kx) plane grid_xy x block_xy (block z 1) and every z of nz, one launch per chunk of at most MAX_BLOCK_DIM_YZ z
// planes, each chunk's grid checked (check_launch_grid) before its launch. p_map, nLinks_map: kFill's maps (device).
void damp_ends_nu_linked_launch(ChainGridPoint* points, const int* p_map, const int* nLinks_map, float widthfrac,
                                dim3 grid_xy, dim3 block_xy, int nz, int iproc, MPI_Comm comm);

// The chains of a GradParallelLinked or GradParallelNTFT seen from the compact spectral grid layout: one ChainGridPoint
// (device_funcs.h) per compact (ky, kx, z) point, and the one pass over them that scatters the chains and applies the
// dissipation tail (ChainGridTail, chain_grid_tail). Built by its owner's constructor, which then fills damp_nu (points()).
class ChainGrid {
 public:
  // nakx, naky, nz: the compact spectral grid (Grids::Nakx, Naky, Nz); n_moments: the local (l, m) moments of a species
  // (Grids::Nmoms); words: nakx naky nz entries (ChainGridWord, linked_chains.h); chains: per class, the device array
  // from local (l, m) moment 0 on; stride: per class, the words of one (l, m) moment.
  ChainGrid(int nakx, int naky, int nz, int n_moments, const std::vector<ChainGridWord>& words, cuComplex* const* chains,
            const std::vector<std::size_t>& stride);
  ~ChainGrid();
  ChainGrid(const ChainGrid&) = delete;
  ChainGrid& operator=(const ChainGrid&) = delete;

  ChainGridPoint* points() const { return points_; }
  // t on rhs, the Nmoms local moments of a species (chain_grid_tail), on stream (by default 0, the legacy default
  // stream); g, phi, apar, bpar, kperp2 and sp as chain_grid_tail reads them (unused, may be null, without t.hyper and
  // t.damp).
  // amp: t.amp in device memory instead (a step whose dt is on the device), or nullptr.
  void tail(const ChainGridTail& t, const cuComplex* g, const cuComplex* phi, const cuComplex* apar,
            const cuComplex* bpar, const float* kperp2, const specie& sp, cuComplex* rhs,
            cudaStream_t stream = 0, const float* amp = nullptr) const;
  // t in two passes around `between`, a term that must lie between hyperdiffusion and the end damping (Linear_GK::rhs:
  // hyperz's accumulate): t without its damping, between(), then t's damping alone; on the legacy default stream.
  void tail_around(const ChainGridTail& t, const std::function<void()>& between, const cuComplex* g,
                   const cuComplex* phi, const cuComplex* apar, const cuComplex* bpar, const float* kperp2,
                   const specie& sp, cuComplex* rhs) const;

 private:
  ChainGridPoint* points_; // device, nakx naky nz
  dim3 grid_, block_;      // choose_kxky_stride_shape over (Naky, Nakx, Nz Nmoms), grid z cut by cut_kxky_stride_grid_z
                           // (chain_grid_tail_elements_per_thread)
  dim3 coalesced_grid_, coalesced_block_; // chain_producer_launch (8 k x min(Nz, 4) z x 8 moments)
  bool use_coalesced_;
  int n_moments_;          // Nmoms
};

class GradParallelPeriodic : public GradParallel {
 public:
  GradParallelPeriodic(Grids* grids);
  ~GradParallelPeriodic();

  void dealias(MomentsG* G);
  void dealias(cuComplex* f);
  void  dz(MomentsG* G, MomentsG* res, bool accumulate=false);   
  void  dz(cuComplex* m, cuComplex* res, bool accumulate=false);
  void dz2(MomentsG* G);  void dz2(cuComplex* m, cuComplex* res);
  void zft(MomentsG* G);  void zft(cuComplex* m, cuComplex* res);

  void zft_inverse(MomentsG* G);
  //  void zft_inverse(cuComplex* m, cuComplex* res);
  
  void abs_dz(MomentsG* G, MomentsG* res) {};
  void abs_dz(cuComplex* m, cuComplex* res, bool accumulate=false);
  void fft_only(cuComplex* m, cuComplex* res, int dir);
  dim3 dGd, dBd, dGf, dBf;
  
 private:
  Grids * grids_ ;
  
  cufftHandle zft_plan_forward;  cufftHandle dz_plan_forward;  cufftHandle dz2_plan_forward;
  cufftHandle zft_plan_inverse;  cufftHandle dz_plan_inverse;
  cufftHandle abs_dz_plan_forward;
};

class GradParallelLinked : public GradParallel {
 public:
  // Two-pass ScratchPhase::rhs contract (scratch_arena.h): Pass 1 reserves G_linked_kz[0..nClasses-1]; Pass 2 slices
  // them from scratch (must outlive GradParallelLinked), or allocates standalone device buffers when scratch == nullptr.
  static void reserve_scratch(const Parameters* pars, const Grids* grids, ParallelFlows flows, PhaseCursor& scratch);

  // flows (parallel_flows.h): what Linear_GK's species need. flows.kz_operator builds the k_z operator (parallel_terms):
  // its ghost slabs, its forward plan and its launches; only an instance built with it may call parallel_terms
  // (Linear_GK's, for a species that takes the operator). flows.base_hyper_kz builds abs_dz's batch of the moments
  // m >= abs_dz_m_min (its plans, chain view and launches), which the base's path of the kz hypercollision term runs
  // (abs_dz_chains, abs_dz_from_chains); without it abs_dz(MomentsG*) runs over no moment. The chain view is built
  // with flows.base_hyper_kz also on a rank holding no such moment, where hypercollisions_kz_linked still runs
  // (linked_abs_dz_chain_view). KREHM's and K10's dealiasing instance run neither path and build neither.
  GradParallelLinked(Parameters* pars, Grids* grids, ParallelFlows flows = {}, PhaseCursor* scratch = nullptr);
  ~GradParallelLinked();

  void dealias(MomentsG* G);
  void dealias(cuComplex* f);
  void dz(MomentsG* G, MomentsG* res, bool accumulate=false);     void dz(cuComplex* m, cuComplex* res, bool accumulate=false);
  void hyperz(MomentsG* G, MomentsG* res, float nu, bool accumulate=false);
  void dz2(MomentsG* G);    void dz2(cuComplex* m, cuComplex* res);
  void zft(MomentsG* G);   void zft(cuComplex* m, cuComplex* res);

  void zft_inverse(MomentsG* G);
  //  void zft_inverse(cuComplex* m, cuComplex* res);
  
  // Precondition: G is zero in the Hermite moments m < abs_dz_m_min (chain_fft_plans.h). Those moments of G are not
  // read and those of res are not written: res += |d/dz| G over m >= abs_dz_m_min only.
  void abs_dz(MomentsG* G, MomentsG* res);
  void abs_dz(cuComplex* m, cuComplex* res, bool accumulate=false);

  // dz and abs_dz of a field that a producer writes straight into the chains (LinkedChainsOut, device_funcs.h) instead
  // of the grid layout that dz(G, res) and abs_dz(G, res) gather it from (they gather, then call these). Given chains
  // holding the words the gather would read from a grid-layout X, dz_from_chains(res, accumulate) is
  // dz(X, res, accumulate) and abs_dz_from_chains(res) is abs_dz(X, res), word for word; both transform the chains in
  // place, and abs_dz_from_chains does nothing on a rank without abs_dz moments. Linear_GK::rhs calls dz_from_chains for
  // the streaming term of a species on the base's path; for its kz hypercollision term it calls abs_dz_transform and
  // leaves the scatter to the dissipation tail (ChainGrid::tail), so abs_dz_from_chains' one caller is abs_dz(G, res).
  // Stream contract: the transforms (stream[c]) start after the producer and the producer starts after the
  // class-stream work of every earlier use of the chains. main_stream is the stream of the producer and of what follows
  // (the scatter; for abs_dz_transform, the dissipation tail). On 0, the legacy default stream (the default), the
  // blocking class streams (cudaStreamDefault; no build uses --default-stream per-thread) give this ordering
  // implicitly. On any other stream (a captured step, StepGraph) the class streams are forked from main_stream before
  // the transforms and joined back to it after them (fork_classes, join_classes), so earlier uses within the step are
  // ordered by main_stream and earlier steps by the legacy stream the step is launched on.
  LinkedChainsOut dz_chains() const;     // every (l, m) moment
  LinkedChainsOut abs_dz_chains() const; // abs_dz's moments m >= abs_dz_m_min (abs_dz_range)
  void dz_from_chains(MomentsG* res, bool accumulate=false, cudaStream_t main_stream=0);
  void abs_dz_from_chains(MomentsG* res);
  // abs_dz_from_chains without its scatter: |d/dz| in place in the chains, whose moments from abs_dz_chains().first on
  // a scatter of chain_grid() (ChainGridTail::chains_first) then adds to res, as abs_dz_from_chains' does
  void abs_dz_transform(cudaStream_t main_stream=0);

  // The chains seen from the grid layout (ChainGrid), damp_nu the end damping of the linked boundary
  // (damp_ends_widthfrac), built with flows.tail only (parallel_flows.h), else nullptr. Its words are G_linked's:
  // dz_chains() and abs_dz_chains() as filled by the last transform.
  const ChainGrid* chain_grid() const { return chain_grid_; }

  // The parallel terms of Linear_GK::rhs as one k_z-space operator (KzParallelTerms, device_funcs.h): rhs = dz of the
  // streaming term (t.streaming) + |dz| of the kz hypercollision term (t.hyper), written (t.accumulate: added) at the
  // unmasked (ky, kx) points of every local (l, m) moment; the masked points of rhs are not touched. Only on an instance
  // built with flows.kz_operator. g is G() of the
  // species (local moment 0, with its ghost planes on a Hermite split, which MomentsG::sync filled), phi, apar, bpar and
  // kperp2 the fields and geometry that the streaming term reads. h_gather_linked gathers H into the chains
  // (main_stream); per class on stream[c]: one forward transform of H (ghost slabs included), kz_combine, one
  // inverse transform; linkedCopyBackAll scatters (main_stream), or with t.damp scatter_damp_linked, which
  // also subtracts the end damping, which Linear_GK::rhs's dissipation tail then leaves out (KZ-07). Same stream contract as dz_from_chains: the gather
  // waits for every earlier class-stream use of the chains, the transforms start after it.
  // damp_amp: t.damp_amp in device memory instead (a step whose dt is on the device), or nullptr.
  void parallel_terms(const cuComplex* g, const cuComplex* phi, const cuComplex* apar, const cuComplex* bpar,
                      const float* kperp2, const specie& sp, const KzParallelTerms& t, cuComplex* rhs,
                      cudaStream_t main_stream=0, const float* damp_amp=nullptr);

  void linkPrint();
  void identity(MomentsG* G); // for testing
  const ZfftFused* zfft_fused() const { return zfft_fused_; }

 private:
  Parameters * pars_;
  Grids * grids_ ;
  bool kz_operator_; // the k_z operator is built (constructor)
  bool scratch_owned_ = false;
  
  void dz_chain_transform(int c);
  void abs_dz_chain_transform(int c);
  void set_callbacks();
  void clear_callbacks();
  // the class streams wait for main_stream's work so far (fork), main_stream waits for theirs (join); nothing on the
  // legacy default stream (0), with which they synchronise implicitly (stream contract above)
  void fork_classes(cudaStream_t main_stream);
  void join_classes(cudaStream_t main_stream);
  void fork_class_list(const std::vector<int>& classes, cudaStream_t main_stream);
  void join_class_list(const std::vector<int>& classes, cudaStream_t main_stream);
  cudaEvent_t main_ready_;  // fork_classes' record on main_stream
  cudaEvent_t class_done_;  // join_classes' record on each class stream in turn (each waited on before the next)
  ZfftFused* zfft_fused_ = nullptr; // fused on-chip SMEM z-FFT engine (KZ-06), nullptr when disabled

  int nClasses;
  int * nLinks  ;
  int * nChains ;
  int **ikxLinked_h, **ikyLinked_h;
  int **ikxLinked, **ikyLinked;
  float **kzLinked;
  IkzChains *ikz_chains_h, *ikz_chains; // per class, host and device: the i kz first derivative's data
  int *p_map, *n_map, *c_map, *nLinks_map, *nChains_map;
  int *hyperz_cb_data; // device {nLinks, p_hyper_z} per class, read by the hyperz FFT callback
  cuComplex **G_linked;   // per class, from local (l, m) moment 0 on: what every transform but the k_z operator's uses
  cuComplex **G_linked_d;

  // The k_z operator's view of the same arrays: each class array holds kz_operator_moments (chain_fft_plans.h), the
  // local moments with kz_ghost_slabs slabs of Nl ghost moments before and after them (one each on a Hermite split or
  // with nm_glob = 1, none otherwise or without kz_operator), so that G_linked[c] = G_linked_kz[c] + the moment offset
  // of Nl kz_ghost_slabs
  int kz_ghost_slabs;
  cuComplex **G_linked_kz;   // host array: the allocation of each class array, from the leading ghost slab on
  cuComplex **G_linked_kz_d; // its device copy
  LinkedChainsOut kz_chains() const; // h_gather_linked's target: every moment of G_linked_kz, first = -Nl kz_ghost_slabs
  dim3 dG_gather, dB_gather;         // h_gather_linked (chain_producer_launch)
  dim3 * dG_combine;                 // kz_combine / kz_combine_chunked per class, with block dB_combine (0 SMEM)
  dim3 dB_combine;
  FastDivU32 * kz_combine_div;       // per-class exact fast-modulo metadata for q.n = Nz * nLinks[c]
  bool kz_combine_use_chunked;       // true: kz_combine_chunked (dB_combine.y > 1); false: barrier-free kz_combine

  // abs_dz's MomentsG overload runs over the (l, m) moments abs_dz_range (the Hermite moments m >= abs_dz_m_min,
  // chain_fft_plans.h): the trailing slabs of G, res and each class's chains; none without flows.base_hyper_kz
  // (linked_abs_dz_moments, parallel_flows.h)
  AbsDzMoments abs_dz_range;
  cuComplex **G_linked_abs_dz;   // host array: G_linked[c] from (l, m) moment abs_dz_range.first on, with
                                 // flows.base_hyper_kz (linked_abs_dz_chain_view), also for a range of no moment
  cuComplex **G_linked_abs_dz_d; // its device copy

  ChainFFTPlans fft_map;   // which of a class's plans runs each transform
  cufftHandle * fft_plans; // fft_map.n_plans plans per class, class-major
  cufftHandle plan(ChainFFT t, int c) const { return fft_plans[c*fft_map.n_plans + fft_map.plan_of[static_cast<int>(t)]]; }

  ChainGrid* chain_grid_;

  cudaStream_t* stream;

  dim3 * dG;
  dim3 * dB;
  dim3 * dG_abs_dz;  // dG over the abs_dz_range moments (set when there are any)
  dim3 * dG_back;
  dim3 * dB_back;
  dim3 dG_all;
  dim3 dB_all;
  dim3 dG_abs_dz_all; // dG_all, dB_all over the abs_dz_range moments (set when there are any)
  dim3 dB_abs_dz_all;
  dim3 dG_scatter;        // coalesced scatter launch over grids_->Nmoms (chain_producer_launch)
  dim3 dB_scatter;
  bool use_coalesced_scatter;
  dim3 dG_abs_dz_scatter; // coalesced scatter launch over abs_dz_range.count
  dim3 dB_abs_dz_scatter;
  bool use_coalesced_abs_dz_scatter;
};

class GradParallelNTFT : public GradParallel {
 public:
  // Two-pass ScratchPhase::rhs contract (scratch_arena.h): Pass 1 reserves G_linked[0..nClasses-1]; Pass 2 slices them
  // from scratch (must outlive GradParallelNTFT), or allocates standalone device buffers when scratch == nullptr.
  static void reserve_scratch(const Parameters* pars, const Grids* grids, PhaseCursor& scratch);

  // tail_grid: build the chain grid (chain_grid()), with its end-damping profile; Linear_GK's instance, whose species
  // all take the dissipation tail. K10's dealiasing instance leaves it false.
  GradParallelNTFT(Parameters* pars, Grids* grids, bool tail_grid = false, PhaseCursor* scratch = nullptr);
  ~GradParallelNTFT();

  void dealias(MomentsG* G);
  void dealias(cuComplex* f);
  void dz(MomentsG* G, MomentsG* res, bool accumulate=false);     void dz(cuComplex* m, cuComplex* res, bool accumulate=false);
  void hyperz(MomentsG* G, MomentsG* res, float nu, bool accumulate=false);
  void dz2(MomentsG* G);    void dz2(cuComplex* m, cuComplex* res);
  void zft(MomentsG* G);   void zft(cuComplex* m, cuComplex* res);

  void zft_inverse(MomentsG* G);
  //  void zft_inverse(cuComplex* m, cuComplex* res);
  
  void abs_dz(MomentsG* G, MomentsG* res);
  void abs_dz(cuComplex* m, cuComplex* res, bool accumulate=false);
  // abs_dz(G, res) without its scatter: |d/dz| G into the chains, every (l, m) moment of which a scatter of
  // chain_grid() (ChainGridTail::chains_first = 0) then adds to res, as abs_dz's does
  void abs_dz_transform(MomentsG* G);
  // The chains seen from the grid layout (ChainGrid; every grid point lies on exactly one chain), damp_nu the NTFT end
  // damping (damp_ends_widthfrac). Its words are G_linked's, as filled by the last transform. Built with tail_grid
  // only, else nullptr; dz(MomentsG*) and abs_dz(MomentsG*) scatter through it, so only such an instance calls them.
  const ChainGrid* chain_grid() const { return chain_grid_; }
  void linkPrint();
  void identity(MomentsG* G); // for testing

 private:
  Parameters * pars_;
  Grids * grids_ ;
  bool scratch_owned_ = false;
  
  struct NtftClassDims;
  static NtftClassDims compute_ntft_class_dims(const Parameters* pars, const Grids* grids);
  static int get_mode_nums_ntft(int *mode_nums, int nz, int naky, int nakx, int jtwist, const int *m0, int nyc, const float *ky);
  static int get_nClasses_ntft(int *mode_size, int *mode_size_ref, const int *mode_nums, int naky, int nakx, int nz, int mode);
  static void get_nChains_nLinks_ntft(const int *mode_size, int *nLinks, int *nChains, int nClasses, int mode);
  void kFill_ntft(int nClasses, const int *nChains, const int *nLinks, int **ikyNTFT, int **ikxdzNTFT, int naky, int nakx, int jtwist, int nz, int mode, const int *mode_size_ref, const int *mode_nums, const int *m0, int nyc);
  int calc_idx0(int idx, int nakx);
  void set_callbacks();
  void clear_callbacks();

  int nClasses;
  int * nLinks  ;
  int * nChains ;
  int **ikxLinked_h, **ikyLinked_h;
  int **ikxLinked, **ikyLinked;
  float **kzLinked;
  IkzChains *ikz_chains_h, *ikz_chains; // per class, host and device: the i kz first derivative's data
  int *hyperz_cb_data; // device {nLinks, p_hyper_z} per class, read by the hyperz FFT callback
  cuComplex **G_linked;
  int mode; // number of chains (ballooning modes)

  ChainFFTPlans fft_map;   // which of a class's plans runs each transform
  cufftHandle * fft_plans; // fft_map.n_plans plans per class, class-major
  cufftHandle plan(ChainFFT t, int c) const { return fft_plans[c*fft_map.n_plans + fft_map.plan_of[static_cast<int>(t)]]; }

  ChainGrid* chain_grid_;
  // per class: gather G's moments into the chains and transform them forward with `forward`, then back with `inverse`
  void transform_chains(MomentsG* G, ChainFFT forward, ChainFFT inverse);

  dim3 * dG;
  dim3 * dB;
  // per class, the launches over its chains (y_launches, thread_index.h): the one launch dG[c], dB[c] while gridDim.y
  // holds the class, else chunks of whole y blocks (round-3 audit F3)
  std::vector<std::vector<YLaunch>> chain_launches;
  // Calls launch(grid, block, offset) for each of class c's chain launches; offset = nLinks[c]*first chain is the
  // element offset of the launch's first chain in ikxLinked[c], ikyLinked[c] and G_linked[c].
  template <typename Launch> void for_each_chain_launch(int c, Launch launch) const;
};

class GradParallelLocal : public GradParallel {
 public:
  GradParallelLocal(Grids* grids);
  ~GradParallelLocal() {};

  void dz(MomentsG* G, MomentsG* res, bool accumulate=false);
  void dz(cuComplex* m, cuComplex* res, bool accumulate=false);
  void dz2(MomentsG* G);
  void dz2(cuComplex* m, cuComplex* res);
  void zft(MomentsG* G);
  void zft(cuComplex* m, cuComplex* res);

  void zft_inverse(MomentsG* G);
  //  void zft_inverse(cuComplex* m, cuComplex* res);
  
  void abs_dz(MomentsG* G, MomentsG* res) {};
  void abs_dz(cuComplex* m, cuComplex* res, bool accumulate=false);
 private:
  Grids * grids_ ;

  dim3 dG, dB;
  float kpar;
  float mkpar2;
};

class GradParallel1D {
 public:
  GradParallel1D(Grids* grids);
  ~GradParallel1D();
  void dz1D(float* b); 

 private:
  Grids * grids_ ;
  
  cufftHandle dz_plan_forward; cufftHandle dz2_plan_forward; 
  cufftHandle dz_plan_inverse;

  cuComplex * b_complex ;
};
