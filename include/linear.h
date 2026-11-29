#pragma once
#include "gpu_defs.h"
#include "device_funcs.h"
#include "fields.h"
#include "moments.h"
#include "grad_parallel.h"
#include "closures.h"
#include "get_error.h"
#include "step_dt.h"

// Linear_GK::rhs's floats that depend on dt: the end damping's amp (float)(damp_ends_amp/dt) and the const
// hypercollisions' coefficient (float)(nu/dt) with nu = vt/vtmax nu_hyper_lm (formed in float, as the base formed it),
// the quotients in double: the same on the host and on the device (rk_arith::ieee)
struct LinearDtTerms {
  float damp_amp, nu_hyper_lm;
};

// Exact local Hermite moment range [lo, hi) whose stencil (m - radius .. m + radius) stays strictly inside the local
// non-ghost slab [0, nm), accounting for global Hermite boundaries m_lo == 0 and m_lo + nm == nm_glob where
// out-of-domain terms are zero rather than ghost reads.
struct HermiteInteriorRange {
  int lo;
  int hi;
  bool empty() const { return lo >= hi; }
  int count() const { return hi > lo ? hi - lo : 0; }
};

inline HermiteInteriorRange hermite_interior_range(int m_lo, int nm, int nm_glob, int radius)
{
  if (nm <= 0) return {0, 0};
  if (radius <= 0) return {0, nm};
  const int lo = (m_lo > 0) ? (radius < nm ? radius : nm) : 0;
  const int hi = (m_lo + nm < nm_glob) ? (nm - radius > 0 ? nm - radius : 0) : nm;
  return lo < hi ? HermiteInteriorRange{lo, hi} : HermiteInteriorRange{0, 0};
}

// Exact predicate matching device_funcs.cu::conservation_terms: true iff conservation_terms reads any ghost moment of G
// (local Hermite index < 0 or >= nm).
inline bool conservation_terms_reads_ghosts(int m_lo, int nm, int m_ghost, int nl)
{
  if (m_ghost <= 0) return false;
  if (m_lo == 0) {
    if (nm < 2) return true;
    const bool reads_m2 = (nl == 1) || (nl > 1 && 2 < nm + m_ghost);
    return reads_m2 && nm < 3;
  }
  const int m0 = -m_lo;
  const int m2 = 2 - m_lo;
  return (nl > 1) && (m0 >= -m_ghost) && (m2 < nm + m_ghost);
}

// Interior / boundary split streaming kernels for bit-identical overlap with MomentsG::syncNCCL (defined in linear.cu).
__global__ void __launch_bounds__(256) streaming_rhs_linked_interior(
    const cuComplex* __restrict__ g, const cuComplex* __restrict__ phi, const cuComplex* __restrict__ apar,
    const cuComplex* __restrict__ bpar, const float* __restrict__ kperp2, float gradpar, specie sp,
    LinkedChainsOut out, int naky, int nakx, int nz, int nl, int m_lo, int nm_glob, int m_local_lo, int m_local_hi);

__global__ void __launch_bounds__(256) streaming_rhs_linked_boundary(
    const cuComplex* __restrict__ g, const cuComplex* __restrict__ phi, const cuComplex* __restrict__ apar,
    const cuComplex* __restrict__ bpar, const float* __restrict__ kperp2, float gradpar, specie sp,
    LinkedChainsOut out, int naky, int nakx, int nz, int nl, int m_lo, int nm_glob,
    int m_first, int m_second, int n_bnd);

__global__ void __launch_bounds__(512) streaming_rhs_interior(
    const cuComplex* __restrict__ g, const cuComplex* __restrict__ phi, const cuComplex* __restrict__ apar,
    const cuComplex* __restrict__ bpar, const float* __restrict__ kperp2, float gradpar, specie sp,
    cuComplex* __restrict__ rhs_par, int naky, int nakx, int nz, int nl, int m_lo, int nm_glob,
    int m_local_lo, int m_local_hi);

__global__ void __launch_bounds__(512) streaming_rhs_boundary(
    const cuComplex* __restrict__ g, const cuComplex* __restrict__ phi, const cuComplex* __restrict__ apar,
    const cuComplex* __restrict__ bpar, const float* __restrict__ kperp2, float gradpar, specie sp,
    cuComplex* __restrict__ rhs_par, int naky, int nakx, int nz, int nl, int m_lo, int nm_glob,
    int m_first, int m_second, int n_bnd);

GX_RK_HD inline LinearDtTerms linear_dt_terms(float damp_ends_amp, float nu, double dt)
{
  using namespace rk_arith;
  return LinearDtTerms{ieee::to_float(ieee::div(ieee::to_double(damp_ends_amp), dt)),
                       ieee::to_float(ieee::div(ieee::to_double(nu), dt))};
}

class Linear {
 public:
  virtual ~Linear() {};
  // GRhs = the linear terms of G. With rhs_capturable(), all of rhs's device work goes on stream, with any other stream
  // it uses forked from stream and joined back to it before rhs returns; otherwise it runs on the legacy default stream
  // and stream must be 0 (the default). dt: its value, or (only with rhs_capturable()) where a step's dt kernel stored
  // it in device memory (StepArg, step_arg.h), which rhs's work then reads.
  virtual void rhs(MomentsG* G, Fields* f, MomentsG* GRhs, StepArg<double> dt, cudaStream_t stream = 0) = 0;
  // True when rhs(..., stream) keeps all its work on stream, with no host synchronisation or host read of device data,
  // so that a time step that calls it can be captured as a CUDA graph (StepGraph)
  virtual bool rhs_capturable() const { return false; }
  // The linear CFL frequencies into wmax[0..2]. Constant over a run: a step with dt on the device (StepDt) passes
  // them by value into the step it records once and replays (StepGraph::Key holds 0 for dt), so an operator whose
  // frequencies change during a run must not let a stepper capture (rhs_capturable() false).
  virtual void get_max_frequency(double *wmax) {};
  // Conservation-term moment buffers: distinct writable buffers when (collisions && coll_conservation); read-only
  // zeroed device buffers otherwise (never write when inactive; subclass-specific aliasing may apply).
  cuComplex * upar_bar      ;
  cuComplex * uperp_bar     ;
  cuComplex * t_bar         ;
};

class Linear_GK : public Linear {
public:
  // Two-pass ScratchPhase::rhs contract (scratch_arena.h): Pass 1 reserves parallel-chain and active conservation-bar
  // scratch; when constructed with a ScratchArena cursor (scratch != nullptr), Pass 2 slices active bars from scratch or
  // aliases upar_bar/uperp_bar/t_bar onto one shared zeroed buffer; when scratch == nullptr, allocates 3 standalone buffers.
  static void reserve_scratch(const Parameters* pars, const Grids* grids, PhaseCursor& scratch);

  Linear_GK(Parameters* pars, Grids* grids, Geometry* geo, PhaseCursor* scratch = nullptr);
  ~Linear_GK();

  void rhs(MomentsG* G, Fields* f, MomentsG* GRhs, StepArg<double> dt, cudaStream_t stream = 0) override;
  // true with GradParallelLinked, neither a closure nor hyperz, where rhs takes none of the branches whose helpers
  // (Closures, GradParallel::hyperz, ChainGrid::tail_around, GradParallelNTFT, GradParallelLocal) take no stream, and
  // without cuFFT callbacks (use_fft_callbacks)
  bool rhs_capturable() const override;
  void get_max_frequency(double* wmax) override;

  //  int zderiv(MomentsG *G);

  dim3 dimGrid, dimBlock, dG, dB, dGs, dBs, dimGridh, dimBlockh, dB_all, dG_all;
  dim3 dimGrid_hyper, dimBlock_hyper;
  dim3 dGs_l, dBs_l, dGh_l, dBh_l; // with GradParallelLinked: streaming_rhs_linked, hypercollisions_kz_linked
  dim3 dGs_l_int, dBs_l_int, dGs_l_bnd, dBs_l_bnd; // interior / boundary split of streaming_rhs_linked for m-split overlap
  size_t sharedSize;
  size_t sharedSize_hyper = 0;
  bool rhs_linear_use_occ4_ = false;
  bool rhs_linear_hyper_use_occ4_ = false;
  
 private:
  bool ks;
  bool vp;

  Geometry       * geo_     ;
  Parameters     * pars_    ;
  Grids          * grids_   ;  
  GradParallel   * grad_par ;
  GradParallelLinked * linked_par ; // grad_par when it is a GradParallelLinked, else nullptr: rhs then runs its k_z
                                    // operator or writes its chains, per species (parallel_flows.h)
  GradParallelNTFT   * ntft_par   ; // grad_par when it is a GradParallelNTFT, else nullptr
  const ChainGrid    * tail_grid  ; // the chain grid of linked_par or ntft_par (linked: only when a species of this rank
                                    // takes the tail), else nullptr: rhs's dissipation tail runs on it for a species
                                    // not on the k_z operator
  Closures       * closures ;
  MomentsG       * tmpG ;       // the kz hypercollision source in grid layout, for abs_dz; not allocated with linked_par
  float nu_hyper_kz(float vt) const; // the coefficient nu of the kz hypercollision term -nu m^p |kz| g of a species
  // with kz_operator and a closure that replaces moments (Closures::replaced_moments): device flags over the local (l, m)
  // moments, 1 on those, for the k_z operator's no_streaming; else nullptr. rhs then runs the operator after the closure
  unsigned char * kz_no_streaming ;
  bool kz_operator; // linked_par runs the k_z operator for a species of this rank: one takes it (kz_operator_species)
                    // and Nz > 1 or hypercollisions_kz (false without linked_par)
  ParallelFlows flows; // with linked_par: the paths the species of this rank take (parallel_flows.h); else none
  MainIon kz_main_ion; // with linked_par: the main ion the criterion measures each species against (parallel_flows.h),
                       // from the input's species list (the same on every rank)


  // Hammett-Belli hyper
  cuComplex * df            ;
  cuComplex * favg          ;
  float     * s01           ;
  float     * s10           ;
  float     * s11           ;
  float     * vol_fac       ; 

  // Collision-conservation bar ownership: when constructed with a ScratchArena cursor, active bars live in
  // ScratchPhase::rhs and inactive bars alias zero_conservation_bar_; standalone (scratch == nullptr) owns 3 buffers.
  cuComplex * zero_conservation_bar_ = nullptr;
  bool bars_scratch_owned_ = false;

  float volDenom;

  DeviceArray<LinearDtTerms, 1> dt_terms_; // rhs's dt terms when dt is in device memory (linear_dt_terms_kernel)
};

class Linear_KREHM : public Linear {
public:
  Linear_KREHM(Parameters* pars, Grids* grids, Geometry* geo); 
  ~Linear_KREHM();

  // on the legacy default stream: stream must be 0 and dt a value (rhs_capturable() is false)
  void rhs(MomentsG* G, Fields* f, MomentsG* GRhs, StepArg<double> dt, cudaStream_t stream = 0) override;
  void get_max_frequency(double* wmax) override;

  dim3 dimGrid, dimBlock, dG, dB, dGs, dBs, dimGridh, dimBlockh, dB_all, dG_all;
  size_t sharedSize;
  
 private:

  Geometry       * geo_     ;
  Parameters     * pars_    ;
  Grids          * grids_   ;  
  GradParallel   * grad_par ;
  Closures       * closures ;

  float rho_s;
  float d_e;
  float nu_ei;
};
