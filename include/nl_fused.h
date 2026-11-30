#pragma once
#include "gpu_defs.h"
#include "parameters.h"
#include "grids.h"
#include "device_funcs.h"
#include "step_arg.h"
#include "scratch_arena.h"

// The perpendicular part of Nonlinear_GK::nlps in mixed (x, ky) space (ALG-SPACE-09): the x-derivative and the
// spectral G, J0 phi (J0 A_par) inverse-transformed in x, the y transforms and the Laguerre bracket in one kernel per
// (x, z) row (lag_bracket_moment, the arithmetic of laguerre_bracket), then the forward x transform. With A_par the
// flutter term is formed in that kernel too, on the Laguerre j grid before the one forward transform (ALG-SPACE-02,
// lag_flutter_step). The results equal today's path (2-D cuFFT, phase_mult, laguerre_bracket, mask, nl_flutter) up to
// fp32 round-off. Under compact (Naky, Nakx, Nz) spectral storage neither MomentsG nor GradPerp stores or reads
// dealias-masked (kx, ky) modes, so FusedNL and GradPerp share identical direct-write semantics for init_single and
// forcing. The layout, the team FFT configurations and the supported sizes are this module's.
class FusedNL {
 public:
  // What the fused path reads of a run (device arrays; nullptr where the run has none) and its local sizes.
  // The d/dx factor is GradPerp::dxC2R's: iKx when set, else i kxstar when set, else i kx.
  struct Geometry {
    int nx, ny, nz, nl, nm;   // nm: this process's Hermite moments
    int m_lo, nm_glob;        // the global Hermite index of this process's moment 0, and the global count
    bool apar;                // fapar > 0: the term with the A_par flutter
    bool stale_lower_ghost;   // FS-36's exchange configuration, refused with A_par (stale_lower_ghost() below)
    const float* kx;          // i kx(idx): kx[idx]
    const double* kxstar;     // ExB without the NTFT: i kxstar(idx, idy), kxstar[idy + nyc idx], or nullptr
    const cuComplex* iKx;     // NTFT: iKx(idx, idy, z) = iKx[idy + nyc (idx + nx z)], or nullptr
    const float* ky;          // ky[idy], idy < nyc
    const cuComplex* phase_ntft;       // NTFT phase factor (x, ky, z) of the real-space gradients, and its conjugate
    const cuComplex* phaseminus_ntft;  //   for the bracket (phase_mult's arrays), or nullptr
    const cuComplex* phase_exb;        // the same for the ExB phase factor (x, ky), or nullptr
    const cuComplex* phaseminus_exb;
  };

  static Geometry geometry(const Parameters* pars, const Grids* grids);
  // Whether the run's ghost exchange is FS-36's configuration: syncMPI with one moment per rank (Nm_glob == nprocs_m,
  // m_ghost 2), whose first rightward send sent the ghost Gm(-1) where it should send Gm(0), so that G's plane m = -1,
  // which the A_par term reads, was stale on every rank but the lowest. FS-36 is fixed (perf patch 52, moments.cu:
  // syncMPI sends Gm(0), as syncNCCL does). supported() still refuses A_par there, as conservative scope until a 2-rank
  // MPI test of the fused path exists; such a run takes the real-space path, whose flutter exchanges NL_apar with
  // m_ghost 1. The name keeps the defect's.
  static bool stale_lower_ghost(bool use_nccl, int nprocs_m, int nm_glob, int m_ghost)
  {
    return !use_nccl && nprocs_m > 1 && nm_glob == nprocs_m && m_ghost == 2;
  }
  // false on HIP, for an Nx or Ny outside {32, 48, 64, 96, 128, 192, 256}, an Nl outside {2, 4, 6, 8}, a row that
  // does not fit one block's 48 KB of static shared memory, or with A_par no local Hermite moment (nm <= 0) or FS-36's
  // exchange configuration (stale_lower_ghost): Nonlinear_GK then runs the real-space path
  static bool supported(const Geometry& g);
  static bool supported(const Parameters* pars, const Grids* grids) { return supported(geometry(pars, grids)); }
  // Two-pass ScratchPhase::nlps contract (scratch_arena.h): Pass 1 reserves mixed-space and optional kxstar buffers;
  // Pass 2 slices them from scratch (must outlive FusedNL), or allocates standalone device memory when scratch == nullptr.
  static void reserve_scratch(const Geometry& g, PhaseCursor& scratch);
  // Auto-tiling policy: when untiled Hermite scratch (rows_g_ + out_) exceeds kTileAutoThresholdBytes (512 MiB),
  // FusedNL tiles Hermite m into MB-aligned chunks targeting kTileTargetBytes (256 MiB). Override via
  // GX_FUSED_NL_TILE_NM: unset/empty/"auto" (auto), "0"/"off" (untiled), or even k >= 2 (clamped to g.nm; odd or
  // invalid values abort). Returns 0 when g.nm <= 0, else tile_nm <= g.nm.
  static constexpr std::size_t kTileAutoThresholdBytes = 512ULL * 1024ULL * 1024ULL;
  static constexpr std::size_t kTileTargetBytes = 256ULL * 1024ULL * 1024ULL;
  static int select_tile_nm(const Geometry& g);
  // Active Hermite tile length (equals g.nm when untiled; < g.nm when Hermite-chunk tiled).
  int tile_nm() const { return tile_nm_; }

  // g must be supported; its arrays must outlive the object. G_stream runs the G transforms and the brackets, f_stream
  // the J0 transforms; iproc and comm report a launch grid beyond CUDA's limits (kernel_limits_stop.h). The device
  // matrices of setdev_laguerre_bracket must be set before the first brackets().
  FusedNL(const Geometry& g, cudaStream_t G_stream, cudaStream_t f_stream, int iproc, MPI_Comm comm,
          PhaseCursor* scratch = nullptr);
  ~FusedNL();
  FusedNL(const FusedNL&) = delete;
  FusedNL& operator=(const FusedNL&) = delete;

  // The nonlinear term of one species in mixed space: NL_m = {G_m, J0 chi} (chi = phi, with B_par
  // J0phiAndBparToGrid's) and, with apar, - vt (sqrt(m) {G_{m-1}, J0 A_par} + sqrt(m+1) {G_{m+1}, J0 A_par}), m global
  // and G_{-1} = G_{nm_glob} = 0. G (interior, l + Nl m slabs of Naky Nakx Nz) on G_stream; with apar and a Hermite split
  // it also reads G's ghost planes m = -1 (if m_lo > 0) and m = nm (if m_lo + nm < nm_glob). ghosts_ready, when not
  // null: G_stream waits for it after the interior moments' x transforms and before the ghost planes' (and so before
  // every later G_stream operation), so the exchange overlaps the interior's transforms and f_stream's.
  // Nonlinear_GK::terms passes MomentsG::finished_sync whenever G exchanges ghosts (A_par, G->exchanges_ghosts()):
  // NCCL records it after the exchange; under MPI it is never recorded, so the wait is a no-op, and the blocking
  // syncMPI has already finished when brackets() is called. Null: no exchange, no wait. J0chi and J0apar (J0fToGrid's
  // layout, Nj slabs; J0apar read only with apar) on f_stream, which G_stream waits for. Work queued on either stream
  // before the call is ordered before it. When tiled (tile_nm() < g.nm), brackets() runs the kxstar and J0 transforms
  // and saves G/parameters for to_spectral*() to stream Hermite tiles (carrying boundary mixed rows across tiles for
  // A_par so outputs are 0-ULP identical to untiled and safe under in-place res == G stores).
  void brackets(const cuComplex* G, const cuComplex* J0chi, const cuComplex* J0apar, float kxfac, float vt,
                cudaEvent_t ghosts_ready);
  // res (Naky Nakx Nz Nl Nm, every element) <- the term of the last brackets() call, transformed to compact (kx, ky),
  // times 1/(Nx Ny) on the evolved modes and +0 on (0, 0), stored as store says (R2CStore); on G_stream.
  void to_spectral(cuComplex* res, R2CStore store);
  // The time steppers' NL stage add folded into that store: Gnew = add.c1*G0 + add.c2*R on every element (as res
  // above), R the value to_spectral(res, R2CStore::onto_zero) would store, which is not stored
  // (rk_arith::nl_add_onto_zero: the bits of that store followed by add_scaled_kernel); on G_stream. Gnew may be G0.
  // add: its value, or where a step's dt kernel stored it (StepArg, step_arg.h), which the kernel reads.
  void to_spectral_add(const cuComplex* G0, StepArg<rk_arith::Scaled2> add, cuComplex* Gnew);

  // An RK3 stage end finished in the NL stage add's store (B2e, gx-notes ab/B2E/IMPLEMENTATION.md). With X the value
  // to_spectral_add would store (add.c1*G0 + add.c2*R), kept in a register, and s(a, b) = rk_arith::ax2(s, a, b) per
  // real component, every element gets the bits of the stage-end call named on the right:
  //   rebuild: out = add(X, L); R1 = k(out, G0)   MomentsG::add_scaled_rebuild(StageX::self, {add, k}, L, G0, R1)
  //   add:     out = add(X, L)                    MomentsG::add_scaled(add, out, L) (k not read)
  //   final:   out = k(add(X, L), D)              MomentsG::add_scaled_final({add, k}, out, L, D)
  // The stage's linear add is its NL stage add, as in RK3 (Rk3Coefs::add_s). R1 may be L; out may be G0 (final).
  struct StageEnd {
    enum class Kind { rebuild, add, final };
    Kind kind;
    const cuComplex* L;  // the stage's linear term, written before the call in G_stream's order
    cuComplex* out;      // the stage state (rebuild, add) or the step's update (final)
    cuComplex* R1;       // rebuild: the stage derivative; else unused
    const cuComplex* D;  // final: the stage-1 derivative; else unused
  };
  // to_spectral_add's store with the stage end; {add, k} both values or both in device memory (StepArgSet). On
  // G_stream.
  void to_spectral_stage_end(const cuComplex* G0, const StepArgSet<rk_arith::Scaled2, 2>& add_k, const StageEnd& end);

 private:
  struct PendingBrackets {
    const cuComplex* G = nullptr;
    float kxfac = 0.f;
    float vt = 0.f;
    cudaEvent_t ghosts_ready = nullptr;
    bool valid = false;
  };

  const Geometry g_;
  const int nyc_, naky_, nakx_;
  const bool ghost_lo_, ghost_hi_;           // apar with a Hermite neighbour below (above): G's moment -1 (nm) read
  const int tile_nm_;                        // Hermite moments per tile (== g_.nm when untiled)
  const size_t slabs_g_, slabs_j_;           // Nz Nl Nm, Nz Nj
  const size_t slabs_out_;                   // Nz Nl tile_nm_: out_ slab capacity
  const size_t slabs_rows_g_;                // Nz Nl (Nm + ghosts) untiled, or Nz Nl (tile_nm_ + 2*apar) tiled
  cudaStream_t G_stream_, f_stream_;
  cudaEvent_t kx_exb_ready_, j0_rows_done_;
  float *kx_exb_;                            // kxstar as float (ExB), refreshed by each brackets()
  float4 *rows_g_, *rows_chi_, *rows_apar_;  // mixed rows {IFFT_x(i Kx f), IFFT_x(f)}(x, ky < Naky); G's from m = -1
                                             //   when ghost_lo_ (or in tiled A_par mode, slot 0 holds m0 - 1)
  float2 *out_;                              // the mixed nonlinear term (x, ky < Naky), tile slab order
  float2 *tw_x_, *tw_y_;                     // W_Nx^k, W_Ny^k
  bool scratch_owned_ = false;
  PendingBrackets pending_;                  // tiled mode: G & params saved by brackets(), consumed by forward()

  void rows_of(const cuComplex* f, float4* rows, size_t slabs, cudaStream_t stream);
  void launch_ky_fused(const float4* rows_g_m0, int tile_len, int m_lo, bool has_lo, bool has_hi, float kxfac,
                       float vt);
  // kx_forward_kernel's launch on one slab range, and the untiled/tiled dispatchers. Defined in nl_fused.cu only.
  template <bool STAGE, class Add>
  void launch_kx_forward(const float2* in, cuComplex* res, size_t slabs, R2CStore store, const cuComplex* G0, Add add);
  template <bool STAGE, class Add>
  void forward_tiled(cuComplex* res, R2CStore store, const cuComplex* G0, Add add);
  template <bool STAGE, class Add>
  void forward(cuComplex* res, R2CStore store, const cuComplex* G0, Add add);
};
