#pragma once
#include "laguerre_transform.h"
#include "grids.h"
#include "geometry.h"
#include "grad_perp.h"
#include "moments.h"
#include "fields.h"
#include "reductions.h"
#include "device_funcs.h"
#include "species.h"
#include "nl_fused.h"
#include "step_dt.h"

// A nonlinear term that can finish an RK3 stage in its last store (B2e, gx-notes ab/B2E), offered by
// Nonlinear::stage_end_fuser() only by a term that has that store (Nonlinear_GK on FusedNL's path)
class StageEndFuser {
 public:
  // The NL stage add with the RK3 stage end that follows it, both in the term's last store (FusedNL::StageEnd, whose
  // add is add_k's first coefficient, applied to G0, and k its second): the bits of nlps_add(G, f, -, add, G0, end.out)
  // followed by the stage-end call FusedNL::StageEnd names. end.L must hold the stage's linear term (the caller writes
  // it first, on stream). stream as for nlps; capturable when the term's nlps is (nlps_capturable).
  virtual void nlps_stage_end(MomentsG* G, Fields* f, const StepArgSet<rk_arith::Scaled2, 2>& add_k, MomentsG* G0,
                              const FusedNL::StageEnd& end, cudaStream_t stream = 0) = 0;

 protected:
  ~StageEndFuser() = default;
};

class Nonlinear {
 public:
  virtual ~Nonlinear() {};
  // Stores the nonlinear term of G into every interior element of G_res (the caller does not zero it). G_res's prior
  // interior is not read; its ghost planes may be left as they were. G_res must not alias G. With nlps_capturable(),
  // all of its device work goes on stream, with any other stream it uses forked from stream and joined back to it
  // before it returns; otherwise it runs as issued on the legacy default stream and its own streams, and stream must
  // be 0 (the default).
  virtual void nlps(MomentsG* G, Fields* f, MomentsG* G_res, cudaStream_t stream = 0) = 0;
  // The time steppers' NL stage add: Gnew = add.c1*G0 + add.c2*NL(G) on every interior element, with the bits of
  // nlps(G, f, G_res) followed by Gnew->add_scaled(add, G0, G_res), which is what this default does. add: its value, or
  // where a step's dt kernel stored it (StepArg, step_arg.h). G_res is scratch: its interior is unspecified on return.
  // G_res must not alias G, G0 or Gnew; Gnew may alias G0. stream as for nlps.
  virtual void nlps_add(MomentsG* G, Fields* f, MomentsG* G_res, StepArg<rk_arith::Scaled2> add, MomentsG* G0,
                        MomentsG* Gnew, cudaStream_t stream = 0)
  {
    nlps(G, f, G_res, stream);
    Gnew->add_scaled(add, G0, G_res, stream);
  }
  // The same with add = {c1, c2} (rk_arith::scaled2)
  void nlps_add(MomentsG* G, Fields* f, MomentsG* G_res, double c1, MomentsG* G0, double c2, MomentsG* Gnew,
                cudaStream_t stream = 0)
  {
    nlps_add(G, f, G_res, StepArg<rk_arith::Scaled2>(rk_arith::scaled2(c1, c2)), G0, Gnew, stream);
  }
  // The term's stage-end store (StageEndFuser), or nullptr when it has none (here)
  virtual StageEndFuser* stage_end_fuser() { return nullptr; }
  // True when nlps, nlps_add and stage_end_fuser()'s nlps_stage_end keep all their work on the stream they are given,
  // with no host synchronisation or host read of device data, so that a time step that calls them can be captured as a
  // CUDA graph (StepGraph)
  virtual bool nlps_capturable() const { return false; }
  virtual void get_max_frequency(Fields *f, double *wmax) {};
  // The CFL estimate of get_max_frequency for a step whose dt is computed on the device (StepDt, step_dt.h): the two
  // maxima it reads back, reduced into device memory on stream instead, and the terms that fold them into omega_max as
  // it does (CflMaxima). Only with cfl_capturable(), which states that all of its work goes on stream with no host
  // synchronisation or read of device data.
  virtual bool cfl_capturable() const { return false; }
  virtual CflMaxima reduce_cfl_maxima(Fields* f, cudaStream_t stream) { return {}; }
  GradPerp* get_grad_perp_f() {return grad_perp_f;}
  // Scratch buffer (dphi) valid only during one ScratchPhase::cfl_write use (Diagnostics_GK::loop or in-advance CFL
  // Nonlinear_GK::get_max_frequency / reduce_cfl_maxima); the nlps and rhs phases overwrite it.
  float* get_fXY() {return fXY;}

 protected:
  GradPerp *grad_perp_f;
  float *fXY;
};

class Nonlinear_GK : public Nonlinear, private StageEndFuser {
 public:
  // Two-pass ScratchPhase::{nlps,cfl_write} contract (scratch_arena.h): Pass 1 reserves nlps and cfl_write temporaries;
  // Pass 2 slices them from arena (must outlive Nonlinear_GK), or allocates standalone buffers when arena == nullptr.
  static void reserve_scratch(const Parameters* pars, const Grids* grids, ScratchArena* arena);

  Nonlinear_GK(Parameters* pars, Grids* grids, Geometry* geo, ScratchArena* arena = nullptr);
  ~Nonlinear_GK();

  // Precondition with A_par on a Hermite split (G->exchanges_ghosts()): G's ghost planes hold the neighbours' moments,
  // i.e. G->sync() ran after G's last write (every stepper does so before nlps/nlps_add). The fused path reads the
  // planes m = -1 and Nm, ordered after that exchange in stream order (G->finished_sync); today's path exchanges its
  // own NL_apar instead.
  void nlps(MomentsG* G, Fields* f, MomentsG* G_res, cudaStream_t stream = 0) override;
  // On the fused path the add is folded into kx_forward_kernel's store (with A_par too: the flutter is formed before
  // it, FusedNL), and G_res is not written. Elsewhere Nonlinear's default. nlps's precondition above.
  void nlps_add(MomentsG* G, Fields* f, MomentsG* G_res, StepArg<rk_arith::Scaled2> add, MomentsG* G0, MomentsG* Gnew,
                cudaStream_t stream = 0) override;
  using Nonlinear::nlps_add;
  // this term on the fused path (nlps_stage_end: FusedNL::to_spectral_stage_end; with A_par, nlps's precondition
  // above); nullptr on today's path
  StageEndFuser* stage_end_fuser() override { return fused != nullptr ? this : nullptr; }
  // true only on one Hermite rank (no ghost exchange), on either path: the fused one, or the real-space one without
  // phase_mult (nonTwist, ExBshear_phase: its y transforms are on the legacy default stream) and without cuFFT
  // callbacks (use_fft_callbacks: load callbacks on out-of-place transforms, which cuFFT does not capture)
  bool nlps_capturable() const override;
  void get_max_frequency(Fields *f, double *wmax) override;
  // one Hermite rank (as nlps_capturable) and no cuFFT callbacks: grad_perp_f's are load callbacks on out-of-place
  // transforms, which cuFFT does not capture
  bool cfl_capturable() const override;
  CflMaxima reduce_cfl_maxima(Fields* f, cudaStream_t stream) override;
  void qvar(cuComplex* G, int N);
  void qvar(float* G, int N);
  
 private:
  void nlps_stage_end(MomentsG* G, Fields* f, const StepArgSet<rk_arith::Scaled2, 2>& add_k, MomentsG* G0,
                      const FusedNL::StageEnd& end, cudaStream_t stream = 0) override;
  // today's path of nlps after the J0 grids: real-space gradients (2-D cuFFT, phase_mult), laguerre_bracket, R2C, and
  // with A_par the spectral flutter (R2C of {G, J0 Apar} into NL_apar, its ghost exchange, nl_flutter)
  void brackets_real_space(MomentsG* G, MomentsG* G_res);
  // nlps's work. On the fused path its last store is fused_store(*fused) (FusedNL::to_spectral into G_res, or a
  // stepper's stage store); elsewhere today's path into G_res. Defined in nonlinear.cu only.
  template <class FusedStore>
  void terms(MomentsG* G, Fields* f, MomentsG* G_res, FusedStore&& fused_store, cudaStream_t stream);
  // The term's streams against the caller's stream (nlps's contract): on a stream other than the legacy default one,
  // G_stream and f_stream wait for its work so far (fork), and it waits for theirs (join); nothing on 0, with which the
  // blocking G_stream and f_stream synchronise implicitly
  void fork_streams(cudaStream_t stream);
  void join_streams(cudaStream_t stream);
  // The maximum over the grid of |d/dx| (dx) or |d/dy| of phi, with |d A_par| vpar_max and |d B_par| muB_max added
  // (fapar, fbpar), into out on stream: get_max_frequency's reductions (grad_perp_f's C2R, abs, add_scaled_singlemom,
  // cub's Max)
  void reduce_max_derivative(Fields* f, bool dx, float* out, cudaStream_t stream);
  // what fold_cfl_nonlinear needs: |kxfac|, kx_max, ky_max and the C2R normalisation 0.5
  CflNonlinear cfl_terms() const;

  int nBatch;
  size_t Size; 
  bool ks, vp;
  dim3 dGk, dBk, dGx, dBx;

  Parameters        * pars_           ;
  Grids             * grids_          ;  
  Geometry          * geo_            ;
  
  Reduction<float>         * red             ; 
  LaguerreTransform * laguerre        ;
  FusedNL           * fused           ;  // the fused path when FusedNL::supported; else nullptr and today's path:
  GradPerp          * grad_perp_G     ;  //   grad_perp_G, grad_perp_J0f, dG, dG_dy and the dJ0* gradients
  GradPerp          * grad_perp_J0f ;

  MomentsG * NL_apar;    // {G, J0 Apar} of brackets_real_space with A_par; nullptr on the fused path
  float * dG          ;  // d/dx of G on the real-space l grid, then {G, J0 chi} (laguerre_bracket)
  float * dG_dy       ;  // d/dy of G on the real-space l grid, then {G, J0 Apar} with A_par
  float * val1        ;
  float * Gy          ;
  float * dJ0phi_dx   ;
  float * dJ0phi_dy   ;
  float * dphi_dy     ;
  float * dJ0apar_dx ;
  float * dJ0apar_dy ;
  float * dphi        ;
  float * dchi        ;
  float vmax_x[1]     ;
  float vmax_y[1]     ;
  cuComplex * J0phi   ;
  cuComplex * J0apar ;

  void     *red_d_temp_storage;
  size_t   red_temp_storage_bytes;
  bool scratch_owned_ = false;

  cudaStream_t G_stream = 0;
  cudaStream_t f_stream = 0;
  cudaEvent_t grad_perp_f_finished;
  cudaEvent_t caller_ready_;  // fork_streams' record on the caller's stream
  cudaEvent_t stream_done_;   // join_streams' record on G_stream, then on f_stream (each waited on before the next)
  DeviceArray<float, 2> cfl_maxima_;  // reduce_cfl_maxima's {vmax_y, vmax_x}
};

class Nonlinear_KREHM : public Nonlinear {
 public:
  Nonlinear_KREHM(Parameters* pars, Grids* grids);
  ~Nonlinear_KREHM();

  // on the legacy default stream: stream must be 0 (nlps_capturable() is false)
  void nlps(MomentsG* G, Fields* f, MomentsG* G_res, cudaStream_t stream = 0) override;
  void get_max_frequency(Fields *f, double *wmax) override;
  
 private:

  int nBatch;
  dim3 dGk, dBk, dGx, dBx, dGx_single, dBx_single;

  Parameters        * pars_           ;
  Grids             * grids_          ;  
  
  Reduction<float>         * red             ; 
  GradPerp          * grad_perp_G     ;

  float * dg_dx       ;
  float * dg_dy       ;
  float * dphi_dx     ;
  float * dphi_dy     ;
  float * dchi_dx     ;
  float * dchi_dy     ;
  float * dG;
  cuComplex * tmp_c;
  MomentsG * G_tmp;

  float * val1        ;
  float vmax_x[1]     ;
  float vmax_y[1]     ;

  float rho_s;
  float d_e;
};
