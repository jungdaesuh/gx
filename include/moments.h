#pragma once
#include "netcdf.h"
#include "parameters.h"
#include "grids.h"
#include "device_funcs.h"
#include "get_error.h"
#include "element_count.h"
#include "step_arg.h"

class MomentsG {
 public:
  MomentsG(Parameters* pars, Grids* grids, int is=-1);
  ~MomentsG();

  // accessor function to get pointer to specific l,m,s of G array
  // calling with two arguments checks bounds for (l,m) in 2D
  // The accessors form their offsets in 64 bits (element_count): an offset may exceed INT_MAX, e.g. Gm(2) of the
  // Nm = 1 ghost exchange, while the kernels' int indices relative to G() stay within Grids' state limit (FS-45).
  cuComplex* G(int l, int m) {
    assert(l<grids_->Nl && "Invalid moment requested: l out of bounds");
    assert(m<grids_->Nm+grids_->m_ghost && m>=-grids_->m_ghost && "Invalid moment requested: m out of bounds");
    const std::size_t moment = std::size_t(l) + element_count(grids_->Nl, m + grids_->m_ghost);
    return &G_lm[element_count(grids_->NakyNakxNz) * moment]; // shift by lower ghost block
    // glm[ky, kx, z]
  }
  
  // calling with one argument checks bounds in 1D i.e. (0,Nmoms)
  // really the no-argument version is a specialisation of the 1-argument one, not the 2-argument one hence the default
  // value is here and not on the 2-argument declaration
  cuComplex* G(int moment_idx = 0) {
    assert( moment_idx >= 0 && moment_idx < grids_->Nmoms && "Invalid moment requested: moment index out of bounds" );
    const std::size_t moment = std::size_t(moment_idx) + element_count(grids_->Nl, grids_->m_ghost);
    return &G_lm[element_count(grids_->NakyNakxNz) * moment]; // shift by lower ghost block
    // glm[ky, kx, z]
  }

  cuComplex * Gm(int m_loc) {   return G(0,m_loc);   }

  // accessor to G array including ghosts (never used) 
  cuComplex * Gghost(int l=0, int m=0) {
    const std::size_t moment = std::size_t(l) + element_count(grids_->Nl, m);
    return &G_lm[element_count(grids_->NakyNakxNz) * moment];
  }

  void initialConditions(double* time=nullptr);
  void restart_write(int nc, int id);
  void restart_read(double* time);
  
  
  // stream (here, in the stage operations below and in set_zero): where the pass runs, by default 0, the legacy
  // default stream; a captured time step passes its own (StepGraph). The 4- and 5-term add_scaled, like scale, mask,
  // reality and copyFrom, take no stream: they stay on the legacy stream, and no capturable step calls them.
  void add_scaled(double c1, MomentsG* G1, double c2, MomentsG* G2, cudaStream_t stream = 0);
  void add_scaled(double c1, MomentsG* G1, double c2, MomentsG* G2, double c3, MomentsG* G3, cudaStream_t stream = 0);
  // The same with the float coefficients as a time step's operations take them (StepArg, step_arg.h: their values,
  // or where the step's dt kernel stored them in device memory): this = c.c1*G1 + c.c2*G2 (+ c.c3*G3). The double
  // forms above are these with rk_arith::scaled2 of their coefficients.
  void add_scaled(StepArg<rk_arith::Scaled2> c, MomentsG* G1, MomentsG* G2, cudaStream_t stream = 0);
  void add_scaled(StepArg<rk_arith::Scaled3> c, MomentsG* G1, MomentsG* G2, MomentsG* G3, cudaStream_t stream = 0);
  void add_scaled(double c1, MomentsG* G1, double c2, MomentsG* G2, double c3, MomentsG* G3,
		  double c4, MomentsG* G4);
  void add_scaled(double c1, MomentsG* G1, double c2, MomentsG* G2, double c3, MomentsG* G3,
		  double c4, MomentsG* G4, double c5, MomentsG* G5);

  // RK stage ends, each one pass with the bits of the add_scaled calls it replaces (rk_stage_arith.h). this = Gnew, the
  // stage state; X is this (StageX::self) or, in a linear run, the copy c.c1*G + c.c2*(+0) the base made through a
  // zeroed Rhs before the linear term (StageX::copy_of_G). The coefficients are one StepArgSet (step_arg.h), all values
  // or all in device memory, as for add_scaled above: {c, k} and {c, k, a}
  //   add_scaled_rebuild:     this = c.c1*X + c.c2*L; R = k.c1*this + k.c2*G          (R may be L)
  //   add_scaled_rebuild_acc: this = c.c1*X + c.c2*L; A = a.c1*A + a.c2*(k.c1*this + k.c2*G)
  // stream: as for add_scaled above.
  enum class StageX { self, copy_of_G };
  void add_scaled_rebuild(StageX x, const StepArgSet<rk_arith::Scaled2, 2>& ck, MomentsG* L, MomentsG* G, MomentsG* R,
                          cudaStream_t stream = 0);
  void add_scaled_rebuild_acc(StageX x, const StepArgSet<rk_arith::Scaled2, 3>& cka, MomentsG* L, MomentsG* G,
                              MomentsG* A, cudaStream_t stream = 0);
  // with cd = {c, d}: this = d.c1*(c.c1*X + c.c2*L) + d.c2*D, without storing c.c1*X + c.c2*L (this may be X or D)
  void add_scaled_final(const StepArgSet<rk_arith::Scaled2, 2>& cd, MomentsG* X, MomentsG* L, MomentsG* D,
                        cudaStream_t stream = 0);
  // this = e.c1*(s.c1*this + s.c2*H + s.c3*(+0)) + e.c2*L: rk4's final 3-term update through a zeroed GStar, then its
  // linear add (linear runs only, whose dt the host computes: values)
  void add_scaled_final_through_zero(rk_arith::Scaled3 s, MomentsG* H, rk_arith::Scaled2 e, MomentsG* L,
                                     cudaStream_t stream = 0);

  void scale(double scalar);
  void scale(cuComplex scalar);
  void mask(void);
  void set_zero(cudaStream_t stream = 0);

  void reality();

  void sync(bool sync = false, int m_ghost = -1, cudaStream_t stream = 0);
  void syncNCCL(bool sync, int m_ghost, cudaStream_t stream = 0);
  void syncMPI(int m_ghost, cudaStream_t stream = 0);
  // Opt-out gate for async device-event wait_sync and Linear_GK interior/ghost overlap (GX_MGPU_OVERLAP=0 restores
  // baseline host-blocking wait_sync and unsplit Linear_GK::rhs for A/B attribution; default enabled).
  static bool overlap_enabled();
  // True when the Hermite index is split across ranks, i.e. when sync() exchanges ghost planes.
  // Otherwise sync() enqueues nothing on syncStream.
  inline bool exchanges_ghosts() const { return grids_->nprocs_m > 1; }
  // True after a non-blocking NCCL ghost exchange was started by sync() and not yet waited on / joined to the
  // caller's stream. Linear_GK::rhs uses this to run ghost-free Phase 1 work before wait_sync(stream).
  inline bool sync_pending() const { return sync_pending_; }
  // Marks an in-flight ghost exchange as already transitively joined to the caller's stream (e.g. Nonlinear_GK::terms
  // waited on finished_sync on G_stream and joined G_stream back to stream).
  inline void mark_sync_joined() { sync_pending_ = false; }
  // Orders work on `stream` after the ghost exchange started by sync(). Under NCCL with overlap enabled (or whenever
  // capturing on a non-null stream) this uses a device-side cudaStreamWaitEvent(stream, finished_sync, 0) with zero
  // host blocking; with GX_MGPU_OVERLAP=0 on stream 0 it falls back to host cudaStreamSynchronize(syncStream).
  inline void wait_sync(cudaStream_t stream = 0) {
    sync_pending_ = false;
    if (!exchanges_ghosts() || !pars_->use_NCCL) return;
    if (!grids_->mgpu_overlap_enabled && stream == 0) {
      checkCuda(cudaStreamSynchronize(syncStream));
    } else {
      checkCuda(cudaStreamWaitEvent(stream, finished_sync, 0));
    }
  }
  
  // Stream-ordered on the default stream, where the kernels that write and read G run.
  inline void copyFrom(MomentsG* source) {
    cudaMemcpyAsync(this->Gghost(), source->Gghost(), grids_->size_G, cudaMemcpyDeviceToDevice);
  }
 
  dim3 dimGrid, dimBlock, dG_all, dB_all;

  // pointer to pars_->species_h[is] struct
  specie* species;

  cuComplex * dens_ptr;
  cuComplex * upar_ptr;
  cuComplex * tpar_ptr;
  cuComplex * tprp_ptr;
  cuComplex * qpar_ptr;
  cuComplex * qprp_ptr;

  cudaStream_t syncStream;
  cudaEvent_t finished_sync;
  // marks the default-stream work issued before a ghost exchange; syncNCCL's syncStream or syncMPI's host waits on it
  cudaEvent_t exchange_ready;
 
 private:
  cuComplex  * G_lm   ;
  Grids      * grids_ ;
  Parameters * pars_  ;
  int is_glob_;
  bool sync_pending_ = false;
};
