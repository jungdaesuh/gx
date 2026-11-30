#pragma once

#include "gpu_defs.h"
#include "parameters.h"
#include "grids.h"
#include "geometry.h"
#include "fields.h"
#include "moments.h"
#include "device_funcs.h"
#include "get_error.h"
#include "scratch_arena.h"

class Solver {
 public:
  virtual ~Solver() {};
  // The fields of G. With field_solve_capturable(), all of its device work goes on stream; otherwise it runs on the
  // legacy default stream and stream must be 0 (the default).
  virtual void fieldSolve(MomentsG** G, Fields* fields, cudaStream_t stream = 0) = 0;
  // True when fieldSolve(..., stream) keeps all its work on stream, with no host synchronisation, host read of device
  // data or host-memory operand, so that a time step that calls it can be captured as a CUDA graph (StepGraph)
  virtual bool field_solve_capturable() const { return false; }
  // Recomputes what the solver derived from geo's kperp2, after every rewrite of kperp2 (ExB_GK::flow_shear_shift);
  // the default derives nothing from it
  virtual void set_kperp2_factors() {}
  virtual void set_equilibrium_current(MomentsG* G, Fields* fields) {};
};

class Solver_GK : public Solver {
 public:
  // Two-pass ScratchPhase::rhs contract (scratch_arena.h): Pass 1 reserves device nbar/nbar_tmp (when use_NCCL) and
  // Boltzmann-electron tmp; Pass 2 slices them from scratch (must outlive Solver_GK), or allocates standalone if null.
  static void reserve_scratch(const Parameters* pars, const Grids* grids, PhaseCursor& scratch);

  Solver_GK(Parameters* pars, Grids* grids, Geometry* geo, PhaseCursor* scratch = nullptr);
  ~Solver_GK();
  
  void fieldSolve(MomentsG** G, Fields* fields, cudaStream_t stream = 0) override;
  // true when nbar lives in device memory (use_NCCL = true, no pinned host nbar / host MPI_Allreduce) and either on
  // one rank or with multi-rank NCCL graph capture enabled (StepGraph::multi_rank_enabled()): all device work including
  // ncclAllReduce / ncclBroadcast runs on `stream` with no host synchronization
  bool field_solve_capturable() const override;
  // Sets the field-solve factors (the denominators of quasineutrality and Ampere's law, and phiavgdenom) from
  // geo_->kperp2, on the legacy default stream: the constructor calls it, and ExB_GK::flow_shear_shift after every
  // rewrite of kperp2, so that the factors are those of the kperp2 the moments of fieldSolve use (FS-62).
  void set_kperp2_factors() final;
  // The factor arrays on the device, read-only (nullptr where a field or the zonal response is off)
  struct FieldFactors {
    const float *qneutFacPhi, *qneutFacBpar, *ampereParFac, *amperePerpFacPhi, *amperePerpFacBpar, *phiavgdenom;
  };
  FieldFactors field_factors() const {
    return {qneutFacPhi, qneutFacBpar, ampereParFac, amperePerpFacPhi, amperePerpFacBpar, phiavgdenom};
  }
  void svar(cuComplex* f, int N);
  void svar(float* f, int N);
  
  cuComplex * nbar ;
  // The NCCL reduction's staging buffer (device); allocated when use_NCCL and nprocs > 1, else nullptr (the host
  // MPI reduction of use_NCCL = false sums nbar in place).
  cuComplex * nbar_tmp ;
  cuComplex * jparbar ;
  cuComplex * jperpbar ;

private:

  void zero(cuComplex* f, cudaStream_t stream = 0);
  // bytes of one (ky, kx, z) factor array and of phiavgdenom (one per kx)
  struct FactorBytes { size_t mode, zonal; };
  FactorBytes factor_bytes() const;
  
  dim3 dG, dB, dg, db;
  std::size_t count;
  bool nbar_pinned_ = false;
  bool scratch_owned_ = false;

  float * phiavgdenom ;
  float * ampereParFac;
  float * qneutFacPhi;
  float * qneutFacBpar;
  float * amperePerpFacPhi;
  float * amperePerpFacBpar;
  cuComplex * tmp ;

  // local private copies
  Parameters * pars_  ;
  Grids      * grids_ ;
  Geometry   * geo_   ;

};

class Solver_KREHM : public Solver {
 public:
  Solver_KREHM(Parameters* pars, Grids* grids);
  ~Solver_KREHM();
  
  // on the legacy default stream: stream must be 0 (field_solve_capturable() is false)
  void fieldSolve(MomentsG** G, Fields* fields, cudaStream_t stream = 0) override;
  void set_equilibrium_current(MomentsG* G, Fields* fields) override;
  
  cuComplex * nbar ;

private:

  dim3 dG, dB, dg, db;
  size_t count;

  cuComplex * tmp ;
  cuComplex *moms, *density, *current;

  // local private copies
  Parameters * pars_  ;
  Grids      * grids_ ;
  Geometry   * geo_   ;
};
