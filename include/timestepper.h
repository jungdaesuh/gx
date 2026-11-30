#pragma once

#include "moments.h"
#include "fields.h"
#include "grids.h"
#include "linear.h"
#include "nonlinear.h"
#include "solver.h"
#include "forcing.h"
#include "grad_parallel.h"
#include "exb.h"
#include "step_graph.h"
#include "step_dt.h"
#include <memory>

class Timestepper {
 public:
  virtual ~Timestepper() {};
  // One step; false when the step was refused before G or t changed (ExB shear per remap call of a kx cell or more,
  // ExB::flow_shear_shift). The fields may then hold a stage's values (rk4), so the caller must not write them.
  virtual bool advance(double* t, MomentsG** G, Fields* fields) = 0;
  virtual double get_dt() = 0;
};

// Whether a time step built from these parts can be recorded as a CUDA graph (StepGraph), apart from when the stepper
// computes dt: a CUDA build, no forcing (host random numbers), no ExB shear (a host refusal), one rank, and a linear
// operator, field solve and nonlinear term (when there is one) that keep their work on the stream they are given. HIP
// builds take the uncaptured step until a ROCm run shows a capture invalidated by a legacy-stream use, hipFFT under
// capture, and hipGraphExecDestroy of an executable graph still in flight (with KER-08 A5, M5-a(1) and S3-a(1)).
inline bool step_parts_capturable(const Linear* linear, const Nonlinear* nonlinear, const Solver* solver,
                                  const Forcing* forcing, const Parameters* pars, const Grids* grids)
{
#if defined(__HIPCC__)
  return false;
#else
  return forcing == nullptr && !pars->ExBshear
         && (grids->nprocs == 1 || (pars->use_NCCL && grids->mgpu_graph_enabled))
         && linear->rhs_capturable()
         && solver->field_solve_capturable() && (nonlinear == nullptr || nonlinear->nlps_capturable());
#endif
}

class RungeKutta3 : public Timestepper {
 public:
  RungeKutta3(Linear *linear, Nonlinear *nonlinear, Solver *solver,
	      Parameters *pars, Grids *grids, Forcing *forcing, ExB *exb, double dt_in);
  ~RungeKutta3();
  // One step. When step_capturable(), a step with the arrays G and fields (and with fixed dt the dt) of the previous
  // step runs as a CUDA graph, recorded once for them (StepGraph); otherwise, and for the first step with new ones, as
  // issued. With dt computed on the device (step_dt_), dt is read back once the step is issued (StepDt::host_dt).
  bool advance(double* t, MomentsG** G, Fields* fields);
  // The stage's end, after both terms (ts_rk3.cu): first, Gnew and the stage-1 derivative rebuilt into GRhs1 (the
  // stage's Rhs); second, Gnew; last, the step's final update of G (and forcing). In the base order a stage pass of its
  // own; with stage_end_in_nl(), the nonlinear term's last store. In stages 2 and 3 Rhs slots alias across species
  // (RhsScratch) and hold only the last species' linear part on exit; nothing reads Rhs after stages 2 and 3 (GRhs1
  // holds each species' derivative after stage 1).
  enum class Stage { first, second, last };
  // stream: where the whole stage goes (base order: nonlinear term, Rhs zero, linear rhs, stage pass; with
  // stage_end_in_nl(): Rhs zero, linear rhs, nonlinear term with the stage end); 0 unless step_capturable()
  void partial(MomentsG** G, MomentsG** Gt, Fields *f,
	       MomentsG** Rhs, MomentsG **Gnew, Stage stage, cudaStream_t stream = 0);
  double get_dt() {return dt_;};
  // how many times advance() has recorded the step as a CUDA graph (0: every step ran uncaptured)
  int step_captures() const { return step_graph_.captures(); }
  // B2e (gx-notes ab/B2E): whether each stage runs its linear term first and lets the nonlinear term's last store
  // finish the stage (Nonlinear::stage_end_fuser), with the bits of the base order: a nonlinear term that can
  // (FusedNL's path), one GPU, no ExB shear, no forcing; captured or not, fixed or adaptive dt. Latched at
  // construction so G_q2 is omitted (stage 2 updates G_q1 in place) and teardown matches even if pars_->ExBshear
  // changes. Elsewhere the stage runs the nonlinear term, the linear term, then the stage-end pass (ts_rk3.cu).
  bool stage_end_in_nl() const;
  // RK3's CFL factor: the host dt of a step without StepDt is cfl_dt(omega_max, cfl_fac, cfl, dt_min, dt_max)
  static constexpr double cfl_fac = 1.73;

 private:
  // The step's device work on stream (0: the legacy default stream); false when ExB shear refuses the step
  // (ExB::flow_shear_shift) before G changed
  bool step(MomentsG** G, Fields* f, cudaStream_t stream);
  // step_parts_capturable, and dt fixed (fixed_dt) or computed on the device (step_dt_). A dt the host computes is not:
  // RK3 computes it inside the step (stage 1, from CFL maxima read back to the host), after StepGraph's key is formed
  bool step_capturable() const;
  // the step's dt and coefficients as its operations take them (step_dt_arg, step_host_dt, step_coef, step_coefs)
  StepArg<double> dt_arg() const { return step_dt_arg(step_dt_.get(), dt_); }
  double host_dt() const { return step_host_dt(step_dt_.get(), dt_); }
  StepArg<rk_arith::Scaled2> coef(rk_arith::Scaled2 Rk3Coefs::*c) const { return step_coef(step_dt_.get(), dt_, c); }
  template <class... C>
  StepArgSet<rk_arith::Scaled2, sizeof...(C)> coefs(C... c) const { return step_coefs(step_dt_.get(), dt_, c...); }
  // dt_ from the CFL estimate of the fields f, on the host: once per step with adaptive dt and no StepDt; in stage 1,
  // or with ExB shear before the shear, so that the shear advances by the dt the step takes (FS-76)
  void set_timestep(Fields* f);

  const double dt_max;
  double dt_;
  double omega_max[3];
  const bool stage_end_in_nl_;

  Linear     * linear_    ;
  Nonlinear  * nonlinear_ ;
  Solver     * solver_    ;
  Parameters * pars_      ;
  Grids      * grids_     ;
  Forcing    * forcing_   ;
  ExB        * exb_       ;
  MomentsG  ** GRhs1      ;
  MomentsG  ** RhsScratch ; // Nspecies slots aliasing RhsScratch[0] (is_glob = -1): consumed per species inside partial
  MomentsG  ** G_q1       ;
  MomentsG  ** G_q2       ; // null when stage_end_in_nl_: stage 2 updates G_q1 in place
  // dt on the device, from the start of each step: adaptive dt (not fixed_dt) on parts that are capturable, with no
  // nonlinear term or one that reduces its CFL maxima on a stream (cfl_capturable), at construction; else null.
  // Declared before step_graph_, whose executable graph reads its memory and records its event: destroyed after it.
  std::unique_ptr<StepDt<Rk3Coefs>> step_dt_;
  StepGraph     step_graph_; // the recorded step (no CUDA resource until the first record)
};

class RungeKutta4 : public Timestepper {
 public:
  RungeKutta4(Linear *linear, Nonlinear *nonlinear, Solver *solver,
	      Parameters *pars, Grids *grids, Forcing *forcing, ExB *exb, double dt_in);
  ~RungeKutta4();
  // One step. When step_capturable(), a step with the arrays G and fields (and with dt on the host the dt) of the
  // previous step runs as a CUDA graph, recorded once for them (StepGraph); otherwise, and for the first step with new
  // ones, as issued. With dt computed on the device (step_dt_), dt is read back once the step is issued.
  bool advance(double* t, MomentsG** G, Fields* fields);
  // What partial does with the stage derivative r = (Gnew - G)/c (StageC): store it in Rhs, or accumulate it into GRhs
  // (GRhs = dt/6 GRhs + dt/3 r after stage 2, GRhs + dt/3 r after stage 3), where the base's add_scaled did that next
  enum class Derivative { store, accumulate_first, accumulate };
  // The stage's c = adt dt: dt/2 in stages 1 and 2, dt in stage 3
  enum class StageC { half, full };
  // stream: where the whole stage goes (nonlinear term, Rhs zero, linear rhs, stage pass, field solve); 0 unless
  // step_capturable()
  void partial(MomentsG** G, MomentsG** Gt, Fields *f,
	       MomentsG** Rhs, MomentsG **Gnew, StageC c, Derivative derivative, cudaStream_t stream = 0);
  double get_dt() {return dt_;};
  // how many times advance() has recorded the step as a CUDA graph (0: every step ran uncaptured)
  int step_captures() const { return step_graph_.captures(); }

  void set_timestep( Fields * );

 private:
  // The step's device work on stream (0: the legacy default stream), dt_ already set unless step_dt_ computes it;
  // false when ExB shear refuses the step (ExB::flow_shear_shift) before G changed
  bool step(MomentsG** G, Fields* f, cudaStream_t stream);
  // step_parts_capturable, and no CFL maxima read on the host (set_timestep): no nonlinear term, dt fixed, or dt
  // computed on the device (step_dt_)
  bool step_capturable() const;
  // the step's dt and coefficients as its operations take them (step_dt_arg, step_host_dt, step_coef, step_coefs)
  StepArg<double> dt_arg() const { return step_dt_arg(step_dt_.get(), dt_); }
  double host_dt() const { return step_host_dt(step_dt_.get(), dt_); }
  template <class T>
  StepArg<T> coef(T Rk4Coefs::*c) const { return step_coef(step_dt_.get(), dt_, c); }
  template <class... C>
  StepArgSet<rk_arith::Scaled2, sizeof...(C)> coefs(C... c) const { return step_coefs(step_dt_.get(), dt_, c...); }

  const double dt_max;
  double dt_;
  const double cfl_fac = 2.82;
  double omega_max[3];
  bool set_dt = true;
  const bool shared_gstar_; // true when !ExBshear: GStar[is] aliases GStar[0] (is_glob = -1)

  Linear     * linear_    ;
  Nonlinear  * nonlinear_ ;
  Solver     * solver_    ;
  Parameters * pars_      ;
  Grids      * grids_     ;
  Forcing    * forcing_   ;
  ExB        * exb_       ;
  MomentsG  ** GStar      ;
  MomentsG  ** GRhs       ;
  MomentsG  ** G_q1       ;
  MomentsG  ** G_q2       ;
  // dt on the device, from the start of each step: a nonlinear term with adaptive dt (set_dt) that reduces its CFL
  // maxima on a stream (cfl_capturable), on parts that are capturable, at construction; else null. Declared before
  // step_graph_, whose executable graph reads its memory and records its event: destroyed after it.
  std::unique_ptr<StepDt<Rk4Coefs>> step_dt_;
  StepGraph     step_graph_; // the recorded step (no CUDA resource until the first record)
};

class Ketcheson10 : public Timestepper {
 public:
  Ketcheson10(Linear *linear, Nonlinear *nonlinear, Solver *solver,
	      Parameters *pars, Grids *grids, Forcing *forcing, ExB *exb, double dt_in);
  ~Ketcheson10();
  bool advance(double* t, MomentsG** G, Fields* fields);
  double get_dt() {return dt_;};

 private:
  void EulerStep(MomentsG** G_q1, MomentsG** GRhs, MomentsG* Gtmp, Fields* f,  bool setdt);
  // dt_ from the CFL estimate of the fields f, on the host: once per step with adaptive dt, in the first Euler step,
  // or with ExB shear before the shear, so that the shear advances by the dt the step takes (FS-76)
  void set_timestep(Fields* f);
  const double dt_max;
  double dt_;
  double omega_max[3];

  Linear       * linear_    ;
  Nonlinear    * nonlinear_ ;
  Solver       * solver_    ;
  Parameters   * pars_      ;
  Grids        * grids_     ;
  GradParallel * grad_par   ;
  Forcing      * forcing_   ;
  ExB          * exb_       ;
  MomentsG    ** G_q1       ;
  MomentsG    ** G_q2       ;
  MomentsG     * Gtmp       ;
};

class SSPx2 : public Timestepper {
 public:
  SSPx2(Linear *linear, Nonlinear *nonlinear, Solver *solver,
	Parameters *pars, Grids *grids, Forcing *forcing, ExB *exb, double dt_in);
  ~SSPx2();
  bool advance(double* t, MomentsG** G, Fields* fields);
  double get_dt() {return dt_;};

 private:
  void EulerStep(MomentsG** G1, MomentsG** G0, MomentsG* GRhs, Fields* f, bool setdt);
  // dt_ from the CFL estimate of the fields f, on the host: once per step with adaptive dt, in the first Euler step,
  // or with ExB shear before the shear, so that the shear advances by the dt the step takes (FS-76)
  void set_timestep(Fields* f);
  const double dt_max;
  double dt_;
  double omega_max[3];
  const double adt = 1./sqrt(2.);
  const double cfl_fac = 1.0;

  Linear     * linear_    ;
  Nonlinear  * nonlinear_ ;
  Solver     * solver_    ;
  Parameters * pars_      ;
  Grids      * grids_     ;
  Forcing    * forcing_   ;
  ExB        * exb_       ;
  MomentsG  ** G1         ;
  MomentsG  ** G2         ;
  MomentsG   * GRhs       ;
};

class SSPx3 : public Timestepper {
 public:
  SSPx3(Linear *linear, Nonlinear *nonlinear, Solver *solver,
	Parameters *pars, Grids *grids, Forcing *forcing, ExB *exb, double dt_in);
  ~SSPx3();
  bool advance(double* t, MomentsG** G, Fields* fields);
  double get_dt() {return dt_;};

 private:
  void EulerStep(MomentsG** G1, MomentsG** G0, MomentsG* GRhs, Fields* f, bool setdt);
  // dt_ from the CFL estimate of the fields f, on the host: once per step with adaptive dt, in the first Euler step,
  // or with ExB shear before the shear, so that the shear advances by the dt the step takes (FS-76)
  void set_timestep(Fields* f);

  const double dt_max;
  double omega_max[3];
  const double adt = pow(1./6., 1./3.);
  const double wgtfac = sqrt(9. - 2.* pow(6.,2./3.));
  const double w1 = 0.5 * (wgtfac - 1.);
  const double w2 = 0.5 * (pow(6.,2./3.) - 1 - wgtfac);
  const double w3 = 1./adt - 1. - w2*(w1+1.);
  const double cfl_fac = 1.73;
 
  Linear       * linear_    ;
  Nonlinear    * nonlinear_ ;
  Solver       * solver_    ;
  Parameters   * pars_      ;
  Grids        * grids_     ;
  Forcing      * forcing_   ;
  ExB          * exb_       ;
  GradParallel * grad_par   ;
  MomentsG    ** G1         ;
  MomentsG    ** G2         ;
  MomentsG    ** G3         ;
  MomentsG    *  GRhs       ;
  double dt_;
};

