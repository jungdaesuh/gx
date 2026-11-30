#include "timestepper.h"
// #include "get_error.h"

// ============= RK4 =============
RungeKutta4::RungeKutta4(Linear *linear, Nonlinear *nonlinear, Solver *solver,
			 Parameters *pars, Grids *grids, Forcing *forcing, ExB *exb, double dt_in) :
  linear_(linear), nonlinear_(nonlinear), solver_(solver), grids_(grids), pars_(pars),
  forcing_(forcing), exb_(exb), dt_max(pars->dt_max), dt_(dt_in),
  shared_gstar_(!pars->ExBshear),
  GStar(nullptr), GRhs(nullptr), G_q1(nullptr), G_q2(nullptr)
{
  GStar = (MomentsG**) malloc(sizeof(void*)*grids_->Nspecies);
  GRhs = (MomentsG**) malloc(sizeof(void*)*grids_->Nspecies);
  G_q1 = (MomentsG**) malloc(sizeof(void*)*grids_->Nspecies);
  G_q2 = (MomentsG**) malloc(sizeof(void*)*grids_->Nspecies);
  // Without ExBshear, stages 2-4 write and consume GStar[is] within a single species iteration (ordered across species
  // by the blocking streams: stream 0, Nonlinear_GK's G_stream/f_stream and GradParallelLinked's stream[c], each
  // created cudaStreamDefault in its constructor; see MomentsG::syncNCCL and the stream contract in grad_parallel.h; in
  // a captured step by the step's stream, from which Nonlinear_GK forks and joins G_stream/f_stream and
  // GradParallelLinked stream[c]), so all local species share GStar[0].
  // With ExBshear, stage 3 stores each species' derivative in GStar[is] so flow_shear_g_shift can shift every species before stage 4.
  MomentsG* shared_star = (shared_gstar_ && grids_->Nspecies > 0) ? new MomentsG(pars_, grids_) : nullptr;
  for(int is=0; is<grids_->Nspecies; is++) {
    int is_glob = is+grids->is_lo;
    GStar[is] = shared_gstar_ ? shared_star : new MomentsG (pars_, grids_, is_glob);
    GRhs[is] = new MomentsG (pars_, grids_, is_glob);
    G_q1[is] = new MomentsG (pars_, grids_, is_glob);
    G_q2[is] = new MomentsG (pars_, grids_, is_glob);
  }
  if( pars->fixed_dt )
	set_dt = false;
  if (set_dt && nonlinear_ != nullptr && nonlinear_->cfl_capturable()
      && step_parts_capturable(linear_, nonlinear_, solver_, forcing_, pars_, grids_))
    step_dt_ = std::make_unique<StepDt<Rk4Coefs>>(cfl_fac, pars_->cfl, pars_->dt_min, dt_max);
}

RungeKutta4::~RungeKutta4()
{
  if (shared_gstar_) {
    if (grids_->Nspecies > 0) delete GStar[0];
  }
  for(int is=0; is<grids_->Nspecies; is++) {
    if (!shared_gstar_ && GStar[is]) delete GStar[is];
    if (GRhs[is]) delete GRhs[is];
    if (G_q1[is]) delete G_q1[is];
    if (G_q2[is]) delete G_q2[is];
  }
  free(GStar);
  free(GRhs);
  free(G_q1);
  free(G_q2);
}

// ======== rk4  ==============

void RungeKutta4::set_timestep( Fields * f )
{
	linear_->get_max_frequency(omega_max);
	if (nonlinear_ != nullptr) nonlinear_->get_max_frequency(f, omega_max);
	dt_ = cfl_dt(omega_max, cfl_fac, pars_->cfl, pars_->dt_min, dt_max);
}

void RungeKutta4::partial(MomentsG** G, MomentsG** Gt, Fields *f, MomentsG** Rhs, MomentsG **Gnew, StageC c,
                          Derivative derivative, cudaStream_t stream)
{
  rk_arith::Scaled2 Rk4Coefs::* const add_c = c == StageC::half ? &Rk4Coefs::add_half : &Rk4Coefs::add_full;
  rk_arith::Scaled2 Rk4Coefs::* const rebuild_c = c == StageC::half ? &Rk4Coefs::rebuild_half
                                                                     : &Rk4Coefs::rebuild_full;
  const StepArg<rk_arith::Scaled2> add = coef(add_c);
  for(int is=0; is<grids_->Nspecies; is++) {
    // start sync first, so that we can overlap it with computation below
    Gt[is]->sync(false, -1, stream);

    // nonlinear term: Gnew = G + c*NL(Gt), Rhs scratch (Nonlinear::nlps_add). A linear run has no NL add: the base's
    // copy Gnew = G + c*0 through a zeroed Rhs is recomputed in registers by the update below (copy_of_G).
    MomentsG::StageX x = MomentsG::StageX::copy_of_G;
    if (nonlinear_ != nullptr) {
      nonlinear_->nlps_add(Gt[is], f, Rhs[is], add, G[is], Gnew[is], stream);
      x = MomentsG::StageX::self;
    }

    // compute and increment linear term; linear_->rhs overlaps ghost-free Phase 1 with syncStream before waiting
    Rhs[is]->set_zero(stream);
    linear_->rhs(Gt[is], f, Rhs[is], dt_arg(), stream);
    if (Gt[is]->sync_pending()) Gt[is]->wait_sync(stream);

    // Gnew += c*Rhs, and the stage derivative r = (Gnew - G)/c: into Rhs, or into GRhs (Derivative)
    switch (derivative) {
      case Derivative::store:
        Gnew[is]->add_scaled_rebuild(x, coefs(add_c, rebuild_c), Rhs[is], G[is], Rhs[is], stream);
        break;
      case Derivative::accumulate_first:
        Gnew[is]->add_scaled_rebuild_acc(x, coefs(add_c, rebuild_c, &Rk4Coefs::acc_first), Rhs[is], G[is], GRhs[is],
                                         stream);
        break;
      case Derivative::accumulate:
        Gnew[is]->add_scaled_rebuild_acc(x, coefs(add_c, rebuild_c, &Rk4Coefs::acc), Rhs[is], G[is], GRhs[is],
                                         stream);
        break;
    }
  }

  // compute new fields
  solver_->fieldSolve(Gnew, f, stream);
}

bool RungeKutta4::advance(double *t, MomentsG** G, Fields* f)
{
  // if we're changing the timestep on the host, set it now
  if( set_dt && !step_dt_ )
	  set_timestep( f );

  // dt_ now contains the new timestep, unless the step computes it on the device (then the key holds 0 for it: the
  // step takes no dt by value)
  if (step_capturable()) {
    // never refused: without ExB shear nothing in the step decides on the host
    step_graph_.configure_multi_rank(grids_->nprocs > 1, pars_->mpcom);
    step_graph_.run({step_dt_ ? 0. : dt_, G, f}, [&](cudaStream_t stream) { step(G, f, stream); });
  } else if (!step(G, f, 0)) {
    return false;
  }
  // with dt on the device: this step's, once its dt kernel has run (the step itself may still run)
  dt_ = host_dt();
  *t += dt_;
  return true;
}

bool RungeKutta4::step_capturable() const
{
  // the linear frequency set_timestep reads is host arithmetic on constants; the nonlinear one reads the CFL maxima
  // from the device on the host, unless step_dt_ folds them on the device
  return (nonlinear_ == nullptr || !set_dt || step_dt_)
         && step_parts_capturable(linear_, nonlinear_, solver_, forcing_, pars_, grids_);
}

bool RungeKutta4::step(MomentsG** G, Fields* f, cudaStream_t stream)
{
  // dt on the device (step_dt_): the CFL maxima of the fields, dt and the step's coefficients, in stream order before
  // stage 1, where set_timestep computed it on the host
  if (step_dt_) {
    double omega[3];
    linear_->get_max_frequency(omega);
    step_dt_->issue(omega, nonlinear_->reduce_cfl_maxima(f, stream), stream);
  }

  // This constitutes evaluating the RHS at t & g=G, storing into GRhs, and putting G + GRhs in G_q1
  partial(G, G,    f, GRhs,  G_q1, StageC::half, Derivative::store, stream);
  
  // update flow shear terms to t = t + dt_/2 if using ExB
  if (pars_->ExBshear) {
    if (!exb_->flow_shear_shift(f, dt_ * 0.5)) return false;
    for(int is=0; is<grids_->Nspecies; is++) {
      exb_->flow_shear_g_shift(G[is]);
      exb_->flow_shear_g_shift(GRhs[is]);
      exb_->flow_shear_g_shift(G_q1[is]);
    }
  }
  // end updates

  // This evaluates RHS at t + dt/2 & g=G_q1 and puts G+GStar in G_q2; the partial accumulation of the final update,
  // GRhs = dt/6 GRhs + dt/3 RHS, is done in the same pass (the stage derivative is not stored: GStar is scratch)
  partial(G, G_q1, f, GStar, G_q2, StageC::half, Derivative::accumulate_first, stream);

  // Second evaluation at t + dt/2, now at g = G_q2, and G + RHS back in G_q1. Without ExB GRhs += dt/3 RHS in the same
  // pass; with ExB the shift below sits between the two, so the derivative is stored in GStar and added after it.
  partial(G, G_q2, f, GStar, G_q1, StageC::full, pars_->ExBshear ? Derivative::store : Derivative::accumulate, stream);

  // Shift forwards to t = t + dt_
  if (pars_->ExBshear) {
    if (!exb_->flow_shear_shift(f, dt_ * 0.5)) return false;
    for(int is=0; is<grids_->Nspecies; is++) {
      exb_->flow_shear_g_shift(G[is]);
      exb_->flow_shear_g_shift(GRhs[is]);
      exb_->flow_shear_g_shift(GStar[is]);
      exb_->flow_shear_g_shift(G_q1[is]);
    }
  }

  // This update is just to improve readability
  for(int is=0; is<grids_->Nspecies; is++) {
    // start sync first, so that we can overlap it with computation below
    G_q1[is]->sync(false, -1, stream);

    if (pars_->ExBshear) GRhs[is]->add_scaled(coef(&Rk4Coefs::acc), GRhs[is], GStar[is]);
    
    // G += GRhs + dt/6*NL(G_q1); nlps writes every interior element of GStar. A linear run has no NL term: the base's
    // add through a zeroed GStar is done with the linear add below, in registers.
    if (nonlinear_ != nullptr) {
      nonlinear_->nlps(G_q1[is], f, GStar[is], stream);
      G[is]->add_scaled(coef(&Rk4Coefs::final_nl), G[is], GRhs[is], GStar[is], stream);
    }

    GStar[is]->set_zero(stream);
    linear_->rhs(G_q1[is], f, GStar[is], dt_arg(), stream);
    if (G_q1[is]->sync_pending()) G_q1[is]->wait_sync(stream);
    
    // a linear run's dt is on the host (step_dt_ needs a nonlinear term): values
    if (nonlinear_ != nullptr) {
      G[is]->add_scaled(coef(&Rk4Coefs::final_add), G[is], GStar[is], stream);
    } else {
      const Rk4Coefs k = Rk4Coefs::of(dt_);
      G[is]->add_scaled_final_through_zero(k.final_nl, GRhs[is], k.final_add, GStar[is], stream);
    }
    
    if (forcing_ != nullptr) forcing_->stir(G[is], host_dt());
  }
  
  solver_->fieldSolve(G, f, stream);
  return true;
}

