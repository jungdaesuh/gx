#include "timestepper.h"
// #include "get_error.h"

// ============= RK3 =============
// Heun's method
RungeKutta3::RungeKutta3(Linear *linear, Nonlinear *nonlinear, Solver *solver,
			 Parameters *pars, Grids *grids, Forcing *forcing, ExB *exb, double dt_in) :
  dt_max(pars->dt_max), dt_(dt_in),
  stage_end_in_nl_(nonlinear != nullptr && nonlinear->stage_end_fuser() != nullptr
                   && grids->nprocs == 1 && !pars->ExBshear && forcing == nullptr),
  linear_(linear), nonlinear_(nonlinear), solver_(solver), pars_(pars), grids_(grids),
  forcing_(forcing), exb_(exb),
  GRhs1(nullptr), RhsScratch(nullptr), G_q1(nullptr), G_q2(nullptr)
{
  GRhs1 = (MomentsG**) malloc(sizeof(void*)*grids_->Nspecies);
  RhsScratch = (MomentsG**) malloc(sizeof(void*)*grids_->Nspecies);
  G_q1  = (MomentsG**) malloc(sizeof(void*)*grids_->Nspecies);
  // With stage_end_in_nl_, stage 2 consumes G_q1 in linear_->rhs and FusedNL's inverse/carry before kx_forward stores
  // the stage-2 state, so G_q1 is updated in place and G_q2 is not allocated.
  if (!stage_end_in_nl_) G_q2 = (MomentsG**) malloc(sizeof(void*)*grids_->Nspecies);
  // Stages 2 and 3 write and consume RhsScratch[is] within a single species iteration of partial without reading
  // species metadata on RhsScratch, and every writer stream (stream 0, Nonlinear_GK's G_stream/f_stream and
  // GradParallelLinked's stream[c], each created cudaStreamDefault in its constructor) is blocking (MomentsG::syncNCCL;
  // the stream contract in grad_parallel.h; in a captured step the step's stream, from which Nonlinear_GK forks and
  // joins G_stream/f_stream and GradParallelLinked stream[c]), so all local species share one unassociated MomentsG
  // buffer (as SSPx2/SSPx3/Ketcheson10 do).
  MomentsG* shared_scratch = grids_->Nspecies > 0 ? new MomentsG(pars_, grids_) : nullptr;
  for(int is=0; is<grids_->Nspecies; is++) {
    int is_glob = is+grids->is_lo;
    GRhs1[is] = new MomentsG (pars_, grids_, is_glob);
    RhsScratch[is] = shared_scratch;
    G_q1[is]  = new MomentsG (pars_, grids_, is_glob);
    if (!stage_end_in_nl_) G_q2[is] = new MomentsG (pars_, grids_, is_glob);
  }
  if (!pars_->fixed_dt && step_parts_capturable(linear_, nonlinear_, solver_, forcing_, pars_, grids_)
      && (nonlinear_ == nullptr || nonlinear_->cfl_capturable()))
    step_dt_ = std::make_unique<StepDt<Rk3Coefs>>(cfl_fac, pars_->cfl, pars_->dt_min, dt_max);
}

RungeKutta3::~RungeKutta3()
{
  if (grids_->Nspecies > 0) delete RhsScratch[0];
  for(int is=0; is<grids_->Nspecies; is++) {
    if (GRhs1[is]) delete GRhs1[is];
    if (G_q1[is]) delete G_q1[is];
    if (G_q2 && G_q2[is]) delete G_q2[is];
  }
  free(GRhs1);
  free(RhsScratch);
  free(G_q1);
  free(G_q2);
}

// ======== rk3  ==============

// partial(G, Gt, f, Rhs, Gnew, stage), c = adt*dt (Rk3Coefs: adt = 1/3, 2/3, 3/4 in stages first, second, last):
// Gnew = G + c*Nonlin(Gt) (Gnew = G + c*0 through a zeroed Rhs in a linear run)
// Rhs = 0
// Rhs = Lin(Gt)
// then by stage, each in one pass:
//   first:  Gnew = Gnew + c*Rhs; GRhs1 = (Gnew - G)/c, the stage-1 derivative the final update reads. Requires
//           Rhs == GRhs1 (the derivative overwrites the linear term in place)
//   second: Gnew = Gnew + c*Rhs
//   last:   G = (Gnew + c*Rhs) + dt/4*GRhs1, the step's final update, which reads GRhs1; Gnew + c*Rhs is not stored
//           (Gnew keeps G + c*NL; stage 1 of the next step writes every interior element of it before any read), then
//           forcing_->stir(G, host_dt())
// With stage_end_in_nl() (B2e) the order is Rhs = 0, Rhs = Lin(Gt), then the nonlinear term, whose store computes the
// stage end above from G + c*Nonlin(Gt) in a register: the same values in every array but the stage-3 Gnew, which B2e
// does not touch (stage 2 updates G_q1 in place with Gt == Gnew, since linear_->rhs and FusedNL consume G_q1 before
// kx_forward writes it; stage 3 reads G_q1 and writes G directly).
// can have G == Gt; with stage_end_in_nl() can also have Gt == Gnew in Stage::second (and Gnew unused in Stage::last);
// Rhs is GRhs1 in Stage::first; in Stages second and last Rhs slots alias across species (RhsScratch) and hold only
// the last species' linear part on exit; otherwise all other arguments must be unique
void RungeKutta3::partial(MomentsG** G, MomentsG** Gt, Fields *f, MomentsG** Rhs, MomentsG **Gnew, Stage stage,
                          cudaStream_t stream)
{
  for(int is=0; is<grids_->Nspecies; is++) {
    // start sync first, so that we can overlap it with computation below
    Gt[is]->sync(false, -1, stream);

    // compute timestep (if necessary): on the host here, unless the step computed it on the device (step_dt_) or, with
    // ExB shear, before the shear (step)
    if (stage == Stage::first && is==0 && !pars_->fixed_dt && !step_dt_ && !pars_->ExBshear) { // dt will be computed same for all species, so just do first time through species loop
      set_timestep(f);
    }
    rk_arith::Scaled2 Rk3Coefs::* const add_c = stage == Stage::first  ? &Rk3Coefs::add1
                                               : stage == Stage::second ? &Rk3Coefs::add2 : &Rk3Coefs::add3;

    // B2e (stage_end_in_nl): the linear term into the zeroed Rhs after the ghost exchange, then the nonlinear term,
    // whose store finishes the stage: the stage-end calls of the switch below with the same coefficients, operands
    // and outputs, on Gnew = G + c*NL(Gt) held in a register (Stage::second's k is not read)
    if (stage_end_in_nl()) {
      using Kind = FusedNL::StageEnd::Kind;
      Rhs[is]->set_zero(stream);
      Gt[is]->wait_sync();
      linear_->rhs(Gt[is], f, Rhs[is], dt_arg(), stream);
      const FusedNL::StageEnd end =
        stage == Stage::first  ? FusedNL::StageEnd{Kind::rebuild, Rhs[is]->G(), Gnew[is]->G(), GRhs1[is]->G(), nullptr}
        : stage == Stage::second ? FusedNL::StageEnd{Kind::add, Rhs[is]->G(), Gnew[is]->G(), nullptr, nullptr}
                                 : FusedNL::StageEnd{Kind::final, Rhs[is]->G(), G[is]->G(), nullptr, GRhs1[is]->G()};
      rk_arith::Scaled2 Rk3Coefs::* const k_c = stage == Stage::first ? &Rk3Coefs::rebuild1
                                              : stage == Stage::last  ? &Rk3Coefs::fin : add_c;
      nonlinear_->stage_end_fuser()->nlps_stage_end(Gt[is], f, coefs(add_c, k_c), G[is], end, stream);
      continue;
    }

    const StepArg<rk_arith::Scaled2> add = coef(add_c);

    // Gnew = G + c*NL(Gt), Rhs scratch (Nonlinear::nlps_add); only the linear run zeroes Rhs and adds it
    if (nonlinear_ != nullptr) {
      nonlinear_->nlps_add(Gt[is], f, Rhs[is], add, G[is], Gnew[is], stream);
    } else {
      Rhs[is]->set_zero(stream);
      Gnew[is]->add_scaled(add, G[is], Rhs[is], stream);
    }

    // compute and increment linear term; linear_->rhs overlaps ghost-free Phase 1 with syncStream before waiting
    Rhs[is]->set_zero(stream);
    linear_->rhs(Gt[is], f, Rhs[is], dt_arg(), stream);
    if (Gt[is]->sync_pending()) Gt[is]->wait_sync(stream);
    switch (stage) {
      case Stage::first:
        Gnew[is]->add_scaled_rebuild(MomentsG::StageX::self, coefs(add_c, &Rk3Coefs::rebuild1), Rhs[is], G[is],
                                     GRhs1[is], stream);
        break;
      case Stage::second:
        Gnew[is]->add_scaled(add, Gnew[is], Rhs[is], stream);
        break;
      case Stage::last:
        G[is]->add_scaled_final(coefs(add_c, &Rk3Coefs::fin), Gnew[is], Rhs[is], GRhs1[is], stream);
        if (forcing_ != nullptr) forcing_->stir(G[is], host_dt());
        break;
    }
  }
}

bool RungeKutta3::advance(double *t, MomentsG** G, Fields* f)
{
  if (step_capturable()) {
    // never refused: without ExB shear nothing in the step decides on the host. With dt on the device the step takes
    // no dt by value: the key holds 0 for it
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

bool RungeKutta3::step_capturable() const
{
  return (pars_->fixed_dt || step_dt_) && step_parts_capturable(linear_, nonlinear_, solver_, forcing_, pars_, grids_);
}

bool RungeKutta3::stage_end_in_nl() const
{
  return stage_end_in_nl_;
}

void RungeKutta3::set_timestep(Fields* f)
{
  linear_->get_max_frequency(omega_max);
  if (nonlinear_ != nullptr) nonlinear_->get_max_frequency(f, omega_max);
  dt_ = cfl_dt(omega_max, cfl_fac, pars_->cfl, pars_->dt_min, dt_max);
}

bool RungeKutta3::step(MomentsG** G, Fields* f, cudaStream_t stream)
{
  // update flow shear terms if using ExB: by this step's dt, so set it first (FS-76; the CFL estimate reads the fields
  // of the step's start, before the shear remaps them). A step with ExB shear never has StepDt (step_parts_capturable)
  if (pars_->ExBshear) {
    if (!pars_->fixed_dt) set_timestep(f);
    if (!exb_->flow_shear_shift(f, dt_)) return false;
    // Only G carries state into the step. Before G_q1 and G_q2 are read, the stage updates write every
    // interior element, which covers everything a shift writes (g_shift touches interior elements only);
    // their ghost planes are refreshed by sync(), never by the shift. So they are not shifted. Results are
    // bitwise unchanged except on Hermite-parallel ExB runs, which the pre-existing ghost-exchange race
    // (audit E2) leaves unreproducible.
    for(int is=0; is<grids_->Nspecies; is++) {
      exb_->flow_shear_g_shift(G[is]);
    }
  }
  // end updates

  // dt on the device (adaptive dt, step_dt_): the CFL maxima of the fields, dt and the step's coefficients, in stream
  // order before stage 1, which the host computed in stage 1 (species 0, after its ghost exchange started; on one rank,
  // the only one step_dt_ is built for, that exchange enqueues nothing)
  if (step_dt_) {
    double omega[3];
    linear_->get_max_frequency(omega);
    step_dt_->issue(omega, nonlinear_ != nullptr ? nonlinear_->reduce_cfl_maxima(f, stream) : CflMaxima{}, stream);
  }

  // GRhs1 = RHS(G), G_q1 = G + dt/3*GRhs1. The final update reads the stage-1 derivative, so only stage 1 rebuilds it;
  // the stage-2 and stage-3 derivatives are consumed inside partial and never read again.
  partial(G, G, f, GRhs1, G_q1, Stage::first, stream);
  solver_->fieldSolve(G_q1, f, stream);

  // Stage 2: G_stage2 = G + 2*dt/3*RHS(G_q1), RhsScratch is per-partial scratch. With stage_end_in_nl_, stage 2
  // updates G_q1 in place (G_q2 is not allocated); otherwise it writes separate G_q2.
  MomentsG** const stage2 = stage_end_in_nl_ ? G_q1 : G_q2;
  partial(G, G_q1, f, RhsScratch, stage2, Stage::second, stream);
  solver_->fieldSolve(stage2, f, stream);

  // G = (G + 3*dt/4*RHS(stage2)) + dt/4*GRhs1, RhsScratch is per-partial scratch
  partial(G, stage2, f, RhsScratch, G_q1, Stage::last, stream);

  solver_->fieldSolve(G, f, stream);
  return true;
}

