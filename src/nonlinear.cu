#include "nonlinear.h"
#include "step_graph.h"
#include "get_error.h"
#include "element_count.h"
#include "kernel_limits_stop.h"
#include <cstdlib>
#define GBK <<< dGk, dBk >>>
#define GBX <<< dGx, dBx >>>
#define GBX_single <<< dGx_single, dBx_single >>>

namespace {
struct NonlinearScratchSpec {
  bool fused = false;
  FusedNL::Geometry fused_geom{};
  int g_batch = 0, j_batch = 0;
  size_t grad_perp_g_elems = 0;
  size_t grad_perp_j0_elems = 0;
  size_t real_g = 0;
  size_t real_j = 0;
  bool need_apar_nlps = false;
  size_t spec_j = 0;
  size_t grad_perp_f_elems = 0;
  size_t real_f = 0;
  bool need_dchi = false;
};

NonlinearScratchSpec nonlinear_scratch_spec(const Parameters* pars, const Grids* grids)
try {
  grid_laguerre_table_elements(grids->Nl, grids->Nj);
  NonlinearScratchSpec s;
  s.fused_geom = FusedNL::geometry(pars, grids);
  s.fused = FusedNL::supported(s.fused_geom);
  if (!s.fused) {
    s.g_batch = grid_fft_batch(grids->Nz, grids->Nl, grids->Nm);
    s.j_batch = grid_fft_batch(grids->Nz, grids->Nj);
    stop_on_kernel_limits(grad_perp_plan_violations(grids->Nx, grids->Ny, s.g_batch), pars->iproc, pars->mpcom);
    stop_on_kernel_limits(grad_perp_plan_violations(grids->Nx, grids->Ny, s.j_batch), pars->iproc, pars->mpcom);
    s.grad_perp_g_elems = element_count(grids->NxNycNz, grids->Nl, grids->Nm);
    s.grad_perp_j0_elems = element_count(grids->NxNycNz, grids->Nj);
    s.real_g = element_count(grids->NxNyNz, grids->Nl, grids->Nm);
    s.real_j = element_count(grids->NxNyNz, grids->Nj);
  }
  s.need_apar_nlps = pars->fapar > 0.;
  s.spec_j = element_count(grids->NakyNakxNz, grids->Nj);
  grid_size_bytes(sizeof(cuComplex), s.spec_j, "J0 spectral buffer");
  s.grad_perp_f_elems = element_count(grids->NxNycNz);
  s.real_f = element_count(grids->NxNyNz);
  s.need_dchi = (pars->fapar > 0. || pars->fbpar > 0.);
  return s;
} catch (const GridSizeError& error) {
  fprintf(stderr, "ERROR (rank %d): %s\n", pars->iproc, error.what());
  fflush(stderr);
  MPI_Abort(pars->mpcom, 1);
  std::abort();
}
} // namespace

//===========================================
// Nonlinear_GK
// object for handling non-linear terms in GK
//===========================================
void Nonlinear_GK::reserve_scratch(const Parameters* pars, const Grids* grids, ScratchArena* arena)
{
  if (arena == nullptr || grids->Nl < 2) return;
  const NonlinearScratchSpec spec = nonlinear_scratch_spec(pars, grids);
  PhaseCursor& nlps = arena->cursor(ScratchPhase::nlps);
  PhaseCursor& cfl_write = arena->cursor(ScratchPhase::cfl_write);

  if (spec.fused) {
    FusedNL::reserve_scratch(spec.fused_geom, nlps);
  } else {
    GradPerp::reserve_scratch(spec.grad_perp_g_elems, nlps);
    GradPerp::reserve_scratch(spec.grad_perp_j0_elems, nlps);
    nlps.reserve<float>(spec.real_g);
    nlps.reserve<float>(spec.real_g);
    nlps.reserve<float>(spec.real_j);
    nlps.reserve<float>(spec.real_j);
    if (spec.need_apar_nlps) {
      nlps.reserve<float>(spec.real_j);
      nlps.reserve<float>(spec.real_j);
    }
  }
  nlps.reserve<cuComplex>(spec.spec_j);
  if (spec.need_apar_nlps) nlps.reserve<cuComplex>(spec.spec_j);

  GradPerp::reserve_scratch(spec.grad_perp_f_elems, cfl_write);
  cfl_write.reserve<float>(spec.real_f);
  if (spec.need_dchi) cfl_write.reserve<float>(spec.real_f);
}

Nonlinear_GK::Nonlinear_GK(Parameters* pars, Grids* grids, Geometry* geo, ScratchArena* arena) :
  pars_(pars), grids_(grids), geo_(geo),
  red(nullptr), laguerre(nullptr), fused(nullptr), scratch_owned_(arena != nullptr)
{

  NL_apar      = nullptr;  dG         = nullptr;  dG_dy       = nullptr;  val1        = nullptr;
  Gy         = nullptr;  dJ0phi_dx  = nullptr;  dJ0phi_dy   = nullptr;  dJ0apar_dx = nullptr;
  dJ0apar_dy = nullptr;  dphi       = nullptr;  dchi = nullptr;
  J0phi      = nullptr;  J0apar     = nullptr;  dphi_dy     = nullptr;

  grad_perp_f = nullptr;
  grad_perp_G = nullptr;
  grad_perp_J0f = nullptr;

  const NonlinearScratchSpec spec = nonlinear_scratch_spec(pars_, grids_);

  if (grids_ -> Nl < 2) {
    printf("\n");
    printf("Cannot do a nonlinear run with nlaguerre < 2\n");
    printf("\n");
    exit(1);
  }
  checkCuda(cudaStreamCreateWithFlags(&G_stream, cudaStreamDefault));
  checkCuda(cudaStreamCreateWithFlags(&f_stream, cudaStreamDefault));
  checkCuda(cudaEventCreateWithFlags(&grad_perp_f_finished, cudaEventDisableTiming));
  checkCuda(cudaEventCreateWithFlags(&caller_ready_, cudaEventDisableTiming));
  checkCuda(cudaEventCreateWithFlags(&stream_done_, cudaEventDisableTiming));

  laguerre = new LaguerreTransform(grids_, grids_->Nm, G_stream);
  setdev_laguerre_bracket(laguerre->get_toGrid(), laguerre->get_toSpectral(), grids_->Nl, grids_->Nj);

  PhaseCursor* nlps_scratch = arena != nullptr ? &arena->cursor(ScratchPhase::nlps) : nullptr;
  PhaseCursor* cfl_scratch = arena != nullptr ? &arena->cursor(ScratchPhase::cfl_write) : nullptr;

  // the fused path (nl_fused.h) where it supports the grid; otherwise today's real-space gradients and their buffers
  if (spec.fused) {
    fused = new FusedNL(spec.fused_geom, G_stream, f_stream, pars_->iproc, pars_->mpcom, nlps_scratch);
  } else {
    nBatch = spec.g_batch;
    grad_perp_G = new GradPerp(pars_, grids_, nBatch, spec.grad_perp_g_elems, G_stream, nlps_scratch);

    nBatch = spec.j_batch;
    grad_perp_J0f = new GradPerp(pars_, grids_, nBatch, spec.grad_perp_j0_elems, f_stream, nlps_scratch);

    dG = alloc_scratch_or_device<float>(nlps_scratch, spec.real_g, true);
    dG_dy = alloc_scratch_or_device<float>(nlps_scratch, spec.real_g, true);
    dJ0phi_dx = alloc_scratch_or_device<float>(nlps_scratch, spec.real_j, true);
    dJ0phi_dy = alloc_scratch_or_device<float>(nlps_scratch, spec.real_j, true);
    if (spec.need_apar_nlps) {
      dJ0apar_dx = alloc_scratch_or_device<float>(nlps_scratch, spec.real_j, true);
      dJ0apar_dy = alloc_scratch_or_device<float>(nlps_scratch, spec.real_j, true);
    }
  }

  nBatch = grids_->Nz;
  grad_perp_f = new GradPerp(pars_, grids_, nBatch, spec.grad_perp_f_elems, 0, cfl_scratch);
  checkCuda(cudaDeviceSynchronize());

  J0phi = alloc_scratch_or_device<cuComplex>(nlps_scratch, spec.spec_j, true);
  if (spec.need_apar_nlps) {
    J0apar = alloc_scratch_or_device<cuComplex>(nlps_scratch, spec.spec_j, true);
    // the fallback's flutter needs {G, J0 Apar} in spectral space; the fused path forms the flutter in real space
    if (!fused) NL_apar = new MomentsG(pars_, grids_);
  }

  dphi = alloc_scratch_or_device<float>(cfl_scratch, spec.real_f, true);
  if (spec.need_dchi) {
    dchi = alloc_scratch_or_device<float>(cfl_scratch, spec.real_f, true);
  }

  checkCuda(cudaMalloc(&val1,  sizeof(float)));
  checkCuda(cudaMemset(val1, 0, sizeof(float)));

  fXY = dphi; // this is just a pointer for use in diagnostics

  int nlag = grids_->Nj;

  // dGx.x: one thread per real-space point (point_launch_blocks, element_count.h)
  int nbx = kPointThreads;  int ngx = static_cast<int>(point_launch_blocks(grids_->NxNyNz));
  int nby = 1;  int ngy = 1;
  int nbz = 1;  int ngz = 1;

  dBx = dim3(nbx, nby, nbz);
  dGx = dim3(ngx, ngy, ngz);

  int nxkyz = grids_->NakyNakxNz;
  
  nbx = 256;      ngx = 1 + (nxkyz-1)/nbx;
  nby = 1;       ngy = 1 + (nlag-1)/nby;

  dBk = dim3(nbx, nby, 1);
  dGk = dim3(ngx, ngy, 1);
  check_launch_grid(dGx, "Nonlinear_GK dGx (nonlinear.cu): abs, add_scaled_singlemom_kernel", pars_->iproc, pars_->mpcom);
  check_launch_grid(dGk, "Nonlinear_GK dGk (nonlinear.cu): J0fToGrid, J0phiAndBparToGrid, nl_flutter", pars_->iproc, pars_->mpcom);


  red_d_temp_storage = nullptr;
  red_temp_storage_bytes = 0;
  checkCuda(cub::DeviceReduce::Max(red_d_temp_storage, red_temp_storage_bytes,
                                   dphi, val1, grids_->NxNyNz));
  checkCuda(cudaMalloc(&red_d_temp_storage, red_temp_storage_bytes));
  checkCuda(cudaDeviceSynchronize());
}

Nonlinear_GK::~Nonlinear_GK() 
{
  if ( fused           ) delete fused;
  if ( grad_perp_G     ) delete grad_perp_G;
  if ( red             ) delete red;
  if ( laguerre        ) delete laguerre;
  if ( grad_perp_J0f ) delete grad_perp_J0f;
  if ( grad_perp_f   ) delete grad_perp_f;

  if ( NL_apar       ) delete  NL_apar;
  free_if_unowned(dG, scratch_owned_);
  free_if_unowned(dG_dy, scratch_owned_);
  free_if_unowned(dJ0phi_dx, scratch_owned_);
  free_if_unowned(dJ0phi_dy, scratch_owned_);
  free_if_unowned(dJ0apar_dx, scratch_owned_);
  free_if_unowned(dJ0apar_dy, scratch_owned_);
  free_if_unowned(dphi, scratch_owned_);
  free_if_unowned(dchi, scratch_owned_);
  free_if_unowned(J0phi, scratch_owned_);
  free_if_unowned(J0apar, scratch_owned_);
  if ( val1        ) cudaFree ( val1        );
  if ( Gy          ) cudaFree ( Gy          );
  if ( red_d_temp_storage ) cudaFree (red_d_temp_storage);
  cudaEventDestroy(grad_perp_f_finished);
  cudaEventDestroy(caller_ready_);
  cudaEventDestroy(stream_done_);
  cudaStreamDestroy(f_stream);
  cudaStreamDestroy(G_stream);
}

void Nonlinear_GK::qvar (cuComplex* G, int N)
{
  cuComplex* G_h;
  int Nk = grids_->Naky*grids_->Nakx;
  G_h = (cuComplex*) malloc (sizeof(cuComplex)*N);
  for (int i=0; i<N; i++) {G_h[i].x = 0.; G_h[i].y = 0.;}
  CP_TO_CPU (G_h, G, N*sizeof(cuComplex));

  printf("\n");
  for (int i=0; i<N; i++) printf("var(%d,%d) = (%e, %e) \n", i%Nk, i/Nk, G_h[i].x, G_h[i].y);
  printf("\n");

  free (G_h);
}

void Nonlinear_GK::qvar (float* G, int N)
{
  float* G_h;
  int N_ = grids_->Ny*grids_->Nx*grids_->Nz;
  G_h = (float*) malloc (sizeof(float)*N);
  for (int i=0; i<N; i++) {G_h[i] = 0.;}
  CP_TO_CPU (G_h, G, N*sizeof(float));

  printf("\n");
  for (int i=0; i<N; i++) printf("var(%d,%d) = %e \n", i%N_, i/N_, G_h[i]);
  printf("\n");

  free (G_h);
}

void Nonlinear_GK::nlps(MomentsG* G, Fields* f, MomentsG* G_res, cudaStream_t stream)
{
  terms(G, f, G_res, [&](FusedNL& nl) { nl.to_spectral(G_res->G(), R2CStore::onto_zero); }, stream);
}

void Nonlinear_GK::nlps_add(MomentsG* G, Fields* f, MomentsG* G_res, StepArg<rk_arith::Scaled2> add, MomentsG* G0,
                            MomentsG* Gnew, cudaStream_t stream)
{
  if (!fused) {
    Nonlinear::nlps_add(G, f, G_res, add, G0, Gnew, stream);
    return;
  }
  terms(G, f, G_res, [&](FusedNL& nl) { nl.to_spectral_add(G0->G(), add, Gnew->G()); }, stream);
}

void Nonlinear_GK::nlps_stage_end(MomentsG* G, Fields* f, const StepArgSet<rk_arith::Scaled2, 2>& add_k, MomentsG* G0,
                                  const FusedNL::StageEnd& end, cudaStream_t stream)
{
  terms(G, f, nullptr, [&](FusedNL& nl) { nl.to_spectral_stage_end(G0->G(), add_k, end); }, stream);
}

bool Nonlinear_GK::nlps_capturable() const
{
  if (grids_->nprocs_m > 1 && !(pars_->use_NCCL && grids_->mgpu_graph_enabled)) return false;
  return fused || (!pars_->nonTwist && !pars_->ExBshear_phase && !pars_->use_fft_callbacks);
}

void Nonlinear_GK::fork_streams(cudaStream_t stream)
{
  if (stream == 0) return;
  checkCuda(cudaEventRecord(caller_ready_, stream));
  checkCuda(cudaStreamWaitEvent(G_stream, caller_ready_, 0));
  checkCuda(cudaStreamWaitEvent(f_stream, caller_ready_, 0));
}

void Nonlinear_GK::join_streams(cudaStream_t stream)
{
  if (stream == 0) return;
  for (cudaStream_t s : {G_stream, f_stream}) {
    checkCuda(cudaEventRecord(stream_done_, s));
    checkCuda(cudaStreamWaitEvent(stream, stream_done_, 0));
  }
}

template <class FusedStore>
void Nonlinear_GK::terms(MomentsG* G, Fields* f, MomentsG* G_res, FusedStore&& fused_store, cudaStream_t stream)
{
  // BD  J0fToGrid does not use a Laguerre transform. Implications?
  // BD  If we use alternate forms for <J0> then that would need to be reflected here

  // every launch below is on G_stream or f_stream: forked from stream before the first, joined back after the last
  fork_streams(stream);

  float rho2s = G->species->rho2;
  float vts   = G->species->vt;
  float tz    = G->species->tz;
  const size_t j0_bytes = sizeof(cuComplex) * element_count(grids_->NakyNakxNz, grids_->Nj);

  if (pars_->fapar > 0.) {
    // J0fToGrid skips (0, 0) via unmasked(idx, idy); zero (0, 0) when J0apar shares scratch_arena.
    if (scratch_owned_) checkCuda(cudaMemsetAsync(J0apar, 0, j0_bytes, f_stream));
    // compute J0 Apar on mu grid
    J0fToGrid <<< dGk, dBk, 0, f_stream >>>  (J0apar, f->apar, geo_->kperp2, laguerre->get_roots(), rho2s, pars_->fapar);
  }
  
  // Note that when parallelizing over m, Nm = Nm/nprocs_m < total Nm
  // so that if the input Nm = 16 but each node has four Hermites (for example),
  // then here Nm = 4.
  // On the other hand, there are ghost cells required when fapar = 1. (finite A_parallel) 
  
  if (scratch_owned_) checkCuda(cudaMemsetAsync(J0phi, 0, j0_bytes, f_stream));
  if(pars_->fbpar > 0.0) {
    J0phiAndBparToGrid <<< dGk, dBk, 0, f_stream >>> (J0phi, f->phi, f->bpar, geo_->kperp2, laguerre->get_roots(), rho2s, tz, pars_->fphi, pars_->fbpar);
  } else {
    J0fToGrid <<< dGk, dBk, 0, f_stream >>> (J0phi, f->phi, geo_->kperp2, laguerre->get_roots(), rho2s, pars_->fphi);
  }

  // NL_m = {G_m, J0 chi} - vt (sqrt(m) {G_{m-1}, J0 Apar} + sqrt(m+1) {G_{m+1}, J0 Apar}) (the last two with A_par)
  // into G_res. onto_zero writes every interior element of G_res with the bits of accumulating into a zeroed G_res,
  // so the caller does not zero it (nlps's contract, nonlinear.h). Ghost planes are not written. On the fused path the
  // store is fused_store's, and a stage store writes no G_res: nlps_add's writes Gnew = c1 G0 + c2 NL; nlps_stage_end's
  // keeps that value in a register and writes the stage end's outputs (FusedNL::StageEnd: out, and R1 in stage 1).
  const bool em_exchange = pars_->fapar > 0. && G->exchanges_ghosts();
  if (fused) {
    // the A_par term reads G's ghost moments m_lo - 1 and m_up, which the stepper's G->sync() exchanges: wait_sync()'s
    // condition in stream order (NCCL records finished_sync after the exchange; the MPI exchange is blocking and
    // never records it). brackets() makes G_stream wait for it only after the kxstar conversion and the interior
    // moments' x transforms, so the host does not block and the exchange overlaps those and f_stream's J0 transforms
    fused->brackets(G->G(), J0phi, J0apar, pars_->kxfac, vts, em_exchange ? G->finished_sync : nullptr);
    fused_store(*fused);
  } else {
    brackets_real_space(G, G_res);
  }
  join_streams(stream);
  // On both EM paths (fused: brackets waited on G->finished_sync; real-space: brackets_real_space waited on
  // G->finished_sync before NL_apar->sync to serialize ncclComm P2P), G->syncStream is now transitively joined
  // into `stream` via G_stream.
  if (em_exchange && G->sync_pending() && (grids_->mgpu_overlap_enabled || stream != 0)) {
    G->mark_sync_joined();
  }
}

void Nonlinear_GK::brackets_real_space(MomentsG* G, MomentsG* G_res)
{
  // d/dx of a spectral field is i*kx (i*kxstar with ExB, i*Kx = i*(kx + deltaKx) with the NTFT) inside dxC2R; the
  // NTFT and ExB real-space phase factors exp(i*(K - kx)*x) are applied by phase_mult, after every C2R
  // and (with the conjugate phase) before every R2C.

  // compute dG_m/dx and dG_m/dy (x,y,z,l)
  grad_perp_G -> dxC2R(G->G(), dG);
  if (pars_->nonTwist || pars_->ExBshear_phase) grad_perp_G->phase_mult(dG, pars_->nonTwist, pars_->ExBshear_phase);
  grad_perp_G -> dyC2R(G->G(), dG_dy);
  if (pars_->nonTwist || pars_->ExBshear_phase) grad_perp_G->phase_mult(dG_dy, pars_->nonTwist, pars_->ExBshear_phase);

  if (pars_->fapar > 0.) {
    // compute d(J0 Apar)/dx
    grad_perp_J0f -> dxC2R(J0apar, dJ0apar_dx);
    if (pars_->nonTwist || pars_->ExBshear_phase) grad_perp_J0f -> phase_mult(dJ0apar_dx, pars_->nonTwist, pars_->ExBshear_phase);

    // compute d(J0 Apar)/dy
    grad_perp_J0f -> dyC2R(J0apar, dJ0apar_dy);
    if (pars_->nonTwist || pars_->ExBshear_phase) grad_perp_J0f -> phase_mult(dJ0apar_dy, pars_->nonTwist, pars_->ExBshear_phase);
  }

  grad_perp_J0f -> dxC2R(J0phi, dJ0phi_dx);
  if (pars_->nonTwist || pars_->ExBshear_phase) grad_perp_J0f -> phase_mult(dJ0phi_dx, pars_->nonTwist, pars_->ExBshear_phase);
  
  grad_perp_J0f -> dyC2R(J0phi, dJ0phi_dy);
  if (pars_->nonTwist || pars_->ExBshear_phase) grad_perp_J0f -> phase_mult(dJ0phi_dy, pars_->nonTwist, pars_->ExBshear_phase);
  
  // dG <- {G_m, J0 chi} and, with A_par, dG_dy <- {G_m, J0 Apar}, both on the l grid (one fused kernel: Laguerre
  // l -> j, the brackets on the j grid, j -> l)
  checkCuda(cudaEventRecord(grad_perp_f_finished, f_stream));
  checkCuda(cudaStreamWaitEvent(G_stream, grad_perp_f_finished, 0));
  // (dJ0apar_dx, dJ0apar_dy are allocated only with A_par: nullptr selects the electrostatic kernel)
  laguerre_bracket(dG, dG_dy, dJ0phi_dx, dJ0phi_dy, dJ0apar_dx, dJ0apar_dy, laguerre->get_toGrid(),
                   laguerre->get_toSpectral(), pars_->kxfac, grids_->Nl, grids_->Nj, grids_->NxNyNz, grids_->Nm, G_stream);

  if (pars_->fapar > 0.) {
    if (pars_->nonTwist || pars_->ExBshear_phase) grad_perp_G -> phase_mult(dG_dy, pars_->nonTwist, pars_->ExBshear_phase, false);
    grad_perp_G->R2C(dG_dy, NL_apar->G(), R2CStore::assign);
    // Serialize NL_apar->sync (m_ghost=1) strictly after G->sync (m_ghost=2) on the shared grids_->ncclComm:
    // NCCL P2P has no tags, so concurrent ncclSend/ncclRecv on two unordered non-blocking streams can cross-match
    // mismatched slab counts across ranks and cause illegal memory access (code=700).
    if (G->sync_pending() && G->exchanges_ghosts() && pars_->use_NCCL) {
      checkCuda(cudaStreamWaitEvent(G_stream, G->finished_sync, 0));
    }
    NL_apar->sync(false, 1, G_stream); // non-blocking sync, only m+/-1, forked from G_stream
  }

  if (pars_->nonTwist || pars_->ExBshear_phase) grad_perp_G -> phase_mult(dG, pars_->nonTwist, pars_->ExBshear_phase, false);
  grad_perp_G->R2C(dG, G_res->G(), R2CStore::onto_zero);

  // finish Apar NL term after ghost sync completes
  if (pars_->fapar > 0.) {
    if (NL_apar->exchanges_ghosts()) NL_apar->wait_sync(G_stream);

    // NL_m += -vt*sqrt(m)*{G_{m-1}, J0 Apar} - vt*sqrt(m+1)*{G_{m+1}, J0 Apar}
    // NL_apar(m) == {G_m, J0 Apar}, so
    // NL_m += -vt*sqrt(m)*NL_apar(m-1) - vt*sqrt(m+1)*NL_apar(m+1)
    nl_flutter <<< dGk, dBk, 0, G_stream >>> (G_res->G(), NL_apar->G(), G->species->vt);
  }
}

void Nonlinear_GK::reduce_max_derivative(Fields* f, bool dx, float* out, cudaStream_t stream)
{
  float vpar_max = grids_->vpar_max*pars_->vtmax; // estimate of max vpar on grid
  float muB_max = grids_->muB_maxJ*pars_->tzmax; 
  const auto derivative = [&](cuComplex* field, float* to) {
    if (dx) grad_perp_f->dxC2R(field, to, stream);
    else    grad_perp_f->dyC2R(field, to, stream);
  };
  derivative(f->phi, dphi);
  abs <<<dGx.x,dBx.x,0,stream>>> (dphi, grids_->NxNyNz);

  if(pars_->fapar > 0.0) {
    derivative(f->apar, dchi);
    abs <<<dGx.x,dBx.x,0,stream>>> (dchi, grids_->NxNyNz);
    add_scaled_singlemom_kernel <<<dGx.x,dBx.x,0,stream>>> (dphi, 1., dphi, vpar_max, dchi);
  }
  if(pars_->fbpar > 0.0) {
    derivative(f->bpar, dchi);
    abs <<<dGx.x,dBx.x,0,stream>>> (dchi, grids_->NxNyNz);
    add_scaled_singlemom_kernel <<<dGx.x,dBx.x,0,stream>>> (dphi, 1., dphi, muB_max, dchi);
  }
  checkCuda(cub::DeviceReduce::Max(red_d_temp_storage, red_temp_storage_bytes,
                                   dphi, out, grids_->NxNyNz, stream));
}

CflNonlinear Nonlinear_GK::cfl_terms() const
{
  // the scaling: normalization factor of the C2R FFT
  return CflNonlinear{std::fabs(pars_->kxfac), grids_->kx_max, grids_->ky_max, 0.5};
}

void Nonlinear_GK::get_max_frequency(Fields *f, double *omega_max)
{
  reduce_max_derivative(f, true, val1, 0);
  CP_TO_CPU(vmax_y, val1, sizeof(float));
  reduce_max_derivative(f, false, val1, 0);
  CP_TO_CPU(vmax_x, val1, sizeof(float));
  fold_cfl_nonlinear(cfl_terms(), vmax_x[0], vmax_y[0], omega_max);
}

bool Nonlinear_GK::cfl_capturable() const
{
  if (grids_->nprocs_m > 1 && !(pars_->use_NCCL && grids_->mgpu_graph_enabled)) return false;
  return !pars_->use_fft_callbacks;
}

CflMaxima Nonlinear_GK::reduce_cfl_maxima(Fields* f, cudaStream_t stream)
{
  reduce_max_derivative(f, true, cfl_maxima_.get(), stream);
  reduce_max_derivative(f, false, cfl_maxima_.get() + 1, stream);
  return CflMaxima{cfl_maxima_.get(), cfl_terms()};
}

//==============================================
// Nonlinear_KREHM
// object for handling non-linear terms in KREHM
//==============================================
Nonlinear_KREHM::Nonlinear_KREHM(Parameters* pars, Grids* grids) :
  pars_(pars), grids_(grids), red(nullptr)
{
  tmp_c = nullptr;
  dG = nullptr;
  dg_dx = nullptr;
  dg_dy = nullptr;
  dphi_dx = nullptr;
  dphi_dy = nullptr;
  dchi_dx = nullptr;
  dchi_dy = nullptr;
  G_tmp = nullptr;

  grad_perp_f = grad_perp_G = nullptr;

  nBatch = grids_->Nz*grids_->Nm; 
  grad_perp_G =     new GradPerp(pars_, grids_, nBatch, element_count(grids_->NxNycNz, grids_->Nm)); 

  nBatch = grids_->Nz; 
  grad_perp_f = new GradPerp(pars_, grids_, nBatch, grids_->NxNycNz);

  red = new Reduction<float>(grids_, {'r', 'X', 'z'}, {}); 
  cudaDeviceSynchronize();

  G_tmp = new MomentsG(pars_, grids_);

  checkCuda(cudaMalloc(&tmp_c, sizeof(cuComplex)*grids_->NakyNakxNz));
  checkCuda(cudaMalloc(&dG,    sizeof(float)*grids_->NxNyNz*grids_->Nm));
  checkCuda(cudaMalloc(&dg_dx, sizeof(float)*grids_->NxNyNz*grids_->Nm));
  checkCuda(cudaMalloc(&dg_dy, sizeof(float)*grids_->NxNyNz*grids_->Nm));

  checkCuda(cudaMalloc(&dphi_dx,  sizeof(float)*grids_->NxNyNz));
  checkCuda(cudaMalloc(&dphi_dy,  sizeof(float)*grids_->NxNyNz));
  checkCuda(cudaMalloc(&dchi_dx,  sizeof(float)*grids_->NxNyNz));
  checkCuda(cudaMalloc(&dchi_dy,  sizeof(float)*grids_->NxNyNz));

  checkCuda(cudaMemset(tmp_c, 0., sizeof(cuComplex)*grids_->NakyNakxNz));
  checkCuda(cudaMemset(dG,    0., sizeof(float)*grids_->NxNyNz*grids_->Nm));
  checkCuda(cudaMemset(dg_dx, 0., sizeof(float)*grids_->NxNyNz*grids_->Nm));
  checkCuda(cudaMemset(dg_dy, 0., sizeof(float)*grids_->NxNyNz*grids_->Nm));

  checkCuda(cudaMemset(dphi_dx,  0., sizeof(float)*grids_->NxNyNz));
  checkCuda(cudaMemset(dphi_dy,  0., sizeof(float)*grids_->NxNyNz));
  checkCuda(cudaMemset(dchi_dx,  0., sizeof(float)*grids_->NxNyNz));
  checkCuda(cudaMemset(dchi_dy,  0., sizeof(float)*grids_->NxNyNz));

  fXY = dphi_dx; // this is just a pointer for use in diagnostics

  checkCuda(cudaMalloc(&val1,  sizeof(float)));
  cudaMemset(val1, 0., sizeof(float));

  int nxyz = grids_->NxNyNz;
  int nher = grids_->Nm;

  int nbx = min(WARPSIZE, nxyz);  int ngx = 1 + (nxyz-1)/nbx; 
  int nby = 1;  int ngy = 1;  // no laguerre in KREHM
  int nbz = min(4, nher);  int ngz = 1 + (nher-1)/nbz;

  dBx = dim3(nbx, nby, nbz);
  dGx = dim3(ngx, ngy, ngz);

  dBx_single = dim3(nbx, 1, 1);
  dGx_single = dim3(ngx, 1, 1);

  int nxkyz = grids_->NakyNakxNz;
  
  nbx = min(WARPSIZE, nxkyz);      ngx = 1 + (nxkyz-1)/nbx;

  dBk = dim3(nbx, 1, 1);
  dGk = dim3(ngx, 1, 1);
  check_launch_grid(dGx, "Nonlinear_KREHM dGx (nonlinear.cu): bracket", pars_->iproc, pars_->mpcom);
  check_launch_grid(dGk, "Nonlinear_KREHM dGk (nonlinear.cu)", pars_->iproc, pars_->mpcom);


  rho_s = pars->rho_s;
  d_e = pars->d_e;
}

Nonlinear_KREHM::~Nonlinear_KREHM() 
{
  if ( grad_perp_f ) delete grad_perp_f;
  if ( grad_perp_G ) delete grad_perp_G;
  if ( dg_dx ) cudaFree ( dg_dx );
  if ( dg_dy ) cudaFree ( dg_dy );
  if ( dG ) cudaFree ( dG );
  if ( tmp_c ) cudaFree ( tmp_c );
  if ( dphi_dx ) cudaFree ( dphi_dx );
  if ( dphi_dy ) cudaFree ( dphi_dy );
  if ( dchi_dx ) cudaFree ( dchi_dx );
  if ( dchi_dy ) cudaFree ( dchi_dy );
  if ( val1 ) cudaFree ( val1 ); 
  if ( red ) delete red;
}

void Nonlinear_KREHM::nlps(MomentsG* G, Fields* f, MomentsG* G_nl, cudaStream_t)
{
  // The R2C below covers NakyNakxNz*Nm elements, which is all of G_nl's interior only when Nl = 1, and the Apar terms
  // accumulate into it: zero G_nl first (nlps's contract, nonlinear.h)
  G_nl->set_zero();
  grad_perp_f->dxC2R(f->phi, dphi_dx);
  grad_perp_f->dyC2R(f->phi, dphi_dy);
  grad_perp_f->dxC2R(f->apar, dchi_dx);
  grad_perp_f->dyC2R(f->apar, dchi_dy);

  grad_perp_G->dxC2R(G->G(), dg_dx);
  grad_perp_G->dyC2R(G->G(), dg_dy);      

  // compute {g_m, phi}
  bracket GBX (dG, dg_dx, dphi_dy, dg_dy, dphi_dx, 1.);
  // NL_m += {g_m, phi}
  grad_perp_G->R2C(dG, G_nl->G(), R2CStore::accumulate);

  // compute {g_m, Apar}
  bracket GBX (dG, dg_dx, dchi_dy, dg_dy, dchi_dx, 1.);
  grad_perp_G->R2C(dG, G_tmp->G(), R2CStore::assign);

  for(int m=grids_->m_lo; m<grids_->m_up; m++) {
    int m_local = m - grids_->m_lo;

    // NL_{m+1} += -rho_s/d_e*sqrt(m+1)*{g_m, Apar}
    if(m+1 < pars_->nm_in) add_scaled_singlemom_kernel <<<dGk.x,dBk.x>>> (G_nl->Gm(m_local+1), 1., G_nl->Gm(m_local+1), -rho_s/d_e*sqrtf(m+1), G_tmp->Gm(m_local));
    // NL_{m-1} += -rho_s/d_e*sqrt(m)*{G_m, Apar}
    if(m>0) add_scaled_singlemom_kernel <<<dGk.x,dBk.x>>> (G_nl->Gm(m_local-1), 1., G_nl->Gm(m_local-1), -rho_s/d_e*sqrtf(m), G_tmp->Gm(m_local));
  }

  // contributions from ghost cells (EM only)
  if(G->exchanges_ghosts()) {
    G->wait_sync();

    // lower ghost
    int m = grids_->m_lo;
    int m_local = m - grids_->m_lo;
    if(m>0) {
      grad_perp_f -> dxC2R(G->Gm(m_local-1), dg_dx);
      grad_perp_f -> dyC2R(G->Gm(m_local-1), dg_dy);      
      bracket GBX_single (dG, dg_dx, dchi_dy, dg_dy, dchi_dx, 1.0);
      grad_perp_f->R2C(dG, tmp_c, R2CStore::assign);
      // NL_{m} += -rho_s/d_e*sqrt(m)*{G_{m-1}, Apar}
      add_scaled_singlemom_kernel <<<dGk.x,dBk.x>>> (G_nl->Gm(m_local), 1., G_nl->Gm(m_local), -rho_s/d_e*sqrtf(m), tmp_c);
    }

    // upper ghost
    m = grids_->m_up-1;
    m_local = m - grids_->m_lo;
    if(m<pars_->nm_in-1) {
      grad_perp_f -> dxC2R(G->Gm(m_local+1), dg_dx);
      grad_perp_f -> dyC2R(G->Gm(m_local+1), dg_dy);
      bracket GBX_single (dG, dg_dx, dchi_dy, dg_dy, dchi_dx, 1.0);
      grad_perp_f->R2C(dG, tmp_c, R2CStore::assign);
      // NL_{m} += -rho_s/d_e*sqrt(m+1)*{G_{m+1}, Apar}
      add_scaled_singlemom_kernel <<<dGk.x,dBk.x>>> (G_nl->Gm(m_local), 1., G_nl->Gm(m_local), -rho_s/d_e*sqrtf(m+1), tmp_c);
    }
  }
}

void Nonlinear_KREHM::get_max_frequency(Fields *f, double *omega_max)
{
  float vpar_max = grids_->vpar_max*rho_s/d_e; // estimate of max vpar on grid

  grad_perp_f -> dxC2R(f->phi, dphi_dx); 
  abs <<<dGx.x,dBx.x>>> (dphi_dx, grids_->NxNyNz);
  grad_perp_f -> dxC2R(f->apar, dchi_dx); 
  abs <<<dGx.x,dBx.x>>> (dchi_dx, grids_->NxNyNz);
  add_scaled_singlemom_kernel <<<dGx.x,dBx.x>>> (dphi_dx, 1., dphi_dx, vpar_max, dchi_dx);
  //printf("val1 = %lf, dphi_dx = %lf\n", val1, dphi_dx);
  red->Max(dphi_dx, val1); 
  CP_TO_CPU(vmax_y, val1, sizeof(float));

  grad_perp_f -> dyC2R(f->phi, dphi_dy);  
  abs <<<dGx.x,dBx.x>>> (dphi_dy, grids_->NxNyNz);
  grad_perp_f -> dyC2R(f->apar, dchi_dy); 
  abs <<<dGx.x,dBx.x>>> (dchi_dy, grids_->NxNyNz);
  add_scaled_singlemom_kernel <<<dGx.x,dBx.x>>> (dphi_dy, 1., dphi_dy, vpar_max, dchi_dy);
  //printf("val1 = %lf, dphi_dy = %lf\n", val1, dphi_dy);
  red->Max(dphi_dy, val1); 
  CP_TO_CPU(vmax_x, val1, sizeof(float));
  //printf("vpar_max = %lf\n\n", vpar_max);
  double scale = 1.0;  // normalization scaling factor for C2R FFT
  omega_max[0] = fmax(omega_max[0], (grids_->kx_max*vmax_x[0])*scale);
  omega_max[1] = fmax(omega_max[1], (grids_->ky_max*vmax_y[0])*scale);
  //printf("omega_max[0]= %lf \n omega_max[1]= %lf\n", omega_max[0], omega_max[1]);
  //printf("kx_max*vmax_x[0] = %lf \n  grids_->ky_max*vmax_x[0] = %lf \n\n", (grids_->kx_max*vmax_x[0])*scale, (grids_->ky_max*vmax_y[0])*scale);
}

