#include "solver.h"
#include "step_graph.h"
#include "hermite_planes_m0.h" // field_solve_writes_apar
#include "kernel_limits_stop.h"
#include "element_count.h"
#define GQN <<< dG, dB >>>
#define GQN_ON(stream) <<< dG, dB, 0, stream >>>

namespace {
struct SolverScratchSpec {
  size_t elems = 0;
  bool pool_nbar = false;
  bool pool_nbar_tmp = false;
  bool need_boltzmann_tmp = false;
};

SolverScratchSpec solver_scratch_spec(const Parameters* pars, const Grids* grids)
{
  const int fields_n = pars->fbpar > 0. ? 3 : (pars->fapar > 0. ? 2 : 1);
  SolverScratchSpec spec;
  spec.elems = element_count(grids->NakyNakxNz, fields_n);
  spec.pool_nbar = pars->use_NCCL;
  spec.pool_nbar_tmp = pars->use_NCCL && (grids->nprocs > 1);
  spec.need_boltzmann_tmp = !pars->all_kinetic && (pars->Boltzmann_opt == BOLTZMANN_ELECTRONS);
  return spec;
}
} // namespace

//=======================================
// Solver_GK
// object for handling field solve in GK
//=======================================
void Solver_GK::reserve_scratch(const Parameters* pars, const Grids* grids, PhaseCursor& scratch)
{
  const SolverScratchSpec spec = solver_scratch_spec(pars, grids);
  if (spec.pool_nbar) {
    scratch.reserve<cuComplex>(spec.elems);
  }
  if (spec.pool_nbar_tmp) {
    scratch.reserve<cuComplex>(spec.elems);
  }
  if (spec.need_boltzmann_tmp) {
    scratch.reserve<cuComplex>(spec.elems);
  }
}

Solver_GK::Solver_GK(Parameters* pars, Grids* grids, Geometry* geo, PhaseCursor* scratch) :
  nbar(nullptr), nbar_tmp(nullptr), jparbar(nullptr), jperpbar(nullptr),
  nbar_pinned_(false), scratch_owned_(scratch != nullptr),
  phiavgdenom(nullptr), ampereParFac(nullptr),
  qneutFacPhi(nullptr), qneutFacBpar(nullptr),
  amperePerpFacPhi(nullptr), amperePerpFacBpar(nullptr), tmp(nullptr),
  pars_(pars), grids_(grids), geo_(geo)
{
  const SolverScratchSpec spec = solver_scratch_spec(pars_, grids_);
  nbar_pinned_ = !spec.pool_nbar;
  count = spec.elems;
  if (grids_->nprocs > 1 && nbar_pinned_) {
    std::vector<KernelLimit> limits;
    over_limit(limits, "MPI_Allreduce float count 2 * Solver_GK::count", 2 * count, kIntIndexMax,
               "Solver_GK::fieldSolve MPI_Allreduce (solver.cu)");
    stop_on_kernel_limits(limits, pars_->iproc, pars_->mpcom);
  }

  // the "nbar" array contains nbar, jparbar, and jperpbar
  size_t cgrid = sizeof(cuComplex) * count;
  if (spec.pool_nbar) {
    nbar = alloc_scratch_or_device<cuComplex>(scratch, count);
    if (scratch == nullptr) zero(nbar);
    if (spec.pool_nbar_tmp) {
      nbar_tmp = alloc_scratch_or_device<cuComplex>(scratch, count);
      if (scratch == nullptr) zero(nbar_tmp);
    }
  } else {
    checkCuda(cudaMallocHost((void**) &nbar, cgrid)); memset(nbar, 0, cgrid);
  }
  // set offset pointers to jparbar and jperpbar
  const size_t field_stride = static_cast<size_t>(grids_->NakyNakxNz);
  if(pars_->fapar > 0.) jparbar = nbar + field_stride;
  if(pars_->fbpar > 0.) jperpbar = nbar + 2 * field_stride;

  int nn1, nn2, nn3, nt1, nt2, nt3, nb1, nb2, nb3;
  
  nn1 = grids_->Naky;       nt1 = min(nn1, WARPSIZE );   nb1 = 1 + (nn1-1)/nt1;
  nn2 = grids_->Nakx;       nt2 = min(nn2,  4 );   nb2 = 1 + (nn2-1)/nt2;
  nn3 = grids_->Nz;         nt3 = min(nn3,  4 );   nb3 = 1 + (nn3-1)/nt3;
  
  dB = dim3(nt1, nt2, nt3);
  dG = dim3(nb1, nb2, nb3);
  check_launch_grid(dG, "Solver_GK dG (solver.cu): field solve", pars_->iproc, pars_->mpcom);
  
  if (spec.need_boltzmann_tmp) {
    tmp = alloc_scratch_or_device<cuComplex>(scratch, count);
    if (scratch == nullptr) zero(tmp);
  }
  
  const FactorBytes bytes = factor_bytes();
  // qneutFacPhi whatever fphi: sum_solverFacs writes it and every field-solve path divides by it (FS-72)
  checkCuda(cudaMalloc(&qneutFacPhi, bytes.mode));
  if(pars_->fapar > 0.) checkCuda(cudaMalloc(&ampereParFac, bytes.mode));
  if(pars_->fbpar > 0.) {
    checkCuda(cudaMalloc(&qneutFacBpar, bytes.mode));
    checkCuda(cudaMalloc(&amperePerpFacPhi, bytes.mode));
    checkCuda(cudaMalloc(&amperePerpFacBpar, bytes.mode));
  }
  // phiavgdenom, which is stored for quasineutrality calculation as appropriate
  if (!pars_->all_kinetic && (pars_->Boltzmann_opt == BOLTZMANN_ELECTRONS) && !pars_->no_fields) {
    checkCuda(cudaMalloc(&phiavgdenom, bytes.zonal));
  }
  set_kperp2_factors();
}

Solver_GK::FactorBytes Solver_GK::factor_bytes() const
{
  return {sizeof(float) * element_count(grids_->NakyNakxNz), sizeof(float) * static_cast<size_t>(grids_->Nakx)};
}

void Solver_GK::set_kperp2_factors()
{
  // zero first: sum_solverFacs adds each species to qneutFacPhi, qneutFacBpar and amperePerpFacPhi, and no kernel
  // writes the masked modes
  const FactorBytes bytes = factor_bytes();
  for (float* fac : {qneutFacPhi, ampereParFac, qneutFacBpar, amperePerpFacPhi, amperePerpFacBpar}) {
    if (fac) checkCuda(cudaMemsetAsync(fac, 0, bytes.mode, 0));
  }
  if (phiavgdenom) checkCuda(cudaMemsetAsync(phiavgdenom, 0, bytes.zonal, 0));

  // compute qneutFacPhi  = sum_s z_s^2*n_s/tau_s*(1- sum_l J_l^2)
  //         qneutFacBpar = -sum_s z_s*n_s*sum_l J_l*(J_l + J_{l-1})
  //         ampereParFac = kperp2 + beta/2*sum_s z_s^2*n_s/m_s*sum_l J_l^2
  //         amperePerpFacPhi  = beta/2*sum_s z_s*n_s*sum_l J_l*(J_l + J_{l-1})
  //         amperePerpFacBpar = 1 + beta/2*sum_s n_s*t_s*sum_l (J_l + J_{l-1})^2
  for(int is_glob=0; is_glob<grids_->Nspecies_glob; is_glob++) {
    sum_solverFacs GQN (qneutFacPhi, qneutFacBpar, ampereParFac, amperePerpFacPhi, amperePerpFacBpar, geo_->kperp2, geo_->bmag, geo_->bmagInv,
                        pars_->species_h[is_glob], pars_->beta, is_glob==0, pars_->fapar, pars_->fbpar, pars_->long_wavelength_GK);
  }

  if (phiavgdenom) {
    int threads, blocks;
    threads = min(grids_->Nakx, 128);
    blocks = 1 + (grids_->Nakx-1)/threads;

    calc_phiavgdenom <<<blocks, threads>>> (phiavgdenom, geo_->jacobian, qneutFacPhi, pars_->tau_fac);
  }
}


Solver_GK::~Solver_GK() 
{
  if (nbar) {
    if (nbar_pinned_) cudaFreeHost(nbar);
    else              free_if_unowned(nbar, scratch_owned_);
  }
  if (nbar_tmp) free_if_unowned(nbar_tmp, scratch_owned_);
  free_if_unowned(tmp, scratch_owned_);
  if (qneutFacPhi)  cudaFree(qneutFacPhi);
  if (qneutFacBpar)  cudaFree(qneutFacBpar);
  if (amperePerpFacPhi)  cudaFree(amperePerpFacPhi);
  if (amperePerpFacBpar)  cudaFree(amperePerpFacBpar);
  if (ampereParFac) cudaFree(ampereParFac);
  if (phiavgdenom) cudaFree(phiavgdenom);

}

void Solver_GK::fieldSolve(MomentsG** G, Fields* fields, cudaStream_t stream)
// Calculates all the fields, i.e., phi, apar, bpar. With use_NCCL (nbar in device memory) the multi-rank NCCL
// collectives run on `stream` so multi-rank steps can be captured as CUDA graphs; with use_NCCL = false the host
// MPI_Allreduce stays uncaptured (field_solve_capturable() is false).
{

  // phi alone, with its own size: zero() clears count elements, the packed nbar of up to three fields (FS-57)
  if (pars_->no_fields) {
    checkCuda(cudaMemsetAsync(fields->phi, 0, sizeof(cuComplex) * element_count(grids_->NakyNakxNz), stream));
    return;
  }
  
  zero(nbar, stream);

  for(int is=0; is<grids_->Nspecies; is++) {
    if (grids_->nprocs == 1 && pars_->all_kinetic && pars_->linear && grids_->m_lo == 0 &&
        (pars_->fapar > 0.0 || pars_->fbpar > 0.0)) {
      real_space_field_moments GQN_ON(stream) (nbar, pars_->fapar > 0.0 && grids_->m_up > 1 ? jparbar : nullptr,
                                              pars_->fbpar > 0.0 ? jperpbar : nullptr,
                                              G[is]->G(), geo_->kperp2, geo_->bmagInv, *G[is]->species);
      continue;
    }
    if(grids_->m_lo == 0) { // only compute density on procs with m=0
      real_space_density GQN_ON(stream) (nbar, G[is]->G(), geo_->kperp2, *G[is]->species);
      if(pars_->fbpar>0.0) {
        // jperpbar is an offset pointer to a location in nbar
        real_space_perp_current GQN_ON(stream) (jperpbar, G[is]->G(), geo_->kperp2, geo_->bmagInv, *G[is]->species);
      }
    }
    if(grids_->m_lo <= 1 && grids_->m_up > 1) { // only compute current on procs with m=1
      if(pars_->fapar>0.0) {
        // jparbar is an offset pointer to a location in nbar
        real_space_par_current GQN_ON(stream) (jparbar, G[is]->G(), geo_->kperp2, *G[is]->species);
      }
    }
  }

  if(grids_->nprocs>1) {
    // factor of 2 in count*2 is from cuComplex -> float conversion
    // here, "nbar" actually packages nbar, jparbar, and jperpbar
    if(!nbar_pinned_) {
      // do AllReduce only across procs with m=0
      if(grids_->iproc_m==0) {
        checkCuda(ncclAllReduce((void*) nbar, (void*) nbar_tmp, count*2, ncclFloat, ncclSum, grids_->ncclComm_m0, stream));
      }
      // broadcast result to all procs
      checkCuda(ncclBroadcast((void*) nbar_tmp, (void*) nbar, count*2, ncclFloat, 0, grids_->ncclComm_s, stream));
      // No host wait after the collectives (the reason for every multi-rank field solve): the field kernels below and
      // every later collective follow them on `stream`; the next ghost exchange starts after MomentsG's exchange_ready
      // event, which sync(..., stream) records on `stream` later and then has syncStream wait for (syncNCCL); and
      // nothing on the host reads nbar.
    } else {
      // use_NCCL = false (FS-27): the sum over all ranks, on the host and in place over pinned nbar. Each rank's nbar
      // holds only the moments it computed above and zero elsewhere, so every rank gets every species' density and
      // currents. The host first waits for the stream that wrote nbar (zero(nbar) and the kernels above); the field
      // kernels below read the sum after the host returns.
      checkCuda(cudaStreamSynchronize(stream));
      gx_capture_detail::mark_non_replayable();
      MPI_Allreduce(MPI_IN_PLACE, (void*) nbar, static_cast<int>(count*2), MPI_FLOAT, MPI_SUM, pars_->mpcom);
    }
  }

  if(pars_->all_kinetic) {
    if (pars_->fbpar>0.0) {
      qneut_and_ampere_perp GQN_ON(stream) (fields->phi, fields->bpar, nbar, jperpbar, qneutFacPhi, qneutFacBpar, amperePerpFacPhi, amperePerpFacBpar, pars_->fphi, pars_->fbpar);
    } else {
      qneut GQN_ON(stream) (fields->phi, nbar, qneutFacPhi, pars_->fphi);
    }
  } else if (pars_->Boltzmann_opt == BOLTZMANN_ELECTRONS) {
    qneutAdiab_part1 GQN_ON(stream) (             tmp, nbar, geo_->jacobian, qneutFacPhi, pars_->tau_fac);
    qneutAdiab_part2 GQN_ON(stream) (fields->phi, tmp, nbar, phiavgdenom,    qneutFacPhi, pars_->tau_fac, pars_->fphi);
  } else if (pars_->Boltzmann_opt == BOLTZMANN_IONS) {
    qneutAdiab GQN_ON(stream) (fields->phi, nbar, qneutFacPhi, pars_->tau_fac, pars_->fphi);
  }
  // A_par with every species kinetic or with Boltzmann ions, never with Boltzmann electrons (hermite_planes_m0.h, the
  // predicate Grids' flux refusal reads; no_fields returned above); after phi's kernel on the same stream, as before
  if (field_solve_writes_apar(pars_->no_fields, pars_->fapar > 0.0, pars_->all_kinetic,
                              pars_->Boltzmann_opt == BOLTZMANN_IONS))
    ampere_apar GQN_ON(stream) (fields->apar, jparbar, ampereParFac, pars_->fapar);

  if(pars_->source_option==PHIEXT) add_source GQN_ON(stream) (fields->phi, pars_->phi_ext);
}

void Solver_GK::svar (cuComplex* f, int N)
{
  cuComplex* f_h = (cuComplex*) malloc(sizeof(cuComplex)*N);

  for (int i=0; i<N; i++) { f_h[i].x=0.; f_h[i].y=0.; }

  CP_TO_CPU (f_h, f, N*sizeof(cuComplex));

  for (int i=0; i<N; i++) printf("solver: var(%d) = (%e, %e) \n", i, f_h[i].x, f_h[i].y);
  printf("\n");

  free (f_h);
}

void Solver_GK::svar (float* f, int N)
{
  float* f_h = (float*) malloc(sizeof(float)*N);

  CP_TO_CPU (f_h, f, N*sizeof(float));

  for (int i=0; i<N; i++) printf("solver: var(%d) = %e \n", i, f_h[i]);
  printf("\n");
  
  free (f_h);
}

bool Solver_GK::field_solve_capturable() const
{
  return !nbar_pinned_ && (grids_->nprocs == 1 || grids_->mgpu_graph_enabled);
}

void Solver_GK::zero (cuComplex* f, cudaStream_t stream)
{
  checkCuda(cudaMemsetAsync(f, 0, sizeof(cuComplex)*count, stream));
}

//==========================================
// Solver_KREHM
// object for handling field solve in KREHM
//==========================================
Solver_KREHM::Solver_KREHM(Parameters* pars, Grids* grids) :
  pars_(pars), grids_(grids)
{
  int nn1, nn2, nn3, nt1, nt2, nt3, nb1, nb2, nb3;
  
  nn1 = grids_->Naky;       nt1 = min(nn1, 32 );   nb1 = 1 + (nn1-1)/nt1;
  nn2 = grids_->Nakx;       nt2 = min(nn2,  4 );   nb2 = 1 + (nn2-1)/nt2;
  nn3 = grids_->Nz;         nt3 = min(nn3,  4 );   nb3 = 1 + (nn3-1)/nt3;
  
  dB = dim3(nt1, nt2, nt3);
  dG = dim3(nb1, nb2, nb3);
  check_launch_grid(dG, "Solver_KREHM dG (solver.cu): field solve", pars_->iproc, pars_->mpcom);

  count = element_count(grids_->NakyNakxNz, 2); // 2 moments, density and current
  size_t cgrid = sizeof(cuComplex) * count;
  checkCuda(cudaMalloc((void**) &moms, cgrid)); 
  // set offset pointers
  density = moms;
  current = moms + static_cast<size_t>(grids_->NakyNakxNz);
}

Solver_KREHM::~Solver_KREHM() 
{
  cudaFree(moms);
}

void Solver_KREHM::fieldSolve(MomentsG** G, Fields* fields, cudaStream_t)
{
  if(grids_->iproc_m==0) {
    CP_ON_GPU_ASYNC(density, G[0]->Gm(0), sizeof(cuComplex)*element_count(grids_->NakyNakxNz), 0);
    CP_ON_GPU_ASYNC(current, G[0]->Gm(1), sizeof(cuComplex)*element_count(grids_->NakyNakxNz), 0);
  }
  if(grids_->nprocs>1) {
    // broadcast moments to all procs
    // factor of 2 in count*2 is from cuComplex -> float conversion
    // moms includes both density and current
    checkCuda(ncclBroadcast((void*) moms, (void*) moms, count*2, ncclFloat, 0, grids_->ncclComm, 0));
    // No host wait, on either use_NCCL path: the reason is Solver_GK::fieldSolve's (moms in place of nbar).
  } 
  phiSolve_krehm<<<dG, dB>>>(fields->phi, density, grids_->kx, grids_->ky, pars_->rho_i);
  aparSolve_krehm<<<dG, dB>>>(fields->apar, current, grids_->kx, grids_->ky, pars_->rho_s, pars_->d_e);
}

void Solver_KREHM::set_equilibrium_current(MomentsG* G, Fields* fields)
{
  if(grids_->m_lo <= 1 && grids_->m_up > 1) { // only compute current on procs with m=1
    int m = 1;
    int m_local = m - grids_->m_lo;
    equilibrium_current_krehm<<<dG, dB>>>(G->Gm(m_local), grids_->kx, grids_->ky, pars_->rho_s, pars_->d_e, fields->apar_ext);
  }
}

