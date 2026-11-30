#include "grids.h"
#include "step_graph.h"
#include "moments.h"
#include "laguerre_transform.h"
#include "kperp_min.h"
#include "kernel_limits_stop.h"
#include "hermite_planes_m0.h"
#include "grid_sizes.h"
#include <cstdlib>

Grids::Grids(Parameters* pars) try :
  // copy from input parameters
  Nx       ( pars->nx_in       ),
  Ny       ( pars->ny_in       ),
  Nz       ( pars->nz_in       ),
  Nl       ( pars->nl_in       ),
  Zp(pars->Zp),
  iproc(pars->iproc),
  nprocs(pars->nprocs),
  pars_(pars)
{
  const GridDimensions dimensions(Nx, Ny, Nz, Nl);
  Nj = dimensions.nj;
  Nyc = dimensions.nyc;
  Naky = dimensions.naky;
  Nakx = dimensions.nakx;
  NakyNakx = dimensions.compact_plane;
  NakyNakxNz = dimensions.compact_slab;
  NxNyc = dimensions.nxnyc;
  NxNy = dimensions.nxny;
  NxNycNz = dimensions.nxnycnz;
  NxNyNz = dimensions.nxnynz;
  NxNz = dimensions.nxnz;
  NycNz = dimensions.nycnz;
  positive_grid_size(pars->nm_in, "nhermite");
  positive_grid_size(pars->nspec_in, "nspecies");
  positive_grid_size(nprocs, "nprocs");
  if (iproc < 0 || iproc >= nprocs) throw GridSizeError("rank is outside [0, nprocs)");

  ky              = nullptr;  kx              = nullptr;  kz              = nullptr;
  ky_h            = nullptr;  kx_h            = nullptr;  kz_h            = nullptr;
  kx_outh         = nullptr;
  kz_outh         = nullptr;  kpar_outh       = nullptr;  kzp             = nullptr;
  y_h             = nullptr;  x_h             = nullptr;
  theta0_h        = nullptr;  th0             = nullptr;  z_h             = nullptr;
  m0_h            = nullptr;  phasefac_ntft   = nullptr;  phasefacminus_ntft = nullptr;
  iKx             = nullptr;  x               = nullptr;
  kxstar          = nullptr;  kxbar_ikx_new   = nullptr;  kxbar_ikx_old   = nullptr;
  phasefac_exb    = nullptr;  phasefacminus_exb = nullptr; 
  ncclComm        = nullptr;  ncclComm_s      = nullptr;  ncclComm_m      = nullptr;  ncclComm_m0 = nullptr;


  Nspecies = pars->nspec_in;
  Nspecies_glob = Nspecies;
  Nm = pars->nm_in;
  Nm_glob = pars->nm_in;
  is_lo = 0;
  is_up = Nspecies;
  m_lo = 0;
  m_up = Nm;
  m_ghost = 0;
  nprocs_s = 1;
  nprocs_m = 1;
  iproc_m = 0;
  iproc_s = 0;

  // compute parallel decomposition
  if(nprocs>1) {
    // prioritize species decomp
    if(nprocs<=Nspecies) {
      assert((Nspecies%nprocs == 0) && "nprocs <= nspecies, so nspecies must be an integer multiple of nprocs\n");
      // this is now the local Nspecies on this proc
      Nspecies = Nspecies/nprocs;
      nprocs_s = nprocs;
      nprocs_m = 1;
      iproc_s = iproc;
      iproc_m = 0;
      is_lo = iproc*Nspecies;
      is_up = (iproc+1)*Nspecies;

      m_lo = 0;
      m_up = Nm;

    } else { // decomp in species and hermite
      assert((nprocs%Nspecies == 0) && "nprocs > nspecies, so nprocs must be an integer multiple of nspecies\n");
      nprocs_s = Nspecies;
      nprocs_m = nprocs/Nspecies;
      iproc_s = iproc/nprocs_m;
      iproc_m = iproc%nprocs_m;

      // this is now the local Nspecies on this proc
      Nspecies = 1;
      is_lo = iproc_s*Nspecies;
      is_up = (iproc_s+1)*Nspecies; // is_up is never used

      assert((Nm%nprocs_m == 0) && "Nm must be an integer multiple of nprocs_m=nprocs/nspecies\n");
      // this is now the local Nm on this proc
      Nm = Nm/nprocs_m;

      m_lo = (iproc_m    )*Nm;
      m_up = (iproc_m + 1)*Nm;

      // rhs_linear loads m +/- 2 even when slab curvature is zero. Keep its full stencil populated by sync().
      m_ghost = 2;
    }
  }

  //
  // Validate before the moment count is formed in int.
  stop_on_kernel_limits(state_index_violations(Nx, Ny, Nz, Nl, Nm, m_ghost), iproc, pars->mpcom);
  Nmoms = grid_size_int(grid_size_product(Nm, Nl), "Nl Nm");

  // The state-size check above bounds one species through its upper ghosts and the real-space grid (FS-45).
  // stop now if the heat flux's A_par term needs a Hermite moment the rank holding m = 0 does not hold (FS-55): only
  // where that term can be nonzero (A_par solved by fieldSolve, beta != 0, a ky > 0 mode); elsewhere its coefficient
  // is zero
  const bool apar_nonzero = heat_flux_apar_term_nonzero(
      apar_can_be_nonzero(field_solve_writes_apar(pars->no_fields, pars->fapar > 0., pars->all_kinetic,
                                                  pars->Boltzmann_opt == BOLTZMANN_IONS),
                          pars->beta),
      Naky);
  if (flux_moment_missing(pars->gx && pars->write_fluxes, apar_nonzero, Nm_glob, Nm, m_ghost)) {
    fprintf(stderr, "ERROR (rank %d): fluxes = true with A_par (fapar = %g, beta = %g) needs Hermite moment m = %d on "
                    "the rank holding m = 0, which holds m = 0 .. %d only: nhermite = %d is split over %d ranks (%d "
                    "moment per rank). Use at most %d ranks in m (nprocs/nspecies, a divisor of nhermite), or "
                    "fluxes = false.\n",
            iproc, pars->fapar, pars->beta, kDiagnosticHermiteReach, Nm + m_ghost - 1, Nm_glob, nprocs_m, Nm,
            hermite_ranks_holding_reach(Nm_glob));
    // every rank flushes before aborting, so that an earlier abort cannot silence another rank's message
    fflush(stderr);
    MPI_Abort(pars->mpcom, 1);
  }
  size_G = grid_size_bytes(sizeof(cuComplex),
      grid_size_product(NakyNakxNz, Nl, std::uint64_t(Nm) + 2ULL * m_ghost), "G with both ghost blocks");
  // kz is defined without the factor of gradpar
  
  checkCuda(cudaGetLastError());
  checkCuda(cudaDeviceSynchronize());

  kx_outh   = (float*) malloc(sizeof(float) * Nakx       );
  cudaMalloc     ( (void**) &kzm,       sizeof(int)   * Nz       );
  cudaMalloc     ( (void**) &kzp,       sizeof(float) * Nz       );
  kz_outh   = (float*) malloc(sizeof(float) * Nz       );
  kpar_outh = (float*) malloc(sizeof(float) * Nz       );
  theta0_h  = (float*) malloc(sizeof(float) * Nx       ); 
  kx_h      = (float*) malloc(sizeof(float) * Nx       ); 
  ky_h      = (float*) malloc(sizeof(float) * Nyc      );
  kz_h      = (float*) malloc(sizeof(float) * Nz       );
  cudaMalloc     ( (void**) &kx,        sizeof(float) * Nx       );
  checkCuda(cudaMemset(kx, 0., sizeof(float)*Nx));
  cudaMalloc     ( (void**) &th0,       sizeof(float) * Nx       );
  cudaMalloc     ( (void**) &ky,        sizeof(float) * Nyc      );
  checkCuda(cudaMemset(ky, 0., sizeof(float)*Nyc));
  cudaMalloc     ( (void**) &kz,        sizeof(float) * Nz       );
  x_h      = (float*) malloc(sizeof(float) * Nx       ); 
  y_h      = (float*) malloc(sizeof(float) * Ny       );
  z_h      = (float*) malloc(sizeof(float) * Nz       );
  cudaMalloc     ( (void**) &x,        sizeof(float) * Nx       );
  if (pars->nonTwist) {
    m0_h   = (int*)   malloc(sizeof(int) * Nyc * Nz );
    if (!pars->linear) {      
      cudaMalloc     ( (void**) &phasefac_ntft,       sizeof(cuComplex) * Nx * Nyc * Nz);
      cudaMalloc     ( (void**) &phasefacminus_ntft,  sizeof(cuComplex) * Nx * Nyc * Nz);
      cudaMalloc     ( (void**) &iKx,                 sizeof(cuComplex) * Nx * Nyc * Nz);
    }
  }
  if (pars_->ExBshear) {
    cudaMalloc     ( (void**) &phasefac_exb,   sizeof(cuComplex) * Nx * Nyc);
    cudaMalloc     ( (void**) &phasefacminus_exb,   sizeof(cuComplex) * Nx * Nyc);
    cudaMalloc     ( (void**) &kxstar,         sizeof(double) * Nx * Nyc);
    cudaMalloc     ( (void**) &kxbar_ikx_new,  sizeof(int) * Nx * Nyc);
    cudaMalloc     ( (void**) &kxbar_ikx_old,  sizeof(int) * Nx * Nyc);
  }

  checkCuda(cudaGetLastError());

  
  setdev_constants(Nx, Ny, Nyc, Nz, Nspecies, Nm, Nl, Nj, pars_->Zp, is_lo, is_up, m_lo, m_up, m_ghost, pars_->nm_in);

  checkCuda(cudaDeviceSynchronize());

  // NCCL communicators, only for a multi-rank run (see the invariant at the ncclComm members in grids.h). ncclComm is
  // the one bootstrapped communicator; the others are ncclCommSplit children of it, which share its resources
  // (channels, buffers, proxy thread) when every rank is on one node (why: grids.h). NCCL shares them only if the
  // parent was created with splitShare = 1: the parent's config decides, and the children inherit it (config nullptr).
  // Needs NCCL >= 2.18 (RCCL: ROCm >= 6.0).
  if(nprocs > 1) {
    DEBUGPRINT("Initializing NCCL comms...\n");
    ncclUniqueId ncclId;
    if(iproc == 0) ncclGetUniqueId(&ncclId);
    MPI_Bcast((void *)&ncclId, sizeof(ncclId), MPI_BYTE, 0, MPI_COMM_WORLD);
    MPI_Comm node_comm;  // this rank's node: the ranks that share its memory
    MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, iproc, MPI_INFO_NULL, &node_comm);
    int node_ranks;
    MPI_Comm_size(node_comm, &node_ranks);
    MPI_Comm_free(&node_comm);
    ncclConfig_t config = NCCL_CONFIG_INITIALIZER;
    config.splitShare = (node_ranks == nprocs) ? 1 : 0;
    checkCuda(ncclCommInitRankConfig(&ncclComm, nprocs, ncclId, iproc, &config));
    // ncclCommSplit is collective over ncclComm, so every rank makes each split, in this order. A color selects a
    // child's ranks and its key, unique within the color, is the rank in the child (iproc = proc(iproc_m, iproc_s)):
    //   ncclComm_s, per species block: color iproc_s, rank iproc_m, size nprocs_m;
    //   ncclComm_m, per m block:       color iproc_m, rank iproc_s, size nprocs_s;
    //   ncclComm_m0, the ranks holding m = 0 (proc(0, iproc_s)): color 0 where iproc_m == 0, rank iproc_s; the other
    //   ranks pass NCCL_SPLIT_NOCOLOR and get a null communicator.
    checkCuda(ncclCommSplit(ncclComm, iproc_s, iproc_m, &ncclComm_s, nullptr));
    checkCuda(ncclCommSplit(ncclComm, iproc_m, iproc_s, &ncclComm_m, nullptr));
    if(nprocs_m > 1)
      checkCuda(ncclCommSplit(ncclComm, iproc_m == 0 ? 0 : NCCL_SPLIT_NOCOLOR, iproc_s, &ncclComm_m0, nullptr));
    else
      ncclComm_m0 = ncclComm;
    DEBUGPRINT("Finished initializaing NCCL comms.\n");
  }

  // Collectively negotiate and cache GX_MGPU_GRAPH and GX_MGPU_OVERLAP across all ranks before any
  // Solver/Nonlinear/StepDt/Timestepper is constructed, so asymmetric env vars across ranks never diverge.
  mgpu_graph_enabled = StepGraph::multi_rank_enabled();
  mgpu_overlap_enabled = MomentsG::overlap_enabled();
  if (nprocs > 1) {
    int mpi_init = 0;
    MPI_Initialized(&mpi_init);
    MPI_Comm comm = (pars->mpcom != MPI_COMM_NULL) ? pars->mpcom : MPI_COMM_WORLD;
    if (mpi_init && comm != MPI_COMM_NULL) {
      int local_votes[4] = {
        mgpu_graph_enabled ? 1 : 0,
        mgpu_overlap_enabled ? 1 : 0,
        mgpu_graph_enabled ? 0 : 1,
        mgpu_overlap_enabled ? 0 : 1,
      };
      int agreed_votes[4] = {0, 0, 0, 0};
      MPI_Allreduce(local_votes, agreed_votes, 4, MPI_INT, MPI_MIN, comm);
      mgpu_graph_enabled = (agreed_votes[0] != 0);
      mgpu_overlap_enabled = (agreed_votes[1] != 0);
      if (iproc == 0 && agreed_votes[0] == 0 && agreed_votes[2] == 0) {
        fprintf(stderr,
                "Warning: GX_MGPU_GRAPH differs across MPI ranks; collectively disabling multi-rank StepGraph capture.\n");
      }
      if (iproc == 0 && agreed_votes[1] == 0 && agreed_votes[3] == 0) {
        fprintf(stderr,
                "Warning: GX_MGPU_OVERLAP differs across MPI ranks; collectively disabling multi-GPU overlap.\n");
      }
    }
  }
}
 catch (const GridSizeError& error) {
  fprintf(stderr, "ERROR (rank %d): %s\n", pars->iproc, error.what());
  fflush(stderr);
  MPI_Abort(pars->mpcom, 1);
  std::abort();
}

Grids::~Grids() {
  if (kx)              cudaFree(kx);
  if (ky)              cudaFree(ky);
  if (kz)              cudaFree(kz);
  if (kzm)             cudaFree(kzm);
  if (kzp)             cudaFree(kzp);
  if (th0)             cudaFree(th0);
  if (phasefac_ntft)        cudaFree(phasefac_ntft);
  if (phasefacminus_ntft)   cudaFree(phasefacminus_ntft);
  if (phasefac_exb)         cudaFree(phasefac_exb);
  if (phasefacminus_exb)         cudaFree(phasefacminus_exb);
  if (iKx)	       cudaFree(iKx);
  if (x)               cudaFree(x);
  if (kxstar)          cudaFree(kxstar);
  if (kxbar_ikx_new)   cudaFree(kxbar_ikx_new);
  if (kxbar_ikx_old)   cudaFree(kxbar_ikx_old);
  
  if (kpar_outh)       free(kpar_outh);
  if (kz_outh)         free(kz_outh);
  if (kx_outh)         free(kx_outh);
  if (kx_h)            free(kx_h);
  if (ky_h)            free(ky_h);
  if (kz_h)            free(kz_h);
  if (x_h)             free(x_h);
  if (y_h)             free(y_h);
  if (z_h)             free(z_h);
  if (m0_h)            free(m0_h);
  if (theta0_h)        free(theta0_h); 
 
  // The split children before their parent, in one order on every rank (ncclCommDestroy is an intra-node collective)
  if(nprocs > 1) {
    if(nprocs_m > 1 && iproc_m == 0) ncclCommDestroy(ncclComm_m0);
    ncclCommDestroy(ncclComm_m);
    ncclCommDestroy(ncclComm_s);
    ncclCommDestroy(ncclComm);
  }
}

void Grids::init_ks_and_coords()
try {
  grid_laguerre_table_elements(Nl, Nj);
  // initialize k arrays
  int Nmax = max(max(Nx, Nyc), Nz);
  int nt = min(32, Nmax);
  int nb = 1 + (Nmax-1)/nt;

  kInit <<<nb, nt>>> (kx, ky, kz, kzm, kzp, pars_->x0, pars_->y0, pars_->Zp, pars_->dealias_kz);

  CP_TO_CPU (kx_h, kx, sizeof(float)*Nx);
  CP_TO_CPU (ky_h, ky, sizeof(float)*Nyc);
  CP_TO_CPU (kz_h, kz, sizeof(float)*Nz);

  // If this is a restarted run, should get kxstar from the restart file
  // otherwise:
  if (pars_->ExBshear) {
    int nn1, nt1, nb1, nn2, nt2, nb2, nt3, nb3;
    nn1 = Nyc;       nt1 = min(32, nn1);     nb1 = 1 + (nn1-1)/nt1;
    nn2 = Nx;        nt2 = min(16, nn2);     nb2 = 1 + (nn2-1)/nt2;
                     nt3 = 1;                nb3 = 1;
    dB = dim3(nt1, nt2, nt3);
    dG = dim3(nb1, nb2, nb3);
    check_launch_grid(dG, "Grids init_kxstar_kxbar_phasefac (grids.cu)", iproc, pars_->mpcom);
    init_kxstar_kxbar_phasefac <<< dG, dB >>> (kxstar, kxbar_ikx_new, kxbar_ikx_old, phasefac_exb, phasefacminus_exb, kx); // Do we really need th0 here? // JFP
  }
  
  if (Nx<4) {
    // Nakx = 1 (kx = 0 alone is evolved): kx_outh has 1 entry, not Nx
    for (int i=0; i<Nakx; i++) kx_outh[i] = kx_h[i];
  } else {    
    kx_outh[Nakx/2] = 0.;
    for (int i=1; i<Nakx/2+1; i++) {
      kx_outh[Nakx/2 + i] = kx_h[i];
      kx_outh[Nakx/2 - i] = kx_h[Nx-i];
    }
    /*
    for (int i=0; i<Nx; i++) {
      printf("kx_h[%d] = %f \t",i,kx_h[i]);
    }
    printf("\n");
    for (int i = 0; i < Nakx; i++) {
      printf("kx_outh[%d] = %f \t",i, kx_outh[i]);
    }
    */
  }

  if (Nz>1) {
    for (int i = 0; i < Nz ; i++) kz_outh[i] = kz_h[ (i + Nz/2 + 1) % Nz ];
  } else {
    for (int i = 0; i < Nz ; i++) kz_outh[i] = kz_h[ i ];
  }
  
  // define the y coordinate
  y_h[0] = 0.;
  for (int i = 1; i < Ny ; i++) y_h[i] = y_h[i-1] + (float) 2*M_PI*(pars_->y0)/Ny;

  // Could define a variable that keeps track of y(t) when there is ExB shear but it can be derived from what is
  // already written
  
  // define the x coordinate
  x_h[0] = 0.;
  for (int i = 1; i < Nx ; i++) x_h[i] = x_h[i-1] + (float) 2*M_PI*(pars_->x0)/Nx;

  // define the z coordinate
  for(int k=0; k<Nz; k++) {
    z_h[k] = 2.*M_PI *pars_->Zp *(k-Nz/2)/Nz;
  }

  LaguerreTransform * laguerre = new LaguerreTransform(this, 1);
  // Estimate v_parallel_max conservatively
  vpar_max = 2.0 * sqrtf( Nm_glob );
  muB_max = laguerre->get_vmax();
  muB_maxJ = laguerre->get_vmax_J();
  kx_max = kx_h[(Nx-1)/3];
  ky_max = ky_h[(Ny-1)/3];
  kz_max = kz_h[Nz/2];
  kperp_min = evolved_kperp_min(Nakx, Naky, kx_h, ky_h);
  delete laguerre;
} catch (const GridSizeError& error) {
  fprintf(stderr, "ERROR (rank %d): %s\n", iproc, error.what());
  fflush(stderr);
  MPI_Abort(pars_->mpcom, 1);
  std::abort();
}
