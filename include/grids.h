#pragma once
#include "gpu_defs.h"
#include "parameters.h"
#include "device_funcs.h"
#include "get_error.h"
#include "compact_modes.h"

class Grids {

 public:
  Grids() = default;
  Grids(Parameters* pars);
  ~Grids();
  void init_ks_and_coords();

  int Nx = 0;
  int Ny = 0;
  int Nz = 0;
  int Nspecies = 0; 
  int Nspecies_glob = 0;
  int Nm = 0;
  int Nm_glob = 0;
  int Nl = 0;
  int Nj = 0;
  int Nyc = 0;
  int Naky = 0;
  int Nakx = 0;
  int NakyNakx = 0;
  int NakyNakxNz = 0;
  int NxNyc = 0;
  int NxNy = 0;
  int NxNycNz = 0;
  int NxNyNz = 0;
  int NxNz = 0;
  int NycNz = 0;
  int Nmoms = 0;
  size_t size_G = 0;
  int * kzm = nullptr;  
  float * ky = nullptr;       float * kx = nullptr;    float * kz = nullptr;    float * kxs = nullptr;
  float * ky_h = nullptr;     float * kx_h = nullptr;  float * kz_h = nullptr;  float * kzp = nullptr;
  float * kx_outh = nullptr;  float * kz_outh = nullptr;
  float * kpar_outh = nullptr;
  float *y_h = nullptr, *x_h = nullptr, *z_h = nullptr;
  int * m0_h = nullptr;
  cuComplex * phasefac_ntft = nullptr;
  cuComplex * phasefacminus_ntft = nullptr;
  cuComplex * iKx = nullptr;
  float * x = nullptr;
  cuComplex * phasefac_exb = nullptr;
  cuComplex * phasefacminus_exb = nullptr;
  double * kxstar = nullptr;
  int * kxbar_ikx_new = nullptr, * kxbar_ikx_old = nullptr;

  
  float * theta0_h = nullptr;
  float * th0 = nullptr; 
  float Zp = 0.0f;
  float kx_max = 0.0f, ky_max = 0.0f, kz_max = 0.0f, vpar_max = 0.0f, muB_max = 0.0f, muB_maxJ = 0.0f;
  int m0_max = 0;
  float kperp_min = 0.0f; // grid-wavenumber bound of k_perp over the evolved axes; 0 if none (evolved_kperp_min, kperp_min.h)

  // Communicators over all ranks, one species' ranks (_s), one m block's ranks (_m) and the m = 0 ranks (_m0, set only
  // where iproc_m == 0; an alias of ncclComm when nprocs_m == 1). They exist only when nprocs > 1 and are null
  // otherwise, so a single-rank run never calls NCCL. Every NCCL call must therefore be reachable only when
  // nprocs > 1 (nprocs_m > 1 and nprocs_s > 1 imply it). _s, _m and _m0 are ncclCommSplit children of ncclComm, and
  // share its resources (splitShare) only when every rank is on one node: NCCL caps a sharing child's channels at the
  // parent's (NCCL 2.30.7 src/graph/connect.cc:494-519), and a multi-node parent has fewer than an intra-node child
  // would choose (measured: np8 w7x on 2 nodes, ncclComm_s 24 -> 8 channels, 0.4-1.5% slower per step).
  ncclComm_t ncclComm = nullptr, ncclComm_s = nullptr, ncclComm_m = nullptr, ncclComm_m0 = nullptr;

  int iproc = 0, nprocs = 1;
  int iproc_m = 0, nprocs_m = 1;
  int iproc_s = 0, nprocs_s = 1;
  int is_lo = 0, is_up = 0;
  int m_lo = 0, m_up = 0;
  int m_ghost = 0;

  // Collectively negotiated and cached multi-GPU runtime switches (GX_MGPU_GRAPH, GX_MGPU_OVERLAP).
  // Resolved via MPI_Allreduce(..., MPI_MIN) across pars->mpcom during Grids construction when nprocs > 1
  // so every rank agrees before Solver, Nonlinear, StepDt, and StepGraph are configured.
  bool mgpu_graph_enabled = false;
  bool mgpu_overlap_enabled = true;

  int proc(int iproc_m_in, int iproc_s_in) { return iproc_m_in + nprocs_m*iproc_s_in; };
  int procLeft() {return proc(iproc_m-1, iproc_s);}
  int procRight() {return proc(iproc_m+1, iproc_s);}
  int procLeft2() {return proc(iproc_m-2, iproc_s);}
  int procRight2() {return proc(iproc_m+2, iproc_s);}

  dim3 dB{}, dG{};

  /* Flow shear arrays*/
  //  float * kx_shift ;
  //  int * jump ;
  
 private:
  Parameters * pars_ = nullptr; 
};

