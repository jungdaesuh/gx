#pragma once
#include "gpu_defs.h"
#include "get_error.h"

#define DEBUGPRINT(_fmt, ...)  if (pars->debug) fprintf(stderr, "[file %s, line %d]: " _fmt, __FILE__, __LINE__, ##__VA_ARGS__)
#define DEBUG_PRINT(_fmt, ...)  if (pars_->debug) fprintf(stderr, "[file %s, line %d]: " _fmt, __FILE__, __LINE__, ##__VA_ARGS__)

#define CP_ON_GPU(to, from, isize) checkCuda(cudaMemcpy(to, from, isize, cudaMemcpyDeviceToDevice))
#define CP_ON_GPU_ASYNC(to, from, isize, stream) checkCuda(cudaMemcpyAsync(to, from, isize, cudaMemcpyDeviceToDevice, stream))
#define CP_TO_GPU(gpu, cpu, isize) checkCuda(cudaMemcpy(gpu, cpu, isize, cudaMemcpyHostToDevice))
#define CP_TO_CPU(cpu, gpu, isize) checkCuda(cudaMemcpy(cpu, gpu, isize, cudaMemcpyDeviceToHost))

#define CUDA_DEBUG(_fmt, ...) if (pars->debug) fprintf(stderr, "[file %s, line %d]: " _fmt, __FILE__, __LINE__, ##__VA_ARGS__, cudaGetErrorString(cudaGetLastError()))

#define ERR(e) {printf("Error: %s. See file: %s, line %d\n", nc_strerror(e),__FILE__,__LINE__); exit(2);}

#define NC_SUCCESS 0
#define NC_ERR( expr ) {\
  int retval = (expr);\
  if ( retval != NC_SUCCESS ) {\
    fprintf(stderr, "NetCDF Error: %s (retval = %d) in \"%s\" at %s:%d \n", nc_strerror(retval), static_cast<unsigned int>(retval), #expr, __FILE__, __LINE__);\
    exit(2);\
  }\
}

#include "species.h"
// #include <cufft.h>
#include <string>
#include <vector>
#include <limits>
#include <mpi.h>

#define ANSI_COLOR_RED     "\x1b[31m"
#define ANSI_COLOR_GREEN   "\x1b[32m"
#define ANSI_COLOR_BLUE    "\x1b[34m"
#define ANSI_COLOR_MAGENTA "\x1b[35m"
#define ANSI_COLOR_RESET   "\x1b[0m"

enum class inits {density, upar, tpar, tperp, qpar, qperp, all};
enum class stirs {density, upar, tpar, tperp, qpar, qperp, ppar, pperp};
enum class Tmethod {sspx2, sspx3, rk3, rk4, k10, eigensolver};
enum class Closure {none, beer42, smithperp, smithpar};
// How file-based geometries obtain bgrad = gradpar dln(B)/dz: "spectral" (default, stock GX periodic FFT
// of bmag) or "analytic" (file-supplied bgrad when present, else Geometry's per-source BgradFallback).
enum class BgradOption {spectral, analytic};
	       
	       
#define SOURCE_DEFAULT 0 // source = "default": no external source
#define PHIEXT 1

#define BOLTZMANN_IONS 1
#define BOLTZMANN_ELECTRONS 2

class NcDims;

class Parameters {

 public:
  Parameters(int iproc=0, int nprocs=1, MPI_Comm mpcom=MPI_COMM_WORLD);
  ~Parameters(void);
  
  int iproc, nprocs;
  MPI_Comm mpcom;
  // netCDF output through MPI-IO (nc_create_par, NC_COLLECTIVE). Only the standalone main sets it false (one rank,
  // after gx_init_file_io; ncdf.h); every other caller of the library keeps MPI-IO.
  bool parallel_io = true;
  void get_nml_vars(char* file);
  void store_ncdf(int ncid, NcDims *nc_dims);

  void init_species(specie* species);
  void set_jtwist_x0(float* shat, float gds21_left, float gds22_left, float gds21_right, float gds22_right);
  // ExBshear = g_exb != 0 unless [Physics] sets it, and ExBshear_phase = ExBshear && ExBshear_phase_input; the one owner
  // of that rule, applied by get_nml_vars and again by set_from_trinity after it sets g_exb
  void derive_exb_flags();
  // init_geo builds S_alpha_geo for these [Geometry] options (geo_option, or the legacy igeo = 0)
  bool uses_s_alpha_geo() const {
    return geo_option == "s-alpha" || geo_option == "slab" || geo_option == "const-curv" || igeo == 0;
  }
  // a flying slab: S_alpha_geo with geo_option = "slab" or the legacy slab = true (the only geometry that reads RBzeta)
  bool is_slab() const { return uses_s_alpha_geo() && (geo_option == "slab" || slab); }

  int ncresid;
  int nc_geo, nc_time, nc_rst, nc_dom, nc_diag, nc_krehm;
  int nc_expert, nc_resize, nc_con, nc_frc, nc_bz, nc_spec;
  int p_HB, p_hyper_l, p_hyper_m, p_hyper_lm, irho, nwrite, nwrite_big, navg, nsave, igeo, nreal;
  int p_hyper_z;
  int nz_in, nperiod, Zp, bishop;
  int ntheta_input; // [Dimensions] ntheta as given; nz_in becomes the number of grid points along the tube
  int nx_in, ny_in, jtwist, nm_in, nl_in, nstep, nstep_restart, nspec_in, nspec;
  int x0_mult, y0_mult, z0_mult, nx_mult, ny_mult, ntheta_mult;
  int nm_add, nl_add, ns_add;
  int forcing_index, smith_par_q, smith_perp_q, forcing_kz, forcing_k2min, forcing_k2max;
  int equilibrium_type, source_option, p_hyper, iphi00;
  int i_share;
  int iky_single, ikx_single;
  int Boltzmann_opt;
  int stages;
  int geoType, iflux, isym;
  //  int lh_ikx, lh_iky;
  int q0_dens_switch;
  // formerly part of time struct
  int trinity_timestep, trinity_iteration, trinity_conv_count, end_time;   
  
  inits initf;
  stirs stirf;
  Tmethod scheme_opt;
  Closure closure_model_opt;
  BgradOption bgrad_opt = BgradOption::spectral;
  
  float rhoc, eps, shat, qsf, rmaj, r_geo, shift, akappa, akappri, RBzeta_override;
  bool RBzeta_set; // RBzeta given in [Geometry]: I(psi) = R B_zeta / (a B_ref) for a flying slab
  bool rhoc_set;   // rhoc = r/a was supplied (input [Geometry] rhoc, the geometry file, s-alpha, Trinity), not defaulted
  bool ExBshear_set;         // ExBshear given in [Physics]; if not, it defaults to g_exb != 0, also for Trinity's g_exb
  bool ExBshear_phase_input; // ExBshear_phase as given in [Physics] (default true); it applies only with ExBshear
  float tri, tripri, drhodpsi, kxfac, cfl, phi_ext, scale, tau_fac;
  float ti_ov_te, beta, g_exb, s_hat_input, beta_prime_input, init_amp;
  float pvg_factor; // [Physics] scale of the parallel-velocity-gradient drive of g_exb (1 = physical, 0 = off)
  float g_pvg() const { return pvg_factor*g_exb; } // shear rate of that drive
  float x0, y0, z0, dt, dt_max, dt_min, fixed_dt;
  float fphi, fapar, fbpar, kpar_init;
  int ikpar_init;
  float densfac, uparfac, tparfac, tprpfac, qparfac, qprpfac;
  float forcing_amp, pos_forcing_amp, neg_forcing_amp, nu_ei, eta, D_hyper;
  float nu_hyper_l, nu_hyper_m, nu_hyper_lm;
  float nu_hyper_z;
  float D_HB, w_osc;
  float high_cutoff;
  float margin_cpu_time;
  //  float NLdensfac, NLuparfac, NLtparfac, NLtprpfac, NLqparfac, NLqprpfac;
  float vtmax, tzmax, etamax, vtmin;
  float delrho, p_prime_input, invLp_input, alpha_input;
  // reference values for T3D, from the geometry file when it has them; NaN records "not supplied"
  float B_ref = std::numeric_limits<float>::quiet_NaN(), a_ref = std::numeric_limits<float>::quiet_NaN();
  float grhoavg = std::numeric_limits<float>::quiet_NaN(), surfarea = std::numeric_limits<float>::quiet_NaN();
  float t_max, t_add;
  float zero_shat_threshold;

  // Opt-in direct matrix-free linear eigensolver ([Eigensolver] section; used only when scheme == "eigensolver").
  float eig_tol = 1.0e-5f;
  float eig_tau = 0.0f;       // 0 => auto-computed from RK4 CFL dt
  int eig_krylov_dim = 0;     // 0 => auto (up to 32)
  int eig_keep_dim = 0;       // 0 => auto
  int eig_max_restarts = 20;
  int eig_nev = 1;
  bool eig_allow_partial_restart = false;

  unsigned int random_seed;

  // parameters for KREHM system
  bool krehm;
  float rho_s, rho_i, d_e, zt;
  bool harris_sheet;
  bool periodic_equilibrium;
  bool island_coalesce;
  float k0; 
  bool gaussian_tube;
  float kc; 
  bool random_gaussian;

  specie *species_h;
  // global index of the main ion species for e-i collisions, -1 if none: the first kinetic ion in input order, so
  // the electrons' place in the list does not matter, but with several ion species the main ion must be listed first
  int main_ion;
  float ne, Te;

  bool snyder_electrons;
  bool all_kinetic, gx, add_Boltzmann_species, random_init;
  bool gaussian_init;
  float gauss_env_const_coeff, gauss_env_sin_coeff;
  float gaussian_width;
  // Diagnostics that GX does not implement and never reads from the input; the output records them as false.
  bool write_all_kmom = false, write_xymom = false, write_all_xymom = false, write_all_avgz = false;
  bool zero_shat;
  bool nonTwist;
  
  bool write_avg_zvE = false, write_avg_zkxvEy = false, write_avg_zkden = false, write_avg_zkUpar = false;
  bool write_avg_zkTpar = false, write_avg_zkTperp = false, write_avg_zkqpar = false;

  bool write_vEy = false, write_kxvEy = false, write_kden = false, write_kUpar = false, write_kTpar = false;
  bool write_kTperp = false, write_kqpar = false;

  bool write_xyvEx = false, write_xyvEy = false, write_xykxvEy = false, write_xyden = false, write_xyUpar = false;
  bool write_xyTpar = false, write_xyTperp = false, write_xyqpar = false;
  bool write_xyPhi = false;
  bool write_xyApar = false;
  bool write_rh = false, write_phi = false, write_eigenfuncs = false, write_pzt = false, write_phi_kpar = false;

  bool nonlinear_mode, linear, local_limit, hyper, HB_hyper;
  bool hyperz;
  bool slab, hypercollisions_const, hypercollisions_kz;
  bool write_omega, restart, restart_if_exists, save_for_restart, restart_with_perturb, append_on_restart;
  bool fixed_amplitude, write_fields;
  bool collisions, domain_change;
  bool const_curv;
  bool ExBshear;
  bool nlpm_kxdep;
  bool debug, init_single, boundary_option_periodic, forcing_init, no_fields; 
  bool init_electrons_only;
  bool nlpm_test;
  bool low_b;
  bool no_nonlin_dens_cross_term;
  bool diagnosing_kzspec;
  bool write_l_spectrum, write_h_spectrum, write_lh_spectrum, repeat;
  bool new_style;
  bool write_moms, write_fluxes;
  bool write_free_energy, diagnosing_moments, diagnosing_pzt;
  bool qprp0_switch;
  bool no_zderiv;
  bool dealias_kz;
  bool hegna;  // bb6126 - hegna test
  bool ei_colls, coll_conservation;
  bool efit_eq, dfit_eq, gen_eq, ppl_eq, local_eq, idfit_eq, chs_eq, transp_eq, gs2d_eq;
  //  bool tpar_omegad_corrections, tperp_omegad_corrections, qpar_gradpar_corrections ;
  //  bool qpar_bgrad_corrections, qperp_gradpar_corrections, qperp_bgrad_corrections ;
  bool use_NCCL;
  bool use_fft_callbacks;
  bool long_wavelength_GK;
  bool ExBshear_phase;
  float damp_ends_widthfrac, damp_ends_amp;

  char *scan_type;
  char * *nlpm_option;
  char run_name[1255];

  int specs[1]; // dims for netcdf species variable arrays
  size_t is_start[1], is_count[1]; 


  
  std::string Btype;
  std::string code_info;
  
  std::string restart_from_file, restart_to_file;
  
  std::string scheme, forcing_type, init_field, stir_field;
  std::string closure_model, boundary, source;

  std::string geo_option;
  std::string bgrad_option = "spectral";
  std::string geofilename;
  std::string eqfile;

 private:

  float get_real (int ncid, const char varname[]); 
  int   getint   (int ncid, const char varname[]); 
  bool  getbool  (int ncid, const char varname[]); 
  void  putint   (int ncid, const char varname[], int val);
  void  put_real (int ncid, const char varname[], float val); 
  void  putbool  (int ncid, const char varname[], bool val);
  void  putspec (int ncid, int m, specie* val);
  bool initialized;
};

