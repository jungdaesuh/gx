#include "parameters.h"
#include "grid_sizes.h"
#include "ncdf.h"
#include <netcdf.h>
#include <netcdf_par.h>
#include "toml.hpp"
#include "toml_input.h"
#include <iostream>
#include <cmath>
#include <limits>
#include "version.h"
#include <unistd.h>
using namespace std;

Parameters::Parameters(int iproc_in, int nprocs_in, MPI_Comm mpcom_in) {
  initialized = false;

  iproc = iproc_in;
  nprocs = nprocs_in;
  mpcom = mpcom_in;

  // some cuda parameters (not from input file)
  int dev; 
  cudaGetDevice(&dev);
  if (false) printf("device id = %d \n",dev);
}

Parameters::~Parameters() {
  cudaDeviceSynchronize();
  if(initialized) {
    free(species_h);
  }
}


void Parameters::get_nml_vars(char* filename)
try {
  strcpy (run_name, filename);
  char nml_file[1000];
  
  strcpy(nml_file, run_name);
  strcat(nml_file, ".in");

  //printf(ANSI_COLOR_MAGENTA);

  const auto nml = toml::parse(nml_file);
  const toml_input::table root{nml, ""};

  //repeat = toml::find_or <bool> (nml, "repeat",  false);  
  debug  = toml_input::find_or <bool> (root, "debug",   false);

  char default_restart_filename[1000];
  strcpy(default_restart_filename, filename);
  strcat(default_restart_filename, ".restart.nc");

  auto tnml = root;

  //
  // This next line seems to be completely superfluous!
  //
  tnml = root;
  if (nml.contains("Dimensions")) tnml = {toml::find(nml, "Dimensions"), "Dimensions"};
  
  nz_in    = toml_input::find_or <int> (tnml, "ntheta",    32);
  ny_in    = toml_input::find_or <int> (tnml, "ny",        0);
  nx_in    = toml_input::find_or <int> (tnml, "nx",        0);
  int nky_in   = toml_input::find_or <int> (tnml, "nky",       0);
  int nkx_in   = toml_input::find_or <int> (tnml, "nkx",       0);
  nm_in    = toml_input::find_or <int> (tnml, "nhermite",  4);
  nl_in    = toml_input::find_or <int> (tnml, "nlaguerre", 2);
  nspec_in = toml_input::find_or <int> (tnml, "nspecies",  1);
  nperiod  = toml_input::find_or <int> (tnml, "nperiod",   1);

  assert((ny_in > 0 || nky_in > 0) && "must set ny or nky");
  if(nky_in > 0 && ny_in > 0) assert((nky_in == 1 + (ny_in-1)/3) && "nky and ny have been set inconsistenly. only one of these needs to be set.");
  else if(nky_in > 0) ny_in = grid_ny_from_nky(nky_in);

  assert((nx_in > 0 || nkx_in > 0) && "must set nx or nkx");
  if(nkx_in > 0 && nx_in > 0) assert((nkx_in == 1 + 2*((nx_in-1)/3)) && "nkx and nx have been set inconsistenly. only one of these needs to be set.");
  else if(nkx_in > 0) nx_in = grid_nx_from_nkx(nkx_in);
  
  positive_grid_size(nx_in, "nx");
  positive_grid_size(ny_in, "ny");
  positive_grid_size(nz_in, "ntheta");
  positive_grid_size(nm_in, "nhermite");
  positive_grid_size(nl_in, "nlaguerre");
  positive_grid_size(nspec_in, "nspecies");
  const int period_segments = grid_period_segments(nperiod);
  // NRM: are these warnings still needed?
  //if (nx_in<4) {printf("Warning: Behavior is not guaranteed for nx = %d \n",nx_in);}
  //if (ny_in<4) {printf("Warning: Behavior is not guaranteed for ny = %d \n",ny_in);}

  tnml = root;
  if (nml.contains("Domain")) tnml = {toml::find(nml, "Domain"), "Domain"};
  y0       = toml_input::find_or <float>       (tnml, "y0",          10.0  );
  x0       = toml_input::find_or <float>       (tnml, "x0",          -1.0  );
  z0       = toml_input::find_or <float>       (tnml, "z0",           1.0  );
  jtwist   = toml_input::find_or <int>         (tnml, "jtwist",      -1000 );
  Zp       = toml_input::find_or <int>         (tnml, "zp",           period_segments );
  // possible values of boundary are:
  // "linked": twist-and-shift BC, with generalization for non-axisymmetric geometry (Martin et al 2018)
  // "forced periodic" (or simply "periodic"): use periodic BCs with no cutting of flux tube
  // "exact periodic": cut flux tube at a location where gds21 = 0, and then use periodic BCs (currently for VMEC geometry only)
  // "continuous drifts": cut flux tube at a location where gbdrift0 = 0, and then use (generalized) twist-and-shift BC (currently for VMEC geometry only)
  // "fix aspect": cut flux tube at a location where y0/x0 takes the desired value, and then use (generalized) twist-and-shift BC (VMEC geometry only)
  boundary = toml_input::find_or <std::string> (tnml, "boundary", "linked" );
  nonTwist = toml_input::find_or <bool>        (tnml, "nonTwist", false);
  long_wavelength_GK = toml_input::find_or <bool>   (tnml, "long_wavelength_GK",   false ); // JFP, long wavelength GK limit where bs = 0, except in quasineutrality where 1 - Gamma0(b) --> b.
  zero_shat_threshold = toml_input::find_or <float>   (tnml, "zero_shat_threshold", 1e-5);
  
  tnml = root;
  if (nml.contains("Time")) tnml = {toml::find(nml, "Time"), "Time"};
  dt      = toml_input::find_or <float> (tnml, "dt",       0.05 );
  dt_max  = toml_input::find_or <float> (tnml, "dt_max",   static_cast<float>(dt) );
  dt_min  = toml_input::find_or <float> (tnml, "dt_min",   1e-7 );
  fixed_dt = toml_input::find_or <bool> (tnml, "fixed_dt", false );

  nstep   = toml_input::find_or <int>   (tnml, "nstep",   2e9 );
  nstep_restart   = toml_input::find_or <int>   (tnml, "nstep_restart",   -1 );
  scheme = toml_input::find_or <string> (tnml, "scheme",    "rk3"   );
  cfl = toml_input::find_or <float> (tnml, "cfl", 0.9);
  stages = toml_input::find_or <int>    (tnml, "stages",  10   );
  t_max = toml_input::find_or <float> (tnml, "t_max", 1.e20);
  t_add = toml_input::find_or <float> (tnml, "t_add", -1.0);
  int nwrite_time  = toml_input::find_or <int>   (tnml, "nwrite",   1000    ); // included for backwards-compat. nwrite now specified in Diagnostics
  int navg_time    = toml_input::find_or <int>   (tnml, "navg",       10    ); // included for backwards-compat. navg now specified in Diagnostics

  tnml = root;
  if (nml.contains("Eigensolver")) tnml = {toml::find(nml, "Eigensolver"), "Eigensolver"};
  eig_tol                   = toml_input::find_or <float> (tnml, "tol",                   1.0e-5f);
  eig_tau                   = toml_input::find_or <float> (tnml, "tau",                   0.0f   );
  eig_krylov_dim            = toml_input::find_or <int>   (tnml, "krylov_dim",            0      );
  eig_keep_dim              = toml_input::find_or <int>   (tnml, "keep_dim",              0      );
  eig_max_restarts          = toml_input::find_or <int>   (tnml, "max_restarts",          20     );
  eig_nev                   = toml_input::find_or <int>   (tnml, "nev",                   1      );
  eig_allow_partial_restart = toml_input::find_or <bool>  (tnml, "allow_partial_restart", false  );

  tnml = root;
  if (nml.contains("Initialization")) tnml = {toml::find(nml, "Initialization"), "Initialization"};
  init_field = toml_input::find_or <string> (tnml, "init_field", "density");
  init_amp   = toml_input::find_or <float>  (tnml, "init_amp",   1.0e-5   );
  kpar_init  = toml_input::find_or <float>  (tnml, "kpar_init",     0.0   );
  ikpar_init  = toml_input::find_or <int>  (tnml, "ikpar_init",     static_cast<int>(kpar_init)  );
  random_init     = toml_input::find_or <bool> (tnml, "random_init",     false);
  gaussian_init = toml_input::find_or <bool> (tnml, "gaussian_init", false);
  

  if( tnml.value.contains("gaussian_envelope_constant_coefficient") && !gaussian_init )
  {
      std::cerr << "WARNING: gaussian_envelope_constant_coefficient was specified, but gaussian_init was not, so this will be ignored." << std::endl;
  }
  gauss_env_const_coeff = toml_input::find_or <float> (tnml, "gaussian_envelope_constant_coefficient", 1.0);

  if( tnml.value.contains("gaussian_envelope_sine_coefficient") && !gaussian_init )
  {
      std::cerr << "WARNING: gaussian_envelope_sine_coefficient was specified, but gaussian_init was not, so this will be ignored." << std::endl;
  }
  gauss_env_sin_coeff = toml_input::find_or <float> (tnml, "gaussian_envelope_sine_coefficient", 0.0);

  if( tnml.value.contains("gaussian_width") && !gaussian_init )
  {
      std::cerr << "WARNING: gaussian_width was specified, but gaussian_init was not, so this will be ignored." << std::endl;
  }
  gaussian_width  = toml_input::find_or <float>  (tnml, "gaussian_width",     0.5   );
  
  init_electrons_only     = toml_input::find_or <bool> (tnml, "init_electrons_only",     false);
  densfac = toml_input::find_or <float> (tnml, "densfac", 1.0);
  uparfac = toml_input::find_or <float> (tnml, "uparfac", 1.0);
  tparfac = toml_input::find_or <float> (tnml, "tparfac", 1.0);
  tprpfac = toml_input::find_or <float> (tnml, "tprpfac", 1.0);
  qparfac = toml_input::find_or <float> (tnml, "qparfac", 1.0);
  qprpfac = toml_input::find_or <float> (tnml, "qprpfac", 1.0);

  random_seed = toml_input::find_or <unsigned int> (tnml, "random_seed", 22);

  if (random_init) ikpar_init = 0; 

  if (nml.contains("Restart")) tnml = {toml::find(nml, "Restart"), "Restart"};
  restart           = toml_input::find_or <bool>   (tnml, "restart",                 false  );
  restart_if_exists = toml_input::find_or <bool>   (tnml, "restart_if_exists",       false  );
  save_for_restart  = toml_input::find_or <bool>   (tnml, "save_for_restart",         true  );
  restart_to_file   = toml_input::find_or <string> (tnml, "restart_to_file", default_restart_filename);
  restart_from_file = toml_input::find_or <string> (tnml, "restart_from_file", default_restart_filename);
  restart_with_perturb = toml_input::find_or <bool> (tnml, "restart_with_perturb", false  );
  append_on_restart = toml_input::find_or <bool> (tnml, "append_on_restart", true);
  scale             = toml_input::find_or <float>  (tnml, "scale",                      1.0 );
  nsave   = toml_input::find_or <int>   (tnml, "nsave", 10000 );
  nsave = max(1, nsave);
  if (restart_if_exists) {
    if (access(restart_from_file.c_str(), F_OK) == 0) restart = true;
    else restart = false;
  }

  if (nml.contains("Dissipation")) tnml = {toml::find(nml, "Dissipation"), "Dissipation"};
  closure_model  = toml_input::find_or <string> (tnml, "closure_model", "none" );
  smith_par_q    = toml_input::find_or <int>    (tnml, "smith_par_q",        3 );
  smith_perp_q   = toml_input::find_or <int>    (tnml, "smith_perp_q",       3 );
  D_HB       = toml_input::find_or <float>  (tnml, "D_HB",          1.0   );
  w_osc      = toml_input::find_or <float>  (tnml, "w_osc",         0.0   );
  D_hyper    = toml_input::find_or <float>  (tnml, "D_hyper",       0.1   );
  nu_hyper_z = toml_input::find_or <float>  (tnml, "nu_hyper_z",    0.1 );
  nu_hyper_l = toml_input::find_or <float>  (tnml, "nu_hyper_l",    0.0   );
  nu_hyper_m = toml_input::find_or <float>  (tnml, "nu_hyper_m",    1.0   );
  nu_hyper_lm = toml_input::find_or <float> (tnml, "nu_hyper_lm",   0.0   );
  p_hyper    = toml_input::find_or <int>    (tnml, "p_hyper",         2   );
  p_hyper_z  = toml_input::find_or <int>    (tnml, "p_hyper_z",       6   );
  p_hyper_l  = toml_input::find_or <int>    (tnml, "p_hyper_l",       6   );
  p_hyper_m  = toml_input::find_or <int>    (tnml, "p_hyper_m",       fmin(20, nm_in/2) );
  p_hyper_lm = toml_input::find_or <int>    (tnml, "p_hyper_lm",      6   );
  p_HB       = toml_input::find_or <int>    (tnml, "p_HB",            2   );
  hyper      = toml_input::find_or <bool>   (tnml, "hyper",         false );
  HB_hyper   = toml_input::find_or <bool>   (tnml, "HB_hyper",      false );
  hypercollisions_const = toml_input::find_or <bool> (tnml, "hypercollisions_const", false);
  hypercollisions_kz = toml_input::find_or <bool> (tnml, "hypercollisions_kz", false);
  hypercollisions_kz = toml_input::find_or <bool> (tnml, "hypercollisions", hypercollisions_kz); // "hypercollisions" now gives hypercollisions_kz
  hyperz = toml_input::find_or <bool> (tnml, "hyperz", false);
  

  tnml = root;
  if (nml.contains("KREHM")) tnml = {toml::find(nml, "KREHM"), "KREHM"};
  
  krehm             = toml_input::find_or <bool>  (tnml, "krehm",     false );
  rho_i             = toml_input::find_or <float> (tnml, "rho_i",       1.0 );
  d_e               = toml_input::find_or <float> (tnml, "d_e",         1.0 );
  nu_ei             = toml_input::find_or <float> (tnml, "nu_ei",       0.0 );
  eta               = toml_input::find_or <float> (tnml, "eta",         0.0 );
  zt                = toml_input::find_or <float> (tnml, "zt",          1.0 );
  harris_sheet      = toml_input::find_or <bool>  (tnml, "harris_sheet", false);
  periodic_equilibrium = toml_input::find_or <bool> (tnml, "periodic_equilibrium", false);
  island_coalesce = toml_input::find_or <bool> (tnml, "island_coalesce", false);
  k0                = toml_input::find_or <float> (tnml, "k0", 10.0);
  gaussian_tube     = toml_input::find_or <bool> (tnml, "gaussian_tube", false);
  random_gaussian   = toml_input::find_or <bool> (tnml, "random_gaussian", false);
  kc                = toml_input::find_or <float> (tnml, "kc", 25.0);
  rho_s = rho_i*sqrtf(zt/2);
  if(eta>0.0) nu_ei = eta/d_e/d_e;
  // allow hypercollisions = true to give correct behavior for KREHM (which always uses const option)
  if(krehm && hypercollisions_kz) {hypercollisions_const = true; hypercollisions_kz = false;}

  tnml = root;
  if (nml.contains("Expert")) tnml = {toml::find(nml, "Expert"), "Expert"};

  // requested (kx, ky, z) points per block of the linear kernel; 0: Linear_GK chooses the launch shape for the GPU
  i_share     = toml_input::find_or <int>    (tnml, "i_share",         0 );
  if (i_share < 0) {
    if(iproc==0) printf("Error: i_share = %d is invalid; it must be 0 (chosen automatically) or a positive integer.\n", i_share);
    exit(1);
  }
  
  dealias_kz  = toml_input::find_or <bool>   (tnml, "dealias_kz",  false );
  nreal       = toml_input::find_or <int>    (tnml, "nreal",           1 );
  local_limit = toml_input::find_or <bool>   (tnml, "local_limit", false );
  init_single = toml_input::find_or <bool>   (tnml, "init_single", false );
  ikx_single  = toml_input::find_or <int>    (tnml, "ikx_single",      0 );
  iky_single  = toml_input::find_or <int>    (tnml, "iky_single",      1 );
  phi_ext     = toml_input::find_or <float>  (tnml, "phi_ext",       0.0 );
  source      = toml_input::find_or <string> (tnml, "source",  "default" );
  hegna       = toml_input::find_or <bool>   (tnml, "hegna",       false );
  use_NCCL    = toml_input::find_or <bool>   (tnml, "use_NCCL",    true );
  use_fft_callbacks    = toml_input::find_or <bool>   (tnml, "use_fft_callbacks",    false );
  damp_ends_widthfrac = toml_input::find_or <float> (tnml, "damp_ends_widthfrac", 1./8.);
  damp_ends_amp = toml_input::find_or <float> (tnml, "damp_ends_amp", 0.1);

  if( hegna ){
    printf("\nIn order to recover the Hegna model, setting nm=4, nl=2.\n");
    printf("For consistency, vnewk values should be relatively high.\n");
    nm_in = 4;
    nl_in = 2;
  }
  
  tnml = root;
  if (nml.contains("Diagnostics")) tnml = {toml::find(nml, "Diagnostics"), "Diagnostics"};

  nwrite  = toml_input::find_or <int>   (tnml, "nwrite", (long)  nwrite_time    );
  if (nwrite < 1) { // diagnostics and the non-finite check run every nwrite steps
    if(iproc==0) printf("Error: nwrite = %d is invalid; it must be an integer >= 1.\n", nwrite);
    exit(1);
  }
  navg    = toml_input::find_or <int>   (tnml, "navg",   (long)    navg_time    );
  nwrite_big  = toml_input::find_or <int>   (tnml, "nwrite_big", (long)  nwrite*100 );
  if (nwrite_big < 1) {
    if(iproc==0) printf("Error: nwrite_big = %d is invalid; it must be an integer >= 1.\n", nwrite_big);
    exit(1);
  }
  fixed_amplitude   = toml_input::find_or <bool> (tnml, "fixed_amplitude", false);
  write_omega       = toml_input::find_or <bool> (tnml, "omega",          false );
  write_free_energy = toml_input::find_or <bool> (tnml, "free_energy",    true  );
  write_fluxes      = toml_input::find_or <bool> (tnml, "fluxes",         false );
  write_moms        = toml_input::find_or <bool> (tnml, "moments",           false );
  write_fields      = toml_input::find_or <bool> (tnml, "fields",         false );
  
  tnml = root;
  if (nml.contains("Resize")) tnml = {toml::find(nml, "Resize"), "Resize"};

  domain_change = toml_input::find_or <bool> (tnml, "domain_change", false);
  z0_mult = toml_input::find_or <int> (tnml, "z0_mult", 1);  assert( (z0_mult > 0) && "z0_mult must be an integer >= 1");
  y0_mult = toml_input::find_or <int> (tnml, "y0_mult", 1);  assert( (y0_mult > 0) && "y0_mult must be an integer >= 1");
  x0_mult = toml_input::find_or <int> (tnml, "x0_mult", 1);  assert( (x0_mult > 0) && "x0_mult must be an integer >= 1");
  nx_mult = toml_input::find_or <int> (tnml, "nx_mult", 1);  assert( (nx_mult > 0) && "nx_mult must be an integer >= 1");
  ny_mult = toml_input::find_or <int> (tnml, "ny_mult", 1);  assert( (ny_mult > 0) && "ny_mult must be an integer >= 1");
  nm_add  = toml_input::find_or <int> (tnml, "nm_add" , 0);
  nl_add  = toml_input::find_or <int> (tnml, "nl_add" , 0);
  ns_add  = toml_input::find_or <int> (tnml, "ns_add" , 0);  assert( (ns_add >= 0) && "ns_add must be an integer >= 0");
  
  ntheta_mult = toml_input::find_or <int> (tnml, "nz_mult", 1);
  assert( (ntheta_mult > 0) && "ntheta_mult must be an integer >= 1");

  if (!domain_change) {
    assert ((nx_mult == 1) && "When domain_change is false, nx_mult must be 1");
    assert ((ny_mult == 1) && "When domain_change is false, ny_mult must be 1");
    assert ((ntheta_mult == 1) && "When domain_change is false, ntheta_mult must be 1");
    assert ((x0_mult == 1) && "When domain_change is false, x0_mult must be 1");
    assert ((y0_mult == 1) && "When domain_change is false, y0_mult must be 1");
    assert ((z0_mult == 1) && "When domain_change is false, z0_mult must be 1");
    assert ((nl_add == 0) && "When domain_change is false, nl_add must be 0");
    assert ((nm_add == 0) && "When domain_change is false, nm_add must be 0");
  }

  if (domain_change) {
    printf( "You are changing the simulation domain with this input file. \n");
    if (x0_mult > 1) printf("Compared to the restart file, you have increased x0 by a factor of %d \n",x0_mult);
    if (y0_mult > 1) printf("Compared to the restart file, you have increased y0 by a factor of %d \n",y0_mult);
    if (z0_mult > 1) printf("Compared to the restart file, you have increased z0 by a factor of %d \n",z0_mult);
    if (nx_mult > 1) printf("Compared to the restart file, you have increased nx by a factor of %d \n",nx_mult);
    if (ny_mult > 1) printf("Compared to the restart file, you have increased ny by a factor of %d \n",ny_mult);
    if (ntheta_mult > 1) printf("Compared to the restart file, you have increased nx ntheta a factor of %d \n",ntheta_mult);
    if (nl_add > 0) printf("Compared to the restart file, you have added %d Laguerre basis elements. \n",nl_add);
    if (nl_add < 0) printf("Compared to the restart file, you have removed %d Laguerre basis elements. \n",-nl_add);
    if (nm_add > 0) printf("Compared to the restart file, you have added %d Hermite basis elements. \n",nm_add);
    if (nm_add < 0) printf("Compared to the restart file, you have removed %d Hermite basis elements. \n",-nm_add);
    if (ns_add > 0) printf("Compared to the restart file, you have added %d species. \n",ns_add);
  }    
  
  tnml = root;
  /*
  if (nml.contains("Controls")) tnml = toml::find (nml, "Controls");
  dealias_kz = toml::find_or <bool>   (tnml, "dealias_kz",  dealias_kz   ); // included for backwards-compat. now specified in expert
  nonlinear_mode = toml::find_or <bool>   (tnml, "nonlinear_mode",    false );  linear = !nonlinear_mode; // included for backwards-compat. nonlinear_mode now specified in Physics
  closure_model  = toml::find_or <string> (tnml, "closure_model", closure_model ); // included for backwards-compat. closure_model now specified in Dissipation
  smith_par_q    = toml::find_or <int>    (tnml, "smith_par_q",   (long) smith_par_q );  // included for backwards-compat. smith_par_q now specified in Dissipation
  smith_perp_q   = toml::find_or <int>    (tnml, "smith_perp_q",  (long) smith_perp_q ); // included for backwards-compat. smith_perp_q now specified in Dissipation

  scheme = toml::find_or <string> (tnml, "scheme",    scheme   ); // included for backwards-compat. scheme now specified in Time
  stages     = toml::find_or <int>    (tnml, "stages",    (long)  stages  ); // included for backwards-compat. stages now specified in Time
  cfl        = toml::find_or <float>  (tnml, "cfl",      (double)     cfl   ); // included for backwards-compat. cfl now specified in Time
  init_field = toml::find_or <string> (tnml, "init_field", init_field); // included for backwards-compat. init_field now specified in Initialization
  init_amp   = toml::find_or <float>  (tnml, "init_amp", (double)  init_amp  ); // included for backwards-compat. init_amp now specified in Initialization
  kpar_init  = toml::find_or <float>  (tnml, "kpar_init",    (double) kpar_init   ); // included for backwards-compat. kpar_init now specified in Initialization
  ikpar_init  = toml::find_or <int>  (tnml, "ikpar_init", (long) ikpar_init  ); // included for backwards-compat. ikpar_init now specified in Initialization
  D_HB       = toml::find_or <float>  (tnml, "D_HB",        (double)  D_HB   ); // included for backwards-compat. now specified in Dissipation 
  w_osc      = toml::find_or <float>  (tnml, "w_osc",       (double)  w_osc   ); // included for backwards-compat. now specified in Dissipation
  D_hyper    = toml::find_or <float>  (tnml, "D_hyper",     (double)  D_hyper   ); // included for backwards-compat. now specified in Dissipation
  nu_hyper_l = toml::find_or <float>  (tnml, "nu_hyper_l",  (double)  nu_hyper_l   ); // included for backwards-compat. now specified in Dissipation
  nu_hyper_m = toml::find_or <float>  (tnml, "nu_hyper_m",  (double)  nu_hyper_m   ); // included for backwards-compat. now specified in Dissipation
  nu_hyper   = toml::find_or <int>    (tnml, "nu_hyper",      (long)  nu_hyper   ); // included for backwards-compat. now specified in Dissipation
  p_hyper    = toml::find_or <int>    (tnml, "p_hyper",       (long)  p_hyper   ); // included for backwards-compat. now specified in Dissipation
  p_hyper_l  = toml::find_or <int>    (tnml, "p_hyper_l",     (long)  p_hyper_l   ); // included for backwards-compat. now specified in Dissipation
  p_hyper_m  = toml::find_or <int>    (tnml, "p_hyper_m",     (long)  p_hyper_m   ); // included for backwards-compat. now specified in Dissipation  
  p_HB       = toml::find_or <int>    (tnml, "p_HB",          (long)  p_HB   ); // included for backwards-compat. now specified in Dissipation
  hyper      = toml::find_or <bool>   (tnml, "hyper",         hyper ); // included for backwards-compat. now specified in Dissipation
  HB_hyper   = toml::find_or <bool>   (tnml, "HB_hyper",      HB_hyper ); // included for backwards-compat. now specified in Dissipation
  random_init     = toml::find_or <bool> (tnml, "random_init",     random_init); // include for backwards-compat. now specified in Initialization
  init_electrons_only     = toml::find_or <bool> (tnml, "init_electrons_only",     init_electrons_only); // include for backwards-compat. now specified in Initialization
  if (random_init) ikpar_init = 0; 
  */
  
  tnml = root;
  if (nml.contains("Forcing")) tnml = {toml::find(nml, "Forcing"), "Forcing"};

  forcing_type  = toml_input::find_or <string> (tnml, "forcing_type",    "Kz" ); //Needed for Helicity Injection; forcing_type=HeliInj
  stir_field    = toml_input::find_or <string> (tnml, "stir_field", "density" ); //Needed for Helicity Injection - Field to be perturbed
  forcing_amp   = toml_input::find_or <float>  (tnml, "forcing_amp",      1.0 );
  pos_forcing_amp = toml_input::find_or <float> (tnml, "pos_forcing_amp",  1.0); //Needed for Helicity Injection - Positive Amplitude
  neg_forcing_amp = toml_input::find_or <float> (tnml, "neg_forcing_amp",  1.0); //Needed for Helicity Injection - Negative Amplitude
  forcing_index = toml_input::find_or <int>    (tnml, "forcing_index",    1   );
  forcing_init  = toml_input::find_or <bool>   (tnml, "forcing_init",   false );
  no_fields     = toml_input::find_or <bool>   (tnml, "no_fields",      false );
  forcing_kz    = toml_input::find_or <int>    (tnml, "forcing_kz",         0 ); //Needed for Helicity Injection - Mode of kz perturbed
  forcing_k2min = toml_input::find_or <int>    (tnml, "forcing_k2min",      0 ); //Needed for Helicity Injection - Minimum kperp that can be perturbed
  forcing_k2max = toml_input::find_or <int>    (tnml, "forcing_k2max",      0 ); //Needed for Helicity Injection - Maximum mode of kperp that can be perturbed

  ///////////////////////////////////////////////////////////////////////
  //
  // New way to handle Boltzmann response. 
  // 
  // Preferred: 
  //     All kinetic? Leave out iphi00 entirely; leave out add_Boltzmann_species or set add_Boltzmann_species = false
  //
  //     Include a Boltzmann species? Set add_Boltzmann_species = true, and set Boltzmann_type 
  //            as either "electrons" (to recover iphi00=2 in the old way)
  //            or "ions"             (to recover iphi00=1 in the old way)
  //     Use "tau_fac" instead of ti_ov_te as the multiplier for the Boltzmann response
  // 
  // Backward compatibility possibilities (not preferred)
  //     
  //     Assume there is always a Boltzmann species unless electromagnetic
  //     and control the response with iphi00 and ti_ov_te
  //
  //     This mode of operation is deprecated, and should be removed in early 2021.
  //
  ///////////////////////////////////////////////////////////////////////
  
  tnml = root;
  if (nml.contains("Boltzmann")) tnml = {toml::find(nml, "Boltzmann"), "Boltzmann"};

  add_Boltzmann_species = toml_input::find_or <bool>   (tnml, "add_Boltzmann_species", false);
  Btype                 = toml_input::find_or <string> (tnml, "Boltzmann_type", "electrons" );
  iphi00                = toml_input::find_or <int>    (tnml, "iphi00",                  -2 );

  // For backward compatibility, check if iphi00 was specified and act accordingly
  if (iphi00 > 0) {
    if (iphi00 == 1) Btype = "Ions";
    if (iphi00 == 2) Btype = "Electrons";
    add_Boltzmann_species = true;
  }
  
  // allow some sloppiness here:
  
  if (Btype == "Electrons") Boltzmann_opt = BOLTZMANN_ELECTRONS;
  if (Btype == "Electron" ) Boltzmann_opt = BOLTZMANN_ELECTRONS;
  if (Btype == "Ions")      Boltzmann_opt = BOLTZMANN_IONS;
  if (Btype == "Ion" )      Boltzmann_opt = BOLTZMANN_IONS;

  if (Btype == "electrons") Boltzmann_opt = BOLTZMANN_ELECTRONS;
  if (Btype == "electron" ) Boltzmann_opt = BOLTZMANN_ELECTRONS;
  if (Btype == "ions")      Boltzmann_opt = BOLTZMANN_IONS;
  if (Btype == "ion" )      Boltzmann_opt = BOLTZMANN_IONS;

  // backward compatibility, sets default overall as tau_fac = unity
  ti_ov_te = toml_input::find_or <float> (tnml, "TiTe", 1.0);
  // check for new, physically sensible value in the input file
  tau_fac  = toml_input::find_or <float> (tnml, "tau_fac", -1.0);
  
  if (tau_fac > 0.) ti_ov_te = tau_fac;                 // new definition has priority if it was provided
  tau_fac = ti_ov_te;                                   // In the body of the code, use tau_fac instead of ti_ov_te
  
  // For the Adkins collisional ETG model, tau_fac should be set to Ti/(Te Z) = tau_bar
  
  ///////////////////////////////////////////////////////////////////////
  //                                                                   //
  // Testing that we have working options                              //
  //                                                                   //
  ///////////////////////////////////////////////////////////////////////

  all_kinetic = true;
  if (add_Boltzmann_species) all_kinetic = false;

  if (all_kinetic) {
    assert( (iphi00 <= 0)
	    && "Specifying all species are kinetic and also iphi00 > 0 is not allowed");
    assert( !add_Boltzmann_species
	    && "Specifying all species are kinetic and also add_Boltzmann_species is not allowed");
  }

  if (!all_kinetic) {
    assert( (tau_fac >= 0.)
	    && "Specifying all_kinetic == false and also tau_fac < 0. is not allowed");
    assert( ( (Boltzmann_opt==BOLTZMANN_ELECTRONS) || (Boltzmann_opt==BOLTZMANN_IONS) )
	    && "If all_kinetic == false then a legal Boltzmann_opt must be specified");
    assert( add_Boltzmann_species
	    && "If all_kinetic == false then add_Boltzmann_species should be true");
  }

  tnml = root;
  if (nml.contains("Geometry")) tnml = {toml::find(nml, "Geometry"), "Geometry"};

  geo_option  = toml_input::find_or <string> (tnml, "geo_option", "none");
  bgrad_option = toml_input::find_or <string> (tnml, "bgrad_option", "spectral");
  geofilename = toml_input::find_or <string> (tnml, "geofile",  "eik.out" ); // included for backwards-compat. use geo_file instead.
  geofilename = toml_input::find_or <string> (tnml, "geo_file", geofilename );
  slab        = toml_input::find_or <bool>   (tnml, "slab",         false ); // included for backwards-compat. use geo_option = "slab" instead.
  const_curv  = toml_input::find_or <bool>   (tnml, "const_curv",   false ); // included for backwards-compat. use geo_option = "const-curv" instead.

  igeo        = toml_input::find_or <int>   (tnml, "igeo",       -1 ); // included for backwards-compat. use geo_option instead.
  float beta_geo = toml_input::find_or <float> (tnml, "beta", 0.0 ); // included for backwards-compat. beta now set in Physics
  drhodpsi    = toml_input::find_or <float> (tnml, "drhodpsi", 1.0 );
  kxfac       = toml_input::find_or <float> (tnml, "kxfac",    1.0 );
  rmaj        = toml_input::find_or <float> (tnml, "Rmaj",     1.0 );
  rmaj        = toml_input::find_or <float> (tnml, "rmaj",    (double) rmaj );
  r_geo       = toml_input::find_or <float> (tnml, "R_geo",     1.0 );
  shift       = toml_input::find_or <float> (tnml, "shift",    0.0 );
  eps         = toml_input::find_or <float> (tnml, "eps",    0.167 );
  qsf         = toml_input::find_or <float> (tnml, "qinp",     1.4 );
  akappa      = toml_input::find_or <float> (tnml, "akappa",     1.0 );
  akappri     = toml_input::find_or <float> (tnml, "akappri",    0.0 );
  tri         = toml_input::find_or <float> (tnml, "tri",        1.0 );
  tripri      = toml_input::find_or <float> (tnml, "tripri",     0.0 );
  beta_prime_input    = toml_input::find_or <float> (tnml, "beta_prime_input", -1.0 );
  beta_prime_input    = toml_input::find_or <float> (tnml, "betaprim", (double) beta_prime_input );
  zero_shat   = toml_input::find_or <bool>  (tnml, "zero_shat", false);
  // Set zero_shat = true in the input file when the actual magnetic shear is inconveniently low. 
  if(uses_s_alpha_geo()) {
    shat        = toml_input::find_or <float> (tnml, "shat",     0.8 );
  } else {
    // For file-based geometry, shat always comes from the geometry file; any "shat" in the
    // input file is ignored.
  }

  RBzeta_set = tnml.value.contains("RBzeta");
  RBzeta_override = toml_input::find_or<float>( tnml, "RBzeta", 0.0 ); // For explicitly setting I(psi) for flying-slab simulations
  if( !is_slab() && RBzeta_set )
  {
	  printf("ERROR: R B_zeta has been set explicitly, but this is only legal in a slab (geo_option = 'slab', or the legacy slab = true with geo_option 's-alpha', 'const-curv' or igeo = 0)! Detected geo_option is %s, slab = %s\n", geo_option.c_str(), slab ? "true" : "false" );
	  exit(1);
  }

  
  // the following parameters are exclusively for interfacing 
  // with the GS2 geometry module via eiktest
  // for parameter definitions, see src/geo/geometry.f90 in the GS2 repo
  // the defaults are the same as the defaults in gs2's eiktest.f90
  rhoc = toml_input::find_or <float> (tnml, "rhoc", 0.5);
  rhoc_set = tnml.value.contains("rhoc"); // the default 0.5 does not count as a surface label for the flow-shear drive
  geoType = toml_input::find_or <int> (tnml, "geoType", 0);
  iflux = toml_input::find_or <int> (tnml, "iflux", 0);
  delrho = toml_input::find_or <float> (tnml, "delrho", 0.01);
  bishop = toml_input::find_or <int> (tnml, "bishop", 0);
  irho = toml_input::find_or <int> (tnml, "irho", 2);
  isym = toml_input::find_or <int> (tnml, "isym", 0);
  eqfile = toml_input::find_or <string> (tnml, "eqfile", "none" );
  s_hat_input = toml_input::find_or <float> (tnml, "s_hat_input", 1.0 );
  if(abs(s_hat_input) < zero_shat_threshold) {
    s_hat_input = 1e-8;
  }
  p_prime_input = toml_input::find_or <float> (tnml, "p_prime_input", -2.0 );
  invLp_input = toml_input::find_or <float> (tnml, "invLp_input", 5.0 );
  alpha_input = toml_input::find_or <float> (tnml, "alpha_input", 0.0 );
  efit_eq = toml_input::find_or <bool> (tnml, "efit_eq", false);
  dfit_eq = toml_input::find_or <bool> (tnml, "dfit_eq", false);
  gen_eq = toml_input::find_or <bool> (tnml, "gen_eq", false);
  ppl_eq = toml_input::find_or <bool> (tnml, "ppl_eq", false);
  local_eq = toml_input::find_or <bool> (tnml, "local_eq", false);
  idfit_eq = toml_input::find_or <bool> (tnml, "idfit_eq", false);
  chs_eq = toml_input::find_or <bool> (tnml, "chs_eq", false);
  transp_eq = toml_input::find_or <bool> (tnml, "transp_eq", false);
  gs2d_eq = toml_input::find_or <bool> (tnml, "gs2d_eq", false);

  tnml = root;
  if (nml.contains("Physics")) tnml = {toml::find(nml, "Physics"), "Physics"};
  beta = toml_input::find_or <float> (tnml, "beta",    0.0 );
  if (beta == 0.0 && beta_geo > 0.0) beta = beta_geo; 
  // The default was the member itself, which nothing assigns since the [Controls] read above was commented out;
  // false is that read's default.
  nonlinear_mode = toml_input::find_or <bool>   (tnml, "nonlinear_mode",    false );  linear = !nonlinear_mode;

  if (write_omega && fixed_amplitude) {
    if (nonlinear_mode || nwrite < 3) fixed_amplitude = false;
  }

  g_exb    = toml_input::find_or <float> (tnml, "g_exb",       0.0 );
  // The toroidal flow shear g_exb drives both the ExB shearing (ExBshear) and the parallel-velocity-gradient (PVG)
  // term; pvg_factor scales the latter, like GS2's omprimfac (0 = ExB shear only, the model stock GX ran).
  pvg_factor = toml_input::find_or <float> (tnml, "pvg_factor",  1.0 );
  // ExBshear (when given) and ExBshear_phase as given; derive_exb_flags applies the rule (ExB shear on if g_exb is
  // nonzero, the phase factor only with it), here and again in set_from_trinity, which sets g_exb
  ExBshear_set = tnml.value.contains("ExBshear");
  if (ExBshear_set) ExBshear = toml_input::find <bool> (tnml, "ExBshear");
  ExBshear_phase_input = toml_input::find_or <bool> (tnml, "ExBshear_phase",  true); // If false, neglect phase correction in FFT. Only relevant for nonlinear simulations.
  derive_exb_flags();
  fphi     = toml_input::find_or <float> (tnml, "fphi",        1.0);
  fapar    = toml_input::find_or <float> (tnml, "fapar",       beta > 0.0? 1.0 : 0.0);
  fbpar    = toml_input::find_or <float> (tnml, "fbpar",       beta > 0.0? 1.0 : 0.0);
  // electromagnetic doesn't make sense with adiabatic electrons
  if (!all_kinetic && Boltzmann_opt == BOLTZMANN_ELECTRONS && beta > 0.0 ) {
    std::cerr << "Boltzmann Electrons specified with non-zero beta. This is invalid. Setting beta = 0 instead." << std::endl;
    beta = 0.0; 
    fapar = 0.0;
    fbpar = 0.0;
  }

  if (!all_kinetic && Boltzmann_opt == BOLTZMANN_IONS && fbpar > 0.0 && beta > 0.0 ) {
    std::cerr << "Boltzmann Ions specified with non-zero fbpar. This is currently unsupported. Setting fbpar = 0 instead." << std::endl;
    fbpar = 0.0;
  }

  ei_colls = toml_input::find_or <bool> (tnml, "ei_colls", true);
  coll_conservation = toml_input::find_or <bool> (tnml, "coll_conservation", true);

  gx = !krehm;
  // KREHM has no flow shear: run_gx builds the ExB_GK the time steppers shift with for the gyrokinetic equations only,
  // and the parallel-velocity-gradient drive is a gyrokinetic term (FS-71)
  if (krehm && (ExBshear || g_exb != 0.0)) {
    if(iproc==0) printf("Error: krehm = true with flow shear (g_exb = %g, ExBshear = %s): the KREHM equations have no "
                        "flow shear; set g_exb = 0 and ExBshear = false (or leave it unset).\n",
                        g_exb, ExBshear ? "true" : "false");
    exit(1);
  }

  species_h = (specie *) malloc(grid_size_bytes(sizeof(specie), nspec_in, "species"));
  if (nml.contains("species")) {
    const toml_input::table species{toml::find(nml, "species"), "species"};
    for (int is=0; is < nspec_in; is++) {
      species_h[is].nu_ss = 0.;
      species_h[is].temp = 1.;
      
      species_h[is].z     = toml_input::find <float>  (species, "z",     is);
      species_h[is].mass  = toml_input::find <float>  (species, "mass",  is);
      species_h[is].dens  = toml_input::find <float>  (species, "dens",  is);
      if(nml.at("species").count("temp")>0) species_h[is].temp  = toml_input::find <float>  (species, "temp",  is);
      species_h[is].tprim = toml_input::find <float>  (species, "tprim", is);
      species_h[is].fprim = toml_input::find <float>  (species, "fprim", is);
      if(nml.at("species").count("vnewk")>0) species_h[is].nu_ss = toml_input::find <float>  (species, "vnewk", is);
      string stype        = toml_input::find <string> (species, "type",  is);
      if (stype == "ion") {
        species_h[is].type = 0;
      } else if (stype == "electron") {
        species_h[is].type = 1;
      } else {
        if(iproc==0) printf("Error: [species] type[%d] = \"%s\" is not a species type; use \"ion\" or \"electron\".\n", is, stype.c_str());
        exit(1);
      }
    }
  } else if(krehm) {
    // KREHM evolves one electron fluid and needs no [species] table; every species field is still defined, because
    // init_species, the collision switch below and the output record read them all
    for (int is=0; is < nspec_in; is++) {
      species_h[is].z     = -1.0;
      species_h[is].mass  = 1.0;
      species_h[is].dens  = 1.0;
      species_h[is].temp  = 1.0;
      species_h[is].tprim = 0.0;
      species_h[is].fprim = 0.0;
      species_h[is].nu_ss = 0.0;
      species_h[is].type  = 1;
    }
  } else {
    if(iproc==0) printf("Error: the input has no [species] table; GX needs one for its %d kinetic species.\n", nspec_in);
    exit(1);
  }
  
  float numax = -1.;
  collisions = false;
  for (int i=0; i<nspec_in; i++) {numax = fmax(numax, species_h[i].nu_ss);}
  if (numax > 0.) collisions = true;
  

  
  ntheta_input = nz_in;
  nz_in = grid_parallel_points(nz_in, nperiod); // preserve the original even rounding
  
  // BD  Note: jtwist is now defined as jtwist_old*Zp; the older convention assumed Zp = 1.

  closure_model_opt = Closure::none   ;
  if( closure_model == "beer4+2") {
    if(iproc==0) printf("\nUsing Beer 4+2 closure model. Overriding nm=4, nl=2\n\n");
    nm_in = 4;
    nl_in = 2;
    closure_model_opt = Closure::beer42;
  } else if (closure_model == "smith_perp") { closure_model_opt = Closure::smithperp;
  } else if (closure_model == "smith_par")  { closure_model_opt = Closure::smithpar; 
  }
  // SmithPar closes the smith_par_q highest of the nhermite moments (smith_par_getAs needs q <= nhermite; SmithPar
  // refuses Hermite moments split over ranks, so the local Nm it indexes is nhermite);
  // SmithPerp closes with the smith_perp_q highest of the nlaguerre moments, and its constructor accepts only the
  // (nlaguerre, smith_perp_q) pairs it has coefficients for.
  if (closure_model_opt == Closure::smithpar && (smith_par_q < 1 || smith_par_q > nm_in)) {
    if(iproc==0) printf("Error: smith_par_q = %d is invalid; it must satisfy 1 <= smith_par_q <= nhermite = %d.\n", smith_par_q, nm_in);
    exit(1);
  }
  if (closure_model_opt == Closure::smithperp && (smith_perp_q < 1 || smith_perp_q > nl_in)) {
    if(iproc==0) printf("Error: smith_perp_q = %d is invalid; it must satisfy 1 <= smith_perp_q <= nlaguerre = %d.\n", smith_perp_q, nl_in);
    exit(1);
  }

  if( boundary == "periodic" || boundary == "exact periodic" || boundary == "forced periodic") { boundary_option_periodic = true;
  } else { boundary_option_periodic = false; }

  if     ( init_field == "density") { initf = inits::density; }
  else if( init_field == "upar"   ) { initf = inits::upar   ; }
  else if( init_field == "tpar"   ) { initf = inits::tpar   ; }
  else if( init_field == "tperp"  ) { initf = inits::tperp  ; }
  else if( init_field == "qpar"   ) { initf = inits::qpar   ; }
  else if( init_field == "qperp"  ) { initf = inits::qperp  ; }
  else if( init_field == "all"  ) { initf = inits::all  ; }
  else {
    if(iproc==0) printf("Error: init_field = \"%s\" is invalid; use density, upar, tpar, tperp, qpar, qperp or all.\n", init_field.c_str());
    exit(1);
  }
  
  if     ( stir_field == "density") { stirf = stirs::density; }
  else if( stir_field == "upar"   ) { stirf = stirs::upar   ; }
  else if( stir_field == "tpar"   ) { stirf = stirs::tpar   ; }
  else if( stir_field == "tperp"  ) { stirf = stirs::tperp  ; }
  else if( stir_field == "qpar"   ) { stirf = stirs::qpar   ; }
  else if( stir_field == "qperp"  ) { stirf = stirs::qperp  ; }
  else if( stir_field == "ppar"   ) { stirf = stirs::ppar   ; }
  else if( stir_field == "pperp"  ) { stirf = stirs::pperp  ; }
  else {
    if(iproc==0) printf("Error: stir_field = \"%s\" is invalid; use density, upar, tpar, tperp, qpar, qperp, ppar or pperp.\n", stir_field.c_str());
    exit(1);
  }
  
  if      (scheme == "sspx3")       scheme_opt = Tmethod::sspx3;
  else if (scheme == "k10")         scheme_opt = Tmethod::k10;
  else if (scheme == "rk4")         scheme_opt = Tmethod::rk4;
  else if (scheme == "rk3")         scheme_opt = Tmethod::rk3;
  else if (scheme == "sspx2")       scheme_opt = Tmethod::sspx2;
  else if (scheme == "eigensolver") scheme_opt = Tmethod::eigensolver;
  else {
    if(iproc==0) printf("Error: scheme = \"%s\" is invalid; use sspx2, sspx3, rk3, rk4, k10 or eigensolver.\n", scheme.c_str());
    exit(1);
  }

  if      (bgrad_option == "spectral") bgrad_opt = BgradOption::spectral;
  else if (bgrad_option == "analytic") bgrad_opt = BgradOption::analytic;
  else {
    if(iproc==0) printf("Error: bgrad_option = \"%s\" is invalid; use spectral or analytic.\n", bgrad_option.c_str());
    exit(1);
  }

  //  printf("scheme_opt = %d \n",scheme_opt);
    
  source_option = SOURCE_DEFAULT;
  if( source == "phiext_full") {
    source_option = PHIEXT;
    if(iproc==0) printf("Running Rosenbluth-Hinton zonal flow calculation\n");
  }

  if (scheme_opt == Tmethod::eigensolver) {
    if (nonlinear_mode) {
      if(iproc==0) printf("Error: scheme = \"eigensolver\" requires a linear simulation (nonlinear_mode = false).\n");
      exit(1);
    }
    if (ExBshear) {
      if(iproc==0) printf("Error: scheme = \"eigensolver\" does not support ExBshear = true (time-dependent kx*(t)).\n");
      exit(1);
    }
    if (forcing_init) {
      if(iproc==0) printf("Error: scheme = \"eigensolver\" does not support forcing_init = true.\n");
      exit(1);
    }
    if (HB_hyper) {
      if(iproc==0) printf("Error: scheme = \"eigensolver\" does not support HB_hyper = true (nonlinear in phi).\n");
      exit(1);
    }
    if (source_option != SOURCE_DEFAULT) {
      if(iproc==0) printf("Error: scheme = \"eigensolver\" does not support external field sources (source = \"%s\").\n", source.c_str());
      exit(1);
    }
    if (krehm) {
      if(iproc==0) printf("Error: scheme = \"eigensolver\" supports gyrokinetic (gx) runs only (krehm = false).\n");
      exit(1);
    }
    if (!(eig_tol > 0.0f) || !std::isfinite(eig_tol)) {
      if(iproc==0) printf("Error: [Eigensolver] tol = %g is invalid; it must be a finite positive number.\n", eig_tol);
      exit(1);
    }
    if (eig_tau < 0.0f || !std::isfinite(eig_tau)) {
      if(iproc==0) printf("Error: [Eigensolver] tau = %g is invalid; it must be 0 (auto) or a finite positive number.\n", eig_tau);
      exit(1);
    }
    if (eig_krylov_dim < 0 || (eig_krylov_dim > 0 && eig_krylov_dim < 2)) {
      if(iproc==0) printf("Error: [Eigensolver] krylov_dim = %d is invalid; it must be 0 (auto) or >= 2.\n", eig_krylov_dim);
      exit(1);
    }
    if (eig_keep_dim < 0) {
      if(iproc==0) printf("Error: [Eigensolver] keep_dim = %d is invalid; it must be 0 (auto) or >= 1.\n", eig_keep_dim);
      exit(1);
    }
    if (eig_max_restarts < 1) {
      if(iproc==0) printf("Error: [Eigensolver] max_restarts = %d is invalid; it must be >= 1.\n", eig_max_restarts);
      exit(1);
    }
    if (eig_nev != 1) {
      if(iproc==0) printf("Error: [Eigensolver] nev = %d is not supported; only nev = 1 per ky is implemented.\n", eig_nev);
      exit(1);
    }
    if (eig_krylov_dim > 128) {
      if(iproc==0) printf("Error: [Eigensolver] krylov_dim = %d exceeds maximum supported dimension 128.\n", eig_krylov_dim);
      exit(1);
    }
    if (eig_keep_dim > 0 && eig_krylov_dim > 0 && (eig_keep_dim < eig_nev || eig_keep_dim >= eig_krylov_dim)) {
      if(iproc==0) printf("Error: [Eigensolver] keep_dim = %d is invalid (must satisfy nev <= keep_dim < krylov_dim).\n", eig_keep_dim);
      exit(1);
    }
    if (fixed_dt && (!std::isfinite(dt) || !(dt > 0.0f))) {
      if(iproc==0) printf("Error: scheme = \"eigensolver\" with fixed_dt = true requires finite dt > 0 (got %g).\n", dt);
      exit(1);
    }
    if (fixed_dt && eig_tau > 0.0f) {
      const double ratio = static_cast<double>(eig_tau) / static_cast<double>(dt);
      const double max_int_d = static_cast<double>(std::numeric_limits<int>::max());
      if (!std::isfinite(ratio) || ratio > max_int_d ||
          std::llround(ratio) < 1LL || std::llround(ratio) > static_cast<long long>(std::numeric_limits<int>::max())) {
        if(iproc==0) printf("Error: [Eigensolver] tau / dt = %.6e exceeds valid 32-bit substep range [1, %d] (tau=%g, dt=%g).\n",
                            ratio, std::numeric_limits<int>::max(), eig_tau, dt);
        exit(1);
      }
    }
  }

  if(iproc==0) {
    if(hypercollisions_kz) printf("Using hypercollisions with coefficient proportional to kz (default).\n");
    if(hypercollisions_const) printf("Using hypercollisions with const coefficient.\n");
    if(hyper) printf("Using hyperdiffusion.\n");

    if(debug) printf("nspec_in = %i \n",nspec_in);

    if(all_kinetic && beta == 0.0 && !krehm) {
      printf("Warning: you are using kinetic electrons in a purely electrostatic calculation (beta==0.0).\n");
      printf("This will require a very small dt to resolve the high-frequency electrostatic shear Alfven wave (omega_H mode).\n");
      printf("It is recommended to instead use a small but finite value of beta to alleviate the timestep restriction.\n");
    }
  }

  nspec = nspec_in;
  init_species(species_h);
  initialized = true;
  printf(ANSI_COLOR_RESET);    
} catch (const GridSizeError& error) {
  if(iproc==0) fprintf(stderr, "%s\n", error.what());
  fflush(stderr);
  MPI_Abort(mpcom, 1);
} catch (const toml_input::input_error& e) {
  if(iproc==0) printf("%s\n", e.what());
  exit(1);
}

void Parameters::store_ncdf(int ncid, NcDims *nc_dims) {
  // open the netcdf4 file for this run
  // store all inputs for future reference
  int retval, nc_inputs, nc_diss;
  if (retval = nc_def_grp(ncid,      "Inputs",         &nc_inputs)) ERR(retval);
  if (retval = nc_def_grp(nc_inputs, "Domain",         &nc_dom))    ERR(retval);  
  if (retval = nc_def_grp(nc_inputs, "Time",           &nc_time))   ERR(retval);  
  if (retval = nc_def_grp(nc_inputs, "KREHM",          &nc_krehm))  ERR(retval);  
  if (retval = nc_def_grp(nc_inputs, "Restart",        &nc_rst))    ERR(retval);  
  if (retval = nc_def_grp(nc_inputs, "Controls",       &nc_con))    ERR(retval);
  if (retval = nc_def_grp(nc_con,    "Numerical_Diss", &nc_diss))   ERR(retval);
  if (retval = nc_def_grp(nc_con,    "Forcing",        &nc_frc))    ERR(retval);  
  if (retval = nc_def_grp(nc_inputs, "Expert",         &nc_expert)) ERR(retval);  
  if (retval = nc_def_grp(nc_inputs, "Diagnostics",    &nc_diag))   ERR(retval);  
  if (retval = nc_def_grp(nc_inputs, "Resize",         &nc_resize)) ERR(retval);  
  if (retval = nc_def_grp(nc_inputs, "Species",        &nc_spec))   ERR(retval);
  if (retval = nc_def_grp(nc_spec,   "Boltzmann",      &nc_bz))     ERR(retval);  

  static char file_header[] = "GX simulation data";
  if (retval = nc_put_att_text (ncid, NC_GLOBAL, "Title", strlen(file_header), file_header)) ERR(retval);

  int ivar; 
  if (retval = nc_def_var (ncid, "ny",          NC_INT,   0, NULL, &ivar)) ERR(retval);
  if (retval = nc_def_var (ncid, "nx",          NC_INT,   0, NULL, &ivar)) ERR(retval);
  if (retval = nc_def_var (ncid, "ntheta",      NC_INT,   0, NULL, &ivar)) ERR(retval);
  if (retval = nc_def_var (ncid, "nhermite",    NC_INT,   0, NULL, &ivar)) ERR(retval);
  if (retval = nc_def_var (ncid, "nlaguerre",   NC_INT,   0, NULL, &ivar)) ERR(retval);
  if (retval = nc_def_var (ncid, "nspecies",    NC_INT,   0, NULL, &ivar)) ERR(retval);
  if (retval = nc_def_var (ncid, "nperiod",     NC_INT,   0, NULL, &ivar)) ERR(retval);
  if (retval = nc_def_var (ncid, "debug",       NC_INT,   0, NULL, &ivar)) ERR(retval);
  //if (retval = nc_def_var (ncid, "repeat",      NC_INT,   0, NULL, &ivar)) ERR(retval);

  if (retval = nc_def_var (nc_time, "dt",           NC_FLOAT, 0, NULL, &ivar)) ERR(retval);
  if (retval = nc_def_var (nc_time, "nstep",        NC_INT,   0, NULL, &ivar)) ERR(retval);
  if (retval = nc_def_var (nc_time, "nwrite",       NC_INT,   0, NULL, &ivar)) ERR(retval);
  if (retval = nc_def_var (nc_time, "nwrite_big",   NC_INT,   0, NULL, &ivar)) ERR(retval);
  if (retval = nc_def_var (nc_time, "navg",         NC_INT,   0, NULL, &ivar)) ERR(retval);
  if (retval = nc_def_var (nc_time, "nsave",        NC_INT,   0, NULL, &ivar)) ERR(retval);



  if (retval = nc_def_var (nc_krehm, "krehm",   NC_INT,   0, NULL, &ivar)) ERR(retval);
  if (retval = nc_def_var (nc_krehm, "rho_i",   NC_FLOAT, 0, NULL, &ivar)) ERR(retval);
  if (retval = nc_def_var (nc_krehm, "d_e",     NC_FLOAT, 0, NULL, &ivar)) ERR(retval);
  if (retval = nc_def_var (nc_krehm, "nu_ei",   NC_FLOAT, 0, NULL, &ivar)) ERR(retval);
  if (retval = nc_def_var (nc_krehm, "zt",      NC_FLOAT, 0, NULL, &ivar)) ERR(retval);

  
  specs[0] = nc_dims->species;
  if (retval = nc_def_var (nc_spec, "species_type", NC_INT,   1, specs, &ivar)) ERR(retval);
  if (retval = nc_def_var (nc_spec, "z",            NC_FLOAT, 1, specs, &ivar)) ERR(retval);
  if (retval = nc_def_var (nc_spec, "m",            NC_FLOAT, 1, specs, &ivar)) ERR(retval);
  if (retval = nc_def_var (nc_spec, "n0",           NC_FLOAT, 1, specs, &ivar)) ERR(retval);
  if (retval = nc_def_var (nc_spec, "n0_prime",     NC_FLOAT, 1, specs, &ivar)) ERR(retval);
  if (retval = nc_def_var (nc_spec, "u0_prime",     NC_FLOAT, 1, specs, &ivar)) ERR(retval);
  if (retval = nc_def_var (nc_spec, "T0",           NC_FLOAT, 1, specs, &ivar)) ERR(retval);
  if (retval = nc_def_var (nc_spec, "T0_prime",     NC_FLOAT, 1, specs, &ivar)) ERR(retval);
  if (retval = nc_def_var (nc_spec, "nu",           NC_FLOAT, 1, specs, &ivar)) ERR(retval);

  if (retval = nc_def_var (nc_dom, "y0",            NC_FLOAT, 0, NULL, &ivar)) ERR(retval);
  if (retval = nc_def_var (nc_dom, "x0",            NC_FLOAT, 0, NULL, &ivar)) ERR(retval);
  if (retval = nc_def_var (nc_dom, "z0",            NC_FLOAT, 0, NULL, &ivar)) ERR(retval);
  if (retval = nc_def_var (nc_dom, "zp",            NC_INT,   0, NULL, &ivar)) ERR(retval);
  if (retval = nc_def_var (nc_dom, "jtwist",        NC_INT,   0, NULL, &ivar)) ERR(retval);
  if (retval = nc_def_var (nc_dom, "boundary_dum",  NC_INT,   0, NULL, &ivar)) ERR(retval);
  if (retval = nc_put_att_text (nc_dom, ivar, "value", boundary.size(), boundary.c_str())) ERR(retval);
  if (retval = nc_def_var (nc_dom, "nonTwist",      NC_INT,   0, NULL, &ivar)) ERR(retval);
  if (retval = nc_def_var (nc_dom, "ExBshear_phase",      NC_INT,   0, NULL, &ivar)) ERR(retval);
  if (retval = nc_def_var (nc_dom, "long_wavelength_GK",      NC_INT,   0, NULL, &ivar)) ERR(retval);

  
  if (retval = nc_def_var (nc_rst, "scale",            NC_FLOAT, 0, NULL, &ivar)) ERR(retval);
  if (retval = nc_def_var (nc_rst, "restart",          NC_INT,   0, NULL, &ivar)) ERR(retval);
  if (retval = nc_def_var (nc_rst, "save_for_restart", NC_INT,   0, NULL, &ivar)) ERR(retval);

  if (retval = nc_def_var (nc_rst, "restart_from_file_dum", NC_INT,   0, NULL, &ivar)) ERR(retval);
  if (retval = nc_put_att_text (nc_rst, ivar, "value", restart_from_file.size(), restart_from_file.c_str())) ERR(retval);

  if (retval = nc_def_var (nc_rst, "restart_to_file_dum",   NC_INT,   0, NULL, &ivar)) ERR(retval);
  if (retval = nc_put_att_text (nc_rst, ivar, "value", restart_to_file.size(), restart_to_file.c_str())) ERR(retval);

  if (retval = nc_def_var (nc_diag, "fixed_amp",       NC_INT,   0, NULL, &ivar)) ERR(retval);
  if (retval = nc_def_var (nc_diag, "omega",           NC_INT,   0, NULL, &ivar)) ERR(retval);
  if (retval = nc_def_var (nc_diag, "fluxes",          NC_INT,   0, NULL, &ivar)) ERR(retval);
  if (retval = nc_def_var (nc_diag, "fields",          NC_INT,   0, NULL, &ivar)) ERR(retval);
  if (retval = nc_def_var (nc_diag, "eigenfunctions",  NC_INT,   0, NULL, &ivar)) ERR(retval);
  
  if (retval = nc_def_var (nc_diag, "all_zonal_scalars", NC_INT,   0, NULL, &ivar)) ERR(retval);
  if (retval = nc_def_var (nc_diag, "avg_zvE",         NC_INT,   0, NULL, &ivar)) ERR(retval);
  if (retval = nc_def_var (nc_diag, "avg_zkxvEy",      NC_INT,   0, NULL, &ivar)) ERR(retval);
  if (retval = nc_def_var (nc_diag, "avg_zkden",       NC_INT,   0, NULL, &ivar)) ERR(retval); 
  if (retval = nc_def_var (nc_diag, "avg_zkUpar",      NC_INT,   0, NULL, &ivar)) ERR(retval); 
  if (retval = nc_def_var (nc_diag, "avg_zkTpar",      NC_INT,   0, NULL, &ivar)) ERR(retval); 
  if (retval = nc_def_var (nc_diag, "avg_zkTperp",     NC_INT,   0, NULL, &ivar)) ERR(retval); 
  if (retval = nc_def_var (nc_diag, "avg_zkqpar",      NC_INT,   0, NULL, &ivar)) ERR(retval); 

  if (retval = nc_def_var (nc_diag, "all_zonal",       NC_INT,   0, NULL, &ivar)) ERR(retval);
  if (retval = nc_def_var (nc_diag, "vEy",             NC_INT,   0, NULL, &ivar)) ERR(retval);
  if (retval = nc_def_var (nc_diag, "kxvEy",           NC_INT,   0, NULL, &ivar)) ERR(retval);
  if (retval = nc_def_var (nc_diag, "kden",            NC_INT,   0, NULL, &ivar)) ERR(retval);
  if (retval = nc_def_var (nc_diag, "kUpar",           NC_INT,   0, NULL, &ivar)) ERR(retval);
  if (retval = nc_def_var (nc_diag, "kTpar",           NC_INT,   0, NULL, &ivar)) ERR(retval);
  if (retval = nc_def_var (nc_diag, "kqpar",           NC_INT,   0, NULL, &ivar)) ERR(retval);
  if (retval = nc_def_var (nc_diag, "kTperp",          NC_INT,   0, NULL, &ivar)) ERR(retval);

  if (retval = nc_def_var (nc_diag, "all_non_zonal",   NC_INT,   0, NULL, &ivar)) ERR(retval);
  if (retval = nc_def_var (nc_diag, "xyPhi" ,          NC_INT,   0, NULL, &ivar)) ERR(retval);
  if (retval = nc_def_var (nc_diag, "xyApar" ,          NC_INT,   0, NULL, &ivar)) ERR(retval);
  if (retval = nc_def_var (nc_diag, "xyvEx",           NC_INT,   0, NULL, &ivar)) ERR(retval);
  if (retval = nc_def_var (nc_diag, "xyvEy",           NC_INT,   0, NULL, &ivar)) ERR(retval);
  if (retval = nc_def_var (nc_diag, "xykxvEy",         NC_INT,   0, NULL, &ivar)) ERR(retval);
  if (retval = nc_def_var (nc_diag, "xyden",           NC_INT,   0, NULL, &ivar)) ERR(retval);
  if (retval = nc_def_var (nc_diag, "xyUpar",          NC_INT,   0, NULL, &ivar)) ERR(retval);
  if (retval = nc_def_var (nc_diag, "xyTpar",          NC_INT,   0, NULL, &ivar)) ERR(retval);
  if (retval = nc_def_var (nc_diag, "xyTperp",         NC_INT,   0, NULL, &ivar)) ERR(retval);
  if (retval = nc_def_var (nc_diag, "xyqpar",          NC_INT,   0, NULL, &ivar)) ERR(retval);

  if (retval = nc_def_var (nc_diag, "moms",            NC_INT,   0, NULL, &ivar)) ERR(retval);

  if (retval = nc_def_var (nc_diag, "free_energy",     NC_INT,   0, NULL, &ivar)) ERR(retval);
  if (retval = nc_def_var (nc_diag, "phi",             NC_INT,   0, NULL, &ivar)) ERR(retval);
  if (retval = nc_def_var (nc_diag, "phi_kpar",        NC_INT,   0, NULL, &ivar)) ERR(retval);
  if (retval = nc_def_var (nc_diag, "rh",              NC_INT,   0, NULL, &ivar)) ERR(retval);
  if (retval = nc_def_var (nc_diag, "pzt",             NC_INT,   0, NULL, &ivar)) ERR(retval);

  if (retval = nc_def_var (nc_con, "scheme_dum",            NC_INT,   0, NULL, &ivar)) ERR(retval);
  if (retval = nc_put_att_text (nc_con, ivar, "value", scheme.size(), scheme.c_str())) ERR(retval);
  if (retval = nc_def_var (nc_con, "stages",                NC_INT,   0, NULL, &ivar)) ERR(retval);
  
  if (retval = nc_def_var (nc_con, "dealias_kz",            NC_INT,   0, NULL, &ivar)) ERR(retval);
  if (retval = nc_def_var (nc_con, "nonlinear_mode",        NC_INT,   0, NULL, &ivar)) ERR(retval);
  if (retval = nc_def_var (nc_con, "closure_model_dum",     NC_INT,   0, NULL, &ivar)) ERR(retval);
  if (retval = nc_put_att_text (nc_con, ivar, "value", closure_model.size(), closure_model.c_str())) ERR(retval);
  if (retval = nc_def_var (nc_con, "smith_par_q",           NC_INT,   0, NULL, &ivar)) ERR(retval);
  if (retval = nc_def_var (nc_con, "smith_perp_q",          NC_INT,   0, NULL, &ivar)) ERR(retval);
  if (retval = nc_def_var (nc_con, "cfl",                   NC_FLOAT, 0, NULL, &ivar)) ERR(retval);
  if (retval = nc_def_var (nc_con, "fphi",                  NC_FLOAT, 0, NULL, &ivar)) ERR(retval);
  if (retval = nc_def_var (nc_con, "fapar",                 NC_FLOAT, 0, NULL, &ivar)) ERR(retval);
  if (retval = nc_def_var (nc_con, "fbpar",                 NC_FLOAT, 0, NULL, &ivar)) ERR(retval);
  if (retval = nc_def_var (nc_con, "g_exb",                 NC_FLOAT, 0, NULL, &ivar)) ERR(retval);
  if (retval = nc_def_var (nc_con, "ExBshear",              NC_INT,   0, NULL, &ivar)) ERR(retval);
  if (retval = nc_def_var (nc_con, "pvg_factor",            NC_FLOAT, 0, NULL, &ivar)) ERR(retval);
  if (retval = nc_def_var (nc_con, "init_amp",              NC_FLOAT, 0, NULL, &ivar)) ERR(retval);
  if (retval = nc_def_var (nc_con, "collisions",            NC_INT,   0, NULL, &ivar)) ERR(retval);
  if (retval = nc_def_var (nc_con, "init_field_dum",        NC_INT,   0, NULL, &ivar)) ERR(retval);  
  if (retval = nc_put_att_text (nc_con, ivar, "value", init_field.size(), init_field.c_str())) ERR(retval);
  if (retval = nc_def_var (nc_con, "init_electrons_only",   NC_INT,   0, NULL, &ivar)) ERR(retval);  

  if (retval = nc_def_var (nc_con, "ikpar_init",             NC_INT, 0, NULL, &ivar)) ERR(retval);
  if (retval = nc_def_var (nc_con, "random_init",            NC_INT,   0, NULL, &ivar)) ERR(retval);
  
  if (retval = nc_def_var (nc_diss, "hyper",                 NC_INT,   0, NULL, &ivar)) ERR(retval);
  if (retval = nc_def_var (nc_diss, "D_hyper",               NC_FLOAT, 0, NULL, &ivar)) ERR(retval);
  if (retval = nc_def_var (nc_diss, "nu_hyper",              NC_INT,   0, NULL, &ivar)) ERR(retval);
  if (retval = nc_def_var (nc_diss, "hypercollisions_const",       NC_INT,   0, NULL, &ivar)) ERR(retval);
  if (retval = nc_def_var (nc_diss, "hypercollisions_kz",       NC_INT,   0, NULL, &ivar)) ERR(retval);
  if (retval = nc_def_var (nc_diss, "nu_hyper_l",            NC_FLOAT, 0, NULL, &ivar)) ERR(retval);
  if (retval = nc_def_var (nc_diss, "nu_hyper_m",            NC_FLOAT, 0, NULL, &ivar)) ERR(retval);
  if (retval = nc_def_var (nc_diss, "p_hyper",               NC_INT,   0, NULL, &ivar)) ERR(retval);
  if (retval = nc_def_var (nc_diss, "p_hyper_l",             NC_INT,   0, NULL, &ivar)) ERR(retval);
  if (retval = nc_def_var (nc_diss, "p_hyper_m",             NC_INT,   0, NULL, &ivar)) ERR(retval);
  if (retval = nc_def_var (nc_diss, "w_osc",                 NC_FLOAT, 0, NULL, &ivar)) ERR(retval);
  if (retval = nc_def_var (nc_diss, "D_HB",                  NC_FLOAT, 0, NULL, &ivar)) ERR(retval);
  if (retval = nc_def_var (nc_diss, "p_HB",                  NC_INT,   0, NULL, &ivar)) ERR(retval);
  if (retval = nc_def_var (nc_diss, "HB_hyper",              NC_INT,   0, NULL, &ivar)) ERR(retval);
  if (retval = nc_def_var (nc_diss, "hyperz",       NC_INT,   0, NULL, &ivar)) ERR(retval);
  if (retval = nc_def_var (nc_diss, "nu_hyper_z",            NC_FLOAT, 0, NULL, &ivar)) ERR(retval);
  
  if (retval = nc_def_var (nc_frc, "forcing_init",          NC_INT,   0, NULL, &ivar)) ERR(retval);
  if (retval = nc_def_var (nc_frc, "forcing_type_dum",      NC_INT,   0, NULL, &ivar)) ERR(retval);
  if (retval = nc_put_att_text (nc_frc, ivar, "value", forcing_type.size(), forcing_type.c_str())) ERR(retval);
  if (retval = nc_def_var (nc_frc, "no_fields",             NC_INT,   0, NULL, &ivar)) ERR(retval);
  if (retval = nc_def_var (nc_frc, "forcing_amp",           NC_FLOAT, 0, NULL, &ivar)) ERR(retval);
  if (retval = nc_def_var (nc_frc, "forcing_index",         NC_INT,   0, NULL, &ivar)) ERR(retval);

  if (retval = nc_def_var (nc_frc, "stir_field_dum",        NC_INT,   0, NULL, &ivar)) ERR(retval);
  if (retval = nc_put_att_text (nc_frc, ivar, "value", stir_field.size(), stir_field.c_str())) ERR(retval);


  if (retval = nc_def_var (nc_expert, "i_share",               NC_INT,   0, NULL, &ivar)) ERR(retval);
  if (retval = nc_def_var (nc_expert, "nreal",                 NC_INT,   0, NULL, &ivar)) ERR(retval);
  if (retval = nc_def_var (nc_expert, "init_single",           NC_INT,   0, NULL, &ivar)) ERR(retval);
  if (retval = nc_def_var (nc_expert, "ikx_single",            NC_INT,   0, NULL, &ivar)) ERR(retval);
  if (retval = nc_def_var (nc_expert, "iky_single",            NC_INT,   0, NULL, &ivar)) ERR(retval);
  if (retval = nc_def_var (nc_expert, "phi_ext",               NC_FLOAT, 0, NULL, &ivar)) ERR(retval);
  if (retval = nc_def_var (nc_expert, "source_dum",            NC_INT,   0, NULL, &ivar)) ERR(retval);
  if (retval = nc_put_att_text (nc_expert, ivar, "value", source.size(), source.c_str())) ERR(retval);
  if (retval = nc_def_var (nc_expert, "hegna",                 NC_INT,   0, NULL, &ivar)) ERR(retval);  // bb6126 - hegna test

  // for boltzmann opts need attribute BD bug

  if (retval = nc_def_var (nc_bz, "tau_fac",               NC_FLOAT, 0, NULL, &ivar)) ERR(retval);
  if (retval = nc_def_var (nc_bz, "add_Boltzmann_species", NC_INT,   0, NULL, &ivar)) ERR(retval);
  if (retval = nc_def_var (nc_bz, "all_kinetic",           NC_INT,   0, NULL, &ivar)) ERR(retval);
  if (retval = nc_def_var (nc_bz, "Boltzmann_type_dum",    NC_INT,   0, NULL, &ivar)) ERR(retval);
  if (retval = nc_put_att_text (nc_bz, ivar, "value", Btype.size(), Btype.c_str() ) ) ERR(retval);
  
  // geometry
  if (retval = nc_def_var (nc_inputs, "igeo",                  NC_INT,   0, NULL, &ivar)) ERR(retval);
  if (retval = nc_def_var (nc_inputs, "slab",                  NC_INT,   0, NULL, &ivar)) ERR(retval);
  if (retval = nc_def_var (nc_inputs, "const_curv",            NC_INT,   0, NULL, &ivar)) ERR(retval);
  if (retval = nc_def_var (nc_inputs, "geofile_dum",           NC_INT,   0, NULL, &ivar)) ERR(retval);
  if (retval = nc_put_att_text (nc_inputs, ivar, "value", geofilename.size(), geofilename.c_str())) ERR(retval);
  if (retval = nc_def_var (nc_inputs, "bgrad_option_dum",      NC_INT,   0, NULL, &ivar)) ERR(retval);
  if (retval = nc_put_att_text (nc_inputs, ivar, "value", bgrad_option.size(), bgrad_option.c_str())) ERR(retval);

  if (retval = nc_def_var (nc_inputs, "drhodpsi",              NC_FLOAT, 0, NULL, &ivar)) ERR(retval);
  if (retval = nc_def_var (nc_inputs, "kxfac",                 NC_FLOAT, 0, NULL, &ivar)) ERR(retval);
  if (retval = nc_def_var (nc_inputs, "Rmaj",                  NC_FLOAT, 0, NULL, &ivar)) ERR(retval);
  if (retval = nc_def_var (nc_inputs, "shift",                 NC_FLOAT, 0, NULL, &ivar)) ERR(retval);
  if (retval = nc_def_var (nc_inputs, "eps",                   NC_FLOAT, 0, NULL, &ivar)) ERR(retval);
  if (retval = nc_def_var (nc_inputs, "q",                     NC_FLOAT, 0, NULL, &ivar)) ERR(retval);
  if (retval = nc_def_var (nc_inputs, "shat",                  NC_FLOAT, 0, NULL, &ivar)) ERR(retval);
  if (retval = nc_def_var (nc_inputs, "kappa",                 NC_FLOAT, 0, NULL, &ivar)) ERR(retval);
  if (retval = nc_def_var (nc_inputs, "kappa_prime",           NC_FLOAT, 0, NULL, &ivar)) ERR(retval);
  if (retval = nc_def_var (nc_inputs, "tri",                   NC_FLOAT, 0, NULL, &ivar)) ERR(retval);
  if (retval = nc_def_var (nc_inputs, "tri_prime",             NC_FLOAT, 0, NULL, &ivar)) ERR(retval);
  
  if (retval = nc_def_var (nc_inputs, "beta",                  NC_FLOAT, 0, NULL, &ivar)) ERR(retval);
  if (retval = nc_def_var (nc_inputs, "zero_shat",             NC_INT,   0, NULL, &ivar)) ERR(retval);
  if (retval = nc_def_var (nc_inputs, "B_ref",                 NC_FLOAT, 0, NULL, &ivar)) ERR(retval);
  if (retval = nc_def_var (nc_inputs, "a_ref",                 NC_FLOAT, 0, NULL, &ivar)) ERR(retval);
  if (retval = nc_def_var (nc_inputs, "grhoavg",               NC_FLOAT, 0, NULL, &ivar)) ERR(retval);
  if (retval = nc_def_var (nc_inputs, "surfarea",              NC_FLOAT, 0, NULL, &ivar)) ERR(retval);

  if (retval = nc_def_var (nc_resize, "domain_change",      NC_INT,   0, NULL, &ivar)) ERR(retval);
  if (retval = nc_def_var (nc_resize, "x0_mult",            NC_INT,   0, NULL, &ivar)) ERR(retval);
  if (retval = nc_def_var (nc_resize, "y0_mult",            NC_INT,   0, NULL, &ivar)) ERR(retval);
  if (retval = nc_def_var (nc_resize, "z0_mult",            NC_INT,   0, NULL, &ivar)) ERR(retval);
  if (retval = nc_def_var (nc_resize, "nx_mult",            NC_INT,   0, NULL, &ivar)) ERR(retval);
  if (retval = nc_def_var (nc_resize, "ny_mult",            NC_INT,   0, NULL, &ivar)) ERR(retval);
  if (retval = nc_def_var (nc_resize, "nz_mult",            NC_INT,   0, NULL, &ivar)) ERR(retval);
  if (retval = nc_def_var (nc_resize, "nl_add",             NC_INT,   0, NULL, &ivar)) ERR(retval);
  if (retval = nc_def_var (nc_resize, "nm_add",             NC_INT,   0, NULL, &ivar)) ERR(retval);
  if (retval = nc_def_var (nc_resize, "ns_add",             NC_INT,   0, NULL, &ivar)) ERR(retval);
  
  if (retval = nc_def_var (ncid, "code_info",             NC_INT,   0, NULL, &ivar)) ERR(retval);

  std::string hash(build_git_sha);                       
  if (retval = nc_put_att_text (ncid, ivar, "Hash",      hash.size(), hash.c_str() ) ) ERR(retval);
  std::string compiled(build_git_time);                  
  if (retval = nc_put_att_text (ncid, ivar, "BuildDate", compiled.size(), compiled.c_str() ) ) ERR(retval);
  std::string builder(build_user);                       
  if (retval = nc_put_att_text (ncid, ivar, "BuildUser", builder.size(), builder.c_str() ) ) ERR(retval);
  std::string build_host(build_hostname);                
  if (retval = nc_put_att_text (ncid, ivar, "BuildHost", build_host.size(), build_host.c_str() ) ) ERR(retval);

  putbool  (ncid, "debug",     debug);
  // ntheta per 2*pi segment for the nperiod recorded below, the one the run used (Eik_geo may replace the input's),
  // so that the pair regenerates the run's grid. With nperiod = 1 that is nz_in itself, so an odd ntheta is recorded
  // rounded down to even, as get_nml_vars made it. With nperiod > 1, an odd ntheta or ntheta = 1 leaves nz_in short
  // of whole segments, and the input ntheta is recorded instead; its nperiod is the input's, as only Eik_geo changes
  // nperiod and it accepts only files whose grid is whole segments.
  const int segments = 2*(nperiod - 1) + 1; // nperiod was checked before use
  putint   (ncid, "ntheta",    nz_in % segments == 0 ? nz_in/segments : ntheta_input);
  putint   (ncid, "nx",        nx_in);
  putint   (ncid, "ny",        ny_in);
  putint   (ncid, "nhermite",  nm_in);
  putint   (ncid, "nlaguerre", nl_in);
  putint   (ncid, "nspecies",  nspec_in);
  putint   (ncid, "nperiod",   nperiod);
  
  putbool (nc_resize, "domain_change", domain_change );
  putint  (nc_resize, "x0_mult"      , x0_mult       );
  putint  (nc_resize, "y0_mult"      , y0_mult       );
  putint  (nc_resize, "z0_mult"      , z0_mult       );
  putint  (nc_resize, "nx_mult"      , nx_mult       );
  putint  (nc_resize, "ny_mult"      , ny_mult       );
  putint  (nc_resize, "nz_mult"      , ntheta_mult   );
  putint  (nc_resize, "nl_add"       , nl_add        );
  putint  (nc_resize, "nm_add"       , nm_add        );  
  putint  (nc_resize, "ns_add"       , ns_add        );  
  
  
  putbool  (nc_bz, "all_kinetic",           all_kinetic           );
  putbool  (nc_bz, "add_Boltzmann_species", add_Boltzmann_species );
  put_real (nc_bz, "tau_fac",               tau_fac               );

  put_real (nc_dom, "y0",      y0      );
  put_real (nc_dom, "x0",      x0      );
  if (geo_option=="slab") put_real (nc_dom, "z0",      z0      );
  putint   (nc_dom, "zp",      Zp      );
  putint   (nc_dom, "jtwist",  jtwist  );
  putbool  (nc_dom, "nonTwist",nonTwist);
  putbool  (nc_dom, "ExBshear_phase", ExBshear_phase);
  putbool  (nc_dom, "long_wavelength_GK", long_wavelength_GK);

  put_real (nc_time, "dt",          dt          );
  putint   (nc_time, "nstep",       nstep       );
  putint   (nc_time, "navg",        navg        );
  putint   (nc_time, "nsave",       nsave       );
  putint   (nc_time, "nwrite",      nwrite      );
  putint   (nc_time, "nwrite_big",  nwrite_big  );
  


  putbool  (nc_krehm, "krehm", krehm);
  put_real (nc_krehm, "rho_i", rho_i);
  put_real (nc_krehm, "d_e", d_e);
  put_real (nc_krehm, "nu_ei", nu_ei);
  put_real (nc_krehm, "zt", zt);
  
  putbool  (nc_rst, "restart",           restart          );
  putbool  (nc_rst, "save_for_restart",  save_for_restart );  
  put_real (nc_rst, "scale",             scale            );

  putbool  (nc_diag, "all_zonal",    write_all_kmom    );
  putbool  (nc_diag, "vEy",          write_vEy         );
  putbool  (nc_diag, "kxvEy",        write_kxvEy       );
  putbool  (nc_diag, "kden",         write_kden        );
  putbool  (nc_diag, "kUpar",        write_kUpar       );
  putbool  (nc_diag, "kTpar",        write_kTpar       );
  putbool  (nc_diag, "kTperp",       write_kTperp      );
  putbool  (nc_diag, "kqpar",        write_kqpar       );

  putbool  (nc_diag, "all_non_zonal", write_all_xymom  );
  putbool  (nc_diag, "xyPhi",        write_xyPhi       );
  putbool  (nc_diag, "xyApar",       write_xyApar       );
  putbool  (nc_diag, "xyvEx",        write_xyvEx       );
  putbool  (nc_diag, "xyvEy",        write_xyvEy       );
  putbool  (nc_diag, "xykxvEy",      write_xykxvEy     );
  putbool  (nc_diag, "xyden",        write_xyden       );
  putbool  (nc_diag, "xyUpar",       write_xyUpar      );
  putbool  (nc_diag, "xyTpar",       write_xyTpar      );
  putbool  (nc_diag, "xyTperp",      write_xyTperp     );
  putbool  (nc_diag, "xyqpar",       write_xyqpar      );

  putbool  (nc_diag, "all_zonal_scalars", write_all_avgz);
  putbool  (nc_diag, "avg_zvE",      write_avg_zvE     );
  putbool  (nc_diag, "avg_zkxvEy",   write_avg_zkxvEy  );
  putbool  (nc_diag, "avg_zkden",    write_avg_zkden   );
  putbool  (nc_diag, "avg_zkUpar",   write_avg_zkUpar  );
  putbool  (nc_diag, "avg_zkTpar",   write_avg_zkTpar  );
  putbool  (nc_diag, "avg_zkTperp",  write_avg_zkTperp );
  putbool  (nc_diag, "avg_zkqpar",   write_avg_zkqpar  );

  putbool  (nc_diag, "eigenfunctions", write_eigenfuncs   );
  putbool  (nc_diag, "fields",         write_fields       );
  putbool  (nc_diag, "omega",          write_omega        );
  putbool  (nc_diag, "fixed_amp",      fixed_amplitude    );
  putbool  (nc_diag, "free_energy",    write_free_energy  );
  putbool  (nc_diag, "fluxes",         write_fluxes       );
  putbool  (nc_diag, "moms",           write_moms         );
  putbool  (nc_diag, "rh",             write_rh           );
  putbool  (nc_diag, "pzt",            write_pzt          );
  putbool  (nc_diag, "phi",            write_phi          );
  putbool  (nc_diag, "phi_kpar",       write_phi_kpar     );

  putint   (nc_expert, "nreal",   nreal);
  putint   (nc_expert, "i_share", i_share);
  putbool  (nc_expert, "init_single", init_single  );
  putbool  (nc_expert, "hegna",       hegna        );
  put_real (nc_expert, "phi_ext",     phi_ext      );
  putint   (nc_expert, "ikx_single",  ikx_single   );
  putint   (nc_expert, "iky_single",  iky_single   );

  putint   (nc_con,  "stages",          stages          );
  put_real (nc_con,  "cfl",             cfl             );
  put_real (nc_con,  "init_amp",        init_amp        );
  putint   (nc_con,  "ikpar_init",      ikpar_init      );
  putbool  (nc_con,  "random_init",     random_init     );
  putbool  (nc_con,  "dealias_kz",      dealias_kz      );
  putbool  (nc_con,  "nonlinear_mode",  nonlinear_mode  );   
  putint   (nc_con,  "smith_par_q",     smith_par_q     );
  putint   (nc_con,  "smith_perp_q",    smith_perp_q    );
  putbool  (nc_con,  "collisions",      collisions      );
  put_real (nc_con,  "fphi",            fphi            );
  put_real (nc_con,  "fapar",           fapar           );
  put_real (nc_con,  "fbpar",           fbpar           );
  put_real (nc_con,  "g_exb",           g_exb           );
  putbool  (nc_con,  "ExBshear",        ExBshear        );
  put_real (nc_con,  "pvg_factor",      pvg_factor      );
  
  putbool  (nc_diss, "hyper",           hyper           );
  put_real (nc_diss, "D_hyper",         D_hyper         );
  putbool  (nc_diss, "hypercollisions_const", hypercollisions_const );
  putbool  (nc_diss, "hypercollisions_kz", hypercollisions_kz );
  put_real (nc_diss, "nu_hyper_l",      nu_hyper_l      );
  put_real (nc_diss, "nu_hyper_m",      nu_hyper_m      );
  putint   (nc_diss, "nu_hyper",        p_hyper         ); // legacy name of the hyperdiffusion exponent (hyperdiff's nu_hyper)
  putint   (nc_diss, "p_hyper",         p_hyper         );
  putint   (nc_diss, "p_hyper_l",       p_hyper_l       );
  putint   (nc_diss, "p_hyper_m",       p_hyper_m       );
  put_real (nc_diss, "D_HB",            D_HB            );
  putint   (nc_diss, "p_HB",            p_HB            );
  putbool  (nc_diss, "HB_hyper",        HB_hyper        );
  put_real (nc_diss, "w_osc",           w_osc           );
  putbool  (nc_diss, "hyperz", hyperz );
  put_real   (nc_diss, "nu_hyper_z",        nu_hyper_z    );
  
  put_real (nc_frc, "forcing_amp",      forcing_amp     );
  putint   (nc_frc, "forcing_index",    forcing_index   );
  putbool  (nc_frc, "forcing_init",     forcing_init    );
  putbool  (nc_frc, "no_fields",        no_fields       );
      
  //  putbool  (ncid, "snyder_electrons", snyder_electrons);

  putbool  (nc_inputs, "slab",        slab       );
  putbool  (nc_inputs, "const_curv",  const_curv );
  putint   (nc_inputs, "igeo",        igeo       );
  put_real (nc_inputs, "drhodpsi",    drhodpsi   );
  put_real (nc_inputs, "kxfac",       kxfac      );
  if (igeo == 0) {
    put_real (nc_inputs, "Rmaj",        rmaj       );
    put_real (nc_inputs, "shift",       shift      );
    put_real (nc_inputs, "eps",         eps        );
    put_real (nc_inputs, "q",           qsf        );
    put_real (nc_inputs, "shat",        shat       );
  }
  put_real (nc_inputs, "beta",        beta       );
  putbool  (nc_inputs, "zero_shat",   zero_shat  );
  put_real (nc_inputs, "B_ref", B_ref);
  put_real (nc_inputs, "a_ref", a_ref);
  put_real (nc_inputs, "grhoavg", grhoavg);
  put_real (nc_inputs, "surfarea", surfarea);

  // record the values of jtwist and x0 used in runname.nc
  putint (nc_dom, "jtwist", jtwist);
  put_real (nc_dom, "x0", x0);

  putspec (nc_spec, nspec_in, species_h);
}

void Parameters::init_species(specie* species)
{
  vtmax = -1.;
  vtmin = 1000000000;
  tzmax = -1.;
  etamax = -1.;
  // e-i collisions use the first kinetic ion species in input order as the main ion,
  // so the physics does not depend on species order or on the species decomposition over GPUs
  main_ion = -1;
  // n_e T_e of the kinetic electron species; 0 when the electrons are not kinetic (no shear Alfven wave)
  ne = 0.;
  Te = 0.;
  for(int s=0; s<nspec_in; s++) {
    if(species[s].type == 0 && main_ion < 0) main_ion = s;
    species[s].vt   = sqrt(species[s].temp / species[s].mass);
    species[s].tz   = species[s].temp / species[s].z;
    species[s].zt   = species[s].z / species[s].temp;
    species[s].rho2 = species[s].temp * species[s].mass / (species[s].z * species[s].z); // note this does not have a factor of 1/B**2
    species[s].nt    = species[s].dens * species[s].temp;
    species[s].nz    = species[s].dens * species[s].z;
    species[s].jparfac = species[s].nz * species[s].vt * beta / 2.;
    species[s].jperpfac = -species[s].dens * species[s].temp * beta / 2.; 
    if (long_wavelength_GK) {
      species[s].rho2  = 0; // setting rho2 = 0.
      species[s].rho2_long_wavelength_GK  = species[s].temp * species[s].mass / (species[s].z * species[s].z); // note this does not have a factor of 1/B**2. This rho2 is used for quasineutrality 1-Gam0 --> b_s approximation, whereas rho2 = 0 elsewhere for long_wavelength_GK.
      if(iproc==0) printf("You are running GX with the long wavelength approximation.");
    }
    if (debug) {
      printf("species = %d \n",s);
      printf("mass, z, temp, dens = %f, %f, %f, %f \n",
	     species[s].mass, species[s].z, species[s].temp, species[s].dens);
      printf("vt, tz, zt = %f, %f, %f \n",
	     species[s].vt, species[s].tz, species[s].zt);
      printf("rho2, nt, nz = %f, %f, %f \n",
	     species[s].rho2, species[s].nt, species[s].nz);
      printf("jparfac, jperpfac = %f, %f \n", 
             species[s].jparfac, species[s].jperpfac);
      printf("nu_ss = %f, tprim = %f, fprim = %f\n\n", species[s].nu_ss, species[s].tprim, species[s].fprim);
    }      
    vtmax = fmax(vtmax, species[s].vt);
    vtmin = fmin(vtmin, species[s].vt);
    tzmax = fmax(tzmax, abs(species[s].tz));
    etamax = fmax(etamax, species[s].tprim/species[s].fprim);

    if(species[s].type == 1) {
      ne = species[s].dens;
      Te = species[s].temp;
    }
  }
}

int Parameters::getint (int ncid, const char varname[]) {
  int idum, retval, res;
  if (retval = nc_inq_varid(ncid, varname, &idum))   ERR(retval);
  if (retval = nc_get_var  (ncid, idum, &res)) ERR(retval);
  //  if (debug) printf("%s = %i \n",varname, res);
  return res;
}

void Parameters::putint (int ncid, const char varname[], int val) {
  int idum, retval;
  if (debug) printf("%s = %i \n",varname, val);
  if (retval = nc_inq_varid(ncid, varname, &idum))   ERR(retval);
  if (retval = nc_put_var  (ncid, idum, &val)) ERR(retval);
}

void Parameters::putbool (int ncid, const char varname[], bool val) {
  int idum, retval;
  int b = val==true ? 1 : 0 ; 
  if (debug) printf("%s = %d \n",varname, b);
  if (retval = nc_inq_varid(ncid, varname, &idum))   ERR(retval);
  if (retval = nc_put_var  (ncid, idum, &b))       ERR(retval);
}

bool Parameters::getbool (int ncid, const char varname[]) {
  int idum, ires, retval;
  bool res;
  if (retval = nc_inq_varid(ncid, varname, &idum))   ERR(retval);
  if (retval = nc_get_var  (ncid, idum, &ires)) ERR(retval);
  if (debug) printf("%s = %i \n", varname, ires);
  res = (ires!=0) ? true : false ;
  return res;
}

float Parameters::get_real (int ncid, const char varname[]) {
  int idum, retval;
  float res;
  if (retval = nc_inq_varid(ncid, varname, &idum))   ERR(retval);
  if (retval = nc_get_var  (ncid, idum, &res)) ERR(retval);
  if (debug) printf("%s = %f \n",varname, res);
  return res;
}

void Parameters::put_real (int ncid, const char varname[], float val) {
  int idum, retval;
  if (debug) printf("%s = %f \n",varname, val);
  if (retval = nc_inq_varid(ncid, varname, &idum))   ERR(retval);
  if (retval = nc_put_var  (ncid, idum, &val)) ERR(retval);
}

void Parameters::putspec (int  ncid, int nspec, specie* spec) {
  int idum, retval;
  
  is_start[0] = 0;
  is_count[0] = nspec;

  // this stuff should all be in species itself!
  // reason for all this is basically legacy + cuda does not support <vector>
  
  std::vector <float> zs, ms, ns, Ts, Tps, nps, nus;
  std::vector <int> types;
  
  for (int is=0; is<nspec; is++) {
    zs.push_back(spec[is].z);
    ms.push_back(spec[is].mass);
    ns.push_back(spec[is].dens);
    Ts.push_back(spec[is].temp);
    Tps.push_back(spec[is].tprim);
    nps.push_back(spec[is].fprim);
    nus.push_back(spec[is].nu_ss);
    types.push_back(spec[is].type);
  }
  float *z = &zs[0];
  float *m = &ms[0];
  float *n0 = &ns[0];
  float *T0 = &Ts[0];
  float *Tp = &Tps[0];
  float *np = &nps[0];
  float *nu = &nus[0];
  int *st = &types[0];
  
  if (retval = nc_inq_varid(ncid, "z", &idum))   ERR(retval);
  if (retval = nc_put_vara (ncid, idum, is_start, is_count, z))  ERR(retval);

  if (retval = nc_inq_varid(ncid, "m", &idum))   ERR(retval);
  if (retval = nc_put_vara (ncid, idum, is_start, is_count, m))  ERR(retval);

  if (retval = nc_inq_varid(ncid, "n0", &idum))   ERR(retval);
  if (retval = nc_put_vara (ncid, idum, is_start, is_count, n0))  ERR(retval);

  if (retval = nc_inq_varid(ncid, "n0_prime", &idum))   ERR(retval);
  if (retval = nc_put_vara (ncid, idum, is_start, is_count, np))  ERR(retval);

  if (retval = nc_inq_varid(ncid, "T0", &idum))   ERR(retval);
  if (retval = nc_put_vara (ncid, idum, is_start, is_count, T0))  ERR(retval);

  if (retval = nc_inq_varid(ncid, "T0_prime", &idum))   ERR(retval);
  if (retval = nc_put_vara (ncid, idum, is_start, is_count, Tp))  ERR(retval);

  if (retval = nc_inq_varid(ncid, "nu", &idum))   ERR(retval);
  if (retval = nc_put_vara (ncid, idum, is_start, is_count, nu))  ERR(retval);

  if (retval = nc_inq_varid(ncid, "species_type", &idum))   ERR(retval);
  if (retval = nc_put_vara (ncid, idum, is_start, is_count, st))  ERR(retval);
}

void Parameters::derive_exb_flags()
{
  if (!ExBshear_set) ExBshear = (g_exb != 0.0);
  ExBshear_phase = ExBshear && ExBshear_phase_input;
}

void Parameters::set_jtwist_x0(float *shat_in, float gds21_left, float gds22_left, float gds21_right, float gds22_right)
try {
  float shat = *shat_in;
  // Generalized twist-and-shift (Martin et al., PPCF 60 (2018) 095008, eq. 22): continuity of the local radial
  // wavenumber kx + ky shat gds21/gds22 between the right end of one segment and the left end of the next gives
  // jtwist = (x0/y0) shat (gds21/gds22 at the left end - gds21/gds22 at the right end). It is gauge invariant (a
  // constant added to shat gds21/gds22 relabels kx) and reduces to 2 shat gds21/gds22 at the left end when
  // shat gds21/gds22 is odd along the tube (stellarator-symmetric or up-down symmetric tubes, bitwise when the end
  // values are exactly opposite), and to 2*pi*shat*(2*nPeriod - 1) in the axisymmetric limit.
  const double twist_left = (double) shat*gds21_left/gds22_left;
  const double twist_right = (double) shat*gds21_right/gds22_right;
  float twist_shift_geo_fac = twist_left - twist_right;
  // The sign of jtwist sets the direction of the linkage (grad_parallel_linked.cu, the NTFT chains) and must be that
  // of twist_shift_geo_fac; only the magnitude of an input jtwist is the user's choice.
  const int twist_sign = (twist_shift_geo_fac < 0.f) ? -1 : 1;

  if(iproc==0) {
    if(debug) printf("set_jtwist_x0: shat = %f, shat*gds21/gds22 = %f (left), %f (right), twist_shift_geo_fac = %f\n", shat, twist_left, twist_right, twist_shift_geo_fac);

    // check consistency of boundary and geo_option
    printf(ANSI_COLOR_RED);
    if(boundary == "continuous drifts" || boundary == "fix aspect") {
      if(geo_option != "vmec" && geo_option != "pyvmec" && geo_option != "vmec_c" && geo_option != "desc") printf("Warning: boundary option \"%s\" is not available with the requested geometry module. Using standard twist-shift BCs (boundary = \"linked\")\n", boundary.c_str()); 
    }
    if(boundary == "exact periodic") {
      if(geo_option != "vmec" && geo_option != "pyvmec" && geo_option != "vmec_c" && geo_option != "desc") printf("Warning: boundary option \"%s\" is not available with the requested geometry module. Using standard periodic BCs (boundary = \"periodic\")\n", boundary.c_str()); 
    }
    printf(ANSI_COLOR_RESET);
  }

  if (jtwist==0) {
    // this is an error
    if(iproc==0) {
      printf(ANSI_COLOR_RED);
      printf("************************** \n");
      printf("************************** \n");
      printf("jtwist = 0 is not allowed! \n");
      printf("************************** \n");
      printf("************************** \n");
      printf(ANSI_COLOR_RESET);
    }
  }
  if (abs(shat) < zero_shat_threshold) {
    if(iproc==0) {
      printf("Magnetic shear shat is smaller than threshold value. Setting shat = 1e-8.\n");
    }
    shat = 1e-8;
    zero_shat = true;
    boundary_option_periodic = true;
  }

  if (boundary_option_periodic) {
    // for periodic BCs, set jtwist=2*nx_in, which will give a separate periodic domain for each mode (no linking).
    // just need to make sure x0 is set
    // either take x0 from input file, or if it was not set
    // (indicated by x0 = -1) then set it to y0 by default
    jtwist = grid_size_int(2ULL * nx_in, "periodic jtwist = 2*nx");
    if (x0 == -1) {
      x0 = y0;
    }
    if (geo_option=="slab" && iproc==0) {
      printf("Parallel box size is 2 * pi * z0 = %f \n",2*M_PI*z0);
      if(zero_shat) printf("And regardless of other messages, the magnetic shear is zero.\n");      
    }
    if(iproc==0) {
      printf(ANSI_COLOR_MAGENTA);
      printf("Using periodic BCs with x0 = %f, y0 = %f\n", x0, y0);
      printf(ANSI_COLOR_RESET);
    }
  } else { // use twist-and-shift BCs
    // if both jtwist and x0 were not set in input file
    if (jtwist == -1000 && x0 < 0.0) {
      // set jtwist so that x0~y0
      jtwist = (int) round(twist_shift_geo_fac);
      if(jtwist == 0) {
	//
	// Per the discussion in April, 2023, we want to change the logic in this section.
	// Instead of setting zero_shat = true, we want to force jtwist = 1 and
	// then take the x0 that that gives.
	//
	// We could calculate kx_max and advise the user to set nx such that
	// kx_max ~ ky_max (for example). For small values of magnetic shear,
	// this will produce recommendations for nx that can be quite large.
	// But that is probably the best thing to do.
	//      
        if(iproc==0) {
          printf(ANSI_COLOR_RED);
          printf("Warning: twist_shift_geo_fac is so small that it was giving jtwist=0, but the minimum possible value is |jtwist| = 1.\n");
          printf("Setting jtwist = %d results in x0 = %f, so that kx_max = %f for your grid with Nx = %d.\n", twist_sign, y0/abs(twist_shift_geo_fac), ((int)(nx_in-1)/3)/y0*abs(twist_shift_geo_fac), nx_in);
          printf("Consider using an alternative boundary option.\n");
          printf(ANSI_COLOR_RESET);
        }

        jtwist = twist_sign;
      } 

      x0 = y0 * abs(jtwist)/abs(twist_shift_geo_fac);
    } 
    // if jtwist was set in input file but x0 was not: keep its magnitude, take the direction from the geometry
    else if (x0 < 0.0) {
      if (jtwist*twist_sign < 0) {
        if(iproc==0) printf("Warning: input jtwist = %d links against the geometry's twist (twist_shift_geo_fac = %f). Using jtwist = %d.\n", jtwist, twist_shift_geo_fac, -jtwist);
        jtwist = -jtwist;
      }
      x0 = y0 * abs(jtwist)/abs(twist_shift_geo_fac);
    } 
    // if x0 was set in input file 
    else {
      // compute jtwist that will give x0 ~ the input value
      int jtwist_0 = (int) round(twist_shift_geo_fac/y0*x0);
      
      // if both jtwist and x0 were set in input file, make sure the input jtwist is consistent with the input x0,
      // and print warning if not.
      if (jtwist != -1000) {
        if (jtwist_0 != jtwist) {
          if(iproc==0) printf("Warning: x0 and jtwist set inconsistently. Resetting jtwist = %d\n", jtwist_0);
        }
      }
      if(jtwist_0 == 0) {
        if(iproc==0) {
          printf(ANSI_COLOR_RED);
          printf("Warning: twist_shift_geo_fac is so small that it was giving jtwist=0, but the minimum possible value is |jtwist| = 1.\n");
          printf("Setting jtwist = %d results in x0 = %f, so that kx_max = %f for your grid with Nx = %d.\n", twist_sign, y0/(abs(twist_shift_geo_fac)), ((int)(nx_in-1)/3)/y0*(abs(twist_shift_geo_fac)), nx_in);
          printf("Consider using an alternative boundary option.\n");
          printf(ANSI_COLOR_RESET);
        }

        jtwist_0 = twist_sign;
      } 
      jtwist = jtwist_0;
      // reset x0 to be consistent with the integer jtwist we just computed
      x0 = y0 * abs(jtwist)/abs(twist_shift_geo_fac);
    }
    printf(ANSI_COLOR_MAGENTA);
    if(iproc==0) printf("Using (generalized) twist-and-shift BCs. Final values are jtwist = %d, shat = %f, x0 = %f, y0 = %f\n", jtwist, shat, x0, y0);
  
    printf(ANSI_COLOR_RESET);
  }

} catch (const GridSizeError& error) {
  if(iproc==0) fprintf(stderr, "%s\n", error.what());
  fflush(stderr);
  MPI_Abort(mpcom, 1);
}
