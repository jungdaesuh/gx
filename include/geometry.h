#pragma once

#include "gpu_defs.h"
#include "parameters.h"
#include "grids.h"
#include "grad_parallel.h" // MFM
#include "device_funcs.h"
#include "get_error.h"
#include <limits>

// class GradParallel; // Forward Declaration

// How a geometry reader obtains the mirror-force coefficient bgrad = gradpar dln(B)/dz under BgradOption::analytic
// when the file does not provide it. init_geo chooses it, because only init_geo knows which producer wrote the file.
enum class BgradFallback {
  Spectral, // B smooth and periodic along the tube (Miller, GS2, eik/nc files of unspecified origin): calculate_bgrad
  Spline    // tube cut from a 3D equilibrium, B not periodic along it (VMEC, DESC): bgrad_from_bmag_samples
};

class Geometry {
 public:
  explicit Geometry(const Parameters* pars);
  virtual ~Geometry();
  
  float * z_h ;
  float * gbdrift_h ;
  float * grho_h ;
  float * cvdrift_h ;
  float * bmag_h ;
  float * bmagInv_h ;
  float * bgrad_h ;
  float * gds2_h ;
  float * gds21_h ;
  float * gds22_h ;
  float * cvdrift0_h ;
  float * gbdrift0_h ;
  float * jacobian_h ;
  float * vol_fac_h;
  float * flux_fac_h;

  float * z ;
  float * gbdrift ;
  float * grho ;
  float * cvdrift ;
  float * bmag ;
  float * bmagInv ;
  float * bgrad ;
  float * gds2 ;
  float * gds21 ;
  float * gds22 ;
  float * cvdrift0 ;
  float * gbdrift0 ;
  float * jacobian ;
  float * vol_fac;
  float * flux_fac;

  float * gradpar_arr ;
  float * Rplot ;
  float * Zplot ;
  float * aplot ;
  float * Xplot ;
  float * Yplot ;
  float * Rprime ;
  float * Zprime ;
  float * aprime ;
  float * deltaFL ;

  // Scalars written to the output's Geometry group. Every reader sets drhodpsi, gradpar, shat, qsf, kxfac and rmaj.
  // The others hold the value below unless the source supplies one: the neutral value of an axisymmetric tube
  // (theta_scale, alpha, zeta_center, nfp), or NaN where only some sources define the quantity (shift: the s-alpha
  // Shafranov shift; aminor: the minor radius in m, from a geometry file). nperiod is the run's (set by the
  // constructor) unless an eik file gives its own.
  float drhodpsi;
  float gradpar;
  float bi;
  float aminor = std::numeric_limits<float>::quiet_NaN();
  float shat;
  float qsf;
  float kxfac;
  float shift = std::numeric_limits<float>::quiet_NaN();
  float rmaj;
  float theta_scale = 1.0;
  float alpha = 0.0;
  float zeta_center = 0.0;
  int nperiod;
  bool zero_shat_; 
  int nfp = 1;
  // gds21, gds22 at the right end of the tube (z = +pi Zp), the point after GX's last grid point; with the left end
  // (gds21_h[0], gds22_h[0]) they set the twist-and-shift shift. Every geometry reader sets them.
  float gds21_right_end, gds22_right_end;

  // I(psi) = R B_zeta / (a B_ref), B_ref as for bmag, signed as the geometry writes it; drives the
  // parallel-velocity-gradient term when g_pvg() = pvg_factor*g_exb != 0. has_RBzeta is false when the geometry
  // source does not supply I; init_geo then rejects g_pvg() != 0.
  float RBzeta = 0.0;
  bool has_RBzeta = false;
  
  cuComplex * bmag_complex ;
  float * bgrad_temp ;

  // operator arrays
  float * kperp2 ;
  float * omegad ; // still used in closures. Should be cleaned out. 
  float * cv_d ;
  float * gb_d ; 
  float * kperp2_h ;
  int * m0;
  float * deltaKx;
  float * ftwist;
  float gbdrift_max, cvdrift_max, gbdrift0_max, cvdrift0_max;
  float bmag_max, bmag_min;
  
  void initializeOperatorArrays(Parameters* pars, Grids* grids);
  void calculate_bgrad(Grids* grids); // MFM: spectral derivative of bmag, valid only when B is smooth and periodic along the tube
  // Populate bgrad_h and device bgrad from bmag or file_bgrad (length n_in at z_in): BgradOption::spectral always
  // runs calculate_bgrad (stock GX); BgradOption::analytic uses file_bgrad when non-null, else fallback.
  void init_bgrad(double* file_bgrad, double* bmag_in, double* z_in, int n_in, BgradOption option, BgradFallback fallback, Grids* grids);
  void set_bgrad(double* bgrad_in, double* z_in, int n_in, Grids* grids);
  void bgrad_from_bmag_samples(double* bmag_in, double* z_in, int n_in, Grids* grids);

  bool operator_arrays_allocated_;
};

class S_alpha_geo : public Geometry {
 public:
  S_alpha_geo(Parameters* parameters, Grids* grids);

};

class geo_nc : public Geometry {
 public:
  geo_nc(Parameters* parameters, Grids* grids, BgradFallback bgrad_fallback);
};

// MFM
class Eik_geo : public Geometry {
 public:
  Eik_geo(Parameters* parameters, Grids* grids, BgradFallback bgrad_fallback);

};

Geometry* init_geo(Parameters* pars, Grids* grids);
// Runs a geometry module command on one rank; removes geofile first and stops every rank if the command fails.
void run_geometry_script(const char* command, const std::string& geofile);
void write_eiktest_in(Parameters *pars, Grids *grids);

//void set_geometry(input_parameters_struct * pars, grids_struct * grids, geometry_coefficents_struct * geo, struct gx_parameters_struct * gxpars);

//void copy_geo_arrays_to_device(geometry_coefficents_struct * geo, geometry_coefficents_struct * geo_h, input_parameters_struct * pars, int Nz);


