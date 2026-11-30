#pragma once
#include <iostream>
#include <string>
#include <vector>
#include "vmec_variables.h"
#define _USE_MATH_DEFINES
#include <math.h>

class Geometric_coefficients {

 public:
  Geometric_coefficients(char*, VMEC_variables*);
  ~Geometric_coefficients();

  void write_geo_arrays_to_file(double*, double*, double*, double*, double*, double*, double*, double*, double*, double*, double*, double*);
  void write_geo_arrays_to_nc(double*, double*, double*, double*, double*, double*, double*, double*, double*, double*, double*, double*);

  VMEC_variables *vmec;
  std::string outfile_name;
  std::string outnc_name;
  bool usenc;
  std::string filestem;

  template <typename T> int sgn(T val) {
    return (T(0) < val) - (val < T(0));
  }
  
  // output geometric quantities
  double *theta_grid;
  double *bmag;
  double *gradpar;
  double *grho;
  double *gds2;
  double *gds21;
  double *gds22;
  double *gbdrift;
  double *gbdrift0;
  double *cvdrift;
  double *cvdrift0;
  double *bgrad; // mirror-force coefficient gradpar dln(B)/dz (gradpar > 0, z increasing), analytic: |gradpar_pest| dln(B)/dtheta_pest
  
 public:
  // Candidate crossings of the cut levels by the samples' interpolant on one side of theta = 0 (see the .cpp);
  // public and static so that unit_tests/src/test_cut_crossings.cpp can test it on its own.
  struct Cut_crossing { double theta; double level; };
  static std::vector<Cut_crossing> get_cut_crossings(const std::vector<double>& theta, const std::vector<double>& f,
                                                     bool integer_levels, int side);

 private:
  // local variables for computing geometric coefficients
  double L_reference;  
  double edge_toroidal_flux_over_2pi;
  double B_reference;
  double *normalized_toroidal_flux_full_grid;
  double *normalized_toroidal_flux_half_grid;
  double normalized_toroidal_flux_used;
  double *dr2_half;
  double *dr2_full;
  int vmec_radial_index_full[2];
  int vmec_radial_index_half[2];
  double vmec_radial_weight_full[2];
  double vmec_radial_weight_half[2];
  double iota;
  double safety_factor_q;
  double RBzeta_normalized; // I = surface average (m = n = 0 mode) of the covariant B_zeta, / (B_reference L_reference)
  double rhoc;              // surface label r/a = sqrt(s) used by GX's flow-shear drive
  double *d_iota_ds_on_half_grid;
  double *d_pressure_ds_on_half_grid;
  double ds;
  double d_iota_ds;
  double d_pressure_ds;
  double shat;
  int number_field_periods_to_include_final;
  double sqrt_s;
  const double mu_0 = 4.0*M_PI*1.0e-7;

  // One Fourier mode of the chosen flux surface: the VMEC amplitudes interpolated radially to
  // normalized_toroidal_flux_used, each with the half- or full-mesh weights its quantity needs. A quantity is
  // cos_part cos(m theta_vmec - n_nfp zeta) + sin_part sin(...); a stellarator-symmetric equilibrium has only the
  // cos part of B, Jacobian, B^u, B^v, B_u, B_v, R and only the sin part of Z, Lambda, B_s (lasym adds the other).
  struct Harmonic {
    double cos_part, sin_part;
    double value(double cos_angle, double sin_angle) const { return cos_part*cos_angle + sin_part*sin_angle; }
    double slope(double cos_angle, double sin_angle) const { return sin_part*cos_angle - cos_part*sin_angle; } // d/dangle
  };
  struct Nyquist_mode {  // xm_nyq/xn_nyq modes: |B|, Jacobian, B components, d|B|/ds
    int m, n_nfp;
    Harmonic b, sqrt_g, b_sup_theta, b_sup_zeta, b_sub_theta, b_sub_zeta, b_sub_s, db_ds;
  };
  struct Shape_mode {    // xm/xn modes: R, Z, Lambda and their radial derivatives
    int m, n_nfp;
    Harmonic r, z, lambda, dr_ds, dz_ds, dlambda_ds;
  };
  std::vector<Nyquist_mode> nyquist_modes;
  std::vector<Shape_mode> shape_modes;
  double lambda_bound; // sum of the Lambda amplitudes, >= max |Lambda| on the surface
  void set_surface_modes();

  // The coefficients written for GX, evaluated from the Fourier representation at any PEST theta
  // (zeta = (theta - alpha)/iota) with the current zeta_center: no interpolation anywhere.
  struct Field_line_coefficients {
    std::vector<double> bmag, gradpar, grho, gds2, gds21, gds22, gbdrift, gbdrift0, cvdrift, cvdrift0, bgrad;
  };
  Field_line_coefficients evaluate_coefficients(const std::vector<double>& theta_pest) const;
  double get_theta_vmec(double theta_pest, double zeta_point) const;
  // The quantity whose crossings end the tube: gds21, gbdrift0, or (2 shat gds21/gds22) x0/y0 for "fix aspect"
  double cut_function(const Field_line_coefficients&, size_t) const;
  double cut_function_at(double theta_pest) const;
  struct Cut_residual { const Geometric_coefficients* geo; double level; };
  static double cut_residual(double theta_pest, void* params); // cut_function_at - level, for GSL

  // Flux-tube cut: both ends are allowed end points of the boundary condition (see get_cut_ends)
  struct Tube_ends { double left, right; };
  std::vector<Cut_crossing> refine_cut_crossings(const std::vector<Cut_crossing>&, double) const;
  Tube_ends get_cut_ends(const std::vector<double>&, const std::vector<double>&) const;

  // PEST theta of the 2*nzgrid+1 points of GX's grid on [left, right]: uniform in the equal-arc angle
  std::vector<double> get_equal_arc_theta(const Tube_ends&, double& gradpar_equal_arc) const;

  double domain_scaling_factor;
  double x0_over_y0 = 1.0;
  double npol_min = 0.0; // > 0 with a cut: both tube ends beyond +-npol_min pi (see the constructor)

  // misc variables
  int index;
  double min_dr2;

  // input variables for the interface
  std::string vmec_path; // not presently used! 
  std::string out_path;
  std::string file_tag;
  double alpha = 0.0;
  double zeta_center = 0.0;
  int nzgrid = 16;
  double npol = 1;
  int sign_psi;
  double desired_normalized_toroidal_flux = 0.25;
  int vmec_surface_option = 2;
  int verbose = 0;
  bool shift_grad_alpha;
  std::string flux_tube_cut = "none";
  int which_crossing = 1;

};
  
