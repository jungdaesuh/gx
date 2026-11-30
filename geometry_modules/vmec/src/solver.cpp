#include "solver.h"
#include <gsl/gsl_spline.h>

void interp_to_new_grid(double *geo_array_in, double *geo_array_out, double *z_on_theta_grid, double *uniform_grid, int nz_in, int nz_out) {

  gsl_interp_accel *acc = gsl_interp_accel_alloc ();

  gsl_spline *spline = gsl_spline_alloc (gsl_interp_cspline, nz_in);

  gsl_spline_init (spline, z_on_theta_grid, geo_array_in, nz_in);

  for (int j=0; j < nz_out; j++) {
    geo_array_out[j] = gsl_spline_eval(spline, uniform_grid[j], acc);
  }
  
  gsl_spline_free (spline);
  gsl_interp_accel_free (acc);

}

void interp_to_new_grid(double *geo_array_in, float *geo_array_out, double *z_on_theta_grid, float *uniform_grid, int nz_in, int nz_out) {

  gsl_interp_accel *acc = gsl_interp_accel_alloc ();

  gsl_spline *spline = gsl_spline_alloc (gsl_interp_cspline, nz_in);

  gsl_spline_init (spline, z_on_theta_grid, geo_array_in, nz_in);

  for (int j=0; j < nz_out; j++) {
    double z_eval = (double) uniform_grid[j];
    if(j==0 && z_eval < spline->interp->xmin) z_eval = spline->interp->xmin;
    geo_array_out[j] = (float) gsl_spline_eval(spline, z_eval, acc);
  }

  gsl_spline_free (spline);
  gsl_interp_accel_free (acc);

}

void interp_to_new_grid(double *geo_array_in_out, double *z_on_theta_grid, double *uniform_grid, int nz_in, int nz_out) {
  interp_to_new_grid(geo_array_in_out, geo_array_in_out, z_on_theta_grid, uniform_grid, nz_in, nz_out);
}
