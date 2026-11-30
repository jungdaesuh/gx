// Adapted from Fortran full surface module written by:
// Matt Landreman, University of Maryland

#include <iostream>
#include "geometric_coefficients.h"
#include <netcdf.h>
#include <cmath>
#include "vmec_variables.h"
#include "module_abort.h"
#include <algorithm>
#include <fstream>
#include <iomanip>
#include <vector>
#include <gsl/gsl_roots.h>
#include <gsl/gsl_errno.h>
#include <cfloat>
#include "toml.hpp"
#include "toml_input.h"

#define ERR(e) {printf("Error: %s. See file: %s, line %d\n", nc_strerror(e),__FILE__,__LINE__); vmec_module_abort(2);}

using namespace std;

Geometric_coefficients::Geometric_coefficients(char *nml_file, VMEC_variables *vmec_vars)
try : vmec(vmec_vars) {

  const auto nml = toml::parse(nml_file); 
  toml_input::table tnml{nml, ""};

  if (nml.contains("Dimensions")) tnml = {toml::find(nml, "Dimensions"), "Dimensions"};
  int ntheta = toml_input::find_or <int> (tnml, "ntheta", 32);
  nzgrid = ntheta/2;

  if (nml.contains("Domain")) tnml = {toml::find(nml, "Domain"), "Domain"};
  string boundary = toml_input::find_or <std::string> (tnml, "boundary", "linked" );
  float y0 = toml_input::find_or <float> (tnml, "y0", 10.0  );
  float x0 = toml_input::find_or <float> (tnml, "x0", (double) y0 ); // default to aspect ratio = 1 in this module
  x0_over_y0 = (double) x0 / y0;
  if (boundary == "exact periodic") flux_tube_cut = "gds21";
  else if (boundary == "continuous drifts") flux_tube_cut = "gbdrift0";
  else if (boundary == "fix aspect") flux_tube_cut = "aspect";
  else flux_tube_cut = "none";

  if (nml.contains("Geometry")) tnml = {toml::find(nml, "Geometry"), "Geometry"};

  usenc   = toml_input::find_or <bool> (tnml, "usenc", true);
  vmec_path   = toml_input::find_or <string> (tnml, "vmec_path", ""); // not presently used!
  out_path  = toml_input::find_or <string> (tnml, "out_path", "");
  npol = toml_input::find_or <double> (tnml, "npol", 1.0);
  if (!(std::isfinite(npol) && npol > 0.)) {
    std::cout << "Error: npol = " << npol << " must be finite and > 0. Exiting...\n";
    vmec_module_abort(1);
  }
  // allow normalized toroidal flux to be specified 
  // by "desired_normalized_toroidal_flux" or just "torflux"
  desired_normalized_toroidal_flux =
    toml_input::find_or <double> (tnml, "desired_normalized_toroidal_flux", 0.25);
  desired_normalized_toroidal_flux = 
    toml_input::find_or <double> (tnml, "torflux", desired_normalized_toroidal_flux);
  vmec_surface_option = toml_input::find_or <int> (tnml, "vmec_surface_option", 0);
  // npol_min (named after pyvmec's input) acts only with a cut (boundary "exact periodic", "continuous drifts",
  // "fix aspect"): crossings are searched for on PEST theta in [-2 npol_min pi, 2 npol_min pi] (npol is not used),
  // both ends lie beyond +-npol_min pi, and which_crossing = k >= 0 selects the (k+1)-th crossing beyond npol_min pi
  // (default 0), k < 0 the |k|-th from the end. Without a cut it is ignored and the tube is [-npol pi, npol pi].
  // pyvmec differs: Boozer theta, a symmetric +-theta cut from the right-hand crossing only.
  npol_min = toml_input::find_or <double> (tnml, "npol_min", 0.0);
  if (!(std::isfinite(npol_min) && npol_min >= 0.)) {
    std::cout << "Error: npol_min = " << npol_min << " must be finite and >= 0 (0: not used). Exiting...\n";
    vmec_module_abort(1);
  }
  which_crossing = toml_input::find_or <int> (tnml, "which_crossing", (npol_min > 0. && flux_tube_cut != "none") ? 0 : -1);
  file_tag = toml_input::find_or <string> (tnml, "file_tag", ""); // new TQ 8.14
  verbose = toml_input::find_or <int> (tnml, "verbose", 0);

  char run_name[1000];
  strncpy(run_name, nml_file, strlen(nml_file)-3);
  run_name[strlen(nml_file)-3] = '\0';
  filestem.assign(run_name);

  // ------------------------------------------------------------------------
  // ------------------------------------------------------------------------
  // INPUT PARAMETERS
  // the following are literals for now, but should be input file parameters
  //  alpha = 0.0;
  //  nzgrid = 64;
  //  npol = 2;
  //  desired_normalized_toroidal_flux = 0.25;
  ////////////////////////
  // values for comparison with GIST files that are at surf=12
  //  desired_normalized_toroidal_flux = 0.12755; // W7-X
  // desired_normalized_toroidal_flux = 0.19531; // Quasdex
  //  desired_normalized_toroidal_flux = 0.26042; // NCSX
  ////////////////////////
  //  vmec_surface_option = 2;
  //  flux_tube_cut = "gds21"; // default is "none"
  // the following are used or ignored based on choice of flux_tube_cut
  //  which_crossing = 4;
  
  // ------------------------------------------------------------------------
  // ------------------------------------------------------------------------
  
  std::cout << "\nRunning VMEC geometry module...\n";
  if(!verbose) std::cout << "For more detailed output set verbose = 1 in [Geometry] section of input file\n";
  
  // Reference length and magnetic field are chosen to be the GIST values
  // MM * may have to adapt this for GX normalizations
  if(verbose) std::cout << "Phi_vmec at LCFS = " << vmec->phi[vmec->ns-1] << "\n";

  // Note the first index difference of Fortran and c++ arrays
  // factor of signgs must be there, or sign errors result (in gds21 and the drifts)
  edge_toroidal_flux_over_2pi = vmec->signgs * ( vmec->phi[vmec->ns-1] / (2*M_PI) );
  sign_psi = vmec->phi[vmec->ns-1] / abs(vmec->phi[vmec->ns-1]);
  L_reference = vmec->Aminor_p;
  B_reference = abs((2*edge_toroidal_flux_over_2pi) / (L_reference*L_reference));
  if(verbose) {
    std::cout << "Reference Length = " << L_reference << "\n";
    std::cout << "Reference B Field = " << B_reference << "\n";
  }

  // ------------------------------------------------------------
  // Allocate full and half grids of normalized toroidal flux

  normalized_toroidal_flux_full_grid = new double[vmec->ns];
  normalized_toroidal_flux_half_grid = new double[vmec->ns-1];
  for (int i=0; i<vmec->ns; i++) {
    normalized_toroidal_flux_full_grid[i] = static_cast<double>(i)/(vmec->ns-1);
    //    std::cout << normalized_toroidal_flux_full_grid[i] << "\n";
  }

  for (int i=0; i<vmec->ns-1; i++) {
    normalized_toroidal_flux_half_grid[i] = 0.5*(normalized_toroidal_flux_full_grid[i] + normalized_toroidal_flux_full_grid[i+1]);
    //    std::cout << normalized_toroidal_flux_half_grid[i] << "\n";
  }

  /* ------------------------------------------------------------
   Determine flux surface to use based on user inputs:
   -- desired_normalized_toroidal_flux
   -- vmec_surface_option

   Possible values of vmec_surface_option:
   0 = use exact radius requested
   1 = use nearest value of the VMEC half grid
   2 = use nearest value of the VMEC full grid
  */
  // Checked as requested, before options 1 and 2 snap it to a grid node: there an out-of-range value would run on the
  // nearest end node and a NaN (every dr2 < min_dr2 false) on node 0, the near-axis surface. Written so that a NaN
  // fails the check too.
  if (!(desired_normalized_toroidal_flux >= 0 && desired_normalized_toroidal_flux <= 1)) {
    std::cout << "Error! desired_normalized_toroidal_flux (torflux) = " << desired_normalized_toroidal_flux
              << " must be in [0, 1]\n";
    vmec_module_abort(1);
  }
  dr2_half = new double[vmec->ns-1];
  dr2_full = new double[vmec->ns];
  
  switch (vmec_surface_option) {
    
  case 0:
    // use exact radius requested
    normalized_toroidal_flux_used = desired_normalized_toroidal_flux;
    if(verbose) std::cout << "normalized flux used = " << normalized_toroidal_flux_used << "\n";
    break;
      
  case 1:
    // use nearest value of the VMEC half grid
    for (int i=0; i<vmec->ns-1; i++) {
      dr2_half[i] = std::pow(normalized_toroidal_flux_half_grid[i] - desired_normalized_toroidal_flux,2);
      //      std::cout << "dr2["<< i << "] = " << dr2_half[i] << "\n";
    }

    index = 0;
    min_dr2 = dr2_half[0];
    // Find the index of minimum error (?)
    for (int i=1; i<vmec->ns-1; i++) {
      if (dr2_half[i] < min_dr2) {
	index = i;
	min_dr2 = dr2_half[i];
      }
    }
    normalized_toroidal_flux_used = normalized_toroidal_flux_half_grid[index];
    if(verbose) std::cout << "normalized flux used = " << normalized_toroidal_flux_used << "\n";
    break;

  case 2:
    // use nearest value of VMEC full grid
    for (int i=0; i<vmec->ns; i++) {
      dr2_full[i] = std::pow(normalized_toroidal_flux_full_grid[i] - desired_normalized_toroidal_flux,2);
    }
    index = 0;
    min_dr2 = dr2_full[0];

    // Find the index of minimum error (?)
    for (int i=1; i<vmec->ns; i++) {
      if (dr2_full[i] < min_dr2) {
	index = i;
	min_dr2 = dr2_full[i];
      }
    }
    normalized_toroidal_flux_used = normalized_toroidal_flux_full_grid[index];
    if(verbose) std::cout << "normalized flux used = " << normalized_toroidal_flux_used << "\n";
    break;

  default:
    std::cout << "Error! vmec_surface_option must be 0, 1, or 2. It is instead " << vmec_surface_option << "\n";
    vmec_module_abort(1);
  }
  delete[] dr2_half;
  delete[] dr2_full;

  /* In general, we get quantities for gs2 by linear interpolation, taking a weighted average of the quantity from 2 surfaces in the VMEC file. Sometimes the weights are 0 and 1, i.e. no interpolation is needed.
  
     For any VMEC quantity Q on the full grid, the value used in GS2 will be Q_gs2 = Q(vmec_radial_index_full(1))*vmec_radial_weight_full(1) + Q(vmec_radial_index_full(2))*vmec_radial_weight_full(2)

     For any VMEC quantity Q on the half grid, the value used in GS2 will be Q_gs2 = Q(vmec_radial_index_half(1))*vmec_radial_weight_half(1) + Q(vmec_radial_index_half(2))*vmec_radial_weight_half(2)
  */

  // For quantities on the full grid (normalized_toroidal_flux_used is in [0, 1]: the request was checked above, and
  // options 1 and 2 return a grid node)
  if (normalized_toroidal_flux_used == 1) {
    vmec_radial_index_full[0] = vmec->ns - 2;
    vmec_radial_index_full[1] = vmec->ns - 1;
    vmec_radial_weight_full[0] = 0.0;
  }
  else {
    //std::cout << "***********************************************\n";
    //std::cout << "confusing issue with indexing compared to fortran code. Check for more cases\n";
    // the full mesh is s_j = j/(ns-1), j = 0 .. ns-1: interpolate between j0 = floor(s (ns-1)) and j0 + 1
    vmec_radial_index_full[0] = std::min((int) std::floor(normalized_toroidal_flux_used*(vmec->ns - 1)), vmec->ns - 2);
    vmec_radial_index_full[1] = vmec_radial_index_full[0] + 1;
    //    std::cout << "vmec_radial_index_full[0, 1] = " << vmec_radial_index_full[0] << ", " << vmec_radial_index_full[1] << "\n";
    vmec_radial_weight_full[0] = vmec_radial_index_full[0] - normalized_toroidal_flux_used*(vmec->ns - 1.0)+1;
  }
  vmec_radial_weight_full[1] = 1.0 - vmec_radial_weight_full[0];
  //  std::cout << "vmec_radial_weight_full[0, 1] = " << vmec_radial_weight_full[0] << ", " << vmec_radial_weight_full[1] << "\n";

  // Handle quantities for the half grid:

  if (normalized_toroidal_flux_used < normalized_toroidal_flux_half_grid[0]) {
    std::cout << "Warning: extrapolating beyond the end of VMEC's half grid\n";
    std::cout << "(Extrapolating towards the magnetic axis) Results are likely to be inaccurate\n";
    
  // starting at element 2 since element 1 is always 0 for quantities on the half grid
    vmec_radial_index_half[0] = 1;
    vmec_radial_index_half[1] = 2;
    vmec_radial_weight_half[0] = (normalized_toroidal_flux_half_grid[1] - normalized_toroidal_flux_used) / (normalized_toroidal_flux_half_grid[1] - normalized_toroidal_flux_half_grid[0]);
  }
  
  else if (normalized_toroidal_flux_used > normalized_toroidal_flux_half_grid[vmec->ns-2]) {
    std::cout << "Warning: extrapolating beyond the end of VMEC's half grid\n";
    std::cout << "(Extrapolating towards the last closed flux surface) Results may be inaccurate\n";
    // largest index of half grid is vmec->ns - 2
    vmec_radial_index_half[0] = vmec->ns - 2;
    vmec_radial_index_half[1] = vmec->ns - 1;
    vmec_radial_weight_half[0] = (normalized_toroidal_flux_half_grid[vmec->ns-2] - normalized_toroidal_flux_used) / (normalized_toroidal_flux_half_grid[vmec->ns-2] - normalized_toroidal_flux_half_grid[vmec->ns-3]);
  }

  else if (normalized_toroidal_flux_used == normalized_toroidal_flux_half_grid[vmec->ns-2]) {
    // we are exactly at the last point of the half grid
    vmec_radial_index_half[0] = vmec->ns - 2;
    vmec_radial_index_half[1] = vmec->ns - 1;
    vmec_radial_weight_half[0] = 0.0;
  }

  else {
    // normalized_toroidal_flux_used is inside the half grid
    // this is the most common case
    // floor(s (ns-1) + 0.5) is ns-1 for s an ulp below the last half-grid node: cap it so the pair stays inside
    vmec_radial_index_half[0] = std::min((int) std::floor(normalized_toroidal_flux_used*(vmec->ns-1) + 0.5), vmec->ns - 2);
    if (vmec_radial_index_half[0] < 2) {
      // This can occur sometimes due to roundoff error
      vmec_radial_index_half[0] = 2;
    }
    vmec_radial_index_half[1] = vmec_radial_index_half[0] + 1;
    vmec_radial_weight_half[0] = vmec_radial_index_half[0] - normalized_toroidal_flux_used*(vmec->ns - 1.0) + 0.5;
  }
  vmec_radial_weight_half[1] = 1.0 - vmec_radial_weight_half[0];
  //  std::cout << "***********************************************\n";
  //  std::cout << "confusing issue with indexing compared to fortran code. Check for more cases\n";
  
  if (verbose) {
    /*    if (abs(vmec_radial_weight_half[0] < 1.e-14)) {
      std::cout << "Using radial index " << vmec_radial_index_half[1] << "of " << vmec->ns-1 << "from VMEC's half mesh\n";
      }
    else if (abs(vmec_radial_weight_half[1]) < 1.e-14) {
      std::cout << "Using radial index " << vmec_radial_index_half[0] << "of " << vmec->ns-1 << "from VMEC's half mest\n";
    }
    else {*/
      std::cout << "Interpolating using radial indices " << vmec_radial_index_half[0] << " and " << vmec_radial_index_half[1] << " of " << vmec->ns-1 << " from VMEC's half mesh\n";
      std::cout << "Weight for half mesh = " << vmec_radial_weight_half[0] << " and " << vmec_radial_weight_half[1] << "\n";
      std::cout << "Interpolating using radial indicies " << vmec_radial_index_full[0] << " and " << vmec_radial_index_full[1] << " of " << vmec->ns << " from VMEC's full mesh\n";
      std::cout << "Weight for full mesh = " << vmec_radial_weight_full[0] << " and " << vmec_radial_weight_full[1] << "\n";
    
  }

  // Evaluate several radial-profile functions at the flux surface we ended up choosing

  iota = vmec->iotas[vmec_radial_index_half[0]]*vmec_radial_weight_half[0] + vmec->iotas[vmec_radial_index_half[1]]*vmec_radial_weight_half[1];
  //iota = vmec->iotaf[vmec_radial_index_full[0]]*vmec_radial_weight_full[0] + vmec->iotaf[vmec_radial_index_full[1]]*vmec_radial_weight_full[1];
  if (verbose) { std::cout << "iota = " << iota << "\n"; }
  safety_factor_q = 1./iota;

  // I(psi) for the parallel-velocity-gradient drive: the m = n = 0 Fourier mode of the covariant toroidal field
  // B_zeta (half grid, interpolated like iota). For an axisymmetric equilibrium B_zeta = R B_phi is constant on
  // the surface and this is exactly I; for a stellarator it is the angle average, i.e. a rigid-toroidal-rotation model.
  RBzeta_normalized = 0.0;
  for (int imn_nyq=0; imn_nyq<vmec->mnmax_nyq; imn_nyq++) {
    if (vmec->xm_nyq[imn_nyq] == 0 && vmec->xn_nyq[imn_nyq] == 0) {
      for (int isurf=0; isurf<2; isurf++) {
        RBzeta_normalized += vmec->bsubvmnc[imn_nyq + vmec_radial_index_half[isurf]*vmec->mnmax_nyq] * vmec_radial_weight_half[isurf];
      }
    }
  }
  RBzeta_normalized /= B_reference * L_reference;
  rhoc = sqrt(normalized_toroidal_flux_used);
  if (verbose) { std::cout << "I = R B_zeta / (a B_ref) = " << RBzeta_normalized << ", rhoc = sqrt(s) = " << rhoc << "\n"; }
  if (vmec->ntor > 0) {
    std::cout << "Note: non-axisymmetric equilibrium; a flow-shear run (g_exb != 0) uses I = <B_zeta> = " << RBzeta_normalized
              << " in the parallel-velocity-gradient drive (rigid toroidal rotation model).\n";
  }

  d_iota_ds_on_half_grid = new double[vmec->ns]{};
  /*  double *d_iota_ds_on_full_grid = new double[vmec->ns-1]{};
  double *dq_ds_half_grid = new double[vmec->ns]{};
  double temp_d_iota;*/
  d_pressure_ds_on_half_grid = new double[vmec->ns]{};

  ds = normalized_toroidal_flux_full_grid[1] - normalized_toroidal_flux_full_grid[0];
  if (verbose) { std::cout << "ds = " << ds << "\n"; }

  for (int i=1; i<vmec->ns; i++) {
    //d_iota_ds_on_half_grid[i] = (vmec->iotas[i] - vmec->iotas[i-1]) / ds;
    //dq_ds_half_grid[i] = (1./(vmec->iotaf[i]) - 1./(vmec->iotaf[i-1])) / ds;
    d_iota_ds_on_half_grid[i] = (vmec->iotaf[i] - vmec->iotaf[i-1]) / ds;
    d_pressure_ds_on_half_grid[i] = (vmec->presf[i] - vmec->presf[i-1]) / ds;
    //    std::cout << "iota[1] = " << iotaf_vmec[i] << ", iota[0] = " << iotaf_vmec[i-1] << "\n";
    //    std::cout << "diota/ds = " << d_iota_ds_on_half_grid[i] << "\n";
  }
  /*  for (int i=1; i<vmec->ns-1; i++) {
    d_iota_ds_on_full_grid[i] = (vmec->iotas[i] - vmec->iotas[i-1]) / ds;
    }*/
  //  d_iota_ds = d_iota_ds_on_half_grid[vmec_radial_index_full[0]]*vmec_radial_weight_full[0] + d_iota_ds_on_half_grid[vmec_radial_index_full[1]]*vmec_radial_weight_full[1];
  //  temp_d_iota = d_iota_ds_on_full_grid[vmec_radial_index_full[0]+1]*vmec_radial_weight_full[0] + d_iota_ds_on_full_grid[vmec_radial_index_full[1]+1]*vmec_radial_weight_full[1];
  //  std::cout << "temp_d_iota = " << temp_d_iota << "\n";
  d_iota_ds = d_iota_ds_on_half_grid[vmec_radial_index_half[0]]*vmec_radial_weight_half[0] + d_iota_ds_on_half_grid[vmec_radial_index_half[1]]*vmec_radial_weight_half[1];
  d_pressure_ds = d_pressure_ds_on_half_grid[vmec_radial_index_half[0]]*vmec_radial_weight_half[0] + d_pressure_ds_on_half_grid[vmec_radial_index_half[1]]*vmec_radial_weight_half[1];

  // shat = (r/q)(dq/dr) where r = a sqrt(s)
  //      = -(r/iota)(d iota / dr) = -2 (s/iota) (d iota/ ds)
  shat = (-2 * normalized_toroidal_flux_used / iota) * d_iota_ds;
  //double shat2 = (-2 * normalized_toroidal_flux_used / iota) * temp_d_iota;
  
  delete[] d_iota_ds_on_half_grid;
  delete[] d_pressure_ds_on_half_grid;
  if (verbose) {
    std::cout << "shat = " << shat << "\n";
    //    std::cout << "shat2 = " << shat2 << "\n";
    std::cout << "d iota / ds = " << d_iota_ds << "\n";
    std::cout << "d pressure / ds = " << d_pressure_ds << "\n";
  }

  // ----------------------------------------------------------------------
  // Field line and Fourier representation of the surface
  //

  // The field line is theta_pest - iota zeta = alpha, i.e. zeta = (theta_pest - alpha)/iota; by default
  // alpha = -iota zeta_center, so that theta_pest = 0 lies at zeta = zeta_center. grad alpha is the gradient of
  // theta_pest - iota(s) (zeta - zeta_center), the same label up to the flux function iota zeta_center: zeta_center
  // sets the origin of the secular term (zero when shift_grad_alpha = false).
  zeta_center  = toml_input::find_or <double> (tnml, "zeta_center", 0.0);
  alpha  = toml_input::find_or <double> (tnml, "alpha", -iota*zeta_center);
  shift_grad_alpha = toml_input::find_or <bool> (tnml, "shift_grad_alpha", true);
  if(!shift_grad_alpha) zeta_center = 0.0;

  sqrt_s = sqrt(normalized_toroidal_flux_used);
  set_surface_modes();

  // ---------------------------------------------------------------------
  // Tube ends: [-npol pi, npol pi] without a cut. With a cut, the crossings are located on the field line
  // sampled on [-npol pi, npol pi] ([-2 npol_min pi, 2 npol_min pi] when npol_min is set, as in the pyvmec
  // module) at a spacing of at most pi/128, independent of ntheta, and refined on the Fourier representation.
  // ---------------------------------------------------------------------
  Tube_ends ends {-npol*M_PI, npol*M_PI};

  if (flux_tube_cut == "none") {
    std::cout << "***************************************************\n";
    std::cout << "You have chosen not to take a cut of the flux tube.\n";
    std::cout << "***************************************************\n";
  }
  else {
    if (flux_tube_cut == "gds21") {
      std::cout << "***************************************************************************\n";
      std::cout << "You have chosen to cut the flux tube to enforce exact periodicity (gds21=0)\n";
      std::cout << "***************************************************************************\n";
    }
    else if (flux_tube_cut == "gbdrift0") {
      std::cout << "***************************************************************************************\n";
      std::cout << "You have chosen to cut the flux tube to enforce continuous magnetic drifts (gbdrift0=0)\n";
      std::cout << "***************************************************************************************\n";
    }
    else if (flux_tube_cut == "aspect") {
      std::cout << "*************************************************************************\n";
      std::cout << "You have chosen to cut the flux tube to enforce y0/x0 = " << y0/x0 << "\n";
      std::cout << "*************************************************************************\n";
    }
    else {
      std::cout << "Error: the string " << flux_tube_cut << " is not valid.\n";
      std::cout << "This must be set to: none, gds21, gbdrift0, or aspect. Exiting...\n";
      vmec_module_abort(1);
    }

    const double theta_sample_max = ((npol_min > 0.) ? 2.*npol_min : npol)*M_PI;
    // at least 2 intervals per side: the crossing search fits cubics through 4 samples
    const int nsample_half = std::max(2, (int) ceil(theta_sample_max / (M_PI/128.)));
    std::vector<double> theta_sample (2*nsample_half+1);
    for (int i=0; i<2*nsample_half+1; i++) theta_sample[i] = (theta_sample_max*(i-nsample_half))/nsample_half;

    const Field_line_coefficients sampled = evaluate_coefficients(theta_sample);
    std::vector<double> cut_sample (theta_sample.size());
    for (size_t i=0; i<theta_sample.size(); i++) cut_sample[i] = cut_function(sampled, i);

    ends = get_cut_ends(theta_sample, cut_sample);
  }

  // ---------------------------------------------------------------------
  // GX's grid: 2*nzgrid+1 points uniform in the equal-arc angle z in [-pi, pi] (gradpar = const), every
  // coefficient evaluated at its point from the Fourier representation
  // ---------------------------------------------------------------------
  double gradpar_equal_arc;
  const std::vector<double> theta_final = get_equal_arc_theta(ends, gradpar_equal_arc);
  const Field_line_coefficients final_coefficients = evaluate_coefficients(theta_final);

  // Flux tube length is always scaled to [-pi,pi] for GX grid files. The variable domain_scaling_factor accounts for that scaling for plotting results on the actual flux tube domain
  domain_scaling_factor = (ends.right - ends.left)/(2.*M_PI);
  std::cout << "Final (unscaled) theta grid goes from [" << ends.left << "," << ends.right << "]\n";
  std::cout << "domain_scaling_factor = " << domain_scaling_factor << " so that scaled theta grid is [-pi, pi]\n";

  theta_grid = new double[2*nzgrid+1]{};
  bmag = new double[2*nzgrid+1]{};
  gradpar = new double[2*nzgrid+1]{};
  grho = new double[2*nzgrid+1]{};
  gds2 = new double[2*nzgrid+1]{};
  gds21 = new double[2*nzgrid+1]{};
  gds22 = new double[2*nzgrid+1]{};
  gbdrift = new double[2*nzgrid+1]{};
  gbdrift0 = new double[2*nzgrid+1]{};
  cvdrift = new double[2*nzgrid+1]{};
  cvdrift0 = new double[2*nzgrid+1]{};
  bgrad = new double[2*nzgrid+1]{};

  for (int itheta=0; itheta<2*nzgrid+1; itheta++) {
    theta_grid[itheta] = (M_PI*(itheta-nzgrid))/nzgrid;
    bmag[itheta] = final_coefficients.bmag[itheta];
    gradpar[itheta] = gradpar_equal_arc;
    grho[itheta] = final_coefficients.grho[itheta];
    gds2[itheta] = final_coefficients.gds2[itheta];
    gds21[itheta] = final_coefficients.gds21[itheta];
    gds22[itheta] = final_coefficients.gds22[itheta];
    gbdrift[itheta] = final_coefficients.gbdrift[itheta];
    gbdrift0[itheta] = final_coefficients.gbdrift0[itheta];
    cvdrift[itheta] = final_coefficients.cvdrift[itheta];
    cvdrift0[itheta] = final_coefficients.cvdrift0[itheta];
    bgrad[itheta] = final_coefficients.bgrad[itheta];
  }

  std::cout << "Tube ends: 2*shat*gds21/gds22 = " << setprecision(15) << 2.*shat*gds21[0]/gds22[0] << " (left), "
            << 2.*shat*gds21[2*nzgrid]/gds22[2*nzgrid] << " (right); zeta_center = " << zeta_center << setprecision(6) << "\n";

  if(verbose) {
    std::cout << "Final gds21 = [";
    for (int itheta=0; itheta<2*nzgrid+1; itheta++) std::cout << gds21[itheta] << ", ";
    std::cout << "]\n\n";

    std::cout << "Final gbdrift0 = [";
    for (int itheta=0; itheta<2*nzgrid+1; itheta++) std::cout << gbdrift0[itheta] << ", ";
    std::cout << "]\n\n";

    std::cout << "Final twist_shift_geo_fac = [";
    for (int itheta=0; itheta<2*nzgrid+1; itheta++) std::cout << 2.*shat*gds21[itheta]/gds22[itheta] << ", ";
    std::cout << "]\n\n";
  }

  write_geo_arrays_to_file(theta_grid, bmag, gradpar, grho, gds2, gds21, gds22, gbdrift, gbdrift0, cvdrift, cvdrift0, bgrad);
  write_geo_arrays_to_nc(theta_grid, bmag, gradpar, grho, gds2, gds21, gds22, gbdrift, gbdrift0, cvdrift, cvdrift0, bgrad);


  std::cout << "Finished creating grid file\n";
} catch (const toml_input::input_error& e) {
  printf("%s\n", e.what());
  vmec_module_abort(1);
}

// Radially interpolated Fourier amplitudes of the chosen surface. Half-mesh quantities (B, Jacobian, B
// components, Lambda) use the half-mesh weights, full-mesh ones (R, Z, B_sub_s) the full-mesh weights; the
// radial derivatives are the finite differences across VMEC's meshes, taken to the other mesh.
void Geometric_coefficients::set_surface_modes() {
  const int ns = vmec->ns;
  std::vector<double> d_ds (ns);

  // d/ds of a half-mesh quantity, on the full mesh (end points extrapolated)
  auto half_mesh_derivative = [&](const double* q, int imn, int mnmax_q) {
    for (int i=1; i<ns-1; i++) d_ds[i] = (q[imn + (i+1)*mnmax_q] - q[imn + i*mnmax_q]) / ds;
    d_ds[0] = d_ds[1];
    d_ds[ns-1] = d_ds[ns-2];
    return d_ds[vmec_radial_index_full[0]]*vmec_radial_weight_full[0] + d_ds[vmec_radial_index_full[1]]*vmec_radial_weight_full[1];
  };
  // d/ds of a full-mesh quantity, on the half mesh
  auto full_mesh_derivative = [&](const double* q, int imn, int mnmax_q) {
    d_ds[0] = 0;
    for (int i=1; i<ns; i++) d_ds[i] = (q[imn + i*mnmax_q] - q[imn + (i-1)*mnmax_q]) / ds;
    return d_ds[vmec_radial_index_half[0]]*vmec_radial_weight_half[0] + d_ds[vmec_radial_index_half[1]]*vmec_radial_weight_half[1];
  };
  auto on_half_mesh = [&](const double* q, int imn, int mnmax_q) {
    return q[imn + vmec_radial_index_half[0]*mnmax_q]*vmec_radial_weight_half[0] + q[imn + vmec_radial_index_half[1]*mnmax_q]*vmec_radial_weight_half[1];
  };
  auto on_full_mesh = [&](const double* q, int imn, int mnmax_q) {
    return q[imn + vmec_radial_index_full[0]*mnmax_q]*vmec_radial_weight_full[0] + q[imn + vmec_radial_index_full[1]*mnmax_q]*vmec_radial_weight_full[1];
  };

  // cos and sin parts: VMEC's ...mnc and ...mns arrays; the non-stellarator-symmetric family is read only with lasym
  const bool lasym = vmec->lasym;
  const int mn_nyq = vmec->mnmax_nyq;
  auto half = [&](const double* cos_mn, const double* sin_mn, int imn) {
    return Harmonic {on_half_mesh(cos_mn, imn, mn_nyq), sin_mn ? on_half_mesh(sin_mn, imn, mn_nyq) : 0.};
  };
  nyquist_modes.clear();
  for (int imn=0; imn<mn_nyq; imn++) {
    nyquist_modes.push_back({vmec->xm_nyq[imn], vmec->xn_nyq[imn],
      half(vmec->bmnc, lasym ? vmec->bmns : nullptr, imn),
      half(vmec->gmnc, lasym ? vmec->gmns : nullptr, imn),
      half(vmec->bsupumnc, lasym ? vmec->bsupumns : nullptr, imn),
      half(vmec->bsupvmnc, lasym ? vmec->bsupvmns : nullptr, imn),
      half(vmec->bsubumnc, lasym ? vmec->bsubumns : nullptr, imn),
      half(vmec->bsubvmnc, lasym ? vmec->bsubvmns : nullptr, imn),
      {lasym ? on_full_mesh(vmec->bsubsmnc, imn, mn_nyq) : 0., on_full_mesh(vmec->bsubsmns, imn, mn_nyq)},
      {half_mesh_derivative(vmec->bmnc, imn, mn_nyq), lasym ? half_mesh_derivative(vmec->bmns, imn, mn_nyq) : 0.}});
  }

  const int mn = vmec->mnmax;
  shape_modes.clear();
  for (int imn=0; imn<mn; imn++) {
    shape_modes.push_back({vmec->xm[imn], vmec->xn[imn],
      {on_full_mesh(vmec->rmnc, imn, mn), lasym ? on_full_mesh(vmec->rmns, imn, mn) : 0.},
      {lasym ? on_full_mesh(vmec->zmnc, imn, mn) : 0., on_full_mesh(vmec->zmns, imn, mn)},
      {lasym ? on_half_mesh(vmec->lmnc, imn, mn) : 0., on_half_mesh(vmec->lmns, imn, mn)},
      {full_mesh_derivative(vmec->rmnc, imn, mn), lasym ? full_mesh_derivative(vmec->rmns, imn, mn) : 0.},
      {lasym ? full_mesh_derivative(vmec->zmnc, imn, mn) : 0., full_mesh_derivative(vmec->zmns, imn, mn)},
      {lasym ? half_mesh_derivative(vmec->lmnc, imn, mn) : 0., half_mesh_derivative(vmec->lmns, imn, mn)}});
  }
  lambda_bound = 0.;
  for (const Shape_mode& mode : shape_modes) lambda_bound += abs(mode.lambda.cos_part) + abs(mode.lambda.sin_part);
}

// theta_vmec on the surface where theta_pest = theta_vmec + Lambda(theta_vmec, zeta), to roundoff: Newton's method,
// kept by bisection inside the bracket theta_pest +- (1 + lambda_bound), which contains a root because
// |Lambda| <= lambda_bound (the sum of the Lambda amplitudes). The residual is checked after the solve, and a
// failure stops the run with a message.
double Geometric_coefficients::get_theta_vmec(double theta_pest, double zeta_point) const {
  auto residual_and_slope = [&](double x, double& slope) {
    double residual = x - theta_pest;
    slope = 1.;
    for (const Shape_mode& mode : shape_modes) {
      const double angle = mode.m*x - mode.n_nfp*zeta_point;
      const double sin_angle = sin(angle), cos_angle = cos(angle);
      residual += mode.lambda.value(cos_angle, sin_angle);
      slope += mode.m*mode.lambda.slope(cos_angle, sin_angle);
    }
    return residual;
  };

  const double half_width = 1. + lambda_bound;
  double lower = theta_pest - half_width, upper = theta_pest + half_width, x = theta_pest, slope;
  for (int iter = 0; iter < 200; iter++) {
    const double residual = residual_and_slope(x, slope);
    if (residual == 0.) break;
    if (residual < 0.) lower = x; else upper = x;
    double x_next = x - residual/slope;
    if (!(slope > 0.) || x_next <= lower || x_next >= upper) x_next = 0.5*(lower + upper);
    const bool converged = abs(x_next - x) <= 4.*DBL_EPSILON*std::max(1., abs(x));
    x = x_next;
    if (converged) break;
  }

  const double residual = residual_and_slope(x, slope);
  if (!(abs(residual) <= 1.e-10*std::max(1., abs(theta_pest)))) {
    std::cout << "Error: no theta_vmec with theta_vmec + Lambda = theta_pest = " << theta_pest << " at zeta = " << zeta_point
              << " (residual " << residual << " at theta_vmec = " << x << "). Exiting...\n";
    vmec_module_abort(1);
  }
  return x;
}

Geometric_coefficients::Field_line_coefficients Geometric_coefficients::evaluate_coefficients(const std::vector<double>& theta_pest) const {
  const size_t npoints = theta_pest.size();
  Field_line_coefficients c;
  for (std::vector<double>* v : {&c.bmag, &c.gradpar, &c.grho, &c.gds2, &c.gds21, &c.gds22, &c.gbdrift, &c.gbdrift0,
                                 &c.cvdrift, &c.cvdrift0, &c.bgrad}) v->resize(npoints);

  for (size_t k=0; k<npoints; k++) {
    const double zeta = (theta_pest[k] - alpha) / iota;
    const double theta_vmec = get_theta_vmec(theta_pest[k], zeta);

    // Fourier sums: |B|, Jacobian and B components (Nyquist modes); R, Z, Lambda (modes of xm, xn)
    double B = 0, dB_dtheta_vmec = 0, dB_dzeta = 0, dB_ds = 0, sqrt_g = 0;
    double B_sup_theta_vmec = 0, B_sup_zeta = 0, B_sub_theta_vmec = 0, B_sub_zeta = 0, B_sub_s = 0;
    for (const Nyquist_mode& mode : nyquist_modes) {
      const double angle = mode.m*theta_vmec - mode.n_nfp*zeta;
      const double cos_angle = cos(angle), sin_angle = sin(angle);
      // d/dtheta_vmec = m d/dangle, d/dzeta = -n_nfp d/dangle
      const double dB_dangle = mode.b.slope(cos_angle, sin_angle);
      B += mode.b.value(cos_angle, sin_angle);
      dB_dtheta_vmec += mode.m*dB_dangle;
      dB_dzeta -= mode.n_nfp*dB_dangle;
      dB_ds += mode.db_ds.value(cos_angle, sin_angle);
      sqrt_g += mode.sqrt_g.value(cos_angle, sin_angle);
      B_sup_theta_vmec += mode.b_sup_theta.value(cos_angle, sin_angle);
      B_sup_zeta += mode.b_sup_zeta.value(cos_angle, sin_angle);
      B_sub_theta_vmec += mode.b_sub_theta.value(cos_angle, sin_angle);
      B_sub_zeta += mode.b_sub_zeta.value(cos_angle, sin_angle);
      B_sub_s += mode.b_sub_s.value(cos_angle, sin_angle);
    }
    double R = 0, dR_dtheta_vmec = 0, dR_dzeta = 0, dR_ds = 0, dZ_dtheta_vmec = 0, dZ_dzeta = 0, dZ_ds = 0;
    double dLambda_dtheta_vmec = 0, dLambda_dzeta = 0, dLambda_ds = 0;
    for (const Shape_mode& mode : shape_modes) {
      const double angle = mode.m*theta_vmec - mode.n_nfp*zeta;
      const double cos_angle = cos(angle), sin_angle = sin(angle);
      const double dR_dangle = mode.r.slope(cos_angle, sin_angle);
      const double dZ_dangle = mode.z.slope(cos_angle, sin_angle);
      const double dLambda_dangle = mode.lambda.slope(cos_angle, sin_angle);
      R += mode.r.value(cos_angle, sin_angle);
      dR_dtheta_vmec += mode.m*dR_dangle;
      dR_dzeta -= mode.n_nfp*dR_dangle;
      dR_ds += mode.dr_ds.value(cos_angle, sin_angle);
      dZ_dtheta_vmec += mode.m*dZ_dangle;
      dZ_dzeta -= mode.n_nfp*dZ_dangle;
      dZ_ds += mode.dz_ds.value(cos_angle, sin_angle);
      dLambda_dtheta_vmec += mode.m*dLambda_dangle;
      dLambda_dzeta -= mode.n_nfp*dLambda_dangle;
      dLambda_ds += mode.dlambda_ds.value(cos_angle, sin_angle);
    }

    // Cartesian components of the covariant basis vectors (X = R cos(zeta), Y = R sin(zeta))
    const double cos_zeta = cos(zeta), sin_zeta = sin(zeta);
    const double dX_dtheta_vmec = dR_dtheta_vmec*cos_zeta;
    const double dX_dzeta = dR_dzeta*cos_zeta - R*sin_zeta;
    const double dX_ds = dR_ds*cos_zeta;
    const double dY_dtheta_vmec = dR_dtheta_vmec*sin_zeta;
    const double dY_dzeta = dR_dzeta*sin_zeta + R*cos_zeta;
    const double dY_ds = dR_ds*sin_zeta;

    // Gradients from the dual relations; grad zeta = (-sin(zeta), cos(zeta), 0)/R exactly
    const double grad_s_X = (dY_dtheta_vmec * dZ_dzeta - dZ_dtheta_vmec * dY_dzeta) / sqrt_g;
    const double grad_s_Y = (dZ_dtheta_vmec * dX_dzeta - dX_dtheta_vmec * dZ_dzeta) / sqrt_g;
    const double grad_s_Z = (dX_dtheta_vmec * dY_dzeta - dY_dtheta_vmec * dX_dzeta) / sqrt_g;
    const double grad_theta_vmec_X = (dY_dzeta * dZ_ds - dZ_dzeta * dY_ds) / sqrt_g;
    const double grad_theta_vmec_Y = (dZ_dzeta * dX_ds - dX_dzeta * dZ_ds) / sqrt_g;
    const double grad_theta_vmec_Z = (dX_dzeta * dY_ds - dY_dzeta * dX_ds) / sqrt_g;
    const double grad_zeta_X = -sin_zeta / R;
    const double grad_zeta_Y = cos_zeta / R;
    const double grad_zeta_Z = 0.0;

    const double grad_psi_X = grad_s_X * edge_toroidal_flux_over_2pi;
    const double grad_psi_Y = grad_s_Y * edge_toroidal_flux_over_2pi;
    const double grad_psi_Z = grad_s_Z * edge_toroidal_flux_over_2pi;

    const double secular = dLambda_ds - (zeta - zeta_center)*d_iota_ds;
    const double grad_alpha_X = secular * grad_s_X + (1.0 + dLambda_dtheta_vmec) * grad_theta_vmec_X + (-iota + dLambda_dzeta) * grad_zeta_X;
    const double grad_alpha_Y = secular * grad_s_Y + (1.0 + dLambda_dtheta_vmec) * grad_theta_vmec_Y + (-iota + dLambda_dzeta) * grad_zeta_Y;
    const double grad_alpha_Z = secular * grad_s_Z + (1.0 + dLambda_dtheta_vmec) * grad_theta_vmec_Z + (-iota + dLambda_dzeta) * grad_zeta_Z;

    // B x grad s . grad alpha and B x grad |B| . grad alpha
    const double B_cross_grad_s_dot_grad_alpha = ( B_sub_zeta * (1.0 + dLambda_dtheta_vmec) - B_sub_theta_vmec * (dLambda_dzeta - iota) ) / sqrt_g;
    const double B_cross_grad_B_dot_grad_alpha = 0
      + (B_sub_s * dB_dtheta_vmec * (dLambda_dzeta - iota)
         + B_sub_theta_vmec * dB_dzeta * secular
         + B_sub_zeta * dB_ds * (1.0 + dLambda_dtheta_vmec)
         - B_sub_zeta * dB_dtheta_vmec * secular
         - B_sub_theta_vmec * dB_ds * (dLambda_dzeta - iota)
         - B_sub_s * dB_dzeta * (1.0 + dLambda_dtheta_vmec)) / sqrt_g;

    // The quantities needed for GX. For a derivation of the following formulae, see the .tex document
    // included in this directory. Except for bmag, gradpar and bgrad they involve dx/dpsi and/or dy/dalpha,
    // whose signs follow the sign of the toroidal flux so that kxfac = B_ref * dx/dpsi * dy/dalpha = 1.
    c.bmag[k] = B / B_reference;

    // gradpar = L_ref b.grad(theta_pest), PEST theta being the coordinate along the field line here
    c.gradpar[k] = ( L_reference * B_sup_zeta*iota ) / B;

    c.grho[k] = (1. / (L_reference * B_reference * sqrt_s) ) *
      sqrt( grad_psi_X*grad_psi_X + grad_psi_Y*grad_psi_Y + grad_psi_Z*grad_psi_Z );

    c.gds2[k] = (grad_alpha_X * grad_alpha_X + grad_alpha_Y * grad_alpha_Y + grad_alpha_Z * grad_alpha_Z)
      * L_reference * L_reference * normalized_toroidal_flux_used;

    // Note that the gds21 value from GIST had the incorrect sign at some point.
    // Thus, if comparing to GIST, it is possible that the signs will disagree
    c.gds21[k] = (grad_alpha_X * grad_psi_X + grad_alpha_Y * grad_psi_Y + grad_alpha_Z * grad_psi_Z)
      * (shat / B_reference);

    c.gds22[k] = (grad_psi_X * grad_psi_X + grad_psi_Y * grad_psi_Y + grad_psi_Z * grad_psi_Z)
      * ( (shat * shat) / (L_reference * L_reference * B_reference * B_reference * normalized_toroidal_flux_used) );

    c.gbdrift[k] = sign_psi * 2 * B_reference * L_reference * L_reference * sqrt_s * B_cross_grad_B_dot_grad_alpha / ( B * B * B );

    // the first factor times edge_toroidal_flux_over_2pi is B x grad B . grad psi
    c.gbdrift0[k] = sign_psi * ( (B_sub_theta_vmec * dB_dzeta - B_sub_zeta * dB_dtheta_vmec) / sqrt_g )
      * ( ((edge_toroidal_flux_over_2pi) * 2 * shat) / (B * B * B * sqrt_s) );

    c.cvdrift[k] = c.gbdrift[k] + sign_psi * 2 * B_reference * L_reference * L_reference * sqrt_s * mu_0
      * d_pressure_ds * B_cross_grad_s_dot_grad_alpha / (B * B * B * B);

    c.cvdrift0[k] = c.gbdrift0[k];

    // Mirror-force coefficient gradpar (dB/dz)/B along GX's z, which increases with theta_pest at the rate
    // |gradpar|: L_ref sign(b.grad theta_pest) (b.grad B)/B, b.grad B = (B^theta dB/dtheta + B^zeta dB/dzeta)/B
    // (B^s = 0). The sign is that of gradpar = L_ref iota B^zeta/B, negative for some VMEC orientations.
    // Computed from the Fourier representation, it stays exact where B is not periodic along the tube;
    // GX's spectral derivative of the sampled B assumes periodicity and fails at the tube ends.
    c.bgrad[k] = copysign(1.0, c.gradpar[k]) * L_reference * (B_sup_theta_vmec * dB_dtheta_vmec + B_sup_zeta * dB_dzeta) / (B * B);
  }
  return c;
}

double Geometric_coefficients::cut_function(const Field_line_coefficients& c, size_t k) const {
  if (flux_tube_cut == "gds21") return c.gds21[k];
  if (flux_tube_cut == "gbdrift0") return c.gbdrift0[k];
  return 2.*shat*c.gds21[k]/c.gds22[k] * x0_over_y0;
}

double Geometric_coefficients::cut_function_at(double theta_pest) const {
  return cut_function(evaluate_coefficients({theta_pest}), 0);
}

double Geometric_coefficients::cut_residual(double theta_pest, void* params) {
  const Cut_residual* p = static_cast<const Cut_residual*>(params);
  return p->geo->cut_function_at(theta_pest) - p->level;
}

namespace {

// Interpolant of samples f (uniform grid) on the interval between samples i and i+1: the cubic through the
// four samples nearest the interval (stencil clamped at the grid ends), in u = (theta - theta[s])/dtheta.
// It reproduces the samples and converges as dtheta^4; it only locates candidate crossings, which are then
// refined on the Fourier representation.
struct Interval_cubic {
  int s;                    // first sample of the stencil
  double a0, a1, a2, a3;    // f = a0 + a1 u + a2 u^2 + a3 u^3
  double operator()(double u) const { return a0 + u*(a1 + u*(a2 + u*a3)); }
};

Interval_cubic interval_cubic(const std::vector<double>& f, int i) {
  const int s = std::max(0, std::min(i - 1, (int) f.size() - 4));
  // Newton divided differences on the unit-spaced nodes u = 0, 1, 2, 3, converted to the power basis
  const double d1 = f[s+1] - f[s];
  const double d2 = (f[s+2] - 2.*f[s+1] + f[s]) / 2.;
  const double d3 = (f[s+3] - 3.*f[s+2] + 3.*f[s+1] - f[s]) / 6.;
  return {s, f[s], d1 - d2 + 2.*d3, d2 - 3.*d3, d3};
}

// u in [ua, ub] where p(u) = level; p is monotone on [ua, ub] and p - level changes sign there
double solve_monotone(const Interval_cubic& p, double level, double ua, double ub) {
  const bool rising = p(ub) > p(ua);
  for (int iter = 0; iter < 200 && ub - ua > 1.e-14; iter++) {
    const double um = 0.5*(ua + ub);
    if ((p(um) < level) == rising) ua = um; else ub = um;
  }
  return 0.5*(ua + ub);
}

}

// Candidate crossings of a cut level by the interpolant of the samples f on one side of the tube centre
// (side = +1: theta > 0, side = -1: theta < 0), ordered outward from the centre. The levels are the nonzero
// integers (integer_levels, "fix aspect") or zero. A crossing on a sample is counted once. A zero within roundoff of theta = 0
// is the tube centre (gds21 and gbdrift0 vanish there on a stellarator-symmetric field line), not a cut, and
// is left out. theta must be uniform and symmetric about 0.
std::vector<Geometric_coefficients::Cut_crossing> Geometric_coefficients::get_cut_crossings(const std::vector<double>& theta, const std::vector<double>& f_sampled, bool integer_levels, int side) {
  const int nlast = theta.size() - 1;
  const double dtheta_grid = theta[1] - theta[0];
  const double centre_tolerance = 1.e-9 * theta[nlast];
  // the side theta < 0 is searched on the mirrored field line, f(-theta), which the symmetric grid samples
  std::vector<double> f (f_sampled);
  if (side < 0) std::reverse(f.begin(), f.end());
  std::vector<Cut_crossing> crossings;

  for (int i = nlast/2; i < nlast; i++) {
    const Interval_cubic p = interval_cubic(f, i);

    // split the interval at the critical points of the cubic into monotone pieces
    const double u_left = i - p.s;
    std::vector<double> breaks {u_left};
    const double qa = 3.*p.a3, qb = 2.*p.a2, qc = p.a1; // p'(u) = qa u^2 + qb u + qc
    std::vector<double> critical;
    if (qa != 0.) {
      const double disc = qb*qb - 4.*qa*qc;
      if (disc > 0.) {
        critical.push_back((-qb - sqrt(disc)) / (2.*qa));
        critical.push_back((-qb + sqrt(disc)) / (2.*qa));
      }
    }
    else if (qb != 0.) critical.push_back(-qc / qb);
    std::sort(critical.begin(), critical.end());
    for (double u : critical) if (u > u_left && u < u_left + 1.) breaks.push_back(u);
    breaks.push_back(u_left + 1.);

    for (size_t k = 0; k + 1 < breaks.size(); k++) {
      const double ua = breaks[k], ub = breaks[k+1];
      // the interval ends take the samples themselves, so a level reached on a sample is counted once,
      // at the end of the piece that arrives at it
      const double fa = (k == 0) ? f[i] : p(ua);
      const double fb = (k + 2 == breaks.size()) ? f[i+1] : p(ub);
      const double lo = std::min(fa, fb), hi = std::max(fa, fb);

      std::vector<double> levels; // in [lo, hi] except fa: a level on a sample belongs to the piece arriving at it
      if (integer_levels) {
        for (double level = std::ceil(lo); level <= hi; level += 1.)
          if (level != 0. && level != fa) levels.push_back(level);
      }
      else if (lo <= 0. && 0. <= hi && fa != 0.) levels.push_back(0.);

      std::vector<Cut_crossing> piece;
      for (double level : levels) {
        const double u = (level == fb) ? ub : solve_monotone(p, level, ua, ub);
        const double theta_crossing = theta[p.s] + u*dtheta_grid;
        if (theta_crossing > centre_tolerance) piece.push_back({side*theta_crossing, level});
      }
      std::sort(piece.begin(), piece.end(), [](const Cut_crossing& a, const Cut_crossing& b) { return abs(a.theta) < abs(b.theta); });
      crossings.insert(crossings.end(), piece.begin(), piece.end());
    }
  }
  return crossings;
}

// The candidate crossings located on the Fourier representation of the cut quantity: each is bracketed
// within 2 sample spacings of its estimate and solved for to roundoff (Brent). A candidate the exact
// quantity does not confirm (an artifact of the interpolant) is dropped, and coincident ones are merged.
std::vector<Geometric_coefficients::Cut_crossing> Geometric_coefficients::refine_cut_crossings(const std::vector<Cut_crossing>& candidates, double dtheta_sample) const {
  std::vector<Cut_crossing> refined;
  gsl_root_fsolver* solver = gsl_root_fsolver_alloc(gsl_root_fsolver_brent);

  for (const Cut_crossing& candidate : candidates) {
    Cut_residual params {this, candidate.level};
    gsl_function F {&Geometric_coefficients::cut_residual, &params};

    double lower = 0., upper = 0.;
    bool bracketed = false;
    for (double h = dtheta_sample/8.; h <= 2.*dtheta_sample && !bracketed; h *= 2.) {
      lower = candidate.theta - h;
      upper = candidate.theta + h;
      bracketed = (cut_residual(lower, &params) < 0.) != (cut_residual(upper, &params) < 0.);
    }
    if (!bracketed) {
      if(verbose) std::cout << "Candidate crossing at theta = " << candidate.theta << " (level " << candidate.level << ") is not a crossing of the Fourier representation; dropped\n";
      continue;
    }

    gsl_root_fsolver_set(solver, &F, lower, upper);
    double root = candidate.theta;
    for (int iter = 0; iter < 100; iter++) {
      gsl_root_fsolver_iterate(solver);
      root = gsl_root_fsolver_root(solver);
      if (gsl_root_test_interval(gsl_root_fsolver_x_lower(solver), gsl_root_fsolver_x_upper(solver), 1.e-14, 0.) != GSL_CONTINUE) break;
    }
    const bool duplicate = std::any_of(refined.begin(), refined.end(), [&](const Cut_crossing& c) {
      return c.level == candidate.level && abs(c.theta - root) < 1.e-10; });
    if (!duplicate) refined.push_back({root, candidate.level});
  }
  gsl_root_fsolver_free(solver);

  std::sort(refined.begin(), refined.end(), [](const Cut_crossing& a, const Cut_crossing& b) { return abs(a.theta) < abs(b.theta); });
  return refined;
}

// Ends of the cut tube. Right end: the which_crossing-th crossing for theta > npol_min pi (theta > 0 without
// npol_min). Without npol_min, which_crossing = k > 0 is the k-th crossing outward from the centre; with it,
// k >= 0 is the (k+1)-th crossing beyond npol_min pi (pyvmec's 0-based convention, default 0); k < 0 counts
// inward from the end of the sampled field line (-1 = outermost). Left end: the crossing for theta < -npol_min pi
// of the opposite level (-level of the right end, i.e. 0 for gds21 and gbdrift0) nearest to -theta_right.
// Both ends are thus allowed end points: "fix aspect" ends have (2 shat gds21/gds22) x0/y0 = -m and +m, so the
// generalized twist-and-shift shift shat (gds21/gds22(left) - gds21/gds22(right)) x0/y0 (Martin et al. 2018,
// eq. 22) is the integer -m; "exact periodic" ends have gds21 = 0 (no shift); "continuous drifts" ends have
// gbdrift0 = 0. On a stellarator-symmetric field line the left end is -theta_right.
Geometric_coefficients::Tube_ends Geometric_coefficients::get_cut_ends(const std::vector<double>& theta, const std::vector<double>& f) const {
  const double dtheta_sample = theta[1] - theta[0];
  const double theta_min_end = std::max(npol_min*M_PI, 1.e-9*theta.back());

  std::vector<Cut_crossing> right;
  for (const Cut_crossing& c : refine_cut_crossings(get_cut_crossings(theta, f, flux_tube_cut == "aspect", +1), dtheta_sample))
    if (c.theta > theta_min_end) right.push_back(c);
  const int ncross = right.size();

  if(verbose) {
    std::cout << "Crossings of the cut " << (flux_tube_cut == "aspect" ? "levels (nonzero integers)" : "level (zero)") << " for theta > " << theta_min_end << " = [";
    for (const Cut_crossing& c : right) std::cout << c.theta << " (" << c.level << "), ";
    std::cout << "]\n\n";
  }

  const int first = (npol_min > 0.) ? 0 : 1; // which_crossing of the innermost crossing
  const bool available = (which_crossing >= first && which_crossing - first < ncross) || (which_crossing < 0 && -which_crossing <= ncross);
  if (!available) {
    std::cout << "Error: which_crossing = " << which_crossing << " is not available: there are " << ncross
              << " crossings for " << theta_min_end << " < theta <= " << theta.back() << ".\n";
    std::cout << "Select " << first << " <= which_crossing <= " << ncross - 1 + first << ", or -" << ncross
              << " <= which_crossing <= -1 to count from the end of the field line. Exiting...\n";
    vmec_module_abort(1);
  }
  const Cut_crossing end_right = right[which_crossing >= first ? which_crossing - first : ncross + which_crossing];

  std::vector<Cut_crossing> left_candidates;
  for (const Cut_crossing& c : get_cut_crossings(theta, f, flux_tube_cut == "aspect", -1))
    if (c.level == -end_right.level) left_candidates.push_back(c);
  std::vector<Cut_crossing> left;
  for (const Cut_crossing& c : refine_cut_crossings(left_candidates, dtheta_sample))
    if (c.theta < -theta_min_end) left.push_back(c);
  if (left.empty()) {
    std::cout << "Error: the cut at theta = " << end_right.theta << " (level " << end_right.level << ") has no partner: no crossing of level "
              << -end_right.level << " for " << theta.front() << " <= theta < " << -theta_min_end << ". Exiting...\n";
    vmec_module_abort(1);
  }
  const Cut_crossing end_left = *std::min_element(left.begin(), left.end(), [&](const Cut_crossing& a, const Cut_crossing& b) {
    return abs(a.theta + end_right.theta) < abs(b.theta + end_right.theta); });

  if(verbose) std::cout << "Tube ends: theta = " << end_left.theta << " (level " << end_left.level << "), "
                        << end_right.theta << " (level " << end_right.level << ")\n\n";
  return {end_left.theta, end_right.theta};
}

// PEST theta of the 2*nzgrid+1 points of GX's grid on [left, right], uniform in the equal-arc angle
// z(theta) = -pi + gradpar_equal_arc * s(theta), s(theta) = int_left^theta dtheta'/|gradpar(theta')|,
// gradpar_equal_arc = 2 pi / s(right). s is integrated with 8-point Gauss-Legendre quadrature on panels no
// wider than pi/128 (independent of ntheta) and inverted by Newton's method within a panel.
std::vector<double> Geometric_coefficients::get_equal_arc_theta(const Tube_ends& ends, double& gradpar_equal_arc) const {
  static const double node[8] = {-0.9602898564975363, -0.7966664774136267, -0.5255324099163290, -0.1834346424956498,
                                  0.1834346424956498,  0.5255324099163290,  0.7966664774136267,  0.9602898564975363};
  static const double weight[8] = {0.1012285362903763, 0.2223810344533745, 0.3137066458778873, 0.3626837833783620,
                                   0.3626837833783620, 0.3137066458778873, 0.2223810344533745, 0.1012285362903763};

  // int_a^b dtheta/|gradpar| for each [a, b] = [lower[i], upper[i]], one batched evaluation
  auto inverse_gradpar_integrals = [&](const std::vector<double>& lower, const std::vector<double>& upper) {
    std::vector<double> points;
    for (size_t i=0; i<lower.size(); i++)
      for (int j=0; j<8; j++) points.push_back(0.5*(lower[i] + upper[i]) + 0.5*(upper[i] - lower[i])*node[j]);
    const std::vector<double> gp = evaluate_coefficients(points).gradpar;
    std::vector<double> integrals (lower.size(), 0.);
    for (size_t i=0; i<lower.size(); i++) {
      for (int j=0; j<8; j++) integrals[i] += weight[j] / abs(gp[8*i+j]);
      integrals[i] *= 0.5*(upper[i] - lower[i]);
    }
    return integrals;
  };

  const int npanel = (int) ceil((ends.right - ends.left) / (M_PI/128.));
  const double h = (ends.right - ends.left) / npanel;
  std::vector<double> panel_lower (npanel), panel_upper (npanel);
  for (int p=0; p<npanel; p++) {
    panel_lower[p] = ends.left + p*h;
    panel_upper[p] = (p == npanel-1) ? ends.right : ends.left + (p+1)*h;
  }
  const std::vector<double> panel_integrals = inverse_gradpar_integrals(panel_lower, panel_upper);
  std::vector<double> s_edge (npanel+1, 0.);
  for (int p=0; p<npanel; p++) s_edge[p+1] = s_edge[p] + panel_integrals[p];
  gradpar_equal_arc = 2.*M_PI / s_edge[npanel];

  std::vector<double> theta_out (2*nzgrid+1);
  theta_out[0] = ends.left;
  theta_out[2*nzgrid] = ends.right;
  int p = 0;
  for (int k=1; k<2*nzgrid; k++) {
    const double target = s_edge[npanel]*k/(2.*nzgrid);
    while (p < npanel-1 && s_edge[p+1] < target) p++;
    const double a = panel_lower[p], b = panel_upper[p];
    double t = a + (b - a)*(target - s_edge[p])/(s_edge[p+1] - s_edge[p]);
    for (int iter=0; iter<50; iter++) {
      const double s_t = s_edge[p] + inverse_gradpar_integrals({a}, {t})[0];
      const double t_next = std::min(b, std::max(a, t - (s_t - target)*abs(evaluate_coefficients({t}).gradpar[0])));
      const bool converged = abs(t_next - t) <= 1.e-14*std::max(1., abs(t));
      t = t_next;
      if (converged) break;
    }
    theta_out[k] = t;
  }
  return theta_out;
}
  
void Geometric_coefficients::write_geo_arrays_to_nc(double* theta_grid, double* bmag,
						    double* gradpar, double* grho,
						    double* gds2, double* gds21,
						    double* gds22, double* gbdrift,
						    double* gbdrift0, double* cvdrift,
						    double* cvdrift0, double* bgrad) {

  // set up filename
  std::string tor_flux = std::to_string(normalized_toroidal_flux_used);
  std::string theta_grid_points = std::to_string(2*nzgrid);
  tor_flux = tor_flux.substr(0,5);
  std::string vmec_name = vmec->vmec_data;
  vmec_name = vmec_name.substr(0,vmec_name.size()-3); // could change 0 to 5 to shorten these names
  vmec_name = vmec_name.substr(vmec_name.find_last_of("/")+1);

  /* This part of the code writes the (netcdf) geometry output name*/
  outnc_name = out_path + filestem + "_" + vmec_name + "_psiN_" + tor_flux;
    
  if (flux_tube_cut == "gds21") {
    outnc_name += "_gds21" ;
  }
  else if (flux_tube_cut == "gbdrift0") {
    outnc_name += "_gbdrift0" ;
  }
  //  else {
  //    outnc_name += "";
  //  }  

  outnc_name += + "_nt_" + theta_grid_points + "_geo.nc";
  /* This is the new usage. Above is previous. 
   * If file_tag is not included in the input file, do nothing, 
   * else overwrite the above outnc_name. */
  if (file_tag != "") {
    outnc_name = out_path + "gx_geo_" + file_tag + ".nc";
  }
  
  // create file for writing
  int retval;
  int ncgeo;
  
  if (retval = nc_create(outnc_name.c_str(), NC_CLOBBER, &ncgeo))  ERR(retval);

  // define dimensions
  int id_z; 
  if (retval = nc_def_dim(ncgeo, "z", 2*nzgrid+1, &id_z))    ERR(retval);

  // define scalars
  int id_nperiod;
  //  if (retval = nc_def_var(ncgeo, "nperiod", NC_INT, 0, NULL, &id_nperiod))  ERR(retval);
  int id_pol_turns;
  //  if (retval = nc_def_var(ncgeo, "poloidal_turns", NC_DOUBLE, 0, NULL, &id_pol_turns))  ERR(retval);
  int id_drhodpsi;
  if (retval = nc_def_var(ncgeo, "drhodpsi", NC_DOUBLE, 0, NULL, &id_drhodpsi))         ERR(retval);
  int id_rmaj;
  if (retval = nc_def_var(ncgeo, "Rmaj", NC_DOUBLE, 0, NULL, &id_rmaj))                 ERR(retval);
  int id_shat;
  if (retval = nc_def_var(ncgeo, "shat", NC_DOUBLE, 0, NULL, &id_shat))                 ERR(retval);
  int id_kxfac;
  if (retval = nc_def_var(ncgeo, "kxfac", NC_DOUBLE, 0, NULL, &id_kxfac))               ERR(retval);
  int id_q;
  if (retval = nc_def_var(ncgeo, "q", NC_DOUBLE, 0, NULL, &id_q))                       ERR(retval);
  int id_scale;
  if (retval = nc_def_var(ncgeo, "scale", NC_DOUBLE, 0, NULL, &id_scale))               ERR(retval);
  int id_alpha;
  if (retval = nc_def_var(ncgeo, "alpha", NC_DOUBLE, 0, NULL, &id_alpha))               ERR(retval);
  int id_zeta_center;
  if (retval = nc_def_var(ncgeo, "zeta_center", NC_DOUBLE, 0, NULL, &id_zeta_center))               ERR(retval);
  int id_nfp;
  if (retval = nc_def_var(ncgeo, "nfp", NC_INT, 0, NULL, &id_nfp))               ERR(retval);
  int id_R_geo;
  if (retval = nc_def_var(ncgeo, "R_geo", NC_DOUBLE, 0, NULL, &id_R_geo))        ERR(retval);
  int id_rhoc;
  if (retval = nc_def_var(ncgeo, "rhoc", NC_DOUBLE, 0, NULL, &id_rhoc))          ERR(retval);

  // write vmec file name as an attribute
  int id_vmec;
  if (retval = nc_def_var(ncgeo, "wout", NC_INT, 0, NULL, &id_vmec))        ERR(retval);
  std::string wout = vmec->vmec_data;
  if (retval = nc_put_att_text (ncgeo, id_vmec, "filename", 
  wout.size(), wout.c_str())) ERR(retval);

  // define arrays
  int geodim[1];
  size_t start[1];
  size_t count[1];

  geodim[0] = id_z;
  start[0] = 0;
  count[0] = 2*nzgrid+1;
  
  int id_theta;
  if (retval = nc_def_var(ncgeo, "theta", NC_DOUBLE, 1, geodim, &id_theta))   ERR(retval);
  int id_bmag;
  if (retval = nc_def_var(ncgeo, "bmag", NC_DOUBLE, 1, geodim, &id_bmag))   ERR(retval);
  int id_gradpar;
  if (retval = nc_def_var(ncgeo, "gradpar", NC_DOUBLE, 1, geodim, &id_gradpar))   ERR(retval);
  int id_grho;
  if (retval = nc_def_var(ncgeo, "grho", NC_DOUBLE, 1, geodim, &id_grho))   ERR(retval);
  int id_gbdrift;
  if (retval = nc_def_var(ncgeo, "gbdrift", NC_DOUBLE, 1, geodim, &id_gbdrift))   ERR(retval);
  int id_gbdrift0;
  if (retval = nc_def_var(ncgeo, "gbdrift0", NC_DOUBLE, 1, geodim, &id_gbdrift0))   ERR(retval);
  int id_cvdrift;
  if (retval = nc_def_var(ncgeo, "cvdrift", NC_DOUBLE, 1, geodim, &id_cvdrift))   ERR(retval);
  int id_cvdrift0;
  if (retval = nc_def_var(ncgeo, "cvdrift0", NC_DOUBLE, 1, geodim, &id_cvdrift0))   ERR(retval);
  int id_bgrad;
  if (retval = nc_def_var(ncgeo, "bgrad", NC_DOUBLE, 1, geodim, &id_bgrad))   ERR(retval);
  int id_gds2;
  if (retval = nc_def_var(ncgeo, "gds2", NC_DOUBLE, 1, geodim, &id_gds2))   ERR(retval);
  int id_gds21;
  if (retval = nc_def_var(ncgeo, "gds21", NC_DOUBLE, 1, geodim, &id_gds21))   ERR(retval);
  int id_gds22;
  if (retval = nc_def_var(ncgeo, "gds22", NC_DOUBLE, 1, geodim, &id_gds22))   ERR(retval);

  // end definition phase
  if (retval = nc_enddef(ncgeo)) ERR(retval);
  
  // write to file
  //  if (retval = nc_put_var(ncgeo, 2*nzgrid, &id_z))          ERR(retval);
  double drhodpsi =  1.0;
  if (retval = nc_put_var(ncgeo, id_drhodpsi, &drhodpsi))               ERR(retval);

  double rmaj = 1.0/L_reference;
  if (retval = nc_put_var(ncgeo, id_rmaj, &rmaj))                       ERR(retval);
  if (retval = nc_put_var(ncgeo, id_shat, &shat))                       ERR(retval);

  double kxfac = 1.0;
  if (retval = nc_put_var(ncgeo, id_kxfac, &kxfac))                     ERR(retval);

  double q = safety_factor_q;
  if (retval = nc_put_var(ncgeo, id_q, &q))                             ERR(retval);
  if (retval = nc_put_var(ncgeo, id_scale, &domain_scaling_factor))     ERR(retval);
  if (retval = nc_put_var(ncgeo, id_alpha, &alpha))     ERR(retval);
  if (retval = nc_put_var(ncgeo, id_zeta_center, &zeta_center))     ERR(retval);
  if (retval = nc_put_var(ncgeo, id_nfp, &vmec->nfp))     ERR(retval);
  if (retval = nc_put_var(ncgeo, id_R_geo, &RBzeta_normalized))     ERR(retval);
  if (retval = nc_put_var(ncgeo, id_rhoc, &rhoc))     ERR(retval);
  
  if (retval = nc_put_vara(ncgeo, id_theta,    start, count, theta_grid))  ERR(retval);
  if (retval = nc_put_vara(ncgeo, id_gradpar,  start, count, gradpar))     ERR(retval);
  if (retval = nc_put_vara(ncgeo, id_grho,     start, count, grho))        ERR(retval);
  if (retval = nc_put_vara(ncgeo, id_gbdrift,  start, count, gbdrift))     ERR(retval);
  if (retval = nc_put_vara(ncgeo, id_gbdrift0, start, count, gbdrift0))    ERR(retval);
  if (retval = nc_put_vara(ncgeo, id_cvdrift,  start, count, cvdrift))     ERR(retval);
  if (retval = nc_put_vara(ncgeo, id_cvdrift0, start, count, cvdrift0))    ERR(retval);
  if (retval = nc_put_vara(ncgeo, id_bgrad,    start, count, bgrad))       ERR(retval);
  if (retval = nc_put_vara(ncgeo, id_gds2,     start, count, gds2))        ERR(retval);
  if (retval = nc_put_vara(ncgeo, id_gds21,    start, count, gds21))       ERR(retval);
  if (retval = nc_put_vara(ncgeo, id_gds22,    start, count, gds22))       ERR(retval);
  if (retval = nc_put_vara(ncgeo, id_bmag,     start, count, bmag))        ERR(retval);
  
  // close file
  if (retval = nc_close(ncgeo)) ERR(retval);
}

void Geometric_coefficients::write_geo_arrays_to_file(double* theta_grid, double* bmag,
						      double* gradpar, double* grho,
						      double* gds2, double* gds21,
						      double* gds22, double* gbdrift,
						      double* gbdrift0, double* cvdrift,
						      double* cvdrift0, double* bgrad) {

  std::string tor_flux = std::to_string(normalized_toroidal_flux_used);
  std::string theta_grid_points = std::to_string(2*nzgrid);
  tor_flux = tor_flux.substr(0,5);
  std::string vmec_name = vmec->vmec_data;
  vmec_name = vmec_name.substr(vmec_name.find_last_of("/")+1);
  vmec_name = vmec_name.substr(0,vmec_name.size()-3);

  /* This part of the code writes the (human readable) output name*/
  outfile_name = out_path + filestem + "_" + vmec_name + "_psiN_" + tor_flux;
    
  if (flux_tube_cut == "gds21") {
    outfile_name += "_gds21" ;
  }
  else if (flux_tube_cut == "gbdrift0") {
    outfile_name += "_gbdrift0" ;
  }
  //  else {
  //    outfile_name += "";
  //  }  
  outfile_name += + "_nt_" + theta_grid_points + ".eik.out";

  /* This is the new usage. Above is previous. 
   * If file_tag is not included in the input file, do nothing, 
   * else overwrite the above outfile_name. */
  if (file_tag != "") {
    outfile_name = out_path + "grid.gx_" + file_tag;
  }
  
  std::ofstream out_file(outfile_name);
  //  std::ofstream out_file(".\\name.ext");
  if (out_file.is_open()) {
    out_file << "ntgrid nperiod ntheta drhodpsi rmaj shat kxfac q scale R_geo rhoc\n";
    out_file << setprecision(17) << nzgrid << " 1 " << 2*nzgrid << " 1.0 " << 1./L_reference << " " << shat << " 1.0 " << safety_factor_q << " "
             << domain_scaling_factor << " " << RBzeta_normalized << " " << rhoc << setprecision(10) << " \n";
    out_file << "gbdrift\t gradpar\t grho\t tgrid\n";
    for (int i=0; i<2*nzgrid+1; i++) {
      out_file << std::right << setprecision(10) << std::setw(20) << gbdrift[i] << "\t" << std::setw(20) << gradpar[i] << "\t" << std::setw(20) << grho[i] << "\t" << std::setw(20) << theta_grid[i] << "\n";
    }

    out_file << "cvdrift\t gds2\t bmag\t tgrid\n";
    for (int i=0; i<2*nzgrid+1; i++) {
      out_file << std::right << setprecision(10) << std::setw(20) << cvdrift[i] << "\t" << std::setw(20) << gds2[i] << "\t" << std::setw(20) << bmag[i] << "\t" << std::setw(20) << theta_grid[i] << "\n";
    }

    out_file << "gds21\t gds22\t tgrid\n";
    for (int i=0; i<2*nzgrid+1; i++) {
      out_file << std::right << setprecision(10) << std::setw(20) << gds21[i] << "\t" << std::setw(20) << gds22[i] << "\t" << std::setw(20) << theta_grid[i] << "\n";
    }

    out_file << "cvdrift0\t gbdrift0\t tgrid\n";
    for (int i=0; i<2*nzgrid+1; i++) {
      out_file << std::right << setprecision(10) << std::setw(20) << cvdrift0[i] << "\t" << std::setw(20) << gbdrift0[i] << "\t" << std::setw(20) << theta_grid[i] << "\n";
    }

    // optional block read by GX's Eik_geo: the analytic mirror-force coefficient (files without it keep the old layout)
    out_file << "bgrad tgrid\n";
    for (int i=0; i<2*nzgrid+1; i++) {
      out_file << std::right << setprecision(10) << std::setw(20) << bgrad[i] << "\t" << std::setw(20) << theta_grid[i] << "\n";
    }
  }
  
  out_file.close();
  
 
}

Geometric_coefficients::~Geometric_coefficients() {

  delete[] theta_grid;
  delete[] bmag;
  delete[] gradpar;
  delete[] grho;
  delete[] gds2;
  delete[] gds21;
  delete[] gds22;
  delete[] gbdrift;
  delete[] gbdrift0;
  delete[] cvdrift;
  delete[] cvdrift0;
  delete[] bgrad;
}
