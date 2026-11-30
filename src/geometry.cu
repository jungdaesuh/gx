#include "geometry.h"
#include "grid_sizes.h"
#include <cstdlib>
#include "kernel_limits_stop.h"
#include "vmec_variables.h"
#include "geometric_coefficients.h"
#include "geometry_modules/vmec/include/solver.h"
#define GGEO <<< dimGrid, dimBlock >>>

#include <gsl/gsl_spline.h>
#include <cstdio>
#include <sys/wait.h>

#include <fstream>
#include <iostream>
#include <string>
#include <sstream>
#include <vector>
#include <memory>

// Run a geometry script that writes geofile. The old file is removed first, so that a failed script cannot leave a
// stale geometry behind for GX to read, and a failure stops every rank.
void run_geometry_script(const char* command, const std::string& geofile)
{
  std::remove(geofile.c_str());
  const int status = system(command);
  if (status == 0) return;
  printf(ANSI_COLOR_RED "Error: the geometry script ");
  if (status == -1)                printf("could not be started");
  else if (WIFEXITED(status))      printf("exited with status %d", WEXITSTATUS(status));
  else if (WIFSIGNALED(status))    printf("was killed by signal %d", WTERMSIG(status));
  else                             printf("failed (wait status %d)", status);
  printf(":\n> %s\n" ANSI_COLOR_RESET, command);
  fflush(stdout);
  MPI_Abort(MPI_COMM_WORLD, 1);
}

// wrapper for initializing a particular Geometry class
Geometry* init_geo(Parameters* pars, Grids* grids)
{
  Geometry* geo;

  int igeo = pars->igeo;
  std::string geo_option = pars->geo_option;
  if(grids->iproc==0) DEBUGPRINT("Initializing geometry...\n");
  if(pars->uses_s_alpha_geo()) {
    if(geo_option=="slab") pars->slab = true;
    if(geo_option=="const-curv") pars->const_curv = true;

    geo = new S_alpha_geo(pars, grids);
    if(grids->iproc==0) DEBUGPRINT("Initializing geometry s_alpha.\n");
    if(igeo==0) {
      if(grids->iproc==0) printf(ANSI_COLOR_RED);
      if(grids->iproc==0) printf("Warning: igeo is being deprecated. Use geo_option=\"s-alpha\" instead of igeo=0.\n"); 
      if(grids->iproc==0) printf(ANSI_COLOR_RESET);
    }
  }
  else if(geo_option=="miller") {
    // call python geometry module to write an eik.out geo file
    // GX_PATH is defined at compile time via a -D flag
    pars->geofilename = std::string(pars->run_name) + ".eik.out";
    if(grids->iproc == 0) {
      char command[3000];
      sprintf(command, "python %s/geometry_modules/miller/gx_geo.py %s.in %s > %s.gx_geo.log", GX_PATH, pars->run_name, pars->geofilename.c_str(), pars->run_name);
      printf("Using Miller geometry. Generating geometry file %s with\n> %s\n", pars->geofilename.c_str(), command);
      run_geometry_script(command, pars->geofilename);
    }
    MPI_Barrier(MPI_COMM_WORLD);

    // now read the eik file that was generated
    geo = new Eik_geo(pars, grids, BgradFallback::Spectral);
    if(grids->iproc==0) DEBUGPRINT("Initializing miller geometry.\n");
  } 
  else if(geo_option=="vmec_c") {
    int usenc = 0; // an int, so that the MPI_INT broadcast below matches its type
    if(grids->iproc == 0) {
      char nml_file[1512];
      strcpy (nml_file, pars->run_name);
      strcat (nml_file, ".in");
      VMEC_variables *vmec = new VMEC_variables(nml_file);
      Geometric_coefficients *vmec_geo = new Geometric_coefficients(nml_file, vmec);
      usenc = vmec_geo->usenc;
      if(usenc) {
        pars->geofilename = vmec_geo->outnc_name;
      }
      else {
        pars->geofilename = vmec_geo->outfile_name;
      }
      delete vmec_geo;
      delete vmec;
    }
    MPI_Barrier(MPI_COMM_WORLD);
    int size = pars->geofilename.size();
    MPI_Bcast(&size, 1, MPI_INT, 0, MPI_COMM_WORLD);
    if(grids->iproc != 0) pars->geofilename.resize(size);
    MPI_Bcast((void*) pars->geofilename.c_str(), size, MPI_CHAR, 0, MPI_COMM_WORLD);
    MPI_Bcast((void*) &usenc, 1, MPI_INT, 0, MPI_COMM_WORLD);

    // now read the eik file that was generated
    if (usenc) {
      geo = new geo_nc(pars, grids, BgradFallback::Spline);
    }
    else {
      geo = new Eik_geo(pars, grids, BgradFallback::Spline);
    }
  }
  else if(geo_option=="vmec" || geo_option == "pyvmec") {
    // call python geometry module to write an eik.out geo file
    // GX_PATH is defined at compile time via a -D flag
    pars->geofilename = std::string(pars->run_name) + ".eik.nc";
    if(grids->iproc == 0) {
      char command[3000];
      sprintf(command, "python %s/geometry_modules/pyvmec/gx_geo_vmec.py %s.in %s > %s.gx_geo.log", GX_PATH, pars->run_name, pars->geofilename.c_str(), pars->run_name);
      printf("Using vmec geometry. Generating geometry file %s with\n> %s\n", pars->geofilename.c_str(), command);
      run_geometry_script(command, pars->geofilename);
    }
    MPI_Barrier(MPI_COMM_WORLD);

    // now read the eik nc file that was generated
    geo = new geo_nc(pars, grids, BgradFallback::Spline);
  } 
  else if(geo_option=="desc") {
    // call python geometry module to write an eik.out geo file
    // GX_PATH is defined at compile time via a -D flag
    pars->geofilename = std::string(pars->run_name) + ".eik.out";
    if(grids->iproc == 0) {
      char command[3000];
      sprintf(command, "python %s/geometry_modules/desc/gx_desc_geo.py %s.in %s > %s.gx_geo.log", GX_PATH, pars->run_name, pars->geofilename.c_str(), pars->run_name);
      printf("Using DESC geometry. Generating geometry file %s with\n> %s\n", pars->geofilename.c_str(), command);
      run_geometry_script(command, pars->geofilename);
    }
    MPI_Barrier(MPI_COMM_WORLD);

    // now read the eik file that was generated
    geo = new Eik_geo(pars, grids, BgradFallback::Spline);
    if(grids->iproc==0) DEBUGPRINT("Initializing geometry from generated eik.out file.\n");
  } 
#ifdef GS2_PATH
  else if(geo_option=="gs2_geo") {
    pars->geofilename = std::string(pars->run_name) + ".eik.out.nc"; // need this on all procs
    if(grids->iproc == 0) {
      // write an eik.in file
      write_eiktest_in(pars, grids);
      char command[3000];
      sprintf(command, "unset SLURM_NODELIST; %s/bin/eiktest %s.eik.in > eiktest.log", GS2_PATH, pars->run_name);
      printf("Generating geometry file %s with\n> %s\n", pars->geofilename.c_str(), command);
      run_geometry_script(command, pars->geofilename);
    }
    MPI_Barrier(MPI_COMM_WORLD);

    // now read the netcdf file that was generated
    geo = new geo_nc(pars, grids, BgradFallback::Spectral);
  }
#else
  else if(geo_option=="gs2_geo") {
    printf("Error: gx was not compiled with gs2 geometry support.\n");
    exit(1);
  }
#endif
  else if(geo_option=="eik" || igeo==1) {
    // read already existing eik.out geo file (don't run any geometry module) 
    geo = new Eik_geo(pars, grids, BgradFallback::Spectral);
    if(grids->iproc==0) DEBUGPRINT("Initializing geometry from eik.out file: %s \n", pars->geofilename.c_str());
    if(igeo==1) {
      if(grids->iproc==0) printf(ANSI_COLOR_RED);
      if(grids->iproc==0) printf("Warning: igeo is being deprecated. Use geo_option=\"eik\" instead of igeo=1.\n"); 
      if(grids->iproc==0) printf(ANSI_COLOR_RESET);
    }
  }
  else if(geo_option=="nc" || igeo==2) {
    geo = new geo_nc(pars, grids, BgradFallback::Spectral);
    if(grids->iproc==0) DEBUGPRINT("Initializing geometry from NetCDF file: %s \n", pars->geofilename.c_str());
    if(igeo==2) {
      if(grids->iproc==0) printf(ANSI_COLOR_RED);
      if(grids->iproc==0) printf("Warning: igeo is being deprecated. Use geo_option=\"nc\" instead of igeo=2.\n"); 
      if(grids->iproc==0) printf(ANSI_COLOR_RESET);
    }
  } 
  else {
    if(grids->iproc==0) printf("Error: geo_option = \"%s\" is invalid.\n", geo_option.c_str());
    if(grids->iproc==0) printf("Options are: geo_option = {\"s-alpha\", \"miller\", \"vmec\", \"eik\", \"nc\", \"slab\", \"const-curv\"}\n");
    exit(1);
  }

  // The parallel-velocity-gradient drive (shear rate g_pvg = pvg_factor*g_exb) needs I(psi) = R B_zeta and the
  // surface label rhoc = r/a, each supplied by the geometry or the input; a defaulted value would scale the drive.
  if (pars->g_pvg() != 0.0) {
    if (!geo->has_RBzeta) {
      if(grids->iproc==0) {
        printf("ERROR: g_exb = %g (pvg_factor = %g) needs I(psi) = R B_zeta for the parallel-velocity-gradient drive, ", pars->g_exb, pars->pvg_factor);
        if (pars->is_slab()) printf("and a slab has none: set RBzeta in [Geometry] (0 for a flow perpendicular to B), or pvg_factor = 0.\n");
        else printf("but geometry \"%s\" (file %s) does not provide it (no R_geo entry); set pvg_factor = 0 for ExB shear only.\n", geo_option.c_str(), pars->geofilename.c_str());
      }
      exit(1);
    }
    if (!pars->rhoc_set) {
      if(grids->iproc==0) printf("ERROR: g_exb = %g (pvg_factor = %g) needs the surface label rhoc = r/a for the parallel-velocity-gradient drive, "
                                 "but neither geometry \"%s\" (file %s) nor [Geometry] supplies it; set rhoc in [Geometry].\n",
                                 pars->g_exb, pars->pvg_factor, geo_option.c_str(), pars->geofilename.c_str());
      exit(1);
    }
    if (!(pars->rhoc > 0.0)) {
      if(grids->iproc==0) printf("ERROR: g_exb = %g needs the surface label rhoc = r/a > 0; rhoc = %g.\n", pars->g_exb, pars->rhoc);
      exit(1);
    }
    if(grids->iproc==0) printf("Flow shear: g_exb = %g, pvg_factor = %g, I = R B_zeta = %g, q = %g, rhoc = %g (parallel shear I |q| g_pvg/rhoc = %g).\n",
                               pars->g_exb, pars->pvg_factor, geo->RBzeta, geo->qsf, pars->rhoc, geo->RBzeta*abs(geo->qsf)*pars->g_pvg()/pars->rhoc);
  }
  return geo;
}

void write_eiktest_in(Parameters *pars, Grids *grids) {
  FILE *fptr;

  char fname[3000];
  sprintf(fname, "%s.eik.in", pars->run_name);
  fptr = fopen(fname, "w");
  fprintf(fptr, "&stuff\n");
  fprintf(fptr, " ntheta = %d\n", pars->nz_in/(2*(pars->nperiod - 1) + 1));
  fprintf(fptr, " nperiod = %d\n", pars->nperiod);
  fprintf(fptr, " geoType = %d\n", pars->geoType);
  fprintf(fptr, " rmaj = %.9e\n", pars->rmaj);
  fprintf(fptr, " akappri = %.9e\n", pars->akappri);
  fprintf(fptr, " akappa = %.9e\n", pars->akappa);
  fprintf(fptr, " shift = %.9e\n", pars->shift);
  fprintf(fptr, " equal_arc = .true. ! this is required for GX\n");
  fprintf(fptr, " rhoc = %.9e\n", pars->rhoc);
  fprintf(fptr, " itor = 1\n");
  fprintf(fptr, " qinp = %.9e\n", pars->qsf);
  fprintf(fptr, " iflux = %d\n", pars->iflux);
  fprintf(fptr, " delrho = %f\n", pars->delrho);
  fprintf(fptr, " tri = %.9e\n", pars->tri);
  fprintf(fptr, " bishop = %d\n", pars->bishop);
  fprintf(fptr, " irho = %d\n", pars->irho);
  fprintf(fptr, " isym = %d\n", pars->isym);
  fprintf(fptr, " tripri = %.9e\n", pars->tripri);
  fprintf(fptr, " R_geo = %.9e\n", pars->r_geo);
  fprintf(fptr, " eqfile = '%s'\n", pars->eqfile.c_str());
  if(pars->efit_eq)
    fprintf(fptr, " efit_eq = .true.\n");
  else
    fprintf(fptr, " efit_eq = .false.\n");
  if(pars->dfit_eq)
    fprintf(fptr, " dfit_eq = .true.\n");
  else
    fprintf(fptr, " dfit_eq = .false.\n");
  if(pars->gen_eq)
    fprintf(fptr, " gen_eq = .true.\n");
  else
    fprintf(fptr, " gen_eq = .false.\n");
  if(pars->ppl_eq)
    fprintf(fptr, " ppl_eq = .true.\n");
  else
    fprintf(fptr, " ppl_eq = .false.\n");
  if(pars->local_eq)
    fprintf(fptr, " local_eq = .true.\n");
  else
    fprintf(fptr, " local_eq = .false.\n");
  if(pars->idfit_eq)
    fprintf(fptr, " idfit_eq = .true.\n");
  else
    fprintf(fptr, " idfit_eq = .false.\n");
  if(pars->chs_eq)
    fprintf(fptr, " chs_eq = .true.\n");
  else
    fprintf(fptr, " chs_eq = .false.\n");
  if(pars->transp_eq)
    fprintf(fptr, " transp_eq = .true.\n");
  else
    fprintf(fptr, " transp_eq = .false.\n");
  if(pars->gs2d_eq)
    fprintf(fptr, " gs2d_eq = .true.\n");
  else
    fprintf(fptr, " gs2d_eq = .false.\n");
  fprintf(fptr, " s_hat_input = %.9e\n", pars->s_hat_input);
  fprintf(fptr, " p_prime_input = %.9e\n", pars->p_prime_input);
  fprintf(fptr, " beta_prime_input = %.9e\n", pars->beta_prime_input);
  fprintf(fptr, " invLp_input = %.9e\n", pars->invLp_input);
  fprintf(fptr, " alpha_input = %.9e\n", pars->alpha_input);
  fprintf(fptr, "/\n");
  fclose(fptr);
}

Geometry::Geometry(const Parameters* pars) : nperiod(pars->nperiod) {

  operator_arrays_allocated_=false;

  z_h          = nullptr;  gbdrift_h  = nullptr;  grho_h     = nullptr;  cvdrift_h  = nullptr;
  bmag_h       = nullptr;  bmagInv_h  = nullptr;  bgrad_h    = nullptr;  gds2_h     = nullptr;
  gds21_h      = nullptr;  gds22_h    = nullptr;  cvdrift0_h = nullptr;  gbdrift0_h = nullptr;
  jacobian_h   = nullptr;
  vol_fac_h = nullptr; flux_fac_h = nullptr;

  z            = nullptr;  gbdrift    = nullptr;  grho       = nullptr;  cvdrift    = nullptr;
  bmag         = nullptr;  bmagInv    = nullptr;  bgrad      = nullptr;  gds2       = nullptr;
  gds21        = nullptr;  gds22      = nullptr;  cvdrift0   = nullptr;  gbdrift0   = nullptr;
  jacobian     = nullptr;
  vol_fac = nullptr; flux_fac = nullptr;

  gradpar_arr  = nullptr;  Rplot      = nullptr;  Zplot      = nullptr;  aplot      = nullptr;
  Xplot        = nullptr;  Yplot      = nullptr;  Rprime     = nullptr;  Zprime     = nullptr;
  aprime       = nullptr;  deltaFL    = nullptr; 
  
  bmag_complex = nullptr;  bgrad_temp = nullptr; 
    
  // operator arrays
  kperp2       = nullptr;  omegad     = nullptr;  cv_d       = nullptr;   gb_d      = nullptr;
  kperp2_h     = nullptr;
  m0           = nullptr;  deltaKx    = nullptr;  ftwist     = nullptr;

}

Geometry::~Geometry() {
  if (z)         cudaFree(z);
  if (bmag)      cudaFree(bmag);
  if (bmagInv)   cudaFree(bmagInv);
  if (bgrad)     cudaFree(bgrad);
  if (gds2)      cudaFree(gds2);	
  if (gds21)     cudaFree(gds21);	
  if (gds22)     cudaFree(gds22);	
  if (gbdrift)   cudaFree(gbdrift);	
  if (gbdrift0)  cudaFree(gbdrift0);	
  if (cvdrift)   cudaFree(cvdrift);	
  if (cvdrift0)  cudaFree(cvdrift0);	
  if (grho)      cudaFree(grho);	
  if (jacobian)  cudaFree(jacobian);
  if (vol_fac)   cudaFree(vol_fac);
  if (flux_fac)  cudaFree(flux_fac);

  if (z_h)         free(z_h);
  if (bmag_h)      free(bmag_h);
  if (bmagInv_h)   free(bmagInv_h);
  if (bgrad_h)     free(bgrad_h);
  if (gds2_h)      free(gds2_h);	
  if (gds21_h)     free(gds21_h);	
  if (gds22_h)     free(gds22_h);	
  if (gbdrift_h)   free(gbdrift_h);	
  if (gbdrift0_h)  free(gbdrift0_h);	
  if (cvdrift_h)   free(cvdrift_h);	
  if (cvdrift0_h)  free(cvdrift0_h);	
  if (grho_h)      free(grho_h);	
  if (jacobian_h)  free(jacobian_h);
  if (vol_fac_h)   free(vol_fac_h);
  if (flux_fac_h)  free(flux_fac_h);

  if(operator_arrays_allocated_) {
    if (kperp2) cudaFree(kperp2);
    if (omegad) cudaFree(omegad);
    if (cv_d)   cudaFree(cv_d);
    if (gb_d)   cudaFree(gb_d);
    if (m0)     cudaFree(m0);
    if (deltaKx) cudaFree(deltaKx);
    if (ftwist) cudaFree(ftwist);
  }
}

S_alpha_geo::S_alpha_geo(Parameters *pars, Grids *grids) : Geometry(pars)
{
  int Nz = grids->Nz;
  float theta;
  operator_arrays_allocated_=false;
  size_t size = sizeof(float)*Nz;
  z_h = (float*) malloc (size);
  bmag_h = (float*) malloc (size);
  bmagInv_h = (float*) malloc (size);
  bgrad_h = (float*) malloc (size);
  gds2_h = (float*) malloc (size);
  gds21_h = (float*) malloc (size);
  gds22_h = (float*) malloc (size);
  gbdrift_h = (float*) malloc (size);
  gbdrift0_h = (float*) malloc (size);
  cvdrift_h = (float*) malloc (size);
  cvdrift0_h = (float*) malloc (size);
  grho_h = (float*) malloc (size);
  jacobian_h = (float*) malloc (size);

  
  cudaMalloc ((void**) &z, size);
  cudaMalloc ((void**) &bmag, size);
  cudaMalloc ((void**) &bmagInv, size);
  cudaMalloc ((void**) &bgrad, size);
  cudaMalloc ((void**) &gds2, size);
  cudaMalloc ((void**) &gds21, size);
  cudaMalloc ((void**) &gds22, size);
  cudaMalloc ((void**) &gbdrift, size);
  cudaMalloc ((void**) &gbdrift0, size);
  cudaMalloc ((void**) &cvdrift, size);
  cudaMalloc ((void**) &cvdrift0, size);
  cudaMalloc ((void**) &grho, size);
  cudaMalloc ((void**) &jacobian, size);
  
  qsf = pars->qsf;
  float beta_e = pars->beta;
  rmaj = pars->rmaj;
  specie* species = pars->species_h;

  if (pars->slab) {
    // a flying slab has no I of its own: take it from the input when given (0 = flow purely perpendicular to B)
    RBzeta = pars->RBzeta_override;
    has_RBzeta = pars->RBzeta_set;
  } else {
    RBzeta = rmaj; // I = R_0 B_axis = R_0 B_ref => I_N = R_0/a = rmaj
    has_RBzeta = true;
    // the surface label of a circular s-alpha tube is r/a = eps R_0/a
    const float rhoc_salpha = pars->eps * rmaj;
    if (abs(pars->rhoc - rhoc_salpha) > 1e-6f*rhoc_salpha && grids->iproc==0 && pars->g_pvg() != 0.0)
      printf("Note: s-alpha geometry uses rhoc = eps*rmaj = %g (input rhoc = %g) for the flow-shear drive.\n", rhoc_salpha, pars->rhoc);
    pars->rhoc = rhoc_salpha;
    pars->rhoc_set = true;
  }
  
  gradpar = (float) abs(1./(qsf*rmaj));
  zero_shat_ = pars->zero_shat;
  shat = pars->shat;
  drhodpsi = pars->drhodpsi = 1.; 
  kxfac = pars->kxfac = 1.;
  
  if(pars->shift < 0.) {
    pars->shift = 0.;
    for(int s=0; s<pars->nspec_in; s++) { 
      pars->shift += qsf*qsf*rmaj*beta_e*
	(species[s].temp/species[pars->nspec_in-1].temp)*
	(species[s].tprim + species[s].fprim);
    }
  }
  shift = pars->shift;
 
  if(grids->iproc==0) DEBUGPRINT("\n\n Using s-alpha geometry: \n\n");
  for(int k=0; k<Nz; k++) {
    z_h[k] = 2.*M_PI *pars->Zp *(k-Nz/2)/Nz;
    if(grids->iproc==0) DEBUGPRINT("theta[%d] = %f \n",k,z_h[k]);
    if(pars->local_limit) {z_h[k] = 0.;} // outboard-midplane
    theta = z_h[k];
    
    bmag_h[k] = 1. / (1. + pars->eps * cos(theta));
    bgrad_h[k] = gradpar * pars->eps * sin(theta) * bmag_h[k]; 

    gds2_h[k] = 1. + pow((shat * theta - shift * sin(theta)), 2);
    gds21_h[k] = -shat * (shat * theta - shift * sin(theta));
    gds22_h[k] = pow(shat,2);

    gbdrift_h[k] = 1. / rmaj * (cos(theta) + (shat * theta - shift * sin(theta)) * sin(theta));
    cvdrift_h[k] = gbdrift_h[k];

    gbdrift0_h[k] = - shat * sin(theta) / rmaj;
    cvdrift0_h[k] = gbdrift0_h[k];

    grho_h[k] = 1;

    if(pars->const_curv) {
      cvdrift_h[k] = 1./rmaj;
      gbdrift_h[k] = 1./rmaj;
      cvdrift0_h[k] = 0.;
      gbdrift0_h[k] = 0.;
    }
    
    if(pars->slab) {
      cvdrift_h[k] = 0.;
      gbdrift_h[k] = 0.;       
      cvdrift0_h[k] = 0.;
      gbdrift0_h[k] = 0.;
      bgrad_h[k] = 0.;
      bmag_h[k] = 1.;
      gradpar = 1.;
      if (pars->z0 > 0.) gradpar = 1./pars->z0;
      if (pars->zero_shat) {
	gds21_h[k] = 0.0;
	gds22_h[k] = 1.0;
	shat = pars->shat = 0.0;	
      }
    }
    if(pars->local_limit) { z_h[k] = 2 * M_PI * pars->Zp * (k-Nz/2) / Nz; gradpar = 1.; }

    // calculate these derived coefficients after slab overrides
    bmagInv_h[k] = 1./bmag_h[k];
    jacobian_h[k] = 1. / abs(drhodpsi * gradpar * bmag_h[k]);
  }  
  // the s-alpha tube is [-pi Zp, pi Zp], with gds21 odd and gds22 even in theta
  gds21_right_end = -gds21_h[0];
  gds22_right_end = gds22_h[0];

  CP_TO_GPU (z,        z_h,        size);
  CP_TO_GPU (gbdrift,  gbdrift_h,  size);
  CP_TO_GPU (grho,     grho_h,     size);
  CP_TO_GPU (cvdrift,  cvdrift_h,  size);
  CP_TO_GPU (bmag,     bmag_h,     size);
  CP_TO_GPU (bmagInv,  bmagInv_h,  size);
  CP_TO_GPU (bgrad,    bgrad_h,    size);
  CP_TO_GPU (gds2,     gds2_h,     size);
  CP_TO_GPU (gds21,    gds21_h,    size);
  CP_TO_GPU (gds22,    gds22_h,    size);
  CP_TO_GPU (cvdrift0, cvdrift0_h, size);
  CP_TO_GPU (gbdrift0, gbdrift0_h, size);
  CP_TO_GPU (jacobian, jacobian_h, size);

  cudaDeviceSynchronize();
  
  // initialize the drift arrays and kperp2
  initializeOperatorArrays(pars, grids);
}

geo_nc::geo_nc(Parameters *pars, Grids *grids, BgradFallback bgrad_fallback) try : Geometry(pars)
{
  if(grids->iproc==0) printf("READING NC GEO\n");
  operator_arrays_allocated_=false;
  size_t size = sizeof(float)*grids->Nz;
  const int file_samples = grid_geometry_samples(grids->Nz);
  size_t dsize = grid_size_bytes(sizeof(double), file_samples, "netCDF geometry samples");

  char stra[NC_MAX_NAME+1];
  char strb[1513];
  strcpy(strb, pars->geofilename.c_str());

    // open the netcdf file
  int retval;
  int ncgeo;
  if (retval = nc_open(strb, NC_NOWRITE, &ncgeo)) { printf("file: %s \n",strb); ERR(retval);}

  // get the array dimensions
  int id_z;
  size_t N; 
  if (retval = nc_inq_dimid(ncgeo, "z",  &id_z))
    if (retval = nc_inq_dimid(ncgeo, "nt",  &id_z))       ERR(retval);
  if (retval = nc_inq_dim  (ncgeo, id_z, stra, &N))    ERR(retval);

  // do basic sanity check
  if (grids->Nz != (int) N-1) {
    if(grids->iproc==0) printf("Number of points along the field line in geometry file %lu does not match input %d \n", N-1, grids->Nz);
    exit (1);
  }

  // allocate space for variables on the CPU
  double* dtmp = (double*) malloc(dsize);
  double* nc_z_h = (double*) malloc (dsize);
  double* nc_bmag_h = (double*) malloc (dsize);
  double* nc_bmagInv_h = (double*) malloc (dsize);
  double* nc_gds2_h = (double*) malloc (dsize);
  double* nc_gds21_h = (double*) malloc (dsize);
  double* nc_gds22_h = (double*) malloc (dsize);
  double* nc_gbdrift_h = (double*) malloc (dsize);
  double* nc_gbdrift0_h = (double*) malloc (dsize);
  double* nc_cvdrift_h = (double*) malloc (dsize);
  double* nc_cvdrift0_h = (double*) malloc (dsize);
  double* nc_grho_h = (double*) malloc (dsize);
  double* nc_gradpar_h = (double*) malloc (dsize);

  z_h = (float*) malloc (size);
  bmag_h = (float*) malloc (size);
  bmagInv_h = (float*) malloc (size);
  gds2_h = (float*) malloc (size);
  gds21_h = (float*) malloc (size);
  gds22_h = (float*) malloc (size);
  gbdrift_h = (float*) malloc (size);
  gbdrift0_h = (float*) malloc (size);
  cvdrift_h = (float*) malloc (size);
  cvdrift0_h = (float*) malloc (size);
  grho_h = (float*) malloc (size);
  jacobian_h = (float*) malloc (size);

  // read the data with nc_get_var
  int id;
  if (retval = nc_inq_varid(ncgeo, "theta", &id))        ERR(retval);
  if (retval = nc_get_var  (ncgeo, id, dtmp))            ERR(retval);
  for (size_t n = 0; n < N; n++) nc_z_h[n] = dtmp[n];
  
  if (retval = nc_inq_varid(ncgeo, "bmag", &id))         ERR(retval);
  if (retval = nc_get_var  (ncgeo, id, dtmp))            ERR(retval);
  for (size_t n = 0; n < N; n++) nc_bmag_h[n] = dtmp[n];
  for (size_t n = 0; n < N; n++) nc_bmagInv_h[n] = 1./nc_bmag_h[n];

  if (retval = nc_inq_varid(ncgeo, "gradpar", &id))      ERR(retval);
  if (retval = nc_get_var  (ncgeo, id, dtmp))            ERR(retval);
  for (size_t n = 0; n < N; n++) nc_gradpar_h[n] = dtmp[n];
  if(nc_gradpar_h[0] != nc_gradpar_h[N/2]) {
    if(grids->iproc==0) printf("Error: GX requires an equal-arc theta coordinate, so that gradpar = const.\nFor gs2 geometry module, use equal_arc = true. Exiting...\n");
    fflush(stdout);
    abort();
  } else {
    gradpar = nc_gradpar_h[0];
  }

  if (retval = nc_inq_varid(ncgeo, "grho", &id))         ERR(retval);
  if (retval = nc_get_var  (ncgeo, id, dtmp))            ERR(retval);
  for (size_t n = 0; n < N; n++) nc_grho_h[n] = dtmp[n];

  if (retval = nc_inq_varid(ncgeo, "gds2", &id))         ERR(retval);
  if (retval = nc_get_var  (ncgeo, id, dtmp))            ERR(retval);
  for (size_t n = 0; n < N; n++) nc_gds2_h[n] = dtmp[n];

  if (retval = nc_inq_varid(ncgeo, "gds21", &id))        ERR(retval);
  if (retval = nc_get_var  (ncgeo, id, dtmp))            ERR(retval);
  for (size_t n = 0; n < N; n++) nc_gds21_h[n] = dtmp[n];

  if (retval = nc_inq_varid(ncgeo, "gds22", &id))        ERR(retval);
  if (retval = nc_get_var  (ncgeo, id, dtmp))            ERR(retval);
  for (size_t n = 0; n < N; n++) nc_gds22_h[n] = dtmp[n];

  if (retval = nc_inq_varid(ncgeo, "gbdrift", &id))      ERR(retval);
  if (retval = nc_get_var  (ncgeo, id, dtmp))            ERR(retval);
  for (size_t n = 0; n < N; n++) nc_gbdrift_h[n] = dtmp[n] / 2.0;

  if (retval = nc_inq_varid(ncgeo, "gbdrift0", &id))     ERR(retval);
  if (retval = nc_get_var  (ncgeo, id, dtmp))            ERR(retval);
  for (size_t n = 0; n < N; n++) nc_gbdrift0_h[n] = dtmp[n] / 2.0;

  if (retval = nc_inq_varid(ncgeo, "cvdrift", &id))      ERR(retval);
  if (retval = nc_get_var  (ncgeo, id, dtmp))            ERR(retval);
  for (size_t n = 0; n < N; n++) nc_cvdrift_h[n] = dtmp[n] / 2.0;

  if (retval = nc_inq_varid(ncgeo, "cvdrift0", &id))     ERR(retval);
  if (retval = nc_get_var  (ncgeo, id, dtmp))            ERR(retval);
  for (size_t n = 0; n < N; n++) nc_cvdrift0_h[n] = dtmp[n] / 2.0;

  free(dtmp);

  // interpolate to equally-spaced theta grid
  for(int k=0; k<grids->Nz; k++) {
    z_h[k] = 2.*M_PI *pars->Zp *(k-grids->Nz/2)/grids->Nz;
  }

  interp_to_new_grid(nc_bmag_h, bmag_h, nc_z_h, z_h, file_samples, grids->Nz);
  interp_to_new_grid(nc_bmagInv_h, bmagInv_h, nc_z_h, z_h, file_samples, grids->Nz);
  interp_to_new_grid(nc_gds2_h, gds2_h, nc_z_h, z_h, file_samples, grids->Nz);
  interp_to_new_grid(nc_gds21_h, gds21_h, nc_z_h, z_h, file_samples, grids->Nz);
  interp_to_new_grid(nc_gds22_h, gds22_h, nc_z_h, z_h, file_samples, grids->Nz);
  interp_to_new_grid(nc_gbdrift_h, gbdrift_h, nc_z_h, z_h, file_samples, grids->Nz);
  interp_to_new_grid(nc_gbdrift0_h, gbdrift0_h, nc_z_h, z_h, file_samples, grids->Nz);
  interp_to_new_grid(nc_cvdrift_h, cvdrift_h, nc_z_h, z_h, file_samples, grids->Nz);
  interp_to_new_grid(nc_cvdrift0_h, cvdrift0_h, nc_z_h, z_h, file_samples, grids->Nz);
  interp_to_new_grid(nc_grho_h, grho_h, nc_z_h, z_h, file_samples, grids->Nz);
  gds21_right_end = nc_gds21_h[N-1];
  gds22_right_end = nc_gds22_h[N-1];

  double stmp;

  if (retval = nc_inq_varid(ncgeo, "drhodpsi", &id))     ERR(retval);
  if (retval = nc_get_var  (ncgeo, id, &stmp))           ERR(retval);
  drhodpsi = pars->drhodpsi = (float) stmp;

  // jacobian_h and bmag_h hold the Nz points of GX's grid (the file has Nz+1)
  for (int k = 0; k < grids->Nz; k++) jacobian_h[k] = 1./abs(drhodpsi*gradpar*bmag_h[k]);

  if (retval = nc_inq_varid(ncgeo, "kxfac", &id))        ERR(retval);
  if (retval = nc_get_var  (ncgeo, id, &stmp))           ERR(retval);
  kxfac = pars->kxfac = (float) stmp;

  if (retval = nc_inq_varid(ncgeo, "shat", &id))         ERR(retval);
  if (retval = nc_get_var  (ncgeo, id, &stmp))           ERR(retval);
  shat = pars->shat = (float) stmp;
  
  if (retval = nc_inq_varid(ncgeo, "Rmaj", &id))
    if (retval = nc_inq_varid(ncgeo, "rmaj", &id))           ERR(retval);
  if (retval = nc_get_var  (ncgeo, id, &stmp))           ERR(retval);
  rmaj = pars->rmaj = (float) stmp;

  if (retval = nc_inq_varid(ncgeo, "q", &id))            ERR(retval);
  if (retval = nc_get_var  (ncgeo, id, &stmp))           ERR(retval);
  qsf = pars->qsf = (float) stmp;

  // these are parameters useful for T3D that are only included in newer eik.out.nc files
  if (!nc_inq_varid(ncgeo, "B_T", &id)) {
    if (retval = nc_get_var  (ncgeo, id, &stmp))           ERR(retval);
    pars->B_ref = (float) stmp;
  }
  if (!nc_inq_varid(ncgeo, "aminor", &id)) {
    if (retval = nc_get_var  (ncgeo, id, &stmp))           ERR(retval);
    aminor = pars->a_ref = (float) stmp;
  }
  if (!nc_inq_varid(ncgeo, "grhoavg", &id)) {
    if (retval = nc_get_var  (ncgeo, id, &stmp))           ERR(retval);
    pars->grhoavg = (float) stmp;
  }
  if (!nc_inq_varid(ncgeo, "surfarea", &id)) {
    if (retval = nc_get_var  (ncgeo, id, &stmp))           ERR(retval);
    pars->surfarea = (float) stmp;
  }

  // these are gx-specific parameters, which will not be included for .nc files generated from gs2; a missing one
  // keeps the Geometry default
  if (!nc_inq_varid(ncgeo, "scale", &id)) {
    if (retval = nc_get_var  (ncgeo, id, &stmp))           ERR(retval);
    theta_scale = (float) stmp;
  }
  if (!nc_inq_varid(ncgeo, "nfp", &id)) {
    if (retval = nc_get_var_int (ncgeo, id, &nfp))         ERR(retval);
  }
  if (!nc_inq_varid(ncgeo, "alpha", &id)) {
    if (retval = nc_get_var  (ncgeo, id, &stmp))           ERR(retval);
    alpha = (float) stmp;
  }
  if (!nc_inq_varid(ncgeo, "zeta_center", &id)) {
    if (retval = nc_get_var  (ncgeo, id, &stmp))           ERR(retval);
    zeta_center = (float) stmp;
  }

  // I(psi) = R B_zeta/(a B_ref) and the surface label r/a, written by geometry modules that know them (Miller,
  // vmec_c, pyvmec, DESC); only a missing variable means "not supplied"
  retval = nc_inq_varid(ncgeo, "R_geo", &id);
  if (retval == NC_NOERR) {
    if (retval = nc_get_var  (ncgeo, id, &stmp))           ERR(retval);
    RBzeta = (float) stmp;
    has_RBzeta = true;
  } else if (retval != NC_ENOTVAR) ERR(retval);
  retval = nc_inq_varid(ncgeo, "rhoc", &id);
  if (retval == NC_NOERR) {
    if (retval = nc_get_var  (ncgeo, id, &stmp))           ERR(retval);
    pars->rhoc = (float) stmp;
    pars->rhoc_set = true;
  } else if (retval != NC_ENOTVAR) ERR(retval);

  // optional mirror-force coefficient bgrad = gradpar dln(B)/dz, written by geometry modules that know B analytically
  // (vmec_c, pyvmec); it must be defined on the z dimension, like the arrays above
  double* nc_bgrad_h = nullptr;
  retval = nc_inq_varid(ncgeo, "bgrad", &id);
  if (retval == NC_NOERR) {
    int ndims, dimid;
    if (retval = nc_inq_varndims(ncgeo, id, &ndims))     ERR(retval);
    if (ndims == 1 && (retval = nc_inq_vardimid(ncgeo, id, &dimid))) ERR(retval);
    if (ndims != 1 || dimid != id_z) {
      if(grids->iproc==0) printf("Error: variable bgrad in geometry file %s is not defined on the z dimension %s only.\n", strb, stra);
      exit(1);
    }
    nc_bgrad_h = (double*) malloc (dsize);
    if (retval = nc_get_var_double(ncgeo, id, nc_bgrad_h)) ERR(retval);
  } else if (retval != NC_ENOTVAR) ERR(retval);

  // close the netcdf file with nc_close
  if (retval = nc_close(ncgeo)) ERR(retval);

  // allocate space for variables on the GPU
  cudaMalloc ((void**) &z, size);
  cudaMalloc ((void**) &bmag, size);
  cudaMalloc ((void**) &bmagInv, size);
  cudaMalloc ((void**) &gds2, size);
  cudaMalloc ((void**) &gds21, size);
  cudaMalloc ((void**) &gds22, size);
  cudaMalloc ((void**) &gbdrift, size);
  cudaMalloc ((void**) &gbdrift0, size);
  cudaMalloc ((void**) &cvdrift, size);
  cudaMalloc ((void**) &cvdrift0, size);
  cudaMalloc ((void**) &grho, size);
  cudaMalloc ((void**) &jacobian, size);
  
  // move the data to the GPU
  CP_TO_GPU (z,        z_h,        size);
  CP_TO_GPU (gbdrift,  gbdrift_h,  size);
  CP_TO_GPU (grho,     grho_h,     size);
  CP_TO_GPU (cvdrift,  cvdrift_h,  size);
  CP_TO_GPU (bmag,     bmag_h,     size);
  CP_TO_GPU (bmagInv,  bmagInv_h,  size);
  CP_TO_GPU (gds2,     gds2_h,     size);
  CP_TO_GPU (gds21,    gds21_h,    size);
  CP_TO_GPU (gds22,    gds22_h,    size);
  CP_TO_GPU (cvdrift0, cvdrift0_h, size);
  CP_TO_GPU (gbdrift0, gbdrift0_h, size);
  CP_TO_GPU (jacobian, jacobian_h, size);

  // synchronize memory
  cudaDeviceSynchronize();

  // initialize omegad and kperp2
  initializeOperatorArrays(pars, grids);

  // calculate bgrad
  init_bgrad(nc_bgrad_h, nc_bmag_h, nc_z_h, file_samples, pars->bgrad_opt, bgrad_fallback, grids);
  free(nc_bgrad_h);
  if(grids->iproc==0) DEBUGPRINT("bgrad calculated\n");
} catch (const GridSizeError& error) {
  fprintf(stderr, "ERROR (rank %d): geometry %s: %s\n", pars->iproc, pars->geofilename.c_str(), error.what());
  fflush(stderr);
  MPI_Abort(pars->mpcom, 1);
  std::abort();
}

// MFM - 07/09/17
Eik_geo::Eik_geo(Parameters *pars, Grids *grids, BgradFallback bgrad_fallback) try : Geometry(pars)
{

  if(grids->iproc==0) printf("READING FILE GEO: %s\n", pars->geofilename.c_str());
  operator_arrays_allocated_=false;

  const int file_samples = grid_geometry_samples(grids->Nz);
  const size_t eiksize = grid_size_bytes(sizeof(double), file_samples, "Eik geometry samples");
  std::unique_ptr<double[]> eik_z_h(new double[file_samples]);
  std::unique_ptr<double[]> eik_bmag_h(new double[file_samples]);
  std::unique_ptr<double[]> eik_bmagInv_h(new double[file_samples]);
  std::unique_ptr<double[]> eik_gradpar_h(new double[file_samples]);
  std::unique_ptr<double[]> eik_gds2_h(new double[file_samples]);
  std::unique_ptr<double[]> eik_gds21_h(new double[file_samples]);
  std::unique_ptr<double[]> eik_gds22_h(new double[file_samples]);
  std::unique_ptr<double[]> eik_gbdrift_h(new double[file_samples]);
  std::unique_ptr<double[]> eik_gbdrift0_h(new double[file_samples]);
  std::unique_ptr<double[]> eik_cvdrift_h(new double[file_samples]);
  std::unique_ptr<double[]> eik_cvdrift0_h(new double[file_samples]);
  std::unique_ptr<double[]> eik_grho_h(new double[file_samples]);
  std::unique_ptr<double[]> eik_jacobian_h(new double[file_samples]);
  double* eik_bgrad_h = nullptr; // optional block, see below

  size_t size = sizeof(float)*(grids->Nz); 
  z_h = (float*) malloc (size);
  bmag_h = (float*) malloc (size);
  bmagInv_h = (float*) malloc (size);
  gds2_h = (float*) malloc (size);
  gds21_h = (float*) malloc (size);
  gds22_h = (float*) malloc (size);
  gbdrift_h = (float*) malloc (size);
  gbdrift0_h = (float*) malloc (size);
  cvdrift_h = (float*) malloc (size);
  cvdrift0_h = (float*) malloc (size);
  grho_h = (float*) malloc (size);
  jacobian_h = (float*) malloc (size);

  cudaMalloc ((void**) &z, size);
  cudaMalloc ((void**) &bmag, size);
  cudaMalloc ((void**) &bmagInv, size);
  cudaMalloc ((void**) &gds2, size);
  cudaMalloc ((void**) &gds21, size);
  cudaMalloc ((void**) &gds22, size);
  cudaMalloc ((void**) &gbdrift, size);
  cudaMalloc ((void**) &gbdrift0, size);
  cudaMalloc ((void**) &cvdrift, size);
  cudaMalloc ((void**) &cvdrift0, size);
  cudaMalloc ((void**) &grho, size);
  cudaMalloc ((void**) &jacobian, size);
  
  int ntgrid;
  int oldNz;
  
  using namespace std;
  string datline;
  ifstream myfile (pars->geofilename.c_str());
  oldNz = grids->Nz;
  int newNz = oldNz;

  if (!myfile.is_open()) {
    if(grids->iproc==0) printf("Cannot open file %s \n", pars->geofilename.c_str());
    exit(1);
  }
  else
    {
      string heading;
      getline (myfile, heading);  // column names
      getline (myfile, datline);  
      stringstream ss(datline);      string element;       
      ss >> element; ntgrid         = stoi(element);    
      ss >> element; nperiod = stoi(element);
      ss >> element; newNz          = stoi(element);   
      ss >> element; drhodpsi = pars->drhodpsi = stof(element);
      ss >> element; rmaj = pars->rmaj     = stof(element);
      ss >> element; shat = pars->shat     = stof(element);
      ss >> element; kxfac = pars->kxfac    = stof(element);       
      ss >> element; qsf = pars->qsf      = stof(element);       
      // Optional columns after q are matched by the name the heading gives them (scale, R_geo, rhoc, B_ref, a_ref,
      // grhoavg, surfarea; others are not used here). Unnamed extra columns are the legacy
      // B_ref a_ref grhoavg surfarea sequence.
      vector<string> names, extras;
      { stringstream hs(heading); string name; while (hs >> name) names.push_back(name); }
      while (ss >> element) extras.push_back(element);
      // a heading that names optional columns (more than the 8 required) must name as many as the line has values;
      // only a heading of the 8 required names marks the legacy unnamed sequence
      if (names.size() > 8 && names.size() != 8 + extras.size()) {
        if(grids->iproc==0) printf("ERROR: geometry file %s: the header names %zu columns but its value line has %zu values.\n",
                                   pars->geofilename.c_str(), names.size(), 8 + extras.size());
        exit(1);
      }
      const vector<string> legacy_names = {"B_ref", "a_ref", "grhoavg", "surfarea"};
      for (size_t i = 0; i < extras.size(); i++) {
        string name = names.size() == 8 + extras.size() ? names[8 + i] : (i < legacy_names.size() ? legacy_names[i] : "");
        if      (name == "scale")    theta_scale = stof(extras[i]);
        else if (name == "R_geo")    { RBzeta = stof(extras[i]); has_RBzeta = true; }
        else if (name == "rhoc")     { pars->rhoc = stof(extras[i]); pars->rhoc_set = true; }
        else if (name == "B_ref")    pars->B_ref    = stof(extras[i]);
        else if (name == "a_ref")    aminor = pars->a_ref = stof(extras[i]);
        else if (name == "grhoavg")  pars->grhoavg  = stof(extras[i]);
        else if (name == "surfarea") pars->surfarea = stof(extras[i]);
      }

      newNz = grid_eik_parallel_points(newNz, nperiod);
      pars->nperiod = nperiod;
      
      if(grids->iproc==0) DEBUGPRINT("\n\nIN READ_GEO_INPUT:\nntgrid = %d, nperiod = %d, Nz = %d, rmaj = %f, shat = %f\n\n\n",
		 ntgrid, pars->nperiod, newNz, pars->rmaj, pars->shat);

      if(oldNz != newNz) {
        if(grids->iproc==0) printf("old Nz = %d \t new Nz = %d \n",oldNz,newNz);
        if(grids->iproc==0) printf("You must set ntheta in the namelist equal to ntheta in the geofile. Exiting...\n");
        fflush(stdout);
        abort();
      }
      int Nz = newNz;
      
      getline (myfile, datline);  // text
      for (int idz=0; idz < newNz+1; idz++) {
	getline (myfile, datline); stringstream ss(datline);
        ss >> element; eik_gbdrift_h[idz] = stod(element); eik_gbdrift_h[idz] *= 0.5;
        ss >> element; eik_gradpar_h[idz] = stod(element);
        ss >> element; eik_grho_h[idz]    = stod(element);
        ss >> element; eik_z_h[idz]       = stod(element);
      }
      if(eik_gradpar_h[0] != eik_gradpar_h[Nz/2]) {
        if(grids->iproc==0) printf("Error: GX requires an equal-arc theta coordinate, so that gradpar = const.\nFor gs2 geometry module, use equal_arc = true. Exiting...\n");
        fflush(stdout);
        abort();
      } else {
        gradpar = eik_gradpar_h[0];
      }
     
      if(grids->iproc==0) DEBUGPRINT("gbdrift[0]: %.7e    gbdrift[end]: %.7e\n",2.*gbdrift_h[0],2.*gbdrift_h[Nz-1]);
      if(grids->iproc==0) DEBUGPRINT("z[0]: %.7e    z[end]: %.7e\n",z_h[0],z_h[Nz-1]);
      
      getline (myfile, datline);  // text
      for (int idz=0; idz < newNz+1; idz++) {
        getline (myfile, datline); stringstream ss(datline);
        ss >> element; eik_cvdrift_h[idz] = stod(element);
        eik_cvdrift_h[idz] *= 0.5;
        ss >> element; eik_gds2_h[idz]    = stod(element);
        ss >> element; eik_bmag_h[idz]    = stod(element);
        eik_bmagInv_h[idz]  = 1./eik_bmag_h[idz];
        eik_jacobian_h[idz] = 1./abs(drhodpsi*gradpar*eik_bmag_h[idz]);
      }

      if(grids->iproc==0) DEBUGPRINT("cvdrift[0]: %.7e    cvdrift[end]: %.7e\n",2.*cvdrift_h[0],2.*cvdrift_h[Nz-1]);
      if(grids->iproc==0) DEBUGPRINT("bmag[0]: %.7e    bmag[end]: %.7e\n",bmag_h[0],bmag_h[Nz-1]);
      if(grids->iproc==0) DEBUGPRINT("gds2[0]: %.7e    gds2[end]: %.7e\n",gds2_h[0],gds2_h[Nz-1]);

      getline(myfile, datline); // text
      for (int idz=0; idz < newNz+1; idz++) {
        getline (myfile, datline); stringstream ss(datline);
        ss >> element; eik_gds21_h[idz] = stod(element); 
        ss >> element; eik_gds22_h[idz] = stod(element);
      }

      if(grids->iproc==0) DEBUGPRINT("gds21[0]: %.7e    gds21[end]: %.7e\n",gds21_h[0],gds21_h[Nz-1]);
      if(grids->iproc==0) DEBUGPRINT("gds22[0]: %.7e    gds22[end]: %.7e\n",gds22_h[0],gds22_h[Nz-1]);

            getline(myfile, datline); // text
      for (int idz=0; idz < newNz+1; idz++) {
        getline (myfile, datline); stringstream ss(datline);
        ss >> element; eik_cvdrift0_h[idz] = stod(element); eik_cvdrift0_h[idz] *= 0.5;
        ss >> element; eik_gbdrift0_h[idz] = stod(element); eik_gbdrift0_h[idz] *= 0.5;
      }

      if(grids->iproc==0) DEBUGPRINT("gds21[0]: %.7e    gds21[end]: %.7e\n",gds21_h[0],gds21_h[Nz-1]);
      if(grids->iproc==0) DEBUGPRINT("gds22[0]: %.7e    gds22[end]: %.7e\n",gds22_h[0],gds22_h[Nz-1]);

      // optional block from generators that know B analytically: a line "bgrad tgrid", then one row
      // "<bgrad> <tgrid>" per point, on the tgrid of the blocks above. A file that ends here is read as before.
      if (getline(myfile, datline)) {
        stringstream hs(datline);      string w1, w2, w3;
        hs >> w1 >> w2;
        if (w1 == "bgrad" && w2 == "tgrid" && !(hs >> w3)) {
          eik_bgrad_h = (double*) malloc (eiksize);
          const double ztol = 1.e-6*(abs(eik_z_h[0]) + abs(eik_z_h[newNz]));
          for (int idz=0; idz < newNz+1; idz++) {
            string vstr, tstr;
            bool row_read = static_cast<bool>(getline(myfile, datline));
            stringstream rs(datline);
            row_read = row_read && (rs >> vstr >> tstr);
            if (!row_read || abs(stod(tstr) - eik_z_h[idz]) > ztol) {
              if(grids->iproc==0) printf("Error: the bgrad block of %s must have %d rows \"<bgrad> <tgrid>\" on the tgrid of the other blocks; row %d does not match.\n",
                                         pars->geofilename.c_str(), newNz+1, idz);
              fflush(stdout);
              abort();
            }
            eik_bgrad_h[idz] = stod(vstr);
          }
        }
      }

      myfile.close();      
    }

  // interpolate to equally-spaced theta grid
  for(int k=0; k<newNz; k++) {
    z_h[k] = 2.*M_PI *pars->Zp *(k-newNz/2)/newNz;
  }
  interp_to_new_grid(eik_bmag_h.get(), bmag_h, eik_z_h.get(), z_h, newNz+1, newNz);
  interp_to_new_grid(eik_bmagInv_h.get(), bmagInv_h, eik_z_h.get(), z_h, newNz+1, newNz);
  interp_to_new_grid(eik_gds2_h.get(), gds2_h, eik_z_h.get(), z_h, newNz+1, newNz);
  interp_to_new_grid(eik_gds21_h.get(), gds21_h, eik_z_h.get(), z_h, newNz+1, newNz);
  interp_to_new_grid(eik_gds22_h.get(), gds22_h, eik_z_h.get(), z_h, newNz+1, newNz);
  interp_to_new_grid(eik_gbdrift_h.get(), gbdrift_h, eik_z_h.get(), z_h, newNz+1, newNz);
  interp_to_new_grid(eik_gbdrift0_h.get(), gbdrift0_h, eik_z_h.get(), z_h, newNz+1, newNz);
  interp_to_new_grid(eik_cvdrift_h.get(), cvdrift_h, eik_z_h.get(), z_h, newNz+1, newNz);
  interp_to_new_grid(eik_cvdrift0_h.get(), cvdrift0_h, eik_z_h.get(), z_h, newNz+1, newNz);
  interp_to_new_grid(eik_grho_h.get(), grho_h, eik_z_h.get(), z_h, newNz+1, newNz);
  interp_to_new_grid(eik_jacobian_h.get(), jacobian_h, eik_z_h.get(), z_h, newNz+1, newNz);
  gds21_right_end = eik_gds21_h[newNz];
  gds22_right_end = eik_gds22_h[newNz];
  
  //copy host variables to device variables
  CP_TO_GPU (z,        z_h,        size);
  CP_TO_GPU (gbdrift,  gbdrift_h,  size);
  CP_TO_GPU (grho,     grho_h,     size);
  CP_TO_GPU (cvdrift,  cvdrift_h,  size);
  CP_TO_GPU (bmag,     bmag_h,     size);
  CP_TO_GPU (bmagInv,  bmagInv_h,  size);
  CP_TO_GPU (gds2,     gds2_h,     size);
  CP_TO_GPU (gds21,    gds21_h,    size);
  CP_TO_GPU (gds22,    gds22_h,    size);
  CP_TO_GPU (cvdrift0, cvdrift0_h, size);
  CP_TO_GPU (gbdrift0, gbdrift0_h, size);
  CP_TO_GPU (jacobian, jacobian_h, size);

  cudaDeviceSynchronize();

  // initialize omegad and kperp2
  initializeOperatorArrays(pars, grids);

  // calculate bgrad
  init_bgrad(eik_bgrad_h, eik_bmag_h.get(), eik_z_h.get(), newNz+1, pars->bgrad_opt, bgrad_fallback, grids);
  free(eik_bgrad_h);
  if(grids->iproc==0) CUDA_DEBUG("calc bgrad: %s \n");
} catch (const GridSizeError& error) {
  fprintf(stderr, "ERROR (rank %d): geometry %s: %s\n", pars->iproc, pars->geofilename.c_str(), error.what());
  fflush(stderr);
  MPI_Abort(pars->mpcom, 1);
  std::abort();
}

void Geometry::initializeOperatorArrays(Parameters* pars, Grids* grids) {
  // set this flag so we know to deallocate
  operator_arrays_allocated_ = true;

  cudaMalloc ((void**) &kperp2, sizeof(float)*grids->NakyNakxNz);
  cudaMalloc ((void**) &omegad, sizeof(float)*grids->NakyNakxNz);
  cudaMalloc ((void**) &cv_d,   sizeof(float)*grids->NakyNakxNz);
  cudaMalloc ((void**) &gb_d,   sizeof(float)*grids->NakyNakxNz);
  if (pars->nonTwist) {
    cudaMalloc ((void**) &ftwist, sizeof(float)*grids->Nz);
    cudaMalloc ((void**) &m0, sizeof(int)*grids->NycNz); 
    cudaMalloc ((void**) &deltaKx, sizeof(float)*grids->NycNz);
  }
  checkCuda  (cudaGetLastError());

  cudaMemset (kperp2, 0., sizeof(float)*grids->NakyNakxNz);
  cudaMemset (omegad, 0., sizeof(float)*grids->NakyNakxNz);
  cudaMemset (cv_d,   0., sizeof(float)*grids->NakyNakxNz);
  cudaMemset (gb_d,   0., sizeof(float)*grids->NakyNakxNz);
  if (pars->nonTwist) {
    cudaMemset (ftwist, 0., sizeof(float)*grids->Nz);
    cudaMemset (m0, 0., sizeof(int)*grids->NycNz);
    cudaMemset (deltaKx, 0., sizeof(float)*grids->NycNz);
  }
  
  dim3 dimBlock (32, 4, 4);
  dim3 dimGrid  (1+(grids->Naky-1)/dimBlock.x, 1+(grids->Nakx-1)/dimBlock.y, 1+(grids->Nz-1)/dimBlock.z);
  check_launch_grid(dimGrid, "Geometry dimGrid (geometry.cu)", pars->iproc, pars->mpcom);

  // set jtwist and x0, now that we know the final value of shat from geometry
  pars->set_jtwist_x0(&shat, gds21_h[0], gds22_h[0], gds21_right_end, gds22_right_end);
  // initialize k and coordinate arrays
  grids->init_ks_and_coords();

  // initialize operator arrays
  if (pars->nonTwist) {
    stop_on_kernel_limits(ntft_twist_violations(grids->Nz), pars->iproc, pars->mpcom);
    dim3 dimBlock_ntft (32,16);
    dim3 dimGrid_ntft (1+(grids->Nyc-1)/dimBlock.x, 1+(grids->Nz-1)/dimBlock.y);
    check_launch_grid(dimGrid_ntft, "Geometry dimGrid_ntft (geometry.cu): init_m0", pars->iproc, pars->mpcom);

    printf("Using non-twisting flux tube \n"); 

    // see (87), (44), and (45) in Ball 2020, respectively
    init_ftwist <<< (1 + (grids->Nz-1)/dimBlock.z), 32 >>> (ftwist, gds21, gds22, shat);
    init_m0 <<< dimGrid_ntft, dimBlock_ntft >>> (m0, pars->x0, grids->ky, ftwist, shat * gds21_right_end / gds22_right_end);
    CP_TO_CPU (grids->m0_h, m0, sizeof(int)*grids->NycNz);
    init_deltaKx <<<dimGrid_ntft, dimBlock_ntft >>> (deltaKx, m0, pars->x0, grids->ky, ftwist);


    init_kperp2_ntft GGEO (kperp2, grids->kx, grids->ky, gds2, gds21, gds22, ftwist, bmagInv, shat, deltaKx);
    init_omegad_ntft GGEO (omegad, cv_d, gb_d, grids->kx, grids->ky, cvdrift, gbdrift, cvdrift0, gbdrift0, shat, m0, pars->x0);

    if (!pars->linear) {
      dim3 dimGrid_fft(1+(grids->Nyc-1)/dimBlock.x, 1+(grids->Nx-1)/dimBlock.y, 1+(grids->Nz-1)/dimBlock.z);
      check_launch_grid(dimGrid_fft, "Geometry dimGrid_fft (geometry.cu): init_iKx, init_phasefac_ntft", pars->iproc,
                        pars->mpcom);
      CP_TO_GPU (grids->x, grids->x_h, sizeof(float)*grids->Nx);
      init_iKx <<< dimGrid_fft, dimBlock >>> (grids->iKx, grids->kx, deltaKx);
      init_phasefac_ntft <<< dimGrid_fft, dimBlock >>> (grids->phasefac_ntft, grids->x, deltaKx, true);
      init_phasefac_ntft <<< dimGrid_fft, dimBlock >>> (grids->phasefacminus_ntft, grids->x, deltaKx, false);
    }
  }
  else { 
    init_kperp2 GGEO (kperp2, grids->kx, grids->ky, gds2, gds21, gds22, bmagInv, shat);
    init_omegad GGEO (omegad, cv_d, gb_d, grids->kx, grids->ky, cvdrift, gbdrift, cvdrift0, gbdrift0, shat);
  }

  // initialize volume integral weight quantities needed for some diagnostics
  float volDenom = 0.;  
  vol_fac_h = (float*) malloc (sizeof(float) * grids->Nz);
  cudaMalloc (&vol_fac, sizeof(float) * grids->Nz);
  for (int i=0; i < grids->Nz; i++) volDenom   += jacobian_h[i]; 
  for (int i=0; i < grids->Nz; i++) vol_fac_h[i]  = jacobian_h[i] / volDenom;
  CP_TO_GPU(vol_fac, vol_fac_h, sizeof(float)*grids->Nz);

  // volume integrals for fluxes contain a factor of 1/grho == 1/|\nabla x|
  float fluxDenom = 0.;  
  flux_fac_h = (float*) malloc (sizeof(float) * grids->Nz);
  cudaMalloc(&flux_fac, sizeof(float)*grids->Nz);
  for (int i=0; i<grids->Nz; i++) fluxDenom   += jacobian_h[i]*grho_h[i];
  for (int i=0; i<grids->Nz; i++) flux_fac_h[i]  = jacobian_h[i] / fluxDenom;
  CP_TO_GPU(flux_fac, flux_fac_h, sizeof(float)*grids->Nz);

  // compute max values of gbdrift, cvdrift, gbdrift0, cvdrift0
  bmag_max = 0.;
  bmag_min = abs(bmag_h[0]);
  gbdrift_max = 0.;
  gbdrift0_max = 0.;
  cvdrift_max = 0.;
  cvdrift0_max = 0.;
  for(int i=0; i<grids->Nz; i++) {
    gbdrift_max = fmax(gbdrift_max, abs(gbdrift_h[i]));
    gbdrift0_max = fmax(gbdrift0_max, abs(gbdrift0_h[i]));
    cvdrift_max = fmax(cvdrift_max, abs(cvdrift_h[i]));
    cvdrift0_max = fmax(cvdrift0_max, abs(cvdrift0_h[i]));
    bmag_max = fmax(bmag_max, abs(bmag_h[i]));
    bmag_min = fmin(bmag_min, abs(bmag_h[i]));
  }

  if (pars->nonTwist) {
    grids->m0_max = 0;
    float m0_omega0 = 0; // need to maximize this quantity to find max frequency for the NTFT
    for (int idz = 0; idz < grids->Nz; idz++) { //only need to loop through Nz since m0 scales with ky, max ky will have max m0
      if (grids->m0_h[grids->Nyc-1 + grids->Nyc*idz] * (grids->vpar_max * grids->vpar_max*abs(cvdrift0_h[idz]) + grids->muB_max * abs(gbdrift0_h[idz])) > m0_omega0 ) {
        m0_omega0 = grids->m0_h[grids->Nyc-1 + grids->Nyc*idz] * (grids->vpar_max * grids->vpar_max*abs(cvdrift0_h[idz]) + grids->muB_max * abs(gbdrift0_h[idz]));
	grids->m0_max = abs(grids->m0_h[grids->Nyc-1 + grids->Nyc*idz]);
	gbdrift0_max = abs(gbdrift0_h[idz]);
	cvdrift0_max = abs(cvdrift0_h[idz]);
      }
    }
  }

  /*
  kperp2_h = (float*) malloc(sizeof(float)*grids->NxNycNz);
  CP_TO_GPU (kperp2_h,    kperp2, sizeof(float)*grids->NxNycNz);

  for (int iz=0; iz < grids->Nz; iz++) {
    for (int ikx=0; ikx < grids->Nx; ikx++) {
      for (int iky=0; iky< grids->Nyc; iky++) {
	printf("kperp2(%d,%d,%d) = %e \n", iky, ikx, iz, kperp2_h[iky + grids->Nyc*ikx + grids->Nyc*grids->Nx*iz]);
      }
      printf("\n");
    }
    printf("\n");
  }
  */
}

// MFM - 07/25/17
void Geometry::calculate_bgrad(Grids* grids)
{
  size_t size = sizeof(float)*grids->Nz;
  bgrad_h = (float*) malloc (size);

  cudaMalloc ((void**) &bgrad, size);
  cudaMalloc ((void**) &bgrad_temp, size);

  CP_ON_GPU (bgrad_temp, bmag, size);
  
  GradParallel1D* grad_par = new GradParallel1D(grids);

  //bgrad = d/dz ln(B(z)) = 1/B dB/dz
  grad_par->dz1D(bgrad_temp); // FFT and k-space derivative

  calc_bgrad <<< 1 + (grids->Nz-1)/512, 512 >>> (bgrad, bgrad_temp, bmag, gradpar);

  CP_TO_CPU (bgrad_h, bgrad, size);
  if (bgrad_temp) cudaFree(bgrad_temp);

  delete grad_par;

  cudaDeviceSynchronize();
}

// Under BgradOption::spectral (default), always compute bgrad with calculate_bgrad (stock GX periodic FFT of bmag).
// Under BgradOption::analytic, use the file's own bgrad when provided; otherwise fall back to calculate_bgrad for
// periodic tubes or the natural cubic spline derivative for 3D equilibrium tubes.
void Geometry::init_bgrad(double* file_bgrad, double* bmag_in, double* z_in, int n_in, BgradOption option, BgradFallback fallback, Grids* grids)
{
  if (option == BgradOption::spectral) {
    calculate_bgrad(grids);
  } else if (file_bgrad) {
    set_bgrad(file_bgrad, z_in, n_in, grids);
  } else if (fallback == BgradFallback::Spectral) {
    calculate_bgrad(grids);
  } else {
    bgrad_from_bmag_samples(bmag_in, z_in, n_in, grids);
  }
}

// Upload the mirror-force coefficient bgrad = gradpar (dB/dz)/B given at the n_in points z_in of a geometry file,
// interpolated onto GX's z grid like the other geometric coefficients.
void Geometry::set_bgrad(double* bgrad_in, double* z_in, int n_in, Grids* grids)
{
  size_t size = sizeof(float)*grids->Nz;
  bgrad_h = (float*) malloc (size);
  interp_to_new_grid(bgrad_in, bgrad_h, z_in, z_h, n_in, grids->Nz);

  cudaMalloc ((void**) &bgrad, size);
  CP_TO_GPU (bgrad, bgrad_h, size);
}

// bgrad from samples of B when the geometry source does not provide it: derivative of the natural cubic spline
// through the samples (the spline GX already uses to interpolate geometry). Unlike calculate_bgrad it does not assume
// that B is periodic along the tube, which fails on stellarator tubes where dB/dz changes sign across the tube ends.
void Geometry::bgrad_from_bmag_samples(double* bmag_in, double* z_in, int n_in, Grids* grids)
{
  double* bgrad_in = (double*) malloc (sizeof(double)*n_in);
  gsl_interp_accel* acc = gsl_interp_accel_alloc ();
  gsl_spline* spline = gsl_spline_alloc (gsl_interp_cspline, n_in);
  gsl_spline_init (spline, z_in, bmag_in, n_in);
  for (int k=0; k<n_in; k++) bgrad_in[k] = gradpar * gsl_spline_eval_deriv (spline, z_in[k], acc) / bmag_in[k];
  gsl_spline_free (spline);
  gsl_interp_accel_free (acc);

  set_bgrad(bgrad_in, z_in, n_in, grids);
  free(bgrad_in);
}
