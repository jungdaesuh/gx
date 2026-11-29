#include "diagnostics.h"
#include "eigensolver.h"
#include "netcdf.h"
#include <sys/stat.h>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <unistd.h>
#include <vector>
#include <linux/capability.h>
#include <sys/syscall.h>
#include "restart_probe.h"
#include "diagnostic_schedule.h"
#include "stop_file.h"

namespace {
struct DiagnosticsScratchCounts {
  size_t tmpg_elems = 0;
  size_t tmpf_elems = 0;
  bool pool_tmpc = false;
};

DiagnosticsScratchCounts diagnostics_scratch_counts(const Parameters* pars, const Grids* grids)
{
  DiagnosticsScratchCounts c;
  c.tmpg_elems = pars->write_free_energy ? element_count(grids->NakyNakxNz, grids->Nmoms, grids->Nspecies) : 0;
  c.tmpf_elems = element_count(grids->NakyNakxNz, grids->Nspecies);
  c.pool_tmpc = pars->write_moms;
  return c;
}
} // namespace

void Diagnostics_GK::reserve_scratch(const Parameters* pars, const Grids* grids, PhaseCursor& scratch)
{
  const DiagnosticsScratchCounts c = diagnostics_scratch_counts(pars, grids);
  scratch.reserve<float>(c.tmpg_elems);
  scratch.reserve<float>(c.tmpf_elems);
  if (c.pool_tmpc) {
    scratch.reserve<cuComplex>(c.tmpf_elems);
  }
}

Diagnostics_GK::Diagnostics_GK(Parameters* pars, Grids* grids, Geometry* geo, Linear* linear, Nonlinear* nonlinear,
                               PhaseCursor* scratch) :
  tmpf(nullptr), tmpC(nullptr), tmpG(nullptr), scratch_owned_(scratch != nullptr),
  geo_(geo), fields_old(nullptr), G_old(nullptr), ncdf_(nullptr), ncdf_big_(nullptr), linear_(linear), nonlinear_(nonlinear),
  growthRateDiagnostic(nullptr), fieldsDiagnostic(nullptr), fieldsXYDiagnostic(nullptr)
{
  pars_ = pars;
  grids_ = grids;
  
  ncdf_ = new NetCDF(pars_, grids_, geo_, ".out.nc");
  // write input parameters to netcdf
  if(! (pars_->restart && pars_->append_on_restart)) pars->store_ncdf(ncdf_->fileid, ncdf_->nc_dims);

  if (pars_->write_fields || pars_->write_moms) {
    ncdf_big_ = new NetCDF(pars_, grids_, geo_, ".big.nc");
  }

  // set up spectra calculators
  // Always need allSpectra and tmpf for Phi2 / A_||^2; Wg needs tmpG (write_free_energy), moments need tmpC (write_moms)
  allSpectra_ = new AllSpectraCalcs(grids_, ncdf_->nc_dims);
  const DiagnosticsScratchCounts sc = diagnostics_scratch_counts(pars_, grids_);
  tmpG = alloc_scratch_or_device<float>(scratch, sc.tmpg_elems);
  tmpf = alloc_scratch_or_device<float>(scratch, sc.tmpf_elems);
  if (sc.pool_tmpc) {
    tmpC = alloc_scratch_or_device<cuComplex>(scratch, sc.tmpf_elems);
  }

  // The previous-write state G_old is read only by TurbulentHeatingDiagnostic (m = 0, 1 on m_lo == 0),
  // which exists only with write_fluxes on time-marching runs (suppressed in single-snapshot eigensolver mode).
  if(pars_->write_fluxes && pars_->scheme_opt != Tmethod::eigensolver) {
    G_old = std::make_unique<GOldMoments>(grids_);
  }

  fields_old = new Fields(pars_, grids_, false);

  // initialize energy spectra diagnostics
  // Always turn on Phi2
  spectraDiagnosticList.push_back(std::make_unique<Phi2Diagnostic>(pars_, grids_, geo_, ncdf_, allSpectra_));
  spectraDiagnosticList.push_back(std::make_unique<Phi2ZonalDiagnostic>(pars_, grids_, geo_, ncdf_, allSpectra_));

  // If fapar > 0.0, log A_||^2
  if( pars_->fapar > 0.0 ) {
    spectraDiagnosticList.push_back(std::make_unique<Apar2Diagnostic>(pars_, grids_, geo_, ncdf_, allSpectra_));
  }

  if(pars_->write_free_energy) {
    spectraDiagnosticList.push_back(std::make_unique<WgDiagnostic>(pars_, grids_, geo_, ncdf_, allSpectra_));
    spectraDiagnosticList.push_back(std::make_unique<WphiDiagnostic>(pars_, grids_, geo_, ncdf_, allSpectra_));
    spectraDiagnosticList.push_back(std::make_unique<WaparDiagnostic>(pars_, grids_, geo_, ncdf_, allSpectra_));
  }

  // initialize flux spectra diagnostics
  if(pars_->write_fluxes) {
    spectraDiagnosticList.push_back(std::make_unique<HeatFluxDiagnostic>(pars_, grids_, geo_, ncdf_, allSpectra_));
    spectraDiagnosticList.push_back(std::make_unique<HeatFluxESDiagnostic>(pars_, grids_, geo_, ncdf_, allSpectra_));
    spectraDiagnosticList.push_back(std::make_unique<HeatFluxAparDiagnostic>(pars_, grids_, geo_, ncdf_, allSpectra_));
    spectraDiagnosticList.push_back(std::make_unique<HeatFluxBparDiagnostic>(pars_, grids_, geo_, ncdf_, allSpectra_));
    spectraDiagnosticList.push_back(std::make_unique<ParticleFluxDiagnostic>(pars_, grids_, geo_, ncdf_, allSpectra_));
    spectraDiagnosticList.push_back(std::make_unique<ParticleFluxESDiagnostic>(pars_, grids_, geo_, ncdf_, allSpectra_));
    spectraDiagnosticList.push_back(std::make_unique<ParticleFluxAparDiagnostic>(pars_, grids_, geo_, ncdf_, allSpectra_));
    spectraDiagnosticList.push_back(std::make_unique<ParticleFluxBparDiagnostic>(pars_, grids_, geo_, ncdf_, allSpectra_));
    // TurbulentHeatingDiagnostic computes a finite-difference time derivative against G_old/fields_old,
    // which is undefined for a single-snapshot eigensolver output.
    if (pars_->scheme_opt != Tmethod::eigensolver) {
      spectraDiagnosticList.push_back(std::make_unique<TurbulentHeatingDiagnostic>(pars_, grids_, geo_, linear_, ncdf_, allSpectra_));
    }

  }
  
  // initialize growth rate diagnostic (always enabled in eigensolver mode so omega_kxkyt is populated)
  if(pars_->write_omega || pars_->scheme_opt == Tmethod::eigensolver) {
    growthRateDiagnostic = new GrowthRateDiagnostic(pars_, grids_, ncdf_);
  }

  // Eigensolver-only per-ky status and direct residual arrays (never defined for default time-marching runs).
  // Use inq-or-def so resuming with restart=true, append_on_restart=true reuses existing variables cleanly.
  if(pars_->scheme_opt == Tmethod::eigensolver) {
    const int diag_grp = ncdf_->nc_diagnostics->diagnostics_id;
    const int ky_dim = ncdf_->nc_dims->ky;
    auto def_or_inq_eig_var = [&](const char* name, nc_type xtype, int* varid) {
      int rc = nc_inq_varid(diag_grp, name, varid);
      if (rc == NC_ENOTVAR) {
        rc = nc_def_var(diag_grp, name, xtype, 1, &ky_dim, varid);
      }
      if (rc) ERR(rc);
      if ((rc = gx_set_collective(ncdf_->parallel, diag_grp, *varid))) ERR(rc);
    };
    def_or_inq_eig_var("eig_status",           NC_INT,   &eig_status_varid_);
    def_or_inq_eig_var("eig_converged",        NC_INT,   &eig_conv_varid_);
    def_or_inq_eig_var("eig_roundoff_limited", NC_INT,   &eig_roundoff_varid_);
    def_or_inq_eig_var("eig_prop_converged",   NC_INT,   &eig_prop_conv_varid_);
    def_or_inq_eig_var("eig_abs_res",          NC_FLOAT, &eig_abs_res_varid_);
    def_or_inq_eig_var("eig_rel_res",          NC_FLOAT, &eig_rel_res_varid_);
    def_or_inq_eig_var("eig_ritz_res",         NC_FLOAT, &eig_ritz_res_varid_);
  }

  // initialize fields diagnostics
  if(pars_->write_fields) {
    fieldsDiagnostic = new FieldsDiagnostic(pars_, grids_, ncdf_big_);
    if(pars_->nonlinear_mode) {
      fieldsXYDiagnostic = new FieldsXYDiagnostic(pars_, grids_, nonlinear_, ncdf_big_);
    }
  }

  // set up moments diagnostics
  if(pars_->write_moms) {
    momentsDiagnosticList.push_back(std::make_unique<DensityDiagnostic>(pars_, grids_, geo_, nonlinear_, ncdf_big_));
    momentsDiagnosticList.push_back(std::make_unique<UparDiagnostic>(pars_, grids_, geo_, nonlinear_, ncdf_big_));
    momentsDiagnosticList.push_back(std::make_unique<TparDiagnostic>(pars_, grids_, geo_, nonlinear_, ncdf_big_));
    if(grids_->Nl>1) momentsDiagnosticList.push_back(std::make_unique<TperpDiagnostic>(pars_, grids_, geo_, nonlinear_, ncdf_big_));
    momentsDiagnosticList.push_back(std::make_unique<ParticleDensityDiagnostic>(pars_, grids_, geo_, nonlinear_, ncdf_big_));
    momentsDiagnosticList.push_back(std::make_unique<ParticleUparDiagnostic>(pars_, grids_, geo_, nonlinear_, ncdf_big_));
    momentsDiagnosticList.push_back(std::make_unique<ParticleUperpDiagnostic>(pars_, grids_, geo_, nonlinear_, ncdf_big_));
    momentsDiagnosticList.push_back(std::make_unique<ParticleTempDiagnostic>(pars_, grids_, geo_, nonlinear_, ncdf_big_));
  }

  // set up stop file
  sprintf(stopfilename_, "%s.stop", pars_->run_name);

  // every variable is defined: make the headers durable before the time loop's first write
  ncdf_->sync_defined();
  if (ncdf_big_) ncdf_big_->sync_defined();
}

Diagnostics_GK::~Diagnostics_GK()
{
  if(growthRateDiagnostic) {
    delete growthRateDiagnostic;
  }
  if(pars_->write_free_energy || pars_->write_fluxes) {
    spectraDiagnosticList.clear();
  }
  if(pars_->write_moms) {
    momentsDiagnosticList.clear();
  }

  delete allSpectra_;

  if(pars_->write_fields) delete fieldsDiagnostic;
  if(pars_->write_fields && pars_->nonlinear_mode) delete fieldsXYDiagnostic;
  if(fields_old) delete fields_old;
  G_old.reset();
  free_if_unowned(tmpG, scratch_owned_);
  free_if_unowned(tmpf, scratch_owned_);
  free_if_unowned(tmpC, scratch_owned_);
  if(ncdf_) delete ncdf_;
  if(ncdf_big_) delete ncdf_big_;
}

bool Diagnostics_GK::loop(MomentsG** G, Fields* fields, double dt, int counter, double time) 
{
  bool stop = false;
  if(trace_write_due(counter, pars_->nwrite, time, pars_->t_max)) {
    // Zero the shared ScratchPhase::cfl_write tmpf slice (Nspecies slabs): field diagnostics write only slab 0,
    // and TurbulentHeatingDiagnostic skips summand launch on m_lo > 0 ranks while SpectraCalc::write still reduces tmpf.
    if (scratch_owned_) {
      const DiagnosticsScratchCounts sc = diagnostics_scratch_counts(pars_, grids_);
      checkCuda(cudaMemsetAsync(tmpf, 0, sizeof(float) * sc.tmpf_elems, 0));
    }
    if(grids_->iproc == 0) printf("%s: Step %7d: Time = %10.5f  dt = %.3e   ", pars_->run_name, counter, time, dt);          // To screen
    for( auto & diagnostic : spectraDiagnosticList ) {
      diagnostic->set_dt_data(G_old.get(), fields_old, dt);
      diagnostic->calculate_and_write(G, fields, tmpG, tmpf);
    }

    if(pars_->write_omega) {
      growthRateDiagnostic->calculate_and_write(fields, fields_old, dt);
    }

    ncdf_->nc_grids->write_time(time);
    ncdf_->sync();

    if(grids_->iproc_m == 0) {
      printf("\n");
    }
    fflush(NULL);
  }

  // write out full grid (big) diagnostics less frequently
  if((write_due(counter, pars_->nwrite_big) || run_reached_t_max(time, pars_->t_max)) && ( pars_->write_moms || pars_->write_fields) ) {
    if(pars_->write_fields) {
      fieldsDiagnostic->calculate_and_write(fields);
      if(pars_->nonlinear_mode) {
        fieldsXYDiagnostic->calculate_and_write(fields);
      }
    }

    for( auto & diagnostic : momentsDiagnosticList ) {
      diagnostic->calculate_and_write(G, fields, tmpC);
    }

    ncdf_big_->nc_grids->write_time(time);
    ncdf_big_->sync();
  }

  // save fields and m = 0, 1 moments for next diagnostic write (diagnostic_schedule.h: before every call that can
  // write, including the one after a step that crosses t_max)
  const double next_dt_bound = next_step_dt_bound(pars_->fixed_dt != 0.f, dt, pars_->dt_max);
  if(previous_state_save_due(counter, pars_->nwrite, time, next_dt_bound, pars_->t_max)) {
    fields_old->copyPhiFrom(fields);
    fields_old->copyAparFrom(fields);
    fields_old->copyBparFrom(fields);
    if(G_old) {
      G_old->capture(G);
    }
  }

  // check to see if we should stop simulation
  stop = checkstop();
  return stop;
}

void Diagnostics_GK::write_eigenvalues(MomentsG** G, Fields* fields, const EigensolverReport& report, double time)
{
  if (scratch_owned_) {
    const DiagnosticsScratchCounts sc = diagnostics_scratch_counts(pars_, grids_);
    checkCuda(cudaMemsetAsync(tmpf, 0, sizeof(float) * sc.tmpf_elems, 0));
  }
  for (auto& diagnostic : spectraDiagnosticList) {
    diagnostic->calculate_and_write(G, fields, tmpG, tmpf);
  }

  const int Naky = grids_->Naky;
  std::vector<cuComplex> omega_ky(static_cast<size_t>(Naky), make_cuComplex(0.0f, 0.0f));
  std::vector<int> status_ky(static_cast<size_t>(Naky), static_cast<int>(gx_eig::EigenModeStatus::INACTIVE));
  std::vector<int> conv_ky(static_cast<size_t>(Naky), 0);
  std::vector<int> roundoff_ky(static_cast<size_t>(Naky), 0);
  std::vector<int> prop_conv_ky(static_cast<size_t>(Naky), 0);
  std::vector<float> abs_res_ky(static_cast<size_t>(Naky), 0.0f);
  std::vector<float> rel_res_ky(static_cast<size_t>(Naky), 0.0f);
  std::vector<float> ritz_res_ky(static_cast<size_t>(Naky), 0.0f);
  for (int iky = 0; iky < Naky && iky < static_cast<int>(report.modes.size()); ++iky) {
    const auto& m = report.modes[iky];
    status_ky[iky] = static_cast<int>(m.status);
    if (m.active) {
      omega_ky[iky] = make_cuComplex(static_cast<float>(m.omega), static_cast<float>(m.gamma));
      conv_ky[iky] = m.converged ? 1 : 0;
      roundoff_ky[iky] = m.roundoff_limited ? 1 : 0;
      prop_conv_ky[iky] = m.prop_converged ? 1 : 0;
      abs_res_ky[iky] = static_cast<float>(m.abs_residual);
      rel_res_ky[iky] = static_cast<float>(m.rel_residual);
      ritz_res_ky[iky] = static_cast<float>(m.ritz_residual);
    }
  }
  if (growthRateDiagnostic) {
    growthRateDiagnostic->write_direct(omega_ky.data());
  }
  if (eig_status_varid_ >= 0) {
    int retval;
    const int diag_grp = ncdf_->nc_diagnostics->diagnostics_id;
    const size_t start = 0;
    const size_t count = static_cast<size_t>(Naky);
    if (retval = nc_put_vara(diag_grp, eig_status_varid_,    &start, &count, status_ky.data()))    ERR(retval);
    if (retval = nc_put_vara(diag_grp, eig_conv_varid_,      &start, &count, conv_ky.data()))      ERR(retval);
    if (retval = nc_put_vara(diag_grp, eig_roundoff_varid_,  &start, &count, roundoff_ky.data()))  ERR(retval);
    if (retval = nc_put_vara(diag_grp, eig_prop_conv_varid_, &start, &count, prop_conv_ky.data())) ERR(retval);
    if (retval = nc_put_vara(diag_grp, eig_abs_res_varid_,   &start, &count, abs_res_ky.data()))   ERR(retval);
    if (retval = nc_put_vara(diag_grp, eig_rel_res_varid_,   &start, &count, rel_res_ky.data()))   ERR(retval);
    if (retval = nc_put_vara(diag_grp, eig_ritz_res_varid_,  &start, &count, ritz_res_ky.data()))  ERR(retval);
  }

  ncdf_->nc_grids->write_time(time);
  ncdf_->sync();
  if (grids_->iproc_m == 0) printf("\n");
  fflush(NULL);

  if (pars_->write_moms || pars_->write_fields) {
    if (pars_->write_fields) {
      fieldsDiagnostic->calculate_and_write(fields);
    }
    for (auto& diagnostic : momentsDiagnosticList) {
      diagnostic->calculate_and_write(G, fields, tmpC);
    }
    ncdf_big_->nc_grids->write_time(time);
    ncdf_big_->sync();
  }
}

void Diagnostics_GK::finish(MomentsG** G, Fields* fields, double time)
{
}

// There is currently no Rosenbluth-Hinton diagnostic. The previous one sampled phi at the
// single point (ikx = 1, iky = 0, iz = Nz/2), which are the usual values for an RH test.

Diagnostics_KREHM::Diagnostics_KREHM(Parameters* pars, Grids* grids, Geometry* geo, Linear* linear, Nonlinear* nonlinear) :
  geo_(geo), fields_old(nullptr), ncdf_(nullptr), ncdf_big_(nullptr), linear_(linear), nonlinear_(nonlinear)
{
  pars_ = pars;
  grids_ = grids;

  ncdf_ = new NetCDF(pars_, grids_, geo_, ".out.nc"); 
  // write input parameters to netcdf
  pars->store_ncdf(ncdf_->fileid, ncdf_->nc_dims);

  if (pars_->write_fields || pars_->write_moms) {
    ncdf_big_ = new NetCDF(pars_, grids_, geo_, ".big.nc"); 
  }

  // set up spectra calculators
  // Always needed: Phi2, Apar2 and Phi2Zonal below read allSpectra_ when built and tmpG / tmpf at every write
  allSpectra_ = new AllSpectraCalcs(grids_, ncdf_->nc_dims);
  cudaMalloc (&tmpG, sizeof(float) * element_count(grids_->NakyNakxNz, grids_->Nmoms, grids_->Nspecies));
  cudaMalloc (&tmpf, sizeof(float) * element_count(grids_->NakyNakxNz, grids_->Nspecies));
  if(pars_->write_moms) {
    cudaMalloc (&tmpC, sizeof(cuComplex) * element_count(grids_->NakyNakxNz, grids_->Nspecies));
  }
  if(pars_->write_omega) {
    fields_old = new Fields(pars_, grids_, false);       
  }

  // initialize energy spectra diagnostics
  spectraDiagnosticList.push_back(std::make_unique<Phi2Diagnostic>(pars_, grids_, geo_, ncdf_, allSpectra_));
  spectraDiagnosticList.push_back(std::make_unique<Apar2Diagnostic>(pars_, grids_, geo_, ncdf_, allSpectra_));
  spectraDiagnosticList.push_back(std::make_unique<Phi2ZonalDiagnostic>(pars_, grids_, geo_, ncdf_, allSpectra_));
  if(pars_->write_free_energy) {
    spectraDiagnosticList.push_back(std::make_unique<WgDiagnostic>(pars_, grids_, geo_, ncdf_, allSpectra_));
    spectraDiagnosticList.push_back(std::make_unique<WphiKrehmDiagnostic>(pars_, grids_, geo_, ncdf_, allSpectra_));
    spectraDiagnosticList.push_back(std::make_unique<WaparKrehmDiagnostic>(pars_, grids_, geo_, ncdf_, allSpectra_));
  }

  // initialize growth rate diagnostic
  if(pars_->write_omega) {
    growthRateDiagnostic = new GrowthRateDiagnostic(pars_, grids_, ncdf_);
  }

  // initialize fields diagnostics
  if(pars_->write_fields) {
    fieldsDiagnostic = new FieldsDiagnostic(pars_, grids_, ncdf_big_);
    if(pars_->nonlinear_mode) {
      fieldsXYDiagnostic = new FieldsXYDiagnostic(pars_, grids_, nonlinear_, ncdf_big_);
    }
  }

  // set up moments diagnostics
  if(pars_->write_moms) {
    momentsDiagnosticList.push_back(std::make_unique<DensityDiagnostic>(pars_, grids_, geo_, nonlinear_, ncdf_big_));
    momentsDiagnosticList.push_back(std::make_unique<UparDiagnostic>(pars_, grids_, geo_, nonlinear_, ncdf_big_));
    momentsDiagnosticList.push_back(std::make_unique<TparDiagnostic>(pars_, grids_, geo_, nonlinear_, ncdf_big_));
  }

  // set up stop file
  sprintf(stopfilename_, "%s.stop", pars_->run_name);

  // every variable is defined: make the headers durable before the time loop's first write
  ncdf_->sync_defined();
  if (ncdf_big_) ncdf_big_->sync_defined();
}

Diagnostics_KREHM::~Diagnostics_KREHM()
{
  if(pars_->write_omega) {
    delete growthRateDiagnostic;
  }
  spectraDiagnosticList.clear();
  delete allSpectra_;
  if(pars_->write_moms) {
    momentsDiagnosticList.clear();
  }

  if(pars_->write_fields) delete fieldsDiagnostic;
  if(pars_->write_fields && pars_->nonlinear_mode) delete fieldsXYDiagnostic;
  if(fields_old) delete fields_old;
  cudaFree(tmpG);
  cudaFree(tmpf);
  if(pars_->write_moms) cudaFree(tmpC);
  if(ncdf_) delete ncdf_;
  if(ncdf_big_) delete ncdf_big_;
}

bool Diagnostics_KREHM::loop(MomentsG** G, Fields* fields, double dt, int counter, double time) 
{
  bool stop = false;
  if(pars_->write_omega && (counter % pars_->nwrite == 0 || time + dt > pars_->t_max)) {
    fields_old->copyPhiFrom(fields);
  }

  if(write_due(counter, pars_->nwrite) || time > pars_->t_max) {
    if(grids_->iproc == 0) printf("%s: Step %7d: Time = %10.5f  dt = %.3e   ", pars_->run_name, counter, time, dt);          // To screen
    for( auto & diagnostic : spectraDiagnosticList ) {
      diagnostic->calculate_and_write(G, fields, tmpG, tmpf);
    }

    if(pars_->write_omega) {
      growthRateDiagnostic->calculate_and_write(fields, fields_old, dt);
    }

    ncdf_->nc_grids->write_time(time);
    ncdf_->sync();

    if(grids_->iproc_m == 0) {
      printf("\n");
    }
    fflush(NULL);
  }

  // write out full grid (big) diagnostics less frequently
  if((write_due(counter, pars_->nwrite_big) || time > pars_->t_max) && ( pars_->write_moms || pars_->write_fields) ) {
    if(pars_->write_fields) {
      fieldsDiagnostic->calculate_and_write(fields);
      if(pars_->nonlinear_mode) {
        fieldsXYDiagnostic->calculate_and_write(fields);
      }
    }

    for( auto & diagnostic : momentsDiagnosticList ) {
      diagnostic->calculate_and_write(G, fields, tmpC);
    }

    ncdf_big_->nc_grids->write_time(time);
    ncdf_big_->sync();
  }

  // check to see if we should stop simulation
  stop = checkstop();
  return stop;
}

void Diagnostics_KREHM::finish(MomentsG** G, Fields* fields, double time) 
{
}

bool Diagnostics::checkstop()
{
  return stop_file_requested(stopfilename_, pars_->mpcom);
}

// The file a checkpoint replaces: path itself, or, when path is a symbolic link, the file it points to (followed
// through further links even if that file does not exist yet, as opening path would), so that renaming onto it
// updates the link's target and keeps the link.
static std::string checkpoint_target(const std::string& path)
{
  char* resolved = realpath(path.c_str(), nullptr);
  if (resolved != nullptr) {
    const std::string target(resolved);
    free(resolved);
    return target;
  }
  std::string target = path;
  for (int hop = 0; hop < 40; hop++) { // a dangling link: follow its text
    char buf[4096];
    const ssize_t n = readlink(target.c_str(), buf, sizeof(buf));
    if (n < 0) break; // not a link (no such file yet)
    const std::string next(buf, n);
    const size_t slash = target.find_last_of('/');
    target = (next[0] == '/' || slash == std::string::npos) ? next : target.substr(0, slash + 1) + next;
  }
  return target;
}

// Effective CAP_FOWNER of this process (capget, version 3). True when capget fails, so that the sticky-directory rule
// never refuses on a capability it cannot read.
static bool effective_cap_fowner()
{
  __user_cap_header_struct header = {_LINUX_CAPABILITY_VERSION_3, 0};
  __user_cap_data_struct data[_LINUX_CAPABILITY_U32S_3] = {};
  if (syscall(SYS_capget, &header, data) != 0) return true;
  return (data[CAP_TO_INDEX(CAP_FOWNER)].effective & CAP_TO_MASK(CAP_FOWNER)) != 0;
}

// Stops the run at setup on a restart_to_file that restart_write is certain to fail on (FS-44: the first checkpoint may
// come only at the end of the run), by the rules of restart_probe.h. Rank 0 refuses an empty name; creates and removes
// a file named like the writer's "<target>.partial" (mkstemp on "<target>.pXXXXXX", the same length, in the same
// directory; no existing file is touched), where a failure for lack of space or quota is only a note, since the writer's
// outcome is then uncertain; then judges the target entry with lstat: a directory, an lstat failure other
// than ENOENT, or a sticky-directory entry rename(2) may not replace stops the run. Free space for the data, quota and
// the HDF5 create are not tested; only the write shows them.
void Diagnostics::restart_check_writable()
{
  if (pars_->iproc == 0) {
    std::string failure;
    if (restart_name_refused(pars_->restart_to_file)) {
      failure = "restart_to_file is empty";
    } else {
      const std::string target = checkpoint_target(pars_->restart_to_file);
      const size_t slash = target.find_last_of('/');
      const std::string dir = slash == std::string::npos ? "." : target.substr(0, slash == 0 ? 1 : slash);
      const std::string probe_name = probe_template(target);
      std::vector<char> probe(probe_name.begin(), probe_name.end());
      probe.push_back('\0');
      const int fd = mkstemp(probe.data());
      if (fd < 0) {
        const int err = errno;
        if (probe_failure_inconclusive(err))
          printf("Note: cannot test the checkpoint create (%s): %s; continuing\n", probe_name.c_str(),
                 std::strerror(err));
        else
          failure = "mkstemp(" + probe_name + "): " + std::strerror(err);
      } else {
        if (close(fd) != 0) {
          const int err = errno;
          failure = std::string("close(") + probe.data() + "): " + std::strerror(err);
        }
        if (unlink(probe.data()) != 0) {
          const int err = errno;
          if (failure.empty()) failure = std::string("unlink(") + probe.data() + "): " + std::strerror(err);
        }
      }
      if (failure.empty()) {
        const TargetJudgement judged = judge_target_path(target, dir, geteuid(), effective_cap_fowner());
        switch (judged.verdict) {
        case TargetVerdict::writable:
          break;
        case TargetVerdict::unusable:
          failure = "lstat(" + target + "): " + std::strerror(judged.lstat_errno);
          break;
        case TargetVerdict::directory:
          failure = target + " is a directory, which rename(2) cannot replace";
          break;
        case TargetVerdict::sticky_refused:
          failure = target + " belongs to another user in the sticky directory " + dir +
                    ", where rename(2) cannot replace it without CAP_FOWNER";
          break;
        }
      }
    }
    if (!failure.empty()) {
      printf("Error: cannot write the restart file %s (save_for_restart = true): %s\n", pars_->restart_to_file.c_str(),
             failure.c_str());
      fflush(stdout);
      MPI_Abort(pars_->mpcom, 2);
    }
  }
  MPI_Barrier(pars_->mpcom);
}

void Diagnostics::restart_write(MomentsG** G, double *time)
{
  restart_write_to(G, time, pars_->restart_to_file, false);
}

namespace {
bool restart_paths_alias(const std::string& raw_a, const std::string& raw_b)
{
  if (raw_a.empty() || raw_b.empty()) return false;
  if (raw_a == raw_b) return true;
  const std::string tgt_a = checkpoint_target(raw_a);
  const std::string tgt_b = checkpoint_target(raw_b);
  if (tgt_a == tgt_b || raw_a == tgt_b || tgt_a == raw_b) return true;

  std::error_code ec1, ec2;
  const auto ca = std::filesystem::weakly_canonical(std::filesystem::path(tgt_a), ec1);
  const auto cb = std::filesystem::weakly_canonical(std::filesystem::path(tgt_b), ec2);
  if (!ec1 && !ec2 && ca == cb) return true;

  const auto rca = std::filesystem::weakly_canonical(std::filesystem::path(raw_a), ec1);
  const auto rcb = std::filesystem::weakly_canonical(std::filesystem::path(raw_b), ec2);
  if (!ec1 && !ec2 && rca == rcb) return true;

  struct stat sa, sb, lsa, lsb;
  const bool has_sa = (stat(raw_a.c_str(), &sa) == 0);
  const bool has_sb = (stat(raw_b.c_str(), &sb) == 0);
  const bool has_lsa = (lstat(raw_a.c_str(), &lsa) == 0);
  const bool has_lsb = (lstat(raw_b.c_str(), &lsb) == 0);
  if (has_sa && has_sb && sa.st_dev == sb.st_dev && sa.st_ino == sb.st_ino) return true;
  if (has_lsa && has_lsb && lsa.st_dev == lsb.st_dev && lsa.st_ino == lsb.st_ino) return true;
  if (has_sa && has_lsb && sa.st_dev == lsb.st_dev && sa.st_ino == lsb.st_ino) return true;
  if (has_lsa && has_sb && lsa.st_dev == sb.st_dev && lsa.st_ino == sb.st_ino) return true;
  return false;
}
} // namespace

bool Diagnostics::restart_write_partial(MomentsG** G, double *time)
{
  const std::string partial_raw = std::string(pars_->run_name) + ".partial.restart.nc";
  int alias_flag = 0;
  if (pars_->iproc == 0) {
    if (restart_paths_alias(partial_raw, pars_->restart_to_file)) {
      printf("Error: partial restart destination %s aliases ordinary checkpoint %s; "
             "refusing to overwrite ordinary checkpoint.\n",
             partial_raw.c_str(), pars_->restart_to_file.c_str());
      fflush(stdout);
      alias_flag = 1;
    } else if (pars_->restart && !pars_->restart_from_file.empty() &&
               restart_paths_alias(partial_raw, pars_->restart_from_file)) {
      printf("Error: partial restart destination %s aliases active restart input %s; "
             "refusing to overwrite active restart input.\n",
             partial_raw.c_str(), pars_->restart_from_file.c_str());
      fflush(stdout);
      alias_flag = 1;
    } else {
      struct stat lst;
      if (lstat(partial_raw.c_str(), &lst) == 0 && S_ISLNK(lst.st_mode)) {
        printf("Error: partial restart destination %s is an existing symlink; "
               "refusing to follow or replace symlink.\n",
               partial_raw.c_str());
        fflush(stdout);
        alias_flag = 1;
      }
    }
  }
  MPI_Bcast(&alias_flag, 1, MPI_INT, 0, pars_->mpcom);
  if (alias_flag != 0) return false;
  restart_write_to(G, time, partial_raw, /*use_exclusive_temp=*/true);
  return true;
}

void Diagnostics::restart_write_to(MomentsG** G, double *time, const std::string& raw_target, bool use_exclusive_temp)
{
  // Write a complete file next to the restart file and rename it over the restart file only when it is complete and
  // on disk, so that a crash or an error while writing never destroys the previous checkpoint.
  // resolved once, on rank 0, so that every rank creates the same file collectively
  std::string restart_file = pars_->iproc == 0 ? checkpoint_target(raw_target) : std::string();
  int restart_file_size = restart_file.size();
  MPI_Bcast(&restart_file_size, 1, MPI_INT, 0, pars_->mpcom);
  restart_file.resize(restart_file_size);
  MPI_Bcast(&restart_file[0], restart_file_size, MPI_CHAR, 0, pars_->mpcom);

  std::string partial_file;
  if (use_exclusive_temp) {
    if (pars_->iproc == 0) {
      const size_t slash = restart_file.find_last_of('/');
      const std::string dir = slash == std::string::npos ? "." : restart_file.substr(0, slash == 0 ? 1 : slash);
      std::string tmpl = dir + "/.gx_partial_restart_XXXXXX";
      std::vector<char> buf(tmpl.begin(), tmpl.end());
      buf.push_back('\0');
      const int fd = mkstemp(buf.data());
      if (fd < 0) {
        printf("Error: mkstemp(%s) failed for partial restart: %s\n", tmpl.c_str(), std::strerror(errno));
        fflush(stdout);
        MPI_Abort(pars_->mpcom, 2);
      }
      close(fd);
      partial_file.assign(buf.data());
    }
    int partial_file_size = static_cast<int>(partial_file.size());
    MPI_Bcast(&partial_file_size, 1, MPI_INT, 0, pars_->mpcom);
    partial_file.resize(static_cast<size_t>(partial_file_size));
    MPI_Bcast(&partial_file[0], partial_file_size, MPI_CHAR, 0, pars_->mpcom);
  } else {
    partial_file = restart_file + ".partial";
  }
  int retval;
  int ncres;
  const bool parallel = pars_->parallel_io;
  if (retval = gx_create_file(partial_file.c_str(), parallel, pars_->mpcom, &ncres)) ERR(retval);
  
  int moments_out[7];
  
  int Nspecies_glob = grids_->Nspecies_glob;
  int Nakx = grids_->Nakx;
  int Naky = grids_->Naky;
  int Nz   = grids_->Nz;
  int Nm_glob = grids_->Nm_glob;
  int Nl   = grids_->Nl;

  // handles
  int id_ri, id_nz, id_Nkx, id_Nky;
  int id_nh, id_nl, id_sp;
  int id_G, id_time;
  int ri = 2;

  if (retval = nc_def_dim(ncres, "Nspecies",  Nspecies_glob,    &id_sp)) ERR(retval);
  if (retval = nc_def_dim(ncres, "ri",  ri,    &id_ri)) ERR(retval);
  if (retval = nc_def_dim(ncres, "Nz",  Nz,    &id_nz)) ERR(retval);
  if (retval = nc_def_dim(ncres, "Nkx", Nakx,  &id_Nkx)) ERR(retval);
  if (retval = nc_def_dim(ncres, "Nky", Naky,  &id_Nky)) ERR(retval);
  if (retval = nc_def_dim(ncres, "Nl",  Nl,    &id_nl)) ERR(retval);
  if (retval = nc_def_dim(ncres, "Nm",  Nm_glob,    &id_nh)) ERR(retval);

  moments_out[0] = id_sp;
  moments_out[1] = id_nh; 
  moments_out[2] = id_nl; 
  moments_out[3] = id_nz;  
  moments_out[4] = id_Nkx;
  moments_out[5] = id_Nky;
  moments_out[6] = id_ri; 

  if (retval = nc_def_var(ncres, "G",    NC_FLOAT, 7, moments_out, &id_G)) ERR(retval);
  if (retval = nc_def_var(ncres, "time", NC_DOUBLE, 0, 0, &id_time)) ERR(retval);
  if (retval = nc_enddef(ncres)) ERR(retval);
  if (retval = gx_set_collective(parallel, ncres, id_G)) ERR(retval);

  // write time
  if (retval = nc_put_var(ncres, id_time, time)) ERR(retval);

  // write moments
  for(int is=0; is<grids_->Nspecies; is++) {
    G[is]->restart_write(ncres, id_G);
  }

  if (retval = nc_close(ncres)) ERR(retval);

  MPI_Barrier(pars_->mpcom);
  if (pars_->iproc == 0) {
    int err = gx_fsync_path(partial_file, O_RDONLY);
    if (err == 0 && std::rename(partial_file.c_str(), restart_file.c_str()) != 0) err = errno;
    if (err != 0) {
      printf("Error: cannot write %s to disk and rename it to %s: %s\n", partial_file.c_str(), restart_file.c_str(), std::strerror(err));
      fflush(stdout);
      MPI_Abort(pars_->mpcom, 2);
    }
    // make the rename itself durable; the checkpoint is complete either way, so a failure here is only reported
    const size_t slash = restart_file.find_last_of('/');
    const std::string restart_dir = slash == std::string::npos ? "." : restart_file.substr(0, slash == 0 ? 1 : slash);
    if ((err = gx_fsync_path(restart_dir, O_RDONLY | O_DIRECTORY)) != 0) {
      printf("Warning: cannot fsync directory %s after writing %s: %s\n", restart_dir.c_str(), restart_file.c_str(), std::strerror(err));
    }
  }
  MPI_Barrier(pars_->mpcom);
}
