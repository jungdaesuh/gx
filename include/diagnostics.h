#pragma once
#include "device_funcs.h"
#include "parameters.h"
#include "grids.h"
#include "moments.h"
#include "linear.h"
#include "nonlinear.h"
#include "fields.h"
#include "ncdf.h"
#include "grad_parallel.h"
#include "grad_perp.h"
#include "diagnostic_classes.h"
#include "g_old_moments.h"
#include "scratch_arena.h"
#include "spectra_calc.h"
#include <memory>

using namespace std;

struct EigensolverReport;

class Diagnostics {
 public:
  virtual ~Diagnostics() {};
  virtual bool loop(MomentsG** G, Fields* fields, double dt, int counter, double time) = 0 ;
  virtual void write_eigenvalues(MomentsG** G, Fields* fields, const EigensolverReport& report, double time) {}
  virtual void finish(MomentsG** G, Fields* fields, double time) = 0;  
  void restart_write(MomentsG** G, double *time);
  bool restart_write_partial(MomentsG** G, double *time);
  void restart_check_writable();
  bool checkstop();

 protected:
  void restart_write_to(MomentsG** G, double *time, const std::string& raw_target, bool use_exclusive_temp = false);
  Parameters   * pars_         ;
  Grids        * grids_        ;
  char stopfilename_[2000];

};

class Diagnostics_GK : public Diagnostics {
 public:
  // Two-pass ScratchPhase::cfl_write contract (scratch_arena.h): Pass 1 reserves (when write_free_energy) tmpG, tmpf,
  // and (when write_moms) tmpC; Pass 2 slices them from scratch (must outlive Diagnostics_GK), or allocates standalone
  // buffers when scratch == nullptr.
  static void reserve_scratch(const Parameters* pars, const Grids* grids, PhaseCursor& scratch);

  Diagnostics_GK(Parameters *pars, Grids *grids, Geometry *geo, Linear *linear, Nonlinear *nonlinear,
                 PhaseCursor* scratch = nullptr);
  ~Diagnostics_GK();

  bool loop(MomentsG** G, Fields* fields, double dt, int counter, double time) ;
  void write_eigenvalues(MomentsG** G, Fields* fields, const EigensolverReport& report, double time) override;
  void finish(MomentsG** G, Fields* fields, double time);  

private:
 
  float * tmpf;
  cuComplex * tmpC;
  float * tmpG;
  bool scratch_owned_ = false;
  int eig_status_varid_ = -1;
  int eig_conv_varid_ = -1;
  int eig_roundoff_varid_ = -1;
  int eig_prop_conv_varid_ = -1;
  int eig_abs_res_varid_ = -1;
  int eig_rel_res_varid_ = -1;
  int eig_ritz_res_varid_ = -1;
  Geometry     * geo_          ;
  GradPerp     * grad_perp     ; 
  GradParallel * grad_par      ;
  Fields       * fields_old    ;
  std::unique_ptr<GOldMoments> G_old;
  NetCDF       * ncdf_         ;
  NetCDF       * ncdf_big_         ;
  AllSpectraCalcs * allSpectra_;
  Linear * linear_;
  Nonlinear * nonlinear_;

  void get_rh    (Fields* f);

  vector<unique_ptr<SpectraDiagnostic>> spectraDiagnosticList;
  GrowthRateDiagnostic *growthRateDiagnostic;
  vector<unique_ptr<MomentsDiagnostic>> momentsDiagnosticList;
  FieldsDiagnostic *fieldsDiagnostic;
  FieldsXYDiagnostic *fieldsXYDiagnostic;
};

class Diagnostics_KREHM : public Diagnostics {
 public:
  Diagnostics_KREHM(Parameters *pars, Grids *grids, Geometry *geo, Linear *linear, Nonlinear *nonlinear);
  ~Diagnostics_KREHM();

  bool loop(MomentsG** G, Fields* fields, double dt, int counter, double time) ;
  void finish(MomentsG** G, Fields* fields, double time);  

private:
  float * tmpf;
  cuComplex * tmpC;
  float * tmpG;
  Geometry     * geo_          ;
  Fields       * fields_old    ;
  NetCDF       * ncdf_         ;
  NetCDF       * ncdf_big_         ;
  AllSpectraCalcs * allSpectra_;
  Linear * linear_;
  Nonlinear * nonlinear_;

  void get_rh    (Fields* f);

  vector<unique_ptr<SpectraDiagnostic>> spectraDiagnosticList;
  GrowthRateDiagnostic *growthRateDiagnostic;
  vector<unique_ptr<MomentsDiagnostic>> momentsDiagnosticList;
  FieldsDiagnostic *fieldsDiagnostic;
  FieldsXYDiagnostic *fieldsXYDiagnostic;
};
