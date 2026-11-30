#pragma once
#include "gpu_defs.h"
#include "parameters.h"
#include "grids.h"

class Fields {
  public:
  // Allocates and zeroes device phi, apar, bpar, and allocates uninitialized host mirrors phi_h, apar_h, bpar_h.
  // Allocates zero-initialized device apar_ext and host apar_ext_h iff allocate_apar_ext && needs_apar_ext(pars),
  // populating configured equilibrium modes in apar_ext when !pars->restart; otherwise both remain nullptr, and when
  // !allocate_apar_ext, non-restart random_gaussian runs still advance std::rand() (grids->Nx + 1) * grids->Nyc times.
  Fields(Parameters *pars, Grids *grids, bool allocate_apar_ext = true);
  ~Fields();

  static bool needs_realspace_apar_ext(const Parameters *pars) {
    return pars->harris_sheet || pars->periodic_equilibrium ||
           pars->island_coalesce || pars->gaussian_tube;
  }

  static bool needs_apar_ext(const Parameters *pars) {
    return pars->krehm || needs_realspace_apar_ext(pars) || pars->random_gaussian;
  }
  
  cuComplex * phi    ;
  cuComplex * phi_h  ;
  cuComplex * apar   ;
  cuComplex * apar_h ;
  cuComplex * apar_ext   ;
  cuComplex * apar_ext_h ;
  cuComplex * bpar   ;
  cuComplex * bpar_h ;


  // The copies run on stream 0, ordered with the kernels that produce and consume the fields by the
  // default stream; they never block the host.
  inline void copyPhiFrom(Fields* source) {
    cudaMemcpyAsync(phi, source->phi, size_, cudaMemcpyDeviceToDevice);
  }
  inline void copyAparFrom(Fields* source) {
    cudaMemcpyAsync(apar, source->apar, size_, cudaMemcpyDeviceToDevice);
  }
  inline void copyBparFrom(Fields* source) {
    cudaMemcpyAsync(bpar, source->bpar, size_, cudaMemcpyDeviceToDevice);
  }

  inline void copyFrom( Fields* source ) {
    copyPhiFrom( source );
    if( pars_->fapar > 0.0 )
      copyAparFrom( source );
    if( pars_->fbpar > 0.0 )
      copyBparFrom( source );
  }

private:
  void init_apar_ext();
  void init_random_gaussian(bool populate_apar_ext);
  void accumulate_realspace_apar_ext(const float* realspace_h);

  const size_t size_;
  int N;
  Parameters * pars_  ;
  Grids * grids_ ;
};
