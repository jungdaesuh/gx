#pragma once
#include "device_funcs.h"
#include "fields.h"
#include "moments.h"
#include "geometry.h"

class Solver;

class ExB {
  public:
    virtual ~ExB() {};
    // Advance the shear by dt (kxstar, the geometry built from it and the field solve's factors) and remap the fields;
    // false, with nothing changed, when dt would shear the fastest de-aliased ky by a kx cell or more (the remap moves
    // a mode by one slot per call), after rank 0 reports it.
    virtual bool flow_shear_shift(Fields* f, double dt) = 0;
    virtual void flow_shear_g_shift(MomentsG* G) = 0;
};

class ExB_GK : public ExB {
  public:
    // solver: told after every rewrite of geo's kperp2 (Solver::set_kperp2_factors)
    ExB_GK(Parameters* pars, Grids* grids, Geometry* geo, Solver* solver);
    ~ExB_GK();
    bool flow_shear_shift(Fields* f, double dt);
    void flow_shear_g_shift(MomentsG* G);

  private:
    Geometry       * geo_     ;
    Parameters     * pars_    ;
    Grids          * grids_   ;
    Solver         * solver_  ;
    dim3 dGk, dBk;
    dim3 dimGrid_rows, dimBlock_rows, dimGrid_xyz, dimBlock_xyz, dimBlock_shift;
    size_t smem_shift;
    cuComplex* copy_shift;  // pre-remap copy for kx_shift, allocated only when one kx row exceeds the shared memory of a block
    // remap nlm compact planes of NakyNakxNz in place by the current kxbar_ikx_old/new tables (kx_shift)
    void shift(cuComplex* a, int nlm);
    dim3 shift_grid(int nlm) const;  // kx_shift's grid for nlm moments
};
