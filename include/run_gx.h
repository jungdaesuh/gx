#pragma once
#include <iostream>
#include "mpi.h"
#include "parameters.h"
#include "grids.h"
#include "geometry.h"
#include "diagnostics.h"
#include "fields.h"
#include "moments.h"
#include "solver.h"
#include "forcing.h"
#include "timestepper.h"
#include "linear.h"
#include "nonlinear.h"
#include "device_funcs.h"
#include "get_error.h"
#include "exb.h"

// Returns 0; 1 when the run stopped because the distribution function became non-finite; 2 when a timestep refused
// to advance (ExB shear per remap call of a kx cell or more). Outputs are closed and, on 1 or 2, the last restart file
// is kept.
int run_gx(Parameters * parameters, Grids * grids, Geometry * geo);
void printDeviceMemoryUsage(int iproc);
