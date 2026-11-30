#pragma once
// rhs_linear of GX 8d3f196b under its own name (rhs_linear_reference_8d3f196b.cu), launched in block `block` on grid
// `grid` with `shared_bytes` of dynamic shared memory; arguments as rhs_linear's. Returns the launch's error, if any.
#if defined(__HIPCC__)
#include "gpu_defs.h"  // cuComplex, cudaError_t, dim3 as HIP names
#else
#include <cuComplex.h>
#include <cuda_runtime.h>
#endif
#include "species.h"

cudaError_t launch_rhs_linear_8d3f196b(dim3 grid, dim3 block, size_t shared_bytes, const cuComplex* g,
                                       const cuComplex* phi, const cuComplex* apar, const cuComplex* bpar,
                                       const cuComplex* upar_bar, const cuComplex* uperp_bar, const cuComplex* t_bar,
                                       const float* kperp2, const float* cv_d, const float* gb_d, const float* bmag,
                                       const float* bgrad, const float* ky, specie sp, specie sp_i, bool has_main_ion,
                                       cuComplex* rhs, bool ei_colls, float rhoc, float g_pvg, float RBzeta, float qsf);
