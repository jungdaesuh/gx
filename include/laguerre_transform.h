#pragma once
#include <gsl/gsl_math.h>
#include <gsl/gsl_eigen.h>
#include <gsl/gsl_sf_gamma.h>
#include <gsl/gsl_poly.h>
#include <gsl/gsl_blas.h>
#include <gsl/gsl_linalg.h>

#include "gpu_defs.h"
#include "moments.h"
#include "grids.h"

class LaguerreTransform {
 public:
  // Builds and uploads the quadrature tables (toGrid, toSpectral, roots) at construction, synchronized on the default
  // stream so any stream may read them immediately. Creates the cuBLAS handle lazily on the first transformToGrid or
  // transformToSpectral call, bound to `stream`.
  LaguerreTransform(Grids* grids, int batch_size, cudaStream_t stream=0);
  ~LaguerreTransform();
  
  void transformToGrid(float* G_in, float* g_res);
  void transformToSpectral(float* g_in, float* G_res);

  float * get_toGrid() {return toGrid;}
  float * get_toSpectral() {return toSpectral;}
  float * get_roots() {return roots;}
  float get_vmax() {return vmax;}
  float get_vmax_J() {return vmax_J;}
  const int L;
  const int J;

 private:
  Grids * grids_     ; 
  float * toGrid     ;
  float * toSpectral ;
  float * roots      ;
  float vmax;
  float vmax_J;
  void initTransforms(float* toGrid, float* toSpectral, float* roots);
  void ensure_handle();

  cublasHandle_t handle;
  cudaStream_t stream_;
  bool handle_created_;

  // batch_size = number of hermite moments to transform 
  const int batch_size_;
};


