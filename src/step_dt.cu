#include "step_dt.h"
#include "get_error.h"

// One thread: omega, dt and the step's coefficients (step_dt.h). FP64 by definition (the host's formulas, bit for bit;
// tools/fp64_sass_guard.py allowlist).
template <class Coefs>
__global__ void step_dt_kernel(typename StepDt<Coefs>::Values* out, const float* vmax, CflNonlinear terms, double w0,
                               double w1, double w2, double cfl_fac, float cfl, float dt_min, double dt_max)
{
  double omega[3] = {w0, w1, w2};
  if (vmax) fold_cfl_nonlinear(terms, vmax[1], vmax[0], omega);
  const double dt = cfl_dt(omega, cfl_fac, cfl, dt_min, dt_max);
  out->dt = dt;
  out->coefs = Coefs::of(dt);
}

template <class Coefs>
StepDt<Coefs>::StepDt(double cfl_fac, float cfl, float dt_min, double dt_max)
  : cfl_fac_(cfl_fac), cfl_(cfl), dt_min_(dt_min), dt_max_(dt_max)
{
  checkCuda(cudaMalloc(&device_, sizeof(Values)));
  checkCuda(cudaMallocHost(&dt_host_, sizeof(double)));
  checkCuda(cudaEventCreateWithFlags(&ready_, cudaEventDisableTiming));
}

template <class Coefs>
StepDt<Coefs>::~StepDt()
{
  cudaEventDestroy(ready_);
  cudaFreeHost(dt_host_);
  cudaFree(device_);
}

template <class Coefs>
void StepDt<Coefs>::issue(const double omega_linear[3], const CflMaxima& nl, cudaStream_t stream)
{
  step_dt_kernel<Coefs><<<1, 1, 0, stream>>>(device_, nl.vmax, nl.terms, omega_linear[0], omega_linear[1],
                                             omega_linear[2], cfl_fac_, cfl_, dt_min_, dt_max_);
  checkCuda(cudaMemcpyAsync(dt_host_, &device_->dt, sizeof(double), cudaMemcpyDeviceToHost, stream));
  // in a capture an event record node, which each launch of the graph records (the external flag is refused outside
  // a capture); else an ordinary record
  cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
  checkCuda(cudaStreamIsCapturing(stream, &capture));
  checkCuda(cudaEventRecordWithFlags(ready_, stream, capture == cudaStreamCaptureStatusActive ? cudaEventRecordExternal
                                                                                               : cudaEventRecordDefault));
}

template <class Coefs>
double StepDt<Coefs>::host_dt() const
{
  checkCuda(cudaEventSynchronize(ready_));
  return *dt_host_;
}

template <class Coefs>
StepArg<double> StepDt<Coefs>::dt() const
{
  return StepArg<double>::in_device(reinterpret_cast<const double*>(reinterpret_cast<const char*>(device_) +
                                                                    offsetof(Values, dt)));
}

template class StepDt<Rk3Coefs>;
template class StepDt<Rk4Coefs>;
