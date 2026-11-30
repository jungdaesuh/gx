#pragma once
// The adaptive time step of RungeKutta3 and RungeKutta4, on the host or on the device bit for bit alike (B6 part 2b,
// gx-notes ab/B6/IMPLEMENTATION.md "B6 part 2b"): the CFL formula and the steppers' stage coefficients as functions
// that both evaluate (rk_arith::ieee), and StepDt, which evaluates them on the device at the start of each step, so
// that a step whose dt adapts can be recorded as a CUDA graph (StepGraph), and hands dt to the host after the step is
// issued.
#include <cstddef>
#include "gpu_defs.h"
#include "get_error.h"
#include "rk_stage_arith.h"
#include "step_arg.h"

// N values of T in device memory, allocated with their owner and freed with it (an owner's member, so that its
// constructor and destructor need no line of their own)
template <class T, int N>
class DeviceArray {
 public:
  DeviceArray() { checkCuda(cudaMalloc(&p_, sizeof(T)*N)); }
  ~DeviceArray() { cudaFree(p_); }
  DeviceArray(const DeviceArray&) = delete;
  DeviceArray& operator=(const DeviceArray&) = delete;
  T* get() const { return p_; }

 private:
  T* p_ = nullptr;
};

// The nonlinear term's CFL frequencies (Nonlinear_GK::get_max_frequency): with the maxima vmax_x of |d/dy| and vmax_y
// of |d/dx| of the fields, omega[0] = max(omega[0], (|kxfac| (kx_max vmax_x)) scale) and omega[1] likewise with ky_max
// and vmax_y, the products in float and the scaling in double as the host computes them
struct CflNonlinear {
  float kxfac_abs, kx_max, ky_max;
  double scale;
};

GX_RK_HD inline void fold_cfl_nonlinear(const CflNonlinear& c, float vmax_x, float vmax_y, double omega[3])
{
  using namespace rk_arith;
  omega[0] = ieee::max(omega[0], ieee::mul(ieee::to_double(ieee::mul(c.kxfac_abs, ieee::mul(c.kx_max, vmax_x))),
                                           c.scale));
  omega[1] = ieee::max(omega[1], ieee::mul(ieee::to_double(ieee::mul(c.kxfac_abs, ieee::mul(c.ky_max, vmax_y))),
                                           c.scale));
}

// The CFL maxima of a nonlinear term left in device memory (Nonlinear::reduce_cfl_maxima): vmax = {vmax_y, vmax_x}, the
// two values get_max_frequency reads back, in that order; vmax == nullptr: no nonlinear term
struct CflMaxima {
  const float* vmax = nullptr;
  CflNonlinear terms{};
};

// RK3's and RK4's dt from the frequencies omega: min(max(cfl_fac cfl / (((0 + omega[0]) + omega[1]) + omega[2]),
// dt_min), dt_max), the operations of the base's RungeKutta3::partial and RungeKutta4::set_timestep in their order,
// with the run's float cfl and dt_min (Parameters) and the stepper's double dt_max
GX_RK_HD inline double cfl_dt(const double omega[3], double cfl_fac, float cfl, float dt_min, double dt_max)
{
  using namespace rk_arith;
  double wmax = 0.;
  for (int i = 0; i < 3; i++) wmax = ieee::add(wmax, omega[i]);
  return ieee::min(ieee::max(ieee::div(ieee::mul(cfl_fac, ieee::to_double(cfl)), wmax), ieee::to_double(dt_min)),
                   dt_max);
}

// The float coefficients of one RungeKutta3 step's stage operations for its dt: the conversions (rk_arith::scaled2)
// of the base's double expressions with adt = 1/3, 2/3 and 3/4 in stages 1-3
struct Rk3Coefs {
  rk_arith::Scaled2 add1, add2, add3;  // {1, adt_s dt}: stage s's NL stage add and its linear add
  rk_arith::Scaled2 rebuild1;          // {1/(adt_1 dt), -1/(adt_1 dt)}: stage 1's derivative, into GRhs1
  rk_arith::Scaled2 fin;               // {1, dt/4}: the final update's GRhs1 term

  GX_RK_HD static Rk3Coefs of(double dt)
  {
    using namespace rk_arith;
    const double c1 = ieee::mul(1./3., dt), c2 = ieee::mul(2./3., dt), c3 = ieee::mul(0.75, dt);
    return Rk3Coefs{scaled2(1., c1), scaled2(1., c2), scaled2(1., c3),
                    scaled2(ieee::div(1., c1), ieee::div(-1., c1)), scaled2(1., ieee::mul(0.25, dt))};
  }
};

// The float coefficients of one RungeKutta4 step's stage operations for its dt, as Rk3Coefs: stages 1 and 2 with
// c = dt/2 (adt = 0.5), stage 3 with c = dt (adt = 1)
struct Rk4Coefs {
  rk_arith::Scaled2 add_half, add_full;          // {1, c}: the stage's NL stage add and its linear add
  rk_arith::Scaled2 rebuild_half, rebuild_full;  // {1/c, -1/c}: the stage derivative
  rk_arith::Scaled2 acc_first;                   // {dt/6, dt/3}: stage 2's accumulation of the final update into GRhs
  rk_arith::Scaled2 acc;                         // {1, dt/3}: stage 3's (and with ExB shear, its separate add)
  rk_arith::Scaled3 final_nl;                    // {1, 1, dt/6}: the final update's 3-term NL add
  rk_arith::Scaled2 final_add;                   // {1, dt/6}: the final update's linear add

  GX_RK_HD static Rk4Coefs of(double dt)
  {
    using namespace rk_arith;
    const double half = ieee::mul(0.5, dt), full = ieee::mul(1., dt);
    const float sixth = ieee::to_float(ieee::div(dt, 6.)), third = ieee::to_float(ieee::div(dt, 3.));
    return Rk4Coefs{scaled2(1., half), scaled2(1., full),
                    scaled2(ieee::div(1., half), ieee::div(-1., half)),
                    scaled2(ieee::div(1., full), ieee::div(-1., full)),
                    Scaled2{sixth, third}, Scaled2{1.f, third}, Scaled3{1.f, 1.f, sixth}, Scaled2{1.f, sixth}};
  }
};

// The adaptive dt of a RungeKutta3 or RungeKutta4 step computed on the device, with the step's coefficients (Coefs:
// Rk3Coefs, Rk4Coefs), so that the step can run as a CUDA graph. issue() enqueues on the step's stream, before the
// stages: step_dt_kernel (one thread: omega = the linear frequencies folded with the nonlinear maxima, cfl_dt,
// Coefs::of) into device memory, which the stage operations read (dt(), coef()); then a copy of dt to pinned host
// memory and a record of an event (a graph node when the stream is capturing: cudaEventRecordExternal). host_dt()
// waits on that event only. Not copyable; one per stepper.
template <class Coefs>
class StepDt {
 public:
  // The scheme's cfl_fac, the run's cfl and dt_min, and the stepper's dt_max (cfl_dt)
  StepDt(double cfl_fac, float cfl, float dt_min, double dt_max);
  ~StepDt();
  StepDt(const StepDt&) = delete;
  StepDt& operator=(const StepDt&) = delete;

  // The step's dt and coefficients on stream, from the linear frequencies (host, Linear::get_max_frequency) and the
  // nonlinear term's maxima (nl.vmax == nullptr: none), which earlier work on stream wrote. The device values are
  // overwritten by the next issue, after this step's readers in stream order.
  void issue(const double omega_linear[3], const CflMaxima& nl, cudaStream_t stream);
  // dt of the last issue, once its copy has arrived: waits for the event recorded after it, not for the step
  double host_dt() const;
  // what step_dt_kernel writes (device memory)
  struct Values {
    double dt;
    Coefs coefs;
  };

  // where the step's work reads dt and its coefficients
  StepArg<double> dt() const;
  template <class T>
  StepArg<T> coef(T Coefs::*field) const
  {
    // the field's offset, taken from a host instance, applied to the device copy: no device address is dereferenced
    const Coefs probe{};
    const std::ptrdiff_t offset =
        reinterpret_cast<const char*>(&(probe.*field)) - reinterpret_cast<const char*>(&probe);
    return StepArg<T>::in_device(
        reinterpret_cast<const T*>(reinterpret_cast<const char*>(device_) + offsetof(Values, coefs) + offset));
  }

 private:
  const double cfl_fac_;
  const float cfl_, dt_min_;
  const double dt_max_;
  Values* device_ = nullptr;     // device
  double* dt_host_ = nullptr;    // pinned host: the copy of device_->dt
  cudaEvent_t ready_ = nullptr;  // recorded after the copy
};

// A step's dt and coefficients as its operations take them (RungeKutta3, RungeKutta4): where step_dt's kernel stored
// them, or without a StepDt (dt on the host) their values for dt, Coefs::of(dt). step_host_dt is the matching host-dt
// SSOT once a step has issued step_dt (waiting on ready_ only) or computed dt on the host.
template <class Coefs>
StepArg<double> step_dt_arg(const StepDt<Coefs>* step_dt, double dt)
{
  return step_dt ? step_dt->dt() : StepArg<double>(dt);
}

template <class Coefs>
double step_host_dt(const StepDt<Coefs>* step_dt, double dt)
{
  return step_dt ? step_dt->host_dt() : dt;
}

template <class Coefs, class T>
StepArg<T> step_coef(const StepDt<Coefs>* step_dt, double dt, T Coefs::*c)
{
  return step_dt ? step_dt->coef(c) : StepArg<T>(Coefs::of(dt).*c);
}

// the Scaled2 coefficients c... of one operation that reads them together, all from the same source
template <class Coefs, class... C>
StepArgSet<rk_arith::Scaled2, sizeof...(C)> step_coefs(const StepDt<Coefs>* step_dt, double dt, C... c)
{
  using Set = StepArgSet<rk_arith::Scaled2, sizeof...(C)>;
  if (step_dt) return Set::in_device({step_dt->coef(c).at...});
  const Coefs k = Coefs::of(dt);
  return Set::values({(k.*c)...});
}
