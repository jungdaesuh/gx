// Test for perf item B6 part 2b (the adaptive dt of RK3/RK4 computed on the device, include/step_dt.h):
//   1. Host: the shared formulas (fold_cfl_nonlinear, cfl_dt, Rk3Coefs::of, Rk4Coefs::of, linear_dt_terms) evaluated on
//      the host are bit for bit the base's expressions, copied below from 4e19cb53 (Nonlinear_GK::get_max_frequency,
//      RungeKutta3::partial, RungeKutta4::set_timestep, the steppers' stage calls with MomentsG's float conversions,
//      Linear_GK::rhs), over adversarial inputs: zeros of both signs, subnormal, normal, huge and infinite values and
//      NaN, at every position, plus random values over the whole exponent range.
//   2. Device: the same functions evaluated in device code (a batch kernel over the same inputs) are bit for bit their
//      host evaluation: -use_fast_math must flush nothing and contract nothing in them (rk_arith::ieee).
//   Both compare every input bit for bit except where an fmax or fmin call meets a case C leaves unspecified (two zeros
//   of opposite sign, two NaNs) or a signaling NaN: in the first two the base's own result depends on GCC's operand
//   order (gx-notes ab/B6P2B/checks/probe/fold_swap.txt); glibc returns NaN for a signaling NaN operand where the
//   device returns the other operand, and GX never makes one (arithmetic, the TOML parse and the C2R/reduction chain
//   give quiet NaNs). A zero or quiet-NaN pair in the CFL fold leaves dt unchanged (wmax starts at +0, +0 + -0 = +0, and
//   a NaN sum gives dt_min whatever its payload), so dt and the coefficients are still compared there; an input with a
//   signaling NaN at an fmax/fmin, or an unspecified pair in the clamp (fmax with dt_min, fmin with dt_max), is left
//   out, and every such clamp pair must come from an invalid input (cfl not positive, dt_min or dt_max not a
//   non-negative number, or a negative or NaN sum of frequencies).
//   3. StepDt::issue (the production step_dt_kernel, its copy and its event) gives the host's dt and coefficients, with
//      the maxima in the slots get_max_frequency reads (vmax[0] the y maximum, vmax[1] the x maximum), with and without
//      a nonlinear term.
//   4. StepDt in a CUDA graph: a captured step whose dt kernel runs after a slow kernel that writes the maxima; each
//      replay's host_dt() is that replay's dt (the event record node is recorded by each launch), never a stale one.
// "Bit for bit": memcmp of the values (NaN payloads included). Part 1 runs without a GPU
// (--gtest_filter='B6StepDtHost.*').
// Run on one GPU: ./test_b6_step_dt
#include <cfloat>
#include <cmath>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>
#include "gtest/gtest.h"
#include "step_dt.h"
#include "linear.h"

namespace {

// HIP never evaluates dt by these formulas on the device (step_parts_capturable is false under __HIPCC__: no StepDt,
// no linear_dt_terms_kernel launch), and hipcc's -ffast-math host pass gives no IEEE semantics to compare bit for bit:
// no ROCm claim is made (rk_stage_arith.h)
#if defined(__HIPCC__)
#define HIP_SKIP() GTEST_SKIP() << "no ROCm bitwise claim: HIP takes the host's dt (step_parts_capturable)"
#else
#define HIP_SKIP() static_cast<void>(0)
#endif

// ---------- the base's expressions (4e19cb53), verbatim apart from names ----------

// Nonlinear_GK::get_max_frequency's last lines (nonlinear.cu:366-368)
void base_fold(double* omega_max, float kxfac, float kx_max, float ky_max, float vmax_x, float vmax_y)
{
  double scale = 0.5;  // normalization scaling factor for C2R FFT
  omega_max[0] = fmax(omega_max[0], fabs(kxfac)*(kx_max*vmax_x)*scale);
  omega_max[1] = fmax(omega_max[1], fabs(kxfac)*(ky_max*vmax_y)*scale);
}

// RungeKutta3::partial (ts_rk3.cu:73-76) and RungeKutta4::set_timestep (ts_rk4.cu:57-60); cfl_fac 1.73 or 2.82,
// dt_max the stepper's const double copy of the float input
double base_dt(const double* omega_max, double cfl_fac, float cfl, float dt_min, double dt_max)
{
  double wmax = 0.;
  for(int i=0; i<3; i++) wmax += omega_max[i];
  double dt_guess = cfl_fac*cfl/wmax;
  return fmin( fmax(dt_guess,dt_min), dt_max);
}

// a launch's conversion of a double argument to a float parameter
float launch_float(double c) { return c; }

// the two float coefficients a stage call passes to its kernel, each converted as the launch converts it (the base's
// MomentsG converted them so; this oracle keeps its own conversion, apart from rk_arith::scaled2's ieee::to_float)
rk_arith::Scaled2 base_scaled2(double c1, double c2) { return rk_arith::Scaled2{launch_float(c1), launch_float(c2)}; }

// RungeKutta3's stage calls (ts_rk3.cu:81, :94, :98, :101) as their kernels receive the coefficients
Rk3Coefs base_rk3(double dt_)
{
  Rk3Coefs k;
  const double adts[3] = {1./3., 2./3., 0.75};
  rk_arith::Scaled2* adds[3] = {&k.add1, &k.add2, &k.add3};
  for (int s = 0; s < 3; s++) {
    const double adt = adts[s];
    *adds[s] = base_scaled2(1., adt*dt_);
    if (s == 0) k.rebuild1 = base_scaled2(1./(adt*dt_), -1./(adt*dt_));
  }
  k.fin = base_scaled2(1., 0.25*dt_);
  return k;
}

// RungeKutta4's (ts_rk4.cu:70, :88, :91, :94, :174, :182)
Rk4Coefs base_rk4(double dt_)
{
  Rk4Coefs k;
  for (double adt : {0.5, 1.}) {
    const double c = adt*dt_;
    (adt == 0.5 ? k.add_half : k.add_full) = base_scaled2(1., c);
    (adt == 0.5 ? k.rebuild_half : k.rebuild_full) = base_scaled2(1./c, -1./c);
  }
  k.acc_first = base_scaled2(dt_/6., dt_/3.);
  k.acc = base_scaled2(1., dt_/3.);
  k.final_nl = rk_arith::Scaled3{launch_float(1.), launch_float(1.), launch_float(dt_/6.)};
  k.final_add = base_scaled2(1., dt_/6.);
  return k;
}

// Linear_GK::rhs (linear.cu:268, :330, :377)
LinearDtTerms base_linear(float damp_ends_amp, float vt, float vtmax, float nu_hyper_lm, double dt)
{
  const float damp_amp = (float) damp_ends_amp/dt;
  return LinearDtTerms{damp_amp, launch_float(vt/vtmax*nu_hyper_lm/dt)};
}

// ---------- inputs ----------

template <class T>
bool same(const T& a, const T& b) { return std::memcmp(&a, &b, sizeof(T)) == 0; }

// Infinities, NaNs and the NaN test by their bits: hipcc compiles this file with -ffast-math, whose
// -ffinite-math-only may fold std::isnan to false and makes the library's infinity and NaN undefined (the HIP build
// compiles these tests and skips them: HIP_SKIP)
template <class T, class U>
T from_bits(U u)
{
  static_assert(sizeof(T) == sizeof(U), "a float type and its integer of the same width");
  T x;
  std::memcpy(&x, &u, sizeof x);
  return x;
}

bool nan_bits(double x)
{
  uint64_t u;
  std::memcpy(&u, &x, sizeof u);
  return (u & 0x7ff0000000000000ull) == 0x7ff0000000000000ull && (u & 0x000fffffffffffffull) != 0;
}

std::vector<float> special_floats()
{
  const float inf = from_bits<float>(0x7f800000u), nan = from_bits<float>(0x7fc00000u);  // +inf, the quiet NaN
  std::vector<float> v = {0.f, -0.f, 1.4e-45f, -1.4e-45f, 1.1754942e-38f, FLT_MIN, -FLT_MIN, 1.f, -1.f, 0.5f, 3.f,
                          1e-20f, 1e20f, FLT_MAX, -FLT_MAX, inf, -inf, nan, -nan, 0.9f, 1.73f, 7.3e-3f};
  return v;
}

std::vector<double> special_doubles()
{
  const double inf = from_bits<double>(0x7ff0000000000000ull), nan = from_bits<double>(0x7ff8000000000000ull);
  return {0., -0., 4.9e-324, -4.9e-324, DBL_MIN, 1e-300, 1.4e-45, 1e-40, 1., -1., 0.5, 3., 100., 2.1e3, 1e30,
          1e300, DBL_MAX, -DBL_MAX, inf, -inf, nan, -nan, 0.01, 2.0e-3};
}

// a float or double of random sign, exponent and mantissa (every bit pattern equally likely: NaN, inf, subnormals)
template <class T, class U>
T random_bits(std::mt19937_64& rng)
{
  const U u = static_cast<U>(rng());
  T x;
  std::memcpy(&x, &u, sizeof(T));
  return x;
}

struct DtInput {
  double omega[3];
  float vmax_x, vmax_y;
  CflNonlinear terms;
  double cfl_fac;
  float cfl, dt_min;
  double dt_max;
  bool nonlinear;
};

std::vector<DtInput> dt_inputs()
{
  std::vector<DtInput> in;
  const std::vector<float> f = special_floats();
  const std::vector<double> d = special_doubles();
  const DtInput typical{{120., 35., 2100.}, 3.7f, 4.1f, {1.f, 2.2f, 1.6f, 0.5}, 1.73, 0.9f, 1e-7f, 0.1, true};
  // every special value at every position of a typical input
  for (double x : d) for (int i = 0; i < 3; i++) { DtInput a = typical; a.omega[i] = x; in.push_back(a); }
  for (float x : f) {
    DtInput a = typical;
    a.vmax_x = x; in.push_back(a); a = typical;
    a.vmax_y = x; in.push_back(a); a = typical;
    a.terms.kxfac_abs = std::fabs(x); in.push_back(a); a = typical;
    a.terms.kx_max = x; in.push_back(a); a = typical;
    a.terms.ky_max = x; in.push_back(a); a = typical;
    a.cfl = x; in.push_back(a); a = typical;
    a.dt_min = x; in.push_back(a);
  }
  for (double x : d) { DtInput a = typical; a.dt_max = x; in.push_back(a); a = typical; a.cfl_fac = x; in.push_back(a); }
  // pairs of specials on the operands of each max and min
  for (double x : d) for (double y : d) {
    DtInput a = typical; a.omega[0] = x; a.omega[1] = y; in.push_back(a);
  }
  for (float x : f) for (float y : f) {
    DtInput a = typical; a.cfl = x; a.dt_min = y; in.push_back(a);
    a = typical; a.vmax_x = x; a.vmax_y = y; a.omega[0] = 0.; a.omega[1] = -0.; in.push_back(a);
    a = typical; a.dt_min = x; a.dt_max = y; in.push_back(a);
  }
  for (float x : f) for (double y : d) {
    DtInput a = typical; a.dt_min = x; a.dt_max = y; in.push_back(a);
    a = typical; a.cfl = x; a.omega[2] = y; in.push_back(a);
  }
  // random bit patterns everywhere, and random typical magnitudes
  std::mt19937_64 rng(20261113);
  for (int n = 0; n < 200000; n++) {
    DtInput a;
    for (double& w : a.omega) w = random_bits<double, uint64_t>(rng);
    a.vmax_x = random_bits<float, uint32_t>(rng);
    a.vmax_y = random_bits<float, uint32_t>(rng);
    a.terms = {std::fabs(random_bits<float, uint32_t>(rng)), random_bits<float, uint32_t>(rng),
               random_bits<float, uint32_t>(rng), 0.5};
    a.cfl_fac = (n & 1) ? 1.73 : 2.82;
    a.cfl = random_bits<float, uint32_t>(rng);
    a.dt_min = random_bits<float, uint32_t>(rng);
    a.dt_max = random_bits<double, uint64_t>(rng);
    a.nonlinear = (n % 3) != 0;
    in.push_back(a);
  }
  std::uniform_real_distribution<double> e(-30., 30.);
  for (int n = 0; n < 200000; n++) {
    DtInput a = typical;
    for (double& w : a.omega) w = std::pow(10., e(rng));
    a.vmax_x = static_cast<float>(std::pow(10., e(rng)));
    a.vmax_y = static_cast<float>(std::pow(10., e(rng)));
    a.dt_max = std::pow(10., e(rng) / 3.);
    a.dt_min = static_cast<float>(a.dt_max * 1e-4);
    in.push_back(a);
  }
  return in;
}

// ---------- the cases C leaves unspecified ----------

bool unspecified(double a, double b)
{
  return (a == 0. && b == 0. && std::signbit(a) != std::signbit(b)) || (nan_bits(a) && nan_bits(b));
}

bool signaling(double x)
{
  uint64_t u;
  std::memcpy(&u, &x, sizeof u);
  return nan_bits(x) && (u & 0x0008000000000000ull) == 0;
}

// Which fmax/fmin calls of an input meet an unspecified case: the fold's two (fold), the clamp's two (clamp), and any
// of the four with a signaling NaN operand (signaling)
struct Ties {
  bool fold, clamp, signaling;
};

Ties ties(const DtInput& a)
{
  Ties t{false, false, false};
  t.signaling = signaling(a.omega[0]) || signaling(a.omega[1]) || signaling(a.dt_min) || signaling(a.dt_max);
  double omega[3] = {a.omega[0], a.omega[1], a.omega[2]};
  if (a.nonlinear) {
    const double x = double(std::fabs(a.terms.kxfac_abs)*(a.terms.kx_max*a.vmax_x))*a.terms.scale;
    const double y = double(std::fabs(a.terms.kxfac_abs)*(a.terms.ky_max*a.vmax_y))*a.terms.scale;
    t.fold = unspecified(omega[0], x) || unspecified(omega[1], y);
    omega[0] = nan_bits(omega[0]) ? x : nan_bits(x) ? omega[0] : std::max(omega[0], x);
    omega[1] = nan_bits(omega[1]) ? y : nan_bits(y) ? omega[1] : std::max(omega[1], y);
  }
  double wmax = 0.;
  for (double w : omega) wmax += w;
  const double guess = a.cfl_fac*a.cfl/wmax;
  const double lo = nan_bits(guess) ? double(a.dt_min) : nan_bits(double(a.dt_min)) ? guess
                    : std::max(guess, double(a.dt_min));
  t.clamp = unspecified(guess, a.dt_min) || unspecified(lo, a.dt_max);
  return t;
}

// The inputs whose clamp may meet an unspecified case: anything but a positive cfl, a non-negative dt_min, a
// non-negative dt_max and a non-negative sum of frequencies (NaN included)
bool invalid(const DtInput& a)
{
  double omega[3] = {a.omega[0], a.omega[1], a.omega[2]};
  if (a.nonlinear) fold_cfl_nonlinear(a.terms, a.vmax_x, a.vmax_y, omega);
  const double wmax = omega[0] + omega[1] + omega[2];
  const auto nonneg = [](double v) { return v >= 0. && !std::signbit(v); };
  return !(a.cfl > 0.f) || !nonneg(a.dt_min) || !nonneg(a.dt_max) || !nonneg(wmax) || !(a.cfl_fac > 0.);
}

// ---------- 1. host: the shared formulas are the base's expressions ----------

struct DtResult {
  double omega[3];
  double dt;
  Rk3Coefs rk3;
  Rk4Coefs rk4;
  LinearDtTerms linear;
};

DtResult host_result(const DtInput& a)
{
  DtResult r;
  for (int i = 0; i < 3; i++) r.omega[i] = a.omega[i];
  if (a.nonlinear) fold_cfl_nonlinear(a.terms, a.vmax_x, a.vmax_y, r.omega);
  r.dt = cfl_dt(r.omega, a.cfl_fac, a.cfl, a.dt_min, a.dt_max);
  r.rk3 = Rk3Coefs::of(r.dt);
  r.rk4 = Rk4Coefs::of(r.dt);
  r.linear = linear_dt_terms(a.cfl, a.vmax_x, r.dt);  // two floats and the dt: the formula's own inputs
  return r;
}

// Counts the inputs left out of a comparison, and checks that each clamp case is an invalid input
struct Excluded {
  size_t fold = 0, clamp = 0, clamp_valid = 0, signaling = 0;
  void add(const Ties& t, const DtInput& a)
  {
    fold += t.fold && !t.clamp && !t.signaling;
    clamp += t.clamp && !t.signaling;
    clamp_valid += t.clamp && !t.signaling && !invalid(a);
    signaling += t.signaling;
  }
  static bool out(const Ties& t) { return t.clamp || t.signaling; }
};

TEST(B6StepDtHost, SharedFormulasAreTheBaseExpressions) {
  HIP_SKIP();
  const std::vector<DtInput> in = dt_inputs();
  size_t fails = 0, compared = 0;
  Excluded ex;
  for (const DtInput& a : in) {
    const Ties t = ties(a);
    ex.add(t, a);
    if (Excluded::out(t)) continue;
    double omega[3] = {a.omega[0], a.omega[1], a.omega[2]};
    if (a.nonlinear) base_fold(omega, a.terms.kxfac_abs, a.terms.kx_max, a.terms.ky_max, a.vmax_x, a.vmax_y);
    const double dt = base_dt(omega, a.cfl_fac, a.cfl, a.dt_min, a.dt_max);
    const DtResult r = host_result(a);
    // linear_dt_terms(damp_ends_amp = cfl, nu = vmax_x): base with vt/vtmax*nu_hyper_lm = vmax_x (vt = vtmax = 1)
    const LinearDtTerms lin = base_linear(a.cfl, 1.f, 1.f, a.vmax_x, r.dt);
    const bool omega_ok = t.fold || (same(omega[0], r.omega[0]) && same(omega[1], r.omega[1]));
    const bool ok = omega_ok && same(dt, r.dt) && same(base_rk3(dt), r.rk3) && same(base_rk4(dt), r.rk4)
                    && same(lin, r.linear);
    compared++;
    if (!ok && fails++ < 10)
      ADD_FAILURE() << "input omega " << a.omega[0] << " " << a.omega[1] << " " << a.omega[2] << " vmax " << a.vmax_x
                    << " " << a.vmax_y << " cfl " << a.cfl << " dt_min " << a.dt_min << " dt_max " << a.dt_max
                    << ": base dt " << dt << ", shared " << r.dt;
  }
  EXPECT_EQ(fails, 0u) << "of " << compared << " inputs compared";
  EXPECT_GT(in.size(), 400000u);
  EXPECT_EQ(ex.clamp_valid, 0u) << "a valid input reached an unspecified fmax/fmin case in the clamp";
  std::printf("B6StepDtHost: %zu inputs, %zu compared bit for bit (dt and coefficients), %zu of them without the fold's "
              "omega (an unspecified case there); left out: %zu with an unspecified case in the clamp (all invalid "
              "inputs), %zu with a signaling NaN at an fmax/fmin\n", in.size(), compared, ex.fold, ex.clamp,
              ex.signaling);
}

// ---------- 2. device: the same functions in device code ----------

__global__ void device_results(const DtInput* in, DtResult* out, size_t n)
{
  const size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x;
  if (i >= n) return;
  const DtInput a = in[i];
  DtResult r;
  for (int j = 0; j < 3; j++) r.omega[j] = a.omega[j];
  if (a.nonlinear) fold_cfl_nonlinear(a.terms, a.vmax_x, a.vmax_y, r.omega);
  r.dt = cfl_dt(r.omega, a.cfl_fac, a.cfl, a.dt_min, a.dt_max);
  r.rk3 = Rk3Coefs::of(r.dt);
  r.rk4 = Rk4Coefs::of(r.dt);
  r.linear = linear_dt_terms(a.cfl, a.vmax_x, r.dt);
  out[i] = r;
}

TEST(B6StepDt, DeviceEvaluationIsTheHostsBitForBit) {
  HIP_SKIP();
  const std::vector<DtInput> in = dt_inputs();
  const size_t n = in.size();
  DtInput* d_in = nullptr;
  DtResult* d_out = nullptr;
  ASSERT_EQ(cudaMalloc(&d_in, sizeof(DtInput) * n), cudaSuccess);
  ASSERT_EQ(cudaMalloc(&d_out, sizeof(DtResult) * n), cudaSuccess);
  ASSERT_EQ(cudaMemcpy(d_in, in.data(), sizeof(DtInput) * n, cudaMemcpyHostToDevice), cudaSuccess);
  device_results<<<static_cast<unsigned int>((n + 255) / 256), 256>>>(d_in, d_out, n);
  ASSERT_EQ(cudaGetLastError(), cudaSuccess);
  std::vector<DtResult> dev(n);
  ASSERT_EQ(cudaMemcpy(dev.data(), d_out, sizeof(DtResult) * n, cudaMemcpyDeviceToHost), cudaSuccess);
  EXPECT_EQ(cudaFree(d_in), cudaSuccess);
  EXPECT_EQ(cudaFree(d_out), cudaSuccess);
  size_t fails = 0, dt_fails = 0, compared = 0;
  Excluded ex;
  for (size_t i = 0; i < n; i++) {
    const Ties t = ties(in[i]);
    ex.add(t, in[i]);
    if (Excluded::out(t)) continue;
    compared++;
    const DtResult h = host_result(in[i]);
    const bool dt_ok = same(h.dt, dev[i].dt)
                       && (t.fold || (same(h.omega[0], dev[i].omega[0]) && same(h.omega[1], dev[i].omega[1])));
    dt_fails += !dt_ok;
    if ((!dt_ok || !same(h.rk3, dev[i].rk3) || !same(h.rk4, dev[i].rk4) || !same(h.linear, dev[i].linear))
        && fails++ < 10)
      ADD_FAILURE() << "input " << i << ": host dt " << h.dt << ", device " << dev[i].dt << " (omega " << in[i].omega[0]
                    << " " << in[i].omega[1] << " " << in[i].omega[2] << ", vmax " << in[i].vmax_x << " "
                    << in[i].vmax_y << ", cfl " << in[i].cfl << ", dt_min " << in[i].dt_min << ", dt_max "
                    << in[i].dt_max << ")";
  }
  EXPECT_EQ(fails, 0u) << "of " << compared << " inputs compared (" << dt_fails << " in dt or omega)";
  EXPECT_EQ(ex.clamp_valid, 0u);
  std::printf("B6StepDt: %zu inputs, %zu compared bit for bit, %zu left out (an unspecified case in the clamp), %zu "
              "(a signaling NaN at an fmax/fmin)\n", n, compared, ex.clamp, ex.signaling);
}

// ---------- 3. StepDt::issue ----------

TEST(B6StepDt, IssueGivesTheHostsDtAndCoefficients) {
  HIP_SKIP();
  float* vmax = nullptr;
  ASSERT_EQ(cudaMalloc(&vmax, 2 * sizeof(float)), cudaSuccess);
  const std::vector<DtInput> in = dt_inputs();
  size_t fails = 0, checked = 0;
  for (size_t i = 0; i < in.size(); i += 97) {  // a sample: one issue, copy and wait each
    const DtInput& a = in[i];
    if (Excluded::out(ties(a))) continue;
    StepDt<Rk3Coefs> rk3(a.cfl_fac, a.cfl, a.dt_min, a.dt_max);
    StepDt<Rk4Coefs> rk4(a.cfl_fac, a.cfl, a.dt_min, a.dt_max);
    const float slots[2] = {a.vmax_y, a.vmax_x};  // get_max_frequency's order: y first
    ASSERT_EQ(cudaMemcpy(vmax, slots, sizeof(slots), cudaMemcpyHostToDevice), cudaSuccess);
    const CflMaxima nl = a.nonlinear ? CflMaxima{vmax, a.terms} : CflMaxima{};
    rk3.issue(a.omega, nl, 0);
    rk4.issue(a.omega, nl, 0);
    const double dt3 = rk3.host_dt(), dt4 = rk4.host_dt();
    Rk3Coefs k3;
    Rk4Coefs k4;
    double d3 = 0., d4 = 0.;
    ASSERT_EQ(cudaMemcpy(&k3, reinterpret_cast<const char*>(rk3.coef(&Rk3Coefs::add1).at) - offsetof(Rk3Coefs, add1),
                         sizeof(k3), cudaMemcpyDeviceToHost), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(&k4, reinterpret_cast<const char*>(rk4.coef(&Rk4Coefs::add_half).at)
                                  - offsetof(Rk4Coefs, add_half), sizeof(k4), cudaMemcpyDeviceToHost), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(&d3, rk3.dt().at, sizeof(double), cudaMemcpyDeviceToHost), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(&d4, rk4.dt().at, sizeof(double), cudaMemcpyDeviceToHost), cudaSuccess);
    const DtResult h = host_result(a);
    const bool ok = same(dt3, h.dt) && same(dt4, h.dt) && same(d3, h.dt) && same(d4, h.dt) && same(k3, h.rk3)
                    && same(k4, h.rk4);
    if (!ok && fails++ < 10)
      ADD_FAILURE() << "input " << i << ": host dt " << h.dt << ", StepDt " << dt3 << " / " << dt4;
    checked++;
  }
  EXPECT_EQ(cudaFree(vmax), cudaSuccess);
  EXPECT_EQ(fails, 0u) << "of " << checked << " issues";
  EXPECT_GT(checked, 3000u);
}

// ---------- 4. StepDt in a graph: each replay's dt ----------

// writes the maxima after spinning for `cycles` clock cycles, so that a host wait that returned early would see the
// previous replay's dt
__global__ void slow_maxima(float* vmax, const float* source, long long cycles)
{
  const long long start = clock64();
  while (clock64() - start < cycles) {}
  vmax[0] = source[0];
  vmax[1] = source[1];
}

TEST(B6StepDt, EachReplayReadsItsOwnDt) {
  HIP_SKIP();
  float *vmax = nullptr, *source = nullptr;
  ASSERT_EQ(cudaMalloc(&vmax, 2 * sizeof(float)), cudaSuccess);
  ASSERT_EQ(cudaMalloc(&source, 2 * sizeof(float)), cudaSuccess);
  const double omega[3] = {10., 5., 20.};
  const CflNonlinear terms{1.f, 2.f, 3.f, 0.5};
  StepDt<Rk3Coefs> step_dt(1.73, 0.9f, 1e-7f, 10.);
  cudaStream_t s = nullptr;
  ASSERT_EQ(cudaStreamCreateWithFlags(&s, cudaStreamDefault), cudaSuccess);
  ASSERT_EQ(cudaStreamBeginCapture(s, cudaStreamCaptureModeGlobal), cudaSuccess);
  slow_maxima<<<1, 1, 0, s>>>(vmax, source, 20000000LL);  // about 10 ms
  step_dt.issue(omega, CflMaxima{vmax, terms}, s);
  cudaGraph_t graph = nullptr;
  ASSERT_EQ(cudaStreamEndCapture(s, &graph), cudaSuccess);
  cudaGraphExec_t exec = nullptr;
  ASSERT_EQ(cudaGraphInstantiateWithFlags(&exec, graph, 0), cudaSuccess);
  for (int replay = 0; replay < 6; replay++) {
    const float slots[2] = {0.5f + replay, 2.f + 3.f * replay};  // {y, x}
    ASSERT_EQ(cudaMemcpy(source, slots, sizeof(slots), cudaMemcpyHostToDevice), cudaSuccess);
    ASSERT_EQ(cudaGraphLaunch(exec, 0), cudaSuccess);
    const double dt = step_dt.host_dt();
    double w[3] = {omega[0], omega[1], omega[2]};
    fold_cfl_nonlinear(terms, slots[1], slots[0], w);
    EXPECT_TRUE(same(dt, cfl_dt(w, 1.73, 0.9f, 1e-7f, 10.))) << "replay " << replay << ": host_dt " << dt;
  }
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  EXPECT_EQ(cudaGraphExecDestroy(exec), cudaSuccess);
  EXPECT_EQ(cudaGraphDestroy(graph), cudaSuccess);
  EXPECT_EQ(cudaStreamDestroy(s), cudaSuccess);
  EXPECT_EQ(cudaFree(vmax), cudaSuccess);
  EXPECT_EQ(cudaFree(source), cudaSuccess);
}

}  // namespace

int main(int argc, char* argv[]) {
  ::testing::InitGoogleTest(&argc, argv);
  return RUN_ALL_TESTS();
}
