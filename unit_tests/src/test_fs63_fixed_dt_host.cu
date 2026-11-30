// Host-runnable contract test for FS-63 (SSPx2 and Ketcheson10 honour [Time] fixed_dt = true):
//   1. With fixed_dt = true and dt_in != dt_max != cfl/wmax, both SSPx2 and Ketcheson10 keep get_dt() == dt_in across
//      every step (including when grids.Nspecies == 0 on Ketcheson10), advance *t by n * dt_in, never query
//      Linear::get_max_frequency or Nonlinear::get_max_frequency, and pass dt_in consistently to ExB::flow_shear_shift,
//      Nonlinear::nlps_add (adt * dt_in for SSPx2, dt_in / 6 for Ketcheson10), Linear::rhs, and Forcing::stir.
//   2. With fixed_dt = false, both SSPx2 and Ketcheson10 recompute CFL dt on stage 1 (is == 0) of each step and match
//      their adaptive CFL formulas bit-for-bit.
// SHEAR-TIME (FS-76), the same contract for the ExB flow shear, on all five steppers (ShearClockHost):
//   3. With ExB shear and fixed_dt = false, every step shears by the dt it takes: the flow_shear_shift calls of a step
//      sum to get_dt() after it, bit for bit (RungeKutta4: two calls of dt/2), every call comes after that step's one
//      CFL query, and the sum of the steps' shear equals t; without ExB shear each step queries the CFL once.
//   4. With ExB shear and fixed_dt = true, every call shears by dt_in (RungeKutta4: dt_in/2) and nothing queries the
//      CFL.
//   5. The one-cell shear guard (exb_shear_exceeds_one_cell, applied by the recording ExB as ExB_GK applies it) sees
//      the step's dt: an input dt above the guard's limit with a CFL dt below it runs.
//
// Interposes cudart entry points (-cudart shared), CUDA_VISIBLE_DEVICES=""; HIP builds compile a clean skip stub.
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <set>
#include <stdexcept>
#include <string>
#include <system_error>
#include <vector>
#include "gtest/gtest.h"
#include "parameters.h"
#include "grids.h"
#include "moments.h"
#include "fields.h"
#include "linear.h"
#include "nonlinear.h"
#include "solver.h"
#include "forcing.h"
#include "exb.h"
#include "exb_crossing.h"
#include "timestepper.h"

#if !defined(__HIPCC__) && !defined(__CUDA_ARCH__)

namespace {

struct Runtime {
  std::map<void*, size_t> live_ptrs;
  std::map<cudaStream_t, unsigned int> live_streams;
  std::set<cudaEvent_t> live_events;
  std::set<void*> live_pinned;
  size_t invalid_destroys = 0;
  uintptr_t next_handle = 0x30000;
};

Runtime g_rt;

template <typename Handle>
Handle new_handle()
{
  return reinterpret_cast<Handle>(g_rt.next_handle += 8);
}

class DeckFile {
 public:
  explicit DeckFile(const std::string& body)
  {
    std::string dir_template = (std::filesystem::temp_directory_path() / "gx_test_fs63_host_XXXXXX").string();
    if (mkdtemp(dir_template.data()) == nullptr) {
      throw std::system_error(errno, std::generic_category(), "mkdtemp " + dir_template);
    }
    dir_ = dir_template;
    stem_ = (dir_ / "deck").string();
    std::ofstream deck(stem_ + ".in");
    deck << body;
    deck.close();
    if (deck.fail()) {
      std::filesystem::remove_all(dir_);
      throw std::runtime_error("could not write deck " + stem_ + ".in");
    }
  }
  ~DeckFile() { std::filesystem::remove_all(dir_); }
  char* name() { return stem_.data(); }

 private:
  std::filesystem::path dir_;
  std::string stem_;
};

std::string fmt_double(double v)
{
  char buf[64];
  const int n = std::snprintf(buf, sizeof(buf), "%.17g", v);
  if (n <= 0 || static_cast<size_t>(n) >= sizeof(buf)) {
    throw std::runtime_error("fmt_double snprintf failed");
  }
  std::string s(buf);
  if (std::isfinite(v) && s.find_first_of(".eE") == std::string::npos) {
    s += ".0";
  }
  return s;
}

std::string make_deck_with_dt(const std::string& scheme, bool fixed_dt, bool exb_shear, double dt_in, double dt_max,
                              double cfl)
{
  return "[Dimensions]\n ntheta = 4\n nperiod = 1\n ny = 10\n nx = 10\n nhermite = 4\n nlaguerre = 2\n nspecies = 2\n"
         "[Domain]\n y0 = 10.0\n x0 = 10.0\n boundary = \"linked\"\n"
         "[Physics]\n nonlinear_mode = true\n" +
         std::string(exb_shear ? " g_exb = 0.05\n" : "") +
         "[Time]\n scheme = \"" +
         scheme + "\"\n dt = " + fmt_double(dt_in) + "\n dt_max = " + fmt_double(dt_max) +
         "\n dt_min = 1.0e-7\n cfl = " + fmt_double(cfl) + "\n fixed_dt = " + (fixed_dt ? "true" : "false") +
         "\n[Initialization]\n init_single = false\n init_field = \"density\"\n init_amp = 1.0e-3\n"
         "[Forcing]\n forcing_init = true\n forcing_type = \"Kz\"\n forcing_amp = 0.5\n forcing_index = 1\n"
         "[Geometry]\n geo_option = \"s-alpha\"\n qinp = 1.4\n shat = 0.8\n"
         "[species]\n z = [1.0, -1.0]\n mass = [1.0, 2.7e-4]\n dens = [1.0, 1.0]\n temp = [1.0, 0.8]\n"
         " tprim = [2.5, 1.7]\n fprim = [0.9, 0.6]\n vnewk = [0.0, 0.0]\n type = [\"ion\", \"electron\"]\n"
         "[Boltzmann]\n add_Boltzmann_species = false\n";
}

std::string make_deck(const std::string& scheme, bool fixed_dt, bool exb_shear)
{
  return make_deck_with_dt(scheme, fixed_dt, exb_shear, 0.0078125, 1.0, 0.9);
}

class RecordingLinear : public Linear {
 public:
  double omega0 = 40.0;
  size_t freq_calls = 0;
  std::vector<double> rhs_dts;
  void rhs(MomentsG*, Fields*, MomentsG*, StepArg<double> dt, cudaStream_t) override
  {
    ASSERT_EQ(dt.at, nullptr);
    rhs_dts.push_back(dt.value);
  }
  void get_max_frequency(double* w) override
  {
    freq_calls++;
    w[0] = omega0;
    w[1] = 0.0;
    w[2] = 0.0;
  }
};

class RecordingNonlinear : public Nonlinear {
 public:
  double omega1 = 20.0;
  size_t freq_calls = 0;
  std::vector<float> nlps_add_b_coefs;
  void nlps(MomentsG*, Fields*, MomentsG*, cudaStream_t) override {}
  void nlps_add(MomentsG*, Fields*, MomentsG*, StepArg<rk_arith::Scaled2> c, MomentsG*, MomentsG*, cudaStream_t) override
  {
    ASSERT_EQ(c.at, nullptr);
    EXPECT_FLOAT_EQ(c.value.c1, 1.0f);
    nlps_add_b_coefs.push_back(c.value.c2);
  }
  void get_max_frequency(Fields*, double* w) override
  {
    freq_calls++;
    w[1] = omega1;
  }
};

class NoopSolver : public Solver {
 public:
  void fieldSolve(MomentsG**, Fields*, cudaStream_t) override {}
};

class RecordingForcing : public Forcing {
 public:
  std::vector<double> stir_dts;
  void stir(MomentsG*, double dt) override { stir_dts.push_back(dt); }
};

class RecordingExB : public ExB {
 public:
  std::vector<double> shift_dts;
  size_t g_shifts = 0;
  bool flow_shear_shift(Fields*, double dt) override
  {
    shift_dts.push_back(dt);
    return true;
  }
  void flow_shear_g_shift(MomentsG*) override { g_shifts++; }
};

}  // namespace

extern "C" {

cudaError_t CUDARTAPI cudaGetDevice(int* device)
{
  if (device) *device = 0;
  return cudaSuccess;
}
cudaError_t CUDARTAPI cudaSetDevice(int) { return cudaSuccess; }
cudaError_t CUDARTAPI cudaGetDeviceCount(int* count)
{
  if (count) *count = 1;
  return cudaSuccess;
}
cudaError_t CUDARTAPI cudaGetDeviceProperties(cudaDeviceProp* prop, int)
{
  if (!prop) return cudaErrorInvalidValue;
  *prop = cudaDeviceProp{};
  prop->major = 8;
  prop->minor = 0;
  prop->multiProcessorCount = 108;
  prop->warpSize = 32;
  prop->maxThreadsPerBlock = 1024;
  prop->maxThreadsPerMultiProcessor = 2048;
  prop->maxBlocksPerMultiProcessor = 32;
  prop->maxThreadsDim[0] = 1024;
  prop->maxThreadsDim[1] = 1024;
  prop->maxThreadsDim[2] = 64;
  prop->maxGridSize[0] = 2147483647;
  prop->maxGridSize[1] = 65535;
  prop->maxGridSize[2] = 65535;
  return cudaSuccess;
}
cudaError_t CUDARTAPI cudaDeviceGetAttribute(int* value, cudaDeviceAttr attr, int)
{
  if (!value) return cudaErrorInvalidValue;
  if (attr == cudaDevAttrComputeCapabilityMajor) *value = 8;
  else if (attr == cudaDevAttrComputeCapabilityMinor) *value = 0;
  else if (attr == cudaDevAttrMultiProcessorCount) *value = 108;
  else if (attr == cudaDevAttrMaxThreadsPerBlock) *value = 1024;
  else if (attr == cudaDevAttrWarpSize) *value = 32;
  else if (attr == cudaDevAttrComputeMode || attr == cudaDevAttrIntegrated) *value = 0;
  else *value = 1;
  return cudaSuccess;
}
cudaError_t CUDARTAPI cudaDeviceSynchronize(void) { return cudaSuccess; }
cudaError_t CUDARTAPI cudaStreamSynchronize(cudaStream_t) { return cudaSuccess; }
cudaError_t CUDARTAPI cudaGetLastError(void) { return cudaSuccess; }
cudaError_t CUDARTAPI cudaPeekAtLastError(void) { return cudaSuccess; }
const char* CUDARTAPI cudaGetErrorString(cudaError_t) { return "no error"; }

cudaError_t CUDARTAPI cudaMalloc(void** devPtr, size_t size)
{
  const size_t alloc_bytes = size > 0 ? size : 1;
  void* p = std::calloc(1, alloc_bytes);
  if (!p) return cudaErrorMemoryAllocation;
  *devPtr = p;
  g_rt.live_ptrs[p] = alloc_bytes;
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaFree(void* devPtr)
{
  if (devPtr == nullptr) return cudaSuccess;
  if (g_rt.live_ptrs.erase(devPtr) == 0) {
    g_rt.invalid_destroys++;
    return cudaErrorInvalidDevicePointer;
  }
  std::free(devPtr);
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaMemset(void* devPtr, int value, size_t count)
{
  if (devPtr && count > 0) std::memset(devPtr, value, count);
  return cudaSuccess;
}
cudaError_t CUDARTAPI cudaMemsetAsync(void* devPtr, int value, size_t count, cudaStream_t)
{
  if (devPtr && count > 0) std::memset(devPtr, value, count);
  return cudaSuccess;
}
cudaError_t CUDARTAPI cudaMemcpy(void* dst, const void* src, size_t count, enum cudaMemcpyKind)
{
  if (dst && src && count > 0) std::memcpy(dst, src, count);
  return cudaSuccess;
}
cudaError_t CUDARTAPI cudaMemcpyAsync(void* dst, const void* src, size_t count, enum cudaMemcpyKind, cudaStream_t)
{
  if (dst && src && count > 0) std::memcpy(dst, src, count);
  return cudaSuccess;
}
cudaError_t CUDARTAPI cudaMemcpyToSymbol(const void*, const void*, size_t, size_t, enum cudaMemcpyKind)
{
  return cudaSuccess;
}
cudaError_t CUDARTAPI cudaHostAlloc(void** ptr, size_t size, unsigned int)
{
  void* p = std::calloc(1, size > 0 ? size : 1);
  if (!p) return cudaErrorMemoryAllocation;
  *ptr = p;
  g_rt.live_pinned.insert(p);
  return cudaSuccess;
}
cudaError_t CUDARTAPI cudaMallocHost(void** ptr, size_t size) { return cudaHostAlloc(ptr, size, 0); }
cudaError_t CUDARTAPI cudaFreeHost(void* ptr)
{
  if (ptr == nullptr) return cudaSuccess;
  if (g_rt.live_pinned.erase(ptr) == 0) {
    g_rt.invalid_destroys++;
    return cudaErrorInvalidValue;
  }
  std::free(ptr);
  return cudaSuccess;
}
cudaError_t CUDARTAPI cudaLaunchKernel(const void*, dim3, dim3, void**, size_t, cudaStream_t) { return cudaSuccess; }
cudaError_t CUDARTAPI cudaStreamCreateWithFlags(cudaStream_t* pStream, unsigned int flags)
{
  *pStream = new_handle<cudaStream_t>();
  g_rt.live_streams[*pStream] = flags;
  return cudaSuccess;
}
cudaError_t CUDARTAPI cudaStreamCreate(cudaStream_t* pStream) { return cudaStreamCreateWithFlags(pStream, 0); }
cudaError_t CUDARTAPI cudaStreamDestroy(cudaStream_t stream)
{
  if (g_rt.live_streams.erase(stream) == 0) {
    g_rt.invalid_destroys++;
    return cudaErrorInvalidResourceHandle;
  }
  return cudaSuccess;
}
cudaError_t CUDARTAPI cudaEventCreateWithFlags(cudaEvent_t* event, unsigned int)
{
  *event = new_handle<cudaEvent_t>();
  g_rt.live_events.insert(*event);
  return cudaSuccess;
}
cudaError_t CUDARTAPI cudaEventCreate(cudaEvent_t* event) { return cudaEventCreateWithFlags(event, 0); }
cudaError_t CUDARTAPI cudaEventDestroy(cudaEvent_t event)
{
  if (g_rt.live_events.erase(event) == 0) {
    g_rt.invalid_destroys++;
    return cudaErrorInvalidResourceHandle;
  }
  return cudaSuccess;
}
cudaError_t CUDARTAPI cudaEventRecord(cudaEvent_t, cudaStream_t) { return cudaSuccess; }
cudaError_t CUDARTAPI cudaEventSynchronize(cudaEvent_t) { return cudaSuccess; }
cudaError_t CUDARTAPI cudaStreamWaitEvent(cudaStream_t, cudaEvent_t, unsigned int) { return cudaSuccess; }

}  // extern "C"

namespace {

TEST(FS63FixedDtHost, SSPx2HonoursFixedDtAndPreservesAdaptiveDt)
{
  // 1. fixed_dt = true: dt_in = 0.0078125 != dt_max (1.0) and != cfl/wmax
  {
    DeckFile deck(make_deck("sspx2", /*fixed_dt=*/true, /*exb_shear=*/true));
    Parameters pars(0, 1, MPI_COMM_WORLD);
    pars.parallel_io = false;
    pars.use_NCCL = false;
    pars.get_nml_vars(deck.name());
    ASSERT_TRUE(pars.fixed_dt);
    ASSERT_TRUE(pars.ExBshear);
    const double dt_in = static_cast<double>(pars.dt);
    ASSERT_DOUBLE_EQ(dt_in, 0.0078125);
    ASSERT_DOUBLE_EQ(static_cast<double>(pars.dt_max), 1.0);

    Grids grids(&pars);
    Fields fields(&pars, &grids);
    MomentsG* G[2] = {new MomentsG(&pars, &grids, 0), new MomentsG(&pars, &grids, 1)};

    RecordingLinear linear;
    RecordingNonlinear nonlinear;
    NoopSolver solver;
    RecordingForcing forcing;
    RecordingExB exb;

    SSPx2 sspx2(&linear, &nonlinear, &solver, &pars, &grids, &forcing, &exb, dt_in);
    double t = 0.0;
    const double omegas[3] = {25.0, 80.0, 140.0};
    for (int step = 0; step < 3; ++step) {
      linear.omega0 = omegas[step];
      nonlinear.omega1 = 0.5 * omegas[step];
      ASSERT_TRUE(sspx2.advance(&t, G, &fields));
      EXPECT_DOUBLE_EQ(sspx2.get_dt(), dt_in) << "step=" << step;
      EXPECT_DOUBLE_EQ(t, (step + 1) * dt_in) << "step=" << step;
    }

    EXPECT_EQ(linear.freq_calls, 0u);
    EXPECT_EQ(nonlinear.freq_calls, 0u);
    ASSERT_EQ(exb.shift_dts.size(), 3u);
    for (double d : exb.shift_dts) EXPECT_DOUBLE_EQ(d, dt_in);
    EXPECT_EQ(exb.g_shifts, 6u);
    // 3 steps * 2 EulerSteps * 2 species = 12 rhs & nlps_add calls
    ASSERT_EQ(linear.rhs_dts.size(), 12u);
    for (double d : linear.rhs_dts) EXPECT_DOUBLE_EQ(d, dt_in);
    const float want_adt_dt = static_cast<float>((1.0 / std::sqrt(2.0)) * dt_in);
    ASSERT_EQ(nonlinear.nlps_add_b_coefs.size(), 12u);
    for (float b : nonlinear.nlps_add_b_coefs) EXPECT_FLOAT_EQ(b, want_adt_dt);
    // 3 steps * 2 species = 6 stir calls
    ASSERT_EQ(forcing.stir_dts.size(), 6u);
    for (double d : forcing.stir_dts) EXPECT_DOUBLE_EQ(d, dt_in);

    // Also verify dt_max < dt_in never clamps dt_ when fixed_dt = true
    pars.dt_max = 0.001f;
    SSPx2 sspx2_small_dtmax(&linear, &nonlinear, &solver, &pars, &grids, nullptr, &exb, dt_in);
    double t_small = 0.0;
    ASSERT_TRUE(sspx2_small_dtmax.advance(&t_small, G, &fields));
    EXPECT_DOUBLE_EQ(sspx2_small_dtmax.get_dt(), dt_in);
    EXPECT_DOUBLE_EQ(t_small, dt_in);

    delete G[0];
    delete G[1];
  }

  // 2. fixed_dt = false: adaptive CFL dt = min(max(cfl / wmax, dt_min), dt_max)
  {
    DeckFile deck(make_deck("sspx2", /*fixed_dt=*/false, /*exb_shear=*/false));
    Parameters pars(0, 1, MPI_COMM_WORLD);
    pars.parallel_io = false;
    pars.use_NCCL = false;
    pars.get_nml_vars(deck.name());
    ASSERT_FALSE(pars.fixed_dt);
    Grids grids(&pars);
    Fields fields(&pars, &grids);
    MomentsG* G[2] = {new MomentsG(&pars, &grids, 0), new MomentsG(&pars, &grids, 1)};

    RecordingLinear linear;
    RecordingNonlinear nonlinear;
    NoopSolver solver;
    RecordingForcing forcing;

    SSPx2 sspx2(&linear, &nonlinear, &solver, &pars, &grids, &forcing, nullptr, pars.dt);
    double t = 0.0;
    linear.omega0 = 30.0;
    nonlinear.omega1 = 15.0;
    ASSERT_TRUE(sspx2.advance(&t, G, &fields));
    const double want_dt1 = std::min(std::max(1.0 * static_cast<double>(pars.cfl) / 45.0,
                                              static_cast<double>(pars.dt_min)),
                                     static_cast<double>(pars.dt_max));
    EXPECT_DOUBLE_EQ(sspx2.get_dt(), want_dt1);

    linear.omega0 = 60.0;
    nonlinear.omega1 = 30.0;
    ASSERT_TRUE(sspx2.advance(&t, G, &fields));
    const double want_dt2 = std::min(std::max(1.0 * static_cast<double>(pars.cfl) / 90.0,
                                              static_cast<double>(pars.dt_min)),
                                     static_cast<double>(pars.dt_max));
    EXPECT_DOUBLE_EQ(sspx2.get_dt(), want_dt2);
    EXPECT_DOUBLE_EQ(t, want_dt1 + want_dt2);
    EXPECT_EQ(linear.freq_calls, 2u);
    EXPECT_EQ(nonlinear.freq_calls, 2u);

    delete G[0];
    delete G[1];
  }
  EXPECT_EQ(g_rt.invalid_destroys, 0u);
}

TEST(FS63FixedDtHost, Ketcheson10HonoursFixedDtIncludingDtMaxResetAndPreservesAdaptiveDt)
{
  // 1. fixed_dt = true: dt_in = 0.0078125 != dt_max (1.0) and != cfl/wmax
  {
    DeckFile deck(make_deck("k10", /*fixed_dt=*/true, /*exb_shear=*/true));
    Parameters pars(0, 1, MPI_COMM_WORLD);
    pars.parallel_io = false;
    pars.use_NCCL = false;
    pars.get_nml_vars(deck.name());
    ASSERT_TRUE(pars.fixed_dt);
    ASSERT_TRUE(pars.ExBshear);
    const double dt_in = static_cast<double>(pars.dt);
    ASSERT_DOUBLE_EQ(dt_in, 0.0078125);
    ASSERT_DOUBLE_EQ(static_cast<double>(pars.dt_max), 1.0);

    Grids grids(&pars);
    Fields fields(&pars, &grids);
    MomentsG* G[2] = {new MomentsG(&pars, &grids, 0), new MomentsG(&pars, &grids, 1)};

    RecordingLinear linear;
    RecordingNonlinear nonlinear;
    NoopSolver solver;
    RecordingForcing forcing;
    RecordingExB exb;

    Ketcheson10 k10(&linear, &nonlinear, &solver, &pars, &grids, &forcing, &exb, dt_in);
    double t = 0.0;
    const double omegas[3] = {25.0, 80.0, 140.0};
    for (int step = 0; step < 3; ++step) {
      linear.omega0 = omegas[step];
      nonlinear.omega1 = 0.5 * omegas[step];
      ASSERT_TRUE(k10.advance(&t, G, &fields));
      EXPECT_DOUBLE_EQ(k10.get_dt(), dt_in) << "step=" << step;
      EXPECT_DOUBLE_EQ(t, (step + 1) * dt_in) << "step=" << step;
    }

    EXPECT_EQ(linear.freq_calls, 0u);
    EXPECT_EQ(nonlinear.freq_calls, 0u);
    ASSERT_EQ(exb.shift_dts.size(), 3u);
    for (double d : exb.shift_dts) EXPECT_DOUBLE_EQ(d, dt_in);
    EXPECT_EQ(exb.g_shifts, 6u);
    // 3 steps * (9 EulerSteps + 1 final stage) * 2 species = 60 rhs calls
    ASSERT_EQ(linear.rhs_dts.size(), 60u);
    for (double d : linear.rhs_dts) EXPECT_DOUBLE_EQ(d, dt_in);
    // 3 steps * 9 EulerSteps * 2 species = 54 nlps_add calls with dt_in / 6
    const float want_dt_over_6 = static_cast<float>(dt_in / 6.0);
    ASSERT_EQ(nonlinear.nlps_add_b_coefs.size(), 54u);
    for (float b : nonlinear.nlps_add_b_coefs) EXPECT_FLOAT_EQ(b, want_dt_over_6);
    // 3 steps * 2 species = 6 stir calls
    ASSERT_EQ(forcing.stir_dts.size(), 6u);
    for (double d : forcing.stir_dts) EXPECT_DOUBLE_EQ(d, dt_in);

    // Also verify Nspecies == 0 never resets dt_ = dt_max when fixed_dt = true, nor does dt_max < dt_in clamp dt_
    Grids grids_zero(&pars);
    grids_zero.Nspecies = 0;
    Ketcheson10 k10_zero(&linear, &nonlinear, &solver, &pars, &grids_zero, nullptr, &exb, dt_in);
    double t_zero = 0.0;
    ASSERT_TRUE(k10_zero.advance(&t_zero, nullptr, &fields));
    EXPECT_DOUBLE_EQ(k10_zero.get_dt(), dt_in);
    EXPECT_DOUBLE_EQ(t_zero, dt_in);

    pars.dt_max = 0.001f;
    Ketcheson10 k10_small_dtmax(&linear, &nonlinear, &solver, &pars, &grids, nullptr, &exb, dt_in);
    double t_small = 0.0;
    ASSERT_TRUE(k10_small_dtmax.advance(&t_small, G, &fields));
    EXPECT_DOUBLE_EQ(k10_small_dtmax.get_dt(), dt_in);
    EXPECT_DOUBLE_EQ(t_small, dt_in);

    delete G[0];
    delete G[1];
  }

  // 2. fixed_dt = false: adaptive CFL dt = min(cfl / wmax, dt_max), plus Nspecies == 0 fallback dt_max
  {
    DeckFile deck(make_deck("k10", /*fixed_dt=*/false, /*exb_shear=*/false));
    Parameters pars(0, 1, MPI_COMM_WORLD);
    pars.parallel_io = false;
    pars.use_NCCL = false;
    pars.get_nml_vars(deck.name());
    ASSERT_FALSE(pars.fixed_dt);
    Grids grids(&pars);
    Fields fields(&pars, &grids);
    MomentsG* G[2] = {new MomentsG(&pars, &grids, 0), new MomentsG(&pars, &grids, 1)};

    RecordingLinear linear;
    RecordingNonlinear nonlinear;
    NoopSolver solver;
    RecordingForcing forcing;

    Ketcheson10 k10(&linear, &nonlinear, &solver, &pars, &grids, &forcing, nullptr, pars.dt);
    double t = 0.0;
    linear.omega0 = 30.0;
    nonlinear.omega1 = 15.0;
    ASSERT_TRUE(k10.advance(&t, G, &fields));
    const double want_dt1 = std::min(static_cast<double>(pars.cfl) / 45.0, static_cast<double>(pars.dt_max));
    EXPECT_DOUBLE_EQ(k10.get_dt(), want_dt1);

    linear.omega0 = 60.0;
    nonlinear.omega1 = 30.0;
    ASSERT_TRUE(k10.advance(&t, G, &fields));
    const double want_dt2 = std::min(static_cast<double>(pars.cfl) / 90.0, static_cast<double>(pars.dt_max));
    EXPECT_DOUBLE_EQ(k10.get_dt(), want_dt2);
    EXPECT_DOUBLE_EQ(t, want_dt1 + want_dt2);
    EXPECT_EQ(linear.freq_calls, 2u);
    EXPECT_EQ(nonlinear.freq_calls, 2u);

    Grids grids_zero(&pars);
    grids_zero.Nspecies = 0;
    Ketcheson10 k10_zero(&linear, &nonlinear, &solver, &pars, &grids_zero, nullptr, nullptr, pars.dt);
    double t_zero = 0.0;
    ASSERT_TRUE(k10_zero.advance(&t_zero, nullptr, &fields));
    EXPECT_DOUBLE_EQ(k10_zero.get_dt(), static_cast<double>(pars.dt_max));

    delete G[0];
    delete G[1];
  }
  EXPECT_EQ(g_rt.invalid_destroys, 0u);
}

TEST(FS63FixedDtHost, DeckFormatterPreservesSubSixDecimalDyadicTimestepsThroughParameters)
{
  g_rt = Runtime{};
  for (double want_dt : {0.00390625, 0.0009765625}) {
    // Regression guard for Round 1 test_fs63_fixed_dt.cu:67: std::to_string(0.00390625) truncated to "0.003906".
    ASSERT_NE(std::to_string(want_dt), fmt_double(want_dt));
    for (const char* scheme : {"sspx2", "k10"}) {
      for (double dt_max : {1.0, 0.5}) {
        SCOPED_TRACE(std::string(scheme) + "/dt=" + fmt_double(want_dt) + "/dt_max=" + fmt_double(dt_max));
        DeckFile deck(make_deck_with_dt(scheme, /*fixed_dt=*/true, /*exb_shear=*/false, want_dt, dt_max, /*cfl=*/0.4));
        Parameters pars(0, 1, MPI_COMM_WORLD);
        pars.parallel_io = false;
        pars.use_NCCL = false;
        pars.get_nml_vars(deck.name());
        ASSERT_TRUE(pars.fixed_dt);
        EXPECT_DOUBLE_EQ(static_cast<double>(pars.dt), want_dt);
        EXPECT_DOUBLE_EQ(static_cast<double>(pars.dt_max), dt_max);
        EXPECT_FLOAT_EQ(pars.cfl, 0.4f);

        Grids grids(&pars);
        Fields fields(&pars, &grids);
        MomentsG* G[2] = {new MomentsG(&pars, &grids, 0), new MomentsG(&pars, &grids, 1)};
        RecordingLinear linear;
        RecordingNonlinear nonlinear;
        NoopSolver solver;
        RecordingForcing forcing;
        std::unique_ptr<Timestepper> stepper =
            (std::string(scheme) == "sspx2")
                ? std::unique_ptr<Timestepper>(
                      new SSPx2(&linear, &nonlinear, &solver, &pars, &grids, &forcing, nullptr, pars.dt))
                : std::unique_ptr<Timestepper>(
                      new Ketcheson10(&linear, &nonlinear, &solver, &pars, &grids, &forcing, nullptr, pars.dt));
        double t = 0.0;
        for (int s = 0; s < 4; ++s) {
          ASSERT_TRUE(stepper->advance(&t, G, &fields));
          EXPECT_DOUBLE_EQ(stepper->get_dt(), want_dt) << "step=" << s;
        }
        EXPECT_DOUBLE_EQ(t, 4.0 * want_dt);
        EXPECT_EQ(linear.freq_calls, 0u);
        EXPECT_EQ(nonlinear.freq_calls, 0u);
        delete G[0];
        delete G[1];
      }
    }
  }
  EXPECT_EQ(g_rt.invalid_destroys, 0u);
}

// ---- SHEAR-TIME (FS-76): the shear clock of the five steppers ------------------------------------------------------

// A linear term whose CFL frequency follows a script, one entry per query (the last entry repeats)
class ScriptedLinear : public Linear {
 public:
  explicit ScriptedLinear(std::vector<double> omegas) : omegas_(std::move(omegas)) {}
  size_t freq_calls = 0;
  void rhs(MomentsG*, Fields*, MomentsG*, StepArg<double>, cudaStream_t) override {}
  void get_max_frequency(double* w) override
  {
    w[0] = omegas_[std::min(freq_calls, omegas_.size() - 1)];
    w[1] = 0.0;
    w[2] = 0.0;
    freq_calls++;
  }

 private:
  std::vector<double> omegas_;
};

// Records each flow_shear_shift call: its dt and how many CFL queries came before it. With limit_dt > 0 it refuses a
// call as ExB_GK::flow_shear_shift does (exb_shear_exceeds_one_cell, src/exb.cu): the host Grids of this test hold no
// ky (kInit does not run), so the test passes the deck's ky_max.
class ClockExB : public ExB {
 public:
  ClockExB(const ScriptedLinear* linear, float ky_max, float g_exb, float x0)
      : linear_(linear), ky_max_(ky_max), g_exb_(g_exb), x0_(x0) {}
  struct Call {
    double dt;
    size_t freq_calls_before;
  };
  std::vector<Call> calls;
  size_t refusals = 0;
  bool flow_shear_shift(Fields*, double dt) override
  {
    if (exb_shear_exceeds_one_cell(ky_max_, g_exb_, dt, x0_)) {
      refusals++;
      return false;
    }
    calls.push_back({dt, linear_->freq_calls});
    return true;
  }
  void flow_shear_g_shift(MomentsG*) override {}

 private:
  const ScriptedLinear* linear_;
  float ky_max_, g_exb_, x0_;
};

const char* const kSchemes[] = {"rk3", "rk4", "sspx2", "sspx3", "k10"};

std::unique_ptr<Timestepper> make_stepper(const std::string& scheme, Linear* linear, Nonlinear* nonlinear,
                                          Solver* solver, Parameters* pars, Grids* grids, ExB* exb)
{
  const double dt_in = static_cast<double>(pars->dt);
  if (scheme == "rk3") return std::make_unique<RungeKutta3>(linear, nonlinear, solver, pars, grids, nullptr, exb, dt_in);
  if (scheme == "rk4") return std::make_unique<RungeKutta4>(linear, nonlinear, solver, pars, grids, nullptr, exb, dt_in);
  if (scheme == "sspx2") return std::make_unique<SSPx2>(linear, nonlinear, solver, pars, grids, nullptr, exb, dt_in);
  if (scheme == "sspx3") return std::make_unique<SSPx3>(linear, nonlinear, solver, pars, grids, nullptr, exb, dt_in);
  if (scheme == "k10") return std::make_unique<Ketcheson10>(linear, nonlinear, solver, pars, grids, nullptr, exb, dt_in);
  throw std::runtime_error("unknown scheme " + scheme);
}

// the deck's highest de-aliased ky as Grids computes it (ky_h[(ny - 1)/3] = ((ny - 1)/3)/y0 in float, kInit)
float deck_ky_max(const Parameters& pars) { return static_cast<float>((pars.ny_in - 1) / 3) / pars.y0; }

constexpr int kClockSteps = 5;
// CFL frequencies: each step's dt differs from the step before and from the input dt (0.0078125 = 2^-7)
const std::vector<double> kOmegas = {40.0, 25.0, 80.0, 140.0, 60.0};

TEST(ShearClockHost, EachStepperShearsByTheDtOfItsStep)
{
  g_rt = Runtime{};
  for (const char* scheme : kSchemes) {
    for (bool exb_shear : {true, false}) {
      SCOPED_TRACE(std::string(scheme) + (exb_shear ? "/ExB" : "/no ExB"));
      DeckFile deck(make_deck(scheme, /*fixed_dt=*/false, exb_shear));
      Parameters pars(0, 1, MPI_COMM_WORLD);
      pars.parallel_io = false;
      pars.use_NCCL = false;
      pars.get_nml_vars(deck.name());
      ASSERT_FALSE(pars.fixed_dt);
      ASSERT_EQ(pars.ExBshear, exb_shear);
      Grids grids(&pars);
      Fields fields(&pars, &grids);
      MomentsG* G[2] = {new MomentsG(&pars, &grids, 0), new MomentsG(&pars, &grids, 1)};
      ScriptedLinear linear(kOmegas);
      RecordingNonlinear nonlinear;
      NoopSolver solver;
      ClockExB exb(&linear, deck_ky_max(pars), pars.g_exb, pars.x0);
      std::unique_ptr<Timestepper> stepper =
          make_stepper(scheme, &linear, &nonlinear, &solver, &pars, &grids, exb_shear ? &exb : nullptr);
      double t = 0.0, shear_clock = 0.0, sum_dt = 0.0;
      for (int step = 0; step < kClockSteps; ++step) {
        const size_t first = exb.calls.size();
        ASSERT_TRUE(stepper->advance(&t, G, &fields)) << "step=" << step;
        const double dt = stepper->get_dt();
        sum_dt += dt;
        EXPECT_EQ(linear.freq_calls, static_cast<size_t>(step + 1)) << "one CFL query per step, step=" << step;
        if (!exb_shear) continue;
        const size_t want_calls = std::string(scheme) == "rk4" ? 2u : 1u;
        ASSERT_EQ(exb.calls.size() - first, want_calls) << "step=" << step;
        double step_shear = 0.0;
        for (size_t c = first; c < exb.calls.size(); ++c) {
          step_shear += exb.calls[c].dt;
          EXPECT_EQ(exb.calls[c].freq_calls_before, static_cast<size_t>(step + 1))
              << "the shear call comes after the step's CFL query, step=" << step;
        }
        EXPECT_EQ(step_shear, dt) << "the step's shear is its own dt, step=" << step;
        shear_clock += step_shear;
        EXPECT_EQ(shear_clock, t) << "shear clock against the time variable, step=" << step;
      }
      EXPECT_EQ(t, sum_dt);
      if (exb_shear) {
        EXPECT_EQ(exb.refusals, 0u);
        ASSERT_FALSE(exb.calls.empty());
        EXPECT_NE(exb.calls[0].dt, static_cast<double>(pars.dt)) << "step 1 shears by its CFL dt, not the input dt";
      } else {
        EXPECT_TRUE(exb.calls.empty());
      }
      delete G[0];
      delete G[1];
    }
  }
  EXPECT_EQ(g_rt.invalid_destroys, 0u);
}

TEST(ShearClockHost, FixedDtShearsByTheInputDtWithoutACflQuery)
{
  g_rt = Runtime{};
  for (const char* scheme : kSchemes) {
    SCOPED_TRACE(scheme);
    DeckFile deck(make_deck(scheme, /*fixed_dt=*/true, /*exb_shear=*/true));
    Parameters pars(0, 1, MPI_COMM_WORLD);
    pars.parallel_io = false;
    pars.use_NCCL = false;
    pars.get_nml_vars(deck.name());
    ASSERT_TRUE(pars.fixed_dt);
    ASSERT_TRUE(pars.ExBshear);
    const double dt_in = static_cast<double>(pars.dt);
    Grids grids(&pars);
    Fields fields(&pars, &grids);
    MomentsG* G[2] = {new MomentsG(&pars, &grids, 0), new MomentsG(&pars, &grids, 1)};
    ScriptedLinear linear(kOmegas);
    RecordingNonlinear nonlinear;
    NoopSolver solver;
    ClockExB exb(&linear, deck_ky_max(pars), pars.g_exb, pars.x0);
    std::unique_ptr<Timestepper> stepper = make_stepper(scheme, &linear, &nonlinear, &solver, &pars, &grids, &exb);
    double t = 0.0;
    for (int step = 0; step < kClockSteps; ++step) {
      ASSERT_TRUE(stepper->advance(&t, G, &fields)) << "step=" << step;
      EXPECT_EQ(stepper->get_dt(), dt_in) << "step=" << step;
    }
    const bool rk4 = std::string(scheme) == "rk4";
    ASSERT_EQ(exb.calls.size(), static_cast<size_t>(kClockSteps) * (rk4 ? 2u : 1u));
    for (const ClockExB::Call& c : exb.calls) EXPECT_EQ(c.dt, rk4 ? dt_in * 0.5 : dt_in);
    EXPECT_EQ(linear.freq_calls, 0u);
    EXPECT_EQ(nonlinear.freq_calls, 0u);
    delete G[0];
    delete G[1];
  }
  EXPECT_EQ(g_rt.invalid_destroys, 0u);
}

TEST(ShearClockHost, TheShearGuardSeesTheStepsDtNotTheInputDt)
{
  g_rt = Runtime{};
  for (const char* scheme : kSchemes) {
    SCOPED_TRACE(scheme);
    // the guard's limit for this deck, dt_lim = dkx / (ky_max |g_exb|); an input dt of twice it, a dt_max of half it
    DeckFile probe(make_deck(scheme, /*fixed_dt=*/false, /*exb_shear=*/true));
    Parameters pp(0, 1, MPI_COMM_WORLD);
    pp.parallel_io = false;
    pp.use_NCCL = false;
    pp.get_nml_vars(probe.name());
    const double dt_lim = exb_dkx(pp.x0) / exb_kx_shear_per_call(deck_ky_max(pp), pp.g_exb, 1.0);
    DeckFile deck(make_deck_with_dt(scheme, /*fixed_dt=*/false, /*exb_shear=*/true, 2.0 * dt_lim, 0.5 * dt_lim, 0.9));
    Parameters pars(0, 1, MPI_COMM_WORLD);
    pars.parallel_io = false;
    pars.use_NCCL = false;
    pars.get_nml_vars(deck.name());
    ASSERT_TRUE(exb_shear_exceeds_one_cell(deck_ky_max(pars), pars.g_exb, static_cast<double>(pars.dt), pars.x0));
    Grids grids(&pars);
    Fields fields(&pars, &grids);
    MomentsG* G[2] = {new MomentsG(&pars, &grids, 0), new MomentsG(&pars, &grids, 1)};
    ScriptedLinear linear({1.0e-6});  // CFL dt far above dt_max: every step takes dt_max, below the guard's limit
    RecordingNonlinear nonlinear;
    nonlinear.omega1 = 0.0;
    NoopSolver solver;
    ClockExB exb(&linear, deck_ky_max(pars), pars.g_exb, pars.x0);
    std::unique_ptr<Timestepper> stepper = make_stepper(scheme, &linear, &nonlinear, &solver, &pars, &grids, &exb);
    double t = 0.0;
    for (int step = 0; step < 2; ++step) {
      EXPECT_TRUE(stepper->advance(&t, G, &fields)) << "step=" << step;
      EXPECT_EQ(stepper->get_dt(), static_cast<double>(pars.dt_max)) << "step=" << step;
    }
    EXPECT_EQ(exb.refusals, 0u);
    delete G[0];
    delete G[1];
  }
  EXPECT_EQ(g_rt.invalid_destroys, 0u);
}

}  // namespace

#else  // defined(__HIPCC__) || defined(__CUDA_ARCH__)

TEST(FS63FixedDtHost, SkippedUnderHipBuild)
{
  GTEST_SKIP() << "cudart host interposition test runs on CUDA host builds; GPU test_fs63_fixed_dt covers HIP";
}

#endif

int main(int argc, char** argv)
{
  setenv("CUDA_VISIBLE_DEVICES", "", 1);
  setenv("ROCR_VISIBLE_DEVICES", "", 1);
  ::testing::InitGoogleTest(&argc, argv);
  MPI_Init(&argc, &argv);
  const int rc = RUN_ALL_TESTS();
  MPI_Finalize();
  return rc;
}
