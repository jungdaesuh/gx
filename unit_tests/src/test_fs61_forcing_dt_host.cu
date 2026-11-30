// Host-runnable contract test for FS-61 and companions (forcing step dt SSOT, log(0) redraw, Hermite-split moment
// ownership, and unevolved-moment setup refusals):
//   1. KzForcing, HeliInjForcing, genForcing, and KzForcingImpulse scale stochastic amplitudes by the step dt passed to
//      Forcing::stir(G, dt), never pars_->dt, matching the host reference bit-for-bit (0 ULP).
//   2. All five production steppers (RungeKutta3, RungeKutta4, SSPx2, SSPx3, Ketcheson10) pass the step's actual CFL dt
//      to Forcing::stir across adaptive steps and multi-species loops, and step_host_dt (include/step_dt.h) is the single
//      SSOT for host-visible step dt across both host-CFL and B6 StepDt device-dt paths.
//   3. generate_random_numbers redraws rand() == 0 (preventing log(0) = -inf) while consuming zero extra draws when
//      rand() != 0 (including endpoints 1 and RAND_MAX), keeping nonzero-draw streams bit-for-bit identical.
//   4. Under a Hermite split (nprocs_m > 1), non-owning ranks skip both kernel launches and std::rand() draws across all
//      8 stir_field modes and all 4 Forcing classes, while owning ranks (including split m = 0 / m = 2 ownership on ppar)
//      match the unsplit np = 1 launch/amplitude stream bit-for-bit; KzForcingImpulse marks stirring_done on non-owning
//      ranks on step 1 as well.
//   5. All four Forcing constructors accept exact minimum (nlaguerre, nhermite) dimensions (including Hermite-split runs
//      where local Nm < min_nm <= Nm_glob) and refuse unevolved moments loudly with exit(1).
//
// Interposes cudart entry points (-cudart shared) and wraps rand() statically via linker --wrap=rand (no dlopen/dlsym,
// CUDA_VISIBLE_DEVICES=""). CUDA host build; HIP builds compile a clean skip stub.
#include <sys/wait.h>
#include <unistd.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <set>
#include <stdexcept>
#include <string>
#include <system_error>
#include <utility>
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
#include "step_dt.h"
#include "timestepper.h"
#include "device_funcs.h"

void generate_random_numbers(float *random_real, float *random_imag, float forcing_amp_, float dt);

#if !defined(__HIPCC__) && !defined(__CUDA_ARCH__)

namespace {

std::deque<int> g_scripted_rands;
size_t g_rand_calls = 0;

uint32_t float_bits(float x)
{
  uint32_t u = 0;
  std::memcpy(&u, &x, sizeof(u));
  return u;
}

struct StirKernelRecord {
  bool is_kz_mode = false;
  cuComplex force = make_cuComplex(0.f, 0.f);
  cuComplex* moments = nullptr;
  int forcing_index = -1;
  int kx = -1;
  int ky = -1;
  int kz = -1;
  unsigned int grid_x = 0;
};

struct Runtime {
  std::map<void*, size_t> live_ptrs;
  std::map<cudaStream_t, unsigned int> live_streams;
  std::set<cudaEvent_t> live_events;
  std::set<cudaGraph_t> live_graphs;
  std::set<cudaGraphExec_t> live_execs;
  std::set<void*> live_pinned;
  std::set<ncclComm_t> live_comms;
  std::map<cudaStream_t, double*> stream_last_dt_host;
  std::map<cudaEvent_t, double*> event_dt_host;
  size_t invalid_destroys = 0;
  size_t null_stir_targets = 0;
  uintptr_t next_handle = 0x20000;
  cudaStream_t capturing = nullptr;
  std::vector<double> device_dts;
  size_t device_dt_next = 0;
  std::vector<StirKernelRecord> stir_launches;
};

Runtime g_rt;

template <typename Handle>
Handle new_handle()
{
  return reinterpret_cast<Handle>(g_rt.next_handle += 8);
}

bool ptr_within_live_device_alloc(const void* p)
{
  if (p == nullptr) return false;
  const uintptr_t addr = reinterpret_cast<uintptr_t>(p);
  for (const auto& [base, bytes] : g_rt.live_ptrs) {
    const uintptr_t lo = reinterpret_cast<uintptr_t>(base);
    if (addr >= lo && static_cast<size_t>(addr - lo) < bytes) return true;
  }
  return false;
}

template <typename Fn>
void expect_exit_1_with_message(Fn&& fn, const std::string& want_substr, const std::string& context)
{
  std::fflush(nullptr);
  int pipefd[2] = {-1, -1};
  ASSERT_EQ(pipe(pipefd), 0) << context;
  const pid_t pid = fork();
  ASSERT_GE(pid, 0) << context;
  if (pid == 0) {
    close(pipefd[0]);
    dup2(pipefd[1], STDOUT_FILENO);
    dup2(pipefd[1], STDERR_FILENO);
    close(pipefd[1]);
    fn();
    std::fflush(nullptr);
    _exit(0);
  }
  close(pipefd[1]);
  std::string captured;
  char buf[256];
  ssize_t n = 0;
  while ((n = read(pipefd[0], buf, sizeof(buf))) > 0) {
    captured.append(buf, static_cast<size_t>(n));
  }
  close(pipefd[0]);
  int status = 0;
  ASSERT_EQ(waitpid(pid, &status, 0), pid) << context;
  EXPECT_TRUE(WIFEXITED(status)) << context << " did not exit cleanly (output: " << captured << ")";
  if (WIFEXITED(status)) {
    EXPECT_EQ(WEXITSTATUS(status), 1) << context << " expected exit(1), got " << WEXITSTATUS(status)
                                      << " (output: " << captured << ")";
  }
  EXPECT_NE(captured.find(want_substr), std::string::npos)
      << context << " missing substring '" << want_substr << "' in output: " << captured;
}

template <typename Fn>
bool check_no_exit(Fn&& fn, const std::string& context)
{
  std::fflush(nullptr);
  int pipefd[2] = {-1, -1};
  if (pipe(pipefd) != 0) {
    ADD_FAILURE() << context << ": pipe() failed";
    return false;
  }
  const pid_t pid = fork();
  if (pid < 0) {
    close(pipefd[0]);
    close(pipefd[1]);
    ADD_FAILURE() << context << ": fork() failed";
    return false;
  }
  if (pid == 0) {
    close(pipefd[0]);
    dup2(pipefd[1], STDOUT_FILENO);
    dup2(pipefd[1], STDERR_FILENO);
    close(pipefd[1]);
    fn();
    std::fflush(nullptr);
    _exit(0);
  }
  close(pipefd[1]);
  std::string captured;
  char buf[256];
  ssize_t n = 0;
  while ((n = read(pipefd[0], buf, sizeof(buf))) > 0) {
    captured.append(buf, static_cast<size_t>(n));
  }
  close(pipefd[0]);
  int status = 0;
  if (waitpid(pid, &status, 0) != pid || !WIFEXITED(status) || WEXITSTATUS(status) != 0) {
    ADD_FAILURE() << context << " unexpectedly exited (status=" << status << ", output: " << captured << ")";
    return false;
  }
  return true;
}

class DeckFile {
 public:
  explicit DeckFile(const std::string& body)
  {
    std::string dir_template = (std::filesystem::temp_directory_path() / "gx_test_fs61_host_XXXXXX").string();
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

std::string make_deck(int nx, int ny, int nz, int nl, int nm, int nspecies, bool fixed_dt = false,
                      const std::string& forcing_extra = "")
{
  std::string species_block;
  if (nspecies == 1) {
    species_block =
        "[species]\n z = [1.0]\n mass = [1.0]\n dens = [1.0]\n temp = [1.0]\n"
        " tprim = [2.5]\n fprim = [0.9]\n vnewk = [0.0]\n type = [\"ion\"]\n"
        "[Boltzmann]\n add_Boltzmann_species = true\n Boltzmann_type = \"electrons\"\n tau_fac = 1.0\n";
  } else {
    species_block =
        "[species]\n z = [1.0, -1.0]\n mass = [1.0, 2.7e-4]\n dens = [1.0, 1.0]\n temp = [1.0, 0.8]\n"
        " tprim = [2.5, 1.7]\n fprim = [0.9, 0.6]\n vnewk = [0.0, 0.0]\n type = [\"ion\", \"electron\"]\n"
        "[Boltzmann]\n add_Boltzmann_species = false\n";
  }
  return "[Dimensions]\n ntheta = " + std::to_string(nz) +
         "\n nperiod = 1\n ny = " + std::to_string(ny) +
         "\n nx = " + std::to_string(nx) +
         "\n nhermite = " + std::to_string(nm) +
         "\n nlaguerre = " + std::to_string(nl) +
         "\n nspecies = " + std::to_string(nspecies) +
         "\n[Domain]\n y0 = 10.0\n x0 = 10.0\n boundary = \"linked\"\n"
         "[Physics]\n nonlinear_mode = true\n"
         "[Time]\n dt = 0.20\n dt_max = 1.0\n dt_min = 1.0e-7\n cfl = 0.9\n fixed_dt = " +
         (fixed_dt ? "true" : "false") +
         "\n[Initialization]\n init_single = false\n init_field = \"density\"\n init_amp = 1.0e-3\n"
         "[Forcing]\n forcing_init = true\n forcing_amp = 0.75\n pos_forcing_amp = 0.65\n neg_forcing_amp = 0.35\n"
         " forcing_index = 1\n forcing_k2min = 0\n forcing_k2max = 1\n forcing_kz = 1\n" +
         forcing_extra +
         "[Geometry]\n geo_option = \"s-alpha\"\n qinp = 1.4\n shat = 0.8\n" +
         species_block;
}

class MockLinear : public Linear {
 public:
  explicit MockLinear(bool capturable = false) : capturable_(capturable) {}
  double omega0 = 50.0;
  void rhs(MomentsG*, Fields*, MomentsG*, StepArg<double>, cudaStream_t) override {}
  bool rhs_capturable() const override { return capturable_; }
  void get_max_frequency(double* w) override
  {
    w[0] = omega0;
    w[1] = 0.0;
    w[2] = 0.0;
  }

 private:
  bool capturable_;
};

class MockNonlinear : public Nonlinear {
 public:
  explicit MockNonlinear(bool capturable = false, bool cfl_capturable = false)
      : capturable_(capturable), cfl_capturable_(cfl_capturable)
  {
  }
  double omega1 = 30.0;
  float vmax[2] = {0.f, 0.f};
  void nlps(MomentsG*, Fields*, MomentsG*, cudaStream_t) override {}
  void nlps_add(MomentsG*, Fields*, MomentsG*, StepArg<rk_arith::Scaled2>, MomentsG*, MomentsG*, cudaStream_t) override {}
  bool nlps_capturable() const override { return capturable_; }
  void get_max_frequency(Fields*, double* w) override { w[1] = omega1; }
  bool cfl_capturable() const override { return cfl_capturable_; }
  CflMaxima reduce_cfl_maxima(Fields*, cudaStream_t) override
  {
    return CflMaxima{vmax, CflNonlinear{1.f, 1.f, 1.f, 0.5}};
  }

 private:
  bool capturable_;
  bool cfl_capturable_;
};

class MockSolver : public Solver {
 public:
  explicit MockSolver(bool capturable = false) : capturable_(capturable) {}
  void fieldSolve(MomentsG**, Fields*, cudaStream_t) override {}
  bool field_solve_capturable() const override { return capturable_; }

 private:
  bool capturable_;
};

class RecordingForcing : public Forcing {
 public:
  explicit RecordingForcing(Forcing* inner = nullptr) : inner_(inner) {}
  std::vector<std::pair<MomentsG*, double>> calls;
  void stir(MomentsG* G, double dt) override
  {
    calls.emplace_back(G, dt);
    if (inner_ != nullptr) inner_->stir(G, dt);
  }

 private:
  Forcing* inner_;
};

std::pair<float, float> ref_box_muller(float forcing_amp, double dt)
{
  int raw_amp = rand();
  while (raw_amp == 0) {
    raw_amp = rand();
  }
  const float ran_amp = static_cast<float>(raw_amp) / (static_cast<float>(RAND_MAX) + 1.0);
  const float dt_f = static_cast<float>(dt);
  const float amp = std::sqrt(std::abs(forcing_amp * dt_f * std::log(ran_amp)));
  const float phase = M_PI * (2.0 * static_cast<float>(rand()) / (static_cast<float>(RAND_MAX) + 1.0) - 1.0);
  return {amp * std::cos(phase), amp * std::sin(phase)};
}

std::pair<float, float> ref_heli_draws(int k2max, float pos_amp, float neg_amp, double dt, int* kx_out, int* ky_out)
{
  *kx_out = rand() % (k2max + 1);
  *ky_out = rand() % (k2max + 1);
  const float phase = M_PI * (2.0 * static_cast<float>(rand()) / (static_cast<float>(RAND_MAX) + 1.0) - 1.0);
  const float ran_amp = (phase <= M_PI / 2.0 && phase >= -M_PI / 2.0) ? pos_amp : neg_amp;
  const float dt_f = static_cast<float>(dt);
  const float amp = std::sqrt(std::abs(ran_amp * dt_f));
  return {amp * std::cos(phase), amp * std::sin(phase)};
}

}  // namespace

extern "C" {

int __real_rand(void);

int __wrap_rand(void)
{
  g_rand_calls++;
  if (!g_scripted_rands.empty()) {
    const int v = g_scripted_rands.front();
    g_scripted_rands.pop_front();
    return v;
  }
  return __real_rand();
}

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

cudaError_t CUDARTAPI cudaMemcpyAsync(void* dst, const void* src, size_t count, enum cudaMemcpyKind kind, cudaStream_t stream)
{
  if (dst && src && count > 0 && g_rt.capturing == nullptr) std::memcpy(dst, src, count);
  if (kind == cudaMemcpyDeviceToHost && count == sizeof(double) && g_rt.live_pinned.count(dst) > 0) {
    g_rt.stream_last_dt_host[stream] = static_cast<double*>(dst);
  }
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
  for (auto it = g_rt.stream_last_dt_host.begin(); it != g_rt.stream_last_dt_host.end();) {
    if (it->second == ptr) it = g_rt.stream_last_dt_host.erase(it);
    else ++it;
  }
  for (auto it = g_rt.event_dt_host.begin(); it != g_rt.event_dt_host.end();) {
    if (it->second == ptr) it = g_rt.event_dt_host.erase(it);
    else ++it;
  }
  std::free(ptr);
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaLaunchKernel(const void* func, dim3 gridDim, dim3, void** args, size_t, cudaStream_t)
{
  const void* stir_fn = reinterpret_cast<const void*>(&stirring_kernel);
  const void* kz_stir_fn = reinterpret_cast<const void*>(&kz_stirring_kernel);
  if (func == stir_fn) {
    StirKernelRecord rec{};
    rec.is_kz_mode = false;
    rec.force = *static_cast<const cuComplex*>(args[0]);
    rec.moments = *static_cast<cuComplex* const*>(args[1]);
    rec.forcing_index = *static_cast<const int*>(args[2]);
    rec.grid_x = gridDim.x;
    if (!ptr_within_live_device_alloc(rec.moments)) g_rt.null_stir_targets++;
    g_rt.stir_launches.push_back(rec);
  } else if (func == kz_stir_fn) {
    StirKernelRecord rec{};
    rec.is_kz_mode = true;
    rec.force = *static_cast<const cuComplex*>(args[0]);
    rec.moments = *static_cast<cuComplex* const*>(args[1]);
    rec.kx = *static_cast<const int*>(args[2]);
    rec.ky = *static_cast<const int*>(args[3]);
    rec.kz = *static_cast<const int*>(args[4]);
    rec.grid_x = gridDim.x;
    if (!ptr_within_live_device_alloc(rec.moments)) g_rt.null_stir_targets++;
    g_rt.stir_launches.push_back(rec);
  }
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaStreamCreateWithFlags(cudaStream_t* pStream, unsigned int flags)
{
  *pStream = new_handle<cudaStream_t>();
  g_rt.live_streams[*pStream] = flags;
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaStreamDestroy(cudaStream_t stream)
{
  if (g_rt.live_streams.erase(stream) == 0) {
    g_rt.invalid_destroys++;
    return cudaErrorInvalidResourceHandle;
  }
  g_rt.stream_last_dt_host.erase(stream);
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaStreamIsCapturing(cudaStream_t stream, enum cudaStreamCaptureStatus* status)
{
  *status = (g_rt.capturing != nullptr && stream == g_rt.capturing) ? cudaStreamCaptureStatusActive
                                                                     : cudaStreamCaptureStatusNone;
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaEventCreateWithFlags(cudaEvent_t* event, unsigned int)
{
  *event = new_handle<cudaEvent_t>();
  g_rt.live_events.insert(*event);
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaEventDestroy(cudaEvent_t event)
{
  if (g_rt.live_events.erase(event) == 0) {
    g_rt.invalid_destroys++;
    return cudaErrorInvalidResourceHandle;
  }
  g_rt.event_dt_host.erase(event);
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaEventRecordWithFlags(cudaEvent_t event, cudaStream_t stream, unsigned int flags)
{
  if ((flags & cudaEventRecordExternal) && g_rt.capturing == nullptr) return cudaErrorIllegalState;
  if (g_rt.live_events.count(event) == 0) return cudaErrorInvalidResourceHandle;
  const auto it = g_rt.stream_last_dt_host.find(stream);
  if (it != g_rt.stream_last_dt_host.end()) {
    g_rt.event_dt_host[event] = it->second;
  }
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaEventSynchronize(cudaEvent_t event)
{
  if (g_rt.live_events.count(event) == 0 || g_rt.capturing != nullptr) return cudaErrorIllegalState;
  const auto it = g_rt.event_dt_host.find(event);
  if (it != g_rt.event_dt_host.end() && g_rt.device_dt_next < g_rt.device_dts.size()) {
    *(it->second) = g_rt.device_dts[g_rt.device_dt_next++];
  }
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaStreamBeginCapture(cudaStream_t stream, enum cudaStreamCaptureMode)
{
  if (g_rt.capturing != nullptr || g_rt.live_streams.count(stream) == 0) return cudaErrorIllegalState;
  g_rt.capturing = stream;
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaStreamEndCapture(cudaStream_t stream, cudaGraph_t* pGraph)
{
  if (g_rt.capturing != stream) return cudaErrorStreamCaptureUnmatched;
  g_rt.capturing = nullptr;
  *pGraph = new_handle<cudaGraph_t>();
  g_rt.live_graphs.insert(*pGraph);
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaGraphInstantiateWithFlags(cudaGraphExec_t* pGraphExec, cudaGraph_t graph, unsigned long long)
{
  if (g_rt.live_graphs.count(graph) == 0) return cudaErrorInvalidValue;
  *pGraphExec = new_handle<cudaGraphExec_t>();
  g_rt.live_execs.insert(*pGraphExec);
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaGraphDestroy(cudaGraph_t graph)
{
  if (g_rt.live_graphs.erase(graph) == 0) {
    g_rt.invalid_destroys++;
    return cudaErrorInvalidValue;
  }
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaGraphExecDestroy(cudaGraphExec_t exec)
{
  if (g_rt.live_execs.erase(exec) == 0) {
    g_rt.invalid_destroys++;
    return cudaErrorInvalidValue;
  }
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaStreamCreate(cudaStream_t* pStream) { return cudaStreamCreateWithFlags(pStream, 0); }
cudaError_t CUDARTAPI cudaEventCreate(cudaEvent_t* event) { return cudaEventCreateWithFlags(event, 0); }
cudaError_t CUDARTAPI cudaEventRecord(cudaEvent_t event, cudaStream_t stream)
{
  return cudaEventRecordWithFlags(event, stream, 0);
}
cudaError_t CUDARTAPI cudaStreamWaitEvent(cudaStream_t, cudaEvent_t event, unsigned int)
{
  if (g_rt.live_events.count(event) == 0) return cudaErrorInvalidResourceHandle;
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaGraphLaunch(cudaGraphExec_t exec, cudaStream_t)
{
  if (g_rt.live_execs.count(exec) == 0) return cudaErrorInvalidValue;
  return cudaSuccess;
}

ncclResult_t ncclGetUniqueId(ncclUniqueId* uniqueId)
{
  if (uniqueId) *uniqueId = ncclUniqueId{};
  return ncclSuccess;
}

ncclResult_t ncclCommInitRank(ncclComm_t* comm, int, ncclUniqueId, int)
{
  *comm = new_handle<ncclComm_t>();
  g_rt.live_comms.insert(*comm);
  return ncclSuccess;
}

#ifdef NCCL_CONFIG_INITIALIZER
ncclResult_t ncclCommInitRankConfig(ncclComm_t* comm, int nranks, ncclUniqueId commId, int rank, ncclConfig_t*)
{
  return ncclCommInitRank(comm, nranks, commId, rank);
}
#endif

#ifdef NCCL_SPLIT_NOCOLOR
ncclResult_t ncclCommSplit(ncclComm_t, int color, int, ncclComm_t* newcomm, ncclConfig_t*)
{
  if (color == NCCL_SPLIT_NOCOLOR) {
    *newcomm = nullptr;
    return ncclSuccess;
  }
  *newcomm = new_handle<ncclComm_t>();
  g_rt.live_comms.insert(*newcomm);
  return ncclSuccess;
}
#endif

ncclResult_t ncclCommDestroy(ncclComm_t comm)
{
  if (comm != nullptr && g_rt.live_comms.erase(comm) == 0) {
    g_rt.invalid_destroys++;
    return ncclInvalidArgument;
  }
  return ncclSuccess;
}

const char* ncclGetErrorString(ncclResult_t) { return "ncclSuccess"; }
ncclResult_t ncclGroupStart() { return ncclSuccess; }
ncclResult_t ncclGroupEnd() { return ncclSuccess; }
ncclResult_t ncclSend(const void*, size_t, ncclDataType_t, int, ncclComm_t, cudaStream_t) { return ncclSuccess; }
ncclResult_t ncclRecv(void*, size_t, ncclDataType_t, int, ncclComm_t, cudaStream_t) { return ncclSuccess; }
ncclResult_t ncclAllReduce(const void*, void*, size_t, ncclDataType_t, ncclRedOp_t, ncclComm_t, cudaStream_t)
{
  return ncclSuccess;
}
ncclResult_t ncclBroadcast(const void*, void*, size_t, ncclDataType_t, int, ncclComm_t, cudaStream_t)
{
  return ncclSuccess;
}

}  // extern "C"

namespace {

TEST(FS61ForcingHost, AllFourForcingClassesUsePassedStepDtNotParsDt)
{
  DeckFile deck(make_deck(10, 10, 4, 2, 4, 1));
  Parameters pars(0, 1, MPI_COMM_WORLD);
  pars.parallel_io = false;
  pars.use_NCCL = false;
  pars.get_nml_vars(deck.name());
  ASSERT_FLOAT_EQ(pars.dt, 0.20f);
  Grids grids(&pars);
  MomentsG g(&pars, &grids, 0);

  const double dt_step_1 = 0.01375;
  const double dt_step_2 = 0.00425;
  constexpr unsigned int kSeed = 20261115u;

  // 1. KzForcing (real-only: rf.y == 0)
  {
    g_scripted_rands.clear();
    g_rt.stir_launches.clear();
    std::srand(kSeed);
    KzForcing kz(&pars, &grids);
    kz.stir(&g, dt_step_1);
    kz.stir(&g, dt_step_2);
    ASSERT_EQ(g_rt.stir_launches.size(), 2u);

    std::srand(kSeed);
    const auto [want1_re, want1_im_unused] = ref_box_muller(pars.forcing_amp, dt_step_1);
    const auto [want2_re, want2_im_unused] = ref_box_muller(pars.forcing_amp, dt_step_2);
    (void)want1_im_unused;
    (void)want2_im_unused;

    std::srand(kSeed);
    const auto [bug1_re, bug1_im_unused] = ref_box_muller(pars.forcing_amp, pars.dt);
    (void)bug1_im_unused;

    EXPECT_EQ(float_bits(g_rt.stir_launches[0].force.x), float_bits(want1_re));
    EXPECT_EQ(float_bits(g_rt.stir_launches[0].force.y), float_bits(0.0f));
    EXPECT_NE(float_bits(g_rt.stir_launches[0].force.x), float_bits(bug1_re));
    EXPECT_EQ(float_bits(g_rt.stir_launches[1].force.x), float_bits(want2_re));
    EXPECT_EQ(float_bits(g_rt.stir_launches[1].force.y), float_bits(0.0f));
    EXPECT_EQ(g_rt.stir_launches[0].moments, g.dens_ptr);
  }

  // 2. genForcing (complex rf)
  {
    g_rt.stir_launches.clear();
    std::srand(kSeed);
    genForcing gen(&pars, &grids);
    gen.stir(&g, dt_step_1);
    gen.stir(&g, dt_step_2);
    ASSERT_EQ(g_rt.stir_launches.size(), 2u);

    std::srand(kSeed);
    const auto [want1_re, want1_im] = ref_box_muller(pars.forcing_amp, dt_step_1);
    const auto [want2_re, want2_im] = ref_box_muller(pars.forcing_amp, dt_step_2);

    std::srand(kSeed);
    const auto [bug1_re, bug1_im] = ref_box_muller(pars.forcing_amp, pars.dt);

    EXPECT_EQ(float_bits(g_rt.stir_launches[0].force.x), float_bits(want1_re));
    EXPECT_EQ(float_bits(g_rt.stir_launches[0].force.y), float_bits(want1_im));
    EXPECT_TRUE(float_bits(g_rt.stir_launches[0].force.x) != float_bits(bug1_re) ||
                float_bits(g_rt.stir_launches[0].force.y) != float_bits(bug1_im));
    EXPECT_EQ(float_bits(g_rt.stir_launches[1].force.x), float_bits(want2_re));
    EXPECT_EQ(float_bits(g_rt.stir_launches[1].force.y), float_bits(want2_im));
  }

  // 3. HeliInjForcing
  {
    g_rt.stir_launches.clear();
    std::srand(kSeed);
    HeliInjForcing heli(&pars, &grids);
    heli.stir(&g, dt_step_1);
    heli.stir(&g, dt_step_2);
    ASSERT_EQ(g_rt.stir_launches.size(), 2u);

    std::srand(kSeed);
    int kx1 = -1, ky1 = -1, kx2 = -1, ky2 = -1;
    const auto [want1_re, want1_im] =
        ref_heli_draws(pars.forcing_k2max, pars.pos_forcing_amp, pars.neg_forcing_amp, dt_step_1, &kx1, &ky1);
    const auto [want2_re, want2_im] =
        ref_heli_draws(pars.forcing_k2max, pars.pos_forcing_amp, pars.neg_forcing_amp, dt_step_2, &kx2, &ky2);

    std::srand(kSeed);
    int bkx = -1, bky = -1;
    const auto [bug1_re, bug1_im] =
        ref_heli_draws(pars.forcing_k2max, pars.pos_forcing_amp, pars.neg_forcing_amp, pars.dt, &bkx, &bky);

    EXPECT_TRUE(g_rt.stir_launches[0].is_kz_mode);
    EXPECT_EQ(g_rt.stir_launches[0].kx, kx1);
    EXPECT_EQ(g_rt.stir_launches[0].ky, ky1);
    EXPECT_EQ(g_rt.stir_launches[0].kz, pars.forcing_kz);
    EXPECT_EQ(g_rt.stir_launches[0].grid_x, static_cast<unsigned int>(grids.Nz));
    EXPECT_EQ(float_bits(g_rt.stir_launches[0].force.x), float_bits(want1_re));
    EXPECT_EQ(float_bits(g_rt.stir_launches[0].force.y), float_bits(want1_im));
    EXPECT_TRUE(float_bits(g_rt.stir_launches[0].force.x) != float_bits(bug1_re) ||
                float_bits(g_rt.stir_launches[0].force.y) != float_bits(bug1_im));
    EXPECT_EQ(g_rt.stir_launches[1].kx, kx2);
    EXPECT_EQ(g_rt.stir_launches[1].ky, ky2);
    EXPECT_EQ(float_bits(g_rt.stir_launches[1].force.x), float_bits(want2_re));
    EXPECT_EQ(float_bits(g_rt.stir_launches[1].force.y), float_bits(want2_im));
  }

  // 4. KzForcingImpulse (stirs step 1 with dt_step_1, no-op on step 2 with 0 extra RNG draws)
  {
    g_rt.stir_launches.clear();
    std::srand(kSeed);
    KzForcingImpulse kzi(&pars, &grids);
    g_rand_calls = 0;
    kzi.stir(&g, dt_step_1);
    ASSERT_EQ(g_rt.stir_launches.size(), 1u);
    EXPECT_EQ(g_rand_calls, 2u);
    kzi.stir(&g, dt_step_2);
    EXPECT_EQ(g_rt.stir_launches.size(), 1u);
    EXPECT_EQ(g_rand_calls, 2u);

    std::srand(kSeed);
    const auto [want1_re, want1_im] = ref_box_muller(pars.forcing_amp, dt_step_1);
    std::srand(kSeed);
    const auto [bug1_re, bug1_im] = ref_box_muller(pars.forcing_amp, pars.dt);
    EXPECT_EQ(float_bits(g_rt.stir_launches[0].force.x), float_bits(want1_re));
    EXPECT_EQ(float_bits(g_rt.stir_launches[0].force.y), float_bits(want1_im));
    EXPECT_TRUE(float_bits(g_rt.stir_launches[0].force.x) != float_bits(bug1_re) ||
                float_bits(g_rt.stir_launches[0].force.y) != float_bits(bug1_im));
  }

  EXPECT_EQ(g_rt.null_stir_targets, 0u);
  EXPECT_EQ(g_rt.invalid_destroys, 0u);
}

TEST(FS61ForcingHost, AllFiveSteppersDeliverAdaptiveStepDtAndStepHostDtSSOT)
{
  DeckFile deck(make_deck(10, 10, 4, 2, 4, 2, /*fixed_dt=*/false));
  Parameters pars(0, 1, MPI_COMM_WORLD);
  pars.parallel_io = false;
  pars.use_NCCL = false;
  pars.get_nml_vars(deck.name());
  ASSERT_EQ(pars.nspec_in, 2);
  ASSERT_FALSE(pars.fixed_dt);
  Grids grids(&pars);
  Fields fields(&pars, &grids);
  MomentsG* G[2] = {new MomentsG(&pars, &grids, 0), new MomentsG(&pars, &grids, 1)};

  auto check_stepper = [&](const char* label, auto make_stepper) {
    SCOPED_TRACE(label);
    MockLinear linear(false);
    MockNonlinear nonlinear(false, false);
    MockSolver solver(false);

    constexpr unsigned int kSeed = 9001u;
    std::srand(kSeed);
    KzForcing kz(&pars, &grids);
    RecordingForcing rec(&kz);
    g_rt.stir_launches.clear();

    std::unique_ptr<Timestepper> ts(make_stepper(&linear, &nonlinear, &solver, &rec));

    linear.omega0 = 50.0;
    nonlinear.omega1 = 30.0;
    double t = 0.0;
    ASSERT_TRUE(ts->advance(&t, G, &fields));
    const double dt1 = ts->get_dt();
    EXPECT_NE(dt1, static_cast<double>(pars.dt));
    EXPECT_DOUBLE_EQ(t, dt1);

    linear.omega0 = 95.0;
    nonlinear.omega1 = 55.0;
    ASSERT_TRUE(ts->advance(&t, G, &fields));
    const double dt2 = ts->get_dt();
    EXPECT_NE(dt2, dt1);
    EXPECT_NE(dt2, static_cast<double>(pars.dt));
    EXPECT_DOUBLE_EQ(t, dt1 + dt2);

    ASSERT_EQ(rec.calls.size(), 4u);
    EXPECT_EQ(rec.calls[0], std::make_pair(G[0], dt1));
    EXPECT_EQ(rec.calls[1], std::make_pair(G[1], dt1));
    EXPECT_EQ(rec.calls[2], std::make_pair(G[0], dt2));
    EXPECT_EQ(rec.calls[3], std::make_pair(G[1], dt2));

    ASSERT_EQ(g_rt.stir_launches.size(), 4u);
    std::srand(kSeed);
    const auto [s0_re, s0_im] = ref_box_muller(pars.forcing_amp, dt1);
    const auto [s1_re, s1_im] = ref_box_muller(pars.forcing_amp, dt1);
    const auto [s2_re, s2_im] = ref_box_muller(pars.forcing_amp, dt2);
    const auto [s3_re, s3_im] = ref_box_muller(pars.forcing_amp, dt2);
    (void)s0_im;
    (void)s1_im;
    (void)s2_im;
    (void)s3_im;
    EXPECT_EQ(float_bits(g_rt.stir_launches[0].force.x), float_bits(s0_re));
    EXPECT_EQ(float_bits(g_rt.stir_launches[1].force.x), float_bits(s1_re));
    EXPECT_EQ(float_bits(g_rt.stir_launches[2].force.x), float_bits(s2_re));
    EXPECT_EQ(float_bits(g_rt.stir_launches[3].force.x), float_bits(s3_re));
  };

  check_stepper("rk3", [&](Linear* l, Nonlinear* nl, Solver* s, Forcing* f) {
    return new RungeKutta3(l, nl, s, &pars, &grids, f, nullptr, pars.dt);
  });
  check_stepper("rk4", [&](Linear* l, Nonlinear* nl, Solver* s, Forcing* f) {
    return new RungeKutta4(l, nl, s, &pars, &grids, f, nullptr, pars.dt);
  });
  check_stepper("sspx2", [&](Linear* l, Nonlinear* nl, Solver* s, Forcing* f) {
    return new SSPx2(l, nl, s, &pars, &grids, f, nullptr, pars.dt);
  });
  check_stepper("sspx3", [&](Linear* l, Nonlinear* nl, Solver* s, Forcing* f) {
    return new SSPx3(l, nl, s, &pars, &grids, f, nullptr, pars.dt);
  });
  check_stepper("k10", [&](Linear* l, Nonlinear* nl, Solver* s, Forcing* f) {
    return new Ketcheson10(l, nl, s, &pars, &grids, f, nullptr, pars.dt);
  });

  // Direct SSOT checks for step_host_dt (null StepDt returns host dt; live StepDt returns device-copied dt, never stale host dt)
  EXPECT_DOUBLE_EQ(step_host_dt<Rk3Coefs>(nullptr, 0.03125), 0.03125);
  EXPECT_DOUBLE_EQ(step_host_dt<Rk4Coefs>(nullptr, 0.0625), 0.0625);
  {
    g_rt.device_dts = {0.0078125, 0.00390625};
    g_rt.device_dt_next = 0;
    StepDt<Rk3Coefs> sd3(RungeKutta3::cfl_fac, pars.cfl, pars.dt_min, pars.dt_max);
    const double omega[3] = {40.0, 0.0, 0.0};
    sd3.issue(omega, CflMaxima{}, 0);
    EXPECT_DOUBLE_EQ(step_host_dt(&sd3, /*stale_dt=*/0.20), 0.0078125);

    StepDt<Rk4Coefs> sd4(2.82, pars.cfl, pars.dt_min, pars.dt_max);
    sd4.issue(omega, CflMaxima{}, 0);
    EXPECT_DOUBLE_EQ(step_host_dt(&sd4, /*stale_dt=*/0.20), 0.00390625);
  }

  // RungeKutta3 and RungeKutta4 StepDt path in advance() (dt_ = host_dt())
  {
    MockLinear cap_lin(true);
    MockNonlinear cap_nl(true, true);
    MockSolver cap_sol(true);
    g_rt.device_dts = {0.0075, 0.0055, 0.0095, 0.0065};
    g_rt.device_dt_next = 0;

    RungeKutta3 rk3(&cap_lin, &cap_nl, &cap_sol, &pars, &grids, nullptr, nullptr, pars.dt);
    double t3 = 0.0;
    ASSERT_TRUE(rk3.advance(&t3, G, &fields));
    EXPECT_DOUBLE_EQ(rk3.get_dt(), 0.0075);
    ASSERT_TRUE(rk3.advance(&t3, G, &fields));
    EXPECT_DOUBLE_EQ(rk3.get_dt(), 0.0055);
    EXPECT_DOUBLE_EQ(t3, 0.0075 + 0.0055);

    RungeKutta4 rk4(&cap_lin, &cap_nl, &cap_sol, &pars, &grids, nullptr, nullptr, pars.dt);
    double t4 = 0.0;
    ASSERT_TRUE(rk4.advance(&t4, G, &fields));
    EXPECT_DOUBLE_EQ(rk4.get_dt(), 0.0095);
    ASSERT_TRUE(rk4.advance(&t4, G, &fields));
    EXPECT_DOUBLE_EQ(rk4.get_dt(), 0.0065);
    EXPECT_DOUBLE_EQ(t4, 0.0095 + 0.0065);
  }

  delete G[0];
  delete G[1];
  EXPECT_EQ(g_rt.invalid_destroys, 0u);
}

TEST(FS61ForcingHost, GenerateRandomNumbersRedrawsZeroOnlyAndPreservesNonzeroStream)
{
  const float amp = 0.85f;
  const float dt = 0.025f;

  // Baseline without zero draws
  g_scripted_rands = {1234567, 7654321};
  g_rand_calls = 0;
  float want_re = 0.f, want_im = 0.f;
  generate_random_numbers(&want_re, &want_im, amp, dt);
  EXPECT_EQ(g_rand_calls, 2u);
  EXPECT_TRUE(std::isfinite(want_re));
  EXPECT_TRUE(std::isfinite(want_im));

  // Single and multiple leading zero draws redraw until nonzero and match baseline bit-for-bit
  g_scripted_rands = {0, 1234567, 7654321};
  g_rand_calls = 0;
  float got1_re = 0.f, got1_im = 0.f;
  generate_random_numbers(&got1_re, &got1_im, amp, dt);
  EXPECT_EQ(g_rand_calls, 3u);
  EXPECT_EQ(float_bits(got1_re), float_bits(want_re));
  EXPECT_EQ(float_bits(got1_im), float_bits(want_im));

  g_scripted_rands = {0, 0, 0, 1234567, 7654321};
  g_rand_calls = 0;
  float got3_re = 0.f, got3_im = 0.f;
  generate_random_numbers(&got3_re, &got3_im, amp, dt);
  EXPECT_EQ(g_rand_calls, 5u);
  EXPECT_EQ(float_bits(got3_re), float_bits(want_re));
  EXPECT_EQ(float_bits(got3_im), float_bits(want_im));

  // Phase draw == 0 is valid (-pi) and must NOT be redrawn
  g_scripted_rands = {1234567, 0};
  g_rand_calls = 0;
  float phase0_re = 0.f, phase0_im = 0.f;
  generate_random_numbers(&phase0_re, &phase0_im, amp, dt);
  EXPECT_EQ(g_rand_calls, 2u);
  EXPECT_TRUE(std::isfinite(phase0_re));
  EXPECT_TRUE(std::isfinite(phase0_im));

  // Boundary endpoints raw_amp == 1 and raw_amp == RAND_MAX must NOT be redrawn
  g_scripted_rands = {1, 7654321};
  g_rand_calls = 0;
  float one_re = 0.f, one_im = 0.f;
  generate_random_numbers(&one_re, &one_im, amp, dt);
  EXPECT_EQ(g_rand_calls, 2u);
  EXPECT_TRUE(std::isfinite(one_re));
  EXPECT_TRUE(std::isfinite(one_im));
  EXPECT_GT(std::hypot(one_re, one_im), 0.0f);

  g_scripted_rands = {RAND_MAX, 7654321};
  g_rand_calls = 0;
  float max_re = 0.f, max_im = 0.f;
  generate_random_numbers(&max_re, &max_im, amp, dt);
  EXPECT_EQ(g_rand_calls, 2u);
  EXPECT_TRUE(std::isfinite(max_re));
  EXPECT_TRUE(std::isfinite(max_im));
  g_scripted_rands.clear();
}

TEST(FS61ForcingHost, HermiteSplitOwnershipSkipsLaunchAndRngOnNonOwnersAndMatchesUnsplit)
{
  const std::pair<stirs, const char*> all_stirs[] = {
      {stirs::density, "density"}, {stirs::upar, "upar"},   {stirs::tpar, "tpar"},   {stirs::tperp, "tperp"},
      {stirs::qpar, "qpar"},       {stirs::qperp, "qperp"}, {stirs::ppar, "ppar"},   {stirs::pperp, "pperp"},
  };

  DeckFile deck(make_deck(10, 10, 4, 2, 4, 1));
  Parameters pars_np1(0, 1, MPI_COMM_WORLD);
  Parameters pars_r0(0, 2, MPI_COMM_WORLD);
  Parameters pars_r1(1, 2, MPI_COMM_WORLD);
  for (Parameters* p : {&pars_np1, &pars_r0, &pars_r1}) {
    p->parallel_io = false;
    p->use_NCCL = false;
    p->get_nml_vars(deck.name());
  }
  Grids grids_np1(&pars_np1);
  Grids grids_r0(&pars_r0);
  Grids grids_r1(&pars_r1);
  ASSERT_EQ(grids_r0.nprocs_m, 2);
  ASSERT_EQ(grids_r0.m_lo, 0);
  ASSERT_EQ(grids_r0.m_up, 2);
  ASSERT_EQ(grids_r1.m_lo, 2);
  ASSERT_EQ(grids_r1.m_up, 4);

  MomentsG g_np1(&pars_np1, &grids_np1, 0);
  MomentsG g_r0(&pars_r0, &grids_r0, 0);
  MomentsG g_r1(&pars_r1, &grids_r1, 0);

  auto global_lm_of_ptr = [](const MomentsG& g, const Grids& gr, const cuComplex* ptr) -> std::pair<int, int> {
    for (int l = 0; l < gr.Nl; ++l) {
      for (int m_loc = 0; m_loc < gr.Nm; ++m_loc) {
        if (const_cast<MomentsG&>(g).G(l, m_loc) == ptr) {
          return {l, gr.m_lo + m_loc};
        }
      }
    }
    return {-1, -1};
  };

  struct LogicalStirEvent {
    int step;
    int l;
    int m;
    uint32_t re_bits;
    uint32_t im_bits;
    int kx;
    int ky;
  };

  for (const auto& [stir_mode, stir_name] : all_stirs) {
    for (int ftype = 0; ftype < 4; ++ftype) {
      SCOPED_TRACE(std::string(stir_name) + "/ftype=" + std::to_string(ftype));
      pars_np1.stirf = stir_mode;
      pars_r0.stirf = stir_mode;
      pars_r1.stirf = stir_mode;

      auto make_forcing = [&](Parameters* p, Grids* gr) -> std::unique_ptr<Forcing> {
        switch (ftype) {
          case 0: return std::make_unique<KzForcing>(p, gr);
          case 1: return std::make_unique<HeliInjForcing>(p, gr);
          case 2: return std::make_unique<genForcing>(p, gr);
          default: return std::make_unique<KzForcingImpulse>(p, gr);
        }
      };

      constexpr unsigned int kSeed = 424242u;
      const double step_dts[3] = {0.015, 0.009, 0.021};

      auto run_rank = [&](Parameters* p, Grids* gr, MomentsG& g_rank, size_t* total_rands_out) {
        std::vector<LogicalStirEvent> out;
        std::srand(kSeed);
        auto f = make_forcing(p, gr);
        g_rand_calls = 0;
        for (int s = 0; s < 3; ++s) {
          g_rt.stir_launches.clear();
          f->stir(&g_rank, step_dts[s]);
          for (const StirKernelRecord& rec : g_rt.stir_launches) {
            const auto [l, m] = global_lm_of_ptr(g_rank, *gr, rec.moments);
            EXPECT_GE(l, 0);
            EXPECT_GE(m, 0);
            out.push_back({s, l, m, float_bits(rec.force.x), float_bits(rec.force.y), rec.kx, rec.ky});
          }
        }
        *total_rands_out = g_rand_calls;
        return out;
      };

      size_t rands_np1 = 0, rands_r0 = 0, rands_r1 = 0;
      g_rt.null_stir_targets = 0;
      if (!check_no_exit(
              [&]() {
                (void)make_forcing(&pars_np1, &grids_np1);
                (void)make_forcing(&pars_r0, &grids_r0);
                (void)make_forcing(&pars_r1, &grids_r1);
              },
              std::string("HermiteSplit Forcing construct ") + stir_name + "/ftype=" + std::to_string(ftype))) {
        continue;
      }
      const std::vector<LogicalStirEvent> ev_np1 = run_rank(&pars_np1, &grids_np1, g_np1, &rands_np1);
      const std::vector<LogicalStirEvent> ev_r0 = run_rank(&pars_r0, &grids_r0, g_r0, &rands_r0);
      const std::vector<LogicalStirEvent> ev_r1 = run_rank(&pars_r1, &grids_r1, g_r1, &rands_r1);
      EXPECT_EQ(g_rt.null_stir_targets, 0u);
      EXPECT_GT(rands_np1, 0u);

      const bool r0_owns =
          (stir_mode == stirs::density || stir_mode == stirs::upar || stir_mode == stirs::tperp ||
           stir_mode == stirs::qperp || stir_mode == stirs::ppar || stir_mode == stirs::pperp);
      const bool r1_owns = (stir_mode == stirs::tpar || stir_mode == stirs::qpar || stir_mode == stirs::ppar);

      EXPECT_EQ(rands_r0, r0_owns ? rands_np1 : 0u);
      EXPECT_EQ(rands_r1, r1_owns ? rands_np1 : 0u);
      if (!r0_owns) EXPECT_TRUE(ev_r0.empty());
      if (!r1_owns) EXPECT_TRUE(ev_r1.empty());

      struct ExpectedSlice {
        int l;
        int m;
        double weight;
      };
      std::vector<ExpectedSlice> expected_slices;
      switch (stir_mode) {
        case stirs::density: expected_slices = {{0, 0, 1.0}}; break;
        case stirs::upar:    expected_slices = {{0, 1, 1.0}}; break;
        case stirs::tpar:    expected_slices = {{0, 2, std::sqrt(2.0)}}; break;
        case stirs::tperp:   expected_slices = {{1, 0, 1.0}}; break;
        case stirs::qpar:    expected_slices = {{0, 3, std::sqrt(6.0)}}; break;
        case stirs::qperp:   expected_slices = {{1, 1, std::sqrt(2.0)}}; break;
        case stirs::ppar:    expected_slices = {{0, 0, 1.0}, {0, 2, std::sqrt(2.0)}}; break;
        case stirs::pperp:   expected_slices = {{0, 0, 1.0}, {1, 0, 1.0}}; break;
      }
      std::vector<LogicalStirEvent> expected;
      std::srand(kSeed);
      const int n_active_steps = (ftype == 3) ? 1 : 3;
      for (int s = 0; s < n_active_steps; ++s) {
        float base_re = 0.f, base_im = 0.f;
        int want_kx = -1, want_ky = -1;
        if (ftype == 1) {
          std::tie(base_re, base_im) =
              ref_heli_draws(pars_np1.forcing_k2max, pars_np1.pos_forcing_amp, pars_np1.neg_forcing_amp, step_dts[s],
                             &want_kx, &want_ky);
        } else {
          std::tie(base_re, base_im) = ref_box_muller(pars_np1.forcing_amp, step_dts[s]);
          if (ftype == 0) base_im = 0.f;
        }
        for (const ExpectedSlice& sl : expected_slices) {
          const float scaled_re = (sl.weight == 1.0) ? base_re : static_cast<float>(sl.weight * base_re);
          const float scaled_im = (sl.weight == 1.0) ? base_im : static_cast<float>(sl.weight * base_im);
          expected.push_back({s, sl.l, sl.m, float_bits(scaled_re), float_bits(scaled_im), want_kx, want_ky});
        }
      }

      // Merge Rank 0 and Rank 1 events ordered by (step, l, m) and compare against both np1 and the independent reference
      std::vector<LogicalStirEvent> merged = ev_r0;
      merged.insert(merged.end(), ev_r1.begin(), ev_r1.end());
      auto cmp = [](const LogicalStirEvent& a, const LogicalStirEvent& b) {
        if (a.step != b.step) return a.step < b.step;
        if (a.l != b.l) return a.l < b.l;
        return a.m < b.m;
      };
      std::vector<LogicalStirEvent> want = ev_np1;
      std::sort(merged.begin(), merged.end(), cmp);
      std::sort(want.begin(), want.end(), cmp);
      std::sort(expected.begin(), expected.end(), cmp);
      ASSERT_EQ(want.size(), expected.size());
      ASSERT_EQ(merged.size(), expected.size());
      for (size_t i = 0; i < expected.size(); ++i) {
        EXPECT_EQ(want[i].step, expected[i].step);
        EXPECT_EQ(want[i].l, expected[i].l);
        EXPECT_EQ(want[i].m, expected[i].m);
        EXPECT_EQ(want[i].re_bits, expected[i].re_bits);
        EXPECT_EQ(want[i].im_bits, expected[i].im_bits);
        EXPECT_EQ(want[i].kx, expected[i].kx);
        EXPECT_EQ(want[i].ky, expected[i].ky);
        EXPECT_EQ(merged[i].step, expected[i].step);
        EXPECT_EQ(merged[i].l, expected[i].l);
        EXPECT_EQ(merged[i].m, expected[i].m);
        EXPECT_EQ(merged[i].re_bits, expected[i].re_bits);
        EXPECT_EQ(merged[i].im_bits, expected[i].im_bits);
        EXPECT_EQ(merged[i].kx, expected[i].kx);
        EXPECT_EQ(merged[i].ky, expected[i].ky);
      }
    }
  }

  // Verify KzForcingImpulse marks stirring_done on step 1 even on a non-owning Hermite rank
  {
    pars_r1.stirf = stirs::density;  // Rank 1 has dens_ptr == nullptr
    KzForcingImpulse kzi_r1(&pars_r1, &grids_r1);
    g_rt.stir_launches.clear();
    g_rand_calls = 0;
    kzi_r1.stir(&g_r1, 0.015);
    EXPECT_EQ(g_rand_calls, 0u);
    EXPECT_TRUE(g_rt.stir_launches.empty());
    // Step 2 passed an owning MomentsG (g_r0 has dens_ptr != nullptr): stirring_done is already true, so still a no-op!
    kzi_r1.stir(&g_r0, 0.015);
    EXPECT_EQ(g_rand_calls, 0u);
    EXPECT_TRUE(g_rt.stir_launches.empty());
  }
}

TEST(FS61ForcingHost, RefusesUnevolvedMomentsAtSetupAndAcceptsExactMinimumDimensions)
{
  struct Requirement {
    stirs mode;
    const char* name;
    int min_nl;
    int min_nm;
  };
  const Requirement reqs[] = {
      {stirs::density, "density", 1, 1}, {stirs::upar, "upar", 1, 2},   {stirs::tpar, "tpar", 1, 3},
      {stirs::tperp, "tperp", 2, 1},     {stirs::qpar, "qpar", 1, 4},   {stirs::qperp, "qperp", 2, 2},
      {stirs::ppar, "ppar", 1, 3},       {stirs::pperp, "pperp", 2, 1},
  };

  for (const Requirement& r : reqs) {
    // 1. Accept exact minimum (min_nl, min_nm) across all 4 Forcing constructors
    {
      DeckFile ok_file(make_deck(10, 10, 4, r.min_nl, r.min_nm, 1));
      Parameters pars_ok(0, 1, MPI_COMM_WORLD);
      pars_ok.parallel_io = false;
      pars_ok.use_NCCL = false;
      pars_ok.get_nml_vars(ok_file.name());
      pars_ok.stirf = r.mode;
      Grids grids_ok(&pars_ok);
      (void)check_no_exit(
          [&]() {
            KzForcing kz(&pars_ok, &grids_ok);
            KzForcingImpulse kzi(&pars_ok, &grids_ok);
            genForcing gen(&pars_ok, &grids_ok);
            HeliInjForcing heli(&pars_ok, &grids_ok);
          },
          std::string("accept exact minimum dimensions ") + r.name);
    }

    // 2. Accept Hermite-split run where global Nm_glob >= min_nm even when local Nm < min_nm (e.g. nhermite=4, nprocs=2 -> Nm=2)
    {
      const int split_nm = ((r.min_nm + 1) / 2) * 2;  // even >= min_nm (2 or 4)
      DeckFile split_file(make_deck(10, 10, 4, r.min_nl, split_nm, 1));
      for (int rank : {0, 1}) {
        Parameters pars_sp(rank, 2, MPI_COMM_WORLD);
        pars_sp.parallel_io = false;
        pars_sp.use_NCCL = false;
        pars_sp.get_nml_vars(split_file.name());
        pars_sp.stirf = r.mode;
        Grids grids_sp(&pars_sp);
        ASSERT_EQ(grids_sp.Nm_glob, split_nm);
        ASSERT_EQ(grids_sp.Nm, split_nm / 2);
        (void)check_no_exit(
            [&]() {
              KzForcing kz(&pars_sp, &grids_sp);
              KzForcingImpulse kzi(&pars_sp, &grids_sp);
              genForcing gen(&pars_sp, &grids_sp);
              HeliInjForcing heli(&pars_sp, &grids_sp);
            },
            std::string("accept Hermite-split Nm_glob ") + r.name + " rank=" + std::to_string(rank));
      }
    }

    // 3. Refuse nlaguerre = min_nl - 1 across all 4 Forcing constructors
    {
      DeckFile base_file(make_deck(10, 10, 4, r.min_nl, r.min_nm, 1));
      Parameters pars_bad_nl(0, 1, MPI_COMM_WORLD);
      pars_bad_nl.parallel_io = false;
      pars_bad_nl.use_NCCL = false;
      pars_bad_nl.get_nml_vars(base_file.name());
      pars_bad_nl.stirf = r.mode;
      Grids grids_bad_nl(&pars_bad_nl);
      grids_bad_nl.Nl = r.min_nl - 1;
      const std::string want_nl =
          std::string("Error: stir_field = \"") + r.name + "\" requires nlaguerre >= " + std::to_string(r.min_nl) +
          " and nhermite >= " + std::to_string(r.min_nm) + ", but run has nlaguerre = " +
          std::to_string(r.min_nl - 1) + ", nhermite = " + std::to_string(r.min_nm) + ".";
      expect_exit_1_with_message([&]() { KzForcing bad(&pars_bad_nl, &grids_bad_nl); }, want_nl,
                                 std::string("KzForcing bad nl ") + r.name);
      expect_exit_1_with_message([&]() { KzForcingImpulse bad(&pars_bad_nl, &grids_bad_nl); }, want_nl,
                                 std::string("KzForcingImpulse bad nl ") + r.name);
      expect_exit_1_with_message([&]() { genForcing bad(&pars_bad_nl, &grids_bad_nl); }, want_nl,
                                 std::string("genForcing bad nl ") + r.name);
      expect_exit_1_with_message([&]() { HeliInjForcing bad(&pars_bad_nl, &grids_bad_nl); }, want_nl,
                                 std::string("HeliInjForcing bad nl ") + r.name);
    }

    // 4. Refuse nhermite = min_nm - 1 across all 4 Forcing constructors
    {
      DeckFile base_file(make_deck(10, 10, 4, r.min_nl, r.min_nm, 1));
      Parameters pars_bad_nm(0, 1, MPI_COMM_WORLD);
      pars_bad_nm.parallel_io = false;
      pars_bad_nm.use_NCCL = false;
      pars_bad_nm.get_nml_vars(base_file.name());
      pars_bad_nm.stirf = r.mode;
      Grids grids_bad_nm(&pars_bad_nm);
      grids_bad_nm.Nm_glob = r.min_nm - 1;
      grids_bad_nm.Nm = r.min_nm - 1;
      const std::string want_nm =
          std::string("Error: stir_field = \"") + r.name + "\" requires nlaguerre >= " + std::to_string(r.min_nl) +
          " and nhermite >= " + std::to_string(r.min_nm) + ", but run has nlaguerre = " + std::to_string(r.min_nl) +
          ", nhermite = " + std::to_string(r.min_nm - 1) + ".";
      expect_exit_1_with_message([&]() { KzForcing bad(&pars_bad_nm, &grids_bad_nm); }, want_nm,
                                 std::string("KzForcing bad nm ") + r.name);
      expect_exit_1_with_message([&]() { KzForcingImpulse bad(&pars_bad_nm, &grids_bad_nm); }, want_nm,
                                 std::string("KzForcingImpulse bad nm ") + r.name);
      expect_exit_1_with_message([&]() { genForcing bad(&pars_bad_nm, &grids_bad_nm); }, want_nm,
                                 std::string("genForcing bad nm ") + r.name);
      expect_exit_1_with_message([&]() { HeliInjForcing bad(&pars_bad_nm, &grids_bad_nm); }, want_nm,
                                 std::string("HeliInjForcing bad nm ") + r.name);
    }
  }
  EXPECT_EQ(g_rt.invalid_destroys, 0u);
}

}  // namespace

#else  // defined(__HIPCC__) || defined(__CUDA_ARCH__)

TEST(FS61ForcingHost, SkippedUnderHipBuild)
{
  GTEST_SKIP() << "cudart host interposition test runs on CUDA host builds; GPU/MPI test_fs61_forcing covers HIP";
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
