// Host-runnable contract test for perf item B6 part 1 (the RungeKutta4 step captured as a CUDA graph, StepGraph):
//   1. With every condition of the graph path met (no nonlinear term, no forcing, no ExB shear, one rank, a linear
//      operator and a field solve that keep their work on the stream they are given), RungeKutta4::advance runs the
//      first step uncaptured on stream 0 and records the second (the same dt and arrays) once, on a blocking capture
//      stream: every linear rhs, field solve, kernel launch and memset of the step is issued inside the capture on
//      that stream, and each step from the second on is one graph launch on the legacy default stream with no other
//      work issued.
//   2. A changed dt (from a changed linear frequency, set_timestep), a changed state array or a changed field array
//      runs that step uncaptured and records the next with the new dt or array: the recorded work receives the new dt
//      or Fields object, the new executable graph is the one launched and the old one is destroyed.
//   3. If any condition fails (operator or solver not capturable, a nonlinear term, forcing, ExB shear, two ranks),
//      the step runs as before: nothing is captured or launched as a graph, and all its work is issued on stream 0.
//   4. Every stream, graph and executable graph is destroyed once.
// Part 2a (a nonlinear term when dt is fixed; RungeKutta3):
//   5. With fixed_dt, RungeKutta3 (with a capturable nonlinear term, and without one) and RungeKutta4 with a capturable
//      nonlinear term record the second step once: every nlps, nlps_add, linear rhs, field solve, kernel launch and
//      memset of the step is issued inside the capture on the capture stream, as many as the first step issued on
//      stream 0, and each step from the second on is one graph launch on the legacy default stream.
//   6. Both steppers refuse, issuing every call of every step on stream 0: adaptive dt with a nonlinear term whose CFL
//      estimate cannot run on a stream (both), a nonlinear term that is not capturable, and RungeKutta3 under each of
//      part 1's refusals. No StepDt is built then (no pinned memory, no event), and dt comes from the host formula.
// Part 2b (adaptive dt computed on the device, StepDt):
//   7. With adaptive dt, RungeKutta3 (with a nonlinear term that reduces its CFL maxima on a stream, and without a
//      nonlinear term) and RungeKutta4 (with one) record the second step once: the CFL reduction, the dt kernel, the
//      copy of dt to pinned host memory and its event record (cudaEventRecordExternal, a node; an ordinary record
//      outside a capture) are issued inside the capture on the capture stream, before stage 1's work; every rhs
//      receives dt in device memory (StepDt's address), and the host reads no CFL maxima
//      (Nonlinear::get_max_frequency is never called; Linear::get_max_frequency, host arithmetic on constants, gives
//      the linear frequencies at each issue). Each step from the second on is one graph launch followed by one wait
//      on the event, with nothing else issued; dt changes at every step, yet the step is recorded
//      once (the key holds 0 for dt). get_dt() and t follow the dt read back after each step (the interposed event wait
//      delivers the device's dt: a sequence the test chooses).
//
// Interposes the cudart runtime entry points (linked with -cudart shared) and runs the production Parameters, Grids,
// MomentsG and RungeKutta4 with CUDA_VISIBLE_DEVICES="", as test_m3_rk_scratch_host.cu does. CUDA only (a HIP build
// skips it).
#include <unistd.h>
#include <cerrno>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <system_error>
#include <vector>
#include "gtest/gtest.h"
#include "parameters.h"
#include "grids.h"
#include "moments.h"
#include "linear.h"
#include "nonlinear.h"
#include "solver.h"
#include "forcing.h"
#include "exb.h"
#include "timestepper.h"

// The host pass of a CUDA build only: the device pass sees the device runtime's own definitions of these entry points,
// and a HIP build has hipcc's (there the test is one skipped test, below)
#if !defined(__HIPCC__) && !defined(__CUDA_ARCH__)
namespace {

// What the interposed runtime saw
struct Runtime {
  std::set<void*> live_ptrs;
  std::map<cudaStream_t, unsigned int> live_streams;  // stream -> creation flags
  std::set<cudaEvent_t> live_events;
  std::set<cudaGraph_t> live_graphs;
  std::set<cudaGraphExec_t> live_execs;
  size_t invalid_destroys = 0;
  uintptr_t next_handle = 0x10000;

  cudaStream_t capturing = nullptr;  // the stream in capture, else nullptr
  int begin_captures = 0;
  std::vector<cudaStream_t> kernel_streams_in_capture, kernel_streams_outside;
  std::vector<cudaStream_t> memset_streams_in_capture, memset_streams_outside;
  std::vector<std::pair<cudaGraphExec_t, cudaStream_t>> graph_launches;
  cudaGraphExec_t last_instantiated = nullptr;

  // part 2b: pinned host memory, D2H copies, event records and waits
  std::set<void*> live_pinned;
  struct Copy {
    cudaStream_t stream;
    bool in_capture;
    cudaMemcpyKind kind;
  };
  std::vector<Copy> copies;
  struct Record {
    cudaEvent_t event;
    cudaStream_t stream;
    unsigned int flags;
    bool in_capture;
  };
  std::vector<Record> records;
  std::vector<cudaEvent_t> event_waits;
  // the call sequence outside captures, one letter per call: L graph launch, W event wait, K kernel, C copy, R record
  std::string outside;
  // what each event wait delivers to the pinned double the stepper allocated (the device's dt, emulated)
  std::vector<double> device_dts;
  size_t device_dt_next = 0;
};

Runtime g_rt;

template <typename Handle>
Handle new_handle() { return reinterpret_cast<Handle>(g_rt.next_handle += 8); }

// No-op operators that record the calls RungeKutta4 makes on them
struct RhsCall {
  double dt;              // the value, when dt_at is null
  const double* dt_at;    // dt in device memory (a step whose dt is computed on the device)
  const Fields* fields;
  cudaStream_t stream;
  bool in_capture;
};

class StreamLinear : public Linear {
 public:
  explicit StreamLinear(bool capturable) : capturable_(capturable) {}
  std::vector<RhsCall> calls;
  double omega = 100.0;  // the linear frequency set_timestep reads (omega_max[0]; the others 0)
  int frequency_calls = 0;
  void rhs(MomentsG*, Fields* f, MomentsG*, StepArg<double> dt, cudaStream_t stream) override {
    calls.push_back({dt.value, dt.at, f, stream, g_rt.capturing != nullptr});
  }
  bool rhs_capturable() const override { return capturable_; }
  void get_max_frequency(double* w) override {
    frequency_calls++;
    w[0] = omega; w[1] = 0.; w[2] = 0.;
  }

 private:
  bool capturable_;
};

struct SolveCall {
  cudaStream_t stream;
  bool in_capture;
};

class StreamSolver : public Solver {
 public:
  explicit StreamSolver(bool capturable) : capturable_(capturable) {}
  std::vector<SolveCall> calls;
  void fieldSolve(MomentsG**, Fields*, cudaStream_t stream) override {
    calls.push_back({stream, g_rt.capturing != nullptr});
  }
  bool field_solve_capturable() const override { return capturable_; }

 private:
  bool capturable_;
};

struct NlCall {
  bool add;  // nlps_add, else nlps
  cudaStream_t stream;
  bool in_capture;
  bool add_on_device;  // nlps_add's coefficients in device memory
};

struct CflCall {
  cudaStream_t stream;
  bool in_capture;
  size_t kernels_before;  // kernels issued (in capture or outside, as the call) before it: the dt kernel follows it
};

// cfl_capturable: whether the CFL maxima can be reduced on a stream (part 2b); host frequencies count
// get_max_frequency's host reads
class StreamNonlinear : public Nonlinear {
 public:
  explicit StreamNonlinear(bool capturable, bool cfl_capturable = true)
      : capturable_(capturable), cfl_capturable_(cfl_capturable) {}
  std::vector<NlCall> calls;
  std::vector<CflCall> cfl_calls;
  int host_frequency_calls = 0;
  float vmax[2] = {0.f, 0.f};  // the "device" maxima reduce_cfl_maxima returns
  void nlps(MomentsG*, Fields*, MomentsG*, cudaStream_t stream) override {
    calls.push_back({false, stream, g_rt.capturing != nullptr, false});
  }
  void nlps_add(MomentsG*, Fields*, MomentsG*, StepArg<rk_arith::Scaled2> add, MomentsG*, MomentsG*,
                cudaStream_t stream) override {
    calls.push_back({true, stream, g_rt.capturing != nullptr, add.on_device()});
  }
  bool nlps_capturable() const override { return capturable_; }
  void get_max_frequency(Fields*, double*) override { host_frequency_calls++; }
  bool cfl_capturable() const override { return cfl_capturable_; }
  CflMaxima reduce_cfl_maxima(Fields*, cudaStream_t stream) override {
    const bool capturing = g_rt.capturing != nullptr;
    cfl_calls.push_back({stream, capturing, (capturing ? g_rt.kernel_streams_in_capture
                                                       : g_rt.kernel_streams_outside).size()});
    return CflMaxima{vmax, CflNonlinear{1.f, 1.f, 1.f, 0.5}};
  }

 private:
  bool capturable_, cfl_capturable_;
};

class NoopForcing : public Forcing {
 public:
  void stir(MomentsG*, double) override {}
};

class NoopExB : public ExB {
 public:
  bool flow_shear_shift(Fields*, double) override { return true; }
  void flow_shear_g_shift(MomentsG*) override {}
};

class DeckFile {
 public:
  explicit DeckFile(const std::string& body) {
    std::string dir_template = (std::filesystem::temp_directory_path() / "gx_test_b6_host_XXXXXX").string();
    if (mkdtemp(dir_template.data()) == nullptr)
      throw std::system_error(errno, std::generic_category(), "mkdtemp " + dir_template);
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

// two kinetic species, linear, linked, adaptive dt unless fixed_dt (from the host formula every step, or from StepDt
// where the stepper builds one), dt_max above every dt the tests set. The operators are the tests' mocks, so a
// nonlinear term is the mock's, whatever nonlinear_mode says.
std::string make_deck(const std::string& physics_extra, bool fixed_dt = false) {
  return std::string("[Dimensions]\n ntheta = 4\n nperiod = 1\n ny = 4\n nx = 4\n nhermite = 4\n nlaguerre = 2\n"
                     " nspecies = 2\n"
                     "[Domain]\n y0 = 10.0\n x0 = 10.0\n boundary = \"linked\"\n"
                     "[Physics]\n nonlinear_mode = false\n") + physics_extra +
         "[Time]\n dt = 0.01\n dt_max = 1.0\n fixed_dt = " + (fixed_dt ? "true" : "false") +
         "\n cfl = 0.9\n nstep = 3\n"
         "[Initialization]\n ikpar_init = 0\n init_field = \"density\"\n init_amp = 1.0e-3\n"
         "[Forcing]\n"
         "[Geometry]\n geo_option = \"s-alpha\"\n qinp = 1.4\n shat = 0.8\n"
         "[species]\n z = [1.0, -1.0]\n mass = [1.0, 2.7e-4]\n dens = [1.0, 1.0]\n temp = [1.0, 0.8]\n"
         " tprim = [2.5, 1.7]\n fprim = [0.9, 0.6]\n vnewk = [0.0, 0.0]\n type = [\"ion\", \"electron\"]\n"
         "[Boltzmann]\n add_Boltzmann_species = false\n";
}

}  // namespace

extern "C" {

cudaError_t CUDARTAPI cudaGetDevice(int* device) {
  if (device) *device = 0;
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaDeviceSynchronize(void) { return cudaSuccess; }

cudaError_t CUDARTAPI cudaMalloc(void** devPtr, size_t size) {
  void* p = std::malloc(size > 0 ? size : 1);
  if (!p) return cudaErrorMemoryAllocation;
  *devPtr = p;
  g_rt.live_ptrs.insert(p);
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaFree(void* devPtr) {
  if (devPtr == nullptr) return cudaSuccess;
  if (g_rt.live_ptrs.erase(devPtr) == 0) {
    g_rt.invalid_destroys++;
    return cudaErrorInvalidDevicePointer;
  }
  std::free(devPtr);
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaMemset(void* devPtr, int value, size_t count) {
  if (devPtr && count > 0) std::memset(devPtr, value, count);
  (g_rt.capturing ? g_rt.memset_streams_in_capture : g_rt.memset_streams_outside).push_back(nullptr);
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaMemsetAsync(void* devPtr, int value, size_t count, cudaStream_t stream) {
  if (devPtr && count > 0) std::memset(devPtr, value, count);
  (g_rt.capturing ? g_rt.memset_streams_in_capture : g_rt.memset_streams_outside).push_back(stream);
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaMemcpyToSymbol(const void*, const void*, size_t, size_t, enum cudaMemcpyKind) {
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaLaunchKernel(const void*, dim3, dim3, void**, size_t, cudaStream_t stream) {
  (g_rt.capturing ? g_rt.kernel_streams_in_capture : g_rt.kernel_streams_outside).push_back(stream);
  if (!g_rt.capturing) g_rt.outside += 'K';
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaHostAlloc(void** ptr, size_t size, unsigned int) {
  void* p = std::calloc(1, size > 0 ? size : 1);
  if (!p) return cudaErrorMemoryAllocation;
  *ptr = p;
  g_rt.live_pinned.insert(p);
  return cudaSuccess;
}

// cuda_runtime.h's cudaMallocHost(T**, size_t) calls cudaHostAlloc; the C entry point too
cudaError_t CUDARTAPI cudaMallocHost(void** ptr, size_t size) { return cudaHostAlloc(ptr, size, 0); }

cudaError_t CUDARTAPI cudaFreeHost(void* ptr) {
  if (g_rt.live_pinned.erase(ptr) == 0) {
    g_rt.invalid_destroys++;
    return cudaErrorInvalidValue;
  }
  std::free(ptr);
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaMemcpyAsync(void*, const void*, size_t, enum cudaMemcpyKind kind, cudaStream_t stream) {
  g_rt.copies.push_back({stream, g_rt.capturing != nullptr, kind});
  if (!g_rt.capturing) g_rt.outside += 'C';
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaStreamIsCapturing(cudaStream_t stream, enum cudaStreamCaptureStatus* status) {
  *status = g_rt.capturing != nullptr && stream == g_rt.capturing ? cudaStreamCaptureStatusActive
                                                                  : cudaStreamCaptureStatusNone;
  return cudaSuccess;
}

// cudaEventRecordExternal outside a capture is refused, as the runtime refuses it (cudaErrorIllegalState)
cudaError_t CUDARTAPI cudaEventRecordWithFlags(cudaEvent_t event, cudaStream_t stream, unsigned int flags) {
  if ((flags & cudaEventRecordExternal) && g_rt.capturing == nullptr) return cudaErrorIllegalState;
  if (g_rt.live_events.count(event) == 0) return cudaErrorInvalidResourceHandle;
  g_rt.records.push_back({event, stream, flags, g_rt.capturing != nullptr});
  if (!g_rt.capturing) g_rt.outside += 'R';
  return cudaSuccess;
}

// The device's dt arrives in the stepper's pinned double (its only pinned allocation) when the host waits on the event
cudaError_t CUDARTAPI cudaEventSynchronize(cudaEvent_t event) {
  if (g_rt.live_events.count(event) == 0 || g_rt.capturing) return cudaErrorIllegalState;
  g_rt.event_waits.push_back(event);
  g_rt.outside += 'W';
  if (g_rt.live_pinned.size() == 1 && g_rt.device_dt_next < g_rt.device_dts.size())
    *static_cast<double*>(*g_rt.live_pinned.begin()) = g_rt.device_dts[g_rt.device_dt_next++];
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaStreamCreateWithFlags(cudaStream_t* pStream, unsigned int flags) {
  *pStream = new_handle<cudaStream_t>();
  g_rt.live_streams[*pStream] = flags;
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaStreamDestroy(cudaStream_t stream) {
  if (g_rt.live_streams.erase(stream) == 0) {
    g_rt.invalid_destroys++;
    return cudaErrorInvalidResourceHandle;
  }
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaEventCreateWithFlags(cudaEvent_t* event, unsigned int) {
  *event = new_handle<cudaEvent_t>();
  g_rt.live_events.insert(*event);
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaEventDestroy(cudaEvent_t event) {
  if (g_rt.live_events.erase(event) == 0) {
    g_rt.invalid_destroys++;
    return cudaErrorInvalidResourceHandle;
  }
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaGetLastError(void) { return cudaSuccess; }

cudaError_t CUDARTAPI cudaStreamBeginCapture(cudaStream_t stream, enum cudaStreamCaptureMode) {
  if (g_rt.capturing != nullptr || g_rt.live_streams.count(stream) == 0) return cudaErrorIllegalState;
  g_rt.capturing = stream;
  g_rt.begin_captures++;
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaStreamEndCapture(cudaStream_t stream, cudaGraph_t* pGraph) {
  if (g_rt.capturing != stream) return cudaErrorStreamCaptureUnmatched;
  g_rt.capturing = nullptr;
  *pGraph = new_handle<cudaGraph_t>();
  g_rt.live_graphs.insert(*pGraph);
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaGraphInstantiateWithFlags(cudaGraphExec_t* pGraphExec, cudaGraph_t graph,
                                                    unsigned long long) {
  if (g_rt.live_graphs.count(graph) == 0) return cudaErrorInvalidValue;
  *pGraphExec = new_handle<cudaGraphExec_t>();
  g_rt.live_execs.insert(*pGraphExec);
  g_rt.last_instantiated = *pGraphExec;
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaGraphDestroy(cudaGraph_t graph) {
  if (g_rt.live_graphs.erase(graph) == 0) {
    g_rt.invalid_destroys++;
    return cudaErrorInvalidValue;
  }
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaGraphExecDestroy(cudaGraphExec_t exec) {
  if (g_rt.live_execs.erase(exec) == 0) {
    g_rt.invalid_destroys++;
    return cudaErrorInvalidValue;
  }
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaGraphLaunch(cudaGraphExec_t exec, cudaStream_t stream) {
  if (g_rt.live_execs.count(exec) == 0) return cudaErrorInvalidValue;
  g_rt.graph_launches.push_back({exec, stream});
  g_rt.outside += 'L';
  return cudaSuccess;
}

}  // extern "C"

namespace {

// The run's objects; the RungeKutta4 under test is built on them by each test
struct RunObjects {
  explicit RunObjects(const std::string& physics_extra = "", bool fixed_dt = false)
      : file(make_deck(physics_extra, fixed_dt)), pars(0, 1, MPI_COMM_WORLD) {
    pars.get_nml_vars(file.name());
    pars.use_NCCL = false;
    grids = new Grids(&pars);
    for (int is = 0; is < grids->Nspecies; ++is) state.push_back(new MomentsG(&pars, grids, is));
  }
  ~RunObjects() {
    for (MomentsG* m : state) delete m;
    delete grids;
  }
  DeckFile file;
  Parameters pars;
  Grids* grids;
  std::vector<MomentsG*> state;
};

constexpr int kSteps = 4;

TEST(B6StepGraphHost, RepeatedStepIsRecordedOnceAndReplayedOnTheLegacyStream) {
  g_rt = Runtime{};
  {
    RunObjects s;
    ASSERT_EQ(s.grids->nprocs, 1);
    const int ns = s.grids->Nspecies;
    ASSERT_EQ(ns, 2);
    StreamLinear linear(true);
    StreamSolver solver(true);
    const std::map<cudaStream_t, unsigned int> streams_before = g_rt.live_streams;
    {
      RungeKutta4 rk4(&linear, nullptr, &solver, &s.pars, s.grids, nullptr, nullptr, s.pars.dt);
      const std::map<cudaStream_t, unsigned int> streams_built = g_rt.live_streams;  // with the stage buffers'
      const size_t kernels_built = g_rt.kernel_streams_outside.size();
      const size_t memsets_built = g_rt.memset_streams_outside.size();

      // step 0: a new key, uncaptured, on stream 0; nothing recorded, no capture stream yet
      double t = 0.;
      ASSERT_TRUE(rk4.advance(&t, s.state.data(), nullptr));
      EXPECT_EQ(rk4.step_captures(), 0);
      EXPECT_EQ(g_rt.live_streams, streams_built) << "no CUDA resource before the first record";
      EXPECT_TRUE(g_rt.graph_launches.empty());
      ASSERT_EQ(linear.calls.size(), static_cast<size_t>(4 * ns));
      for (const RhsCall& c : linear.calls) {
        EXPECT_FALSE(c.in_capture);
        EXPECT_EQ(c.stream, static_cast<cudaStream_t>(0));
      }
      const size_t kernels_step0 = g_rt.kernel_streams_outside.size() - kernels_built;
      const size_t memsets_step0 = g_rt.memset_streams_outside.size() - memsets_built;
      EXPECT_EQ(kernels_step0, static_cast<size_t>(4 * ns)) << "one stage-end pass per rhs";
      EXPECT_EQ(memsets_step0, static_cast<size_t>(4 * ns)) << "one Rhs zero per rhs";

      // steps 1-3: the same key; recorded once (step 1), then replayed
      for (int step = 1; step < kSteps; ++step) ASSERT_TRUE(rk4.advance(&t, s.state.data(), nullptr));
      EXPECT_EQ(rk4.step_captures(), 1);
      EXPECT_EQ(g_rt.begin_captures, 1);
      std::vector<std::pair<cudaStream_t, unsigned int>> created;  // the stream the timestepper created to record
      for (const auto& entry : g_rt.live_streams)
        if (streams_built.count(entry.first) == 0) created.push_back(entry);
      ASSERT_EQ(created.size(), 1u) << "one capture stream";
      const cudaStream_t capture_stream = created[0].first;
      EXPECT_EQ(created[0].second, static_cast<unsigned int>(cudaStreamDefault))
          << "the capture stream must be blocking, so that a stray legacy-stream call invalidates the capture";

      // the recording issued the step once more, all of it inside the capture and on the capture stream
      ASSERT_EQ(linear.calls.size(), static_cast<size_t>(8 * ns));
      for (size_t i = 4 * ns; i < linear.calls.size(); ++i) {
        EXPECT_TRUE(linear.calls[i].in_capture) << i;
        EXPECT_EQ(linear.calls[i].stream, capture_stream) << i;
        EXPECT_EQ(linear.calls[i].dt, rk4.get_dt()) << i;
      }
      ASSERT_EQ(solver.calls.size(), 8u);
      for (size_t i = 0; i < solver.calls.size(); ++i) {
        EXPECT_EQ(solver.calls[i].in_capture, i >= 4) << i;
        EXPECT_EQ(solver.calls[i].stream, i >= 4 ? capture_stream : static_cast<cudaStream_t>(0)) << i;
      }
      EXPECT_EQ(g_rt.kernel_streams_in_capture.size(), kernels_step0);
      for (cudaStream_t st : g_rt.kernel_streams_in_capture) EXPECT_EQ(st, capture_stream);
      EXPECT_EQ(g_rt.memset_streams_in_capture.size(), memsets_step0);
      for (cudaStream_t st : g_rt.memset_streams_in_capture) EXPECT_EQ(st, capture_stream);

      // and nothing more was issued outside it: steps 1-3 are one graph launch each, on the legacy default stream
      EXPECT_EQ(g_rt.kernel_streams_outside.size(), kernels_built + kernels_step0);
      EXPECT_EQ(g_rt.memset_streams_outside.size(), memsets_built + memsets_step0);
      ASSERT_EQ(g_rt.graph_launches.size(), static_cast<size_t>(kSteps - 1));
      for (const auto& [exec, stream] : g_rt.graph_launches) {
        EXPECT_EQ(exec, g_rt.last_instantiated);
        EXPECT_EQ(stream, static_cast<cudaStream_t>(0)) << "the graph runs where the uncaptured step ran";
      }
      EXPECT_DOUBLE_EQ(t, kSteps * rk4.get_dt());
      EXPECT_TRUE(g_rt.live_graphs.empty()) << "the captured graph is destroyed once instantiated";
      EXPECT_EQ(g_rt.live_execs.size(), 1u);
    }
    EXPECT_EQ(g_rt.live_streams, streams_before) << "the capture stream is destroyed with the timestepper";
    EXPECT_TRUE(g_rt.live_execs.empty()) << "the executable graph is destroyed with the timestepper";
  }
  EXPECT_EQ(g_rt.invalid_destroys, 0u);
  EXPECT_TRUE(g_rt.live_ptrs.empty());
  EXPECT_TRUE(g_rt.live_streams.empty());
  EXPECT_TRUE(g_rt.live_events.empty());
}

TEST(B6StepGraphHost, ChangedDtRunsUncapturedThenIsRecordedWithTheNewDt) {
  g_rt = Runtime{};
  {
    RunObjects s;
    const int ns = s.grids->Nspecies;
    StreamLinear linear(true);
    StreamSolver solver(true);
    RungeKutta4 rk4(&linear, nullptr, &solver, &s.pars, s.grids, nullptr, nullptr, s.pars.dt);

    double t = 0.;
    for (int step = 0; step < 3; ++step) ASSERT_TRUE(rk4.advance(&t, s.state.data(), nullptr));  // run, record, replay
    const double dt1 = rk4.get_dt();
    const cudaGraphExec_t exec1 = g_rt.last_instantiated;
    ASSERT_EQ(rk4.step_captures(), 1);
    ASSERT_EQ(g_rt.graph_launches.size(), 2u);

    linear.omega = 200.0;  // set_timestep: dt = cfl_fac cfl / omega, halved
    ASSERT_TRUE(rk4.advance(&t, s.state.data(), nullptr));  // a new dt: uncaptured
    const double dt2 = rk4.get_dt();
    ASSERT_NE(dt2, dt1);
    EXPECT_EQ(rk4.step_captures(), 1);
    EXPECT_EQ(g_rt.graph_launches.size(), 2u) << "a step with a new dt does not replay the old graph";
    ASSERT_TRUE(rk4.advance(&t, s.state.data(), nullptr));  // the new dt again: recorded with it
    ASSERT_TRUE(rk4.advance(&t, s.state.data(), nullptr));  // and replayed
    EXPECT_EQ(rk4.step_captures(), 2);
    EXPECT_EQ(g_rt.begin_captures, 2);

    // rhs calls: step 0 (dt1, stream 0), record 1 (dt1), step 3 (dt2, stream 0), record 2 (dt2)
    ASSERT_EQ(linear.calls.size(), static_cast<size_t>(16 * ns));
    for (int i = 0; i < 16 * ns; ++i) {
      const int part = i / (4 * ns);
      EXPECT_EQ(linear.calls[i].dt, part < 2 ? dt1 : dt2) << "call " << i;
      EXPECT_EQ(linear.calls[i].in_capture, part == 1 || part == 3) << "call " << i;
    }

    // the old graph is destroyed; steps 4-5 run the new one
    ASSERT_EQ(g_rt.graph_launches.size(), 4u);
    EXPECT_EQ(g_rt.graph_launches[1].first, exec1);
    EXPECT_NE(g_rt.graph_launches[2].first, exec1);
    EXPECT_EQ(g_rt.graph_launches[2].first, g_rt.last_instantiated);
    EXPECT_EQ(g_rt.graph_launches[3].first, g_rt.last_instantiated);
    EXPECT_EQ(g_rt.live_execs.count(exec1), 0u);
    EXPECT_EQ(g_rt.live_execs.size(), 1u);
    EXPECT_DOUBLE_EQ(t, 3 * dt1 + 3 * dt2);
  }
  EXPECT_EQ(g_rt.invalid_destroys, 0u);
  EXPECT_TRUE(g_rt.live_execs.empty());
}

TEST(B6StepGraphHost, ChangedStateArrayRunsUncapturedThenIsRecordedAgain) {
  g_rt = Runtime{};
  {
    RunObjects s;
    StreamLinear linear(true);
    StreamSolver solver(true);
    RungeKutta4 rk4(&linear, nullptr, &solver, &s.pars, s.grids, nullptr, nullptr, s.pars.dt);
    std::vector<MomentsG*> other(s.state);  // the same objects in another array

    double t = 0.;
    ASSERT_TRUE(rk4.advance(&t, s.state.data(), nullptr));
    ASSERT_TRUE(rk4.advance(&t, s.state.data(), nullptr));
    EXPECT_EQ(rk4.step_captures(), 1);
    ASSERT_TRUE(rk4.advance(&t, other.data(), nullptr));
    EXPECT_EQ(rk4.step_captures(), 1);
    EXPECT_EQ(g_rt.graph_launches.size(), 1u);
    ASSERT_TRUE(rk4.advance(&t, other.data(), nullptr));
    EXPECT_EQ(rk4.step_captures(), 2);
    EXPECT_EQ(g_rt.graph_launches.size(), 2u);
  }
  EXPECT_EQ(g_rt.invalid_destroys, 0u);
}

TEST(B6StepGraphHost, ChangedFieldArrayRunsUncapturedThenIsRecordedWithTheNewFields) {
  g_rt = Runtime{};
  {
    RunObjects s;
    const int ns = s.grids->Nspecies;
    Fields fields_a(&s.pars, s.grids), fields_b(&s.pars, s.grids);  // two Fields objects: two sets of field buffers
    StreamLinear linear(true);
    StreamSolver solver(true);
    RungeKutta4 rk4(&linear, nullptr, &solver, &s.pars, s.grids, nullptr, nullptr, s.pars.dt);

    double t = 0.;
    // run, record, replay on fields_a
    for (int step = 0; step < 3; ++step) ASSERT_TRUE(rk4.advance(&t, s.state.data(), &fields_a));
    ASSERT_EQ(rk4.step_captures(), 1);
    const cudaGraphExec_t exec_a = g_rt.last_instantiated;
    ASSERT_TRUE(rk4.advance(&t, s.state.data(), &fields_b));  // the same dt and state, other fields: uncaptured
    EXPECT_EQ(rk4.step_captures(), 1);
    EXPECT_EQ(g_rt.graph_launches.size(), 2u) << "a step on other fields does not replay the graph of the old ones";
    ASSERT_TRUE(rk4.advance(&t, s.state.data(), &fields_b));  // recorded for the new fields
    ASSERT_TRUE(rk4.advance(&t, s.state.data(), &fields_b));  // and replayed
    EXPECT_EQ(rk4.step_captures(), 2);

    // rhs calls: step 0 and record 1 on fields_a; step 3 (stream 0) and record 2 on fields_b
    ASSERT_EQ(linear.calls.size(), static_cast<size_t>(16 * ns));
    for (int i = 0; i < 16 * ns; ++i) {
      const int part = i / (4 * ns);
      EXPECT_EQ(linear.calls[i].fields, part < 2 ? &fields_a : &fields_b) << "call " << i;
      EXPECT_EQ(linear.calls[i].in_capture, part == 1 || part == 3) << "call " << i;
    }
    ASSERT_EQ(g_rt.graph_launches.size(), 4u);
    EXPECT_NE(g_rt.graph_launches[2].first, exec_a);
    EXPECT_EQ(g_rt.graph_launches[3].first, g_rt.last_instantiated);
    EXPECT_EQ(g_rt.live_execs.count(exec_a), 0u);
  }
  EXPECT_EQ(g_rt.invalid_destroys, 0u);
  EXPECT_TRUE(g_rt.live_execs.empty());
  EXPECT_TRUE(g_rt.live_ptrs.empty());
}

// The calls one stepper makes per step (nspecies ns): RungeKutta3 has three stages and field solves, RungeKutta4 four
struct StepCalls {
  size_t nlps_add, nlps, rhs, solves, kernels, memsets;
};

enum class Scheme { rk3, rk4 };

StepCalls calls_per_step(Scheme scheme, bool nonlinear, size_t ns) {
  if (scheme == Scheme::rk4) {
    // stage passes 3 ns, the final update's adds 2 ns (with a nonlinear term) or one pass (without); zeros 4 ns
    return nonlinear ? StepCalls{3 * ns, ns, 4 * ns, 4, 5 * ns, 4 * ns} : StepCalls{0, 0, 4 * ns, 4, 4 * ns, 4 * ns};
  }
  // the stage passes 3 ns; without a nonlinear term each stage also zeroes Rhs and copies G into Gnew through it
  return nonlinear ? StepCalls{3 * ns, 0, 3 * ns, 3, 3 * ns, 3 * ns} : StepCalls{0, 0, 3 * ns, 3, 6 * ns, 6 * ns};
}

// One stepper of either scheme on the run's objects; the methods the tests use are not virtual in Timestepper
struct AnyStepper {
  AnyStepper(Scheme scheme, Linear* linear, Nonlinear* nonlinear, Solver* solver, RunObjects& s, Forcing* forcing,
             ExB* exb) {
    if (scheme == Scheme::rk3)
      rk3 = new RungeKutta3(linear, nonlinear, solver, &s.pars, s.grids, forcing, exb, s.pars.dt);
    else
      rk4 = new RungeKutta4(linear, nonlinear, solver, &s.pars, s.grids, forcing, exb, s.pars.dt);
  }
  ~AnyStepper() {
    delete rk3;
    delete rk4;
  }
  bool advance(double* t, MomentsG** G, Fields* f) { return rk3 ? rk3->advance(t, G, f) : rk4->advance(t, G, f); }
  int step_captures() const { return rk3 ? rk3->step_captures() : rk4->step_captures(); }
  double get_dt() { return rk3 ? rk3->get_dt() : rk4->get_dt(); }
  RungeKutta3* rk3 = nullptr;
  RungeKutta4* rk4 = nullptr;
};

TEST(B6StepGraphHost, FixedDtStepIsRecordedOnceOnTheCaptureStream) {
  struct Case {
    const char* what;
    Scheme scheme;
    bool nonlinear;
  };
  const Case cases[] = {
      {"rk3, nonlinear term", Scheme::rk3, true},
      {"rk3, no nonlinear term", Scheme::rk3, false},
      {"rk4, nonlinear term", Scheme::rk4, true},
  };
  for (const Case& c : cases) {
    g_rt = Runtime{};
    {
      RunObjects s("", true);
      ASSERT_TRUE(s.pars.fixed_dt) << c.what;
      const size_t ns = static_cast<size_t>(s.grids->Nspecies);
      const StepCalls per_step = calls_per_step(c.scheme, c.nonlinear, ns);
      StreamLinear linear(true);
      StreamSolver solver(true);
      StreamNonlinear nonlinear(true);
      {
        AnyStepper rk(c.scheme, &linear, c.nonlinear ? &nonlinear : nullptr, &solver, s, nullptr, nullptr);
        const std::map<cudaStream_t, unsigned int> streams_built = g_rt.live_streams;
        const size_t kernels_built = g_rt.kernel_streams_outside.size();
        const size_t memsets_built = g_rt.memset_streams_outside.size();

        // step 0: a new key, uncaptured, every call on stream 0
        double t = 0.;
        ASSERT_TRUE(rk.advance(&t, s.state.data(), nullptr)) << c.what;
        EXPECT_EQ(rk.step_captures(), 0) << c.what;
        EXPECT_EQ(g_rt.live_streams, streams_built) << c.what << ": no CUDA resource before the first record";
        EXPECT_TRUE(g_rt.graph_launches.empty()) << c.what;
        ASSERT_EQ(nonlinear.calls.size(), per_step.nlps_add + per_step.nlps) << c.what;
        ASSERT_EQ(linear.calls.size(), per_step.rhs) << c.what;
        ASSERT_EQ(solver.calls.size(), per_step.solves) << c.what;
        for (const NlCall& n : nonlinear.calls) {
          EXPECT_EQ(n.stream, static_cast<cudaStream_t>(0)) << c.what;
          EXPECT_FALSE(n.in_capture) << c.what;
        }
        for (const RhsCall& r : linear.calls) EXPECT_EQ(r.stream, static_cast<cudaStream_t>(0)) << c.what;
        for (const SolveCall& r : solver.calls) EXPECT_EQ(r.stream, static_cast<cudaStream_t>(0)) << c.what;
        EXPECT_EQ(g_rt.kernel_streams_outside.size() - kernels_built, per_step.kernels) << c.what;
        EXPECT_EQ(g_rt.memset_streams_outside.size() - memsets_built, per_step.memsets) << c.what;

        // steps 1-3: the same dt and arrays; recorded once (step 1), then replayed
        for (int step = 1; step < kSteps; ++step) ASSERT_TRUE(rk.advance(&t, s.state.data(), nullptr)) << c.what;
        EXPECT_EQ(rk.step_captures(), 1) << c.what;
        EXPECT_EQ(g_rt.begin_captures, 1) << c.what;
        std::vector<std::pair<cudaStream_t, unsigned int>> created;
        for (const auto& entry : g_rt.live_streams)
          if (streams_built.count(entry.first) == 0) created.push_back(entry);
        ASSERT_EQ(created.size(), 1u) << c.what << ": one capture stream";
        const cudaStream_t capture_stream = created[0].first;
        EXPECT_EQ(created[0].second, static_cast<unsigned int>(cudaStreamDefault)) << c.what;

        // the recording issued the step once more, every call inside the capture on the capture stream
        ASSERT_EQ(nonlinear.calls.size(), 2 * (per_step.nlps_add + per_step.nlps)) << c.what;
        size_t adds = 0;
        for (size_t i = per_step.nlps_add + per_step.nlps; i < nonlinear.calls.size(); ++i) {
          EXPECT_TRUE(nonlinear.calls[i].in_capture) << c.what << ", nonlinear call " << i;
          EXPECT_EQ(nonlinear.calls[i].stream, capture_stream) << c.what << ", nonlinear call " << i;
          adds += nonlinear.calls[i].add;
        }
        EXPECT_EQ(adds, per_step.nlps_add) << c.what;
        ASSERT_EQ(linear.calls.size(), 2 * per_step.rhs) << c.what;
        for (size_t i = per_step.rhs; i < linear.calls.size(); ++i) {
          EXPECT_TRUE(linear.calls[i].in_capture) << c.what << ", rhs call " << i;
          EXPECT_EQ(linear.calls[i].stream, capture_stream) << c.what << ", rhs call " << i;
          EXPECT_EQ(linear.calls[i].dt, s.pars.dt) << c.what << ": the fixed dt";
        }
        ASSERT_EQ(solver.calls.size(), 2 * per_step.solves) << c.what;
        for (size_t i = per_step.solves; i < solver.calls.size(); ++i) {
          EXPECT_TRUE(solver.calls[i].in_capture) << c.what << ", solve " << i;
          EXPECT_EQ(solver.calls[i].stream, capture_stream) << c.what << ", solve " << i;
        }
        EXPECT_EQ(g_rt.kernel_streams_in_capture.size(), per_step.kernels) << c.what;
        for (cudaStream_t st : g_rt.kernel_streams_in_capture) EXPECT_EQ(st, capture_stream) << c.what;
        EXPECT_EQ(g_rt.memset_streams_in_capture.size(), per_step.memsets) << c.what;
        for (cudaStream_t st : g_rt.memset_streams_in_capture) EXPECT_EQ(st, capture_stream) << c.what;

        // nothing more outside it: steps 1-3 are one graph launch each, on the legacy default stream
        EXPECT_EQ(g_rt.kernel_streams_outside.size(), kernels_built + per_step.kernels) << c.what;
        EXPECT_EQ(g_rt.memset_streams_outside.size(), memsets_built + per_step.memsets) << c.what;
        ASSERT_EQ(g_rt.graph_launches.size(), static_cast<size_t>(kSteps - 1)) << c.what;
        for (const auto& [exec, stream] : g_rt.graph_launches) {
          EXPECT_EQ(exec, g_rt.last_instantiated) << c.what;
          EXPECT_EQ(stream, static_cast<cudaStream_t>(0)) << c.what;
        }
        EXPECT_EQ(rk.get_dt(), static_cast<double>(s.pars.dt)) << c.what << ": fixed_dt keeps the input dt";
        EXPECT_DOUBLE_EQ(t, kSteps * rk.get_dt()) << c.what;
        EXPECT_TRUE(g_rt.live_graphs.empty()) << c.what;
        EXPECT_EQ(g_rt.live_execs.size(), 1u) << c.what;
      }
      EXPECT_TRUE(g_rt.live_execs.empty()) << c.what;
    }
    EXPECT_EQ(g_rt.invalid_destroys, 0u) << c.what;
    EXPECT_TRUE(g_rt.live_ptrs.empty()) << c.what;
    EXPECT_TRUE(g_rt.live_streams.empty()) << c.what;
  }
}

TEST(B6StepGraphHost, AdaptiveDtOnTheDeviceIsRecordedOnceAndReadBackAfterEachStep) {
  struct Case {
    const char* what;
    Scheme scheme;
    bool nonlinear;
  };
  const Case cases[] = {
      {"rk3, nonlinear term", Scheme::rk3, true},
      {"rk3, no nonlinear term", Scheme::rk3, false},
      {"rk4, nonlinear term", Scheme::rk4, true},
  };
  for (const Case& c : cases) {
    g_rt = Runtime{};
    g_rt.device_dts = {0.0110, 0.0125, 0.0093, 0.0141};  // the device's dt at steps 0-3 (kSteps)
    ASSERT_EQ(g_rt.device_dts.size(), static_cast<size_t>(kSteps));
    {
      RunObjects s;
      ASSERT_FALSE(s.pars.fixed_dt) << c.what;
      const size_t ns = static_cast<size_t>(s.grids->Nspecies);
      StepCalls per_step = calls_per_step(c.scheme, c.nonlinear, ns);
      per_step.kernels += 1;  // the dt kernel
      StreamLinear linear(true);
      StreamSolver solver(true);
      StreamNonlinear nonlinear(true, true);
      {
        AnyStepper rk(c.scheme, &linear, c.nonlinear ? &nonlinear : nullptr, &solver, s, nullptr, nullptr);
        ASSERT_EQ(g_rt.live_pinned.size(), 1u) << c.what << ": StepDt's pinned double";
        const std::map<cudaStream_t, unsigned int> streams_built = g_rt.live_streams;
        const size_t kernels_built = g_rt.kernel_streams_outside.size();
        const size_t memsets_built = g_rt.memset_streams_outside.size();
        const size_t outside_built = g_rt.outside.size();

        // step 0: uncaptured on stream 0: the CFL reduction (with a nonlinear term) and the dt kernel, the copy and the
        // event record, then the stages; the host waits on the event after the step is issued
        double t = 0.;
        ASSERT_TRUE(rk.advance(&t, s.state.data(), nullptr)) << c.what;
        EXPECT_EQ(rk.step_captures(), 0) << c.what;
        EXPECT_EQ(rk.get_dt(), g_rt.device_dts[0]) << c.what << ": dt is the device's, read back";
        EXPECT_EQ(t, g_rt.device_dts[0]) << c.what;
        EXPECT_EQ(g_rt.outside.substr(outside_built),
                  std::string("KCR") + std::string(per_step.kernels - 1, 'K') + "W")
            << c.what << ": the dt kernel, its copy and record, the stages, then the host's wait";
        ASSERT_EQ(g_rt.copies.size(), 1u) << c.what;
        EXPECT_EQ(g_rt.copies[0].kind, cudaMemcpyDeviceToHost) << c.what;
        EXPECT_EQ(g_rt.copies[0].stream, static_cast<cudaStream_t>(0)) << c.what;
        ASSERT_EQ(g_rt.records.size(), 1u) << c.what;
        EXPECT_EQ(g_rt.records[0].flags, static_cast<unsigned int>(cudaEventRecordDefault))
            << c.what << ": an ordinary record outside a capture";
        EXPECT_EQ(g_rt.records[0].stream, static_cast<cudaStream_t>(0)) << c.what;
        ASSERT_EQ(g_rt.event_waits.size(), 1u) << c.what;
        EXPECT_EQ(g_rt.event_waits[0], g_rt.records[0].event) << c.what;
        if (c.nonlinear) {
          ASSERT_EQ(nonlinear.cfl_calls.size(), 1u) << c.what;
          EXPECT_EQ(nonlinear.cfl_calls[0].stream, static_cast<cudaStream_t>(0)) << c.what;
          EXPECT_EQ(nonlinear.cfl_calls[0].kernels_before, kernels_built) << c.what << ": before the dt kernel";
        }
        ASSERT_EQ(linear.calls.size(), per_step.rhs) << c.what;
        const double* dt_at = linear.calls[0].dt_at;
        ASSERT_NE(dt_at, nullptr) << c.what << ": rhs reads dt in device memory";
        for (const RhsCall& r : linear.calls) EXPECT_EQ(r.dt_at, dt_at) << c.what;
        for (const NlCall& n : nonlinear.calls)
          if (n.add) EXPECT_TRUE(n.add_on_device) << c.what << ": the NL stage add's coefficients on the device";
        EXPECT_EQ(g_rt.kernel_streams_outside.size() - kernels_built, per_step.kernels) << c.what;
        EXPECT_EQ(g_rt.memset_streams_outside.size() - memsets_built, per_step.memsets) << c.what;

        // steps 1-3: dt changes at every step, yet the step is recorded once (step 1) and replayed
        for (int step = 1; step < kSteps; ++step) {
          ASSERT_TRUE(rk.advance(&t, s.state.data(), nullptr)) << c.what;
          EXPECT_EQ(rk.get_dt(), g_rt.device_dts[step]) << c.what << ", step " << step;
        }
        EXPECT_EQ(rk.step_captures(), 1) << c.what;
        EXPECT_EQ(g_rt.begin_captures, 1) << c.what;
        std::vector<cudaStream_t> created;
        for (const auto& entry : g_rt.live_streams)
          if (streams_built.count(entry.first) == 0) created.push_back(entry.first);
        ASSERT_EQ(created.size(), 1u) << c.what;
        const cudaStream_t capture_stream = created[0];

        // the recording: the dt work and every call of the step on the capture stream
        ASSERT_EQ(g_rt.copies.size(), 2u) << c.what;
        EXPECT_TRUE(g_rt.copies[1].in_capture) << c.what;
        EXPECT_EQ(g_rt.copies[1].stream, capture_stream) << c.what;
        ASSERT_EQ(g_rt.records.size(), 2u) << c.what;
        EXPECT_TRUE(g_rt.records[1].in_capture) << c.what;
        EXPECT_EQ(g_rt.records[1].stream, capture_stream) << c.what;
        EXPECT_EQ(g_rt.records[1].flags, static_cast<unsigned int>(cudaEventRecordExternal))
            << c.what << ": an event record node, which each launch records";
        if (c.nonlinear) {
          ASSERT_EQ(nonlinear.cfl_calls.size(), 2u) << c.what;
          EXPECT_TRUE(nonlinear.cfl_calls[1].in_capture) << c.what;
          EXPECT_EQ(nonlinear.cfl_calls[1].stream, capture_stream) << c.what;
          EXPECT_EQ(nonlinear.cfl_calls[1].kernels_before, 0u) << c.what << ": first in the recorded step";
        }
        EXPECT_EQ(g_rt.kernel_streams_in_capture.size(), per_step.kernels) << c.what;
        for (cudaStream_t st : g_rt.kernel_streams_in_capture) EXPECT_EQ(st, capture_stream) << c.what;
        EXPECT_EQ(g_rt.memset_streams_in_capture.size(), per_step.memsets) << c.what;
        ASSERT_EQ(linear.calls.size(), 2 * per_step.rhs) << c.what;
        for (size_t i = per_step.rhs; i < linear.calls.size(); ++i) {
          EXPECT_TRUE(linear.calls[i].in_capture) << c.what;
          EXPECT_EQ(linear.calls[i].stream, capture_stream) << c.what;
          EXPECT_EQ(linear.calls[i].dt_at, dt_at) << c.what;
        }
        EXPECT_EQ(nonlinear.host_frequency_calls, 0) << c.what << ": no CFL maxima read on the host";
        EXPECT_EQ(linear.frequency_calls, 2) << c.what << ": the linear frequencies at each issue (step 0, record)";

        // replays: one graph launch, then one wait, per step, and nothing else issued
        EXPECT_EQ(g_rt.outside.substr(outside_built + per_step.kernels + 3), "LWLWLW") << c.what;
        double sum = 0.;
        for (double dt : g_rt.device_dts) sum += dt;
        EXPECT_EQ(t, sum) << c.what << ": t sums the read-back dts in order";
      }
      EXPECT_TRUE(g_rt.live_execs.empty()) << c.what;
      EXPECT_TRUE(g_rt.live_pinned.empty()) << c.what << ": StepDt frees its pinned memory";
    }
    EXPECT_EQ(g_rt.invalid_destroys, 0u) << c.what;
    EXPECT_TRUE(g_rt.live_ptrs.empty()) << c.what;
    EXPECT_TRUE(g_rt.live_streams.empty()) << c.what;
    EXPECT_TRUE(g_rt.live_events.empty()) << c.what;
  }
}

// One configuration that fails exactly one condition of the graph path
struct Fallback {
  const char* why;
  Scheme scheme;
  bool fixed_dt;
  bool linear_capturable, solver_capturable, nonlinear, nonlinear_capturable, forcing, exb;
  int nprocs;
  bool cfl_capturable = true;
};

TEST(B6StepGraphHost, EveryOtherConfigurationRunsTheStepAsIssuedOnStreamZero) {
  const Fallback cases[] = {
      // part 1 (rk4, adaptive dt)
      {"rk4: linear operator not capturable", Scheme::rk4, false, false, true, false, false, false, false, 1},
      {"rk4: field solve not capturable", Scheme::rk4, false, true, false, false, false, false, false, 1},
      {"rk4: forcing", Scheme::rk4, false, true, true, false, false, true, false, 1},
      {"rk4: ExB shear", Scheme::rk4, false, true, true, false, false, false, true, 1},
      {"rk4: two ranks", Scheme::rk4, false, true, true, false, false, false, false, 2},
      // part 2a
      {"rk4, fixed dt: nonlinear term not capturable", Scheme::rk4, true, true, true, true, false, false, false, 1},
      {"rk3, fixed dt: nonlinear term not capturable", Scheme::rk3, true, true, true, true, false, false, false, 1},
      {"rk3, fixed dt: linear operator not capturable", Scheme::rk3, true, false, true, true, true, false, false, 1},
      {"rk3, fixed dt: field solve not capturable", Scheme::rk3, true, true, false, true, true, false, false, 1},
      {"rk3, fixed dt: forcing", Scheme::rk3, true, true, true, true, true, true, false, 1},
      {"rk3, fixed dt: ExB shear", Scheme::rk3, true, true, true, true, true, false, true, 1},
      {"rk3, fixed dt: two ranks", Scheme::rk3, true, true, true, true, true, false, false, 2},
      // part 2b: adaptive dt
      {"rk4: adaptive dt, CFL maxima not reducible on a stream", Scheme::rk4, false, true, true, true, true, false,
       false, 1, false},
      {"rk3: adaptive dt, CFL maxima not reducible on a stream", Scheme::rk3, false, true, true, true, true, false,
       false, 1, false},
      {"rk3: adaptive dt, nonlinear term not capturable", Scheme::rk3, false, true, true, true, false, false, false,
       1},
      {"rk3: adaptive dt, linear operator not capturable", Scheme::rk3, false, false, true, false, false, false, false,
       1},
      {"rk3: adaptive dt, forcing", Scheme::rk3, false, true, true, true, true, true, false, 1},
      {"rk3: adaptive dt, ExB shear", Scheme::rk3, false, true, true, true, true, false, true, 1},
      {"rk3: adaptive dt, two ranks", Scheme::rk3, false, true, true, true, true, false, false, 2},
      {"rk4: adaptive dt, nonlinear, forcing", Scheme::rk4, false, true, true, true, true, true, false, 1},
      {"rk4: adaptive dt, nonlinear term not capturable", Scheme::rk4, false, true, true, true, false, false, false,
       1},
      {"rk4: adaptive dt, nonlinear, linear operator not capturable", Scheme::rk4, false, false, true, true, true, false,
       false, 1},
      {"rk4: adaptive dt, nonlinear, field solve not capturable", Scheme::rk4, false, true, false, true, true, false,
       false, 1},
      {"rk4: adaptive dt, nonlinear, ExB shear", Scheme::rk4, false, true, true, true, true, false, true, 1},
      {"rk4: adaptive dt, nonlinear, two ranks", Scheme::rk4, false, true, true, true, true, false, false, 2},
  };
  for (const Fallback& c : cases) {
    g_rt = Runtime{};
    {
      RunObjects s(c.exb ? " ExBshear = true\n g_exb = 0.05\n" : "", c.fixed_dt);
      ASSERT_EQ(s.pars.ExBshear, c.exb) << c.why;
      ASSERT_EQ(s.pars.fixed_dt, c.fixed_dt) << c.why;
      s.grids->nprocs = c.nprocs;  // nprocs_m stays 1: no ghost exchange, as on a species split
      const size_t ns = static_cast<size_t>(s.grids->Nspecies);
      const StepCalls per_step = calls_per_step(c.scheme, c.nonlinear, ns);
      StreamLinear linear(c.linear_capturable);
      StreamSolver solver(c.solver_capturable);
      StreamNonlinear nonlinear(c.nonlinear_capturable, c.cfl_capturable);
      NoopForcing forcing;
      NoopExB exb;
      {
        AnyStepper rk(c.scheme, &linear, c.nonlinear ? &nonlinear : nullptr, &solver, s, c.forcing ? &forcing : nullptr,
                      c.exb ? &exb : nullptr);
        const size_t streams_built = g_rt.live_streams.size();  // with the stage buffers'
        EXPECT_TRUE(g_rt.live_pinned.empty()) << c.why << ": no StepDt";
        double t = 0.;
        for (int step = 0; step < kSteps; ++step) ASSERT_TRUE(rk.advance(&t, s.state.data(), nullptr)) << c.why;
        EXPECT_TRUE(g_rt.copies.empty() && g_rt.records.empty() && g_rt.event_waits.empty()) << c.why;
        EXPECT_TRUE(nonlinear.cfl_calls.empty()) << c.why;
        if (!c.fixed_dt && c.nonlinear)
          EXPECT_EQ(nonlinear.host_frequency_calls, kSteps) << c.why << ": dt from the CFL maxima read on the host";
        for (const RhsCall& r : linear.calls) EXPECT_EQ(r.dt_at, nullptr) << c.why << ": dt by value";

        EXPECT_EQ(rk.step_captures(), 0) << c.why;
        EXPECT_EQ(g_rt.begin_captures, 0) << c.why;
        EXPECT_TRUE(g_rt.graph_launches.empty()) << c.why;
        EXPECT_EQ(g_rt.live_streams.size(), streams_built) << c.why << ": no capture stream";
        ASSERT_EQ(linear.calls.size(), kSteps * per_step.rhs) << c.why;
        for (const RhsCall& r : linear.calls) {
          EXPECT_EQ(r.stream, static_cast<cudaStream_t>(0)) << c.why;
          EXPECT_FALSE(r.in_capture) << c.why;
        }
        ASSERT_EQ(solver.calls.size(), kSteps * per_step.solves) << c.why;
        for (const SolveCall& r : solver.calls) EXPECT_EQ(r.stream, static_cast<cudaStream_t>(0)) << c.why;
        ASSERT_EQ(nonlinear.calls.size(), kSteps * (per_step.nlps_add + per_step.nlps)) << c.why;
        for (const NlCall& n : nonlinear.calls) {
          EXPECT_EQ(n.stream, static_cast<cudaStream_t>(0)) << c.why;
          EXPECT_FALSE(n.in_capture) << c.why;
        }
        for (cudaStream_t st : g_rt.kernel_streams_outside) EXPECT_EQ(st, static_cast<cudaStream_t>(0)) << c.why;
        for (cudaStream_t st : g_rt.memset_streams_outside) EXPECT_EQ(st, static_cast<cudaStream_t>(0)) << c.why;
      }
      s.grids->nprocs = 1;
    }
    EXPECT_EQ(g_rt.invalid_destroys, 0u) << c.why;
    EXPECT_TRUE(g_rt.live_streams.empty()) << c.why;
  }
}

}  // namespace
#endif  // !__HIPCC__ && !__CUDA_ARCH__

#if defined(__HIPCC__)
TEST(B6StepGraphHost, CudaOnly) { GTEST_SKIP() << "test_b6_step_graph_host interposes the CUDA runtime only"; }
#endif

int main(int argc, char* argv[]) {
  setenv("CUDA_VISIBLE_DEVICES", "", 1);
  ::testing::InitGoogleTest(&argc, argv);
  return RUN_ALL_TESTS();
}
