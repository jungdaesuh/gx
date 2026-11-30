// Host-only contract tests for Track 1B (multi-GPU overlap + NCCL CUDA Graph capture, APP-10):
//   1. Exhaustive verification of hermite_interior_range and conservation_terms_reads_ghosts across all valid
//      (nm_glob, nprocs_m, radius, nl, m_ghost) configurations: strict ghost-free interior, disjoint union with
//      boundary, and exact agreement with device_funcs.cu::conservation_terms.
//   2. Multi-rank RK3 and RK4 (nprocs_s > 1 and nprocs_m > 1, use_NCCL = true): StepGraph captures with
//      cudaStreamCaptureModeThreadLocal after draining stream 0, records exchange_ready on capture_stream_, forks
//      syncStream for ncclGroupStart/ncclSend/ncclRecv/ncclGroupEnd, joins syncStream back via cudaStreamWaitEvent
//      with ZERO host cudaStreamSynchronize(syncStream), routes Solver_GK ncclAllReduce/ncclBroadcast onto
//      capture_stream_, replays on capture_stream_, and synchronizes capture_stream_ before teardown destroy.
//   3. Opt-out / safety gates: GX_MGPU_GRAPH=0 disables multi-rank capture (while single-rank still captures),
//      use_NCCL = false disables multi-rank capture, GX_MGPU_OVERLAP=0 restores host wait_sync on stream 0 outside
//      capture while remaining device-event-ordered inside capture.
//   4. Capture failure fallback: failures in cudaStreamBeginCapture, cudaStreamEndCapture
//      (cudaErrorStreamCaptureInvalidated), and cudaGraphInstantiateWithFlags disable capture cleanly, leak zero
//      handles, and immediately execute uncaptured on stream 0.
#include <gtest/gtest.h>

#if !defined(__CUDA_ARCH__) && !defined(__HIP_DEVICE_COMPILE__)

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <set>
#include <string>
#include <unistd.h>
#include <utility>
#include <vector>

#include "gpu_defs.h"
#include "grids.h"
#include "linear.h"
#include "moments.h"
#include "parameters.h"
#include "solver.h"
#include "step_graph.h"
#include "timestepper.h"

namespace {

struct EnvGuard {
  std::string name;
  bool had = false;
  std::string old_val;

  EnvGuard(const char* n, const char* v) : name(n) {
    if (const char* cur = std::getenv(n)) {
      had = true;
      old_val = cur;
    }
    if (v) setenv(n, v, 1);
    else unsetenv(n);
  }
  ~EnvGuard() {
    if (had) setenv(name.c_str(), old_val.c_str(), 1);
    else unsetenv(name.c_str());
  }
};

struct Runtime {
  uintptr_t next_handle = 0x2000;
  std::set<void*> live_ptrs;
  std::set<void*> live_pinned;
  std::map<cudaStream_t, unsigned int> live_streams;
  std::set<cudaEvent_t> live_events;
  std::set<cudaGraph_t> live_graphs;
  std::set<cudaGraphExec_t> live_execs;
  size_t invalid_destroys = 0;

  cudaStream_t capturing = nullptr;
  std::vector<cudaStreamCaptureMode> capture_modes;
  int begin_captures = 0;
  std::vector<cudaStream_t> stream_syncs;
  std::vector<std::pair<cudaEvent_t, cudaStream_t>> event_records;
  std::vector<std::pair<cudaStream_t, cudaEvent_t>> stream_waits;
  std::vector<std::pair<cudaGraphExec_t, cudaStream_t>> graph_launches;
  cudaGraphExec_t last_instantiated = nullptr;

  // NCCL tracking
  size_t nccl_group_starts = 0;
  size_t nccl_group_ends = 0;
  std::vector<cudaStream_t> nccl_p2p_streams;
  std::vector<cudaStream_t> nccl_allreduce_streams;
  std::vector<cudaStream_t> nccl_broadcast_streams;

  // StepDt pinned dt simulation
  std::vector<double> device_dts;
  size_t device_dt_next = 0;

  // Failure injection hooks
  cudaError_t fail_begin_capture = cudaSuccess;
  cudaError_t fail_end_capture = cudaSuccess;
  cudaError_t fail_instantiate = cudaSuccess;
  cudaError_t fail_graph_destroy = cudaSuccess;
  cudaError_t fail_graph_exec_destroy = cudaSuccess;
  cudaError_t fail_stream_sync_nonnull = cudaSuccess;
  cudaError_t fail_stream_is_capturing = cudaSuccess;
  bool override_post_capture_status = false;
  cudaStreamCaptureStatus forced_post_capture_status = cudaStreamCaptureStatusNone;
  cudaError_t fail_event_record_in_capture = cudaSuccess;
  cudaError_t fail_stream_wait_in_capture = cudaSuccess;
  ncclResult_t fail_nccl_p2p_in_capture = ncclSuccess;
  ncclResult_t fail_nccl_coll_in_capture = ncclSuccess;
  ncclResult_t fail_nccl_group_end_in_capture = ncclSuccess;
  bool teardown_synced_before_exec_destroy = false;
  cudaStream_t last_synced_stream = nullptr;
};

Runtime g_rt;

template <typename H>
H new_handle() {
  g_rt.next_handle += 0x10;
  return reinterpret_cast<H>(g_rt.next_handle);
}

struct DeckFile {
  std::string path;
  std::string stem;
  explicit DeckFile(const std::string& body) {
    char tmpl[] = "/tmp/gx_mgpu_opt_host_XXXXXX.in";
    const int fd = mkstemps(tmpl, 3);
    EXPECT_GE(fd, 0);
    if (fd >= 0) {
      const ssize_t w = write(fd, body.data(), body.size());
      EXPECT_EQ(w, static_cast<ssize_t>(body.size()));
      close(fd);
    }
    path = tmpl;
    stem = path.substr(0, path.size() - 3);
  }
  ~DeckFile() {
    if (!path.empty()) std::remove(path.c_str());
  }
  char* name() { return stem.data(); }
};

std::string make_deck(int nhermite, int nlaguerre, int nspecies, bool fixed_dt) {
  std::string s =
      " debug = false\n"
      "[Dimensions]\n"
      " ntheta = 4\n nperiod = 1\n ny = 8\n nx = 8\n"
      " nhermite = " + std::to_string(nhermite) + "\n"
      " nlaguerre = " + std::to_string(nlaguerre) + "\n"
      " nspecies = " + std::to_string(nspecies) + "\n"
      "[Domain]\n y0 = 10.0\n boundary = \"linked\"\n"
      "[Physics]\n beta = 0.01\n nonlinear_mode = false\n"
      "[Time]\n t_max = 10.0\n dt = 0.01\n cfl = 0.9\n scheme = \"rk3\"\n"
      " fixed_dt = " + std::string(fixed_dt ? "true" : "false") + "\n"
      "[Geometry]\n geo_option = \"s-alpha\"\n shat = 0.8\n qinp = 1.4\n eps = 0.18\n"
      "[Dissipation]\n closure_model = \"none\"\n hypercollisions = false\n hyper = false\n"
      "[species]\n";
  if (nspecies == 1) {
    s += " z = [1.0]\n mass = [1.0]\n dens = [1.0]\n temp = [1.0]\n"
         " tprim = [2.5]\n fprim = [0.9]\n vnewk = [0.0]\n type = [\"ion\"]\n"
         "[Boltzmann]\n add_Boltzmann_species = true\n Boltzmann_type = \"electrons\"\n tau_fac = 1.0\n";
  } else {
    s += " z = [1.0, -1.0]\n mass = [1.0, 2.7e-4]\n dens = [1.0, 1.0]\n temp = [1.0, 1.0]\n"
         " tprim = [2.5, 1.7]\n fprim = [0.9, 0.6]\n vnewk = [0.0, 0.0]\n type = [\"ion\", \"electron\"]\n"
         "[Boltzmann]\n add_Boltzmann_species = false\n";
  }
  return s;
}

struct MockLinear : public Linear {
  explicit MockLinear(bool capturable) : capturable_(capturable) {}
  void rhs(MomentsG* G, Fields*, MomentsG*, StepArg<double>, cudaStream_t stream) override {
    rhs_streams.push_back(stream);
    rhs_saw_sync_pending.push_back(G->sync_pending());
    if (G->sync_pending()) G->wait_sync(stream);
  }
  bool rhs_capturable() const override { return capturable_; }
  void get_max_frequency(double* wmax) override { wmax[0] = 10.0; wmax[1] = 20.0; wmax[2] = 30.0; }

  bool capturable_;
  std::vector<cudaStream_t> rhs_streams;
  std::vector<bool> rhs_saw_sync_pending;
};

struct MockNonlinear : public Nonlinear {
  MockNonlinear(bool cap, bool cfl_cap) : cap_(cap), cfl_cap_(cfl_cap) {}
  void nlps(MomentsG*, Fields*, MomentsG*, cudaStream_t stream) override { nlps_streams.push_back(stream); }
  bool nlps_capturable() const override { return cap_; }
  bool cfl_capturable() const override { return cfl_cap_; }
  void get_max_frequency(Fields*, double* wmax) override { wmax[0] = 5.0; }
  CflMaxima reduce_cfl_maxima(Fields*, cudaStream_t stream) override {
    cfl_streams.push_back(stream);
    return CflMaxima{vmax, CflNonlinear{1.f, 1.f, 1.f, 0.5}};
  }
  float vmax[2] = {1.f, 1.f};
  bool cap_, cfl_cap_;
  std::vector<cudaStream_t> nlps_streams;
  std::vector<cudaStream_t> cfl_streams;
};

struct MockSolver : public Solver {
  explicit MockSolver(bool cap, Grids* g = nullptr) : cap_(cap), grids_(g) {}
  void fieldSolve(MomentsG**, Fields*, cudaStream_t stream) override {
    solve_streams.push_back(stream);
    if (grids_ && grids_->nprocs > 1) {
      if (grids_->iproc_m == 0) {
        checkCuda(ncclAllReduce(nullptr, nullptr, 16, ncclFloat, ncclSum, grids_->ncclComm_m0, stream));
      }
      checkCuda(ncclBroadcast(nullptr, nullptr, 16, ncclFloat, 0, grids_->ncclComm_s, stream));
    }
    if (stream == static_cast<cudaStream_t>(0)) eager_solves_completed++;
  }
  bool field_solve_capturable() const override { return cap_; }

  bool cap_;
  Grids* grids_;
  std::vector<cudaStream_t> solve_streams;
  int eager_solves_completed = 0;
};

}  // namespace

extern "C" {

cudaError_t CUDARTAPI cudaGetDevice(int* device) {
  if (device) *device = 0;
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaDeviceSynchronize(void) { return cudaSuccess; }

cudaError_t CUDARTAPI cudaMalloc(void** devPtr, size_t size) {
  void* p = std::calloc(1, size > 0 ? size : 1);
  if (!p) return cudaErrorMemoryAllocation;
  *devPtr = p;
  g_rt.live_ptrs.insert(p);
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaFree(void* devPtr) {
  if (!devPtr) return cudaSuccess;
  if (g_rt.live_ptrs.erase(devPtr) == 0) {
    g_rt.invalid_destroys++;
    return cudaErrorInvalidDevicePointer;
  }
  std::free(devPtr);
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaHostAlloc(void** ptr, size_t size, unsigned int) {
  void* p = std::calloc(1, size > 0 ? size : 1);
  if (!p) return cudaErrorMemoryAllocation;
  *ptr = p;
  g_rt.live_pinned.insert(p);
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaMallocHost(void** ptr, size_t size) { return cudaHostAlloc(ptr, size, 0); }

cudaError_t CUDARTAPI cudaFreeHost(void* ptr) {
  if (!ptr) return cudaSuccess;
  if (g_rt.live_pinned.erase(ptr) == 0) {
    g_rt.invalid_destroys++;
    return cudaErrorInvalidValue;
  }
  std::free(ptr);
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaMemset(void* devPtr, int value, size_t count) {
  if (devPtr && count > 0) std::memset(devPtr, value, count);
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaMemsetAsync(void* devPtr, int value, size_t count, cudaStream_t) {
  if (devPtr && count > 0) std::memset(devPtr, value, count);
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaMemcpyToSymbol(const void*, const void*, size_t, size_t, enum cudaMemcpyKind) {
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaMemcpyAsync(void*, const void*, size_t, enum cudaMemcpyKind, cudaStream_t) {
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaLaunchKernel(const void*, dim3, dim3, void**, size_t, cudaStream_t) {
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

cudaError_t CUDARTAPI cudaStreamSynchronize(cudaStream_t stream) {
  g_rt.stream_syncs.push_back(stream);
  g_rt.last_synced_stream = stream;
  if (stream != nullptr && g_rt.fail_stream_sync_nonnull != cudaSuccess) {
    const cudaError_t err = g_rt.fail_stream_sync_nonnull;
    g_rt.fail_stream_sync_nonnull = cudaSuccess;
    return err;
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

cudaError_t CUDARTAPI cudaEventRecord(cudaEvent_t event, cudaStream_t stream) {
  if (g_rt.live_events.count(event) == 0) return cudaErrorInvalidResourceHandle;
  if (g_rt.capturing != nullptr && g_rt.fail_event_record_in_capture != cudaSuccess) {
    const cudaError_t err = g_rt.fail_event_record_in_capture;
    g_rt.fail_event_record_in_capture = cudaSuccess;
    return err;
  }
  g_rt.event_records.push_back({event, stream});
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaEventRecordWithFlags(cudaEvent_t event, cudaStream_t stream, unsigned int flags) {
  if ((flags & cudaEventRecordExternal) && g_rt.capturing == nullptr) return cudaErrorIllegalState;
  if (g_rt.live_events.count(event) == 0) return cudaErrorInvalidResourceHandle;
  g_rt.event_records.push_back({event, stream});
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaEventSynchronize(cudaEvent_t event) {
  if (g_rt.live_events.count(event) == 0 || g_rt.capturing != nullptr) return cudaErrorIllegalState;
  if (g_rt.live_pinned.size() == 1 && g_rt.device_dt_next < g_rt.device_dts.size()) {
    *static_cast<double*>(*g_rt.live_pinned.begin()) = g_rt.device_dts[g_rt.device_dt_next++];
  }
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaStreamWaitEvent(cudaStream_t stream, cudaEvent_t event, unsigned int) {
  if (g_rt.live_events.count(event) == 0) return cudaErrorInvalidResourceHandle;
  if (g_rt.capturing != nullptr && g_rt.fail_stream_wait_in_capture != cudaSuccess) {
    const cudaError_t err = g_rt.fail_stream_wait_in_capture;
    g_rt.fail_stream_wait_in_capture = cudaSuccess;
    return err;
  }
  g_rt.stream_waits.push_back({stream, event});
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaStreamIsCapturing(cudaStream_t stream, enum cudaStreamCaptureStatus* status) {
  if (g_rt.fail_stream_is_capturing != cudaSuccess) {
    const cudaError_t err = g_rt.fail_stream_is_capturing;
    g_rt.fail_stream_is_capturing = cudaSuccess;
    return err;
  }
  if (g_rt.capturing == nullptr && g_rt.override_post_capture_status) {
    g_rt.override_post_capture_status = false;
    *status = g_rt.forced_post_capture_status;
    return cudaSuccess;
  }
  *status = (g_rt.capturing != nullptr && stream == g_rt.capturing)
                ? cudaStreamCaptureStatusActive : cudaStreamCaptureStatusNone;
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaGetLastError(void) { return cudaSuccess; }

cudaError_t CUDARTAPI cudaStreamBeginCapture(cudaStream_t stream, enum cudaStreamCaptureMode mode) {
  g_rt.capture_modes.push_back(mode);
  if (g_rt.fail_begin_capture != cudaSuccess) return g_rt.fail_begin_capture;
  if (g_rt.capturing != nullptr || g_rt.live_streams.count(stream) == 0) return cudaErrorIllegalState;
  g_rt.capturing = stream;
  g_rt.begin_captures++;
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaStreamEndCapture(cudaStream_t stream, cudaGraph_t* pGraph) {
  if (g_rt.capturing != stream) return cudaErrorStreamCaptureUnmatched;
  g_rt.capturing = nullptr;
  if (g_rt.fail_end_capture != cudaSuccess) {
    *pGraph = nullptr;
    return g_rt.fail_end_capture;
  }
  *pGraph = new_handle<cudaGraph_t>();
  g_rt.live_graphs.insert(*pGraph);
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaGraphInstantiateWithFlags(cudaGraphExec_t* pGraphExec, cudaGraph_t graph,
                                                    unsigned long long) {
  if (g_rt.live_graphs.count(graph) == 0) return cudaErrorInvalidValue;
  if (g_rt.fail_instantiate != cudaSuccess) {
    *pGraphExec = nullptr;
    return g_rt.fail_instantiate;
  }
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
  if (g_rt.fail_graph_destroy != cudaSuccess) {
    const cudaError_t err = g_rt.fail_graph_destroy;
    g_rt.fail_graph_destroy = cudaSuccess;
    return err;
  }
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaGraphExecDestroy(cudaGraphExec_t exec) {
  if (g_rt.live_execs.erase(exec) == 0) {
    g_rt.invalid_destroys++;
    return cudaErrorInvalidValue;
  }
  if (g_rt.last_synced_stream != nullptr) {
    g_rt.teardown_synced_before_exec_destroy = true;
  }
  if (g_rt.fail_graph_exec_destroy != cudaSuccess) {
    const cudaError_t err = g_rt.fail_graph_exec_destroy;
    g_rt.fail_graph_exec_destroy = cudaSuccess;
    return err;
  }
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaGraphLaunch(cudaGraphExec_t exec, cudaStream_t stream) {
  if (g_rt.live_execs.count(exec) == 0) return cudaErrorInvalidValue;
  g_rt.graph_launches.push_back({exec, stream});
  g_rt.last_synced_stream = nullptr;
  return cudaSuccess;
}

// NCCL interposition (host test runs without real NCCL GPUs)
ncclResult_t ncclGetUniqueId(ncclUniqueId* id) {
  if (id) std::memset(id, 0, sizeof(*id));
  return ncclSuccess;
}

ncclResult_t ncclCommInitRankConfig(ncclComm_t* comm, int, ncclUniqueId, int, ncclConfig_t*) {
  *comm = new_handle<ncclComm_t>();
  return ncclSuccess;
}

ncclResult_t ncclCommSplit(ncclComm_t, int color, int, ncclComm_t* newcomm, ncclConfig_t*) {
  *newcomm = (color == NCCL_SPLIT_NOCOLOR) ? nullptr : new_handle<ncclComm_t>();
  return ncclSuccess;
}

ncclResult_t ncclCommDestroy(ncclComm_t) { return ncclSuccess; }

ncclResult_t ncclGroupStart(void) {
  g_rt.nccl_group_starts++;
  return ncclSuccess;
}

ncclResult_t ncclGroupEnd(void) {
  g_rt.nccl_group_ends++;
  if (g_rt.capturing != nullptr && g_rt.fail_nccl_group_end_in_capture != ncclSuccess) {
    const ncclResult_t err = g_rt.fail_nccl_group_end_in_capture;
    g_rt.fail_nccl_group_end_in_capture = ncclSuccess;
    return err;
  }
  return ncclSuccess;
}

ncclResult_t ncclSend(const void*, size_t, ncclDataType_t, int, ncclComm_t, cudaStream_t stream) {
  g_rt.nccl_p2p_streams.push_back(stream);
  if (g_rt.capturing != nullptr && g_rt.fail_nccl_p2p_in_capture != ncclSuccess) {
    const ncclResult_t err = g_rt.fail_nccl_p2p_in_capture;
    g_rt.fail_nccl_p2p_in_capture = ncclSuccess;
    return err;
  }
  return ncclSuccess;
}

ncclResult_t ncclRecv(void*, size_t, ncclDataType_t, int, ncclComm_t, cudaStream_t stream) {
  g_rt.nccl_p2p_streams.push_back(stream);
  if (g_rt.capturing != nullptr && g_rt.fail_nccl_p2p_in_capture != ncclSuccess) {
    const ncclResult_t err = g_rt.fail_nccl_p2p_in_capture;
    g_rt.fail_nccl_p2p_in_capture = ncclSuccess;
    return err;
  }
  return ncclSuccess;
}

ncclResult_t ncclAllReduce(const void*, void*, size_t, ncclDataType_t, ncclRedOp_t, ncclComm_t, cudaStream_t stream) {
  g_rt.nccl_allreduce_streams.push_back(stream);
  if (g_rt.capturing != nullptr && g_rt.fail_nccl_coll_in_capture != ncclSuccess) {
    const ncclResult_t err = g_rt.fail_nccl_coll_in_capture;
    g_rt.fail_nccl_coll_in_capture = ncclSuccess;
    return err;
  }
  return ncclSuccess;
}

ncclResult_t ncclBroadcast(const void*, void*, size_t, ncclDataType_t, int, ncclComm_t, cudaStream_t stream) {
  g_rt.nccl_broadcast_streams.push_back(stream);
  if (g_rt.capturing != nullptr && g_rt.fail_nccl_coll_in_capture != ncclSuccess) {
    const ncclResult_t err = g_rt.fail_nccl_coll_in_capture;
    g_rt.fail_nccl_coll_in_capture = ncclSuccess;
    return err;
  }
  return ncclSuccess;
}

}  // extern "C"

namespace {

TEST(MgpuOptHost, HermiteInteriorRangePartitionAndGhostFreedomExhaustive) {
  for (int nm_glob = 1; nm_glob <= 20; ++nm_glob) {
    for (int nprocs_m = 1; nprocs_m <= nm_glob; ++nprocs_m) {
      if (nm_glob % nprocs_m != 0) continue;
      const int nm = nm_glob / nprocs_m;
      for (int iproc_m = 0; iproc_m < nprocs_m; ++iproc_m) {
        const int m_lo = iproc_m * nm;
        for (int radius = 0; radius <= 2; ++radius) {
          const HermiteInteriorRange r = hermite_interior_range(m_lo, nm, nm_glob, radius);
          EXPECT_GE(r.lo, 0);
          EXPECT_LE(r.hi, nm);
          if (r.empty()) {
            EXPECT_EQ(r.count(), 0);
          } else {
            EXPECT_LT(r.lo, r.hi);
            EXPECT_EQ(r.count(), r.hi - r.lo);
            // Every interior moment has its entire stencil strictly inside [0, nm)
            for (int ml = r.lo; ml < r.hi; ++ml) {
              const int mg = m_lo + ml;
              for (int d = -radius; d <= radius; ++d) {
                const int ng = mg + d;
                if (ng >= 0 && ng < nm_glob) {
                  const int nl_idx = ml + d;
                  EXPECT_GE(nl_idx, 0) << "nm_glob=" << nm_glob << " m_lo=" << m_lo << " ml=" << ml << " d=" << d;
                  EXPECT_LT(nl_idx, nm) << "nm_glob=" << nm_glob << " m_lo=" << m_lo << " ml=" << ml << " d=" << d;
                }
              }
            }
          }
          // Every moment outside [r.lo, r.hi) MUST read a ghost when radius > 0 (maximality)
          if (radius > 0) {
            for (int ml = 0; ml < nm; ++ml) {
              const bool in_range = (!r.empty()) && (ml >= r.lo && ml < r.hi);
              bool reads_ghost = false;
              const int mg = m_lo + ml;
              for (int d = -radius; d <= radius; ++d) {
                const int ng = mg + d;
                if (ng >= 0 && ng < nm_glob) {
                  const int nl_idx = ml + d;
                  if (nl_idx < 0 || nl_idx >= nm) reads_ghost = true;
                }
              }
              EXPECT_EQ(in_range, !reads_ghost)
                  << "nm_glob=" << nm_glob << " nprocs_m=" << nprocs_m << " m_lo=" << m_lo
                  << " ml=" << ml << " radius=" << radius;
            }
          }
        }
      }
    }
  }
}

TEST(MgpuOptHost, ConservationTermsReadsGhostsMatchesDeviceKernelOracle) {
  for (int m_lo = 0; m_lo <= 12; ++m_lo) {
    for (int nm = 1; nm <= 8; ++nm) {
      for (int m_ghost = 0; m_ghost <= 2; ++m_ghost) {
        for (int nl = 1; nl <= 4; ++nl) {
          // Independent oracle mirroring device_funcs.cu::conservation_terms lines 4764-4789
          bool oracle = false;
          if (m_ghost > 0) {
            const int m0 = 0 - m_lo;
            const int m2 = 2 - m_lo;
            const bool any_term = (m_lo == 0) || (nl > 1 && m0 >= -m_ghost && m2 < nm + m_ghost);
            if (any_term) {
              auto touch = [&](int ml) {
                if (ml < 0 || ml >= nm) oracle = true;
              };
              if (0 + m_lo == 0) touch(0);
              if (1 + m_lo == 1) touch(1);
              if (nl == 1 && 2 + m_lo == 2) {
                touch(2);
              } else if (nl > 1 && m0 >= -m_ghost && m2 < nm + m_ghost) {
                touch(m2);
                touch(m0);
              }
            }
          }
          EXPECT_EQ(conservation_terms_reads_ghosts(m_lo, nm, m_ghost, nl), oracle)
              << "m_lo=" << m_lo << " nm=" << nm << " m_ghost=" << m_ghost << " nl=" << nl;
        }
      }
    }
  }
}

TEST(MgpuOptHost, MultiRankHermiteSplitRK3CapturesThreadLocalAndJoinsSyncStreamWithoutHostWait) {
  int rank = 0, wsize = 1;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &wsize);
  const int nprocs = wsize > 1 ? wsize : 2;
  if (8 % nprocs != 0) GTEST_SKIP() << "Test requires nprocs dividing nhermite=8";

  EnvGuard g_graph("GX_MGPU_GRAPH", "1");
  EnvGuard g_ovl("GX_MGPU_OVERLAP", "1");
  g_rt = Runtime{};
  g_rt.device_dts = {0.01, 0.01, 0.01, 0.01};

  {
    DeckFile deck(make_deck(/*nhermite=*/8, /*nlaguerre=*/4, /*nspecies=*/1, /*fixed_dt=*/false));
    Parameters pars(rank, nprocs, MPI_COMM_WORLD);
    pars.get_nml_vars(deck.name());
    ASSERT_TRUE(pars.use_NCCL);
    Grids grids(&pars);
    ASSERT_EQ(grids.nprocs, nprocs);
    ASSERT_EQ(grids.nprocs_m, nprocs);
    ASSERT_EQ(grids.Nspecies, 1);

    MomentsG state0(&pars, &grids, grids.is_lo);
    MomentsG* state_arr[1] = {&state0};
    MockLinear linear(true);
    MockNonlinear nonlinear(true, true);
    MockSolver solver(true, &grids);

    {
      RungeKutta3 rk3(&linear, &nonlinear, &solver, &pars, &grids, nullptr, nullptr, pars.dt);
      const std::map<cudaStream_t, unsigned int> streams_built = g_rt.live_streams;
      double t = 0.0;

      // Step 0: uncaptured on stream 0; syncNCCL + wait_sync use device event wait, zero host sync on syncStream
      ASSERT_TRUE(rk3.advance(&t, state_arr, nullptr));
      EXPECT_EQ(rk3.step_captures(), 0);
      EXPECT_TRUE(g_rt.graph_launches.empty());
      for (cudaStream_t s : g_rt.stream_syncs) {
        EXPECT_NE(s, state0.syncStream) << "wait_sync must not host-synchronize syncStream when overlap is enabled";
      }

      const size_t syncs_before_step1 = g_rt.stream_syncs.size();
      const size_t allreduce_before_step1 = g_rt.nccl_allreduce_streams.size();
      const size_t bcast_before_step1 = g_rt.nccl_broadcast_streams.size();
      const size_t records_before_step1 = g_rt.event_records.size();
      const size_t waits_before_step1 = g_rt.stream_waits.size();

      // Steps 1-3: step 1 captures once with ThreadLocal mode, steps 1-3 launch on capture_stream_
      for (int step = 1; step < 4; ++step) {
        ASSERT_TRUE(rk3.advance(&t, state_arr, nullptr));
      }
      EXPECT_EQ(rk3.step_captures(), 1);
      EXPECT_EQ(g_rt.begin_captures, 1);
      ASSERT_EQ(g_rt.capture_modes.size(), 1u);
      EXPECT_EQ(g_rt.capture_modes[0], cudaStreamCaptureModeThreadLocal);

      // Identify capture_stream_ created by StepGraph
      std::vector<std::pair<cudaStream_t, unsigned int>> created;
      for (const auto& kv : g_rt.live_streams) {
        if (streams_built.count(kv.first) == 0) created.push_back(kv);
      }
      ASSERT_EQ(created.size(), 1u);
      const cudaStream_t capture_stream = created[0].first;
      EXPECT_EQ(created[0].second, static_cast<unsigned int>(cudaStreamDefault));

      // Step 1 drained stream 0 once before begin_capture, and NEVER host-synced syncStream
      bool drained_stream0 = false;
      for (size_t i = syncs_before_step1; i < g_rt.stream_syncs.size(); ++i) {
        if (g_rt.stream_syncs[i] == static_cast<cudaStream_t>(0)) drained_stream0 = true;
        EXPECT_NE(g_rt.stream_syncs[i], state0.syncStream);
      }
      EXPECT_TRUE(drained_stream0);

      // Inside capture: NCCL collectives ran on capture_stream (never stream 0)
      if (grids.iproc_m == 0) {
        ASSERT_EQ(g_rt.nccl_allreduce_streams.size() - allreduce_before_step1, 3u);
        for (size_t i = allreduce_before_step1; i < g_rt.nccl_allreduce_streams.size(); ++i) {
          EXPECT_EQ(g_rt.nccl_allreduce_streams[i], capture_stream);
        }
      }
      ASSERT_EQ(g_rt.nccl_broadcast_streams.size() - bcast_before_step1, 3u);
      for (size_t i = bcast_before_step1; i < g_rt.nccl_broadcast_streams.size(); ++i) {
        EXPECT_EQ(g_rt.nccl_broadcast_streams[i], capture_stream);
      }

      // Inside capture: exchange_ready recorded on capture_stream and finished_sync waited on capture_stream
      bool saw_exchange_on_capture = false;
      for (size_t i = records_before_step1; i < g_rt.event_records.size(); ++i) {
        if (g_rt.event_records[i].first == state0.exchange_ready &&
            g_rt.event_records[i].second == capture_stream) {
          saw_exchange_on_capture = true;
        }
      }
      EXPECT_TRUE(saw_exchange_on_capture);

      bool saw_join_on_capture = false;
      for (size_t i = waits_before_step1; i < g_rt.stream_waits.size(); ++i) {
        if (g_rt.stream_waits[i].first == capture_stream &&
            g_rt.stream_waits[i].second == state0.finished_sync) {
          saw_join_on_capture = true;
        }
      }
      EXPECT_TRUE(saw_join_on_capture);

      // Every replay launches on capture_stream (not stream 0)
      ASSERT_EQ(g_rt.graph_launches.size(), 3u);
      for (const auto& launch : g_rt.graph_launches) {
        EXPECT_EQ(launch.first, g_rt.last_instantiated);
        EXPECT_EQ(launch.second, capture_stream);
      }
    }
    // Destructor synchronized capture_stream before cudaGraphExecDestroy
    EXPECT_TRUE(g_rt.teardown_synced_before_exec_destroy);
  }
  EXPECT_EQ(g_rt.invalid_destroys, 0u);
  EXPECT_TRUE(g_rt.live_ptrs.empty());
  EXPECT_TRUE(g_rt.live_pinned.empty());
  EXPECT_TRUE(g_rt.live_streams.empty());
  EXPECT_TRUE(g_rt.live_events.empty());
  EXPECT_TRUE(g_rt.live_graphs.empty());
  EXPECT_TRUE(g_rt.live_execs.empty());
}

TEST(MgpuOptHost, EnvOptOutsAndUseNcclFalseGateMultiRankCaptureAndOverlap) {
  int rank = 0, wsize = 1;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &wsize);
  const int nprocs = wsize > 1 ? wsize : 2;
  if (8 % nprocs != 0) GTEST_SKIP() << "Test requires nprocs dividing nhermite=8";

  // 1. GX_MGPU_GRAPH=0 disables multi-rank capture, while single-rank capture remains enabled
  {
    EnvGuard g_graph("GX_MGPU_GRAPH", "0");
    g_rt = Runtime{};
    DeckFile deck(make_deck(8, 4, 2, /*fixed_dt=*/true));
    Parameters pars_multi(rank, nprocs, MPI_COMM_WORLD);
    pars_multi.get_nml_vars(deck.name());
    ASSERT_TRUE(pars_multi.use_NCCL);
    Grids grids_multi(&pars_multi);
    MockLinear lin(true);
    MockSolver sol(true);
    EXPECT_FALSE(StepGraph::multi_rank_enabled());
    EXPECT_FALSE(grids_multi.mgpu_graph_enabled);
    EXPECT_FALSE(step_parts_capturable(&lin, nullptr, &sol, nullptr, &pars_multi, &grids_multi));

    Parameters pars_single(0, 1, MPI_COMM_SELF);
    pars_single.get_nml_vars(deck.name());
    Grids grids_single(&pars_single);
    EXPECT_TRUE(step_parts_capturable(&lin, nullptr, &sol, nullptr, &pars_single, &grids_single));
  }

  // 2. use_NCCL = false disables multi-rank capture even when GX_MGPU_GRAPH=1
  {
    EnvGuard g_graph("GX_MGPU_GRAPH", "1");
    g_rt = Runtime{};
    DeckFile deck(make_deck(8, 4, 2, /*fixed_dt=*/true));
    Parameters pars(rank, nprocs, MPI_COMM_WORLD);
    pars.get_nml_vars(deck.name());
    pars.use_NCCL = false;
    Grids grids(&pars);
    MockLinear lin(true);
    MockSolver sol(true);
    EXPECT_FALSE(step_parts_capturable(&lin, nullptr, &sol, nullptr, &pars, &grids));
  }

  // 3. GX_MGPU_OVERLAP=0 restores host cudaStreamSynchronize(syncStream) on stream 0,
  //    while non-null capture stream still uses device cudaStreamWaitEvent
  {
    EnvGuard g_ovl("GX_MGPU_OVERLAP", "0");
    g_rt = Runtime{};
    DeckFile deck(make_deck(8, 4, 1, /*fixed_dt=*/true));
    Parameters pars(rank, nprocs, MPI_COMM_WORLD);
    pars.get_nml_vars(deck.name());
    ASSERT_TRUE(pars.use_NCCL);
    Grids grids(&pars);
    EXPECT_FALSE(grids.mgpu_overlap_enabled);
    MomentsG g(&pars, &grids, grids.is_lo);
    ASSERT_TRUE(g.exchanges_ghosts());

    // Stream 0: host sync
    g.sync(false, -1, 0);
    EXPECT_TRUE(g.sync_pending());
    g.wait_sync(0);
    EXPECT_FALSE(g.sync_pending());
    ASSERT_FALSE(g_rt.stream_syncs.empty());
    EXPECT_EQ(g_rt.stream_syncs.back(), g.syncStream);

    // Non-null stream (capture): device event wait, no host sync
    cudaStream_t cap_stream = nullptr;
    ASSERT_EQ(cudaStreamCreateWithFlags(&cap_stream, cudaStreamDefault), cudaSuccess);
    const size_t syncs_before = g_rt.stream_syncs.size();
    const size_t waits_before = g_rt.stream_waits.size();
    g.sync(false, -1, cap_stream);
    g.wait_sync(cap_stream);
    EXPECT_EQ(g_rt.stream_syncs.size(), syncs_before);
    ASSERT_GT(g_rt.stream_waits.size(), waits_before);
    EXPECT_EQ(g_rt.stream_waits.back().first, cap_stream);
    EXPECT_EQ(g_rt.stream_waits.back().second, g.finished_sync);
    ASSERT_EQ(cudaStreamDestroy(cap_stream), cudaSuccess);
  }
  EXPECT_EQ(g_rt.invalid_destroys, 0u);
  EXPECT_TRUE(g_rt.live_ptrs.empty());
  EXPECT_TRUE(g_rt.live_streams.empty());
  EXPECT_TRUE(g_rt.live_events.empty());
}

TEST(MgpuOptHost, StepGraphCaptureFailureFallsBackCleanlyWithoutLeaks) {
  struct FailureMode {
    const char* name;
    cudaError_t begin_err;
    cudaError_t end_err;
    cudaError_t inst_err;
  };
  const FailureMode modes[] = {
      {"begin_capture fails", cudaErrorStreamCaptureUnsupported, cudaSuccess, cudaSuccess},
      {"end_capture invalidated", cudaSuccess, cudaErrorStreamCaptureInvalidated, cudaSuccess},
      {"instantiate fails", cudaSuccess, cudaSuccess, cudaErrorNotSupported},
  };

  for (const FailureMode& m : modes) {
    g_rt = Runtime{};
    g_rt.fail_begin_capture = m.begin_err;
    g_rt.fail_end_capture = m.end_err;
    g_rt.fail_instantiate = m.inst_err;

    std::vector<cudaStream_t> issued_streams;
    {
      StepGraph graph(/*multi_rank=*/true, MPI_COMM_WORLD);
      const StepGraph::Key key{0.01, &issued_streams, &graph};
      auto issue = [&](cudaStream_t s) { issued_streams.push_back(s); };

      // Step 0: uncaptured on stream 0
      graph.run(key, issue);
      EXPECT_FALSE(graph.capture_disabled()) << m.name;
      ASSERT_EQ(issued_streams.size(), 1u) << m.name;
      EXPECT_EQ(issued_streams[0], static_cast<cudaStream_t>(0)) << m.name;

      // Step 1: capture attempted -> fails -> immediately runs fallback issue(0)
      graph.run(key, issue);
      EXPECT_TRUE(graph.capture_disabled()) << m.name;
      EXPECT_EQ(graph.captures(), 0) << m.name;
      EXPECT_TRUE(g_rt.graph_launches.empty()) << m.name;
      EXPECT_EQ(issued_streams.back(), static_cast<cudaStream_t>(0)) << m.name;

      // Step 2: stays disabled and runs directly on stream 0 without retrying capture
      const size_t n_before = issued_streams.size();
      graph.run(key, issue);
      ASSERT_EQ(issued_streams.size(), n_before + 1) << m.name;
      EXPECT_EQ(issued_streams.back(), static_cast<cudaStream_t>(0)) << m.name;
    }
    EXPECT_EQ(g_rt.invalid_destroys, 0u) << m.name;
    EXPECT_TRUE(g_rt.live_streams.empty()) << m.name;
    EXPECT_TRUE(g_rt.live_graphs.empty()) << m.name;
    EXPECT_TRUE(g_rt.live_execs.empty()) << m.name;
  }
}

TEST(MgpuOptHost, IssueTimeStreamEventAndNcclFailuresRecoverWithoutDoubleApply) {
  int rank = 0, wsize = 1;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &wsize);
  const int nprocs = wsize > 1 ? wsize : 2;
  if (8 % nprocs != 0) GTEST_SKIP() << "Test requires nprocs dividing nhermite=8";
  // On multi-rank runs, inject the failure ONLY on rank 1 while rank 0 records cleanly.
  const int fail_rank = (wsize > 1) ? 1 : 0;

  struct Case {
    const char* name;
    bool fixed_dt;
    cudaError_t ev_rec;
    cudaError_t ev_wait;
    cudaError_t g_destroy;
    ncclResult_t nccl_p2p;
    ncclResult_t nccl_coll;
  };
  const Case cases[] = {
      {"fixed_dt: cudaEventRecord in syncNCCL", true, cudaErrorStreamCaptureInvalidated, cudaSuccess, cudaSuccess,
       ncclSuccess, ncclSuccess},
      {"fixed_dt: cudaStreamWaitEvent in wait_sync", true, cudaSuccess, cudaErrorStreamCaptureInvalidated, cudaSuccess,
       ncclSuccess, ncclSuccess},
      {"fixed_dt: ncclSend/Recv in syncNCCL", true, cudaSuccess, cudaSuccess, cudaSuccess, ncclUnhandledCudaError,
       ncclSuccess},
      {"fixed_dt: ncclBroadcast in fieldSolve", true, cudaSuccess, cudaSuccess, cudaSuccess, ncclSuccess,
       ncclInvalidUsage},
      {"fixed_dt: cudaGraphDestroy before vote", true, cudaSuccess, cudaSuccess, cudaErrorInvalidValue, ncclSuccess,
       ncclSuccess},
      {"adaptive_dt (StepDt): ncclSend/Recv in syncNCCL", false, cudaSuccess, cudaSuccess, cudaSuccess,
       ncclUnhandledCudaError, ncclSuccess},
      {"adaptive_dt (StepDt): cudaEventRecord in syncNCCL", false, cudaErrorStreamCaptureInvalidated, cudaSuccess,
       cudaSuccess, ncclSuccess, ncclSuccess},
  };

  for (const Case& c : cases) {
    EnvGuard g_graph("GX_MGPU_GRAPH", "1");
    EnvGuard g_ovl("GX_MGPU_OVERLAP", "1");
    g_rt = Runtime{};
    g_rt.device_dts = {0.01, 0.01, 0.01};

    {
      DeckFile deck(make_deck(/*nhermite=*/8, /*nlaguerre=*/4, /*nspecies=*/1, c.fixed_dt));
      Parameters pars(rank, nprocs, MPI_COMM_WORLD);
      pars.get_nml_vars(deck.name());
      ASSERT_TRUE(pars.use_NCCL) << c.name;
      Grids grids(&pars);

      MomentsG state0(&pars, &grids, grids.is_lo);
      MomentsG* state_arr[1] = {&state0};
      MockLinear linear(true);
      MockNonlinear nonlinear(true, true);
      MockSolver solver(true, &grids);

      {
        RungeKutta3 rk3(&linear, &nonlinear, &solver, &pars, &grids, nullptr, nullptr, pars.dt);
        double t = 0.0;

        // Step 0: uncaptured on stream 0 (3 RK3 field solves)
        ASSERT_TRUE(rk3.advance(&t, state_arr, nullptr)) << c.name;
        EXPECT_EQ(solver.eager_solves_completed, 3) << c.name;
        EXPECT_EQ(rk3.step_captures(), 0) << c.name;

        // Arm one-rank issue-time failure before step 1 capture
        if (rank == fail_rank) {
          g_rt.fail_event_record_in_capture = c.ev_rec;
          g_rt.fail_stream_wait_in_capture = c.ev_wait;
          g_rt.fail_graph_destroy = c.g_destroy;
          g_rt.fail_nccl_p2p_in_capture = c.nccl_p2p;
          g_rt.fail_nccl_coll_in_capture = c.nccl_coll;
        }

        // Step 1: capture fails on fail_rank -> coordinated cancel -> exactly ONE eager retry on every rank
        ASSERT_TRUE(rk3.advance(&t, state_arr, nullptr)) << c.name;
        EXPECT_EQ(rk3.step_captures(), 0) << c.name;
        EXPECT_TRUE(g_rt.graph_launches.empty()) << c.name << ": cancelled capture must never launch";
        EXPECT_EQ(solver.eager_solves_completed, 6) << c.name << ": must apply step 1 exactly once (no double apply)";
        EXPECT_EQ(g_rt.nccl_group_starts, g_rt.nccl_group_ends)
            << c.name << ": ncclGroupStart/End must stay balanced on capture unwind";

        // Step 2: capture remains disabled; runs directly on stream 0 without retrying capture
        const int begins_after_step1 = g_rt.begin_captures;
        ASSERT_TRUE(rk3.advance(&t, state_arr, nullptr)) << c.name;
        EXPECT_EQ(g_rt.begin_captures, begins_after_step1) << c.name;
        EXPECT_EQ(solver.eager_solves_completed, 9) << c.name;
        const double expected_t = 3.0 * (c.fixed_dt ? static_cast<double>(pars.dt) : 0.01);
        EXPECT_NEAR(t, expected_t, 1e-12) << c.name;

        // Confirm identical step application counts across all MPI ranks
        int local_solves = solver.eager_solves_completed;
        int min_solves = local_solves, max_solves = local_solves;
        MPI_Allreduce(&local_solves, &min_solves, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
        MPI_Allreduce(&local_solves, &max_solves, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
        EXPECT_EQ(min_solves, 9) << c.name;
        EXPECT_EQ(max_solves, 9) << c.name;
      }
    }
    EXPECT_EQ(g_rt.invalid_destroys, 0u) << c.name;
    EXPECT_TRUE(g_rt.live_ptrs.empty()) << c.name;
    EXPECT_TRUE(g_rt.live_pinned.empty()) << c.name;
    EXPECT_TRUE(g_rt.live_streams.empty()) << c.name;
    EXPECT_TRUE(g_rt.live_events.empty()) << c.name;
    EXPECT_TRUE(g_rt.live_graphs.empty()) << c.name;
    EXPECT_TRUE(g_rt.live_execs.empty()) << c.name;
  }
}

namespace {
struct FatalAbortSentinel {
  std::string message;
};

struct FatalHandlerGuard {
  explicit FatalHandlerGuard(StepGraph::FatalHandler h) { StepGraph::set_fatal_handler_for_test(h); }
  ~FatalHandlerGuard() { StepGraph::set_fatal_handler_for_test(nullptr); }
};
}  // namespace

TEST(MgpuOptHost, NonReplayableIssueFailureAbortsCollectively) {
  int rank = 0, wsize = 1;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &wsize);
  const int nprocs = wsize > 1 ? wsize : 2;
  if (8 % nprocs != 0) GTEST_SKIP() << "Test requires nprocs dividing nhermite=8";
  const int fail_rank = (wsize > 1) ? 1 : 0;

  FatalHandlerGuard handler_guard([](const char* msg) { throw FatalAbortSentinel{msg ? msg : ""}; });

  struct FatalCase {
    const char* name;
    cudaError_t ev_rec;
    ncclResult_t nccl_coll;
  };
  const FatalCase cases[] = {
      {"non-replayable ncclSystemError in fieldSolve", cudaSuccess, ncclSystemError},
      {"non-replayable cudaErrorIllegalAddress in syncNCCL", cudaErrorIllegalAddress, ncclSuccess},
  };

  for (const FatalCase& c : cases) {
    EnvGuard g_graph("GX_MGPU_GRAPH", "1");
    EnvGuard g_ovl("GX_MGPU_OVERLAP", "1");
    g_rt = Runtime{};

    {
      DeckFile deck(make_deck(/*nhermite=*/8, /*nlaguerre=*/4, /*nspecies=*/1, /*fixed_dt=*/true));
      Parameters pars(rank, nprocs, MPI_COMM_WORLD);
      pars.get_nml_vars(deck.name());
      Grids grids(&pars);

      MomentsG state0(&pars, &grids, grids.is_lo);
      MomentsG* state_arr[1] = {&state0};
      MockLinear linear(true);
      MockSolver solver(true, &grids);

      {
        RungeKutta3 rk3(&linear, nullptr, &solver, &pars, &grids, nullptr, nullptr, pars.dt);
        double t = 0.0;
        ASSERT_TRUE(rk3.advance(&t, state_arr, nullptr)) << c.name;
        EXPECT_EQ(solver.eager_solves_completed, 3) << c.name;

        if (rank == fail_rank) {
          g_rt.fail_event_record_in_capture = c.ev_rec;
          g_rt.fail_nccl_coll_in_capture = c.nccl_coll;
        }

        int aborted = 0;
        try {
          (void)rk3.advance(&t, state_arr, nullptr);
        } catch (const FatalAbortSentinel&) {
          aborted = 1;
        }
        // Every rank (both failing rank and succeeding peers) must reach coordinated fatal abort without retrying.
        int all_aborted = aborted;
        MPI_Allreduce(&aborted, &all_aborted, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
        EXPECT_EQ(aborted, 1) << c.name << " rank " << rank;
        EXPECT_EQ(all_aborted, 1) << c.name;
        EXPECT_EQ(solver.eager_solves_completed, 3) << c.name << ": non-replayable error must NOT run eager retry";
        EXPECT_TRUE(g_rt.graph_launches.empty()) << c.name;
        EXPECT_EQ(g_rt.nccl_group_starts, g_rt.nccl_group_ends) << c.name;
      }
    }
    EXPECT_EQ(g_rt.invalid_destroys, 0u) << c.name;
    EXPECT_TRUE(g_rt.live_ptrs.empty()) << c.name;
    EXPECT_TRUE(g_rt.live_streams.empty()) << c.name;
    EXPECT_TRUE(g_rt.live_events.empty()) << c.name;
    EXPECT_TRUE(g_rt.live_graphs.empty()) << c.name;
    EXPECT_TRUE(g_rt.live_execs.empty()) << c.name;
  }
}

TEST(MgpuOptHost, MixedEnvAcrossRanksCollectivelyDisablesWithoutDeadlock) {
  int rank = 0, wsize = 1;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &wsize);

  if (wsize < 2) {
    // Single-rank sanity check of the negotiation helper when run without mpirun -np 2
    EnvGuard g_graph("GX_MGPU_GRAPH", "0");
    bool disagreed = true;
    EXPECT_FALSE(StepGraph::negotiate_multi_rank_enabled(MPI_COMM_WORLD, &disagreed));
    EXPECT_FALSE(disagreed);
    GTEST_SKIP() << "Run with mpirun -np 2 to exercise asymmetric multi-rank env negotiation";
  }
  if (8 % wsize != 0) GTEST_SKIP() << "Test requires world size dividing nhermite=8";

  // 1. Asymmetric GX_MGPU_GRAPH (rank 0 = "1", ranks > 0 = "0") on BOTH fixed_dt and adaptive_dt (StepDt):
  //    every rank must negotiate mgpu_graph_enabled == false before constructing StepDt / StepGraph,
  //    allocate zero StepDt pinned memory, perform zero graph captures, and finish all steps without deadlock.
  for (bool fixed_dt : {true, false}) {
    EnvGuard g_graph("GX_MGPU_GRAPH", rank == 0 ? "1" : "0");
    EnvGuard g_ovl("GX_MGPU_OVERLAP", "1");
    g_rt = Runtime{};

    bool disagreed = false;
    EXPECT_FALSE(StepGraph::negotiate_multi_rank_enabled(MPI_COMM_WORLD, &disagreed));
    EXPECT_TRUE(disagreed);

    {
      DeckFile deck(make_deck(/*nhermite=*/8, /*nlaguerre=*/4, /*nspecies=*/1, fixed_dt));
      Parameters pars(rank, wsize, MPI_COMM_WORLD);
      pars.get_nml_vars(deck.name());
      ASSERT_TRUE(pars.use_NCCL);
      Grids grids(&pars);
      EXPECT_FALSE(grids.mgpu_graph_enabled);
      EXPECT_TRUE(grids.mgpu_overlap_enabled);

      MomentsG state0(&pars, &grids, grids.is_lo);
      MomentsG* state_arr[1] = {&state0};
      MockLinear linear(true);
      MockNonlinear nonlinear(true, true);
      MockSolver solver(true, &grids);
      EXPECT_FALSE(step_parts_capturable(&linear, &nonlinear, &solver, nullptr, &pars, &grids));

      // Both RK3 and RK4 agree on eager execution and allocate NO StepDt pinned host buffer
      {
        RungeKutta3 rk3(&linear, &nonlinear, &solver, &pars, &grids, nullptr, nullptr, pars.dt);
        EXPECT_TRUE(g_rt.live_pinned.empty()) << "Mixed GX_MGPU_GRAPH must not allocate StepDt on any rank";
        double t = 0.0;
        for (int s = 0; s < 3; ++s) ASSERT_TRUE(rk3.advance(&t, state_arr, nullptr));
        EXPECT_EQ(rk3.step_captures(), 0);
        EXPECT_EQ(g_rt.begin_captures, 0);
        EXPECT_EQ(solver.eager_solves_completed, 9);
      }
      {
        RungeKutta4 rk4(&linear, &nonlinear, &solver, &pars, &grids, nullptr, nullptr, pars.dt);
        EXPECT_TRUE(g_rt.live_pinned.empty()) << "Mixed GX_MGPU_GRAPH must not allocate StepDt on RK4";
        double t = 0.0;
        for (int s = 0; s < 3; ++s) ASSERT_TRUE(rk4.advance(&t, state_arr, nullptr));
        EXPECT_EQ(rk4.step_captures(), 0);
        EXPECT_EQ(g_rt.begin_captures, 0);
      }
    }
    EXPECT_EQ(g_rt.invalid_destroys, 0u);
    EXPECT_TRUE(g_rt.live_ptrs.empty());
    EXPECT_TRUE(g_rt.live_pinned.empty());
    EXPECT_TRUE(g_rt.live_streams.empty());
    EXPECT_TRUE(g_rt.live_events.empty());
  }

  // 2. Asymmetric GX_MGPU_OVERLAP (rank 0 = "1", ranks > 0 = "0"): negotiates false on all ranks
  {
    EnvGuard g_graph("GX_MGPU_GRAPH", "0");
    EnvGuard g_ovl("GX_MGPU_OVERLAP", rank == 0 ? "1" : "0");
    g_rt = Runtime{};
    DeckFile deck(make_deck(/*nhermite=*/8, /*nlaguerre=*/4, /*nspecies=*/1, /*fixed_dt=*/true));
    Parameters pars(rank, wsize, MPI_COMM_WORLD);
    pars.get_nml_vars(deck.name());
    Grids grids(&pars);
    EXPECT_FALSE(grids.mgpu_overlap_enabled);
    MomentsG g(&pars, &grids, grids.is_lo);
    g.sync(false, -1, 0);
    g.wait_sync(0);
    ASSERT_FALSE(g_rt.stream_syncs.empty());
    EXPECT_EQ(g_rt.stream_syncs.back(), g.syncStream);
  }
}

TEST(MgpuOptHost, BeginCaptureRollbackErrorsEscalateToCoordinatedFatal) {
  int rank = 0, wsize = 1;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &wsize);
  const int nprocs = wsize > 1 ? wsize : 2;
  if (8 % nprocs != 0) GTEST_SKIP() << "Test requires nprocs dividing nhermite=8";
  const int peer_rank = (wsize > 1) ? 1 : 0;

  FatalHandlerGuard handler_guard([](const char* msg) { throw FatalAbortSentinel{msg ? msg : ""}; });

  // Begin-capture rollback failures on rank 0 while peer rank failed begin_capture recoverably
  // (on np=1, rank 0 itself fails begin_capture and then fails post-status query).
  struct BeginRollbackCase {
    const char* name;
    bool requires_multi_rank;
    cudaError_t rb_end_err;
    cudaError_t rb_destroy_err;
    cudaError_t rb_query_err;
    bool rb_force_status;
    cudaStreamCaptureStatus rb_status;
  };
  const BeginRollbackCase rb_cases[] = {
      {"begin-rollback: end_capture fails on rank 0", true, cudaErrorStreamCaptureInvalidated, cudaSuccess,
       cudaSuccess, false, cudaStreamCaptureStatusNone},
      {"begin-rollback: graph destroy fails on rank 0", true, cudaSuccess, cudaErrorInvalidValue, cudaSuccess,
       false, cudaStreamCaptureStatusNone},
      {"begin-rollback: query fails after rollback", false, cudaSuccess, cudaSuccess, cudaErrorInvalidValue, false,
       cudaStreamCaptureStatusNone},
      {"begin-rollback: stream remains Invalidated after rollback", false, cudaSuccess, cudaSuccess, cudaSuccess,
       true, cudaStreamCaptureStatusInvalidated},
  };

  for (const BeginRollbackCase& c : rb_cases) {
    if (c.requires_multi_rank && wsize < 2) continue;
    g_rt = Runtime{};
    {
      StepGraph graph(/*multi_rank=*/true, MPI_COMM_WORLD);
      int eager_applied = 0;
      const StepGraph::Key key{0.01, &eager_applied, &graph};
      auto issue = [&](cudaStream_t s) {
        if (s == static_cast<cudaStream_t>(0)) eager_applied++;
      };

      // Step 0: eager
      graph.run(key, issue);
      ASSERT_EQ(eager_applied, 1) << c.name;

      // Arm peer begin_capture recoverable failure + rank-0 rollback failure
      if (rank == peer_rank) {
        g_rt.fail_begin_capture = cudaErrorStreamCaptureUnsupported;
      }
      if (rank == 0) {
        g_rt.fail_end_capture = c.rb_end_err;
        g_rt.fail_graph_destroy = c.rb_destroy_err;
        g_rt.fail_stream_is_capturing = c.rb_query_err;
        g_rt.override_post_capture_status = c.rb_force_status;
        g_rt.forced_post_capture_status = c.rb_status;
      }

      int aborted = 0;
      try {
        graph.run(key, issue);
      } catch (const FatalAbortSentinel&) {
        aborted = 1;
      }
      int all_aborted = aborted;
      MPI_Allreduce(&aborted, &all_aborted, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
      EXPECT_EQ(aborted, 1) << c.name << " rank " << rank;
      EXPECT_EQ(all_aborted, 1) << c.name;
      EXPECT_EQ(eager_applied, 1) << c.name << ": failed rollback must NOT permit eager retry";
      EXPECT_TRUE(g_rt.graph_launches.empty()) << c.name;
    }
    EXPECT_EQ(g_rt.invalid_destroys, 0u) << c.name;
    EXPECT_TRUE(g_rt.live_streams.empty()) << c.name;
    EXPECT_TRUE(g_rt.live_graphs.empty()) << c.name;
    EXPECT_TRUE(g_rt.live_execs.empty()) << c.name;
  }
}

TEST(MgpuOptHost, EndCaptureAndNcclUnwindErrorsEscalateToCoordinatedFatal) {
  int rank = 0, wsize = 1;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &wsize);
  const int nprocs = wsize > 1 ? wsize : 2;
  if (8 % nprocs != 0) GTEST_SKIP() << "Test requires nprocs dividing nhermite=8";
  const int peer_rank = (wsize > 1) ? 1 : 0;

  FatalHandlerGuard handler_guard([](const char* msg) { throw FatalAbortSentinel{msg ? msg : ""}; });

  // end_capture query failure, Invalidated status, combined recoverable-issue + fatal-cleanup,
  // and NcclGroupGuard unwind failure (all injected on peer_rank only).
  struct EndEscalationCase {
    const char* name;
    cudaError_t issue_ev_err;
    ncclResult_t issue_nccl_p2p_err;
    ncclResult_t unwind_group_end_err;
    cudaError_t end_err;
    cudaError_t destroy_err;
    cudaError_t query_err;
    bool force_status;
    cudaStreamCaptureStatus status;
  };
  const EndEscalationCase end_cases[] = {
      {"end_capture: cudaStreamIsCapturing returns error", cudaSuccess, ncclSuccess, ncclSuccess, cudaSuccess,
       cudaSuccess, cudaErrorInvalidValue, false, cudaStreamCaptureStatusNone},
      {"end_capture: post-status is cudaStreamCaptureStatusInvalidated", cudaSuccess, ncclSuccess, ncclSuccess,
       cudaSuccess, cudaSuccess, cudaSuccess, true, cudaStreamCaptureStatusInvalidated},
      {"combined: recoverable issue + fatal end_capture (IllegalAddress)", cudaErrorStreamCaptureInvalidated,
       ncclSuccess, ncclSuccess, cudaErrorIllegalAddress, cudaSuccess, cudaSuccess, false,
       cudaStreamCaptureStatusNone},
      {"combined: recoverable issue + failed discard cudaGraphDestroy", cudaErrorStreamCaptureInvalidated,
       ncclSuccess, ncclSuccess, cudaSuccess, cudaErrorInvalidValue, cudaSuccess, false,
       cudaStreamCaptureStatusNone},
      {"NcclGroupGuard: recoverable ncclSend + ncclGroupEnd unwind error", cudaSuccess, ncclUnhandledCudaError,
       ncclInternalError, cudaSuccess, cudaSuccess, cudaSuccess, false, cudaStreamCaptureStatusNone},
  };

  for (const EndEscalationCase& c : end_cases) {
    EnvGuard g_graph("GX_MGPU_GRAPH", "1");
    EnvGuard g_ovl("GX_MGPU_OVERLAP", "1");
    g_rt = Runtime{};

    {
      DeckFile deck(make_deck(/*nhermite=*/8, /*nlaguerre=*/4, /*nspecies=*/1, /*fixed_dt=*/true));
      Parameters pars(rank, nprocs, MPI_COMM_WORLD);
      pars.get_nml_vars(deck.name());
      Grids grids(&pars);

      MomentsG state0(&pars, &grids, grids.is_lo);
      MomentsG* state_arr[1] = {&state0};
      MockLinear linear(true);
      MockSolver solver(true, &grids);

      {
        RungeKutta3 rk3(&linear, nullptr, &solver, &pars, &grids, nullptr, nullptr, pars.dt);
        double t = 0.0;
        ASSERT_TRUE(rk3.advance(&t, state_arr, nullptr)) << c.name;
        EXPECT_EQ(solver.eager_solves_completed, 3) << c.name;

        if (rank == peer_rank) {
          g_rt.fail_event_record_in_capture = c.issue_ev_err;
          g_rt.fail_nccl_p2p_in_capture = c.issue_nccl_p2p_err;
          g_rt.fail_nccl_group_end_in_capture = c.unwind_group_end_err;
          g_rt.fail_end_capture = c.end_err;
          g_rt.fail_graph_destroy = c.destroy_err;
          g_rt.fail_stream_is_capturing = c.query_err;
          g_rt.override_post_capture_status = c.force_status;
          g_rt.forced_post_capture_status = c.status;
        }

        int aborted = 0;
        try {
          (void)rk3.advance(&t, state_arr, nullptr);
        } catch (const FatalAbortSentinel&) {
          aborted = 1;
        }
        int all_aborted = aborted;
        MPI_Allreduce(&aborted, &all_aborted, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
        EXPECT_EQ(aborted, 1) << c.name << " rank " << rank;
        EXPECT_EQ(all_aborted, 1) << c.name;
        EXPECT_EQ(solver.eager_solves_completed, 3) << c.name << ": fatal cleanup/unwind must NOT run eager retry";
        EXPECT_TRUE(g_rt.graph_launches.empty()) << c.name;
        EXPECT_EQ(g_rt.nccl_group_starts, g_rt.nccl_group_ends) << c.name;
      }
    }
    EXPECT_EQ(g_rt.invalid_destroys, 0u) << c.name;
    EXPECT_TRUE(g_rt.live_ptrs.empty()) << c.name;
    EXPECT_TRUE(g_rt.live_streams.empty()) << c.name;
    EXPECT_TRUE(g_rt.live_events.empty()) << c.name;
    EXPECT_TRUE(g_rt.live_graphs.empty()) << c.name;
    EXPECT_TRUE(g_rt.live_execs.empty()) << c.name;
  }
}

TEST(MgpuOptHost, RekeyOldExecCleanupErrorsEscalateToCoordinatedFatal) {
  int rank = 0, wsize = 1;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &wsize);
  const int nprocs = wsize > 1 ? wsize : 2;
  if (8 % nprocs != 0) GTEST_SKIP() << "Test requires nprocs dividing nhermite=8";
  const int peer_rank = (wsize > 1) ? 1 : 0;

  FatalHandlerGuard handler_guard([](const char* msg) { throw FatalAbortSentinel{msg ? msg : ""}; });

  // Re-key old-exec drain/destroy failure on peer_rank only -> folded into collective vote (no local exit
  // after peers proceed to launch).
  for (bool fail_sync : {true, false}) {
    const char* label = fail_sync ? "re-key: old exec drain fails" : "re-key: old exec destroy fails";
    g_rt = Runtime{};
    {
      StepGraph graph(/*multi_rank=*/true, MPI_COMM_WORLD);
      int eager_applied = 0;
      const StepGraph::Key k1{0.01, &eager_applied, &graph};
      const StepGraph::Key k2{0.02, &eager_applied, &graph};
      auto issue = [&](cudaStream_t s) {
        if (s == static_cast<cudaStream_t>(0)) eager_applied++;
      };

      // Step 0 (k1 eager), Step 1 (k1 captured + launched), Step 2 (k2 eager)
      graph.run(k1, issue);
      graph.run(k1, issue);
      ASSERT_EQ(graph.captures(), 1) << label;
      graph.run(k2, issue);
      ASSERT_EQ(eager_applied, 2) << label;
      const size_t launches_before = g_rt.graph_launches.size();

      // Arm one-rank old-exec drain or destroy failure before step 3 re-key
      if (rank == peer_rank) {
        if (fail_sync) g_rt.fail_stream_sync_nonnull = cudaErrorIllegalAddress;
        else g_rt.fail_graph_exec_destroy = cudaErrorInvalidValue;
      }

      int aborted = 0;
      try {
        graph.run(k2, issue);
      } catch (const FatalAbortSentinel&) {
        aborted = 1;
      }
      int all_aborted = aborted;
      MPI_Allreduce(&aborted, &all_aborted, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
      EXPECT_EQ(aborted, 1) << label << " rank " << rank;
      EXPECT_EQ(all_aborted, 1) << label;
      EXPECT_EQ(g_rt.graph_launches.size(), launches_before)
          << label << ": peer must NOT launch new graph when old-exec drain/destroy failed";
      EXPECT_EQ(eager_applied, 2) << label;
    }
    EXPECT_EQ(g_rt.invalid_destroys, 0u) << label;
    EXPECT_TRUE(g_rt.live_streams.empty()) << label;
    EXPECT_TRUE(g_rt.live_graphs.empty()) << label;
    EXPECT_TRUE(g_rt.live_execs.empty()) << label;
  }
}

}  // namespace

int main(int argc, char* argv[]) {
  setenv("CUDA_VISIBLE_DEVICES", "", 1);
  setenv("ROCR_VISIBLE_DEVICES", "", 1);
  ::testing::InitGoogleTest(&argc, argv);
  MPI_Init(&argc, &argv);
  const int status = RUN_ALL_TESTS();
  MPI_Finalize();
  return status;
}

#endif  // !__CUDA_ARCH__ && !__HIP_DEVICE_COMPILE__
