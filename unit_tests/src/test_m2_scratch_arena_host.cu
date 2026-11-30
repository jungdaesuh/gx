// Host-runnable two-pass sizing/slicing, masked-mode zeroing, pinned-host exclusion, Hermite-split ghost, and
// teardown contract test for perf item M2 (U7-03, ScratchArena):
//   1. Full GK stack (Linear_GK + FusedNL Nonlinear_GK + Solver_GK + Diagnostics_GK on 2-species EM collisionless):
//      - Pass-1 reserve_scratch + ScratchArena::allocate + Pass-2 construction consumes 100% of reserved bytes on
//        every phase (phase_used_bytes == phase_bytes) and replaces all per-module scratch allocations with ONE
//        256-byte-aligned device slab, while Linear_GK shares a single persistent zero_conservation_bar_ across
//        upar_bar == uperp_bar == t_bar.
//      - Intra-phase slices are 256-byte aligned and strictly disjoint: Linear_GK [0, linear_end) vs Solver_GK
//        [linear_end, rhs_end) in rhs, and Nonlinear_GK cfl [0, cfl_end) (holding get_fXY() == dphi) vs
//        Diagnostics_GK [cfl_end, cfl_write_end) (holding tmpG, tmpf, tmpC) in cfl_write.
//      - Nonlinear_GK::nlps zeroes J0apar and J0phi via cudaMemsetAsync(..., 0, spec_j_bytes, f_stream) on non-default
//        f_stream, and Diagnostics_GK::loop zeroes tmpf (on nwrite) on stream 0 while leaving fully-overwritten tmpC
//        unzeroed.
//      - Reverse destruction before ~ScratchArena() performs zero cudaFree calls on arena slices and leaves zero leaked
//        allocations, streams, events, FFT plans, or cuBLAS handles.
//   2. Collisional Linear_GK (upar_bar, uperp_bar, t_bar pooled as three disjoint rhs slices), Boltzmann Solver_GK
//      (nbar + tmp pooled in rhs), use_NCCL = false pinned-host exclusion (nbar allocated via cudaMallocHost, no nbar_tmp,
//      outside ScratchArena even if pars.use_NCCL is mutated before ~Solver_GK()), and 2-rank Hermite split (m_lo = 0
//      ghost_hi and m_lo = 4 ghost_lo in FusedNL + 2*kz_ghost_slabs in GradParallelLinked + device nbar_tmp in
//      Solver_GK::fieldSolve ncclAllReduce/ncclBroadcast).
//   3. Real-space !FusedNL::supported fallback (grad_perp_G, grad_perp_J0f, dG*, dJ0* pooled in nlps while NL_apar
//      MomentsG stays persistent), NTFT (GradParallelNTFT::G_linked per-class 256B-aligned pooling in rhs verified on
//      both zero-twist and multi-class salpha_ntft_m6 + persistent Linear_GK::tmpG + Linear_GK::rhs stepped), ExB shear
//      (FusedNL::kx_exb_ pooled in nlps), ScratchArena(/*poison_override=*/true) 0xff quiet-NaN byte poisoning at
//      allocate and explicit inter-phase poison_async(0) boundaries, and 0-byte KREHM.
//   4. B6 Part-1 StepGraph composition (CUDA): RungeKutta4::advance on both collisionless and collisional 2-species EM
//      linear decks interleaved with ScratchArena(true)::poison_async(0) and Diagnostics_GK::loop (cfl_write sharing
//      slab with rhs): Step 0 runs uncaptured on stream 0, Step 1 captures once on StepGraph's blocking capture stream
//      and launches on stream 0, Step 2 replays the recorded graph reusing fixed arena slice addresses.
//   5. B6 Part-2a StepGraph composition (CUDA): fixed-dt nonlinear RungeKutta3 and RungeKutta4 on both FusedNL EM
//      (nx=32, ny=32) and !FusedNL real-space fallback EM (nx=16, ny=16) interleaved with Diagnostics_GK::loop and
//      ScratchArena(true)::poison_async(0), verifying Nonlinear_GK::terms f_stream J0apar/J0phi cudaMemsetAsync nodes
//      fork/join cleanly inside capture, exact want_memset counts, fixed nlps/rhs arena addresses across replays, and
//      zero leaked graphs/execs.
//   6. B6 Part-2b StepGraph + StepDt composition (CUDA, H-01): adaptive-dt nonlinear RungeKutta3 and RungeKutta4 across
//      ES 1-species Boltzmann FusedNL, EM 2-species FusedNL, and EM 2-species !FusedNL fallback, verifying in-graph
//      reduce_cfl_maxima(f, s_cap) precedes fork_streams(s_cap) and f_stream J0 memsets, persistent off-slab lifetimes
//      of cfl_maxima_ and StepDt buffers, single-capture replay across varying device_dts (key dt == 0), and exact
//      captured node counts (want_memset = S*Ns + S + S*Ns*(fapar>0 ? 2 : 1), memcpy = 1, external event_record = 1).
//   7. Diagnostics_GK write_free_energy gate (H-08): when free_energy = false, Diagnostics_GK omits tmpG from both
//      cfl_write reservation and Pass-2 slicing while preserving seal() exact consumption.
//   8. Stream-ordering sequence verification (M2-L5-04): self-tested happens-before sequence checker over interposed
//      stream/event/capture operations proving blocking stream flags, non-blocking syncStream slab isolation, legacy
//      stream-0 fencing between nlps, rhs, and cfl_write across all five eager steppers (SSPx2, SSPx3, Ketcheson10,
//      RungeKutta3, RungeKutta4), and strict fork/join bracketing across captured fixed-dt and adaptive-dt steps.
//
// Interposes cudart/HIP runtime, cuBLAS/hipBLAS, cuFFT/hipFFT, and NCCL/RCCL entry points so real production
// constructors, step methods, and destructors run on CPU with CUDA_VISIBLE_DEVICES="".
#include <sys/wait.h>
#include <unistd.h>
#include <algorithm>
#include <cerrno>
#include <cmath>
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
#include <utility>
#include <vector>
#include "gtest/gtest.h"
#include "mpi.h"
#include "netcdf.h"
#include "parameters.h"
#include "grids.h"
#include "geometry.h"
#include "fields.h"
#include "moments.h"
#include "linear.h"
#include "nonlinear.h"
#include "solver.h"
#include "timestepper.h"
#include "../../include/diagnostics.h"
#include "scratch_arena.h"
#include "element_count.h"

#if !defined(__CUDA_ARCH__) && !defined(__HIP_DEVICE_COMPILE__)
namespace {

enum class MemSpace { Device, PinnedHost };

struct AllocRecord {
  size_t bytes = 0;
  MemSpace space = MemSpace::Device;
  bool synthetic = false;
};

struct MemsetAsyncRecord {
  void* ptr = nullptr;
  int value = 0;
  size_t count = 0;
  uintptr_t stream = 0;
};

struct CopyRecord {
  void* dst = nullptr;
  const void* src = nullptr;
  size_t bytes = 0;
};

struct NcclCallRecord {
  const void* sendbuff = nullptr;
  void* recvbuff = nullptr;
  size_t count = 0;
  ncclDataType_t datatype = ncclFloat32;
};

enum class StreamOpKind {
  Work,
  SyncLegacy,
  StreamSync,
  EventRecord,
  StreamWaitEvent,
  BeginCapture,
  EndCapture,
  GraphLaunch,
};

struct StreamOp {
  StreamOpKind kind = StreamOpKind::Work;
  uintptr_t stream = 0;
  uintptr_t event = 0;
  bool touches_slab = false;
  bool in_capture = false;
  const char* tag = "";
};

struct RuntimeTracker {
  size_t device_mallocs = 0;
  size_t pinned_mallocs = 0;
  size_t device_bytes_allocated = 0;
  size_t live_device_bytes = 0;
  size_t live_pinned_bytes = 0;
  size_t space_mismatch_frees = 0;
  size_t unknown_frees = 0;
  size_t invalid_stream_destroys = 0;
  size_t invalid_event_destroys = 0;
  size_t invalid_blas_destroys = 0;
  size_t invalid_graph_destroys = 0;
  size_t capture_stream_violations = 0;
  size_t begin_captures = 0;
  size_t memset_space_errors = 0;
  size_t memset_async_space_errors = 0;
  size_t memcpy_space_errors = 0;
  size_t nccl_space_errors = 0;
  std::map<void*, AllocRecord> live_allocs;
  std::vector<MemsetAsyncRecord> memset_async_log;
  std::vector<CopyRecord> d2h_copies;
  std::vector<NcclCallRecord> nccl_allreduce_log;
  std::vector<NcclCallRecord> nccl_broadcast_log;
  std::set<cudaStream_t> live_streams;
  std::map<cudaStream_t, unsigned int> stream_flags;
  std::set<cudaEvent_t> live_events;
  std::set<ncclComm_t> live_comms;
  std::set<cublasHandle_t> live_blas_handles;
  std::map<cublasHandle_t, cudaStream_t> blas_handle_streams;
  std::set<cufftHandle> live_fft_plans;
  std::map<cufftHandle, cudaStream_t> fft_plan_streams;
  void* last_async_d2h_double_dst = nullptr;
  uintptr_t last_async_d2h_double_stream = 0;
  std::map<cudaEvent_t, double*> event_dt_host;
  std::vector<double> device_dts;
  size_t device_dt_next = 0;
  bool record_stream_ops = false;
  const unsigned char* tracked_slab_lo = nullptr;
  const unsigned char* tracked_slab_hi = nullptr;
  std::vector<StreamOp> stream_ops;
#if !defined(__HIPCC__)
  cudaStream_t capturing = nullptr;
  std::set<cudaStream_t> captured_streams;
  std::set<cudaStream_t> dirty_forked_streams;
  std::map<cudaEvent_t, cudaStream_t> captured_event_producers;
  std::set<cudaGraph_t> live_graphs;
  std::set<cudaGraphExec_t> live_execs;
  std::vector<uintptr_t> kernel_streams_in_capture;
  std::vector<uintptr_t> memset_streams_in_capture;
  size_t captured_memcpy_nodes = 0;
  size_t captured_event_record_nodes = 0;
  std::vector<std::pair<uintptr_t, uintptr_t>> graph_launches;
#endif
  uintptr_t next_handle = 0x50000;
#if defined(__HIPCC__)
  uintptr_t next_fft_plan = 300;  // hipfftHandle is a pointer type on AMD
#else
  cufftHandle next_fft_plan = 300;
#endif
  bool synthetic_huge_allocs = false;
  uintptr_t next_synthetic_va = 0x400000000000ULL;
};

RuntimeTracker g_rt;

bool overlaps_tracked_slab(const void* ptr, size_t bytes)
{
  if (!ptr || bytes == 0 || !g_rt.tracked_slab_lo || !g_rt.tracked_slab_hi) return false;
  const uintptr_t p0 = reinterpret_cast<uintptr_t>(ptr);
  const uintptr_t p1 = p0 + bytes;
  const uintptr_t s0 = reinterpret_cast<uintptr_t>(g_rt.tracked_slab_lo);
  const uintptr_t s1 = reinterpret_cast<uintptr_t>(g_rt.tracked_slab_hi);
  return p0 < s1 && s0 < p1;
}

void log_stream_op(StreamOpKind kind, cudaStream_t stream, cudaEvent_t event, bool touches_slab, const char* tag)
{
  if (!g_rt.record_stream_ops) return;
  bool in_cap = false;
#if !defined(__HIPCC__)
  in_cap = (g_rt.capturing != nullptr);
#endif
  g_rt.stream_ops.push_back(StreamOp{
      kind,
      reinterpret_cast<uintptr_t>(stream),
      reinterpret_cast<uintptr_t>(event),
      touches_slab,
      in_cap,
      tag,
  });
}

void clear_pinned_dt_binding(const void* ptr)
{
  if (g_rt.last_async_d2h_double_dst == ptr) {
    g_rt.last_async_d2h_double_dst = nullptr;
    g_rt.last_async_d2h_double_stream = 0;
  }
  for (auto it = g_rt.event_dt_host.begin(); it != g_rt.event_dt_host.end();) {
    if (it->second == ptr) it = g_rt.event_dt_host.erase(it);
    else ++it;
  }
}

void deliver_step_dt_on_sync(cudaEvent_t event)
{
  auto it = g_rt.event_dt_host.find(event);
  if (it != g_rt.event_dt_host.end() && it->second != nullptr) {
    *it->second = (g_rt.device_dt_next < g_rt.device_dts.size()) ? g_rt.device_dts[g_rt.device_dt_next++] : 0.005;
  }
}

struct RuntimeBaseline {
  size_t live_device_bytes;
  size_t live_pinned_bytes;
  size_t live_allocs_count;
  size_t live_streams_count;
  size_t live_events_count;
  size_t live_comms_count;
  size_t live_fft_plans_count;
  size_t live_blas_handles_count;
  size_t live_graphs_count;
  size_t live_execs_count;
};

RuntimeBaseline snapshot_rt()
{
  return RuntimeBaseline{
      g_rt.live_device_bytes,
      g_rt.live_pinned_bytes,
      g_rt.live_allocs.size(),
      g_rt.live_streams.size(),
      g_rt.live_events.size(),
      g_rt.live_comms.size(),
      g_rt.live_fft_plans.size(),
      g_rt.live_blas_handles.size(),
#if !defined(__HIPCC__)
      g_rt.live_graphs.size(),
      g_rt.live_execs.size(),
#else
      0u,
      0u,
#endif
  };
}

void expect_no_rt_errors()
{
  EXPECT_EQ(g_rt.unknown_frees, 0u);
  EXPECT_EQ(g_rt.space_mismatch_frees, 0u);
  EXPECT_EQ(g_rt.invalid_stream_destroys, 0u);
  EXPECT_EQ(g_rt.invalid_event_destroys, 0u);
  EXPECT_EQ(g_rt.invalid_blas_destroys, 0u);
  EXPECT_EQ(g_rt.invalid_graph_destroys, 0u);
  EXPECT_EQ(g_rt.capture_stream_violations, 0u);
  EXPECT_EQ(g_rt.memset_space_errors, 0u);
  EXPECT_EQ(g_rt.memset_async_space_errors, 0u);
  EXPECT_EQ(g_rt.memcpy_space_errors, 0u);
  EXPECT_EQ(g_rt.nccl_space_errors, 0u);
}

void expect_clean_teardown(const RuntimeBaseline& base)
{
  expect_no_rt_errors();
  const RuntimeBaseline after = snapshot_rt();
  EXPECT_EQ(after.live_device_bytes, base.live_device_bytes);
  EXPECT_EQ(after.live_pinned_bytes, base.live_pinned_bytes);
  EXPECT_EQ(after.live_allocs_count, base.live_allocs_count);
  EXPECT_EQ(after.live_streams_count, base.live_streams_count);
  EXPECT_EQ(after.live_events_count, base.live_events_count);
  EXPECT_EQ(after.live_comms_count, base.live_comms_count);
  EXPECT_EQ(after.live_fft_plans_count, base.live_fft_plans_count);
  EXPECT_EQ(after.live_blas_handles_count, base.live_blas_handles_count);
  EXPECT_EQ(after.live_graphs_count, base.live_graphs_count);
  EXPECT_EQ(after.live_execs_count, base.live_execs_count);
}

RuntimeBaseline diff_rt(const RuntimeBaseline& before, const RuntimeBaseline& after)
{
  return RuntimeBaseline{
      after.live_device_bytes - before.live_device_bytes,
      after.live_pinned_bytes - before.live_pinned_bytes,
      after.live_allocs_count - before.live_allocs_count,
      after.live_streams_count - before.live_streams_count,
      after.live_events_count - before.live_events_count,
      after.live_comms_count - before.live_comms_count,
      after.live_fft_plans_count - before.live_fft_plans_count,
      after.live_blas_handles_count - before.live_blas_handles_count,
      after.live_graphs_count - before.live_graphs_count,
      after.live_execs_count - before.live_execs_count,
  };
}

void expect_equal_teardown_delta(const RuntimeBaseline& cand_delta, const RuntimeBaseline& ref_delta)
{
  expect_no_rt_errors();
  EXPECT_EQ(cand_delta.live_device_bytes, ref_delta.live_device_bytes);
  EXPECT_EQ(cand_delta.live_pinned_bytes, ref_delta.live_pinned_bytes);
  EXPECT_EQ(cand_delta.live_allocs_count, ref_delta.live_allocs_count);
  EXPECT_EQ(cand_delta.live_streams_count, ref_delta.live_streams_count);
  EXPECT_EQ(cand_delta.live_events_count, ref_delta.live_events_count);
  EXPECT_EQ(cand_delta.live_comms_count, ref_delta.live_comms_count);
  EXPECT_EQ(cand_delta.live_fft_plans_count, ref_delta.live_fft_plans_count);
  EXPECT_EQ(cand_delta.live_blas_handles_count, ref_delta.live_blas_handles_count);
  EXPECT_EQ(cand_delta.live_graphs_count, ref_delta.live_graphs_count);
  EXPECT_EQ(cand_delta.live_execs_count, ref_delta.live_execs_count);
}

// Allocate 256-byte-aligned host memory (matching cudaMalloc's 256-byte alignment guarantee required by PhaseCursor),
// poisoning device memory with 0x5A (+1.5364958e+16f) while tracking exact requested size for slice bounds checks.
void* record_alloc(size_t size, MemSpace space)
{
  const size_t padded = std::max<size_t>(256, ((size + 255) / 256) * 256);
  void* p = nullptr;
  const bool synth = g_rt.synthetic_huge_allocs && size > (1ULL << 26);
  if (synth) {
    const uintptr_t base = (g_rt.next_synthetic_va + 255ULL) & ~255ULL;
    g_rt.next_synthetic_va = base + padded + 4096ULL;
    p = reinterpret_cast<void*>(base);
  } else {
    if (posix_memalign(&p, 256, padded) != 0 || p == nullptr) return nullptr;
    std::memset(p, (space == MemSpace::Device) ? 0x5A : 0x00, padded);
  }
  g_rt.live_allocs[p] = AllocRecord{size, space, synth};
  if (space == MemSpace::Device) {
    g_rt.device_mallocs++;
    g_rt.device_bytes_allocated += size;
    g_rt.live_device_bytes += size;
  } else {
    g_rt.pinned_mallocs++;
    g_rt.live_pinned_bytes += size;
  }
  return p;
}

bool record_free(void* ptr, MemSpace expected_space)
{
  if (ptr == nullptr) return true;
  auto it = g_rt.live_allocs.find(ptr);
  if (it == g_rt.live_allocs.end()) {
    g_rt.unknown_frees++;
    return false;
  }
  if (it->second.space != expected_space) {
    g_rt.space_mismatch_frees++;
    return false;
  }
  if (it->second.space == MemSpace::Device) {
    g_rt.live_device_bytes -= it->second.bytes;
  } else {
    g_rt.live_pinned_bytes -= it->second.bytes;
  }
  const bool synth = it->second.synthetic;
  g_rt.live_allocs.erase(it);
  if (!synth) std::free(ptr);
  return true;
}

bool is_synthetic_slice(const void* ptr)
{
  if (!ptr) return false;
  auto it = g_rt.live_allocs.upper_bound(const_cast<void*>(ptr));
  if (it == g_rt.live_allocs.begin()) return false;
  --it;
  const uintptr_t base = reinterpret_cast<uintptr_t>(it->first);
  const uintptr_t cur = reinterpret_cast<uintptr_t>(ptr);
  return cur >= base && static_cast<size_t>(cur - base) < it->second.bytes && it->second.synthetic;
}

bool check_alloc_slice(const void* ptr, size_t bytes, bool allow_pinned)
{
  if (!ptr) return bytes == 0;
  auto it = g_rt.live_allocs.upper_bound(const_cast<void*>(ptr));
  if (it == g_rt.live_allocs.begin()) return false;
  --it;
  if (!allow_pinned && it->second.space != MemSpace::Device) return false;
  const uintptr_t base = reinterpret_cast<uintptr_t>(it->first);
  const uintptr_t cur = reinterpret_cast<uintptr_t>(ptr);
  if (cur < base) return false;
  const size_t offset = static_cast<size_t>(cur - base);
  return offset <= it->second.bytes && bytes <= (it->second.bytes - offset);
}

bool check_device_slice(const void* ptr, size_t bytes)
{
  return check_alloc_slice(ptr, bytes, /*allow_pinned=*/false);
}

bool check_memset_target(const void* ptr, size_t count)
{
  if (!check_device_slice(ptr, count)) {
    g_rt.memset_space_errors++;
    return false;
  }
  return true;
}

// CUDA allows cudaMemsetAsync on both device and cudaMallocHost pinned memory (e.g. Solver_GK::zero(nbar)).
bool check_memset_async_target(const void* ptr, size_t count)
{
  if (!check_alloc_slice(ptr, count, /*allow_pinned=*/true)) {
    g_rt.memset_async_space_errors++;
    return false;
  }
  return true;
}

bool check_memcpy_bounds(const void* dst, const void* src, size_t count, bool dst_dev, bool src_dev, bool allow_uva = false)
{
  if (dst_dev && !check_alloc_slice(dst, count, allow_uva)) {
    g_rt.memcpy_space_errors++;
    return false;
  }
  if (src_dev && !check_alloc_slice(src, count, allow_uva)) {
    g_rt.memcpy_space_errors++;
    return false;
  }
  return true;
}

size_t nccl_elem_bytes(ncclDataType_t datatype)
{
  switch (datatype) {
  case ncclInt8:
  case ncclUint8:
    return 1;
  case ncclFloat16:
#if defined(NCCL_VERSION_CODE) && NCCL_VERSION_CODE >= 21000
  case ncclBfloat16:
#endif
    return 2;
  case ncclInt32:
  case ncclUint32:
  case ncclFloat32:
    return 4;
  case ncclInt64:
  case ncclUint64:
  case ncclFloat64:
    return 8;
  default:
    return 4;
  }
}

}  // namespace

extern "C" {

ncclResult_t ncclGetUniqueId(ncclUniqueId* uniqueId)
{
  if (uniqueId) *uniqueId = ncclUniqueId{};
  return ncclSuccess;
}

ncclResult_t ncclCommInitRank(ncclComm_t* comm, int, ncclUniqueId, int)
{
  ncclComm_t c = reinterpret_cast<ncclComm_t>(g_rt.next_handle += 8);
  *comm = c;
  g_rt.live_comms.insert(c);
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
  ncclComm_t c = reinterpret_cast<ncclComm_t>(g_rt.next_handle += 8);
  *newcomm = c;
  g_rt.live_comms.insert(c);
  return ncclSuccess;
}
#endif

ncclResult_t ncclCommDestroy(ncclComm_t comm)
{
  if (comm) g_rt.live_comms.erase(comm);
  return ncclSuccess;
}

const char* ncclGetErrorString(ncclResult_t) { return "ncclSuccess"; }
ncclResult_t ncclGroupStart() { return ncclSuccess; }
ncclResult_t ncclGroupEnd() { return ncclSuccess; }

ncclResult_t ncclSend(const void* sendbuff, size_t count, ncclDataType_t datatype, int, ncclComm_t, cudaStream_t stream)
{
  const size_t bytes = count * nccl_elem_bytes(datatype);
  if (!check_device_slice(sendbuff, bytes)) {
    g_rt.nccl_space_errors++;
    return ncclInvalidArgument;
  }
  log_stream_op(StreamOpKind::Work, stream, nullptr, overlaps_tracked_slab(sendbuff, bytes), "ncclSend");
  return ncclSuccess;
}

ncclResult_t ncclRecv(void* recvbuff, size_t count, ncclDataType_t datatype, int, ncclComm_t, cudaStream_t stream)
{
  const size_t bytes = count * nccl_elem_bytes(datatype);
  if (!check_device_slice(recvbuff, bytes)) {
    g_rt.nccl_space_errors++;
    return ncclInvalidArgument;
  }
  log_stream_op(StreamOpKind::Work, stream, nullptr, overlaps_tracked_slab(recvbuff, bytes), "ncclRecv");
  return ncclSuccess;
}

ncclResult_t ncclAllReduce(const void* sendbuff, void* recvbuff, size_t count, ncclDataType_t datatype, ncclRedOp_t,
                           ncclComm_t, cudaStream_t stream)
{
  const size_t bytes = count * nccl_elem_bytes(datatype);
  if (!check_device_slice(sendbuff, bytes) || !check_device_slice(recvbuff, bytes)) {
    g_rt.nccl_space_errors++;
    return ncclInvalidArgument;
  }
  log_stream_op(StreamOpKind::Work, stream, nullptr,
                overlaps_tracked_slab(sendbuff, bytes) || overlaps_tracked_slab(recvbuff, bytes), "ncclAllReduce");
  g_rt.nccl_allreduce_log.push_back(NcclCallRecord{sendbuff, recvbuff, count, datatype});
  if (sendbuff != recvbuff && bytes > 0 && !is_synthetic_slice(sendbuff) && !is_synthetic_slice(recvbuff)) {
    std::memcpy(recvbuff, sendbuff, bytes);
  }
  return ncclSuccess;
}

ncclResult_t ncclBroadcast(const void* sendbuff, void* recvbuff, size_t count, ncclDataType_t datatype, int,
                           ncclComm_t, cudaStream_t stream)
{
  const size_t bytes = count * nccl_elem_bytes(datatype);
  if (!check_device_slice(sendbuff, bytes) || !check_device_slice(recvbuff, bytes)) {
    g_rt.nccl_space_errors++;
    return ncclInvalidArgument;
  }
  log_stream_op(StreamOpKind::Work, stream, nullptr,
                overlaps_tracked_slab(sendbuff, bytes) || overlaps_tracked_slab(recvbuff, bytes), "ncclBroadcast");
  g_rt.nccl_broadcast_log.push_back(NcclCallRecord{sendbuff, recvbuff, count, datatype});
  if (sendbuff != recvbuff && bytes > 0 && !is_synthetic_slice(sendbuff) && !is_synthetic_slice(recvbuff)) {
    std::memcpy(recvbuff, sendbuff, bytes);
  }
  return ncclSuccess;
}

}  // extern "C"

#if defined(__HIPCC__)
namespace {
struct HipCallCfg { dim3 grid{1, 1, 1}; dim3 block{1, 1, 1}; size_t shmem = 0; hipStream_t stream = nullptr; };
thread_local std::vector<HipCallCfg> g_hip_cfg_stack;
}  // namespace

extern "C" {

hipError_t hipGetDevice(int* device) { if (device) *device = 0; return hipSuccess; }
hipError_t hipSetDevice(int) { return hipSuccess; }
hipError_t hipGetDeviceCount(int* count) { if (count) *count = 1; return hipSuccess; }

hipError_t hipGetDeviceProperties(hipDeviceProp_t* prop, int)
{
  if (!prop) return hipErrorInvalidValue;
  *prop = hipDeviceProp_t{};
  prop->major = 9;
  prop->minor = 0;
  prop->multiProcessorCount = 108;
  prop->warpSize = 64;
  prop->maxThreadsPerBlock = 1024;
  prop->maxThreadsPerMultiProcessor = 2048;
  prop->regsPerBlock = 65536;
  prop->sharedMemPerBlock = 65536;
  prop->sharedMemPerMultiprocessor = 65536;
  prop->maxThreadsDim[0] = 1024;
  prop->maxThreadsDim[1] = 1024;
  prop->maxThreadsDim[2] = 64;
  prop->maxGridSize[0] = 2147483647;
  prop->maxGridSize[1] = 65535;
  prop->maxGridSize[2] = 65535;
  return hipSuccess;
}

hipError_t hipDeviceGetAttribute(int* value, hipDeviceAttribute_t attr, int)
{
  if (!value) return hipErrorInvalidValue;
  if (attr == hipDeviceAttributeComputeCapabilityMajor) *value = 9;
  else if (attr == hipDeviceAttributeComputeCapabilityMinor) *value = 0;
  else if (attr == hipDeviceAttributeMultiprocessorCount) *value = 108;
  else *value = 64;
  return hipSuccess;
}

hipError_t hipFuncGetAttributes(hipFuncAttributes* attr, const void*)
{
  if (!attr) return hipErrorInvalidValue;
  *attr = hipFuncAttributes{};
  attr->numRegs = 64;
  attr->maxThreadsPerBlock = 1024;
  attr->maxDynamicSharedSizeBytes = 65536;
  return hipSuccess;
}

hipError_t hipFuncSetAttribute(const void*, hipFuncAttribute, int) { return hipSuccess; }
hipError_t hipOccupancyMaxActiveBlocksPerMultiprocessorWithFlags(
    int* numBlocks, const void*, int blockSize, size_t, unsigned int)
{
  if (!numBlocks || blockSize <= 0) return hipErrorInvalidValue;
  *numBlocks = std::max(1, 2048 / blockSize);
  return hipSuccess;
}
hipError_t hipOccupancyMaxActiveBlocksPerMultiprocessor(
    int* numBlocks, const void* f, int blockSize, size_t dynamicSMemSize)
{
  return hipOccupancyMaxActiveBlocksPerMultiprocessorWithFlags(numBlocks, f, blockSize, dynamicSMemSize, 0);
}
hipError_t hipMalloc(void** ptr, size_t size) { *ptr = record_alloc(size, MemSpace::Device); return *ptr ? hipSuccess : hipErrorMemoryAllocation; }
hipError_t hipFree(void* ptr) { return record_free(ptr, MemSpace::Device) ? hipSuccess : hipErrorInvalidValue; }
hipError_t hipHostMalloc(void** ptr, size_t size, unsigned int) { *ptr = record_alloc(size, MemSpace::PinnedHost); return *ptr ? hipSuccess : hipErrorMemoryAllocation; }
hipError_t hipHostFree(void* ptr)
{
  clear_pinned_dt_binding(ptr);
  return record_free(ptr, MemSpace::PinnedHost) ? hipSuccess : hipErrorInvalidValue;
}

hipError_t hipMemcpy(void* dst, const void* src, size_t count, hipMemcpyKind kind)
{
  if (kind == hipMemcpyHostToDevice && !check_memcpy_bounds(dst, src, count, true, false)) return hipErrorInvalidValue;
  if (kind == hipMemcpyDeviceToHost) {
    if (!check_memcpy_bounds(dst, src, count, false, true)) return hipErrorInvalidValue;
    g_rt.d2h_copies.push_back(CopyRecord{dst, src, count});
  }
  if (kind == hipMemcpyDeviceToDevice && !check_memcpy_bounds(dst, src, count, true, true, true)) return hipErrorInvalidValue;
  log_stream_op(StreamOpKind::SyncLegacy, nullptr, nullptr,
                overlaps_tracked_slab(dst, count) || overlaps_tracked_slab(src, count), "hipMemcpy");
  if (dst && src && count > 0 && !is_synthetic_slice(dst) && !is_synthetic_slice(src)) std::memcpy(dst, src, count);
  return hipSuccess;
}

hipError_t hipMemcpyAsync(void* dst, const void* src, size_t count, hipMemcpyKind kind, hipStream_t stream)
{
  if (kind == hipMemcpyHostToDevice && !check_memcpy_bounds(dst, src, count, true, false)) return hipErrorInvalidValue;
  if (kind == hipMemcpyDeviceToHost) {
    if (!check_memcpy_bounds(dst, src, count, false, true)) return hipErrorInvalidValue;
    g_rt.d2h_copies.push_back(CopyRecord{dst, src, count});
    auto it = g_rt.live_allocs.find(dst);
    if (count == sizeof(double) && it != g_rt.live_allocs.end() && it->second.space == MemSpace::PinnedHost) {
      g_rt.last_async_d2h_double_dst = dst;
      g_rt.last_async_d2h_double_stream = reinterpret_cast<uintptr_t>(stream);
    }
  }
  if (kind == hipMemcpyDeviceToDevice && !check_memcpy_bounds(dst, src, count, true, true, true)) return hipErrorInvalidValue;
  log_stream_op(StreamOpKind::Work, stream, nullptr,
                overlaps_tracked_slab(dst, count) || overlaps_tracked_slab(src, count), "hipMemcpyAsync");
  if (dst && src && count > 0 && !is_synthetic_slice(dst) && !is_synthetic_slice(src)) std::memcpy(dst, src, count);
  return hipSuccess;
}

hipError_t hipMemcpyToSymbol(const void*, const void*, size_t, size_t, hipMemcpyKind) { return hipSuccess; }
hipError_t hipMemcpyFromSymbol(void* dst, const void*, size_t count, size_t, hipMemcpyKind)
{
  if (dst && count > 0) std::memset(dst, 0, count);
  return hipSuccess;
}
hipError_t hipMemset(void* dst, int value, size_t count)
{
  if (!check_memset_target(dst, count)) return hipErrorInvalidValue;
  log_stream_op(StreamOpKind::SyncLegacy, nullptr, nullptr, overlaps_tracked_slab(dst, count), "hipMemset");
  if (dst && count > 0 && !is_synthetic_slice(dst)) std::memset(dst, value, count);
  return hipSuccess;
}
hipError_t hipMemsetAsync(void* dst, int value, size_t count, hipStream_t stream)
{
  if (!check_memset_async_target(dst, count)) return hipErrorInvalidValue;
  log_stream_op(StreamOpKind::Work, stream, nullptr, overlaps_tracked_slab(dst, count), "hipMemsetAsync");
  g_rt.memset_async_log.push_back(MemsetAsyncRecord{dst, value, count, reinterpret_cast<uintptr_t>(stream)});
  if (dst && count > 0 && !is_synthetic_slice(dst)) std::memset(dst, value, count);
  return hipSuccess;
}

hipError_t hipStreamCreateWithFlags(hipStream_t* pStream, unsigned int flags)
{
  hipStream_t s = reinterpret_cast<hipStream_t>(g_rt.next_handle += 8);
  *pStream = s;
  g_rt.live_streams.insert(s);
  g_rt.stream_flags[s] = flags;
  return hipSuccess;
}
hipError_t hipStreamCreate(hipStream_t* pStream) { return hipStreamCreateWithFlags(pStream, 0); }
hipError_t hipStreamDestroy(hipStream_t stream)
{
  auto it = g_rt.live_streams.find(stream);
  if (it == g_rt.live_streams.end()) { g_rt.invalid_stream_destroys++; return hipErrorInvalidValue; }
  g_rt.live_streams.erase(it);
  g_rt.stream_flags.erase(stream);
  return hipSuccess;
}
hipError_t hipStreamIsCapturing(hipStream_t, hipStreamCaptureStatus* pCaptureStatus)
{
  if (!pCaptureStatus) return hipErrorInvalidValue;
  *pCaptureStatus = hipStreamCaptureStatusNone;
  return hipSuccess;
}
hipError_t hipEventCreateWithFlags(hipEvent_t* event, unsigned int)
{
  hipEvent_t e = reinterpret_cast<hipEvent_t>(g_rt.next_handle += 8);
  *event = e;
  g_rt.live_events.insert(e);
  return hipSuccess;
}
hipError_t hipEventCreate(hipEvent_t* event) { return hipEventCreateWithFlags(event, 0); }
hipError_t hipEventDestroy(hipEvent_t event)
{
  auto it = g_rt.live_events.find(event);
  if (it == g_rt.live_events.end()) { g_rt.invalid_event_destroys++; return hipErrorInvalidValue; }
  g_rt.live_events.erase(it);
  g_rt.event_dt_host.erase(event);
  return hipSuccess;
}
hipError_t hipEventRecordWithFlags(hipEvent_t event, hipStream_t stream, unsigned int flags)
{
  if (flags & hipEventRecordExternal) return hipErrorIllegalState;
  if (g_rt.live_events.find(event) == g_rt.live_events.end()) return hipErrorInvalidValue;
  if (g_rt.last_async_d2h_double_dst != nullptr &&
      g_rt.last_async_d2h_double_stream == reinterpret_cast<uintptr_t>(stream)) {
    g_rt.event_dt_host[event] = static_cast<double*>(g_rt.last_async_d2h_double_dst);
  }
  log_stream_op(StreamOpKind::EventRecord, stream, event, false, "hipEventRecord");
  return hipSuccess;
}
hipError_t hipEventRecord(hipEvent_t event, hipStream_t stream)
{
  return hipEventRecordWithFlags(event, stream, 0);
}
hipError_t hipEventSynchronize(hipEvent_t event)
{
  if (g_rt.live_events.find(event) == g_rt.live_events.end()) return hipErrorInvalidValue;
  deliver_step_dt_on_sync(event);
  return hipSuccess;
}
hipError_t hipStreamWaitEvent(hipStream_t stream, hipEvent_t event, unsigned int)
{
  if (g_rt.live_events.find(event) == g_rt.live_events.end()) return hipErrorInvalidValue;
  log_stream_op(StreamOpKind::StreamWaitEvent, stream, event, false, "hipStreamWaitEvent");
  return hipSuccess;
}
hipError_t hipStreamSynchronize(hipStream_t stream)
{
  log_stream_op(StreamOpKind::StreamSync, stream, nullptr, false, "hipStreamSynchronize");
  return hipSuccess;
}
hipError_t hipDeviceSynchronize(void)
{
  log_stream_op(StreamOpKind::SyncLegacy, nullptr, nullptr, false, "hipDeviceSynchronize");
  return hipSuccess;
}
hipError_t hipGetLastError(void) { return hipSuccess; }
hipError_t hipPeekAtLastError(void) { return hipSuccess; }
const char* hipGetErrorString(hipError_t) { return "hipSuccess"; }
const char* hipGetErrorName(hipError_t) { return "hipSuccess"; }
hipError_t __hipPushCallConfiguration(dim3 grid, dim3 block, size_t shmem, hipStream_t stream)
{
  g_hip_cfg_stack.push_back(HipCallCfg{grid, block, shmem, stream});
  return hipSuccess;
}
hipError_t __hipPopCallConfiguration(dim3* grid, dim3* block, size_t* shmem, hipStream_t* stream)
{
  HipCallCfg cfg;
  if (!g_hip_cfg_stack.empty()) {
    cfg = g_hip_cfg_stack.back();
    g_hip_cfg_stack.pop_back();
  }
  if (grid) *grid = cfg.grid;
  if (block) *block = cfg.block;
  if (shmem) *shmem = cfg.shmem;
  if (stream) *stream = cfg.stream;
  return hipSuccess;
}
hipError_t hipLaunchKernel(const void*, dim3, dim3, void**, size_t, hipStream_t stream)
{
  log_stream_op(StreamOpKind::Work, stream, nullptr, false, "hipLaunchKernel");
  return hipSuccess;
}

hipblasStatus_t hipblasCreate(hipblasHandle_t* handle)
{
  *handle = reinterpret_cast<hipblasHandle_t>(g_rt.next_handle += 8);
  g_rt.live_blas_handles.insert(*handle);
  g_rt.blas_handle_streams[*handle] = nullptr;
  return HIPBLAS_STATUS_SUCCESS;
}
hipblasStatus_t hipblasDestroy(hipblasHandle_t handle)
{
  auto it = g_rt.live_blas_handles.find(handle);
  if (it == g_rt.live_blas_handles.end()) { g_rt.invalid_blas_destroys++; return HIPBLAS_STATUS_NOT_INITIALIZED; }
  g_rt.live_blas_handles.erase(it);
  g_rt.blas_handle_streams.erase(handle);
  return HIPBLAS_STATUS_SUCCESS;
}
hipblasStatus_t hipblasSetStream(hipblasHandle_t handle, hipStream_t stream)
{
  g_rt.blas_handle_streams[handle] = stream;
  return HIPBLAS_STATUS_SUCCESS;
}
hipblasStatus_t hipblasSgemmStridedBatched(
    hipblasHandle_t handle, hipblasOperation_t, hipblasOperation_t,
    int, int, int, const float*, const float* A, int, long long,  // hipBLAS 3 (ROCm 7): long long strides
    const float* B, int, long long, const float*, float* C, int, long long, int)
{
  auto it = g_rt.blas_handle_streams.find(handle);
  const hipStream_t s = (it != g_rt.blas_handle_streams.end()) ? it->second : nullptr;
  log_stream_op(StreamOpKind::Work, s, nullptr,
                overlaps_tracked_slab(A, sizeof(float)) || overlaps_tracked_slab(B, sizeof(float)) ||
                    overlaps_tracked_slab(C, sizeof(float)),
                "hipblasSgemmStridedBatched");
  return HIPBLAS_STATUS_SUCCESS;
}

hipfftResult hipfftCreate(hipfftHandle* plan)
{
  *plan = reinterpret_cast<hipfftHandle>(++g_rt.next_fft_plan);
  g_rt.live_fft_plans.insert(*plan);
  g_rt.fft_plan_streams[*plan] = nullptr;
  return HIPFFT_SUCCESS;
}
hipfftResult hipfftDestroy(hipfftHandle plan)
{
  g_rt.live_fft_plans.erase(plan);
  g_rt.fft_plan_streams.erase(plan);
  return HIPFFT_SUCCESS;
}
hipfftResult hipfftMakePlanMany(hipfftHandle, int, int*, int*, int, int, int*, int, int, hipfftType, int, size_t* ws) { if (ws) *ws = 0; return HIPFFT_SUCCESS; }
hipfftResult hipfftSetStream(hipfftHandle plan, hipStream_t stream)
{
  g_rt.fft_plan_streams[plan] = stream;
  return HIPFFT_SUCCESS;
}
hipfftResult hipfftPlan1d(hipfftHandle* plan, int, hipfftType, int)
{
  *plan = reinterpret_cast<hipfftHandle>(++g_rt.next_fft_plan);
  g_rt.live_fft_plans.insert(*plan);
  g_rt.fft_plan_streams[*plan] = nullptr;
  return HIPFFT_SUCCESS;
}
hipfftResult hipfftXtSetCallback(hipfftHandle, void**, hipfftXtCallbackType, void**) { return HIPFFT_SUCCESS; }
hipfftResult hipfftXtClearCallback(hipfftHandle, hipfftXtCallbackType) { return HIPFFT_SUCCESS; }
hipfftResult hipfftExecC2C(hipfftHandle plan, hipfftComplex* idata, hipfftComplex* odata, int)
{
  if (!check_device_slice(idata, sizeof(hipfftComplex)) || !check_device_slice(odata, sizeof(hipfftComplex))) {
    g_rt.memcpy_space_errors++;
    return HIPFFT_INVALID_VALUE;
  }
  auto it = g_rt.fft_plan_streams.find(plan);
  const hipStream_t s = (it != g_rt.fft_plan_streams.end()) ? it->second : nullptr;
  log_stream_op(StreamOpKind::Work, s, nullptr,
                overlaps_tracked_slab(idata, sizeof(hipfftComplex)) || overlaps_tracked_slab(odata, sizeof(hipfftComplex)),
                "hipfftExecC2C");
  return HIPFFT_SUCCESS;
}
hipfftResult hipfftExecR2C(hipfftHandle plan, hipfftReal* idata, hipfftComplex* odata)
{
  if (!check_device_slice(idata, sizeof(hipfftReal)) || !check_device_slice(odata, sizeof(hipfftComplex))) {
    g_rt.memcpy_space_errors++;
    return HIPFFT_INVALID_VALUE;
  }
  auto it = g_rt.fft_plan_streams.find(plan);
  const hipStream_t s = (it != g_rt.fft_plan_streams.end()) ? it->second : nullptr;
  log_stream_op(StreamOpKind::Work, s, nullptr,
                overlaps_tracked_slab(idata, sizeof(hipfftReal)) || overlaps_tracked_slab(odata, sizeof(hipfftComplex)),
                "hipfftExecR2C");
  return HIPFFT_SUCCESS;
}
hipfftResult hipfftExecC2R(hipfftHandle plan, hipfftComplex* idata, hipfftReal* odata)
{
  if (!check_device_slice(idata, sizeof(hipfftComplex)) || !check_device_slice(odata, sizeof(hipfftReal))) {
    g_rt.memcpy_space_errors++;
    return HIPFFT_INVALID_VALUE;
  }
  auto it = g_rt.fft_plan_streams.find(plan);
  const hipStream_t s = (it != g_rt.fft_plan_streams.end()) ? it->second : nullptr;
  log_stream_op(StreamOpKind::Work, s, nullptr,
                overlaps_tracked_slab(idata, sizeof(hipfftComplex)) || overlaps_tracked_slab(odata, sizeof(hipfftReal)),
                "hipfftExecC2R");
  return HIPFFT_SUCCESS;
}

}  // extern "C"
#else
namespace {
#ifdef __CUDA_ARCH_LIST__
constexpr int kHostArchList[] = {__CUDA_ARCH_LIST__};
constexpr int kStubPtxVersion = kHostArchList[0] / 10;
#else
constexpr int kStubPtxVersion = 80;
#endif
}  // namespace

extern "C" {

cudaError_t CUDARTAPI cudaGetDevice(int* device) { if (device) *device = 0; return cudaSuccess; }
cudaError_t CUDARTAPI cudaSetDevice(int) { return cudaSuccess; }
cudaError_t CUDARTAPI cudaGetDeviceCount(int* count) { if (count) *count = 1; return cudaSuccess; }

cudaError_t CUDARTAPI cudaGetDeviceProperties(cudaDeviceProp* prop, int)
{
  if (!prop) return cudaErrorInvalidValue;
  *prop = cudaDeviceProp{};
  prop->major = kStubPtxVersion / 10;
  prop->minor = kStubPtxVersion % 10;
  prop->multiProcessorCount = 108;
  prop->warpSize = 32;
  prop->maxThreadsPerBlock = 1024;
  prop->maxThreadsPerMultiProcessor = 2048;
  prop->maxBlocksPerMultiProcessor = 32;
  prop->regsPerBlock = 65536;
  prop->regsPerMultiprocessor = 65536;
  prop->sharedMemPerBlock = 49152;
  prop->sharedMemPerMultiprocessor = 167936;
  prop->sharedMemPerBlockOptin = 166912;
  prop->reservedSharedMemPerBlock = 1024;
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
  switch (attr) {
  case cudaDevAttrComputeCapabilityMajor:
    *value = kStubPtxVersion / 10;
    break;
  case cudaDevAttrComputeCapabilityMinor:
    *value = kStubPtxVersion % 10;
    break;
  case cudaDevAttrMultiProcessorCount:
    *value = 108;
    break;
  case cudaDevAttrMaxThreadsPerBlock:
    *value = 1024;
    break;
  case cudaDevAttrWarpSize:
    *value = 32;
    break;
  case cudaDevAttrClockRate:
    *value = 1410000;
    break;
  case cudaDevAttrComputeMode:
  case cudaDevAttrIntegrated:
    *value = 0;
    break;
  default:
    *value = 1;
    break;
  }
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaFuncGetAttributes(cudaFuncAttributes* attr, const void*)
{
  if (!attr) return cudaErrorInvalidValue;
  *attr = cudaFuncAttributes{};
  attr->ptxVersion = kStubPtxVersion;
  attr->binaryVersion = kStubPtxVersion;
  attr->numRegs = 64;
  attr->maxThreadsPerBlock = 1024;
  attr->maxDynamicSharedSizeBytes = 49152;
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaFuncSetAttribute(const void*, cudaFuncAttribute, int) { return cudaSuccess; }
cudaError_t CUDARTAPI cudaOccupancyMaxActiveBlocksPerMultiprocessorWithFlags(
    int* numBlocks, const void*, int blockSize, size_t, unsigned int)
{
  if (!numBlocks || blockSize <= 0) return cudaErrorInvalidValue;
  *numBlocks = std::max(1, 2048 / blockSize);
  return cudaSuccess;
}
cudaError_t CUDARTAPI cudaOccupancyMaxActiveBlocksPerMultiprocessor(
    int* numBlocks, const void* func, int blockSize, size_t dynamicSMemSize)
{
  return cudaOccupancyMaxActiveBlocksPerMultiprocessorWithFlags(numBlocks, func, blockSize, dynamicSMemSize, 0);
}
cudaError_t CUDARTAPI cudaMalloc(void** devPtr, size_t size)
{
  if (g_rt.capturing != nullptr) { g_rt.capture_stream_violations++; return cudaErrorStreamCaptureUnsupported; }
  *devPtr = record_alloc(size, MemSpace::Device);
  return *devPtr ? cudaSuccess : cudaErrorMemoryAllocation;
}
cudaError_t CUDARTAPI cudaFree(void* devPtr)
{
  if (g_rt.capturing != nullptr) { g_rt.capture_stream_violations++; return cudaErrorStreamCaptureUnsupported; }
  return record_free(devPtr, MemSpace::Device) ? cudaSuccess : cudaErrorInvalidDevicePointer;
}
cudaError_t CUDARTAPI cudaMallocHost(void** ptr, size_t size)
{
  if (g_rt.capturing != nullptr) { g_rt.capture_stream_violations++; return cudaErrorStreamCaptureUnsupported; }
  *ptr = record_alloc(size, MemSpace::PinnedHost);
  return *ptr ? cudaSuccess : cudaErrorMemoryAllocation;
}
// cuda_runtime.h's template cudaMallocHost(T**, size_t) forwards to cudaHostAlloc (e.g. StepDt<Coefs>::dt_host_).
cudaError_t CUDARTAPI cudaHostAlloc(void** ptr, size_t size, unsigned int)
{
  return cudaMallocHost(ptr, size);
}
cudaError_t CUDARTAPI cudaFreeHost(void* ptr)
{
  if (g_rt.capturing != nullptr) { g_rt.capture_stream_violations++; return cudaErrorStreamCaptureUnsupported; }
  clear_pinned_dt_binding(ptr);
  return record_free(ptr, MemSpace::PinnedHost) ? cudaSuccess : cudaErrorInvalidValue;
}

cudaError_t CUDARTAPI cudaMemcpy(void* dst, const void* src, size_t count, cudaMemcpyKind kind)
{
  if (g_rt.capturing != nullptr) { g_rt.capture_stream_violations++; return cudaErrorStreamCaptureImplicit; }
  if (kind == cudaMemcpyHostToDevice && !check_memcpy_bounds(dst, src, count, true, false)) return cudaErrorInvalidValue;
  if (kind == cudaMemcpyDeviceToHost) {
    if (!check_memcpy_bounds(dst, src, count, false, true)) return cudaErrorInvalidValue;
    g_rt.d2h_copies.push_back(CopyRecord{dst, src, count});
  }
  if (kind == cudaMemcpyDeviceToDevice && !check_memcpy_bounds(dst, src, count, true, true, true)) return cudaErrorInvalidValue;
  log_stream_op(StreamOpKind::SyncLegacy, nullptr, nullptr,
                overlaps_tracked_slab(dst, count) || overlaps_tracked_slab(src, count), "cudaMemcpy");
  if (dst && src && count > 0 && !is_synthetic_slice(dst) && !is_synthetic_slice(src)) std::memcpy(dst, src, count);
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaMemcpyAsync(void* dst, const void* src, size_t count, cudaMemcpyKind kind, cudaStream_t stream)
{
  if (g_rt.capturing != nullptr) {
    if (stream == nullptr || g_rt.captured_streams.count(stream) == 0) {
      g_rt.capture_stream_violations++;
      return cudaErrorStreamCaptureImplicit;
    }
    if (stream != g_rt.capturing) g_rt.dirty_forked_streams.insert(stream);
    g_rt.captured_memcpy_nodes++;
  }
  if (kind == cudaMemcpyHostToDevice && !check_memcpy_bounds(dst, src, count, true, false)) return cudaErrorInvalidValue;
  if (kind == cudaMemcpyDeviceToHost) {
    if (!check_memcpy_bounds(dst, src, count, false, true)) return cudaErrorInvalidValue;
    g_rt.d2h_copies.push_back(CopyRecord{dst, src, count});
    auto it = g_rt.live_allocs.find(dst);
    if (count == sizeof(double) && it != g_rt.live_allocs.end() && it->second.space == MemSpace::PinnedHost) {
      g_rt.last_async_d2h_double_dst = dst;
      g_rt.last_async_d2h_double_stream = reinterpret_cast<uintptr_t>(stream);
    }
  }
  if (kind == cudaMemcpyDeviceToDevice && !check_memcpy_bounds(dst, src, count, true, true, true)) return cudaErrorInvalidValue;
  log_stream_op(StreamOpKind::Work, stream, nullptr,
                overlaps_tracked_slab(dst, count) || overlaps_tracked_slab(src, count), "cudaMemcpyAsync");
  if (dst && src && count > 0 && !is_synthetic_slice(dst) && !is_synthetic_slice(src)) std::memcpy(dst, src, count);
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaMemcpyToSymbol(const void*, const void*, size_t, size_t, enum cudaMemcpyKind) { return cudaSuccess; }
cudaError_t CUDARTAPI cudaMemcpyFromSymbol(void* dst, const void*, size_t count, size_t, cudaMemcpyKind)
{
  if (dst && count > 0) std::memset(dst, 0, count);
  return cudaSuccess;
}
cudaError_t CUDARTAPI cudaMemset(void* devPtr, int value, size_t count)
{
  if (g_rt.capturing != nullptr) { g_rt.capture_stream_violations++; return cudaErrorStreamCaptureImplicit; }
  if (!check_memset_target(devPtr, count)) return cudaErrorInvalidValue;
  log_stream_op(StreamOpKind::SyncLegacy, nullptr, nullptr, overlaps_tracked_slab(devPtr, count), "cudaMemset");
  if (devPtr && count > 0 && !is_synthetic_slice(devPtr)) std::memset(devPtr, value, count);
  return cudaSuccess;
}
cudaError_t CUDARTAPI cudaMemsetAsync(void* devPtr, int value, size_t count, cudaStream_t stream)
{
  if (g_rt.capturing != nullptr) {
    if (stream == nullptr || g_rt.captured_streams.count(stream) == 0) {
      g_rt.capture_stream_violations++;
      return cudaErrorStreamCaptureImplicit;
    }
    if (stream != g_rt.capturing) g_rt.dirty_forked_streams.insert(stream);
    g_rt.memset_streams_in_capture.push_back(reinterpret_cast<uintptr_t>(stream));
  }
  if (!check_memset_async_target(devPtr, count)) return cudaErrorInvalidValue;
  log_stream_op(StreamOpKind::Work, stream, nullptr, overlaps_tracked_slab(devPtr, count), "cudaMemsetAsync");
  g_rt.memset_async_log.push_back(MemsetAsyncRecord{devPtr, value, count, reinterpret_cast<uintptr_t>(stream)});
  if (devPtr && count > 0 && !is_synthetic_slice(devPtr)) std::memset(devPtr, value, count);
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaStreamCreateWithFlags(cudaStream_t* pStream, unsigned int flags)
{
  cudaStream_t s = reinterpret_cast<cudaStream_t>(g_rt.next_handle += 8);
  *pStream = s;
  g_rt.live_streams.insert(s);
  g_rt.stream_flags[s] = flags;
  return cudaSuccess;
}
cudaError_t CUDARTAPI cudaStreamCreate(cudaStream_t* pStream) { return cudaStreamCreateWithFlags(pStream, 0); }
cudaError_t CUDARTAPI cudaStreamDestroy(cudaStream_t stream)
{
  auto it = g_rt.live_streams.find(stream);
  if (it == g_rt.live_streams.end()) { g_rt.invalid_stream_destroys++; return cudaErrorInvalidResourceHandle; }
  g_rt.live_streams.erase(it);
  g_rt.stream_flags.erase(stream);
  return cudaSuccess;
}
cudaError_t CUDARTAPI cudaStreamIsCapturing(cudaStream_t stream, enum cudaStreamCaptureStatus* pCaptureStatus)
{
  if (!pCaptureStatus) return cudaErrorInvalidValue;
  if (g_rt.capturing != nullptr && stream == nullptr) {
    g_rt.capture_stream_violations++;
    return cudaErrorStreamCaptureImplicit;
  }
  *pCaptureStatus = (g_rt.capturing != nullptr && g_rt.captured_streams.count(stream) > 0)
                        ? cudaStreamCaptureStatusActive
                        : cudaStreamCaptureStatusNone;
  return cudaSuccess;
}
cudaError_t CUDARTAPI cudaEventCreateWithFlags(cudaEvent_t* event, unsigned int)
{
  cudaEvent_t e = reinterpret_cast<cudaEvent_t>(g_rt.next_handle += 8);
  *event = e;
  g_rt.live_events.insert(e);
  return cudaSuccess;
}
cudaError_t CUDARTAPI cudaEventCreate(cudaEvent_t* event) { return cudaEventCreateWithFlags(event, 0); }
cudaError_t CUDARTAPI cudaEventDestroy(cudaEvent_t event)
{
  auto it = g_rt.live_events.find(event);
  if (it == g_rt.live_events.end()) { g_rt.invalid_event_destroys++; return cudaErrorInvalidResourceHandle; }
  g_rt.live_events.erase(it);
  g_rt.event_dt_host.erase(event);
  return cudaSuccess;
}
cudaError_t CUDARTAPI cudaEventRecordWithFlags(cudaEvent_t event, cudaStream_t stream, unsigned int flags)
{
  if ((flags & cudaEventRecordExternal) && g_rt.capturing == nullptr) return cudaErrorIllegalState;
  if (g_rt.live_events.find(event) == g_rt.live_events.end()) return cudaErrorInvalidResourceHandle;
  if (g_rt.capturing != nullptr) {
    if (stream == nullptr || g_rt.captured_streams.count(stream) == 0) {
      g_rt.capture_stream_violations++;
      return cudaErrorStreamCaptureImplicit;
    }
    if (flags & cudaEventRecordExternal) {
      if (stream != g_rt.capturing) g_rt.dirty_forked_streams.insert(stream);
      g_rt.captured_event_record_nodes++;
    } else {
      g_rt.captured_event_producers[event] = stream;
    }
  }
  if (g_rt.last_async_d2h_double_dst != nullptr &&
      g_rt.last_async_d2h_double_stream == reinterpret_cast<uintptr_t>(stream)) {
    g_rt.event_dt_host[event] = static_cast<double*>(g_rt.last_async_d2h_double_dst);
  }
  if ((flags & cudaEventRecordExternal) == 0) {
    log_stream_op(StreamOpKind::EventRecord, stream, event, false, "cudaEventRecord");
  } else {
    log_stream_op(StreamOpKind::Work, stream, event, false, "cudaEventRecordExternal");
  }
  return cudaSuccess;
}
cudaError_t CUDARTAPI cudaEventRecord(cudaEvent_t event, cudaStream_t stream)
{
  return cudaEventRecordWithFlags(event, stream, 0);
}
cudaError_t CUDARTAPI cudaEventSynchronize(cudaEvent_t event)
{
  if (g_rt.capturing != nullptr) { g_rt.capture_stream_violations++; return cudaErrorStreamCaptureUnsupported; }
  if (g_rt.live_events.find(event) == g_rt.live_events.end()) return cudaErrorInvalidResourceHandle;
  deliver_step_dt_on_sync(event);
  return cudaSuccess;
}
cudaError_t CUDARTAPI cudaStreamWaitEvent(cudaStream_t stream, cudaEvent_t event, unsigned int)
{
  if (g_rt.live_events.find(event) == g_rt.live_events.end()) return cudaErrorInvalidResourceHandle;
  if (g_rt.capturing != nullptr) {
    if (stream == nullptr || g_rt.live_streams.count(stream) == 0) {
      g_rt.capture_stream_violations++;
      return cudaErrorStreamCaptureImplicit;
    }
    auto prod = g_rt.captured_event_producers.find(event);
    if (prod == g_rt.captured_event_producers.end()) {
      g_rt.capture_stream_violations++;
      return cudaErrorStreamCaptureIsolation;
    }
    g_rt.captured_streams.insert(stream);
    if (stream == g_rt.capturing) g_rt.dirty_forked_streams.erase(prod->second);
  }
  log_stream_op(StreamOpKind::StreamWaitEvent, stream, event, false, "cudaStreamWaitEvent");
  return cudaSuccess;
}
cudaError_t CUDARTAPI cudaStreamSynchronize(cudaStream_t stream)
{
  if (g_rt.capturing != nullptr) { g_rt.capture_stream_violations++; return cudaErrorStreamCaptureUnsupported; }
  log_stream_op(StreamOpKind::StreamSync, stream, nullptr, false, "cudaStreamSynchronize");
  return cudaSuccess;
}
cudaError_t CUDARTAPI cudaDeviceSynchronize(void)
{
  if (g_rt.capturing != nullptr) { g_rt.capture_stream_violations++; return cudaErrorStreamCaptureUnsupported; }
  log_stream_op(StreamOpKind::SyncLegacy, nullptr, nullptr, false, "cudaDeviceSynchronize");
  return cudaSuccess;
}
cudaError_t CUDARTAPI cudaGetLastError(void) { return cudaSuccess; }
cudaError_t CUDARTAPI cudaPeekAtLastError(void) { return cudaSuccess; }
cudaError_t CUDARTAPI cudaLaunchKernel(const void*, dim3, dim3, void**, size_t, cudaStream_t stream)
{
  if (g_rt.capturing != nullptr) {
    if (stream == nullptr || g_rt.captured_streams.count(stream) == 0) {
      g_rt.capture_stream_violations++;
      return cudaErrorStreamCaptureImplicit;
    }
    if (stream != g_rt.capturing) g_rt.dirty_forked_streams.insert(stream);
    g_rt.kernel_streams_in_capture.push_back(reinterpret_cast<uintptr_t>(stream));
  }
  log_stream_op(StreamOpKind::Work, stream, nullptr, false, "cudaLaunchKernel");
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaStreamBeginCapture(cudaStream_t stream, enum cudaStreamCaptureMode)
{
  if (g_rt.capturing != nullptr || stream == nullptr || g_rt.live_streams.count(stream) == 0) {
    g_rt.capture_stream_violations++;
    return cudaErrorIllegalState;
  }
  g_rt.capturing = stream;
  g_rt.captured_streams = {stream};
  g_rt.dirty_forked_streams.clear();
  g_rt.captured_event_producers.clear();
  g_rt.begin_captures++;
  log_stream_op(StreamOpKind::BeginCapture, stream, nullptr, false, "cudaStreamBeginCapture");
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaStreamEndCapture(cudaStream_t stream, cudaGraph_t* pGraph)
{
  if (g_rt.capturing != stream || !pGraph) {
    g_rt.capture_stream_violations++;
    return cudaErrorStreamCaptureUnmatched;
  }
  log_stream_op(StreamOpKind::EndCapture, stream, nullptr, false, "cudaStreamEndCapture");
  const bool unjoined = !g_rt.dirty_forked_streams.empty();
  g_rt.capturing = nullptr;
  g_rt.captured_streams.clear();
  g_rt.dirty_forked_streams.clear();
  g_rt.captured_event_producers.clear();
  if (unjoined) {
    g_rt.capture_stream_violations++;
    return cudaErrorStreamCaptureUnjoined;
  }
  cudaGraph_t g = reinterpret_cast<cudaGraph_t>(g_rt.next_handle += 8);
  *pGraph = g;
  g_rt.live_graphs.insert(g);
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaGraphInstantiateWithFlags(cudaGraphExec_t* pGraphExec, cudaGraph_t graph, unsigned long long)
{
  if (!pGraphExec || g_rt.live_graphs.count(graph) == 0) return cudaErrorInvalidValue;
  cudaGraphExec_t ex = reinterpret_cast<cudaGraphExec_t>(g_rt.next_handle += 8);
  *pGraphExec = ex;
  g_rt.live_execs.insert(ex);
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaGraphDestroy(cudaGraph_t graph)
{
  if (g_rt.live_graphs.erase(graph) == 0) {
    g_rt.invalid_graph_destroys++;
    return cudaErrorInvalidValue;
  }
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaGraphExecDestroy(cudaGraphExec_t exec)
{
  if (g_rt.live_execs.erase(exec) == 0) {
    g_rt.invalid_graph_destroys++;
    return cudaErrorInvalidValue;
  }
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaGraphLaunch(cudaGraphExec_t exec, cudaStream_t stream)
{
  if (g_rt.capturing != nullptr) {
    g_rt.capture_stream_violations++;
    return cudaErrorStreamCaptureUnsupported;
  }
  if (g_rt.live_execs.count(exec) == 0) return cudaErrorInvalidValue;
  log_stream_op(StreamOpKind::GraphLaunch, stream, nullptr, false, "cudaGraphLaunch");
  g_rt.graph_launches.push_back({reinterpret_cast<uintptr_t>(exec), reinterpret_cast<uintptr_t>(stream)});
  return cudaSuccess;
}

CUBLASAPI cublasStatus_t CUBLASWINAPI cublasCreate_v2(cublasHandle_t* handle)
{
  *handle = reinterpret_cast<cublasHandle_t>(g_rt.next_handle += 8);
  g_rt.live_blas_handles.insert(*handle);
  g_rt.blas_handle_streams[*handle] = nullptr;
  return CUBLAS_STATUS_SUCCESS;
}
CUBLASAPI cublasStatus_t CUBLASWINAPI cublasDestroy_v2(cublasHandle_t handle)
{
  auto it = g_rt.live_blas_handles.find(handle);
  if (it == g_rt.live_blas_handles.end()) { g_rt.invalid_blas_destroys++; return CUBLAS_STATUS_NOT_INITIALIZED; }
  g_rt.live_blas_handles.erase(handle);
  g_rt.blas_handle_streams.erase(handle);
  return CUBLAS_STATUS_SUCCESS;
}
CUBLASAPI cublasStatus_t CUBLASWINAPI cublasSetStream_v2(cublasHandle_t handle, cudaStream_t stream)
{
  g_rt.blas_handle_streams[handle] = stream;
  return CUBLAS_STATUS_SUCCESS;
}
CUBLASAPI cublasStatus_t CUBLASWINAPI cublasSgemmStridedBatched(
    cublasHandle_t handle, cublasOperation_t, cublasOperation_t,
    int, int, int, const float*, const float* A, int, long long int,
    const float* B, int, long long int, const float*, float* C, int, long long int, int)
{
  auto it = g_rt.blas_handle_streams.find(handle);
  const cudaStream_t s = (it != g_rt.blas_handle_streams.end()) ? it->second : nullptr;
  if (g_rt.capturing != nullptr) {
    if (s == nullptr || g_rt.captured_streams.count(s) == 0) {
      g_rt.capture_stream_violations++;
      return CUBLAS_STATUS_EXECUTION_FAILED;
    }
    if (s != g_rt.capturing) g_rt.dirty_forked_streams.insert(s);
  }
  log_stream_op(StreamOpKind::Work, s, nullptr,
                overlaps_tracked_slab(A, sizeof(float)) || overlaps_tracked_slab(B, sizeof(float)) ||
                    overlaps_tracked_slab(C, sizeof(float)),
                "cublasSgemmStridedBatched");
  return CUBLAS_STATUS_SUCCESS;
}

cufftResult CUFFTAPI cufftCreate(cufftHandle* plan)
{
  *plan = ++g_rt.next_fft_plan;
  g_rt.live_fft_plans.insert(*plan);
  g_rt.fft_plan_streams[*plan] = nullptr;
  return CUFFT_SUCCESS;
}
cufftResult CUFFTAPI cufftDestroy(cufftHandle plan)
{
  g_rt.live_fft_plans.erase(plan);
  g_rt.fft_plan_streams.erase(plan);
  return CUFFT_SUCCESS;
}
cufftResult CUFFTAPI cufftMakePlanMany(cufftHandle, int, int*, int*, int, int, int*, int, int, cufftType, int, size_t* ws) { if (ws) *ws = 0; return CUFFT_SUCCESS; }
cufftResult CUFFTAPI cufftSetStream(cufftHandle plan, cudaStream_t stream)
{
  g_rt.fft_plan_streams[plan] = stream;
  return CUFFT_SUCCESS;
}
cufftResult CUFFTAPI cufftPlan1d(cufftHandle* plan, int, cufftType, int)
{
  *plan = ++g_rt.next_fft_plan;
  g_rt.live_fft_plans.insert(*plan);
  g_rt.fft_plan_streams[*plan] = nullptr;
  return CUFFT_SUCCESS;
}
cufftResult CUFFTAPI cufftXtSetCallback(cufftHandle, void**, cufftXtCallbackType, void**) { return CUFFT_SUCCESS; }
cufftResult CUFFTAPI cufftXtClearCallback(cufftHandle, cufftXtCallbackType) { return CUFFT_SUCCESS; }
cufftResult CUFFTAPI cufftExecC2C(cufftHandle plan, cufftComplex* idata, cufftComplex* odata, int)
{
  auto it = g_rt.fft_plan_streams.find(plan);
  const cudaStream_t s = (it != g_rt.fft_plan_streams.end()) ? it->second : nullptr;
  if (g_rt.capturing != nullptr) {
    if (s == nullptr || g_rt.captured_streams.count(s) == 0) {
      g_rt.capture_stream_violations++;
      return CUFFT_INTERNAL_ERROR;
    }
    if (s != g_rt.capturing) g_rt.dirty_forked_streams.insert(s);
  }
  if (!check_device_slice(idata, sizeof(cufftComplex)) || !check_device_slice(odata, sizeof(cufftComplex))) {
    g_rt.memcpy_space_errors++;
    return CUFFT_INVALID_VALUE;
  }
  log_stream_op(StreamOpKind::Work, s, nullptr,
                overlaps_tracked_slab(idata, sizeof(cufftComplex)) || overlaps_tracked_slab(odata, sizeof(cufftComplex)),
                "cufftExecC2C");
  return CUFFT_SUCCESS;
}
cufftResult CUFFTAPI cufftExecR2C(cufftHandle plan, cufftReal* idata, cufftComplex* odata)
{
  auto it = g_rt.fft_plan_streams.find(plan);
  const cudaStream_t s = (it != g_rt.fft_plan_streams.end()) ? it->second : nullptr;
  if (g_rt.capturing != nullptr) {
    if (s == nullptr || g_rt.captured_streams.count(s) == 0) {
      g_rt.capture_stream_violations++;
      return CUFFT_INTERNAL_ERROR;
    }
    if (s != g_rt.capturing) g_rt.dirty_forked_streams.insert(s);
  }
  if (!check_device_slice(idata, sizeof(cufftReal)) || !check_device_slice(odata, sizeof(cufftComplex))) {
    g_rt.memcpy_space_errors++;
    return CUFFT_INVALID_VALUE;
  }
  log_stream_op(StreamOpKind::Work, s, nullptr,
                overlaps_tracked_slab(idata, sizeof(cufftReal)) || overlaps_tracked_slab(odata, sizeof(cufftComplex)),
                "cufftExecR2C");
  return CUFFT_SUCCESS;
}
cufftResult CUFFTAPI cufftExecC2R(cufftHandle plan, cufftComplex* idata, cufftReal* odata)
{
  auto it = g_rt.fft_plan_streams.find(plan);
  const cudaStream_t s = (it != g_rt.fft_plan_streams.end()) ? it->second : nullptr;
  if (g_rt.capturing != nullptr) {
    if (s == nullptr || g_rt.captured_streams.count(s) == 0) {
      g_rt.capture_stream_violations++;
      return CUFFT_INTERNAL_ERROR;
    }
    if (s != g_rt.capturing) g_rt.dirty_forked_streams.insert(s);
  }
  if (!check_device_slice(idata, sizeof(cufftComplex)) || !check_device_slice(odata, sizeof(cufftReal))) {
    g_rt.memcpy_space_errors++;
    return CUFFT_INVALID_VALUE;
  }
  log_stream_op(StreamOpKind::Work, s, nullptr,
                overlaps_tracked_slab(idata, sizeof(cufftComplex)) || overlaps_tracked_slab(odata, sizeof(cufftReal)),
                "cufftExecC2R");
  return CUFFT_SUCCESS;
}

}  // extern "C"
#endif

namespace {

class DeckFile {
 public:
  explicit DeckFile(const std::string& body)
  {
    std::string dir_template = (std::filesystem::temp_directory_path() / "gx_test_m2h_XXXXXX").string();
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
  std::string out_nc_path() const { return stem_ + ".out.nc"; }
  std::string big_nc_path() const { return stem_ + ".big.nc"; }

 private:
  std::filesystem::path dir_;
  std::string stem_;
};

void expect_nc_diag_var_present(const std::string& path, const char* var_name)
{
  int ncid = -1, grp = -1, varid = -1;
  ASSERT_EQ(nc_open(path.c_str(), NC_NOWRITE, &ncid), NC_NOERR) << path;
  EXPECT_EQ(nc_inq_grp_ncid(ncid, "Diagnostics", &grp), NC_NOERR) << path;
  EXPECT_EQ(nc_inq_varid(grp, var_name, &varid), NC_NOERR) << path << ":" << var_name;
  EXPECT_EQ(nc_close(ncid), NC_NOERR);
}

std::string make_host_deck(int nx, int ny, int nz, int nl, int nm, int nspecies, bool nonlinear_mode,
                           bool collisions_on, bool boltzmann_elec, bool write_fields, bool write_moms,
                           bool write_fluxes, const std::string& domain_extra = "",
                           const std::string& physics_extra = "", const std::string& diss_extra = "",
                           const std::string& time_extra = "", bool write_free_energy = true)
{
  const std::string vnewk_str = collisions_on ? "0.02" : "0.0";
  std::string sp_block;
  if (nspecies == 1) {
    sp_block =
        "[species]\n z = [1.0]\n mass = [1.0]\n dens = [1.0]\n temp = [1.0]\n"
        " tprim = [2.5]\n fprim = [0.9]\n vnewk = [" + vnewk_str + "]\n type = [\"ion\"]\n"
        "[Boltzmann]\n add_Boltzmann_species = " + std::string(boltzmann_elec ? "true" : "false") +
        "\n Boltzmann_type = \"electrons\"\n tau_fac = 1.0\n"
        "[Physics]\n nonlinear_mode = " + std::string(nonlinear_mode ? "true\n" : "false\n") + physics_extra;
  } else {
    sp_block =
        "[species]\n z = [1.0, -1.0]\n mass = [1.0, 2.7e-4]\n dens = [1.0, 1.0]\n temp = [1.0, 1.0]\n"
        " tprim = [2.5, 2.2]\n fprim = [0.9, 0.9]\n vnewk = [" + vnewk_str + ", " + vnewk_str +
        "]\n type = [\"ion\", \"electron\"]\n"
        "[Boltzmann]\n add_Boltzmann_species = false\n"
        "[Physics]\n nonlinear_mode = " + std::string(nonlinear_mode ? "true\n" : "false\n") +
        " beta = 0.01\n fapar = 1.0\n fbpar = 1.0\n" + physics_extra;
  }
  return std::string("[Dimensions]\n") +
         " ntheta = " + std::to_string(nz) + "\n nperiod = 1\n" +
         " ny = " + std::to_string(ny) + "\n nx = " + std::to_string(nx) + "\n" +
         " nhermite = " + std::to_string(nm) + "\n nlaguerre = " + std::to_string(nl) +
         "\n nspecies = " + std::to_string(nspecies) + "\n"
         "[Domain]\n y0 = 10.0\n x0 = 10.0\n boundary = \"linked\"\n" + domain_extra +
         "[Time]\n dt = 0.04\n nstep = 4\n t_max = 10.0\n" + time_extra +
         "[Initialization]\n"
         "[Forcing]\n"
         "[Dissipation]\n coll_conservation = true\n" + diss_extra +
         "[Geometry]\n geo_option = \"s-alpha\"\n qinp = 1.4\n shat = 0.8\n" +
         sp_block +
         "[Diagnostics]\n nwrite = 1\n nwrite_big = 1\n"
         " fluxes = " + std::string(write_fluxes ? "true" : "false") +
         "\n omega = false\n fields = " + std::string(write_fields ? "true" : "false") +
         "\n moments = " + std::string(write_moms ? "true" : "false") +
         "\n free_energy = " + std::string(write_free_energy ? "true\n" : "false\n");
}

bool ptr_in_range(const void* p, size_t bytes, const unsigned char* lo, const unsigned char* hi)
{
  const uintptr_t addr = reinterpret_cast<uintptr_t>(p);
  const uintptr_t b = reinterpret_cast<uintptr_t>(lo);
  const uintptr_t e = reinterpret_cast<uintptr_t>(hi);
  return addr >= b && addr <= e && bytes <= (e - addr);
}

TEST(M2ScratchArenaHost, FusedEMCollisionlessFullStackPoolingZeroingAndDisjointOffsets)
{
  g_rt.unknown_frees = 0;
  g_rt.space_mismatch_frees = 0;
  g_rt.memset_space_errors = 0;
  g_rt.memset_async_space_errors = 0;
  g_rt.memcpy_space_errors = 0;
  g_rt.nccl_space_errors = 0;

  // 1. Measure unpooled (arena = nullptr) device malloc count, byte footprint, and post-teardown delta on the exact same deck.
  size_t unpooled_mallocs = 0;
  size_t unpooled_peak_bytes = 0;
  RuntimeBaseline unpooled_delta{};
  {
    DeckFile file(make_host_deck(32, 32, 8, 4, 8, 2, /*nonlinear=*/true, /*collisions=*/false,
                                 /*boltz=*/false, /*fields=*/true, /*moms=*/true, /*fluxes=*/true));
    Parameters pars(0, 1, MPI_COMM_WORLD);
    pars.parallel_io = false;
    pars.get_nml_vars(file.name());
    Grids grids(&pars);
    S_alpha_geo geo(&pars, &grids);
    MomentsG g0(&pars, &grids, 0);
    MomentsG g1(&pars, &grids, 1);
    MomentsG g_res(&pars, &grids, 0);
    MomentsG* G_arr[2] = {&g0, &g1};
    Fields fields(&pars, &grids, true);
#if !defined(__HIPCC__)
    ASSERT_TRUE(FusedNL::supported(&pars, &grids));
#endif
    const RuntimeBaseline inner_base = snapshot_rt();
    const size_t mallocs_before = g_rt.device_mallocs;
    const size_t bytes_before = g_rt.live_device_bytes;
    auto* linear = new Linear_GK(&pars, &grids, &geo, nullptr);
    auto* nonlinear = new Nonlinear_GK(&pars, &grids, &geo, nullptr);
    auto* solver = new Solver_GK(&pars, &grids, &geo, nullptr);
    auto* diagnostics = new Diagnostics_GK(&pars, &grids, &geo, linear, nonlinear, nullptr);
    unpooled_mallocs = g_rt.device_mallocs - mallocs_before;
    unpooled_peak_bytes = g_rt.live_device_bytes - bytes_before;
    nonlinear->nlps(&g0, &fields, &g_res);
    diagnostics->loop(G_arr, &fields, 0.04, 1, 0.04);
    delete diagnostics;
    delete linear;
    delete nonlinear;
    delete solver;
    unpooled_delta = diff_rt(inner_base, snapshot_rt());
  }
  expect_no_rt_errors();

  // 2. Construct the full GK stack with ScratchArena (production order from src/run_gx.cu).
  {
    DeckFile file(make_host_deck(32, 32, 8, 4, 8, 2, /*nonlinear=*/true, /*collisions=*/false,
                                 /*boltz=*/false, /*fields=*/true, /*moms=*/true, /*fluxes=*/true));
    Parameters pars(0, 1, MPI_COMM_WORLD);
    pars.parallel_io = false;
    pars.get_nml_vars(file.name());
    Grids grids(&pars);
    S_alpha_geo geo(&pars, &grids);
    MomentsG g0(&pars, &grids, 0);
    MomentsG g1(&pars, &grids, 1);
    MomentsG g_res(&pars, &grids, 0);
    MomentsG* G_arr[2] = {&g0, &g1};
    Fields fields(&pars, &grids, true);

    const RuntimeBaseline inner_base = snapshot_rt();
    const void* saved_slab_ptr = nullptr;
    const void* saved_zero_bar_ptr = nullptr;
    {
      const size_t mallocs_before = g_rt.device_mallocs;
      const size_t bytes_before = g_rt.live_device_bytes;

      ScratchArena arena(/*poison_override=*/false);
      Linear_GK::reserve_scratch(&pars, &grids, arena.cursor(ScratchPhase::rhs));
      const size_t linear_rhs_reserved = arena.cursor(ScratchPhase::rhs).used();
      Nonlinear_GK::reserve_scratch(&pars, &grids, &arena);
      const size_t cfl_reserved = arena.cursor(ScratchPhase::cfl_write).used();
      Solver_GK::reserve_scratch(&pars, &grids, arena.cursor(ScratchPhase::rhs));
      Diagnostics_GK::reserve_scratch(&pars, &grids, arena.cursor(ScratchPhase::cfl_write));
      arena.allocate();

      ASSERT_NE(arena.slab(), nullptr);
      saved_slab_ptr = arena.slab();
      EXPECT_EQ(reinterpret_cast<uintptr_t>(arena.slab()) % kScratchAlign, 0u);
      EXPECT_GT(arena.phase_bytes(ScratchPhase::nlps), 0u);
      EXPECT_GT(arena.phase_bytes(ScratchPhase::rhs), linear_rhs_reserved);
      EXPECT_GT(arena.phase_bytes(ScratchPhase::cfl_write), cfl_reserved);
      EXPECT_EQ(arena.slab_bytes(),
                std::max({arena.phase_bytes(ScratchPhase::nlps), arena.phase_bytes(ScratchPhase::rhs),
                          arena.phase_bytes(ScratchPhase::cfl_write)}));

      auto* linear = new Linear_GK(&pars, &grids, &geo, &arena.cursor(ScratchPhase::rhs));
      EXPECT_EQ(arena.phase_used_bytes(ScratchPhase::rhs), linear_rhs_reserved);
      auto* nonlinear = new Nonlinear_GK(&pars, &grids, &geo, &arena);
      EXPECT_EQ(arena.phase_used_bytes(ScratchPhase::nlps), arena.phase_bytes(ScratchPhase::nlps));
      EXPECT_EQ(arena.phase_used_bytes(ScratchPhase::cfl_write), cfl_reserved);
      auto* solver = new Solver_GK(&pars, &grids, &geo, &arena.cursor(ScratchPhase::rhs));
      EXPECT_EQ(arena.phase_used_bytes(ScratchPhase::rhs), arena.phase_bytes(ScratchPhase::rhs));
      auto* diagnostics = new Diagnostics_GK(&pars, &grids, &geo, linear, nonlinear,
                                             &arena.cursor(ScratchPhase::cfl_write));
      EXPECT_EQ(arena.phase_used_bytes(ScratchPhase::cfl_write), arena.phase_bytes(ScratchPhase::cfl_write));
      arena.seal();

      const size_t pooled_mallocs = g_rt.device_mallocs - mallocs_before;
      const size_t pooled_peak_bytes = g_rt.live_device_bytes - bytes_before;
      EXPECT_LT(pooled_mallocs + 10, unpooled_mallocs)
          << "ScratchArena + zero_conservation_bar_ must collapse per-module scratch cudaMalloc calls";
      EXPECT_LT(pooled_peak_bytes, unpooled_peak_bytes)
          << "ScratchArena must strictly reduce live device bytes relative to unpooled construction";

      // Collisionless Linear_GK: persistent zeroed allocation aliased across public upar_bar/uperp_bar/t_bar outside slab.
      ASSERT_NE(linear->upar_bar, nullptr);
      saved_zero_bar_ptr = linear->upar_bar;
      EXPECT_EQ(linear->uperp_bar, linear->upar_bar);
      EXPECT_EQ(linear->t_bar, linear->upar_bar);
      EXPECT_EQ(g_rt.live_allocs.count(linear->upar_bar), 1u);
      EXPECT_FALSE(ptr_in_range(linear->upar_bar, sizeof(cuComplex), arena.slab(),
                                arena.slab() + arena.slab_bytes()));

      // Solver_GK nbar sits at [linear_rhs_reserved, rhs_end), 256-byte aligned and disjoint from Linear_GK chains.
      const size_t solver_bytes = sizeof(cuComplex) * element_count(grids.NakyNakxNz, 3);
      EXPECT_EQ(reinterpret_cast<const unsigned char*>(solver->nbar), arena.slab() + linear_rhs_reserved);
      EXPECT_EQ(reinterpret_cast<uintptr_t>(solver->nbar) % kScratchAlign, 0u);
      EXPECT_TRUE(ptr_in_range(solver->nbar, solver_bytes, arena.slab() + linear_rhs_reserved,
                               arena.slab() + arena.phase_bytes(ScratchPhase::rhs)));

      // Nonlinear_GK get_fXY() == dphi sits strictly inside [0, cfl_reserved), disjoint from Diagnostics_GK [cfl_reserved, end).
      const size_t real_f_bytes = sizeof(float) * element_count(grids.NxNyNz);
      ASSERT_NE(nonlinear->get_fXY(), nullptr);
      EXPECT_EQ(reinterpret_cast<uintptr_t>(nonlinear->get_fXY()) % kScratchAlign, 0u);
      EXPECT_TRUE(ptr_in_range(nonlinear->get_fXY(), real_f_bytes, arena.slab(), arena.slab() + cfl_reserved));

      // Nonlinear_GK::nlps must zero BOTH J0apar and J0phi on non-default f_stream before J0*ToGrid launches.
      g_rt.memset_async_log.clear();
      nonlinear->nlps(&g0, &fields, &g_res);
      const size_t j0_bytes = sizeof(cuComplex) * element_count(grids.NakyNakxNz, grids.Nj);
      std::vector<MemsetAsyncRecord> j0_zeros;
      for (const MemsetAsyncRecord& r : g_rt.memset_async_log) {
        if (r.value == 0 && r.count == j0_bytes && r.stream != 0 &&
            ptr_in_range(r.ptr, j0_bytes, arena.slab(), arena.slab() + arena.phase_bytes(ScratchPhase::nlps))) {
          j0_zeros.push_back(r);
        }
      }
      ASSERT_EQ(j0_zeros.size(), 2u) << "nlps() on EM run must cudaMemsetAsync both J0apar and J0phi on f_stream";
      EXPECT_NE(j0_zeros[0].ptr, j0_zeros[1].ptr);
      EXPECT_EQ(reinterpret_cast<uintptr_t>(j0_zeros[0].ptr) % kScratchAlign, 0u);
      EXPECT_EQ(reinterpret_cast<uintptr_t>(j0_zeros[1].ptr) % kScratchAlign, 0u);

      // Diagnostics_GK::loop on write step (counter = 1) must zero tmpf on stream 0 at [cfl_reserved, end), leave
      // tmpC unzeroed (every MomentsDiagnostic writer covers slab 0 in full), and keep both tmpf and tmpC strictly
      // disjoint from get_fXY() == dphi used by FieldsXYDiagnostic and MomentsDiagnostic inside the same loop().
      g_rt.memset_async_log.clear();
      g_rt.d2h_copies.clear();
      diagnostics->loop(G_arr, &fields, 0.04, 1, 0.04);

      const size_t tmpf_bytes = sizeof(float) * element_count(grids.NakyNakxNz, grids.Nspecies);
      const size_t tmpC_slab_bytes = sizeof(cuComplex) * static_cast<size_t>(grids.NakyNakxNz);
      const size_t tmpC_bytes = sizeof(cuComplex) * element_count(grids.NakyNakxNz, grids.Nspecies);
      const void* zeroed_tmpf = nullptr;
      const void* zeroed_tmpC = nullptr;
      for (const MemsetAsyncRecord& r : g_rt.memset_async_log) {
        if (r.value == 0 && r.stream == 0 &&
            ptr_in_range(r.ptr, r.count, arena.slab() + cfl_reserved,
                         arena.slab() + arena.phase_bytes(ScratchPhase::cfl_write))) {
          if (r.count == tmpf_bytes && zeroed_tmpf == nullptr) zeroed_tmpf = r.ptr;
          else if (r.count == tmpC_bytes && zeroed_tmpC == nullptr) zeroed_tmpC = r.ptr;
        }
      }
      ASSERT_NE(zeroed_tmpf, nullptr) << "Diagnostics_GK::loop must zero tmpf inside [cfl_reserved, cfl_write_end)";
      EXPECT_EQ(zeroed_tmpC, nullptr) << "Diagnostics_GK::loop must not redundantly zero tmpC";

      const void* observed_tmpC = nullptr;
      for (const CopyRecord& c : g_rt.d2h_copies) {
        if (c.bytes == tmpC_slab_bytes &&
            ptr_in_range(c.src, tmpC_bytes, arena.slab() + cfl_reserved,
                         arena.slab() + arena.phase_bytes(ScratchPhase::cfl_write))) {
          observed_tmpC = c.src;
          break;
        }
      }
      ASSERT_NE(observed_tmpC, nullptr)
          << "Particle*Diagnostic must copy tmpC slab 0 from inside [cfl_reserved, cfl_write_end)";
      EXPECT_EQ(reinterpret_cast<uintptr_t>(zeroed_tmpf) % kScratchAlign, 0u);
      EXPECT_EQ(reinterpret_cast<uintptr_t>(observed_tmpC) % kScratchAlign, 0u);
      const uintptr_t tmpf_addr = reinterpret_cast<uintptr_t>(zeroed_tmpf);
      const uintptr_t tmpC_addr = reinterpret_cast<uintptr_t>(observed_tmpC);
      const uintptr_t fxy_addr = reinterpret_cast<uintptr_t>(nonlinear->get_fXY());
      EXPECT_TRUE(tmpf_addr + tmpf_bytes <= tmpC_addr || tmpC_addr + tmpC_bytes <= tmpf_addr)
          << "tmpf and tmpC slices must not overlap";
      EXPECT_TRUE(fxy_addr + real_f_bytes <= tmpf_addr && fxy_addr + real_f_bytes <= tmpC_addr)
          << "dphi/fXY in [0, cfl_reserved) must never overlap Diagnostics_GK tmpf/tmpC";

      bool saw_fxy_d2h = false;
      for (const CopyRecord& c : g_rt.d2h_copies) {
        if (c.src == nonlinear->get_fXY() && c.bytes == real_f_bytes) saw_fxy_d2h = true;
      }
      EXPECT_TRUE(saw_fxy_d2h) << "FieldsXYDiagnostic/MomentsDiagnostic must copy real-space fXY during loop()";

      // Verify NetCDF group and variable schema written during Diagnostics_GK::loop.
      for (const char* v : {"Phi2_t", "TurbulentHeating_st", "Wg_st"}) {
        expect_nc_diag_var_present(file.out_nc_path(), v);
      }
      for (const char* v : {"Phi", "Density", "Tpar", "ParticleDensity"}) {
        expect_nc_diag_var_present(file.big_nc_path(), v);
      }

      // Reverse teardown order matching run_gx() (diagnostics -> linear -> nonlinear -> solver) before ~ScratchArena() frees slab_.
      delete diagnostics;
      delete linear;
      EXPECT_EQ(g_rt.live_allocs.count(const_cast<void*>(saved_zero_bar_ptr)), 0u)
          << "~Linear_GK() must free persistent zero_conservation_bar_";
      delete nonlinear;
      delete solver;
    }
    EXPECT_EQ(g_rt.live_allocs.count(const_cast<void*>(saved_slab_ptr)), 0u)
        << "~ScratchArena() must free device slab_";
    expect_equal_teardown_delta(diff_rt(inner_base, snapshot_rt()), unpooled_delta);
  }
}

TEST(M2ScratchArenaHost, CollisionalBoltzmannPinnedHostExclusionAndHermiteSplitGhosts)
{
  // Part A: Collisional 2-species EM pools upar_bar, uperp_bar, t_bar as 3 disjoint 256B-aligned slices in rhs.
  RuntimeBaseline unpooled_coll_delta{};
  {
    DeckFile file(make_host_deck(32, 32, 8, 2, 4, 2, /*nonlinear=*/false, /*collisions=*/true,
                                 /*boltz=*/false, /*fields=*/false, /*moms=*/false, /*fluxes=*/false));
    Parameters pars(0, 1, MPI_COMM_WORLD);
    pars.parallel_io = false;
    pars.get_nml_vars(file.name());
    Grids grids(&pars);
    S_alpha_geo geo(&pars, &grids);
    const RuntimeBaseline inner_base = snapshot_rt();
    {
      Linear_GK linear(&pars, &grids, &geo, nullptr);
      Solver_GK solver(&pars, &grids, &geo, nullptr);
    }
    unpooled_coll_delta = diff_rt(inner_base, snapshot_rt());
  }
  {
    DeckFile file(make_host_deck(32, 32, 8, 2, 4, 2, /*nonlinear=*/false, /*collisions=*/true,
                                 /*boltz=*/false, /*fields=*/false, /*moms=*/false, /*fluxes=*/false));
    Parameters pars(0, 1, MPI_COMM_WORLD);
    pars.parallel_io = false;
    pars.get_nml_vars(file.name());
    Grids grids(&pars);
    S_alpha_geo geo(&pars, &grids);
    const RuntimeBaseline inner_base = snapshot_rt();
    {
      ScratchArena arena(false);
      Linear_GK::reserve_scratch(&pars, &grids, arena.cursor(ScratchPhase::rhs));
      Solver_GK::reserve_scratch(&pars, &grids, arena.cursor(ScratchPhase::rhs));
      arena.allocate();

      Linear_GK linear(&pars, &grids, &geo, &arena.cursor(ScratchPhase::rhs));
      Solver_GK solver(&pars, &grids, &geo, &arena.cursor(ScratchPhase::rhs));
      arena.seal();
      EXPECT_EQ(arena.phase_used_bytes(ScratchPhase::rhs), arena.phase_bytes(ScratchPhase::rhs));
      EXPECT_EQ(g_rt.live_allocs.count(linear.upar_bar), 0u)
          << "upar_bar must be sliced from ScratchArena, not cudaMalloc";

      const size_t s_bytes = sizeof(cuComplex) * element_count(grids.NakyNakxNz);
      const size_t s_aligned = align_up_256(s_bytes);
      ASSERT_TRUE(ptr_in_range(linear.upar_bar, s_bytes, arena.slab(), arena.slab() + arena.slab_bytes()));
      ASSERT_TRUE(ptr_in_range(linear.uperp_bar, s_bytes, arena.slab(), arena.slab() + arena.slab_bytes()));
      ASSERT_TRUE(ptr_in_range(linear.t_bar, s_bytes, arena.slab(), arena.slab() + arena.slab_bytes()));
      EXPECT_EQ(reinterpret_cast<uintptr_t>(linear.uperp_bar) - reinterpret_cast<uintptr_t>(linear.upar_bar),
                s_aligned);
      EXPECT_EQ(reinterpret_cast<uintptr_t>(linear.t_bar) - reinterpret_cast<uintptr_t>(linear.uperp_bar), s_aligned);
      EXPECT_EQ(reinterpret_cast<uintptr_t>(solver.nbar) - reinterpret_cast<uintptr_t>(linear.t_bar), s_aligned);
    }
    expect_equal_teardown_delta(diff_rt(inner_base, snapshot_rt()), unpooled_coll_delta);
  }

  // Part B: Adiabatic-electron Boltzmann Solver_GK reserves and slices both nbar and tmp in rhs.
  {
    DeckFile file(make_host_deck(16, 16, 8, 2, 4, 1, /*nonlinear=*/false, /*collisions=*/false,
                                 /*boltz=*/true, /*fields=*/false, /*moms=*/false, /*fluxes=*/false));
    Parameters pars(0, 1, MPI_COMM_WORLD);
    pars.parallel_io = false;
    pars.get_nml_vars(file.name());
    Grids grids(&pars);
    S_alpha_geo geo(&pars, &grids);
    const RuntimeBaseline inner_base = snapshot_rt();
    {
      ScratchArena arena(false);
      Solver_GK::reserve_scratch(&pars, &grids, arena.cursor(ScratchPhase::rhs));
      const size_t expected_two_slabs = 2 * align_up_256(sizeof(cuComplex) * element_count(grids.NakyNakxNz));
      EXPECT_EQ(arena.phase_bytes(ScratchPhase::rhs), expected_two_slabs);
      arena.allocate();
      Solver_GK solver(&pars, &grids, &geo, &arena.cursor(ScratchPhase::rhs));
      arena.seal();
      EXPECT_EQ(arena.phase_used_bytes(ScratchPhase::rhs), expected_two_slabs);
    }
    expect_clean_teardown(inner_base);
  }

  // Part C: use_NCCL = false on nprocs = 2 excludes nbar from device ScratchArena (keeps cudaMallocHost) and allocates
  // no nbar_tmp (FS-27).
  {
    DeckFile file(make_host_deck(16, 16, 8, 2, 8, 2, /*nonlinear=*/false, /*collisions=*/false,
                                 /*boltz=*/false, /*fields=*/false, /*moms=*/false, /*fluxes=*/false));
    Parameters pars(0, 2, MPI_COMM_WORLD);
    pars.parallel_io = false;
    pars.get_nml_vars(file.name());
    pars.use_NCCL = false;
    Grids grids(&pars);
    S_alpha_geo geo(&pars, &grids);
    const RuntimeBaseline inner_base = snapshot_rt();
    {
      const size_t pinned_before = g_rt.pinned_mallocs;
      ScratchArena arena(false);
      Solver_GK::reserve_scratch(&pars, &grids, arena.cursor(ScratchPhase::rhs));
      EXPECT_EQ(arena.phase_bytes(ScratchPhase::rhs), 0u)
          << "use_NCCL = false must reserve 0 device arena bytes for pinned nbar/nbar_tmp";
      arena.allocate();
      EXPECT_EQ(arena.slab(), nullptr);

      Solver_GK solver(&pars, &grids, &geo, &arena.cursor(ScratchPhase::rhs));
      arena.seal();
      // FS-27: the host MPI reduction sums nbar in place, so only nbar is pinned and nbar_tmp is not allocated
      EXPECT_EQ(g_rt.pinned_mallocs - pinned_before, 1u);
      ASSERT_NE(solver.nbar, nullptr);
      EXPECT_EQ(solver.nbar_tmp, nullptr) << "use_NCCL = false must not allocate the NCCL staging buffer nbar_tmp";
      ASSERT_TRUE(g_rt.live_allocs.count(solver.nbar) == 1 &&
                  g_rt.live_allocs[solver.nbar].space == MemSpace::PinnedHost);
      // Mutate pars.use_NCCL before teardown to verify ~Solver_GK() relies on nbar_pinned_ rather than mutable pars_.
      pars.use_NCCL = true;
    }
    expect_clean_teardown(inner_base);
  }

  // Part D: Hermite splits (nspecies = 1 kinetic EM, beta = 0.01, fapar = fbpar = 1.0 so nprocs > Nspecies decomposes
  // Hermite moments):
  //   - 2-rank split (nhermite = 8, nprocs = 2 => rank 0 m_lo = 0 ghost_hi, rank 1 m_lo = 4 ghost_lo, m_ghost = 2)
  //     reserves +1 Hermite ghost slab in FusedNL::rows_g_, 2*kz_ghost_slabs in GradParallelLinked, and device nbar_tmp.
  //   - 4-rank interior rank (nhermite = 16, nprocs = 4, rank = 1 => m_lo = 4, m_up = 8 < 16, m_ghost = 2) reserves
  //     +2 Hermite ghost slabs in FusedNL::rows_g_ (both ghost_lo and ghost_hi).
  const std::string em_1sp_extra = " beta = 0.01\n fapar = 1.0\n fbpar = 1.0\n";
  size_t unsplit_nm4_nlps = 0;
  size_t unsplit_nm4_linear_rhs = 0;
  {
    DeckFile ref_file(make_host_deck(32, 32, 8, 2, 4, 1, /*nonlinear=*/true, /*collisions=*/true,
                                     /*boltz=*/false, /*fields=*/false, /*moms=*/false, /*fluxes=*/false,
                                     "", em_1sp_extra));
    Parameters ref_pars(0, 1, MPI_COMM_WORLD);
    ref_pars.parallel_io = false;
    ref_pars.get_nml_vars(ref_file.name());
    Grids ref_grids(&ref_pars);
    ASSERT_EQ(ref_grids.Nm, 4);
    ASSERT_EQ(ref_grids.m_ghost, 0);
    ScratchArena ref_arena(false);
    Linear_GK::reserve_scratch(&ref_pars, &ref_grids, ref_arena.cursor(ScratchPhase::rhs));
    unsplit_nm4_linear_rhs = ref_arena.cursor(ScratchPhase::rhs).used();
    Nonlinear_GK::reserve_scratch(&ref_pars, &ref_grids, &ref_arena);
    unsplit_nm4_nlps = ref_arena.cursor(ScratchPhase::nlps).used();
  }

  for (int rank = 0; rank < 2; ++rank) {
    DeckFile file(make_host_deck(32, 32, 8, 2, 8, 1, /*nonlinear=*/true, /*collisions=*/true,
                                 /*boltz=*/false, /*fields=*/false, /*moms=*/false, /*fluxes=*/false,
                                 "", em_1sp_extra));
    Parameters pars(rank, 2, MPI_COMM_WORLD);
    pars.parallel_io = false;
    pars.get_nml_vars(file.name());
    Grids grids(&pars);
    ASSERT_EQ(grids.Nm, 4);
    ASSERT_EQ(grids.m_lo, rank * 4);
    ASSERT_EQ(grids.m_ghost, 2);
    S_alpha_geo geo(&pars, &grids);
    MomentsG g0(&pars, &grids, 0);
    MomentsG* G_arr[1] = {&g0};
    Fields fields(&pars, &grids, true);

    RuntimeBaseline unpooled_split_delta{};
    {
      const RuntimeBaseline b = snapshot_rt();
      {
        Linear_GK linear_ref(&pars, &grids, &geo, nullptr);
        Nonlinear_GK nonlinear_ref(&pars, &grids, &geo, nullptr);
        Solver_GK solver_ref(&pars, &grids, &geo, nullptr);
        solver_ref.fieldSolve(G_arr, &fields);
      }
      unpooled_split_delta = diff_rt(b, snapshot_rt());
    }
    const RuntimeBaseline inner_base = snapshot_rt();
    {
      ScratchArena arena(false);
      Linear_GK::reserve_scratch(&pars, &grids, arena.cursor(ScratchPhase::rhs));
      const size_t split_linear_rhs = arena.cursor(ScratchPhase::rhs).used();
      Nonlinear_GK::reserve_scratch(&pars, &grids, &arena);
      Solver_GK::reserve_scratch(&pars, &grids, arena.cursor(ScratchPhase::rhs));
      arena.allocate();

#if !defined(__HIPCC__)
      const size_t one_ghost_slab_bytes =
          sizeof(float4) * element_count(1 + (grids.Ny - 1) / 3, grids.Nx, grids.Nz, grids.Nl);
      EXPECT_EQ(arena.phase_bytes(ScratchPhase::nlps), unsplit_nm4_nlps + one_ghost_slab_bytes)
          << "rank " << rank << " must reserve +1 Hermite ghost slab in FusedNL::rows_g_";
#else
      EXPECT_EQ(arena.phase_bytes(ScratchPhase::nlps), unsplit_nm4_nlps)
          << "rank " << rank << " real-space fallback nlps has no Hermite ghost slab";
#endif
      EXPECT_GT(split_linear_rhs, unsplit_nm4_linear_rhs)
          << "rank " << rank << " must reserve 2*kz_ghost_slabs extra Hermite slabs in GradParallelLinked";

      Linear_GK linear(&pars, &grids, &geo, &arena.cursor(ScratchPhase::rhs));
      Nonlinear_GK nonlinear(&pars, &grids, &geo, &arena);
      Solver_GK solver(&pars, &grids, &geo, &arena.cursor(ScratchPhase::rhs));
      arena.seal();
      EXPECT_EQ(arena.phase_used_bytes(ScratchPhase::nlps), arena.phase_bytes(ScratchPhase::nlps));
      EXPECT_EQ(arena.phase_used_bytes(ScratchPhase::rhs), arena.phase_bytes(ScratchPhase::rhs));
      EXPECT_EQ(arena.phase_used_bytes(ScratchPhase::cfl_write), arena.phase_bytes(ScratchPhase::cfl_write));

      ASSERT_NE(solver.nbar, nullptr);
      ASSERT_NE(solver.nbar_tmp, nullptr);
      const size_t cgrid = sizeof(cuComplex) * element_count(grids.NakyNakxNz, 3);
      EXPECT_TRUE(ptr_in_range(solver.nbar, cgrid, arena.slab(), arena.slab() + arena.phase_bytes(ScratchPhase::rhs)));
      EXPECT_TRUE(ptr_in_range(solver.nbar_tmp, cgrid, arena.slab(), arena.slab() + arena.phase_bytes(ScratchPhase::rhs)));
      EXPECT_NE(solver.nbar, solver.nbar_tmp);

      solver.fieldSolve(G_arr, &fields);
      EXPECT_EQ(g_rt.nccl_space_errors, 0u);
    }
    expect_equal_teardown_delta(diff_rt(inner_base, snapshot_rt()), unpooled_split_delta);
  }

  // Interior rank on 4-rank Hermite split (nhermite = 16, nprocs = 4, rank = 1 => m_lo = 4, m_up = 8 < 16):
  // both ghost_lo and ghost_hi are active (+2 Hermite ghost slabs in FusedNL::rows_g_).
  {
    DeckFile file(make_host_deck(32, 32, 8, 2, 16, 1, /*nonlinear=*/true, /*collisions=*/true,
                                 /*boltz=*/false, /*fields=*/false, /*moms=*/false, /*fluxes=*/false,
                                 "", em_1sp_extra));
    Parameters pars(1, 4, MPI_COMM_WORLD);
    pars.parallel_io = false;
    pars.get_nml_vars(file.name());
    Grids grids(&pars);
    ASSERT_EQ(grids.Nm, 4);
    ASSERT_EQ(grids.m_lo, 4);
    ASSERT_EQ(grids.m_up, 8);
    ASSERT_EQ(grids.Nm_glob, 16);
    ASSERT_EQ(grids.m_ghost, 2);
    S_alpha_geo geo(&pars, &grids);
    const RuntimeBaseline inner_base = snapshot_rt();
    {
      ScratchArena arena(false);
      Nonlinear_GK::reserve_scratch(&pars, &grids, &arena);
      arena.allocate();
#if !defined(__HIPCC__)
      const size_t one_ghost_slab_bytes =
          sizeof(float4) * element_count(1 + (grids.Ny - 1) / 3, grids.Nx, grids.Nz, grids.Nl);
      EXPECT_EQ(arena.phase_bytes(ScratchPhase::nlps), unsplit_nm4_nlps + 2 * one_ghost_slab_bytes)
          << "interior Hermite rank must reserve +2 Hermite ghost slabs in FusedNL::rows_g_";
#else
      EXPECT_EQ(arena.phase_bytes(ScratchPhase::nlps), unsplit_nm4_nlps)
          << "interior Hermite rank real-space fallback nlps has no Hermite ghost slab";
#endif
      Nonlinear_GK nonlinear(&pars, &grids, &geo, &arena);
      arena.seal();
      EXPECT_EQ(arena.phase_used_bytes(ScratchPhase::nlps), arena.phase_bytes(ScratchPhase::nlps));
    }
    expect_clean_teardown(inner_base);
  }

  // Part E: 64-bit Solver_GK::count regression when elems = 3 * NakyNakxNz > INT_MAX and 2 * NakyNakxNz > INT_MAX
  // (Nakx = 1200, Naky = 1150, Nz = 800 => NakyNakxNz = 1,104,000,000 <= INT_MAX, 2 * NakyNakxNz = 2,208,000,000,
  // elems = 3,312,000,000 > INT_MAX, cgrid = 26,496,000,000 B > UINT32_MAX). Verifies Solver_GK::zero(nbar) and
  // multi-rank NCCL reductions pass exact 64-bit byte/element counts without narrowing negative, and jperpbar offset
  // arithmetic does not overflow signed 32-bit int.
  {
    DeckFile file(make_host_deck(16, 16, 8, 2, 8, 2, /*nonlinear=*/false, /*collisions=*/false,
                                 /*boltz=*/false, /*fields=*/false, /*moms=*/false, /*fluxes=*/false));
    Parameters pars(0, 2, MPI_COMM_WORLD);
    pars.parallel_io = false;
    pars.get_nml_vars(file.name());
    Grids grids(&pars);
    S_alpha_geo geo(&pars, &grids);
    MomentsG g0(&pars, &grids, 0);
    MomentsG* G_arr[1] = {&g0};
    Fields fields(&pars, &grids, false);

    grids.Nx = 1800;
    grids.Ny = 3448;
    grids.Nyc = 1725;
    grids.Nakx = 1200;
    grids.Naky = 1150;
    grids.NakyNakx = 1200 * 1150;
    grids.Nz = 800;
    grids.NakyNakxNz = 1200 * 1150 * 800; // 1,104,000,000 <= INT_MAX
    const size_t expected_elems = element_count(grids.NakyNakxNz, 3); // 3,312,000,000 > INT_MAX
    const size_t expected_cgrid = sizeof(cuComplex) * expected_elems; // 26,496,000,000 > UINT32_MAX
    ASSERT_GT(expected_elems, static_cast<size_t>(std::numeric_limits<int>::max()));
    ASSERT_GT(2 * static_cast<size_t>(grids.NakyNakxNz), static_cast<size_t>(std::numeric_limits<int>::max()));

    const RuntimeBaseline inner_base = snapshot_rt();
    g_rt.synthetic_huge_allocs = true;
    {
      g_rt.memset_async_log.clear();
      g_rt.nccl_allreduce_log.clear();
      g_rt.nccl_broadcast_log.clear();
      ScratchArena arena(false);
      Solver_GK::reserve_scratch(&pars, &grids, arena.cursor(ScratchPhase::rhs));
      EXPECT_EQ(arena.phase_bytes(ScratchPhase::rhs), 2 * align_up_256(expected_cgrid));
      arena.allocate();

      Solver_GK solver(&pars, &grids, &geo, &arena.cursor(ScratchPhase::rhs));
      arena.seal();
      EXPECT_EQ(solver.jparbar - solver.nbar, static_cast<ptrdiff_t>(grids.NakyNakxNz));
      EXPECT_EQ(solver.jperpbar - solver.nbar, static_cast<ptrdiff_t>(2ULL * static_cast<size_t>(grids.NakyNakxNz)));

      solver.fieldSolve(G_arr, &fields);
      EXPECT_EQ(g_rt.memset_async_space_errors, 0u);
      EXPECT_EQ(g_rt.nccl_space_errors, 0u);
      bool saw_full_64bit_zero = false;
      for (const MemsetAsyncRecord& r : g_rt.memset_async_log) {
        if (r.ptr == solver.nbar && r.value == 0 && r.count == expected_cgrid) {
          saw_full_64bit_zero = true;
        }
      }
      EXPECT_TRUE(saw_full_64bit_zero)
          << "Solver_GK::zero(nbar) must pass full 64-bit byte count > UINT32_MAX to cudaMemsetAsync";
      ASSERT_EQ(g_rt.nccl_allreduce_log.size(), 1u);
      EXPECT_EQ(g_rt.nccl_allreduce_log[0].sendbuff, solver.nbar);
      EXPECT_EQ(g_rt.nccl_allreduce_log[0].recvbuff, solver.nbar_tmp);
      EXPECT_EQ(g_rt.nccl_allreduce_log[0].count, 2 * expected_elems)
          << "ncclAllReduce must pass full 64-bit float count (2 * 3,312,000,000 > UINT32_MAX)";
      EXPECT_EQ(g_rt.nccl_allreduce_log[0].datatype, ncclFloat);
      ASSERT_EQ(g_rt.nccl_broadcast_log.size(), 1u);
      EXPECT_EQ(g_rt.nccl_broadcast_log[0].sendbuff, solver.nbar_tmp);
      EXPECT_EQ(g_rt.nccl_broadcast_log[0].recvbuff, solver.nbar);
      EXPECT_EQ(g_rt.nccl_broadcast_log[0].count, 2 * expected_elems)
          << "ncclBroadcast must pass full 64-bit float count (2 * 3,312,000,000 > UINT32_MAX)";
      EXPECT_EQ(g_rt.nccl_broadcast_log[0].datatype, ncclFloat);
    }
    g_rt.synthetic_huge_allocs = false;
    expect_clean_teardown(inner_base);
  }
}

TEST(M2ScratchArenaHost, FallbackRealSpaceNTFTExBAndPoisonModeContract)
{
  // Part A: !FusedNL::supported real-space fallback (nx = 16, ny = 16, EM) pools grad_perp_G, grad_perp_J0f, dG*, dJ0*
  // in nlps while keeping NL_apar (MomentsG) outside the arena.
  {
    DeckFile file(make_host_deck(16, 16, 8, 2, 4, 2, /*nonlinear=*/true, /*collisions=*/false,
                                 /*boltz=*/false, /*fields=*/false, /*moms=*/false, /*fluxes=*/false));
    Parameters pars(0, 1, MPI_COMM_WORLD);
    pars.parallel_io = false;
    pars.get_nml_vars(file.name());
    Grids grids(&pars);
    S_alpha_geo geo(&pars, &grids);
    ASSERT_FALSE(FusedNL::supported(&pars, &grids));

    MomentsG g0(&pars, &grids, 0);
    MomentsG g_res(&pars, &grids, 0);
    Fields fields(&pars, &grids, true);
    double wmax[2] = {0.0, 0.0};
    const RuntimeBaseline inner_base = snapshot_rt();
    {
      ScratchArena arena(false);
      Nonlinear_GK::reserve_scratch(&pars, &grids, &arena);
      arena.allocate();

      Nonlinear_GK nonlinear(&pars, &grids, &geo, &arena);
      arena.seal();
      EXPECT_EQ(arena.phase_used_bytes(ScratchPhase::nlps), arena.phase_bytes(ScratchPhase::nlps));
      EXPECT_EQ(arena.phase_used_bytes(ScratchPhase::cfl_write), arena.phase_bytes(ScratchPhase::cfl_write));

      nonlinear.nlps(&g0, &fields, &g_res);
      nonlinear.get_max_frequency(&fields, wmax);
    }
    expect_clean_teardown(inner_base);
  }

  // Part B: NTFT (nonTwist = true, hypercollisions = true) pools GradParallelNTFT::G_linked in rhs while keeping
  // Linear_GK::tmpG as a persistent MomentsG outside the arena, and steps Linear_GK::rhs cleanly.
  {
    DeckFile file(make_host_deck(16, 16, 8, 2, 6, 1, /*nonlinear=*/false, /*collisions=*/false,
                                 /*boltz=*/true, /*fields=*/false, /*moms=*/false, /*fluxes=*/false,
                                 " nonTwist = true\n", "", " hypercollisions = true\n"));
    Parameters pars(0, 1, MPI_COMM_WORLD);
    pars.parallel_io = false;
    pars.get_nml_vars(file.name());
    Grids grids(&pars);
    S_alpha_geo geo(&pars, &grids);
    ASSERT_TRUE(pars.nonTwist);
    MomentsG g_ntft(&pars, &grids, 0);
    MomentsG grhs_ntft(&pars, &grids, 0);
    Fields fields_ntft(&pars, &grids, false);
    const RuntimeBaseline inner_base = snapshot_rt();
    {
      ScratchArena arena(false);
      Linear_GK::reserve_scratch(&pars, &grids, arena.cursor(ScratchPhase::rhs));
      EXPECT_GT(arena.phase_bytes(ScratchPhase::rhs), 0u);
      arena.allocate();

      const size_t bytes_before_linear = g_rt.live_device_bytes;
      Linear_GK linear(&pars, &grids, &geo, &arena.cursor(ScratchPhase::rhs));
      arena.seal();
      EXPECT_EQ(arena.phase_used_bytes(ScratchPhase::rhs), arena.phase_bytes(ScratchPhase::rhs));
      const size_t tmpg_bytes =
          sizeof(cuComplex) * element_count(grids.NakyNakxNz, grids.Nl, grids.Nm + 2 * grids.m_ghost);
      EXPECT_GE(g_rt.live_device_bytes - bytes_before_linear, tmpg_bytes)
          << "NTFT hypercollisions_kz must keep Linear_GK::tmpG as a persistent MomentsG outside ScratchArena";

      const size_t errs_before = g_rt.memset_space_errors + g_rt.memset_async_space_errors + g_rt.memcpy_space_errors;
      linear.rhs(&g_ntft, &fields_ntft, &grhs_ntft, 0.01);
      EXPECT_EQ(g_rt.memset_space_errors + g_rt.memset_async_space_errors + g_rt.memcpy_space_errors, errs_before);
    }
    expect_clean_teardown(inner_base);
  }

  // Part B2: Multi-class twisted NTFT (salpha_ntft_m6: nx=16, ny=16, nz=8, nl=2, nm=3 => M=6, jtwist=5, 8 classes)
  // populates grids.m0_h on host via init_ftwist + init_m0 (device kernels are no-ops under CUDA_VISIBLE_DEVICES="")
  // and verifies GradParallelNTFT::reserve_scratch reserves exact per-class 256B-aligned bytes (26,368 B > 25,344 B
  // single-slab) and matches m1_inventory.py / test_scratch_arena.cpp byte-for-byte (rhs = 35,072 B, cfl_write = 15,104 B).
  {
    DeckFile file(make_host_deck(16, 16, 8, 2, 3, 1, /*nonlinear=*/false, /*collisions=*/false,
                                 /*boltz=*/true, /*fields=*/false, /*moms=*/false, /*fluxes=*/false,
                                 " nonTwist = true\n", "", " hypercollisions = true\n"));
    Parameters pars(0, 1, MPI_COMM_WORLD);
    pars.parallel_io = false;
    pars.get_nml_vars(file.name());
    Grids grids(&pars);
    S_alpha_geo geo(&pars, &grids);
    ASSERT_TRUE(pars.nonTwist);
    ASSERT_EQ(pars.jtwist, 5);
    ASSERT_NEAR(pars.x0, 9.9471836f, 1e-5f); // parameters.cu:1421 resets x0 = y0 * |jtwist| / |2*pi*shat|

    for (int idy = 0; idy < grids.Nyc; ++idy) {
      grids.ky_h[idy] = static_cast<float>(idy) / pars.y0;
    }

    std::vector<float> ftwist(grids.Nz, 0.0f);
    for (int idz = 0; idz < grids.Nz; ++idz) {
      ftwist[idz] = geo.shat * geo.gds21_h[idz] / geo.gds22_h[idz];
    }
    const float f_right_end = -ftwist[0];
    const float delta = 0.01313f;
    for (int idz = 0; idz < grids.Nz; ++idz) {
      const double f_next = (idz + 1 < grids.Nz) ? static_cast<double>(ftwist[idz + 1]) : static_cast<double>(f_right_end);
      for (int idy = 0; idy < grids.Nyc; ++idy) {
        const double a = static_cast<double>(pars.x0 * grids.ky_h[idy]) *
                         (static_cast<double>(1.0f - delta) * static_cast<double>(ftwist[idz]) +
                          static_cast<double>(delta) * f_next);
        const float b = pars.x0 * grids.ky_h[idy] *
                        ((1.0f - delta) * ftwist[grids.Nz / 2] + delta * ftwist[grids.Nz / 2 + 1]);
        grids.m0_h[idy + grids.Nyc * idz] = static_cast<int>(-std::round(a) + std::round(b));
      }
    }

    const RuntimeBaseline inner_base = snapshot_rt();
    {
      ScratchArena arena(false);
      Linear_GK::reserve_scratch(&pars, &grids, arena.cursor(ScratchPhase::rhs));
      const size_t ntft_bytes = arena.cursor(ScratchPhase::rhs).used();
      const size_t single_slab_ntft =
          align_up_256(sizeof(cuComplex) * element_count(grids.Naky, grids.Nakx, grids.Nz, grids.Nl, grids.Nm));
      EXPECT_EQ(ntft_bytes, 26368ULL);
      EXPECT_GT(ntft_bytes, single_slab_ntft) << "per-class 256B rounding must exceed 25,344 B single-slab estimate";
      Solver_GK::reserve_scratch(&pars, &grids, arena.cursor(ScratchPhase::rhs));
      Diagnostics_GK::reserve_scratch(&pars, &grids, arena.cursor(ScratchPhase::cfl_write));
      EXPECT_EQ(arena.phase_bytes(ScratchPhase::rhs), 35072ULL);
      EXPECT_EQ(arena.phase_bytes(ScratchPhase::cfl_write), 15104ULL);
      arena.allocate();
      EXPECT_EQ(arena.slab_bytes(), 35072ULL);

      Linear_GK linear(&pars, &grids, &geo, &arena.cursor(ScratchPhase::rhs));
      Solver_GK solver(&pars, &grids, &geo, &arena.cursor(ScratchPhase::rhs));
      Diagnostics_GK diagnostics(&pars, &grids, &geo, &linear, nullptr, &arena.cursor(ScratchPhase::cfl_write));
      arena.seal();
      EXPECT_EQ(arena.phase_used_bytes(ScratchPhase::rhs), 35072ULL);
      EXPECT_EQ(arena.phase_used_bytes(ScratchPhase::cfl_write), 15104ULL);
    }
    expect_clean_teardown(inner_base);
  }

  // Part C: ExB shear + ScratchArena(/*poison_override=*/true) fills slab with 0xff (quiet NaN) at allocate() and at
  // explicit inter-phase poison_async(0) boundaries, while keeping 0 stream-0 poison fills inside step methods.
  {
    DeckFile file(make_host_deck(32, 32, 8, 2, 4, 2, /*nonlinear=*/true, /*collisions=*/false,
                                 /*boltz=*/false, /*fields=*/false, /*moms=*/false, /*fluxes=*/false,
                                 "", " ExBshear = true\n g_exb = 0.2\n"));
    Parameters pars(0, 1, MPI_COMM_WORLD);
    pars.parallel_io = false;
    pars.get_nml_vars(file.name());
    Grids grids(&pars);
    S_alpha_geo geo(&pars, &grids);
    MomentsG g0(&pars, &grids, 0);
    MomentsG g_res(&pars, &grids, 0);
    Fields fields(&pars, &grids, true);
    double wmax[2] = {0.0, 0.0};
    const RuntimeBaseline inner_base = snapshot_rt();
    {
      g_rt.memset_async_log.clear();
      ScratchArena arena(/*poison_override=*/true);
      Nonlinear_GK::reserve_scratch(&pars, &grids, &arena);
      arena.allocate();

      auto count_poison_fills = [&]() {
        size_t n = 0;
        for (const MemsetAsyncRecord& r : g_rt.memset_async_log) {
          if (r.ptr == arena.slab() && r.value == kScratchPoisonByte && r.count == arena.slab_bytes() && r.stream == 0) {
            ++n;
          }
        }
        return n;
      };
      EXPECT_EQ(count_poison_fills(), 1u) << "allocate() must poison slab once on stream 0";
      uint32_t first_word_bits = 0;
      std::memcpy(&first_word_bits, arena.slab(), sizeof(uint32_t));
      EXPECT_EQ(first_word_bits, 0xffffffffu) << "0xff poison byte must form IEEE-754 quiet NaN 0xffffffff";

      Nonlinear_GK nonlinear(&pars, &grids, &geo, &arena);
      arena.seal();
      EXPECT_EQ(arena.phase_used_bytes(ScratchPhase::nlps), arena.phase_bytes(ScratchPhase::nlps));

      nonlinear.nlps(&g0, &fields, &g_res);
      nonlinear.get_max_frequency(&fields, wmax);
      EXPECT_EQ(count_poison_fills(), 1u) << "nlps()/get_max_frequency() must not issue stream-0 poison_async internally";
      arena.poison_async(0);
      EXPECT_EQ(count_poison_fills(), 2u) << "explicit inter-phase poison_async(0) must poison full slab";
    }
    expect_clean_teardown(inner_base);
  }

  // Part D: KREHM reserves 0 bytes and allocates 0 slab bytes.
  const RuntimeBaseline krehm_base = snapshot_rt();
  {
    ScratchArena krehm_arena(true);
    krehm_arena.allocate();
    krehm_arena.seal();
    EXPECT_EQ(krehm_arena.slab(), nullptr);
    EXPECT_EQ(krehm_arena.slab_bytes(), 0u);
  }
  expect_clean_teardown(krehm_base);
}

TEST(M2ScratchArenaHost, LinearRK4StepGraphCaptureReplayAndDiagnosticsInterleave)
{
#if defined(__HIPCC__)
  GTEST_SKIP() << "StepGraph capture is CUDA-only until ROCm receipt (ts_rk4.cu)";
#else
  auto run_linear_graph_case = [](bool collisions_on, bool fixed_dt) {
    const std::string time_extra =
        fixed_dt ? " fixed_dt = true\n scheme = \"rk4\"\n"
                 : " dt_max = 0.04\n fixed_dt = false\n scheme = \"rk4\"\n";
    const std::string body = make_host_deck(16, 16, 8, 2, 4, 2, /*nonlinear=*/false, collisions_on,
                                            /*boltz=*/false, /*fields=*/true, /*moms=*/true, /*fluxes=*/true,
                                            "", "", " hypercollisions = true\n hyper = true\n", time_extra);
    RuntimeBaseline unpooled_delta{};
    {
      DeckFile ref_file(body);
      Parameters ref_pars(0, 1, MPI_COMM_WORLD);
      ref_pars.parallel_io = false;
      ref_pars.get_nml_vars(ref_file.name());
      Grids ref_grids(&ref_pars);
      S_alpha_geo ref_geo(&ref_pars, &ref_grids);
      MomentsG rg0(&ref_pars, &ref_grids, 0);
      MomentsG rg1(&ref_pars, &ref_grids, 1);
      MomentsG* rG_arr[2] = {&rg0, &rg1};
      Fields rfields(&ref_pars, &ref_grids, false);

      const RuntimeBaseline ref_base = snapshot_rt();
      {
        auto* rlin = new Linear_GK(&ref_pars, &ref_grids, &ref_geo, nullptr);
        auto* rsol = new Solver_GK(&ref_pars, &ref_grids, &ref_geo, nullptr);
        auto* rdiag = new Diagnostics_GK(&ref_pars, &ref_grids, &ref_geo, rlin, nullptr, nullptr);
        auto* rrk4 = new RungeKutta4(rlin, nullptr, rsol, &ref_pars, &ref_grids, nullptr, nullptr, ref_pars.dt);
        double t = 0.0;
        rsol->fieldSolve(rG_arr, &rfields);
        rdiag->loop(rG_arr, &rfields, rrk4->get_dt(), 0, t);
        ASSERT_TRUE(rrk4->advance(&t, rG_arr, &rfields));
        rdiag->loop(rG_arr, &rfields, rrk4->get_dt(), 1, t);
        ASSERT_TRUE(rrk4->advance(&t, rG_arr, &rfields));
        delete rrk4;
        delete rdiag;
        delete rlin;
        delete rsol;
      }
      unpooled_delta = diff_rt(ref_base, snapshot_rt());
      EXPECT_EQ(unpooled_delta.live_graphs_count, 0u);
      EXPECT_EQ(unpooled_delta.live_execs_count, 0u);
    }

    DeckFile file(body);
    Parameters pars(0, 1, MPI_COMM_WORLD);
    pars.parallel_io = false;
    pars.get_nml_vars(file.name());
    Grids grids(&pars);
    S_alpha_geo geo(&pars, &grids);
    MomentsG g0(&pars, &grids, 0);
    MomentsG g1(&pars, &grids, 1);
    MomentsG* G_arr[2] = {&g0, &g1};
    Fields fields(&pars, &grids, false);

    const RuntimeBaseline inner_base = snapshot_rt();
    {
      g_rt.begin_captures = 0;
      g_rt.capture_stream_violations = 0;
      g_rt.invalid_graph_destroys = 0;
      g_rt.captured_memcpy_nodes = 0;
      g_rt.captured_event_record_nodes = 0;
      g_rt.kernel_streams_in_capture.clear();
      g_rt.memset_streams_in_capture.clear();
      g_rt.graph_launches.clear();

      ScratchArena arena(/*poison_override=*/true);
      Linear_GK::reserve_scratch(&pars, &grids, arena.cursor(ScratchPhase::rhs));
      const size_t linear_rhs_bytes = arena.cursor(ScratchPhase::rhs).used();
      Solver_GK::reserve_scratch(&pars, &grids, arena.cursor(ScratchPhase::rhs));
      Diagnostics_GK::reserve_scratch(&pars, &grids, arena.cursor(ScratchPhase::cfl_write));
      arena.allocate();

      ASSERT_GT(arena.phase_bytes(ScratchPhase::rhs), linear_rhs_bytes);
      ASSERT_GT(arena.phase_bytes(ScratchPhase::cfl_write), 0u);
      const unsigned char* fixed_slab = arena.slab();
      ASSERT_NE(fixed_slab, nullptr);

      auto* linear = new Linear_GK(&pars, &grids, &geo, &arena.cursor(ScratchPhase::rhs));
      auto* solver = new Solver_GK(&pars, &grids, &geo, &arena.cursor(ScratchPhase::rhs));
      auto* diagnostics = new Diagnostics_GK(&pars, &grids, &geo, linear, nullptr,
                                             &arena.cursor(ScratchPhase::cfl_write));
      arena.seal();
      auto* rk4 = new RungeKutta4(linear, nullptr, solver, &pars, &grids, nullptr, nullptr, pars.dt);

      EXPECT_EQ(arena.phase_used_bytes(ScratchPhase::rhs), arena.phase_bytes(ScratchPhase::rhs));
      EXPECT_EQ(arena.phase_used_bytes(ScratchPhase::cfl_write), arena.phase_bytes(ScratchPhase::cfl_write));
      ASSERT_TRUE(linear->rhs_capturable());
      ASSERT_TRUE(solver->field_solve_capturable());

      const cuComplex* fixed_upar_bar = linear->upar_bar;
      const cuComplex* fixed_uperp_bar = linear->uperp_bar;
      const cuComplex* fixed_t_bar = linear->t_bar;
      const cuComplex* fixed_nbar = solver->nbar;
      if (collisions_on) {
        EXPECT_TRUE(ptr_in_range(fixed_upar_bar, sizeof(cuComplex), fixed_slab, fixed_slab + linear_rhs_bytes));
        EXPECT_TRUE(ptr_in_range(fixed_uperp_bar, sizeof(cuComplex), fixed_slab, fixed_slab + linear_rhs_bytes));
        EXPECT_TRUE(ptr_in_range(fixed_t_bar, sizeof(cuComplex), fixed_slab, fixed_slab + linear_rhs_bytes));
      } else {
        EXPECT_EQ(fixed_upar_bar, fixed_uperp_bar);
        EXPECT_EQ(fixed_upar_bar, fixed_t_bar);
        EXPECT_FALSE(ptr_in_range(fixed_upar_bar, sizeof(cuComplex), fixed_slab, fixed_slab + arena.slab_bytes()));
      }
      EXPECT_TRUE(ptr_in_range(fixed_nbar, sizeof(cuComplex), fixed_slab + linear_rhs_bytes,
                               fixed_slab + arena.phase_bytes(ScratchPhase::rhs)));

      arena.poison_async(0);
      solver->fieldSolve(G_arr, &fields);

      // Step 0: uncaptured on stream 0, interleaved with Diagnostics_GK::loop and 0xff slab poisoning on stream 0.
      double time = 0.0;
      arena.poison_async(0);
      diagnostics->loop(G_arr, &fields, rk4->get_dt(), 0, time);
      arena.poison_async(0);
      ASSERT_TRUE(rk4->advance(&time, G_arr, &fields));
      EXPECT_EQ(rk4->step_captures(), 0);
      EXPECT_EQ(g_rt.begin_captures, 0u);
      EXPECT_TRUE(g_rt.graph_launches.empty());

      // Step 1: repeated (dt, G_arr, &fields) key -> recorded once on private blocking stream and launched on stream 0.
      arena.poison_async(0);
      diagnostics->loop(G_arr, &fields, rk4->get_dt(), 1, time);
      arena.poison_async(0);
      ASSERT_TRUE(rk4->advance(&time, G_arr, &fields));
      EXPECT_EQ(rk4->step_captures(), 1);
      EXPECT_EQ(g_rt.begin_captures, 1u);
      EXPECT_EQ(g_rt.capture_stream_violations, 0u);
      ASSERT_EQ(g_rt.graph_launches.size(), 1u);
      EXPECT_EQ(g_rt.graph_launches[0].second, 0u) << "StepGraph must launch on legacy stream 0";
      EXPECT_FALSE(g_rt.kernel_streams_in_capture.empty());
      EXPECT_FALSE(g_rt.memset_streams_in_capture.empty());
      for (uintptr_t s : g_rt.kernel_streams_in_capture) EXPECT_NE(s, 0u);
      for (uintptr_t s : g_rt.memset_streams_in_capture) EXPECT_NE(s, 0u);
      const size_t captured_kernels = g_rt.kernel_streams_in_capture.size();
      const size_t captured_memsets = g_rt.memset_streams_in_capture.size();

      // Step 2: Diagnostics_GK::loop writes cfl_write into shared slab, poison_async fills slab with 0xff on stream 0,
      // and rk4->advance replays the same executable graph on stream 0 without re-capturing or re-issuing.
      arena.poison_async(0);
      diagnostics->loop(G_arr, &fields, rk4->get_dt(), 2, time);
      arena.poison_async(0);
      ASSERT_TRUE(rk4->advance(&time, G_arr, &fields));
      EXPECT_EQ(rk4->step_captures(), 1);
      EXPECT_EQ(g_rt.begin_captures, 1u);
      ASSERT_EQ(g_rt.graph_launches.size(), 2u);
      EXPECT_EQ(g_rt.graph_launches[1].first, g_rt.graph_launches[0].first);
      EXPECT_EQ(g_rt.graph_launches[1].second, 0u);
      EXPECT_EQ(g_rt.kernel_streams_in_capture.size(), captured_kernels);
      EXPECT_EQ(g_rt.memset_streams_in_capture.size(), captured_memsets);

      // Final diagnostic write after graph replay + verify arena/slice addresses never moved.
      arena.poison_async(0);
      diagnostics->loop(G_arr, &fields, rk4->get_dt(), 3, time);
      EXPECT_EQ(arena.slab(), fixed_slab);
      EXPECT_EQ(linear->upar_bar, fixed_upar_bar);
      EXPECT_EQ(solver->nbar, fixed_nbar);

      delete rk4;
      delete diagnostics;
      delete linear;
      delete solver;
    }
    const RuntimeBaseline pooled_delta = diff_rt(inner_base, snapshot_rt());
    EXPECT_EQ(pooled_delta.live_graphs_count, 0u);
    EXPECT_EQ(pooled_delta.live_execs_count, 0u);
    expect_equal_teardown_delta(pooled_delta, unpooled_delta);
  };

  run_linear_graph_case(/*collisions_on=*/false, /*fixed_dt=*/false);
  run_linear_graph_case(/*collisions_on=*/true, /*fixed_dt=*/true);
#endif
}

TEST(M2ScratchArenaHost, NonlinearFixedDtStepGraphCaptureReplayAndDiagnosticsInterleave)
{
#if defined(__HIPCC__)
  GTEST_SKIP() << "StepGraph capture is CUDA-only until ROCm receipt (timestepper.h)";
#else
  auto run_nonlinear_graph_case = [](int nxy, bool use_rk3, bool collisions_on) {
    const std::string scheme_str = use_rk3 ? "rk3" : "rk4";
    const std::string time_extra = " fixed_dt = true\n scheme = \"" + scheme_str + "\"\n";
    const std::string body = make_host_deck(nxy, nxy, 8, 2, 4, 2, /*nonlinear=*/true, collisions_on,
                                            /*boltz=*/false, /*fields=*/true, /*moms=*/true, /*fluxes=*/true,
                                            "", "", " hypercollisions = true\n hyper = true\n", time_extra);

    auto advance_stepper = [&](RungeKutta3* rk3, RungeKutta4* rk4, double* t, MomentsG** G, Fields* f) {
      return rk3 ? rk3->advance(t, G, f) : rk4->advance(t, G, f);
    };
    auto get_captures = [&](RungeKutta3* rk3, RungeKutta4* rk4) {
      return rk3 ? rk3->step_captures() : rk4->step_captures();
    };
    auto get_dt = [&](RungeKutta3* rk3, RungeKutta4* rk4) {
      return rk3 ? rk3->get_dt() : rk4->get_dt();
    };

    RuntimeBaseline unpooled_delta{};
    {
      DeckFile ref_file(body);
      Parameters ref_pars(0, 1, MPI_COMM_WORLD);
      ref_pars.parallel_io = false;
      ref_pars.get_nml_vars(ref_file.name());
      Grids ref_grids(&ref_pars);
      S_alpha_geo ref_geo(&ref_pars, &ref_grids);
      MomentsG rg0(&ref_pars, &ref_grids, 0);
      MomentsG rg1(&ref_pars, &ref_grids, 1);
      MomentsG* rG_arr[2] = {&rg0, &rg1};
      Fields rfields(&ref_pars, &ref_grids, true);

      const RuntimeBaseline ref_base = snapshot_rt();
      {
        auto* rlin = new Linear_GK(&ref_pars, &ref_grids, &ref_geo, nullptr);
        auto* rnl = new Nonlinear_GK(&ref_pars, &ref_grids, &ref_geo, nullptr);
        auto* rsol = new Solver_GK(&ref_pars, &ref_grids, &ref_geo, nullptr);
        auto* rdiag = new Diagnostics_GK(&ref_pars, &ref_grids, &ref_geo, rlin, rnl, nullptr);
        RungeKutta3* rrk3 = use_rk3 ? new RungeKutta3(rlin, rnl, rsol, &ref_pars, &ref_grids, nullptr, nullptr, ref_pars.dt) : nullptr;
        RungeKutta4* rrk4 = !use_rk3 ? new RungeKutta4(rlin, rnl, rsol, &ref_pars, &ref_grids, nullptr, nullptr, ref_pars.dt) : nullptr;
        double t = 0.0;
        rsol->fieldSolve(rG_arr, &rfields);
        rdiag->loop(rG_arr, &rfields, get_dt(rrk3, rrk4), 0, t);
        ASSERT_TRUE(advance_stepper(rrk3, rrk4, &t, rG_arr, &rfields));
        rdiag->loop(rG_arr, &rfields, get_dt(rrk3, rrk4), 1, t);
        ASSERT_TRUE(advance_stepper(rrk3, rrk4, &t, rG_arr, &rfields));
        delete rrk3;
        delete rrk4;
        delete rdiag;
        delete rlin;
        delete rnl;
        delete rsol;
      }
      unpooled_delta = diff_rt(ref_base, snapshot_rt());
      EXPECT_EQ(unpooled_delta.live_graphs_count, 0u);
      EXPECT_EQ(unpooled_delta.live_execs_count, 0u);
    }

    DeckFile file(body);
    Parameters pars(0, 1, MPI_COMM_WORLD);
    pars.parallel_io = false;
    pars.get_nml_vars(file.name());
    ASSERT_TRUE(pars.fixed_dt);
    Grids grids(&pars);
    S_alpha_geo geo(&pars, &grids);
    MomentsG g0(&pars, &grids, 0);
    MomentsG g1(&pars, &grids, 1);
    MomentsG* G_arr[2] = {&g0, &g1};
    Fields fields(&pars, &grids, true);

    const RuntimeBaseline inner_base = snapshot_rt();
    {
      g_rt.begin_captures = 0;
      g_rt.capture_stream_violations = 0;
      g_rt.invalid_graph_destroys = 0;
      g_rt.captured_memcpy_nodes = 0;
      g_rt.captured_event_record_nodes = 0;
      g_rt.kernel_streams_in_capture.clear();
      g_rt.memset_streams_in_capture.clear();
      g_rt.graph_launches.clear();

      ScratchArena arena(/*poison_override=*/true);
      Linear_GK::reserve_scratch(&pars, &grids, arena.cursor(ScratchPhase::rhs));
      const size_t linear_rhs_bytes = arena.cursor(ScratchPhase::rhs).used();
      Nonlinear_GK::reserve_scratch(&pars, &grids, &arena);
      const size_t cfl_reserved = arena.cursor(ScratchPhase::cfl_write).used();
      Solver_GK::reserve_scratch(&pars, &grids, arena.cursor(ScratchPhase::rhs));
      Diagnostics_GK::reserve_scratch(&pars, &grids, arena.cursor(ScratchPhase::cfl_write));
      arena.allocate();

      ASSERT_GT(arena.phase_bytes(ScratchPhase::nlps), 0u);
      ASSERT_GT(arena.phase_bytes(ScratchPhase::rhs), linear_rhs_bytes);
      ASSERT_GT(arena.phase_bytes(ScratchPhase::cfl_write), cfl_reserved);
      const unsigned char* fixed_slab = arena.slab();
      ASSERT_NE(fixed_slab, nullptr);

      auto* linear = new Linear_GK(&pars, &grids, &geo, &arena.cursor(ScratchPhase::rhs));
      auto* nonlinear = new Nonlinear_GK(&pars, &grids, &geo, &arena);
      auto* solver = new Solver_GK(&pars, &grids, &geo, &arena.cursor(ScratchPhase::rhs));
      auto* diagnostics = new Diagnostics_GK(&pars, &grids, &geo, linear, nonlinear,
                                             &arena.cursor(ScratchPhase::cfl_write));
      arena.seal();

      EXPECT_EQ(FusedNL::supported(&pars, &grids), nxy == 32);
      ASSERT_TRUE(linear->rhs_capturable());
      ASSERT_TRUE(nonlinear->nlps_capturable());
      ASSERT_TRUE(solver->field_solve_capturable());

      RungeKutta3* rk3 = use_rk3 ? new RungeKutta3(linear, nonlinear, solver, &pars, &grids, nullptr, nullptr, pars.dt) : nullptr;
      RungeKutta4* rk4 = !use_rk3 ? new RungeKutta4(linear, nonlinear, solver, &pars, &grids, nullptr, nullptr, pars.dt) : nullptr;

      const cuComplex* fixed_upar_bar = linear->upar_bar;
      const cuComplex* fixed_nbar = solver->nbar;
      const float* fixed_fxy = nonlinear->get_fXY();
      ASSERT_TRUE(ptr_in_range(fixed_fxy, sizeof(float), fixed_slab, fixed_slab + cfl_reserved));

      arena.poison_async(0);
      solver->fieldSolve(G_arr, &fields);

      // Step 0: uncaptured on stream 0, interleaved with Diagnostics_GK::loop and 0xff slab poisoning on stream 0.
      double time = 0.0;
      arena.poison_async(0);
      diagnostics->loop(G_arr, &fields, get_dt(rk3, rk4), 0, time);
      arena.poison_async(0);
      ASSERT_TRUE(advance_stepper(rk3, rk4, &time, G_arr, &fields));
      EXPECT_EQ(get_captures(rk3, rk4), 0);
      EXPECT_EQ(g_rt.begin_captures, 0u);
      EXPECT_TRUE(g_rt.graph_launches.empty());

      // Step 1: repeated (dt, G_arr, &fields) key -> recorded once on StepGraph's private blocking stream (with
      // Nonlinear_GK::terms fork_streams/join_streams capturing f_stream J0apar/J0phi cudaMemsetAsync nodes cleanly)
      // and launched on legacy stream 0.
      arena.poison_async(0);
      diagnostics->loop(G_arr, &fields, get_dt(rk3, rk4), 1, time);
      arena.poison_async(0);
      const size_t memset_log_before_cap = g_rt.memset_async_log.size();
      ASSERT_TRUE(advance_stepper(rk3, rk4, &time, G_arr, &fields));
      EXPECT_EQ(get_captures(rk3, rk4), 1);
      EXPECT_EQ(g_rt.begin_captures, 1u);
      EXPECT_EQ(g_rt.capture_stream_violations, 0u);
      ASSERT_EQ(g_rt.graph_launches.size(), 1u);
      EXPECT_EQ(g_rt.graph_launches[0].second, 0u);
      EXPECT_FALSE(g_rt.kernel_streams_in_capture.empty());
      EXPECT_FALSE(g_rt.memset_streams_in_capture.empty());
      for (uintptr_t s : g_rt.kernel_streams_in_capture) EXPECT_NE(s, 0u);
      for (uintptr_t s : g_rt.memset_streams_in_capture) EXPECT_NE(s, 0u);

      const size_t spec_j_bytes = sizeof(cuComplex) * element_count(grids.NakyNakxNz, grids.Nj);
      size_t captured_j0_zeros = 0;
      for (size_t idx = memset_log_before_cap; idx < g_rt.memset_async_log.size(); ++idx) {
        const MemsetAsyncRecord& r = g_rt.memset_async_log[idx];
        if (r.value == 0 && r.count == spec_j_bytes && r.stream != 0 &&
            ptr_in_range(r.ptr, r.count, fixed_slab, fixed_slab + arena.phase_bytes(ScratchPhase::nlps))) {
          ++captured_j0_zeros;
        }
      }
      const size_t expected_nl_calls = use_rk3 ? 6u : 8u; // 2 species * (3 stages for RK3, 4 stages for RK4)
      EXPECT_EQ(captured_j0_zeros, 2u * expected_nl_calls)
          << "captured step must record f_stream J0apar and J0phi zero memsets inside nlps slice on every stage";

      const size_t captured_kernels = g_rt.kernel_streams_in_capture.size();
      const size_t captured_memsets = g_rt.memset_streams_in_capture.size();
      const size_t want_memset = use_rk3 ? 21u : 28u; // st*ns + st + st*ns*2 for 2-species EM
      EXPECT_EQ(captured_memsets, want_memset)
          << "captured step must record exact B6P2B + M2 want_memset count";
      EXPECT_EQ(g_rt.captured_memcpy_nodes, 0u) << "fixed-dt step graph has no StepDt memcpy node";
      EXPECT_EQ(g_rt.captured_event_record_nodes, 0u) << "fixed-dt step graph has no StepDt external event-record node";

      // Step 2: Diagnostics_GK::loop writes cfl_write into shared slab, poison_async fills slab with 0xff on stream 0,
      // and stepper replays the recorded graph on stream 0 without re-capturing.
      arena.poison_async(0);
      diagnostics->loop(G_arr, &fields, get_dt(rk3, rk4), 2, time);
      arena.poison_async(0);
      ASSERT_TRUE(advance_stepper(rk3, rk4, &time, G_arr, &fields));
      EXPECT_EQ(get_captures(rk3, rk4), 1);
      EXPECT_EQ(g_rt.begin_captures, 1u);
      ASSERT_EQ(g_rt.graph_launches.size(), 2u);
      EXPECT_EQ(g_rt.graph_launches[1].first, g_rt.graph_launches[0].first);
      EXPECT_EQ(g_rt.graph_launches[1].second, 0u);
      EXPECT_EQ(g_rt.kernel_streams_in_capture.size(), captured_kernels);
      EXPECT_EQ(g_rt.memset_streams_in_capture.size(), captured_memsets);

      arena.poison_async(0);
      diagnostics->loop(G_arr, &fields, get_dt(rk3, rk4), 3, time);
      EXPECT_EQ(arena.slab(), fixed_slab);
      EXPECT_EQ(linear->upar_bar, fixed_upar_bar);
      EXPECT_EQ(solver->nbar, fixed_nbar);
      EXPECT_EQ(nonlinear->get_fXY(), fixed_fxy);

      delete rk3;
      delete rk4;
      delete diagnostics;
      delete linear;
      delete nonlinear;
      delete solver;
    }
    const RuntimeBaseline pooled_delta = diff_rt(inner_base, snapshot_rt());
    EXPECT_EQ(pooled_delta.live_graphs_count, 0u);
    EXPECT_EQ(pooled_delta.live_execs_count, 0u);
    expect_equal_teardown_delta(pooled_delta, unpooled_delta);
  };

  run_nonlinear_graph_case(/*nxy=*/32, /*use_rk3=*/true, /*collisions_on=*/true);
  run_nonlinear_graph_case(/*nxy=*/16, /*use_rk3=*/false, /*collisions_on=*/false);
#endif
}

TEST(M2ScratchArenaHost, NonlinearAdaptiveDtStepGraphCaptureReplayOffSlabAndWantMemset)
{
#if defined(__HIPCC__)
  GTEST_SKIP() << "StepGraph capture is CUDA-only until ROCm receipt (timestepper.h)";
#else
  struct AdaptiveCase {
    const char* name;
    int nxy;
    int nspecies;
    bool boltz;
    bool use_rk3;
    bool collisions_on;
    size_t want_memset;
    size_t want_j0_zeros;
  };
  const AdaptiveCase cases[] = {
      // cyc-class: ES 1-species Boltzmann FusedNL RK3 -> st=3, ns=1, fapar=0: 3*1 + 3 + 3*1*1 = 9
      {"es_1sp_boltz_fused_rk3", 32, 1, true, true, false, 9u, 3u},
      // w7x/cyc_em-class: EM 2-species FusedNL RK3 -> st=3, ns=2, fapar=1: 3*2 + 3 + 3*2*2 = 21
      {"em_2sp_fused_rk3", 32, 2, false, true, true, 21u, 12u},
      // EM 2-species !FusedNL real-space fallback RK4 -> st=4, ns=2, fapar=1: 4*2 + 4 + 4*2*2 = 28
      {"em_2sp_fallback_rk4", 16, 2, false, false, false, 28u, 16u},
  };

  for (const AdaptiveCase& tc : cases) {
    SCOPED_TRACE(tc.name);
    const std::string scheme_str = tc.use_rk3 ? "rk3" : "rk4";
    const std::string time_extra = " fixed_dt = false\n cfl = 0.8\n dt_min = 1.0e-6\n dt_max = 0.1\n scheme = \"" +
                                   scheme_str + "\"\n";
    const std::string body = make_host_deck(tc.nxy, tc.nxy, 8, 2, 4, tc.nspecies, /*nonlinear=*/true, tc.collisions_on,
                                            /*boltz=*/tc.boltz, /*fields=*/true, /*moms=*/true, /*fluxes=*/true,
                                            "", "", " hypercollisions = true\n hyper = true\n", time_extra);

    auto advance_stepper = [&](RungeKutta3* rk3, RungeKutta4* rk4, double* t, MomentsG** G, Fields* f) {
      return rk3 ? rk3->advance(t, G, f) : rk4->advance(t, G, f);
    };
    auto get_captures = [&](RungeKutta3* rk3, RungeKutta4* rk4) {
      return rk3 ? rk3->step_captures() : rk4->step_captures();
    };
    auto get_dt = [&](RungeKutta3* rk3, RungeKutta4* rk4) {
      return rk3 ? rk3->get_dt() : rk4->get_dt();
    };

    const std::vector<double> scripted_dts = {0.0110, 0.0125, 0.0093, 0.0141};

    RuntimeBaseline unpooled_delta{};
    {
      DeckFile ref_file(body);
      Parameters ref_pars(0, 1, MPI_COMM_WORLD);
      ref_pars.parallel_io = false;
      ref_pars.get_nml_vars(ref_file.name());
      ASSERT_FALSE(ref_pars.fixed_dt);
      Grids ref_grids(&ref_pars);
      S_alpha_geo ref_geo(&ref_pars, &ref_grids);
      std::vector<std::unique_ptr<MomentsG>> ref_G_owned;
      std::vector<MomentsG*> rG_arr;
      for (int is = 0; is < tc.nspecies; ++is) {
        ref_G_owned.push_back(std::make_unique<MomentsG>(&ref_pars, &ref_grids, is));
        rG_arr.push_back(ref_G_owned.back().get());
      }
      Fields rfields(&ref_pars, &ref_grids, true);

      const RuntimeBaseline ref_base = snapshot_rt();
      {
        g_rt.device_dts = scripted_dts;
        g_rt.device_dt_next = 0;
        auto* rlin = new Linear_GK(&ref_pars, &ref_grids, &ref_geo, nullptr);
        auto* rnl = new Nonlinear_GK(&ref_pars, &ref_grids, &ref_geo, nullptr);
        auto* rsol = new Solver_GK(&ref_pars, &ref_grids, &ref_geo, nullptr);
        auto* rdiag = new Diagnostics_GK(&ref_pars, &ref_grids, &ref_geo, rlin, rnl, nullptr);
        RungeKutta3* rrk3 = tc.use_rk3 ? new RungeKutta3(rlin, rnl, rsol, &ref_pars, &ref_grids, nullptr, nullptr, ref_pars.dt) : nullptr;
        RungeKutta4* rrk4 = !tc.use_rk3 ? new RungeKutta4(rlin, rnl, rsol, &ref_pars, &ref_grids, nullptr, nullptr, ref_pars.dt) : nullptr;
        double t = 0.0;
        rsol->fieldSolve(rG_arr.data(), &rfields);
        for (int step = 0; step < 4; ++step) {
          rdiag->loop(rG_arr.data(), &rfields, get_dt(rrk3, rrk4), step, t);
          ASSERT_TRUE(advance_stepper(rrk3, rrk4, &t, rG_arr.data(), &rfields));
        }
        delete rrk3;
        delete rrk4;
        delete rdiag;
        delete rlin;
        delete rnl;
        delete rsol;
      }
      unpooled_delta = diff_rt(ref_base, snapshot_rt());
      EXPECT_EQ(unpooled_delta.live_graphs_count, 0u);
      EXPECT_EQ(unpooled_delta.live_execs_count, 0u);
    }

    DeckFile file(body);
    Parameters pars(0, 1, MPI_COMM_WORLD);
    pars.parallel_io = false;
    pars.get_nml_vars(file.name());
    ASSERT_FALSE(pars.fixed_dt);
    Grids grids(&pars);
    S_alpha_geo geo(&pars, &grids);
    std::vector<std::unique_ptr<MomentsG>> G_owned;
    std::vector<MomentsG*> G_arr;
    for (int is = 0; is < tc.nspecies; ++is) {
      G_owned.push_back(std::make_unique<MomentsG>(&pars, &grids, is));
      G_arr.push_back(G_owned.back().get());
    }
    Fields fields(&pars, &grids, true);

    const RuntimeBaseline inner_base = snapshot_rt();
    {
      g_rt.begin_captures = 0;
      g_rt.capture_stream_violations = 0;
      g_rt.invalid_graph_destroys = 0;
      g_rt.captured_memcpy_nodes = 0;
      g_rt.captured_event_record_nodes = 0;
      g_rt.kernel_streams_in_capture.clear();
      g_rt.memset_streams_in_capture.clear();
      g_rt.graph_launches.clear();
      g_rt.device_dts = scripted_dts;
      g_rt.device_dt_next = 0;

      ScratchArena arena(/*poison_override=*/true);
      Linear_GK::reserve_scratch(&pars, &grids, arena.cursor(ScratchPhase::rhs));
      Nonlinear_GK::reserve_scratch(&pars, &grids, &arena);
      const size_t cfl_reserved = arena.cursor(ScratchPhase::cfl_write).used();
      Solver_GK::reserve_scratch(&pars, &grids, arena.cursor(ScratchPhase::rhs));
      Diagnostics_GK::reserve_scratch(&pars, &grids, arena.cursor(ScratchPhase::cfl_write));
      arena.allocate();

      const unsigned char* fixed_slab = arena.slab();
      const unsigned char* fixed_slab_hi = fixed_slab + arena.slab_bytes();
      ASSERT_NE(fixed_slab, nullptr);

      const std::set<cudaStream_t> pre_nl_streams = g_rt.live_streams;
      auto* linear = new Linear_GK(&pars, &grids, &geo, &arena.cursor(ScratchPhase::rhs));
      const std::set<cudaStream_t> post_lin_streams = g_rt.live_streams;
      auto* nonlinear = new Nonlinear_GK(&pars, &grids, &geo, &arena);
      std::set<uintptr_t> nl_stream_ids;
      size_t nl_nonblocking_streams = 0;
      for (cudaStream_t s : g_rt.live_streams) {
        if (post_lin_streams.count(s) == 0) {
          if ((g_rt.stream_flags[s] & cudaStreamNonBlocking) != 0) ++nl_nonblocking_streams;
          else nl_stream_ids.insert(reinterpret_cast<uintptr_t>(s));
        }
      }
      ASSERT_EQ(nl_stream_ids.size(), 2u) << "Nonlinear_GK must create blocking G_stream and f_stream";
      const bool expect_nl_apar_stream = !FusedNL::supported(&pars, &grids) && pars.fapar > 0.;
      EXPECT_EQ(nl_nonblocking_streams, expect_nl_apar_stream ? 1u : 0u);
      (void)pre_nl_streams;

      auto* solver = new Solver_GK(&pars, &grids, &geo, &arena.cursor(ScratchPhase::rhs));
      auto* diagnostics = new Diagnostics_GK(&pars, &grids, &geo, linear, nonlinear,
                                             &arena.cursor(ScratchPhase::cfl_write));
      arena.seal();

      EXPECT_EQ(FusedNL::supported(&pars, &grids), tc.nxy == 32);
      ASSERT_TRUE(linear->rhs_capturable());
      ASSERT_TRUE(nonlinear->nlps_capturable());
      ASSERT_TRUE(nonlinear->cfl_capturable());
      ASSERT_TRUE(solver->field_solve_capturable());

      // Verify Nonlinear_GK::cfl_maxima_ is a persistent 2-float device allocation strictly outside ScratchArena.
      const CflMaxima cm_probe = nonlinear->reduce_cfl_maxima(&fields, 0);
      ASSERT_NE(cm_probe.vmax, nullptr);
      auto cm_it = g_rt.live_allocs.find(const_cast<float*>(cm_probe.vmax));
      ASSERT_NE(cm_it, g_rt.live_allocs.end());
      EXPECT_EQ(cm_it->second.space, MemSpace::Device);
      EXPECT_EQ(cm_it->second.bytes, 2u * sizeof(float));
      EXPECT_FALSE(ptr_in_range(cm_probe.vmax, 2u * sizeof(float), fixed_slab, fixed_slab_hi))
          << "cfl_maxima_ must remain off-slab";

      const std::map<void*, AllocRecord> pre_stepper_allocs = g_rt.live_allocs;
      RungeKutta3* rk3 = tc.use_rk3 ? new RungeKutta3(linear, nonlinear, solver, &pars, &grids, nullptr, nullptr, pars.dt) : nullptr;
      RungeKutta4* rk4 = !tc.use_rk3 ? new RungeKutta4(linear, nonlinear, solver, &pars, &grids, nullptr, nullptr, pars.dt) : nullptr;

      // Verify StepDt's device and pinned-host buffers are persistent allocations outside ScratchArena.
      size_t step_dt_pinned_doubles = 0;
      for (const auto& kv : g_rt.live_allocs) {
        if (pre_stepper_allocs.count(kv.first) == 0) {
          EXPECT_FALSE(ptr_in_range(kv.first, kv.second.bytes, fixed_slab, fixed_slab_hi))
              << "stepper / StepDt buffer must never overlap ScratchArena";
          if (kv.second.space == MemSpace::PinnedHost && kv.second.bytes == sizeof(double)) {
            ++step_dt_pinned_doubles;
          }
        }
      }
      EXPECT_EQ(step_dt_pinned_doubles, 1u) << "StepDt must allocate exactly one pinned double for host_dt()";

      const float* fixed_fxy = nonlinear->get_fXY();
      ASSERT_TRUE(ptr_in_range(fixed_fxy, sizeof(float), fixed_slab, fixed_slab + cfl_reserved));

      arena.poison_async(0);
      solver->fieldSolve(G_arr.data(), &fields);

      // Step 0: uncaptured adaptive step on stream 0; StepDt runs reduce_cfl_maxima on stream 0 (no host float D2H
      // readback from get_max_frequency) and copies dt (sizeof(double)) asynchronously to pinned host memory.
      double time = 0.0;
      arena.poison_async(0);
      diagnostics->loop(G_arr.data(), &fields, get_dt(rk3, rk4), 0, time);
      arena.poison_async(0);
      const size_t d2h_before_s0 = g_rt.d2h_copies.size();
      ASSERT_TRUE(advance_stepper(rk3, rk4, &time, G_arr.data(), &fields));
      EXPECT_EQ(get_captures(rk3, rk4), 0);
      EXPECT_EQ(get_dt(rk3, rk4), scripted_dts[0]);
      EXPECT_DOUBLE_EQ(time, scripted_dts[0]);
      ASSERT_EQ(g_rt.d2h_copies.size() - d2h_before_s0, 1u)
          << "StepDt adaptive step must issue only 1 async double D2H copy (never host get_max_frequency float copies)";
      EXPECT_EQ(g_rt.d2h_copies.back().bytes, sizeof(double));

      // Step 1: captured on StepGraph's private blocking stream s_cap (key dt == 0); verify in-graph edge chain:
      // reduce_cfl_maxima(f, s_cap) writes cfl_write on s_cap BEFORE fork_streams(s_cap) records caller_ready_ on
      // s_cap, which G_stream and f_stream wait on BEFORE f_stream's J0 memsets and nlps writes.
      arena.poison_async(0);
      diagnostics->loop(G_arr.data(), &fields, get_dt(rk3, rk4), 1, time);
      arena.poison_async(0);
      const size_t memset_log_before_cap = g_rt.memset_async_log.size();
      g_rt.tracked_slab_lo = fixed_slab;
      g_rt.tracked_slab_hi = fixed_slab_hi;
      g_rt.stream_ops.clear();
      g_rt.record_stream_ops = true;
      ASSERT_TRUE(advance_stepper(rk3, rk4, &time, G_arr.data(), &fields));
      g_rt.record_stream_ops = false;
      g_rt.tracked_slab_lo = nullptr;
      g_rt.tracked_slab_hi = nullptr;

      EXPECT_EQ(get_captures(rk3, rk4), 1);
      EXPECT_EQ(g_rt.begin_captures, 1u);
      EXPECT_EQ(g_rt.capture_stream_violations, 0u);
      EXPECT_EQ(get_dt(rk3, rk4), scripted_dts[1]);
      ASSERT_EQ(g_rt.graph_launches.size(), 1u);
      EXPECT_EQ(g_rt.graph_launches[0].second, 0u);

      const size_t captured_memsets = g_rt.memset_streams_in_capture.size();
      EXPECT_EQ(captured_memsets, tc.want_memset)
          << "adaptive captured step must match B6P2B + M2 want_memset = st*ns + st + st*ns*(fapar>0 ? 2 : 1)";
      EXPECT_EQ(g_rt.captured_memcpy_nodes, 1u) << "StepDt must record 1 D2H memcpy node in the graph";
      EXPECT_EQ(g_rt.captured_event_record_nodes, 1u)
          << "StepDt must record 1 cudaEventRecordExternal node in the graph";

      const size_t spec_j_bytes = sizeof(cuComplex) * element_count(grids.NakyNakxNz, grids.Nj);
      size_t captured_j0_zeros = 0;
      for (size_t idx = memset_log_before_cap; idx < g_rt.memset_async_log.size(); ++idx) {
        const MemsetAsyncRecord& r = g_rt.memset_async_log[idx];
        if (r.value == 0 && r.count == spec_j_bytes && r.stream != 0 &&
            ptr_in_range(r.ptr, r.count, fixed_slab, fixed_slab + arena.phase_bytes(ScratchPhase::nlps))) {
          ++captured_j0_zeros;
        }
      }
      EXPECT_EQ(captured_j0_zeros, tc.want_j0_zeros);

      // Verify captured graph ordering edges for cfl_write -> nlps inside Step 1's BeginCapture..EndCapture window.
      uintptr_t s_cap = 0;
      ssize_t last_cfl_slab_idx = -1;
      ssize_t first_fork_record_idx = -1;
      ssize_t first_nl_wait_idx = -1;
      ssize_t first_nl_work_idx = -1;
      for (size_t i = 0; i < g_rt.stream_ops.size(); ++i) {
        const StreamOp& op = g_rt.stream_ops[i];
        if (op.kind == StreamOpKind::BeginCapture) s_cap = op.stream;
        if (!op.in_capture) continue;
        if (op.stream == s_cap && op.kind == StreamOpKind::Work && op.touches_slab && first_fork_record_idx < 0) {
          last_cfl_slab_idx = static_cast<ssize_t>(i);
        }
        if (op.stream == s_cap && op.kind == StreamOpKind::EventRecord && first_fork_record_idx < 0) {
          first_fork_record_idx = static_cast<ssize_t>(i);
        }
        if (nl_stream_ids.count(op.stream) > 0 && op.kind == StreamOpKind::StreamWaitEvent && first_nl_wait_idx < 0) {
          first_nl_wait_idx = static_cast<ssize_t>(i);
        }
        if (nl_stream_ids.count(op.stream) > 0 && op.kind == StreamOpKind::Work && first_nl_work_idx < 0) {
          first_nl_work_idx = static_cast<ssize_t>(i);
        }
      }
      EXPECT_NE(s_cap, 0u);
      EXPECT_GE(last_cfl_slab_idx, 0) << "reduce_cfl_maxima must write cfl_write slab on s_cap before fork_streams";
      EXPECT_GT(first_fork_record_idx, last_cfl_slab_idx)
          << "fork_streams EventRecord(caller_ready_, s_cap) must follow reduce_cfl_maxima on s_cap";
      EXPECT_GT(first_nl_wait_idx, first_fork_record_idx)
          << "G_stream/f_stream StreamWaitEvent(caller_ready_) must follow EventRecord(caller_ready_, s_cap)";
      EXPECT_GT(first_nl_work_idx, first_nl_wait_idx)
          << "first G_stream/f_stream work (J0 memset) must follow StreamWaitEvent(caller_ready_)";

      // Steps 2 and 3: dt varies at each step, yet StepGraph replays the single captured graph (key dt == 0).
      for (int step = 2; step < 4; ++step) {
        arena.poison_async(0);
        diagnostics->loop(G_arr.data(), &fields, get_dt(rk3, rk4), step, time);
        arena.poison_async(0);
        ASSERT_TRUE(advance_stepper(rk3, rk4, &time, G_arr.data(), &fields));
        EXPECT_EQ(get_captures(rk3, rk4), 1);
        EXPECT_EQ(g_rt.begin_captures, 1u);
        EXPECT_EQ(get_dt(rk3, rk4), scripted_dts[static_cast<size_t>(step)]);
      }
      ASSERT_EQ(g_rt.graph_launches.size(), 3u);
      EXPECT_EQ(g_rt.graph_launches[1].first, g_rt.graph_launches[0].first);
      EXPECT_EQ(g_rt.graph_launches[2].first, g_rt.graph_launches[0].first);
      EXPECT_DOUBLE_EQ(time, scripted_dts[0] + scripted_dts[1] + scripted_dts[2] + scripted_dts[3]);

      arena.poison_async(0);
      diagnostics->loop(G_arr.data(), &fields, get_dt(rk3, rk4), 4, time);
      EXPECT_EQ(arena.slab(), fixed_slab);
      EXPECT_EQ(nonlinear->get_fXY(), fixed_fxy);

      delete rk3;
      delete rk4;
      delete diagnostics;
      delete linear;
      delete nonlinear;
      delete solver;
    }
    const RuntimeBaseline pooled_delta = diff_rt(inner_base, snapshot_rt());
    EXPECT_EQ(pooled_delta.live_graphs_count, 0u);
    EXPECT_EQ(pooled_delta.live_execs_count, 0u);
    expect_equal_teardown_delta(pooled_delta, unpooled_delta);
  }
#endif
}

TEST(M2ScratchArenaHost, WriteFreeEnergyGateOmitsTmpGFromReservationAndAllocation)
{
  auto measure_diag_cfl = [](bool write_free_energy, size_t* out_reserved_cfl, size_t* out_standalone_mallocs,
                             size_t* out_standalone_bytes) {
    const std::string body = make_host_deck(32, 32, 8, 2, 4, 2, /*nonlinear=*/false, /*collisions=*/false,
                                            /*boltz=*/false, /*fields=*/true, /*moms=*/true, /*fluxes=*/true,
                                            "", "", "", "", write_free_energy);
    DeckFile file(body);
    Parameters pars(0, 1, MPI_COMM_WORLD);
    pars.parallel_io = false;
    pars.get_nml_vars(file.name());
    ASSERT_EQ(pars.write_free_energy, write_free_energy);
    Grids grids(&pars);
    S_alpha_geo geo(&pars, &grids);
    MomentsG g0(&pars, &grids, 0);
    MomentsG g1(&pars, &grids, 1);
    MomentsG* G_arr[2] = {&g0, &g1};
    Fields fields(&pars, &grids, true);

    const RuntimeBaseline pooled_base = snapshot_rt();
    {
      ScratchArena arena(/*poison_override=*/true);
      Linear_GK::reserve_scratch(&pars, &grids, arena.cursor(ScratchPhase::rhs));
      Solver_GK::reserve_scratch(&pars, &grids, arena.cursor(ScratchPhase::rhs));
      Diagnostics_GK::reserve_scratch(&pars, &grids, arena.cursor(ScratchPhase::cfl_write));
      *out_reserved_cfl = arena.cursor(ScratchPhase::cfl_write).used();
      arena.allocate();

      auto* linear = new Linear_GK(&pars, &grids, &geo, &arena.cursor(ScratchPhase::rhs));
      auto* solver = new Solver_GK(&pars, &grids, &geo, &arena.cursor(ScratchPhase::rhs));
      auto* diag = new Diagnostics_GK(&pars, &grids, &geo, linear, nullptr, &arena.cursor(ScratchPhase::cfl_write));
      arena.seal();
      EXPECT_EQ(arena.phase_used_bytes(ScratchPhase::cfl_write), *out_reserved_cfl);

      solver->fieldSolve(G_arr, &fields);
      diag->loop(G_arr, &fields, 0.04, 0, 0.0);
      diag->loop(G_arr, &fields, 0.04, 1, 0.04);
      expect_nc_diag_var_present(file.out_nc_path(), "Phi2_t");
      expect_nc_diag_var_present(file.big_nc_path(), "Phi");
      if (write_free_energy) {
        expect_nc_diag_var_present(file.out_nc_path(), "Wg_st");
      } else {
        int ncid = -1, grp = -1, varid = -1;
        ASSERT_EQ(nc_open(file.out_nc_path().c_str(), NC_NOWRITE, &ncid), NC_NOERR);
        ASSERT_EQ(nc_inq_grp_ncid(ncid, "Diagnostics", &grp), NC_NOERR);
        EXPECT_NE(nc_inq_varid(grp, "Wg_st", &varid), NC_NOERR)
            << "Wg_st must not be defined when free_energy = false";
        EXPECT_EQ(nc_close(ncid), NC_NOERR);
      }

      delete diag;
      delete linear;
      delete solver;
    }
    const RuntimeBaseline pooled_delta = diff_rt(pooled_base, snapshot_rt());

    // Also verify standalone (scratch == nullptr) omits the tmpG cudaMalloc when free_energy = false, and matches
    // pooled teardown delta identically.
    DeckFile sa_file(body);
    Parameters sa_pars(0, 1, MPI_COMM_WORLD);
    sa_pars.parallel_io = false;
    sa_pars.get_nml_vars(sa_file.name());
    Grids sa_grids(&sa_pars);
    S_alpha_geo sa_geo(&sa_pars, &sa_grids);
    MomentsG sa_g0(&sa_pars, &sa_grids, 0);
    MomentsG sa_g1(&sa_pars, &sa_grids, 1);
    MomentsG* sa_G[2] = {&sa_g0, &sa_g1};
    Fields sa_fields(&sa_pars, &sa_grids, true);
    const RuntimeBaseline sa_base = snapshot_rt();
    {
      auto* sa_lin = new Linear_GK(&sa_pars, &sa_grids, &sa_geo, nullptr);
      auto* sa_sol = new Solver_GK(&sa_pars, &sa_grids, &sa_geo, nullptr);
      const size_t mallocs_before = g_rt.device_mallocs;
      const size_t bytes_before = g_rt.live_device_bytes;
      auto* sa_diag = new Diagnostics_GK(&sa_pars, &sa_grids, &sa_geo, sa_lin, nullptr, nullptr);
      *out_standalone_mallocs = g_rt.device_mallocs - mallocs_before;
      *out_standalone_bytes = g_rt.live_device_bytes - bytes_before;
      sa_sol->fieldSolve(sa_G, &sa_fields);
      sa_diag->loop(sa_G, &sa_fields, 0.04, 0, 0.0);
      sa_diag->loop(sa_G, &sa_fields, 0.04, 1, 0.04);
      delete sa_diag;
      delete sa_lin;
      delete sa_sol;
    }
    const RuntimeBaseline sa_delta = diff_rt(sa_base, snapshot_rt());
    expect_equal_teardown_delta(pooled_delta, sa_delta);
  };

  size_t cfl_with_fe = 0, cfl_no_fe = 0;
  size_t mallocs_with_fe = 0, mallocs_no_fe = 0;
  size_t bytes_with_fe = 0, bytes_no_fe = 0;
  measure_diag_cfl(true, &cfl_with_fe, &mallocs_with_fe, &bytes_with_fe);
  measure_diag_cfl(false, &cfl_no_fe, &mallocs_no_fe, &bytes_no_fe);

  // Nx=32, Ny=32 -> Nakx=21, Naky=11, Nz=8 -> NakyNakxNz = 1848; Nmoms = 2*4 = 8; Nspecies = 2 -> tmpf_elems = 3696.
  // tmpG = 4 * 1848 * 8 * 2 = 118272 B; tmpf = 4 * 3696 = 14784 B; tmpC = 8 * 3696 = 29568 B.
  const size_t expected_tmpg_bytes = sizeof(float) * 1848u * 8u * 2u;
  const size_t expected_no_fe_cfl = align_up_256(sizeof(float) * 1848u * 2u) +
                                    align_up_256(sizeof(cuComplex) * 1848u * 2u);
  EXPECT_EQ(cfl_no_fe, expected_no_fe_cfl);
  EXPECT_EQ(cfl_with_fe - cfl_no_fe, align_up_256(expected_tmpg_bytes));
  EXPECT_EQ(mallocs_with_fe, mallocs_no_fe + 1u)
      << "standalone Diagnostics_GK must omit tmpG cudaMalloc when write_free_energy = false";
  EXPECT_GE(bytes_with_fe - bytes_no_fe, expected_tmpg_bytes);
}

struct SlabOrderingStreams {
  std::set<uintptr_t> nl_streams;
  std::set<uintptr_t> rhs_class_streams;
  std::set<uintptr_t> nonblocking_streams;
  std::map<uintptr_t, unsigned int> flags_by_stream;
};

// Verifies M2's cross-phase stream-ordering contract over a recorded StreamOp trace:
//   (1) Every stream in nl_streams, rhs_class_streams, and any capture root s_cap has blocking flags (0), and no op on
//       any nonblocking_streams entry ever touches ScratchArena bytes (touches_slab == false).
//   (2) Outside stream capture (eager path + graph launch): legacy default stream 0 (Work, SyncLegacy, GraphLaunch)
//       implicitly synchronizes all blocking streams, clearing unfenced nl_streams and rhs_class_streams work; no
//       rhs_class_streams Work may execute while nl_streams has unfenced Work, and no nl_streams Work may execute while
//       rhs_class_streams has unfenced Work.
//   (3) Inside stream capture (BeginCapture(s_cap)..EndCapture(s_cap)):
//       - No op targets stream 0 or nonblocking_streams.
//       - Every s_cap Work executes with unjoined_side_streams empty, and invalidates prior fork events so later side
//         work must re-fork after the new s_cap node.
//       - Every side-stream Work in nl_streams or rhs_class_streams executes only after StreamWaitEvent on an event
//         recorded on s_cap since the latest s_cap Work, with the opposite phase's unjoined_side_streams empty, and
//         invalidates any earlier join event recorded on that side stream.
//       - EndCapture executes with unjoined_side_streams empty.
bool verify_slab_stream_ordering(const std::vector<StreamOp>& ops, const SlabOrderingStreams& cfg,
                                 std::string* err_reason)
{
  auto fail = [&](const std::string& msg) {
    if (err_reason) *err_reason = msg;
    return false;
  };
  auto is_blocking = [&](uintptr_t s) {
    auto it = cfg.flags_by_stream.find(s);
    return it != cfg.flags_by_stream.end() && (it->second & cudaStreamNonBlocking) == 0;
  };

  for (uintptr_t s : cfg.nl_streams) {
    if (!is_blocking(s)) return fail("nl_stream created with non-blocking flag");
  }
  for (uintptr_t s : cfg.rhs_class_streams) {
    if (!is_blocking(s)) return fail("rhs_class_stream created with non-blocking flag");
  }

  std::set<uintptr_t> eager_nl_unfenced;
  std::set<uintptr_t> eager_rhs_unfenced;

  bool capturing = false;
  uintptr_t s_cap = 0;
  std::set<uintptr_t> cap_fresh_fork_events;
  std::set<uintptr_t> cap_forked_side_streams;
  std::set<uintptr_t> cap_unjoined_side_streams;
  std::map<uintptr_t, uintptr_t> cap_join_event_producer;

  for (size_t idx = 0; idx < ops.size(); ++idx) {
    const StreamOp& op = ops[idx];
    if (cfg.nonblocking_streams.count(op.stream) > 0 && op.touches_slab) {
      return fail("non-blocking stream touched ScratchArena slab at op " + std::to_string(idx));
    }

    if (op.kind == StreamOpKind::BeginCapture) {
      if (capturing) return fail("nested BeginCapture at op " + std::to_string(idx));
      if (op.stream == 0 || !is_blocking(op.stream)) {
        return fail("capture stream s_cap is null or non-blocking at op " + std::to_string(idx));
      }
      capturing = true;
      s_cap = op.stream;
      cap_fresh_fork_events.clear();
      cap_forked_side_streams.clear();
      cap_unjoined_side_streams.clear();
      cap_join_event_producer.clear();
      continue;
    }

    if (op.kind == StreamOpKind::EndCapture) {
      if (!capturing || op.stream != s_cap) return fail("unmatched EndCapture at op " + std::to_string(idx));
      if (!cap_unjoined_side_streams.empty()) {
        return fail("EndCapture with unjoined side stream at op " + std::to_string(idx));
      }
      capturing = false;
      s_cap = 0;
      continue;
    }

    if (capturing) {
      if (op.stream == 0) return fail("legacy stream 0 used inside capture at op " + std::to_string(idx));
      if (cfg.nonblocking_streams.count(op.stream) > 0) {
        return fail("non-blocking stream used inside capture at op " + std::to_string(idx));
      }
      const bool is_nl = cfg.nl_streams.count(op.stream) > 0;
      const bool is_rhs = cfg.rhs_class_streams.count(op.stream) > 0;
      if (op.stream != s_cap && !is_nl && !is_rhs) {
        return fail("unclassified stream inside capture at op " + std::to_string(idx));
      }

      if (op.kind == StreamOpKind::EventRecord) {
        if (op.stream == s_cap) {
          if (!cap_unjoined_side_streams.empty()) {
            return fail("s_cap recorded fork event while side stream unjoined at op " + std::to_string(idx));
          }
          cap_fresh_fork_events.insert(op.event);
        } else {
          cap_join_event_producer[op.event] = op.stream;
        }
      } else if (op.kind == StreamOpKind::StreamWaitEvent) {
        if (op.stream == s_cap) {
          auto jit = cap_join_event_producer.find(op.event);
          if (jit == cap_join_event_producer.end()) {
            return fail("s_cap waited on non-join or invalidated event at op " + std::to_string(idx));
          }
          cap_unjoined_side_streams.erase(jit->second);
        } else if (cap_fresh_fork_events.count(op.event) > 0) {
          cap_forked_side_streams.insert(op.stream);
        }
      } else if (op.kind == StreamOpKind::Work) {
        if (op.stream == s_cap) {
          if (!cap_unjoined_side_streams.empty()) {
            return fail("s_cap executed Work while side stream unjoined at op " + std::to_string(idx));
          }
          cap_fresh_fork_events.clear();
          cap_forked_side_streams.clear();
        } else {
          if (cap_forked_side_streams.count(op.stream) == 0) {
            return fail("side stream executed Work without fresh fork from s_cap at op " + std::to_string(idx));
          }
          for (uintptr_t u : cap_unjoined_side_streams) {
            if ((is_nl && cfg.rhs_class_streams.count(u) > 0) || (is_rhs && cfg.nl_streams.count(u) > 0)) {
              return fail("captured nl_streams and rhs_class_streams overlapped at op " + std::to_string(idx));
            }
          }
          cap_unjoined_side_streams.insert(op.stream);
          for (auto it = cap_join_event_producer.begin(); it != cap_join_event_producer.end();) {
            if (it->second == op.stream) it = cap_join_event_producer.erase(it);
            else ++it;
          }
        }
      } else {
        return fail("unexpected op kind inside capture at op " + std::to_string(idx));
      }
      continue;
    }

    // Eager (outside stream capture):
    if (op.kind == StreamOpKind::SyncLegacy ||
        (op.stream == 0 && (op.kind == StreamOpKind::Work || op.kind == StreamOpKind::GraphLaunch ||
                            op.kind == StreamOpKind::StreamSync))) {
      eager_nl_unfenced.clear();
      eager_rhs_unfenced.clear();
    } else if (op.kind == StreamOpKind::StreamSync) {
      eager_nl_unfenced.erase(op.stream);
      eager_rhs_unfenced.erase(op.stream);
    } else if (op.kind == StreamOpKind::Work) {
      if (cfg.nl_streams.count(op.stream) > 0) {
        if (!eager_rhs_unfenced.empty()) {
          return fail("eager nl_stream Work without legacy-stream fence after rhs_class_stream at op " +
                      std::to_string(idx));
        }
        eager_nl_unfenced.insert(op.stream);
      } else if (cfg.rhs_class_streams.count(op.stream) > 0) {
        if (!eager_nl_unfenced.empty()) {
          return fail("eager rhs_class_stream Work without legacy-stream fence after nl_stream at op " +
                      std::to_string(idx));
        }
        eager_rhs_unfenced.insert(op.stream);
      }
    }
  }

  if (capturing) return fail("unterminated BeginCapture at end of trace");
  return true;
}

TEST(M2ScratchArenaHost, StreamOrderingSequenceEagerAndCapturedPhasesNeverOverlap)
{
  // Part A: Self-test verify_slab_stream_ordering against 6 synthetic ordering violations so the checker cannot pass
  // tautologically.
  {
    SlabOrderingStreams base_cfg;
    base_cfg.nl_streams = {0x100, 0x108};
    base_cfg.rhs_class_streams = {0x200};
    base_cfg.nonblocking_streams = {0x300};
    base_cfg.flags_by_stream = {
        {0x100, 0u}, {0x108, 0u}, {0x200, 0u}, {0x300, cudaStreamNonBlocking}, {0x400, 0u}};

    std::string reason;
    const std::vector<StreamOp> valid_trace = {
        {StreamOpKind::Work, 0x100, 0, true, false, "nl"},
        {StreamOpKind::Work, 0, 0, false, false, "set_zero"},
        {StreamOpKind::Work, 0x200, 0, true, false, "rhs_class"},
        {StreamOpKind::SyncLegacy, 0, 0, false, false, "sync"},
        {StreamOpKind::BeginCapture, 0x400, 0, false, true, "begin"},
        {StreamOpKind::Work, 0x400, 0, true, true, "cfl"},
        {StreamOpKind::EventRecord, 0x400, 0x900, false, true, "fork_ev"},
        {StreamOpKind::StreamWaitEvent, 0x100, 0x900, false, true, "wait_nl"},
        {StreamOpKind::Work, 0x100, 0, true, true, "nl_cap"},
        {StreamOpKind::EventRecord, 0x100, 0x908, false, true, "join_ev"},
        {StreamOpKind::StreamWaitEvent, 0x400, 0x908, false, true, "wait_cap"},
        {StreamOpKind::Work, 0x400, 0, false, true, "set_zero_cap"},
        {StreamOpKind::EndCapture, 0x400, 0, false, true, "end"},
    };
    ASSERT_TRUE(verify_slab_stream_ordering(valid_trace, base_cfg, &reason)) << reason;

    // Violation 1: non-blocking flag on G_stream / stream[c].
    SlabOrderingStreams bad_flag_cfg = base_cfg;
    bad_flag_cfg.flags_by_stream[0x100] = cudaStreamNonBlocking;
    EXPECT_FALSE(verify_slab_stream_ordering(valid_trace, bad_flag_cfg, &reason));

    // Violation 2: eager nl_stream -> rhs_class_stream with no legacy-stream-0 fence in between.
    EXPECT_FALSE(verify_slab_stream_ordering(
        {{StreamOpKind::Work, 0x100, 0, true, false, "nl"},
         {StreamOpKind::Work, 0x200, 0, true, false, "rhs_class"}},
        base_cfg, &reason));

    // Violation 3: eager rhs_class_stream -> nl_stream with no legacy-stream-0 fence in between.
    EXPECT_FALSE(verify_slab_stream_ordering(
        {{StreamOpKind::Work, 0x200, 0, true, false, "rhs_class"},
         {StreamOpKind::Work, 0x100, 0, true, false, "nl"}},
        base_cfg, &reason));

    // Violation 4: non-blocking syncStream touching ScratchArena bytes.
    EXPECT_FALSE(verify_slab_stream_ordering(
        {{StreamOpKind::Work, 0x300, 0, true, false, "sync_on_slab"}}, base_cfg, &reason));

    // Violation 5: captured side-stream op without fresh fork after s_cap cfl Work.
    EXPECT_FALSE(verify_slab_stream_ordering(
        {{StreamOpKind::BeginCapture, 0x400, 0, false, true, "begin"},
         {StreamOpKind::EventRecord, 0x400, 0x900, false, true, "stale_fork"},
         {StreamOpKind::StreamWaitEvent, 0x100, 0x900, false, true, "wait_stale"},
         {StreamOpKind::Work, 0x400, 0, true, true, "cfl_after_fork"},
         {StreamOpKind::Work, 0x100, 0, true, true, "nl_concurrent_with_cfl"},
         {StreamOpKind::EventRecord, 0x100, 0x908, false, true, "join"},
         {StreamOpKind::StreamWaitEvent, 0x400, 0x908, false, true, "wait_join"},
         {StreamOpKind::EndCapture, 0x400, 0, false, true, "end"}},
        base_cfg, &reason));

    // Violation 6: captured s_cap Work before side stream joined (or premature join event before last side Work).
    EXPECT_FALSE(verify_slab_stream_ordering(
        {{StreamOpKind::BeginCapture, 0x400, 0, false, true, "begin"},
         {StreamOpKind::EventRecord, 0x400, 0x900, false, true, "fork"},
         {StreamOpKind::StreamWaitEvent, 0x100, 0x900, false, true, "wait_fork"},
         {StreamOpKind::EventRecord, 0x100, 0x908, false, true, "premature_join"},
         {StreamOpKind::Work, 0x100, 0, true, true, "nl_after_join_record"},
         {StreamOpKind::StreamWaitEvent, 0x400, 0x908, false, true, "wait_premature"},
         {StreamOpKind::Work, 0x400, 0, false, true, "s_cap_concurrent"},
         {StreamOpKind::EndCapture, 0x400, 0, false, true, "end"}},
        base_cfg, &reason));
  }

  // Part B: Verify production GX traces across all five steppers (SSPx2, SSPx3, Ketcheson10, RungeKutta3, RungeKutta4)
  // in both fixed-dt and adaptive-dt modes, collisional and collisionless (where conservation_terms is absent, leaving
  // GRhs->set_zero() and h_gather_linked/streaming_rhs_linked on legacy stream 0 as the eager fences between nlps and
  // rhs), interleaved with Diagnostics_GK::loop, plus 2-rank Hermite-split syncStream.
  struct RunCase {
    const char* label;
    const char* scheme;
    bool fixed_dt;
    int nxy;
    bool hermite_split;
    bool collisions;
  };
  const RunCase run_cases[] = {
      {"sspx2_adaptive_fused", "sspx2", false, 32, false, true},
      {"sspx2_collisionless_fused", "sspx2", false, 32, false, false},
      {"sspx2_fixed_fallback", "sspx2", true, 16, false, true},
      {"sspx3_adaptive_fused", "sspx3", false, 32, false, true},
      {"sspx3_collisionless_fused", "sspx3", false, 32, false, false},
      {"sspx3_fixed_hermite_split", "sspx3", true, 32, true, true},
      {"k10_adaptive_fused", "k10", false, 32, false, true},
      {"rk3_fixed_fused", "rk3", true, 32, false, true},
      {"rk3_adaptive_fused", "rk3", false, 32, false, true},
      {"rk3_collisionless_adaptive", "rk3", false, 32, false, false},
      {"rk4_fixed_fallback", "rk4", true, 16, false, true},
      {"rk4_adaptive_fused", "rk4", false, 32, false, true},
  };

  for (const RunCase& rc : run_cases) {
    SCOPED_TRACE(rc.label);
    const std::string time_extra = std::string(" fixed_dt = ") + (rc.fixed_dt ? "true" : "false") +
                                   "\n cfl = 0.8\n dt_min = 1.0e-6\n dt_max = 0.1\n scheme = \"" + rc.scheme + "\"\n";
    const int nsp = rc.hermite_split ? 1 : 2;
    const std::string phys_extra = rc.hermite_split ? " beta = 0.01\n fapar = 1.0\n fbpar = 1.0\n" : "";
    const std::string body = make_host_deck(rc.nxy, rc.nxy, 8, 2, 8, nsp, /*nonlinear=*/true, rc.collisions,
                                            /*boltz=*/false, /*fields=*/true, /*moms=*/true, /*fluxes=*/true,
                                            "", phys_extra, " hypercollisions = true\n hyper = true\n", time_extra);
    DeckFile file(body);
    Parameters pars(0, rc.hermite_split ? 2 : 1, MPI_COMM_WORLD);
    pars.parallel_io = false;
    pars.get_nml_vars(file.name());
    if (rc.hermite_split) {
      pars.use_NCCL = true;
    }
    Grids grids(&pars);
    if (rc.hermite_split) {
      ASSERT_EQ(grids.nprocs_m, 2);
      ASSERT_EQ(grids.m_ghost, 2);
    }
    S_alpha_geo geo(&pars, &grids);
    std::vector<std::unique_ptr<MomentsG>> g_owned;
    std::vector<MomentsG*> G_vec;
    for (int is = 0; is < grids.Nspecies; ++is) {
      g_owned.push_back(std::make_unique<MomentsG>(&pars, &grids, is));
      G_vec.push_back(g_owned.back().get());
    }
    MomentsG** G_arr = G_vec.data();
    Fields fields(&pars, &grids, true);

    RuntimeBaseline unpooled_delta{};
    {
      DeckFile ref_file(body);
      Parameters ref_pars(0, rc.hermite_split ? 2 : 1, MPI_COMM_WORLD);
      ref_pars.parallel_io = false;
      ref_pars.get_nml_vars(ref_file.name());
      if (rc.hermite_split) ref_pars.use_NCCL = true;
      Grids ref_grids(&ref_pars);
      S_alpha_geo ref_geo(&ref_pars, &ref_grids);
      std::vector<std::unique_ptr<MomentsG>> ref_g;
      std::vector<MomentsG*> ref_G_vec;
      for (int is = 0; is < ref_grids.Nspecies; ++is) {
        ref_g.push_back(std::make_unique<MomentsG>(&ref_pars, &ref_grids, is));
        ref_G_vec.push_back(ref_g.back().get());
      }
      Fields ref_fields(&ref_pars, &ref_grids, true);
      const RuntimeBaseline ref_base = snapshot_rt();
      {
        g_rt.device_dts = {0.010, 0.012, 0.011};
        g_rt.device_dt_next = 0;
        auto* rlin = new Linear_GK(&ref_pars, &ref_grids, &ref_geo, nullptr);
        auto* rnl = new Nonlinear_GK(&ref_pars, &ref_grids, &ref_geo, nullptr);
        auto* rsol = new Solver_GK(&ref_pars, &ref_grids, &ref_geo, nullptr);
        auto* rdiag = new Diagnostics_GK(&ref_pars, &ref_grids, &ref_geo, rlin, rnl, nullptr);
        Timestepper* rstep = nullptr;
        const std::string sch(rc.scheme);
        if (sch == "sspx2") rstep = new SSPx2(rlin, rnl, rsol, &ref_pars, &ref_grids, nullptr, nullptr, ref_pars.dt);
        else if (sch == "sspx3") rstep = new SSPx3(rlin, rnl, rsol, &ref_pars, &ref_grids, nullptr, nullptr, ref_pars.dt);
        else if (sch == "k10") rstep = new Ketcheson10(rlin, rnl, rsol, &ref_pars, &ref_grids, nullptr, nullptr, ref_pars.dt);
        else if (sch == "rk3") rstep = new RungeKutta3(rlin, rnl, rsol, &ref_pars, &ref_grids, nullptr, nullptr, ref_pars.dt);
        else rstep = new RungeKutta4(rlin, rnl, rsol, &ref_pars, &ref_grids, nullptr, nullptr, ref_pars.dt);
        rsol->fieldSolve(ref_G_vec.data(), &ref_fields);
        double rt = 0.0;
        for (int step = 0; step < 3; ++step) {
          rdiag->loop(ref_G_vec.data(), &ref_fields, rstep->get_dt(), step, rt);
          ASSERT_TRUE(rstep->advance(&rt, ref_G_vec.data(), &ref_fields));
        }
        rdiag->loop(ref_G_vec.data(), &ref_fields, rstep->get_dt(), 3, rt);
        delete rstep;
        delete rdiag;
        delete rlin;
        delete rnl;
        delete rsol;
      }
      unpooled_delta = diff_rt(ref_base, snapshot_rt());
    }

    const RuntimeBaseline base = snapshot_rt();
    {
      g_rt.device_dts = {0.010, 0.012, 0.011};
      g_rt.device_dt_next = 0;

      ScratchArena arena(/*poison_override=*/true);
      Linear_GK::reserve_scratch(&pars, &grids, arena.cursor(ScratchPhase::rhs));
      Nonlinear_GK::reserve_scratch(&pars, &grids, &arena);
      Solver_GK::reserve_scratch(&pars, &grids, arena.cursor(ScratchPhase::rhs));
      Diagnostics_GK::reserve_scratch(&pars, &grids, arena.cursor(ScratchPhase::cfl_write));
      arena.allocate();

      const std::set<cudaStream_t> pre_lin = g_rt.live_streams;
      auto* linear = new Linear_GK(&pars, &grids, &geo, &arena.cursor(ScratchPhase::rhs));
      const std::set<cudaStream_t> post_lin = g_rt.live_streams;
      auto* nonlinear = new Nonlinear_GK(&pars, &grids, &geo, &arena);
      const std::set<cudaStream_t> post_nl = g_rt.live_streams;
      auto* solver = new Solver_GK(&pars, &grids, &geo, &arena.cursor(ScratchPhase::rhs));
      auto* diagnostics = new Diagnostics_GK(&pars, &grids, &geo, linear, nonlinear,
                                             &arena.cursor(ScratchPhase::cfl_write));
      arena.seal();

      Timestepper* stepper = nullptr;
      const std::string sch(rc.scheme);
      if (sch == "sspx2") stepper = new SSPx2(linear, nonlinear, solver, &pars, &grids, nullptr, nullptr, pars.dt);
      else if (sch == "sspx3") stepper = new SSPx3(linear, nonlinear, solver, &pars, &grids, nullptr, nullptr, pars.dt);
      else if (sch == "k10") stepper = new Ketcheson10(linear, nonlinear, solver, &pars, &grids, nullptr, nullptr, pars.dt);
      else if (sch == "rk3") stepper = new RungeKutta3(linear, nonlinear, solver, &pars, &grids, nullptr, nullptr, pars.dt);
      else stepper = new RungeKutta4(linear, nonlinear, solver, &pars, &grids, nullptr, nullptr, pars.dt);

      SlabOrderingStreams cfg;
      for (cudaStream_t s : post_lin) {
        if (pre_lin.count(s) == 0) cfg.rhs_class_streams.insert(reinterpret_cast<uintptr_t>(s));
      }
      size_t nl_nonblocking_streams = 0;
      for (cudaStream_t s : post_nl) {
        if (post_lin.count(s) == 0) {
          if ((g_rt.stream_flags[s] & cudaStreamNonBlocking) != 0) ++nl_nonblocking_streams;
          else cfg.nl_streams.insert(reinterpret_cast<uintptr_t>(s));
        }
      }
      ASSERT_FALSE(cfg.rhs_class_streams.empty()) << "GradParallelLinked must create >= 1 class stream";
      ASSERT_EQ(cfg.nl_streams.size(), 2u) << "Nonlinear_GK must create blocking G_stream and f_stream";
      const bool expect_nl_apar_stream = !FusedNL::supported(&pars, &grids) && pars.fapar > 0.;
      EXPECT_EQ(nl_nonblocking_streams, expect_nl_apar_stream ? 1u : 0u);

      solver->fieldSolve(G_arr, &fields);

      g_rt.tracked_slab_lo = arena.slab();
      g_rt.tracked_slab_hi = arena.slab() + arena.slab_bytes();
      g_rt.stream_ops.clear();
      g_rt.record_stream_ops = true;

      double time = 0.0;
      for (int step = 0; step < 3; ++step) {
        arena.poison_async(0);
        diagnostics->loop(G_arr, &fields, stepper->get_dt(), step, time);
        arena.poison_async(0);
        ASSERT_TRUE(stepper->advance(&time, G_arr, &fields));
      }
      arena.poison_async(0);
      diagnostics->loop(G_arr, &fields, stepper->get_dt(), 3, time);

      g_rt.record_stream_ops = false;
      g_rt.tracked_slab_lo = nullptr;
      g_rt.tracked_slab_hi = nullptr;

      for (const auto& kv : g_rt.stream_flags) {
        const uintptr_t sid = reinterpret_cast<uintptr_t>(kv.first);
        cfg.flags_by_stream[sid] = kv.second;
        if ((kv.second & cudaStreamNonBlocking) != 0) cfg.nonblocking_streams.insert(sid);
      }
      ASSERT_FALSE(cfg.nonblocking_streams.empty()) << "MomentsG must create non-blocking syncStream";

      std::string err_reason;
      EXPECT_TRUE(verify_slab_stream_ordering(g_rt.stream_ops, cfg, &err_reason))
          << rc.label << ": " << err_reason;

      delete stepper;
      delete diagnostics;
      delete linear;
      delete nonlinear;
      delete solver;
    }
    const RuntimeBaseline pooled_delta = diff_rt(base, snapshot_rt());
    EXPECT_EQ(pooled_delta.live_graphs_count, 0u);
    EXPECT_EQ(pooled_delta.live_execs_count, 0u);
    expect_equal_teardown_delta(pooled_delta, unpooled_delta);
  }
}

bool verify_seal_underconsumption_aborts()
{
  int pipefd[2] = {-1, -1};
  if (pipe(pipefd) != 0) return false;
  const pid_t pid = fork();
  if (pid < 0) {
    close(pipefd[0]);
    close(pipefd[1]);
    return false;
  }
  if (pid == 0) {
    close(pipefd[0]);
    dup2(pipefd[1], STDERR_FILENO);
    close(pipefd[1]);
    ScratchArena arena(false);
    arena.cursor(ScratchPhase::rhs).reserve<cuComplex>(64);
    arena.allocate();
    (void)arena.cursor(ScratchPhase::rhs).alloc<cuComplex>(1); // 256 B < 512 B reserved
    arena.seal();
    _exit(0);
  }
  close(pipefd[1]);
  std::string err_out;
  char buf[256];
  ssize_t n = 0;
  while ((n = read(pipefd[0], buf, sizeof(buf))) > 0) {
    err_out.append(buf, static_cast<size_t>(n));
  }
  close(pipefd[0]);
  int status = 0;
  if (waitpid(pid, &status, 0) != pid) return false;
  return WIFSIGNALED(status) && WTERMSIG(status) == SIGABRT &&
         err_out.find("ScratchArena fatal invariant violation: phase 1 Pass-2 used (256 B) != reserved (512 B)") !=
             std::string::npos;
}

bool verify_alloc_scratch_or_device_overflow_aborts()
{
  int pipefd[2] = {-1, -1};
  if (pipe(pipefd) != 0) return false;
  const pid_t pid = fork();
  if (pid < 0) {
    close(pipefd[0]);
    close(pipefd[1]);
    return false;
  }
  if (pid == 0) {
    close(pipefd[0]);
    dup2(pipefd[1], STDERR_FILENO);
    close(pipefd[1]);
    (void)alloc_scratch_or_device<cuComplex>(nullptr, std::numeric_limits<std::size_t>::max() / sizeof(cuComplex) + 1);
    _exit(0);
  }
  close(pipefd[1]);
  std::string err_out;
  char buf[256];
  ssize_t n = 0;
  while ((n = read(pipefd[0], buf, sizeof(buf))) > 0) {
    err_out.append(buf, static_cast<size_t>(n));
  }
  close(pipefd[0]);
  int status = 0;
  if (waitpid(pid, &status, 0) != pid) return false;
  return WIFSIGNALED(status) && WTERMSIG(status) == SIGABRT &&
         err_out.find("ScratchArena fatal invariant violation: alloc_scratch_or_device count * sizeof(T) overflow") !=
             std::string::npos;
}

}  // namespace

int main(int argc, char* argv[])
{
  ::testing::InitGoogleTest(&argc, argv);
  if (!verify_seal_underconsumption_aborts()) {
    std::fprintf(stderr, "FAIL: ScratchArena::seal() did not abort loudly on Pass-2 under-consumption\n");
    return 1;
  }
  if (!verify_alloc_scratch_or_device_overflow_aborts()) {
    std::fprintf(stderr, "FAIL: alloc_scratch_or_device() did not abort loudly on count * sizeof(T) overflow\n");
    return 1;
  }
  MPI_Init(&argc, &argv);
  gx_init_file_io();
  const int status = RUN_ALL_TESTS();
  MPI_Finalize();
  return status;
}
#endif
