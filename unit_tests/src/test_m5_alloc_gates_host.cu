// Host-runnable allocation, deallocation, stream-sync, and lazy-handle contract tests for perf item M5:
//   1. LaguerreTransform creates zero cuBLAS handles at construction (including inside Grids::init_ks_and_coords),
//      synchronizes default stream 0 AFTER uploading all 3 pageable tables (toGrid, toSpectral, roots) so non-blocking
//      streams observe completed writes, creates and binds one cuBLAS handle on first transformToGrid/transformToSpectral
//      call, and frees all three device tables plus the handle with zero leaks.
//   2. Fields allocates only (phi, apar, bpar) on GK and snapshot Fields (allocate_apar_ext = false, including real
//      Diagnostics_GK and Diagnostics_KREHM construction), while preserving exact base std::rand() consumption on
//      non-restart random_gaussian runs so Diagnostics_*::fields_old leaves Forcing::stir's RNG stream unchanged;
//      allocates and frees apar_ext on KREHM/equilibrium primary Fields; allocates/frees temporary apar_ext_realspace
//      inside accumulate_realspace_apar_ext iff one of the four real-space equilibria runs with restart == false across
//      both use_fft_callbacks in {false, true} (validating device-resident finite nonzero R2C input); and zero-initializes
//      apar_ext_h via calloc even over dirty recycled host heap chunks before random_gaussian upload.
//   3. Solver_GK allocates nbar_tmp iff nprocs > 1 with NCCL, latches nbar_pinned_ = !use_NCCL at construction,
//      zeroes nbar asynchronously via cudaMemsetAsync in fieldSolve() without a per-stage host wait on single-rank
//      runs, uses latched nbar_pinned_ in fieldSolve() and ~Solver_GK(), and frees both nbar and nbar_tmp with the
//      matching deallocator (cudaFree vs cudaFreeHost) with zero leaks or space mismatches even if pars.use_NCCL is
//      mutated. On two ranks fieldSolve() waits on the host only on the MPI path, for stream 0's writes of the pinned
//      nbar before the host MPI_Allreduce sums it in place (FS-27);
//      neither it nor Solver_KREHM::fieldSolve() (on either use_NCCL path) waits on the host after an NCCL collective.
//   4. MomentsG::sync() on a Hermite split orders the ghost exchange after all earlier work on stream 0 and the
//      blocking streams, as a time step reaches it: over MPI (use_NCCL = false; KREHM, and GK) the host waits for that
//      work before every host MPI_Send and MPI_Recv of G's device memory, which is the only ordering of a write of G
//      that no field-solve wait drains (GK with no_fields, K10's copyFrom, NL_apar's R2C on the blocking G_stream);
//      over NCCL the exchange is enqueued on a stream that waits on an event recorded on stream 0 after that work, with
//      no host wait. Without a Hermite split, sync() over MPI waits for nothing.
//
// Interposes cudart/HIP runtime, cuBLAS/hipBLAS, cuFFT/hipFFT, NCCL/RCCL, and MPI point-to-point
// and MPI_Allreduce entry points so real production Parameters, Grids, S_alpha_geo, LaguerreTransform, GradPerp,
// Fields, MomentsG, Solver_GK, Solver_KREHM, Diagnostics_GK, and Diagnostics_KREHM lifetimes execute on CPU with
// CUDA_VISIBLE_DEVICES="".
// One process stands for rank 0 of two: MPI_Send and MPI_Recv are recorded and not forwarded (there is no peer);
// MPI_Allreduce is recorded and forwarded to PMPI_Allreduce over the one real rank.
#include <unistd.h>
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <cerrno>
#include <filesystem>
#include <fstream>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <system_error>
#include <vector>
#include "gtest/gtest.h"
#include "mpi.h"
#include "parameters.h"
#include "grids.h"
#include "geometry.h"
#include "fields.h"
#include "moments.h"
#include "solver.h"
#include "../../include/diagnostics.h"
#include "ncdf.h"
#include "reductions.h"
#include "laguerre_transform.h"
#include "grad_perp.h"
#include "element_count.h"
#include "compact_modes.h"

#if !defined(__CUDA_ARCH__) && !defined(__HIP_DEVICE_COMPILE__)
namespace {

enum class MemSpace { Device, PinnedHost };

struct AllocRecord {
  size_t bytes = 0;
  MemSpace space = MemSpace::Device;
};

struct RuntimeTracker {
  size_t device_mallocs = 0;
  size_t pinned_mallocs = 0;
  size_t device_bytes_allocated = 0;
  size_t pinned_bytes_allocated = 0;
  size_t peak_device_bytes = 0;
  size_t live_device_bytes = 0;
  size_t space_mismatch_frees = 0;
  size_t unknown_frees = 0;
  size_t invalid_stream_destroys = 0;
  size_t invalid_event_destroys = 0;
  size_t invalid_blas_destroys = 0;
  size_t memset_async_calls = 0;
  size_t memset_async_space_errors = 0;
  size_t memcpy_space_errors = 0;
  size_t stream0_syncs = 0;
  size_t nondefault_stream_syncs = 0;
  size_t device_syncs = 0;
  size_t h2d_copies = 0;
  size_t h2d_copies_at_last_stream0_sync = 0;
  size_t r2c_execs = 0;
  size_t r2c_valid_nonzero_inputs = 0;
  size_t r2c_invalid_calls = 0;
  size_t nccl_allreduce_calls = 0;
  size_t nccl_broadcast_calls = 0;
  size_t nccl_space_errors = 0;
  // The ordering oracle (item 4). ordered_work numbers each piece of device work that a record on the legacy stream 0
  // covers: work on stream 0 and on the blocking streams (created without cudaStreamNonBlocking, as G_stream and
  // f_stream), whose earlier work every stream-0 action first waits for. Every stub that enqueues device work counts it
  // on its stream: kernel launches, every cudaMemcpy*/cudaMemset* (the synchronous ones too, never credited as a wait),
  // cuFFT executions (on the plan's stream), cuBLAS gemm (on the handle's stream) and NCCL
  // collectives. ordered_waited is the latest of it the host has waited for: all of it at cudaDeviceSynchronize, up to
  // the latest stream-0 work at cudaStreamSynchronize(0), and what the record covered at cudaEventSynchronize of an
  // event recorded on stream 0. A stream made to wait on such an event (cudaStreamWaitEvent) is ordered after the same
  // work. A record on any other stream covers nothing here.
  size_t ordered_work = 0;
  size_t ordered_work_at_stream0 = 0;  // ordered_work as of the latest stream-0 work
  size_t ordered_waited = 0;
  std::set<cudaStream_t> blocking_streams;
  std::map<cudaEvent_t, size_t> event_ordered_work;          // ordered work an event's last record covers (0: none)
  std::map<cudaStream_t, size_t> stream_after_ordered_work;  // ordered work a stream has been made to wait for
  std::map<cufftHandle, cudaStream_t> fft_plan_streams;      // cufftSetStream's stream per plan (absent: stream 0)
  std::map<cublasHandle_t, cudaStream_t> blas_handle_streams;  // cublasSetStream's stream per handle (absent: 0)
  size_t guarded_write = 0;  // ordered_work just after a write of G that a test guards (0: none)
  size_t event_syncs = 0;
  size_t mpi_sends = 0;
  size_t mpi_recvs = 0;
  size_t mpi_p2p_before_host_wait = 0;  // MPI_Send/MPI_Recv issued while ordered work was not yet waited for
  size_t mpi_p2p_before_guarded_write_waited = 0;  // MPI_Send/MPI_Recv issued before the guarded write was waited for
  size_t mpi_allreduces = 0;
  size_t mpi_allreduces_before_host_wait = 0;
  size_t nccl_group_starts = 0;
  size_t nccl_group_ends = 0;
  size_t nccl_p2p_calls = 0;
  size_t nccl_p2p_on_stream0 = 0;
  size_t nccl_p2p_unordered = 0;  // ncclSend/ncclRecv on a stream not ordered after all ordered work
  std::map<void*, AllocRecord> live_allocs;
  std::set<cudaStream_t> live_streams;
  std::set<cudaEvent_t> live_events;
  std::set<ncclComm_t> live_comms;
  std::set<cublasHandle_t> live_blas_handles;
  std::vector<cublasHandle_t> blas_created, blas_destroyed;
  std::vector<cublasHandle_t> blas_stream_handles, blas_sgemm_handles;
  std::vector<cudaStream_t> blas_streams_set;
  std::set<cufftHandle> live_fft_plans;
  uintptr_t next_handle = 0x20000;
#if defined(__HIPCC__)
  uintptr_t next_fft_plan = 100;  // hipfftHandle is a pointer type on AMD
#else
  cufftHandle next_fft_plan = 100;
#endif
};

RuntimeTracker g_rt;

struct RuntimeBaseline {
  size_t device_mallocs;
  size_t pinned_mallocs;
  size_t device_bytes_allocated;
  size_t pinned_bytes_allocated;
  size_t live_device_bytes;
  size_t live_allocs_count;
  size_t live_streams_count;
  size_t live_events_count;
  size_t live_comms_count;
  size_t live_fft_plans_count;
  size_t live_blas_handles_count;
  size_t blas_created_count;
  size_t blas_destroyed_count;
  size_t h2d_copies;
  size_t stream0_syncs;
  size_t r2c_execs;
  size_t r2c_valid_nonzero_inputs;
  size_t nccl_allreduce_calls;
  size_t nccl_broadcast_calls;
};

RuntimeBaseline snapshot_rt() {
  g_rt.peak_device_bytes = g_rt.live_device_bytes;
  return RuntimeBaseline{
      g_rt.device_mallocs,
      g_rt.pinned_mallocs,
      g_rt.device_bytes_allocated,
      g_rt.pinned_bytes_allocated,
      g_rt.live_device_bytes,
      g_rt.live_allocs.size(),
      g_rt.live_streams.size(),
      g_rt.live_events.size(),
      g_rt.live_comms.size(),
      g_rt.live_fft_plans.size(),
      g_rt.live_blas_handles.size(),
      g_rt.blas_created.size(),
      g_rt.blas_destroyed.size(),
      g_rt.h2d_copies,
      g_rt.stream0_syncs,
      g_rt.r2c_execs,
      g_rt.r2c_valid_nonzero_inputs,
      g_rt.nccl_allreduce_calls,
      g_rt.nccl_broadcast_calls,
  };
}

void* record_alloc(size_t size, MemSpace space) {
  void* p = std::calloc(1, size > 0 ? size : 1);
  if (!p) return nullptr;
  g_rt.live_allocs[p] = AllocRecord{size, space};
  if (space == MemSpace::Device) {
    g_rt.device_mallocs++;
    g_rt.device_bytes_allocated += size;
    g_rt.live_device_bytes += size;
    g_rt.peak_device_bytes = std::max(g_rt.peak_device_bytes, g_rt.live_device_bytes);
  } else {
    g_rt.pinned_mallocs++;
    g_rt.pinned_bytes_allocated += size;
  }
  return p;
}

bool record_free(void* ptr, MemSpace expected_space) {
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
  }
  g_rt.live_allocs.erase(it);
  std::free(ptr);
  return true;
}

// The live allocation that holds ptr, which may point inside it (MomentsG::G() points past the ghost planes).
const AllocRecord* allocation_holding(const void* ptr) {
  auto it = g_rt.live_allocs.upper_bound(const_cast<void*>(ptr));
  if (it == g_rt.live_allocs.begin()) return nullptr;
  --it;
  const uintptr_t offset = reinterpret_cast<uintptr_t>(ptr) - reinterpret_cast<uintptr_t>(it->first);
  return offset < it->second.bytes ? &it->second : nullptr;
}

bool validate_r2c_call(const void* idata, const void* odata) {
  g_rt.r2c_execs++;
  auto it_in = g_rt.live_allocs.find(const_cast<void*>(idata));
  const AllocRecord* out = allocation_holding(odata);
  if (it_in == g_rt.live_allocs.end() || it_in->second.space != MemSpace::Device || it_in->second.bytes == 0 ||
      (it_in->second.bytes % sizeof(float)) != 0 ||
      out == nullptr || out->space != MemSpace::Device) {
    g_rt.r2c_invalid_calls++;
    return false;
  }
  const size_t n = it_in->second.bytes / sizeof(float);
  const float* vals = static_cast<const float*>(idata);
  bool any_nonzero = false;
  for (size_t i = 0; i < n; i++) {
    if (!std::isfinite(vals[i])) {
      g_rt.r2c_invalid_calls++;
      return false;
    }
    if (vals[i] != 0.0f) any_nonzero = true;
  }
  if (!any_nonzero) {
    g_rt.r2c_invalid_calls++;
    return false;
  }
  g_rt.r2c_valid_nonzero_inputs++;
  return true;
}

bool check_device_buffer(const void* ptr) {
  if (!ptr) return false;
  auto it = g_rt.live_allocs.find(const_cast<void*>(ptr));
  return it != g_rt.live_allocs.end() && it->second.space == MemSpace::Device;
}

// Both device (cudaMalloc) and pinned host (cudaMallocHost) buffers are documented cudaMemsetAsync targets
// (cuda_runtime_api.h:108-111); reject null, unallocated/pageable, or out-of-bounds slices.
bool check_memset_async_target(const void* ptr, size_t count) {
  if (!ptr && count == 0) {
    g_rt.memset_async_calls++;
    return true;
  }
  if (!ptr) {
    g_rt.memset_async_space_errors++;
    return false;
  }
  auto it = g_rt.live_allocs.upper_bound(const_cast<void*>(ptr));
  if (it == g_rt.live_allocs.begin()) {
    g_rt.memset_async_space_errors++;
    return false;
  }
  --it;
  const uintptr_t base = reinterpret_cast<uintptr_t>(it->first);
  const uintptr_t addr = reinterpret_cast<uintptr_t>(ptr);
  const size_t offset = static_cast<size_t>(addr - base);
  if (offset > it->second.bytes || count > it->second.bytes - offset) {
    g_rt.memset_async_space_errors++;
    return false;
  }
  g_rt.memset_async_calls++;
  return true;
}

bool check_memcpy_endpoints(const void* dst, const void* src, bool dst_must_be_device, bool src_must_be_device) {
  if (dst_must_be_device) {
    auto it = g_rt.live_allocs.find(const_cast<void*>(dst));
    if (it == g_rt.live_allocs.end() || it->second.space != MemSpace::Device) {
      g_rt.memcpy_space_errors++;
      return false;
    }
  }
  if (src_must_be_device) {
    auto it = g_rt.live_allocs.find(const_cast<void*>(src));
    if (it == g_rt.live_allocs.end() || it->second.space != MemSpace::Device) {
      g_rt.memcpy_space_errors++;
      return false;
    }
  }
  return true;
}

// The ordering oracle's hooks (RuntimeTracker, item 4), called by the interposers below.
void note_stream_created(cudaStream_t stream, unsigned int flags) {
  if ((flags & cudaStreamNonBlocking) == 0) g_rt.blocking_streams.insert(stream);
}

void note_stream_destroyed(cudaStream_t stream) {
  g_rt.blocking_streams.erase(stream);
  g_rt.stream_after_ordered_work.erase(stream);
}

void note_device_work(cudaStream_t stream) {
  if (stream == nullptr) {
    g_rt.ordered_work_at_stream0 = ++g_rt.ordered_work;
  } else if (g_rt.blocking_streams.count(stream) != 0) {
    ++g_rt.ordered_work;
  }
}

cudaStream_t fft_plan_stream(cufftHandle plan) {
  auto it = g_rt.fft_plan_streams.find(plan);
  return it == g_rt.fft_plan_streams.end() ? nullptr : it->second;
}

cudaStream_t blas_handle_stream(cublasHandle_t handle) {
  auto it = g_rt.blas_handle_streams.find(handle);
  return it == g_rt.blas_handle_streams.end() ? nullptr : it->second;
}

void note_host_wait_for_stream0() { g_rt.ordered_waited = std::max(g_rt.ordered_waited, g_rt.ordered_work_at_stream0); }

void note_host_wait_for_device() { g_rt.ordered_waited = g_rt.ordered_work; }

bool ordered_work_pending() { return g_rt.ordered_waited < g_rt.ordered_work; }

bool guarded_write_pending() { return g_rt.ordered_waited < g_rt.guarded_write; }

void note_event_record(cudaEvent_t event, cudaStream_t stream) {
  g_rt.event_ordered_work[event] = stream == nullptr ? g_rt.ordered_work : 0;
}

void note_event_sync(cudaEvent_t event) {
  g_rt.event_syncs++;
  g_rt.ordered_waited = std::max(g_rt.ordered_waited, g_rt.event_ordered_work[event]);
}

void note_stream_wait_event(cudaStream_t stream, cudaEvent_t event) {
  size_t& after = g_rt.stream_after_ordered_work[stream];
  after = std::max(after, g_rt.event_ordered_work[event]);
}

void note_nccl_p2p(cudaStream_t stream) {
  g_rt.nccl_p2p_calls++;
  if (stream == nullptr) {
    g_rt.nccl_p2p_on_stream0++;
  } else if (g_rt.stream_after_ordered_work[stream] < g_rt.ordered_work) {
    g_rt.nccl_p2p_unordered++;
  }
}

void note_host_mpi_p2p() {
  if (ordered_work_pending()) g_rt.mpi_p2p_before_host_wait++;
  if (guarded_write_pending()) g_rt.mpi_p2p_before_guarded_write_waited++;
}

void poison_host_heap_chunks(size_t chunk_bytes) {
  std::vector<void*> blocks;
  blocks.reserve(8);
  for (int i = 0; i < 8; i++) {
    void* p = std::malloc(chunk_bytes);
    if (p) {
      std::memset(p, 0xA5, chunk_bytes);
      asm volatile("" : : "r"(p) : "memory");
      blocks.push_back(p);
    }
  }
  for (void* p : blocks) {
    asm volatile("" : : "r"(p) : "memory");
    std::free(p);
  }
}

class DeckFile {
 public:
  explicit DeckFile(const std::string& body) {
    std::string dir_template = (std::filesystem::temp_directory_path() / "gx_test_m5h_XXXXXX").string();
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

// The species table lists two species; nspecies = 1 keeps the first (the ion).
std::string make_host_deck(int nx = 8, int ny = 8, int nz = 4, int nl = 2, int nm = 4, const std::string& extra = "",
                           int nspecies = 2) {
  return std::string("[Dimensions]\n") +
         " ntheta = " + std::to_string(nz) + "\n nperiod = 1\n" +
         " ny = " + std::to_string(ny) + "\n nx = " + std::to_string(nx) + "\n" +
         " nhermite = " + std::to_string(nm) + "\n nlaguerre = " + std::to_string(nl) + "\n" +
         " nspecies = " + std::to_string(nspecies) + "\n"
         "[Domain]\n y0 = 10.0\n x0 = 10.0\n boundary = \"linked\"\n"
         "[Time]\n dt = 0.05\n nstep = 4\n"
         "[Initialization]\n"
         "[Forcing]\n"
         "[Geometry]\n geo_option = \"s-alpha\"\n qinp = 1.4\n shat = 0.8\n"
         "[species]\n z = [1.0, -1.0]\n mass = [1.0, 2.7e-4]\n dens = [1.0, 1.0]\n temp = [1.0, 1.0]\n"
         " tprim = [2.0, 2.0]\n fprim = [0.8, 0.8]\n vnewk = [0.0, 0.0]\n type = [\"ion\", \"electron\"]\n"
         "[Boltzmann]\n add_Boltzmann_species = false\n" + extra;
}

void expect_restored_to_baseline(const RuntimeBaseline& base) {
  EXPECT_EQ(g_rt.space_mismatch_frees, 0u) << "cudaFree/cudaFreeHost allocator space mismatch";
  EXPECT_EQ(g_rt.unknown_frees, 0u) << "double-free or unallocated pointer freed";
  EXPECT_EQ(g_rt.invalid_stream_destroys, 0u) << "double-destroy or invalid CUDA stream";
  EXPECT_EQ(g_rt.invalid_event_destroys, 0u) << "double-destroy or invalid CUDA event";
  EXPECT_EQ(g_rt.invalid_blas_destroys, 0u) << "double-destroy or null/invalid cuBLAS handle";
  EXPECT_EQ(g_rt.memset_async_space_errors, 0u) << "unpinned/unallocated or out-of-bounds pointer passed to cudaMemsetAsync";
  EXPECT_EQ(g_rt.memcpy_space_errors, 0u) << "non-device endpoint passed to H2D/D2H cudaMemcpy";
  EXPECT_EQ(g_rt.r2c_invalid_calls, 0u) << "invalid or non-finite/all-zero cufftExecR2C input";
  EXPECT_EQ(g_rt.nccl_space_errors, 0u) << "non-device buffer passed to ncclAllReduce/ncclBroadcast";
  EXPECT_EQ(g_rt.live_device_bytes, base.live_device_bytes) << "leaked device bytes relative to baseline";
  EXPECT_EQ(g_rt.live_allocs.size(), base.live_allocs_count) << "leaked device/pinned allocation(s)";
  EXPECT_EQ(g_rt.live_streams.size(), base.live_streams_count) << "leaked CUDA stream(s)";
  EXPECT_EQ(g_rt.live_events.size(), base.live_events_count) << "leaked CUDA event(s)";
  EXPECT_EQ(g_rt.live_comms.size(), base.live_comms_count) << "leaked NCCL communicator(s)";
  EXPECT_EQ(g_rt.live_fft_plans.size(), base.live_fft_plans_count) << "leaked cuFFT plan(s)";
  EXPECT_EQ(g_rt.live_blas_handles.size(), base.live_blas_handles_count) << "leaked live cuBLAS handle(s)";
  EXPECT_EQ(g_rt.blas_destroyed.size() - base.blas_destroyed_count,
            g_rt.blas_created.size() - base.blas_created_count) << "leaked cuBLAS handle(s)";
}

}  // namespace

extern "C" {

ncclResult_t ncclGetUniqueId(ncclUniqueId* uniqueId) {
  if (uniqueId) *uniqueId = ncclUniqueId{};
  return ncclSuccess;
}

ncclResult_t ncclCommInitRank(ncclComm_t* comm, int, ncclUniqueId, int) {
  ncclComm_t c = reinterpret_cast<ncclComm_t>(g_rt.next_handle += 8);
  *comm = c;
  g_rt.live_comms.insert(c);
  return ncclSuccess;
}

#ifdef NCCL_CONFIG_INITIALIZER
ncclResult_t ncclCommInitRankConfig(ncclComm_t* comm, int, ncclUniqueId, int, ncclConfig_t*) {
  ncclComm_t c = reinterpret_cast<ncclComm_t>(g_rt.next_handle += 8);
  *comm = c;
  g_rt.live_comms.insert(c);
  return ncclSuccess;
}
#endif

#ifdef NCCL_SPLIT_NOCOLOR
ncclResult_t ncclCommSplit(ncclComm_t, int color, int, ncclComm_t* newcomm, ncclConfig_t*) {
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

ncclResult_t ncclCommDestroy(ncclComm_t comm) {
  if (comm != nullptr) g_rt.live_comms.erase(comm);
  return ncclSuccess;
}

ncclResult_t ncclAllReduce(const void* sendbuff, void* recvbuff, size_t, ncclDataType_t, ncclRedOp_t, ncclComm_t,
                           cudaStream_t stream) {
  g_rt.nccl_allreduce_calls++;
  note_device_work(stream);
  if (!check_device_buffer(sendbuff) || !check_device_buffer(recvbuff)) {
    g_rt.nccl_space_errors++;
    return ncclInvalidArgument;
  }
  return ncclSuccess;
}

ncclResult_t ncclBroadcast(const void* sendbuff, void* recvbuff, size_t, ncclDataType_t, int, ncclComm_t,
                           cudaStream_t stream) {
  g_rt.nccl_broadcast_calls++;
  note_device_work(stream);
  if (!check_device_buffer(sendbuff) || !check_device_buffer(recvbuff)) {
    g_rt.nccl_space_errors++;
    return ncclInvalidArgument;
  }
  return ncclSuccess;
}

ncclResult_t ncclGroupStart(void) {
  g_rt.nccl_group_starts++;
  return ncclSuccess;
}

ncclResult_t ncclGroupEnd(void) {
  g_rt.nccl_group_ends++;
  return ncclSuccess;
}

ncclResult_t ncclSend(const void*, size_t, ncclDataType_t, int, ncclComm_t, cudaStream_t stream) {
  note_nccl_p2p(stream);
  return ncclSuccess;
}

ncclResult_t ncclRecv(void*, size_t, ncclDataType_t, int, ncclComm_t, cudaStream_t stream) {
  note_nccl_p2p(stream);
  return ncclSuccess;
}

// MPI: the peer of rank 0 does not exist in this one process, so point-to-point calls are recorded only.
int MPI_Send(const void*, int, MPI_Datatype, int, int, MPI_Comm) {
  g_rt.mpi_sends++;
  note_host_mpi_p2p();
  return MPI_SUCCESS;
}

int MPI_Recv(void*, int, MPI_Datatype, int, int, MPI_Comm, MPI_Status*) {
  g_rt.mpi_recvs++;
  note_host_mpi_p2p();
  return MPI_SUCCESS;
}

int MPI_Allreduce(const void* sendbuf, void* recvbuf, int count, MPI_Datatype datatype, MPI_Op op, MPI_Comm comm) {
  g_rt.mpi_allreduces++;
  if (ordered_work_pending()) g_rt.mpi_allreduces_before_host_wait++;
  return PMPI_Allreduce(sendbuf, recvbuf, count, datatype, op, comm);
}

}  // extern "C"

#if defined(__HIPCC__)
namespace {
struct HipCallCfg { dim3 grid{1, 1, 1}; dim3 block{1, 1, 1}; size_t shmem = 0; hipStream_t stream = nullptr; };
thread_local std::vector<HipCallCfg> g_hip_cfg_stack;
}  // namespace

extern "C" {

hipError_t hipGetDevice(int* device) {
  if (device) *device = 0;
  return hipSuccess;
}

hipError_t hipMalloc(void** ptr, size_t size) {
  *ptr = record_alloc(size, MemSpace::Device);
  return *ptr ? hipSuccess : hipErrorMemoryAllocation;
}

hipError_t hipFree(void* ptr) {
  return record_free(ptr, MemSpace::Device) ? hipSuccess : hipErrorInvalidValue;
}

hipError_t hipHostMalloc(void** ptr, size_t size, unsigned int) {
  *ptr = record_alloc(size, MemSpace::PinnedHost);
  return *ptr ? hipSuccess : hipErrorMemoryAllocation;
}

hipError_t hipHostFree(void* ptr) {
  return record_free(ptr, MemSpace::PinnedHost) ? hipSuccess : hipErrorInvalidValue;
}

hipError_t hipMemcpy(void* dst, const void* src, size_t count, hipMemcpyKind kind) {
  if (kind == hipMemcpyHostToDevice) {
    if (!check_memcpy_endpoints(dst, src, true, false)) return hipErrorInvalidValue;
    g_rt.h2d_copies++;
  } else if (kind == hipMemcpyDeviceToHost) {
    if (!check_memcpy_endpoints(dst, src, false, true)) return hipErrorInvalidValue;
  }
  note_device_work(nullptr);
  if (dst && src && count > 0) std::memcpy(dst, src, count);
  return hipSuccess;
}

hipError_t hipMemcpyAsync(void* dst, const void* src, size_t count, hipMemcpyKind kind, hipStream_t stream) {
  if (kind == hipMemcpyHostToDevice && !check_memcpy_endpoints(dst, src, true, false)) return hipErrorInvalidValue;
  if (kind == hipMemcpyDeviceToHost && !check_memcpy_endpoints(dst, src, false, true)) return hipErrorInvalidValue;
  note_device_work(stream);
  if (dst && src && count > 0) std::memcpy(dst, src, count);
  return hipSuccess;
}

hipError_t hipMemcpyToSymbol(const void*, const void*, size_t, size_t, hipMemcpyKind) {
  note_device_work(nullptr);
  return hipSuccess;
}

hipError_t hipMemcpyFromSymbol(void* dst, const void*, size_t count, size_t, hipMemcpyKind) {
  note_device_work(nullptr);
  if (dst && count > 0) std::memset(dst, 0, count);
  return hipSuccess;
}

hipError_t hipMemset(void* dst, int value, size_t count) {
  note_device_work(nullptr);
  if (dst && count > 0) std::memset(dst, value, count);
  return hipSuccess;
}

hipError_t hipMemsetAsync(void* dst, int value, size_t count, hipStream_t stream) {
  if (!check_memset_async_target(dst, count)) return hipErrorInvalidValue;
  note_device_work(stream);
  if (dst && count > 0) std::memset(dst, value, count);
  return hipSuccess;
}

hipError_t hipStreamCreateWithFlags(hipStream_t* pStream, unsigned int flags) {
  hipStream_t s = reinterpret_cast<hipStream_t>(g_rt.next_handle += 8);
  *pStream = s;
  g_rt.live_streams.insert(s);
  note_stream_created(s, flags);
  return hipSuccess;
}

hipError_t hipStreamCreate(hipStream_t* pStream) {
  return hipStreamCreateWithFlags(pStream, 0);
}

hipError_t hipStreamDestroy(hipStream_t stream) {
  auto it = g_rt.live_streams.find(stream);
  if (it == g_rt.live_streams.end()) {
    g_rt.invalid_stream_destroys++;
    return hipErrorInvalidValue;
  }
  g_rt.live_streams.erase(it);
  note_stream_destroyed(stream);
  return hipSuccess;
}

hipError_t hipEventCreateWithFlags(hipEvent_t* event, unsigned int) {
  hipEvent_t e = reinterpret_cast<hipEvent_t>(g_rt.next_handle += 8);
  *event = e;
  g_rt.live_events.insert(e);
  return hipSuccess;
}

hipError_t hipEventCreate(hipEvent_t* event) {
  return hipEventCreateWithFlags(event, 0);
}

hipError_t hipEventDestroy(hipEvent_t event) {
  auto it = g_rt.live_events.find(event);
  if (it == g_rt.live_events.end()) {
    g_rt.invalid_event_destroys++;
    return hipErrorInvalidValue;
  }
  g_rt.live_events.erase(it);
  g_rt.event_ordered_work.erase(event);
  return hipSuccess;
}

hipError_t hipEventRecord(hipEvent_t event, hipStream_t stream) {
  note_event_record(event, stream);
  return hipSuccess;
}

hipError_t hipEventSynchronize(hipEvent_t event) {
  note_event_sync(event);
  return hipSuccess;
}

hipError_t hipStreamWaitEvent(hipStream_t stream, hipEvent_t event, unsigned int) {
  note_stream_wait_event(stream, event);
  return hipSuccess;
}

hipError_t hipStreamSynchronize(hipStream_t stream) {
  if (stream == nullptr) {
    g_rt.stream0_syncs++;
    g_rt.h2d_copies_at_last_stream0_sync = g_rt.h2d_copies;
    note_host_wait_for_stream0();
  } else {
    g_rt.nondefault_stream_syncs++;
  }
  return hipSuccess;
}

hipError_t hipDeviceSynchronize(void) {
  g_rt.device_syncs++;
  note_host_wait_for_device();
  return hipSuccess;
}
hipError_t hipGetLastError(void) { return hipSuccess; }
const char* hipGetErrorString(hipError_t) { return "hipSuccess"; }
const char* hipGetErrorName(hipError_t) { return "hipSuccess"; }
hipError_t __hipPushCallConfiguration(dim3 grid, dim3 block, size_t shmem, hipStream_t stream) {
  g_hip_cfg_stack.push_back(HipCallCfg{grid, block, shmem, stream});
  return hipSuccess;
}
hipError_t __hipPopCallConfiguration(dim3* grid, dim3* block, size_t* shmem, hipStream_t* stream) {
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
hipError_t hipLaunchKernel(const void*, dim3, dim3, void**, size_t, hipStream_t stream) {
  note_device_work(stream);
  return hipSuccess;
}

hipblasStatus_t hipblasCreate(hipblasHandle_t* handle) {
  *handle = reinterpret_cast<hipblasHandle_t>(g_rt.next_handle += 8);
  g_rt.blas_created.push_back(*handle);
  g_rt.live_blas_handles.insert(*handle);
  return HIPBLAS_STATUS_SUCCESS;
}

hipblasStatus_t hipblasDestroy(hipblasHandle_t handle) {
  auto it = g_rt.live_blas_handles.find(handle);
  if (it == g_rt.live_blas_handles.end()) {
    g_rt.invalid_blas_destroys++;
    return HIPBLAS_STATUS_NOT_INITIALIZED;
  }
  g_rt.live_blas_handles.erase(it);
  g_rt.blas_destroyed.push_back(handle);
  g_rt.blas_handle_streams.erase(handle);
  return HIPBLAS_STATUS_SUCCESS;
}

hipblasStatus_t hipblasSetStream(hipblasHandle_t handle, hipStream_t streamId) {
  g_rt.blas_stream_handles.push_back(handle);
  g_rt.blas_streams_set.push_back(streamId);
  g_rt.blas_handle_streams[handle] = streamId;
  return HIPBLAS_STATUS_SUCCESS;
}

hipblasStatus_t hipblasSgemmStridedBatched(
    hipblasHandle_t handle, hipblasOperation_t, hipblasOperation_t,
    int, int, int, const float*, const float*, int, long long,  // hipBLAS 3 (ROCm 7): long long strides
    const float*, int, long long, const float*, float*, int, long long, int) {
  g_rt.blas_sgemm_handles.push_back(handle);
  note_device_work(blas_handle_stream(handle));
  return HIPBLAS_STATUS_SUCCESS;
}

hipfftResult hipfftCreate(hipfftHandle* plan) {
  *plan = reinterpret_cast<hipfftHandle>(++g_rt.next_fft_plan);
  g_rt.live_fft_plans.insert(*plan);
  return HIPFFT_SUCCESS;
}

hipfftResult hipfftDestroy(hipfftHandle plan) {
  g_rt.live_fft_plans.erase(plan);
  g_rt.fft_plan_streams.erase(plan);
  return HIPFFT_SUCCESS;
}

hipfftResult hipfftMakePlanMany(hipfftHandle, int, int*, int*, int, int, int*, int, int, hipfftType, int, size_t* ws) {
  if (ws) *ws = 0;
  return HIPFFT_SUCCESS;
}

hipfftResult hipfftSetStream(hipfftHandle plan, hipStream_t stream) {
  g_rt.fft_plan_streams[plan] = stream;
  return HIPFFT_SUCCESS;
}
hipfftResult hipfftPlan1d(hipfftHandle* plan, int, hipfftType, int) {
  *plan = reinterpret_cast<hipfftHandle>(++g_rt.next_fft_plan);
  g_rt.live_fft_plans.insert(*plan);
  return HIPFFT_SUCCESS;
}
hipfftResult hipfftXtSetCallback(hipfftHandle, void**, hipfftXtCallbackType, void**) { return HIPFFT_SUCCESS; }
hipfftResult hipfftXtClearCallback(hipfftHandle, hipfftXtCallbackType) { return HIPFFT_SUCCESS; }
hipfftResult hipfftExecC2C(hipfftHandle plan, hipfftComplex*, hipfftComplex*, int) {
  note_device_work(fft_plan_stream(plan));
  return HIPFFT_SUCCESS;
}
hipfftResult hipfftExecR2C(hipfftHandle plan, hipfftReal* idata, hipfftComplex* odata) {
  note_device_work(fft_plan_stream(plan));
  return validate_r2c_call(idata, odata) ? HIPFFT_SUCCESS : HIPFFT_INVALID_VALUE;
}
hipfftResult hipfftExecC2R(hipfftHandle plan, hipfftComplex*, hipfftReal*) {
  note_device_work(fft_plan_stream(plan));
  return HIPFFT_SUCCESS;
}

}  // extern "C"
#else
extern "C" {

cudaError_t CUDARTAPI cudaGetDevice(int* device) {
  if (device) *device = 0;
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaMalloc(void** devPtr, size_t size) {
  *devPtr = record_alloc(size, MemSpace::Device);
  return *devPtr ? cudaSuccess : cudaErrorMemoryAllocation;
}

cudaError_t CUDARTAPI cudaFree(void* devPtr) {
  return record_free(devPtr, MemSpace::Device) ? cudaSuccess : cudaErrorInvalidDevicePointer;
}

cudaError_t CUDARTAPI cudaMallocHost(void** ptr, size_t size) {
  *ptr = record_alloc(size, MemSpace::PinnedHost);
  return *ptr ? cudaSuccess : cudaErrorMemoryAllocation;
}

cudaError_t CUDARTAPI cudaFreeHost(void* ptr) {
  return record_free(ptr, MemSpace::PinnedHost) ? cudaSuccess : cudaErrorInvalidValue;
}

cudaError_t CUDARTAPI cudaMemcpy(void* dst, const void* src, size_t count, cudaMemcpyKind kind) {
  if (kind == cudaMemcpyHostToDevice) {
    if (!check_memcpy_endpoints(dst, src, true, false)) return cudaErrorInvalidValue;
    g_rt.h2d_copies++;
  } else if (kind == cudaMemcpyDeviceToHost) {
    if (!check_memcpy_endpoints(dst, src, false, true)) return cudaErrorInvalidValue;
  }
  note_device_work(nullptr);
  if (dst && src && count > 0) std::memcpy(dst, src, count);
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaMemcpyAsync(void* dst, const void* src, size_t count, cudaMemcpyKind kind,
                                      cudaStream_t stream) {
  if (kind == cudaMemcpyHostToDevice && !check_memcpy_endpoints(dst, src, true, false)) return cudaErrorInvalidValue;
  if (kind == cudaMemcpyDeviceToHost && !check_memcpy_endpoints(dst, src, false, true)) return cudaErrorInvalidValue;
  note_device_work(stream);
  if (dst && src && count > 0) std::memcpy(dst, src, count);
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaMemcpyToSymbol(const void*, const void*, size_t, size_t, enum cudaMemcpyKind) {
  note_device_work(nullptr);
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaMemcpyFromSymbol(void* dst, const void*, size_t count, size_t, cudaMemcpyKind) {
  note_device_work(nullptr);
  if (dst && count > 0) std::memset(dst, 0, count);
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaMemset(void* devPtr, int value, size_t count) {
  note_device_work(nullptr);
  if (devPtr && count > 0) std::memset(devPtr, value, count);
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaMemsetAsync(void* devPtr, int value, size_t count, cudaStream_t stream) {
  if (!check_memset_async_target(devPtr, count)) return cudaErrorInvalidValue;
  note_device_work(stream);
  if (devPtr && count > 0) std::memset(devPtr, value, count);
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaStreamCreateWithFlags(cudaStream_t* pStream, unsigned int flags) {
  cudaStream_t s = reinterpret_cast<cudaStream_t>(g_rt.next_handle += 8);
  *pStream = s;
  g_rt.live_streams.insert(s);
  note_stream_created(s, flags);
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaStreamCreate(cudaStream_t* pStream) {
  return cudaStreamCreateWithFlags(pStream, 0);
}

cudaError_t CUDARTAPI cudaStreamDestroy(cudaStream_t stream) {
  auto it = g_rt.live_streams.find(stream);
  if (it == g_rt.live_streams.end()) {
    g_rt.invalid_stream_destroys++;
    return cudaErrorInvalidResourceHandle;
  }
  g_rt.live_streams.erase(it);
  note_stream_destroyed(stream);
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaEventCreateWithFlags(cudaEvent_t* event, unsigned int) {
  cudaEvent_t e = reinterpret_cast<cudaEvent_t>(g_rt.next_handle += 8);
  *event = e;
  g_rt.live_events.insert(e);
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaEventCreate(cudaEvent_t* event) {
  return cudaEventCreateWithFlags(event, 0);
}

cudaError_t CUDARTAPI cudaEventDestroy(cudaEvent_t event) {
  auto it = g_rt.live_events.find(event);
  if (it == g_rt.live_events.end()) {
    g_rt.invalid_event_destroys++;
    return cudaErrorInvalidResourceHandle;
  }
  g_rt.live_events.erase(it);
  g_rt.event_ordered_work.erase(event);
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaEventRecord(cudaEvent_t event, cudaStream_t stream) {
  note_event_record(event, stream);
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaEventSynchronize(cudaEvent_t event) {
  note_event_sync(event);
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaStreamWaitEvent(cudaStream_t stream, cudaEvent_t event, unsigned int) {
  note_stream_wait_event(stream, event);
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaStreamSynchronize(cudaStream_t stream) {
  if (stream == nullptr) {
    g_rt.stream0_syncs++;
    g_rt.h2d_copies_at_last_stream0_sync = g_rt.h2d_copies;
    note_host_wait_for_stream0();
  } else {
    g_rt.nondefault_stream_syncs++;
  }
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaDeviceSynchronize(void) {
  g_rt.device_syncs++;
  note_host_wait_for_device();
  return cudaSuccess;
}
cudaError_t CUDARTAPI cudaGetLastError(void) { return cudaSuccess; }

cudaError_t CUDARTAPI cudaLaunchKernel(const void*, dim3, dim3, void**, size_t, cudaStream_t stream) {
  note_device_work(stream);
  return cudaSuccess;
}

CUBLASAPI cublasStatus_t CUBLASWINAPI cublasCreate_v2(cublasHandle_t* handle) {
  *handle = reinterpret_cast<cublasHandle_t>(g_rt.next_handle += 8);
  g_rt.blas_created.push_back(*handle);
  g_rt.live_blas_handles.insert(*handle);
  return CUBLAS_STATUS_SUCCESS;
}

CUBLASAPI cublasStatus_t CUBLASWINAPI cublasDestroy_v2(cublasHandle_t handle) {
  auto it = g_rt.live_blas_handles.find(handle);
  if (it == g_rt.live_blas_handles.end()) {
    g_rt.invalid_blas_destroys++;
    return CUBLAS_STATUS_NOT_INITIALIZED;
  }
  g_rt.live_blas_handles.erase(it);
  g_rt.blas_destroyed.push_back(handle);
  g_rt.blas_handle_streams.erase(handle);
  return CUBLAS_STATUS_SUCCESS;
}

CUBLASAPI cublasStatus_t CUBLASWINAPI cublasSetStream_v2(cublasHandle_t handle, cudaStream_t streamId) {
  g_rt.blas_stream_handles.push_back(handle);
  g_rt.blas_streams_set.push_back(streamId);
  g_rt.blas_handle_streams[handle] = streamId;
  return CUBLAS_STATUS_SUCCESS;
}

CUBLASAPI cublasStatus_t CUBLASWINAPI cublasSgemmStridedBatched(
    cublasHandle_t handle, cublasOperation_t, cublasOperation_t,
    int, int, int, const float*, const float*, int, long long int,
    const float*, int, long long int, const float*, float*, int, long long int, int) {
  g_rt.blas_sgemm_handles.push_back(handle);
  note_device_work(blas_handle_stream(handle));
  return CUBLAS_STATUS_SUCCESS;
}

cufftResult CUFFTAPI cufftCreate(cufftHandle* plan) {
  *plan = ++g_rt.next_fft_plan;
  g_rt.live_fft_plans.insert(*plan);
  return CUFFT_SUCCESS;
}

cufftResult CUFFTAPI cufftDestroy(cufftHandle plan) {
  g_rt.live_fft_plans.erase(plan);
  g_rt.fft_plan_streams.erase(plan);
  return CUFFT_SUCCESS;
}

cufftResult CUFFTAPI cufftMakePlanMany(cufftHandle, int, int*, int*, int, int, int*, int, int, cufftType, int, size_t* ws) {
  if (ws) *ws = 0;
  return CUFFT_SUCCESS;
}

cufftResult CUFFTAPI cufftSetStream(cufftHandle plan, cudaStream_t stream) {
  g_rt.fft_plan_streams[plan] = stream;
  return CUFFT_SUCCESS;
}
cufftResult CUFFTAPI cufftPlan1d(cufftHandle* plan, int, cufftType, int) {
  *plan = ++g_rt.next_fft_plan;
  g_rt.live_fft_plans.insert(*plan);
  return CUFFT_SUCCESS;
}
cufftResult CUFFTAPI cufftXtSetCallback(cufftHandle, void**, cufftXtCallbackType, void**) { return CUFFT_SUCCESS; }
cufftResult CUFFTAPI cufftXtClearCallback(cufftHandle, cufftXtCallbackType) { return CUFFT_SUCCESS; }
cufftResult CUFFTAPI cufftExecC2C(cufftHandle plan, cufftComplex*, cufftComplex*, int) {
  note_device_work(fft_plan_stream(plan));
  return CUFFT_SUCCESS;
}
cufftResult CUFFTAPI cufftExecR2C(cufftHandle plan, cufftReal* idata, cufftComplex* odata) {
  note_device_work(fft_plan_stream(plan));
  return validate_r2c_call(idata, odata) ? CUFFT_SUCCESS : CUFFT_INVALID_VALUE;
}
cufftResult CUFFTAPI cufftExecC2R(cufftHandle plan, cufftComplex*, cufftReal*) {
  note_device_work(fft_plan_stream(plan));
  return CUFFT_SUCCESS;
}

}  // extern "C"
#endif

namespace {

TEST(M5AllocGatesHost, GridsInitAndLaguerreTransformSyncStream0AfterAllUploadsAndDeferHandle) {
  DeckFile file(make_host_deck(8, 8, 4, 3, 4));
  Parameters pars(0, 1, MPI_COMM_WORLD);
  pars.get_nml_vars(file.name());

  const size_t blas_before_grids = g_rt.blas_created.size();
  Grids grids(&pars);
  S_alpha_geo geo(&pars, &grids);

  // Grids::init_ks_and_coords (called inside S_alpha_geo) builds a temporary LaguerreTransform(this, 1)
  // solely for quadrature roots: zero cuBLAS handles may be created.
  EXPECT_EQ(g_rt.blas_created.size(), blas_before_grids)
      << "Grids::init_ks_and_coords must not materialize a cuBLAS handle";
  EXPECT_GT(grids.muB_max, 0.0f);
  EXPECT_GT(grids.muB_maxJ, grids.muB_max);

  const RuntimeBaseline base = snapshot_rt();

  cudaStream_t custom_stream = nullptr;
  ASSERT_EQ(cudaStreamCreateWithFlags(&custom_stream, cudaStreamNonBlocking), cudaSuccess);

  {
    const size_t h2d_before = g_rt.h2d_copies;
    const size_t sync_before = g_rt.stream0_syncs;
    LaguerreTransform idle_lag(&grids, 2, custom_stream);
    EXPECT_EQ(g_rt.blas_created.size(), base.blas_created_count)
        << "idle LaguerreTransform must not call cublasCreate";
    EXPECT_EQ(g_rt.h2d_copies - h2d_before, 3u) << "toGrid, toSpectral, roots H2D uploads";
    EXPECT_GE(g_rt.stream0_syncs - sync_before, 1u)
        << "LaguerreTransform must synchronize default stream 0";
    EXPECT_EQ(g_rt.h2d_copies_at_last_stream0_sync, g_rt.h2d_copies)
        << "cudaStreamSynchronize(0) must occur AFTER all 3 pageable CP_TO_GPU table uploads";
    EXPECT_EQ(g_rt.device_mallocs - base.device_mallocs, 3u) << "toGrid, toSpectral, roots";
    const float* roots = idle_lag.get_roots();
    ASSERT_NE(roots, nullptr);
    EXPECT_GT(roots[0], 0.0f);
    EXPECT_LT(roots[0], roots[1]);
  }
  EXPECT_EQ(g_rt.blas_destroyed.size(), base.blas_destroyed_count);

  const size_t blas_sgemm_before = g_rt.blas_sgemm_handles.size();
  const size_t blas_stream_before = g_rt.blas_stream_handles.size();
  {
    LaguerreTransform active_lag(&grids, 2, custom_stream);
    float* G_d = nullptr;
    float* g_d = nullptr;
    ASSERT_EQ(cudaMalloc(reinterpret_cast<void**>(&G_d), 64), cudaSuccess);
    ASSERT_EQ(cudaMalloc(reinterpret_cast<void**>(&g_d), 64), cudaSuccess);
    active_lag.transformToGrid(G_d, g_d);
    active_lag.transformToSpectral(g_d, G_d);
    ASSERT_EQ(g_rt.blas_created.size() - base.blas_created_count, 1u);
    const cublasHandle_t created = g_rt.blas_created.back();
    ASSERT_EQ(g_rt.blas_stream_handles.size() - blas_stream_before, 1u);
    EXPECT_EQ(g_rt.blas_stream_handles.back(), created);
    EXPECT_EQ(g_rt.blas_streams_set.back(), custom_stream);
    ASSERT_EQ(g_rt.blas_sgemm_handles.size() - blas_sgemm_before, 2u);
    EXPECT_EQ(g_rt.blas_sgemm_handles[blas_sgemm_before], created);
    EXPECT_EQ(g_rt.blas_sgemm_handles[blas_sgemm_before + 1], created);
    ASSERT_EQ(cudaFree(g_d), cudaSuccess);
    ASSERT_EQ(cudaFree(G_d), cudaSuccess);
  }
  ASSERT_EQ(cudaStreamDestroy(custom_stream), cudaSuccess);
  expect_restored_to_baseline(base);
}

TEST(M5AllocGatesHost, FieldsGatesAparExtAndRealspaceScratchAcrossModesAndCallbacks) {
  // 1. GK electromagnetic run: allocates only phi, apar, bpar (3 buffers), zero apar_ext, zero realspace scratch.
  {
    DeckFile file(make_host_deck(8, 8, 4, 2, 4, "[Physics]\n beta = 0.01\n fapar = 1.0\n fbpar = 1.0\n"));
    Parameters pars(0, 1, MPI_COMM_WORLD);
    pars.get_nml_vars(file.name());
    Grids grids(&pars);
    S_alpha_geo geo(&pars, &grids);
    const size_t field_bytes = sizeof(cuComplex) * grids.NakyNakxNz;

    const RuntimeBaseline base = snapshot_rt();
    {
      Fields fields(&pars, &grids, true);
      EXPECT_EQ(fields.apar_ext, nullptr);
      EXPECT_EQ(fields.apar_ext_h, nullptr);
      EXPECT_EQ(g_rt.device_mallocs - base.device_mallocs, 3u);
      EXPECT_EQ(g_rt.device_bytes_allocated - base.device_bytes_allocated, 3u * field_bytes);
      EXPECT_EQ(g_rt.r2c_execs - base.r2c_execs, 0u);
    }
    expect_restored_to_baseline(base);
  }

  // 2a. krehm-only primary Fields: allocates 4 field buffers, ZERO apar_ext_realspace / GradPerp, all zero modes.
  {
    DeckFile file(make_host_deck(8, 8, 4, 2, 4, "[KREHM]\n krehm = true\n"));
    Parameters pars(0, 1, MPI_COMM_WORLD);
    pars.get_nml_vars(file.name());
    Grids grids(&pars);
    S_alpha_geo geo(&pars, &grids);
    const size_t field_bytes = sizeof(cuComplex) * grids.NakyNakxNz;

    const RuntimeBaseline base = snapshot_rt();
    {
      Fields fields(&pars, &grids, true);
      ASSERT_NE(fields.apar_ext, nullptr);
      ASSERT_NE(fields.apar_ext_h, nullptr);
      EXPECT_EQ(g_rt.device_mallocs - base.device_mallocs, 4u)
          << "krehm-only must not allocate apar_ext_realspace or GradPerp::tmp";
      EXPECT_EQ(g_rt.device_bytes_allocated - base.device_bytes_allocated, 4u * field_bytes);
      EXPECT_EQ(g_rt.r2c_execs - base.r2c_execs, 0u);
    }
    expect_restored_to_baseline(base);
  }

  // 2b. random_gaussian primary Fields over dirty recycled host heap chunks: allocates 4 field buffers,
  //     ZERO apar_ext_realspace / GradPerp, populates (|kx|==10, ky==10) and leaves all other modes zero.
  {
    DeckFile file(make_host_deck(32, 32, 4, 2, 4, "[KREHM]\n krehm = true\n random_gaussian = true\n"));
    Parameters pars(0, 1, MPI_COMM_WORLD);
    pars.get_nml_vars(file.name());
    Grids grids(&pars);
    S_alpha_geo geo(&pars, &grids);
    const size_t field_bytes = sizeof(cuComplex) * grids.NakyNakxNz;

    const RuntimeBaseline base = snapshot_rt();
    {
      poison_host_heap_chunks(field_bytes);
      std::srand(1234);
      Fields fields(&pars, &grids, true);
      ASSERT_NE(fields.apar_ext, nullptr);
      ASSERT_NE(fields.apar_ext_h, nullptr);
      EXPECT_EQ(g_rt.device_mallocs - base.device_mallocs, 4u)
          << "random_gaussian must not allocate apar_ext_realspace or GradPerp::tmp";
      EXPECT_EQ(g_rt.device_bytes_allocated - base.device_bytes_allocated, 4u * field_bytes);
      EXPECT_EQ(g_rt.r2c_execs - base.r2c_execs, 0u);

      float max_target = 0.0f;
      for (int idz = 0; idz < grids.Nz; idz++) {
        for (int iakx = 0; iakx < grids.Nakx; iakx++) {
          const int kx = compact_kx_to_signed_kx(iakx, grids.Nakx);
          for (int iky = 0; iky < grids.Naky; iky++) {
            const cuComplex c = fields.apar_ext[iky + grids.Naky * (iakx + grids.Nakx * idz)];
            ASSERT_TRUE(std::isfinite(c.x) && std::isfinite(c.y));
            if (std::abs(kx) == 10 && iky == 10) {
              max_target = std::max(max_target, std::hypot(c.x, c.y));
            } else {
              EXPECT_EQ(c.x, 0.0f);
              EXPECT_EQ(c.y, 0.0f);
            }
          }
        }
      }
      EXPECT_GT(max_target, 0.0f);
    }
    expect_restored_to_baseline(base);
  }

  // 3. All four real-space equilibria across BOTH use_fft_callbacks in {false, true}:
  //    allocate temporary apar_ext_realspace + GradPerp::tmp during init_apar_ext(), execute R2C on finite
  //    nonzero device real-space data, and free both before Fields::Fields returns; snapshot and restart=true skip R2C.
  const char* realspace_flags[4] = {"harris_sheet", "periodic_equilibrium", "island_coalesce", "gaussian_tube"};
  for (bool use_cb : {false, true}) {
    for (int which = 0; which < 4; which++) {
      SCOPED_TRACE(std::string(realspace_flags[which]) + (use_cb ? " [callbacks=true]" : " [callbacks=false]"));
      DeckFile file(make_host_deck(
          8, 8, 4, 2, 4,
          std::string("[Physics]\n fapar = 1.0\n[Expert]\n use_fft_callbacks = ") +
              (use_cb ? "true\n" : "false\n") +
              "[KREHM]\n krehm = true\n k0 = 1.0\n " + std::string(realspace_flags[which]) + " = true\n"));
      Parameters pars(0, 1, MPI_COMM_WORLD);
      pars.get_nml_vars(file.name());
      Grids grids(&pars);
      S_alpha_geo geo(&pars, &grids);
      const size_t field_bytes = sizeof(cuComplex) * grids.NakyNakxNz;

      const RuntimeBaseline base = snapshot_rt();
      {
        Fields primary(&pars, &grids, true);
        ASSERT_NE(primary.apar_ext, nullptr);
        EXPECT_EQ(g_rt.r2c_execs - base.r2c_execs, 1u);
        EXPECT_EQ(g_rt.r2c_valid_nonzero_inputs - base.r2c_valid_nonzero_inputs, 1u);
        EXPECT_EQ(g_rt.live_device_bytes - base.live_device_bytes, 4u * field_bytes)
            << "apar_ext_realspace and GradPerp::tmp must be freed before Fields::Fields returns";
        EXPECT_GT(g_rt.peak_device_bytes - base.live_device_bytes, 4u * field_bytes);
      }
      expect_restored_to_baseline(base);

      const RuntimeBaseline snap_base = snapshot_rt();
      {
        Fields snapshot(&pars, &grids, false);
        EXPECT_EQ(snapshot.apar_ext, nullptr);
        EXPECT_EQ(snapshot.apar_ext_h, nullptr);
        EXPECT_EQ(g_rt.device_mallocs - snap_base.device_mallocs, 3u);
        EXPECT_EQ(g_rt.r2c_execs - snap_base.r2c_execs, 0u);
      }
      expect_restored_to_baseline(snap_base);

      pars.restart = true;
      const RuntimeBaseline restart_base = snapshot_rt();
      {
        Fields restarted(&pars, &grids, true);
        ASSERT_NE(restarted.apar_ext, nullptr);
        EXPECT_EQ(g_rt.device_mallocs - restart_base.device_mallocs, 4u)
            << "restart = true must not allocate apar_ext_realspace";
        EXPECT_EQ(g_rt.r2c_execs - restart_base.r2c_execs, 0u);
      }
      expect_restored_to_baseline(restart_base);
    }
  }
}

std::vector<int> sample_rand_draws(int count = 8) {
  std::vector<int> draws(count);
  for (int i = 0; i < count; i++) draws[i] = std::rand();
  return draws;
}

void advance_random_gaussian_oracle_draws(const Grids& grids) {
  const int expected_draw_count = (grids.Nx + 1) * grids.Nyc;
  for (int i = 0; i < expected_draw_count; i++) (void)std::rand();
}

TEST(M5AllocGatesHost, DiagnosticsGkAndKrehmSuppressFieldsOldAparExtWhilePreservingRandomGaussianRng) {
  // 1. Diagnostics_GK on random_gaussian = true vs false (krehm = false): fields_old passes allocate_apar_ext = false,
  //    allocating identical device buffers and bytes and zero R2C transforms, while advancing std::rand() by the exact
  //    base 8d3f196b count (Nx + 1) * Nyc after MomentsG::initialConditions.
  size_t gk_ref_mallocs = 0;
  size_t gk_ref_live_bytes = 0;
  for (bool rg : {false, true}) {
    DeckFile file(make_host_deck(
        32, 32, 4, 2, 4,
        std::string("[Diagnostics]\n fluxes = false\n omega = false\n fields = false\n moments = false\n free_energy = false\n") +
            (rg ? "[KREHM]\n random_gaussian = true\n" : "")));
    Parameters pars(0, 1, MPI_COMM_WORLD);
    pars.parallel_io = false;
    pars.get_nml_vars(file.name());
    pars.random_seed = 17;
    ASSERT_EQ(Fields::needs_apar_ext(&pars), rg);
    Grids grids(&pars);
    S_alpha_geo geo(&pars, &grids);

    std::vector<int> post_ic_draws;
    std::vector<int> independent_startup_draws;
    {
      Fields primary_ref(&pars, &grids, true);
      MomentsG g0_ref(&pars, &grids, 0);
      MomentsG g1_ref(&pars, &grids, 1);
      double t = 0.0;
      g0_ref.initialConditions(&t);
      g1_ref.initialConditions(&t);
      post_ic_draws = sample_rand_draws();
    }
    {
      Fields primary_ref(&pars, &grids, true);
      MomentsG g0_ref(&pars, &grids, 0);
      MomentsG g1_ref(&pars, &grids, 1);
      double t = 0.0;
      g0_ref.initialConditions(&t);
      g1_ref.initialConditions(&t);
      if (rg) advance_random_gaussian_oracle_draws(grids);
      independent_startup_draws = sample_rand_draws();
    }
    {
      Fields primary_ref(&pars, &grids, true);
      MomentsG g0_ref(&pars, &grids, 0);
      MomentsG g1_ref(&pars, &grids, 1);
      double t = 0.0;
      g0_ref.initialConditions(&t);
      g1_ref.initialConditions(&t);
      Fields fields_old_base(&pars, &grids, true);
      ASSERT_EQ(sample_rand_draws(), independent_startup_draws)
          << "Fields(allocate_apar_ext=true) must consume exactly (Nx + 1) * Nyc std::rand() draws";
    }
    if (rg) {
      ASSERT_NE(independent_startup_draws, post_ic_draws);
    } else {
      ASSERT_EQ(independent_startup_draws, post_ic_draws);
    }

    Fields primary(&pars, &grids, true);
    MomentsG g0(&pars, &grids, 0);
    MomentsG g1(&pars, &grids, 1);
    double t = 0.0;
    g0.initialConditions(&t);
    g1.initialConditions(&t);

    const RuntimeBaseline base = snapshot_rt();
    {
      Diagnostics_GK diag(&pars, &grids, &geo, nullptr, nullptr);
      const size_t dm = g_rt.device_mallocs - base.device_mallocs;
      const size_t dbytes = g_rt.live_device_bytes - base.live_device_bytes;
      if (!rg) {
        gk_ref_mallocs = dm;
        gk_ref_live_bytes = dbytes;
      } else {
        EXPECT_EQ(dm, gk_ref_mallocs)
            << "Diagnostics_GK::fields_old must pass allocate_apar_ext = false and make zero extra cudaMallocs";
        EXPECT_EQ(dbytes, gk_ref_live_bytes)
            << "Diagnostics_GK::fields_old must not allocate apar_ext bytes when random_gaussian = true";
      }
      EXPECT_EQ(sample_rand_draws(), independent_startup_draws)
          << "Diagnostics_GK construction must advance std::rand() by exactly (Nx + 1) * Nyc draws";
      EXPECT_EQ(g_rt.r2c_execs - base.r2c_execs, 0u);
    }
    expect_restored_to_baseline(base);
  }

  // 2. Diagnostics_KREHM on write_omega = true with vs without harris_sheet + random_gaussian:
  //    fields_old passes allocate_apar_ext = false, allocating identical device buffers and bytes and executing zero R2C
  //    transforms, while advancing std::rand() by the exact base 8d3f196b count (Nx + 1) * Nyc after initialConditions.
  size_t krehm_ref_mallocs = 0;
  size_t krehm_ref_live_bytes = 0;
  for (bool eq : {false, true}) {
    DeckFile file(make_host_deck(
        32, 32, 4, 2, 4,
        std::string("[Physics]\n fapar = 1.0\n"
                    "[Diagnostics]\n fluxes = false\n omega = true\n fields = false\n moments = false\n free_energy = false\n"
                    "[KREHM]\n krehm = true\n k0 = 1.0\n") +
            (eq ? " harris_sheet = true\n random_gaussian = true\n" : "")));
    Parameters pars(0, 1, MPI_COMM_WORLD);
    pars.parallel_io = false;
    pars.get_nml_vars(file.name());
    pars.random_seed = 29;
    Grids grids(&pars);
    S_alpha_geo geo(&pars, &grids);

    std::vector<int> post_ic_draws;
    std::vector<int> independent_startup_draws;
    {
      Fields primary_ref(&pars, &grids, true);
      MomentsG g0_ref(&pars, &grids, 0);
      double t = 0.0;
      g0_ref.initialConditions(&t);
      post_ic_draws = sample_rand_draws();
    }
    {
      Fields primary_ref(&pars, &grids, true);
      MomentsG g0_ref(&pars, &grids, 0);
      double t = 0.0;
      g0_ref.initialConditions(&t);
      if (eq) advance_random_gaussian_oracle_draws(grids);
      independent_startup_draws = sample_rand_draws();
    }
    {
      Fields primary_ref(&pars, &grids, true);
      MomentsG g0_ref(&pars, &grids, 0);
      double t = 0.0;
      g0_ref.initialConditions(&t);
      Fields fields_old_base(&pars, &grids, true);
      ASSERT_EQ(sample_rand_draws(), independent_startup_draws)
          << "Fields(allocate_apar_ext=true) must consume exactly (Nx + 1) * Nyc std::rand() draws";
    }
    if (eq) {
      ASSERT_NE(independent_startup_draws, post_ic_draws);
    } else {
      ASSERT_EQ(independent_startup_draws, post_ic_draws);
    }

    Fields primary(&pars, &grids, true);
    MomentsG g0(&pars, &grids, 0);
    double t = 0.0;
    g0.initialConditions(&t);

    const RuntimeBaseline base = snapshot_rt();
    {
      Diagnostics_KREHM diag(&pars, &grids, &geo, nullptr, nullptr);
      const size_t dm = g_rt.device_mallocs - base.device_mallocs;
      const size_t dbytes = g_rt.live_device_bytes - base.live_device_bytes;
      if (!eq) {
        krehm_ref_mallocs = dm;
        krehm_ref_live_bytes = dbytes;
      } else {
        EXPECT_EQ(dm, krehm_ref_mallocs)
            << "Diagnostics_KREHM::fields_old must pass allocate_apar_ext = false and make zero extra cudaMallocs";
        EXPECT_EQ(dbytes, krehm_ref_live_bytes)
            << "Diagnostics_KREHM::fields_old must not allocate apar_ext bytes";
      }
      EXPECT_EQ(sample_rand_draws(), independent_startup_draws)
          << "Diagnostics_KREHM construction must advance std::rand() by exactly (Nx + 1) * Nyc draws";
      EXPECT_EQ(g_rt.r2c_execs - base.r2c_execs, 0u)
          << "Diagnostics_KREHM::fields_old must not run equilibrium R2C";
    }
    expect_restored_to_baseline(base);
  }

  // 3. Diagnostics_KREHM negative controls on random_gaussian = true:
  //    (a) omega = false builds no fields_old, so zero RNG draws occur after initialConditions;
  //    (b) restart = true with omega = true skips equilibrium RNG draws in both base and M5.
  {
    DeckFile no_omega_file(make_host_deck(
        32, 32, 4, 2, 4,
        "[Diagnostics]\n fluxes = false\n omega = false\n fields = false\n moments = false\n free_energy = false\n"
        "[KREHM]\n krehm = true\n random_gaussian = true\n"));
    Parameters pars(0, 1, MPI_COMM_WORLD);
    pars.parallel_io = false;
    pars.get_nml_vars(no_omega_file.name());
    pars.random_seed = 31;
    ASSERT_FALSE(pars.write_omega);
    Grids grids(&pars);
    S_alpha_geo geo(&pars, &grids);

    std::vector<int> post_ic_draws;
    {
      Fields primary_ref(&pars, &grids, true);
      MomentsG g0_ref(&pars, &grids, 0);
      double t = 0.0;
      g0_ref.initialConditions(&t);
      post_ic_draws = sample_rand_draws();
    }
    Fields primary(&pars, &grids, true);
    MomentsG g0(&pars, &grids, 0);
    double t = 0.0;
    g0.initialConditions(&t);
    Diagnostics_KREHM diag(&pars, &grids, &geo, nullptr, nullptr);
    EXPECT_EQ(sample_rand_draws(), post_ic_draws)
        << "Diagnostics_KREHM with omega = false does not build fields_old and must not advance std::rand()";
  }

  {
    DeckFile restart_file(make_host_deck(
        32, 32, 4, 2, 4,
        "[Diagnostics]\n fluxes = false\n omega = true\n fields = false\n moments = false\n free_energy = false\n"
        "[KREHM]\n krehm = true\n random_gaussian = true\n"));
    Parameters pars(0, 1, MPI_COMM_WORLD);
    pars.parallel_io = false;
    pars.get_nml_vars(restart_file.name());
    pars.restart = true;
    Grids grids(&pars);
    S_alpha_geo geo(&pars, &grids);

    std::srand(4242);
    const std::vector<int> expected_restart_draws = sample_rand_draws();
    std::srand(4242);
    Diagnostics_KREHM diag(&pars, &grids, &geo, nullptr, nullptr);
    EXPECT_EQ(sample_rand_draws(), expected_restart_draws)
        << "restart = true must skip random_gaussian RNG draws on fields_old, matching base 8d3f196b";
  }
}

TEST(M5AllocGatesHost, SolverGkGatesNbarTmpAndUsesLatchedSpaceInFieldSolveAndDestructor) {
  for (bool use_nccl : {true, false}) {
    const std::string deck_text = make_host_deck(
        8, 8, 4, 2, 4,
        std::string("[Physics]\n beta = 0.01\n fapar = 1.0\n fbpar = 1.0\n[Expert]\n use_NCCL = ") +
            (use_nccl ? "true\n" : "false\n"));

    // Single-rank: nbar allocated once in expected space, nbar_tmp == nullptr, freed cleanly even if use_NCCL flips.
    {
      DeckFile file(deck_text);
      Parameters pars(0, 1, MPI_COMM_WORLD);
      pars.get_nml_vars(file.name());
      ASSERT_EQ(pars.use_NCCL, use_nccl);
      Grids grids(&pars);
      S_alpha_geo geo(&pars, &grids);
      const size_t nbar_bytes = 3u * sizeof(cuComplex) * grids.NakyNakxNz;
      MomentsG g0(&pars, &grids, 0);
      MomentsG g1(&pars, &grids, 1);
      MomentsG* G_arr[2] = {&g0, &g1};
      Fields fields(&pars, &grids, true);

      const RuntimeBaseline base = snapshot_rt();
      {
        Solver_GK solver(&pars, &grids, &geo);
        ASSERT_NE(solver.nbar, nullptr);
        EXPECT_EQ(solver.nbar_tmp, nullptr);
        if (use_nccl) {
          EXPECT_EQ(g_rt.pinned_mallocs - base.pinned_mallocs, 0u);
        } else {
          EXPECT_EQ(g_rt.pinned_mallocs - base.pinned_mallocs, 1u);
          EXPECT_EQ(g_rt.pinned_bytes_allocated - base.pinned_bytes_allocated, nbar_bytes);
        }
        solver.nbar[0] = make_cuComplex(3.5f, -1.25f);
        solver.nbar[3 * grids.NakyNakxNz - 1] = make_cuComplex(-0.75f, 2.0f);
        const size_t syncs_before_solve = g_rt.stream0_syncs;
        const size_t memset_async_before_solve = g_rt.memset_async_calls;
        pars.use_NCCL = !use_nccl;
        solver.fieldSolve(G_arr, &fields);
        EXPECT_EQ(g_rt.stream0_syncs - syncs_before_solve, 0u)
            << "single-rank fieldSolve must not stall the host with cudaStreamSynchronize(0) (use_NCCL="
            << use_nccl << ")";
        EXPECT_EQ(g_rt.memset_async_calls - memset_async_before_solve, 1u)
            << "single-rank fieldSolve must zero nbar asynchronously via cudaMemsetAsync (use_NCCL="
            << use_nccl << ")";
        EXPECT_EQ(solver.nbar[0].x, 0.0f);
        EXPECT_EQ(solver.nbar[0].y, 0.0f);
        EXPECT_EQ(solver.nbar[3 * grids.NakyNakxNz - 1].x, 0.0f);
        EXPECT_EQ(solver.nbar[3 * grids.NakyNakxNz - 1].y, 0.0f);
      }
      expect_restored_to_baseline(base);
    }

    // Multi-rank (nprocs = 2, a species split): nbar, and with NCCL nbar_tmp, allocated in expected space, fieldSolve()
    // honors latched nbar_pinned_ even after pars.use_NCCL is mutated, waits on the host for stream 0 before the host
    // MPI_Allreduce on MPI and not at all after the NCCL reduction, and ~Solver_GK() frees both with matching
    // allocator.
    {
      DeckFile file(deck_text);
      Parameters pars(0, 2, MPI_COMM_WORLD);
      pars.get_nml_vars(file.name());
      ASSERT_EQ(pars.use_NCCL, use_nccl);
      Grids grids(&pars);
      ASSERT_EQ(grids.Nspecies, 1);
      S_alpha_geo geo(&pars, &grids);
      const size_t nbar_bytes = 3u * sizeof(cuComplex) * grids.NakyNakxNz;

      MomentsG g0(&pars, &grids, grids.is_lo);
      MomentsG* G_arr[1] = {&g0};
      Fields fields(&pars, &grids, true);

      const RuntimeBaseline base = snapshot_rt();
      {
        Solver_GK solver(&pars, &grids, &geo);
        ASSERT_NE(solver.nbar, nullptr);
        if (use_nccl) {
          ASSERT_NE(solver.nbar_tmp, nullptr);
          EXPECT_EQ(g_rt.pinned_mallocs - base.pinned_mallocs, 0u);
        } else {
          // FS-27: the host MPI reduction sums the pinned nbar in place; no staging buffer
          EXPECT_EQ(solver.nbar_tmp, nullptr);
          EXPECT_EQ(g_rt.pinned_mallocs - base.pinned_mallocs, 1u);
          EXPECT_EQ(g_rt.pinned_bytes_allocated - base.pinned_bytes_allocated, nbar_bytes);
        }
        const size_t syncs_before_solve = g_rt.stream0_syncs;
        const size_t other_syncs_before_solve = g_rt.nondefault_stream_syncs;
        const size_t device_syncs_before_solve = g_rt.device_syncs;
        const size_t event_syncs_before_solve = g_rt.event_syncs;
        const size_t memset_async_before_solve = g_rt.memset_async_calls;
        const size_t allreduces_before_solve = g_rt.mpi_allreduces;
        const size_t early_allreduces_before_solve = g_rt.mpi_allreduces_before_host_wait;
        pars.use_NCCL = !use_nccl;
        solver.fieldSolve(G_arr, &fields);
        EXPECT_EQ(g_rt.memset_async_calls - memset_async_before_solve, 1u)
            << "multi-rank fieldSolve must zero nbar asynchronously via cudaMemsetAsync (use_NCCL="
            << use_nccl << ")";
        if (use_nccl) {
          EXPECT_EQ(g_rt.stream0_syncs - syncs_before_solve, 0u)
              << "multi-rank fieldSolve over NCCL must not call cudaStreamSynchronize(0) after the reduction: stream 0 "
                 "orders the field kernels, and MomentsG::sync() orders the next ghost exchange";
          EXPECT_EQ(g_rt.mpi_allreduces - allreduces_before_solve, 0u)
              << "multi-rank fieldSolve over NCCL must not call the host MPI_Allreduce";
        } else {
          EXPECT_EQ(g_rt.stream0_syncs - syncs_before_solve, 1u)
              << "multi-rank fieldSolve over MPI must call cudaStreamSynchronize(0) exactly once";
          EXPECT_EQ(g_rt.mpi_allreduces - allreduces_before_solve, 1u)
              << "multi-rank fieldSolve over MPI must reduce nbar with one host MPI_Allreduce";
          EXPECT_EQ(g_rt.mpi_allreduces_before_host_wait - early_allreduces_before_solve, 0u)
              << "multi-rank fieldSolve over MPI must wait on the host for stream 0's writes of the pinned nbar "
                 "(zeroing and the density/current kernels) before the host MPI_Allreduce sums it in place (FS-27)";
        }
        EXPECT_EQ(g_rt.nondefault_stream_syncs - other_syncs_before_solve, 0u)
            << "multi-rank fieldSolve must not call cudaStreamSynchronize on any other stream (use_NCCL=" << use_nccl
            << ")";
        EXPECT_EQ(g_rt.device_syncs - device_syncs_before_solve, 0u)
            << "multi-rank fieldSolve must not call cudaDeviceSynchronize (use_NCCL=" << use_nccl << ")";
        EXPECT_EQ(g_rt.event_syncs - event_syncs_before_solve, 0u)
            << "multi-rank fieldSolve must not call cudaEventSynchronize (use_NCCL=" << use_nccl << ")";
        if (use_nccl) {
          EXPECT_EQ(g_rt.nccl_allreduce_calls - base.nccl_allreduce_calls, 1u)
              << "fieldSolve must follow latched !nbar_pinned_ (NCCL) after pars.use_NCCL flip";
          EXPECT_EQ(g_rt.nccl_broadcast_calls - base.nccl_broadcast_calls, 1u);
        } else {
          EXPECT_EQ(g_rt.nccl_allreduce_calls - base.nccl_allreduce_calls, 0u)
              << "fieldSolve must follow latched nbar_pinned_ (MPI) and never pass pinned buffers to NCCL";
          EXPECT_EQ(g_rt.nccl_broadcast_calls - base.nccl_broadcast_calls, 0u);
        }
        EXPECT_EQ(g_rt.nccl_space_errors, 0u);
      }
      expect_restored_to_baseline(base);
    }
  }
}

// Solver_KREHM::fieldSolve on two ranks broadcasts the moments over NCCL on stream 0 whatever use_NCCL says, and
// leaves the host free afterwards on both paths (the reason: Solver_GK::fieldSolve's comment). KREHM decks have one
// species (nspecies = 1), so two ranks split its Hermite moments.
TEST(M5AllocGatesHost, SolverKrehmMultiRankFieldSolveBroadcastsWithoutHostSync) {
  for (bool use_nccl : {true, false}) {
    DeckFile file(make_host_deck(8, 8, 4, 2, 4, std::string("[KREHM]\n krehm = true\n[Expert]\n use_NCCL = ") +
                                                    (use_nccl ? "true\n" : "false\n"), 1));
    Parameters pars(0, 2, MPI_COMM_WORLD);
    pars.get_nml_vars(file.name());
    ASSERT_TRUE(pars.krehm);
    ASSERT_EQ(pars.use_NCCL, use_nccl);
    Grids grids(&pars);
    ASSERT_EQ(grids.nprocs, 2);
    ASSERT_EQ(grids.iproc_m, 0);
    MomentsG g0(&pars, &grids, grids.is_lo);
    MomentsG* G_arr[1] = {&g0};
    Fields fields(&pars, &grids, true);

    const RuntimeBaseline base = snapshot_rt();
    {
      Solver_KREHM solver(&pars, &grids);
      const size_t stream0_syncs_before = g_rt.stream0_syncs;
      const size_t other_syncs_before = g_rt.nondefault_stream_syncs;
      const size_t device_syncs_before = g_rt.device_syncs;
      const size_t event_syncs_before = g_rt.event_syncs;
      solver.fieldSolve(G_arr, &fields);
      EXPECT_EQ(g_rt.nccl_broadcast_calls - base.nccl_broadcast_calls, 1u)
          << "multi-rank KREHM fieldSolve must broadcast the moments once (use_NCCL=" << use_nccl << ")";
      EXPECT_EQ(g_rt.nccl_allreduce_calls - base.nccl_allreduce_calls, 0u);
      EXPECT_EQ(g_rt.stream0_syncs - stream0_syncs_before, 0u)
          << "multi-rank KREHM fieldSolve must not call cudaStreamSynchronize(0) after the broadcast (use_NCCL="
          << use_nccl << ")";
      EXPECT_EQ(g_rt.nondefault_stream_syncs - other_syncs_before, 0u)
          << "multi-rank KREHM fieldSolve must not call cudaStreamSynchronize on any other stream";
      EXPECT_EQ(g_rt.device_syncs - device_syncs_before, 0u)
          << "multi-rank KREHM fieldSolve must not call cudaDeviceSynchronize";
      EXPECT_EQ(g_rt.event_syncs - event_syncs_before, 0u)
          << "multi-rank KREHM fieldSolve must not call cudaEventSynchronize";
      EXPECT_EQ(g_rt.nccl_space_errors, 0u);
    }
    expect_restored_to_baseline(base);
  }
}

// One stage of a multi-rank step on rank 0 of two, as RK3 runs it: a stage update of G on stream 0, the field solve,
// then G's ghost exchange (MomentsG::sync).
void run_stage_solve_sync(MomentsG& g, MomentsG* G_arr[], Solver& solver, Fields& fields) {
  const size_t work_before = g_rt.ordered_work;
  g.add_scaled(1.0, &g, 0.5, &g);
  EXPECT_GT(g_rt.ordered_work, work_before)
      << "the interposer must see the stage update's kernel launch on stream 0, or the ordering checks are void";
  solver.fieldSolve(G_arr, &fields);
  g.sync();
}

// The host MPI ordering oracle: over MPI (use_NCCL = false) on a Hermite split, MPI_Send and MPI_Recv read and write
// G's device memory from the host, so every one of them must come after a host wait that covers all earlier stream-0
// work: the stage update of G and the field solve's copies and kernels. KREHM's field solve has no host wait of its
// own on this path, so only MomentsG::syncMPI can provide it. nhermite 4 takes syncMPI's general branch (2 moments per
// rank), nhermite 2 its one-moment branch (Nm_glob == nprocs_m with two ghost planes).
// The predicate is deliberately stricter than the hazard, which is the writes of G alone: an interposer cannot see
// which buffers a kernel writes, so it requires all earlier stream-0 work drained, the field kernels that write phi and
// apar included. The GkMpi...Write cases below check the hazard itself.
TEST(M5AllocGatesHost, KrehmMpiGhostExchangeWaitsOnHostForStream0WorkBeforeHostMpi) {
  for (int nm : {4, 2}) {
    DeckFile file(make_host_deck(8, 8, 4, 2, nm, "[KREHM]\n krehm = true\n[Expert]\n use_NCCL = false\n", 1));
    Parameters pars(0, 2, MPI_COMM_WORLD);
    pars.get_nml_vars(file.name());
    ASSERT_TRUE(pars.krehm);
    ASSERT_FALSE(pars.use_NCCL);
    Grids grids(&pars);
    ASSERT_EQ(grids.nprocs_m, 2) << "two ranks of KREHM's one species split the Hermite moments";
    ASSERT_EQ(grids.iproc_m, 0);
    ASSERT_EQ(grids.Nm_glob == grids.nprocs_m, nm == 2);
    const RuntimeBaseline base = snapshot_rt();
    {
      MomentsG g0(&pars, &grids, grids.is_lo);
      ASSERT_TRUE(g0.exchanges_ghosts());
      MomentsG* G_arr[1] = {&g0};
      Fields fields(&pars, &grids, true);
      Solver_KREHM solver(&pars, &grids);
      const size_t sends_before = g_rt.mpi_sends;
      const size_t recvs_before = g_rt.mpi_recvs;
      const size_t early_before = g_rt.mpi_p2p_before_host_wait;
      const size_t nccl_p2p_before = g_rt.nccl_p2p_calls;
      run_stage_solve_sync(g0, G_arr, solver, fields);
      EXPECT_EQ(g_rt.mpi_sends - sends_before, 1u) << "rank 0 of 2 sends its upper planes to rank 1 (nhermite " << nm
                                                   << ")";
      EXPECT_EQ(g_rt.mpi_recvs - recvs_before, 1u) << "rank 0 of 2 receives rank 1's lower planes (nhermite " << nm
                                                   << ")";
      EXPECT_EQ(g_rt.mpi_p2p_before_host_wait - early_before, 0u)
          << "MomentsG::syncMPI must wait on the host for all earlier stream-0 work, which includes the stage update "
             "of G, before each host MPI_Send/MPI_Recv of G's device memory (nhermite " << nm << ")";
      EXPECT_EQ(g_rt.nccl_p2p_calls - nccl_p2p_before, 0u) << "use_NCCL = false must not exchange ghosts over NCCL";
    }
    expect_restored_to_baseline(base);
  }
}

// The same oracle for GK on a Hermite split (one species, two ranks) over MPI, after the field solve's own host wait
// and MPI_Allreduce. That wait drains the stage update of G, so what is pending at sync() is the field kernels, which
// do not write G: this case checks the strict predicate, not a hazard on G.
TEST(M5AllocGatesHost, GkMpiGhostExchangeWaitsOnHostForStream0WorkBeforeHostMpi) {
  DeckFile file(make_host_deck(8, 8, 4, 2, 4, "[Expert]\n use_NCCL = false\n", 1));
  Parameters pars(0, 2, MPI_COMM_WORLD);
  pars.get_nml_vars(file.name());
  ASSERT_FALSE(pars.use_NCCL);
  Grids grids(&pars);
  ASSERT_EQ(grids.nprocs_m, 2) << "two ranks of one species split the Hermite moments";
  ASSERT_EQ(grids.iproc_m, 0);
  S_alpha_geo geo(&pars, &grids);
  const RuntimeBaseline base = snapshot_rt();
  {
    MomentsG g0(&pars, &grids, grids.is_lo);
    ASSERT_TRUE(g0.exchanges_ghosts());
    MomentsG* G_arr[1] = {&g0};
    Fields fields(&pars, &grids, true);
    Solver_GK solver(&pars, &grids, &geo);
    const size_t sends_before = g_rt.mpi_sends;
    const size_t allreduces_before = g_rt.mpi_allreduces;
    const size_t early_p2p_before = g_rt.mpi_p2p_before_host_wait;
    const size_t early_allreduces_before = g_rt.mpi_allreduces_before_host_wait;
    run_stage_solve_sync(g0, G_arr, solver, fields);
    EXPECT_EQ(g_rt.mpi_allreduces - allreduces_before, 1u) << "the GK field solve over MPI reduces nbar on the host";
    EXPECT_EQ(g_rt.mpi_allreduces_before_host_wait - early_allreduces_before, 0u)
        << "Solver_GK::fieldSolve must wait on the host for stream 0's writes of the pinned nbar before MPI_Allreduce";
    EXPECT_EQ(g_rt.mpi_sends - sends_before, 1u) << "rank 0 of 2 sends its upper planes to rank 1";
    EXPECT_EQ(g_rt.mpi_p2p_before_host_wait - early_p2p_before, 0u)
        << "MomentsG::syncMPI must wait on the host for all earlier stream-0 work (here the field kernels after the "
           "field solve's own wait) before each host MPI_Send/MPI_Recv of G's device memory";
  }
  expect_restored_to_baseline(base);
}

// The writes of G that reach syncMPI's host MPI with no other host wait: GK on a Hermite split (one species, two ranks)
// over MPI. Each case marks the write as guarded right after it, and the MPI hooks count every MPI_Send/MPI_Recv issued
// before the host has waited for that write: a CUDA-aware MPI would send planes still being written, or receive into
// planes before the write lands.
std::string gk_hermite_split_mpi_deck(const std::string& expert_extra = "") {
  return make_host_deck(8, 8, 4, 2, 4, "[Expert]\n use_NCCL = false\n" + expert_extra, 1);
}

// Marks all ordered work so far, which ends with a write of G, as the write the MPI hooks check.
void guard_write_of_G(size_t work_before_write) {
  ASSERT_GT(g_rt.ordered_work, work_before_write)
      << "the interposer must see the write of G on stream 0 or a blocking stream, or the check is void";
  g_rt.guarded_write = g_rt.ordered_work;
}

// no_fields = true: Solver_GK::fieldSolve zeroes phi and returns before its MPI path and its host wait, so the stage
// update of G reaches the next stage's sync() undrained.
TEST(M5AllocGatesHost, GkMpiNoFieldsStageUpdateOfGIsWaitedForBeforeHostMpi) {
  DeckFile file(gk_hermite_split_mpi_deck());
  Parameters pars(0, 2, MPI_COMM_WORLD);
  pars.get_nml_vars(file.name());
  pars.no_fields = true;  // a [Forcing] key; make_host_deck already writes an empty [Forcing] table
  ASSERT_FALSE(pars.use_NCCL);
  Grids grids(&pars);
  ASSERT_EQ(grids.nprocs_m, 2) << "two ranks of one species split the Hermite moments";
  ASSERT_EQ(grids.iproc_m, 0);
  S_alpha_geo geo(&pars, &grids);
  const RuntimeBaseline base = snapshot_rt();
  {
    MomentsG g0(&pars, &grids, grids.is_lo);
    ASSERT_TRUE(g0.exchanges_ghosts());
    MomentsG* G_arr[1] = {&g0};
    Fields fields(&pars, &grids, true);
    Solver_GK solver(&pars, &grids, &geo);
    const size_t work_before = g_rt.ordered_work;
    g0.add_scaled(1.0, &g0, 0.5, &g0);
    guard_write_of_G(work_before);
    solver.fieldSolve(G_arr, &fields);
    ASSERT_TRUE(guarded_write_pending()) << "the premise: with no_fields the field solve leaves the host free";
    const size_t sends_before = g_rt.mpi_sends;
    const size_t recvs_before = g_rt.mpi_recvs;
    const size_t early_before = g_rt.mpi_p2p_before_guarded_write_waited;
    g0.sync();
    EXPECT_EQ(g_rt.mpi_sends - sends_before, 1u) << "rank 0 of 2 sends its upper planes to rank 1";
    EXPECT_EQ(g_rt.mpi_recvs - recvs_before, 1u) << "rank 0 of 2 receives rank 1's lower planes";
    EXPECT_EQ(g_rt.mpi_p2p_before_guarded_write_waited - early_before, 0u)
        << "MomentsG::syncMPI must wait on the host for the stage update of G before each host MPI_Send/MPI_Recv of "
           "G's device memory; with no_fields no field-solve wait drains it";
    g_rt.guarded_write = 0;
  }
  expect_restored_to_baseline(base);
}

// Ketcheson10::advance copies G into G_q1 (MomentsG::copyFrom, an asynchronous copy on stream 0) and starts
// EulerStep with G_q1->sync(), with no field solve between them.
TEST(M5AllocGatesHost, GkMpiCopyFromIntoGIsWaitedForBeforeHostMpi) {
  DeckFile file(gk_hermite_split_mpi_deck());
  Parameters pars(0, 2, MPI_COMM_WORLD);
  pars.get_nml_vars(file.name());
  ASSERT_FALSE(pars.use_NCCL);
  Grids grids(&pars);
  ASSERT_EQ(grids.nprocs_m, 2) << "two ranks of one species split the Hermite moments";
  ASSERT_EQ(grids.iproc_m, 0);
  const RuntimeBaseline base = snapshot_rt();
  {
    MomentsG g(&pars, &grids, grids.is_lo);
    MomentsG g_q1(&pars, &grids, grids.is_lo);
    ASSERT_TRUE(g_q1.exchanges_ghosts());
    const size_t work_before = g_rt.ordered_work;
    g_q1.copyFrom(&g);
    guard_write_of_G(work_before);
    const size_t sends_before = g_rt.mpi_sends;
    const size_t recvs_before = g_rt.mpi_recvs;
    const size_t early_before = g_rt.mpi_p2p_before_guarded_write_waited;
    g_q1.sync();
    EXPECT_EQ(g_rt.mpi_sends - sends_before, 1u) << "rank 0 of 2 sends its upper planes to rank 1";
    EXPECT_EQ(g_rt.mpi_recvs - recvs_before, 1u) << "rank 0 of 2 receives rank 1's lower planes";
    EXPECT_EQ(g_rt.mpi_p2p_before_guarded_write_waited - early_before, 0u)
        << "MomentsG::syncMPI must wait on the host for copyFrom's copy into G before each host MPI_Send/MPI_Recv of "
           "G's device memory";
    g_rt.guarded_write = 0;
  }
  expect_restored_to_baseline(base);
}

// Nonlinear_GK (unfused, A_par): GradPerp's R2C on the blocking G_stream writes NL_apar's G, and
// NL_apar->sync(false, 1) exchanges one ghost plane at once. Only the record on the legacy stream, which covers the blocking streams' earlier
// work, orders that write before syncMPI's host MPI. With use_fft_callbacks the cuFFT execution alone writes G;
// without, a mask-and-scale kernel on G_stream does.
TEST(M5AllocGatesHost, GkMpiR2CIntoGOnBlockingStreamIsWaitedForBeforeHostMpi) {
  for (bool callbacks : {false, true}) {
    DeckFile file(gk_hermite_split_mpi_deck(callbacks ? " use_fft_callbacks = true\n" : ""));
    Parameters pars(0, 2, MPI_COMM_WORLD);
    pars.get_nml_vars(file.name());
    ASSERT_FALSE(pars.use_NCCL);
    ASSERT_EQ(pars.use_fft_callbacks, callbacks);
    Grids grids(&pars);
    ASSERT_EQ(grids.nprocs_m, 2) << "two ranks of one species split the Hermite moments";
    ASSERT_EQ(grids.iproc_m, 0);
    const RuntimeBaseline base = snapshot_rt();
    {
      cudaStream_t G_stream = nullptr;
      ASSERT_EQ(cudaStreamCreateWithFlags(&G_stream, cudaStreamDefault), cudaSuccess);
      {
        MomentsG nl_apar(&pars, &grids);
        ASSERT_TRUE(nl_apar.exchanges_ghosts());
        GradPerp grad_perp_G(&pars, &grids, grids.Nz * grids.Nl * grids.Nm,
                             element_count(grids.NxNycNz, grids.Nl, grids.Nm), G_stream);
        const size_t real_count = element_count(grids.NxNyNz, grids.Nl, grids.Nm);
        float* dG_dy = nullptr;
        ASSERT_EQ(cudaMalloc(reinterpret_cast<void**>(&dG_dy), sizeof(float) * real_count), cudaSuccess);
        std::fill_n(dG_dy, real_count, 1.0f);  // host memory here; the R2C stub wants finite nonzero input
        const size_t work_before = g_rt.ordered_work;
        grad_perp_G.R2C(dG_dy, nl_apar.G(), R2CStore::assign);
        guard_write_of_G(work_before);
        const size_t sends_before = g_rt.mpi_sends;
        const size_t recvs_before = g_rt.mpi_recvs;
        const size_t early_before = g_rt.mpi_p2p_before_guarded_write_waited;
        nl_apar.sync(false, 1);
        EXPECT_EQ(g_rt.mpi_sends - sends_before, 1u) << "rank 0 of 2 sends its upper plane to rank 1";
        EXPECT_EQ(g_rt.mpi_recvs - recvs_before, 1u) << "rank 0 of 2 receives rank 1's lower plane";
        EXPECT_EQ(g_rt.mpi_p2p_before_guarded_write_waited - early_before, 0u)
            << "MomentsG::syncMPI must wait on the host for the R2C's write of G on the blocking G_stream before each "
               "host MPI_Send/MPI_Recv of G's device memory (use_fft_callbacks=" << callbacks << ")";
        g_rt.guarded_write = 0;
        ASSERT_EQ(cudaFree(dG_dy), cudaSuccess);
      }
      ASSERT_EQ(cudaStreamDestroy(G_stream), cudaSuccess);
    }
    expect_restored_to_baseline(base);
  }
}

// Without a Hermite split (one rank; or two ranks splitting two species) sync() over MPI exchanges nothing, so it must
// leave the host free: syncMPI's host wait sits after its no-exchange return.
TEST(M5AllocGatesHost, MpiSyncWithoutHermiteSplitWaitsNeitherOnHostNorOnEvent) {
  for (int nprocs : {1, 2}) {
    DeckFile file(make_host_deck(8, 8, 4, 2, 4, "[Expert]\n use_NCCL = false\n", 2));
    Parameters pars(0, nprocs, MPI_COMM_WORLD);
    pars.get_nml_vars(file.name());
    ASSERT_FALSE(pars.use_NCCL);
    Grids grids(&pars);
    ASSERT_EQ(grids.nprocs_m, 1) << "no Hermite split (nprocs " << nprocs << ")";
    const RuntimeBaseline base = snapshot_rt();
    {
      MomentsG g0(&pars, &grids, grids.is_lo);
      ASSERT_FALSE(g0.exchanges_ghosts());
      g0.add_scaled(1.0, &g0, 0.5, &g0);
      const size_t stream0_syncs_before = g_rt.stream0_syncs;
      const size_t other_syncs_before = g_rt.nondefault_stream_syncs;
      const size_t device_syncs_before = g_rt.device_syncs;
      const size_t event_syncs_before = g_rt.event_syncs;
      const size_t waited_before = g_rt.ordered_waited;
      const size_t mpi_p2p_before = g_rt.mpi_sends + g_rt.mpi_recvs;
      g0.sync();
      EXPECT_EQ(g_rt.event_syncs - event_syncs_before, 0u)
          << "sync() without a Hermite split must not call cudaEventSynchronize (nprocs " << nprocs << ")";
      EXPECT_EQ(g_rt.stream0_syncs - stream0_syncs_before, 0u)
          << "sync() without a Hermite split must not call cudaStreamSynchronize(0) (nprocs " << nprocs << ")";
      EXPECT_EQ(g_rt.nondefault_stream_syncs - other_syncs_before, 0u)
          << "sync() without a Hermite split must not call cudaStreamSynchronize on any stream (nprocs " << nprocs
          << ")";
      EXPECT_EQ(g_rt.device_syncs - device_syncs_before, 0u)
          << "sync() without a Hermite split must not call cudaDeviceSynchronize (nprocs " << nprocs << ")";
      EXPECT_EQ(g_rt.ordered_waited, waited_before) << "sync() without a Hermite split must not wait on the host";
      EXPECT_EQ(g_rt.mpi_sends + g_rt.mpi_recvs, mpi_p2p_before) << "nothing to exchange, so no host MPI";
    }
    expect_restored_to_baseline(base);
  }
}

// Over NCCL (use_NCCL = true) the same exchange is ordered on the device: syncNCCL records exchange_ready on stream 0
// after all earlier stream-0 work and makes syncStream wait on it before the ncclSend/ncclRecv calls, which run on
// syncStream, with no host wait. This event is the only ordering of the stage update before the exchange.
TEST(M5AllocGatesHost, NcclGhostExchangeRunsOnSyncStreamAfterStream0WorkWithoutHostWait) {
  DeckFile file(make_host_deck(8, 8, 4, 2, 4, "[KREHM]\n krehm = true\n", 1));
  Parameters pars(0, 2, MPI_COMM_WORLD);
  pars.get_nml_vars(file.name());
  ASSERT_TRUE(pars.use_NCCL);
  Grids grids(&pars);
  ASSERT_EQ(grids.nprocs_m, 2);
  const RuntimeBaseline base = snapshot_rt();
  {
    MomentsG g0(&pars, &grids, grids.is_lo);
    ASSERT_TRUE(g0.exchanges_ghosts());
    MomentsG* G_arr[1] = {&g0};
    Fields fields(&pars, &grids, true);
    Solver_KREHM solver(&pars, &grids);
    const size_t group_starts_before = g_rt.nccl_group_starts;
    const size_t group_ends_before = g_rt.nccl_group_ends;
    const size_t p2p_before = g_rt.nccl_p2p_calls;
    const size_t on_stream0_before = g_rt.nccl_p2p_on_stream0;
    const size_t unordered_before = g_rt.nccl_p2p_unordered;
    const size_t mpi_p2p_before = g_rt.mpi_sends + g_rt.mpi_recvs;
    const size_t waited_before = g_rt.ordered_waited;
    run_stage_solve_sync(g0, G_arr, solver, fields);
    EXPECT_GE(g_rt.nccl_group_starts - group_starts_before, 1u) << "syncNCCL must exchange inside an NCCL group";
    EXPECT_EQ(g_rt.nccl_group_ends - group_ends_before, g_rt.nccl_group_starts - group_starts_before);
    EXPECT_EQ(g_rt.nccl_p2p_calls - p2p_before, 2u) << "rank 0 of 2 sends to and receives from rank 1 once each";
    EXPECT_EQ(g_rt.nccl_p2p_on_stream0 - on_stream0_before, 0u) << "the ghost exchange must run on syncStream";
    EXPECT_EQ(g_rt.nccl_p2p_unordered - unordered_before, 0u)
        << "syncNCCL must record exchange_ready on stream 0 after the stage update and the field solve, and make "
           "syncStream wait on it before the ncclSend/ncclRecv; syncStream is non-blocking, so nothing else orders the "
           "exchange after the writes of G";
    EXPECT_EQ(g_rt.ordered_waited, waited_before) << "the NCCL path must order the exchange without a host wait";
    EXPECT_EQ(g_rt.mpi_sends + g_rt.mpi_recvs, mpi_p2p_before) << "use_NCCL = true must not call host MPI";
  }
  expect_restored_to_baseline(base);
}

}  // namespace

int main(int argc, char* argv[]) {
  setenv("CUDA_VISIBLE_DEVICES", "", 1);
  setenv("ROCR_VISIBLE_DEVICES", "", 1);
  ::testing::InitGoogleTest(&argc, argv);
  MPI_Init(&argc, &argv);
  gx_init_file_io();
  const int status = RUN_ALL_TESTS();
  MPI_Finalize();
  return status;
}
#endif  // !__CUDA_ARCH__ && !__HIP_DEVICE_COMPILE__
