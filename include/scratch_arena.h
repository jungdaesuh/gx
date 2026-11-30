#pragma once
// Phase-scoped device scratch arena (U7-03 / M2).
// Pools non-overlapping step-phase temporary device buffers (nlps, rhs, cfl_write) into one 256-byte-aligned slab:
// modules reserve byte counts in Pass 1 via PhaseCursor::reserve<T>, ScratchArena::allocate() allocates max(phases),
// and modules slice permanent device pointers in Pass 2 via PhaseCursor::alloc<T>.
//
// Stream-ordering invariant: nlps, rhs, and cfl_write share the same slab bytes and must never overlap on the device.
// - Eager steps rely on CUDA/HIP's legacy default stream (0) synchronizing implicitly with the blocking
//   (cudaStreamDefault) side streams Nonlinear_GK::G_stream, Nonlinear_GK::f_stream, and GradParallelLinked::stream[c].
// - Captured steps (StepGraph) rely on explicit fork/join event edges (Nonlinear_GK::fork_streams/join_streams and
//   GradParallelLinked::fork_classes/join_classes), plus cudaGraphLaunch on stream 0 against cfl_write diagnostics.
// Building with --default-stream per-thread (CUDA_API_PER_THREAD_DEFAULT_STREAM) or changing those side streams to
// cudaStreamNonBlocking breaks non-overlap silently (wrong numbers, no crash). test_m2_scratch_arena_host's
// stream-sequence check rejects a non-blocking side stream and a missing fork/join edge, but it treats stream 0 as a
// fence, so it cannot see a per-thread default-stream build: such a build first needs explicit cross-phase events in
// the stepper's phase order (cfl_write -> nlps -> rhs -> ... -> cfl_write in the base order; cfl_write -> rhs -> nlps
// -> rhs -> ... -> cfl_write where RungeKutta3::stage_end_in_nl() runs the linear term first), then GX_ARENA_POISON=1
// runs and the bitwise gates.
//
// Overrun checking: PhaseCursor packs 256-byte slices contiguously with no unmapped guard pages between intra-phase
// buffers; run compute-sanitizer bounds/overrun checks on the standalone (PhaseCursor* == nullptr) module constructors.
// Top half is plain C++17 (tested under ASan/UBSan in unit_tests/src/test_scratch_arena.cpp).
#include <algorithm>
#include <cctype>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#if defined(__CUDACC__) || defined(__HIPCC__)
#include <mpi.h>
#endif

inline constexpr std::size_t kScratchAlign = 256;
inline constexpr int kScratchPoisonByte = 0xff; // 0xffffffff float / 0xffffffffffffffff double = IEEE-754 quiet NaN

enum class ScratchPhase : int {
  nlps = 0,
  rhs = 1,
  cfl_write = 2,
  kCount = 3,
};

[[noreturn]] inline void scratch_abort(const char* msg)
{
  std::fprintf(stderr, "ScratchArena fatal invariant violation: %s\n", msg);
  std::fflush(stderr);
#if defined(__CUDACC__) || defined(__HIPCC__)
  int mpi_initialized = 0;
  int mpi_finalized = 0;
  if (MPI_Initialized(&mpi_initialized) == MPI_SUCCESS && mpi_initialized &&
      MPI_Finalized(&mpi_finalized) == MPI_SUCCESS && !mpi_finalized) {
    int mpi_size = 1;
    if (MPI_Comm_size(MPI_COMM_WORLD, &mpi_size) == MPI_SUCCESS && mpi_size > 1) {
      MPI_Abort(MPI_COMM_WORLD, 1);
    }
  }
#endif
  std::abort();
}

inline std::size_t align_up_256(std::size_t bytes)
{
  constexpr std::size_t mask = kScratchAlign - 1;
  if (bytes > std::numeric_limits<std::size_t>::max() - mask) {
    scratch_abort("align_up_256 byte count overflow");
  }
  return (bytes + mask) & ~mask;
}

inline std::size_t scratch_checked_bytes(std::size_t count, std::size_t elem_bytes)
{
  if (elem_bytes > 0 && count > std::numeric_limits<std::size_t>::max() / elem_bytes) {
    scratch_abort("scratch_checked_bytes count * elem_bytes overflow");
  }
  return align_up_256(count * elem_bytes);
}

inline bool scratch_ascii_iequals(const char* a, const char* b)
{
  while (*a != '\0' && *b != '\0') {
    const int ca = std::tolower(static_cast<unsigned char>(*a));
    const int cb = std::tolower(static_cast<unsigned char>(*b));
    if (ca != cb) return false;
    ++a;
    ++b;
  }
  return *a == '\0' && *b == '\0';
}

inline bool scratch_arena_poison_requested(const char* env_val)
{
  if (env_val == nullptr || env_val[0] == '\0') return false;
  if (scratch_ascii_iequals(env_val, "0") || scratch_ascii_iequals(env_val, "false") ||
      scratch_ascii_iequals(env_val, "off") || scratch_ascii_iequals(env_val, "no")) {
    return false;
  }
  if (scratch_ascii_iequals(env_val, "1") || scratch_ascii_iequals(env_val, "true") ||
      scratch_ascii_iequals(env_val, "on") || scratch_ascii_iequals(env_val, "yes")) {
    return true;
  }
  scratch_abort("invalid GX_ARENA_POISON value (expected 0/1/false/true/off/on/no/yes)");
}

// Monotonic 256-byte-aligned cursor for a single execution phase.
// Default-constructed in Pass-1 sizing mode (reserve<T>); rebound in Pass-2 slicing mode (alloc<T>) once the
// backing slab is allocated, and sealed after Pass 2 (seal()) to assert exact consumption of reserved capacity.
class PhaseCursor {
 public:
  PhaseCursor() = default;

  PhaseCursor(unsigned char* base, std::size_t capacity)
      : base_(base), capacity_(capacity), offset_(0), sizing_(false), sealed_(false)
  {
    if (capacity_ > 0 && (base_ == nullptr || (reinterpret_cast<std::uintptr_t>(base_) % kScratchAlign) != 0)) {
      scratch_abort("PhaseCursor base pointer must be non-null and 256-byte aligned when capacity > 0");
    }
  }

  std::size_t used() const { return offset_; }
  std::size_t capacity() const { return capacity_; }

  template <typename T>
  void reserve(std::size_t count)
  {
    static_assert(alignof(T) <= kScratchAlign, "type alignment exceeds kScratchAlign");
    if (!sizing_) scratch_abort("PhaseCursor::reserve called outside Pass-1 sizing mode");
    const std::size_t aligned = scratch_checked_bytes(count, sizeof(T));
    if (aligned > std::numeric_limits<std::size_t>::max() - offset_) {
      scratch_abort("PhaseCursor::reserve byte offset overflow");
    }
    offset_ += aligned;
  }

  template <typename T>
  T* alloc(std::size_t count)
  {
    static_assert(alignof(T) <= kScratchAlign, "type alignment exceeds kScratchAlign");
    if (sizing_) scratch_abort("PhaseCursor::alloc called in Pass-1 sizing mode");
    if (sealed_) scratch_abort("PhaseCursor::alloc called after PhaseCursor::seal");
    if (count == 0) return nullptr;
    const std::size_t aligned = scratch_checked_bytes(count, sizeof(T));
    if (aligned > capacity_ - offset_) {
      scratch_abort("PhaseCursor::alloc exceeded reserved phase capacity");
    }
    T* ptr = reinterpret_cast<T*>(base_ + offset_);
    offset_ += aligned;
    return ptr;
  }

  void seal(int phase_index = -1)
  {
    if (sizing_) scratch_abort("PhaseCursor::seal called in Pass-1 sizing mode");
    if (sealed_) scratch_abort("PhaseCursor::seal called twice");
    if (offset_ != capacity_) {
      char msg[128];
      if (phase_index >= 0) {
        std::snprintf(msg, sizeof(msg), "phase %d Pass-2 used (%zu B) != reserved (%zu B)", phase_index, offset_,
                      capacity_);
      } else {
        std::snprintf(msg, sizeof(msg), "PhaseCursor Pass-2 used (%zu B) != reserved (%zu B)", offset_, capacity_);
      }
      scratch_abort(msg);
    }
    sealed_ = true;
  }

 private:
  unsigned char* base_ = nullptr;
  std::size_t capacity_ = 0;
  std::size_t offset_ = 0;
  bool sizing_ = true;
  bool sealed_ = false;
};

#if defined(__CUDACC__) || defined(__HIPCC__)
#include "get_error.h"

// Single RAII device allocation shared across disjoint execution phases (nlps, rhs, cfl_write).
// Outlives all consumer modules so sliced device pointers stay constant from startup through teardown.
class ScratchArena {
 public:
  ScratchArena() : poison_enabled_(scratch_arena_poison_requested(std::getenv("GX_ARENA_POISON"))) {}
  explicit ScratchArena(bool poison_override) : poison_enabled_(poison_override) {}

  ~ScratchArena()
  {
    if (slab_ != nullptr) {
      (void)cudaFree(slab_);
    }
  }

  ScratchArena(const ScratchArena&) = delete;
  ScratchArena& operator=(const ScratchArena&) = delete;

  PhaseCursor& cursor(ScratchPhase phase)
  {
    return cursors_[phase_index(phase)];
  }

  std::size_t phase_bytes(ScratchPhase phase) const
  {
    const int idx = phase_index(phase);
    return allocated_ ? cursors_[idx].capacity() : cursors_[idx].used();
  }

  std::size_t phase_used_bytes(ScratchPhase phase) const
  {
    return cursors_[phase_index(phase)].used();
  }

  std::size_t slab_bytes() const { return slab_bytes_; }
  const unsigned char* slab() const { return slab_; }

  void allocate()
  {
    if (allocated_) scratch_abort("ScratchArena::allocate called twice");
    slab_bytes_ = 0;
    std::size_t reserved[static_cast<int>(ScratchPhase::kCount)]{};
    for (int i = 0; i < static_cast<int>(ScratchPhase::kCount); ++i) {
      reserved[i] = cursors_[i].used();
      slab_bytes_ = std::max(slab_bytes_, reserved[i]);
    }
    if (slab_bytes_ > 0) {
      (void)checkCuda(cudaMalloc(reinterpret_cast<void**>(&slab_), slab_bytes_));
    }
    for (int i = 0; i < static_cast<int>(ScratchPhase::kCount); ++i) {
      cursors_[i] = PhaseCursor(slab_, reserved[i]);
    }
    allocated_ = true;
    poison_async(0);
  }

  // Verifies that Pass-2 module construction consumed 100% of every phase's Pass-1 reservation and locks cursors.
  void seal()
  {
    if (!allocated_) scratch_abort("ScratchArena::seal called before allocate()");
    if (sealed_) scratch_abort("ScratchArena::seal called twice");
    for (int i = 0; i < static_cast<int>(ScratchPhase::kCount); ++i) {
      cursors_[i].seal(i);
    }
    sealed_ = true;
  }

  // Fills the entire slab with 0xff (IEEE-754 float/double quiet NaN) when poisoning is enabled
  // (GX_ARENA_POISON=1/true/on/yes or ScratchArena(true)); no-op otherwise.
  void poison_async(cudaStream_t stream = 0)
  {
    if (!poison_enabled_ || !allocated_ || slab_bytes_ == 0) return;
    (void)checkCuda(cudaMemsetAsync(slab_, kScratchPoisonByte, slab_bytes_, stream));
  }

 private:
  static int phase_index(ScratchPhase phase)
  {
    const int idx = static_cast<int>(phase);
    if (idx < 0 || idx >= static_cast<int>(ScratchPhase::kCount)) {
      scratch_abort("ScratchArena::phase_index out of range");
    }
    return idx;
  }

  PhaseCursor cursors_[static_cast<int>(ScratchPhase::kCount)]{};
  unsigned char* slab_ = nullptr;
  std::size_t slab_bytes_ = 0;
  bool allocated_ = false;
  bool sealed_ = false;
  bool poison_enabled_ = false;
};

// Slices count elements from scratch when non-null; otherwise allocates standalone device memory via cudaMalloc
// (and zeroes it when zero_standalone is true). Pair with free_if_unowned in the destructor.
template <typename T>
inline T* alloc_scratch_or_device(PhaseCursor* scratch, std::size_t count, bool zero_standalone = false)
{
  if (scratch != nullptr) return scratch->alloc<T>(count);
  if (count == 0) return nullptr;
  if (count > std::numeric_limits<std::size_t>::max() / sizeof(T)) {
    scratch_abort("alloc_scratch_or_device count * sizeof(T) overflow");
  }
  const std::size_t bytes = count * sizeof(T);
  T* ptr = nullptr;
  (void)checkCuda(cudaMalloc(reinterpret_cast<void**>(&ptr), bytes));
  if (zero_standalone) {
    (void)checkCuda(cudaMemset(ptr, 0, bytes));
  }
  return ptr;
}

template <typename T>
inline void free_if_unowned(T* ptr, bool scratch_owned)
{
  if (ptr != nullptr && !scratch_owned) {
    (void)cudaFree(ptr);
  }
}
#endif
