// Host-runnable allocation, initial-condition, RNG-stream, and launch-sequence contract tests for M1
// (ALG-SPACE-06 + B7: uniform compact Nakx x Naky spectral storage), runnable with CUDA_VISIBLE_DEVICES="":
//   1. Grids (Nx=64, Ny=64, Nz=16, Nl=4, Nm=8, Ns=2): Nakx == 43, Naky == 22, NakyNakx == 946, NakyNakxNz == 15136,
//      size_G == sizeof(cuComplex) * 15136 * 32 (3,874,816 B, not padded 8,650,752 B), while device FFT coordinate
//      arrays kx (64 * 4 B) and ky (33 * 4 B) keep full FFT dimensions.
//   2. MomentsG, Fields, Geometry (S_alpha_geo), Solver_GK, GOldMoments, Diagnostics_GK, AllSpectraCalcs /
//      SpectraCalc_kxkyt, and Reduction<float> allocate compact NakyNakxNz / NakyNakx / Nakx byte sizes and extents,
//      whereas GradPerp::tmp (standalone, Nonlinear_GK::grad_perp_f shared with Diagnostics_GK FieldsXY/MomentsDiagnostic,
//      and Nonlinear_GK ScratchPhase::nlps / cfl_write) allocates/reserves padded NxNycNz * slabs * sizeof(cuComplex) bytes.
//   3. MomentsG::initialConditions and Forcing setup validation: init_single translates active user-facing FFT indices
//      (ikx_single, iky_single) into compact slots (active positive, active negative, zonal conjugate pair, and (0, 0)
//      single-slot without base GX's 1-element OOB write) while refusing masked/OOB modes with exit(1); KzForcing,
//      KzForcingImpulse, genForcing, and HeliInjForcing likewise refuse masked/OOB forcing_index and forcing_k2max at
//      construction; and multi-mode !init_single (!gaussian_init and gaussian_init) places non-zonal ky > 0 negative-kx
//      modes into compact Nakx - i slots without heap overflow.
//   4. Fields::init_random_gaussian consumes the exact base std::rand() count (Nx + 1) * Nyc whether allocate_apar_ext
//      is true or false, and writes exact active-mode Gaussian amplitudes into compact apar_ext (NakyNakxNz * 8 B).
//   5. GradPerp launch sequence: C2R / dxC2R / dyC2R pad compact input into GradPerp::tmp on dGk (or dG_dx_ntft) before
//      cufftExecC2R (C2R and dxC2R with ky0_hermitian_project on tmp in between, FS-51R), and R2C executes cufftExecR2C into GradPerp::tmp followed by grad_perp_pack_r2c (callbacks=true)
//      or mask_and_scale_kernel (callbacks=false) into compact output on dGk_compact.
//   6. MomentsGRestartRoundTripAndDomainChangeCompactMapping: Diagnostics_GK::restart_write and MomentsG::restart_read
//      round-trip compact (Naky, Nakx, Nz, Nl, Nm) restart NetCDF files across !domain_change and upsampled
//      domain_change (including signed negative-kx -> compact Nakx - |kx| mapping without NC_EEDGE or OOB).
//   7. MomentsGSyncMpiLargeByteCountChunkedWithoutInt32Truncation: MomentsG::syncMPI chunks > 4 GiB ghost slabs
//      into <= 1 GiB MPI_BYTE slices across both the general and Nm_glob == nprocs_m && m_ghost == 2 paths without
//      narrowing size_t byte counts to 32-bit int.
//   8. FusedNLStageEndAndRk3StageOrderCompactContract: FusedNL::to_spectral_stage_end (B2e + M1) dispatches 6 distinct
//      stage-end kx_forward_kernel instantiations ({rebuild, add, final} x {by-value, device-pointer}) on compact
//      (Naky, Nakx) launch grids and StageEndArg pointers/coefficients, and RungeKutta3::advance with
//      stage_end_in_nl() == true executes linear-first stage ordering into compact MomentsG buffers with zero
//      standalone stage-end kernel launches while refusing real-space fallback, multi-rank, ExB shear, and forcing.
//
// Interposes cudart/HIP runtime, cuBLAS/hipBLAS, cuFFT/hipFFT, NCCL/RCCL, and MPI_Send/MPI_Recv
// entry points statically (zero dlopen/dlsym) so real production GX translation units execute on CPU with
// CUDA_VISIBLE_DEVICES="".
#include <sys/mman.h>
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
#include "nl_fused.h"
#include "solver.h"
#include "timestepper.h"
#include "forcing.h"
#include "exb.h"
#include "diagnostics.h"
#include "spectra_calc.h"
#include "reductions.h"
#include "grad_perp.h"
#include "g_old_moments.h"
#include "scratch_arena.h"
#include "compact_modes.h"
#include "element_count.h"
#include "device_funcs.h"

#if !defined(__CUDA_ARCH__) && !defined(__HIP_DEVICE_COMPILE__)
namespace {

template <typename Fn>
void expect_exit_1_with_message(Fn&& fn, const std::string& want_substr, const std::string& context,
                                const std::string& want_substr2 = "")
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
      << context << " missing message substring '" << want_substr << "' in output: " << captured;
  if (!want_substr2.empty()) {
    EXPECT_NE(captured.find(want_substr2), std::string::npos)
        << context << " missing second message substring '" << want_substr2 << "' in output: " << captured;
  }
}

enum class MemSpace { Device, PinnedHost };

struct AllocRecord {
  size_t bytes = 0;
  size_t padded_bytes = 0;
  MemSpace space = MemSpace::Device;
  bool mmap_backed = false;
  bool fresh_zero = false;
};

struct CopyRecord {
  void* dst = nullptr;
  const void* src = nullptr;
  size_t bytes = 0;
};

enum class OpEventKind {
  KernelLaunch,
  FftC2R,
  FftR2C,
  MemsetAsync,
};

struct OpEventRecord {
  OpEventKind kind = OpEventKind::KernelLaunch;
  const void* func = nullptr;
  dim3 grid{1, 1, 1};
  dim3 block{1, 1, 1};
  uintptr_t stream = 0;
  cufftHandle fft_plan{};
  const void* ptr0 = nullptr;
  const void* ptr1 = nullptr;
  const void* ptr2 = nullptr;
  size_t bytes_arg = 0;
  int int_arg = 0;
  int store_mode = -1;
};

struct StageEndArgValMirror {
  rk_arith::Scaled2 add;
  rk_arith::Scaled2 k;
  const float2* l;
  float2* r1;
  const float2* d;
};

struct StageEndArgPtrMirror {
  const rk_arith::Scaled2* add;
  const rk_arith::Scaled2* k;
  const float2* l;
  float2* r1;
  const float2* d;
};

struct StageEndLaunchRecord {
  size_t op_index = 0;
  const void* func = nullptr;
  dim3 grid{1, 1, 1};
  dim3 block{1, 1, 1};
  uintptr_t stream = 0;
  const void* in = nullptr;
  const void* res = nullptr;
  int nyc = 0;
  int naky = 0;
  int nz = 0;
  unsigned int total_slabs = 0;
  int store_mode = -1;
  const void* g0 = nullptr;
  bool on_device = false;
  rk_arith::Scaled2 add_val{};
  rk_arith::Scaled2 k_val{};
  const rk_arith::Scaled2* add_ptr = nullptr;
  const rk_arith::Scaled2* k_ptr = nullptr;
  const void* l = nullptr;
  const void* r1 = nullptr;
  const void* d = nullptr;
};

struct RuntimeTracker {
  size_t device_mallocs = 0;
  size_t pinned_mallocs = 0;
  size_t device_bytes_allocated = 0;
  size_t live_device_bytes = 0;
  size_t live_pinned_bytes = 0;
  size_t unknown_frees = 0;
  size_t space_mismatch_frees = 0;
  size_t invalid_stream_destroys = 0;
  size_t invalid_event_destroys = 0;
  size_t invalid_blas_destroys = 0;
  size_t memset_space_errors = 0;
  size_t memset_async_space_errors = 0;
  size_t memcpy_space_errors = 0;
  size_t nccl_space_errors = 0;
  std::map<void*, AllocRecord> live_allocs;
  std::vector<std::pair<void*, size_t>> device_alloc_log;
  std::vector<CopyRecord> h2d_copies;
  std::vector<CopyRecord> d2h_copies;
  bool capture_reduction_stages = false;
  std::vector<reduction_detail::Stage> reduction_stages;
  bool record_ops = false;
  std::vector<OpEventRecord> op_events;
  std::set<const void*> stage_end_val_funcs;
  std::set<const void*> stage_end_ptr_funcs;
  std::vector<StageEndLaunchRecord> stage_end_launches;
  std::set<cudaStream_t> live_streams;
  std::set<cudaEvent_t> live_events;
  std::set<ncclComm_t> live_comms;
  std::set<cublasHandle_t> live_blas_handles;
  std::set<cufftHandle> live_fft_plans;
  std::map<cufftHandle, cudaStream_t> fft_plan_streams;
  uintptr_t next_handle = 0x70000;
#if defined(__HIPCC__)
  uintptr_t next_fft_plan = 400;
#else
  cufftHandle next_fft_plan = 400;
#endif
};

RuntimeTracker g_rt;

struct RuntimeBaseline {
  size_t live_device_bytes;
  size_t live_pinned_bytes;
  size_t live_allocs_count;
  size_t live_streams_count;
  size_t live_events_count;
  size_t live_comms_count;
  size_t live_fft_plans_count;
  size_t live_blas_handles_count;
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
  };
}

void expect_no_rt_errors()
{
  EXPECT_EQ(g_rt.unknown_frees, 0u);
  EXPECT_EQ(g_rt.space_mismatch_frees, 0u);
  EXPECT_EQ(g_rt.invalid_stream_destroys, 0u);
  EXPECT_EQ(g_rt.invalid_event_destroys, 0u);
  EXPECT_EQ(g_rt.invalid_blas_destroys, 0u);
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
}

constexpr size_t kLargeMmapThreshold = size_t{64} << 20;

void* record_alloc(size_t size, MemSpace space)
{
  if (size > kLargeMmapThreshold) {
    const long ps_raw = sysconf(_SC_PAGESIZE);
    const size_t page_sz = (ps_raw > 0) ? static_cast<size_t>(ps_raw) : 4096u;
    const size_t padded = ((size + page_sz - 1) / page_sz) * page_sz;
    void* p = mmap(nullptr, padded, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    if (p == MAP_FAILED || p == nullptr) return nullptr;
    g_rt.live_allocs[p] = AllocRecord{size, padded, space, /*mmap_backed=*/true, /*fresh_zero=*/true};
    if (space == MemSpace::Device) {
      g_rt.device_mallocs++;
      g_rt.device_bytes_allocated += size;
      g_rt.live_device_bytes += size;
      g_rt.device_alloc_log.emplace_back(p, size);
    } else {
      g_rt.pinned_mallocs++;
      g_rt.live_pinned_bytes += size;
    }
    return p;
  }
  const size_t padded = std::max<size_t>(256, ((size + 255) / 256) * 256);
  void* p = nullptr;
  if (posix_memalign(&p, 256, padded) != 0 || p == nullptr) return nullptr;
  std::memset(p, (space == MemSpace::Device) ? 0x5A : 0x00, padded);
  g_rt.live_allocs[p] = AllocRecord{size, padded, space, /*mmap_backed=*/false, /*fresh_zero=*/false};
  if (space == MemSpace::Device) {
    g_rt.device_mallocs++;
    g_rt.device_bytes_allocated += size;
    g_rt.live_device_bytes += size;
    g_rt.device_alloc_log.emplace_back(p, size);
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
  const bool is_mmap = it->second.mmap_backed;
  const size_t padded = it->second.padded_bytes;
  g_rt.live_allocs.erase(it);
  if (is_mmap) {
    munmap(ptr, padded);
  } else {
    std::free(ptr);
  }
  return true;
}

void mark_alloc_touched(void* ptr)
{
  if (!ptr) return;
  auto it = g_rt.live_allocs.upper_bound(ptr);
  if (it == g_rt.live_allocs.begin()) return;
  --it;
  const uintptr_t base = reinterpret_cast<uintptr_t>(it->first);
  const uintptr_t cur = reinterpret_cast<uintptr_t>(ptr);
  if (cur >= base && static_cast<size_t>(cur - base) <= it->second.bytes) {
    it->second.fresh_zero = false;
  }
}

void perform_host_memset(void* dst, int value, size_t count)
{
  if (!dst || count == 0) return;
  auto it = g_rt.live_allocs.upper_bound(dst);
  if (it != g_rt.live_allocs.begin()) {
    --it;
    const uintptr_t base = reinterpret_cast<uintptr_t>(it->first);
    const uintptr_t cur = reinterpret_cast<uintptr_t>(dst);
    if (cur >= base && static_cast<size_t>(cur - base) <= it->second.bytes) {
      if (it->second.mmap_backed && it->second.fresh_zero && static_cast<unsigned char>(value) == 0u) {
        return;  // anonymous mmap pages are already kernel-zeroed; keep physical RSS at 0 B
      }
      it->second.fresh_zero = false;
    }
  }
  std::memset(dst, value, count);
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

size_t alloc_bytes_of(const void* ptr)
{
  auto it = g_rt.live_allocs.find(const_cast<void*>(ptr));
  return (it != g_rt.live_allocs.end()) ? it->second.bytes : 0u;
}

bool check_memset_target(const void* ptr, size_t count)
{
  if (!check_device_slice(ptr, count)) {
    g_rt.memset_space_errors++;
    return false;
  }
  return true;
}

bool check_memset_async_target(const void* ptr, size_t count)
{
  if (!check_alloc_slice(ptr, count, /*allow_pinned=*/true)) {
    g_rt.memset_async_space_errors++;
    return false;
  }
  return true;
}

bool check_memcpy_bounds(const void* dst, const void* src, size_t count, bool dst_dev, bool src_dev,
                         bool allow_uva = false)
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

void run_host_setval_complex(void** args)
{
  cuComplex* f = *static_cast<cuComplex* const*>(args[0]);
  const cuComplex val = *static_cast<const cuComplex*>(args[1]);
  const int n = *static_cast<const int*>(args[2]);
  if (n <= 0) return;
  if (!check_device_slice(f, static_cast<size_t>(n) * sizeof(cuComplex))) {
    g_rt.memcpy_space_errors++;
    return;
  }
  for (int i = 0; i < n; ++i) f[i] = val;
}

void run_host_setval_float(void** args)
{
  float* f = *static_cast<float* const*>(args[0]);
  const float val = *static_cast<const float*>(args[1]);
  const int n = *static_cast<const int*>(args[2]);
  if (n <= 0) return;
  if (!check_device_slice(f, static_cast<size_t>(n) * sizeof(float))) {
    g_rt.memcpy_space_errors++;
    return;
  }
  for (int i = 0; i < n; ++i) f[i] = val;
}

struct HostMaskDims {
  bool active = false;
  int naky = 0;
  int nakx = 0;
  int nz = 0;
  int nmoms = 0;
};

HostMaskDims g_mask_dims;

void run_host_maskG(void** args)
{
  if (!g_mask_dims.active) return;
  cuComplex* g = *static_cast<cuComplex* const*>(args[0]);
  const size_t total = static_cast<size_t>(g_mask_dims.naky) * static_cast<size_t>(g_mask_dims.nakx) *
                       static_cast<size_t>(g_mask_dims.nz) * static_cast<size_t>(g_mask_dims.nmoms);
  if (!check_device_slice(g, total * sizeof(cuComplex))) {
    g_rt.memcpy_space_errors++;
    return;
  }
  const size_t plane = static_cast<size_t>(g_mask_dims.naky) * static_cast<size_t>(g_mask_dims.nakx);
  const size_t planes = static_cast<size_t>(g_mask_dims.nz) * static_cast<size_t>(g_mask_dims.nmoms);
  for (size_t p = 0; p < planes; ++p) {
    g[p * plane] = make_cuComplex(0.0f, 0.0f);
  }
}

void handle_kernel_launch(const void* func, dim3 grid, dim3 block, void** args, cudaStream_t stream)
{
  if (g_rt.capture_reduction_stages && args != nullptr) {
    g_rt.reduction_stages.push_back(*static_cast<const reduction_detail::Stage*>(args[1]));
  }
  if (args != nullptr) {
    if (func == reinterpret_cast<const void*>(static_cast<void (*)(cuComplex*, cuComplex, int)>(&setval))) {
      run_host_setval_complex(args);
    } else if (func == reinterpret_cast<const void*>(static_cast<void (*)(float*, float, int)>(&setval))) {
      run_host_setval_float(args);
    } else if (func == reinterpret_cast<const void*>(&maskG)) {
      run_host_maskG(args);
    }
  }

  if (!g_rt.record_ops) return;
  OpEventRecord ev;
  ev.kind = OpEventKind::KernelLaunch;
  ev.func = func;
  ev.grid = grid;
  ev.block = block;
  ev.stream = reinterpret_cast<uintptr_t>(stream);
  if (args != nullptr) {
    if (func == reinterpret_cast<const void*>(&grad_perp_pad_c2r)) {
      ev.ptr0 = *static_cast<cuComplex* const*>(args[0]);
      ev.ptr1 = *static_cast<const cuComplex* const*>(args[1]);
      ev.int_arg = *static_cast<const int*>(args[2]);
    } else if (func == reinterpret_cast<const void*>(&grad_perp_pack_r2c) ||
               func == reinterpret_cast<const void*>(&mask_and_scale_kernel)) {
      ev.ptr0 = *static_cast<cuComplex* const*>(args[0]);
      ev.ptr1 = *static_cast<const cuComplex* const*>(args[1]);
      ev.int_arg = *static_cast<const int*>(args[2]);
      ev.store_mode = static_cast<int>(*static_cast<const R2CStore*>(args[3]));
    } else if (func == reinterpret_cast<const void*>(&ikx_kernel) ||
               func == reinterpret_cast<const void*>(&iky_kernel)) {
      ev.ptr0 = *static_cast<cuComplex* const*>(args[0]);
      ev.ptr1 = *static_cast<const cuComplex* const*>(args[1]);
      ev.ptr2 = *static_cast<const float* const*>(args[2]);
      ev.int_arg = *static_cast<const int*>(args[3]);
    } else if (func == reinterpret_cast<const void*>(&ikxstar_kernel)) {
      ev.ptr0 = *static_cast<cuComplex* const*>(args[0]);
      ev.ptr1 = *static_cast<const cuComplex* const*>(args[1]);
      ev.ptr2 = *static_cast<const double* const*>(args[2]);
      ev.int_arg = *static_cast<const int*>(args[3]);
    } else if (func == reinterpret_cast<const void*>(&iKx_mult_ntft)) {
      ev.ptr0 = *static_cast<cuComplex* const*>(args[0]);
      ev.ptr1 = *static_cast<const cuComplex* const*>(args[1]);
      ev.ptr2 = *static_cast<const cuComplex* const*>(args[2]);
      ev.int_arg = *static_cast<const int*>(args[3]);
    } else if (func == reinterpret_cast<const void*>(&ky0_hermitian_project)) {
      ev.ptr0 = *static_cast<cuComplex* const*>(args[0]);
      ev.bytes_arg = *static_cast<const size_t*>(args[1]);  // the batch of padded (Nx, Nyc) half-spectra
    } else if (func == reinterpret_cast<const void*>(&calc_phiavgdenom)) {
      ev.ptr0 = *static_cast<float* const*>(args[0]);
    } else if (func == reinterpret_cast<const void*>(static_cast<void (*)(cuComplex*, cuComplex, int)>(&setval))) {
      ev.ptr0 = *static_cast<cuComplex* const*>(args[0]);
      ev.int_arg = *static_cast<const int*>(args[2]);
    }

    const bool is_end_val = g_rt.stage_end_val_funcs.count(func) != 0;
    const bool is_end_ptr = g_rt.stage_end_ptr_funcs.count(func) != 0;
    if (is_end_val || is_end_ptr) {
      StageEndLaunchRecord rec;
      rec.op_index = g_rt.op_events.size();
      rec.func = func;
      rec.grid = grid;
      rec.block = block;
      rec.stream = reinterpret_cast<uintptr_t>(stream);
      rec.in = *static_cast<const float2* const*>(args[0]);
      rec.res = *static_cast<float2* const*>(args[1]);
      rec.nyc = *static_cast<const int*>(args[4]);
      rec.naky = *static_cast<const int*>(args[5]);
      rec.nz = *static_cast<const int*>(args[6]);
      rec.total_slabs = *static_cast<const unsigned int*>(args[7]);
      rec.store_mode = static_cast<int>(*static_cast<const R2CStore*>(args[9]));
      rec.g0 = *static_cast<const float2* const*>(args[10]);
      rec.on_device = is_end_ptr;
      if (is_end_val) {
        const StageEndArgValMirror& m = *static_cast<const StageEndArgValMirror*>(args[11]);
        rec.add_val = m.add;
        rec.k_val = m.k;
        rec.l = m.l;
        rec.r1 = m.r1;
        rec.d = m.d;
      } else {
        const StageEndArgPtrMirror& m = *static_cast<const StageEndArgPtrMirror*>(args[11]);
        rec.add_ptr = m.add;
        rec.k_ptr = m.k;
        rec.l = m.l;
        rec.r1 = m.r1;
        rec.d = m.d;
      }
      g_rt.stage_end_launches.push_back(rec);
    }
  }
  g_rt.op_events.push_back(ev);
}

struct MpiP2PRecord {
  bool is_send = false;
  const void* buf = nullptr;
  int count = 0;
  int peer = -1;
  int tag = -1;
  uint64_t first_u64 = 0;
  uint64_t last_u64 = 0;
};

struct MpiP2PTracker {
  bool active = false;
  size_t bad_datatype = 0;
  size_t bad_count = 0;
  size_t bad_slice = 0;
  std::vector<MpiP2PRecord> ops;
  std::map<std::pair<int, int>, std::vector<std::pair<uint64_t, uint64_t>>> recv_sentinels;
};

MpiP2PTracker g_mpi_p2p;

}  // namespace

extern "C" {

int MPI_Send(const void* buf, int count, MPI_Datatype datatype, int dest, int tag, MPI_Comm comm)
{
  if (!g_mpi_p2p.active) {
    return PMPI_Send(buf, count, datatype, dest, tag, comm);
  }
  if (datatype != MPI_BYTE) g_mpi_p2p.bad_datatype++;
  if (count < 0) {
    g_mpi_p2p.bad_count++;
    return MPI_ERR_COUNT;
  }
  const size_t nbytes = static_cast<size_t>(count);
  if (!check_device_slice(buf, nbytes)) {
    g_mpi_p2p.bad_slice++;
    return MPI_ERR_BUFFER;
  }
  uint64_t first_w = 0, last_w = 0;
  if (nbytes >= sizeof(uint64_t)) {
    const char* p = static_cast<const char*>(buf);
    std::memcpy(&first_w, p, sizeof(uint64_t));
    std::memcpy(&last_w, p + (nbytes - sizeof(uint64_t)), sizeof(uint64_t));
  }
  g_mpi_p2p.ops.push_back(MpiP2PRecord{true, buf, count, dest, tag, first_w, last_w});
  return MPI_SUCCESS;
}

int MPI_Recv(void* buf, int count, MPI_Datatype datatype, int source, int tag, MPI_Comm comm, MPI_Status* status)
{
  if (!g_mpi_p2p.active) {
    return PMPI_Recv(buf, count, datatype, source, tag, comm, status);
  }
  if (datatype != MPI_BYTE) g_mpi_p2p.bad_datatype++;
  if (count < 0) {
    g_mpi_p2p.bad_count++;
    return MPI_ERR_COUNT;
  }
  const size_t nbytes = static_cast<size_t>(count);
  if (!check_device_slice(buf, nbytes)) {
    g_mpi_p2p.bad_slice++;
    return MPI_ERR_BUFFER;
  }
  uint64_t first_w = 0, last_w = 0;
  auto qit = g_mpi_p2p.recv_sentinels.find({source, tag});
  if (qit != g_mpi_p2p.recv_sentinels.end() && !qit->second.empty()) {
    first_w = qit->second.front().first;
    last_w = qit->second.front().second;
    qit->second.erase(qit->second.begin());
    if (nbytes >= sizeof(uint64_t)) {
      mark_alloc_touched(buf);
      char* p = static_cast<char*>(buf);
      std::memcpy(p, &first_w, sizeof(uint64_t));
      std::memcpy(p + (nbytes - sizeof(uint64_t)), &last_w, sizeof(uint64_t));
    }
  }
  if (status && status != MPI_STATUS_IGNORE) {
    *status = MPI_Status{};
    status->MPI_SOURCE = source;
    status->MPI_TAG = tag;
    status->MPI_ERROR = MPI_SUCCESS;
  }
  g_mpi_p2p.ops.push_back(MpiP2PRecord{false, buf, count, source, tag, first_w, last_w});
  return MPI_SUCCESS;
}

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

ncclResult_t ncclSend(const void* sendbuff, size_t count, ncclDataType_t datatype, int, ncclComm_t, cudaStream_t)
{
  if (!check_device_slice(sendbuff, count * nccl_elem_bytes(datatype))) {
    g_rt.nccl_space_errors++;
    return ncclInvalidArgument;
  }
  return ncclSuccess;
}

ncclResult_t ncclRecv(void* recvbuff, size_t count, ncclDataType_t datatype, int, ncclComm_t, cudaStream_t)
{
  if (!check_device_slice(recvbuff, count * nccl_elem_bytes(datatype))) {
    g_rt.nccl_space_errors++;
    return ncclInvalidArgument;
  }
  return ncclSuccess;
}

ncclResult_t ncclAllReduce(const void* sendbuff, void* recvbuff, size_t count, ncclDataType_t datatype, ncclRedOp_t,
                           ncclComm_t, cudaStream_t)
{
  const size_t bytes = count * nccl_elem_bytes(datatype);
  if (!check_device_slice(sendbuff, bytes) || !check_device_slice(recvbuff, bytes)) {
    g_rt.nccl_space_errors++;
    return ncclInvalidArgument;
  }
  if (sendbuff != recvbuff && bytes > 0) std::memcpy(recvbuff, sendbuff, bytes);
  return ncclSuccess;
}

ncclResult_t ncclBroadcast(const void* sendbuff, void* recvbuff, size_t count, ncclDataType_t datatype, int,
                           ncclComm_t, cudaStream_t)
{
  const size_t bytes = count * nccl_elem_bytes(datatype);
  if (!check_device_slice(sendbuff, bytes) || !check_device_slice(recvbuff, bytes)) {
    g_rt.nccl_space_errors++;
    return ncclInvalidArgument;
  }
  if (sendbuff != recvbuff && bytes > 0) std::memcpy(recvbuff, sendbuff, bytes);
  return ncclSuccess;
}

}  // extern "C"

#if defined(__HIPCC__)
namespace {
struct HipCallCfg {
  dim3 grid{1, 1, 1};
  dim3 block{1, 1, 1};
  size_t shmem = 0;
  hipStream_t stream = nullptr;
};
thread_local std::vector<HipCallCfg> g_hip_cfg_stack;
}  // namespace

extern "C" {

hipError_t hipGetDevice(int* device) { if (device) *device = 0; return hipSuccess; }
hipError_t hipSetDevice(int) { return hipSuccess; }
hipError_t hipGetDeviceCount(int* count) { if (count) *count = 1; return hipSuccess; }
hipError_t hipDeviceReset(void) { return hipSuccess; }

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
  else if (attr == hipDeviceAttributeMaxThreadsPerBlock) *value = 1024;
  else if (attr == hipDeviceAttributeClockRate) *value = 1410000;
  else if (attr == hipDeviceAttributeComputeMode || attr == hipDeviceAttributeIntegrated) *value = 0;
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
hipError_t hipMalloc(void** ptr, size_t size)
{
  *ptr = record_alloc(size, MemSpace::Device);
  return *ptr ? hipSuccess : hipErrorMemoryAllocation;
}
hipError_t hipFree(void* ptr)
{
  return record_free(ptr, MemSpace::Device) ? hipSuccess : hipErrorInvalidValue;
}
hipError_t hipHostMalloc(void** ptr, size_t size, unsigned int)
{
  *ptr = record_alloc(size, MemSpace::PinnedHost);
  return *ptr ? hipSuccess : hipErrorMemoryAllocation;
}
hipError_t hipHostFree(void* ptr)
{
  return record_free(ptr, MemSpace::PinnedHost) ? hipSuccess : hipErrorInvalidValue;
}

hipError_t hipMemcpy(void* dst, const void* src, size_t count, hipMemcpyKind kind)
{
  if (kind == hipMemcpyHostToDevice) {
    if (!check_memcpy_bounds(dst, src, count, true, false)) return hipErrorInvalidValue;
    g_rt.h2d_copies.push_back(CopyRecord{dst, src, count});
  }
  if (kind == hipMemcpyDeviceToHost) {
    if (!check_memcpy_bounds(dst, src, count, false, true)) return hipErrorInvalidValue;
    g_rt.d2h_copies.push_back(CopyRecord{dst, src, count});
  }
  if (kind == hipMemcpyDeviceToDevice && !check_memcpy_bounds(dst, src, count, true, true, true)) {
    return hipErrorInvalidValue;
  }
  if (dst && src && count > 0) {
    mark_alloc_touched(dst);
    std::memcpy(dst, src, count);
  }
  return hipSuccess;
}

hipError_t hipMemcpyAsync(void* dst, const void* src, size_t count, hipMemcpyKind kind, hipStream_t)
{
  return hipMemcpy(dst, src, count, kind);
}

hipError_t hipMemcpyToSymbol(const void*, const void*, size_t, size_t, hipMemcpyKind) { return hipSuccess; }
hipError_t hipMemcpyFromSymbol(void* dst, const void*, size_t count, size_t, hipMemcpyKind)
{
  if (dst && count > 0) perform_host_memset(dst, 0, count);
  return hipSuccess;
}
hipError_t hipMemset(void* dst, int value, size_t count)
{
  if (!check_memset_target(dst, count)) return hipErrorInvalidValue;
  perform_host_memset(dst, value, count);
  return hipSuccess;
}
hipError_t hipMemsetAsync(void* dst, int value, size_t count, hipStream_t stream)
{
  if (!check_memset_async_target(dst, count)) return hipErrorInvalidValue;
  perform_host_memset(dst, value, count);
  if (g_rt.record_ops) {
    OpEventRecord ev;
    ev.kind = OpEventKind::MemsetAsync;
    ev.stream = reinterpret_cast<uintptr_t>(stream);
    ev.ptr0 = dst;
    ev.bytes_arg = count;
    ev.int_arg = value;
    g_rt.op_events.push_back(ev);
  }
  return hipSuccess;
}

hipError_t hipStreamCreateWithFlags(hipStream_t* pStream, unsigned int)
{
  hipStream_t s = reinterpret_cast<hipStream_t>(g_rt.next_handle += 8);
  *pStream = s;
  g_rt.live_streams.insert(s);
  return hipSuccess;
}
hipError_t hipStreamCreate(hipStream_t* pStream) { return hipStreamCreateWithFlags(pStream, 0); }
hipError_t hipStreamDestroy(hipStream_t stream)
{
  auto it = g_rt.live_streams.find(stream);
  if (it == g_rt.live_streams.end()) {
    g_rt.invalid_stream_destroys++;
    return hipErrorInvalidValue;
  }
  g_rt.live_streams.erase(it);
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
  if (it == g_rt.live_events.end()) {
    g_rt.invalid_event_destroys++;
    return hipErrorInvalidValue;
  }
  g_rt.live_events.erase(it);
  return hipSuccess;
}
hipError_t hipEventRecordWithFlags(hipEvent_t event, hipStream_t, unsigned int flags)
{
  if (flags & hipEventRecordExternal) return hipErrorIllegalState;
  if (g_rt.live_events.find(event) == g_rt.live_events.end()) return hipErrorInvalidValue;
  return hipSuccess;
}
hipError_t hipEventRecord(hipEvent_t event, hipStream_t stream)
{
  return hipEventRecordWithFlags(event, stream, 0);
}
hipError_t hipEventSynchronize(hipEvent_t event)
{
  if (g_rt.live_events.find(event) == g_rt.live_events.end()) return hipErrorInvalidValue;
  return hipSuccess;
}
hipError_t hipStreamWaitEvent(hipStream_t, hipEvent_t event, unsigned int)
{
  if (g_rt.live_events.find(event) == g_rt.live_events.end()) return hipErrorInvalidValue;
  return hipSuccess;
}
hipError_t hipStreamSynchronize(hipStream_t) { return hipSuccess; }
hipError_t hipDeviceSynchronize(void) { return hipSuccess; }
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
hipError_t hipLaunchKernel(const void* func, dim3 grid, dim3 block, void** args, size_t, hipStream_t stream)
{
  handle_kernel_launch(func, grid, block, args, stream);
  return hipSuccess;
}

hipblasStatus_t hipblasCreate(hipblasHandle_t* handle)
{
  *handle = reinterpret_cast<hipblasHandle_t>(g_rt.next_handle += 8);
  g_rt.live_blas_handles.insert(*handle);
  return HIPBLAS_STATUS_SUCCESS;
}
hipblasStatus_t hipblasDestroy(hipblasHandle_t handle)
{
  auto it = g_rt.live_blas_handles.find(handle);
  if (it == g_rt.live_blas_handles.end()) {
    g_rt.invalid_blas_destroys++;
    return HIPBLAS_STATUS_NOT_INITIALIZED;
  }
  g_rt.live_blas_handles.erase(it);
  return HIPBLAS_STATUS_SUCCESS;
}
hipblasStatus_t hipblasSetStream(hipblasHandle_t, hipStream_t)
{
  return HIPBLAS_STATUS_SUCCESS;
}
hipblasStatus_t hipblasSgemmStridedBatched(
    hipblasHandle_t, hipblasOperation_t, hipblasOperation_t,
    int, int, int, const float*, const float* A, int, long long,  // hipBLAS 3 (ROCm 7): long long strides
    const float* B, int, long long, const float*, float* C, int, long long, int)
{
  if (!check_device_slice(A, sizeof(float)) || !check_device_slice(B, sizeof(float)) ||
      !check_device_slice(C, sizeof(float))) {
    g_rt.memcpy_space_errors++;
    return HIPBLAS_STATUS_EXECUTION_FAILED;
  }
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
hipfftResult hipfftMakePlanMany(hipfftHandle, int, int*, int*, int, int, int*, int, int, hipfftType, int, size_t* ws)
{
  if (ws) *ws = 0;
  return HIPFFT_SUCCESS;
}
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
hipfftResult hipfftExecC2C(hipfftHandle, hipfftComplex* idata, hipfftComplex* odata, int)
{
  if (!check_device_slice(idata, sizeof(hipfftComplex)) || !check_device_slice(odata, sizeof(hipfftComplex))) {
    g_rt.memcpy_space_errors++;
    return HIPFFT_INVALID_VALUE;
  }
  return HIPFFT_SUCCESS;
}
hipfftResult hipfftExecR2C(hipfftHandle plan, hipfftReal* idata, hipfftComplex* odata)
{
  if (!check_device_slice(idata, sizeof(hipfftReal)) || !check_device_slice(odata, sizeof(hipfftComplex))) {
    g_rt.memcpy_space_errors++;
    return HIPFFT_INVALID_VALUE;
  }
  if (g_rt.record_ops) {
    OpEventRecord ev;
    ev.kind = OpEventKind::FftR2C;
    ev.fft_plan = plan;
    ev.stream = reinterpret_cast<uintptr_t>(g_rt.fft_plan_streams[plan]);
    ev.ptr0 = idata;
    ev.ptr1 = odata;
    g_rt.op_events.push_back(ev);
  }
  return HIPFFT_SUCCESS;
}
hipfftResult hipfftExecC2R(hipfftHandle plan, hipfftComplex* idata, hipfftReal* odata)
{
  if (!check_device_slice(idata, sizeof(hipfftComplex)) || !check_device_slice(odata, sizeof(hipfftReal))) {
    g_rt.memcpy_space_errors++;
    return HIPFFT_INVALID_VALUE;
  }
  if (g_rt.record_ops) {
    OpEventRecord ev;
    ev.kind = OpEventKind::FftC2R;
    ev.fft_plan = plan;
    ev.stream = reinterpret_cast<uintptr_t>(g_rt.fft_plan_streams[plan]);
    ev.ptr0 = idata;
    ev.ptr1 = odata;
    g_rt.op_events.push_back(ev);
  }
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
cudaError_t CUDARTAPI cudaDeviceReset(void) { return cudaSuccess; }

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
  *devPtr = record_alloc(size, MemSpace::Device);
  return *devPtr ? cudaSuccess : cudaErrorMemoryAllocation;
}
cudaError_t CUDARTAPI cudaFree(void* devPtr)
{
  return record_free(devPtr, MemSpace::Device) ? cudaSuccess : cudaErrorInvalidDevicePointer;
}
cudaError_t CUDARTAPI cudaMallocHost(void** ptr, size_t size)
{
  *ptr = record_alloc(size, MemSpace::PinnedHost);
  return *ptr ? cudaSuccess : cudaErrorMemoryAllocation;
}
cudaError_t CUDARTAPI cudaHostAlloc(void** ptr, size_t size, unsigned int)
{
  return cudaMallocHost(ptr, size);
}
cudaError_t CUDARTAPI cudaFreeHost(void* ptr)
{
  return record_free(ptr, MemSpace::PinnedHost) ? cudaSuccess : cudaErrorInvalidValue;
}

cudaError_t CUDARTAPI cudaMemcpy(void* dst, const void* src, size_t count, cudaMemcpyKind kind)
{
  if (kind == cudaMemcpyHostToDevice) {
    if (!check_memcpy_bounds(dst, src, count, true, false)) return cudaErrorInvalidValue;
    g_rt.h2d_copies.push_back(CopyRecord{dst, src, count});
  }
  if (kind == cudaMemcpyDeviceToHost) {
    if (!check_memcpy_bounds(dst, src, count, false, true)) return cudaErrorInvalidValue;
    g_rt.d2h_copies.push_back(CopyRecord{dst, src, count});
  }
  if (kind == cudaMemcpyDeviceToDevice && !check_memcpy_bounds(dst, src, count, true, true, true)) {
    return cudaErrorInvalidValue;
  }
  if (dst && src && count > 0) {
    mark_alloc_touched(dst);
    std::memcpy(dst, src, count);
  }
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaMemcpyAsync(void* dst, const void* src, size_t count, cudaMemcpyKind kind, cudaStream_t)
{
  return cudaMemcpy(dst, src, count, kind);
}

cudaError_t CUDARTAPI cudaMemcpyToSymbol(const void*, const void*, size_t, size_t, enum cudaMemcpyKind)
{
  return cudaSuccess;
}
cudaError_t CUDARTAPI cudaMemcpyFromSymbol(void* dst, const void*, size_t count, size_t, cudaMemcpyKind)
{
  if (dst && count > 0) perform_host_memset(dst, 0, count);
  return cudaSuccess;
}
cudaError_t CUDARTAPI cudaMemset(void* devPtr, int value, size_t count)
{
  if (!check_memset_target(devPtr, count)) return cudaErrorInvalidValue;
  perform_host_memset(devPtr, value, count);
  return cudaSuccess;
}
cudaError_t CUDARTAPI cudaMemsetAsync(void* devPtr, int value, size_t count, cudaStream_t stream)
{
  if (!check_memset_async_target(devPtr, count)) return cudaErrorInvalidValue;
  perform_host_memset(devPtr, value, count);
  if (g_rt.record_ops) {
    OpEventRecord ev;
    ev.kind = OpEventKind::MemsetAsync;
    ev.stream = reinterpret_cast<uintptr_t>(stream);
    ev.ptr0 = devPtr;
    ev.bytes_arg = count;
    ev.int_arg = value;
    g_rt.op_events.push_back(ev);
  }
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaStreamCreateWithFlags(cudaStream_t* pStream, unsigned int)
{
  cudaStream_t s = reinterpret_cast<cudaStream_t>(g_rt.next_handle += 8);
  *pStream = s;
  g_rt.live_streams.insert(s);
  return cudaSuccess;
}
cudaError_t CUDARTAPI cudaStreamCreate(cudaStream_t* pStream) { return cudaStreamCreateWithFlags(pStream, 0); }
cudaError_t CUDARTAPI cudaStreamDestroy(cudaStream_t stream)
{
  auto it = g_rt.live_streams.find(stream);
  if (it == g_rt.live_streams.end()) {
    g_rt.invalid_stream_destroys++;
    return cudaErrorInvalidResourceHandle;
  }
  g_rt.live_streams.erase(it);
  return cudaSuccess;
}
cudaError_t CUDARTAPI cudaStreamIsCapturing(cudaStream_t, enum cudaStreamCaptureStatus* pCaptureStatus)
{
  if (!pCaptureStatus) return cudaErrorInvalidValue;
  *pCaptureStatus = cudaStreamCaptureStatusNone;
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
  if (it == g_rt.live_events.end()) {
    g_rt.invalid_event_destroys++;
    return cudaErrorInvalidResourceHandle;
  }
  g_rt.live_events.erase(it);
  return cudaSuccess;
}
cudaError_t CUDARTAPI cudaEventRecordWithFlags(cudaEvent_t event, cudaStream_t, unsigned int flags)
{
  if (flags & cudaEventRecordExternal) return cudaErrorIllegalState;
  if (g_rt.live_events.find(event) == g_rt.live_events.end()) return cudaErrorInvalidResourceHandle;
  return cudaSuccess;
}
cudaError_t CUDARTAPI cudaEventRecord(cudaEvent_t event, cudaStream_t stream)
{
  return cudaEventRecordWithFlags(event, stream, 0);
}
cudaError_t CUDARTAPI cudaEventSynchronize(cudaEvent_t event)
{
  if (g_rt.live_events.find(event) == g_rt.live_events.end()) return cudaErrorInvalidResourceHandle;
  return cudaSuccess;
}
cudaError_t CUDARTAPI cudaStreamWaitEvent(cudaStream_t, cudaEvent_t event, unsigned int)
{
  if (g_rt.live_events.find(event) == g_rt.live_events.end()) return cudaErrorInvalidResourceHandle;
  return cudaSuccess;
}
cudaError_t CUDARTAPI cudaStreamSynchronize(cudaStream_t) { return cudaSuccess; }
cudaError_t CUDARTAPI cudaDeviceSynchronize(void) { return cudaSuccess; }
cudaError_t CUDARTAPI cudaGetLastError(void) { return cudaSuccess; }
cudaError_t CUDARTAPI cudaPeekAtLastError(void) { return cudaSuccess; }
cudaError_t CUDARTAPI cudaLaunchKernel(const void* func, dim3 grid, dim3 block, void** args, size_t,
                                       cudaStream_t stream)
{
  handle_kernel_launch(func, grid, block, args, stream);
  return cudaSuccess;
}

CUBLASAPI cublasStatus_t CUBLASWINAPI cublasCreate_v2(cublasHandle_t* handle)
{
  *handle = reinterpret_cast<cublasHandle_t>(g_rt.next_handle += 8);
  g_rt.live_blas_handles.insert(*handle);
  return CUBLAS_STATUS_SUCCESS;
}
CUBLASAPI cublasStatus_t CUBLASWINAPI cublasDestroy_v2(cublasHandle_t handle)
{
  auto it = g_rt.live_blas_handles.find(handle);
  if (it == g_rt.live_blas_handles.end()) {
    g_rt.invalid_blas_destroys++;
    return CUBLAS_STATUS_NOT_INITIALIZED;
  }
  g_rt.live_blas_handles.erase(it);
  return CUBLAS_STATUS_SUCCESS;
}
CUBLASAPI cublasStatus_t CUBLASWINAPI cublasSetStream_v2(cublasHandle_t, cudaStream_t)
{
  return CUBLAS_STATUS_SUCCESS;
}
CUBLASAPI cublasStatus_t CUBLASWINAPI cublasSgemmStridedBatched(
    cublasHandle_t, cublasOperation_t, cublasOperation_t,
    int, int, int, const float*, const float* A, int, long long int,
    const float* B, int, long long int, const float*, float* C, int, long long int, int)
{
  if (!check_device_slice(A, sizeof(float)) || !check_device_slice(B, sizeof(float)) ||
      !check_device_slice(C, sizeof(float))) {
    g_rt.memcpy_space_errors++;
    return CUBLAS_STATUS_EXECUTION_FAILED;
  }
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
cufftResult CUFFTAPI cufftMakePlanMany(cufftHandle, int, int*, int*, int, int, int*, int, int, cufftType, int,
                                       size_t* ws)
{
  if (ws) *ws = 0;
  return CUFFT_SUCCESS;
}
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
cufftResult CUFFTAPI cufftExecC2C(cufftHandle, cufftComplex* idata, cufftComplex* odata, int)
{
  if (!check_device_slice(idata, sizeof(cufftComplex)) || !check_device_slice(odata, sizeof(cufftComplex))) {
    g_rt.memcpy_space_errors++;
    return CUFFT_INVALID_VALUE;
  }
  return CUFFT_SUCCESS;
}
cufftResult CUFFTAPI cufftExecR2C(cufftHandle plan, cufftReal* idata, cufftComplex* odata)
{
  if (!check_device_slice(idata, sizeof(cufftReal)) || !check_device_slice(odata, sizeof(cufftComplex))) {
    g_rt.memcpy_space_errors++;
    return CUFFT_INVALID_VALUE;
  }
  if (g_rt.record_ops) {
    OpEventRecord ev;
    ev.kind = OpEventKind::FftR2C;
    ev.fft_plan = plan;
    ev.stream = reinterpret_cast<uintptr_t>(g_rt.fft_plan_streams[plan]);
    ev.ptr0 = idata;
    ev.ptr1 = odata;
    g_rt.op_events.push_back(ev);
  }
  return CUFFT_SUCCESS;
}
cufftResult CUFFTAPI cufftExecC2R(cufftHandle plan, cufftComplex* idata, cufftReal* odata)
{
  if (!check_device_slice(idata, sizeof(cufftComplex)) || !check_device_slice(odata, sizeof(cufftReal))) {
    g_rt.memcpy_space_errors++;
    return CUFFT_INVALID_VALUE;
  }
  if (g_rt.record_ops) {
    OpEventRecord ev;
    ev.kind = OpEventKind::FftC2R;
    ev.fft_plan = plan;
    ev.stream = reinterpret_cast<uintptr_t>(g_rt.fft_plan_streams[plan]);
    ev.ptr0 = idata;
    ev.ptr1 = odata;
    g_rt.op_events.push_back(ev);
  }
  return CUFFT_SUCCESS;
}

}  // extern "C"
#endif

namespace {

class DeckFile {
 public:
  explicit DeckFile(const std::string& body)
  {
    std::string dir_template = (std::filesystem::temp_directory_path() / "gx_test_m1h_XXXXXX").string();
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
  const std::string& stem() const { return stem_; }

 private:
  std::filesystem::path dir_;
  std::string stem_;
};

std::string make_host_deck(int nx, int ny, int nz, int nl, int nm, int nspecies, bool nonlinear_mode,
                           bool boltzmann_elec, bool write_fields = false, bool write_moms = false,
                           bool write_fluxes = false, const std::string& domain_extra = "",
                           const std::string& extra_sections = "", const std::string& physics_extra = "")
{
  std::string sp_block;
  if (nspecies == 1) {
    sp_block =
        "[species]\n z = [1.0]\n mass = [1.0]\n dens = [1.0]\n temp = [1.0]\n"
        " tprim = [2.5]\n fprim = [0.9]\n vnewk = [0.0]\n type = [\"ion\"]\n"
        "[Boltzmann]\n add_Boltzmann_species = " + std::string(boltzmann_elec ? "true" : "false") +
        "\n Boltzmann_type = \"electrons\"\n tau_fac = 1.0\n"
        "[Physics]\n nonlinear_mode = " + std::string(nonlinear_mode ? "true\n" : "false\n") + physics_extra;
  } else {
    sp_block =
        "[species]\n z = [1.0, -1.0]\n mass = [1.0, 2.7e-4]\n dens = [1.0, 1.0]\n temp = [1.0, 1.0]\n"
        " tprim = [2.5, 2.2]\n fprim = [0.9, 0.9]\n vnewk = [0.0, 0.0]\n type = [\"ion\", \"electron\"]\n"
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
         "[Time]\n dt = 0.04\n nstep = 4\n t_max = 10.0\n"
         "[Initialization]\n"
         "[Forcing]\n"
         "[Dissipation]\n coll_conservation = true\n"
         "[Geometry]\n geo_option = \"s-alpha\"\n qinp = 1.4\n shat = 0.8\n" +
         sp_block +
         "[Diagnostics]\n nwrite = 1\n nwrite_big = 1\n"
         " fluxes = " + std::string(write_fluxes ? "true" : "false") +
         "\n omega = false\n fields = " + std::string(write_fields ? "true" : "false") +
         "\n moments = " + std::string(write_moms ? "true" : "false") +
         "\n free_energy = true\n" + extra_sections;
}

// Contract 1: Grids (Nx=64, Ny=64, Nz=16, Nl=4, Nm=8, Ns=2) compact spectral counts & size_G vs full-FFT kx/ky.
TEST(M1CompactHost, GridsCompactDimensionsSizeGAndFftCoordinateByteSizes)
{
  const RuntimeBaseline base = snapshot_rt();
  {
    DeckFile file(make_host_deck(64, 64, 16, 4, 8, 2, /*nonlinear_mode=*/false, /*boltzmann_elec=*/false));
    Parameters pars(0, 1, MPI_COMM_WORLD);
    pars.parallel_io = false;
    pars.get_nml_vars(file.name());
    Grids grids(&pars);

    EXPECT_EQ(grids.Nx, 64);
    EXPECT_EQ(grids.Ny, 64);
    EXPECT_EQ(grids.Nyc, 33);
    EXPECT_EQ(grids.Nz, 16);
    EXPECT_EQ(grids.Nl, 4);
    EXPECT_EQ(grids.Nm, 8);
    EXPECT_EQ(grids.Nspecies, 2);

    EXPECT_EQ(grids.Nakx, 43);
    EXPECT_EQ(grids.Naky, 22);
    EXPECT_EQ(grids.NakyNakx, 946);
    EXPECT_EQ(grids.NakyNakxNz, 15136);
    EXPECT_EQ(grids.NxNyc, 2112);
    EXPECT_EQ(grids.NxNycNz, 33792);

    constexpr size_t kExpectedCompactSizeG = sizeof(cuComplex) * 15136ULL * 32ULL;  // 3,874,816 B
    constexpr size_t kLegacyPaddedSizeG = sizeof(cuComplex) * 33792ULL * 32ULL;     // 8,650,752 B
    EXPECT_EQ(kExpectedCompactSizeG, 3874816ULL);
    EXPECT_EQ(kLegacyPaddedSizeG, 8650752ULL);
    EXPECT_EQ(grids.size_G, kExpectedCompactSizeG)
        << "Grids::size_G must hold compact NakyNakxNz * Nl * Nm * sizeof(cuComplex), not padded 8,650,752 B";
    EXPECT_NE(grids.size_G, kLegacyPaddedSizeG);

    // Device coordinate arrays kx and ky keep full FFT dimensions (Nx * 4 B and Nyc * 4 B).
    EXPECT_EQ(alloc_bytes_of(grids.kx), 64ULL * sizeof(float));
    EXPECT_EQ(alloc_bytes_of(grids.th0), 64ULL * sizeof(float));
    EXPECT_EQ(alloc_bytes_of(grids.x), 64ULL * sizeof(float));
    EXPECT_EQ(alloc_bytes_of(grids.ky), 33ULL * sizeof(float));
    EXPECT_EQ(alloc_bytes_of(grids.kz), 16ULL * sizeof(float));
  }
  expect_clean_teardown(base);
}

// Contract 2: Exact cudaMalloc byte sizes across MomentsG, Fields, Geometry, Solver_GK, GOldMoments, Diagnostics_GK,
// AllSpectraCalcs / SpectraCalc_kxkyt, and padded GradPerp::tmp.
TEST(M1CompactHost, ModuleAllocationByteSizesCompactVsPaddedGradPerp)
{
  const RuntimeBaseline base = snapshot_rt();

  // Part A: 2-species EM nonlinear full stack on 64 x 64 x 16, Nl=4, Nm=8, Ns=2.
  {
    DeckFile file(make_host_deck(64, 64, 16, 4, 8, 2, /*nonlinear_mode=*/true, /*boltzmann_elec=*/false,
                                 /*write_fields=*/true, /*write_moms=*/true, /*write_fluxes=*/true));
    Parameters pars(0, 1, MPI_COMM_WORLD);
    pars.parallel_io = false;
    pars.get_nml_vars(file.name());
    Grids grids(&pars);
    ASSERT_EQ(grids.Nakx, 43);
    ASSERT_EQ(grids.Naky, 22);
    ASSERT_EQ(grids.NakyNakx, 946);
    ASSERT_EQ(grids.NakyNakxNz, 15136);
    ASSERT_EQ(grids.NxNycNz, 33792);

    S_alpha_geo geo(&pars, &grids);
    MomentsG g0(&pars, &grids, 0);
    MomentsG g1(&pars, &grids, 1);
    Fields fields(&pars, &grids, true);
    g_rt.device_alloc_log.clear();
    Solver_GK solver(&pars, &grids, &geo, nullptr);
    const std::vector<std::pair<void*, size_t>> solver_allocs = g_rt.device_alloc_log;
    GOldMoments g_old_2sp(&grids);
    Linear_GK linear(&pars, &grids, &geo, nullptr);
    Nonlinear_GK nonlinear(&pars, &grids, &geo, nullptr);
    Diagnostics_GK diag(&pars, &grids, &geo, &linear, &nonlinear, nullptr);

    const size_t compact_slab = static_cast<size_t>(grids.NakyNakxNz);   // 15,136
    const size_t padded_slab = static_cast<size_t>(grids.NxNycNz);       // 33,792

    // MomentsG::G_lm and named moment pointers.
    EXPECT_EQ(alloc_bytes_of(g0.G()), grids.size_G);
    EXPECT_EQ(alloc_bytes_of(g1.G()), grids.size_G);
    EXPECT_EQ(g0.upar_ptr - g0.dens_ptr, static_cast<ptrdiff_t>(compact_slab * static_cast<size_t>(grids.Nl)));
    EXPECT_EQ(g0.tprp_ptr - g0.dens_ptr, static_cast<ptrdiff_t>(compact_slab));

    // Fields: phi, apar, bpar are NakyNakxNz * 8 B.
    EXPECT_EQ(alloc_bytes_of(fields.phi), compact_slab * sizeof(cuComplex));
    EXPECT_EQ(alloc_bytes_of(fields.apar), compact_slab * sizeof(cuComplex));
    EXPECT_EQ(alloc_bytes_of(fields.bpar), compact_slab * sizeof(cuComplex));

    // Geometry: kperp2, omegad, cv_d, gb_d are NakyNakxNz * 4 B.
    EXPECT_EQ(alloc_bytes_of(geo.kperp2), compact_slab * sizeof(float));
    EXPECT_EQ(alloc_bytes_of(geo.omegad), compact_slab * sizeof(float));
    EXPECT_EQ(alloc_bytes_of(geo.cv_d), compact_slab * sizeof(float));
    EXPECT_EQ(alloc_bytes_of(geo.gb_d), compact_slab * sizeof(float));

    // Solver_GK (EM 2-species): nbar has 3 * NakyNakxNz * 8 B; 5 factor arrays have NakyNakxNz * 4 B.
    EXPECT_EQ(alloc_bytes_of(solver.nbar), 3ULL * compact_slab * sizeof(cuComplex));
    ASSERT_EQ(solver_allocs.size(), 6u);
    EXPECT_EQ(solver_allocs[0].first, solver.nbar);
    EXPECT_EQ(solver_allocs[0].second, 3ULL * compact_slab * sizeof(cuComplex));
    for (size_t i = 1; i < solver_allocs.size(); ++i) {
      EXPECT_EQ(solver_allocs[i].second, compact_slab * sizeof(float))
          << "Solver_GK factor array #" << i << " must allocate NakyNakxNz * sizeof(float)";
    }

    // GOldMoments: NakyNakxNz * Nl * 2 * Ns * 8 B.
    EXPECT_EQ(alloc_bytes_of(g_old_2sp.species_data(0)),
              compact_slab * static_cast<size_t>(grids.Nl) * 2ULL * static_cast<size_t>(grids.Nspecies) *
                  sizeof(cuComplex));
    EXPECT_EQ(g_old_2sp.species_data(1) - g_old_2sp.species_data(0),
              static_cast<ptrdiff_t>(compact_slab * static_cast<size_t>(grids.Nl) * 2ULL));

    // AllSpectraCalcs & k-dependent SpectraCalc_* classes: under M6-T, each Reduction<float> with n_in > 512
    // allocates its own partials_ buffer before SpectraCalc::allocate() allocates SpectraCalc::data LAST.
    NetCDF ncdf_spec(&pars, &grids, &geo, ".spec_probe.nc");
    const size_t ns = static_cast<size_t>(grids.Nspecies);
    auto last_data_bytes = [&](auto make_calc) -> size_t {
      g_rt.device_alloc_log.clear();
      auto calc = make_calc();
      (void)calc;
      return g_rt.device_alloc_log.empty() ? 0u : g_rt.device_alloc_log.back().second;
    };
    EXPECT_EQ(last_data_bytes([&] { return SpectraCalc_kxst(&grids, ncdf_spec.nc_dims); }),
              static_cast<size_t>(grids.Nakx) * ns * sizeof(float));
    EXPECT_EQ(last_data_bytes([&] { return SpectraCalc_kyst(&grids, ncdf_spec.nc_dims); }),
              static_cast<size_t>(grids.Naky) * ns * sizeof(float));
    EXPECT_EQ(last_data_bytes([&] { return SpectraCalc_kxkyst(&grids, ncdf_spec.nc_dims); }),
              static_cast<size_t>(grids.NakyNakx) * ns * sizeof(float));
    EXPECT_EQ(last_data_bytes([&] { return SpectraCalc_kxkyzst(&grids, ncdf_spec.nc_dims); }),
              compact_slab * ns * sizeof(float));
    EXPECT_EQ(last_data_bytes([&] { return SpectraCalc_kxt(&grids, ncdf_spec.nc_dims); }),
              static_cast<size_t>(grids.Nakx) * sizeof(float));
    EXPECT_EQ(last_data_bytes([&] { return SpectraCalc_kyt(&grids, ncdf_spec.nc_dims); }),
              static_cast<size_t>(grids.Naky) * sizeof(float));
    EXPECT_EQ(last_data_bytes([&] { return SpectraCalc_kxkyt(&grids, ncdf_spec.nc_dims); }),
              static_cast<size_t>(grids.NakyNakx) * sizeof(float));
    EXPECT_EQ(last_data_bytes([&] { return SpectraCalc_kxkyzt(&grids, ncdf_spec.nc_dims); }),
              compact_slab * sizeof(float));

    g_rt.device_alloc_log.clear();
    AllSpectraCalcs all_spectra(&grids, ncdf_spec.nc_dims);
    EXPECT_GE(g_rt.device_alloc_log.size(), 15u);
    (void)all_spectra;

    // Verify M6-T Reduction<float> stage LeafMaps use compact (Naky=22, Nakx=43) extents (never Nyc=33, Nx=64)
    // for spectral modes {'y', 'x'}, and map uppercase 'X' -> Nx=64 (not Nakx=43) for real-space KREHM CFL
    // reductions {'r', 'X', 'z'}.
    {
      float* d_spec_in = nullptr;
      float* d_spec_z = nullptr;
      float* d_spec_yx = nullptr;
      float* d_real_in = nullptr;
      float* d_real_max = nullptr;
      ASSERT_EQ(cudaMalloc(reinterpret_cast<void**>(&d_spec_in), compact_slab * sizeof(float)), cudaSuccess);
      ASSERT_EQ(cudaMalloc(reinterpret_cast<void**>(&d_spec_z), static_cast<size_t>(grids.Nz) * sizeof(float)),
                cudaSuccess);
      ASSERT_EQ(cudaMalloc(reinterpret_cast<void**>(&d_spec_yx), static_cast<size_t>(grids.NakyNakx) * sizeof(float)),
                cudaSuccess);
      const size_t real_elems =
          static_cast<size_t>(grids.Ny) * static_cast<size_t>(grids.Nx) * static_cast<size_t>(grids.Nz);
      ASSERT_EQ(cudaMalloc(reinterpret_cast<void**>(&d_real_in), real_elems * sizeof(float)), cudaSuccess);
      ASSERT_EQ(cudaMalloc(reinterpret_cast<void**>(&d_real_max), sizeof(float)), cudaSuccess);

      float* d_spec_kx = nullptr;
      float* d_real_x_slice = nullptr;
      ASSERT_EQ(cudaMalloc(reinterpret_cast<void**>(&d_spec_kx), static_cast<size_t>(grids.Nakx) * sizeof(float)),
                cudaSuccess);
      ASSERT_EQ(cudaMalloc(reinterpret_cast<void**>(&d_real_x_slice), static_cast<size_t>(grids.Nx) * sizeof(float)),
                cudaSuccess);

      Reduction<float> red_spec_z(&grids, {'y', 'x', 'z'}, {'z'});
      g_rt.reduction_stages.clear();
      g_rt.capture_reduction_stages = true;
      red_spec_z.Sum(d_spec_in, d_spec_z);
      g_rt.capture_reduction_stages = false;
      ASSERT_FALSE(g_rt.reduction_stages.empty());
      EXPECT_EQ(g_rt.reduction_stages[0].n_out, 16);
      EXPECT_EQ(g_rt.reduction_stages[0].n_in, 946)
          << "Spectral Reduction({'y','x','z'}->'z') must reduce Naky*Nakx=22*43=946 leaves, not Nyc*Nx=2112";
      EXPECT_EQ(g_rt.reduction_stages[0].map.n_keep, 1);
      EXPECT_EQ(g_rt.reduction_stages[0].map.keep_extent[0], 16);
      EXPECT_EQ(g_rt.reduction_stages[0].map.keep_stride[0], 946);
      EXPECT_EQ(g_rt.reduction_stages[0].map.n_red, 1);
      EXPECT_EQ(g_rt.reduction_stages[0].map.red_extent[0], 946);
      EXPECT_EQ(g_rt.reduction_stages[0].map.red_stride[0], 1);

      Reduction<float> red_spec_kx(&grids, {'y', 'x', 'z'}, {'x'});
      g_rt.reduction_stages.clear();
      g_rt.capture_reduction_stages = true;
      red_spec_kx.Sum(d_spec_in, d_spec_kx);
      g_rt.capture_reduction_stages = false;
      ASSERT_FALSE(g_rt.reduction_stages.empty());
      EXPECT_EQ(g_rt.reduction_stages[0].n_out, 43);
      EXPECT_EQ(g_rt.reduction_stages[0].n_in, 22 * 16);
      EXPECT_EQ(g_rt.reduction_stages[0].map.n_keep, 1);
      EXPECT_EQ(g_rt.reduction_stages[0].map.keep_extent[0], 43);
      EXPECT_EQ(g_rt.reduction_stages[0].map.keep_stride[0], 22);
      EXPECT_EQ(g_rt.reduction_stages[0].map.n_red, 2);
      EXPECT_EQ(g_rt.reduction_stages[0].map.red_extent[0], 22);
      EXPECT_EQ(g_rt.reduction_stages[0].map.red_extent[1], 16);
      EXPECT_EQ(g_rt.reduction_stages[0].map.red_stride[1], 946);

      Reduction<float> red_spec_yx(&grids, {'y', 'x', 'z'}, {'y', 'x'});
      g_rt.reduction_stages.clear();
      g_rt.capture_reduction_stages = true;
      red_spec_yx.Sum(d_spec_in, d_spec_yx);
      g_rt.capture_reduction_stages = false;
      ASSERT_FALSE(g_rt.reduction_stages.empty());
      EXPECT_EQ(g_rt.reduction_stages[0].n_out, 946);
      EXPECT_EQ(g_rt.reduction_stages[0].n_in, 16);
      EXPECT_EQ(g_rt.reduction_stages[0].map.n_keep, 1);
      EXPECT_EQ(g_rt.reduction_stages[0].map.keep_extent[0], 946);
      EXPECT_EQ(g_rt.reduction_stages[0].map.keep_stride[0], 1);
      EXPECT_EQ(g_rt.reduction_stages[0].map.n_red, 1);
      EXPECT_EQ(g_rt.reduction_stages[0].map.red_extent[0], 16);
      EXPECT_EQ(g_rt.reduction_stages[0].map.red_stride[0], 946);

      Reduction<float> red_real_x(&grids, {'r', 'X', 'z'}, {});
      g_rt.reduction_stages.clear();
      g_rt.capture_reduction_stages = true;
      red_real_x.Max(d_real_in, d_real_max);
      g_rt.capture_reduction_stages = false;
      ASSERT_FALSE(g_rt.reduction_stages.empty());
      EXPECT_EQ(g_rt.reduction_stages[0].n_out, 1);
      EXPECT_EQ(g_rt.reduction_stages[0].n_in, 65536)
          << "Real-space KREHM Reduction({'r','X','z'}->{}) must reduce Ny*Nx*Nz=64*64*16=65536 leaves";
      EXPECT_EQ(g_rt.reduction_stages[0].map.n_red, 1);
      EXPECT_EQ(g_rt.reduction_stages[0].map.red_extent[0], 65536);

      Reduction<float> red_real_keep_X(&grids, {'r', 'X', 'z'}, {'X'});
      g_rt.reduction_stages.clear();
      g_rt.capture_reduction_stages = true;
      red_real_keep_X.Max(d_real_in, d_real_x_slice);
      g_rt.capture_reduction_stages = false;
      ASSERT_FALSE(g_rt.reduction_stages.empty());
      EXPECT_EQ(g_rt.reduction_stages[0].n_out, 64)
          << "Reduction<float> mode 'X' must map to full real-space Nx=64 (not compact Nakx=43)";
      EXPECT_EQ(g_rt.reduction_stages[0].map.n_keep, 1);
      EXPECT_EQ(g_rt.reduction_stages[0].map.keep_extent[0], 64);
      EXPECT_EQ(g_rt.reduction_stages[0].map.keep_stride[0], 64);
      EXPECT_EQ(g_rt.reduction_stages[0].map.n_red, 2);
      EXPECT_EQ(g_rt.reduction_stages[0].map.red_extent[0], 64);
      EXPECT_EQ(g_rt.reduction_stages[0].map.red_extent[1], 16);
      EXPECT_EQ(g_rt.reduction_stages[0].map.red_stride[1], 4096);

      EXPECT_EQ(cudaFree(d_real_x_slice), cudaSuccess);
      EXPECT_EQ(cudaFree(d_spec_kx), cudaSuccess);
      EXPECT_EQ(cudaFree(d_real_max), cudaSuccess);
      EXPECT_EQ(cudaFree(d_real_in), cudaSuccess);
      EXPECT_EQ(cudaFree(d_spec_yx), cudaSuccess);
      EXPECT_EQ(cudaFree(d_spec_z), cudaSuccess);
      EXPECT_EQ(cudaFree(d_spec_in), cudaSuccess);
    }

    // Solver_GK::reserve_scratch (3-field EM with use_NCCL=true) reserves compact 3 * NakyNakxNz * 8 B.
    {
      const bool saved_nccl = pars.use_NCCL;
      pars.use_NCCL = true;
      ScratchArena solver_arena(false);
      Solver_GK::reserve_scratch(&pars, &grids, solver_arena.cursor(ScratchPhase::rhs));
      pars.use_NCCL = saved_nccl;
      EXPECT_EQ(solver_arena.cursor(ScratchPhase::rhs).used(),
                align_up_256(3ULL * compact_slab * sizeof(cuComplex)))
          << "Solver_GK::reserve_scratch must reserve compact 3 * NakyNakxNz * sizeof(cuComplex)";
    }

    // Diagnostics_GK scratch reservation is compact, whereas Nonlinear_GK::grad_perp_f (shared by FieldsXYDiagnostic
    // and MomentsDiagnostic inside Diagnostics_GK when write_fields/write_moms=true) and standalone GradPerp allocate
    // padded NxNycNz * slabs * 8 B for GradPerp::tmp!
    ScratchArena diag_arena(false);
    Diagnostics_GK::reserve_scratch(&pars, &grids, diag_arena.cursor(ScratchPhase::cfl_write));
    const size_t expected_diag_cfl =
        align_up_256(sizeof(float) * compact_slab * static_cast<size_t>(grids.Nmoms) * 2ULL) +
        align_up_256(sizeof(float) * compact_slab * 2ULL) +
        align_up_256(sizeof(cuComplex) * compact_slab * 2ULL);
    EXPECT_EQ(diag_arena.cursor(ScratchPhase::cfl_write).used(), expected_diag_cfl);

    bool saw_moments_diag_padded_gradperp = false;
    for (const auto& kv : g_rt.live_allocs) {
      if (kv.second.space == MemSpace::Device && kv.second.bytes == padded_slab * sizeof(cuComplex)) {
        saw_moments_diag_padded_gradperp = true;
      }
    }
    EXPECT_TRUE(saw_moments_diag_padded_gradperp)
        << "Nonlinear_GK::grad_perp_f (shared with MomentsDiagnostic/FieldsXYDiagnostic) must keep padded NxNycNz * 8 B GradPerp::tmp";

    g_rt.device_alloc_log.clear();
    GradPerp gp_three_slabs(&pars, &grids, grids.Nz * 3, element_count(grids.NxNycNz, 3));
    ASSERT_EQ(g_rt.device_alloc_log.size(), 1u);
    EXPECT_EQ(g_rt.device_alloc_log[0].second, padded_slab * 3ULL * sizeof(cuComplex))
        << "GradPerp::tmp must allocate padded NxNycNz * slabs * 8 B";
    (void)gp_three_slabs;
    (void)nonlinear;
    (void)diag;
  }

  // Part B: 1-species Boltzmann-electron Solver_GK phiavgdenom == Nakx * 4 B and 1-species GOldMoments == NakyNakxNz * Nl * 2 * 8 B.
  {
    DeckFile file(make_host_deck(64, 64, 16, 4, 8, 1, /*nonlinear_mode=*/false, /*boltzmann_elec=*/true));
    Parameters pars(0, 1, MPI_COMM_WORLD);
    pars.parallel_io = false;
    pars.get_nml_vars(file.name());
    Grids grids(&pars);
    S_alpha_geo geo(&pars, &grids);
    g_rt.device_alloc_log.clear();
    g_rt.op_events.clear();
    g_rt.record_ops = true;
    Solver_GK solver(&pars, &grids, &geo, nullptr);
    g_rt.record_ops = false;
    const std::vector<std::pair<void*, size_t>> boltz_solver_allocs = g_rt.device_alloc_log;
    GOldMoments g_old_1sp(&grids);

    // Boltzmann Solver_GK allocates: nbar (NakyNakxNz * 8), tmp (NakyNakxNz * 8), qneutFacPhi (NakyNakxNz * 4),
    // and phiavgdenom (Nakx * 4), then launches calc_phiavgdenom on phiavgdenom.
    ASSERT_EQ(boltz_solver_allocs.size(), 4u);
    EXPECT_EQ(boltz_solver_allocs[0].second, static_cast<size_t>(grids.NakyNakxNz) * sizeof(cuComplex));
    EXPECT_EQ(boltz_solver_allocs[1].second, static_cast<size_t>(grids.NakyNakxNz) * sizeof(cuComplex));
    EXPECT_EQ(boltz_solver_allocs[2].second, static_cast<size_t>(grids.NakyNakxNz) * sizeof(float));
    EXPECT_EQ(boltz_solver_allocs[3].second, static_cast<size_t>(grids.Nakx) * sizeof(float))
        << "Solver_GK::phiavgdenom must allocate Nakx * 4 B (172 B), not Nx * 4 B (256 B)";
    bool saw_calc_phiavgdenom = false;
    for (const OpEventRecord& ev : g_rt.op_events) {
      if (ev.kind == OpEventKind::KernelLaunch &&
          ev.func == reinterpret_cast<const void*>(&calc_phiavgdenom)) {
        saw_calc_phiavgdenom = true;
        EXPECT_EQ(ev.ptr0, boltz_solver_allocs[3].first);
      }
    }
    EXPECT_TRUE(saw_calc_phiavgdenom);
    EXPECT_EQ(alloc_bytes_of(g_old_1sp.species_data(0)),
              static_cast<size_t>(grids.NakyNakxNz) * static_cast<size_t>(grids.Nl) * 2ULL * sizeof(cuComplex));
    (void)solver;
  }

  // Part C: Nonlinear_GK real-space fallback (!FusedNL::supported on 16x16x8, Nl=2, Nm=4, Ns=2) reserves padded
  // NxNycNz * slabs * 8 B for GradPerp::tmp in ScratchPhase::nlps and cfl_write, while J0phi/J0apar use compact NakyNakxNz.
  {
    const RuntimeBaseline part_c_base = snapshot_rt();
    {
      DeckFile file(make_host_deck(16, 16, 8, 2, 4, 2, /*nonlinear_mode=*/true, /*boltzmann_elec=*/false));
      Parameters pars(0, 1, MPI_COMM_WORLD);
      pars.parallel_io = false;
      pars.get_nml_vars(file.name());
      Grids grids(&pars);
      ASSERT_FALSE(FusedNL::supported(&pars, &grids));
      ASSERT_EQ(grids.Nakx, 11);
      ASSERT_EQ(grids.Naky, 6);
      ASSERT_EQ(grids.Nj, 2);
      ASSERT_EQ(grids.NakyNakxNz, 528);
      ASSERT_EQ(grids.NxNycNz, 1152);

      ScratchArena arena(false);
      Nonlinear_GK::reserve_scratch(&pars, &grids, &arena);
      // nlps fallback reserves (src/nonlinear.cu:58-70):
      //   grad_perp_G::tmp (padded NxNycNz * Nl * Nm * 8) + grad_perp_J0f::tmp (padded NxNycNz * Nj * 8)
      //   + 2 real NxNyNz*Nl*Nm (dG, dG_dy) + 4 real NxNyNz*Nj (dJ0phi_dx/dy, dJ0apar_dx/dy)
      //   + 2 compact J0 (NakyNakxNz * Nj * 8 for J0phi, J0apar).
      const size_t expected_nlps =
          align_up_256(sizeof(cuComplex) * element_count(grids.NxNycNz, grids.Nl, grids.Nm)) +
          align_up_256(sizeof(cuComplex) * element_count(grids.NxNycNz, grids.Nj)) +
          2ULL * align_up_256(sizeof(float) * element_count(grids.NxNyNz, grids.Nl, grids.Nm)) +
          4ULL * align_up_256(sizeof(float) * element_count(grids.NxNyNz, grids.Nj)) +
          2ULL * align_up_256(sizeof(cuComplex) * element_count(grids.NakyNakxNz, grids.Nj));
      const size_t wrong_padded_spec_j_nlps =
          expected_nlps - 2ULL * align_up_256(sizeof(cuComplex) * element_count(grids.NakyNakxNz, grids.Nj)) +
          2ULL * align_up_256(sizeof(cuComplex) * element_count(grids.NxNycNz, grids.Nj));
      // cfl_write reserves: grad_perp_f::tmp (padded NxNycNz * 8) + 2 real NxNyNz floats (dphi, dchi).
      const size_t expected_cfl =
          align_up_256(sizeof(cuComplex) * element_count(grids.NxNycNz)) +
          2ULL * align_up_256(sizeof(float) * element_count(grids.NxNyNz));
      EXPECT_EQ(arena.cursor(ScratchPhase::nlps).used(), expected_nlps);
      EXPECT_NE(arena.cursor(ScratchPhase::nlps).used(), wrong_padded_spec_j_nlps);
      EXPECT_EQ(arena.cursor(ScratchPhase::cfl_write).used(), expected_cfl);
    }
    expect_clean_teardown(part_c_base);
  }

  (void)base;
  expect_no_rt_errors();
}

// Contract 3: MomentsG::initialConditions compact mode mapping across init_single (active positive/negative, zonal
// conjugate pair, (0, 0) OOB fix, masked/OOB safe zeroed no-op) and multi-mode !init_single (!gaussian_init negative-kx).
TEST(M1CompactHost, MomentsGInitialConditionsInitSingleActiveZonalZeroAndMaskedModes)
{
  const RuntimeBaseline base = snapshot_rt();
  {
    // Nx=18, Ny=18, Nz=8 -> Nx mod 3 == 0, Nyc = 10, Nakx = 11 (kxmax = 5), Naky = 6, NakyNakxNz = 528.
    DeckFile file(make_host_deck(18, 18, 8, 2, 4, 1, /*nonlinear_mode=*/false, /*boltzmann_elec=*/true));
    Parameters pars(0, 1, MPI_COMM_WORLD);
    pars.parallel_io = false;
    pars.get_nml_vars(file.name());
    Grids grids(&pars);
    grids.init_ks_and_coords();
    ASSERT_EQ(grids.Nx, 18);
    ASSERT_EQ(grids.Nyc, 10);
    ASSERT_EQ(grids.Nakx, 11);
    ASSERT_EQ(grids.Naky, 6);
    ASSERT_EQ(grids.NakyNakxNz, 528);

    pars.init_single = true;
    pars.initf = inits::density;
    pars.init_amp = 0.375f;

    auto run_init_single_case = [&](int ikx_single, int iky_single, int ikpar_init, MomentsG& g) {
      pars.ikx_single = ikx_single;
      pars.iky_single = iky_single;
      pars.ikpar_init = ikpar_init;
      // Fill dens_ptr with non-zero sentinel before initialConditions so zeroed slots prove an actual H2D write of 0.
      for (int idx = 0; idx < grids.NakyNakxNz; ++idx) {
        g.dens_ptr[idx] = make_cuComplex(-99.0f, 77.0f);
      }
      g_rt.h2d_copies.clear();
      const size_t errs_before = g_rt.memcpy_space_errors;
      double t = 0.0;
      g.initialConditions(&t);
      EXPECT_EQ(g_rt.memcpy_space_errors, errs_before) << "OOB H2D copy in init_single";
      ASSERT_EQ(g_rt.h2d_copies.size(), 1u);
      EXPECT_EQ(g_rt.h2d_copies[0].dst, g.dens_ptr);
      EXPECT_EQ(g_rt.h2d_copies[0].bytes, static_cast<size_t>(grids.NakyNakxNz) * sizeof(cuComplex));
    };

    MomentsG g(&pars, &grids, 0);

    // 3a. Active positive mode (ikx_single = 1, iky_single = 2, ikpar_init = 1) -> compact slot 2 + Naky * (1 + Nakx * k).
    run_init_single_case(1, 2, 1, g);
    for (int k = 0; k < grids.Nz; ++k) {
      const int target = 2 + grids.Naky * (1 + grids.Nakx * k);
      const float expected_re = static_cast<float>(pars.init_amp * std::cos(1.0 * grids.z_h[k] / pars.Zp));
      for (int iakx = 0; iakx < grids.Nakx; ++iakx) {
        for (int iky = 0; iky < grids.Naky; ++iky) {
          const int idx = iky + grids.Naky * (iakx + grids.Nakx * k);
          if (idx == target) {
            EXPECT_NEAR(g.dens_ptr[idx].x, expected_re, 1e-6f);
            EXPECT_EQ(g.dens_ptr[idx].y, 0.0f);
          } else {
            EXPECT_EQ(g.dens_ptr[idx].x, 0.0f);
            EXPECT_EQ(g.dens_ptr[idx].y, 0.0f);
          }
        }
      }
    }

    // 3b. Active negative FFT mode (ikx_single = Nx - 2 = 16, iky_single = 1, ikpar_init = -1)
    //     -> compact slot 1 + Naky * (Nakx - 2 + Nakx * k).
    run_init_single_case(grids.Nx - 2, 1, -1, g);
    for (int k = 0; k < grids.Nz; ++k) {
      const int target = 1 + grids.Naky * ((grids.Nakx - 2) + grids.Nakx * k);
      const float expected_re = static_cast<float>(
          pars.init_amp * (std::cos(1.0 * grids.z_h[k] / pars.Zp) + std::cos(2.0 * grids.z_h[k] / pars.Zp)));
      for (int iakx = 0; iakx < grids.Nakx; ++iakx) {
        for (int iky = 0; iky < grids.Naky; ++iky) {
          const int idx = iky + grids.Naky * (iakx + grids.Nakx * k);
          if (idx == target) {
            EXPECT_NEAR(g.dens_ptr[idx].x, expected_re, 1e-6f);
            EXPECT_EQ(g.dens_ptr[idx].y, 0.0f);
          } else {
            EXPECT_EQ(g.dens_ptr[idx].x, 0.0f);
            EXPECT_EQ(g.dens_ptr[idx].y, 0.0f);
          }
        }
      }
    }

    // 3c. Zonal mode (ikx_single = 2, iky_single = 0, ikpar_init = 1) writes conjugate pair iakx = 2 and iakx = Nakx - 2.
    run_init_single_case(2, 0, 1, g);
    for (int k = 0; k < grids.Nz; ++k) {
      const int target_pos = 0 + grids.Naky * (2 + grids.Nakx * k);
      const int target_neg = 0 + grids.Naky * ((grids.Nakx - 2) + grids.Nakx * k);
      const float expected_re = static_cast<float>(pars.init_amp * std::cos(1.0 * grids.z_h[k] / pars.Zp));
      for (int iakx = 0; iakx < grids.Nakx; ++iakx) {
        for (int iky = 0; iky < grids.Naky; ++iky) {
          const int idx = iky + grids.Naky * (iakx + grids.Nakx * k);
          if (idx == target_pos || idx == target_neg) {
            EXPECT_NEAR(g.dens_ptr[idx].x, expected_re, 1e-6f);
            EXPECT_EQ(g.dens_ptr[idx].y, 0.0f);
          } else {
            EXPECT_EQ(g.dens_ptr[idx].x, 0.0f);
            EXPECT_EQ(g.dens_ptr[idx].y, 0.0f);
          }
        }
      }
    }

    // 3d. Origin (ikx_single = 0, iky_single = 0): NKX == 1 (does NOT mirror to Nakx - 0 = Nakx OOB!),
    //     and with init_amp = 0.0 leaves init_h / dens_ptr completely zeroed; with init_amp > 0 writes only (0, 0, k)
    //     without touching upar/tprp or adjacent modes.
    const cuComplex tprp_sentinel = g.tprp_ptr[0];
    pars.init_amp = 0.0f;
    run_init_single_case(0, 0, 0, g);
    EXPECT_EQ(g.tprp_ptr[0].x, tprp_sentinel.x) << "(0, 0) init_single must never overflow dens_ptr into tprp_ptr";
    for (int idx = 0; idx < grids.NakyNakxNz; ++idx) {
      EXPECT_EQ(g.dens_ptr[idx].x, 0.0f);
      EXPECT_EQ(g.dens_ptr[idx].y, 0.0f);
    }
    pars.init_amp = 0.375f;
    run_init_single_case(0, 0, 1, g);
    EXPECT_EQ(g.tprp_ptr[0].x, tprp_sentinel.x) << "(0, 0) init_single must never overflow dens_ptr into tprp_ptr";
    for (int k = 0; k < grids.Nz; ++k) {
      const int origin_idx = grids.Naky * (0 + grids.Nakx * k);
      const float expected_origin_re = static_cast<float>(0.375 * std::cos(1.0 * grids.z_h[k] / pars.Zp));
      for (int iakx = 0; iakx < grids.Nakx; ++iakx) {
        for (int iky = 0; iky < grids.Naky; ++iky) {
          const int idx = iky + grids.Naky * (iakx + grids.Nakx * k);
          if (idx == origin_idx) {
            EXPECT_NEAR(g.dens_ptr[idx].x, expected_origin_re, 1e-6f)
                << "(0, 0) init_single at k=" << k << " must not be overwritten by OOB conjugate mirror from k-1";
            EXPECT_EQ(g.dens_ptr[idx].y, 0.0f);
          } else {
            EXPECT_EQ(g.dens_ptr[idx].x, 0.0f);
            EXPECT_EQ(g.dens_ptr[idx].y, 0.0f);
          }
        }
      }
    }

    // 3d-bis. Active kx edges on init_single: positive edge ikx_single = kxmax = Nakx/2 = 5 -> compact iakx = 5,
    //         and negative edge ikx_single = Nx - kxmax = 13: FFT slot 13 is the first active slot above the masked
    //         FFT range [6, 12], and it maps to compact slot 6 = kxmax + 1.
    {
      const int kxmax = grids.Nakx / 2;
      const std::pair<int, int> active_kx_edges[] = {
          {kxmax, kxmax},
          {grids.Nx - kxmax, grids.Nakx - kxmax},
      };
      for (const auto& edge : active_kx_edges) {
        const int ikx_edge = edge.first;
        const int want_iakx = edge.second;
        run_init_single_case(ikx_edge, /*iky_single=*/1, /*ikpar=*/1, g);
        for (int k = 0; k < grids.Nz; ++k) {
          const int target = 1 + grids.Naky * (want_iakx + grids.Nakx * k);
          const float expected_re = static_cast<float>(0.375 * std::cos(1.0 * grids.z_h[k] / pars.Zp));
          for (int iakx = 0; iakx < grids.Nakx; ++iakx) {
            for (int iky = 0; iky < grids.Naky; ++iky) {
              const int idx = iky + grids.Naky * (iakx + grids.Nakx * k);
              if (idx == target) {
                EXPECT_NEAR(g.dens_ptr[idx].x, expected_re, 1e-6f);
                EXPECT_EQ(g.dens_ptr[idx].y, 0.0f);
              } else {
                EXPECT_EQ(g.dens_ptr[idx].x, 0.0f);
                EXPECT_EQ(g.dens_ptr[idx].y, 0.0f);
              }
            }
          }
        }
      }
    }

    // 3e. Masked (Nx/2, 1), masked (1, Nyc - 1), masked boundary (kxmax + 1, 0), masked (0, Naky), and OOB (-1, 1) /
    //     (Nx, 0) are refused loudly at setup with exit(1) naming the offending mode.
    const std::pair<int, int> inactive_modes[] = {
        {grids.Nx / 2, 1},
        {1, grids.Nyc - 1},
        {grids.Nakx / 2 + 1, 0},
        {0, grids.Naky},
        {-1, 1},
        {grids.Nx, 0},
    };
    for (const auto& mode : inactive_modes) {
      const int bad_ikx = mode.first;
      const int bad_iky = mode.second;
      const std::string ctx =
          "init_single inactive mode (" + std::to_string(bad_ikx) + ", " + std::to_string(bad_iky) + ")";
      expect_exit_1_with_message(
          [&]() {
            pars.init_single = true;
            pars.ikx_single = bad_ikx;
            pars.iky_single = bad_iky;
            pars.ikpar_init = 1;
            double t_bad = 0.0;
            g.initialConditions(&t_bad);
          },
          "Error: init_single mode (ikx_single = " + std::to_string(bad_ikx) +
              ", iky_single = " + std::to_string(bad_iky) + ")",
          ctx);
    }

    // 3f. Multi-mode !init_single && !gaussian_init (init_field = "density", both monochromatic !random_init and
    //     multi-kz random_init): zonal ky == 0 stays zero while every active non-zonal ky > 0 negative-kx mode
    //     lands in compact Nakx - i (e.g. i = 1 -> iakx = 10, never Nx - i = 17 which would overflow init_h!).
    pars.init_single = false;
    pars.gaussian_init = false;
    pars.initf = inits::density;
    pars.init_amp = 0.25f;
    pars.ikpar_init = 1;
    pars.random_seed = 42u;
    for (bool rand_init : {false, true}) {
      SCOPED_TRACE(std::string("multi_mode random_init=") + (rand_init ? "true" : "false"));
      pars.random_init = rand_init;
      for (int idx = 0; idx < grids.NakyNakxNz; ++idx) {
        g.dens_ptr[idx] = make_cuComplex(-99.0f, 77.0f);
      }
      g_rt.h2d_copies.clear();
      const size_t errs_before = g_rt.memcpy_space_errors;
      double t = 0.0;
      g.initialConditions(&t);
      EXPECT_EQ(g_rt.memcpy_space_errors, errs_before) << "OOB H2D copy in !init_single initialConditions";
      ASSERT_EQ(g_rt.h2d_copies.size(), 1u);
      EXPECT_EQ(g_rt.h2d_copies[0].dst, g.dens_ptr);
      EXPECT_EQ(g_rt.h2d_copies[0].bytes, static_cast<size_t>(grids.NakyNakxNz) * sizeof(cuComplex));
      EXPECT_EQ(g.tprp_ptr[0].x, tprp_sentinel.x)
          << "!init_single initialConditions must never overflow dens_ptr into tprp_ptr";

      std::vector<cuComplex> want_multi(grids.NakyNakxNz, make_cuComplex(0.0f, 0.0f));
      std::srand(pars.random_seed);
      for (int i = 0; i < 1 + (grids.Nx - 1) / 3; ++i) {
        for (int j = 1; j < 1 + (grids.Ny - 1) / 3; ++j) {
          const float samp = pars.init_amp;
          const float ra = static_cast<float>(samp * (std::rand() - RAND_MAX / 2) / RAND_MAX);
          const float rb = static_cast<float>(samp * (std::rand() - RAND_MAX / 2) / RAND_MAX);
          for (int js = 0; js < 2; ++js) {
            const int iakx = (js == 0 || i == 0) ? i : (grids.Nakx - i);
            for (int k = 0; k < grids.Nz; ++k) {
              const int index = j + grids.Naky * (iakx + grids.Nakx * k);
              want_multi[index].x = (js == 0) ? ra : rb;
              want_multi[index].y = (js == 0) ? rb : ra;
              const float zfac = std::cos(pars.ikpar_init * grids.z_h[k] / pars.Zp);
              want_multi[index].x *= zfac;
              want_multi[index].y *= zfac;
            }
            if (pars.random_init) {
              for (int k = 0; k < grids.Nz; ++k) {
                const int index = j + grids.Naky * (iakx + grids.Nakx * k);
                want_multi[index] = make_cuComplex(0.0f, 0.0f);
              }
              for (int jj = 1; jj < 1 + (grids.Nz - 1) / 3; ++jj) {
                const float ka = static_cast<float>(samp * static_cast<float>(std::rand()) / RAND_MAX);
                const float pa = static_cast<float>(M_PI * (static_cast<float>(std::rand()) - RAND_MAX / 2) / RAND_MAX);
                const float kb = static_cast<float>(samp * static_cast<float>(std::rand()) / RAND_MAX);
                const float pb = static_cast<float>(M_PI * (static_cast<float>(std::rand()) - RAND_MAX / 2) / RAND_MAX);
                for (int k = 0; k < grids.Nz; ++k) {
                  const int index = j + grids.Naky * (iakx + grids.Nakx * k);
                  want_multi[index].x += ka * std::sin(static_cast<float>(jj) * grids.z_h[k] + pa);
                  want_multi[index].y += kb * std::sin(static_cast<float>(jj) * grids.z_h[k] + pb);
                }
              }
            }
          }
        }
      }

      // Explicitly probe negative-kx slot i = 1 -> iakx = Nakx - 1 = 10 at ky = 1..Naky-1, and verify zonal ky = 0 is 0.
      bool saw_nonzero_neg_kx = false;
      for (int k = 0; k < grids.Nz; ++k) {
        for (int iakx = 0; iakx < grids.Nakx; ++iakx) {
          const int zonal_idx = grids.Naky * (iakx + grids.Nakx * k);
          EXPECT_EQ(g.dens_ptr[zonal_idx].x, 0.0f);
          EXPECT_EQ(g.dens_ptr[zonal_idx].y, 0.0f);
          for (int iky = 1; iky < grids.Naky; ++iky) {
            const int idx = iky + grids.Naky * (iakx + grids.Nakx * k);
            if (iakx == grids.Nakx - 1 && (want_multi[idx].x != 0.0f || want_multi[idx].y != 0.0f)) {
              saw_nonzero_neg_kx = true;
            }
            EXPECT_NEAR(g.dens_ptr[idx].x, want_multi[idx].x, 1e-6f);
            EXPECT_NEAR(g.dens_ptr[idx].y, want_multi[idx].y, 1e-6f);
          }
        }
      }
      EXPECT_TRUE(saw_nonzero_neg_kx) << "expected non-zero amplitude in compact negative-kx slot Nakx - 1";
    }

    // 3g. Forcing setup validation (A1): KzForcing, KzForcingImpulse, and genForcing accept active positive, (0, 0),
    //     active positive/negative kx edges (kxmax and Nx - kxmax), highest active index on 18x18x8 (1435), and
    //     forcing_index = slab - 1 when Ny = 1 (Nyc = Naky = 1, ikx = Nx - 1 active), and refuse negative, 3D-slab OOB,
    //     and dealias-masked forcing_index (including slab - 1 = 1439 on 18x18x8); HeliInjForcing accepts forcing_k2max
    //     at both [0, min(Nakx/2, Naky - 1)] endpoints and refuses < 0 or > min(Nakx/2, Naky - 1).
    {
      const int kxmax = grids.Nakx / 2;  // 5 on 18x18x8
      const int max_active_fidx_18 =
          (grids.Naky - 1) + grids.Nyc * ((grids.Nx - 1) + grids.Nx * (grids.Nz - 1));  // 5 + 10*(17 + 18*7) = 1435
      for (int ok_fidx : {0,
                          1 + grids.Nyc * kxmax,                  // active positive kx edge (ikx = kxmax = 5, iky = 1)
                          1 + grids.Nyc * (grids.Nx - kxmax),     // active negative kx edge (ikx = Nx - kxmax = 13, iky = 1)
                          (grids.Naky - 1) + grids.Nyc * kxmax,   // active (kxmax, Naky - 1) corner
                          1 + grids.Nyc * (grids.Nx - 1),
                          grids.Nx * grids.Nyc,
                          max_active_fidx_18}) {
        pars.forcing_index = ok_fidx;
        KzForcing kz_ok(&pars, &grids);
        KzForcingImpulse kzi_ok(&pars, &grids);
        genForcing gen_ok(&pars, &grids);
      }

      struct BadForcingIdxCase {
        int idx;
        const char* want_reason;
      };
      const BadForcingIdxCase bad_fidxs[] = {
          {-1, "is outside the padded 3D slab"},
          {-grids.Nyc * grids.Nx, "is outside the padded 3D slab"},            // -180: active (0, 0) at idz = -1
          {grids.Nx * grids.Nyc * grids.Nz - 1,
           "is outside the active dealiased spectral grid"},                   // 1439 = slab - 1 on 18x18x8 (masked ky = 9)
          {grids.Nx * grids.Nyc * grids.Nz, "is outside the padded 3D slab"},  // 3D slab OOB (1440)
          {grids.Naky, "is outside the active dealiased spectral grid"},       // (ikx = 0, iky = Naky) masked ky
          {1 + grids.Nyc * (kxmax + 1),
           "is outside the active dealiased spectral grid"},                   // (ikx = kxmax + 1, iky = 1) masked kx lower edge
          {1 + grids.Nyc * (grids.Nx - kxmax - 1),
           "is outside the active dealiased spectral grid"}                    // (ikx = Nx - kxmax - 1, iky = 1) masked kx upper edge
      };
      for (const auto& c : bad_fidxs) {
        const std::string want_prefix = "Error: forcing_index = " + std::to_string(c.idx);
        expect_exit_1_with_message(
            [&]() {
              pars.forcing_index = c.idx;
              KzForcing bad_kz(&pars, &grids);
            },
            want_prefix, "KzForcing bad forcing_index=" + std::to_string(c.idx), c.want_reason);
        expect_exit_1_with_message(
            [&]() {
              pars.forcing_index = c.idx;
              KzForcingImpulse bad_kzi(&pars, &grids);
            },
            want_prefix, "KzForcingImpulse bad forcing_index=" + std::to_string(c.idx), c.want_reason);
        expect_exit_1_with_message(
            [&]() {
              pars.forcing_index = c.idx;
              genForcing bad_gen(&pars, &grids);
            },
            want_prefix, "genForcing bad forcing_index=" + std::to_string(c.idx), c.want_reason);
      }

      // On Ny = 1 (18x1x8 -> Nyc = 1, Naky = 1), slab - 1 = 143 maps to (ikx = Nx - 1 = 17, iky = 0, idz = Nz - 1 = 7),
      // which is active and accepted, while slab = 144 is refused at the slab-bounds check.
      DeckFile ny1_file(make_host_deck(18, 1, 8, 2, 4, 1, /*nonlinear_mode=*/false, /*boltzmann_elec=*/true));
      Parameters pars_ny1(0, 1, MPI_COMM_WORLD);
      pars_ny1.parallel_io = false;
      pars_ny1.get_nml_vars(ny1_file.name());
      Grids grids_ny1(&pars_ny1);
      ASSERT_EQ(grids_ny1.Nyc, 1);
      ASSERT_EQ(grids_ny1.Naky, 1);
      const int ny1_slab = grids_ny1.Nx * grids_ny1.Nyc * grids_ny1.Nz;  // 144
      pars_ny1.forcing_index = ny1_slab - 1;                             // 143 accepted
      {
        KzForcing kz_ny1_ok(&pars_ny1, &grids_ny1);
        KzForcingImpulse kzi_ny1_ok(&pars_ny1, &grids_ny1);
        genForcing gen_ny1_ok(&pars_ny1, &grids_ny1);
      }
      expect_exit_1_with_message(
          [&]() {
            pars_ny1.forcing_index = ny1_slab;
            KzForcing bad_kz_ny1(&pars_ny1, &grids_ny1);
          },
          "Error: forcing_index = " + std::to_string(ny1_slab), "KzForcing Ny=1 OOB forcing_index=slab",
          "is outside the padded 3D slab");
      expect_exit_1_with_message(
          [&]() {
            pars_ny1.forcing_index = ny1_slab;
            KzForcingImpulse bad_kzi_ny1(&pars_ny1, &grids_ny1);
          },
          "Error: forcing_index = " + std::to_string(ny1_slab), "KzForcingImpulse Ny=1 OOB forcing_index=slab",
          "is outside the padded 3D slab");
      expect_exit_1_with_message(
          [&]() {
            pars_ny1.forcing_index = ny1_slab;
            genForcing bad_gen_ny1(&pars_ny1, &grids_ny1);
          },
          "Error: forcing_index = " + std::to_string(ny1_slab), "genForcing Ny=1 OOB forcing_index=slab",
          "is outside the padded 3D slab");

      for (int ok_k2max : {0, std::min(grids.Nakx / 2, grids.Naky - 1)}) {  // 0 and 5
        pars.forcing_k2max = ok_k2max;
        HeliInjForcing heli_ok(&pars, &grids);
      }
      for (int bad_k2max : {-1, grids.Nakx / 2 + 1}) {
        expect_exit_1_with_message(
            [&]() {
              pars.forcing_k2max = bad_k2max;
              HeliInjForcing bad_heli(&pars, &grids);
            },
            "Error: HeliInj forcing_k2max = " + std::to_string(bad_k2max),
            "HeliInjForcing bad forcing_k2max=" + std::to_string(bad_k2max));
      }
      // Rectangular grid where Naky - 1 < Nakx / 2 (Nx = 32 -> Nakx/2 = 10, Ny = 12 -> Naky - 1 = 3):
      // forcing_k2max in {0, 3} accepted, forcing_k2max = 4 refused.
      DeckFile rect_file(make_host_deck(32, 12, 4, 2, 4, 1, /*nonlinear_mode=*/false, /*boltzmann_elec=*/true));
      Parameters pars_rect(0, 1, MPI_COMM_WORLD);
      pars_rect.parallel_io = false;
      pars_rect.get_nml_vars(rect_file.name());
      Grids grids_rect(&pars_rect);
      ASSERT_EQ(grids_rect.Nakx / 2, 10);
      ASSERT_EQ(grids_rect.Naky - 1, 3);
      for (int ok_rect_k2max : {0, 3}) {
        pars_rect.forcing_k2max = ok_rect_k2max;
        HeliInjForcing ok_heli_ky(&pars_rect, &grids_rect);
      }
      expect_exit_1_with_message(
          [&]() {
            pars_rect.forcing_k2max = 4;
            HeliInjForcing bad_heli_ky(&pars_rect, &grids_rect);
          },
          "Error: HeliInj forcing_k2max = 4", "HeliInjForcing ky-limited forcing_k2max=4");
    }
  }
  expect_clean_teardown(base);
}

// Contract 4: Fields::init_random_gaussian consumes exact std::rand() count (Nx + 1) * Nyc whether allocate_apar_ext
// is true or false, and writes exact active-mode Gaussian amplitudes into compact apar_ext (NakyNakxNz * 8 B).
TEST(M1CompactHost, FieldsInitRandomGaussianExactRngCountAndCompactAmplitudes)
{
  const RuntimeBaseline base = snapshot_rt();

  auto sample_draws = [](int n) {
    std::vector<int> v(n);
    for (int i = 0; i < n; ++i) v[i] = std::rand();
    return v;
  };

  // Part A: Nx=32, Ny=32, Nz=4 -> Nakx=21 (kxmax=10), Naky=11 (>10), Nyc=17, expected draws = 33 * 17 = 561.
  // Modes (kx = +10, ky = 10) -> iakx = 10 and (kx = -10, ky = 10) -> iakx = 11 are active!
  for (bool alloc_ext : {true, false}) {
    DeckFile file(make_host_deck(32, 32, 4, 2, 4, 1, /*nonlinear_mode=*/false, /*boltzmann_elec=*/false,
                                 /*write_fields=*/false, /*write_moms=*/false, /*write_fluxes=*/false, "",
                                 "[KREHM]\n krehm = true\n random_gaussian = true\n"));
    Parameters pars(0, 1, MPI_COMM_WORLD);
    pars.parallel_io = false;
    pars.get_nml_vars(file.name());
    Grids grids(&pars);
    ASSERT_EQ(grids.Nx, 32);
    ASSERT_EQ(grids.Nyc, 17);
    ASSERT_EQ(grids.Nakx, 21);
    ASSERT_EQ(grids.Naky, 11);
    ASSERT_EQ(grids.NakyNakxNz, 924);

    constexpr unsigned int kSeed = 20261114u;
    const int expected_draw_count = (grids.Nx + 1) * grids.Nyc;  // 561

    // Compute independent reference RNG state and expected compact apar_ext amplitudes from the exact draw loop.
    std::srand(kSeed);
    cuComplex expected_pos10 = make_cuComplex(0.0f, 0.0f);
    cuComplex expected_neg10 = make_cuComplex(0.0f, 0.0f);
    int oracle_draws = 0;
    for (int ikx = 0; ikx <= grids.Nx; ++ikx) {
      const int kx = (ikx > grids.Nx / 2) ? (ikx - grids.Nx) : ikx;
      for (int iky = 0; iky < grids.Nyc; ++iky) {
        const int raw = std::rand();
        ++oracle_draws;
        if (std::abs(kx) == 10 && iky == 10) {
          const float phase =
              static_cast<float>(M_PI * (2.0 * static_cast<float>(raw) / static_cast<float>(RAND_MAX) - 1.0));
          const cuComplex amp = make_cuComplex(0.025f * std::cos(phase), 0.025f * std::sin(phase));
          if (kx == 10) expected_pos10 = amp;
          else expected_neg10 = amp;
        }
      }
    }
    ASSERT_EQ(oracle_draws, expected_draw_count);
    const std::vector<int> expected_post_draws = sample_draws(16);

    std::srand(kSeed);
    Fields fields(&pars, &grids, alloc_ext);
    const std::vector<int> actual_post_draws = sample_draws(16);
    EXPECT_EQ(actual_post_draws, expected_post_draws)
        << "Fields(allocate_apar_ext=" << alloc_ext << ") must consume exactly (Nx + 1) * Nyc = "
        << expected_draw_count << " std::rand() calls";

    if (alloc_ext) {
      ASSERT_NE(fields.apar_ext, nullptr);
      EXPECT_EQ(alloc_bytes_of(fields.apar_ext), static_cast<size_t>(grids.NakyNakxNz) * sizeof(cuComplex));
      const int iakx_pos10 = signed_kx_to_compact_kx(10, grids.Nakx);   // 10
      const int iakx_neg10 = signed_kx_to_compact_kx(-10, grids.Nakx);  // 11
      ASSERT_EQ(iakx_pos10, 10);
      ASSERT_EQ(iakx_neg10, 11);

      for (int idz = 0; idz < grids.Nz; ++idz) {
        for (int iakx = 0; iakx < grids.Nakx; ++iakx) {
          for (int iky = 0; iky < grids.Naky; ++iky) {
            const size_t idx = iky + static_cast<size_t>(grids.Naky) *
                                         (iakx + static_cast<size_t>(grids.Nakx) * static_cast<size_t>(idz));
            const cuComplex got = fields.apar_ext[idx];
            if (iky == 10 && iakx == iakx_pos10) {
              EXPECT_NEAR(got.x, expected_pos10.x, 1e-6f);
              EXPECT_NEAR(got.y, expected_pos10.y, 1e-6f);
            } else if (iky == 10 && iakx == iakx_neg10) {
              EXPECT_NEAR(got.x, expected_neg10.x, 1e-6f);
              EXPECT_NEAR(got.y, expected_neg10.y, 1e-6f);
            } else {
              EXPECT_EQ(got.x, 0.0f);
              EXPECT_EQ(got.y, 0.0f);
            }
          }
        }
      }
    } else {
      EXPECT_EQ(fields.apar_ext, nullptr);
      EXPECT_EQ(fields.apar_ext_h, nullptr);
    }
  }

  // Part B: Nx=24, Ny=24, Nz=4 -> Nakx=15 (kxmax=7 < 10), Naky=8 (< 10), Nyc=13: (|kx|=10, ky=10) is masked, so
  // apar_ext stays identically zero with zero OOB writes while std::rand() still advances by (24 + 1) * 13 = 325 draws.
  for (bool alloc_ext : {true, false}) {
    DeckFile file(make_host_deck(24, 24, 4, 2, 4, 1, /*nonlinear_mode=*/false, /*boltzmann_elec=*/false,
                                 /*write_fields=*/false, /*write_moms=*/false, /*write_fluxes=*/false, "",
                                 "[KREHM]\n krehm = true\n random_gaussian = true\n"));
    Parameters pars(0, 1, MPI_COMM_WORLD);
    pars.parallel_io = false;
    pars.get_nml_vars(file.name());
    Grids grids(&pars);
    ASSERT_EQ(grids.Nyc, 13);
    ASSERT_EQ(grids.Nakx, 15);
    ASSERT_EQ(grids.Naky, 8);

    std::srand(777u);
    for (int i = 0; i < (grids.Nx + 1) * grids.Nyc; ++i) (void)std::rand();
    const std::vector<int> expected_post_draws = sample_draws(16);

    std::srand(777u);
    Fields fields(&pars, &grids, alloc_ext);
    EXPECT_EQ(sample_draws(16), expected_post_draws);
    if (alloc_ext) {
      ASSERT_NE(fields.apar_ext, nullptr);
      for (int idx = 0; idx < grids.NakyNakxNz; ++idx) {
        EXPECT_EQ(fields.apar_ext[idx].x, 0.0f);
        EXPECT_EQ(fields.apar_ext[idx].y, 0.0f);
      }
    }
  }

  expect_clean_teardown(base);
}

// FS-51R: C2R and dxC2R make the ky = 0 column of GradPerp::tmp Hermitian between the pad (or derivative multiply)
// and the 2-D C2R: ky0_hermitian_project(tmp, batch) on the call's stream, one thread per (batch, kx pair), grid
// (ceil(batch (Nx/2 + 1) / 256), 1, 1), block (256, 1, 1).
void expect_ky0_project(const OpEventRecord& ev, const void* tmp, int batch, uintptr_t stream, unsigned int grid_x)
{
  EXPECT_EQ(ev.kind, OpEventKind::KernelLaunch);
  EXPECT_EQ(ev.func, reinterpret_cast<const void*>(&ky0_hermitian_project));
  EXPECT_EQ(ev.ptr0, tmp) << "the projection must act on GradPerp::tmp, not the compact input";
  EXPECT_EQ(ev.bytes_arg, static_cast<size_t>(batch));
  EXPECT_EQ(ev.stream, stream);
  EXPECT_EQ(ev.grid.x, grid_x);
  EXPECT_EQ(ev.grid.y, 1u);
  EXPECT_EQ(ev.grid.z, 1u);
  EXPECT_EQ(ev.block.x, ky0_project_threads);
  EXPECT_EQ(ev.block.y, 1u);
  EXPECT_EQ(ev.block.z, 1u);
}

// Contract 5: GradPerp launch sequence across C2R, dxC2R, dyC2R, and R2C (both use_fft_callbacks=true and false,
// plus ExBshear and nonTwist).
TEST(M1CompactHost, GradPerpLaunchSequencePadC2RAndPackOrMaskR2C)
{
  const RuntimeBaseline base = snapshot_rt();

  for (bool use_cb : {true, false}) {
    SCOPED_TRACE(std::string("use_fft_callbacks=") + (use_cb ? "true" : "false"));
    DeckFile file(make_host_deck(
        64, 64, 16, 4, 8, 1, /*nonlinear_mode=*/true, /*boltzmann_elec=*/true,
        /*write_fields=*/false, /*write_moms=*/false, /*write_fluxes=*/false, "",
        std::string("[Expert]\n use_fft_callbacks = ") + (use_cb ? "true\n" : "false\n")));
    Parameters pars(0, 1, MPI_COMM_WORLD);
    pars.parallel_io = false;
    pars.get_nml_vars(file.name());
    ASSERT_EQ(pars.use_fft_callbacks, use_cb);
    Grids grids(&pars);
    grids.init_ks_and_coords();

    const int slabs = 2;
    const int batch = grids.Nz * slabs;  // 32
    cudaStream_t custom_stream = nullptr;
    (void)checkCuda(cudaStreamCreate(&custom_stream));

    {
      g_rt.device_alloc_log.clear();
      GradPerp gp(&pars, &grids, batch, element_count(grids.NxNycNz, slabs), custom_stream);
      ASSERT_EQ(g_rt.device_alloc_log.size(), 1u);
      const void* gp_tmp = g_rt.device_alloc_log[0].first;
      EXPECT_EQ(g_rt.device_alloc_log[0].second, sizeof(cuComplex) * element_count(grids.NxNycNz, slabs));

      cuComplex* compact_in = nullptr;
      cuComplex* compact_out = nullptr;
      float* real_buf = nullptr;
      (void)checkCuda(cudaMalloc(reinterpret_cast<void**>(&compact_in),
                                 sizeof(cuComplex) * element_count(grids.NakyNakxNz, slabs)));
      (void)checkCuda(cudaMalloc(reinterpret_cast<void**>(&compact_out),
                                 sizeof(cuComplex) * element_count(grids.NakyNakxNz, slabs)));
      (void)checkCuda(cudaMalloc(reinterpret_cast<void**>(&real_buf),
                                 sizeof(float) * element_count(grids.NxNyNz, slabs)));

      // Expected padded dGk = ((33-1)/32+1, (64-1)/16+1, 32) = (2, 4, 32), dBk = (32, 16, 1).
      // Expected compact dGk_compact = ((22-1)/32+1, (43-1)/16+1, 32) = (1, 3, 32), dBk_compact = (22, 16, 1).
      const dim3 want_dGk(2, 4, static_cast<unsigned int>(batch));
      const dim3 want_dBk(32, 16, 1);
      const dim3 want_dGk_compact(1, 3, static_cast<unsigned int>(batch));
      const dim3 want_dBk_compact(22, 16, 1);
      const uintptr_t want_stream = reinterpret_cast<uintptr_t>(custom_stream);
      // Expected dG_ky0.x = ceil(32 * (64/2 + 1) / 256) = ceil(1056 / 256) = 5.
      const unsigned int want_dG_ky0 = 5;

      // 5a. C2R: grad_perp_pad_c2r(tmp, compact_in, batch) on dGk -> ky0_hermitian_project(tmp, batch) ->
      //     cufftExecC2R(tmp, real_buf).
      g_rt.op_events.clear();
      g_rt.record_ops = true;
      gp.C2R(compact_in, real_buf);
      g_rt.record_ops = false;
      ASSERT_EQ(g_rt.op_events.size(), 3u);
      EXPECT_EQ(g_rt.op_events[0].kind, OpEventKind::KernelLaunch);
      EXPECT_EQ(g_rt.op_events[0].func, reinterpret_cast<const void*>(&grad_perp_pad_c2r));
      EXPECT_EQ(g_rt.op_events[0].grid.x, want_dGk.x);
      EXPECT_EQ(g_rt.op_events[0].grid.y, want_dGk.y);
      EXPECT_EQ(g_rt.op_events[0].grid.z, want_dGk.z);
      EXPECT_EQ(g_rt.op_events[0].block.x, want_dBk.x);
      EXPECT_EQ(g_rt.op_events[0].block.y, want_dBk.y);
      EXPECT_EQ(g_rt.op_events[0].stream, want_stream);
      EXPECT_EQ(g_rt.op_events[0].ptr0, gp_tmp);
      EXPECT_EQ(g_rt.op_events[0].ptr1, compact_in);
      EXPECT_EQ(g_rt.op_events[0].int_arg, batch);

      expect_ky0_project(g_rt.op_events[1], gp_tmp, batch, want_stream, want_dG_ky0);

      EXPECT_EQ(g_rt.op_events[2].kind, OpEventKind::FftC2R);
      EXPECT_EQ(g_rt.op_events[2].stream, want_stream);
      EXPECT_EQ(g_rt.op_events[2].ptr0, gp_tmp);
      EXPECT_EQ(g_rt.op_events[2].ptr1, real_buf);

      // 5b. dxC2R & dyC2R: grad_perp_pad_c2r when callbacks=true, ikx_kernel / iky_kernel when callbacks=false; dxC2R
      //     then projects tmp before its C2R, dyC2R does not (its ky = 0 input is i ky G = 0).
      g_rt.op_events.clear();
      g_rt.record_ops = true;
      gp.dxC2R(compact_in, real_buf);
      gp.dyC2R(compact_in, real_buf);
      g_rt.record_ops = false;
      ASSERT_EQ(g_rt.op_events.size(), 5u);
      EXPECT_EQ(g_rt.op_events[0].kind, OpEventKind::KernelLaunch);
      EXPECT_EQ(g_rt.op_events[0].func,
                use_cb ? reinterpret_cast<const void*>(&grad_perp_pad_c2r)
                       : reinterpret_cast<const void*>(&ikx_kernel));
      EXPECT_EQ(g_rt.op_events[0].grid.x, want_dGk.x);
      EXPECT_EQ(g_rt.op_events[0].grid.y, want_dGk.y);
      EXPECT_EQ(g_rt.op_events[0].grid.z, want_dGk.z);
      EXPECT_EQ(g_rt.op_events[0].ptr0, gp_tmp);
      EXPECT_EQ(g_rt.op_events[0].ptr1, compact_in);
      expect_ky0_project(g_rt.op_events[1], gp_tmp, batch, want_stream, want_dG_ky0);
      EXPECT_EQ(g_rt.op_events[2].kind, OpEventKind::FftC2R);
      EXPECT_EQ(g_rt.op_events[2].ptr0, gp_tmp);
      EXPECT_EQ(g_rt.op_events[2].ptr1, real_buf);

      EXPECT_EQ(g_rt.op_events[3].kind, OpEventKind::KernelLaunch);
      EXPECT_EQ(g_rt.op_events[3].func,
                use_cb ? reinterpret_cast<const void*>(&grad_perp_pad_c2r)
                       : reinterpret_cast<const void*>(&iky_kernel));
      EXPECT_EQ(g_rt.op_events[3].grid.x, want_dGk.x);
      EXPECT_EQ(g_rt.op_events[3].grid.y, want_dGk.y);
      EXPECT_EQ(g_rt.op_events[3].grid.z, want_dGk.z);
      EXPECT_EQ(g_rt.op_events[3].ptr0, gp_tmp);
      EXPECT_EQ(g_rt.op_events[3].ptr1, compact_in);
      EXPECT_EQ(g_rt.op_events[4].kind, OpEventKind::FftC2R);
      EXPECT_EQ(g_rt.op_events[4].ptr0, gp_tmp);
      EXPECT_EQ(g_rt.op_events[4].ptr1, real_buf);

      // 5c. R2C across all 3 R2CStore modes: cufftExecR2C(real_buf -> tmp) followed by grad_perp_pack_r2c (callbacks)
      //     or mask_and_scale_kernel (!callbacks) on dGk_compact writing compact_out.
      for (R2CStore store : {R2CStore::assign, R2CStore::accumulate, R2CStore::onto_zero}) {
        g_rt.op_events.clear();
        g_rt.record_ops = true;
        gp.R2C(real_buf, compact_out, store);
        g_rt.record_ops = false;
        ASSERT_EQ(g_rt.op_events.size(), 2u);
        EXPECT_EQ(g_rt.op_events[0].kind, OpEventKind::FftR2C);
        EXPECT_EQ(g_rt.op_events[0].stream, want_stream);
        EXPECT_EQ(g_rt.op_events[0].ptr0, real_buf);
        EXPECT_EQ(g_rt.op_events[0].ptr1, gp_tmp)
            << "R2C must transform into padded GradPerp::tmp before packing into compact_out";

        EXPECT_EQ(g_rt.op_events[1].kind, OpEventKind::KernelLaunch);
        EXPECT_EQ(g_rt.op_events[1].func,
                  use_cb ? reinterpret_cast<const void*>(&grad_perp_pack_r2c)
                         : reinterpret_cast<const void*>(&mask_and_scale_kernel));
        EXPECT_EQ(g_rt.op_events[1].grid.x, want_dGk_compact.x);
        EXPECT_EQ(g_rt.op_events[1].grid.y, want_dGk_compact.y);
        EXPECT_EQ(g_rt.op_events[1].grid.z, want_dGk_compact.z);
        EXPECT_EQ(g_rt.op_events[1].block.x, want_dBk_compact.x);
        EXPECT_EQ(g_rt.op_events[1].block.y, want_dBk_compact.y);
        EXPECT_EQ(g_rt.op_events[1].stream, want_stream);
        EXPECT_EQ(g_rt.op_events[1].ptr0, compact_out);
        EXPECT_EQ(g_rt.op_events[1].ptr1, gp_tmp);
        EXPECT_EQ(g_rt.op_events[1].int_arg, batch);
        EXPECT_EQ(g_rt.op_events[1].store_mode, static_cast<int>(store));
      }

      (void)checkCuda(cudaFree(real_buf));
      (void)checkCuda(cudaFree(compact_out));
      (void)checkCuda(cudaFree(compact_in));
    }
    (void)checkCuda(cudaStreamDestroy(custom_stream));
  }

  // Also verify ExBshear (!callbacks -> ikxstar_kernel) and nonTwist (iKx_mult_ntft) dxC2R launch sequence.
  {
    DeckFile exb_file(make_host_deck(
        32, 32, 8, 2, 4, 1, /*nonlinear_mode=*/true, /*boltzmann_elec=*/true,
        /*write_fields=*/false, /*write_moms=*/false, /*write_fluxes=*/false, "",
        "[Expert]\n use_fft_callbacks = false\n", " ExBshear = true\n g_exb = 0.1\n"));
    Parameters pars(0, 1, MPI_COMM_WORLD);
    pars.parallel_io = false;
    pars.get_nml_vars(exb_file.name());
    ASSERT_TRUE(pars.ExBshear);
    Grids grids(&pars);
    grids.init_ks_and_coords();
    ASSERT_NE(grids.kxstar, nullptr);
    g_rt.device_alloc_log.clear();
    GradPerp gp(&pars, &grids, grids.Nz, static_cast<size_t>(grids.NxNycNz));
    ASSERT_EQ(g_rt.device_alloc_log.size(), 1u);
    const void* gp_tmp = g_rt.device_alloc_log[0].first;
    cuComplex* compact_in = nullptr;
    float* real_buf = nullptr;
    (void)checkCuda(cudaMalloc(reinterpret_cast<void**>(&compact_in), sizeof(cuComplex) * grids.NakyNakxNz));
    (void)checkCuda(cudaMalloc(reinterpret_cast<void**>(&real_buf), sizeof(float) * grids.NxNyNz));
    g_rt.op_events.clear();
    g_rt.record_ops = true;
    gp.dxC2R(compact_in, real_buf);
    g_rt.record_ops = false;
    ASSERT_EQ(g_rt.op_events.size(), 3u);
    EXPECT_EQ(g_rt.op_events[0].func, reinterpret_cast<const void*>(&ikxstar_kernel));
    EXPECT_EQ(g_rt.op_events[0].ptr0, gp_tmp);
    EXPECT_EQ(g_rt.op_events[0].ptr1, compact_in);
    EXPECT_EQ(g_rt.op_events[0].ptr2, grids.kxstar);
    // dG_ky0.x = ceil(8 * (32/2 + 1) / 256) = ceil(136 / 256) = 1
    expect_ky0_project(g_rt.op_events[1], gp_tmp, grids.Nz, 0, 1);
    EXPECT_EQ(g_rt.op_events[2].kind, OpEventKind::FftC2R);
    (void)checkCuda(cudaFree(real_buf));
    (void)checkCuda(cudaFree(compact_in));
  }

  {
    DeckFile ntft_file(make_host_deck(
        32, 32, 8, 2, 4, 1, /*nonlinear_mode=*/true, /*boltzmann_elec=*/true,
        /*write_fields=*/false, /*write_moms=*/false, /*write_fluxes=*/false, " nonTwist = true\n"));
    Parameters pars(0, 1, MPI_COMM_WORLD);
    pars.parallel_io = false;
    pars.get_nml_vars(ntft_file.name());
    Grids grids(&pars);
    grids.init_ks_and_coords();
    ASSERT_NE(grids.iKx, nullptr);
    g_rt.device_alloc_log.clear();
    GradPerp gp(&pars, &grids, grids.Nz * 3, element_count(grids.NxNycNz, 3));
    ASSERT_EQ(g_rt.device_alloc_log.size(), 1u);
    const void* gp_tmp = g_rt.device_alloc_log[0].first;
    cuComplex* compact_in = nullptr;
    float* real_buf = nullptr;
    (void)checkCuda(cudaMalloc(reinterpret_cast<void**>(&compact_in), sizeof(cuComplex) * element_count(grids.NakyNakxNz, 3)));
    (void)checkCuda(cudaMalloc(reinterpret_cast<void**>(&real_buf), sizeof(float) * element_count(grids.NxNyNz, 3)));
    g_rt.op_events.clear();
    g_rt.record_ops = true;
    gp.dxC2R(compact_in, real_buf);
    g_rt.record_ops = false;
    ASSERT_EQ(g_rt.op_events.size(), 3u);
    EXPECT_EQ(g_rt.op_events[0].func, reinterpret_cast<const void*>(&iKx_mult_ntft));
    EXPECT_EQ(g_rt.op_events[0].ptr0, gp_tmp);
    EXPECT_EQ(g_rt.op_events[0].ptr1, compact_in);
    EXPECT_EQ(g_rt.op_events[0].ptr2, grids.iKx);
    EXPECT_EQ(g_rt.op_events[0].int_arg, 3);
    // dG_ky0.x = ceil(24 * (32/2 + 1) / 256) = ceil(408 / 256) = 2
    expect_ky0_project(g_rt.op_events[1], gp_tmp, grids.Nz * 3, 0, 2);
    EXPECT_EQ(g_rt.op_events[2].kind, OpEventKind::FftC2R);
    (void)checkCuda(cudaFree(real_buf));
    (void)checkCuda(cudaFree(compact_in));
  }

  // Verify MAX_BLOCK_DIM_YZ (65535) clamping on dGk.z and dGk_compact.z for batch_size > 65535.
  for (bool use_cb : {true, false}) {
    DeckFile big_batch_file(make_host_deck(
        16, 16, 8, 2, 4, 1, /*nonlinear_mode=*/true, /*boltzmann_elec=*/true,
        /*write_fields=*/false, /*write_moms=*/false, /*write_fluxes=*/false, "",
        std::string("[Expert]\n use_fft_callbacks = ") + (use_cb ? "true\n" : "false\n")));
    Parameters pars(0, 1, MPI_COMM_WORLD);
    pars.parallel_io = false;
    pars.get_nml_vars(big_batch_file.name());
    ASSERT_EQ(pars.use_fft_callbacks, use_cb);
    Grids grids(&pars);
    grids.init_ks_and_coords();
    const int big_batch = 100000;
    GradPerp gp(&pars, &grids, big_batch, static_cast<size_t>(grids.NxNycNz));
    cuComplex* compact_buf = nullptr;
    float* real_buf = nullptr;
    (void)checkCuda(cudaMalloc(reinterpret_cast<void**>(&compact_buf), sizeof(cuComplex) * grids.NakyNakxNz));
    (void)checkCuda(cudaMalloc(reinterpret_cast<void**>(&real_buf), sizeof(float) * grids.NxNyNz));
    g_rt.op_events.clear();
    g_rt.record_ops = true;
    gp.C2R(compact_buf, real_buf);
    gp.R2C(real_buf, compact_buf, R2CStore::assign);
    g_rt.record_ops = false;
    ASSERT_EQ(g_rt.op_events.size(), 5u);
    EXPECT_EQ(g_rt.op_events[0].func, reinterpret_cast<const void*>(&grad_perp_pad_c2r));
    EXPECT_EQ(g_rt.op_events[0].grid.z, static_cast<unsigned int>(MAX_BLOCK_DIM_YZ));
    EXPECT_EQ(g_rt.op_events[0].int_arg, big_batch);
    // dG_ky0.x = ceil(100000 * (16/2 + 1) / 256) = ceil(900000 / 256) = 3516 (1-D: no MAX_BLOCK_DIM_YZ clamp)
    expect_ky0_project(g_rt.op_events[1], g_rt.op_events[0].ptr0, big_batch, 0, 3516);
    EXPECT_EQ(g_rt.op_events[2].kind, OpEventKind::FftC2R);
    EXPECT_EQ(g_rt.op_events[3].kind, OpEventKind::FftR2C);
    EXPECT_EQ(g_rt.op_events[4].func,
              use_cb ? reinterpret_cast<const void*>(&grad_perp_pack_r2c)
                     : reinterpret_cast<const void*>(&mask_and_scale_kernel));
    EXPECT_EQ(g_rt.op_events[4].grid.z, static_cast<unsigned int>(MAX_BLOCK_DIM_YZ));
    EXPECT_EQ(g_rt.op_events[4].int_arg, big_batch);
    (void)checkCuda(cudaFree(real_buf));
    (void)checkCuda(cudaFree(compact_buf));
  }

  expect_clean_teardown(base);
}

// Contract 6: MomentsG::restart_write and MomentsG::restart_read compact round-trip (!domain_change and domain_change
// upsampling with nx_mult=2, ny_mult=2, nl_add=1, nm_add=2, x0_mult=2, y0_mult=2, including negative kx modes).
TEST(M1CompactHost, MomentsGRestartRoundTripAndDomainChangeCompactMapping)
{
  const RuntimeBaseline base = snapshot_rt();
  {
    // Coarse run: Nx=16, Ny=16, Nz=8, Nl=2, Nm=4, Ns=1 -> old_Nakx=11 (kxmax=5), old_Naky=6.
    DeckFile coarse_file(make_host_deck(16, 16, 8, 2, 4, 1, /*nonlinear_mode=*/false, /*boltzmann_elec=*/true));
    const std::string restart_nc = coarse_file.stem() + ".restart.nc";

    Parameters pars_c(0, 1, MPI_COMM_WORLD);
    pars_c.parallel_io = false;
    pars_c.get_nml_vars(coarse_file.name());
    pars_c.save_for_restart = true;
    pars_c.restart_to_file = restart_nc;
    Grids grids_c(&pars_c);
    S_alpha_geo geo_c(&pars_c, &grids_c);
    ASSERT_EQ(grids_c.Nakx, 11);
    ASSERT_EQ(grids_c.Naky, 6);

    Diagnostics_GK diag_c(&pars_c, &grids_c, &geo_c, nullptr, nullptr);
    MomentsG g_write(&pars_c, &grids_c, 0);
    const size_t coarse_itot = element_count(grids_c.NakyNakxNz, grids_c.Nm, grids_c.Nl);
    auto make_coarse_val = [&](int iky, int iakx, int k, int l, int m) -> cuComplex {
      const int s = compact_kx_to_signed_kx(iakx, grids_c.Nakx);
      return make_cuComplex(static_cast<float>(1000 * (m + 1) + 100 * (l + 1) + 10 * k + s + 0.125 * iky),
                            static_cast<float>(-50.0 * s + 3.0 * iky - 0.5 * (k + 1)));
    };
    for (int m = 0; m < grids_c.Nm; ++m) {
      for (int l = 0; l < grids_c.Nl; ++l) {
        for (int k = 0; k < grids_c.Nz; ++k) {
          for (int iakx = 0; iakx < grids_c.Nakx; ++iakx) {
            for (int iky = 0; iky < grids_c.Naky; ++iky) {
              const size_t idx = iky + static_cast<size_t>(grids_c.Naky) *
                                           (iakx + static_cast<size_t>(grids_c.Nakx) *
                                                       (k + static_cast<size_t>(grids_c.Nz) *
                                                                (l + static_cast<size_t>(grids_c.Nl) * m)));
              g_write.G()[idx] = make_coarse_val(iky, iakx, k, l, m);
            }
          }
        }
      }
    }
    MomentsG* g_arr_c[1] = {&g_write};
    double t_saved = 1.25;
    diag_c.restart_write(g_arr_c, &t_saved);

    // 6a. Same-grid (!domain_change) restart_read with scale = 1.5 onto non-zero G_hold, masking (0, 0).
    pars_c.restart = true;
    pars_c.domain_change = false;
    pars_c.scale = 1.5f;
    pars_c.restart_from_file = restart_nc;
    MomentsG g_read_same(&pars_c, &grids_c, 0);
    for (size_t i = 0; i < coarse_itot; ++i) {
      g_read_same.G()[i] = make_cuComplex(2.0f, -1.0f);
    }
    g_mask_dims = HostMaskDims{true, grids_c.Naky, grids_c.Nakx, grids_c.Nz, grids_c.Nmoms};
    double t_read_same = -1.0;
    g_read_same.restart_read(&t_read_same);
    g_mask_dims = HostMaskDims{};
    EXPECT_DOUBLE_EQ(t_read_same, 1.25);
    for (int m = 0; m < grids_c.Nm; ++m) {
      for (int l = 0; l < grids_c.Nl; ++l) {
        for (int k = 0; k < grids_c.Nz; ++k) {
          for (int iakx = 0; iakx < grids_c.Nakx; ++iakx) {
            for (int iky = 0; iky < grids_c.Naky; ++iky) {
              const size_t idx = iky + static_cast<size_t>(grids_c.Naky) *
                                           (iakx + static_cast<size_t>(grids_c.Nakx) *
                                                       (k + static_cast<size_t>(grids_c.Nz) *
                                                                (l + static_cast<size_t>(grids_c.Nl) * m)));
              if (iky == 0 && iakx == 0) {
                EXPECT_EQ(g_read_same.G()[idx].x, 0.0f);
                EXPECT_EQ(g_read_same.G()[idx].y, 0.0f);
              } else {
                const cuComplex orig = make_coarse_val(iky, iakx, k, l, m);
                EXPECT_FLOAT_EQ(g_read_same.G()[idx].x, 1.5f * orig.x + 2.0f);
                EXPECT_FLOAT_EQ(g_read_same.G()[idx].y, 1.5f * orig.y - 1.0f);
              }
            }
          }
        }
      }
    }

    // 6b. Upsampled domain_change restart_read: Fine Nx=32, Ny=32, Nz=8, Nl=3, Nm=6 (Nakx=21, Naky=11)
    //     reading from coarse (old_Nakx=11, old_Naky=6, old_Nl=2, old_Nm=4) with nx_mult=2, ny_mult=2,
    //     nl_add=1, nm_add=2, x0_mult=2, y0_mult=2, scale=2.0.
    //     Proves count[4..5] = {old_Nakx, old_Naky} (no NC_EEDGE) and negative signed kx maps via
    //     signed_kx_to_compact_kx(ikx_signed_new, Nakx) rather than Nx + ikx_signed_new!
    const RuntimeBaseline fine_base = snapshot_rt();
    {
      DeckFile fine_file(make_host_deck(32, 32, 8, 3, 6, 1, /*nonlinear_mode=*/false, /*boltzmann_elec=*/true));
      Parameters pars_f(0, 1, MPI_COMM_WORLD);
      pars_f.parallel_io = false;
      pars_f.get_nml_vars(fine_file.name());
      pars_f.restart = true;
      pars_f.domain_change = true;
      pars_f.nx_mult = 2;
      pars_f.ny_mult = 2;
      pars_f.ntheta_mult = 1;
      pars_f.nl_add = 1;
      pars_f.nm_add = 2;
      pars_f.x0_mult = 2;
      pars_f.y0_mult = 2;
      pars_f.scale = 2.0f;
      pars_f.restart_from_file = restart_nc;
      Grids grids_f(&pars_f);
      ASSERT_EQ(grids_f.Nakx, 21);
      ASSERT_EQ(grids_f.Naky, 11);

      MomentsG g_read_fine(&pars_f, &grids_f, 0);
      const size_t fine_itot = element_count(grids_f.NakyNakxNz, grids_f.Nm, grids_f.Nl);
      for (size_t i = 0; i < fine_itot; ++i) {
        g_read_fine.G()[i] = make_cuComplex(0.0f, 0.0f);
      }
      g_mask_dims = HostMaskDims{true, grids_f.Naky, grids_f.Nakx, grids_f.Nz, grids_f.Nmoms};
      double t_read_fine = -1.0;
      g_read_fine.restart_read(&t_read_fine);
      g_mask_dims = HostMaskDims{};
      EXPECT_DOUBLE_EQ(t_read_fine, 1.25);

      // Independent base-transcribed signed-kx oracle (does not call compact_modes.h helpers).
      std::vector<cuComplex> want_fine(fine_itot, make_cuComplex(0.0f, 0.0f));
      const int kxmax_c = (grids_c.Nx - 1) / 3;
      const int kxmax_f = (grids_f.Nx - 1) / 3;
      for (int m = 0; m < grids_c.Nm; ++m) {
        for (int l = 0; l < grids_c.Nl; ++l) {
          for (int k = 0; k < grids_c.Nz; ++k) {
            for (int iakx_old = 0; iakx_old < grids_c.Nakx; ++iakx_old) {
              const int s_old = (iakx_old <= kxmax_c) ? iakx_old : (iakx_old - (2 * kxmax_c + 1));
              const int s_new = s_old * 2;
              if (std::abs(s_new) <= kxmax_f) {
                const int iakx_new = (s_new >= 0) ? s_new : ((2 * kxmax_f + 1) + s_new);
                for (int j = 0; j < grids_c.Naky; ++j) {
                  const int jj = j * 2;
                  if (jj < grids_f.Naky && !(jj == 0 && iakx_new == 0)) {
                    const size_t dst = jj + static_cast<size_t>(grids_f.Naky) *
                                                (iakx_new + static_cast<size_t>(grids_f.Nakx) *
                                                                (k + static_cast<size_t>(grids_f.Nz) *
                                                                         (l + static_cast<size_t>(grids_f.Nl) * m)));
                    const cuComplex orig = make_coarse_val(j, iakx_old, k, l, m);
                    want_fine[dst] = make_cuComplex(2.0f * orig.x, 2.0f * orig.y);
                  }
                }
              }
            }
          }
        }
      }
      // Specifically verify negative-kx upsampled slot s_old = -2 -> s_new = -4 -> iakx_new = 17 (NOT 32 - 4 = 28!).
      const size_t neg4_probe = 2 + static_cast<size_t>(grids_f.Naky) * 17ULL;
      ASSERT_NE(want_fine[neg4_probe].x, 0.0f);
      for (size_t idx = 0; idx < fine_itot; ++idx) {
        EXPECT_FLOAT_EQ(g_read_fine.G()[idx].x, want_fine[idx].x) << "domain_change mismatch at flat index " << idx;
        EXPECT_FLOAT_EQ(g_read_fine.G()[idx].y, want_fine[idx].y) << "domain_change mismatch at flat index " << idx;
      }
    }
    expect_clean_teardown(fine_base);

    // 6c. M1-RESTART-NTHETA-SILENT refusal: domain_change = true with ntheta_mult != 1 (Nz = 16 = 2 * old_Nz = 2 * 8)
    //     must exit(1) naming nz_mult before reading a truncated z slab (which stock/base refused via NC_EEDGE).
    {
      DeckFile z2_file(make_host_deck(16, 16, 16, 2, 4, 1, /*nonlinear_mode=*/false, /*boltzmann_elec=*/true));
      Parameters pars_z2(0, 1, MPI_COMM_WORLD);
      pars_z2.parallel_io = false;
      pars_z2.get_nml_vars(z2_file.name());
      pars_z2.restart = true;
      pars_z2.domain_change = true;
      pars_z2.ntheta_mult = 2;
      pars_z2.restart_from_file = restart_nc;
      Grids grids_z2(&pars_z2);
      MomentsG g_z2(&pars_z2, &grids_z2, 0);
      expect_exit_1_with_message(
          [&]() {
            double t_z2 = -1.0;
            g_z2.restart_read(&t_z2);
          },
          "Cannot restart with nz_mult = 2: resampling the restart state in z is not implemented.",
          "MomentsG::restart_read domain_change && ntheta_mult == 2");
    }

    // 6d. Hermite-split upper rank (m_lo > 0) domain_change restart_read:
    //     (i) Partial overlap: Nm_glob=6, nm_add=2 (old_Nm=4) on rank 1 of 2 -> m_lo=3, Nm=3, read_Nm=1:
    //         local m=0 (global m=3) loads coarse m=3 scaled onto G_hold, while local m=1..2 preserve G_hold!
    //     (ii) Disjoint padded upper rank: Nm_glob=8, nm_add=4 (old_Nm=4) on rank 1 of 2 -> m_lo=4, Nm=4, read_Nm=0:
    //          iitot == 0 skips nc_get_vara cleanly and preserves G_hold across all 4 local moments!
    {
      DeckFile split6_file(make_host_deck(32, 32, 8, 2, 6, 1, /*nonlinear_mode=*/false, /*boltzmann_elec=*/true));
      Parameters pars_s6(1, 2, MPI_COMM_WORLD);
      pars_s6.parallel_io = false;
      pars_s6.use_NCCL = false;
      pars_s6.get_nml_vars(split6_file.name());
      pars_s6.restart = true;
      pars_s6.domain_change = true;
      pars_s6.nx_mult = 2;
      pars_s6.ny_mult = 2;
      pars_s6.x0_mult = 2;
      pars_s6.y0_mult = 2;
      pars_s6.nm_add = 2;
      pars_s6.scale = 2.0f;
      pars_s6.restart_from_file = restart_nc;
      Grids grids_s6(&pars_s6);
      ASSERT_EQ(grids_s6.m_lo, 3);
      ASSERT_EQ(grids_s6.Nm, 3);

      MomentsG g_s6(&pars_s6, &grids_s6, 0);
      const size_t s6_itot = element_count(grids_s6.NakyNakxNz, grids_s6.Nm, grids_s6.Nl);
      for (size_t i = 0; i < s6_itot; ++i) g_s6.G()[i] = make_cuComplex(0.5f, -0.25f);
      g_mask_dims = HostMaskDims{true, grids_s6.Naky, grids_s6.Nakx, grids_s6.Nz, grids_s6.Nmoms};
      double t_s6 = -1.0;
      g_s6.restart_read(&t_s6);
      g_mask_dims = HostMaskDims{};
      EXPECT_DOUBLE_EQ(t_s6, 1.25);
      // Probe local m=0 (global m=3, negative kx s_old=-2 -> iakx_new=17, ky=2): 2.0 * coarse + G_hold
      const size_t m0_neg4 = 2 + static_cast<size_t>(grids_s6.Naky) * 17ULL;
      const cuComplex c_m3 = make_coarse_val(1, grids_c.Nakx - 2, 0, 0, 3);
      EXPECT_FLOAT_EQ(g_s6.G()[m0_neg4].x, 2.0f * c_m3.x + 0.5f);
      EXPECT_FLOAT_EQ(g_s6.G()[m0_neg4].y, 2.0f * c_m3.y - 0.25f);
      // Probe local m=1 (global m=4 >= old_Nm=4): untouched G_hold (except masked (0, 0))
      const size_t m1_neg4 =
          2 + static_cast<size_t>(grids_s6.Naky) *
                  (17ULL + static_cast<size_t>(grids_s6.Nakx) * static_cast<size_t>(grids_s6.Nz) * grids_s6.Nl);
      EXPECT_FLOAT_EQ(g_s6.G()[m1_neg4].x, 0.5f);
      EXPECT_FLOAT_EQ(g_s6.G()[m1_neg4].y, -0.25f);

      DeckFile split8_file(make_host_deck(16, 16, 8, 2, 8, 1, /*nonlinear_mode=*/false, /*boltzmann_elec=*/true));
      Parameters pars_s8(1, 2, MPI_COMM_WORLD);
      pars_s8.parallel_io = false;
      pars_s8.use_NCCL = false;
      pars_s8.get_nml_vars(split8_file.name());
      pars_s8.restart = true;
      pars_s8.domain_change = true;
      pars_s8.nm_add = 4;
      pars_s8.scale = 2.0f;
      pars_s8.restart_from_file = restart_nc;
      Grids grids_s8(&pars_s8);
      ASSERT_EQ(grids_s8.m_lo, 4);
      ASSERT_EQ(grids_s8.Nm, 4);
      MomentsG g_s8(&pars_s8, &grids_s8, 0);
      const size_t s8_itot = element_count(grids_s8.NakyNakxNz, grids_s8.Nm, grids_s8.Nl);
      for (size_t i = 0; i < s8_itot; ++i) g_s8.G()[i] = make_cuComplex(0.75f, -0.5f);
      g_mask_dims = HostMaskDims{true, grids_s8.Naky, grids_s8.Nakx, grids_s8.Nz, grids_s8.Nmoms};
      double t_s8 = -1.0;
      g_s8.restart_read(&t_s8);
      g_mask_dims = HostMaskDims{};
      EXPECT_DOUBLE_EQ(t_s8, 1.25);
      size_t checked_s8 = 0;
      for (int m_loc = 0; m_loc < grids_s8.Nm; ++m_loc) {
        for (int l = 0; l < grids_s8.Nl; ++l) {
          const int lm = l + grids_s8.Nl * m_loc;
          const cuComplex* ptr = g_s8.G(lm);
          for (int k = 0; k < grids_s8.Nz; ++k) {
            for (int iakx = 0; iakx < grids_s8.Nakx; ++iakx) {
              for (int iky = 0; iky < grids_s8.Naky; ++iky) {
                const int idx = iky + grids_s8.Naky * (iakx + grids_s8.Nakx * k);
                if (iky == 0 && iakx == 0) {
                  EXPECT_FLOAT_EQ(ptr[idx].x, 0.0f);
                  EXPECT_FLOAT_EQ(ptr[idx].y, 0.0f);
                } else {
                  EXPECT_FLOAT_EQ(ptr[idx].x, 0.75f);
                  EXPECT_FLOAT_EQ(ptr[idx].y, -0.5f);
                }
                ++checked_s8;
              }
            }
          }
        }
      }
      EXPECT_EQ(checked_s8, s8_itot);
    }

    std::error_code ec;
    std::filesystem::remove(restart_nc, ec);
  }
  (void)base;
  expect_no_rt_errors();
}

// ---------------------------------------------------------------------------
// 7. MomentsG::syncMPI > 4 GiB multi-chunk ghost exchange without int32 truncation
// ---------------------------------------------------------------------------

TEST(M1CompactHost, MomentsGSyncMpiLargeByteCountChunkedWithoutInt32Truncation)
{
  // Compact-admitted multi-rank Hermite-split grid (Nx=1024, Ny=1024, Nz=1200 -> Nakx=683, Naky=342,
  // NakyNakxNz = 280,303,200): padded base GX stopped cleanly at state_index_violations (630,374,400 * 4 > INT_MAX),
  // whereas M1 admits the compact state (280,303,200 * 4 = 1,121,212,800 <= INT_MAX) with a ghost slab of
  // 280,303,200 * 2 * 8 = 4,484,851,200 B (> 2^32, which truncated to 189,883,904 B when narrowed to 32-bit int).
  constexpr size_t kChunk = size_t{1} << 30;
  constexpr size_t kTotalBytes = 4484851200ULL;
  constexpr size_t kTailBytes = kTotalBytes - 4 * kChunk;
  static_assert(kTailBytes == 189883904ULL, "expected 4 * 1 GiB + 189,883,904 B");
  const size_t want_chunks[5] = {kChunk, kChunk, kChunk, kChunk, kTailBytes};

  auto write_slab_sentinels = [&](void* base_ptr, uint64_t seed) {
    mark_alloc_touched(base_ptr);
    char* p = static_cast<char*>(base_ptr);
    size_t off = 0;
    for (int c = 0; c < 5; ++c) {
      const uint64_t first_w = seed + static_cast<uint64_t>(c) * 0x10001ULL + 1ULL;
      const uint64_t last_w = seed + static_cast<uint64_t>(c) * 0x10001ULL + 2ULL;
      std::memcpy(p + off, &first_w, sizeof(uint64_t));
      std::memcpy(p + off + want_chunks[c] - sizeof(uint64_t), &last_w, sizeof(uint64_t));
      off += want_chunks[c];
    }
  };

  auto stage_recv_sentinels = [&](int peer, int tag, uint64_t seed) {
    auto& q = g_mpi_p2p.recv_sentinels[{peer, tag}];
    for (int c = 0; c < 5; ++c) {
      const uint64_t first_w = seed + static_cast<uint64_t>(c) * 0x20003ULL + 0xA1ULL;
      const uint64_t last_w = seed + static_cast<uint64_t>(c) * 0x20003ULL + 0xB2ULL;
      q.emplace_back(first_w, last_w);
    }
  };

  auto verify_ops_slice = [&](size_t start_idx, bool want_send, const void* base_ptr, int want_peer, int want_tag,
                              uint64_t seed, uint64_t stride, uint64_t lo_add, uint64_t hi_add) {
    ASSERT_LE(start_idx + 5, g_mpi_p2p.ops.size());
    const char* p = static_cast<const char*>(base_ptr);
    size_t off = 0;
    for (int c = 0; c < 5; ++c) {
      const MpiP2PRecord& op = g_mpi_p2p.ops[start_idx + c];
      EXPECT_EQ(op.is_send, want_send);
      EXPECT_EQ(op.buf, static_cast<const void*>(p + off));
      EXPECT_EQ(static_cast<size_t>(op.count), want_chunks[c]);
      EXPECT_EQ(op.peer, want_peer);
      EXPECT_EQ(op.tag, want_tag);
      EXPECT_EQ(op.first_u64, seed + static_cast<uint64_t>(c) * stride + lo_add);
      EXPECT_EQ(op.last_u64, seed + static_cast<uint64_t>(c) * stride + hi_add);
      if (!want_send) {
        uint64_t got_first = 0, got_last = 0;
        std::memcpy(&got_first, p + off, sizeof(uint64_t));
        std::memcpy(&got_last, p + off + want_chunks[c] - sizeof(uint64_t), sizeof(uint64_t));
        EXPECT_EQ(got_first, op.first_u64);
        EXPECT_EQ(got_last, op.last_u64);
      }
      off += want_chunks[c];
    }
    EXPECT_EQ(off, kTotalBytes);
  };

  // 7a. General branch (Nm_glob != nprocs_m): Nx=1024, Ny=1024, Nz=1200, Nl=1, nm_in=4, nprocs=2 (Nm=2, m_ghost=2).
  //     Run rank 0 (send right + recv right) and rank 1 (recv left + send left) through real Grids + MomentsG::sync().
  for (int rank : {0, 1}) {
    const RuntimeBaseline base_rt = snapshot_rt();
    {
      DeckFile df(make_host_deck(1024, 1024, 1200, 1, 4, 1, /*nonlinear_mode=*/false, /*boltzmann_elec=*/true));
      Parameters pars(rank, 2, MPI_COMM_WORLD);
      pars.get_nml_vars(df.name());
      pars.use_NCCL = false;
      Grids grids(&pars);
      ASSERT_EQ(grids.Nakx, 683);
      ASSERT_EQ(grids.Naky, 342);
      ASSERT_EQ(grids.NakyNakxNz, 280303200);
      ASSERT_EQ(grids.Nm, 2);
      ASSERT_EQ(grids.m_ghost, 2);
      MomentsG g(&pars, &grids);

      g_mpi_p2p = MpiP2PTracker{};
      g_mpi_p2p.active = true;
      if (rank == 0) {
        write_slab_sentinels(g.Gm(grids.Nm - grids.m_ghost), 0x11000000ULL);
        stage_recv_sentinels(/*peer=*/1, /*tag=*/2, 0x22000000ULL);
      } else {
        write_slab_sentinels(g.Gm(0), 0x33000000ULL);
        stage_recv_sentinels(/*peer=*/0, /*tag=*/1, 0x44000000ULL);
      }
      g.sync();
      g_mpi_p2p.active = false;

      EXPECT_EQ(g_mpi_p2p.bad_datatype, 0u);
      EXPECT_EQ(g_mpi_p2p.bad_count, 0u);
      EXPECT_EQ(g_mpi_p2p.bad_slice, 0u);
      ASSERT_EQ(g_mpi_p2p.ops.size(), 10u);
      if (rank == 0) {
        verify_ops_slice(0, /*want_send=*/true, g.Gm(0), /*want_peer=*/1, /*want_tag=*/1, 0x11000000ULL, 0x10001ULL, 1ULL,
                         2ULL);
        verify_ops_slice(5, /*want_send=*/false, g.Gm(2), /*want_peer=*/1, /*want_tag=*/2, 0x22000000ULL, 0x20003ULL,
                         0xA1ULL, 0xB2ULL);
      } else {
        verify_ops_slice(0, /*want_send=*/false, g.Gm(-2), /*want_peer=*/0, /*want_tag=*/1, 0x44000000ULL, 0x20003ULL,
                         0xA1ULL, 0xB2ULL);
        verify_ops_slice(5, /*want_send=*/true, g.Gm(0), /*want_peer=*/0, /*want_tag=*/2, 0x33000000ULL, 0x10001ULL, 1ULL,
                         2ULL);
      }
    }
    expect_clean_teardown(base_rt);
  }

  // 7b. Special branch (Nm_glob == nprocs_m && m_ghost == 2): Nx=1024, Ny=1024, Nz=1200, Nl=2, nm_in=5, nprocs=5,
  //     rank=2 (interior rank with +/-1 and +/-2 Hermite neighbours, exercising all 8 send/recv call sites at 4.18 GiB).
  {
    const RuntimeBaseline base_rt = snapshot_rt();
    {
      DeckFile df(make_host_deck(1024, 1024, 1200, 2, 5, 1, /*nonlinear_mode=*/false, /*boltzmann_elec=*/true));
      Parameters pars(2, 5, MPI_COMM_WORLD);
      pars.get_nml_vars(df.name());
      pars.use_NCCL = false;
      Grids grids(&pars);
      ASSERT_EQ(grids.Nm, 1);
      ASSERT_EQ(grids.Nm_glob, 5);
      ASSERT_EQ(grids.nprocs_m, 5);
      ASSERT_EQ(grids.m_ghost, 2);
      MomentsG g(&pars, &grids);

      g_mpi_p2p = MpiP2PTracker{};
      g_mpi_p2p.active = true;
      write_slab_sentinels(g.Gm(0), 0x55000000ULL);
      stage_recv_sentinels(/*peer=*/1, /*tag=*/1, 0x61000000ULL);
      stage_recv_sentinels(/*peer=*/3, /*tag=*/2, 0x62000000ULL);
      stage_recv_sentinels(/*peer=*/0, /*tag=*/1, 0x63000000ULL);
      stage_recv_sentinels(/*peer=*/4, /*tag=*/2, 0x64000000ULL);

      g.sync();
      g_mpi_p2p.active = false;

      EXPECT_EQ(g_mpi_p2p.bad_datatype, 0u);
      EXPECT_EQ(g_mpi_p2p.bad_count, 0u);
      EXPECT_EQ(g_mpi_p2p.bad_slice, 0u);
      ASSERT_EQ(g_mpi_p2p.ops.size(), 40u);
      verify_ops_slice(0, /*want_send=*/true, g.Gm(0), /*want_peer=*/3, /*want_tag=*/1, 0x55000000ULL, 0x10001ULL, 1ULL,
                       2ULL);
      verify_ops_slice(5, /*want_send=*/false, g.Gm(-1), /*want_peer=*/1, /*want_tag=*/1, 0x61000000ULL, 0x20003ULL,
                       0xA1ULL, 0xB2ULL);
      verify_ops_slice(10, /*want_send=*/true, g.Gm(0), /*want_peer=*/1, /*want_tag=*/2, 0x55000000ULL, 0x10001ULL, 1ULL,
                       2ULL);
      verify_ops_slice(15, /*want_send=*/false, g.Gm(1), /*want_peer=*/3, /*want_tag=*/2, 0x62000000ULL, 0x20003ULL,
                       0xA1ULL, 0xB2ULL);
      verify_ops_slice(20, /*want_send=*/true, g.Gm(0), /*want_peer=*/4, /*want_tag=*/1, 0x55000000ULL, 0x10001ULL, 1ULL,
                       2ULL);
      verify_ops_slice(25, /*want_send=*/false, g.Gm(-2), /*want_peer=*/0, /*want_tag=*/1, 0x63000000ULL, 0x20003ULL,
                       0xA1ULL, 0xB2ULL);
      verify_ops_slice(30, /*want_send=*/true, g.Gm(0), /*want_peer=*/0, /*want_tag=*/2, 0x55000000ULL, 0x10001ULL, 1ULL,
                       2ULL);
      verify_ops_slice(35, /*want_send=*/false, g.Gm(2), /*want_peer=*/4, /*want_tag=*/2, 0x64000000ULL, 0x20003ULL,
                       0xA1ULL, 0xB2ULL);
    }
    expect_clean_teardown(base_rt);
  }
  g_mpi_p2p = MpiP2PTracker{};
}

// Solver wrapper with field_solve_capturable() == false so RungeKutta3::advance executes uncaptured on stream 0
// under the host runtime interposer (matching test_b2e_stage_end.cu's UncapturedSolver).
class UncapturedHostSolver : public Solver {
 public:
  explicit UncapturedHostSolver(Solver& solver) : solver_(solver) {}
  void fieldSolve(MomentsG** G, Fields* f, cudaStream_t stream = 0) override { solver_.fieldSolve(G, f, stream); }

 private:
  Solver& solver_;
};

// Contract 8: FusedNL::to_spectral_stage_end & RungeKutta3::stage_end_in_nl() compact composition (B2e + M1).
TEST(M1CompactHost, FusedNLStageEndAndRk3StageOrderCompactContract)
{
  const RuntimeBaseline base = snapshot_rt();
  g_rt.stage_end_val_funcs.clear();
  g_rt.stage_end_ptr_funcs.clear();
  g_rt.stage_end_launches.clear();

#if defined(__HIPCC__)
  {
    DeckFile file(make_host_deck(32, 32, 8, 2, 4, 2, /*nonlinear_mode=*/true, /*boltzmann_elec=*/false));
    Parameters pars(0, 1, MPI_COMM_WORLD);
    pars.parallel_io = false;
    pars.get_nml_vars(file.name());
    pars.fixed_dt = true;
    Grids grids(&pars);
    S_alpha_geo geo(&pars, &grids);
    Linear_GK linear(&pars, &grids, &geo, nullptr);
    Nonlinear_GK nonlinear(&pars, &grids, &geo, nullptr);
    Solver_GK solver(&pars, &grids, &geo, nullptr);
    UncapturedHostSolver uncap(solver);
    RungeKutta3 rk3(&linear, &nonlinear, &uncap, &pars, &grids, nullptr, nullptr, pars.dt);
    EXPECT_FALSE(FusedNL::supported(&pars, &grids));
    EXPECT_EQ(nonlinear.stage_end_fuser(), nullptr);
    EXPECT_FALSE(rk3.stage_end_in_nl());
  }
#else
  const void* fn_plain = nullptr;
  const void* fn_add_val = nullptr;
  const void* fn_add_ptr = nullptr;
  const void* fn_end_val[3] = {nullptr, nullptr, nullptr};
  const void* fn_end_ptr[3] = {nullptr, nullptr, nullptr};

  // Part A: Direct FusedNL::to_spectral_stage_end dispatch, pairwise-distinct kernel stubs, and compact launch grid.
  {
    using Kind = FusedNL::StageEnd::Kind;
    DeckFile file(make_host_deck(32, 32, 8, 2, 4, 2, /*nonlinear_mode=*/true, /*boltzmann_elec=*/false));
    Parameters pars(0, 1, MPI_COMM_WORLD);
    pars.parallel_io = false;
    pars.get_nml_vars(file.name());
    Grids grids(&pars);
    ASSERT_EQ(grids.Nakx, 21);
    ASSERT_EQ(grids.Naky, 11);
    ASSERT_EQ(grids.Nyc, 17);
    ASSERT_EQ(grids.NakyNakxNz, 1848);
    ASSERT_TRUE(FusedNL::supported(&pars, &grids));

    FusedNL fused(FusedNL::geometry(&pars, &grids), 0, 0, 0, MPI_COMM_WORLD, nullptr);
    const size_t n_words = static_cast<size_t>(grids.NakyNakxNz) * static_cast<size_t>(grids.Nmoms);
    cuComplex *g0 = nullptr, *l = nullptr, *out = nullptr, *r1 = nullptr, *d = nullptr;
    rk_arith::Scaled2* coefs_d = nullptr;
    ASSERT_EQ(cudaMalloc(&g0, n_words * sizeof(cuComplex)), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&l, n_words * sizeof(cuComplex)), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&out, n_words * sizeof(cuComplex)), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&r1, n_words * sizeof(cuComplex)), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d, n_words * sizeof(cuComplex)), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&coefs_d, 2 * sizeof(rk_arith::Scaled2)), cudaSuccess);

    const rk_arith::Scaled2 c_add = rk_arith::scaled2(0.25, -0.5);
    const rk_arith::Scaled2 c_k = rk_arith::scaled2(1.5, -0.75);
    const rk_arith::Scaled2 coefs_h[2] = {c_add, c_k};
    ASSERT_EQ(cudaMemcpy(coefs_d, coefs_h, sizeof(coefs_h), cudaMemcpyHostToDevice), cudaSuccess);

    auto single_launch_func = [&](auto&& call) -> const void* {
      g_rt.op_events.clear();
      g_rt.record_ops = true;
      call();
      g_rt.record_ops = false;
      EXPECT_EQ(g_rt.op_events.size(), 1u);
      return g_rt.op_events.empty() ? nullptr : g_rt.op_events[0].func;
    };

    fn_plain = single_launch_func([&] { fused.to_spectral(out, R2CStore::assign); });
    fn_add_val = single_launch_func([&] { fused.to_spectral_add(g0, StepArg<rk_arith::Scaled2>(c_add), out); });
    fn_add_ptr =
        single_launch_func([&] { fused.to_spectral_add(g0, StepArg<rk_arith::Scaled2>::in_device(coefs_d), out); });

    const Kind kinds[3] = {Kind::rebuild, Kind::add, Kind::final};
    for (int ki = 0; ki < 3; ++ki) {
      const FusedNL::StageEnd end{kinds[ki], l, out, (ki == 0) ? r1 : nullptr, (ki == 2) ? d : nullptr};
      fn_end_val[ki] = single_launch_func([&] {
        fused.to_spectral_stage_end(g0, StepArgSet<rk_arith::Scaled2, 2>::values({c_add, c_k}), end);
      });
      fn_end_ptr[ki] = single_launch_func([&] {
        fused.to_spectral_stage_end(g0, StepArgSet<rk_arith::Scaled2, 2>::in_device({coefs_d, coefs_d + 1}), end);
      });
    }

    std::set<const void*> distinct{fn_plain, fn_add_val, fn_add_ptr};
    for (int ki = 0; ki < 3; ++ki) {
      ASSERT_NE(fn_end_val[ki], nullptr);
      ASSERT_NE(fn_end_ptr[ki], nullptr);
      distinct.insert(fn_end_val[ki]);
      distinct.insert(fn_end_ptr[ki]);
      g_rt.stage_end_val_funcs.insert(fn_end_val[ki]);
      g_rt.stage_end_ptr_funcs.insert(fn_end_ptr[ki]);
    }
    EXPECT_EQ(distinct.size(), 9u)
        << "kx_forward_kernel must instantiate 9 pairwise-distinct host stubs across plain + 2 add + 6 stage-end";

    g_rt.stage_end_launches.clear();
    g_rt.op_events.clear();
    g_rt.record_ops = true;
    for (int ki = 0; ki < 3; ++ki) {
      const FusedNL::StageEnd end{kinds[ki], l, out, (ki == 0) ? r1 : nullptr, (ki == 2) ? d : nullptr};
      fused.to_spectral_stage_end(g0, StepArgSet<rk_arith::Scaled2, 2>::values({c_add, c_k}), end);
      fused.to_spectral_stage_end(g0, StepArgSet<rk_arith::Scaled2, 2>::in_device({coefs_d, coefs_d + 1}), end);
    }
    g_rt.record_ops = false;

    ASSERT_EQ(g_rt.stage_end_launches.size(), 6u);
    const unsigned int want_chunks = 2u;  // chunks_of(Naky=11 -> 2), NOT chunks_of(Nyc=17 -> 3)
    const unsigned int want_slabs = 64u;  // slabs_g (8*2*4=64)
    for (int ki = 0; ki < 3; ++ki) {
      for (int dev = 0; dev < 2; ++dev) {
        const StageEndLaunchRecord& rec = g_rt.stage_end_launches[static_cast<size_t>(2 * ki + dev)];
        EXPECT_EQ(rec.func, dev ? fn_end_ptr[ki] : fn_end_val[ki]);
        EXPECT_EQ(rec.grid.x, want_chunks);
        EXPECT_EQ(rec.grid.y, want_slabs);
        EXPECT_EQ(rec.grid.z, 1u);
        EXPECT_EQ(rec.total_slabs, want_slabs);
        EXPECT_EQ(rec.block.x, 32u);
        EXPECT_EQ(rec.nyc, 17);
        EXPECT_EQ(rec.naky, 11);
        EXPECT_EQ(rec.nz, 8);
        EXPECT_EQ(rec.store_mode, static_cast<int>(R2CStore::onto_zero));
        EXPECT_EQ(rec.g0, g0);
        EXPECT_EQ(rec.res, out);
        EXPECT_EQ(rec.l, l);
        EXPECT_EQ(rec.r1, (ki == 0) ? static_cast<const void*>(r1) : nullptr);
        EXPECT_EQ(rec.d, (ki == 2) ? static_cast<const void*>(d) : nullptr);
        EXPECT_EQ(rec.on_device, dev == 1);
        if (dev == 0) {
          EXPECT_EQ(std::memcmp(&rec.add_val, &c_add, sizeof(rk_arith::Scaled2)), 0);
          EXPECT_EQ(std::memcmp(&rec.k_val, &c_k, sizeof(rk_arith::Scaled2)), 0);
        } else {
          EXPECT_EQ(rec.add_ptr, coefs_d);
          EXPECT_EQ(rec.k_ptr, coefs_d + 1);
        }
      }
    }

    EXPECT_EQ(cudaFree(coefs_d), cudaSuccess);
    EXPECT_EQ(cudaFree(d), cudaSuccess);
    EXPECT_EQ(cudaFree(r1), cudaSuccess);
    EXPECT_EQ(cudaFree(out), cudaSuccess);
    EXPECT_EQ(cudaFree(l), cudaSuccess);
    EXPECT_EQ(cudaFree(g0), cudaSuccess);
  }
  expect_clean_teardown(base);

  // Part B: RungeKutta3::advance on 2-species EM compact MomentsG executes linear-first + fused stage-end epilogue
  // with compact (Naky, Nakx) launch geometry and zero standalone stage-end kernels.
  {
    DeckFile file(make_host_deck(32, 32, 8, 2, 4, 2, /*nonlinear_mode=*/true, /*boltzmann_elec=*/false));
    Parameters pars(0, 1, MPI_COMM_WORLD);
    pars.parallel_io = false;
    pars.get_nml_vars(file.name());
    pars.fixed_dt = true;
    Grids grids(&pars);
    S_alpha_geo geo(&pars, &grids);
    Linear_GK linear(&pars, &grids, &geo, nullptr);
    Nonlinear_GK nonlinear(&pars, &grids, &geo, nullptr);
    Solver_GK solver(&pars, &grids, &geo, nullptr);
    UncapturedHostSolver uncap(solver);

    const RuntimeBaseline rk3_base = snapshot_rt();
    {
      MomentsG g0(&pars, &grids, 0);
      MomentsG g1(&pars, &grids, 1);
      MomentsG* G_arr[2] = {&g0, &g1};
      Fields fields(&pars, &grids);

      g_rt.device_alloc_log.clear();
      RungeKutta3 rk3(&linear, &nonlinear, &uncap, &pars, &grids, nullptr, nullptr, pars.dt);
      const std::vector<std::pair<void*, size_t>> rk3_allocs = g_rt.device_alloc_log;
      ASSERT_EQ(rk3_allocs.size(), 5u);  // RhsScratch[0] + 2 species * {GRhs1, G_q1}; G_q2 omitted under stage_end_in_nl()
      for (const auto& kv : rk3_allocs) {
        EXPECT_EQ(kv.second, grids.size_G) << "RungeKutta3 scratch MomentsG must allocate compact grids.size_G";
      }
      EXPECT_NE(nonlinear.stage_end_fuser(), nullptr);
      EXPECT_TRUE(rk3.stage_end_in_nl());

      g_rt.op_events.clear();
      g_rt.stage_end_launches.clear();
      g_rt.record_ops = true;
      double t = 0.0;
      ASSERT_TRUE(rk3.advance(&t, G_arr, &fields));
      g_rt.record_ops = false;

      EXPECT_EQ(rk3.step_captures(), 0);
      EXPECT_DOUBLE_EQ(t, pars.dt);
      ASSERT_EQ(g_rt.stage_end_launches.size(), 6u);  // 3 stages x 2 species

      const Rk3Coefs want_c = Rk3Coefs::of(pars.dt);
      const void* const rhs_linear_fn = reinterpret_cast<const void*>(&rhs_linear);
      const void* const j0phi_bpar_fn = reinterpret_cast<const void*>(&J0phiAndBparToGrid);
      const void* stage1_r1[2] = {nullptr, nullptr};
      const void* stage1_q1[2] = {nullptr, nullptr};
      const void* shared_rhs_scratch = nullptr;
      size_t prev_end_op = 0;

      for (int st = 0; st < 3; ++st) {
        for (int is = 0; is < 2; ++is) {
          const size_t idx = static_cast<size_t>(2 * st + is);
          const StageEndLaunchRecord& rec = g_rt.stage_end_launches[idx];
          EXPECT_EQ(rec.func, fn_end_val[st]);
          EXPECT_EQ(rec.grid.x, 2u);
          EXPECT_EQ(rec.grid.y, 64u);
          EXPECT_EQ(rec.grid.z, 1u);
          EXPECT_EQ(rec.total_slabs, 64u);
          EXPECT_EQ(rec.naky, 11);
          EXPECT_EQ(rec.nyc, 17);
          EXPECT_EQ(rec.nz, 8);
          EXPECT_EQ(rec.g0, G_arr[is]->G());
          EXPECT_FALSE(rec.on_device);

          // Verify B2e linear-first ordering on compact MomentsG in [prev_end_op, rec.op_index):
          //   Rhs[is]->set_zero() (cudaMemsetAsync grids.size_G) -> linear_->rhs (rhs_linear) ->
          //   nlps_stage_end (J0phiAndBparToGrid -> FusedNL inverse/ky_fused -> to_spectral_stage_end).
          std::ptrdiff_t zero_op = -1;
          std::ptrdiff_t rhs_lin_op = -1;
          std::ptrdiff_t nl_start_op = -1;
          for (size_t op = prev_end_op; op < rec.op_index; ++op) {
            const OpEventRecord& ev = g_rt.op_events[op];
            if (ev.kind == OpEventKind::MemsetAsync && ev.ptr0 == rec.l) {
              zero_op = static_cast<std::ptrdiff_t>(op);
              EXPECT_EQ(ev.int_arg, 0);
              EXPECT_EQ(ev.bytes_arg, grids.size_G);
            } else if (ev.kind == OpEventKind::KernelLaunch && ev.func == rhs_linear_fn) {
              rhs_lin_op = static_cast<std::ptrdiff_t>(op);
            } else if (ev.kind == OpEventKind::KernelLaunch && ev.func == j0phi_bpar_fn && nl_start_op < 0) {
              nl_start_op = static_cast<std::ptrdiff_t>(op);
            }
          }
          EXPECT_GE(zero_op, 0)
              << "B2e linear-first ordering requires Rhs[is]->set_zero on end.L before to_spectral_stage_end (stage="
              << st << ", is=" << is << ")";
          EXPECT_GT(rhs_lin_op, zero_op)
              << "rhs_linear must run after Rhs[is]->set_zero (stage=" << st << ", is=" << is << ")";
          EXPECT_GT(nl_start_op, rhs_lin_op)
              << "nlps_stage_end J0phiAndBparToGrid must run after linear_->rhs (stage=" << st << ", is=" << is << ")";
          prev_end_op = rec.op_index + 1;

          if (st == 0) {
            EXPECT_NE(rec.res, G_arr[is]->G());
            EXPECT_EQ(rec.l, rec.r1) << "Stage 1 rebuild must write GRhs1 in place over Rhs (R1 == L)";
            EXPECT_EQ(rec.d, nullptr);
            EXPECT_EQ(std::memcmp(&rec.add_val, &want_c.add1, sizeof(rk_arith::Scaled2)), 0);
            EXPECT_EQ(std::memcmp(&rec.k_val, &want_c.rebuild1, sizeof(rk_arith::Scaled2)), 0);
            stage1_r1[is] = rec.r1;
            stage1_q1[is] = rec.res;
          } else if (st == 1) {
            if (is == 0) shared_rhs_scratch = rec.l;
            EXPECT_EQ(rec.res, stage1_q1[is]) << "Stage 2 must update G_q1[is] in place when G_q2 is omitted";
            EXPECT_EQ(rec.l, shared_rhs_scratch);
            EXPECT_NE(rec.l, stage1_r1[is]);
            EXPECT_EQ(rec.r1, nullptr);
            EXPECT_EQ(rec.d, nullptr);
            EXPECT_EQ(std::memcmp(&rec.add_val, &want_c.add2, sizeof(rk_arith::Scaled2)), 0);
          } else {
            EXPECT_EQ(rec.res, G_arr[is]->G()) << "Stage 3 final must update G[is] in place (out == G0)";
            EXPECT_EQ(rec.l, shared_rhs_scratch);
            EXPECT_EQ(rec.r1, nullptr);
            EXPECT_EQ(rec.d, stage1_r1[is]) << "Stage 3 final must read Stage 1's GRhs1[is] as D";
            EXPECT_EQ(std::memcmp(&rec.add_val, &want_c.add3, sizeof(rk_arith::Scaled2)), 0);
            EXPECT_EQ(std::memcmp(&rec.k_val, &want_c.fin, sizeof(rk_arith::Scaled2)), 0);
          }
        }
      }

      // Confirm zero standalone stage-end kernels or non-stage-end to_spectral_add launches ran during rk3.advance.
      const std::set<const void*> forbidden_funcs{
          fn_add_val,
          fn_add_ptr,
          reinterpret_cast<const void*>(static_cast<void (*)(cuComplex*, const cuComplex*, const cuComplex*, cuComplex*,
                                                             rk_arith::Scaled2, rk_arith::Scaled2)>(
              &stage_rebuild_kernel<false>)),
          reinterpret_cast<const void*>(static_cast<void (*)(cuComplex*, const cuComplex*, const cuComplex*, cuComplex*,
                                                             const rk_arith::Scaled2*, const rk_arith::Scaled2*)>(
              &stage_rebuild_kernel<false>)),
          reinterpret_cast<const void*>(static_cast<void (*)(cuComplex*, float, const cuComplex*, float,
                                                             const cuComplex*)>(&add_scaled_kernel)),
          reinterpret_cast<const void*>(static_cast<void (*)(cuComplex*, const rk_arith::Scaled2*, const cuComplex*,
                                                             const cuComplex*)>(&add_scaled_kernel)),
          reinterpret_cast<const void*>(static_cast<void (*)(cuComplex*, const cuComplex*, const cuComplex*,
                                                             const cuComplex*, rk_arith::Scaled2, rk_arith::Scaled2)>(
              &stage_final_kernel)),
          reinterpret_cast<const void*>(static_cast<void (*)(
              cuComplex*, const cuComplex*, const cuComplex*, const cuComplex*, const rk_arith::Scaled2*,
              const rk_arith::Scaled2*)>(&stage_final_kernel)),
      };
      for (const OpEventRecord& ev : g_rt.op_events) {
        if (ev.kind == OpEventKind::KernelLaunch) {
          EXPECT_EQ(forbidden_funcs.count(ev.func), 0u)
              << "Standalone stage-end or plain to_spectral_add kernel launched despite stage_end_in_nl() == true";
        }
      }

      // Negative clauses of stage_end_in_nl(): forcing != nullptr and grids->nprocs > 1 on the same supported geometry.
      pars.forcing_index = 1;
      KzForcing forcing(&pars, &grids);
      RungeKutta3 rk3_forced(&linear, &nonlinear, &uncap, &pars, &grids, &forcing, nullptr, pars.dt);
      EXPECT_FALSE(rk3_forced.stage_end_in_nl());
    }
    expect_clean_teardown(rk3_base);
  }

  // Negative clause: multi-rank (nprocs == 2) refuses stage_end_in_nl().
  {
    DeckFile file(make_host_deck(32, 32, 8, 2, 4, 2, /*nonlinear_mode=*/true, /*boltzmann_elec=*/false));
    Parameters pars_mp(0, 2, MPI_COMM_WORLD);
    pars_mp.parallel_io = false;
    pars_mp.use_NCCL = false;
    pars_mp.get_nml_vars(file.name());
    pars_mp.fixed_dt = true;
    Grids grids_mp(&pars_mp);
    S_alpha_geo geo_mp(&pars_mp, &grids_mp);
    Linear_GK linear_mp(&pars_mp, &grids_mp, &geo_mp, nullptr);
    Nonlinear_GK nonlinear_mp(&pars_mp, &grids_mp, &geo_mp, nullptr);
    Solver_GK solver_mp(&pars_mp, &grids_mp, &geo_mp, nullptr);
    UncapturedHostSolver uncap_mp(solver_mp);
    RungeKutta3 rk3_mp(&linear_mp, &nonlinear_mp, &uncap_mp, &pars_mp, &grids_mp, nullptr, nullptr, pars_mp.dt);
    ASSERT_EQ(grids_mp.nprocs, 2);
    EXPECT_NE(nonlinear_mp.stage_end_fuser(), nullptr);
    EXPECT_FALSE(rk3_mp.stage_end_in_nl());
  }

  // Negative clause: ExBshear == true refuses stage_end_in_nl() even when FusedNL::supported is true.
  {
    DeckFile file(make_host_deck(32, 32, 8, 2, 4, 1, /*nonlinear_mode=*/true, /*boltzmann_elec=*/true,
                                 /*write_fields=*/false, /*write_moms=*/false, /*write_fluxes=*/false,
                                 /*domain_extra=*/"", /*extra_sections=*/"",
                                 /*physics_extra=*/" ExBshear = true\n g_exb = 0.05\n"));
    Parameters pars_exb(0, 1, MPI_COMM_WORLD);
    pars_exb.parallel_io = false;
    pars_exb.get_nml_vars(file.name());
    pars_exb.fixed_dt = true;
    ASSERT_TRUE(pars_exb.ExBshear);
    Grids grids_exb(&pars_exb);
    S_alpha_geo geo_exb(&pars_exb, &grids_exb);
    Linear_GK linear_exb(&pars_exb, &grids_exb, &geo_exb, nullptr);
    Nonlinear_GK nonlinear_exb(&pars_exb, &grids_exb, &geo_exb, nullptr);
    Solver_GK solver_exb(&pars_exb, &grids_exb, &geo_exb, nullptr);
    ExB_GK exb(&pars_exb, &grids_exb, &geo_exb, &solver_exb);
    UncapturedHostSolver uncap_exb(solver_exb);
    RungeKutta3 rk3_exb(&linear_exb, &nonlinear_exb, &uncap_exb, &pars_exb, &grids_exb, nullptr, &exb, pars_exb.dt);
    EXPECT_NE(nonlinear_exb.stage_end_fuser(), nullptr);
    EXPECT_FALSE(rk3_exb.stage_end_in_nl());
  }

  // Negative clause + fallback control: 16x16x8 (!FusedNL::supported) sets stage_end_fuser() == nullptr,
  // stage_end_in_nl() == false, and launches standalone stage-end kernels on compact MomentsG.
  {
    DeckFile file(make_host_deck(16, 16, 8, 2, 4, 1, /*nonlinear_mode=*/true, /*boltzmann_elec=*/true));
    Parameters pars_fb(0, 1, MPI_COMM_WORLD);
    pars_fb.parallel_io = false;
    pars_fb.get_nml_vars(file.name());
    pars_fb.fixed_dt = true;
    Grids grids_fb(&pars_fb);
    S_alpha_geo geo_fb(&pars_fb, &grids_fb);
    Linear_GK linear_fb(&pars_fb, &grids_fb, &geo_fb, nullptr);
    Nonlinear_GK nonlinear_fb(&pars_fb, &grids_fb, &geo_fb, nullptr);
    Solver_GK solver_fb(&pars_fb, &grids_fb, &geo_fb, nullptr);
    UncapturedHostSolver uncap_fb(solver_fb);
    MomentsG g0_fb(&pars_fb, &grids_fb, 0);
    MomentsG* G_fb[1] = {&g0_fb};
    Fields fields_fb(&pars_fb, &grids_fb);
    RungeKutta3 rk3_fb(&linear_fb, &nonlinear_fb, &uncap_fb, &pars_fb, &grids_fb, nullptr, nullptr, pars_fb.dt);
    EXPECT_EQ(nonlinear_fb.stage_end_fuser(), nullptr);
    EXPECT_FALSE(rk3_fb.stage_end_in_nl());

    g_rt.op_events.clear();
    g_rt.stage_end_launches.clear();
    g_rt.record_ops = true;
    double t_fb = 0.0;
    ASSERT_TRUE(rk3_fb.advance(&t_fb, G_fb, &fields_fb));
    g_rt.record_ops = false;

    EXPECT_TRUE(g_rt.stage_end_launches.empty());
    const void* const fn_rebuild =
        reinterpret_cast<const void*>(static_cast<void (*)(cuComplex*, const cuComplex*, const cuComplex*, cuComplex*,
                                                           rk_arith::Scaled2, rk_arith::Scaled2)>(
            &stage_rebuild_kernel<false>));
    const void* const fn_final =
        reinterpret_cast<const void*>(static_cast<void (*)(cuComplex*, const cuComplex*, const cuComplex*,
                                                           const cuComplex*, rk_arith::Scaled2, rk_arith::Scaled2)>(
            &stage_final_kernel));
    size_t saw_rebuild = 0, saw_final = 0;
    for (const OpEventRecord& ev : g_rt.op_events) {
      if (ev.kind == OpEventKind::KernelLaunch && ev.func == fn_rebuild) saw_rebuild++;
      if (ev.kind == OpEventKind::KernelLaunch && ev.func == fn_final) saw_final++;
    }
    EXPECT_EQ(saw_rebuild, 1u);
    EXPECT_EQ(saw_final, 1u);
  }
#endif

  g_rt.stage_end_val_funcs.clear();
  g_rt.stage_end_ptr_funcs.clear();
  g_rt.stage_end_launches.clear();
  (void)base;
  expect_no_rt_errors();
}

}  // namespace

int main(int argc, char* argv[])
{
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
