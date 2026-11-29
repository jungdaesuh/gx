#pragma once
#include "gpu_defs.h"
#include <assert.h>
#include <cstdio>
#include <cstdlib>

// Capture-time error interception for StepGraph::run: while a host thread is recording a StepGraph step, checkCuda()
// throws GxCaptureError instead of calling cudaDeviceReset()/exit(EXIT_FAILURE) on a single rank before peers reach
// the collective end_capture MPI_Allreduce vote. Outside capture, checkCuda() retains its original fatal abort.
struct GxCaptureError {
  cudaError_t cuda_err;
  bool replayable;
  const char* domain;
  const char* func;
  const char* file;
  int line;
  unsigned int raw_code;
};

namespace gx_capture_detail {

inline bool& active_flag()
{
  static thread_local bool active = false;
  return active;
}

inline bool& non_replayable_flag()
{
  static thread_local bool non_replayable = false;
  return non_replayable;
}

inline ncclResult_t& unwind_nccl_error_flag()
{
  static thread_local ncclResult_t err = ncclSuccess;
  return err;
}

inline bool is_non_replayable()
{
  return non_replayable_flag();
}

inline ncclResult_t unwind_nccl_error()
{
  return unwind_nccl_error_flag();
}

inline bool cuda_error_replayable_during_capture(cudaError_t code)
{
  switch (code) {
#if !defined(__HIPCC__)
    case cudaErrorIllegalAddress:
    case cudaErrorIllegalInstruction:
    case cudaErrorMisalignedAddress:
    case cudaErrorInvalidAddressSpace:
    case cudaErrorInvalidPc:
    case cudaErrorLaunchFailure:
    case cudaErrorAssert:
    case cudaErrorHardwareStackError:
    case cudaErrorECCUncorrectable:
    case cudaErrorDeviceUninitialized:
    case cudaErrorNoDevice:
      return false;
#else
    case hipErrorIllegalAddress:
    case hipErrorLaunchFailure:
    case hipErrorAssert:
    case hipErrorNoDevice:
      return false;
#endif
    default:
      return true;
  }
}

inline bool nccl_error_replayable_during_capture(ncclResult_t code)
{
  switch (code) {
    case ncclSystemError:
    case ncclInternalError:
    case ncclRemoteError:
      return false;
    default:
      return true;
  }
}

struct Scope {
  bool prev_active;
  bool prev_non_replayable;
  ncclResult_t prev_unwind_nccl_err;
  Scope()
      : prev_active(active_flag()),
        prev_non_replayable(non_replayable_flag()),
        prev_unwind_nccl_err(unwind_nccl_error_flag())
  {
    active_flag() = true;
    non_replayable_flag() = false;
    unwind_nccl_error_flag() = ncclSuccess;
  }
  ~Scope()
  {
    active_flag() = prev_active;
    non_replayable_flag() = prev_non_replayable;
    unwind_nccl_error_flag() = prev_unwind_nccl_err;
  }
  Scope(const Scope&) = delete;
  Scope& operator=(const Scope&) = delete;
};

inline void mark_non_replayable()
{
  if (active_flag()) non_replayable_flag() = true;
}

inline void mark_unwind_nccl_failure(ncclResult_t err)
{
  if (active_flag() && err != ncclSuccess) {
    non_replayable_flag() = true;
    unwind_nccl_error_flag() = err;
  }
}

}  // namespace gx_capture_detail

// Convenience macro for checking CUDA/cuFFT/NCCL runtime API results; wrap it around any runtime
// API call. Aborts on error, and is always active -- it is not gated on release builds.
#define checkCuda(val)           __checkCudaErrors__ ( (val), #val, __FILE__, __LINE__ )

template <typename T>
inline T __checkCudaErrors__(T code, const char *func, const char *file, int line) 
{
  if (code) {
    if (gx_capture_detail::active_flag()) {
      const cudaError_t cerr = static_cast<cudaError_t>(code);
      const bool replayable = !gx_capture_detail::non_replayable_flag()
                              && gx_capture_detail::cuda_error_replayable_during_capture(cerr);
      throw GxCaptureError{cerr, replayable, "CUDA", func, file, line, static_cast<unsigned int>(code)};
    }
    fprintf(stderr, "CUDA error: %s (code=%d)  \"%s\" at %s:%d \n", cudaGetErrorString(code), (unsigned int)code, func, file, line);
    cudaDeviceReset();
    exit(EXIT_FAILURE);
  }
  return code;
}

// Name of a cuFFT result code. Only codes defined by cuFFT 11 (CUDA 12), cuFFT 12 (CUDA 13) and hipFFT are named;
// others print as their number only.
inline const char* cufftResultName(cufftResult code)
{
  switch (code) {
    case CUFFT_SUCCESS:                   return "CUFFT_SUCCESS";
    case CUFFT_INVALID_PLAN:              return "CUFFT_INVALID_PLAN";
    case CUFFT_ALLOC_FAILED:              return "CUFFT_ALLOC_FAILED";
    case CUFFT_INVALID_TYPE:              return "CUFFT_INVALID_TYPE";
    case CUFFT_INVALID_VALUE:             return "CUFFT_INVALID_VALUE";
    case CUFFT_INTERNAL_ERROR:            return "CUFFT_INTERNAL_ERROR";
    case CUFFT_EXEC_FAILED:               return "CUFFT_EXEC_FAILED";
    case CUFFT_SETUP_FAILED:              return "CUFFT_SETUP_FAILED";
    case CUFFT_INVALID_SIZE:              return "CUFFT_INVALID_SIZE";
    case CUFFT_UNALIGNED_DATA:            return "CUFFT_UNALIGNED_DATA";
    case CUFFT_INVALID_DEVICE:            return "CUFFT_INVALID_DEVICE";
    case CUFFT_NO_WORKSPACE:              return "CUFFT_NO_WORKSPACE";
    case CUFFT_NOT_IMPLEMENTED:           return "CUFFT_NOT_IMPLEMENTED";
    case CUFFT_NOT_SUPPORTED:             return "CUFFT_NOT_SUPPORTED";
    default:                              return "unnamed cufftResult";
  }
}

template <>
inline cufftResult __checkCudaErrors__(cufftResult code, const char *func, const char *file, int line) 
{
  if (code) {
    if (gx_capture_detail::active_flag()) {
      const bool replayable = !gx_capture_detail::non_replayable_flag();
      throw GxCaptureError{cudaErrorStreamCaptureInvalidated, replayable, "cuFFT", func, file, line,
                           static_cast<unsigned int>(code)};
    }
    fprintf(stderr, "cuFFT error: %s (code=%d)  \"%s\" at %s:%d \n", cufftResultName(code), (unsigned int)code, func, file, line);
    cudaDeviceReset();
    exit(EXIT_FAILURE);
  }
  return code;
}

template <>
inline ncclResult_t __checkCudaErrors__(ncclResult_t code, const char *func, const char *file, int line) 
{
  if (code) {
    if (gx_capture_detail::active_flag()) {
      const bool replayable = !gx_capture_detail::non_replayable_flag()
                              && gx_capture_detail::nccl_error_replayable_during_capture(code);
      throw GxCaptureError{cudaErrorStreamCaptureInvalidated, replayable, "NCCL", func, file, line,
                           static_cast<unsigned int>(code)};
    }
    fprintf(stderr, "CUDA error: (code=%d)  \"%s\" at %s:%d \n", (unsigned int)code, func, file, line);
    cudaDeviceReset();
    exit(EXIT_FAILURE);
  }
  return code;
}
 
inline cudaError_t print_cudims(dim3 dimGrid, dim3 dimBlock) {
  printf("dimBlock: %d %d %d dimGrid: %d %d %d\n", dimBlock.x, dimBlock.y, dimBlock.z, dimGrid.x, dimGrid.y, dimGrid.z);
  return checkCuda(cudaGetLastError());
}
