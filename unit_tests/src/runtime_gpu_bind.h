#pragma once
// The device this rank's CUDA runtime selected, as the runtime reports it: one line per rank,
//   RUNTIME_GPU_BIND rank=<r> dev=<device index> name=<device name> uuid=GPU-<uuid>
// (the format of test_fs61_forcing, test_fs63_fixed_dt and test_m1_compact). A launcher's view of the node, such as
// nvidia-smi -L, does not follow CUDA_VISIBLE_DEVICES and can list GPUs this rank never uses; this line is what the run
// itself bound, so a lane can require one GPU model and distinct UUIDs across ranks from it. Call after cudaSetDevice.
#include <cstdio>
#include "gpu_defs.h"
#include "get_error.h"

inline void print_runtime_gpu_bind(int rank)
{
  int dev = -1;
  cudaDeviceProp prop{};
  checkCuda(cudaGetDevice(&dev));
  checkCuda(cudaGetDeviceProperties(&prop, dev));
#if !defined(__HIPCC__)
  const unsigned char* u = reinterpret_cast<const unsigned char*>(prop.uuid.bytes);
  std::printf(
      "RUNTIME_GPU_BIND rank=%d dev=%d name=%s uuid=GPU-%02x%02x%02x%02x-%02x%02x-%02x%02x-%02x%02x-%02x%02x%02x%02x%02x%02x\n",
      rank, dev, prop.name, u[0], u[1], u[2], u[3], u[4], u[5], u[6], u[7], u[8], u[9], u[10], u[11], u[12], u[13], u[14],
      u[15]);
#else
  std::printf("RUNTIME_GPU_BIND rank=%d dev=%d name=%s uuid=HIP-dev%d\n", rank, dev, prop.name, dev);
#endif
  std::fflush(stdout);
}
