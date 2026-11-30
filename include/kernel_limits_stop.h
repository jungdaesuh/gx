#pragma once
// Stopping the run on a kernel limit (kernel_limits.h). MPI_Abort ends every rank of the run's communicator even when
// only some ranks find the limit; the ranks that find it print it. Exit status 1, as for an invalid input.
#include "gpu_defs.h"
#include "kernel_limits.h"

#include <mpi.h>
#include <cstdio>
#include <vector>

static_assert(kGridYZMax == MAX_BLOCK_DIM_YZ, "kernel_limits.h's gridDim.y/z limit differs from gpu_defs.h's");

inline void stop_on_kernel_limits(const std::vector<KernelLimit>& v, int iproc, MPI_Comm comm)
{
  if (v.empty()) return;
  std::printf("Error (rank %d): this input exceeds what GX's kernels support (FS-45, FS-46, registry APP-15):\n", iproc);
  for (const KernelLimit& k : v)
    std::printf("  %s = %llu, above %llu: %s\n", k.quantity, static_cast<unsigned long long>(k.value),
                static_cast<unsigned long long>(k.limit), k.where);
  std::fflush(stdout);
  MPI_Abort(comm, 1);
}

// Checks a dim3 as formed for its launch; call it where the dim3 is formed, under the condition its launch runs under.
template <typename Grid>
inline void check_launch_grid(const Grid& g, const char* where, int iproc, MPI_Comm comm)
{
  if (launch_grid_fits(g.x, g.y, g.z)) return;
  stop_on_kernel_limits(launch_grid_violations(g.x, g.y, g.z, where), iproc, comm);
}
