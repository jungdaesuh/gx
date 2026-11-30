#pragma once
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <mpi.h>

// Stops the VMEC geometry module after an error it has reported. Inside GX the module runs on rank 0 only while
// the other ranks wait in MPI_Barrier (src/geometry.cu), so a plain exit would leave them waiting: abort the whole
// job when MPI is running; the standalone tool (no MPI_Init) exits with the code.
[[noreturn]] inline void vmec_module_abort(int code) {
  std::cout << std::flush;
  std::fflush(stdout);
  int mpi_initialized = 0, mpi_finalized = 0;
  MPI_Initialized(&mpi_initialized);
  MPI_Finalized(&mpi_finalized);
  if (mpi_initialized && !mpi_finalized) MPI_Abort(MPI_COMM_WORLD, code);
  std::exit(code);
}
