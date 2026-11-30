#pragma once
// The stop file (E15): a run stops after the step at whose end the file <run_name>.stop exists. One decision for all
// ranks of comm: rank 0 tests for the file and removes it, and every rank takes rank 0's answer, so that all ranks leave
// the time loop after the same step (a rank that stopped alone would leave the others waiting in the next step's
// collectives). Collective over comm: every rank calls it once per step, at the same step.
// The CPU test unit_tests/src/test_stop_file.cpp runs it on 1, 2 and 4 MPI ranks.
#include <mpi.h>
#include <sys/stat.h>
#include <cstdio>

inline bool stop_file_requested(const char* path, MPI_Comm comm)
{
  int rank = 0;
  MPI_Comm_rank(comm, &rank);
  int stop = 0;
  if (rank == 0) {
    struct stat buffer;
    stop = stat(path, &buffer) == 0;
    if (stop) std::remove(path);
  }
  MPI_Bcast(&stop, 1, MPI_INT, 0, comm);
  return stop != 0;
}
