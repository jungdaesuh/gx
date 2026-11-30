// CPU unit test of the stop-file decision (include/stop_file.h, E15) on 1, 2 and 4 MPI ranks (mpirun -n N; no GPU).
// Every rank of a run must take the same decision at the same step, or the ranks that stop leave the others waiting
// in the next step's collectives. Cases, each on every rank, each answer gathered from all ranks:
//   1. no stop file: no rank stops;
//   2. rank 0 creates the stop file, then every rank decides, ranks other than 0 300 ms later than rank 0 (as a slower
//      rank reaches the end of its step later): every rank stops, and the file is gone afterwards (removed once);
//   3. the next step: no rank stops (the request is not seen twice);
//   4. the file created by the last rank instead of rank 0: every rank stops.
// The base's per-rank stat-and-remove fails case 2 on two or more ranks: rank 0 removes the file before the others
// look. Exit status 0 when every check passes on every rank; each failure prints one line with its rank.
#include "stop_file.h"

#include <mpi.h>
#include <unistd.h>

#include <chrono>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <string>
#include <thread>
#include <vector>

namespace {

int rank = 0;
int ranks = 1;
int failures = 0;
int checks = 0;

void check(bool ok, const std::string& what)
{
  ++checks;
  if (!ok) {
    ++failures;
    std::cout << "FAIL (rank " << rank << " of " << ranks << "): " << what << "\n";
  }
}

bool exists(const std::string& path)
{
  std::ifstream f(path);
  return f.good();
}

// One decision per rank, ranks other than `first` 300 ms after it; returns every rank's answer (on every rank).
std::vector<int> decide_all(const std::string& path, int first)
{
  MPI_Barrier(MPI_COMM_WORLD);
  if (rank != first) std::this_thread::sleep_for(std::chrono::milliseconds(300));
  const int stop = stop_file_requested(path.c_str(), MPI_COMM_WORLD) ? 1 : 0;
  std::vector<int> all(static_cast<size_t>(ranks), -1);
  MPI_Allgather(&stop, 1, MPI_INT, all.data(), 1, MPI_INT, MPI_COMM_WORLD);
  return all;
}

bool all_equal(const std::vector<int>& v, int value)
{
  for (int x : v)
    if (x != value) return false;
  return true;
}

std::string str(const std::vector<int>& v)
{
  std::string s = "{";
  for (size_t i = 0; i < v.size(); ++i) s += (i ? ", " : "") + std::to_string(v[i]);
  return s + "}";
}

}  // namespace

int main(int argc, char* argv[])
{
  MPI_Init(&argc, &argv);
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &ranks);

  // one path for all ranks (rank 0's pid), in the working directory as GX's <run_name>.stop
  int pid = rank == 0 ? static_cast<int>(getpid()) : 0;
  MPI_Bcast(&pid, 1, MPI_INT, 0, MPI_COMM_WORLD);
  const std::string path = "test_stop_file_" + std::to_string(pid) + ".stop";
  if (rank == 0) std::remove(path.c_str());

  const std::vector<int> none = decide_all(path, 0);
  check(all_equal(none, 0), "1. no stop file: no rank stops; answers " + str(none));

  if (rank == 0) std::ofstream(path) << "stop\n";
  const std::vector<int> requested = decide_all(path, 0);
  check(all_equal(requested, 1), "2. stop file created by rank 0: every rank stops; answers " + str(requested));
  MPI_Barrier(MPI_COMM_WORLD);
  check(!exists(path), "2. the stop file is removed after the decision");

  const std::vector<int> after = decide_all(path, 0);
  check(all_equal(after, 0), "3. the next step: no rank stops again; answers " + str(after));

  const int last = ranks - 1;
  if (rank == last) std::ofstream(path) << "stop\n";
  const std::vector<int> from_last = decide_all(path, last);
  check(all_equal(from_last, 1), "4. stop file created by the last rank: every rank stops; answers " + str(from_last));
  MPI_Barrier(MPI_COMM_WORLD);
  if (rank == 0) std::remove(path.c_str());

  int global_failures = 0;
  MPI_Allreduce(&failures, &global_failures, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
  if (rank == 0) {
    std::cout << "test_stop_file on " << ranks << " ranks: " << (global_failures == 0 ? "PASS" : "FAIL") << " ("
              << checks << " checks per rank, " << global_failures << " failures on all ranks)\n";
  }
  MPI_Finalize();
  return global_failures == 0 ? 0 : 1;
}
