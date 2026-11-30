// CPU unit test of flat_index and grid_stride (include/thread_index.h, FS-45 / review AUD1 design B), the thread-index
// arithmetic of get_id1/2/3 and of the grid-stride loops (device_funcs.cu).
//   Exact: the index equals blockIdx*blockDim + threadIdx in 64 bits for every launch whose threads number below 2^32,
//     including grids of 2^24 blocks and more: rhs_linear's auto shapes of the round-2 audit (grid_x 16809984 at
//     i_share 16, 33554432 at 8, 16809728 at 32) and the KREHM bracket grid of 2^24 blocks, whose stride the old
//     __umul24 form made 0.
//   Bitwise: wherever every operand is below 2^24 (every launch the old form handled), the value equals the old
//     __umul24 form, emulated here as the product of the low 24 bits of each operand, modulo 2^32.
//   Grid-stride loops (grid_stride_range_x/_yz, grid_stride_blocks), replayed on the host over the grids the kernels
//   launch:
//     - the KREHM bracket's x loop (round-3 audit F1): for (2048, 1024, 768) and (1024, 1024, 1026), more than 2^30
//       points on a one-pass grid, every thread visits exactly its own point, never a wrapped one;
//     - the chain loops on y (round-3 audit F3): the periodic run (2048, 3072, 1) has 1397760 chains of one link, a y
//       grid of 87360 blocks of 16; clamped at 65535 blocks, the loop visits every chain point exactly once. Below the
//       cap (2048, 2048, 1: 58269 blocks) each thread visits only its own index, the assignment of the old one-pass
//       guard, so the outputs are bitwise there;
//     - a y or z loop over INT_MAX elements on the largest stride (1024 x 65535) never wraps.
//   y_launches, the GradParallelNTFT chain launches (round-4 audit F27: the NTFT kernels keep their one-pass guard):
//     below the cap it is the one launch the base formed; above it, the launches, replayed with the kernels' guard
//     (local index < the class's chain count), take every chain exactly once and none past the class.
// Exit status 0 when every check passes; each failure prints one line.
#include "thread_index.h"

#include <climits>
#include <cstdint>
#include <iostream>
#include <string>
#include <vector>

namespace {

int checks = 0;
int failures = 0;

void check(bool ok, const std::string& what) {
  ++checks;
  if (!ok) {
    ++failures;
    std::cout << "FAIL: " << what << "\n";
  }
}

// the old device expression: __umul24(a, b) is the low 32 bits of (a mod 2^24) * (b mod 2^24)
unsigned int umul24(unsigned int a, unsigned int b) {
  return static_cast<unsigned int>(static_cast<std::uint64_t>(a & 0xffffffu) * (b & 0xffffffu));
}

}  // namespace

int main() {
  // exact for large grids: the last thread of each launch
  struct Launch { const char* name; std::uint64_t blocks, threads; };
  const Launch launches[] = {
    {"rhs_linear auto i_share 16, grid_x 16809984 (A100, 1024 x 1024 x 512, Nl 5, Nm 1)", 16809984, 16},
    {"rhs_linear i_share 8, grid_x 33554432 (RTX 5090, 1024 x 2046 x 256, Nl 6)", 33554432, 8},
    {"rhs_linear auto i_share 32, grid_x 16809728 (65535 x 1024 x 16)", 16809728, 32},
    {"KREHM bracket, 2^24 blocks of 32 (1024 x 1024 x 512)", std::uint64_t{1} << 24, 32},
    {"2^25 blocks of 128", std::uint64_t{1} << 25, 128},
  };
  for (const Launch& l : launches) {
    const unsigned int b = static_cast<unsigned int>(l.blocks - 1), d = static_cast<unsigned int>(l.threads);
    const std::uint64_t want = (l.blocks - 1)*l.threads + (l.threads - 1);
    check(flat_index(b, d, d - 1) == want, std::string(l.name) + ": last thread index " +
                                               std::to_string(flat_index(b, d, d - 1)) + ", want " + std::to_string(want));
    const std::uint64_t stride = l.blocks*l.threads;
    if (stride < (std::uint64_t{1} << 32))
      check(grid_stride(d, static_cast<unsigned int>(l.blocks)) == stride, std::string(l.name) + ": grid stride");
  }
  check(grid_stride(32, 1u << 24) == (1u << 29), "grid stride with gridDim = 2^24 is 2^29, not 0");

  // bitwise against the old form below 2^24: a sweep over blockIdx and blockDim, including the edges
  const unsigned int blocks[] = {0, 1, 2, 31, 255, 4095, 65535, 1u << 20, (1u << 24) - 1};
  const unsigned int dims[] = {1, 8, 16, 32, 64, 256, 512, 1024};
  int mismatches = 0;
  for (const unsigned int b : blocks)
    for (const unsigned int d : dims)
      for (const unsigned int t : {0u, d - 1}) {
        if (flat_index(b, d, t) != umul24(b, d) + t) mismatches++;
        if (grid_stride(d, b) != umul24(d, b)) mismatches++;
      }
  check(mismatches == 0, "equal to the __umul24 form for operands below 2^24 (" + std::to_string(mismatches) +
                             " mismatches)");

  // the KREHM bracket's x loop over n points, one-pass grid of 32-thread blocks (Nonlinear_KREHM dGx): the first and
  // last 64 threads of the grid each visit exactly their own point
  struct Points { const char* name; std::uint64_t n; };
  const Points brackets[] = {{"bracket (2048, 1024, 768)", 2048ULL*1024*768}, {"bracket (1024, 1024, 1026)", 1024ULL*1024*1026},
                             {"bracket 2^31 - 1 points", 2147483647ULL}};
  for (const Points& b : brackets) {
    const unsigned int threads = 32, blocks = static_cast<unsigned int>(1 + (b.n - 1)/threads);
    int wrong = 0;
    for (std::uint64_t t = 0; t < 64; ++t)
      for (const std::uint64_t g : {t, std::uint64_t{blocks}*threads - 1 - t}) {
        std::vector<std::uint64_t> visits;
        for (const std::size_t i : grid_stride_range_x(static_cast<unsigned int>(g/threads), threads,
                                                       static_cast<unsigned int>(g%threads), blocks, b.n)) {
          visits.push_back(i);
          if (visits.size() > 2) break;
        }
        const bool want_one = g < b.n;
        if (want_one ? !(visits.size() == 1 && visits[0] == g) : !visits.empty()) wrong++;
      }
    check(wrong == 0, std::string(b.name) + ": " + std::to_string(wrong) + " of 128 threads visit other than their own point");
  }

  // the chain loops on y: blocks of 16 chain points (512/WARPSIZE), clamped at the y limit (grid_parallel_linked.cu)
  struct Chains { const char* name; unsigned int n, unclamped; };
  const Chains chains[] = {{"periodic (2048, 3072, 1): 1024 x 1365 chains", 1024u*1365, 87360},
                           {"periodic (2048, 4096, 1): 1366 x 1365 chains", 1366u*1365, 116537},
                           {"periodic (2048, 2048, 1): 683 x 1365 chains", 683u*1365, 58269}};
  for (const Chains& c : chains) {
    const unsigned int threads = 16, blocks = grid_stride_blocks(c.n, threads, 65535);
    check(blocks == (c.unclamped < 65535 ? c.unclamped : 65535), std::string(c.name) + ": y grid " +
                                                                      std::to_string(blocks));
    std::vector<unsigned char> seen(c.n, 0);
    int own_only = 1;
    for (unsigned int b = 0; b < blocks; ++b)
      for (unsigned int t = 0; t < threads; ++t) {
        int visits = 0;
        for (const unsigned int i : grid_stride_range_yz(b, threads, t, blocks, c.n)) {
          if (seen[i] < 255) seen[i]++;
          if (i != b*threads + t) own_only = 0;
          visits++;
        }
        if (b*threads + t < c.n && visits == 0) own_only = 0;
      }
    int not_once = 0;
    for (const unsigned char v : seen) not_once += v != 1;
    check(not_once == 0, std::string(c.name) + ": " + std::to_string(not_once) + " chain points not visited exactly once");
    if (c.unclamped <= 65535)
      check(own_only == 1, std::string(c.name) + ": below the cap a thread visits other than its own index");
  }

  // a y or z loop over INT_MAX elements on the largest stride: the last thread's iterates stay below n and increase
  {
    const unsigned int threads = 1024, blocks = 65535;
    const unsigned int last = threads - 1;
    std::uint64_t prev = 0, count = 0;
    int wrong = 0;
    for (const unsigned int i : grid_stride_range_yz(blocks - 1, threads, last, blocks, INT_MAX)) {
      if (i >= static_cast<unsigned int>(INT_MAX) || (count > 0 && i <= prev) || count > 64) { wrong++; break; }
      prev = i; count++;
    }
    const std::uint64_t first = std::uint64_t{blocks - 1}*threads + last, stride = std::uint64_t{blocks}*threads;
    check(wrong == 0 && count == 1 + (INT_MAX - 1 - first)/stride,
          "y/z loop over INT_MAX elements, stride 1024 x 65535: " + std::to_string(count) + " iterates");
  }

  // y_launches: NTFT chain blocks of 4 (dB[c].y = min(nChains, 4)) and the y limit 65535
  for (const unsigned int n : {1u, 3u, 4u, 5u, 93u, 262139u, 262140u}) {
    const unsigned int by = n < 4 ? n : 4;
    const std::vector<YLaunch> v = y_launches(n, by, 65535);
    check(v.size() == 1 && v[0].first == 0 && v[0].count == n && v[0].grid_y == 1 + (n - 1)/by && v[0].block_y == by,
          "y_launches below the cap, " + std::to_string(n) + " chains: the one-pass launch");
  }
  for (const unsigned int n : {262141u, 262142u, 262143u, 524280u, 524283u, 1397760u, 1397762u, 1864590u}) {
    const std::vector<YLaunch> v = y_launches(n, 4, 65535);
    std::vector<unsigned char> seen(n, 0);
    int outside = 0, too_big = 0;
    for (const YLaunch& l : v) {
      if (l.grid_y > 65535 || l.block_y > 4) too_big++;
      for (unsigned int b = 0; b < l.grid_y; ++b)
        for (unsigned int t = 0; t < l.block_y; ++t) {
          const unsigned int local = b*l.block_y + t;
          if (local >= n) continue;                        // the kernel's guard: idn < nChains of the class
          const std::uint64_t chain = std::uint64_t{l.first} + local;
          if (chain >= n || local >= l.count) { outside++; continue; }
          if (seen[chain] < 255) seen[chain]++;
        }
    }
    int not_once = 0;
    for (const unsigned char x : seen) not_once += x != 1;
    check(not_once == 0 && outside == 0 && too_big == 0,
          "y_launches above the cap, " + std::to_string(n) + " chains in " + std::to_string(v.size()) + " launches: " +
              std::to_string(not_once) + " not taken once, " + std::to_string(outside) + " outside their launch, " +
              std::to_string(too_big) + " launches past the limit");
  }

  std::cout << checks - failures << " of " << checks << " checks passed\n";
  return failures == 0 ? 0 : 1;
}
