// CPU unit test of element_count and blocks_covering (include/element_count.h, FS-45).
//   element_count: the element counts that size Nonlinear_GK's and Nonlinear_KREHM's GradPerp objects (nonlinear.cu)
//     are exact 64-bit products of the int grid sizes, also beyond 2^31 elements, where the int product
//     NxNycNz*Nl*Nm the code used before overflowed (one species' state of 16 GiB of cuComplex). The expected values
//     are written out as 64-bit literals, independently of the helper.
//   point_launch_blocks: Nonlinear_GK's point launch (nonlinear.cu, dGx) gives one thread to each of the NxNyNz points
//     its kernels guard with, within gridDim.x, for every NxNyNz an int holds; blocks_covering covers 64-bit counts.
// Exit status 0 when every check passes; each failure prints one line.
#include "element_count.h"

#include <climits>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <string>
#include <type_traits>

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

// One GradPerp size: the dimensions as Grids holds them (int) and the exact count.
struct Case {
  const char* name;
  int nxnycnz, nl, nm;
  std::uint64_t want;
};

// NxNycNz = Nx * (1 + Ny/2) * Nz. The first two cases bracket the old int ceiling; the others are grids of the size
// U7-08 projects onto 80-141 GB parts after the memory items (U7-01..06).
const Case cases[] = {
  {"just below 2^31 (1024 x 64 x 64, Nl 8, Nm 63)", 1024*64*64,  8, 63, 2113929216ULL},
  {"2^31 exactly, 16 GiB of cuComplex (1024 x 64 x 64, Nl 8, Nm 64)", 1024*64*64, 8, 64, 2147483648ULL},
  {"nx 768, ny 512, nz 96, Nl 8, Nm 16 (18.1 GiB)", 768*257*96, 8, 16, 2425356288ULL},
  {"nx 1024, ny 1024, nz 128, Nl 8, Nm 32 (> 2^32 elements)", 1024*513*128, 8, 32, 17213423616ULL},
};

constexpr std::size_t kGridXMax = 2147483647;  // CUDA gridDim.x


}  // namespace

int main() {
  static_assert(std::is_same_v<decltype(element_count(1, 2, 3)), std::size_t>, "element_count is size_t");
  static_assert(element_count(1 << 16, 1 << 16) == (std::size_t{1} << 32), "element_count is a constant expression");

  for (const Case& c : cases) {
    const std::size_t n = element_count(c.nxnycnz, c.nl, c.nm);
    check(n == c.want, std::string(c.name) + ": NxNycNz*Nl*Nm = " + std::to_string(n) + ", want " +
                           std::to_string(c.want));
  }

  // the old ceiling: an int count holds at most INT_MAX elements, i.e. just under 16 GiB of cuComplex (8 bytes)
  const std::size_t at_ceiling = element_count(1024*64*64, 8, 64);
  check(at_ceiling > static_cast<std::size_t>(INT_MAX), "2^31 elements exceed INT_MAX");
  check(at_ceiling * 8 == (std::size_t{16} << 30), "2^31 cuComplex elements are 16 GiB");

  // Nonlinear_GK's J0 count (NxNycNz Nj complex) and Nonlinear_KREHM's NxNycNz Nm
  check(element_count(1024*513*128, 11) == 739639296ULL, "NxNycNz*Nj");
  check(element_count(1024*513*128, 64) == 4303355904ULL, "NxNycNz*Nm beyond 2^32");

  // the point launch: exact cover of NxNyNz for every int NxNyNz. Codex's shape (Nx = Ny = 512, Nz = 256, Nl 48,
  // Nj 71) gave 18.6 M blocks when sized by NxNyNz*Nj.
  const int point_grids[] = {192*64*24, 96*96*48, 512*512*256, INT_MAX};
  for (const int nxnynz : point_grids) {
    const std::size_t b = point_launch_blocks(nxnynz);
    check(b*kPointThreads >= static_cast<std::size_t>(nxnynz) && (b - 1)*kPointThreads < static_cast<std::size_t>(nxnynz),
          "point launch covers NxNyNz = " + std::to_string(nxnynz) + " exactly (" + std::to_string(b) + " blocks)");
    check(b <= kGridXMax, "point launch for NxNyNz = " + std::to_string(nxnynz) + " has " + std::to_string(b) +
                              " blocks, above gridDim.x");
  }

  // 1024-thread blocks_covering launch over 64-bit counts: covers, and the block count fits 32 bits
  const std::size_t big = element_count(1024*513*128, 8, 32);
  const std::size_t nb = blocks_covering(big, 1024);
  check(nb*1024 >= big && (nb - 1)*1024 < big && nb <= UINT_MAX, "blocks_covering (1024 threads) covers 1.7e10 elements");
  check(blocks_covering(1, 1024) == 1 && blocks_covering(1024, 1024) == 1 && blocks_covering(1025, 1024) == 2,
        "blocks_covering at the block edges");

  std::cout << checks - failures << " of " << checks << " checks passed\n";
  return failures == 0 ? 0 : 1;
}
