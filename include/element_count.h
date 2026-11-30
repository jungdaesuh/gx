#pragma once
// Element counts and launch sizes of GX arrays as 64-bit values (FS-45).
// The grid sizes (Grids::NxNycNz, Nl, Nm, Nj, ...) are int, so a product written as NxNycNz*Nl*Nm is formed in int
// and overflows at 2^31 elements: one species' state Nx Nyc Nz Nl Nm reaches that at 16 GiB of cuComplex, which an
// 80-141 GB GPU holds. element_count widens every factor before it multiplies, so no partial product is formed in int.
// Plain C++ (no CUDA types), tested without a GPU in unit_tests/src/test_element_count.cpp.
#include <cstddef>
#include <type_traits>

// Product of int grid dimensions in size_t. Every argument must be an int: a size_t, long or floating-point argument
// does not compile, rather than converting silently.
template <typename... Dims>
constexpr std::size_t element_count(Dims... dims)
{
  static_assert(sizeof...(Dims) > 0, "element_count needs at least one dimension");
  static_assert((std::is_same_v<Dims, int> && ...), "element_count takes the int grid dimensions");
  return (std::size_t{1} * ... * static_cast<std::size_t>(dims));
}

// Blocks of `threads` threads that give one thread to each of n elements (n >= 1).
constexpr std::size_t blocks_covering(std::size_t n, unsigned int threads)
{
  return 1 + (n - 1)/threads;
}

// Nonlinear_GK's point launch (dGx.x, nonlinear.cu): one thread per real-space point for get_max_frequency's abs and
// add_scaled_singlemom_kernel, which both guard with NxNyNz.
constexpr unsigned int kPointThreads = 256;
constexpr std::size_t point_launch_blocks(int nxnynz)
{
  return blocks_covering(element_count(nxnynz), kPointThreads);
}
