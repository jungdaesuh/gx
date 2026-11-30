#pragma once
// Launch shape of the kernels that put (ky, kx) on (threadIdx.x, threadIdx.y) and walk an outer index over the z
// dimension of the launch in a grid-stride loop: streaming_rhs (outer = (z, l)) and linkedCopyBackAll,
// linkedAccumulateBackAll, scatter_damp_linked, chain_grid_tail (outer = (z, l, m)). The k_z operator's gather
// h_gather_linked has its own launch (chain_producer_launch, linked_chains.h).
// Plain C++ (no CUDA types) so that the choice is testable without a GPU (unit_tests/src/test_kxky_stride_shape.cpp).
#include <algorithm>

// cudaDeviceProp: multiProcessorCount, warpSize, maxThreadsDim[2]; and the grid z limit (MAX_BLOCK_DIM_YZ). The kernels'
// 32-bit grid-stride index arithmetic (flat_index, grid_stride: thread_index.h) is exact within these limits.
struct KxKyStrideLimits {
  int sm_count;
  int warp_size;
  int max_block_dim_z;
  int max_grid_dim_z;
};

struct KxKyStrideProblem {
  int nyc;     // ky points, threads in x
  int nx;      // kx points, threads in y
  int n_outer; // length of the grid-stride loop: Nz*Nl (streaming_rhs) or Nz*Nl*Nm (the linked kernels)
};

struct KxKyStrideShape {
  int block_x, block_y, block_z;
  int grid_x, grid_y, grid_z;
};

// __launch_bounds__ of the four kernels.
constexpr int kxky_stride_max_threads = 512;
// Threads per block the outer split fills a narrow (ky, kx) plane up to: 8 warps. It needs at most 2048/256 = 8 blocks
// per SM for full thread residency (sm_80..sm_120 allow 16-32), it divides the 2048 and 1536 thread slots of those SMs,
// and at <= 128 registers (the launch bound) two blocks still fit per SM.
constexpr int kxky_stride_target_threads = 256;

// The (ky, kx) plane of the block is the stock one, min(nyc, warp) x min(nx, 512/warp). A plane narrower than
// kxky_stride_target_threads gets block_z > 1 consecutive outer indices per block, up to that many threads, but never so
// many that the grid would have fewer blocks than the device has SMs (when n_outer allows that many), and never more
// than the device's block z limit. A plane of more than half the target keeps block_z = 1, the stock shape. The grid
// covers the plane and min(ceil(n_outer / block_z), max_grid_dim_z) blocks of the outer index; the kernels stride
// over the rest.
// Output is bitwise independent of the shape: each (ky, kx, outer) element is read and written by exactly one thread
// with the same expression over arrays the launch does not write elsewhere; the shape only decides which thread.
inline KxKyStrideShape choose_kxky_stride_shape(const KxKyStrideLimits& d, const KxKyStrideProblem& p)
{
  const int block_x = std::min(p.nyc, d.warp_size);
  const int block_y = std::min(p.nx, kxky_stride_max_threads/d.warp_size);
  const int by_threads = std::max(1, kxky_stride_target_threads/(block_x*block_y));
  const int by_spread = std::max(1, p.n_outer/d.sm_count);
  const int block_z = std::min({by_threads, by_spread, d.max_block_dim_z});
  return {block_x, block_y, block_z,
          1 + (p.nyc - 1)/block_x, 1 + (p.nx - 1)/block_y, std::min(1 + (p.n_outer - 1)/block_z, d.max_grid_dim_z)};
}

// chain_grid_tail's launch (ChainGrid, grad_parallel.h): choose_kxky_stride_shape's shape with its grid z cut to
// ceil(n_outer / (block_z elements_per_thread)), never above the stock grid z. The grid-stride loop then gives the
// thread at outer offset t of a stride of S = block_z grid_z threads ceil((n_outer - t)/S) elements: at most
// elements_per_thread (S >= n_outer/elements_per_thread), exactly that many when block_z elements_per_thread divides
// n_outer, fewer for the last threads otherwise (n_outer 5, block_z 1: grid z 2, threads of 3 and 2), and more only
// where the stock grid already stopped at max_grid_dim_z. Every outer index has exactly one thread whatever the grid
// z, so the cut moves elements between threads and changes no output.
// elements_per_thread = 4: A100, B3 probe job 61151220, per launch against one element per thread: w7x 290.8 -> 237.2
// us, cyc_ntft 119.2 -> 85.6 us, lin_ke 17.2 -> 16.2 us; the loop unrolled by 4 on top of it gave the same times
// (237.2, 85.0, 16.2 us).
constexpr int chain_grid_tail_elements_per_thread = 4;

inline KxKyStrideShape cut_kxky_stride_grid_z(KxKyStrideShape shape, int n_outer, int elements_per_thread)
{
  shape.grid_z = std::min(shape.grid_z, 1 + (n_outer - 1)/(shape.block_z*elements_per_thread));
  return shape;
}
