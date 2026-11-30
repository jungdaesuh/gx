#pragma once
// Thread indices in full 32-bit unsigned arithmetic (FS-45, review AUD1 design B), and the grid-stride loops built on
// them.
// get_id1/2/3 (device_funcs.cu) and five grid-stride loops formed blockIdx*blockDim and blockDim*gridDim with
// __umul24, which multiplies the low 24 bits of each operand: a grid of 2^24 or more blocks aliased onto low indices,
// and a stride with gridDim = 2^24 was 0 (a loop that never ends). With a full multiply the index is exact while
// blockIdx*blockDim + threadIdx < 2^32. Whenever every operand is below 2^24 (every launch the old form handled) both
// forms give the same 32-bit value, so the change is bitwise there.
// __host__ __device__ under nvcc and hipcc, plain constexpr otherwise, so the CPU test
// (unit_tests/src/test_thread_index.cpp) evaluates the same expressions.
#include <cstddef>
#include <vector>

#if defined(__CUDACC__) || defined(__HIPCC__)
#define GX_THREAD_INDEX_HD __host__ __device__
#else
#define GX_THREAD_INDEX_HD
#endif

GX_THREAD_INDEX_HD constexpr unsigned int flat_index(unsigned int block, unsigned int block_dim, unsigned int thread)
{
  return block*block_dim + thread;
}

GX_THREAD_INDEX_HD constexpr unsigned int grid_stride(unsigned int block_dim, unsigned int grid_dim)
{
  return block_dim*grid_dim;
}

// Blocks of a grid-stride loop over n >= 1 elements, threads per block: one thread per element, but at most max_blocks
// (a grid dimension's limit, MAX_BLOCK_DIM_YZ for y and z); the loop strides over the rest. Below the cap this is the
// one-pass grid ceil(n/threads), so every element keeps its thread.
GX_THREAD_INDEX_HD constexpr unsigned int grid_stride_blocks(unsigned int n, unsigned int threads,
                                                             unsigned int max_blocks)
{
  return 1 + (n - 1)/threads < max_blocks ? 1 + (n - 1)/threads : max_blocks;
}

// One thread's indices of a grid-stride loop over [0, n), in a range-for: first, first + stride, ... while below n.
// Index is the loop counter; it must hold first + stride for every index below n, or the counter wraps back below n and
// the loop revisits low indices (round-3 audit F1). The two constructors below fix it by the loop's dimension.
template <typename Index>
struct GridStrideRange {
  struct Iterator {
    Index i, stride, n;
    GX_THREAD_INDEX_HD constexpr Index operator*() const { return i; }
    GX_THREAD_INDEX_HD constexpr Iterator& operator++() { i += stride; return *this; }
    // the end iterator only marks the end: the loop runs while i < n
    GX_THREAD_INDEX_HD constexpr bool operator!=(const Iterator&) const { return i < n; }
  };
  Index first, stride, n;
  GX_THREAD_INDEX_HD constexpr Iterator begin() const { return {first, stride, n}; }
  GX_THREAD_INDEX_HD constexpr Iterator end() const { return {n, stride, n}; }
};

// x: a one-pass grid makes the stride about n, so first + stride reaches 2n; the counter is 64-bit, which holds it
// for every n (first and stride are 32-bit).
GX_THREAD_INDEX_HD constexpr GridStrideRange<std::size_t> grid_stride_range_x(unsigned int block, unsigned int block_dim,
                                                                             unsigned int thread, unsigned int grid_dim,
                                                                             std::size_t n)
{
  return {flat_index(block, block_dim, thread), grid_stride(block_dim, grid_dim), n};
}

// y or z: the stride is at most 1024 x 65535 < 2^26 (blockDim and gridDim limits), so for an int n, first + stride
// < 2^31 + 2^26 fits the unsigned counter (an int counter wraps for n near INT_MAX).
GX_THREAD_INDEX_HD constexpr GridStrideRange<unsigned int> grid_stride_range_yz(unsigned int block,
                                                                               unsigned int block_dim,
                                                                               unsigned int thread,
                                                                               unsigned int grid_dim, unsigned int n)
{
  return {flat_index(block, block_dim, thread), grid_stride(block_dim, grid_dim), n};
}

// One launch of a one-pass kernel over elements [first, first + count) on y: grid_y blocks of block_y threads, each
// thread taking element first + blockIdx.y*blockDim.y + threadIdx.y (the caller offsets its arrays by first).
struct YLaunch {
  unsigned int first, count, grid_y, block_y;
};

// The launches that cover n >= 1 elements on y, for kernels that guard with the bound n (not with count):
//   - while ceil(n/block_y) <= max_grid_y, the one launch {0, n, ceil(n/block_y), block_y}, whose last block's extra
//     threads the kernel's bound stops: the launch the code forms without this function;
//   - else chunks of block_y*max_grid_y elements, then the rest's whole blocks, then its last n % block_y elements
//     with one thread per block, so that grid_y*block_y = count: each element is taken by exactly one thread, and no
//     thread of a chunk passes the kernel's bound n while past its chunk.
// Host only (the launch sites call it in their constructors).
inline std::vector<YLaunch> y_launches(unsigned int n, unsigned int block_y, unsigned int max_grid_y)
{
  if (1 + (n - 1)/block_y <= max_grid_y) return {{0, n, 1 + (n - 1)/block_y, block_y}};
  std::vector<YLaunch> v;
  const unsigned int full = block_y*max_grid_y;
  unsigned int first = 0;
  for (; n - first >= full; first += full) v.push_back({first, full, max_grid_y, block_y});
  const unsigned int whole = (n - first) - (n - first) % block_y;
  if (whole > 0) v.push_back({first, whole, whole/block_y, block_y});
  first += whole;
  if (n > first) v.push_back({first, n - first, n - first, 1});
  return v;
}
