#include "reductions.h"
#include <algorithm>
#include <climits>
#include <cstdint>
#include <limits>
#include <type_traits>

// The canonical order (reductions.h) is computed in stages. A stage cuts each result element's leaves into aligned
// groups of g = min(512, next power of two >= its leaf count) consecutive leaves and writes one partial per group: the
// root of that group's subtree of the canonical tree. The next stage takes the partials as its leaves, so the stages
// together walk the same tree. Inside a group, each thread first combines leaves_per_thread consecutive leaves (an
// aligned subtree, in registers), then the threads combine their results pairwise in shared memory, neighbours
// first. How a group is split between threads and registers does not change the tree, only the speed: groups whose
// leaves are adjacent in memory give each thread 2 leaves (the warp reads contiguous memory); groups whose leaves are
// strided give each thread up to 64 leaves and put 32 result elements side by side in a block, so that a warp reads
// 32 neighbouring result elements' leaves when the kept modes are the fastest.

namespace reduction_detail {
namespace {

constexpr int kBlockThreads = 256;           // threads per block (outputs_per_block * threads_per_group)
constexpr int64_t kGroupLeaves = 512;        // leaves per partial, at most
constexpr int kSerialLeavesAdjacent = 2;     // leaves per thread when a group's leaves are adjacent in memory
constexpr int kSerialLeavesStrided = 64;     // leaves per thread when they are not

[[noreturn]] void contract_failure(const char* what, int32_t mode = 0)
{
  if (mode) fprintf(stderr, "Reduction: %s (mode '%c')\n", what, (char) mode);
  else fprintf(stderr, "Reduction: %s\n", what);
  exit(EXIT_FAILURE);
}

struct Axis {
  int64_t extent, stride;
};

// The axes without extent-1 ones, each merged into the previous one where it continues it in memory.
std::vector<Axis> compact(const std::vector<Axis>& axes)
{
  std::vector<Axis> out;
  for (const Axis& a : axes) {
    if (a.extent == 1) continue;
    if (!out.empty() && a.stride == out.back().stride * out.back().extent) out.back().extent *= a.extent;
    else out.push_back(a);
  }
  return out;
}

int64_t product(const std::vector<Axis>& axes)
{
  int64_t p = 1;
  for (const Axis& a : axes) p *= a.extent;
  return p;
}

int64_t next_pow2(int64_t n)
{
  int64_t p = 1;
  while (p < n) p *= 2;
  return p;
}

// keep and red hold at most kMaxModes axes: the constructor admits each of mode_extent's modes at most once
LeafMap make_leaf_map(const std::vector<Axis>& keep, const std::vector<Axis>& red)
{
  LeafMap m{};
  m.n_keep = (int) keep.size();
  m.n_red = (int) red.size();
  for (int i = 0; i < m.n_keep; i++) { m.keep_extent[i] = keep[i].extent; m.keep_stride[i] = keep[i].stride; }
  for (int i = 0; i < m.n_red; i++) { m.red_extent[i] = red[i].extent; m.red_stride[i] = red[i].stride; }
  return m;
}

// One stage over n_in leaves per result element; leaves_adjacent: consecutive leaves are adjacent in memory.
Stage make_stage(const LeafMap& map, int64_t n_out, int64_t n_in, bool leaves_adjacent, int64_t partial_offset)
{
  const int64_t g = std::min(kGroupLeaves, next_pow2(n_in));
  const int leaves = (int) std::min<int64_t>(leaves_adjacent ? kSerialLeavesAdjacent : kSerialLeavesStrided, g);
  const int threads = (int) (g / leaves);
  Stage st{map, n_out, n_in, (n_in + g - 1) / g, leaves, threads, kBlockThreads / threads, partial_offset};
  const int64_t blocks = (n_out + st.outputs_per_block - 1) / st.outputs_per_block * st.n_groups;
  if (blocks > INT_MAX) contract_failure("tensor too large for one launch");
  return st;
}

int64_t mode_extent(const Grids* grids, int32_t mode, int N)
{
  const struct { int32_t mode; int64_t extent; } modes[] = {
      {'y', grids->Naky}, {'r', grids->Ny}, {'x', grids->Nakx}, {'X', grids->Nx}, {'z', grids->Nz},
      {'l', grids->Nl}, {'m', grids->Nm}, {'s', grids->Nspecies}, {'a', N}};
  static_assert(std::extent_v<decltype(modes)> <= kMaxModes, "a LeafMap holds every mode");
  for (const auto& m : modes)
    if (m.mode == mode) return m.extent;
  contract_failure("unknown mode", mode);
}

inline ncclDataType_t nccl_type(const float*) { return ncclFloat; }
inline ncclDataType_t nccl_type(const double*) { return ncclDouble; }

}  // namespace

// ---- device side (a named namespace: the kernels keep names that tools/fp64_sass_guard.py can demangle)

// Each operation names the Value its tree carries, which is also the element type the kernels read and write.

// Sum's add, rounded to nearest and never reassociated or contracted, so that the compiler keeps the canonical tree.
// nvcc: __fadd_rn / __dadd_rn. hipcc: those are a plain `+` there (clang's __clang_hip_math.h) and every HIP Makefile
// passes -ffast-math, so the add is written here with reassociation and contraction turned off; -ffast-math's
// no-signed-zeros stays, so on HIP a zero result may carry either sign.
#if defined(__HIPCC__)
__device__ __forceinline__ float add_rn(float a, float b)
{
#pragma clang fp reassociate(off) contract(off)
  return a + b;
}
__device__ __forceinline__ double add_rn(double a, double b)
{
#pragma clang fp reassociate(off) contract(off)
  return a + b;
}
#else
__device__ __forceinline__ float add_rn(float a, float b) { return __fadd_rn(a, b); }
__device__ __forceinline__ double add_rn(double a, double b) { return __dadd_rn(a, b); }
#endif

template <class T> struct SumOp {
  using Value = T;
  __device__ static Value identity() { return T(0); }
  // GX_REDUCTION_SUM_OF_MAGNITUDES (never set by a GX build): Sum adds |x|, the sum of magnitudes that bounds the
  // round-off of Sum's result. Only the M6-T item lane builds it (its spectra are that bound's sum|terms|).
#ifdef GX_REDUCTION_SUM_OF_MAGNITUDES
  __device__ static Value leaf(Value x) { return fabs(x); }
#else
  __device__ static Value leaf(Value x) { return x; }
#endif
  __device__ static Value combine(Value a, Value b) { return add_rn(a, b); }
};

// Max on the elements' IEEE bit patterns, as unsigned integers from load to store: no floating-point value or
// operation, so no flush, no hardware max's NaN rule and no finite-math assumption (hipcc -ffast-math) can touch it.
// A leaf turns any NaN into the quiet NaN with every bit but the sign set (kNaN), whose order key is the largest of
// all; two values combine to the one with the larger order key, i.e. the larger in IEEE total order (-0 < +0). That
// is a pure function of the two operands, so every order gives the same bits.
template <class T> struct MaxOp {
  static_assert(std::is_same_v<T, float> || std::is_same_v<T, double>, "Max of float or double");
  using Value = std::conditional_t<sizeof(T) == 4, uint32_t, uint64_t>;
  static constexpr Value kSign = Value(1) << (8 * sizeof(T) - 1);
  static constexpr Value kInf = ~kSign & ~((Value(1) << (std::numeric_limits<T>::digits - 1)) - 1);
  static constexpr Value kNaN = ~kSign;
  __device__ static Value order_key(Value u) { return (u & kSign) ? Value(~u) : Value(u | kSign); }
  __device__ static Value identity() { return kSign | kInf; }  // -inf
  __device__ static Value leaf(Value u) { return (u & ~kSign) > kInf ? kNaN : u; }
  __device__ static Value combine(Value a, Value b) { return order_key(a) >= order_key(b) ? a : b; }
};

__device__ __forceinline__ int64_t keep_offset(const LeafMap& m, int64_t o)
{
  int64_t off = 0;
  for (int i = 0; i < m.n_keep; i++) {
    off += (o % m.keep_extent[i]) * m.keep_stride[i];
    o /= m.keep_extent[i];
  }
  return off;
}

__device__ __forceinline__ int64_t red_offset(const LeafMap& m, int64_t r)
{
  int64_t off = 0;
  for (int i = 0; i < m.n_red; i++) {
    off += (r % m.red_extent[i]) * m.red_stride[i];
    r /= m.red_extent[i];
  }
  return off;
}

// The aligned subtree of S consecutive leaves from leaf r (S a power of two), left half first, in registers
template <class Op, int S, class V = typename Op::Value>
__device__ __forceinline__ V subtree(const V* __restrict__ in, const Stage& st, bool active, int64_t base, int64_t r)
{
  if constexpr (S == 1) {
    return (active && r < st.n_in) ? Op::leaf(in[base + red_offset(st.map, r)]) : Op::identity();
  } else {
    const V left = subtree<Op, S / 2>(in, st, active, base, r);
    return Op::combine(left, subtree<Op, S / 2>(in, st, active, base, r + S / 2));
  }
}

// One stage (see the top of this file). Block (outputs_per_block, threads_per_group); block b covers result elements
// [ob * outputs_per_block, ...) and group c, with ob = b % n_ob, c = b / n_ob.
template <class Op, class V = typename Op::Value>
__device__ __forceinline__ void stage_body(const V* __restrict__ in, const Stage& st, V* __restrict__ out)
{
  __shared__ V node[kBlockThreads];
  const int ox = st.outputs_per_block;
  const int64_t n_ob = (st.n_out + ox - 1) / ox;
  const int64_t c = blockIdx.x / n_ob;
  const int64_t o = (blockIdx.x % n_ob) * ox + threadIdx.x;
  const bool active = o < st.n_out;
  const int64_t base = active ? keep_offset(st.map, o) : 0;
  const int64_t r = (c * st.threads_per_group + threadIdx.y) * st.leaves_per_thread;

  // this thread's subtree; leaves_per_thread is a power of two <= kSerialLeavesStrided (make_stage)
  static_assert(kSerialLeavesStrided == 64, "the switch below covers subtrees of up to 64 leaves");
  V acc;
  switch (st.leaves_per_thread) {
    case 64: acc = subtree<Op, 64>(in, st, active, base, r); break;
    case 32: acc = subtree<Op, 32>(in, st, active, base, r); break;
    case 16: acc = subtree<Op, 16>(in, st, active, base, r); break;
    case 8: acc = subtree<Op, 8>(in, st, active, base, r); break;
    case 4: acc = subtree<Op, 4>(in, st, active, base, r); break;
    case 2: acc = subtree<Op, 2>(in, st, active, base, r); break;
    default: acc = subtree<Op, 1>(in, st, active, base, r); break;
  }

  const int t = threadIdx.y * ox + threadIdx.x;
  node[t] = acc;
  for (int h = 1; h < st.threads_per_group; h *= 2) {
    __syncthreads();
    if ((threadIdx.y & (2 * h - 1)) == 0) node[t] = Op::combine(node[t], node[t + h * ox]);
  }
  if (threadIdx.y == 0 && active) out[o * st.n_groups + c] = node[t];
}

// One kernel name per element type T of Reduction<T>: Reduction<double>::Sum is the only double arithmetic here
// (tools/fp64_sass_guard.py)
template <class Op> __global__ void reduction_stage_f32(const typename Op::Value* in, Stage st, typename Op::Value* out)
{
  stage_body<Op>(in, st, out);
}

template <class Op> __global__ void reduction_stage_f64(const typename Op::Value* in, Stage st, typename Op::Value* out)
{
  stage_body<Op>(in, st, out);
}

template <class T, class Op>
void launch_stage(const typename Op::Value* in, const Stage& st, typename Op::Value* out, dim3 grid, dim3 block)
{
  if constexpr (std::is_same_v<T, float>) reduction_stage_f32<Op><<<grid, block>>>(in, st, out);
  else reduction_stage_f64<Op><<<grid, block>>>(in, st, out);
}

}  // namespace reduction_detail

using namespace reduction_detail;

template<class T> Reduction<T>::Reduction(Grids *grids, std::vector<int32_t> modeFull, std::vector<int32_t> modeReduced, int N)
 : grids_(grids)
{
  // each mode of the full tensor: its extent and stride (packed, first mode fastest)
  std::vector<Axis> full;
  int64_t stride = 1;
  for (size_t i = 0; i < modeFull.size(); i++) {
    if (std::count(modeFull.begin(), modeFull.end(), modeFull[i]) != 1) contract_failure("repeated mode", modeFull[i]);
    const int64_t extent = mode_extent(grids_, modeFull[i], N);
    if (extent < 1) contract_failure("mode extent below 1", modeFull[i]);
    full.push_back(Axis{extent, stride});
    stride *= extent;
  }
  std::vector<Axis> keep, red;
  for (int32_t mode : modeReduced) {
    if (std::count(modeReduced.begin(), modeReduced.end(), mode) != 1) contract_failure("repeated kept mode", mode);
    const auto it = std::find(modeFull.begin(), modeFull.end(), mode);
    if (it == modeFull.end()) contract_failure("kept mode not in the full tensor", mode);
    keep.push_back(full[it - modeFull.begin()]);
  }
  for (size_t i = 0; i < modeFull.size(); i++) {
    if (std::find(modeReduced.begin(), modeReduced.end(), modeFull[i]) == modeReduced.end()) red.push_back(full[i]);
  }
  const auto reduces = [&](int32_t mode) {
    return std::find(modeFull.begin(), modeFull.end(), mode) != modeFull.end()
        && std::find(modeReduced.begin(), modeReduced.end(), mode) == modeReduced.end();
  };
  // whether a reduction over m (s) is required, which may be parallelized
  reduce_m = reduces('m');
  reduce_s = reduces('s');
  nelementsReduced = product(keep);

  keep = compact(keep);
  red = compact(red);
  const int64_t n_out = product(keep);
  int64_t n_in = product(red);
  LeafMap map = make_leaf_map(keep, red);
  bool leaves_adjacent = !red.empty() && red[0].stride == 1;
  int64_t n_partials = 0;
  for (;;) {
    stages_.push_back(make_stage(map, n_out, n_in, leaves_adjacent, n_partials));
    const Stage& st = stages_.back();
    if (st.n_groups == 1) break;
    // the partials, [result element][group], are the next stage's leaves
    n_partials += n_out * st.n_groups;
    map = make_leaf_map(compact({Axis{n_out, st.n_groups}}), {Axis{st.n_groups, 1}});
    n_in = st.n_groups;
    leaves_adjacent = true;
  }
  if (n_partials > 0) checkCuda(cudaMalloc((void**) &partials_, sizeof(T) * n_partials));
}

template<class T> Reduction<T>::~Reduction()
{
  if (partials_) cudaFree(partials_);
}

template<class T> template<class Op> void Reduction<T>::reduce(const T* dataFull, T* dataReduced) const
{
  // the kernels read and write the elements as Op's Value (Max: their bit patterns), of T's size
  using V = typename Op::Value;
  static_assert(sizeof(V) == sizeof(T), "an operation's Value has the element's size");
  const V* in = reinterpret_cast<const V*>(dataFull);
  for (size_t i = 0; i < stages_.size(); i++) {
    const Stage& st = stages_[i];
    V* out = reinterpret_cast<V*>(i + 1 == stages_.size() ? dataReduced : partials_ + st.partial_offset);
    const int64_t blocks = (st.n_out + st.outputs_per_block - 1) / st.outputs_per_block * st.n_groups;
    launch_stage<T, Op>(in, st, out, dim3((unsigned int) blocks), dim3(st.outputs_per_block, st.threads_per_group));
    in = out;
  }
  checkCuda(cudaGetLastError());
}

template<class T> void Reduction<T>::Sum(T* dataFull, T* dataReduced)
{
  reduce<SumOp<T>>(dataFull, dataReduced);

  if(reduce_m && reduce_s && grids_->nprocs > 1) {
    ncclAllReduce((void*) dataReduced, (void*) dataReduced, nelementsReduced, nccl_type(dataReduced), ncclSum, grids_->ncclComm, 0);
  }
  // reduce across parallelized m blocks
  if(reduce_m && grids_->nprocs_m > 1 && grids_->nprocs > 1) {
    // ncclComm_s is the per-species communicator
    ncclAllReduce((void*) dataReduced, (void*) dataReduced, nelementsReduced, nccl_type(dataReduced), ncclSum, grids_->ncclComm_s, 0);
  }
  // reduce across parallelized s blocks
  if(reduce_s && grids_->nprocs_s > 1 && grids_->nprocs > 1) {
    // ncclComm_m is the per-m-block communicator
    ncclAllReduce((void*) dataReduced, (void*) dataReduced, nelementsReduced, nccl_type(dataReduced), ncclSum, grids_->ncclComm_m, 0);
  }
}

template<class T> void Reduction<T>::Max(T* dataFull, T* dataReduced)
{
  reduce<MaxOp<T>>(dataFull, dataReduced);

  // Orders nothing for the only caller, Nonlinear_KREHM::get_max_frequency: it reduces over r, X and z, so none of the
  // all-reduces below runs, and its synchronous copy to the host orders the result. A caller that reduced over m or s
  // would need it: such a call can follow G->sync() (RK3, SSPx2, SSPx3, K10) while G's ghost exchange is still running
  // on the non-blocking syncStream, which stream 0 does not wait for, and this wait keeps that NCCL exchange from
  // overlapping the NCCL all-reduces below.
  cudaDeviceSynchronize();
  checkCuda(cudaGetLastError());

  if(reduce_m && reduce_s && grids_->nprocs > 1) {
    ncclAllReduce((void*) dataReduced, (void*) dataReduced, nelementsReduced, nccl_type(dataReduced), ncclMax, grids_->ncclComm, 0);
  }
  // reduce across parallelized m blocks
  if(reduce_m && grids_->nprocs_m > 1) {
    // ncclComm_s is the per-species communicator
    ncclAllReduce((void*) dataReduced, (void*) dataReduced, nelementsReduced, nccl_type(dataReduced), ncclMax, grids_->ncclComm_s, 0);
  }
  // reduce across parallelized s blocks
  if(reduce_s && grids_->nprocs_s > 1) {
    // ncclComm_m is the per-m-block communicator
    ncclAllReduce((void*) dataReduced, (void*) dataReduced, nelementsReduced, nccl_type(dataReduced), ncclMax, grids_->ncclComm_m, 0);
  }
}

template class Reduction<float>;
template class Reduction<double>;
