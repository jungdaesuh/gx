// CPU unit test of choose_kxky_stride_shape (include/kxky_stride_shape.h, perf item KER-09b): the launch shape of
// streaming_rhs, linkedCopyBackAll, linkedAccumulateBackAll, scatter_damp_linked and chain_grid_tail is a pure function of (device limits,
// problem sizes), so no GPU is needed.
//   Contract: for sm_80, sm_90, sm_120 and a 64-wide-warp device x a range of (Nyc, Nx, outer length), the block keeps
//     the stock (ky, kx) plane, fits the launch bound and the device's block z limit, the grid covers the plane exactly
//     and the outer index without an idle z block, the kernels' unsigned grid-stride counter (grid_stride_range_z,
//     thread_index.h) cannot wrap (n_outer - 1 + grid_z*block_z < 2^32), the grid has at least min(SMs, outer length) z
//     blocks, no lane of a warp is lost against the stock shape, block_z is the largest split the rule allows, and a
//     plane wider than half the target keeps the stock shape exactly.
//   Hand-derived shapes for the five A/B decks on A100 and for lin_ke on the RTX 5090.
//   chain_grid_tail's cut grid (cut_kxky_stride_grid_z with chain_grid_tail_elements_per_thread): on the same range and
//     on every outer length 1 .. 600 and at the 65535-block z limit, the plane is kept, grid z is in [1, the stock
//     grid z], the grid-stride loop of the z threads (offset t, stride block_z grid_z, as grid_stride_range_z walks it)
//     visits every outer index exactly once, no thread walks more than 4 unless the stock grid was at its limit, and a
//     thread walks fewer than 4 where the outer length is not a multiple of 4 block_z (outer 5, block_z 1: 3 and 2).
// Exit status 0 when every check passes; each failure prints one line.
#include "kxky_stride_shape.h"

#include <algorithm>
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

struct Device { const char* name; KxKyStrideLimits limits; };

// cudaDeviceProp multiProcessorCount, warpSize, maxThreadsDim[2]; grid z = MAX_BLOCK_DIM_YZ (include/gpu_defs.h).
// sm_80: A100 SXM4 (108 SMs), sm_90: H100 SXM5 (132), sm_120: RTX 5090 (170, read with cuDeviceGetAttribute on this
// machine for KER-03). "wave64": a 64-lane-warp device (HIP build, WARPSIZE 64), 104 compute units.
const Device devices[] = {
  {"sm_80",  {108, 32,   64, 65535}},
  {"sm_90",  {132, 32,   64, 65535}},
  {"sm_120", {170, 32,   64, 65535}},
  {"wave64", {104, 64, 1024, 65535}},
};

int ceil_div(int a, int b) { return (a + b - 1)/b; }

// The stock launch (before KER-09b), written out independently of the chooser: min(Nyc, warp) x min(Nx, 512/warp) x 1
// threads, the outer index on gridDim.z clamped to MAX_BLOCK_DIM_YZ.
KxKyStrideShape stock(const KxKyStrideLimits& d, const KxKyStrideProblem& p) {
  const int bx = p.nyc < d.warp_size ? p.nyc : d.warp_size;
  const int by = p.nx < 512/d.warp_size ? p.nx : 512/d.warp_size;
  const int gz = p.n_outer < d.max_grid_dim_z ? p.n_outer : d.max_grid_dim_z;
  return {bx, by, 1, ceil_div(p.nyc, bx), ceil_div(p.nx, by), gz};
}

// Fraction of the lanes of the block's warps that carry a thread.
double lane_fraction(int threads, int warp) { return static_cast<double>(threads)/(warp*ceil_div(threads, warp)); }

std::string tag(const Device& dev, const KxKyStrideProblem& p) {
  return std::string(dev.name) + " nyc " + std::to_string(p.nyc) + " nx " + std::to_string(p.nx) + " outer "
         + std::to_string(p.n_outer);
}

bool same(const KxKyStrideShape& a, const KxKyStrideShape& b) {
  return a.block_x == b.block_x && a.block_y == b.block_y && a.block_z == b.block_z && a.grid_x == b.grid_x
         && a.grid_y == b.grid_y && a.grid_z == b.grid_z;
}

void contract(const Device& dev, const KxKyStrideProblem& p) {
  const KxKyStrideLimits& d = dev.limits;
  const KxKyStrideShape s = choose_kxky_stride_shape(d, p);
  const KxKyStrideShape b = stock(d, p);
  const std::string t = tag(dev, p);
  const int plane = s.block_x*s.block_y;
  const int threads = plane*s.block_z;

  check(s.block_x == b.block_x && s.block_y == b.block_y, t + ": (ky, kx) plane differs from the stock one");
  check(s.grid_x == b.grid_x && s.grid_y == b.grid_y, t + ": grid over the plane differs from the stock one");
  check(s.grid_x*s.block_x >= p.nyc && (s.grid_x - 1)*s.block_x < p.nyc, t + ": grid x does not cover nyc exactly");
  check(s.grid_y*s.block_y >= p.nx && (s.grid_y - 1)*s.block_y < p.nx, t + ": grid y does not cover nx exactly");
  check(s.block_z >= 1 && s.block_z <= d.max_block_dim_z, t + ": block_z outside [1, max block z]");
  check(threads <= 512, t + ": block exceeds the kernels' __launch_bounds__(512)");
  check(s.block_z == 1 || threads <= 256, t + ": a split block exceeds the 256-thread target");
  check(s.grid_z >= 1 && s.grid_z <= d.max_grid_dim_z, t + ": grid z outside [1, MAX_BLOCK_DIM_YZ]");
  check(static_cast<long long>(s.grid_z)*s.block_z >= p.n_outer || s.grid_z == d.max_grid_dim_z,
        t + ": unclamped grid does not reach the outer length");
  check(static_cast<long long>(s.grid_z - 1)*s.block_z < p.n_outer, t + ": a z block has no outer index");
  check(p.n_outer - 1 + static_cast<long long>(s.grid_z)*s.block_z < (1LL << 32),
        t + ": the unsigned grid-stride counter can wrap (n_outer - 1 + stride reaches 2^32)");
  check(s.grid_z >= std::min(d.sm_count, p.n_outer), t + ": fewer z blocks than SMs although the outer length allows");
  check(lane_fraction(threads, d.warp_size) >= lane_fraction(plane, d.warp_size),
        t + ": the split loses warp lanes against the stock block");
  // block_z is maximal: one more would break the thread target, the SM spread or the device limit
  if (s.block_z > 1 || plane*2 <= 256) {
    const int z1 = s.block_z + 1;
    check(plane*z1 > 256 || z1 > p.n_outer/d.sm_count || z1 > d.max_block_dim_z,
          t + ": a larger split satisfies every bound");
  }
  if (plane*2 > 256) check(same(s, b), t + ": a plane wider than half the target changed the stock shape");
  if (p.n_outer < 2*d.sm_count) check(same(s, b), t + ": an outer length below two per SM changed the stock shape");
}

// chain_grid_tail's grid z cut: the outer indices the z threads walk, counted by brute force
void cut_contract(const Device& dev, const KxKyStrideProblem& p) {
  const KxKyStrideLimits& d = dev.limits;
  const KxKyStrideShape b = choose_kxky_stride_shape(d, p);
  const KxKyStrideShape s = cut_kxky_stride_grid_z(b, p.n_outer, chain_grid_tail_elements_per_thread);
  const std::string t = std::string(dev.name) + " cut nyc " + std::to_string(p.nyc) + " nx " + std::to_string(p.nx) +
                        " outer " + std::to_string(p.n_outer);
  check(s.block_x == b.block_x && s.block_y == b.block_y && s.block_z == b.block_z && s.grid_x == b.grid_x &&
        s.grid_y == b.grid_y, t + ": the cut changed more than grid z");
  check(s.grid_z >= 1 && s.grid_z <= b.grid_z, t + ": cut grid z outside [1, stock grid z]");
  const long long stride = static_cast<long long>(s.grid_z)*s.block_z;
  std::vector<unsigned char> seen(p.n_outer, 0);
  long long most = 0, fewest = p.n_outer;
  bool once = true;
  for (long long th = 0; th < stride; th++) {
    long long walked = 0;
    for (long long i = th; i < p.n_outer; i += stride) { once = once && seen[i] == 0; seen[i] = 1; walked++; }
    most = std::max(most, walked); fewest = std::min(fewest, walked);
  }
  bool all = true;
  for (const unsigned char v : seen) all = all && v == 1;
  check(once && all, t + ": the z threads do not visit every outer index exactly once");
  check(most <= chain_grid_tail_elements_per_thread || b.grid_z == d.max_grid_dim_z,
        t + ": a thread walks more than 4 below the stock grid's z limit");
  if (p.n_outer % (chain_grid_tail_elements_per_thread*s.block_z) == 0 && b.grid_z < d.max_grid_dim_z)
    check(most == chain_grid_tail_elements_per_thread && fewest == chain_grid_tail_elements_per_thread,
          t + ": an outer length that is a multiple of 4 block_z does not give every thread 4");
}

void expect(const Device& dev, const KxKyStrideProblem& p, const KxKyStrideShape& want, const char* what) {
  const KxKyStrideShape s = choose_kxky_stride_shape(dev.limits, p);
  check(same(s, want), std::string(what) + " on " + dev.name + ": block (" + std::to_string(s.block_x) + ", "
        + std::to_string(s.block_y) + ", " + std::to_string(s.block_z) + "), grid (" + std::to_string(s.grid_x) + ", "
        + std::to_string(s.grid_y) + ", " + std::to_string(s.grid_z) + ")");
}

}  // namespace

int main() {
  const int nycs[] = {1, 2, 5, 9, 12, 17, 24, 31, 32, 33, 49, 64, 129};
  const int nxs[] = {1, 2, 3, 4, 7, 8, 16, 17, 96, 192};
  const int outers[] = {1, 7, 96, 107, 108, 215, 216, 1536, 3072, 73728, 65535*64, 3000000};
  for (const Device& dev : devices)
    for (const int nyc : nycs)
      for (const int nx : nxs)
        for (const int outer : outers) contract(dev, {nyc, nx, outer});
  for (const Device& dev : devices) {
    for (const int nyc : {1, 12, 33, 49})
      for (const int nx : {1, 96, 192})
        for (const int outer : outers) cut_contract(dev, {nyc, nx, outer});
    for (int outer = 1; outer <= 600; outer++) { cut_contract(dev, {12, 1, outer}); cut_contract(dev, {49, 96, outer}); }
  }
  {
    // the decks' cut grids on the A100 (probe job 61151220's vA): w7x 3072 outer, block z 1 -> 768 (4 each); lin_ke
    // 73728, block z 21 -> 878; the smallest outer lengths walk fewer than 4
    const KxKyStrideLimits& d = devices[0].limits;
    const auto cut = [&](KxKyStrideProblem p) {
      return cut_kxky_stride_grid_z(choose_kxky_stride_shape(d, p), p.n_outer, chain_grid_tail_elements_per_thread);
    };
    check(cut({49, 96, 48*4*16}).grid_z == 768, "w7x tail: grid z 768");
    check(cut({12, 1, 96*16*48}).grid_z == 878, "lin_ke tail: grid z 878");
    check(cut({33, 192, 24*4*8}).grid_z == 192, "cyclone/cyc_ntft tail: grid z 192");
    check(cut({49, 96, 5}).grid_z == 2, "outer 5, block z 1: grid z 2 (threads walk 3 and 2)");
  }

  // Decks (roofline census grids): lin_ke Nyc 12, lin_kbm 9, lin_ma 24 with Nx 1, Nz 96, Nl 16, Nm 48;
  // cyclone Nyc 33, Nx 192, Nz 24, Nl 4, Nm 8; W7-X Nyc 49, Nx 96, Nz 48, Nl 4, Nm 16.
  // linked kernels: outer = Nz Nl Nm; streaming_rhs: outer = Nz Nl.
  const Device& a100 = devices[0];
  // lin_ke: 256/12 = 21 (252 threads, 8 warps); 73728/21 -> 3511 blocks. streaming: 1536/108 = 14 -> 110 blocks.
  expect(a100, {12, 1, 96*16*48}, {12, 1, 21, 1, 1, 3511}, "lin_ke linked");
  expect(a100, {12, 1, 96*16},    {12, 1, 14, 1, 1, 110},  "lin_ke streaming_rhs");
  // lin_kbm: 256/9 = 28 (252); 73728/28 -> 2634. streaming: 14 -> 110.
  expect(a100, {9, 1, 96*16*48},  {9, 1, 28, 1, 1, 2634},  "lin_kbm linked");
  expect(a100, {9, 1, 96*16},     {9, 1, 14, 1, 1, 110},   "lin_kbm streaming_rhs");
  // lin_ma: 256/24 = 10 (240); 73728/10 -> 7373. streaming: min(10, 14) = 10 -> 154.
  expect(a100, {24, 1, 96*16*48}, {24, 1, 10, 1, 1, 7373}, "lin_ma linked");
  expect(a100, {24, 1, 96*16},    {24, 1, 10, 1, 1, 154},  "lin_ma streaming_rhs");
  // turbulence decks: plane 32 x 16 = 512 keeps the stock shape
  expect(a100, {33, 192, 24*4*8}, {32, 16, 1, 2, 12, 768},  "cyclone linked");
  expect(a100, {33, 192, 24*4},   {32, 16, 1, 2, 12, 96},   "cyclone streaming_rhs");
  expect(a100, {49, 96, 48*4*16}, {32, 16, 1, 2, 6, 3072},  "w7x linked");
  expect(a100, {49, 96, 48*4},    {32, 16, 1, 2, 6, 192},   "w7x streaming_rhs");
  // RTX 5090: streaming 1536/170 = 9 -> 171 blocks
  expect(devices[2], {12, 1, 96*16*48}, {12, 1, 21, 1, 1, 3511}, "lin_ke linked");
  expect(devices[2], {12, 1, 96*16},    {12, 1, 9, 1, 1, 171},   "lin_ke streaming_rhs");

  if (failures == 0) {
    std::cout << "PASS: " << checks << "/" << checks << " checks\n";
    return 0;
  }
  std::cout << failures << " of " << checks << " checks FAILED\n";
  return 1;
}
