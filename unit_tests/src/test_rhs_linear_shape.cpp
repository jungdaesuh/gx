// CPU unit test of choose_rhs_linear_shape (include/rhs_linear_shape.h, perf item KER-03): the launch shape of
// rhs_linear is a pure function of (device limits, problem sizes, requested i_share), so no GPU is needed.
//   Occupancy model: rhs_linear_blocks_per_sm against the block limits Nsight Compute reported for rhs_linear on an
//     A100 (gx-notes evidence/perf_plan_2026-10-29/phase0_perlmutter/ncu_compare.md, builds with 96 and 83 registers).
//   Contract: for sm_80, sm_90 and sm_120 limits x (linear KE, cyclone, W7-X KE) x a range of register counts, the
//     shape fits the device (shared bytes, threads, resident blocks) and its grid covers the problem exactly.
//   On A100 limits the chosen shape keeps at least as many warps resident as the stock shape (i_share 8, no Hermite
//     split) did by ncu's measured block limits.
//   Hand-derived shapes for the decks at rhs_linear's shipped register counts, including the 4-column rows taken only
//   for a grid resident in one wave with blocks of at least a warp (B5), and their boundaries; an explicit i_share is
//   honoured and lowered only to what fits.
// Exit status 0 when every check passes; each failure prints one line.
#include "rhs_linear_shape.h"

#include <algorithm>
#include <cstddef>
#include <iostream>
#include <string>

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

struct Device { const char* name; RhsLinearLimits limits; };

// cudaDeviceProp values. sm_120: RTX 5090, read with cuDeviceGetAttribute on this machine (2026-10-30). sm_80: A100
// (SXM4); sm_90: H100 SXM5; both from the CUDA programming guide's compute-capability tables.
// The kernel's register count is set per case; __launch_bounds__(256) caps the block.
RhsLinearLimits limits_sm80(int regs)  { return {108, 32, 2048, 32, 65536, 167936, 166912, 1024, regs, 256}; }
RhsLinearLimits limits_sm90(int regs)  { return {132, 32, 2048, 32, 65536, 233472, 232448, 1024, regs, 256}; }
RhsLinearLimits limits_sm120(int regs) { return {170, 32, 1536, 24, 65536, 102400, 101376, 1024, regs, 256}; }

struct Deck { const char* name; RhsLinearProblem problem; };

// NxNycNz, Nl, Nm, m_ghost of the decks in gx-notes evidence/perf_plan_2026-10-29/phase0_perlmutter/RESULT.md:
// linear KE (itg_miller_kinetic_electrons: nkx 1, nky 8 -> Nyc 12, ntheta 32 x (2 nperiod - 1) = 96),
// cyclone (192 x 64 x 24 -> Nyc 33), W7-X KE (96 x 96 x 48 -> Nyc 49).
const Deck decks[] = {
  {"lin_ke",  {1*12*96,    16, 48, 0}},
  {"cyclone", {192*33*24,   4,  8, 0}},
  {"w7x_ke",  {96*49*48,    4, 16, 0}},
  {"lin_kbm", {1*9*96,     16, 48, 0}},  // kbm_miller: nky 6 -> Nyc 9
  {"lin_ma",  {1*24*96,    16, 48, 0}},  // itg_miller_adiabatic_electrons: nky 16 -> Nyc 24
};

long long resident_warps(const RhsLinearLimits& d, int grid_x, int threads, int blocks_per_sm) {
  return static_cast<long long>(std::min(grid_x, blocks_per_sm*d.sm_count)) * ((threads + 31)/32);
}

// Tile bytes per (kx, ky, z) column, written out independently of rhs_linear_column_bytes.
std::size_t column_bytes(const RhsLinearProblem& p) {
  const int planes = p.m_ghost == 0 ? p.nm + 4 : p.nm + 2*p.m_ghost;
  return static_cast<std::size_t>(p.nl + 2) * planes * 8;
}

void check_contract(const char* device, const RhsLinearLimits& d, const char* deck, const RhsLinearProblem& p) {
  const std::string tag = std::string(device) + " " + deck + " regs " + std::to_string(d.kernel_regs_per_thread) + ": ";
  const RhsLinearShape s = choose_rhs_linear_shape(d, p, 0);
  const int threads = s.i_share*s.block_y*s.block_z;
  check(s.i_share > 0, tag + "a shape fits");
  check(s.block_y == std::min(p.nl, 8), tag + "blockDim.y = min(nl, 8) (Laguerre loop stride unchanged)");
  check(s.block_z >= 1 && s.block_z <= p.nm, tag + "Hermite threads within [1, nm]");
  check(threads <= d.kernel_max_threads_per_block, tag + "threads per block within __launch_bounds__");
  check(s.shared_bytes == s.i_share*column_bytes(p), tag + "shared bytes = i_share x (nl+2)(nm+2 pad) x 8");
  check(s.shared_bytes <= d.shared_per_block, tag + "shared bytes within the opt-in limit per block");
  check(static_cast<long long>(s.grid_x)*s.i_share >= p.n_columns, tag + "grid covers every (kx, ky, z) column");
  check(static_cast<long long>(s.grid_x - 1)*s.i_share < p.n_columns, tag + "grid has no empty block");
  check(s.blocks_per_sm >= 1, tag + "at least one block resident per SM");
  check(s.blocks_per_sm*(s.shared_bytes + d.shared_reserved_per_block) <= d.shared_per_sm,
        tag + "resident blocks fit the SM's shared memory");
  check(s.blocks_per_sm*threads <= d.max_threads_per_sm, tag + "resident blocks fit the SM's thread limit");
  check(s.blocks_per_sm <= d.max_blocks_per_sm, tag + "resident blocks within the SM's block limit");
}

void check_shape(const char* what, const RhsLinearShape& s, int i_share, int block_y, int block_z) {
  check(s.i_share == i_share && s.block_y == block_y && s.block_z == block_z,
        std::string(what) + ": expected (" + std::to_string(i_share) + ", " + std::to_string(block_y) + ", " +
        std::to_string(block_z) + "), got (" + std::to_string(s.i_share) + ", " + std::to_string(s.block_y) + ", " +
        std::to_string(s.block_z) + ")");
}

}  // namespace

int main() {
  // Occupancy model against ncu's "Block Limit Registers / Shared Mem" for rhs_linear on A100 (stock shape)
  for (const int regs : {96, 83}) {
    const RhsLinearLimits a100 = limits_sm80(regs);
    const std::string r = " (regs " + std::to_string(regs) + ")";
    check(rhs_linear_blocks_per_sm(a100, 8*8, 8*column_bytes(decks[0].problem)) == 2, "ncu lin_ke: 2 blocks/SM" + r);
    check(rhs_linear_blocks_per_sm(a100, 8*4, 8*column_bytes(decks[1].problem)) == 20, "ncu cyclone: 20 blocks/SM" + r);
    check(rhs_linear_blocks_per_sm(a100, 8*4, 8*column_bytes(decks[2].problem)) == 19, "ncu w7x_ke: 19 blocks/SM" + r);

    // resident warps of the chosen shape >= those of the stock shape at ncu's measured blocks/SM (not the model's)
    const int ncu_stock_blocks_per_sm[] = {2, 20, 19};
    for (int i = 0; i < 3; i++) {
      const RhsLinearProblem& p = decks[i].problem;
      const int stock_threads = 8*std::min(p.nl, 8), stock_grid = 1 + (p.n_columns - 1)/8;
      const RhsLinearShape s = choose_rhs_linear_shape(a100, p, 0);
      check(resident_warps(a100, s.grid_x, s.i_share*s.block_y*s.block_z, s.blocks_per_sm)
            >= resident_warps(a100, stock_grid, stock_threads, ncu_stock_blocks_per_sm[i]),
            std::string(decks[i].name) + ": resident warps >= the stock shape's at ncu's blocks/SM" + r);
    }
  }

  // Contract over devices x decks x register counts (83: A100 INT build; 96: A100 stock and MINUS_U4 builds)
  for (const int regs : {64, 83, 90, 96, 128}) {
    const Device devices[] = {{"sm_80", limits_sm80(regs)}, {"sm_90", limits_sm90(regs)}, {"sm_120", limits_sm120(regs)}};
    for (const Device& dev : devices)
      for (const Deck& deck : decks) check_contract(dev.name, dev.limits, deck.name, deck.problem);
  }

  // Shapes derived by hand at the shipped register counts of rhs_linear (ptxas -v, GX's flags, compile only; gx-notes
  // ab/B5/checks/build_r2/ and ab/B5/checks/merge/ptxas_sm90_b552ed93.txt): 79 on sm_80 and sm_90, 80 on sm_120. At 79-80 registers a warp takes 2560 of a sub-partition's 16384: 6 warps per
  // sub-partition, 24 per SM, so a 256-thread block (8 warps) fits 3 times and a 128-thread block 6 times.
  // lin_ke: (8, 8, 4) (59904-B tile) holds 2 blocks per SM on sm_80, its 144 blocks 1152 warps; 4-column rows,
  // (4, 8, 8) (29952 B), hold 3 per SM: 324 slots on sm_80, 396 on sm_90, 510 on sm_120 (3 by the tile there), each
  // at least lin_ke's 288 blocks, so the whole grid is resident with 2304 warps and the narrow row is taken. lin_kbm's
  // 216 blocks likewise. lin_ma's 576 are not one wave anywhere, and it keeps (8, 8, 4): 288 blocks at 2 per SM on
  // sm_80 (1728 warps), 3 on sm_90 (2304), 1 on sm_120 (1360).
  for (const Device& dev : {Device{"sm_80", limits_sm80(79)}, Device{"sm_90", limits_sm90(79)},
                            Device{"sm_120", limits_sm120(80)}}) {
    check_shape((std::string("lin_ke ") + dev.name).c_str(), choose_rhs_linear_shape(dev.limits, decks[0].problem, 0), 4, 8, 8);
    check_shape((std::string("lin_kbm ") + dev.name).c_str(), choose_rhs_linear_shape(dev.limits, decks[3].problem, 0), 4, 8, 8);
    check_shape((std::string("lin_ma ") + dev.name).c_str(), choose_rhs_linear_shape(dev.limits, decks[4].problem, 0), 8, 8, 4);
  }
  // Cyclone: every width reaches the 24-warp cap on sm_80 and sm_90, and the tie goes to 256-B rows without a split.
  // On sm_120 its 18432-B tile holds 5 blocks of (32, 4, 1) (20 warps) and 3 of (32, 4, 2) (24, by registers).
  check_shape("cyclone sm_80", choose_rhs_linear_shape(limits_sm80(79), decks[1].problem, 0), 32, 4, 1);
  check_shape("cyclone sm_90", choose_rhs_linear_shape(limits_sm90(79), decks[1].problem, 0), 32, 4, 1);
  check_shape("cyclone sm_120", choose_rhs_linear_shape(limits_sm120(80), decks[1].problem, 0), 32, 4, 2);
  // W7-X KE: its 30720-B tile holds 5 blocks of (32, 4, 1) (20 warps) and 3 of (32, 4, 2) (24) on sm_80 and 3 of
  // (32, 4, 2) on sm_120; sm_90's 228 KB hold 6 of (32, 4, 1), the 24-warp cap, which wins the tie without a split.
  check_shape("w7x_ke sm_80", choose_rhs_linear_shape(limits_sm80(79), decks[2].problem, 0), 32, 4, 2);
  check_shape("w7x_ke sm_90", choose_rhs_linear_shape(limits_sm90(79), decks[2].problem, 0), 32, 4, 1);
  check_shape("w7x_ke sm_120", choose_rhs_linear_shape(limits_sm120(80), decks[2].problem, 0), 32, 4, 2);
  // A heavier build (90 registers: 20 warps per SM, 2 blocks of 256 threads) loses lin_ke's narrow row on sm_80:
  // (4, 8, 8) has 216 slots for 288 blocks, not one wave, and (8, 8, 4) stays
  check_shape("lin_ke sm_80 at 90 registers", choose_rhs_linear_shape(limits_sm80(90), decks[0].problem, 0), 8, 8, 4);

  // The narrow row's boundaries (sm_80, 79 registers; Nl 16, Nm 48 as lin_ke):
  //   1296 columns: (4, 8, 8)'s 324 blocks fill its 324 slots exactly, one wave: taken (2592 warps, against 1296 of
  //   (8, 8, 4)); 1297 columns: 325 blocks, one more than the slots: not taken, (8, 8, 4) (163 blocks).
  check_shape("grid_x == slots", choose_rhs_linear_shape(limits_sm80(79), {1296, 16, 48, 0}, 0), 4, 8, 8);
  check_shape("grid_x == slots + 1", choose_rhs_linear_shape(limits_sm80(79), {1297, 16, 48, 0}, 0), 8, 8, 4);
  //   An explicit i_share never adds the narrow row: lin_ke with i_share 8 keeps (8, 8, 4).
  check_shape("lin_ke sm_80 explicit i_share 8", choose_rhs_linear_shape(limits_sm80(79), decks[0].problem, 8), 8, 8, 4);
  //   The widest width that fits is 7 (sm_120, Nl 16, Nm 96: 14400 B per column, 101376 / 14400): the narrow row is
  //   still a candidate. On 1152 columns (4, 8, 8) has 288 blocks for 170 slots (1 per SM by its 57600-B tile) and
  //   (7, 8, 4) is kept; on 680 columns its 170 blocks are one wave and it is taken (1360 warps against 686).
  check_shape("i_share_max 7, 1152 columns", choose_rhs_linear_shape(limits_sm120(80), {1152, 16, 96, 0}, 0), 7, 8, 4);
  check_shape("i_share_max 7, 680 columns", choose_rhs_linear_shape(limits_sm120(80), {680, 16, 96, 0}, 0), 4, 8, 8);
  //   A narrow block of less than a warp is not taken (a 16-thread block counts as a whole warp): Nl 2, Nm 2 on 1152
  //   columns, one wave for (4, 2, 2) (288 blocks of 16 threads, 2592 slots: 24 one-warp blocks per SM by registers;
  //   288 "warps"), keeps (32, 2, 2) (36 blocks of 4 warps, 144); likewise Nl 4, Nm 1 keeps (32, 4, 1).
  check_shape("Nl 2, Nm 2, one wave", choose_rhs_linear_shape(limits_sm80(79), {1152, 2, 2, 0}, 0), 32, 2, 2);
  check_shape("Nl 4, Nm 1, one wave", choose_rhs_linear_shape(limits_sm80(79), {1152, 4, 1, 0}, 0), 32, 4, 1);

  // An explicit i_share is honoured, the Hermite split is still chosen
  for (const int requested : {1, 4, 8, 16, 32, 64}) {
    const RhsLinearShape s = choose_rhs_linear_shape(limits_sm80(90), decks[1].problem, requested);
    check(s.i_share == requested, "cyclone sm_80: explicit i_share " + std::to_string(requested) + " honoured");
    check(s.i_share*s.block_y*s.block_z <= 256, "cyclone sm_80: explicit i_share " + std::to_string(requested) +
          " keeps the block within __launch_bounds__");
  }
  // ... and lowered only to what fits: lin_ke needs 7488 B per column and 8 threads per column
  check(choose_rhs_linear_shape(limits_sm80(90), decks[0].problem, 64).i_share == 22,
        "lin_ke sm_80: i_share 64 lowered to 22 = floor(166912 / 7488)");
  check(choose_rhs_linear_shape(limits_sm90(90), decks[0].problem, 64).i_share == 31,
        "lin_ke sm_90: i_share 64 lowered to 31 = floor(232448 / 7488)");
  check(choose_rhs_linear_shape(limits_sm120(90), decks[0].problem, 64).i_share == 13,
        "lin_ke sm_120: i_share 64 lowered to 13 = floor(101376 / 7488)");

  // Default below 8 only when 8 does not fit: Nl 16, Nm 96 needs 14400 B per column, 101376 / 14400 = 7 on sm_120
  const RhsLinearProblem wide_m = {1*12*96, 16, 96, 0};
  check(choose_rhs_linear_shape(limits_sm120(90), wide_m, 0).i_share == 7, "Nl 16, Nm 96 on sm_120: i_share 7");
  check(choose_rhs_linear_shape(limits_sm80(90), wide_m, 0).i_share == 8, "Nl 16, Nm 96 on sm_80: i_share 8");
  // ... and none when one column exceeds a block: Nl 64, Nm 400 needs 66 x 404 x 8 = 213312 B
  check(choose_rhs_linear_shape(limits_sm80(90), {1*12*96, 64, 400, 0}, 0).i_share == 0,
        "Nl 64, Nm 400 on sm_80: no shape fits");

  // Multi-GPU Hermite ghosts: the tile holds nm + 2 m_ghost planes (Nm 48 over 4 GPUs: 12 local, 1 ghost per side)
  const RhsLinearProblem ghosted = {1*12*96, 16, 12, 1};
  const RhsLinearShape g = choose_rhs_linear_shape(limits_sm80(90), ghosted, 0);
  check(g.shared_bytes == static_cast<std::size_t>(g.i_share)*18*14*8, "m_ghost 1: tile of nm + 2 = 14 planes");
  check(g.block_z <= ghosted.nm, "m_ghost 1: Hermite threads within the local nm");

  // A grid smaller than the device counts only the blocks it has: Nl 4, Nm 8 on 1152 columns (144 blocks at
  // i_share 8). Per SM, (32, 4, 1) and (8, 4, 2) both reach the 20-warp register cap, but the whole grid is 36 or 144
  // blocks; (8, 4, 8) puts all 144 blocks x 8 warps on the device at once.
  check_shape("small grid Nl 4 sm_80", choose_rhs_linear_shape(limits_sm80(90), {1*12*96, 4, 8, 0}, 0), 8, 4, 8);

  // Dual-instantiation dispatch (choose_rhs_linear_dispatch): rhs_linear (79 regs) vs rhs_linear_occ4 (64 regs) on A100.
  // One-wave linear grids (lin_ke, lin_kbm) and SMEM-limited shapes gain 0 resident warps at 64 regs -> keep default;
  // multi-wave nonlinear grids (cyc, w7x) and compact lin_ma (1536 cols -> 384 blocks of width 4 fit in 432 slots)
  // gain strictly more resident warps -> select rhs_linear_occ4.
  {
    const RhsLinearLimits def80 = limits_sm80(79), occ4_80 = limits_sm80(64);
    const RhsLinearDispatch d_ke = choose_rhs_linear_dispatch(def80, occ4_80, {1*8*96, 16, 48, 0}, 0);
    check(!d_ke.use_occ4, "dispatch sm_80 compact lin_ke keeps default 0-spill rhs_linear");
    check_shape("dispatch sm_80 compact lin_ke", d_ke.shape, 4, 8, 8);

    const RhsLinearDispatch d_kbm = choose_rhs_linear_dispatch(def80, occ4_80, {1*6*96, 16, 48, 0}, 0);
    check(!d_kbm.use_occ4, "dispatch sm_80 compact lin_kbm keeps default 0-spill rhs_linear");
    check_shape("dispatch sm_80 compact lin_kbm", d_kbm.shape, 4, 8, 8);

    const RhsLinearDispatch d_ma_compact = choose_rhs_linear_dispatch(def80, occ4_80, {1*16*96, 16, 48, 0}, 0);
    check(d_ma_compact.use_occ4, "dispatch sm_80 compact lin_ma takes occ4 (384 blocks fit in 432 one-wave slots)");
    check_shape("dispatch sm_80 compact lin_ma", d_ma_compact.shape, 4, 8, 8);

    const RhsLinearDispatch d_ma_smem = choose_rhs_linear_dispatch(def80, occ4_80, decks[4].problem, 0);
    check(!d_ma_smem.use_occ4, "dispatch sm_80 uncompact lin_ma (2304 cols, SMEM-bound) keeps default rhs_linear");
    check_shape("dispatch sm_80 uncompact lin_ma", d_ma_smem.shape, 8, 8, 4);

    const RhsLinearDispatch d_cyc = choose_rhs_linear_dispatch(def80, occ4_80, {127*22*24, 4, 8, 0}, 0);
    check(d_cyc.use_occ4 && d_cyc.shape.blocks_per_sm == 8, "dispatch sm_80 compact cyc takes occ4 at 8 blocks/SM");
    check_shape("dispatch sm_80 compact cyc", d_cyc.shape, 32, 4, 1);

    const RhsLinearDispatch d_w7x = choose_rhs_linear_dispatch(def80, occ4_80, {63*32*48, 4, 16, 0}, 0);
    check(d_w7x.use_occ4 && d_w7x.shape.blocks_per_sm == 4, "dispatch sm_80 compact w7x takes occ4 at 4 blocks/SM");
    check_shape("dispatch sm_80 compact w7x", d_w7x.shape, 32, 4, 2);
  }

  std::cout << (failures == 0 ? "PASS" : "FAIL") << ": " << checks - failures << "/" << checks << " checks\n";
  return failures == 0 ? 0 : 1;
}
