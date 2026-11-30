// CPU unit test of the kernel-limit checks (include/kernel_limits.h; FS-45, FS-46) that GX runs at setup.
//   launch_grid_violations / launch_grid_fits: CUDA's gridDim limits, at and one above each (x 2^31 - 1, y and z
//     65535). check_launch_grid (kernel_limits_stop.h) applies them to the dim3 each launch site forms, under the
//     condition its launch runs under; the grids below are those sites' grids for the inputs of the round-2 audit.
//   state_index_violations: one species' compact spectral state up to its upper ghost planes,
//     Nakx Naky Nz Nl (Nm + m_ghost), and the real-space points within an int. The Hermite-decomposed layouts of the
//     round-3 audit (F2), whose int indices fit although the allocation with both ghost blocks does not, run; the first
//     count past INT_MAX stops.
//   grad_perp_plan_violations: GradPerp's 32-bit cuFFT plan spans Nx Ny batch, Nx (1 + Ny/2) batch, and batch * Nx.
//   species_offset_violations: WgDiagnostic's offset of the last local species within an int; two species of 2^30
//     compact elements each (8 GiB of G per species), which run, pass; three stop.
//   chain_word_violations: the linked chain producers' largest unsigned word (Nz - 1) + Nz nLinks nChains (moments - 1),
//     at 2^32 - 1 and above, and the nhermite = 1 input whose state fits an int but whose k_z operator words do not
//     (FS-69); ntft_twist_violations: init_m0's ftwist[Nz/2 + 1] on the grid from Nz = 3 on (FS-69).
//   The periodic runs of the round-3 audit (F3), Nz = 1 with more chains than 65535 y blocks hold, pass every check
//     on their path: their chain grids are clamped and strided (thread_index.h, test_thread_index).
//   Every harness deck is within every index limit.
// Not tested here (round-3 audit F16): which check each launch site calls and under which condition; the call sites
// are listed in ab/S1FIX/IMPLEMENTATION.md with their launches.
// Exit status 0 when every check passes; each failure prints one line.
#include "kernel_limits.h"

#include <algorithm>
#include <climits>
#include <cstdint>
#include <cstring>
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

std::string list(const std::vector<KernelLimit>& v) {
  std::string s;
  for (const KernelLimit& k : v) s += std::string(s.empty() ? "" : "; ") + k.quantity;
  return s.empty() ? "none" : s;
}

void runs(const std::string& name, const std::vector<KernelLimit>& v) {
  check(v.empty(), name + ": runs, got " + list(v));
}
void stops(const std::string& name, const std::vector<KernelLimit>& v) {
  check(!v.empty(), name + ": stops, got none");
}

std::uint64_t ceil_div(std::uint64_t n, std::uint64_t d) { return 1 + (n - 1)/d; }

}  // namespace

int main() {
  // CUDA grid limits
  runs("grid (2^31 - 1, 65535, 65535)", launch_grid_violations(2147483647, 65535, 65535, "test"));
  stops("gridDim.x = 2^31", launch_grid_violations(2147483648ULL, 1, 1, "test"));
  stops("gridDim.y = 65536", launch_grid_violations(1, 65536, 1, "test"));
  stops("gridDim.z = 65536", launch_grid_violations(1, 1, 65536, "test"));
  check(launch_grid_fits(1, 65535, 65535) && !launch_grid_fits(1, 65536, 1) && !launch_grid_fits(1, 1, 65536),
        "launch_grid_fits agrees with launch_grid_violations");

  // grids as the launch sites form them, for the audit's inputs
  //   Linear_GK dG_all (linear.cu): y = ceil(Nx Nz/16); (4096, 64, 256) gives 65536, so it is checked only with
  //   HB_hyper, its one launch (F7): without HB_hyper that input runs, as in the base
  stops("Linear_GK dG_all for Nx 4096, Nz 256 (checked only with HB_hyper)",
        launch_grid_violations(ceil_div(33, 16), ceil_div(4096*256, 16), ceil_div(2*4, 4), "Linear_GK dG_all"));
  //   GradPerp dGk / dGk_compact (grad_perp.cu): z = min(batch, MAX_BLOCK_DIM_YZ) with z grid-stride on both callback
  //   and non-callback paths
  runs("GradPerp dGk batch Nz 128 Nl 16 Nm 32 = 65536 clamped to 65535",
       launch_grid_violations(1, 1, std::min<std::uint64_t>(128*16*32, kGridYZMax), "GradPerp dGk"));
  runs("GradPerp dGk batch 65535", launch_grid_violations(1, 1, 65535, "GradPerp dGk"));
  //   ExB_GK kx_shift (exb.cu): y = Nz (F3)
  stops("ExB kx_shift with Nz 65536", launch_grid_violations(2, 65536, 1, "ExB_GK kx_shift"));
  runs("ExB kx_shift with Nz 65535", launch_grid_violations(2, 65535, 1, "ExB_GK kx_shift"));
  //   rhs_linear (linear.cu): x = ceil(NxNycNz/i_share), above 2^24 for the audit's shapes (F5): within gridDim.x, and
  //   indexed exactly (thread_index.h, test_thread_index)
  runs("rhs_linear grid_x 16809984", launch_grid_violations(16809984, 1, 1, "rhs_linear"));
  runs("rhs_linear grid_x 33554432", launch_grid_violations(33554432, 1, 1, "rhs_linear"));
  //   Nonlinear_KREHM dGx (nonlinear.cu): x = ceil(NxNyNz/32) = 2^24 for 1024 x 1024 x 512 (F2)
  runs("KREHM dGx for 1024 x 1024 x 512", launch_grid_violations(std::uint64_t{1} << 24, 1, 1, "Nonlinear_KREHM dGx"));

  // one species' compact state and the real-space points: {nx, ny, nz, nl, nm, m_ghost};
  // nx = 1, ny = 190 gives Nakx = 1, Naky = 64 (Nx Ny Nz = 12,451,840 << INT_MAX), so Nakx Naky Nz Nl = 2^25 at Nz = 65536, Nl = 8,
  // and the count is 2^25 (Nm + m_ghost)
  runs("state 2^31 - 2^25", state_index_violations(1, 190, 65536, 8, 63, 0));
  stops("state 2^31 (largest index INT_MAX, count of the restart I/O 2^31)", state_index_violations(1, 190, 65536, 8, 64, 0));
  runs("state 2^31 - 2*2^25 without ghosts", state_index_violations(1, 190, 65536, 8, 62, 0));
  runs("slab Nm 62 with 1 ghost plane: largest index 2^31 - 2^25 - 1", state_index_violations(1, 190, 65536, 8, 62, 1));
  runs("2 ranks, Nm 61 with 2 ghost planes: largest index 2^31 - 2^25 - 1", state_index_violations(1, 190, 65536, 8, 61, 2));
  stops("Nm 62 with 2 ghost planes: count 2^31", state_index_violations(1, 190, 65536, 8, 62, 2));
  stops("Nm 63 with 1 ghost plane: count 2^31", state_index_violations(1, 190, 65536, 8, 63, 1));
  // M1 compact headroom on 2D (1024, 126, 64, Nl 8): Nakx = 683, Naky = 42 => 14,687,232 per Hermite plane (vs padded 2^25):
  // Nm = 64 (which stopped pre-M1) and Nm = 146 (2,144,335,872 <= INT_MAX) run in state_index_violations for linear and
  // FusedNL runs; Nm = 147 (2,159,023,104 > INT_MAX) stops. GradPerp checks its own 32-bit cuFFT plan span via
  // grad_perp_plan_violations when constructed on unfused GradPerp nonlinear paths.
  runs("2D compact (1024, 126, 64, 8, Nm 64) lifted by M1", state_index_violations(1024, 126, 64, 8, 64, 0));
  runs("2D compact (1024, 126, 64, 8, Nm 146) within INT_MAX", state_index_violations(1024, 126, 64, 8, 146, 0));
  stops("2D compact (1024, 126, 64, 8, Nm 147) exceeds INT_MAX", state_index_violations(1024, 126, 64, 8, 147, 0));
  // 8 ranks of Nm_glob 16 on (1024, 766, 128, Nl 8): Nakx = 683, Naky = 256 => Nakx Naky Nz Nl = 179,044,352, count 716,177,408
  runs("8 ranks, Nm 2 with 2 ghost planes", state_index_violations(1024, 766, 128, 8, 2, 2));
  // nprocs_m = Nm_glob, Nm 1 with 2 ghost planes, Nakx Naky Nz Nl = 1 * 1024 * 65536 * 8 = 2^29 (nx = 1, ny = 3070):
  // count 3 x 2^29 runs; its exchange's Gm(2) is at offset 2^31, past INT_MAX, which the 64-bit MomentsG accessors form
  runs("Nm 1 with 2 ghost planes, Nakx Naky Nz Nl 2^29", state_index_violations(1, 3070, 65536, 8, 1, 2));
  stops("7.5e9 compact elements", state_index_violations(1024, 1024, 128, 8, 32, 0));
  runs("Nx Ny Nz = 2^31 - 1", state_index_violations(1, 1, INT_MAX, 1, 1, 0));
  stops("Nx Ny Nz = 2^31", state_index_violations(2, 1024, 1048576, 1, 1, 0));

  stops("ghost sum beyond INT_MAX rejects without signed overflow", state_index_violations(1, 1, 1, 1, INT_MAX, 2));
  stops("state and real products beyond uint64 reject without wrapping",
        state_index_violations(INT_MAX, INT_MAX, INT_MAX, INT_MAX, INT_MAX, 2));
  stops("invalid negative grid rejects before evolved counts", state_index_violations(INT_MIN, 1, 1, 1, 1, 0));
  stops("zero moment count rejects", state_index_violations(1, 1, 1, 1, 0, 0));

  // GradPerp's 32-bit cuFFT plan spans: {nx, ny, batch_size}
  stops("GradPerp plan (131072, 2, 16800): batch*Nx and 2D spans exceed INT_MAX",
        grad_perp_plan_violations(131072, 2, 16800));
  check(grad_perp_plan_violations(131072, 2, 16800).size() == 3,
        "GradPerp plan (131072, 2, 16800): reports all 3 violations (real, half-complex, and 1D batch*Nx)");
  stops("GradPerp plan (1024, 126, 64*8*90): 2D cuFFT spans exceed INT_MAX",
        grad_perp_plan_violations(1024, 126, 64 * 8 * 90));
  runs("compact state (1024, 126, 64, 8, Nm 90) runs on linear/FusedNL paths",
       state_index_violations(1024, 126, 64, 8, 90, 0));
  runs("GradPerp plan (1024, 126, 64*8*16): 2D cuFFT spans within INT_MAX",
       grad_perp_plan_violations(1024, 126, 64 * 8 * 16));
  runs("GradPerp plan exact boundary (1, 1, INT_MAX)", grad_perp_plan_violations(1, 1, INT_MAX));
  stops("GradPerp plan half-complex span (1, 2, 1073741824): 1*(1+1)*2^30 = 2^31",
        grad_perp_plan_violations(1, 2, 1073741824));
  runs("GradPerp plan half-complex boundary (1, 2, 1073741823): 2*(2^30 - 1) < INT_MAX",
       grad_perp_plan_violations(1, 2, 1073741823));

  // WgDiagnostic's offset of the last local species: NakyNakxNz Nmoms = 4194304 * 8*32 = 2^30 per species (F8)
  runs("1 species of 2^30", species_offset_violations(1024*64*64, 8*32, 1));
  runs("2 species of 2^30 (offset 2^30)", species_offset_violations(1024*64*64, 8*32, 2));
  runs("3 species of 2^30 - 1 elements' worth: offset 2^31 - 2", species_offset_violations(1073741823, 1, 3));
  stops("3 species of 2^30 (offset 2^31)", species_offset_violations(1024*64*64, 8*32, 3));

  // the linked chain producers' unsigned int words (FS-69): {nz, largest nLinks nChains of a class, class moments};
  // the largest word is (Nz - 1) + Nz nLinks nChains (moments - 1); (2^16 + 1)(2^16 - 1) = 2^32 - 1
  runs("chain word 2^32 - 1 (Nz 1, 65537 points, 65536 moments)", chain_word_violations(1, 65537, 65536));
  stops("chain word 2^32 + 2^16 (Nz 1, 65537 points, 65537 moments)", chain_word_violations(1, 65537, 65537));
  runs("chain word (Nz 2, 1 point, 2^31 - 1 moments): 1 + 2 (2^31 - 2) = 2^32 - 3", chain_word_violations(2, 1, INT_MAX));
  // nhermite = 1 with the k_z operator: one class of all Nakx Naky = 2850 points at Nz 65536, Nl 8, moments
  // Nl (1 + 2) = 24: the state, 1,494,220,800 elements, is within INT_MAX, the largest word 4,295,950,335 is not
  runs("nhermite 1: state of 2850 x 65536 x 8 elements", state_index_violations(1, 8548, 65536, 8, 1, 0));
  check(evolved_kx_count(1)*evolved_ky_count(8548) == 2850, "nx 1, ny 8548: Nakx Naky = 2850");
  stops("nhermite 1: chain word over Nl (Nm + 2 ghost slabs) = 24 moments", chain_word_violations(65536, 2850, 24));
  runs("nhermite 1 without the k_z operator: Nl Nm = 8 moments", chain_word_violations(65536, 2850, 8));

  // init_m0's mid-tube twist index Nz/2 + 1 on the non-twisting flux tube (FS-69): a grid point from Nz = 3 on
  stops("NTFT Nz 1", ntft_twist_violations(1));
  stops("NTFT Nz 2", ntft_twist_violations(2));
  runs("NTFT Nz 3", ntft_twist_violations(3));
  runs("NTFT Nz 4", ntft_twist_violations(4));

  // periodic runs with Nz = 1 (round-3 audit F3): no chain grid check exists; the state and points are within
  runs("periodic (2048, 3072, 1, Nl 2, Nm 4)", state_index_violations(2048, 3072, 1, 2, 4, 0));
  runs("periodic (2048, 4096, 1, Nl 2, Nm 4)", state_index_violations(2048, 4096, 1, 2, 4, 0));
  //   their other formed grids: MomentsG dG_all (ceil(Naky Nakx/32), Nz, Nl Nm) and Solver dG (ceil(Naky/32), ceil(Nakx/4), Nz)
  runs("periodic (2048, 3072, 1) MomentsG dG_all",
       launch_grid_violations(ceil_div(1024*1365, 32), 1, 2*4, "MomentsG dG_all"));
  runs("periodic (2048, 3072, 1) Solver dG", launch_grid_violations(ceil_div(1024, 32), ceil_div(1365, 4), 1, "Solver dG"));

  // harness decks: {nx, ny, nz, nl, nm} and species
  struct Deck { const char* name; int nx, ny, nz, nl, nm, nspecies; };
  const Deck decks[] = {{"cyc", 192, 64, 24, 4, 8, 1}, {"w7x", 96, 96, 48, 4, 16, 2}, {"lin_ke", 1, 22, 96, 16, 48, 2},
                        {"lin_kbm", 1, 16, 96, 16, 48, 2}, {"lin_ma", 1, 46, 96, 16, 48, 1}};
  for (const Deck& d : decks) {
    runs(std::string(d.name) + " state", state_index_violations(d.nx, d.ny, d.nz, d.nl, d.nm, 0));
    runs(std::string(d.name) + " grad_perp plan", grad_perp_plan_violations(d.nx, d.ny, d.nz * d.nl * d.nm));
    runs(std::string(d.name) + " species offset",
         species_offset_violations(evolved_kx_count(d.nx)*evolved_ky_count(d.ny)*d.nz, d.nl*d.nm, d.nspecies));
    // every point in one class and two ghost slabs: a bound on the deck's chain words
    runs(std::string(d.name) + " chain word",
         chain_word_violations(d.nz, evolved_kx_count(d.nx)*evolved_ky_count(d.ny), d.nl*(d.nm + 2)));
    runs(std::string(d.name) + " NTFT twist index", ntft_twist_violations(d.nz));
  }

  std::cout << checks - failures << " of " << checks << " checks passed\n";
  return failures == 0 ? 0 : 1;
}
