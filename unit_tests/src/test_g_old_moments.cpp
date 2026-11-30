// CPU unit test of GOldMoments sizing and plane-selection helpers (include/g_old_moments.h, M4 / U7-05).
// Built with AddressSanitizer and UndefinedBehaviorSanitizer in CPU_TESTS (no GPU, no libgx.a).
// Verifies:
//   1. m_lo == 0 allocates 2 Hermite planes per species and m_lo != 0 allocates 0 planes across all Nm >= 1.
//   2. Copy plane count is 2 when Nm >= 2 or (Nm == 1 && m_ghost >= 1), 1 when Nm == 1 && m_ghost == 0, and 0
//      when m_lo != 0 or dimensions are non-positive.
//   3. Exact compact M1+M4 byte counts and savings on benchmark decks cyc (4,291,584 B vs compact full 17,166,336 B and
//      padded M4 9,732,096 B) and w7x (12,386,304 B vs compact full 99,090,432 B and padded M4 28,901,376 B).
//   4. 64-bit element/byte arithmetic beyond INT_MAX and UINT_MAX without signed 32-bit overflow.
#include "g_old_moments.h"
#include "compact_modes.h"

#include <climits>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <string>

namespace {

int checks = 0;
int failures = 0;

void check(bool ok, const std::string& what)
{
  ++checks;
  if (!ok) {
    ++failures;
    std::cout << "FAIL: " << what << "\n";
  }
}

}  // namespace

int main()
{
  static_assert(g_old_alloc_hermite_planes(0, 1) == 2, "m_lo=0, Nm=1 allocates 2 planes");
  static_assert(g_old_alloc_hermite_planes(0, 16) == 2, "m_lo=0, Nm=16 allocates 2 planes");
  static_assert(g_old_alloc_hermite_planes(1, 16) == 0, "m_lo=1 allocates 0 planes");
  static_assert(g_old_copy_hermite_planes(0, 1, 0) == 1, "unsplit Nm=1 copies 1 plane");
  static_assert(g_old_copy_hermite_planes(0, 1, 2) == 2, "Hermite-split Nm=1, m_ghost=2 copies 2 planes");
  static_assert(g_old_copy_hermite_planes(0, 2, 0) == 2, "Nm=2 copies 2 planes");
  static_assert(g_old_copy_hermite_planes(1, 1, 2) == 0, "m_lo=1 copies 0 planes");

  // 1.Hermite plane counts across m_lo, Nm, and m_ghost
  for (int nm : {1, 2, 4, 8, 16, 48}) {
    check(g_old_alloc_hermite_planes(0, nm) == 2,
          "alloc planes for m_lo=0, nm=" + std::to_string(nm) + " must be 2");
    for (int m_ghost : {0, 1, 2}) {
      const int want_copy = (nm == 1 && m_ghost == 0) ? 1 : 2;
      check(g_old_copy_hermite_planes(0, nm, m_ghost) == want_copy,
            "copy planes for m_lo=0, nm=" + std::to_string(nm) + ", m_ghost=" + std::to_string(m_ghost));
    }
    for (int m_lo : {-1, 1, 2, 8, 32}) {
      check(g_old_alloc_hermite_planes(m_lo, nm) == 0,
            "alloc planes for m_lo=" + std::to_string(m_lo) + " must be 0");
      check(g_old_copy_hermite_planes(m_lo, nm, 2) == 0,
            "copy planes for m_lo=" + std::to_string(m_lo) + " must be 0");
      check(g_old_total_bytes(m_lo, nm, 4, 1024, 2, 8) == 0,
            "total bytes for m_lo=" + std::to_string(m_lo) + " must be 0");
    }
  }

  // 2. Degenerate non-positive dimensions never wrap unsigned size_t
  check(g_old_alloc_hermite_planes(0, 0) == 0, "nm=0 alloc planes");
  check(g_old_alloc_hermite_planes(0, -4) == 0, "nm<0 alloc planes");
  check(g_old_copy_hermite_planes(0, 0, 2) == 0, "nm=0 copy planes");
  check(g_old_copy_hermite_planes(0, 1, -2) == 1, "negative m_ghost clamped to 0");
  check(g_old_species_elements(0, 8, 0, 1024) == 0, "nl=0 species elements");
  check(g_old_species_elements(0, 8, -2, 1024) == 0, "nl<0 species elements");
  check(g_old_species_elements(0, 8, 4, 0) == 0, "nakynakxnz=0 species elements");
  check(g_old_species_elements(0, 8, 4, -10) == 0, "nakynakxnz<0 species elements");
  check(g_old_copy_elements(0, 8, 2, 0, 1024) == 0, "nl=0 copy elements");
  check(g_old_copy_elements(0, 8, 2, 4, -10) == 0, "nakynakxnz<0 copy elements");
  check(g_old_total_elements(0, 8, 4, 1024, 0) == 0, "nspecies=0 total elements");
  check(g_old_total_elements(0, 8, 4, 1024, -1) == 0, "nspecies<0 total elements");

  // 3. Exact compact M1+M4 benchmark deck byte counts (8 bytes per cuComplex):
  // cyc: Nx=192, Ny=64, Nz=24 => Nakx=127, Naky=22, NakyNakxNz=67056, Nl=4, Nm=8, Nspecies=1
  const int cyc_s = static_cast<int>(compact_slab_elements(192, 64, 24));
  const std::size_t cyc_bytes = g_old_total_bytes(0, 8, 4, cyc_s, 1, 8);
  check(cyc_s == 67056, "cyc compact NakyNakxNz = 67,056, got " + std::to_string(cyc_s));
  check(cyc_bytes == 4291584ULL, "cyc compact G_old bytes = 4,291,584, got " + std::to_string(cyc_bytes));
  check(17166336ULL - cyc_bytes == 12874752ULL, "cyc M4 savings over compact MomentsG = 12,874,752 bytes");
  check(9732096ULL - cyc_bytes == 5440512ULL, "cyc M1 savings over padded G_old = 5,440,512 bytes");

  // w7x: Nx=96, Ny=96, Nz=48 => Nakx=63, Naky=32, NakyNakxNz=96768, Nl=4, Nm=16, Nspecies=2
  const int w7x_s = static_cast<int>(compact_slab_elements(96, 96, 48));
  const std::size_t w7x_bytes = g_old_total_bytes(0, 16, 4, w7x_s, 2, 8);
  check(w7x_s == 96768, "w7x compact NakyNakxNz = 96,768, got " + std::to_string(w7x_s));
  check(w7x_bytes == 12386304ULL, "w7x compact G_old bytes = 12,386,304, got " + std::to_string(w7x_bytes));
  check(99090432ULL - w7x_bytes == 86704128ULL, "w7x M4 savings over compact MomentsG = 86,704,128 bytes");
  check(28901376ULL - w7x_bytes == 16515072ULL, "w7x M1 savings over padded G_old = 16,515,072 bytes");

  // 4. 64-bit element and byte counts above INT_MAX and UINT_MAX
  // NakyNakxNz = 683 * 342 * 288 = 67,272,768; Nl = 32; 2 planes => 4,305,457,152 elements (> UINT_MAX) per species
  const int big_s = 683 * 342 * 288;
  const std::size_t big_sp = g_old_species_elements(0, 64, 32, big_s);
  const std::size_t big_tot = g_old_total_elements(0, 64, 32, big_s, 2);
  const std::size_t big_bytes = g_old_total_bytes(0, 64, 32, big_s, 2, 8);
  check(big_sp == 4305457152ULL && big_sp > static_cast<std::size_t>(UINT_MAX),
        "64-bit per-species count exceeds UINT_MAX without overflow");
  check(big_tot == 8610914304ULL, "64-bit two-species count");
  check(big_bytes == 68887314432ULL, "64-bit two-species byte size");

  // 5. FS-59: capture exchanges G's ghosts first exactly when the snapshot's plane 1 is the ghost Gm(1), i.e. when it
  // copies two planes from one owned moment (a Hermite split with nhermite == nprocs_m)
  for (int nm = 1; nm <= 4; ++nm) {
    for (int m_ghost = 0; m_ghost <= 2; ++m_ghost) {
      const bool ghost_plane = g_old_copy_hermite_planes(0, nm, m_ghost) == kGOldHermitePlanes && nm < kGOldHermitePlanes;
      check(g_old_copies_ghost_plane(nm, m_ghost) == ghost_plane,
            "g_old_copies_ghost_plane(" + std::to_string(nm) + ", " + std::to_string(m_ghost) + ") is " +
                (ghost_plane ? "true" : "false"));
    }
  }

  std::cout << checks - failures << " of " << checks << " checks passed\n";
  return failures == 0 ? 0 : 1;
}
