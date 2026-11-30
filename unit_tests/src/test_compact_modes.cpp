// Pure C++17 CPU unit test for M1 (ALG-SPACE-06 + B7): uniform compact Nakx x Naky spectral storage
// (include/compact_modes.h, include/linked_chains.h, include/kernel_limits.h).
// Built with AddressSanitizer and UndefinedBehaviorSanitizer in CPU_TESTS (no GPU, no libgx.a).
//
// Verifies:
//   1. Exhaustive active-FFT <-> compact bijection across all Nx in [4, 260] (covering Nx mod 3 in {0, 1, 2},
//      even and odd Nx, plus linear 1D-ky Nx in [1, 3]) and Ny in [4, 260] (plus Ny in [1, 3]):
//      fft_mode_is_active, fft_kx_to_compact_kx <-> compact_kx_to_fft_kx round-trips, and strict rejection of
//      every masked FFT slot (ikx in (kxmax, Nx - kxmax), iky >= Naky) and negative/OOB coordinates.
//   2. Exhaustive signed wavenumber integer ikx_signed in [-kxmax, +kxmax] <-> compact slot iakx in [0, Nakx)
//      bijection (signed_kx_to_compact_kx <-> compact_kx_to_signed_kx), anchor points (0 -> 0, +kxmax -> kxmax,
//      -kxmax -> kxmax + 1, -1 -> Nakx - 1), and conjugate-pair reflection
//      signed_kx_to_compact_kx(-s, Nakx) == Nakx - signed_kx_to_compact_kx(s, Nakx) for all s != 0.
//   3. Restart index parity against legacy MomentsG::restart_write (src/moments.cu:624-640):
//      fft_kx_to_compact_kx(i, Nx, Nakx) == ((i <= (Nx - 1)/3) ? i : (i - 2*Nx/3 + (Nx - 1)/3)) across every
//      active FFT slot i for all Nx in [4, 260] (Nx mod 3 in {0, 1, 2}).
//   4. Spectra monotonic kx index parity against legacy SpectraCalc_kxt::dealias_and_reorder
//      (src/spectra_calc.cu:431-443): (iakx <= Nakx/2) ? (iakx + Nakx/2) : (iakx - Nakx/2 - 1) matches the
//      legacy dealias_and_reorder destination slot for every active FFT mode across all Nx in [4, 260].
//   5. 64-bit compact_plane_elements / compact_slab_elements overflow resistance above INT_MAX and UINT_MAX
//      (Nx = 60000, Ny = 60000, Nz = 64), compact chain_grid_words and ntft_chain_grid_words sizing and word
//      mappings, and compact state_index_violations / species_offset_violations boundaries.
#include "compact_modes.h"
#include "kernel_limits.h"
#include "linked_chains.h"

#include <climits>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <string>
#include <vector>

namespace {

long g_checks = 0;
long g_failures = 0;

void check(bool ok, const std::string& what)
{
  ++g_checks;
  if (!ok) {
    if (++g_failures <= 25) {
      std::cout << "FAIL: " << what << "\n";
    }
  }
}

// Compile-time constexpr evaluation check (values checked at runtime so seeded mutation builds compile and fail cleanly).
constexpr std::size_t kCycPlane = compact_plane_elements(192, 64);
constexpr std::size_t kCycSlab = compact_slab_elements(192, 64, 24);
constexpr std::size_t kW7xPlane = compact_plane_elements(96, 96);
constexpr std::size_t kW7xSlab = compact_slab_elements(96, 96, 48);
constexpr std::size_t kLinKeSlab = compact_slab_elements(1, 22, 96);
constexpr std::size_t kSlab60k = compact_slab_elements(60000, 60000, 64);
constexpr int kSlot0 = fft_kx_to_compact_kx(0, 64, 43);
constexpr int kSlotPosMax = fft_kx_to_compact_kx(21, 64, 43);
constexpr int kSlotNegMax = fft_kx_to_compact_kx(43, 64, 43);
constexpr int kSlotNeg1 = fft_kx_to_compact_kx(63, 64, 43);
constexpr int kFftNegMax = compact_kx_to_fft_kx(22, 64, 43);
constexpr int kSignedNegMax = signed_kx_to_compact_kx(-21, 43);
constexpr int kSignedFromNegMax = compact_kx_to_signed_kx(22, 43);
constexpr bool kActiveNegMax = fft_mode_is_active(43, 21, 64, 64);
constexpr std::size_t kIdx60k = compact_idx(19999ULL, 39998ULL, 63ULL, 20000, 39999);
constexpr unsigned int kIdxU32 = compact_idx_as<unsigned int>(5u, 10u, 3u, 6, 11);

void test_exhaustive_bijections_and_parities()
{
  check(kCycPlane == 127ULL * 22ULL && kCycSlab == 67056ULL &&
            kW7xPlane == 63ULL * 32ULL && kW7xSlab == 96768ULL &&
            kLinKeSlab == 768ULL && kSlab60k == 39999ULL * 20000ULL * 64ULL,
        "constexpr compact_plane_elements / compact_slab_elements headline cyc, w7x, lin_ke, and 60k^2x64 values");
  check(kSlot0 == 0 && kSlotPosMax == 21 && kSlotNegMax == 22 && kSlotNeg1 == 42 &&
            kFftNegMax == 43 && kSignedNegMax == 22 && kSignedFromNegMax == -21 && kActiveNegMax &&
            kIdx60k == kSlab60k - 1ULL && kIdxU32 == 5u + 6u * (10u + 11u * 3u),
        "constexpr compact_modes.h anchor values on 64x64 (Nakx=43, Naky=22) and compact_idx / compact_idx_as");
  // 1a. Exhaustive 1D kx bijection, signed kx bijection, restart parity, and spectra monotonic parity
  // across Nx in [1, 260] (covering linear Nx=1..3 and all Nx in [4, 260], Nx mod 3 in {0, 1, 2}, even & odd).
  bool active_bijection_ok = true;
  bool signed_bijection_ok = true;
  bool restart_parity_ok = true;
  bool spectra_parity_ok = true;

  for (int nx = 1; nx <= 260; ++nx) {
    const int kxmax = (nx - 1) / 3;
    const int nakx = evolved_kx_count(nx);
    if (nakx != 1 + 2 * kxmax) {
      active_bijection_ok = false;
      check(false, "Nakx != 1 + 2*kxmax at Nx=" + std::to_string(nx));
      continue;
    }

    // Active FFT -> compact -> FFT round-trip and hit-count bijection on [0, nakx)
    std::vector<int> compact_hits(static_cast<std::size_t>(nakx), 0);
    int active_count = 0;
    for (int ikx = -3; ikx <= nx + 2; ++ikx) {
      const bool expected_active = (ikx >= 0 && ikx < nx) && (ikx <= kxmax || ikx >= nx - kxmax);
      const bool got_active_y0 = fft_mode_is_active(ikx, 0, nx, 4);
      if (got_active_y0 != expected_active) {
        active_bijection_ok = false;
        check(false, "fft_mode_is_active mismatch at Nx=" + std::to_string(nx) + ", ikx=" + std::to_string(ikx));
      }
      if (!expected_active) continue;

      ++active_count;
      const int iakx = fft_kx_to_compact_kx(ikx, nx, nakx);
      if (iakx < 0 || iakx >= nakx) {
        active_bijection_ok = false;
        check(false, "fft_kx_to_compact_kx out of range at Nx=" + std::to_string(nx) + ", ikx=" + std::to_string(ikx));
        continue;
      }
      ++compact_hits[static_cast<std::size_t>(iakx)];
      if (compact_kx_to_fft_kx(iakx, nx, nakx) != ikx) {
        active_bijection_ok = false;
        check(false, "compact_kx_to_fft_kx round-trip failed at Nx=" + std::to_string(nx) +
                         ", ikx=" + std::to_string(ikx));
      }
    }
    if (active_count != nakx) active_bijection_ok = false;
    for (int iakx = 0; iakx < nakx; ++iakx) {
      if (compact_hits[static_cast<std::size_t>(iakx)] != 1) active_bijection_ok = false;
      const int ikx = compact_kx_to_fft_kx(iakx, nx, nakx);
      if (!fft_mode_is_active(ikx, 0, nx, 4) || fft_kx_to_compact_kx(ikx, nx, nakx) != iakx) {
        active_bijection_ok = false;
      }
    }

    // Signed wavenumber integer ikx_signed in [-kxmax, +kxmax] <-> compact slot iakx in [0, nakx)
    std::vector<int> signed_hits(static_cast<std::size_t>(nakx), 0);
    if (signed_kx_to_compact_kx(0, nakx) != 0 || compact_kx_to_signed_kx(0, nakx) != 0) {
      signed_bijection_ok = false;
    }
    if (kxmax >= 1) {
      if (signed_kx_to_compact_kx(kxmax, nakx) != kxmax ||
          signed_kx_to_compact_kx(-kxmax, nakx) != kxmax + 1 ||
          signed_kx_to_compact_kx(-1, nakx) != nakx - 1) {
        signed_bijection_ok = false;
      }
    }
    for (int s = -kxmax; s <= kxmax; ++s) {
      const int iakx = signed_kx_to_compact_kx(s, nakx);
      if (iakx < 0 || iakx >= nakx) {
        signed_bijection_ok = false;
        continue;
      }
      ++signed_hits[static_cast<std::size_t>(iakx)];
      if (compact_kx_to_signed_kx(iakx, nakx) != s) signed_bijection_ok = false;
      // Compatibility with FFT slot: ikx = (s >= 0) ? s : (nx + s)
      const int ikx_fft = (s >= 0) ? s : (nx + s);
      if (compact_kx_to_fft_kx(iakx, nx, nakx) != ikx_fft) signed_bijection_ok = false;
      if (fft_kx_to_compact_kx(ikx_fft, nx, nakx) != iakx) signed_bijection_ok = false;
      // Conjugate-pair reflection: -s maps to Nakx - iakx for all s != 0
      if (s != 0) {
        const int neg_iakx = signed_kx_to_compact_kx(-s, nakx);
        if (neg_iakx != nakx - iakx) signed_bijection_ok = false;
      }
    }
    for (int h : signed_hits) {
      if (h != 1) signed_bijection_ok = false;
    }

    // Legacy MomentsG::restart_write parity (src/moments.cu:624-640) and SpectraCalc monotonic index parity
    // (src/spectra_calc.cu:431-443) across all Nx in [4, 260] (and Nx in [1, 3]).
    // Build the exact legacy dealias_and_reorder mapping from FFT slot -> monotonic output slot:
    std::vector<int> legacy_spectra_slot(static_cast<std::size_t>(nx), -1);
    const int nk = nakx / 2;
    legacy_spectra_slot[0] = nk;
    for (int it = 1; it < nk + 1; ++it) {
      legacy_spectra_slot[static_cast<std::size_t>(it)] = nk + it;
      legacy_spectra_slot[static_cast<std::size_t>(nx - it)] = nk - it;
    }

    // Verify legacy restart_write's negative-mode loop start 2*nx/3 + 1 equals nx - kxmax for all nx >= 4
    if (nx >= 4 && (2 * nx / 3 + 1) != (nx - kxmax)) {
      restart_parity_ok = false;
    }

    for (int i = 0; i < nx; ++i) {
      const bool in_legacy_restart = (i < 1 + (nx - 1) / 3) || (i >= 2 * nx / 3 + 1);
      if (nx >= 4 && in_legacy_restart != fft_mode_is_active(i, 0, nx, 4)) {
        restart_parity_ok = false;
      }
      if (!fft_mode_is_active(i, 0, nx, 4)) {
        if (legacy_spectra_slot[static_cast<std::size_t>(i)] != -1) spectra_parity_ok = false;
        continue;
      }
      const int iakx = fft_kx_to_compact_kx(i, nx, nakx);
      const int legacy_restart_idx = (i <= (nx - 1) / 3) ? i : (i - 2 * nx / 3 + (nx - 1) / 3);
      if (iakx != legacy_restart_idx) {
        restart_parity_ok = false;
      }

      const int compact_mono = (iakx <= nakx / 2) ? (iakx + nakx / 2) : (iakx - nakx / 2 - 1);
      const int legacy_closed_mono = (i <= (nx - 1) / 3) ? (i + (nx - 1) / 3) : (i - nx + (nx - 1) / 3);
      if (compact_mono != legacy_spectra_slot[static_cast<std::size_t>(i)] ||
          compact_mono != legacy_closed_mono ||
          compact_mono != compact_kx_to_signed_kx(iakx, nakx) + kxmax) {
        spectra_parity_ok = false;
      }
    }
  }

  check(active_bijection_ok,
        "1D active FFT <-> compact kx bijection and round-trip hold for all Nx in [1, 260]");
  check(signed_bijection_ok,
        "signed_kx_to_compact_kx <-> compact_kx_to_signed_kx bijection, anchors, and conjugate reflection hold for all Nx in [1, 260]");
  check(restart_parity_ok,
        "fft_kx_to_compact_kx matches legacy MomentsG::restart_write index on every active FFT mode across Nx in [4, 260]");
  check(spectra_parity_ok,
        "compact monotonic kx index matches legacy SpectraCalc::dealias_and_reorder on every active mode across Nx in [4, 260]");

  // 1b. Exhaustive 2D (Nx, Ny) in [4, 260] x [4, 260] active/masked/OOB partition and plane element counts
  bool plane_counts_ok = true;
  bool mask_partition_2d_ok = true;
  for (int nx = 4; nx <= 260; ++nx) {
    const int kxmax = (nx - 1) / 3;
    const int nakx = evolved_kx_count(nx);
    // Representative active, masked-gap, and OOB ikx probes tested against EVERY Ny in [4, 260]:
    const int ikx_probes[] = {-1, 0, kxmax, kxmax + 1, nx / 2, nx - kxmax - 1, nx - kxmax, nx - 1, nx};
    for (int ny = 4; ny <= 260; ++ny) {
      const int nyc = ny / 2 + 1;
      const int naky = evolved_ky_count(ny);
      if (compact_plane_elements(nx, ny) != static_cast<std::size_t>(nakx) * static_cast<std::size_t>(naky)) {
        plane_counts_ok = false;
      }
      const int iky_probes[] = {-1, 0, naky - 1, naky, nyc - 1, nyc};
      for (int ikx : ikx_probes) {
        const bool kx_ok = (ikx >= 0 && ikx < nx) && (ikx <= kxmax || ikx >= nx - kxmax);
        for (int iky : iky_probes) {
          const bool ky_ok = (iky >= 0 && iky < naky);
          if (fft_mode_is_active(ikx, iky, nx, ny) != (kx_ok && ky_ok)) {
            mask_partition_2d_ok = false;
          }
        }
      }
    }
  }
  check(plane_counts_ok, "compact_plane_elements(Nx, Ny) == Nakx * Naky for all (Nx, Ny) in [4, 260] x [4, 260]");
  check(mask_partition_2d_ok,
        "fft_mode_is_active strictly accepts active modes and rejects masked/OOB slots across [4, 260] x [4, 260]");

  // Exhaustive cell-by-cell 2D grid sweep over [-1, Nx] x [-1, Nyc] across ALL (Nx, Ny) in [4, 260] x [4, 260]
  bool dense_2d_sweep_ok = true;
  std::vector<int> cell_hits(static_cast<std::size_t>(evolved_kx_count(260) * evolved_ky_count(260)), 0);
  int epoch = 0;
  for (int nx = 4; nx <= 260; ++nx) {
    const int nakx = evolved_kx_count(nx);
    for (int ny = 4; ny <= 260; ++ny) {
      ++epoch;
      const int nyc = ny / 2 + 1;
      const int naky = evolved_ky_count(ny);
      const int plane_n = nakx * naky;
      int count_active = 0;
      for (int ikx = -1; ikx <= nx; ++ikx) {
        for (int iky = -1; iky <= nyc; ++iky) {
          if (!fft_mode_is_active(ikx, iky, nx, ny)) continue;
          ++count_active;
          const int iakx = fft_kx_to_compact_kx(ikx, nx, nakx);
          const int cidx = static_cast<int>(compact_idx(iky, iakx, 0, naky, nakx));
          if (cidx != iky + naky * iakx ||
              compact_idx_as<unsigned int>(static_cast<unsigned int>(iky), static_cast<unsigned int>(iakx), 2u, naky,
                                           nakx) !=
                  static_cast<unsigned int>(iky + naky * (iakx + nakx * 2))) {
            dense_2d_sweep_ok = false;
            continue;
          }
          if (cidx < 0 || cidx >= plane_n) {
            dense_2d_sweep_ok = false;
            continue;
          }
          if (cell_hits[static_cast<std::size_t>(cidx)] == epoch) {
            dense_2d_sweep_ok = false; // duplicate hit
          }
          cell_hits[static_cast<std::size_t>(cidx)] = epoch;
        }
      }
      if (count_active != plane_n) dense_2d_sweep_ok = false;
    }
  }
  check(dense_2d_sweep_ok,
        "exhaustive 2D cell-by-cell [-1, Nx] x [-1, Nyc] sweep across all [4, 260] x [4, 260] maps active modes 1-to-1 onto [0, Nakx*Naky)");
}

void test_64bit_counts_chains_and_limits()
{
  // 1. 64-bit compact_plane_elements and compact_slab_elements above INT_MAX and UINT_MAX
  // Nx = 60000 -> kxmax = 19999 -> Nakx = 39999; Ny = 60000 -> Naky = 20000; Nz = 64
  const std::size_t plane_60k = compact_plane_elements(60000, 60000);
  const std::size_t slab_60k = compact_slab_elements(60000, 60000, 64);
  check(plane_60k == 39999ULL * 20000ULL,
        "compact_plane_elements(60000, 60000) == 799,980,000, got " + std::to_string(plane_60k));
  check(slab_60k == 51198720000ULL && slab_60k > static_cast<std::size_t>(INT_MAX) &&
            slab_60k > static_cast<std::size_t>(UINT_MAX),
        "compact_slab_elements(60000, 60000, 64) == 51,198,720,000 exceeds INT_MAX and UINT_MAX without overflow");

  // Large plane exceeding INT_MAX on its own: Nx = 120000 (Nakx = 79999), Ny = 120000 (Naky = 40000) => 3,199,960,000
  const std::size_t plane_120k = compact_plane_elements(120000, 120000);
  check(plane_120k == 3199960000ULL && plane_120k > static_cast<std::size_t>(INT_MAX),
        "compact_plane_elements(120000, 120000) == 3,199,960,000 exceeds INT_MAX without 32-bit overflow");

  // 2. chain_grid_words and ntft_chain_grid_words compact sizing and word-mapping invariants across Nx mod 3 in {0,1,2} and Nx=1
  struct GridCase {
    int nx, ny, nz, jtwist;
  };
  const GridCase cases[] = {
      {1, 22, 16, 1},    // B7 1D linear
      {9, 9, 4, 2},      // Nx mod 3 == 0
      {10, 10, 6, -3},   // Nx mod 3 == 1
      {11, 11, 8, 1},    // Nx mod 3 == 2
      {64, 64, 8, 5},    // 2D even power-of-2
  };
  for (const GridCase& gc : cases) {
    const int nakx = evolved_kx_count(gc.nx);
    const int naky = evolved_ky_count(gc.ny);
    const int nk = nakx * naky;
    std::vector<int> idx_r(nk), idx_l(nk), links_r(nk), p_map(nk), n_k(nk);
    const int n_classes = linked_chains::get_nClasses(idx_r.data(), idx_l.data(), links_r.data(), p_map.data(),
                                                      n_k.data(), naky, nakx, gc.jtwist);
    std::vector<int> n_links(n_classes), n_chains(n_classes);
    linked_chains::get_nLinks_nChains(n_links.data(), n_chains.data(), n_k.data(), n_classes, naky, nakx);
    std::vector<std::vector<int>> ikx_v(n_classes), iky_v(n_classes);
    std::vector<int*> kx_ptrs(n_classes), ky_ptrs(n_classes);
    std::vector<const int*> kx_cptrs(n_classes), ky_cptrs(n_classes);
    for (int c = 0; c < n_classes; ++c) {
      ikx_v[c].assign(n_links[c] * n_chains[c], -1);
      iky_v[c].assign(n_links[c] * n_chains[c], -1);
      kx_ptrs[c] = ikx_v[c].data();
      ky_ptrs[c] = iky_v[c].data();
    }
    std::vector<int> n_links_map(nk), n_chains_map(nk), n_map(nk), c_map(nk);
    linked_chains::kFill(n_classes, n_chains.data(), n_links.data(), ky_ptrs.data(), kx_ptrs.data(), p_map.data(),
                         links_r.data(), idx_r.data(), n_links_map.data(), n_chains_map.data(), n_map.data(),
                         c_map.data(), naky, nakx, gc.nx);
    for (int c = 0; c < n_classes; ++c) {
      kx_cptrs[c] = ikx_v[c].data();
      ky_cptrs[c] = iky_v[c].data();
    }

    const std::vector<ChainGridWord> lwords = linked_chains::chain_grid_words(
        n_classes, n_links.data(), n_chains.data(), ky_cptrs.data(), kx_cptrs.data(), gc.nx, nakx, naky, gc.nz);
    const std::size_t expected_len = compact_slab_elements(gc.nx, gc.ny, gc.nz);
    check(lwords.size() == expected_len,
          "chain_grid_words size == Nakx*Naky*Nz for Nx=" + std::to_string(gc.nx));

    bool lwords_ok = true;
    for (int z = 0; z < gc.nz; ++z) {
      // (iky=0, iakx=0) must remain class -1 at every z
      const ChainGridWord w00 = lwords[static_cast<std::size_t>(naky) * static_cast<std::size_t>(nakx) * z];
      if (w00.c != -1) lwords_ok = false;
      for (int iakx = 0; iakx < nakx; ++iakx) {
        for (int iky = 0; iky < naky; ++iky) {
          if (iky == 0 && iakx == 0) continue;
          const std::size_t flat = iky + static_cast<std::size_t>(naky) * (iakx + static_cast<std::size_t>(nakx) * z);
          const int k = iky + naky * iakx;
          const unsigned expected_word =
              static_cast<unsigned>(z + gc.nz * (p_map[k] + n_links_map[k] * n_map[k]));
          if (lwords[flat].c != c_map[k] || lwords[flat].word != expected_word) lwords_ok = false;
        }
      }
    }
    check(lwords_ok, "chain_grid_words compact (iky, iakx, z) word mapping holds for Nx=" + std::to_string(gc.nx));

    // NTFT compact encoding: ikxdz = iakx + nakx * z across 2 synthetic classes (zonal ky=0 and non-zonal ky>0)
    const int ntft_classes = (naky > 1) ? 2 : 1;
    std::vector<int> ntft_links(ntft_classes), ntft_chains(ntft_classes);
    std::vector<std::vector<int>> ntft_iky(ntft_classes), ntft_ikxdz(ntft_classes);
    ntft_links[0] = gc.nz;
    ntft_chains[0] = nakx;
    for (int iakx = 0; iakx < nakx; ++iakx) {
      for (int z = 0; z < gc.nz; ++z) {
        ntft_iky[0].push_back(0);
        ntft_ikxdz[0].push_back(iakx + nakx * z);
      }
    }
    if (ntft_classes == 2) {
      ntft_links[1] = nakx * gc.nz;
      ntft_chains[1] = naky - 1;
      for (int iky = 1; iky < naky; ++iky) {
        for (int z = 0; z < gc.nz; ++z) {
          for (int iakx = 0; iakx < nakx; ++iakx) {
            ntft_iky[1].push_back(iky);
            ntft_ikxdz[1].push_back(iakx + nakx * z);
          }
        }
      }
    }
    std::vector<const int*> n_ky_ptrs(ntft_classes), n_kxz_ptrs(ntft_classes);
    for (int c = 0; c < ntft_classes; ++c) {
      n_ky_ptrs[c] = ntft_iky[c].data();
      n_kxz_ptrs[c] = ntft_ikxdz[c].data();
    }
    const std::vector<ChainGridWord> nwords = linked_chains::ntft_chain_grid_words(
        ntft_classes, ntft_links.data(), ntft_chains.data(), n_ky_ptrs.data(), n_kxz_ptrs.data(), nakx, naky, gc.nz);
    check(nwords.size() == expected_len,
          "ntft_chain_grid_words size == Nakx*Naky*Nz for Nx=" + std::to_string(gc.nx));
    bool nwords_ok = true;
    for (int c = 0; c < ntft_classes; ++c) {
      const int total = ntft_links[c] * ntft_chains[c];
      for (int idpn = 0; idpn < total; ++idpn) {
        const int iakx = ntft_ikxdz[c][idpn] % nakx;
        const int z = ntft_ikxdz[c][idpn] / nakx;
        const std::size_t flat =
            ntft_iky[c][idpn] + static_cast<std::size_t>(naky) * (iakx + static_cast<std::size_t>(nakx) * z);
        if (nwords[flat].c != c || nwords[flat].word != static_cast<unsigned>(idpn)) nwords_ok = false;
      }
    }
    check(nwords_ok,
          "ntft_chain_grid_words compact ikxdz = iakx + nakx*z mapping holds including (0,0) for Nx=" +
              std::to_string(gc.nx));
  }

  // 3. state_index_violations and species_offset_violations on compact counts
  // Exact 2^31 - 1 boundary: Nx=1 (Nakx=1), Ny=190 (Naky=64), Nz=65536, Nl=8 => 2^25 per Hermite plane
  check(state_index_violations(1, 190, 65536, 8, 63, 0).empty(),
        "state_index_violations passes at 63 * 2^25 compact elements");
  check(!state_index_violations(1, 190, 65536, 8, 64, 0).empty(),
        "state_index_violations stops at 64 * 2^25 == 2^31 compact elements");
  // Layout where padded Nx*Nyc*Nz*Nl*Nm = 1024*64*64*8*100 = 3,355,443,200 > INT_MAX,
  // while compact Nakx*Naky*Nz*Nl*Nm = 683*42*64*8*100 = 1,468,723,200 <= INT_MAX:
  check(state_index_violations(1024, 126, 64, 8, 100, 0).empty(),
        "state_index_violations admits compact state that fits in int despite padded count > INT_MAX");
  check(!state_index_violations(1024, 126, 64, 8, 147, 0).empty(),
        "state_index_violations stops when compact state 683*42*64*8*147 exceeds INT_MAX");

  // species_offset_violations on compact NakyNakxNz
  const int cyc_compact_s = static_cast<int>(compact_slab_elements(192, 64, 24)); // 67,056
  // Max Nmoms for 2 species: floor(INT_MAX / 67056) = 32025 (67056 * 32025 = 2,147,468,400 <= INT_MAX; 32026 -> 2,147,535,456 > INT_MAX)
  check(species_offset_violations(cyc_compact_s, 32025, 2).empty(),
        "species_offset_violations passes at compact cyc NakyNakxNz * 32025 <= INT_MAX");
  check(!species_offset_violations(cyc_compact_s, 32026, 2).empty(),
        "species_offset_violations stops at compact cyc NakyNakxNz * 32026 > INT_MAX");
}

}  // namespace

int main()
{
  test_exhaustive_bijections_and_parities();
  test_64bit_counts_chains_and_limits();

  if (g_failures > 0) {
    std::cout << "FAIL: " << g_failures << " of " << g_checks << " M1 compact CPU checks failed\n";
    return 1;
  }
  std::cout << "PASS: all " << g_checks << " M1 compact CPU checks passed\n";
  return 0;
}
