#pragma once
// Narrow m = 0, 1 Hermite snapshot of G across local species (U7-05 / M4).
//
// Stores only global Hermite planes m = 0 and m = 1 (without Hermite ghost planes or m >= 2 moments) in a
// single contiguous device allocation with zero dedicated CUDA streams or events.
// Pure sizing helpers are plain C++17 (no CUDA/HIP headers) and tested in unit_tests/src/test_g_old_moments.cpp.
#include "element_count.h"

#include <cstddef>

inline constexpr int kGOldHermitePlanes = 2;

// Hermite planes allocated per local species in GOldMoments:
// - 2 zero-initialized planes on m_lo == 0 (when nm > 0), so plane 1 is always in-bounds even on
//   single-Hermite unsplit grids (Nm == 1, m_ghost == 0);
// - 0 planes on m_lo != 0 or nm <= 0.
constexpr int g_old_alloc_hermite_planes(int m_lo, int nm)
{
  return (m_lo == 0 && nm > 0) ? kGOldHermitePlanes : 0;
}

// Hermite planes copied from G[is]->G() (Gm(0)) into GOldMoments on each snapshot step:
// - 0 when m_lo != 0 or nm <= 0;
// - 2 whenever Nm >= 2, or Nm == 1 with m_ghost >= 1 (e.g. nhermite = 2 split across nprocs_m = 2, where Gm(1)
//   is the upper Hermite ghost plane in G[is] that MomentsG::copyFrom previously copied);
// - 1 when Nm == 1 and m_ghost <= 0, avoiding an out-of-bounds read past G[is]->G() while leaving plane 1 zeroed.
constexpr int g_old_copy_hermite_planes(int m_lo, int nm, int m_ghost)
{
  if (m_lo != 0 || nm <= 0) return 0;
  const long long available_from_gm0 = static_cast<long long>(nm) + (m_ghost > 0 ? m_ghost : 0);
  return available_from_gm0 >= kGOldHermitePlanes ? kGOldHermitePlanes : 1;
}

// True when the snapshot's plane 1 is G's upper ghost plane Gm(1) (Nm == 1 with m_ghost >= 1, the case above): a ghost
// holds what the last exchange left there (on RK3, the step's start; on Ketcheson10, zero), not the state whose m = 0
// plane is copied, so capture() exchanges the ghosts first (FS-59). Nm and m_ghost are the same on every rank of a run.
constexpr bool g_old_copies_ghost_plane(int nm, int m_ghost)
{
  return nm < kGOldHermitePlanes && m_ghost > 0;
}

constexpr std::size_t g_old_species_elements(int m_lo, int nm, int nl, int nakynakxnz)
{
  const int planes = g_old_alloc_hermite_planes(m_lo, nm);
  if (planes == 0 || nl <= 0 || nakynakxnz <= 0) return 0;
  return element_count(nakynakxnz, nl, planes);
}

constexpr std::size_t g_old_copy_elements(int m_lo, int nm, int m_ghost, int nl, int nakynakxnz)
{
  const int planes = g_old_copy_hermite_planes(m_lo, nm, m_ghost);
  if (planes == 0 || nl <= 0 || nakynakxnz <= 0) return 0;
  return element_count(nakynakxnz, nl, planes);
}

constexpr std::size_t g_old_total_elements(int m_lo, int nm, int nl, int nakynakxnz, int nspecies)
{
  if (nspecies <= 0) return 0;
  return g_old_species_elements(m_lo, nm, nl, nakynakxnz) * static_cast<std::size_t>(nspecies);
}

constexpr std::size_t g_old_total_bytes(int m_lo, int nm, int nl, int nakynakxnz, int nspecies, std::size_t elem_bytes)
{
  return g_old_total_elements(m_lo, nm, nl, nakynakxnz, nspecies) * elem_bytes;
}

#if defined(__CUDACC__) || defined(__HIPCC__)
#include "get_error.h"
#include "grids.h"
#include "moments.h"

// Device-resident snapshot of the m = 0 and m = 1 Hermite planes across local species.
// Allocates one zero-initialized contiguous slab of 2 * Nl * NakyNakxNz cuComplex per species on m_lo == 0 ranks
// (0 bytes when m_lo != 0 or dimensions are empty), and copies the available m = 0, 1 planes from G[is]->G()
// on the default stream at each capture(G) call, all of the same state: when plane 1 is a ghost
// (g_old_copies_ghost_plane), capture first exchanges G's ghost planes, which makes it collective over the Hermite ranks.
class GOldMoments {
 public:
  explicit GOldMoments(const Grids* grids)
  {
    nspecies_ = grids->Nspecies;
    exchange_ghosts_ = g_old_copies_ghost_plane(grids->Nm, grids->m_ghost);
    species_elements_ = g_old_species_elements(grids->m_lo, grids->Nm, grids->Nl, grids->NakyNakxNz);
    const std::size_t total_bytes = g_old_total_bytes(grids->m_lo, grids->Nm, grids->Nl, grids->NakyNakxNz,
                                                      grids->Nspecies, sizeof(cuComplex));
    copy_bytes_ = total_bytes > 0
                      ? g_old_copy_elements(grids->m_lo, grids->Nm, grids->m_ghost, grids->Nl, grids->NakyNakxNz) *
                            sizeof(cuComplex)
                      : 0;
    if (total_bytes > 0) {
      checkCuda(cudaMalloc(reinterpret_cast<void**>(&data_), total_bytes));
      checkCuda(cudaMemset(data_, 0, total_bytes));
    }
  }

  ~GOldMoments()
  {
    if (data_ != nullptr) {
      checkCuda(cudaFree(data_));
    }
  }

  GOldMoments(const GOldMoments&) = delete;
  GOldMoments& operator=(const GOldMoments&) = delete;

  bool active() const { return data_ != nullptr; }

  const cuComplex* species_data(int is) const
  {
    return data_ + static_cast<std::size_t>(is) * species_elements_;
  }

  // Stream-ordered on default stream 0, matching MomentsG::copyFrom. Every rank calls it at the same step (the
  // exchange pairs each rank with its Hermite neighbours, so ranks that copy nothing take part too).
  void capture(MomentsG* const* G)
  {
    if (exchange_ghosts_) {
      for (int is = 0; is < nspecies_; ++is) G[is]->sync(true);
    }
    if (copy_bytes_ == 0) return;
    for (int is = 0; is < nspecies_; ++is) {
      checkCuda(cudaMemcpyAsync(data_ + static_cast<std::size_t>(is) * species_elements_, G[is]->G(), copy_bytes_,
                                cudaMemcpyDeviceToDevice));
    }
  }

 private:
  cuComplex* data_ = nullptr;
  int nspecies_ = 0;
  bool exchange_ghosts_ = false;
  std::size_t species_elements_ = 0;
  std::size_t copy_bytes_ = 0;
};
#endif
