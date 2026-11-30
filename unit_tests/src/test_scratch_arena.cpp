// CPU unit test of ScratchArena alignment, overflow/bounds integrity guards, quiet-NaN poison byte, and exact
// 256-byte-aligned phase slice layout across all 5 timing decks and edge-case configurations (include/scratch_arena.h,
// M2 / U7-03). Built with AddressSanitizer and UndefinedBehaviorSanitizer in CPU_TESTS (no GPU, no libgx.a).
#include "scratch_arena.h"
#include "element_count.h"
#include "linked_chains.h"

#include <sys/wait.h>
#include <unistd.h>
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <limits>
#include <string>
#include <utility>
#include <vector>

namespace {

int g_checks = 0;
int g_failures = 0;

void check(bool ok, const std::string& what)
{
  ++g_checks;
  if (!ok) {
    ++g_failures;
    std::cout << "FAIL: " << what << "\n";
  }
}

template <typename Fn>
bool aborts_in_child(Fn&& fn)
{
  std::cout.flush();
  const pid_t pid = fork();
  if (pid < 0) return false;
  if (pid == 0) {
    fn();
    _exit(0);
  }
  int status = 0;
  if (waitpid(pid, &status, 0) != pid) return false;
  return WIFSIGNALED(status) && WTERMSIG(status) == SIGABRT;
}

struct Complex8 {
  float x;
  float y;
};
struct Float4 {
  alignas(16) float v[4];
};
struct Float2 {
  alignas(8) float v[2];
};

static_assert(sizeof(Complex8) == 8, "cuComplex byte size");
static_assert(sizeof(Float4) == 16, "float4 byte size");
static_assert(sizeof(Float2) == 8, "float2 byte size");

struct DeckSpec {
  const char* name;
  int nx;
  int ny;
  int nz;
  int nm_glob;
  int nm;
  int m_lo;
  int m_ghost;
  int nl;
  int ns;
  int nprocs;
  int jtwist;
  float y0;
  float shat;
  bool nonlinear;
  bool fused_nl;
  bool krehm;
  bool use_nccl;
  bool fapar;
  bool fbpar;
  bool boltz_elec;
  bool collisions_cons;
  bool moms;
  bool exb_shear;
  bool kz_operator;
  bool ntft;
  bool free_energy;
  std::size_t expected_nlps;
  std::size_t expected_rhs;
  std::size_t expected_cfl_write;
  std::size_t expected_slab;
};

struct SliceRange {
  std::uintptr_t begin;
  std::uintptr_t end;
};

struct NtftClasses {
  std::vector<int> links;
  std::vector<int> chains;
};

// Exact host port of S_alpha_geo + init_ftwist + init_m0 + GradParallelNTFT::compute_ntft_class_dims
// (src/geometry.cu:420-472,1046-1047, src/device_funcs.cu:960-983, src/grad_parallel_NTFT.cu:35-53,480-578).
// Keeps CI self-contained without untracked .eik.out files: on cyc_ntft (M * 8 == 256 B), every class partition sums
// to 17,166,336 B with zero rounding slack, while salpha_ntft_m6 (s-alpha, M * 8 == 48 B) exercises non-zero per-class
// 256-B rounding (8 classes -> 26,368 B vs 25,344 B single-slab).
NtftClasses compute_ntft_classes_salpha(int naky, int nakx, int nyc, int nz, int jtwist, float y0, float shat)
{
  constexpr double kPi = 3.14159265358979323846;
  // parameters.cu:1386,1394,1421 always resets x0 = y0 * |jtwist| / |twist_shift_geo_fac| (|2*pi*shat| on s-alpha).
  const float x0 = static_cast<float>(static_cast<double>(y0) * std::abs(jtwist) / (2.0 * kPi * std::abs(shat)));
  std::vector<float> ky(nyc, 0.0f);
  for (int idy = 0; idy < nyc; ++idy) {
    ky[idy] = static_cast<float>(idy) / y0;
  }
  std::vector<float> ftwist(nz, 0.0f);
  for (int k = 0; k < nz; ++k) {
    const float theta = static_cast<float>(2.0 * kPi * (k - nz / 2) / nz);
    const float gds21 = -shat * (shat * theta);
    const float gds22 = shat * shat;
    ftwist[k] = shat * gds21 / gds22;
  }
  const float f_right_end = -ftwist[0];
  const float delta = 0.01313f;
  std::vector<int> m0(element_count(nyc, nz), 0);
  for (int idz = 0; idz < nz; ++idz) {
    const double f_next = (idz + 1 < nz) ? static_cast<double>(ftwist[idz + 1]) : static_cast<double>(f_right_end);
    for (int idy = 0; idy < nyc; ++idy) {
      const double a = static_cast<double>(x0 * ky[idy]) *
                       (static_cast<double>(1.0f - delta) * static_cast<double>(ftwist[idz]) +
                        static_cast<double>(delta) * f_next);
      const float b = x0 * ky[idy] * ((1.0f - delta) * ftwist[nz / 2] + delta * ftwist[nz / 2 + 1]);
      m0[idy + nyc * idz] = static_cast<int>(-std::round(a) + std::round(b));
    }
  }

  std::vector<int> mode_nums(element_count(naky, nakx, nz), 0);
  int mode = 0;
  for (int idy = 0; idy < naky; ++idy) {
    if (ky[idy] < 1e-10f) {
      for (int idx = 0; idx < nakx; ++idx) {
        ++mode;
        for (int idz = 0; idz < nz; ++idz) {
          mode_nums[idy + naky * (idx + nakx * idz)] = mode;
        }
      }
    } else {
      for (int idx = 0; idx < nakx; ++idx) {
        for (int idz = 0; idz < nz; ++idz) {
          if (mode_nums[idy + naky * (idx + nakx * idz)] == 0) {
            int idz_start = idz;
            int idx_constant = idx + m0[idy + nyc * idz];
            while (true) {
              const double probe = idx_constant - m0[idy + nyc * ((idz_start - 1 + nz) % nz)] -
                                   std::floor((idz_start - 1) / (1.0 * nz)) * jtwist * idy;
              if (!(probe >= 0.0 && probe < static_cast<double>(nakx))) break;
              if (idz_start == 0) {
                idx_constant += jtwist * idy;
                idz_start = nz - 1;
              } else {
                --idz_start;
              }
            }
            ++mode;
            int idz_prime = idz_start;
            while (idx_constant - m0[idy + nyc * idz_prime] < nakx && idx_constant - m0[idy + nyc * idz_prime] >= 0) {
              const int idx_prime = idx_constant - m0[idy + nyc * idz_prime];
              mode_nums[idy + naky * (idx_prime + nakx * idz_prime)] = mode;
              if (idz_prime == nz - 1) {
                idx_constant -= jtwist * idy;
                idz_prime = 0;
              } else {
                ++idz_prime;
              }
            }
          }
        }
      }
    }
  }

  std::vector<int> mode_size(mode, 0);
  for (int idy = 0; idy < naky; ++idy) {
    for (int idx = nakx - 1; idx >= 0; --idx) {
      for (int idz = 0; idz < nz; ++idz) {
        ++mode_size[mode_nums[idy + naky * (idx + nakx * idz)] - 1];
      }
    }
  }
  std::sort(mode_size.begin(), mode_size.end());
  int nClasses = 1;
  for (int k = 0; k < mode - 1; ++k) {
    if (mode_size[k] != mode_size[k + 1]) ++nClasses;
  }
  NtftClasses out;
  out.links.assign(nClasses, 0);
  out.chains.assign(nClasses, 1);
  int c = 0;
  for (int k = 1; k < mode; ++k) {
    if (mode_size[k] == mode_size[k - 1]) {
      ++out.chains[c];
    } else {
      out.links[c] = mode_size[k - 1];
      ++c;
    }
  }
  out.links[nClasses - 1] = mode_size[mode - 1];
  return out;
}

void run_two_pass_deck_check(const DeckSpec& d)
{
  const int nyc = d.ny / 2 + 1;
  const int nakx = 1 + 2 * ((d.nx - 1) / 3);
  const int naky = 1 + (d.ny - 1) / 3;
  const int nj = std::max(1, (3 * d.nl - 1) / 2);
  const std::size_t S_fft = element_count(d.nx, nyc, d.nz);
  const std::size_t S = element_count(nakx, naky, d.nz);
  const std::size_t R = element_count(d.nx, d.ny, d.nz);
  const std::size_t M = element_count(d.nl, d.nm);

  std::vector<int> idxRight(element_count(naky, nakx)), idxLeft(element_count(naky, nakx));
  std::vector<int> linksR(element_count(naky, nakx)), linksL(element_count(naky, nakx)), n_k(element_count(naky, nakx));
  const int nClasses = linked_chains::get_nClasses(idxRight.data(), idxLeft.data(), linksR.data(), linksL.data(),
                                                   n_k.data(), naky, nakx, d.jtwist);
  std::vector<int> nLinks(nClasses), nChains(nClasses);
  linked_chains::get_nLinks_nChains(nLinks.data(), nChains.data(), n_k.data(), nClasses, naky, nakx);
  NtftClasses ntft_classes;
  if (d.ntft) {
    ntft_classes = compute_ntft_classes_salpha(naky, nakx, nyc, d.nz, d.jtwist, d.y0, d.shat);
  }

  PhaseCursor nlps_size, rhs_size, cw_size;
  std::size_t ntft_per_class_bytes = 0;
  if (!d.krehm) {
    if (d.nonlinear) {
      if (d.fused_nl) {
        const int ghost_lo = (d.fapar && d.m_lo > 0) ? 1 : 0;
        const int ghost_hi = (d.fapar && (d.m_lo + d.nm < d.nm_glob)) ? 1 : 0;
        const std::size_t slabs_rows_g = element_count(d.nz, d.nl, d.nm + ghost_lo + ghost_hi);
        const std::size_t mixed_g = element_count(naky, d.nx) * element_count(d.nz, d.nl, d.nm);
        const std::size_t mixed_j = element_count(naky, d.nx) * element_count(d.nz, nj);
        nlps_size.reserve<Float4>(element_count(naky, d.nx) * slabs_rows_g);
        nlps_size.reserve<Float4>(mixed_j);
        nlps_size.reserve<Float2>(mixed_g);
        if (d.fapar) nlps_size.reserve<Float4>(mixed_j);
        if (d.exb_shear && !d.ntft) nlps_size.reserve<float>(element_count(d.nx, nyc));
      } else {
        nlps_size.reserve<Complex8>(S_fft * M);
        nlps_size.reserve<Complex8>(S_fft * static_cast<std::size_t>(nj));
        nlps_size.reserve<float>(R * M);
        nlps_size.reserve<float>(R * M);
        nlps_size.reserve<float>(R * static_cast<std::size_t>(nj));
        nlps_size.reserve<float>(R * static_cast<std::size_t>(nj));
        if (d.fapar) {
          nlps_size.reserve<float>(R * static_cast<std::size_t>(nj));
          nlps_size.reserve<float>(R * static_cast<std::size_t>(nj));
        }
      }
      nlps_size.reserve<Complex8>(S * static_cast<std::size_t>(nj));
      if (d.fapar) nlps_size.reserve<Complex8>(S * static_cast<std::size_t>(nj));
    }

    if (d.ntft) {
      for (std::size_t c = 0; c < ntft_classes.links.size(); ++c) {
        rhs_size.reserve<Complex8>(element_count(ntft_classes.links[c], ntft_classes.chains[c], d.nl, d.nm));
      }
      ntft_per_class_bytes = rhs_size.used();
    } else {
      const int kz_ghost = d.kz_operator ? ((d.m_ghost > 0 || d.nm_glob == 1) ? 1 : 0) : 0;
      const int chain_moms = d.nl * (d.nm + 2 * kz_ghost);
      for (int c = 0; c < nClasses; ++c) {
        rhs_size.reserve<Complex8>(element_count(d.nz, nLinks[c], nChains[c], chain_moms));
      }
    }
    if (d.collisions_cons) {
      rhs_size.reserve<Complex8>(S);
      rhs_size.reserve<Complex8>(S);
      rhs_size.reserve<Complex8>(S);
    }
    const std::size_t solver_elems = S * static_cast<std::size_t>(d.fbpar ? 3 : (d.fapar ? 2 : 1));
    if (d.use_nccl) {
      rhs_size.reserve<Complex8>(solver_elems);
      if (d.nprocs > 1) rhs_size.reserve<Complex8>(solver_elems);
    }
    if (d.boltz_elec) rhs_size.reserve<Complex8>(solver_elems);

    if (d.nonlinear) {
      cw_size.reserve<Complex8>(S_fft);
      cw_size.reserve<float>(R);
      if (d.fapar || d.fbpar) cw_size.reserve<float>(R);
    }
    if (d.free_energy) cw_size.reserve<float>(S * M * static_cast<std::size_t>(d.ns));
    cw_size.reserve<float>(S * static_cast<std::size_t>(d.ns));
    if (d.moms) cw_size.reserve<Complex8>(S * static_cast<std::size_t>(d.ns));
  }

  const std::size_t slab = std::max({nlps_size.used(), rhs_size.used(), cw_size.used()});
  const std::string tag(d.name);
  check(nlps_size.used() == d.expected_nlps,
        tag + " nlps bytes expected " + std::to_string(d.expected_nlps) + " got " + std::to_string(nlps_size.used()));
  check(rhs_size.used() == d.expected_rhs,
        tag + " rhs bytes expected " + std::to_string(d.expected_rhs) + " got " + std::to_string(rhs_size.used()));
  check(cw_size.used() == d.expected_cfl_write,
        tag + " cfl_write bytes expected " + std::to_string(d.expected_cfl_write) + " got " +
            std::to_string(cw_size.used()));
  check(slab == d.expected_slab,
        tag + " slab bytes expected " + std::to_string(d.expected_slab) + " got " + std::to_string(slab));

  // Pass 2: verify pointer alignment, monotonic non-overlap within each phase, and exact consumption on a synthetic
  // 256-byte-aligned base address (without allocating hundreds of MiB of host RAM).
  constexpr std::uintptr_t kSyntheticBase = 0x100000000ULL;
  unsigned char* fake_slab = slab > 0 ? reinterpret_cast<unsigned char*>(kSyntheticBase) : nullptr;
  PhaseCursor nlps_slice(fake_slab, nlps_size.used());
  PhaseCursor rhs_slice(fake_slab, rhs_size.used());
  PhaseCursor cw_slice(fake_slab, cw_size.used());

  auto record_slice = [&](std::vector<SliceRange>& ranges, void* p, std::size_t raw_bytes) {
    if (raw_bytes == 0) {
      check(p == nullptr, tag + " zero-byte slice must return nullptr");
      return;
    }
    const auto addr = reinterpret_cast<std::uintptr_t>(p);
    check(addr >= kSyntheticBase && addr + raw_bytes <= kSyntheticBase + slab,
          tag + " slice lies strictly inside [slab, slab + slab_bytes)");
    check((addr % kScratchAlign) == 0, tag + " slice address is 256-byte aligned");
    for (const SliceRange& prev : ranges) {
      check(addr >= prev.end || addr + raw_bytes <= prev.begin, tag + " intra-phase slices must never overlap");
    }
    ranges.push_back(SliceRange{addr, addr + raw_bytes});
  };

  if (!d.krehm) {
    std::vector<SliceRange> nlps_ranges, rhs_ranges, cw_ranges;
    if (d.nonlinear) {
      if (d.fused_nl) {
        const int ghost_lo = (d.fapar && d.m_lo > 0) ? 1 : 0;
        const int ghost_hi = (d.fapar && (d.m_lo + d.nm < d.nm_glob)) ? 1 : 0;
        const std::size_t slabs_rows_g = element_count(d.nz, d.nl, d.nm + ghost_lo + ghost_hi);
        const std::size_t rows_g_n = element_count(naky, d.nx) * slabs_rows_g;
        const std::size_t mixed_g = element_count(naky, d.nx) * element_count(d.nz, d.nl, d.nm);
        const std::size_t mixed_j = element_count(naky, d.nx) * element_count(d.nz, nj);
        record_slice(nlps_ranges, nlps_slice.alloc<Float4>(rows_g_n), rows_g_n * sizeof(Float4));
        record_slice(nlps_ranges, nlps_slice.alloc<Float4>(mixed_j), mixed_j * sizeof(Float4));
        record_slice(nlps_ranges, nlps_slice.alloc<Float2>(mixed_g), mixed_g * sizeof(Float2));
        if (d.fapar) record_slice(nlps_ranges, nlps_slice.alloc<Float4>(mixed_j), mixed_j * sizeof(Float4));
        if (d.exb_shear && !d.ntft) {
          const std::size_t exb_n = element_count(d.nx, nyc);
          record_slice(nlps_ranges, nlps_slice.alloc<float>(exb_n), exb_n * sizeof(float));
        }
      } else {
        const std::size_t nj_sz = static_cast<std::size_t>(nj);
        record_slice(nlps_ranges, nlps_slice.alloc<Complex8>(S_fft * M), S_fft * M * sizeof(Complex8));
        record_slice(nlps_ranges, nlps_slice.alloc<Complex8>(S_fft * nj_sz), S_fft * nj_sz * sizeof(Complex8));
        record_slice(nlps_ranges, nlps_slice.alloc<float>(R * M), R * M * sizeof(float));
        record_slice(nlps_ranges, nlps_slice.alloc<float>(R * M), R * M * sizeof(float));
        record_slice(nlps_ranges, nlps_slice.alloc<float>(R * nj_sz), R * nj_sz * sizeof(float));
        record_slice(nlps_ranges, nlps_slice.alloc<float>(R * nj_sz), R * nj_sz * sizeof(float));
        if (d.fapar) {
          record_slice(nlps_ranges, nlps_slice.alloc<float>(R * nj_sz), R * nj_sz * sizeof(float));
          record_slice(nlps_ranges, nlps_slice.alloc<float>(R * nj_sz), R * nj_sz * sizeof(float));
        }
      }
      const std::size_t nj_sz = static_cast<std::size_t>(nj);
      record_slice(nlps_ranges, nlps_slice.alloc<Complex8>(S * nj_sz), S * nj_sz * sizeof(Complex8));
      if (d.fapar) record_slice(nlps_ranges, nlps_slice.alloc<Complex8>(S * nj_sz), S * nj_sz * sizeof(Complex8));
    }

    if (d.ntft) {
      for (std::size_t c = 0; c < ntft_classes.links.size(); ++c) {
        const std::size_t elems = element_count(ntft_classes.links[c], ntft_classes.chains[c], d.nl, d.nm);
        record_slice(rhs_ranges, rhs_slice.alloc<Complex8>(elems), elems * sizeof(Complex8));
      }
      if (tag == "salpha_ntft_m6") {
        const std::size_t single_slab_ntft = align_up_256(element_count(naky, nakx, d.nz) * M * sizeof(Complex8));
        check(ntft_classes.links.size() == 8, "salpha_ntft_m6 forms 8 NTFT ballooning classes");
        check(ntft_per_class_bytes == 26368ULL && ntft_per_class_bytes > single_slab_ntft,
              "salpha_ntft_m6 per-class 256B rounding reserves 26,368 B (> 25,344 B single-slab)");
      }
    } else {
      const int kz_ghost = d.kz_operator ? ((d.m_ghost > 0 || d.nm_glob == 1) ? 1 : 0) : 0;
      const int chain_moms = d.nl * (d.nm + 2 * kz_ghost);
      for (int c = 0; c < nClasses; ++c) {
        const std::size_t elems = element_count(d.nz, nLinks[c], nChains[c], chain_moms);
        record_slice(rhs_ranges, rhs_slice.alloc<Complex8>(elems), elems * sizeof(Complex8));
      }
    }
    if (d.collisions_cons) {
      record_slice(rhs_ranges, rhs_slice.alloc<Complex8>(S), S * sizeof(Complex8));
      record_slice(rhs_ranges, rhs_slice.alloc<Complex8>(S), S * sizeof(Complex8));
      record_slice(rhs_ranges, rhs_slice.alloc<Complex8>(S), S * sizeof(Complex8));
    }
    const std::size_t solver_elems = S * static_cast<std::size_t>(d.fbpar ? 3 : (d.fapar ? 2 : 1));
    if (d.use_nccl) {
      record_slice(rhs_ranges, rhs_slice.alloc<Complex8>(solver_elems), solver_elems * sizeof(Complex8));
      if (d.nprocs > 1) {
        record_slice(rhs_ranges, rhs_slice.alloc<Complex8>(solver_elems), solver_elems * sizeof(Complex8));
      }
    }
    if (d.boltz_elec) {
      record_slice(rhs_ranges, rhs_slice.alloc<Complex8>(solver_elems), solver_elems * sizeof(Complex8));
    }

    if (d.nonlinear) {
      record_slice(cw_ranges, cw_slice.alloc<Complex8>(S_fft), S_fft * sizeof(Complex8));
      record_slice(cw_ranges, cw_slice.alloc<float>(R), R * sizeof(float));
      if (d.fapar || d.fbpar) record_slice(cw_ranges, cw_slice.alloc<float>(R), R * sizeof(float));
    }
    const std::size_t ns_sz = static_cast<std::size_t>(d.ns);
    if (d.free_energy) record_slice(cw_ranges, cw_slice.alloc<float>(S * M * ns_sz), S * M * ns_sz * sizeof(float));
    record_slice(cw_ranges, cw_slice.alloc<float>(S * ns_sz), S * ns_sz * sizeof(float));
    if (d.moms) record_slice(cw_ranges, cw_slice.alloc<Complex8>(S * ns_sz), S * ns_sz * sizeof(Complex8));
  }

  check(nlps_slice.used() == nlps_slice.capacity(), tag + " Pass-2 nlps consumed exact Pass-1 bytes");
  check(rhs_slice.used() == rhs_slice.capacity(), tag + " Pass-2 rhs consumed exact Pass-1 bytes");
  check(cw_slice.used() == cw_slice.capacity(), tag + " Pass-2 cfl_write consumed exact Pass-1 bytes");
  nlps_slice.seal();
  rhs_slice.seal();
  cw_slice.seal();
}

}  // namespace

int main()
{
  // 1. 256-byte alignment & 64-bit byte helpers
  check(align_up_256(0) == 0, "align_up_256(0) == 0");
  check(align_up_256(1) == 256, "align_up_256(1) == 256");
  check(align_up_256(255) == 256, "align_up_256(255) == 256");
  check(align_up_256(256) == 256, "align_up_256(256) == 256");
  check(align_up_256(257) == 512, "align_up_256(257) == 512");
  const std::size_t big = (1ULL << 34) + 13ULL;
  check(align_up_256(big) == (1ULL << 34) + 256ULL, "64-bit align_up_256 beyond UINT32_MAX");
  const std::size_t max_aligned = std::numeric_limits<std::size_t>::max() - (kScratchAlign - 1);
  check(align_up_256(max_aligned) == max_aligned, "largest non-overflowing align_up_256");
  check(scratch_checked_bytes(0, sizeof(double)) == 0, "scratch_checked_bytes(0, 8) == 0");
  check(scratch_checked_bytes(33, sizeof(float)) == 256, "scratch_checked_bytes(33, 4) == 256");
  check(scratch_checked_bytes(65, sizeof(float)) == 512, "scratch_checked_bytes(65, 4) == 512");

  // 2. IEEE-754 quiet-NaN poison byte (0xff -> 0xffffffff float / 0xffffffffffffffff double) and env parser
  float qnan_f = 0.0f;
  double qnan_d = 0.0;
  std::memset(&qnan_f, kScratchPoisonByte, sizeof(qnan_f));
  std::memset(&qnan_d, kScratchPoisonByte, sizeof(qnan_d));
  std::uint32_t f_bits = 0;
  std::uint64_t d_bits = 0;
  std::memcpy(&f_bits, &qnan_f, sizeof(f_bits));
  std::memcpy(&d_bits, &qnan_d, sizeof(d_bits));
  check(f_bits == 0xffffffffU && std::isnan(qnan_f), "0xff float poison is 0xffffffff quiet NaN");
  check((f_bits & (1U << 22)) != 0U, "0xffffffff float has quiet-NaN bit 22 set");
  check(d_bits == 0xffffffffffffffffULL && std::isnan(qnan_d), "0xff double poison is 0xffffffffffffffff quiet NaN");
  check((d_bits & (1ULL << 51)) != 0ULL, "0xffffffffffffffff double has quiet-NaN bit 51 set");
  check(std::isnan(0.0f * qnan_f), "0.0f * poisoned float propagates NaN");

  check(!scratch_arena_poison_requested(nullptr), "GX_ARENA_POISON unset -> false");
  check(!scratch_arena_poison_requested(""), "GX_ARENA_POISON empty -> false");
  check(!scratch_arena_poison_requested("0"), "GX_ARENA_POISON=0 -> false");
  check(!scratch_arena_poison_requested("false"), "GX_ARENA_POISON=false -> false");
  check(!scratch_arena_poison_requested("FALSE"), "GX_ARENA_POISON=FALSE -> false");
  check(!scratch_arena_poison_requested("off"), "GX_ARENA_POISON=off -> false");
  check(!scratch_arena_poison_requested("Off"), "GX_ARENA_POISON=Off -> false");
  check(!scratch_arena_poison_requested("no"), "GX_ARENA_POISON=no -> false");
  check(!scratch_arena_poison_requested("NO"), "GX_ARENA_POISON=NO -> false");
  check(scratch_arena_poison_requested("1"), "GX_ARENA_POISON=1 -> true");
  check(scratch_arena_poison_requested("true"), "GX_ARENA_POISON=true -> true");
  check(scratch_arena_poison_requested("TRUE"), "GX_ARENA_POISON=TRUE -> true");
  check(scratch_arena_poison_requested("on"), "GX_ARENA_POISON=on -> true");
  check(scratch_arena_poison_requested("On"), "GX_ARENA_POISON=On -> true");
  check(scratch_arena_poison_requested("yes"), "GX_ARENA_POISON=yes -> true");
  check(scratch_arena_poison_requested("YES"), "GX_ARENA_POISON=YES -> true");
  check(aborts_in_child([] { (void)scratch_arena_poison_requested("00"); }),
        "GX_ARENA_POISON=00 aborts on invalid value");
  check(aborts_in_child([] { (void)scratch_arena_poison_requested("bogus"); }),
        "GX_ARENA_POISON=bogus aborts on invalid value");

  // 3. Real heap-backed PhaseCursor write/read isolation and zero-count behavior
  alignas(kScratchAlign) unsigned char backing[1024]{};
  {
    PhaseCursor sizer;
    check(sizer.used() == 0 && sizer.capacity() == 0, "default PhaseCursor starts with 0 used and 0 capacity");
    sizer.reserve<float>(1);     // 256 B
    sizer.reserve<double>(0);    // 0 B
    sizer.reserve<Complex8>(33); // 264 -> 512 B
    check(sizer.used() == 768, "PhaseCursor cumulative aligned sizing == 768");

    PhaseCursor slicer(backing, sizer.used());
    check(slicer.used() == 0 && slicer.capacity() == 768, "PhaseCursor slicing initial state");
    float* a = slicer.alloc<float>(1);
    double* empty = slicer.alloc<double>(0);
    Complex8* b = slicer.alloc<Complex8>(33);
    slicer.seal();
    check(empty == nullptr, "alloc<double>(0) returns nullptr without advancing offset");
    check(reinterpret_cast<unsigned char*>(a) == backing, "first slice starts at offset 0");
    check(reinterpret_cast<unsigned char*>(b) == backing + 256, "second slice starts at aligned offset 256");
    check(slicer.used() == 768, "slicer consumed all 768 reserved bytes");
    a[0] = 3.25f;
    for (int i = 0; i < 33; ++i) b[i] = Complex8{static_cast<float>(i), -static_cast<float>(i)};
    check(a[0] == 3.25f && b[32].x == 32.0f && b[32].y == -32.0f, "slices do not alias under ASan/UBSan");
  }

  // 4. Death tests on all PhaseCursor / helper integrity boundaries
  check(aborts_in_child([] { (void)align_up_256(std::numeric_limits<std::size_t>::max()); }),
        "align_up_256(SIZE_MAX) aborts on overflow");
  check(aborts_in_child([] {
          (void)scratch_checked_bytes(std::numeric_limits<std::size_t>::max() / sizeof(Complex8) + 1, sizeof(Complex8));
        }),
        "scratch_checked_bytes aborts on count * sizeof(T) overflow");
  check(aborts_in_child([] {
          PhaseCursor c;
          c.reserve<unsigned char>(std::numeric_limits<std::size_t>::max() - 511);
          c.reserve<unsigned char>(512);
        }),
        "PhaseCursor::reserve aborts on cumulative offset overflow");
  check(aborts_in_child([] { PhaseCursor c(nullptr, 256); (void)c; }),
        "PhaseCursor(nullptr, >0) aborts");
  check(aborts_in_child([&] { PhaseCursor c(backing + 16, 256); (void)c; }),
        "PhaseCursor with non-256B-aligned base aborts");
  check(aborts_in_child([] {
          PhaseCursor c;
          (void)c.alloc<float>(1);
        }),
        "PhaseCursor::alloc in sizing mode aborts");
  check(aborts_in_child([&] {
          PhaseCursor c(backing, 256);
          c.reserve<float>(1);
        }),
        "PhaseCursor::reserve in slicing mode aborts");
  check(aborts_in_child([&] {
          PhaseCursor c(backing, 256);
          (void)c.alloc<float>(64);
          (void)c.alloc<float>(1);
        }),
        "PhaseCursor::alloc past reserved capacity aborts");
  check(aborts_in_child([] {
          PhaseCursor c;
          c.seal();
        }),
        "PhaseCursor::seal in sizing mode aborts");
  check(aborts_in_child([&] {
          PhaseCursor c(backing, 512);
          (void)c.alloc<float>(1);
          c.seal();
        }),
        "PhaseCursor::seal() aborts on Pass-2 under-consumption");
  check(aborts_in_child([&] {
          PhaseCursor c(backing, 512);
          (void)c.alloc<float>(1);
          c.seal(1);
        }),
        "PhaseCursor::seal(phase_index) aborts on Pass-2 under-consumption");
  check(aborts_in_child([&] {
          PhaseCursor c(backing, 256);
          (void)c.alloc<float>(1);
          c.seal();
          c.seal();
        }),
        "PhaseCursor::seal called twice aborts");
  check(aborts_in_child([&] {
          PhaseCursor c(backing, 512);
          (void)c.alloc<float>(64);
          (void)c.alloc<float>(64);
          c.seal();
          (void)c.alloc<float>(0);
        }),
        "PhaseCursor::alloc after seal aborts");

  // 5. Exact post-M1 byte & offset parity against ab/M1/m1_inventory.py across all 5 timing decks + 10 edge cases
  const DeckSpec decks[] = {
      // Generated directly from ab/M1/m1_inventory.py (5 timing decks + 10 edge cases):
      {"cyc", 192, 64, 24, 8, 8, 0, 0, 4, 1, 1, 5, 28.2f, 0.8f, true, true, false, true, false, false, true, false, true, false, true, false, true, 88649216ULL, 18239488ULL, 11784192ULL, 88649216ULL},
      {"w7x", 96, 96, 48, 16, 16, 0, 0, 4, 2, 1, -1, 21.0f, 0.8f, true, true, false, true, true, true, false, true, true, false, true, false, true, 257826816ULL, 54190080ULL, 57212928ULL, 257826816ULL},
      {"lin_ke", 1, 22, 96, 48, 48, 0, 0, 16, 2, 1, 15, 20.0f, 0.8f, false, false, false, true, true, true, false, false, true, false, true, false, true, 0ULL, 4737024ULL, 4737024ULL, 4737024ULL},
      {"lin_kbm", 1, 16, 96, 48, 48, 0, 0, 16, 2, 1, 15, 20.0f, 0.8f, false, false, false, true, true, false, false, false, true, false, true, false, true, 0ULL, 3548160ULL, 3552768ULL, 3552768ULL},
      {"lin_ma", 1, 46, 96, 48, 48, 0, 0, 16, 1, 1, 15, 20.0f, 0.8f, false, false, false, true, false, false, true, false, true, false, true, false, true, 0ULL, 9461760ULL, 4737024ULL, 9461760ULL},
      {"cyc_ntft", 192, 64, 24, 8, 8, 0, 0, 4, 1, 1, 5, 28.2f, 0.8f, true, true, false, true, false, false, true, false, true, false, false, true, true, 88649216ULL, 18239488ULL, 11784192ULL, 88649216ULL},
      {"salpha_ntft_m6", 16, 16, 8, 3, 3, 0, 0, 2, 1, 1, 5, 10.0f, 0.8f, false, false, false, true, false, false, true, false, false, false, false, true, true, 0ULL, 35072ULL, 15104ULL, 35072ULL},
      {"cyc_exb", 192, 64, 24, 8, 8, 0, 0, 4, 1, 1, 5, 28.2f, 0.8f, true, true, false, true, false, false, true, false, true, true, true, false, true, 88674560ULL, 18239488ULL, 11784192ULL, 88674560ULL},
      {"w7x_fallback_nofused", 96, 96, 48, 16, 16, 0, 0, 4, 2, 1, -1, 21.0f, 0.8f, true, false, false, true, true, true, false, true, true, false, true, false, true, 394260480ULL, 54190080ULL, 57212928ULL, 394260480ULL},
      {"w7x_e1_2rank_r0", 96, 96, 48, 16, 8, 0, 2, 4, 2, 2, -1, 21.0f, 0.8f, true, true, false, true, true, true, false, true, true, false, true, false, true, 154017792ULL, 37933056ULL, 32440320ULL, 154017792ULL},
      {"w7x_e1_2rank_r1", 96, 96, 48, 16, 8, 8, 2, 4, 2, 2, -1, 21.0f, 0.8f, true, true, false, true, true, true, false, true, true, false, true, false, true, 154017792ULL, 37933056ULL, 32440320ULL, 154017792ULL},
      {"w7x_no_nccl_pinned", 96, 96, 48, 16, 16, 0, 0, 4, 2, 2, -1, 21.0f, 0.8f, true, true, false, false, true, true, false, true, true, false, true, false, true, 257826816ULL, 51867648ULL, 57212928ULL, 257826816ULL},
      {"lin_kbm_coll", 1, 16, 96, 48, 48, 0, 0, 16, 2, 1, 15, 20.0f, 0.8f, false, false, false, true, true, false, false, true, true, false, true, false, true, 0ULL, 3561984ULL, 3552768ULL, 3561984ULL},
      {"lin_ke_no_free_energy", 1, 22, 96, 48, 48, 0, 0, 16, 2, 1, 15, 20.0f, 0.8f, false, false, false, true, true, true, false, false, true, false, true, false, false, 0ULL, 4737024ULL, 18432ULL, 4737024ULL},
      {"cyc_krehm", 192, 64, 24, 8, 8, 0, 0, 4, 1, 1, 5, 28.2f, 0.8f, true, true, true, true, false, false, true, false, true, false, true, false, true, 0ULL, 0ULL, 0ULL, 0ULL},
  };

  for (const DeckSpec& d : decks) {
    run_two_pass_deck_check(d);
  }

  if (g_failures > 0) {
    std::cout << g_failures << " of " << g_checks << " checks FAILED\n";
    return 1;
  }
  std::cout << "All " << g_checks << " ScratchArena CPU checks passed.\n";
  return 0;
}
