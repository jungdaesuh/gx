// rhs_linear (perf item B5): its launch shape, the elements a thread has in flight (rhs_linear_elements_in_flight)
// and its register cap decide which thread computes an element and when that element's loads issue, never the
// element's arithmetic. Reproducible random inputs exercise every term of the kernel: an electron species with e-i
// collisions against a kinetic main ion, A_par and B_par != 0, the PVG drive on, b = kperp2 rho2 in [0, 30] with
// every 37th column in [150, 400] (Jflr's scaled range). Cases: the grids of the five timing decks (lin_ke, lin_kbm,
// lin_ma: nx 1, ny 22 / 16 / 46, nz 96, nl 16, nm 48; cyc: 192 x 64 x 24, nl 4, nm 8; w7x: 96 x 96 x 48, nl 4,
// nm 16), a tail (78 columns, nl 11, nm 13: no block size, Laguerre or Hermite stride divides them) and Hermite
// ghosts (m_lo 2, m_ghost 2, nm 8 of 16). The reference shape is (r, min(nl, 8), 1) with r the widest of 8 .. 1
// columns whose tile fits this GPU's shared memory per block; a case where none fits is skipped with a message.
//   MatchesReference: per case, libgx's rhs_linear in the shape choose_rhs_linear_shape picks on this GPU and in the
//     reference shape must equal, word for word, the reference kernel rhs_linear_8d3f196b (8d3f196b's rhs_linear
//     text compiled under its own name into this binary: rhs_linear_reference_8d3f196b.cu) in the reference shape,
//     on any GPU. The kernel must have written more than a quarter of rhs.
//   ShapesAgree: per case, libgx's rhs_linear in i_share 4 and 32 x Laguerre threads 1, 3, min(nl, 8), 16 x Hermite
//     threads 1, 2, 3, 4, 8, 16 (those within 256 threads and the shared memory) must equal its reference shape's rhs.
//   MatchesBase: per case, the FNV-1a digest of rhs in the shape (8, min(nl, 8), 1) must equal the digest of series
//     base 8d3f196b's libgx rhs_linear, recorded on an A100 (sm_80; GX's flags, nvcc 12.9). The digests depend on the
//     compiler's FMA contraction, so they are known for sm_80 only; on another architecture the test is skipped.
// Needs a GPU. Build it with make test_rhs_linear_bits and run it on a GPU machine (CI builds it, does not run it).
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>
#include "gtest/gtest.h"
#include "device_funcs.h"
#include "compact_modes.h"
#include "species.h"
#include "rhs_linear_shape.h"
#include "rhs_linear_reference_8d3f196b.h"

#define ASSERT_CUDA(call) ASSERT_EQ((call), cudaSuccess) << #call

namespace {

struct Case { const char* name; int nx, ny, nz, nl, nm, m_lo, m_ghost, nm_glob; };
const Case kCases[] = {
  {"lin_ke", 1, 22, 96, 16, 48, 0, 0, 48},  {"lin_kbm", 1, 16, 96, 16, 48, 0, 0, 48},
  {"lin_ma", 1, 46, 96, 16, 48, 0, 0, 48},  {"cyc", 192, 64, 24, 4, 8, 0, 0, 8},
  {"w7x", 96, 96, 48, 4, 16, 0, 0, 16},     {"tail", 1, 10, 13, 11, 13, 0, 0, 13},
  {"ghost2", 1, 10, 24, 16, 8, 2, 2, 16}};
constexpr int kCount = sizeof(kCases)/sizeof(kCases[0]);

// FNV-1a 64 of the canonical shape's rhs at series base 8d3f196b, sm_80 (A100), in kCases order (recorded by this test
// built against the base's libgx.a, Perlmutter job 61162118; gx-notes ab/B5/probe/a100_job1/test_base.txt)
const uint64_t kBaseDigestSm80[kCount] = {0x62080f57877eebefull, 0x1ca87972bb701471ull, 0xba9a21b96bd6d84full,
                                          0x216571953ddeb44eull, 0xa9813e43f1ee6ac0ull, 0xcfe5d49c3324789dull,
                                          0xafaf4aa01dba5f7aull};

constexpr float kRhoc = 0.5f, kRBzeta = 3.1f, kQsf = 1.4f, kGpvg = 0.07f;

int nyc_of(const Case& c) { return c.ny/2 + 1; }
size_t nr_of(const Case& c) { return static_cast<size_t>(c.nx)*nyc_of(c)*c.nz; }
size_t nr_compact_of(const Case& c) { return compact_slab_elements(c.nx, c.ny, c.nz); }

// Uniform floats in [-0.5, 0.5) (32-bit LCG), one generator per case
struct Rng {
  uint32_t state;
  float operator()() { state = state*1664525u + 1013904223u; return static_cast<float>(state >> 8)/16777216.f - 0.5f; }
};

struct Inputs {
  std::vector<float2> g, phi, apar, bpar, upar, uperp, tbar, rhs0; // g: nm + 2 m_ghost planes, ghosts first
  std::vector<float> kperp2, cv, gb, bmag, bgrad, ky;
  specie sp, sp_i;
};

Inputs make_inputs(const Case& c)
{
  const size_t nr = nr_of(c);
  Rng rnd{12345u + 7u*c.nl + 131u*c.nm + 977u*c.m_lo + 7919u*c.nz + 104729u*c.ny};
  Inputs in;
  in.g.resize(nr*c.nl*(c.nm + 2*c.m_ghost));
  in.rhs0.resize(nr*c.nl*c.nm);
  for (auto* v : {&in.phi, &in.apar, &in.bpar, &in.upar, &in.uperp, &in.tbar}) v->resize(nr);
  for (auto* v : {&in.kperp2, &in.cv, &in.gb}) v->resize(nr);
  in.bmag.resize(c.nz); in.bgrad.resize(c.nz); in.ky.resize(nyc_of(c));
  for (auto& v : in.g) v = make_float2(rnd(), rnd());
  for (size_t i = 0; i < nr; i++) {
    in.phi[i] = make_float2(rnd(), rnd()); in.apar[i] = make_float2(rnd(), rnd()); in.bpar[i] = make_float2(rnd(), rnd());
    in.upar[i] = make_float2(rnd(), rnd()); in.uperp[i] = make_float2(rnd(), rnd()); in.tbar[i] = make_float2(rnd(), rnd());
    in.kperp2[i] = (i % 37 == 5) ? 150.f + 250.f*(rnd() + 0.5f) : 30.f*(rnd() + 0.5f);
    in.cv[i] = rnd(); in.gb[i] = rnd();
  }
  for (int z = 0; z < c.nz; z++) { in.bmag[z] = 1.f + 0.3f*rnd(); in.bgrad[z] = 0.2f*rnd(); }
  for (int y = 0; y < nyc_of(c); y++) in.ky[y] = 0.1f*y;
  for (auto& v : in.rhs0) v = make_float2(rnd(), rnd());
  std::memset(&in.sp, 0, sizeof in.sp);
  specie& sp = in.sp;
  sp.z = -1.f; sp.mass = 2.7e-4f; sp.dens = 1.f; sp.temp = 1.f; sp.tprim = 2.3f; sp.fprim = 0.8f; sp.nu_ss = 0.05f;
  sp.rho2 = 1.f; sp.tz = -1.f; sp.zt = -1.f; sp.vt = 42.f; sp.nz = -1.f; sp.jparfac = 0.3f; sp.jperpfac = 0.1f;
  sp.type = 1;
  in.sp_i = sp; in.sp_i.z = 1.f; in.sp_i.vt = 0.7f; in.sp_i.nz = 1.f; in.sp_i.jparfac = 0.02f; in.sp_i.type = 0;
  return in;
}

template <class T> T* to_device(const std::vector<T>& h)
{
  T* d = nullptr;
  if (cudaMalloc(&d, h.size()*sizeof(T)) != cudaSuccess) return nullptr;
  if (cudaMemcpy(d, h.data(), h.size()*sizeof(T), cudaMemcpyHostToDevice) != cudaSuccess) return nullptr;
  return d;
}

// The kernel a launch runs: libgx's rhs_linear, libgx's 64-reg rhs_linear_occ4, or the reference rhs_linear_8d3f196b
enum class Kernel { libgx, libgx_occ4, reference };

template <class T> std::vector<T> pack_compact_slabs(const Case& c, const std::vector<T>& padded, int nslabs)
{
  const int nyc = nyc_of(c), nakx = evolved_kx_count(c.nx), naky = evolved_ky_count(c.ny);
  const size_t nr_pad = nr_of(c), nr_comp = nr_compact_of(c);
  std::vector<T> comp(nr_comp*static_cast<size_t>(nslabs));
  for (int s = 0; s < nslabs; s++) {
    for (int iz = 0; iz < c.nz; iz++) {
      for (int iakx = 0; iakx < nakx; iakx++) {
        const int ix = compact_kx_to_fft_kx(iakx, c.nx, nakx);
        for (int iy = 0; iy < naky; iy++) {
          comp[iy + static_cast<size_t>(naky)*(iakx + static_cast<size_t>(nakx)*(iz + static_cast<size_t>(c.nz)*s))] =
            padded[iy + static_cast<size_t>(nyc)*(ix + static_cast<size_t>(c.nx)*iz) + static_cast<size_t>(s)*nr_pad];
        }
      }
    }
  }
  return comp;
}

void unpack_compact_slabs(const Case& c, const std::vector<float2>& comp, int nslabs, std::vector<float2>& padded)
{
  const int nyc = nyc_of(c), nakx = evolved_kx_count(c.nx), naky = evolved_ky_count(c.ny);
  const size_t nr_pad = nr_of(c);
  for (int s = 0; s < nslabs; s++) {
    for (int iz = 0; iz < c.nz; iz++) {
      for (int iakx = 0; iakx < nakx; iakx++) {
        const int ix = compact_kx_to_fft_kx(iakx, c.nx, nakx);
        for (int iy = 0; iy < naky; iy++) {
          padded[iy + static_cast<size_t>(nyc)*(ix + static_cast<size_t>(c.nx)*iz) + static_cast<size_t>(s)*nr_pad] =
            comp[iy + static_cast<size_t>(naky)*(iakx + static_cast<size_t>(nakx)*(iz + static_cast<size_t>(c.nz)*s))];
        }
      }
    }
  }
}

// rhs of one case after one launch of `kernel` in block (i_share, by, bz); a CUDA failure is fatal (the caller checks
// HasFatalFailure)
void run_shape(const Case& c, const Inputs& in, Kernel kernel, int i_share, int by, int bz, std::vector<float2>& out)
{
  setdev_constants(c.nx, c.ny, nyc_of(c), c.nz, 1, c.nm, c.nl, 1, 1, 0, 1, c.m_lo, c.m_lo + c.nm, c.m_ghost, c.nm_glob);
  ASSERT_CUDA(cudaGetLastError());
  if (kernel == Kernel::libgx || kernel == Kernel::libgx_occ4) {
    const int g_slabs = c.nl*(c.nm + 2*c.m_ghost), rhs_slabs = c.nl*c.nm;
    const size_t nr_comp = nr_compact_of(c);
    const std::vector<float2> g_c = pack_compact_slabs(c, in.g, g_slabs);
    const std::vector<float2> phi_c = pack_compact_slabs(c, in.phi, 1), apar_c = pack_compact_slabs(c, in.apar, 1),
                              bpar_c = pack_compact_slabs(c, in.bpar, 1), upar_c = pack_compact_slabs(c, in.upar, 1),
                              uperp_c = pack_compact_slabs(c, in.uperp, 1), tbar_c = pack_compact_slabs(c, in.tbar, 1),
                              rhs0_c = pack_compact_slabs(c, in.rhs0, rhs_slabs);
    const std::vector<float> kperp2_c = pack_compact_slabs(c, in.kperp2, 1), cv_c = pack_compact_slabs(c, in.cv, 1),
                             gb_c = pack_compact_slabs(c, in.gb, 1);
    float2 *g = to_device(g_c), *phi = to_device(phi_c), *apar = to_device(apar_c), *bpar = to_device(bpar_c),
           *upar = to_device(upar_c), *uperp = to_device(uperp_c), *tbar = to_device(tbar_c), *rhs = to_device(rhs0_c);
    float *kperp2 = to_device(kperp2_c), *cv = to_device(cv_c), *gb = to_device(gb_c), *bmag = to_device(in.bmag),
          *bgrad = to_device(in.bgrad), *ky = to_device(in.ky);
    void* const all[] = {g, phi, apar, bpar, upar, uperp, tbar, rhs, kperp2, cv, gb, bmag, bgrad, ky};
    for (void* d : all) ASSERT_NE(d, nullptr) << "device allocation or copy of case " << c.name;
    const RhsLinearProblem p = {static_cast<int>(nr_comp), c.nl, c.nm, c.m_ghost};
    const size_t smem = static_cast<size_t>(i_share)*rhs_linear_column_bytes(p);
    const dim3 grid(1 + (static_cast<int>(nr_comp) - 1)/i_share), block(i_share, by, bz);
    const float2* g0 = g + static_cast<size_t>(c.m_ghost)*c.nl*nr_comp;
    if (kernel == Kernel::libgx_occ4) {
      ASSERT_CUDA(cudaFuncSetAttribute(reinterpret_cast<const void*>(rhs_linear_occ4),
                                       cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem)));
      rhs_linear_occ4<<<grid, block, smem>>>(g0, phi, apar, bpar, upar, uperp, tbar, kperp2, cv, gb, bmag, bgrad, ky,
                                             in.sp, in.sp_i, true, rhs, true, kRhoc, kGpvg, kRBzeta, kQsf);
    } else {
      ASSERT_CUDA(cudaFuncSetAttribute(reinterpret_cast<const void*>(rhs_linear),
                                       cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem)));
      rhs_linear<<<grid, block, smem>>>(g0, phi, apar, bpar, upar, uperp, tbar, kperp2, cv, gb, bmag, bgrad, ky, in.sp,
                                        in.sp_i, true, rhs, true, kRhoc, kGpvg, kRBzeta, kQsf);
    }
    ASSERT_CUDA(cudaGetLastError());
    ASSERT_CUDA(cudaDeviceSynchronize());
    std::vector<float2> rhs_c(rhs0_c.size());
    ASSERT_CUDA(cudaMemcpy(rhs_c.data(), rhs, rhs_c.size()*sizeof(float2), cudaMemcpyDeviceToHost));
    for (void* d : all) ASSERT_CUDA(cudaFree(d));
    out = in.rhs0;
    unpack_compact_slabs(c, rhs_c, rhs_slabs, out);
    return;
  }
  float2 *g = to_device(in.g), *phi = to_device(in.phi), *apar = to_device(in.apar), *bpar = to_device(in.bpar),
         *upar = to_device(in.upar), *uperp = to_device(in.uperp), *tbar = to_device(in.tbar), *rhs = to_device(in.rhs0);
  float *kperp2 = to_device(in.kperp2), *cv = to_device(in.cv), *gb = to_device(in.gb), *bmag = to_device(in.bmag),
        *bgrad = to_device(in.bgrad), *ky = to_device(in.ky);
  void* const all[] = {g, phi, apar, bpar, upar, uperp, tbar, rhs, kperp2, cv, gb, bmag, bgrad, ky};
  for (void* d : all) ASSERT_NE(d, nullptr) << "device allocation or copy of case " << c.name;
  const RhsLinearProblem p = {static_cast<int>(nr_of(c)), c.nl, c.nm, c.m_ghost};
  const size_t smem = static_cast<size_t>(i_share)*rhs_linear_column_bytes(p);
  const dim3 grid(1 + (static_cast<int>(nr_of(c)) - 1)/i_share), block(i_share, by, bz);
  const float2* g0 = g + static_cast<size_t>(c.m_ghost)*c.nl*nr_of(c);
  ASSERT_CUDA(launch_rhs_linear_8d3f196b(grid, block, smem, g0, phi, apar, bpar, upar, uperp, tbar, kperp2, cv, gb,
                                         bmag, bgrad, ky, in.sp, in.sp_i, true, rhs, true, kRhoc, kGpvg, kRBzeta, kQsf));
  ASSERT_CUDA(cudaDeviceSynchronize());
  out.resize(in.rhs0.size());
  ASSERT_CUDA(cudaMemcpy(out.data(), rhs, out.size()*sizeof(float2), cudaMemcpyDeviceToHost));
  for (void* d : all) ASSERT_CUDA(cudaFree(d));
}

uint64_t fnv1a(const std::vector<float2>& v)
{
  uint64_t h = 1469598103934665603ull;
  const unsigned char* p = reinterpret_cast<const unsigned char*>(v.data());
  for (size_t i = 0; i < v.size()*sizeof(float2); i++) { h ^= p[i]; h *= 1099511628211ull; }
  return h;
}

// Mismatching elements of a against b, and the first one as text
long mismatches(const std::vector<float2>& a, const std::vector<float2>& b, std::string& first)
{
  long n = 0;
  for (size_t i = 0; i < a.size(); i++) {
    if (std::memcmp(&a[i], &b[i], sizeof(float2)) == 0) continue;
    if (n++ == 0) {
      char s[160];
      std::snprintf(s, sizeof s, "element %zu: (%a, %a) vs (%a, %a)", i, a[i].x, a[i].y, b[i].x, b[i].y);
      first = s;
    }
  }
  return n;
}

RhsLinearLimits device_limits(const void* fn = reinterpret_cast<const void*>(rhs_linear))
{
  int dev = 0;
  cudaDeviceProp prop;
  cudaFuncAttributes attr;
  cudaGetDevice(&dev);
  cudaGetDeviceProperties(&prop, dev);
  cudaFuncGetAttributes(&attr, fn);
  return {prop.multiProcessorCount, prop.warpSize, prop.maxThreadsPerMultiProcessor, prop.maxBlocksPerMultiProcessor,
          prop.regsPerMultiprocessor, prop.sharedMemPerMultiprocessor, prop.sharedMemPerBlockOptin,
          prop.reservedSharedMemPerBlock, attr.numRegs, attr.maxThreadsPerBlock};
}

// Columns per block of the reference shape: the widest of 8 .. 1 whose tile fits a block's shared memory; 0: none
int reference_row(const RhsLinearLimits& lim, const RhsLinearProblem& p)
{
  for (int i_share = 8; i_share > 0; i_share--)
    if (static_cast<size_t>(i_share)*rhs_linear_column_bytes(p) <= lim.shared_per_block) return i_share;
  return 0;
}

TEST(RhsLinearBits, MatchesReference)
{
  const RhsLinearLimits lim = device_limits();
  int run = 0;
  for (const Case& c : kCases) {
    const RhsLinearProblem p = {static_cast<int>(nr_of(c)), c.nl, c.nm, c.m_ghost};
    const int r = reference_row(lim, p), by = std::min(c.nl, 8);
    if (r == 0) {
      std::printf("[ SKIPPED  ] %s: one column's tile (%zu B) exceeds this GPU's %zu B of shared memory per block\n",
                  c.name, rhs_linear_column_bytes(p), lim.shared_per_block);
      continue;
    }
    const Inputs in = make_inputs(c);
    std::vector<float2> ref, out;
    run_shape(c, in, Kernel::reference, r, by, 1, ref);
    if (HasFatalFailure()) return;
    std::string first;
    EXPECT_GT(mismatches(ref, in.rhs0, first), static_cast<long>(ref.size()/4)) << c.name << ": rhs_linear_8d3f196b changed at most a quarter of rhs";
    const RhsLinearProblem p_compact = {static_cast<int>(nr_compact_of(c)), c.nl, c.nm, c.m_ghost};
    const RhsLinearLimits lim_occ4 = device_limits(reinterpret_cast<const void*>(rhs_linear_occ4));
    const RhsLinearShape chosen = choose_rhs_linear_shape(lim, p_compact, 0);
    const RhsLinearShape chosen_occ4 = choose_rhs_linear_shape(lim_occ4, p_compact, 0);
    ASSERT_GT(chosen.i_share, 0) << c.name << ": a shape fits";
    ASSERT_GT(chosen_occ4.i_share, 0) << c.name << ": an occ4 shape fits";
    const int shapes[2][3] = {{chosen.i_share, chosen.block_y, chosen.block_z}, {r, by, 1}};
    for (int k = 0; k < 2; k++) {
      run_shape(c, in, Kernel::libgx, shapes[k][0], shapes[k][1], shapes[k][2], out);
      if (HasFatalFailure()) return;
      EXPECT_EQ(mismatches(out, ref, first), 0) << c.name << ": rhs_linear in (" << shapes[k][0] << ", " << shapes[k][1]
        << ", " << shapes[k][2] << ")" << (k == 0 ? " [chosen]" : "") << " differs from rhs_linear_8d3f196b in (" << r
        << ", " << by << ", 1), first at " << first;
    }
    const int shapes_occ4[2][3] = {{chosen_occ4.i_share, chosen_occ4.block_y, chosen_occ4.block_z}, {r, by, 1}};
    for (int k = 0; k < 2; k++) {
      run_shape(c, in, Kernel::libgx_occ4, shapes_occ4[k][0], shapes_occ4[k][1], shapes_occ4[k][2], out);
      if (HasFatalFailure()) return;
      EXPECT_EQ(mismatches(out, ref, first), 0) << c.name << ": rhs_linear_occ4 in (" << shapes_occ4[k][0] << ", "
        << shapes_occ4[k][1] << ", " << shapes_occ4[k][2] << ")" << (k == 0 ? " [chosen]" : "")
        << " differs from rhs_linear_8d3f196b in (" << r << ", " << by << ", 1), first at " << first;
    }
    run++;
  }
  if (run == 0) GTEST_SKIP() << "no case's reference shape fits this GPU's shared memory per block";
}

TEST(RhsLinearBits, ShapesAgree)
{
  const RhsLinearLimits lim = device_limits();
  for (const Case& c : kCases) {
    const RhsLinearProblem p = {static_cast<int>(nr_of(c)), c.nl, c.nm, c.m_ghost};
    const int r = reference_row(lim, p);
    if (r == 0) {
      std::printf("[ SKIPPED  ] %s: one column's tile does not fit a block's shared memory\n", c.name);
      continue;
    }
    const Inputs in = make_inputs(c);
    std::vector<float2> ref, out;
    run_shape(c, in, Kernel::libgx, r, std::min(c.nl, 8), 1, ref);
    if (HasFatalFailure()) return;
    std::string first;
    for (const int i_share : {4, 32}) for (const int by : {1, 3, std::min(c.nl, 8), 16})
    for (const int bz : {1, 2, 3, 4, 8, 16}) {
      if (i_share*by*bz > lim.kernel_max_threads_per_block
          || static_cast<size_t>(i_share)*rhs_linear_column_bytes(p) > lim.shared_per_block) continue;
      run_shape(c, in, Kernel::libgx, i_share, by, bz, out);
      if (HasFatalFailure()) return;
      EXPECT_EQ(mismatches(out, ref, first), 0) << c.name << ": shape (" << i_share << ", " << by << ", " << bz
        << ") differs from (" << r << ", " << std::min(c.nl, 8) << ", 1), first at " << first;
    }
  }
}

TEST(RhsLinearBits, MatchesBase)
{
  int dev = 0, major = 0, minor = 0;
  ASSERT_CUDA(cudaGetDevice(&dev));
  ASSERT_CUDA(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev));
  ASSERT_CUDA(cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev));
  if (major != 8 || minor != 0) GTEST_SKIP() << "base digests are recorded for sm_80 only, this GPU is sm_" << major << minor;
  for (int k = 0; k < kCount; k++) {
    const Case& c = kCases[k];
    const Inputs in = make_inputs(c);
    std::vector<float2> out;
    run_shape(c, in, Kernel::libgx, 8, std::min(c.nl, 8), 1, out);
    if (HasFatalFailure()) return;
    char got[24];
    std::snprintf(got, sizeof got, "0x%016llxull", static_cast<unsigned long long>(fnv1a(out)));
    std::printf("%s digest %s\n", c.name, got);
    EXPECT_EQ(fnv1a(out), kBaseDigestSm80[k]) << c.name << ": rhs differs from series base 8d3f196b's (digest " << got << ")";
    run_shape(c, in, Kernel::libgx_occ4, 8, std::min(c.nl, 8), 1, out);
    if (HasFatalFailure()) return;
    EXPECT_EQ(fnv1a(out), kBaseDigestSm80[k]) << c.name << ": rhs_linear_occ4 differs from series base 8d3f196b's";
  }
}

}  // namespace
