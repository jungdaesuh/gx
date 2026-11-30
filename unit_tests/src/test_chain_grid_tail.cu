// chain_grid_tail (B3) against the base's three passes, bitwise. Linear_GK::rhs ended a species' terms with abs_dz's
// scatter (linkedAccumulateBackAll; NTFT: linkedAccumulateBackNTFT per class), hyperdiff and the end damping
// (dampEnds_linked; NTFT: dampEnds_linkedNTFT per class), each a pass over GRhs in memory; B3 does the three in one pass
// on a register through the chain grid view (ChainGrid). This test runs both on the same seeded input and requires
// every word of GRhs equal (uint32 compare, every element, masked ones included):
//   base:  the library's linkedAccumulateBackAll / linkedAccumulateBackNTFT (per class) and hyperdiff, in that order,
//          then the end damping as ref_damp_linked / ref_damp_ntft below: dampEnds_linked's and dampEnds_linkedNTFT's
//          statements (removed from the library by B3) with the base's floating-point operations spelt out as the
//          sm_80 SASS of those kernels has them (ab/B3/checks/sass/fp_summary.txt): the profile's FFMA of
//          (float) nz nLinks - idzp, 1 + x^4 as FFMA(x, x^3, 1), 2 x x as x (x + x), the division by 1 + x^4 as
//          FFMA(-2x^2, rcp, 1); H's field parts as FFMAs, nu amp as one FMUL and the update as FFMA(-nu amp, H, v).
//          Calls of Jflr and JflrB from this file run the library's out-of-line functions, whose operations are those
//          inlined in the kernels (no multiply-add pair crosses their boundary);
//   B3:    the production chain grid of each layout: linked_chains::chain_grid_words / ntft_chain_grid_words,
//          chain_grid_strides, ChainGrid (its launch with the grid z cut), damp_ends_nu_linked / damp_ends_nu_ntft
//          launched as GradParallelLinked and GradParallelNTFT launch them, and ChainGrid::tail.
// Inputs: G, GRhs, the chain words, phi, apar, bpar, kperp2 seeded nonzero, with -0, subnormals (flushed by FTZ
// arithmetic) and a few NaN mixed in; hyperdiff on (D_hyper 0.05, p_hyper 2); amp 0.3, widthfrac 1/8.
// Cases:
//   linked 16 x 16 x 8, jtwist 2 (5 classes), nl 3, nm 5: abs_dz from m = 3 (first = abs_dz_moment_range's), hyperdiff,
//     damping; the same on a Hermite rank m_lo = 1 (H's m = 1 part at local m = 0); the same with the damping off
//     (a periodic boundary); and a 4 x 4 x 96 grid of nl 4, nm 16 (the cut grid's threads walk 4 elements each);
//   NTFT 16 x 16 x 8 on a partition into three classes of chains (as test_linked_chains): the accumulate (every moment,
//     (0, 0) included), hyperdiff, damping; and dz's copy (linkedCopyBackNTFT per class against the tail's copy);
//   hyperz on (B3 round 3), linked and NTFT: base = accumulate-back, hyperdiff, hyperz's accumulate (the library's
//     linkedAccumulateBackAll / linkedAccumulateBackNTFT of seeded hyperz chains with scale nu_hyper_z = 0.7, the
//     scatter GradParallelLinked::hyperz and GradParallelNTFT::hyperz end with), end damping; B3 = ChainGrid::tail_around
//     (Linear_GK::rhs's split: the tail without its damping, that same hyperz accumulate, the damping alone).
// Seeded mutants that must fail it (B3/probe/variants_r2/): the tail's hyperdiff after its damping; class 1 dropped
// from both word builders; the accumulate's scale 1.0f -> 1.0f + 1 ulp in the tail.
// Needs a GPU (an A100 in the B3 probe). Exit status 0 when every case passes. Built without googletest, against
// libgx.a with GX's flags (make test_chain_grid_tail; the probe: ab/C1/scripts/build_probe.sh).
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>
#include "device_funcs.h"
#include "species.h"
#include "kxky_stride_shape.h"
#include "linked_chains.h"
#include "chain_fft_plans.h"
#include "grad_parallel.h"

namespace {

struct Dims { int nx, ny, nyc, nz; };

// dampEnds_linked's end damping with the base's operations spelt out (see the header)
__global__ void ref_damp_linked(const cuComplex* G, const cuComplex* phi, const cuComplex* apar, const cuComplex* bpar,
                                const float* kperp2, specie sp, const int* p_map, const int* nLinks_map, int nMoms,
                                int nl_, int m_lo_, cuComplex* GRhs, float widthfrac, float amp, Dims d)
{
  const unsigned int idy = blockIdx.x*blockDim.x + threadIdx.x;
  const unsigned int idx = blockIdx.y;
  const unsigned int idzlm = blockIdx.z*blockDim.z + threadIdx.z;
  const unsigned int naky = 1 + (d.ny - 1)/3, nakx = 1 + 2*((d.nx - 1)/3);
  if (idy >= naky || idx >= nakx || idzlm >= static_cast<unsigned int>(d.nz*nMoms)) return;
  if (!(unmasked(idx, idy) && idy > 0)) return;
  const unsigned int nz = d.nz;
  const unsigned int idz = idzlm % nz;
  const unsigned int globalIdx = idy + naky*(idx + nakx*idzlm);
  const unsigned int idzp = idz + nz*p_map[idy + naky*idx];
  const unsigned int nLinks = nLinks_map[idy + naky*idx];
  int width = static_cast<int>(__fmul_rn(static_cast<float>(nz*nLinks), widthfrac));
  if (width == 0) width = 1;
  float nu = 0.f;
  float x = -1.f;
  if (idzp <= static_cast<unsigned int>(width)) x = static_cast<float>(idzp)/width;
  else if (idzp >= nz*nLinks - width)
    x = __fmaf_rn(static_cast<float>(static_cast<int>(nz)), static_cast<float>(nLinks), -static_cast<float>(idzp))/width;
  if (x != -1.f) {
    const float x3 = __fmul_rn(x, __fmul_rn(x, x));
    const float den = __fmaf_rn(x, x3, 1.f);
    const float num = __fmul_rn(x, __fadd_rn(x, x));
    nu = __fmaf_rn(-num, 1.f/den, 1.f);
  }
  const unsigned int idl = (idzlm/nz) % nl_, idm = (idzlm/nz)/nl_;
  const unsigned int idxyz = idy + naky*idx + nakx*naky*idz;
  const float b = __fmul_rn(kperp2[idxyz], sp.rho2);
  cuComplex H = G[globalIdx];
  if (static_cast<int>(idm) + m_lo_ == 0) {
    const float s = __fmul_rn(sp.zt, Jflr(idl, b)), jb = JflrB(idl, b);
    H.x = __fmaf_rn(s, phi[idxyz].x, H.x); H.y = __fmaf_rn(s, phi[idxyz].y, H.y);
    H.x = __fmaf_rn(jb, bpar[idxyz].x, H.x); H.y = __fmaf_rn(jb, bpar[idxyz].y, H.y);
  }
  if (static_cast<int>(idm) + m_lo_ == 1) {
    const float s = __fmul_rn(__fmul_rn(sp.zt, sp.vt), Jflr(idl, b));
    H.x = __fmaf_rn(-s, apar[idxyz].x, H.x); H.y = __fmaf_rn(-s, apar[idxyz].y, H.y);
  }
  const float sa = __fmul_rn(nu, amp);
  cuComplex v = GRhs[globalIdx];
  v.x = __fmaf_rn(-sa, H.x, v.x); v.y = __fmaf_rn(-sa, H.y, v.y);
  GRhs[globalIdx] = v;
}

// dampEnds_linkedNTFT's end damping of one class, with the base's operations spelt out (see the header)
__global__ void ref_damp_ntft(const cuComplex* G, const cuComplex* phi, const cuComplex* apar, const cuComplex* bpar,
                              const float* kperp2, specie sp, int nLinks, int nChains, const int* ikx, const int* iky,
                              int nMoms, int nl_, int m_lo_, cuComplex* GRhs, float widthfrac, float amp, Dims d)
{
  const unsigned int idp = blockIdx.x*blockDim.x + threadIdx.x;
  const unsigned int idn = blockIdx.y*blockDim.y + threadIdx.y;
  const unsigned int idlm = blockIdx.z*blockDim.z + threadIdx.z;
  if (!(idp < static_cast<unsigned int>(nLinks) && idn < static_cast<unsigned int>(nChains) &&
        idlm < static_cast<unsigned int>(nMoms))) return;
  const int naky = 1 + (d.ny - 1)/3, nakx = 1 + 2*((d.nx - 1)/3);
  const int idpn = idp + nLinks*idn;
  const int iakx = ikx[idpn] % nakx, idz = ikx[idpn] / nakx;
  if (iky[idpn] <= 0) return;
  const unsigned int idzl = idp;
  const unsigned int globalIdx = iky[idpn] + naky*(iakx + nakx*(idz + d.nz*idlm));
  const unsigned int idxyz = iky[idpn] + naky*(iakx + nakx*idz);
  int width = static_cast<int>(__fmul_rn(static_cast<float>(nLinks), widthfrac));
  if (width == 0) width = 1;
  float nu = 0.f;
  float x = -1.f;
  if (idzl < static_cast<unsigned int>(width)) x = static_cast<float>(idzl)/width;
  else if (idzl > static_cast<unsigned int>(nLinks - width - 1))
    x = __fadd_rn(__fadd_rn(static_cast<float>(nLinks), -static_cast<float>(idzl)), -1.f)/width;
  if (x != -1.f) {
    const float x3 = __fmul_rn(x, __fmul_rn(x, x));
    const float den = __fmaf_rn(x, x3, 1.f);
    const float num = __fmul_rn(x, __fadd_rn(x, x));
    nu = __fmaf_rn(-num, 1.f/den, 1.f);
  }
  const unsigned int idl = idlm % nl_, idm = idlm / nl_;
  const float b = __fmul_rn(kperp2[idxyz], sp.rho2);
  cuComplex H = G[globalIdx];
  if (static_cast<int>(idm) + m_lo_ == 0) {
    const float s = __fmul_rn(sp.zt, Jflr(idl, b)), jb = JflrB(idl, b);
    H.x = __fmaf_rn(s, phi[idxyz].x, H.x); H.y = __fmaf_rn(s, phi[idxyz].y, H.y);
    H.x = __fmaf_rn(jb, bpar[idxyz].x, H.x); H.y = __fmaf_rn(jb, bpar[idxyz].y, H.y);
  }
  if (static_cast<int>(idm) + m_lo_ == 1) {
    const float s = __fmul_rn(__fmul_rn(sp.zt, sp.vt), Jflr(idl, b));
    H.x = __fmaf_rn(-s, apar[idxyz].x, H.x); H.y = __fmaf_rn(-s, apar[idxyz].y, H.y);
  }
  const float sa = __fmul_rn(nu, amp);
  cuComplex v = GRhs[globalIdx];
  v.x = __fmaf_rn(-sa, H.x, v.x); v.y = __fmaf_rn(-sa, H.y, v.y);
  GRhs[globalIdx] = v;
}

// seeded words: uniform in [-1, 1), with -0 every 89th, a subnormal every 997th and NaN every 4999th word (offset by
// salt so that the arrays differ in where they put them)
std::vector<cuComplex> seeded(std::size_t n, uint32_t seed, bool specials) {
  std::vector<cuComplex> v(n);
  uint32_t s = seed;
  const auto next = [&]() { s = s*1664525u + 1013904223u; return static_cast<float>(s >> 8)/8388608.f - 1.f; };
  for (std::size_t i = 0; i < n; i++) {
    v[i] = make_cuComplex(next(), next());
    if (!specials) continue;
    const std::size_t k = i + seed % 61;
    if (k % 89 == 0) v[i].x = -0.f;
    if (k % 97 == 0) v[i].y = -0.f;
    if (k % 997 == 0) v[i].x = 1e-40f;
    if (k % 4999 == 0) v[i].y = std::nanf("");
  }
  return v;
}

template <typename T> T* upload(const std::vector<T>& h) {
  T* d = nullptr;
  cudaMalloc(&d, sizeof(T)*std::max<std::size_t>(h.size(), 1));
  cudaMemcpy(d, h.data(), sizeof(T)*h.size(), cudaMemcpyHostToDevice);
  return d;
}

KxKyStrideLimits device_limits() {
  int dev; cudaDeviceProp prop;
  cudaGetDevice(&dev); cudaGetDeviceProperties(&prop, dev);
  return {prop.multiProcessorCount, prop.warpSize, prop.maxThreadsDim[2], MAX_BLOCK_DIM_YZ};
}

// The fields, geometry and species shared by the cases
struct Inputs {
  cuComplex *G, *GRhs0, *phi, *apar, *bpar;
  float *kperp2, *kx, *ky;
  specie sp;
};

Inputs make_inputs(const Dims& d, int nmoms) {
  const std::size_t nF = static_cast<std::size_t>(evolved_ky_count(d.ny))*evolved_kx_count(d.nx)*d.nz;
  const std::size_t nG = nF*nmoms;
  Inputs in;
  in.G = upload(seeded(nG, 11u, true));
  in.GRhs0 = upload(seeded(nG, 23u, true));
  in.phi = upload(seeded(nF, 37u, false));
  in.apar = upload(seeded(nF, 41u, false));
  in.bpar = upload(seeded(nF, 43u, false));
  std::vector<float> k2(nF), kx(d.nx), ky(d.nyc);
  for (std::size_t i = 0; i < nF; i++) k2[i] = 3.f*static_cast<float>((i*2654435761u) % 1000u)/1000.f;
  for (int i = 0; i < d.nx; i++) kx[i] = 0.1f*(i < d.nx/2 + 1 ? i : i - d.nx);
  for (int i = 0; i < d.nyc; i++) ky[i] = 0.2f*i;
  in.kperp2 = upload(k2); in.kx = upload(kx); in.ky = upload(ky);
  in.sp = specie{};
  in.sp.zt = 1.7f; in.sp.vt = 0.8f; in.sp.rho2 = 1.3f;
  return in;
}

void free_inputs(Inputs& in) {
  cudaFree(in.G); cudaFree(in.GRhs0); cudaFree(in.phi); cudaFree(in.apar); cudaFree(in.bpar);
  cudaFree(in.kperp2); cudaFree(in.kx); cudaFree(in.ky);
}

// every word of the two GRhs arrays equal; prints the first differences
bool same_words(const char* name, const cuComplex* a_d, const cuComplex* b_d, std::size_t n, long* reached) {
  std::vector<uint32_t> a(2*n), b(2*n);
  cudaMemcpy(a.data(), a_d, sizeof(cuComplex)*n, cudaMemcpyDeviceToHost);
  cudaMemcpy(b.data(), b_d, sizeof(cuComplex)*n, cudaMemcpyDeviceToHost);
  long diff = 0;
  for (std::size_t i = 0; i < 2*n; i++) {
    if (a[i] == b[i]) continue;
    if (++diff <= 3) {
      float fa, fb; std::memcpy(&fa, &a[i], 4); std::memcpy(&fb, &b[i], 4);
      std::printf("  %s: word %zu (element %zu) base 0x%08x (%.9g) B3 0x%08x (%.9g)\n", name, i, i/2, a[i], fa, b[i], fb);
    }
  }
  if (reached) *reached = static_cast<long>(2*n) - diff;
  return diff == 0;
}

int failures = 0;

void report(bool ok, const std::string& what) {
  std::printf("%s: %s\n", ok ? "PASS" : "FAIL", what.c_str());
  if (!ok) failures++;
}

// The linked case: base passes against the tail on grid nx x ny x nz with jtwist, nl x nm moments on Hermite rank m_lo
void linked_case(const char* name, Dims d, int jtwist, int nl_, int nm_, int m_lo_, bool damp, bool hyperz = false) {
  const int nmoms = nl_*nm_, nm_glob = m_lo_ + nm_;
  setdev_constants(d.nx, d.ny, d.nyc, d.nz, 1, nm_, nl_, 1, 1, 0, 1, m_lo_, m_lo_ + nm_, 0, nm_glob);
  // the chains, as GradParallelLinked builds them
  const int naky = evolved_ky_count(d.ny), nakx = evolved_kx_count(d.nx), nk = naky*nakx;
  std::vector<int> idx_right(nk), idx_left(nk), links_r(nk), n_k(nk), p_map(nk), n_map(nk), c_map(nk), nl_map(nk), nc_map(nk);
  const int nc = linked_chains::get_nClasses(idx_right.data(), idx_left.data(), links_r.data(), p_map.data(), n_k.data(),
                                             naky, nakx, jtwist);
  std::vector<int> n_links(nc), n_chains(nc);
  linked_chains::get_nLinks_nChains(n_links.data(), n_chains.data(), n_k.data(), nc, naky, nakx);
  std::vector<std::vector<int>> kxs(nc), kys(nc);
  std::vector<int*> kx_p(nc), ky_p(nc);
  for (int c = 0; c < nc; c++) {
    kxs[c].assign(n_links[c]*n_chains[c], 0); kys[c].assign(n_links[c]*n_chains[c], 0);
    kx_p[c] = kxs[c].data(); ky_p[c] = kys[c].data();
  }
  linked_chains::kFill(nc, n_chains.data(), n_links.data(), ky_p.data(), kx_p.data(), p_map.data(), links_r.data(),
                       idx_right.data(), nl_map.data(), nc_map.data(), n_map.data(), c_map.data(), naky, nakx, d.nx);
  const std::vector<std::size_t> stride = linked_chains::chain_grid_strides(nc, n_links.data(), n_chains.data(), d.nz);
  std::vector<cuComplex*> chains(nc), chains_abs(nc);
  const AbsDzMoments abs = abs_dz_moment_range(nl_, m_lo_, nm_);
  for (int c = 0; c < nc; c++) {
    chains[c] = upload(seeded(stride[c]*nmoms, 101u + c, true));
    chains_abs[c] = chains[c] + stride[c]*abs.first;
  }
  int *p_d = upload(p_map), *n_d = upload(n_map), *c_d = upload(c_map), *nl_d = upload(nl_map), *nc_d = upload(nc_map);
  cuComplex** chains_abs_d = upload(chains_abs);
  // hyperz's chains (its transforms' output, seeded): every moment, scattered with scale nu_hyper_z
  std::vector<cuComplex*> chains_hz(nc);
  for (int c = 0; c < nc; c++) chains_hz[c] = upload(seeded(stride[c]*nmoms, 301u + c, true));
  cuComplex** chains_hz_d = upload(chains_hz);
  const float nu_hyper_z = 0.7f;

  Inputs in = make_inputs(d, nmoms);
  const std::size_t nF = static_cast<std::size_t>(naky)*nakx*d.nz, nG = nF*nmoms;
  const float widthfrac = 0.125f, amp = 0.3f, D_hyper = 0.05f, p_hyper = 2.f;
  cuComplex *ref, *b3;
  cudaMalloc(&ref, sizeof(cuComplex)*nG); cudaMalloc(&b3, sizeof(cuComplex)*nG);
  cudaMemcpy(ref, in.GRhs0, sizeof(cuComplex)*nG, cudaMemcpyDeviceToDevice);
  cudaMemcpy(b3, in.GRhs0, sizeof(cuComplex)*nG, cudaMemcpyDeviceToDevice);

  // base: abs_dz's scatter (abs_dz_from_chains' launch), hyperdiff (Linear_GK's dimGridh), the end damping
  const KxKyStrideLimits lim = device_limits();
  if (abs.count > 0) {
    const KxKyStrideShape s = choose_kxky_stride_shape(lim, {naky, nakx, d.nz*abs.count});
    linkedAccumulateBackAll<<<dim3(s.grid_x, s.grid_y, s.grid_z), dim3(s.block_x, s.block_y, s.block_z)>>>(
      chains_abs_d, ref + nF*abs.first, p_d, n_d, c_d, nl_d, nc_d, abs.count, 1.0);
  }
  const int nt1 = std::min(static_cast<int>(nF), 32), nt2 = std::min(nl_, 8);
  hyperdiff<<<dim3(1 + (static_cast<int>(nF) - 1)/nt1, 1 + (nl_ - 1)/nt2, nm_), dim3(nt1, nt2, 1)>>>(
    in.G, in.kx, in.ky, p_hyper, D_hyper, ref);
  const KxKyStrideShape sh = choose_kxky_stride_shape(lim, {naky, nakx, d.nz*nmoms});
  const auto hyperz_accumulate = [&](cuComplex* rhs) {
    linkedAccumulateBackAll<<<dim3(sh.grid_x, sh.grid_y, sh.grid_z), dim3(sh.block_x, sh.block_y, sh.block_z)>>>(
      chains_hz_d, rhs, p_d, n_d, c_d, nl_d, nc_d, nmoms, nu_hyper_z);
  };
  if (hyperz) hyperz_accumulate(ref);
  if (damp) {
    const int bz = 8;
    ref_damp_linked<<<dim3(1 + (naky - 1)/32, nakx, 1 + (d.nz*nmoms - 1)/bz), dim3(32, 1, bz)>>>(
      in.G, in.phi, in.apar, in.bpar, in.kperp2, in.sp, p_d, nl_d, nmoms, nl_, m_lo_, ref, widthfrac, amp, d);
  }

  // B3: the chain grid and its profile as GradParallelLinked builds them, then one tail
  std::vector<const int*> kyc(ky_p.begin(), ky_p.end()), kxc(kx_p.begin(), kx_p.end());
  ChainGrid grid(nakx, naky, d.nz, nmoms,
                 linked_chains::chain_grid_words(nc, n_links.data(), n_chains.data(), kyc.data(), kxc.data(), d.nx,
                                                 nakx, naky, d.nz),
                 chains.data(), stride);
  const KxKyStrideShape s1 = choose_kxky_stride_shape(lim, {naky, nakx, d.nz});
  damp_ends_nu_linked_launch(grid.points(), p_d, nl_d, widthfrac, dim3(s1.grid_x, s1.grid_y, 1),
                             dim3(s1.block_x, s1.block_y, 1), d.nz, 0, MPI_COMM_WORLD);
  ChainGridTail t = {};
  t.chains_first = abs.first; t.accumulate = true; t.scale = 1.0f;
  t.hyper = true; t.kx = in.kx; t.ky = in.ky; t.p_hyper = p_hyper; t.D_hyper = D_hyper;
  t.damp = damp; t.amp = amp;
  if (hyperz) grid.tail_around(t, [&]() { hyperz_accumulate(b3); }, in.G, in.phi, in.apar, in.bpar, in.kperp2, in.sp, b3);
  else grid.tail(t, in.G, in.phi, in.apar, in.bpar, in.kperp2, in.sp, b3);
  const cudaError_t err = cudaDeviceSynchronize();

  long reached = 0;
  const bool ok = err == cudaSuccess && same_words(name, ref, b3, nG, &reached);
  report(ok, std::string(name) + ": " + std::to_string(nc) + " classes, abs_dz from moment " +
             std::to_string(abs.first) + ", " + std::to_string(2*nG) + " words" +
             (err == cudaSuccess ? "" : std::string(", CUDA error ") + cudaGetErrorString(err)));
  free_inputs(in);
  cudaFree(ref); cudaFree(b3); cudaFree(p_d); cudaFree(n_d); cudaFree(c_d); cudaFree(nl_d); cudaFree(nc_d);
  cudaFree(chains_abs_d); cudaFree(chains_hz_d);
  for (cuComplex* c : chains) cudaFree(c);
  for (cuComplex* c : chains_hz) cudaFree(c);
}

// The NTFT partition of test_linked_chains (three classes: chains along z, half-z chains walked downwards, one chain
// per iky over every kx and z), in kFill_ntft's encoding (iky; ikx + nx z)
struct NtftChains {
  std::vector<int> n_links, n_chains;
  std::vector<std::vector<int>> iky, ikxdz;
};

NtftChains ntft_partition(int nx, int ny, int nz) {
  const int naky = evolved_ky_count(ny), nakx = evolved_kx_count(nx);
  NtftChains t;
  t.n_links = {nz, nz/2, nakx*nz};
  t.n_chains.assign(3, 0);
  t.iky.resize(3); t.ikxdz.resize(3);
  for (int iky = 0; iky < naky; iky++) {
    const int c = iky % 3;
    for (int k = 0; k < nakx; k++) {
      if (c == 0) {
        for (int z = 0; z < nz; z++) { t.iky[0].push_back(iky); t.ikxdz[0].push_back(k + nakx*z); }
        t.n_chains[0]++;
      } else if (c == 1) {
        for (int h = 0; h < 2; h++) {
          for (int z = (h + 1)*(nz/2) - 1; z >= h*(nz/2); z--) { t.iky[1].push_back(iky); t.ikxdz[1].push_back(k + nakx*z); }
          t.n_chains[1]++;
        }
      } else {
        for (int z = 0; z < nz; z++) { t.iky[2].push_back(iky); t.ikxdz[2].push_back(k + nakx*z); }
      }
    }
    if (c == 2) t.n_chains[2]++;
  }
  return t;
}

// The NTFT case: accumulate + hyperdiff + damping (copy = false) or dz's copy (copy = true)
void ntft_case(const char* name, Dims d, int nl_, int nm_, bool copy, bool hyperz = false) {
  const int nmoms = nl_*nm_;
  setdev_constants(d.nx, d.ny, d.nyc, d.nz, 1, nm_, nl_, 1, 1, 0, 1, 0, nm_, 0, nm_);
  const int naky = evolved_ky_count(d.ny), nakx = evolved_kx_count(d.nx);
  const NtftChains t = ntft_partition(d.nx, d.ny, d.nz);
  const int nc = 3;
  const std::vector<std::size_t> stride = linked_chains::chain_grid_strides(nc, t.n_links.data(), t.n_chains.data(), 1);
  std::vector<cuComplex*> chains(nc);
  std::vector<int*> ikx_d(nc), iky_d(nc);
  std::vector<cuComplex*> chains_hz(nc);
  for (int c = 0; c < nc; c++) {
    chains[c] = upload(seeded(stride[c]*nmoms, 201u + c, true));
    chains_hz[c] = upload(seeded(stride[c]*nmoms, 401u + c, true));
    ikx_d[c] = upload(t.ikxdz[c]); iky_d[c] = upload(t.iky[c]);
  }
  const float nu_hyper_z = 0.7f;
  Inputs in = make_inputs(d, nmoms);
  const std::size_t nF = static_cast<std::size_t>(naky)*nakx*d.nz, nG = nF*nmoms;
  const float widthfrac = 0.125f, amp = 0.3f, D_hyper = 0.05f, p_hyper = 2.f;
  cuComplex *ref, *b3;
  cudaMalloc(&ref, sizeof(cuComplex)*nG); cudaMalloc(&b3, sizeof(cuComplex)*nG);
  cudaMemcpy(ref, in.GRhs0, sizeof(cuComplex)*nG, cudaMemcpyDeviceToDevice);
  cudaMemcpy(b3, in.GRhs0, sizeof(cuComplex)*nG, cudaMemcpyDeviceToDevice);

  // base: per class (GradParallelNTFT's dG[c], dB[c]: chain points on x, chains on y, moments on z)
  const auto class_launch = [&](int c, dim3& grid, dim3& block) {
    const int t1 = std::min(t.n_links[c], 32), t2 = std::min(t.n_chains[c], 4), t3 = std::min(nmoms, 4);
    block = dim3(t1, t2, t3);
    grid = dim3(1 + (t.n_links[c] - 1)/t1, 1 + (t.n_chains[c] - 1)/t2, 1 + (nmoms - 1)/t3);
  };
  for (int c = 0; c < nc; c++) {
    dim3 grid, block; class_launch(c, grid, block);
    if (copy) linkedCopyBackNTFT<<<grid, block>>>(chains[c], ref, t.n_links[c], t.n_chains[c], ikx_d[c], iky_d[c], nmoms);
    else linkedAccumulateBackNTFT<<<grid, block>>>(chains[c], ref, t.n_links[c], t.n_chains[c], ikx_d[c], iky_d[c],
                                                   nmoms, 1.0);
  }
  // hyperz's accumulate: GradParallelNTFT::hyperz's per-class scatter with scale nu_hyper_z
  const auto hyperz_accumulate = [&](cuComplex* rhs) {
    for (int c = 0; c < nc; c++) {
      dim3 grid, block; class_launch(c, grid, block);
      linkedAccumulateBackNTFT<<<grid, block>>>(chains_hz[c], rhs, t.n_links[c], t.n_chains[c], ikx_d[c], iky_d[c],
                                                nmoms, nu_hyper_z);
    }
  };
  if (!copy) {
    const int nt1 = std::min(static_cast<int>(nF), 32), nt2 = std::min(nl_, 8);
    hyperdiff<<<dim3(1 + (static_cast<int>(nF) - 1)/nt1, 1 + (nl_ - 1)/nt2, nm_), dim3(nt1, nt2, 1)>>>(
      in.G, in.kx, in.ky, p_hyper, D_hyper, ref);
    if (hyperz) hyperz_accumulate(ref);
    for (int c = 0; c < nc; c++) {
      dim3 grid, block; class_launch(c, grid, block);
      ref_damp_ntft<<<grid, block>>>(in.G, in.phi, in.apar, in.bpar, in.kperp2, in.sp, t.n_links[c], t.n_chains[c],
                                     ikx_d[c], iky_d[c], nmoms, nl_, 0, ref, widthfrac, amp, d);
    }
  }

  // B3: the chain grid and its profile as GradParallelNTFT builds them, then one tail
  std::vector<const int*> kyc(nc), kxc(nc);
  for (int c = 0; c < nc; c++) { kyc[c] = t.iky[c].data(); kxc[c] = t.ikxdz[c].data(); }
  ChainGrid grid(nakx, naky, d.nz, nmoms,
                 linked_chains::ntft_chain_grid_words(nc, t.n_links.data(), t.n_chains.data(), kyc.data(), kxc.data(),
                                                      nakx, naky, d.nz),
                 chains.data(), stride);
  for (int c = 0; c < nc; c++) {
    dim3 g, b; class_launch(c, g, b);
    damp_ends_nu_ntft<<<dim3(g.x, g.y, 1), dim3(b.x, b.y, 1)>>>(grid.points(), t.n_links[c], t.n_chains[c], ikx_d[c],
                                                                iky_d[c], widthfrac);
  }
  ChainGridTail tl = {};
  tl.chains_first = 0; tl.accumulate = !copy; tl.scale = 1.0f;
  tl.hyper = !copy; tl.kx = in.kx; tl.ky = in.ky; tl.p_hyper = p_hyper; tl.D_hyper = D_hyper;
  tl.damp = !copy; tl.amp = amp;
  if (hyperz) grid.tail_around(tl, [&]() { hyperz_accumulate(b3); }, in.G, in.phi, in.apar, in.bpar, in.kperp2, in.sp, b3);
  else grid.tail(tl, in.G, in.phi, in.apar, in.bpar, in.kperp2, in.sp, b3);
  const cudaError_t err = cudaDeviceSynchronize();

  long reached = 0;
  const bool ok = err == cudaSuccess && same_words(name, ref, b3, nG, &reached);
  report(ok, std::string(name) + ": 3 classes (" + std::to_string(t.n_chains[0]) + ", " + std::to_string(t.n_chains[1]) +
             ", " + std::to_string(t.n_chains[2]) + " chains), " + std::to_string(2*nG) + " words" +
             (err == cudaSuccess ? "" : std::string(", CUDA error ") + cudaGetErrorString(err)));
  free_inputs(in);
  cudaFree(ref); cudaFree(b3);
  for (int c = 0; c < nc; c++) { cudaFree(chains[c]); cudaFree(chains_hz[c]); cudaFree(ikx_d[c]); cudaFree(iky_d[c]); }
}

}  // namespace

int main() {
  linked_case("linked 16x16x8 jtwist 2, nl 3 nm 5, m_lo 0: accumulate, hyperdiff, damping", {16, 16, 9, 8}, 2, 3, 5, 0, true);
  linked_case("linked 16x16x8 jtwist 2, nl 3 nm 5, m_lo 1: accumulate, hyperdiff, damping", {16, 16, 9, 8}, 2, 3, 5, 1, true);
  linked_case("linked 16x16x8 jtwist 2, nl 3 nm 5, m_lo 0: accumulate, hyperdiff, no damping", {16, 16, 9, 8}, 2, 3, 5, 0,
              false);
  linked_case("linked 4x4x96 jtwist 1, nl 4 nm 16: accumulate, hyperdiff, damping (4 elements per thread)",
              {4, 4, 3, 96}, 1, 4, 16, 0, true);
  ntft_case("NTFT 16x16x8, nl 3 nm 5: accumulate, hyperdiff, damping", {16, 16, 9, 8}, 3, 5, false);
  ntft_case("NTFT 16x16x8, nl 3 nm 5: dz's copy", {16, 16, 9, 8}, 3, 5, true);
  linked_case("linked 16x16x8 jtwist 2, nl 3 nm 5, m_lo 0, hyperz: accumulate, hyperdiff, hyperz, damping",
              {16, 16, 9, 8}, 2, 3, 5, 0, true, true);
  ntft_case("NTFT 16x16x8, nl 3 nm 5, hyperz: accumulate, hyperdiff, hyperz, damping", {16, 16, 9, 8}, 3, 5, false, true);
  std::printf("%s: %d case(s) failed\n", failures == 0 ? "PASS" : "FAIL", failures);
  return failures == 0 ? 0 : 1;
}
