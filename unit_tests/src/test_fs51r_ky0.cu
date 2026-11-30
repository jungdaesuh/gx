// GPU test for FS-51R (gx-notes ab/FS-51R): the ky = 0 plane keeps stock GX's parallel streaming at the z Nyquist, and
// GradPerp's 2-D C2Rs read a Hermitian ky = 0 column.
//   1. The first derivative (Fs51rKy0.DzStreamsTheZonalNyquist): GradParallelLinked::dz without cuFFT callbacks
//      (ikzLinked_kernel) and with them (i_kzLinked), and GradParallelNTFT::dz (i_kzLinkedNTFT), both overloads, on a
//      state that is random on the evolved kx of the ky = 0 plane only, Hermitian and anti-Hermitian parts alike (in
//      M1's compact (Naky, Nakx) storage per z, compact_modes.h, as every state below). Each
//      (moment, kx) z line of the ky = 0 plane is one periodic chain of Nz points (the linked and the NTFT boundaries
//      make every ky = 0 line a one-link chain), so the result must be stock's spectral derivative: the inverse DFT of
//      i kz_k F_k with kz_k = k/Zp for k <= Nz/2 and (k - Nz)/Zp above (init_kzLinked), i kz_N kept at k = Nz/2. It is
//      compared with that derivative in FP64, and its z-Nyquist coefficient separately with i kz_N times the input's.
//   2. The k_z operator (Fs51rKy0.KzOperatorStreamsTheZonalNyquist): GradParallelLinked::parallel_terms (kz_combine)
//      with only the streaming term on, on G = 0 but for Hermite moment m = 1 (l = 0) on the ky = 0 plane and zero
//      fields, so H = G: R_0 = -vt gradpar d/dz G_1 and R_2 = -sqrt(2) vt gradpar d/dz G_1, the same FP64 derivative.
//   3. The projection (Fs51rKy0.ProjectionKernel): ky0_hermitian_project on random padded (Nx, Nyc) half-spectra, the
//      layout of GradPerp's FFT input, leaves every ky > 0 entry bit for bit, gives the ky = 0 column exactly
//      (f(kx) + conj f(-kx))/2 in float (Im 0 at kx = 0 and, for even Nx, at Nx/2), makes it Hermitian, and is a fixed
//      point: a second pass changes no bit.
//   4. A Hermitian input (Fs51rKy0.ProjectionKeepsHermitianValues): on a natively Hermitian ky = 0 column every entry
//      keeps its value (==), and the bits follow the exact rule f(kx) <- ((Re f(kx) + Re f(-kx))/2,
//      (Im f(kx) - Im f(-kx))/2), f(-kx) <- its conjugate, so only signs of zero change: Im becomes -0.0f at the
//      self-conjugate entries (kx = 0, and Nx/2 for even Nx) and at the -kx entry of a (+0, +0) Im pair, +0.0f at the
//      +kx entry of a (-0, -0) Im pair, and Re +0.0f at the -kx entry of a (+0, -0) Re pair; every other bit is kept.
//   5. GradPerp, portable (Fs51rKy0.GradPerpC2rReadsHermitianKy0): at Nx 192, Ny 128, for a compact state on GX's
//      evolved modes with a non-Hermitian ky = 0 column, P the projection computed on the host on G's padded expansion
//      and packed back: C2R(G) = C2R(P G) bit for bit, and dxC2R(G) = dxC2R(P G) bit for bit with callbacks (the
//      projection runs on tmp, the padded expansion of G that grad_perp_pad_c2r writes, before the load callback's
//      i kx or i kxstar). Without callbacks and with the NTFT the projection runs after the multiply by i kx (i kxstar,
//      i Kx), so P(i kx G) and i kx P(G) round differently: there the two agree to round-off (<= 1e-6 relative).
//      dyC2R(G) = dyC2R(P G) bit for bit, as its input's ky = 0 column is i ky G = 0. The stream overload
//      dxC2R(G, out, s), on a non-blocking stream s held busy by a spin kernel, equals dxC2R(G, out) bit for bit, so
//      its pad or multiply, projection and C2R are ordered on s. G is not changed. The configurations: a batch of
//      Nz = 24 (4608 rows) with and without callbacks and with the NTFT; the production batch Nz Nl Nm = 96 (4
//      slabs, so a projection sized from one slab fails); ExB shear (phasefac_exb: ikxstar_kernel without callbacks,
//      the i_kxstar load callback with them); and a GradPerp bound to a non-blocking instance stream held busy before
//      every call (a projection launched on another stream runs before the pad it must follow). None of this depends
//      on what the FFT does with an anti-Hermitian ky = 0 part, but a skipped or misplaced projection is seen only
//      where the plan leaks (test 6).
//   6. The leak sensitivity (Fs51rKy0.GradPerpRemovesTheRawC2rLeak): the raw 2-D C2R plan GradPerp builds
//      (cufftCreate, cufftMakePlanMany: dims {Nx, Ny} = {192, 128}, CUFFT_C2R, batch 24) adds the anti-Hermitian part
//      of its ky = 0 column to the real field (raw C2R of G's padded expansion against raw C2R of its projection above
//      1e-3 relative), and GradPerp::C2R(G) removes it (equal to raw C2R(P G) to 1e-6, away from raw C2R(G) by more
//      than 1e-3). It runs only where the raw plan leaks; elsewhere (an FFT that already drops the part) it is skipped
//      with a message naming the plan, unless FS51R_REQUIRE_RAW_LEAK is 1 or true, which turns the skip into a
//      failure (any other value, or unset: the skip). The FS-51R gate's lane sets FS51R_REQUIRE_RAW_LEAK=1 on the
//      configuration it uses (cuFFT on an A100-SXM4-40GB; raw leak 6.87e-2 in round 1).
// The comparisons run on finite outputs that differ from zero. Run on one GPU: ./test_fs51r_ky0
#include <unistd.h>
#include <algorithm>
#include <cerrno>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <string>
#include <system_error>
#include <vector>
#include "gtest/gtest.h"
#include "mpi.h"
#include "parameters.h"
#include "grids.h"
#include "geometry.h"
#include "moments.h"
#include "fields.h"
#include "grad_parallel.h"
#include "grad_perp.h"
#include "device_funcs.h"
#include "element_count.h"
#include "compact_modes.h"

namespace {

using zd = std::complex<double>;

class DeckFile {
 public:
  explicit DeckFile(const std::string& body) {
    std::string dir_template = (std::filesystem::temp_directory_path() / "gx_test_fs51r_XXXXXX").string();
    if (mkdtemp(dir_template.data()) == nullptr)
      throw std::system_error(errno, std::generic_category(), "mkdtemp " + dir_template);
    dir_ = dir_template;
    stem_ = (dir_ / "deck").string();
    std::ofstream deck(stem_ + ".in");
    deck << body;
    deck.close();
    if (deck.fail()) {
      std::filesystem::remove_all(dir_);
      throw std::runtime_error("could not write deck " + stem_ + ".in");
    }
  }
  ~DeckFile() { std::filesystem::remove_all(dir_); }
  char* name() { return stem_.data(); }

 private:
  std::filesystem::path dir_;
  std::string stem_;
};

// A linked s-alpha deck with Boltzmann electrons; ntft: the non-twisting flux tube; exb: ExB shear (g_exb 0.1)
std::string make_deck(int nx, int ny, int ntheta, int nhermite, bool callbacks, bool ntft, bool exb = false)
{
  return "[Dimensions]\n ntheta = " + std::to_string(ntheta) + "\n nperiod = 1\n ny = " + std::to_string(ny) +
         "\n nx = " + std::to_string(nx) + "\n nhermite = " + std::to_string(nhermite) +
         "\n nlaguerre = 2\n nspecies = 1\n"
         "[Domain]\n y0 = 10.0\n x0 = 10.0\n boundary = \"linked\"\n" +
         (ntft ? " jtwist = 1\n nonTwist = true\n" : "") +
         "[Physics]\n nonlinear_mode = true\n beta = 0.0\n" + (exb ? " ExBshear = true\n g_exb = 0.1\n" : "") +
         "[Time]\n scheme = \"rk3\"\n nstep = 1\n dt = 0.005\n"
         "[Initialization]\n ikpar_init = 0\n init_field = \"density\"\n init_amp = 1.0e-3\n"
         "[Expert]\n use_fft_callbacks = " + (callbacks ? "true" : "false") + "\n"
         "[Geometry]\n geo_option = \"s-alpha\"\n qinp = 1.4\n shat = 0.8\n"
         "[species]\n z = [1.0]\n mass = [1.0]\n dens = [1.0]\n temp = [1.0]\n tprim = [2.49]\n fprim = [0.8]\n"
         " vnewk = [0.0]\n type = [\"ion\"]\n"
         "[Boltzmann]\n add_Boltzmann_species = true\n Boltzmann_type = \"electrons\"\n tau_fac = 1.0\n";
}

struct Deck {
  DeckFile file;
  Parameters pars;
  std::unique_ptr<Grids> grids;
  std::unique_ptr<S_alpha_geo> geo;
  explicit Deck(const std::string& body) : file(body), pars(0, 1, MPI_COMM_WORLD)
  {
    pars.get_nml_vars(file.name());
    grids = std::make_unique<Grids>(&pars);
    geo = std::make_unique<S_alpha_geo>(&pars, grids.get());
  }
};

// a reproducible uniform value in [-1, 1)
double hrand(uint64_t key)
{
  key += 0x9E3779B97F4A7C15ULL;
  key = (key ^ (key >> 30)) * 0xBF58476D1CE4E5B9ULL;
  key = (key ^ (key >> 27)) * 0x94D049BB133111EBULL;
  key ^= key >> 31;
  return static_cast<double>(key >> 11) * (1.0 / 9007199254740992.0) * 2.0 - 1.0;
}

cuComplex random_value(uint64_t key) {
  return make_cuComplex(static_cast<float>(hrand(2*key + 1)), static_cast<float>(hrand(2*key + 2)));
}

// M1's compact spectral storage (compact_modes.h): per z, the (Naky, Nakx) evolved modes, ky slot iy fastest; the
// (0, 0) slot is stored and kept 0 here. GradPerp's FFT input tmp is the padded (Nx, Nyc) expansion, 0 off the evolved
// modes (grad_perp_pad_c2r). Fixture values are keyed by the padded index, as on b5444a6d.
size_t compact_at(const Grids& g, int iy, int iakx, int iz) { return compact_idx(iy, iakx, iz, g.Naky, g.Nakx); }
size_t padded_at(const Grids& g, int iy, int ix, int iz)
{
  return iy + static_cast<size_t>(g.Nyc)*(ix + static_cast<size_t>(g.Nx)*iz);
}
int fft_kx(const Grids& g, int iakx) { return compact_kx_to_fft_kx(iakx, g.Nx, g.Nakx); }

std::vector<cuComplex> down(const cuComplex* d, size_t n)
{
  std::vector<cuComplex> h(n);
  EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  EXPECT_EQ(cudaMemcpy(h.data(), d, sizeof(cuComplex)*n, cudaMemcpyDeviceToHost), cudaSuccess);
  return h;
}

std::vector<float> down(const float* d, size_t n)
{
  std::vector<float> h(n);
  EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  EXPECT_EQ(cudaMemcpy(h.data(), d, sizeof(float)*n, cudaMemcpyDeviceToHost), cudaSuccess);
  return h;
}

void up(cuComplex* d, const std::vector<cuComplex>& h)
{
  ASSERT_EQ(cudaMemcpy(d, h.data(), sizeof(cuComplex)*h.size(), cudaMemcpyHostToDevice), cudaSuccess);
}

// G random on the evolved kx != 0 of the ky = 0 plane of every (l, m) slab in [first, first + count), 0 elsewhere
// (compact)
std::vector<cuComplex> ky0_state(const Grids& g, int nslabs, int first, int count, uint64_t seed)
{
  const size_t plane = static_cast<size_t>(g.NakyNakxNz);
  std::vector<cuComplex> h(plane*nslabs, make_cuComplex(0.f, 0.f));
  for (int s = first; s < first + count; s++)
    for (int iz = 0; iz < g.Nz; iz++)
      for (int iakx = 1; iakx < g.Nakx; iakx++)
        h[plane*s + compact_at(g, 0, iakx, iz)] =
            random_value(seed + ((static_cast<uint64_t>(s)*g.Nz + iz)*g.Nx + fft_kx(g, iakx)));
  return h;
}

// The ky = 0 z line (slab s, compact kx slot iakx) of compact f, in FP64
std::vector<zd> line(const std::vector<cuComplex>& f, const Grids& g, int s, int iakx)
{
  std::vector<zd> v(g.Nz);
  for (int iz = 0; iz < g.Nz; iz++) {
    const cuComplex c = f[static_cast<size_t>(g.NakyNakxNz)*s + compact_at(g, 0, iakx, iz)];
    v[iz] = zd(c.x, c.y);
  }
  return v;
}

// The DFT coefficients F_k of a z line, scaled by 1/Nz
std::vector<zd> dft(const std::vector<zd>& v)
{
  const int n = static_cast<int>(v.size());
  std::vector<zd> F(n, zd(0, 0));
  for (int k = 0; k < n; k++)
    for (int j = 0; j < n; j++) F[k] += v[j]*std::polar(1.0, -2.0*M_PI*j*k/n);
  for (auto& c : F) c /= n;
  return F;
}

double kz_stock(int k, int n, int zp) { return (k <= n/2 ? k : k - n)/static_cast<double>(zp); }

// Stock's spectral d/dz of a z line: i kz_k F_k (the Nyquist kept), summed back
std::vector<zd> stock_dz(const std::vector<zd>& v, int zp)
{
  const int n = static_cast<int>(v.size());
  std::vector<zd> F = dft(v);
  std::vector<zd> r(n, zd(0, 0));
  for (int j = 0; j < n; j++)
    for (int k = 0; k < n; k++) r[j] += zd(0, kz_stock(k, n, zp))*F[k]*std::polar(1.0, 2.0*M_PI*j*k/n);
  return r;
}

// out (slab s_out) against scale times stock's d/dz of in (slab s_in) over every evolved kx != 0 ky = 0 line: the rel
// rms over
// the lines, and the rel rms of the z-Nyquist coefficient against i kz_N scale times the input's
struct DzError { double rms, nyquist; zd nyquist_ratio; };  // ratio: sum conj(want) O_N / sum |want|^2

DzError dz_error(const std::vector<cuComplex>& in, int s_in, const std::vector<cuComplex>& out, int s_out,
                 const Grids& g, int zp, double scale)
{
  const int n = g.Nz;
  double e2 = 0, n2 = 0, en2 = 0, nn2 = 0;
  zd cross(0, 0);
  for (int iakx = 1; iakx < g.Nakx; iakx++) {
    const std::vector<zd> f = line(in, g, s_in, iakx);
    const std::vector<zd> o = line(out, g, s_out, iakx);
    const std::vector<zd> r = stock_dz(f, zp);
    for (int j = 0; j < n; j++) {
      e2 += std::norm(o[j] - scale*r[j]);
      n2 += std::norm(scale*r[j]);
    }
    const zd want = scale*zd(0, kz_stock(n/2, n, zp))*dft(f)[n/2];
    en2 += std::norm(dft(o)[n/2] - want);
    cross += std::conj(want)*dft(o)[n/2];
    nn2 += std::norm(want);
  }
  EXPECT_GT(n2, 0.0);
  EXPECT_GT(nn2, 0.0);
  return {std::sqrt(e2/n2), std::sqrt(en2/nn2), cross/nn2};
}

bool all_finite(const std::vector<cuComplex>& v)
{
  for (const cuComplex& c : v) if (!std::isfinite(c.x) || !std::isfinite(c.y)) return false;
  return true;
}

bool all_finite(const std::vector<float>& v)
{
  for (float x : v) if (!std::isfinite(x)) return false;
  return true;
}

constexpr double DZ_TOLERANCE = 1e-5;  // fp32 transforms against FP64: about 1e-7 (gx-notes ab/FS-51 FINDINGS.md)
constexpr int NX = 16, NY = 16, NTHETA = 8;  // Nz = 8: the Nyquist at k = 4

// the measured value as a gtest property (the JSON output), key <what>_<config>
void record(const std::string& key, double value)
{
  char buf[32];
  std::snprintf(buf, sizeof(buf), "%.3e", value);
  ::testing::Test::RecordProperty(key, buf);
}

void check_dz(bool callbacks, bool ntft)
{
  const std::string config = std::string(ntft ? "ntft" : "linked") + (callbacks ? "_cb1" : "_cb0");
  SCOPED_TRACE(config);
  Deck d(make_deck(NX, NY, NTHETA, 4, callbacks, ntft));
  const Grids& g = *d.grids;
  std::unique_ptr<GradParallel> gp;
  if (ntft) gp = std::make_unique<GradParallelNTFT>(&d.pars, d.grids.get(), true);  // dz scatters through its chain grid
  else      gp = std::make_unique<GradParallelLinked>(&d.pars, d.grids.get());
  ASSERT_EQ(d.pars.use_fft_callbacks, callbacks);
  MomentsG G(&d.pars, d.grids.get(), 0), R(&d.pars, d.grids.get(), 0);
  const std::vector<cuComplex> in = ky0_state(g, g.Nmoms, 0, g.Nmoms, 0x5151ULL);
  up(G.G(), in);

  R.set_zero();
  gp->dz(&G, &R, false);
  const std::vector<cuComplex> all = down(R.G(), static_cast<size_t>(g.NakyNakxNz)*g.Nmoms);
  ASSERT_TRUE(all_finite(all));
  for (int s = 0; s < g.Nmoms; s++) {
    const DzError e = dz_error(in, s, all, s, g, d.pars.Zp, 1.0);
    if (s == 0) {
      record("dz_rms_" + config, e.rms);
      record("dz_nyquist_" + config, e.nyquist);
      record("dz_nyquist_ratio_re_" + config, e.nyquist_ratio.real());
      record("dz_nyquist_ratio_im_" + config, e.nyquist_ratio.imag());
    }
    EXPECT_LE(e.rms, DZ_TOLERANCE) << "dz(G, R), moment " << s;
    EXPECT_LE(e.nyquist, DZ_TOLERANCE) << "dz(G, R), moment " << s << ": the z-Nyquist coefficient is not i kz_N F_N";
  }

  R.set_zero();
  gp->dz(G.G(), R.G(), false);
  const std::vector<cuComplex> one = down(R.G(), static_cast<size_t>(g.NakyNakxNz));
  ASSERT_TRUE(all_finite(one));
  const DzError e = dz_error(in, 0, one, 0, g, d.pars.Zp, 1.0);
  record("dz1_rms_" + config, e.rms);
  record("dz1_nyquist_" + config, e.nyquist);
  EXPECT_LE(e.rms, DZ_TOLERANCE) << "dz(m, res)";
  EXPECT_LE(e.nyquist, DZ_TOLERANCE) << "dz(m, res): the z-Nyquist coefficient is not i kz_N F_N";
}

TEST(Fs51rKy0, DzStreamsTheZonalNyquist)
{
  check_dz(false, false);
  check_dz(true, false);
  check_dz(true, true);
}

TEST(Fs51rKy0, KzOperatorStreamsTheZonalNyquist)
{
  Deck d(make_deck(NX, NY, NTHETA, 4, false, false));
  const Grids& g = *d.grids;
  ParallelFlows flows{};
  flows.kz_operator = true;
  GradParallelLinked gpl(&d.pars, d.grids.get(), flows);
  MomentsG G(&d.pars, d.grids.get(), 0), R(&d.pars, d.grids.get(), 0);
  Fields f(&d.pars, d.grids.get(), false);  // phi, apar, bpar zeroed
  const size_t plane = static_cast<size_t>(g.NakyNakxNz);
  // G = 0 but for (l, m) = (0, 1), index l + Nl m
  const int s1 = g.Nl;
  const std::vector<cuComplex> in = ky0_state(g, g.Nmoms, s1, 1, 0x6262ULL);
  up(G.G(), in);
  R.set_zero();
  const specie& sp = *G.species;
  const float gradpar = d.geo->gradpar;
  const KzParallelTerms t = {sp.vt, gradpar, 0.f, d.pars.p_hyper_m, true, false, nullptr, false, false, 0.f, 0.f};
  gpl.parallel_terms(G.G(), f.phi, f.apar, f.bpar, d.geo->kperp2, sp, t, R.G());
  const std::vector<cuComplex> out = down(R.G(), plane*g.Nmoms);
  ASSERT_TRUE(all_finite(out));
  // S_m = -vt (sqrt(m+1) H_{m+1} + sqrt(m) H_{m-1}) gradpar with H = G: S_0 = -vt gradpar G_1, S_2 = -sqrt(2) vt gradpar G_1
  const double base = -static_cast<double>(sp.vt)*gradpar;
  const DzError e0 = dz_error(in, s1, out, 0, g, d.pars.Zp, base);
  const DzError e2 = dz_error(in, s1, out, 2*g.Nl, g, d.pars.Zp, std::sqrt(2.0)*base);
  record("kzop_R0_rms", e0.rms);
  record("kzop_R0_nyquist", e0.nyquist);
  record("kzop_R2_rms", e2.rms);
  record("kzop_R2_nyquist", e2.nyquist);
  EXPECT_LE(e0.rms, DZ_TOLERANCE) << "R_0";
  EXPECT_LE(e0.nyquist, DZ_TOLERANCE) << "R_0: the z-Nyquist coefficient is not i kz_N S_N";
  EXPECT_LE(e2.rms, DZ_TOLERANCE) << "R_2";
  EXPECT_LE(e2.nyquist, DZ_TOLERANCE) << "R_2: the z-Nyquist coefficient is not i kz_N S_N";
}

// The host replica of ky0_hermitian_project on batch (Nx, Nyc) half-spectra
std::vector<cuComplex> project_host(std::vector<cuComplex> f, int batch, int Nx, int Nyc)
{
  for (int b = 0; b < batch; b++)
    for (int i = 0; i <= Nx/2; i++) {
      const int j = (Nx - i) % Nx;
      cuComplex& fi = f[(static_cast<size_t>(b)*Nx + i)*Nyc];
      cuComplex& fj = f[(static_cast<size_t>(b)*Nx + j)*Nyc];
      const cuComplex h = make_cuComplex(0.5f*(fi.x + fj.x), 0.5f*(fi.y - fj.y));
      fi = h;
      fj = make_cuComplex(h.x, -h.y);
    }
  return f;
}

// compact (Naky, Nakx) slabs -> padded (Nx, Nyc) half-spectra, 0 off the evolved modes (grad_perp_pad_c2r)
std::vector<cuComplex> pad_host(const std::vector<cuComplex>& c, const Grids& g, int batch)
{
  std::vector<cuComplex> p(static_cast<size_t>(batch)*g.Nx*g.Nyc, make_cuComplex(0.f, 0.f));
  for (int b = 0; b < batch; b++)
    for (int iakx = 0; iakx < g.Nakx; iakx++)
      for (int iy = 0; iy < g.Naky; iy++) p[padded_at(g, iy, fft_kx(g, iakx), b)] = c[compact_at(g, iy, iakx, b)];
  return p;
}

// padded half-spectra -> their compact (Naky, Nakx) slabs
std::vector<cuComplex> pack_host(const std::vector<cuComplex>& p, const Grids& g, int batch)
{
  std::vector<cuComplex> c(static_cast<size_t>(batch)*g.NakyNakx);
  for (int b = 0; b < batch; b++)
    for (int iakx = 0; iakx < g.Nakx; iakx++)
      for (int iy = 0; iy < g.Naky; iy++) c[compact_at(g, iy, iakx, b)] = p[padded_at(g, iy, fft_kx(g, iakx), b)];
  return c;
}

bool same_bits(const cuComplex& a, const cuComplex& b) { return std::memcmp(&a, &b, sizeof(cuComplex)) == 0; }

TEST(Fs51rKy0, ProjectionKernel)
{
  Deck d(make_deck(NX, NY, NTHETA, 4, false, false));  // sets the kernel's nx, nyc
  const Grids& g = *d.grids;
  const int batch = 5;
  const size_t n = static_cast<size_t>(batch)*g.Nx*g.Nyc;
  std::vector<cuComplex> in(n);
  for (size_t i = 0; i < n; i++) in[i] = random_value(0x7373ULL + i);
  cuComplex* f = nullptr;
  ASSERT_EQ(cudaMalloc(&f, sizeof(cuComplex)*n), cudaSuccess);
  up(f, in);
  const unsigned int blocks = static_cast<unsigned int>(blocks_covering(element_count(batch, g.Nx/2 + 1),
                                                                        ky0_project_threads));
  ky0_hermitian_project <<< blocks, ky0_project_threads >>> (f, static_cast<size_t>(batch));
  ASSERT_EQ(cudaGetLastError(), cudaSuccess);
  const std::vector<cuComplex> out = down(f, n);
  const std::vector<cuComplex> want = project_host(in, batch, g.Nx, g.Nyc);
  size_t ky_pos_changed = 0, ky0_wrong = 0, not_hermitian = 0, ky0_changed = 0;
  for (int b = 0; b < batch; b++)
    for (int ix = 0; ix < g.Nx; ix++)
      for (int iy = 0; iy < g.Nyc; iy++) {
        const size_t i = (static_cast<size_t>(b)*g.Nx + ix)*g.Nyc + iy;
        if (iy > 0) { ky_pos_changed += !same_bits(out[i], in[i]); continue; }
        ky0_wrong += !same_bits(out[i], want[i]);
        ky0_changed += !same_bits(out[i], in[i]);
        const cuComplex m = out[(static_cast<size_t>(b)*g.Nx + (g.Nx - ix) % g.Nx)*g.Nyc];
        not_hermitian += !(out[i].x == m.x && out[i].y == -m.y);
      }
  EXPECT_EQ(ky_pos_changed, 0u) << "a ky > 0 entry changed";
  EXPECT_EQ(ky0_wrong, 0u) << "a ky = 0 entry is not (f(kx) + conj f(-kx))/2";
  EXPECT_EQ(not_hermitian, 0u) << "the ky = 0 column is not Hermitian";
  EXPECT_GT(ky0_changed, 0u) << "the random ky = 0 column was left as it was";
  for (int b = 0; b < batch; b++) {
    EXPECT_EQ(out[static_cast<size_t>(b)*g.Nx*g.Nyc].y, 0.f);
    EXPECT_EQ(out[(static_cast<size_t>(b)*g.Nx + g.Nx/2)*g.Nyc].y, 0.f);
  }
  // the projected spectra are a fixed point, bit for bit
  ky0_hermitian_project <<< blocks, ky0_project_threads >>> (f, static_cast<size_t>(batch));
  const std::vector<cuComplex> again = down(f, n);
  size_t moved = 0;
  for (size_t i = 0; i < n; i++) moved += !same_bits(again[i], out[i]);
  EXPECT_EQ(moved, 0u) << "a second projection changed the projected spectra";
  ASSERT_EQ(cudaFree(f), cudaSuccess);
}

TEST(Fs51rKy0, ProjectionKeepsHermitianValues)
{
  Deck d(make_deck(NX, NY, NTHETA, 4, false, false));  // sets the kernel's nx, nyc; NX even: kx = Nx/2 self-conjugate
  const Grids& g = *d.grids;
  ASSERT_EQ(g.Nx, 16);
  const int batch = 3;
  const size_t n = static_cast<size_t>(batch)*g.Nx*g.Nyc;
  const auto at = [&](int b, int ix, int iy) { return (static_cast<size_t>(b)*g.Nx + ix)*g.Nyc + iy; };
  // A natively Hermitian ky = 0 column, f(-kx) = conj f(kx) in value, by pair representative i = 1 .. 7 (j = 16 - i):
  //   i = 1, 4, 7  Im (+0, +0)              (-kx: Im -> -0.0f)
  //   i = 2, 5     Im (-0, -0)              (+kx: Im -> +0.0f)
  //   i = 3        Re (+0, -0), Im (y, -y)  (-kx: Re -> +0.0f)
  //   i = 6        random (y, -y)           (kept)
  // and the self-conjugate kx = 0, 8 with Im +0 (Im -> -0.0f). 8 sign changes per spectrum; every other bit is kept.
  enum class Flip { none, im_neg, im_pos, re_pos };
  std::vector<cuComplex> in(n);
  std::vector<Flip> flip(n, Flip::none);
  for (size_t i = 0; i < n; i++) in[i] = random_value(0x9595ULL + i);
  for (int b = 0; b < batch; b++)
    for (int i = 0; i <= g.Nx/2; i++) {
      const int j = (g.Nx - i) % g.Nx;
      const cuComplex v = in[at(b, i, 0)];
      if (i == j) {
        in[at(b, i, 0)] = make_cuComplex(v.x, 0.f);
        flip[at(b, i, 0)] = Flip::im_neg;
      } else if (i % 3 == 1) {
        in[at(b, i, 0)] = make_cuComplex(v.x, 0.f);
        in[at(b, j, 0)] = make_cuComplex(v.x, 0.f);
        flip[at(b, j, 0)] = Flip::im_neg;
      } else if (i == 2 || i == 5) {
        in[at(b, i, 0)] = make_cuComplex(v.x, -0.f);
        in[at(b, j, 0)] = make_cuComplex(v.x, -0.f);
        flip[at(b, i, 0)] = Flip::im_pos;
      } else if (i == 3) {
        in[at(b, i, 0)] = make_cuComplex(0.f, v.y);
        in[at(b, j, 0)] = make_cuComplex(-0.f, -v.y);
        flip[at(b, j, 0)] = Flip::re_pos;
      } else {
        in[at(b, j, 0)] = make_cuComplex(v.x, -v.y);
      }
    }
  cuComplex* f = nullptr;
  ASSERT_EQ(cudaMalloc(&f, sizeof(cuComplex)*n), cudaSuccess);
  up(f, in);
  const unsigned int blocks = static_cast<unsigned int>(blocks_covering(element_count(batch, g.Nx/2 + 1),
                                                                        ky0_project_threads));
  ky0_hermitian_project <<< blocks, ky0_project_threads >>> (f, static_cast<size_t>(batch));
  ASSERT_EQ(cudaGetLastError(), cudaSuccess);
  const std::vector<cuComplex> out = down(f, n);
  ASSERT_EQ(cudaFree(f), cudaSuccess);
  size_t value_changed = 0, bits_wrong = 0, flips = 0;
  for (size_t k = 0; k < n; k++) {
    const cuComplex o = out[k], v = in[k];
    value_changed += !(o.x == v.x && o.y == v.y);
    cuComplex want = v;
    if (flip[k] == Flip::im_neg) want.y = -0.f;
    if (flip[k] == Flip::im_pos) want.y = 0.f;
    if (flip[k] == Flip::re_pos) want.x = 0.f;
    flips += flip[k] != Flip::none;
    bits_wrong += !same_bits(o, want);
  }
  EXPECT_EQ(value_changed, 0u) << "the projection changed the value of a Hermitian column's entry";
  EXPECT_EQ(bits_wrong, 0u) << "a bit differs from the exact rule: only the listed signs of zero may change";
  EXPECT_EQ(flips, static_cast<size_t>(batch)*8);
}

// max |a - b| / max |b|
double rel_max(const std::vector<float>& a, const std::vector<float>& b)
{
  double d = 0, m = 0;
  for (size_t i = 0; i < a.size(); i++) {
    d = std::max(d, static_cast<double>(std::fabs(a[i] - b[i])));
    m = std::max(m, static_cast<double>(std::fabs(b[i])));
  }
  return d/m;
}

double max_abs(const std::vector<float>& a)
{
  double m = 0;
  for (float x : a) m = std::max(m, static_cast<double>(std::fabs(x)));
  return m;
}

bool bitwise(const std::vector<float>& a, const std::vector<float>& b)
{
  return a.size() == b.size() && std::memcmp(a.data(), b.data(), sizeof(float)*a.size()) == 0;
}

constexpr int C2R_NX = 192, C2R_NY = 128, C2R_NTHETA = 24;  // batch Nz: 24 x 192 = 4608 rows
constexpr double C2R_ROUNDOFF = 1e-6;  // P(i kx G) against i kx P(G): fp32 rounding of the same Hermitian input
constexpr double C2R_LEAK = 1e-3;      // the raw C2R's leak test 6 needs to see (round 1, A100: 6.87e-2)
constexpr long long SPIN_CYCLES = 200000000;  // about 0.1 s of GPU clock: holds s while dxC2R(G, out, s) is enqueued

__global__ void spin(long long cycles)
{
  const long long t0 = clock64();
  while (clock64() - t0 < cycles) {}
}

// device memory for n elements, freed at scope exit
template <class T>
struct DeviceArray {
  T* p = nullptr;
  explicit DeviceArray(size_t n) { EXPECT_EQ(cudaMalloc(&p, sizeof(T)*n), cudaSuccess); }
  ~DeviceArray() { EXPECT_EQ(cudaFree(p), cudaSuccess); }
  DeviceArray(const DeviceArray&) = delete;
  DeviceArray& operator=(const DeviceArray&) = delete;
};

// G random on GX's evolved modes of Nz compact (Naky, Nakx) planes; its ky = 0 column is not Hermitian
std::vector<cuComplex> evolved_state(const Grids& g, int slabs = 1)
{
  std::vector<cuComplex> G(static_cast<size_t>(g.NakyNakxNz)*slabs, make_cuComplex(0.f, 0.f));
  for (int iz = 0; iz < g.Nz*slabs; iz++)
    for (int iakx = 0; iakx < g.Nakx; iakx++)
      for (int iy = 0; iy < g.Naky; iy++)
        if (iy > 0 || iakx > 0)
          G[compact_at(g, iy, iakx, iz)] = random_value(0x8484ULL + padded_at(g, iy, fft_kx(g, iakx), iz));
  return G;
}

// One GradPerp configuration of test 5: slabs (l, m) slabs per call (batch Nz slabs); exb: ExB shear (phasefac_exb);
// instance_stream: GradPerp bound to a non-blocking stream that a spin kernel holds before every call
struct GradPerpCase {
  const char* name;
  bool callbacks, ntft, exb, instance_stream;
  int slabs;
};

void check_grad_perp(const GradPerpCase& c)
{
  const std::string config = c.name;
  SCOPED_TRACE(config);
  Deck d(make_deck(C2R_NX, C2R_NY, C2R_NTHETA, 2, c.callbacks, c.ntft, c.exb));
  const Grids& g = *d.grids;
  ASSERT_EQ(d.pars.use_fft_callbacks, c.callbacks);
  ASSERT_EQ(g.phasefac_exb != nullptr, c.exb);
  ASSERT_LE(c.slabs, g.Nl*g.Nm);
  const int batch = g.Nz*c.slabs;
  const size_t spec = static_cast<size_t>(g.NxNycNz)*c.slabs, real = static_cast<size_t>(g.NxNyNz)*c.slabs;
  const size_t state = static_cast<size_t>(g.NakyNakxNz)*c.slabs;
  cudaStream_t inst = 0;
  if (c.instance_stream) {
    ASSERT_EQ(cudaStreamCreateWithFlags(&inst, cudaStreamNonBlocking), cudaSuccess);
  }
  GradPerp gp(&d.pars, d.grids.get(), batch, spec, inst);  // tmp: the padded spectra

  const std::vector<cuComplex> G = evolved_state(g, c.slabs);
  const std::vector<cuComplex> PG = pack_host(project_host(pad_host(G, g, batch), batch, g.Nx, g.Nyc), g, batch);
  DeviceArray<cuComplex> dG(state), dPG(state);
  DeviceArray<float> out(real);
  up(dG.p, G);
  up(dPG.p, PG);

  const auto run = [&](void (GradPerp::*f)(cuComplex*, float*), cuComplex* in) {
    if (c.instance_stream) spin <<< 1, 1, 0, inst >>> (SPIN_CYCLES);
    (gp.*f)(in, out.p);
    std::vector<float> r = down(out.p, real);
    EXPECT_TRUE(all_finite(r));
    return r;
  };
  if (!c.ntft) {
    const std::vector<float> c2r = run(&GradPerp::C2R, dG.p), c2r_p = run(&GradPerp::C2R, dPG.p);
    EXPECT_TRUE(bitwise(c2r, c2r_p)) << "C2R(G) != C2R(P G): rel " << rel_max(c2r, c2r_p);
    const std::vector<float> dy = run(&GradPerp::dyC2R, dG.p), dy_p = run(&GradPerp::dyC2R, dPG.p);
    EXPECT_TRUE(bitwise(dy, dy_p)) << "dyC2R(G) != dyC2R(P G): rel " << rel_max(dy, dy_p);
    EXPECT_GT(max_abs(dy), 0.0);
  }
  const std::vector<float> dx = run(&GradPerp::dxC2R, dG.p), dx_p = run(&GradPerp::dxC2R, dPG.p);
  record("dx_rel_" + config, rel_max(dx, dx_p));
  if (c.callbacks && !c.ntft) EXPECT_TRUE(bitwise(dx, dx_p)) << "dxC2R(G) != dxC2R(P G): rel " << rel_max(dx, dx_p);
  else                        EXPECT_LE(rel_max(dx, dx_p), C2R_ROUNDOFF) << "dxC2R(G) against dxC2R(P G)";
  EXPECT_GT(max_abs(dx), 0.0);

  // the stream overload on a second, non-blocking stream s, held by a spin kernel: work it put on the instance's
  // stream instead of s would run before the pad or multiply it must follow
  cudaStream_t s;
  ASSERT_EQ(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking), cudaSuccess);
  spin <<< 1, 1, 0, s >>> (SPIN_CYCLES);
  ASSERT_EQ(cudaGetLastError(), cudaSuccess);
  gp.dxC2R(dG.p, out.p, s);
  ASSERT_EQ(cudaStreamSynchronize(s), cudaSuccess);
  ASSERT_EQ(cudaStreamDestroy(s), cudaSuccess);
  const std::vector<float> dx_s = down(out.p, real);
  EXPECT_TRUE(bitwise(dx_s, dx)) << "dxC2R(G, out, s) != dxC2R(G, out): rel " << rel_max(dx_s, dx);

  // G is not changed
  const std::vector<cuComplex> G_after = down(dG.p, state);
  EXPECT_EQ(std::memcmp(G_after.data(), G.data(), sizeof(cuComplex)*state), 0) << "GradPerp changed its input";
  if (c.instance_stream) {
    ASSERT_EQ(cudaStreamDestroy(inst), cudaSuccess);
  }
}

TEST(Fs51rKy0, GradPerpC2rReadsHermitianKy0)
{
  // name, callbacks, ntft, exb, instance stream, slabs
  check_grad_perp({"linked_cb0", false, false, false, false, 1});
  check_grad_perp({"linked_cb1", true, false, false, false, 1});
  check_grad_perp({"ntft_cb0", false, true, false, false, 1});
  check_grad_perp({"linked_cb0_slabs4", false, false, false, false, 4});  // Nz Nl Nm = 96: the production batch
  check_grad_perp({"ntft_cb0_slabs4", false, true, false, false, 4});
  check_grad_perp({"exb_cb0", false, false, true, false, 1});              // ikxstar_kernel
  check_grad_perp({"exb_cb1", true, false, true, false, 1});               // the i_kxstar load callback
  check_grad_perp({"linked_cb0_stream", false, false, false, true, 1});    // GradPerp on a non-default stream
  check_grad_perp({"linked_cb1_stream", true, false, false, true, 1});
}

// The plan GradPerp builds for C2R (grad_perp.cu: cufftCreate, then cufftMakePlanMany with dims {Nx, Ny},
// CUFFT_C2R, batch), with no projection, applied to padded spectra: pG, G's padded expansion, and PpG = P pG
struct RawC2r { std::vector<float> G, PG; };

RawC2r raw_c2r(const Grids& g, int batch, const std::vector<cuComplex>& pG, const std::vector<cuComplex>& PpG)
{
  const size_t spec = static_cast<size_t>(g.NxNycNz), real = static_cast<size_t>(g.NxNyNz);
  cufftHandle plan;
  int dims[2] = {g.Nx, g.Ny};
  size_t work_size = 0;
  EXPECT_EQ(cufftCreate(&plan), CUFFT_SUCCESS);
  EXPECT_EQ(cufftMakePlanMany(plan, 2, dims, NULL, 1, 0, NULL, 1, 0, CUFFT_C2R, batch, &work_size), CUFFT_SUCCESS);
  DeviceArray<cuComplex> tmp(spec);
  DeviceArray<float> out(real);
  const auto exec = [&](const std::vector<cuComplex>& in) {
    up(tmp.p, in);  // the C2R overwrites its input: a fresh copy each time
    EXPECT_EQ(cufftExecC2R(plan, tmp.p, out.p), CUFFT_SUCCESS);
    return down(out.p, real);
  };
  RawC2r r{exec(pG), exec(PpG)};
  EXPECT_EQ(cufftDestroy(plan), CUFFT_SUCCESS);
  return r;
}

TEST(Fs51rKy0, GradPerpRemovesTheRawC2rLeak)
{
  Deck d(make_deck(C2R_NX, C2R_NY, C2R_NTHETA, 2, false, false));
  const Grids& g = *d.grids;
  const int batch = g.Nz;
  const size_t spec = static_cast<size_t>(g.NxNycNz), real = static_cast<size_t>(g.NxNyNz);
  GradPerp gp(&d.pars, d.grids.get(), batch, spec);  // tmp: the padded spectra
  const std::vector<cuComplex> G = evolved_state(g);
  const std::vector<cuComplex> pG = pad_host(G, g, batch);

  const RawC2r raw = raw_c2r(g, batch, pG, project_host(pG, batch, g.Nx, g.Nyc));
  ASSERT_TRUE(all_finite(raw.G) && all_finite(raw.PG));
  const double leak = rel_max(raw.G, raw.PG);
  record("raw_c2r_leak", leak);
  if (leak <= C2R_LEAK) {
    const std::string why = "the raw 2-D C2R (cufftMakePlanMany, dims {" + std::to_string(g.Nx) + ", " +
                            std::to_string(g.Ny) + "}, CUFFT_C2R, batch " + std::to_string(batch) +
                            ") does not add the anti-Hermitian part of its ky = 0 column to the real field: rel " +
                            std::to_string(leak) + " <= 1e-3";
    const char* require = std::getenv("FS51R_REQUIRE_RAW_LEAK");
    if (require != nullptr && (std::strcmp(require, "1") == 0 || std::strcmp(require, "true") == 0)) {
      FAIL() << why << ", and FS51R_REQUIRE_RAW_LEAK is " << require;
    }
    GTEST_SKIP() << why;
  }

  DeviceArray<cuComplex> dG(static_cast<size_t>(g.NakyNakxNz));
  DeviceArray<float> out(real);
  up(dG.p, G);
  gp.C2R(dG.p, out.p);
  const std::vector<float> c2r = down(out.p, real);
  ASSERT_TRUE(all_finite(c2r));
  record("c2r_vs_raw_projected", rel_max(c2r, raw.PG));
  record("c2r_vs_raw", rel_max(c2r, raw.G));
  EXPECT_LE(rel_max(c2r, raw.PG), C2R_ROUNDOFF) << "GradPerp::C2R(G) is not the raw C2R of P G";
  EXPECT_GT(rel_max(c2r, raw.G), C2R_LEAK) << "GradPerp::C2R(G) carries the raw C2R's leak";
}

}  // namespace

int main(int argc, char* argv[]) {
  ::testing::InitGoogleTest(&argc, argv);
  MPI_Init(&argc, &argv);
  const int status = RUN_ALL_TESTS();
  MPI_Finalize();
  return status;
}
