// GPU tests of stock-GX setup and bounds defects (gx-notes ab/GUARDS): each test fails at the base (4e46c141) and
// passes with the fix, but Fs69b, a refusal both builds make. The lane runs each test alone (--gtest_filter), since a
// base failure can leave a sticky CUDA error that would fail the tests after it.
//   Fs55Fs56.SummandsReadOnlyHeldPlanes: the flux, heating and moment summands of the rank holding m = 0, on G buffers
//     of nhermite 1, 2 and 3 (unsplit) and of one moment per rank (nhermite 4, two ghost planes), followed by four
//     planes of NaN: every output is finite (nothing past G is read) and equal to that of a fully held reference, the
//     same moments on one rank with the moments past nhermite zero-extended to m = 3 (the truncation). With A_par = 0 the
//     one-moment-per-rank layout equals the reference that holds the real m = 3 plane: the m = 3 coefficient is
//     exactly zero there. Controls: nhermite 8, and one moment per rank with A_par != 0 (setup's refused case), which
//     must differ from the reference.
//   Fs57.NoFieldsZeroesPhiOnly: no_fields = true on an electromagnetic deck (fapar = fbpar = 1): fieldSolve zeroes
//     phi and nothing after it (three NakyNakxNz complex values of canary after phi keep their bytes).
//   Fs72.SolverWithoutPhiFactorSolves: fphi = 0: Solver_GK constructs and fieldSolve runs without a CUDA error and
//     gives phi = 0.
//   Fs32.UuidPrintKeepsDecimal: uuid_print leaves std::cout printing integers in decimal.
//   Fs28.CallbackFallbackOnEveryRank: use_fft_callbacks = true on a grid with a class of 127 links (nx 190, jtwist 1):
//     GradParallelLinked turns the callbacks off on every rank. Run it on two ranks with one GPU each (srun -n 2
//     --gpus-per-task=1); on one rank it checks rank 0 only, which the base already does.
//   Fs69b.ChainWordRefusalStopsSetup: GradParallelLinked's setup (reserve_scratch, with the k_z operator) on a linked
//     grid whose class array passes 2^32 chain words but not Grids' limits (guards_fs69b_grid.h) stops the run with
//     FS-69's refusal (MPI_Abort, status 1, "largest chain word of a linked class"); the test fails if setup returns.
//     The lane requires the test's start line, a non-zero status and the refusal text.
#include <unistd.h>
#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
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
#include "solver.h"
#include "grad_parallel.h"
#include "device_funcs.h"
#include "kperp_min.h"
#include "ncdf.h"
#include "guards_fs69b_grid.h"

void uuid_print(cudaUUID_t a);  // run_gx.cu

namespace {

class DeckFile {
 public:
  explicit DeckFile(const std::string& body) {
    std::string dir_template = (std::filesystem::temp_directory_path() / "gx_test_guards_XXXXXX").string();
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

const std::string ION_ELECTRON =
    "[species]\n z = [1.0, -1.0]\n mass = [1.0, 2.7e-4]\n dens = [1.0, 1.0]\n temp = [1.0, 1.0]\n"
    " tprim = [2.49, 2.49]\n fprim = [0.8, 0.8]\n vnewk = [0.0, 0.0]\n type = [\"ion\", \"electron\"]\n"
    "[Boltzmann]\n add_Boltzmann_species = false\n";
const std::string ION_BOLTZMANN_ELECTRONS =
    "[species]\n z = [1.0]\n mass = [1.0]\n dens = [1.0]\n temp = [1.0]\n tprim = [2.49]\n fprim = [0.8]\n"
    " vnewk = [0.0]\n type = [\"ion\"]\n"
    "[Boltzmann]\n add_Boltzmann_species = true\n Boltzmann_type = \"electrons\"\n tau_fac = 1.0\n";

// A linear s-alpha deck on a small linked grid; extra: lines appended to their sections by the caller
std::string make_deck(int nx, int ny, int nhermite, int nspecies, const std::string& domain,
                      const std::string& physics, const std::string& extra, const std::string& species)
{
  return "[Dimensions]\n ntheta = 8\n nperiod = 1\n ny = " + std::to_string(ny) + "\n nx = " + std::to_string(nx) +
         "\n nhermite = " + std::to_string(nhermite) + "\n nlaguerre = 2\n nspecies = " + std::to_string(nspecies) +
         "\n"
         "[Domain]\n y0 = 10.0\n boundary = \"linked\"\n" + domain +
         "[Physics]\n nonlinear_mode = false\n" + physics +
         "[Time]\n dt = 0.05\n nstep = 4\n"
         "[Initialization]\n ikpar_init = 0\n init_field = \"density\"\n init_amp = 1.0e-3\n"
         "[Dissipation]\n hypercollisions = false\n"
         "[Geometry]\n geo_option = \"s-alpha\"\n qinp = 1.4\n shat = 0.8\n" + extra + species;
}

template <typename T>
std::vector<T> to_host(const T* d, size_t n)
{
  std::vector<T> h(n);
  EXPECT_EQ(cudaMemcpy(h.data(), d, sizeof(T) * n, cudaMemcpyDeviceToHost), cudaSuccess);
  return h;
}

template <typename T>
T* to_device(const std::vector<T>& h)
{
  T* d = nullptr;
  EXPECT_EQ(cudaMalloc(&d, sizeof(T) * h.size()), cudaSuccess);
  EXPECT_EQ(cudaMemcpy(d, h.data(), sizeof(T) * h.size(), cudaMemcpyHostToDevice), cudaSuccess);
  return d;
}

// Deterministic values in [-1, 1) (a 32-bit LCG), so that every run of the test sees the same inputs
class Lcg {
 public:
  explicit Lcg(uint32_t seed) : s_(seed) {}
  float next() { s_ = 1664525u * s_ + 1013904223u; return static_cast<float>(s_ >> 8) / 8388608.f - 1.f; }

 private:
  uint32_t s_;
};

std::vector<cuComplex> complex_values(size_t n, Lcg& r)
{
  std::vector<cuComplex> v(n);
  for (cuComplex& c : v) c = make_cuComplex(r.next(), r.next());
  return v;
}

// ---------------------------------------------------------------------------------------------------------------
// Fs55Fs56: the summands on G buffers laid out as Grids lays them out (nm + 2 m_ghost Hermite planes of nl Laguerre
// planes of NakyNakxNz points, the kernels' g at the first owned plane), followed by kPastPlanes Hermite planes of NaN.
// kPastPlanes = 4 covers every read of m <= 3 past the planes. Global Hermite moment m has the same values in every
// buffer (hermite_plane), so a layout's outputs can be compared with a fully held reference.

constexpr int kNx = 4, kNy = 4, kNz = 8, kNl = 2, kPastPlanes = 4;
// the highest Hermite moment the summands read (heat_flux_summand's m = 3; include/hermite_planes_m0.h, which this test
// does not include, so that it also builds on the base's include/)
constexpr int kSummandReach = 3;

struct HermiteLayout {
  const char* name;
  int nm_glob;
  int nm;           // owned moments of the rank holding m = 0
  int m_ghost;
  bool apar;        // A_par nonzero (false: A_par = 0, as fieldSolve leaves it where it does not solve it)
  bool exact;       // the outputs must equal the fully held reference's (false: the refused case, as a control)
};

const std::vector<HermiteLayout> LAYOUTS = {
    {"unsplit_nhermite1", 1, 1, 0, true, true},
    {"unsplit_nhermite2", 2, 2, 0, true, true},
    {"unsplit_nhermite3", 3, 3, 0, true, true},
    {"one_moment_per_rank_nhermite4_apar0", 4, 1, 2, false, true},
    {"one_moment_per_rank_nhermite4_apar_refused", 4, 1, 2, true, false},
    {"control_unsplit_nhermite8", 8, 8, 0, true, true},
};

// The fully held layout a layout's outputs must equal: every global moment 0 .. max(nm_glob, 4) - 1 held on one rank
HermiteLayout reference_of(const HermiteLayout& L)
{
  const int nm = std::max(L.nm_glob, kSummandReach + 1);
  return {"reference", nm, nm, 0, L.apar, true};
}

struct SummandInputs {
  int naky, nakx, n;  // n = NakyNakxNz
  float *ky, *flxJac, *kperp2;
  cuComplex *phi, *apar, *bpar, *phi_old, *apar_old, *bpar_old;
  specie sp;
};

// The values of global Hermite moment m (all nl Laguerre planes) of the buffers of one seed
std::vector<cuComplex> hermite_plane(size_t plane, uint32_t seed, int m)
{
  Lcg r(seed + 7919u * static_cast<uint32_t>(m + 16));
  return complex_values(plane, r);
}

// One G buffer of layout L on the rank holding m = 0, followed by kPastPlanes planes of NaN; g() points at the first
// owned plane. Global moment m is hermite_plane(m) where m < data_nm_glob (the moments that exist in the run) and zero
// above (the truncation), so the reference of a layout of nhermite < 4 holds its moments zero-extended to m = 3.
class GBuffer {
 public:
  GBuffer(const HermiteLayout& L, int data_nm_glob, int n, uint32_t seed)
      : plane_(static_cast<size_t>(n) * kNl), ghost_(L.m_ghost)
  {
    const int planes = L.nm + 2 * L.m_ghost;
    std::vector<cuComplex> h(plane_ * (planes + kPastPlanes), make_cuComplex(std::nanf(""), std::nanf("")));
    for (int j = 0; j < planes; ++j) {
      const int m = j - L.m_ghost;  // m_lo = 0
      const std::vector<cuComplex> v = m < data_nm_glob ? hermite_plane(plane_, seed, m)
                                                        : std::vector<cuComplex>(plane_, make_cuComplex(0.f, 0.f));
      std::copy(v.begin(), v.end(), h.begin() + plane_ * j);
    }
    d_ = to_device(h);
  }
  ~GBuffer() { cudaFree(d_); }
  GBuffer(const GBuffer&) = delete;
  GBuffer& operator=(const GBuffer&) = delete;
  cuComplex* g() const { return d_ + plane_ * ghost_; }

 private:
  size_t plane_;
  int ghost_;
  cuComplex* d_;
};

// The outputs of every summand that reads Hermite planes on the rank holding m = 0 of layout L, as floats, in a fixed
// order; the moments that exist are those of data_nm_glob
std::vector<float> run_summands(const SummandInputs& in, const HermiteLayout& L, int data_nm_glob)
{
  // the device constants of the layout's rank holding m = 0 (m_lo = 0)
  setdev_constants(kNx, kNy, kNy / 2 + 1, kNz, 1, L.nm, kNl, 1, 1, 0, 1, 0, L.nm, L.m_ghost, L.nm_glob);
  const GBuffer g(L, data_nm_glob, in.n, 7u), g_old(L, data_nm_glob, in.n, 11u);
  const dim3 block(4, 4, 4), grid((in.naky + 3) / 4, (in.nakx + 3) / 4, (kNz + 3) / 4);
  float* real_out = nullptr;
  cuComplex* complex_out = nullptr;
  EXPECT_EQ(cudaMalloc(&real_out, sizeof(float) * in.n), cudaSuccess);
  EXPECT_EQ(cudaMalloc(&complex_out, sizeof(cuComplex) * in.n), cudaSuccess);
  std::vector<float> all;
  const auto take_real = [&]() {
    const std::vector<float> h = to_host(real_out, in.n);
    all.insert(all.end(), h.begin(), h.end());
  };
  const auto take_complex = [&]() {
    for (const cuComplex& c : to_host(complex_out, in.n)) { all.push_back(c.x); all.push_back(c.y); }
  };
  const specie& sp = in.sp;
  heat_flux_summand<<<grid, block>>>(real_out, in.phi, in.apar, in.bpar, g.g(), in.ky, in.flxJac, in.kperp2, sp.rho2,
                                     sp.nt, sp.vt, sp.tz);
  take_real();
  heat_flux_ES_summand<<<grid, block>>>(real_out, in.phi, g.g(), in.ky, in.flxJac, in.kperp2, sp.rho2, sp.nt, sp.vt);
  take_real();
  heat_flux_Apar_summand<<<grid, block>>>(real_out, in.apar, g.g(), in.ky, in.flxJac, in.kperp2, sp.rho2, sp.nt, sp.vt);
  take_real();
  heat_flux_Bpar_summand<<<grid, block>>>(real_out, in.bpar, g.g(), in.ky, in.flxJac, in.kperp2, sp.rho2, sp.nt, sp.tz);
  take_real();
  particle_flux_summand<<<grid, block>>>(real_out, in.phi, in.apar, in.bpar, g.g(), in.ky, in.flxJac, in.kperp2,
                                         sp.rho2, sp.dens, sp.vt, sp.tz);
  take_real();
  particle_flux_Apar_summand<<<grid, block>>>(real_out, in.apar, g.g(), in.ky, in.flxJac, in.kperp2, sp.rho2, sp.dens,
                                              sp.vt, sp.tz);
  take_real();
  turbulent_heating_summand<<<grid, block>>>(real_out, in.phi, in.apar, in.bpar, in.phi_old, in.apar_old, in.bpar_old,
                                             g.g(), g_old.g(), in.flxJac, in.kperp2, sp, 0.05f);
  take_real();
  calc_upar_bar<<<grid, block>>>(complex_out, g.g(), in.apar, in.kperp2, sp);
  take_complex();
  calc_T_bar<<<grid, block>>>(complex_out, g.g(), in.phi, in.bpar, in.kperp2, sp);
  take_complex();
  EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess) << L.name;
  cudaFree(real_out);
  cudaFree(complex_out);
  return all;
}

TEST(Fs55Fs56, SummandsReadOnlyHeldPlanes)
{
  const int naky = evolved_ky_count(kNy), nakx = evolved_kx_count(kNx), n = naky * nakx * kNz;
  Lcg r(3u);
  std::vector<float> ky(naky), flx(kNz), kperp2(n);
  for (int i = 0; i < naky; ++i) ky[i] = 0.1f * i;
  for (float& f : flx) f = 0.5f + 0.25f * r.next();
  for (float& f : kperp2) f = 0.5f + 0.5f * (r.next() + 1.f);
  SummandInputs in{naky, nakx, n, to_device(ky), to_device(flx), to_device(kperp2), nullptr, nullptr, nullptr,
                   nullptr, nullptr, nullptr, {}};
  in.phi = to_device(complex_values(n, r));
  in.bpar = to_device(complex_values(n, r));
  in.phi_old = to_device(complex_values(n, r));
  in.bpar_old = to_device(complex_values(n, r));
  const std::vector<cuComplex> apar_values = complex_values(n, r), apar_old_values = complex_values(n, r);
  const std::vector<cuComplex> zeros(n, make_cuComplex(0.f, 0.f));
  in.sp.rho2 = 0.5f; in.sp.nt = 1.f; in.sp.vt = 0.7071f; in.sp.tz = 1.f; in.sp.zt = 1.f; in.sp.nz = 1.f;
  in.sp.dens = 1.f;

  for (const HermiteLayout& L : LAYOUTS) {
    in.apar = to_device(L.apar ? apar_values : zeros);
    in.apar_old = to_device(L.apar ? apar_old_values : zeros);
    const std::vector<float> out = run_summands(in, L, L.nm_glob);
    const std::vector<float> ref = run_summands(in, reference_of(L), L.nm_glob);
    ASSERT_EQ(out.size(), ref.size());
    size_t nonfinite = 0, differ = 0;
    for (size_t i = 0; i < out.size(); ++i) {
      nonfinite += !std::isfinite(out[i]) || !std::isfinite(ref[i]);
      differ += !(out[i] == ref[i]);  // equal values (+0 == -0): the summands' zero-coefficient products may sign a 0
    }
    EXPECT_EQ(nonfinite, 0u) << L.name << ": a summand read the NaN planes past G (" << nonfinite << " of "
                             << out.size() << " outputs not finite)";
    if (L.exact) {
      EXPECT_EQ(differ, 0u) << L.name << ": " << differ << " of " << out.size()
                            << " outputs differ from the fully held reference with the moments past nhermite zero";
    } else {
      EXPECT_GT(differ, 0u) << L.name << ": with A_par the m = 3 plane matters, so this layout must differ from the "
                               "reference (the reason setup refuses it)";
    }
    cudaFree(in.apar);
    cudaFree(in.apar_old);
  }
  for (void* p : {static_cast<void*>(in.ky), static_cast<void*>(in.flxJac), static_cast<void*>(in.kperp2),
                  static_cast<void*>(in.phi), static_cast<void*>(in.bpar), static_cast<void*>(in.phi_old),
                  static_cast<void*>(in.bpar_old)})
    cudaFree(p);
}

// ---------------------------------------------------------------------------------------------------------------
// Fs57: no_fields = true on an electromagnetic deck; phi is swapped for a buffer of four NakyNakxNz complex values
TEST(Fs57, NoFieldsZeroesPhiOnly)
{
  DeckFile deck(make_deck(16, 16, 4, 2, "", " beta = 0.01\n fapar = 1.0\n fbpar = 1.0\n",
                          "[Forcing]\n no_fields = true\n", ION_ELECTRON));
  Parameters pars(0, 1, MPI_COMM_WORLD);
  pars.get_nml_vars(deck.name());
  ASSERT_TRUE(pars.no_fields);
  ASSERT_GT(pars.fapar, 0.f);
  ASSERT_GT(pars.fbpar, 0.f);
  Grids grids(&pars);
  S_alpha_geo geo(&pars, &grids);
  Fields fields(&pars, &grids);
  Solver_GK solver(&pars, &grids, &geo);
  const size_t n = grids.NakyNakxNz, bytes = sizeof(cuComplex) * 4 * n;
  unsigned char* guarded = nullptr;
  ASSERT_EQ(cudaMalloc(&guarded, bytes), cudaSuccess);
  ASSERT_EQ(cudaMemset(guarded, 0x5a, bytes), cudaSuccess);
  cuComplex* const phi = fields.phi;
  fields.phi = reinterpret_cast<cuComplex*>(guarded);
  solver.fieldSolve(nullptr, &fields);
  const cudaError_t solved = cudaDeviceSynchronize();
  fields.phi = phi;
  ASSERT_EQ(solved, cudaSuccess) << cudaGetErrorString(solved);
  const std::vector<unsigned char> h = to_host(guarded, bytes);
  cudaFree(guarded);
  const size_t phi_bytes = sizeof(cuComplex) * n;
  size_t phi_nonzero = 0, canary_changed = 0;
  for (size_t i = 0; i < phi_bytes; ++i) phi_nonzero += h[i] != 0;
  for (size_t i = phi_bytes; i < bytes; ++i) canary_changed += h[i] != 0x5a;
  EXPECT_EQ(phi_nonzero, 0u) << "phi not zeroed by the no_fields field solve";
  EXPECT_EQ(canary_changed, 0u) << "the no_fields field solve wrote " << canary_changed
                                << " bytes past phi's NakyNakxNz complex values";
}

// ---------------------------------------------------------------------------------------------------------------
// Fs72: fphi = 0 with Boltzmann electrons and with two kinetic species
TEST(Fs72, SolverWithoutPhiFactorSolves)
{
  for (const std::string& species : {ION_BOLTZMANN_ELECTRONS, ION_ELECTRON}) {
    const int nspecies = species == ION_ELECTRON ? 2 : 1;
    DeckFile deck(make_deck(16, 16, 4, nspecies, "", " beta = 0.0\n fphi = 0.0\n", "", species));
    Parameters pars(0, 1, MPI_COMM_WORLD);
    pars.get_nml_vars(deck.name());
    ASSERT_EQ(pars.fphi, 0.f);
    Grids grids(&pars);
    S_alpha_geo geo(&pars, &grids);
    Fields fields(&pars, &grids);
    Solver_GK solver(&pars, &grids, &geo);
    std::vector<std::unique_ptr<MomentsG>> moments;
    std::vector<MomentsG*> G;
    Lcg r(5u);
    for (int is = 0; is < grids.Nspecies; ++is) {
      moments.push_back(std::make_unique<MomentsG>(&pars, &grids, is));
      const std::vector<cuComplex> h = complex_values(static_cast<size_t>(grids.NakyNakxNz) * grids.Nmoms, r);
      ASSERT_EQ(cudaMemcpy(moments.back()->G(), h.data(), sizeof(cuComplex) * h.size(), cudaMemcpyHostToDevice),
                cudaSuccess);
      G.push_back(moments.back().get());
    }
    solver.fieldSolve(G.data(), &fields);
    const cudaError_t solved = cudaDeviceSynchronize();
    ASSERT_EQ(solved, cudaSuccess) << nspecies << " species: " << cudaGetErrorString(solved);
    size_t nonzero = 0;
    for (const cuComplex& c : to_host(fields.phi, grids.NakyNakxNz)) nonzero += c.x != 0.f || c.y != 0.f;
    EXPECT_EQ(nonzero, 0u) << nspecies << " species: phi is not 0 with fphi = 0";
  }
}

// ---------------------------------------------------------------------------------------------------------------
TEST(Fs32, UuidPrintKeepsDecimal)
{
  cudaUUID_t id;
  for (int i = 0; i < 16; ++i) id.bytes[i] = static_cast<char>(17 * i);
  testing::internal::CaptureStdout();
  uuid_print(id);
  std::cout << " " << 255 << std::flush;
  const std::string out = testing::internal::GetCapturedStdout();
  EXPECT_EQ(out.substr(out.size() - 4), " 255") << "after uuid_print, std::cout printed 255 as: " << out;
}

// ---------------------------------------------------------------------------------------------------------------
TEST(Fs28, CallbackFallbackOnEveryRank)
{
  int rank = 0, ranks = 1;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &ranks);
  // nx 190, ny 4: Nakx 127, Naky 2; jtwist 1 links the ky > 0 row into one chain of 127 links (a prime >= 127)
  DeckFile deck(make_deck(190, 4, 2 * ranks, 1, " jtwist = 1\n", " beta = 0.0\n", "[Expert]\n use_fft_callbacks = true\n",
                          ION_BOLTZMANN_ELECTRONS));
  Parameters pars(rank, ranks, MPI_COMM_WORLD);
  pars.get_nml_vars(deck.name());
  ASSERT_TRUE(pars.use_fft_callbacks);
  Grids grids(&pars);
  S_alpha_geo geo(&pars, &grids);
  ASSERT_EQ(pars.jtwist, 1);
  { GradParallelLinked linked(&pars, &grids); }
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  const int on = pars.use_fft_callbacks ? 1 : 0;
  int ranks_on = 0;
  MPI_Allreduce(&on, &ranks_on, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
  RecordProperty("ranks", ranks);
  EXPECT_EQ(on, 0) << "rank " << rank << " kept use_fft_callbacks on a class of 127 links";
  EXPECT_EQ(ranks_on, 0) << ranks_on << " of " << ranks << " ranks kept use_fft_callbacks";
}

// ---------------------------------------------------------------------------------------------------------------
// Fs69b: the chain-word refusal through GradParallelLinked's setup, as Linear_GK reaches it (reserve_scratch with the
// k_z operator's flows); no geometry or device array of the grid's size is made
TEST(Fs69b, ChainWordRefusalStopsSetup)
{
  DeckFile deck("[Dimensions]\n ntheta = " + std::to_string(kFs69bNtheta) + "\n nperiod = 1\n ny = " +
                std::to_string(kFs69bNy) + "\n nx = " + std::to_string(kFs69bNx) + "\n nhermite = " +
                std::to_string(kFs69bNhermite) + "\n nlaguerre = " + std::to_string(kFs69bNlaguerre) +
                "\n nspecies = 1\n"
                "[Domain]\n y0 = 10.0\n boundary = \"linked\"\n jtwist = " + std::to_string(kFs69bJtwist) + "\n"
                "[Physics]\n nonlinear_mode = false\n beta = 0.0\n"
                "[Time]\n dt = 0.05\n nstep = 1\n"
                "[Dissipation]\n hypercollisions = false\n"
                "[Geometry]\n geo_option = \"s-alpha\"\n qinp = 1.4\n shat = 0.8\n" + ION_BOLTZMANN_ELECTRONS);
  Parameters pars(0, 1, MPI_COMM_WORLD);
  pars.get_nml_vars(deck.name());
  ASSERT_EQ(pars.nz_in, kFs69bNtheta);
  ASSERT_EQ(pars.jtwist, kFs69bJtwist);
  Grids grids(&pars);
  ParallelFlows flows{};
  flows.kz_operator = true;
  PhaseCursor sizing;
  std::printf("Fs69b: GradParallelLinked::reserve_scratch on Nz %d, Nakx %d, Naky %d, Nl %d, Nm %d with the k_z operator\n",
              grids.Nz, grids.Nakx, grids.Naky, grids.Nl, grids.Nm);
  std::fflush(stdout);
  GradParallelLinked::reserve_scratch(&pars, &grids, flows, sizing);
  ADD_FAILURE() << "GradParallelLinked's setup returned (reserved " << sizing.used()
                << " bytes) on a class array whose largest chain word passes 2^32: the refusal's call is missing";
}

}  // namespace

int main(int argc, char* argv[])
{
  ::testing::InitGoogleTest(&argc, argv);
  MPI_Init(&argc, &argv);
  int iproc = 0, ndev = 0;
  MPI_Comm_rank(MPI_COMM_WORLD, &iproc);
  if (cudaGetDeviceCount(&ndev) == cudaSuccess && ndev > 0) {
    if (checkCuda(cudaSetDevice(iproc % ndev)) != cudaSuccess) {
      MPI_Abort(MPI_COMM_WORLD, 1);
      return 1;
    }
    int bound_dev = -1;
    cudaDeviceProp prop{};
    if (checkCuda(cudaGetDevice(&bound_dev)) != cudaSuccess ||
        checkCuda(cudaGetDeviceProperties(&prop, bound_dev)) != cudaSuccess) {
      MPI_Abort(MPI_COMM_WORLD, 1);
      return 1;
    }
#if !defined(__HIPCC__)
    const unsigned char* u = reinterpret_cast<const unsigned char*>(prop.uuid.bytes);
    std::printf(
        "RUNTIME_GPU_BIND rank=%d dev=%d name=%s uuid=GPU-%02x%02x%02x%02x-%02x%02x-%02x%02x-%02x%02x-%02x%02x%02x%02x%02x%02x\n",
        iproc, bound_dev, prop.name, u[0], u[1], u[2], u[3], u[4], u[5], u[6], u[7], u[8], u[9], u[10], u[11], u[12],
        u[13], u[14], u[15]);
#else
    std::printf("RUNTIME_GPU_BIND rank=%d dev=%d name=%s uuid=HIP-dev%d\n", iproc, bound_dev, prop.name, bound_dev);
#endif
    std::fflush(stdout);
  }
  gx_init_file_io();
  const int local_failed = (RUN_ALL_TESTS() != 0) ? 1 : 0;
  int any_failed = 0;
  MPI_Allreduce(&local_failed, &any_failed, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
  MPI_Finalize();
  return any_failed;
}
