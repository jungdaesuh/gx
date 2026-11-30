// GPU test (googletest, own main with MPI; a STANDALONE_TESTS binary: make test_nlps_split, then run it on two ranks
// with one GPU each, e.g. srun -n2 --gpus=2 ./test_nlps_split) of Nonlinear_GK::nlps and nlps_add on FusedNL's
// electromagnetic path (C3: the A_par flutter formed in real space) across a Hermite split, as the time steppers call
// them. Ported from gx-notes ab/C3/scripts/nlps_check.cu, which compares two builds; here the oracles are in the build.
//
// Deck: s-alpha, linked, Nx 64, Ny 96, Nz 16, Nl 4, Nm 8; one kinetic species, the electrons (vt 60.86), with
// Boltzmann ions; beta 1e-3 (fapar 1, fbpar 0). At two ranks the Hermite moments split (4 per rank, m_ghost 2) and
// G's ghost planes are exchanged by NCCL, MomentsG::sync; the fused term reads moments m_lo - 1 and m_up there.
// Inputs: G, G0, phi and A_par random Hermitian spectra on the evolved modes, the same seed on every rank; each rank
// takes its moments of the global G and G0.
//
// SplitMatchesUnsplit (two or four ranks): the split run, its ghost exchange by NCCL (use_NCCL asserted: the delayed
// event below is syncNCCL's), then the same global problem unsplit on every process
// (Parameters(0, 1, MPI_COMM_SELF)). Before each of nlps(G) -> Gres and nlps_add(G, c1 = 0.3, G0, c2 = 0.7) -> Gnew,
// the split run sets G's ghost planes to NaN, queues a 100 ms spin on G's syncStream and calls G.sync(): the exchange,
// and the event it records (finished_sync), complete long after the fused term's work is queued, so a read of the
// ghost planes not ordered after that event reads NaN. Required: every interior element of the rank's Gres and Gnew
// equals, bit for bit, the unsplit run's element of the same global moment (the fused term of a split equals its
// unsplit term word for word at even local Nm; C3 IMPLEMENTATION.md, gate S).
// StageCoefficients (any rank count, the unsplit run): Gnew == rk_arith::ax2(scaled2(0.3, 0.7), G0, Gres) on every
// interior element, bit for bit: FusedNL's stage store (rk_arith::nl_add_onto_zero of the value nlps stores), with the
// coefficients in their order. c1 = c2 = 1 would hide a swap.
// Seeded mutants (gx-notes ab/C3/scripts/mutate.py): no_ghost_wait (FusedNL::brackets drops the wait for the exchange)
// must fail SplitMatchesUnsplit; swap_stage (nlps_add passes c2, c1) must fail StageCoefficients.
#include "gtest/gtest.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>
#include <unistd.h>
#include <mpi.h>

#include "parameters.h"
#include "grids.h"
#include "geometry.h"
#include "fields.h"
#include "moments.h"
#include "nonlinear.h"
#include "nl_fused.h"
#include "rk_stage_arith.h"

namespace {

constexpr double kC1 = 0.3, kC2 = 0.7;
constexpr unsigned long long kExchangeDelayNs = 100000000ull;  // 100 ms

std::string deck()
{
  return "[Dimensions]\n ntheta = 16\n nperiod = 1\n ny = 96\n nx = 64\n nhermite = 8\n nlaguerre = 4\n nspecies = 1\n"
         "[Domain]\n y0 = 10.0\n boundary = \"linked\"\n"
         "[Physics]\n beta = 1e-3\n fbpar = 0.0\n nonlinear_mode = true\n"
         "[Time]\n dt = 0.01\n nstep = 1\n scheme = \"rk3\"\n"
         "[Geometry]\n geo_option = \"s-alpha\"\n"
         "[species]\n z = [-1.0]\n mass = [2.7e-4]\n dens = [1.0]\n temp = [1.0]\n tprim = [3.0]\n fprim = [1.0]\n"
         " vnewk = [0.0]\n type = [\"electron\"]\n"
         "[Boltzmann]\n add_Boltzmann_species = true\n Boltzmann_type = \"ions\"\n tau_fac = 1.0\n";
}

// the global problem, interleaved complex floats: G and G0 (ky + Naky (kx + Nakx (z + Nz (l + Nl m)))), phi and A_par
// (ky + Naky (kx + Nakx z))
struct Problem {
  int nx, nakx, naky, nz, nl, nm;
  std::vector<float> G, G0, phi, apar;
  size_t moment() const { return (size_t) naky*nakx*nz*nl; }  // complex elements per Hermite moment
};

uint64_t lcg_state;
float urand()
{
  lcg_state = lcg_state*6364136223846793005ull + 1442695040888963407ull;
  return (float) ((lcg_state >> 40)*(1.0/16777216.0)) - 0.5f;
}

// random Hermitian spectrum on the evolved modes of nslab slabs; (0, 0) zeroed
std::vector<float> spectrum(const Problem& p, size_t nslab)
{
  const int kxmax = p.nakx/2;
  std::vector<float> f(2*(size_t) p.naky*p.nakx*nslab, 0.f);
  for (size_t s = 0; s < nslab; s++)
    for (int iakx = 0; iakx < p.nakx; iakx++) {
      for (int k = 0; k < p.naky; k++) {
        if ((iakx == 0 && k == 0) || (k == 0 && iakx > kxmax)) continue;
        const size_t i = k + p.naky*(iakx + (size_t) p.nakx*s);
        f[2*i] = urand(); f[2*i + 1] = urand();
        if (k == 0) {
          const size_t j = p.naky*((p.nakx - iakx) + (size_t) p.nakx*s);
          f[2*j] = f[2*i]; f[2*j + 1] = -f[2*i + 1];
        }
      }
    }
  return f;
}

Problem make_problem(const Grids& g)
{
  Problem p{g.Nx, g.Nakx, g.Naky, g.Nz, g.Nl, g.Nm_glob, {}, {}, {}, {}};
  lcg_state = 20261112ull;
  p.phi = spectrum(p, p.nz);
  p.apar = spectrum(p, p.nz);
  p.G = spectrum(p, (size_t) p.nz*p.nl*p.nm);
  p.G0 = spectrum(p, (size_t) p.nz*p.nl*p.nm);
  return p;
}

#if defined(__HIPCC__)
// holds the device for ticks of wall_clock64() (the device's constant-rate clock), one thread
__global__ void spin_ticks(unsigned long long ticks)
{
  const unsigned long long t0 = wall_clock64();
  while (wall_clock64() - t0 < ticks) __builtin_amdgcn_s_sleep(127);
}

// holds stream's device for ns nanoseconds; wall_clock64() counts at hipDeviceAttributeWallClockRate kHz
void launch_spin_ns(unsigned long long ns, cudaStream_t stream)
{
  int device = 0, khz = 0;
  checkCuda(cudaGetDevice(&device));
  checkCuda(hipDeviceGetAttribute(&khz, hipDeviceAttributeWallClockRate, device));
  spin_ticks<<<1, 1, 0, stream>>>(ns*static_cast<unsigned long long>(khz)/1000000ull);
}
#else
// holds the device for ns nanoseconds (globaltimer), one thread
__global__ void spin_ns(unsigned long long ns)
{
  unsigned long long t0, t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
  do {
    __nanosleep(1000);
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  } while (t - t0 < ns);
}

void launch_spin_ns(unsigned long long ns, cudaStream_t stream) { spin_ns<<<1, 1, 0, stream>>>(ns); }
#endif

// one run's results: the rank's interior moments [m_lo, m_lo + nm) of Gres (nlps) and Gnew (nlps_add)
struct Result {
  bool fused = false, use_nccl = false;
  float fapar = 0.f, vt = 0.f;
  int m_lo = 0, nm = 0, m_ghost = 0;
  std::vector<float> res, gnew;
};

// the deck of this process, in a temporary directory removed with the object
struct Deck {
  std::filesystem::path dir;
  std::string stem;
  Deck()
  {
    std::string t = (std::filesystem::temp_directory_path() / "gx_test_nlps_split_XXXXXX").string();
    dir = mkdtemp(t.data());
    stem = (dir / "deck").string();
    std::ofstream(stem + ".in") << deck();
  }
  ~Deck() { std::filesystem::remove_all(dir); }
};

// nlps and nlps_add of the problem on this process's share (iproc of nprocs on comm); split runs delay the exchange
Result run(int iproc, int nprocs, MPI_Comm comm, const Problem* given, Problem* made)
{
  Deck d;
  Parameters pars(iproc, nprocs, comm);
  pars.get_nml_vars(d.stem.data());
  Grids grids(&pars);
  S_alpha_geo geo(&pars, &grids);
  Result out;
  out.fused = FusedNL::supported(&pars, &grids);
  out.use_nccl = pars.use_NCCL;
  out.fapar = pars.fapar;
  out.m_lo = grids.m_lo;
  out.nm = grids.Nm;
  out.m_ghost = grids.m_ghost;
  if (made) *made = make_problem(grids);
  const Problem& p = given ? *given : *made;
  Fields f(&pars, &grids);
  checkCuda(cudaMemcpy(f.phi, p.phi.data(), sizeof(float)*p.phi.size(), cudaMemcpyHostToDevice));
  checkCuda(cudaMemcpy(f.apar, p.apar.data(), sizeof(float)*p.apar.size(), cudaMemcpyHostToDevice));
  Nonlinear_GK nl(&pars, &grids, &geo);
  MomentsG G(&pars, &grids, 0), Gres(&pars, &grids, 0), Gscratch(&pars, &grids, 0), G0(&pars, &grids, 0),
           Gnew(&pars, &grids, 0);
  out.vt = G.species->vt;
  const size_t mom = p.moment(), local = mom*grids.Nm;
  checkCuda(cudaMemcpy(G.G(), p.G.data() + 2*mom*grids.m_lo, sizeof(cuComplex)*local, cudaMemcpyHostToDevice));
  checkCuda(cudaMemcpy(G0.G(), p.G0.data() + 2*mom*grids.m_lo, sizeof(cuComplex)*local, cudaMemcpyHostToDevice));
  // the stepper's exchange before each call; with ghosts, NaN planes first and the exchange held back by a spin
  const auto exchange = [&]() {
    if (grids.m_ghost > 0) {
      const size_t ghost_bytes = sizeof(cuComplex)*mom*grids.m_ghost;
      checkCuda(cudaMemset(G.Gghost(0, 0), 0xff, ghost_bytes));
      checkCuda(cudaMemset(G.Gghost(0, grids.m_ghost + grids.Nm), 0xff, ghost_bytes));
      launch_spin_ns(kExchangeDelayNs, G.syncStream);
      checkCuda(cudaGetLastError());
    }
    G.sync();
  };
  exchange();
  nl.nlps(&G, &f, &Gres);
  exchange();
  nl.nlps_add(&G, &f, &Gscratch, kC1, &G0, kC2, &Gnew);
  checkCuda(cudaDeviceSynchronize());
  out.res.resize(2*local);
  out.gnew.resize(2*local);
  checkCuda(cudaMemcpy(out.res.data(), Gres.G(), sizeof(cuComplex)*local, cudaMemcpyDeviceToHost));
  checkCuda(cudaMemcpy(out.gnew.data(), Gnew.G(), sizeof(cuComplex)*local, cudaMemcpyDeviceToHost));
  return out;
}

// words of a that differ from b[offset + i], bit for bit; the first one reported
size_t differing_words(const std::vector<float>& a, const std::vector<float>& b, size_t offset, const char* what)
{
  size_t n = 0;
  for (size_t i = 0; i < a.size(); i++) {
    if (std::memcmp(&a[i], &b[offset + i], sizeof(float)) == 0) continue;
    if (n++ == 0) std::printf("  %s: first differing word %zu: %.9g against %.9g\n", what, i, a[i], b[offset + i]);
  }
  return n;
}

// Gnew against the host recipe from Gres and G0, bit for bit
size_t stage_mismatches(const Result& r, const Problem& p)
{
  const rk_arith::Scaled2 add = rk_arith::scaled2(kC1, kC2);
  const size_t offset = 2*p.moment()*r.m_lo;
  size_t n = 0;
  for (size_t i = 0; i < r.gnew.size(); i++) {
    const float want = rk_arith::ax2(add, p.G0[offset + i], r.res[i]);
    if (std::memcmp(&want, &r.gnew[i], sizeof(float)) == 0) continue;
    if (n++ == 0) std::printf("  stage store: first differing word %zu: %.9g, recipe %.9g\n", i, r.gnew[i], want);
  }
  return n;
}

int rank_of(MPI_Comm c) { int r; MPI_Comm_rank(c, &r); return r; }
int size_of(MPI_Comm c) { int s; MPI_Comm_size(c, &s); return s; }

}  // namespace

TEST(NlpsSplit, StageCoefficients)
{
  Problem p;
  const Result u = run(0, 1, MPI_COMM_SELF, nullptr, &p);
  ASSERT_TRUE(u.fused) << "FusedNL does not support the deck: the test would not reach the fused path";
  ASSERT_GT(u.fapar, 0.f);
  EXPECT_EQ(stage_mismatches(u, p), 0u) << "Gnew != ax2(scaled2(" << kC1 << ", " << kC2 << "), G0, Gres)";
}

TEST(NlpsSplit, SplitMatchesUnsplit)
{
  const int nprocs = size_of(MPI_COMM_WORLD), iproc = rank_of(MPI_COMM_WORLD);
  if (nprocs == 1) GTEST_SKIP() << "needs a Hermite split: run on two (or four) ranks, one GPU each";
  ASSERT_TRUE(nprocs == 2 || nprocs == 4) << "Nm 8 over nprocs ranks must leave an even local Nm";
  Problem p;
  const Result s = run(iproc, nprocs, MPI_COMM_WORLD, nullptr, &p);
  const Result u = run(0, 1, MPI_COMM_SELF, &p, nullptr);
  ASSERT_TRUE(s.fused && u.fused) << "FusedNL does not support the deck";
  ASSERT_TRUE(s.use_nccl) << "the split must exchange G's ghosts by NCCL, whose finished_sync the test holds back";
  ASSERT_GT(s.fapar, 0.f);
  ASSERT_EQ(s.nm, p.nm/nprocs);
  ASSERT_EQ(s.m_ghost, 2);
  std::printf("rank %d of %d: moments [%d, %d), vt %.6g, exchange held back %llu ns\n", iproc, nprocs, s.m_lo,
              s.m_lo + s.nm, s.vt, kExchangeDelayNs);
  const size_t offset = 2*p.moment()*s.m_lo;
  EXPECT_EQ(differing_words(s.res, u.res, offset, "nlps"), 0u) << "split nlps != unsplit, rank " << iproc;
  EXPECT_EQ(differing_words(s.gnew, u.gnew, offset, "nlps_add"), 0u) << "split nlps_add != unsplit, rank " << iproc;
  EXPECT_EQ(stage_mismatches(s, p), 0u) << "split stage store, rank " << iproc;
}

int main(int argc, char** argv)
{
  ::testing::InitGoogleTest(&argc, argv);
  MPI_Init(&argc, &argv);
  int ndev = 0;
  checkCuda(cudaGetDeviceCount(&ndev));
  checkCuda(cudaSetDevice(rank_of(MPI_COMM_WORLD) % ndev));
  const int failed = RUN_ALL_TESTS() != 0;
  int any = 0;  // the exit status of every rank: a failure on any rank
  MPI_Allreduce(&failed, &any, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
  MPI_Finalize();
  return any;
}
