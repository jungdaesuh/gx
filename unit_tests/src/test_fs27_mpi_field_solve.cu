// FS-27: Solver_GK::fieldSolve with use_NCCL = false (the host MPI reduction over pinned nbar) on 2 or 4 ranks, against
// references on the same moments (a smooth function of the global species, Hermite and Laguerre indices and the mode):
//   on 2 ranks
//   1. SpeciesSplitElectromagneticBitwiseNccl: two kinetic species, one per rank, phi, apar, bpar: every rank's fields
//      are bit for bit the NCCL path's (both sum the same two partial moments, and a + b = b + a);
//   2. HermiteSplitElectrostaticEqualsNccl: one species with Boltzmann electrons, nhermite 4, two moments per rank: phi
//      equals the NCCL path's as numbers (the MPI sum adds the m_lo > 0 rank's zeros, which can turn a -0 into +0);
//   on 2 and on 4 ranks
//   3. HermiteSplitOneMomentPerRankElectromagneticEqualsOneRank: one kinetic species, electromagnetic, nhermite = the
//      rank count, so every rank owns one Hermite moment and the parallel current (m = 1) is computed on the rank
//      after the m = 0 one. Reference: the same solve on one rank (each rank builds it on MPI_COMM_SELF from the same
//      deck and moments). Every moment sum has one nonzero term, so phi, apar, bpar must equal it as numbers. The NCCL
//      path cannot be the reference here: it reduces only the m = 0 ranks (FOLLOWUPS draft FS-27-b); the line
//      FS27B_INFO reports its apar beside the one-rank solve's;
//   on 4 ranks
//   4. SpeciesAndHermiteSplitElectromagneticMatchesOneRank: two kinetic species and nhermite 2 on 4 ranks (2 species
//      blocks of 2 Hermite ranks, one moment each). Reference: the one-rank solve, within 1e-4 of each field's largest
//      magnitude (the one-rank solve adds the second species' Laguerre terms onto the first species' density, the
//      split sums two finished partials: a few float roundings apart, while a dropped species or current is wrong by
//      that field's whole size).
// Every case requires nonzero reference fields, so equal zero fields cannot pass; a case for the other rank count is
// skipped (GTEST_SKIP), so the lane's inventory is exact for each count. The base's MPI path summed a buffer nothing
// wrote and copied it over nbar: its fields are zero. A reduction that keeps only the m = 0 ranks (the NCCL path's
// pattern) passes cases 1 and 2 and fails 3 and 4. Each rank prints its RUNTIME_GPU_BIND line (runtime_gpu_bind.h).
// Run this standalone binary on 2 or 4 MPI ranks, one GPU each; Grids initializes real NCCL communicators.
#include <unistd.h>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <system_error>
#include <vector>
#include "gtest/gtest.h"
#include "parameters.h"
#include "grids.h"
#include "geometry.h"
#include "fields.h"
#include "moments.h"
#include "solver.h"
#include "runtime_gpu_bind.h"

namespace {

class DeckFile {
 public:
  explicit DeckFile(const std::string& body, int rank)
  {
    std::string dir_template = (std::filesystem::temp_directory_path() /
                                ("gx_test_fs27_r" + std::to_string(rank) + "_XXXXXX")).string();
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

struct Deck {
  int nhermite;
  int kinetic_species;    // 1 (an ion) or 2 (an ion and an electron)
  bool electromagnetic;   // beta 0.01 with apar and bpar; else electrostatic with Boltzmann electrons (one species)
};

std::string make_deck(const Deck& d)
{
  const std::string species = d.kinetic_species == 2
    ? "[species]\n z = [1.0, -1.0]\n mass = [1.0, 2.7e-4]\n dens = [1.0, 1.0]\n temp = [1.0, 1.0]\n"
      " tprim = [2.5, 2.2]\n fprim = [0.9, 0.9]\n vnewk = [0.0, 0.0]\n type = [\"ion\", \"electron\"]\n"
    : "[species]\n z = [1.0]\n mass = [1.0]\n dens = [1.0]\n temp = [1.0]\n"
      " tprim = [2.5]\n fprim = [0.9]\n vnewk = [0.0]\n type = [\"ion\"]\n";
  const std::string closure = d.electromagnetic
    ? "[Boltzmann]\n add_Boltzmann_species = false\n[Physics]\n beta = 0.01\n fapar = 1.0\n fbpar = 1.0\n"
    : "[Boltzmann]\n add_Boltzmann_species = true\n Boltzmann_type = \"electrons\"\n tau_fac = 1.0\n";
  return std::string("[Dimensions]\n ntheta = 8\n nperiod = 1\n ny = 8\n nx = 8\n") +
         " nhermite = " + std::to_string(d.nhermite) + "\n nlaguerre = 3\n nspecies = " +
         std::to_string(d.kinetic_species) + "\n"
         "[Domain]\n y0 = 10.0\n x0 = 10.0\n boundary = \"linked\"\n"
         "[Time]\n dt = 0.04\n nstep = 10\n"
         "[Initialization]\n"
         "[Geometry]\n geo_option = \"s-alpha\"\n qinp = 1.4\n shat = 0.8\n" +
         species + closure +
         "[Diagnostics]\n nwrite = 10\n fluxes = false\n omega = false\n fields = false\n moments = false\n"
         " free_energy = false\n";
}

// Interior planes: a smooth function of the global species, Hermite and Laguerre indices and the mode; ghosts: finite
// values the solve must not read.
void fill_moments(MomentsG* g, const Grids& grids, int is_glob)
{
  const size_t s = static_cast<size_t>(grids.NakyNakxNz);
  const int planes = grids.Nm + 2*grids.m_ghost;
  std::vector<cuComplex> h(s*grids.Nl*planes);
  for (int p = 0; p < planes; ++p) {
    const int m_glob = grids.m_lo + p - grids.m_ghost;
    for (int l = 0; l < grids.Nl; ++l)
      for (size_t k = 0; k < s; ++k) {
        const float arg = 0.37f*static_cast<float>(k) + 1.3f*m_glob + 0.7f*l + 2.1f*is_glob;
        h[(static_cast<size_t>(p)*grids.Nl + l)*s + k] = make_cuComplex(0.1f*std::sin(arg), 0.07f*std::cos(1.1f*arg));
      }
  }
  checkCuda(cudaMemcpy(g->Gghost(), h.data(), h.size()*sizeof(cuComplex), cudaMemcpyHostToDevice));
}

std::vector<cuComplex> to_host(const cuComplex* d, size_t n)
{
  std::vector<cuComplex> h(n);
  checkCuda(cudaMemcpy(h.data(), d, n*sizeof(cuComplex), cudaMemcpyDeviceToHost));
  return h;
}

struct HostFields {
  std::vector<cuComplex> phi, apar, bpar;  // apar, bpar empty when electrostatic
};

struct Layout {
  int nprocs_s, nprocs_m, Nspecies, Nm;
};

// Every species' moments on this Grids, then one field solve per path in `use_nccl` (true: NCCL, false: host MPI); the
// device constants are this Grids', so every object is built and released inside this call.
std::vector<HostFields> solve(char* deck, int iproc, int nprocs, MPI_Comm comm, const std::vector<bool>& use_nccl,
                              Layout* layout)
{
  Parameters pars(iproc, nprocs, comm);
  pars.get_nml_vars(deck);
  Grids grids(&pars);
  *layout = {grids.nprocs_s, grids.nprocs_m, grids.Nspecies, grids.Nm};
  S_alpha_geo geo(&pars, &grids);
  std::vector<MomentsG*> G;
  for (int is = 0; is < grids.Nspecies; ++is) {
    G.push_back(new MomentsG(&pars, &grids, is + grids.is_lo));
    fill_moments(G.back(), grids, is + grids.is_lo);
  }
  const size_t n = static_cast<size_t>(grids.NakyNakxNz);
  std::vector<HostFields> out;
  for (const bool nccl : use_nccl) {
    pars.use_NCCL = nccl;
    Fields f(&pars, &grids, false);
    Solver_GK solver(&pars, &grids, &geo);
    if (!nccl && nprocs > 1) EXPECT_FALSE(solver.field_solve_capturable());
    solver.fieldSolve(G.data(), &f);
    checkCuda(cudaDeviceSynchronize());
    out.push_back({to_host(f.phi, n), pars.fapar > 0. ? to_host(f.apar, n) : std::vector<cuComplex>(),
                   pars.fbpar > 0. ? to_host(f.bpar, n) : std::vector<cuComplex>()});
  }
  for (MomentsG* g : G) delete g;
  return out;
}

float largest(const std::vector<cuComplex>& v)
{
  float m = 0.f;
  for (const cuComplex& c : v) m = std::fmax(m, std::fmax(std::fabs(c.x), std::fabs(c.y)));
  return m;
}

// Equal bit for bit, as numbers (+0 == -0), or within tol of the reference's largest magnitude (tol > 0)
enum class Match { bitwise, numbers, close };

void compare(const char* field, const char* reference, const std::vector<cuComplex>& ref,
             const std::vector<cuComplex>& mpi, Match match, int rank, float tol = 0.f)
{
  ASSERT_EQ(ref.size(), mpi.size()) << field;
  const float scale = largest(ref);
  EXPECT_GT(scale, 0.f) << "rank " << rank << ": the " << reference << " " << field << " is zero (the case tests nothing)";
  int differ = 0;
  float worst = 0.f;
  for (size_t i = 0; i < ref.size(); ++i) {
    const float err = std::fmax(std::fabs(ref[i].x - mpi[i].x), std::fabs(ref[i].y - mpi[i].y));
    worst = std::fmax(worst, err);
    const bool same = match == Match::bitwise ? std::memcmp(&ref[i], &mpi[i], sizeof(cuComplex)) == 0
                    : match == Match::numbers ? (ref[i].x == mpi[i].x && ref[i].y == mpi[i].y)
                                              : err <= tol*scale;
    if (!same && ++differ <= 3) {
      ADD_FAILURE() << "rank " << rank << ": " << field << "[" << i << "] " << reference << " (" << ref[i].x << ", "
                    << ref[i].y << "), use_NCCL = false (" << mpi[i].x << ", " << mpi[i].y << ")";
    }
  }
  EXPECT_EQ(differ, 0) << "rank " << rank << ": " << field << " elements where use_NCCL = false differs from the "
                       << reference << " ("
                       << (match == Match::bitwise ? "bit for bit" : match == Match::numbers ? "as numbers" : "close")
                       << "); largest difference " << worst << " against the reference's largest magnitude " << scale;
}

void compare_all(const char* reference, const HostFields& ref, const HostFields& mpi, Match match, int rank,
                 float tol = 0.f)
{
  compare("phi", reference, ref.phi, mpi.phi, match, rank, tol);
  ASSERT_EQ(ref.apar.size(), mpi.apar.size());
  ASSERT_EQ(ref.bpar.size(), mpi.bpar.size());
  if (!ref.apar.empty()) compare("apar", reference, ref.apar, mpi.apar, match, rank, tol);
  if (!ref.bpar.empty()) compare("bpar", reference, ref.bpar, mpi.bpar, match, rank, tol);
}

int world_rank() { int r; MPI_Comm_rank(MPI_COMM_WORLD, &r); return r; }
int world_size() { int n; MPI_Comm_size(MPI_COMM_WORLD, &n); return n; }

// cases 1 and 2: the MPI path against NCCL on the same split
void mpi_matches_nccl(const Deck& d, Match match)
{
  const int rank = world_rank(), ranks = world_size();
  if (ranks != 2) GTEST_SKIP() << "a 2-rank case";
  DeckFile file(make_deck(d), rank);
  Layout split{};
  const std::vector<HostFields> f = solve(file.name(), rank, ranks, MPI_COMM_WORLD, {true, false}, &split);
  if (d.kinetic_species == 2) {
    ASSERT_EQ(split.nprocs_s, 2);
    ASSERT_EQ(split.Nspecies, 1);
  } else {
    ASSERT_EQ(split.nprocs_m, 2);
    ASSERT_EQ(split.Nm, d.nhermite/2);
  }
  compare_all("NCCL", f[0], f[1], match, rank);
}

// cases 3 and 4: the MPI path (and, for information, NCCL) on the split against the one-rank solve
void mpi_matches_one_rank(const Deck& d, const Layout& want, Match match, float tol, const char* label)
{
  const int rank = world_rank(), ranks = world_size();
  DeckFile file(make_deck(d), rank);
  Layout split{}, one{};
  const std::vector<HostFields> f = solve(file.name(), rank, ranks, MPI_COMM_WORLD, {false, true}, &split);
  ASSERT_EQ(split.nprocs_s, want.nprocs_s);
  ASSERT_EQ(split.nprocs_m, want.nprocs_m);
  ASSERT_EQ(split.Nspecies, want.Nspecies);
  ASSERT_EQ(split.Nm, want.Nm) << "every rank must own one Hermite moment";
  const std::vector<HostFields> ref = solve(file.name(), 0, 1, MPI_COMM_SELF, {true}, &one);
  ASSERT_EQ(one.Nm, d.nhermite);
  compare_all("one-rank solve", ref[0], f[0], match, rank, tol);
  if (rank == 0) {
    float diff = 0.f;
    for (size_t i = 0; i < ref[0].apar.size(); ++i)
      diff = std::fmax(diff, std::fmax(std::fabs(ref[0].apar[i].x - f[1].apar[i].x),
                                       std::fabs(ref[0].apar[i].y - f[1].apar[i].y)));
    std::printf("FS27B_INFO case=%s ranks=%d one_rank_apar_max=%.6e nccl_apar_max=%.6e mpi_apar_max=%.6e "
                "nccl_apar_largest_difference_from_one_rank=%.6e\n", label, ranks, largest(ref[0].apar),
                largest(f[1].apar), largest(f[0].apar), diff);
    std::fflush(stdout);
  }
}

TEST(Fs27MpiFieldSolve, SpeciesSplitElectromagneticBitwiseNccl) { mpi_matches_nccl({4, 2, true}, Match::bitwise); }
TEST(Fs27MpiFieldSolve, HermiteSplitElectrostaticEqualsNccl) { mpi_matches_nccl({4, 1, false}, Match::numbers); }
TEST(Fs27MpiFieldSolve, HermiteSplitOneMomentPerRankElectromagneticEqualsOneRank)
{
  const int ranks = world_size();
  if (ranks != 2 && ranks != 4) GTEST_SKIP() << "a 2- or 4-rank case";
  mpi_matches_one_rank({ranks, 1, true}, {1, ranks, 1, 1}, Match::numbers, 0.f, "hermite_one_moment_per_rank");
}
TEST(Fs27MpiFieldSolve, SpeciesAndHermiteSplitElectromagneticMatchesOneRank)
{
  if (world_size() != 4) GTEST_SKIP() << "a 4-rank case";
  mpi_matches_one_rank({2, 2, true}, {2, 2, 1, 1}, Match::close, 1e-4f, "species_and_hermite");
}

} // namespace

int main(int argc, char* argv[])
{
  MPI_Init(&argc, &argv);
  ::testing::InitGoogleTest(&argc, argv);
  MPI_Comm node_comm;
  int local_rank;
  MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, 0, MPI_INFO_NULL, &node_comm);
  MPI_Comm_rank(node_comm, &local_rank);
  MPI_Comm_free(&node_comm);
  int visible_devices;
  checkCuda(cudaGetDeviceCount(&visible_devices));
  checkCuda(cudaSetDevice(visible_devices == 1 ? 0 : local_rank));
  print_runtime_gpu_bind(world_rank());
  const int local_status = RUN_ALL_TESTS();
  int global_status;
  MPI_Allreduce(&local_status, &global_status, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
  MPI_Finalize();
  return global_status;
}
