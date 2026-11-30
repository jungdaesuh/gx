// GPU tests of two stock-GX leaks (gx-notes ab/GUARDS), each failing at the base (4e46c141) and passing with the fix.
// The binary is linked with -Xlinker --wrap for cudaMalloc, cudaFree, cudaStreamCreateWithFlags and cudaStreamDestroy
// (unit_tests/Makefile; CUDA only), so every call of libgx.a goes through the wrappers below, which track each handle
// created while tracking until a release of that handle succeeds.
//   Fs31.GradParallelLinkedDestroysItsClassStreams: constructing and destroying a GradParallelLinked creates at least
//     one stream (one per chain class) and successfully destroys every stream it created, each by its handle.
//   Fs60.LinearHBHyperFreesWhatItAllocates: the device allocations a Linear_GK leaves behind after its destructor (not
//     successfully freed) are the same in number with HB_hyper = true as with HB_hyper = false (measured after a
//     warm-up construction of each, and again without HB_hyper afterwards), and no free of them fails, so the HB_hyper
//     block frees everything it allocates (at the base it leaks its first vol_fac and s01).
#include <unistd.h>
#include <cerrno>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <set>
#include <stdexcept>
#include <string>
#include <system_error>
#include "gtest/gtest.h"
#include "mpi.h"
#include "parameters.h"
#include "grids.h"
#include "geometry.h"
#include "linear.h"
#include "grad_parallel.h"
#include "ncdf.h"

namespace {
// Every handle created while tracking, kept until a release of it succeeds; a failed release of a tracked handle is
// counted and keeps the handle live, so a leak cannot be hidden by an extra call that fails
bool g_tracking = false;
std::set<void*> g_live;                // device allocations made while tracking and not successfully freed since
std::set<cudaStream_t> g_live_streams; // streams created while tracking and not successfully destroyed since
long g_streams_created = 0, g_streams_destroyed = 0, g_failed_releases = 0;
}  // namespace

extern "C" {
cudaError_t __real_cudaMalloc(void** p, size_t bytes);
cudaError_t __real_cudaFree(void* p);
cudaError_t __real_cudaStreamCreateWithFlags(cudaStream_t* s, unsigned int flags);
cudaError_t __real_cudaStreamDestroy(cudaStream_t s);

cudaError_t __wrap_cudaMalloc(void** p, size_t bytes)
{
  const cudaError_t e = __real_cudaMalloc(p, bytes);
  if (g_tracking && e == cudaSuccess) g_live.insert(*p);
  return e;
}
cudaError_t __wrap_cudaFree(void* p)
{
  const cudaError_t e = __real_cudaFree(p);
  if (g_live.count(p)) {
    if (e == cudaSuccess) g_live.erase(p);
    else ++g_failed_releases;
  }
  return e;
}
cudaError_t __wrap_cudaStreamCreateWithFlags(cudaStream_t* s, unsigned int flags)
{
  const cudaError_t e = __real_cudaStreamCreateWithFlags(s, flags);
  if (g_tracking && e == cudaSuccess) {
    ++g_streams_created;
    g_live_streams.insert(*s);
  }
  return e;
}
cudaError_t __wrap_cudaStreamDestroy(cudaStream_t s)
{
  const cudaError_t e = __real_cudaStreamDestroy(s);
  if (g_live_streams.count(s)) {
    if (e == cudaSuccess) {
      g_live_streams.erase(s);
      ++g_streams_destroyed;
    } else {
      ++g_failed_releases;
    }
  }
  return e;
}
}

namespace {

class DeckFile {
 public:
  explicit DeckFile(const std::string& body) {
    std::string dir_template = (std::filesystem::temp_directory_path() / "gx_test_guards_leaks_XXXXXX").string();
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

std::string make_deck(bool hb_hyper)
{
  return std::string("[Dimensions]\n ntheta = 8\n nperiod = 1\n ny = 16\n nx = 16\n nhermite = 4\n nlaguerre = 2\n"
                     " nspecies = 1\n"
                     "[Domain]\n y0 = 10.0\n boundary = \"linked\"\n"
                     "[Physics]\n nonlinear_mode = false\n beta = 0.0\n"
                     "[Time]\n dt = 0.05\n nstep = 4\n"
                     "[Initialization]\n ikpar_init = 0\n init_field = \"density\"\n init_amp = 1.0e-3\n"
                     "[Dissipation]\n hypercollisions = true\n HB_hyper = ") + (hb_hyper ? "true" : "false") + "\n"
         "[Geometry]\n geo_option = \"s-alpha\"\n qinp = 1.4\n shat = 0.8\n"
         "[species]\n z = [1.0]\n mass = [1.0]\n dens = [1.0]\n temp = [1.0]\n tprim = [2.49]\n fprim = [0.8]\n"
         " vnewk = [0.0]\n type = [\"ion\"]\n"
         "[Boltzmann]\n add_Boltzmann_species = true\n Boltzmann_type = \"electrons\"\n tau_fac = 1.0\n";
}

struct LeakDeck {
  DeckFile deck;
  Parameters pars;
  Grids* grids;
  S_alpha_geo* geo;
  explicit LeakDeck(bool hb_hyper) : deck(make_deck(hb_hyper)), pars(0, 1, MPI_COMM_WORLD)
  {
    pars.get_nml_vars(deck.name());
    grids = new Grids(&pars);
    geo = new S_alpha_geo(&pars, grids);
  }
  ~LeakDeck() { delete geo; delete grids; }
};

// The device allocations a Linear_GK construction and destruction leave behind
size_t linear_leftovers(bool hb_hyper)
{
  LeakDeck run(hb_hyper);
  EXPECT_EQ(run.pars.HB_hyper, hb_hyper);
  g_live.clear();
  g_failed_releases = 0;
  g_tracking = true;
  { Linear_GK linear(&run.pars, run.grids, run.geo); }
  g_tracking = false;
  EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  EXPECT_EQ(g_failed_releases, 0) << "a cudaFree of an allocation Linear_GK made failed";
  return g_live.size();
}

TEST(Fs31, GradParallelLinkedDestroysItsClassStreams)
{
  LeakDeck run(false);
  g_streams_created = g_streams_destroyed = g_failed_releases = 0;
  g_live_streams.clear();
  g_tracking = true;
  { GradParallelLinked linked(&run.pars, run.grids); }
  g_tracking = false;
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  RecordProperty("streams_created", static_cast<int>(g_streams_created));
  RecordProperty("streams_destroyed", static_cast<int>(g_streams_destroyed));
  EXPECT_GT(g_streams_created, 0) << "no class stream was created";
  EXPECT_EQ(g_failed_releases, 0) << "a cudaStreamDestroy of a stream GradParallelLinked created failed";
  EXPECT_TRUE(g_live_streams.empty()) << "~GradParallelLinked left " << g_live_streams.size()
                                      << " of its streams not destroyed";
  EXPECT_EQ(g_streams_destroyed, g_streams_created) << "~GradParallelLinked destroyed " << g_streams_destroyed
                                                    << " of the " << g_streams_created << " streams it created";
}

TEST(Fs60, LinearHBHyperFreesWhatItAllocates)
{
  // warm-up of both constructions: one-time allocations of the library (or of the HB_hyper block's first use) are not
  // the destructor's
  linear_leftovers(false);
  linear_leftovers(true);
  const size_t without = linear_leftovers(false), with_hb = linear_leftovers(true), without_again = linear_leftovers(false);
  RecordProperty("leftovers_without_HB_hyper", static_cast<int>(without));
  RecordProperty("leftovers_with_HB_hyper", static_cast<int>(with_hb));
  RecordProperty("leftovers_without_HB_hyper_again", static_cast<int>(without_again));
  ASSERT_EQ(without, without_again) << "the measurement is not repeatable without HB_hyper";
  EXPECT_EQ(with_hb, without) << "Linear_GK with HB_hyper leaves " << with_hb - without
                              << " more device allocations behind than without it";
}

}  // namespace

int main(int argc, char* argv[])
{
  ::testing::InitGoogleTest(&argc, argv);
  MPI_Init(&argc, &argv);
  gx_init_file_io();
  const int status = RUN_ALL_TESTS();
  MPI_Finalize();
  return status;
}
