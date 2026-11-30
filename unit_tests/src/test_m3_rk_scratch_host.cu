// Host-runnable contract test for perf item M3 (RK3 RhsScratch and RK4 non-ExB GStar shared across local species):
//   1. RungeKutta3 allocates 3*Nspecies + 1 MomentsG device buffers (not 4*Nspecies) for Nspecies in {1..4}, 0 for
//      Nspecies == 0, aliases RhsScratch[0..Nspecies-1] to a single species==nullptr MomentsG across stages 2 and 3 of
//      advance(), and destroys every buffer, stream, and event once with zero double-frees or leaks.
//   2. RungeKutta4 with ExBshear = false allocates 3*Nspecies + 1 MomentsG device buffers (0 for Nspecies == 0),
//      aliases GStar[0..Nspecies-1] to a single species==nullptr MomentsG across stages 2-4 of advance(), and destroys
//      every resource once even if pars.ExBshear is mutated before teardown.
//   3. RungeKutta4 with ExBshear = true allocates all 4*Nspecies MomentsG device buffers (0 for Nspecies == 0), passes
//      distinct per-species GStar[is] buffers (with species == &pars.species_h[is]) through stages 2-4 and stage-3
//      ExB::flow_shear_g_shift, and destroys every resource once.
//   4. Single-[Physics] TOML decks (matching test_m3_rk_scratch.cu) parse ExBshear, g_exb, beta, fapar, and fbpar.
//
// Interposes cudart/HIP runtime entry points (linked with -cudart shared) and uses real Parameters + Grids lifetimes
// (zero raw-byte FakeGridsHolder punning, zero MPI_Init background threads) with CUDA_VISIBLE_DEVICES="".
#include <unistd.h>
#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <set>
#include <stdexcept>
#include <string>
#include <system_error>
#include <vector>
#include "gtest/gtest.h"
#include "parameters.h"
#include "grids.h"
#include "moments.h"
#include "linear.h"
#include "nonlinear.h"
#include "solver.h"
#include "exb.h"
#include "timestepper.h"

#ifndef __CUDA_ARCH__
namespace {

struct CudaTracker {
  size_t malloc_calls = 0;
  size_t free_calls = 0;
  size_t invalid_frees = 0;
  size_t memset_calls = 0;
  size_t total_bytes_allocated = 0;
  std::set<void*> live_ptrs;
  std::set<cudaStream_t> live_streams;
  std::set<cudaEvent_t> live_events;
  size_t invalid_stream_destroys = 0;
  size_t invalid_event_destroys = 0;
  uintptr_t next_handle = 0x10000;
};

CudaTracker g_tracker;

struct TrackerBaseline {
  size_t malloc_calls;
  size_t total_bytes_allocated;
  size_t live_ptrs;
  size_t live_streams;
  size_t live_events;
};

TrackerBaseline snapshot_tracker() {
  return {g_tracker.malloc_calls, g_tracker.total_bytes_allocated, g_tracker.live_ptrs.size(),
          g_tracker.live_streams.size(), g_tracker.live_events.size()};
}

class DeckFile {
 public:
  explicit DeckFile(const std::string& body) {
    std::string dir_template = (std::filesystem::temp_directory_path() / "gx_test_m3_host_XXXXXX").string();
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

std::string species_block_for_count(int count) {
  const int n = count > 0 ? count : 1;
  auto repeat_list = [n](const char* first, const char* rest) {
    std::string out = "[";
    for (int i = 0; i < n; ++i) {
      if (i > 0) out += ", ";
      out += (i == 0 ? first : rest);
    }
    out += "]";
    return out;
  };
  return std::string("[species]\n") +
         " z = " + repeat_list("1.0", "-1.0") + "\n" +
         " mass = " + repeat_list("1.0", "2.7e-4") + "\n" +
         " dens = " + repeat_list("1.0", "1.0") + "\n" +
         " temp = " + repeat_list("1.0", "0.8") + "\n" +
         " tprim = " + repeat_list("2.5", "1.7") + "\n" +
         " fprim = " + repeat_list("0.9", "0.6") + "\n" +
         " vnewk = " + repeat_list("0.01", "0.02") + "\n" +
         " type = " + repeat_list("\"ion\"", "\"electron\"") + "\n" +
         "[Boltzmann]\n add_Boltzmann_species = false\n";
}

std::string make_host_deck(int nspecies, bool nonlinear_mode, const std::string& physics_extra) {
  const int deck_nspecies = nspecies > 0 ? nspecies : 1;
  return std::string("[Dimensions]\n ntheta = 4\n nperiod = 1\n ny = 4\n nx = 4\n nhermite = 4\n nlaguerre = 2\n") +
         " nspecies = " + std::to_string(deck_nspecies) + "\n"
         "[Domain]\n y0 = 10.0\n x0 = 10.0\n boundary = \"linked\"\n"
         "[Physics]\n nonlinear_mode = " + (nonlinear_mode ? "true\n" : "false\n") + physics_extra +
         "[Time]\n dt = 0.01\n fixed_dt = true\n nstep = 1\n"
         "[Initialization]\n ikpar_init = 0\n init_field = \"density\"\n init_amp = 1.0e-3\n"
         "[Forcing]\n"
         "[Geometry]\n geo_option = \"s-alpha\"\n qinp = 1.4\n shat = 0.8\n" +
         species_block_for_count(deck_nspecies);
}

struct RhsCall {
  MomentsG* gt;
  MomentsG* rhs;
};

class RecordingLinear : public Linear {
 public:
  std::vector<RhsCall> calls;
  void rhs(MomentsG* G, Fields*, MomentsG* GRhs, StepArg<double>, cudaStream_t) override {
    calls.push_back({G, GRhs});
  }
};

struct NlAddCall {
  MomentsG* g;
  MomentsG* g_res;
  MomentsG* g0;
  MomentsG* gnew;
};

class RecordingNonlinear : public Nonlinear {
 public:
  std::vector<std::pair<MomentsG*, MomentsG*>> nlps_calls;
  std::vector<NlAddCall> nlps_add_calls;
  void nlps(MomentsG* G, Fields*, MomentsG* G_res, cudaStream_t) override {
    nlps_calls.push_back({G, G_res});
  }
  void nlps_add(MomentsG* G, Fields*, MomentsG* G_res, StepArg<rk_arith::Scaled2>, MomentsG* G0, MomentsG* Gnew,
                cudaStream_t) override {
    nlps_add_calls.push_back({G, G_res, G0, Gnew});
  }
};

class NoopSolver : public Solver {
 public:
  size_t solve_calls = 0;
  void fieldSolve(MomentsG**, Fields*, cudaStream_t) override { solve_calls++; }
};

class RecordingExB : public ExB {
 public:
  size_t field_shifts = 0;
  std::vector<MomentsG*> g_shifts;
  bool flow_shear_shift(Fields*, double) override {
    field_shifts++;
    return true;
  }
  void flow_shear_g_shift(MomentsG* G) override {
    g_shifts.push_back(G);
  }
};

}  // namespace

#if defined(__HIPCC__)
extern "C" {

hipError_t hipGetDevice(int* device) {
  if (device) *device = 0;
  return hipSuccess;
}

hipError_t hipDeviceSynchronize(void) {
  return hipSuccess;
}

hipError_t hipMalloc(void** devPtr, size_t size) {
  void* p = std::malloc(size > 0 ? size : 1);
  if (!p) return hipErrorMemoryAllocation;
  *devPtr = p;
  g_tracker.malloc_calls++;
  g_tracker.total_bytes_allocated += size;
  g_tracker.live_ptrs.insert(p);
  return hipSuccess;
}

hipError_t hipMemset(void* devPtr, int value, size_t count) {
  if (devPtr && count > 0) std::memset(devPtr, value, count);
  g_tracker.memset_calls++;
  return hipSuccess;
}

hipError_t hipMemsetAsync(void* devPtr, int value, size_t count, hipStream_t) {
  if (devPtr && count > 0) std::memset(devPtr, value, count);
  g_tracker.memset_calls++;
  return hipSuccess;
}

hipError_t hipMemcpyToSymbol(const void*, const void*, size_t, size_t, hipMemcpyKind) {
  return hipSuccess;
}

hipError_t hipLaunchKernel(const void*, dim3, dim3, void**, size_t, hipStream_t) {
  return hipSuccess;
}

hipError_t hipFree(void* devPtr) {
  if (devPtr == nullptr) return hipSuccess;
  g_tracker.free_calls++;
  auto it = g_tracker.live_ptrs.find(devPtr);
  if (it == g_tracker.live_ptrs.end()) {
    g_tracker.invalid_frees++;
    return hipErrorInvalidDevicePointer;
  }
  g_tracker.live_ptrs.erase(it);
  std::free(devPtr);
  return hipSuccess;
}

hipError_t hipStreamCreateWithFlags(hipStream_t* pStream, unsigned int) {
  hipStream_t s = reinterpret_cast<hipStream_t>(g_tracker.next_handle += 8);
  *pStream = s;
  g_tracker.live_streams.insert(s);
  return hipSuccess;
}

hipError_t hipStreamDestroy(hipStream_t stream) {
  auto it = g_tracker.live_streams.find(stream);
  if (it == g_tracker.live_streams.end()) {
    g_tracker.invalid_stream_destroys++;
    return hipErrorInvalidResourceHandle;
  }
  g_tracker.live_streams.erase(it);
  return hipSuccess;
}

hipError_t hipEventCreateWithFlags(hipEvent_t* event, unsigned int) {
  hipEvent_t e = reinterpret_cast<hipEvent_t>(g_tracker.next_handle += 8);
  *event = e;
  g_tracker.live_events.insert(e);
  return hipSuccess;
}

hipError_t hipEventDestroy(hipEvent_t event) {
  auto it = g_tracker.live_events.find(event);
  if (it == g_tracker.live_events.end()) {
    g_tracker.invalid_event_destroys++;
    return hipErrorInvalidResourceHandle;
  }
  g_tracker.live_events.erase(it);
  return hipSuccess;
}

hipError_t hipGetLastError(void) {
  return hipSuccess;
}

}  // extern "C"
#else
extern "C" {

cudaError_t CUDARTAPI cudaGetDevice(int* device) {
  if (device) *device = 0;
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaDeviceSynchronize(void) {
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaMalloc(void** devPtr, size_t size) {
  void* p = std::malloc(size > 0 ? size : 1);
  if (!p) return cudaErrorMemoryAllocation;
  *devPtr = p;
  g_tracker.malloc_calls++;
  g_tracker.total_bytes_allocated += size;
  g_tracker.live_ptrs.insert(p);
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaMemset(void* devPtr, int value, size_t count) {
  if (devPtr && count > 0) std::memset(devPtr, value, count);
  g_tracker.memset_calls++;
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaMemsetAsync(void* devPtr, int value, size_t count, cudaStream_t) {
  if (devPtr && count > 0) std::memset(devPtr, value, count);
  g_tracker.memset_calls++;
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaMemcpyToSymbol(const void*, const void*, size_t, size_t, enum cudaMemcpyKind) {
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaLaunchKernel(const void*, dim3, dim3, void**, size_t, cudaStream_t) {
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaFree(void* devPtr) {
  if (devPtr == nullptr) return cudaSuccess;
  g_tracker.free_calls++;
  auto it = g_tracker.live_ptrs.find(devPtr);
  if (it == g_tracker.live_ptrs.end()) {
    g_tracker.invalid_frees++;
    return cudaErrorInvalidDevicePointer;
  }
  g_tracker.live_ptrs.erase(it);
  std::free(devPtr);
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaStreamCreateWithFlags(cudaStream_t* pStream, unsigned int) {
  cudaStream_t s = reinterpret_cast<cudaStream_t>(g_tracker.next_handle += 8);
  *pStream = s;
  g_tracker.live_streams.insert(s);
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaStreamDestroy(cudaStream_t stream) {
  auto it = g_tracker.live_streams.find(stream);
  if (it == g_tracker.live_streams.end()) {
    g_tracker.invalid_stream_destroys++;
    return cudaErrorInvalidResourceHandle;
  }
  g_tracker.live_streams.erase(it);
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaEventCreateWithFlags(cudaEvent_t* event, unsigned int) {
  cudaEvent_t e = reinterpret_cast<cudaEvent_t>(g_tracker.next_handle += 8);
  *event = e;
  g_tracker.live_events.insert(e);
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaEventDestroy(cudaEvent_t event) {
  auto it = g_tracker.live_events.find(event);
  if (it == g_tracker.live_events.end()) {
    g_tracker.invalid_event_destroys++;
    return cudaErrorInvalidResourceHandle;
  }
  g_tracker.live_events.erase(it);
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaGetLastError(void) {
  return cudaSuccess;
}

}  // extern "C"
#endif

namespace {

void expect_restored_to_baseline(const TrackerBaseline& base) {
  EXPECT_EQ(g_tracker.invalid_frees, 0u) << "double-free or invalid pointer passed to cudaFree";
  EXPECT_EQ(g_tracker.invalid_stream_destroys, 0u) << "double-destroy or invalid stream handle";
  EXPECT_EQ(g_tracker.invalid_event_destroys, 0u) << "double-destroy or invalid event handle";
  EXPECT_EQ(g_tracker.live_ptrs.size(), base.live_ptrs) << "leaked device buffer(s)";
  EXPECT_EQ(g_tracker.live_streams.size(), base.live_streams) << "leaked syncStream handle(s)";
  EXPECT_EQ(g_tracker.live_events.size(), base.live_events) << "leaked CUDA event handle(s)";
}

void expect_all_freed() {
  EXPECT_EQ(g_tracker.invalid_frees, 0u);
  EXPECT_EQ(g_tracker.invalid_stream_destroys, 0u);
  EXPECT_EQ(g_tracker.invalid_event_destroys, 0u);
  EXPECT_TRUE(g_tracker.live_ptrs.empty()) << "unfreed device allocation(s) after Grids teardown";
  EXPECT_TRUE(g_tracker.live_streams.empty()) << "unfreed stream handle(s)";
  EXPECT_TRUE(g_tracker.live_events.empty()) << "unfreed event handle(s)";
}

TEST(M3RkScratchHost, GpuDeckTomlParsesExBShearAndElectromagneticFlags) {
  for (bool em_on : {false, true}) {
    for (bool exb_on : {false, true}) {
      const std::string physics_extra =
          (em_on ? std::string(" beta = 0.01\n fapar = 1.0\n fbpar = 1.0\n") : std::string("")) +
          (exb_on ? std::string(" ExBshear = true\n g_exb = 14.0\n") : std::string(""));
      DeckFile file(make_host_deck(2, true, physics_extra));
      Parameters pars(0, 1, MPI_COMM_WORLD);
      pars.get_nml_vars(file.name());
      EXPECT_EQ(pars.ExBshear, exb_on);
      EXPECT_FLOAT_EQ(pars.g_exb, exb_on ? 14.0f : 0.0f);
      EXPECT_FLOAT_EQ(pars.beta, em_on ? 0.01f : 0.0f);
      EXPECT_FLOAT_EQ(pars.fapar, em_on ? 1.0f : 0.0f);
      EXPECT_FLOAT_EQ(pars.fbpar, em_on ? 1.0f : 0.0f);
    }
  }
}

TEST(M3RkScratchHost, RungeKutta3SharesRhsScratchAcrossSpecies) {
  for (bool with_nl : {false, true}) {
    for (int nspecies : {1, 2, 3, 4}) {
      g_tracker = CudaTracker{};
      {
        DeckFile file(make_host_deck(nspecies, with_nl, ""));
        Parameters pars(0, 1, MPI_COMM_WORLD);
        pars.get_nml_vars(file.name());
        pars.use_NCCL = false;
        Grids grids(&pars);
        ASSERT_GT(grids.size_G, 0u);

        std::vector<MomentsG*> state(static_cast<size_t>(nspecies), nullptr);
        for (int is = 0; is < nspecies; ++is) {
          state[static_cast<size_t>(is)] = new MomentsG(&pars, &grids, is);
        }

        const TrackerBaseline base = snapshot_tracker();
        RecordingLinear linear;
        RecordingNonlinear nonlinear;
        NoopSolver solver;
        {
          RungeKutta3 rk3(&linear, with_nl ? &nonlinear : nullptr, &solver, &pars, &grids, nullptr, nullptr, pars.dt);
          const size_t expected_buffers = static_cast<size_t>(3 * nspecies + 1);
          EXPECT_EQ(g_tracker.malloc_calls - base.malloc_calls, expected_buffers) << "nspecies=" << nspecies;
          EXPECT_EQ(g_tracker.total_bytes_allocated - base.total_bytes_allocated, expected_buffers * grids.size_G)
              << "nspecies=" << nspecies;
          EXPECT_EQ(g_tracker.live_ptrs.size() - base.live_ptrs, expected_buffers) << "nspecies=" << nspecies;

          double t = 0.0;
          ASSERT_TRUE(rk3.advance(&t, state.data(), nullptr));
          ASSERT_EQ(linear.calls.size(), static_cast<size_t>(3 * nspecies));
          ASSERT_EQ(nonlinear.nlps_add_calls.size(), with_nl ? static_cast<size_t>(3 * nspecies) : 0u);
          EXPECT_TRUE(nonlinear.nlps_calls.empty());
          EXPECT_EQ(solver.solve_calls, 3u);

          // Stage 1: GRhs1[0..nspecies-1] are distinct per-species buffers with species == &pars.species_h[is].
          std::set<MomentsG*> grhs1_ptrs;
          for (int is = 0; is < nspecies; ++is) {
            MomentsG* rhs1 = linear.calls[static_cast<size_t>(is)].rhs;
            ASSERT_NE(rhs1, nullptr);
            EXPECT_EQ(rhs1->species, &pars.species_h[is]);
            if (with_nl) {
              EXPECT_EQ(nonlinear.nlps_add_calls[static_cast<size_t>(is)].g_res, rhs1);
            }
            grhs1_ptrs.insert(rhs1);
          }
          EXPECT_EQ(grhs1_ptrs.size(), static_cast<size_t>(nspecies));

          // Stages 2 and 3: RhsScratch[0..nspecies-1] all alias a single species==nullptr MomentsG distinct from GRhs1.
          MomentsG* shared_rhs = linear.calls[static_cast<size_t>(nspecies)].rhs;
          ASSERT_NE(shared_rhs, nullptr);
          EXPECT_EQ(shared_rhs->species, nullptr);
          EXPECT_EQ(grhs1_ptrs.count(shared_rhs), 0u);
          for (int is = 0; is < nspecies; ++is) {
            EXPECT_EQ(linear.calls[static_cast<size_t>(nspecies + is)].rhs, shared_rhs) << "stage 2 is=" << is;
            EXPECT_EQ(linear.calls[static_cast<size_t>(2 * nspecies + is)].rhs, shared_rhs) << "stage 3 is=" << is;
            if (with_nl) {
              EXPECT_EQ(nonlinear.nlps_add_calls[static_cast<size_t>(nspecies + is)].g_res, shared_rhs);
              EXPECT_EQ(nonlinear.nlps_add_calls[static_cast<size_t>(2 * nspecies + is)].g_res, shared_rhs);
            }
          }
          for (const NlAddCall& c : nonlinear.nlps_add_calls) {
            EXPECT_NE(c.g_res, c.g);
            EXPECT_NE(c.g_res, c.g0);
            EXPECT_NE(c.g_res, c.gnew);
          }
        }
        expect_restored_to_baseline(base);

        for (MomentsG* m : state) delete m;
      }
      expect_all_freed();
    }
  }

  // Degenerate Nspecies == 0 edge case: zero MomentsG allocations and clean teardown.
  g_tracker = CudaTracker{};
  {
    DeckFile file(make_host_deck(1, false, ""));
    Parameters pars(0, 1, MPI_COMM_WORLD);
    pars.get_nml_vars(file.name());
    pars.nspec_in = 0;
    pars.nspec = 0;
    Grids grids(&pars);
    ASSERT_EQ(grids.Nspecies, 0);

    const TrackerBaseline base = snapshot_tracker();
    {
      RungeKutta3 rk3(nullptr, nullptr, nullptr, &pars, &grids, nullptr, nullptr, pars.dt);
      EXPECT_EQ(g_tracker.malloc_calls - base.malloc_calls, 0u);
      EXPECT_EQ(g_tracker.total_bytes_allocated - base.total_bytes_allocated, 0u);
    }
    expect_restored_to_baseline(base);
  }
  expect_all_freed();
}

TEST(M3RkScratchHost, RungeKutta4SharesGStarWithoutExBAndKeepsPerSpeciesWithExB) {
  for (bool with_nl : {false, true}) {
    for (int nspecies : {1, 2, 3, 4}) {
      // ExBshear = false: 3*Nspecies + 1 buffers (GStar shared across local species across stages 2, 3, and 4).
      g_tracker = CudaTracker{};
      {
        DeckFile file(make_host_deck(nspecies, with_nl, ""));
        Parameters pars(0, 1, MPI_COMM_WORLD);
        pars.get_nml_vars(file.name());
        pars.use_NCCL = false;
        ASSERT_FALSE(pars.ExBshear);
        Grids grids(&pars);

        std::vector<MomentsG*> state(static_cast<size_t>(nspecies), nullptr);
        for (int is = 0; is < nspecies; ++is) {
          state[static_cast<size_t>(is)] = new MomentsG(&pars, &grids, is);
        }

        const TrackerBaseline base = snapshot_tracker();
        RecordingLinear linear;
        RecordingNonlinear nonlinear;
        NoopSolver solver;
        {
          RungeKutta4 rk4(&linear, with_nl ? &nonlinear : nullptr, &solver, &pars, &grids, nullptr, nullptr, pars.dt);
          const size_t expected_buffers = static_cast<size_t>(3 * nspecies + 1);
          EXPECT_EQ(g_tracker.malloc_calls - base.malloc_calls, expected_buffers) << "ExBshear=false nspecies=" << nspecies;
          EXPECT_EQ(g_tracker.total_bytes_allocated - base.total_bytes_allocated, expected_buffers * grids.size_G);

          double t = 0.0;
          ASSERT_TRUE(rk4.advance(&t, state.data(), nullptr));
          ASSERT_EQ(linear.calls.size(), static_cast<size_t>(4 * nspecies));
          ASSERT_EQ(nonlinear.nlps_add_calls.size(), with_nl ? static_cast<size_t>(3 * nspecies) : 0u);
          ASSERT_EQ(nonlinear.nlps_calls.size(), with_nl ? static_cast<size_t>(nspecies) : 0u);
          EXPECT_EQ(solver.solve_calls, 4u);

          std::set<MomentsG*> grhs_ptrs;
          for (int is = 0; is < nspecies; ++is) {
            MomentsG* grhs = linear.calls[static_cast<size_t>(is)].rhs;
            ASSERT_NE(grhs, nullptr);
            EXPECT_EQ(grhs->species, &pars.species_h[is]);
            if (with_nl) {
              EXPECT_EQ(nonlinear.nlps_add_calls[static_cast<size_t>(is)].g_res, grhs);
            }
            grhs_ptrs.insert(grhs);
          }
          EXPECT_EQ(grhs_ptrs.size(), static_cast<size_t>(nspecies));

          MomentsG* shared_star = linear.calls[static_cast<size_t>(nspecies)].rhs;
          ASSERT_NE(shared_star, nullptr);
          EXPECT_EQ(shared_star->species, nullptr);
          EXPECT_EQ(grhs_ptrs.count(shared_star), 0u);
          for (int stage_idx : {1, 2, 3}) {
            for (int is = 0; is < nspecies; ++is) {
              EXPECT_EQ(linear.calls[static_cast<size_t>(stage_idx * nspecies + is)].rhs, shared_star)
                  << "stage=" << (stage_idx + 1) << " is=" << is;
            }
          }
          if (with_nl) {
            for (int is = 0; is < nspecies; ++is) {
              EXPECT_EQ(nonlinear.nlps_add_calls[static_cast<size_t>(nspecies + is)].g_res, shared_star);
              EXPECT_EQ(nonlinear.nlps_add_calls[static_cast<size_t>(2 * nspecies + is)].g_res, shared_star);
              EXPECT_EQ(nonlinear.nlps_calls[static_cast<size_t>(is)].second, shared_star);
              EXPECT_NE(nonlinear.nlps_calls[static_cast<size_t>(is)].second,
                        nonlinear.nlps_calls[static_cast<size_t>(is)].first);
            }
            for (const NlAddCall& c : nonlinear.nlps_add_calls) {
              EXPECT_NE(c.g_res, c.g);
              EXPECT_NE(c.g_res, c.g0);
              EXPECT_NE(c.g_res, c.gnew);
            }
          }

          // Flip pars.ExBshear before ~RungeKutta4(): destructor must use latched shared_gstar_.
          pars.ExBshear = true;
        }
        expect_restored_to_baseline(base);

        for (MomentsG* m : state) delete m;
      }
      expect_all_freed();

      // ExBshear = true: all 4*Nspecies buffers allocated (stage 3 stores distinct per-species GStar[is]).
      g_tracker = CudaTracker{};
      {
        DeckFile file(make_host_deck(nspecies, with_nl, " ExBshear = true\n g_exb = 14.0\n"));
        Parameters pars(0, 1, MPI_COMM_WORLD);
        pars.get_nml_vars(file.name());
        pars.use_NCCL = false;
        ASSERT_TRUE(pars.ExBshear);
        Grids grids(&pars);

        std::vector<MomentsG*> state(static_cast<size_t>(nspecies), nullptr);
        for (int is = 0; is < nspecies; ++is) {
          state[static_cast<size_t>(is)] = new MomentsG(&pars, &grids, is);
        }

        const TrackerBaseline base = snapshot_tracker();
        RecordingLinear linear;
        RecordingNonlinear nonlinear;
        NoopSolver solver;
        RecordingExB exb;
        {
          RungeKutta4 rk4(&linear, with_nl ? &nonlinear : nullptr, &solver, &pars, &grids, nullptr, &exb, pars.dt);
          const size_t expected_buffers = static_cast<size_t>(4 * nspecies);
          EXPECT_EQ(g_tracker.malloc_calls - base.malloc_calls, expected_buffers) << "ExBshear=true nspecies=" << nspecies;
          EXPECT_EQ(g_tracker.total_bytes_allocated - base.total_bytes_allocated, expected_buffers * grids.size_G);

          double t = 0.0;
          ASSERT_TRUE(rk4.advance(&t, state.data(), nullptr));
          ASSERT_EQ(linear.calls.size(), static_cast<size_t>(4 * nspecies));
          ASSERT_EQ(nonlinear.nlps_add_calls.size(), with_nl ? static_cast<size_t>(3 * nspecies) : 0u);
          ASSERT_EQ(nonlinear.nlps_calls.size(), with_nl ? static_cast<size_t>(nspecies) : 0u);
          EXPECT_EQ(exb.field_shifts, 2u);
          ASSERT_EQ(exb.g_shifts.size(), static_cast<size_t>(7 * nspecies));

          std::set<MomentsG*> gstar_ptrs;
          for (int is = 0; is < nspecies; ++is) {
            MomentsG* grhs1 = linear.calls[static_cast<size_t>(is)].rhs;
            ASSERT_NE(grhs1, nullptr);
            EXPECT_EQ(grhs1->species, &pars.species_h[is]);
            if (with_nl) {
              EXPECT_EQ(nonlinear.nlps_add_calls[static_cast<size_t>(is)].g_res, grhs1);
            }
            MomentsG* gstar = linear.calls[static_cast<size_t>(nspecies + is)].rhs;
            ASSERT_NE(gstar, nullptr);
            EXPECT_EQ(gstar->species, &pars.species_h[is]);
            EXPECT_EQ(linear.calls[static_cast<size_t>(2 * nspecies + is)].rhs, gstar);
            EXPECT_EQ(linear.calls[static_cast<size_t>(3 * nspecies + is)].rhs, gstar);
            if (with_nl) {
              EXPECT_EQ(nonlinear.nlps_add_calls[static_cast<size_t>(nspecies + is)].g_res, gstar);
              EXPECT_EQ(nonlinear.nlps_add_calls[static_cast<size_t>(2 * nspecies + is)].g_res, gstar);
              EXPECT_EQ(nonlinear.nlps_calls[static_cast<size_t>(is)].second, gstar);
            }
            // Second ExB remap (after stage 3) shifts G[is], GRhs[is], GStar[is], G_q1[is] in that order.
            EXPECT_EQ(exb.g_shifts[static_cast<size_t>(3 * nspecies + 4 * is + 2)], gstar);
            gstar_ptrs.insert(gstar);
          }
          EXPECT_EQ(gstar_ptrs.size(), static_cast<size_t>(nspecies));

          pars.ExBshear = false;
        }
        expect_restored_to_baseline(base);

        for (MomentsG* m : state) delete m;
      }
      expect_all_freed();
    }
  }

  // Degenerate Nspecies == 0 edge cases for both ExBshear = false and ExBshear = true.
  for (bool exb_on : {false, true}) {
    g_tracker = CudaTracker{};
    {
      DeckFile file(make_host_deck(1, false, exb_on ? " ExBshear = true\n g_exb = 0.05\n" : ""));
      Parameters pars(0, 1, MPI_COMM_WORLD);
      pars.get_nml_vars(file.name());
      pars.nspec_in = 0;
      pars.nspec = 0;
      Grids grids(&pars);
      ASSERT_EQ(grids.Nspecies, 0);

      const TrackerBaseline base = snapshot_tracker();
      {
        RungeKutta4 rk4(nullptr, nullptr, nullptr, &pars, &grids, nullptr, nullptr, pars.dt);
        EXPECT_EQ(g_tracker.malloc_calls - base.malloc_calls, 0u);
        EXPECT_EQ(g_tracker.total_bytes_allocated - base.total_bytes_allocated, 0u);
      }
      expect_restored_to_baseline(base);
    }
    expect_all_freed();
  }
}

}  // namespace
#endif  // __CUDA_ARCH__

int main(int argc, char* argv[]) {
  setenv("CUDA_VISIBLE_DEVICES", "", 1);
  setenv("ROCR_VISIBLE_DEVICES", "", 1);
  ::testing::InitGoogleTest(&argc, argv);
  return RUN_ALL_TESTS();
}
