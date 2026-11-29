// Host-runnable contract test for Track 1A memory optimizations:
//   1. RungeKutta3 B2e G_q2 elimination:
//      - When stage_end_in_nl() is true (StageEndFuser non-null, nprocs == 1, !ExBshear, forcing == nullptr),
//        RungeKutta3 allocates 2*Nspecies + 1 MomentsG buffers (omitting G_q2), updates G_q1 in place in Stage 2
//        (Gt == Gnew == G_q1), passes G_q1 into Stage 3, and destroys every buffer once even if pars.ExBshear is
//        mutated to true before teardown.
//      - When stage_end_in_nl() is false (ExBshear, forcing, nprocs > 1, or StageEndFuser == nullptr), RungeKutta3
//        preserves all 3*Nspecies + 1 MomentsG buffers (distinct G_q1 and G_q2) and destroys every buffer once even
//        if pars.ExBshear is mutated to false before teardown.
//   2. FusedNL auto-threshold & GX_FUSED_NL_TILE_NM override contract:
//      - Standard decks (cyc, w7x) remain untiled (tile_nm == g.nm) under auto mode.
//      - Large grids (>512 MiB untiled Hermite scratch) auto-tile to MB-aligned chunks (MB = 2 or 4) and strictly
//        reduce ScratchPhase::nlps Pass-1 reservation bytes.
//      - GX_FUSED_NL_TILE_NM handles unset/""/"auto", "0"/"off", even integers >= 2 (clamped to g.nm), and aborts
//        loudly on odd, negative, or malformed strings.
//      - Pass-1 FusedNL::reserve_scratch matches Pass-2 FusedNL::FusedNL (ScratchArena::seal() passes) under both
//        untiled and tiled modes, and tiled ScratchArena consumes strictly fewer bytes than untiled.
#include <unistd.h>
#include <cerrno>
#include <cstdint>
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
#include "nl_fused.h"
#include "solver.h"
#include "forcing.h"
#include "exb.h"
#include "scratch_arena.h"
#include "timestepper.h"

#ifndef __CUDA_ARCH__
namespace {

struct CudaTracker {
  size_t malloc_calls = 0;
  size_t free_calls = 0;
  size_t invalid_frees = 0;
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

TrackerBaseline snapshot_tracker()
{
  return {g_tracker.malloc_calls, g_tracker.total_bytes_allocated, g_tracker.live_ptrs.size(),
          g_tracker.live_streams.size(), g_tracker.live_events.size()};
}

class ScopedEnvVar {
 public:
  ScopedEnvVar(const char* name, const char* value) : name_(name)
  {
    const char* cur = std::getenv(name);
    if (cur != nullptr) {
      had_old_ = true;
      old_val_ = cur;
    }
    if (value == nullptr) unsetenv(name);
    else setenv(name, value, 1);
  }
  ~ScopedEnvVar()
  {
    if (had_old_) setenv(name_.c_str(), old_val_.c_str(), 1);
    else unsetenv(name_.c_str());
  }
  ScopedEnvVar(const ScopedEnvVar&) = delete;
  ScopedEnvVar& operator=(const ScopedEnvVar&) = delete;

 private:
  std::string name_;
  bool had_old_ = false;
  std::string old_val_;
};

class DeckFile {
 public:
  explicit DeckFile(const std::string& body)
  {
    std::string dir_template = (std::filesystem::temp_directory_path() / "gx_test_mem_opt_host_XXXXXX").string();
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

std::string species_block_for_count(int count)
{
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

std::string make_host_deck(int nspecies, const std::string& physics_extra = "")
{
  const int deck_nspecies = nspecies > 0 ? nspecies : 1;
  return std::string("[Dimensions]\n ntheta = 4\n nperiod = 1\n ny = 4\n nx = 4\n nhermite = 4\n nlaguerre = 2\n") +
         " nspecies = " + std::to_string(deck_nspecies) + "\n"
         "[Domain]\n y0 = 10.0\n x0 = 10.0\n boundary = \"linked\"\n"
         "[Physics]\n nonlinear_mode = true\n" + physics_extra +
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
  void rhs(MomentsG* G, Fields*, MomentsG* GRhs, StepArg<double>, cudaStream_t) override
  {
    calls.push_back({G, GRhs});
  }
};

struct StageEndCall {
  MomentsG* gt;
  MomentsG* g0;
  FusedNL::StageEnd end;
};

class RecordingFusedNonlinear : public Nonlinear, private StageEndFuser {
 public:
  bool enable_fuser = true;
  std::vector<StageEndCall> stage_end_calls;
  std::vector<std::pair<MomentsG*, MomentsG*>> nlps_add_gt_gnew;

  void nlps(MomentsG*, Fields*, MomentsG*, cudaStream_t) override {}
  void nlps_add(MomentsG* G, Fields*, MomentsG*, StepArg<rk_arith::Scaled2>, MomentsG*, MomentsG* Gnew,
                cudaStream_t) override
  {
    nlps_add_gt_gnew.push_back({G, Gnew});
  }
  StageEndFuser* stage_end_fuser() override { return enable_fuser ? this : nullptr; }

 private:
  void nlps_stage_end(MomentsG* G, Fields*, const StepArgSet<rk_arith::Scaled2, 2>&, MomentsG* G0,
                      const FusedNL::StageEnd& end, cudaStream_t) override
  {
    stage_end_calls.push_back({G, G0, end});
  }
};

class RecordingSolver : public Solver {
 public:
  std::vector<std::vector<MomentsG*>> solved;
  int nspecies = 0;
  explicit RecordingSolver(int ns) : nspecies(ns) {}
  void fieldSolve(MomentsG** G, Fields*, cudaStream_t) override
  {
    std::vector<MomentsG*> snap;
    for (int i = 0; i < nspecies; ++i) snap.push_back(G[i]);
    solved.push_back(snap);
  }
};

class NoopForcing : public Forcing {
 public:
  void stir(MomentsG*, double) override {}
};

class NoopExB : public ExB {
 public:
  bool flow_shear_shift(Fields*, double) override { return true; }
  void flow_shear_g_shift(MomentsG*) override {}
};

FusedNL::Geometry make_geom(int nx, int ny, int nz, int nl, int nm, bool apar, int m_lo = 0, int nm_glob = -1)
{
  FusedNL::Geometry g{};
  g.nx = nx;
  g.ny = ny;
  g.nz = nz;
  g.nl = nl;
  g.nm = nm;
  g.m_lo = m_lo;
  g.nm_glob = nm_glob < 0 ? nm : nm_glob;
  g.apar = apar;
  return g;
}

}  // namespace

extern "C" {

cudaError_t CUDARTAPI cudaGetDevice(int* device)
{
  if (device) *device = 0;
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaDeviceSynchronize(void) { return cudaSuccess; }

cudaError_t CUDARTAPI cudaMalloc(void** devPtr, size_t size)
{
  // 256-byte aligned backing so ScratchArena PhaseCursor alignment checks pass on host.
  const size_t alloc_size = size > 0 ? ((size + 255u) & ~size_t{255}) : 256u;
  void* p = nullptr;
  if (posix_memalign(&p, 256, alloc_size) != 0 || !p) return cudaErrorMemoryAllocation;
  *devPtr = p;
  g_tracker.malloc_calls++;
  g_tracker.total_bytes_allocated += size;
  g_tracker.live_ptrs.insert(p);
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaMemset(void* devPtr, int value, size_t count)
{
  if (devPtr && count > 0) std::memset(devPtr, value, count);
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaMemsetAsync(void* devPtr, int value, size_t count, cudaStream_t)
{
  if (devPtr && count > 0) std::memset(devPtr, value, count);
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaMemcpy(void* dst, const void* src, size_t count, enum cudaMemcpyKind)
{
  if (dst && src && count > 0) std::memcpy(dst, src, count);
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaMemcpyAsync(void* dst, const void* src, size_t count, enum cudaMemcpyKind, cudaStream_t)
{
  if (dst && src && count > 0) std::memcpy(dst, src, count);
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaMemcpyToSymbol(const void*, const void*, size_t, size_t, enum cudaMemcpyKind)
{
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaLaunchKernel(const void*, dim3, dim3, void**, size_t, cudaStream_t) { return cudaSuccess; }

cudaError_t CUDARTAPI cudaFree(void* devPtr)
{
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

cudaError_t CUDARTAPI cudaStreamCreateWithFlags(cudaStream_t* pStream, unsigned int)
{
  cudaStream_t s = reinterpret_cast<cudaStream_t>(g_tracker.next_handle += 8);
  *pStream = s;
  g_tracker.live_streams.insert(s);
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaStreamDestroy(cudaStream_t stream)
{
  auto it = g_tracker.live_streams.find(stream);
  if (it == g_tracker.live_streams.end()) {
    g_tracker.invalid_stream_destroys++;
    return cudaErrorInvalidResourceHandle;
  }
  g_tracker.live_streams.erase(it);
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaEventCreateWithFlags(cudaEvent_t* event, unsigned int)
{
  cudaEvent_t e = reinterpret_cast<cudaEvent_t>(g_tracker.next_handle += 8);
  *event = e;
  g_tracker.live_events.insert(e);
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaEventDestroy(cudaEvent_t event)
{
  auto it = g_tracker.live_events.find(event);
  if (it == g_tracker.live_events.end()) {
    g_tracker.invalid_event_destroys++;
    return cudaErrorInvalidResourceHandle;
  }
  g_tracker.live_events.erase(it);
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaEventRecord(cudaEvent_t, cudaStream_t) { return cudaSuccess; }
cudaError_t CUDARTAPI cudaStreamWaitEvent(cudaStream_t, cudaEvent_t, unsigned int) { return cudaSuccess; }
cudaError_t CUDARTAPI cudaGetLastError(void) { return cudaSuccess; }

}  // extern "C"

namespace {

void expect_restored(const TrackerBaseline& base)
{
  EXPECT_EQ(g_tracker.invalid_frees, 0u) << "double-free or invalid cudaFree";
  EXPECT_EQ(g_tracker.invalid_stream_destroys, 0u) << "invalid cudaStreamDestroy";
  EXPECT_EQ(g_tracker.invalid_event_destroys, 0u) << "invalid cudaEventDestroy";
  EXPECT_EQ(g_tracker.live_ptrs.size(), base.live_ptrs) << "leaked device buffer(s)";
  EXPECT_EQ(g_tracker.live_streams.size(), base.live_streams) << "leaked stream handle(s)";
  EXPECT_EQ(g_tracker.live_events.size(), base.live_events) << "leaked event handle(s)";
}

TEST(MemOptHost, Rk3OmitsGq2WhenStageEndInNlAndReusesGq1InPlace)
{
  for (int nspecies : {1, 2, 3, 4}) {
    g_tracker = CudaTracker{};
    DeckFile file(make_host_deck(nspecies));
    Parameters pars(0, 1, MPI_COMM_WORLD);
    pars.get_nml_vars(file.name());
    pars.use_NCCL = false;
    Grids grids(&pars);
    ASSERT_GT(grids.size_G, 0u);

    std::vector<MomentsG*> state(static_cast<size_t>(nspecies), nullptr);
    for (int is = 0; is < nspecies; ++is) state[static_cast<size_t>(is)] = new MomentsG(&pars, &grids, is);

    const TrackerBaseline base = snapshot_tracker();
    RecordingLinear linear;
    RecordingFusedNonlinear nonlinear;
    RecordingSolver solver(nspecies);
    {
      RungeKutta3 rk3(&linear, &nonlinear, &solver, &pars, &grids, nullptr, nullptr, pars.dt);
      ASSERT_TRUE(rk3.stage_end_in_nl());
      const size_t expected_buffers = static_cast<size_t>(2 * nspecies + 1);  // RhsScratch[0] + Nspecies * {GRhs1, G_q1}
      EXPECT_EQ(g_tracker.malloc_calls - base.malloc_calls, expected_buffers) << "nspecies=" << nspecies;
      EXPECT_EQ(g_tracker.total_bytes_allocated - base.total_bytes_allocated, expected_buffers * grids.size_G)
          << "nspecies=" << nspecies;

      double t = 0.0;
      ASSERT_TRUE(rk3.advance(&t, state.data(), nullptr));
      ASSERT_EQ(linear.calls.size(), static_cast<size_t>(3 * nspecies));
      ASSERT_EQ(nonlinear.stage_end_calls.size(), static_cast<size_t>(3 * nspecies));
      ASSERT_EQ(solver.solved.size(), 3u);

      for (int is = 0; is < nspecies; ++is) {
        const StageEndCall& s1 = nonlinear.stage_end_calls[static_cast<size_t>(is)];
        const StageEndCall& s2 = nonlinear.stage_end_calls[static_cast<size_t>(nspecies + is)];
        const StageEndCall& s3 = nonlinear.stage_end_calls[static_cast<size_t>(2 * nspecies + is)];
        MomentsG* q1 = solver.solved[0][static_cast<size_t>(is)];
        ASSERT_NE(q1, nullptr);
        EXPECT_NE(q1, state[static_cast<size_t>(is)]);
        // Stage 1 writes G_q1[is]; Stage 2 reads AND overwrites G_q1[is] in place; Stage 3 reads G_q1[is] and writes G[is].
        EXPECT_EQ(s1.end.out, q1->G());
        EXPECT_EQ(s2.gt, q1) << "Stage 2 must read G_q1[is]";
        EXPECT_EQ(s2.end.out, q1->G()) << "Stage 2 must overwrite G_q1[is] in place when G_q2 is omitted";
        EXPECT_EQ(solver.solved[1][static_cast<size_t>(is)], q1) << "Stage 2 fieldSolve must receive G_q1";
        EXPECT_EQ(s3.gt, q1) << "Stage 3 must read updated G_q1[is]";
        EXPECT_EQ(s3.end.out, state[static_cast<size_t>(is)]->G()) << "Stage 3 must update G[is]";
        EXPECT_EQ(solver.solved[2][static_cast<size_t>(is)], state[static_cast<size_t>(is)]);
      }

      // Mutating pars.ExBshear before destruction must not break teardown (latched stage_end_in_nl_).
      pars.ExBshear = true;
      EXPECT_TRUE(rk3.stage_end_in_nl());
    }
    expect_restored(base);
    for (MomentsG* m : state) delete m;
    grids.nprocs = 1;
  }
}

TEST(MemOptHost, Rk3PreservesGq2WhenStageEndInNlIsInactive)
{
  const int nspecies = 2;
  // Subcases: ExBshear=true, forcing!=nullptr, StageEndFuser==nullptr, and multi-rank (nprocs=2).
  enum class Case { exb, forcing, no_fuser, multi_rank };
  for (Case c : {Case::exb, Case::forcing, Case::no_fuser, Case::multi_rank}) {
    g_tracker = CudaTracker{};
    DeckFile file(make_host_deck(nspecies, (c == Case::exb) ? " ExBshear = true\n g_exb = 0.1\n" : ""));
    Parameters pars(0, 1, MPI_COMM_WORLD);
    pars.get_nml_vars(file.name());
    pars.use_NCCL = false;
    Grids grids(&pars);
    if (c == Case::multi_rank) grids.nprocs = 2;
    const int local_ns = grids.Nspecies;
    ASSERT_GT(local_ns, 0);

    std::vector<MomentsG*> state(static_cast<size_t>(local_ns), nullptr);
    for (int is = 0; is < local_ns; ++is) state[static_cast<size_t>(is)] = new MomentsG(&pars, &grids, is);

    const TrackerBaseline base = snapshot_tracker();
    RecordingLinear linear;
    RecordingFusedNonlinear nonlinear;
    nonlinear.enable_fuser = (c != Case::no_fuser);
    RecordingSolver solver(local_ns);
    NoopForcing forcing;
    NoopExB exb;
    {
      RungeKutta3 rk3(&linear, &nonlinear, &solver, &pars, &grids,
                      (c == Case::forcing) ? &forcing : nullptr,
                      (c == Case::exb) ? &exb : nullptr, pars.dt);
      ASSERT_FALSE(rk3.stage_end_in_nl());
      const size_t expected_buffers = static_cast<size_t>(3 * local_ns + 1);
      EXPECT_EQ(g_tracker.malloc_calls - base.malloc_calls, expected_buffers);
      EXPECT_EQ(g_tracker.total_bytes_allocated - base.total_bytes_allocated, expected_buffers * grids.size_G);

      double t = 0.0;
      ASSERT_TRUE(rk3.advance(&t, state.data(), nullptr));
      EXPECT_TRUE(nonlinear.stage_end_calls.empty());
      ASSERT_EQ(solver.solved.size(), 3u);
      for (int is = 0; is < local_ns; ++is) {
        EXPECT_NE(solver.solved[0][static_cast<size_t>(is)], solver.solved[1][static_cast<size_t>(is)])
            << "Base-order RK3 must keep distinct G_q1 and G_q2 buffers";
      }

      // Mutating pars.ExBshear before destruction must not leak G_q2.
      pars.ExBshear = !pars.ExBshear;
      EXPECT_FALSE(rk3.stage_end_in_nl());
    }
    expect_restored(base);
    for (MomentsG* m : state) delete m;
    grids.nprocs = 1;
  }
}

TEST(MemOptHost, FusedNLAutoThresholdAndEnvOverridePolicy)
{
  const FusedNL::Geometry cyc = make_geom(192, 64, 24, 4, 8, false);
  const FusedNL::Geometry w7x = make_geom(96, 96, 48, 4, 16, true);
  const FusedNL::Geometry large_l8m16_em = make_geom(256, 128, 64, 8, 16, true);
  const FusedNL::Geometry large_l4m32_em = make_geom(256, 128, 64, 4, 32, true);
  const FusedNL::Geometry med_l4m32_em = make_geom(192, 96, 48, 4, 32, true);
  const FusedNL::Geometry large_l8m16_es = make_geom(256, 128, 64, 8, 16, false);

  {
    ScopedEnvVar env("GX_FUSED_NL_TILE_NM", nullptr);
    EXPECT_EQ(FusedNL::select_tile_nm(cyc), 8) << "cyc (~74 MiB) must stay untiled by default";
    EXPECT_EQ(FusedNL::select_tile_nm(w7x), 16) << "w7x (~216 MiB) must stay untiled by default";
    EXPECT_EQ(FusedNL::select_tile_nm(large_l8m16_em), 2) << "256x128x64 L8M16 EM (MB=2) must auto-tile to 2";
    EXPECT_EQ(FusedNL::select_tile_nm(large_l4m32_em), 4) << "256x128x64 L4M32 EM (MB=4) must auto-tile to 4";
    EXPECT_EQ(FusedNL::select_tile_nm(med_l4m32_em), 8) << "192x96x48 L4M32 EM (MB=4) must auto-tile to 8 (<=256 MiB)";
    EXPECT_EQ(FusedNL::select_tile_nm(large_l8m16_es), 2) << "256x128x64 L8M16 ES (MB=2) must auto-tile to 2";

    // Pass-1 reservation bytes drop sharply under auto-tiling on >6 GiB grids.
    PhaseCursor auto_cur;
    FusedNL::reserve_scratch(large_l4m32_em, auto_cur);
    {
      ScopedEnvVar off("GX_FUSED_NL_TILE_NM", "off");
      EXPECT_EQ(FusedNL::select_tile_nm(large_l4m32_em), 32);
      PhaseCursor untiled_cur;
      FusedNL::reserve_scratch(large_l4m32_em, untiled_cur);
      EXPECT_LT(auto_cur.used(), untiled_cur.used() / 4)
          << "Auto-tiled 256x128x64 L4M32 EM nlps scratch must drop by >75% vs untiled";
    }
  }

  {
    ScopedEnvVar env("GX_FUSED_NL_TILE_NM", "0");
    EXPECT_EQ(FusedNL::select_tile_nm(large_l8m16_em), 16);
    EXPECT_EQ(FusedNL::select_tile_nm(cyc), 8);
  }
  {
    ScopedEnvVar env("GX_FUSED_NL_TILE_NM", "auto");
    EXPECT_EQ(FusedNL::select_tile_nm(cyc), 8);
    EXPECT_EQ(FusedNL::select_tile_nm(large_l8m16_em), 2);
  }
  {
    ScopedEnvVar env("GX_FUSED_NL_TILE_NM", "4");
    EXPECT_EQ(FusedNL::select_tile_nm(cyc), 4);
    EXPECT_EQ(FusedNL::select_tile_nm(w7x), 4);
    EXPECT_EQ(FusedNL::select_tile_nm(make_geom(32, 32, 8, 4, 2, false)), 2) << "override > g.nm must clamp to g.nm";
  }
  {
    ScopedEnvVar env("GX_FUSED_NL_TILE_NM", "2");
    EXPECT_EQ(FusedNL::select_tile_nm(make_geom(32, 32, 8, 4, 5, true)), 2);
    EXPECT_EQ(FusedNL::select_tile_nm(make_geom(32, 32, 8, 4, 0, false)), 0);
  }
}

TEST(MemOptHost, FusedNLInvalidEnvOverrideAbortsLoudly)
{
  const FusedNL::Geometry cyc = make_geom(192, 64, 24, 4, 8, false);
  for (const char* bad : {"1", "3", "5", "-2", "abc", "4xyz", " 4", "99999999999999999999"}) {
    EXPECT_DEATH(
        {
          setenv("GX_FUSED_NL_TILE_NM", bad, 1);
          (void)FusedNL::select_tile_nm(cyc);
        },
        "GX_FUSED_NL_TILE_NM")
        << "Invalid GX_FUSED_NL_TILE_NM='" << bad << "' must abort loudly";
  }
}

TEST(MemOptHost, FusedNLSelectTileNmCheckedSumOverflowAbortsLoudly)
{
  // Exact sum-wrap witness: nx=32, ny=48 (naky=16), nl=2, nz=350022, nm=2144436458:
  // rows_bytes = 12,297,829,382,587,613,184 < SIZE_MAX and out_bytes = 6,148,914,691,293,806,592 < SIZE_MAX
  // (each passes scratch_checked_bytes individually), while rows_bytes + out_bytes overflows size_t and would wrap
  // modulo 2^64 to ~163.9 MiB (<= 512 MiB) without checked addition.
  const FusedNL::Geometry sum_wrap = make_geom(32, 48, 350022, 2, 2144436458, false);
  EXPECT_DEATH(
      {
        unsetenv("GX_FUSED_NL_TILE_NM");
        (void)FusedNL::select_tile_nm(sum_wrap);
      },
      "FusedNL::select_tile_nm byte count overflow");

  // Also verify multiplication overflow in element count aborts loudly.
  const FusedNL::Geometry mul_overflow = make_geom(256, 256, 2000000000, 4, 2000000000, false);
  EXPECT_DEATH(
      {
        unsetenv("GX_FUSED_NL_TILE_NM");
        (void)FusedNL::select_tile_nm(mul_overflow);
      },
      "FusedNL::select_tile_nm byte count overflow");
}

TEST(MemOptHost, FusedNLTiledScratchArenaPass1MatchesPass2AndReducesBytes)
{
  g_tracker = CudaTracker{};
  const TrackerBaseline base = snapshot_tracker();
  const FusedNL::Geometry g_em = make_geom(32, 32, 8, 4, 16, true);
  const FusedNL::Geometry g_es = make_geom(32, 32, 8, 4, 16, false);

  for (const FusedNL::Geometry& g : {g_es, g_em}) {
    size_t untiled_bytes = 0;
    {
      ScopedEnvVar off("GX_FUSED_NL_TILE_NM", "0");
      ScratchArena arena(false);
      FusedNL::reserve_scratch(g, arena.cursor(ScratchPhase::nlps));
      arena.allocate();
      untiled_bytes = arena.phase_bytes(ScratchPhase::nlps);
      FusedNL fused(g, nullptr, nullptr, 0, MPI_COMM_WORLD, &arena.cursor(ScratchPhase::nlps));
      EXPECT_EQ(fused.tile_nm(), 16);
      arena.seal();
    }
    for (const char* tile_str : {"2", "4"}) {
      ScopedEnvVar ov("GX_FUSED_NL_TILE_NM", tile_str);
      ScratchArena arena(false);
      FusedNL::reserve_scratch(g, arena.cursor(ScratchPhase::nlps));
      arena.allocate();
      const size_t tiled_bytes = arena.phase_bytes(ScratchPhase::nlps);
      EXPECT_LT(tiled_bytes, untiled_bytes)
          << "Tiled FusedNL (apar=" << g.apar << ", tile=" << tile_str << ") must strictly reduce ScratchArena bytes";
      FusedNL fused(g, nullptr, nullptr, 0, MPI_COMM_WORLD, &arena.cursor(ScratchPhase::nlps));
      EXPECT_EQ(fused.tile_nm(), std::atoi(tile_str));
      arena.seal();
    }
  }
  expect_restored(base);
}

}  // namespace
#endif  // __CUDA_ARCH__

int main(int argc, char* argv[])
{
  setenv("CUDA_VISIBLE_DEVICES", "", 1);
  setenv("ROCR_VISIBLE_DEVICES", "", 1);
  ::testing::InitGoogleTest(&argc, argv);
  ::testing::GTEST_FLAG(death_test_style) = "threadsafe";
  return RUN_ALL_TESTS();
}
