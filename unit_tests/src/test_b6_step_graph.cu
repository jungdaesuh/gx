// GPU test for perf item B6 part 1 (StepGraph; the linear RungeKutta4 step captured as a CUDA graph):
//   1. StepGraph on device kernels: a step with a new key runs uncaptured (stream 0), a repeated key is recorded once
//      and replayed (the replay reads the inputs of its own step, and an argument offered with the same key never
//      reaches the device), a changed key runs uncaptured and is then recorded with its new argument; work on a
//      stream forked from the capture stream and joined back is part of the graph (it reruns at every replay).
//   2. On linear runs with Linear_GK (both GradParallelLinked paths: an ion on the k_z operator, a kinetic electron on
//      the base path with the kz hypercollisions and the dissipation tail) and Solver_GK, RungeKutta4 captures the step
//      once and its state and fields after several steps are bit for bit those of the same run stepped uncaptured
//      (the same Solver_GK behind a wrapper that is not capturable), on: electromagnetic (fapar, fbpar) with
//      adaptive dt; electrostatic with fixed dt; collisions (conservation terms); Boltzmann electrons; nx = 1.
//      "Bit for bit" (expect_same_finite_run): both runs finite everywhere and moved away from their seeds, then every
//      species' state and phi, apar and bpar copied back and compared byte for byte (memcmp), and t likewise.
//   3. Switched storage: on that electromagnetic run, steps on new Fields, then on new MomentsG (each holding the old
//      ones' values) are recorded again, write the new storage and leave the old untouched, and end bit for bit as
//      the uncaptured run of the same sequence; StepGraph alone does the same on device buffers keyed as fields.
//   4. The capability queries: Linear_GK::rhs_capturable() is false with hyperz, a closure (Beer 4+2), the local
//      limit, cuFFT callbacks (use_fft_callbacks) or NTFT (nonTwist); Solver_GK::field_solve_capturable() is false with
//      use_NCCL = false (pinned host nbar).
// Part 2a (a nonlinear term when dt is fixed; RungeKutta3):
//   5. With fixed dt, RungeKutta3 and RungeKutta4 with Nonlinear_GK capture the step once, and the state and fields
//      after several steps are bit for bit those of the same run stepped uncaptured, on: FusedNL electrostatic (rk3 and
//      rk4) and electromagnetic (fapar, fbpar, two kinetic species, collisions); the real-space path (Nx outside
//      FusedNL's lengths) electrostatic and electromagnetic; and RungeKutta3 without a nonlinear term. The nonlinear
//      term is active in these runs: the fused electrostatic run ends away from the same run without it.
//   6. Nonlinear_GK::nlps_capturable() is true on both paths and false on the real-space path with cuFFT callbacks
//      (use_fft_callbacks) or NTFT (phase_mult); the fused path has no cuFFT, so callbacks leave it capturable.
// Part 2b (adaptive dt computed on the device, StepDt):
//   7. With adaptive dt, RungeKutta3 and RungeKutta4 with Nonlinear_GK capture the step once, and the state, fields, t
//      and every step's dt are bit for bit those of the same run stepped uncaptured, which computes dt on the host
//      from the maxima read back (the base's path), on: FusedNL electrostatic (rk3 and rk4) and electromagnetic (two
//      kinetic species, collisions); the real-space path electrostatic (rk3) and electromagnetic (rk3, rk4); the const
//      hypercollisions (nu_hyper_lm = 0.1; the coefficient vt/vtmax nu_hyper_lm/dt read from device memory), with one
//      species and with two kinetic species, whose coefficients differ (vt/vtmax 1/60.9 for the ions, 1 for the
//      electrons); and RungeKutta3 without a nonlinear term. Every deck is linked with end damping, whose amp the k_z
//      operator's scatter (ions) and the chain grid's tail (kinetic electrons) read from device memory. dt takes at
//      least three values over the captured steps of the nonlinear runs (the decks' weak linear drifts let the
//      nonlinear CFL frequency decide it), so each replay must use its own step's dt.
// Run on one GPU: ./test_b6_step_graph
#include <unistd.h>
#include <cerrno>
#include <algorithm>
#include <cmath>
#include <cstdint>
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
#include "solver.h"
#include "linear.h"
#include "nonlinear.h"
#include "nl_fused.h"
#include "timestepper.h"
#include "step_graph.h"

namespace {

// ---------- 1. StepGraph on device kernels ----------

__global__ void scale_into(float* out, const float* in, float a, int n)
{
  const int i = blockIdx.x*blockDim.x + threadIdx.x;
  if (i < n) out[i] = a*in[i];
}

__global__ void add_one(float* out, const float* in, int n)
{
  const int i = blockIdx.x*blockDim.x + threadIdx.x;
  if (i < n) out[i] = in[i] + 1.f;
}

constexpr int kN = 1000;

std::vector<float> to_host(const float* d)
{
  std::vector<float> h(kN);
  EXPECT_EQ(cudaMemcpy(h.data(), d, sizeof(float)*kN, cudaMemcpyDeviceToHost), cudaSuccess);
  return h;
}

void fill(float* d, float offset)
{
  std::vector<float> h(kN);
  for (int i = 0; i < kN; ++i) h[i] = offset + i;
  ASSERT_EQ(cudaMemcpy(d, h.data(), sizeof(float)*kN, cudaMemcpyHostToDevice), cudaSuccess);
}

TEST(B6StepGraph, RepeatedKeyIsRecordedOnceAndAChangedKeyRecordsTheNewArgument) {
  float *in = nullptr, *out = nullptr;
  ASSERT_EQ(cudaMalloc(&in, sizeof(float)*kN), cudaSuccess);
  ASSERT_EQ(cudaMalloc(&out, sizeof(float)*kN), cudaSuccess);
  int state_tag = 0, other_tag = 0;
  {
    StepGraph graph;
    std::vector<cudaStream_t> issued;  // the stream of each issue call: 0 uncaptured, else the capture stream
    const auto step = [&](float a) {
      return [&issued, in, out, a](cudaStream_t s) {
        issued.push_back(s);
        scale_into<<<(kN + 255)/256, 256, 0, s>>>(out, in, a, kN);
      };
    };
    const auto expect_out = [&](float a, float offset, const char* what) {
      const std::vector<float> h = to_host(out);
      for (int i = 0; i < kN; ++i) ASSERT_EQ(h[i], a*(offset + i)) << what << ", element " << i;
    };

    fill(in, 0.f);
    graph.run({2.0, &state_tag, nullptr}, step(2.f));  // a new key: uncaptured
    expect_out(2.f, 0.f, "first step");
    ASSERT_EQ(issued.size(), 1u);
    EXPECT_EQ(issued[0], static_cast<cudaStream_t>(0));
    EXPECT_EQ(graph.captures(), 0);

    fill(in, 3.f);
    graph.run({2.0, &state_tag, nullptr}, step(2.f));  // repeated: recorded, then launched
    expect_out(2.f, 3.f, "recorded step");
    ASSERT_EQ(issued.size(), 2u);
    EXPECT_NE(issued[1], static_cast<cudaStream_t>(0));
    EXPECT_EQ(graph.captures(), 1);

    // the same key again: the recorded factor 2 runs on the new input; the factor 5 offered here is never issued
    fill(in, 7.f);
    graph.run({2.0, &state_tag, nullptr}, step(5.f));
    expect_out(2.f, 7.f, "replayed step");
    EXPECT_EQ(issued.size(), 2u);

    // changed dt bits: uncaptured with the new argument, then recorded with it
    graph.run({3.0, &state_tag, nullptr}, step(3.f));
    expect_out(3.f, 7.f, "changed dt, uncaptured");
    fill(in, 11.f);
    graph.run({3.0, &state_tag, nullptr}, step(3.f));
    expect_out(3.f, 11.f, "changed dt, recorded");
    EXPECT_EQ(issued.size(), 4u);
    EXPECT_EQ(graph.captures(), 2);
    fill(in, 13.f);
    graph.run({3.0, &state_tag, nullptr}, step(6.f));
    expect_out(3.f, 13.f, "changed dt, replayed");

    // changed state array: likewise
    graph.run({3.0, &other_tag, nullptr}, step(4.f));
    graph.run({3.0, &other_tag, nullptr}, step(4.f));
    fill(in, 17.f);
    graph.run({3.0, &other_tag, nullptr}, step(8.f));
    expect_out(4.f, 17.f, "changed array, replayed");
    EXPECT_EQ(issued.size(), 6u);
    EXPECT_EQ(graph.captures(), 3);
  }
  EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  cudaFree(in);
  cudaFree(out);
  EXPECT_EQ(cudaGetLastError(), cudaSuccess);
}

TEST(B6StepGraph, ChangedFieldsKeyRecordsAgainAndWritesOnlyTheNewStorage) {
  float *in = nullptr, *out_a = nullptr, *out_b = nullptr;
  for (float** p : {&in, &out_a, &out_b}) ASSERT_EQ(cudaMalloc(p, sizeof(float)*kN), cudaSuccess);
  int state_tag = 0;
  {
    StepGraph graph;
    int issued = 0;
    // the step writes the "fields" of its key: out_a or out_b
    const auto step = [&](float* out) {
      return [&issued, in, out](cudaStream_t s) {
        issued++;
        scale_into<<<(kN + 255)/256, 256, 0, s>>>(out, in, 2.f, kN);
      };
    };
    fill(in, 0.f);
    for (int i = 0; i < 3; ++i) graph.run({1.0, &state_tag, out_a}, step(out_a));  // run, record, replay on out_a
    EXPECT_EQ(graph.captures(), 1);
    EXPECT_EQ(issued, 2);

    // the same dt and state, other fields: uncaptured, recorded, replayed on out_b; out_a keeps what it held
    fill(out_a, -1.f);
    fill(in, 5.f);
    for (int i = 0; i < 3; ++i) graph.run({1.0, &state_tag, out_b}, step(out_b));
    EXPECT_EQ(graph.captures(), 2);
    EXPECT_EQ(issued, 4);
    const std::vector<float> a = to_host(out_a), b = to_host(out_b);
    for (int i = 0; i < kN; ++i) {
      ASSERT_EQ(b[i], 2.f*(5.f + i)) << "new storage, element " << i;
      ASSERT_EQ(a[i], -1.f + i) << "old storage written after the switch, element " << i;
    }
  }
  EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  for (float* p : {in, out_a, out_b}) cudaFree(p);
  EXPECT_EQ(cudaGetLastError(), cudaSuccess);
}

TEST(B6StepGraph, WorkOnAForkedAndJoinedStreamIsPartOfTheGraph) {
  float *in = nullptr, *mid = nullptr, *side = nullptr, *out = nullptr;
  for (float** p : {&in, &mid, &side, &out}) ASSERT_EQ(cudaMalloc(p, sizeof(float)*kN), cudaSuccess);
  cudaStream_t helper = nullptr;
  cudaEvent_t forked = nullptr, joined = nullptr;
  ASSERT_EQ(cudaStreamCreateWithFlags(&helper, cudaStreamDefault), cudaSuccess);
  ASSERT_EQ(cudaEventCreateWithFlags(&forked, cudaEventDisableTiming), cudaSuccess);
  ASSERT_EQ(cudaEventCreateWithFlags(&joined, cudaEventDisableTiming), cudaSuccess);
  int state_tag = 0;
  {
    StepGraph graph;
    // out = 3 (2 in + 1): the + 1 on the helper stream, between two kernels on the step's stream
    const auto step = [&](cudaStream_t s) {
      scale_into<<<(kN + 255)/256, 256, 0, s>>>(mid, in, 2.f, kN);
      cudaEventRecord(forked, s);
      cudaStreamWaitEvent(helper, forked, 0);
      add_one<<<(kN + 255)/256, 256, 0, helper>>>(side, mid, kN);
      cudaEventRecord(joined, helper);
      cudaStreamWaitEvent(s, joined, 0);
      scale_into<<<(kN + 255)/256, 256, 0, s>>>(out, side, 3.f, kN);
    };
    // uncaptured, recorded, then two replays: the helper's work reruns with each new input
    for (float offset : {0.f, 11.f, 23.f, 31.f}) {
      fill(in, offset);
      graph.run({0.5, &state_tag, nullptr}, step);
      const std::vector<float> h = to_host(out);
      for (int i = 0; i < kN; ++i) ASSERT_EQ(h[i], 3.f*(2.f*(offset + i) + 1.f)) << "offset " << offset << ", " << i;
    }
    EXPECT_EQ(graph.captures(), 1);
  }
  EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  cudaEventDestroy(forked);
  cudaEventDestroy(joined);
  cudaStreamDestroy(helper);
  for (float* p : {in, mid, side, out}) cudaFree(p);
  EXPECT_EQ(cudaGetLastError(), cudaSuccess);
}

// ---------- 2. RungeKutta4 captured against uncaptured ----------

class DeckFile {
 public:
  explicit DeckFile(const std::string& body) {
    std::string dir_template = (std::filesystem::temp_directory_path() / "gx_test_b6_XXXXXX").string();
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
const std::string ION_ELECTRON_COLLISIONS =
    "[species]\n z = [1.0, -1.0]\n mass = [1.0, 2.7e-4]\n dens = [1.0, 1.0]\n temp = [1.0, 1.0]\n"
    " tprim = [2.49, 2.49]\n fprim = [0.8, 0.8]\n vnewk = [0.01, 0.01]\n type = [\"ion\", \"electron\"]\n"
    "[Boltzmann]\n add_Boltzmann_species = false\n";
// Fixed dt for kinetic electrons at beta = 0, where the electrostatic shear-Alfven (omega_H) mode sets the step. GX's
// bound for it (Linear_GK::get_max_frequency, omega_max[2] = vtmax kz_max |gradpar| bmag_max / kperp_min) is
// 60.9 x 4 x 0.714 x 12 = 2.1e3 on these s-alpha decks (vte = 60.9; kz_max = Nz/2 = 4; gradpar = 1/(q Rmaj), q 1.4,
// Rmaj 1; kperp_min = 0.1 with y0 = x0 = 10; bmag_max = 1/(1 - eps) = 1.2), against 2.83 (RK4) and 1.73 (RK3) on the
// imaginary axis. 2.5e-4 keeps omega_max dt near 0.5. At 0.005 (omega_max dt about 10) the step is unstable: the
// linear decks, which seed only ky > 0, still passed their checks over 6 steps, while the nonlinear term fills the
// low-kperp zonal modes and the fused electrostatic two-species run reached NaN in both builds, which compared equal
// byte for byte (B6P2 round 1 on the A100).
const std::string ES_KINETIC_ELECTRON_DT = " dt = 0.00025\n fixed_dt = true\n";
const std::string ION_BOLTZMANN_ELECTRONS =
    "[species]\n z = [1.0]\n mass = [1.0]\n dens = [1.0]\n temp = [1.0]\n tprim = [2.49]\n fprim = [0.8]\n"
    " vnewk = [0.0]\n type = [\"ion\"]\n"
    "[Boltzmann]\n add_Boltzmann_species = true\n Boltzmann_type = \"electrons\"\n tau_fac = 1.0\n";

// A linear, linked, RK4 s-alpha deck with the kz hypercollisions of the linear decks
std::string make_deck(int nspecies, int nx, const std::string& physics, const std::string& time,
                      const std::string& dissipation, const std::string& expert, const std::string& species)
{
  return "[Dimensions]\n ntheta = 8\n nperiod = 1\n ny = 8\n nx = " + std::to_string(nx) +
         "\n nhermite = 4\n nlaguerre = 2\n nspecies = " + std::to_string(nspecies) + "\n"
         "[Domain]\n y0 = 10.0\n x0 = 10.0\n boundary = \"linked\"\n"
         "[Physics]\n nonlinear_mode = false\n" + physics +
         "[Time]\n scheme = \"rk4\"\n nstep = 6\n" + time +
         "[Initialization]\n ikpar_init = 0\n init_field = \"density\"\n init_amp = 1.0e-3\n"
         "[Dissipation]\n hypercollisions = true\n" + dissipation +
         "[Expert]\n" + expert +
         "[Geometry]\n geo_option = \"s-alpha\"\n qinp = 1.4\n shat = 0.8\n" + species;
}

// scale: a factor on the amplitudes (the nonlinear runs take larger ones, so that the nonlinear term is well above the
// state's round-off)
void seed_species_state(MomentsG* G, Grids* grids, int species_tag, float scale = 1.0f)
{
  const size_t n = static_cast<size_t>(grids->NakyNakxNz) * grids->Nmoms;
  std::vector<cuComplex> host(n, make_cuComplex(0.0f, 0.0f));
  for (int m = 0; m < grids->Nm; ++m) {
    for (int l = 0; l < grids->Nl; ++l) {
      for (int iz = 0; iz < grids->Nz; ++iz) {
        for (int ikx = 0; ikx < grids->Nakx / 2 + 1; ++ikx) {
          for (int iky = 1; iky < grids->Naky; ++iky) {
            const size_t idx = static_cast<size_t>(iky) + grids->Naky * (ikx + grids->Nakx *
                               (iz + grids->Nz * (l + grids->Nl * m)));
            const float phase = 0.13f * (iky + 1) + 0.07f * (ikx + 1) + 0.19f * iz +
                                0.31f * l + 0.23f * m + 1.1f * species_tag;
            const float amp = scale * (species_tag == 0 ? 1.0e-3f : 2.3e-3f) / static_cast<float>(1 + l + m);
            host[idx] = make_cuComplex(amp * std::cos(phase), amp * std::sin(phase));
          }
        }
      }
    }
  }
  ASSERT_EQ(cudaMemcpy(G->G(), host.data(), sizeof(cuComplex) * n, cudaMemcpyHostToDevice), cudaSuccess);
}

// Solver_GK's field solve behind the default capability (false): RungeKutta4 then steps uncaptured, with the same work
class UncapturedSolver : public Solver {
 public:
  explicit UncapturedSolver(Solver& solver) : solver_(solver) {}
  void fieldSolve(MomentsG** G, Fields* f, cudaStream_t stream) override { solver_.fieldSolve(G, f, stream); }

 private:
  Solver& solver_;
};

struct RunResult {
  std::vector<std::vector<cuComplex>> g;       // per species, every local moment
  std::vector<std::vector<cuComplex>> g_seed;  // the same before the first step
  std::vector<cuComplex> phi, apar, bpar;
  int captures = -1;
  bool rhs_capturable = false, field_solve_capturable = false;
  bool nlps_capturable = false, fused = false;  // run_stepper: the nonlinear term's capability and path
  double t = 0.;
  std::vector<double> dts;  // run_stepper: dt after each step
};

std::vector<cuComplex> copy_back(const cuComplex* d, size_t n)
{
  std::vector<cuComplex> h(n);
  EXPECT_EQ(cudaMemcpy(h.data(), d, sizeof(cuComplex) * n, cudaMemcpyDeviceToHost), cudaSuccess);
  return h;
}

RunResult run(const std::string& deck, bool captured, int nsteps)
{
  RunResult r;
  DeckFile file(deck);
  Parameters pars(0, 1, MPI_COMM_WORLD);
  pars.get_nml_vars(file.name());
  Grids grids(&pars);
  S_alpha_geo geo(&pars, &grids);
  Linear_GK linear(&pars, &grids, &geo);
  Solver_GK solver_gk(&pars, &grids, &geo);
  UncapturedSolver uncaptured(solver_gk);
  Solver& solver = captured ? static_cast<Solver&>(solver_gk) : static_cast<Solver&>(uncaptured);
  Fields fields(&pars, &grids);
  r.rhs_capturable = linear.rhs_capturable();
  r.field_solve_capturable = solver_gk.field_solve_capturable();

  std::vector<MomentsG*> G;
  for (int is = 0; is < grids.Nspecies; ++is) {
    G.push_back(new MomentsG(&pars, &grids, is));
    seed_species_state(G.back(), &grids, is);
  }
  const size_t ng = static_cast<size_t>(grids.NakyNakxNz) * grids.Nmoms;
  for (MomentsG* m : G) r.g_seed.push_back(copy_back(m->G(), ng));
  solver_gk.fieldSolve(G.data(), &fields);
  {
    RungeKutta4 rk4(&linear, nullptr, &solver, &pars, &grids, nullptr, nullptr, pars.dt);
    for (int step = 0; step < nsteps; ++step) EXPECT_TRUE(rk4.advance(&r.t, G.data(), &fields));
    EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    r.captures = rk4.step_captures();
  }
  for (MomentsG* m : G) r.g.push_back(copy_back(m->G(), ng));
  r.phi = copy_back(fields.phi, grids.NakyNakxNz);
  r.apar = copy_back(fields.apar, grids.NakyNakxNz);
  r.bpar = copy_back(fields.bpar, grids.NakyNakxNz);
  for (MomentsG* m : G) delete m;
  EXPECT_EQ(cudaGetLastError(), cudaSuccess);
  return r;
}

bool same_bits(const std::vector<cuComplex>& a, const std::vector<cuComplex>& b)
{
  return a.size() == b.size() && std::memcmp(a.data(), b.data(), sizeof(cuComplex) * a.size()) == 0;
}

double norm(const std::vector<cuComplex>& a)
{
  double s = 0.;
  for (const cuComplex& c : a) s += static_cast<double>(c.x) * c.x + static_cast<double>(c.y) * c.y;
  return s;
}

// by the exponent bits: hipcc compiles this file with -ffast-math, whose -ffinite-math-only may fold std::isfinite to
// true
bool finite_bits(float x)
{
  uint32_t u;
  std::memcpy(&u, &x, sizeof u);
  return (u & 0x7f800000u) != 0x7f800000u;
}

bool all_finite(const std::vector<cuComplex>& a)
{
  for (const cuComplex& c : a)
    if (!finite_bits(c.x) || !finite_bits(c.y)) return false;
  return true;
}

// The captured run (cap) against the uncaptured one (ref). Both must be finite everywhere first: same_bits is a byte
// comparison (memcmp), so two runs that blow up alike would compare equal NaN for NaN. Each run's species must have
// moved away from its seed and its fields be non-zero (em: apar and bpar too), so that the comparison is not of
// untouched or empty arrays. Then every species' state, phi, apar and bpar are compared byte for byte, and t bit for
// bit.
void expect_same_finite_run(const char* what, const RunResult& cap, const RunResult& ref, bool em)
{
  ASSERT_EQ(cap.g.size(), ref.g.size()) << what;
  for (const RunResult* r : {&cap, &ref}) {
    const char* which = r == &cap ? "captured" : "uncaptured";
    ASSERT_EQ(r->g_seed.size(), r->g.size()) << what;
    for (size_t is = 0; is < r->g.size(); ++is) {
      ASSERT_TRUE(all_finite(r->g[is])) << what << ": the " << which << " run's species " << is << " is not finite";
      EXPECT_FALSE(same_bits(r->g[is], r->g_seed[is])) << what << ": the " << which << " run's species " << is
                                                        << " did not move from its seed";
      EXPECT_GT(norm(r->g[is]), 0.) << what;
    }
    for (const std::vector<cuComplex>* field : {&r->phi, &r->apar, &r->bpar})
      ASSERT_TRUE(all_finite(*field)) << what << ": the " << which << " run's fields are not finite";
    EXPECT_GT(norm(r->phi), 0.) << what << ": " << which << " phi";
    if (em) {
      EXPECT_GT(norm(r->apar), 0.) << what << ": " << which << " apar";
      EXPECT_GT(norm(r->bpar), 0.) << what << ": " << which << " bpar";
    }
  }
  EXPECT_EQ(std::memcmp(&cap.t, &ref.t, sizeof(double)), 0) << what;
  for (size_t is = 0; is < cap.g.size(); ++is)
    EXPECT_TRUE(same_bits(cap.g[is], ref.g[is])) << what << ": species " << is << " differs from the uncaptured run";
  EXPECT_TRUE(same_bits(cap.phi, ref.phi)) << what << ": phi";
  EXPECT_TRUE(same_bits(cap.apar, ref.apar)) << what << ": apar";
  EXPECT_TRUE(same_bits(cap.bpar, ref.bpar)) << what << ": bpar";
}

void expect_captured_equals_uncaptured(const char* what, const std::string& deck, bool em)
{
  constexpr int kSteps = 6;
  const RunResult cap = run(deck, true, kSteps);
  const RunResult ref = run(deck, false, kSteps);
  ASSERT_TRUE(cap.rhs_capturable) << what;
  ASSERT_TRUE(cap.field_solve_capturable) << what;
  EXPECT_EQ(cap.captures, 1) << what << ": the step is recorded once (dt and the arrays do not change)";
  EXPECT_EQ(ref.captures, 0) << what << ": the reference steps uncaptured";
  expect_same_finite_run(what, cap, ref, em);
}

TEST(B6StepGraph, CapturedLinearStepIsBitwiseTheUncapturedOne) {
#if defined(__HIPCC__)
  GTEST_SKIP() << "RungeKutta4 takes the uncaptured step under HIP until a ROCm receipt exists (ts_rk4.cu)";
#endif
  expect_captured_equals_uncaptured(
      "electromagnetic, adaptive dt",
      make_deck(2, 8, " beta = 0.01\n fapar = 1.0\n fbpar = 1.0\n", " dt = 0.01\n dt_max = 0.01\n fixed_dt = false\n",
                "", "", ION_ELECTRON), true);
  expect_captured_equals_uncaptured(
      "electrostatic, fixed dt",
      make_deck(2, 8, " beta = 0.0\n", ES_KINETIC_ELECTRON_DT, "", "", ION_ELECTRON), false);
  expect_captured_equals_uncaptured(
      "collisions",
      make_deck(2, 8, " beta = 0.0\n", ES_KINETIC_ELECTRON_DT, "", "", ION_ELECTRON_COLLISIONS), false);
  expect_captured_equals_uncaptured(
      "Boltzmann electrons",
      make_deck(1, 8, " beta = 0.0\n", " dt = 0.01\n fixed_dt = true\n", "", "", ION_BOLTZMANN_ELECTRONS), false);
  expect_captured_equals_uncaptured(
      "nx = 1 (one link per chain)",
      make_deck(2, 1, " beta = 0.0\n", ES_KINETIC_ELECTRON_DT, "", "", ION_ELECTRON), false);
}

// The run of `run`, switching storage between phases: kSwitchSteps steps on (G, F), then on (G, F2) with F2 a new
// Fields holding F's values, then on (G2, F2) with G2 new MomentsG holding G's values. Returns the final G2 and F2,
// and whether F and G kept their values over the phases after the switch away from them.
struct SwitchResult {
  std::vector<std::vector<cuComplex>> g;
  std::vector<cuComplex> phi, apar, bpar;
  bool old_fields_untouched = false, old_state_untouched = false, new_fields_written = false,
       new_state_written = false;
  int captures = -1;
};

constexpr int kSwitchSteps = 3;

SwitchResult run_with_switches(const std::string& deck, bool captured)
{
  SwitchResult r;
  DeckFile file(deck);
  Parameters pars(0, 1, MPI_COMM_WORLD);
  pars.get_nml_vars(file.name());
  Grids grids(&pars);
  S_alpha_geo geo(&pars, &grids);
  Linear_GK linear(&pars, &grids, &geo);
  Solver_GK solver_gk(&pars, &grids, &geo);
  UncapturedSolver uncaptured(solver_gk);
  Solver& solver = captured ? static_cast<Solver&>(solver_gk) : static_cast<Solver&>(uncaptured);
  const size_t nf = grids.NakyNakxNz, ng = static_cast<size_t>(grids.NakyNakxNz) * grids.Nmoms;
  const auto fields_bytes = [&](const Fields& f) {
    std::vector<cuComplex> v = copy_back(f.phi, nf), a = copy_back(f.apar, nf), b = copy_back(f.bpar, nf);
    v.insert(v.end(), a.begin(), a.end());
    v.insert(v.end(), b.begin(), b.end());
    return v;
  };
  const auto copy_fields = [&](Fields& to, const Fields& from) {
    EXPECT_EQ(cudaMemcpy(to.phi, from.phi, sizeof(cuComplex) * nf, cudaMemcpyDeviceToDevice), cudaSuccess);
    EXPECT_EQ(cudaMemcpy(to.apar, from.apar, sizeof(cuComplex) * nf, cudaMemcpyDeviceToDevice), cudaSuccess);
    EXPECT_EQ(cudaMemcpy(to.bpar, from.bpar, sizeof(cuComplex) * nf, cudaMemcpyDeviceToDevice), cudaSuccess);
  };

  Fields f1(&pars, &grids), f2(&pars, &grids);
  std::vector<MomentsG*> g1, g2;
  for (int is = 0; is < grids.Nspecies; ++is) {
    g1.push_back(new MomentsG(&pars, &grids, is));
    g2.push_back(new MomentsG(&pars, &grids, is));
    seed_species_state(g1.back(), &grids, is);
  }
  solver_gk.fieldSolve(g1.data(), &f1);
  {
    RungeKutta4 rk4(&linear, nullptr, &solver, &pars, &grids, nullptr, nullptr, pars.dt);
    double t = 0.;
    for (int step = 0; step < kSwitchSteps; ++step) EXPECT_TRUE(rk4.advance(&t, g1.data(), &f1));

    // new fields: F2 = F; then steps on (G, F2)
    EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    copy_fields(f2, f1);
    const std::vector<cuComplex> f1_at_switch = fields_bytes(f1), f2_at_switch = fields_bytes(f2);
    for (int step = 0; step < kSwitchSteps; ++step) EXPECT_TRUE(rk4.advance(&t, g1.data(), &f2));
    EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    r.old_fields_untouched = same_bits(fields_bytes(f1), f1_at_switch);
    r.new_fields_written = !same_bits(fields_bytes(f2), f2_at_switch);

    // new state: G2 = G; then steps on (G2, F2)
    std::vector<std::vector<cuComplex>> g1_at_switch;
    for (int is = 0; is < grids.Nspecies; ++is) {
      EXPECT_EQ(cudaMemcpy(g2[is]->G(), g1[is]->G(), sizeof(cuComplex) * ng, cudaMemcpyDeviceToDevice), cudaSuccess);
      g1_at_switch.push_back(copy_back(g1[is]->G(), ng));
    }
    for (int step = 0; step < kSwitchSteps; ++step) EXPECT_TRUE(rk4.advance(&t, g2.data(), &f2));
    EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    r.old_state_untouched = r.new_state_written = true;
    for (int is = 0; is < grids.Nspecies; ++is) {
      r.old_state_untouched &= same_bits(copy_back(g1[is]->G(), ng), g1_at_switch[is]);
      r.new_state_written &= !same_bits(copy_back(g2[is]->G(), ng), g1_at_switch[is]);
    }
    r.captures = rk4.step_captures();
  }
  for (MomentsG* m : g2) r.g.push_back(copy_back(m->G(), ng));
  r.phi = copy_back(f2.phi, nf);
  r.apar = copy_back(f2.apar, nf);
  r.bpar = copy_back(f2.bpar, nf);
  for (MomentsG* m : g1) delete m;
  for (MomentsG* m : g2) delete m;
  EXPECT_EQ(cudaGetLastError(), cudaSuccess);
  return r;
}

TEST(B6StepGraph, SwitchedStorageIsRecordedAgainWritesTheNewAndLeavesTheOld) {
#if defined(__HIPCC__)
  GTEST_SKIP() << "RungeKutta4 takes the uncaptured step under HIP until a ROCm receipt exists (ts_rk4.cu)";
#endif
  const std::string deck = make_deck(2, 8, " beta = 0.01\n fapar = 1.0\n fbpar = 1.0\n",
                                     " dt = 0.01\n dt_max = 0.01\n fixed_dt = false\n", "", "", ION_ELECTRON);
  const SwitchResult cap = run_with_switches(deck, true);
  const SwitchResult ref = run_with_switches(deck, false);
  EXPECT_EQ(cap.captures, 3) << "one record per phase: (G, F), (G, F2), (G2, F2)";
  EXPECT_EQ(ref.captures, 0);
  for (const SwitchResult* r : {&cap, &ref}) {
    const char* which = r == &cap ? "captured" : "uncaptured";
    EXPECT_TRUE(r->old_fields_untouched) << which << ": the old fields were written after the switch";
    EXPECT_TRUE(r->new_fields_written) << which << ": the new fields were not written";
    EXPECT_TRUE(r->old_state_untouched) << which << ": the old state was written after the switch";
    EXPECT_TRUE(r->new_state_written) << which << ": the new state was not written";
  }
  ASSERT_EQ(cap.g.size(), ref.g.size());
  // finite first: the comparison below is byte for byte (memcmp), which a blow-up in both runs would pass
  for (const SwitchResult* r : {&cap, &ref}) {
    for (const std::vector<cuComplex>& g : r->g) ASSERT_TRUE(all_finite(g)) << (r == &cap ? "captured" : "uncaptured");
    for (const std::vector<cuComplex>* f : {&r->phi, &r->apar, &r->bpar})
      ASSERT_TRUE(all_finite(*f)) << (r == &cap ? "captured" : "uncaptured");
  }
  for (size_t is = 0; is < cap.g.size(); ++is)
    EXPECT_TRUE(same_bits(cap.g[is], ref.g[is])) << "species " << is << " differs from the uncaptured run";
  EXPECT_TRUE(same_bits(cap.phi, ref.phi)) << "phi";
  EXPECT_TRUE(same_bits(cap.apar, ref.apar)) << "apar";
  EXPECT_TRUE(same_bits(cap.bpar, ref.bpar)) << "bpar";
}

// ---------- 4. The capability queries ----------

struct Capability {
  bool rhs, field_solve;
};

// A linear NTFT deck (gx-notes evidence/fix_tests/u3_ntft/inputs/ntft_lin_hz.in without hyperz, on RK4): rhs runs
// GradParallelNTFT, which takes no stream. Linear_GK then has no GradParallelLinked (linked_par == nullptr), and
// rhs_capturable() refuses it through that.
const std::string NTFT_DECK =
    "[Dimensions]\n ntheta = 16\n nperiod = 1\n ny = 16\n nx = 16\n nhermite = 4\n nlaguerre = 2\n nspecies = 1\n"
    "[Domain]\n y0 = 10.0\n boundary = \"linked\"\n jtwist = 1\n nonTwist = true\n"
    "[Physics]\n beta = 0.0\n nonlinear_mode = false\n"
    "[Time]\n dt = 0.05\n nstep = 6\n scheme = \"rk4\"\n fixed_dt = true\n"
    "[Initialization]\n random_init = true\n random_seed = 22\n init_field = \"all\"\n init_amp = 1.0e-2\n"
    "[Geometry]\n geo_option = \"s-alpha\"\n eps = 0.18\n Rmaj = 2.77778\n qinp = 1.4\n shat = 0.8\n shift = 0.0\n"
    "[species]\n z = [1.0]\n mass = [1.0]\n dens = [1.0]\n temp = [1.0]\n tprim = [2.49]\n fprim = [0.8]\n"
    " vnewk = [0.0]\n type = [\"ion\"]\n"
    "[Boltzmann]\n add_Boltzmann_species = true\n Boltzmann_type = \"electrons\"\n tau_fac = 1.0\n"
    "[Dissipation]\n closure_model = \"none\"\n hypercollisions = true\n"
    "[Expert]\n use_fft_callbacks = false\n";

Capability capability(const std::string& deck, bool use_nccl)
{
  DeckFile file(deck);
  Parameters pars(0, 1, MPI_COMM_WORLD);
  pars.get_nml_vars(file.name());
  pars.use_NCCL = use_nccl;
  Grids grids(&pars);
  S_alpha_geo geo(&pars, &grids);
  Linear_GK linear(&pars, &grids, &geo);
  Solver_GK solver(&pars, &grids, &geo);
  return {linear.rhs_capturable(), solver.field_solve_capturable()};
}

TEST(B6StepGraph, CapabilityQueriesExcludeTheHelpersWithoutAStream) {
  const std::string time = " dt = 0.005\n fixed_dt = true\n";
  const Capability linked = capability(make_deck(2, 8, " beta = 0.0\n", time, "", "", ION_ELECTRON), true);
  EXPECT_TRUE(linked.rhs);
  EXPECT_TRUE(linked.field_solve);
  EXPECT_FALSE(capability(make_deck(2, 8, " beta = 0.0\n", time, " hyperz = true\n", "", ION_ELECTRON), true).rhs)
      << "hyperz";
  EXPECT_FALSE(capability(make_deck(2, 8, " beta = 0.0\n", time, " closure_model = \"beer4+2\"\n", "", ION_ELECTRON),
                          true).rhs)
      << "Beer 4+2 closure";
  EXPECT_FALSE(capability(make_deck(2, 8, " beta = 0.0\n", time, "", " local_limit = true\n", ION_ELECTRON), true).rhs)
      << "local limit";
  EXPECT_FALSE(capability(make_deck(2, 8, " beta = 0.0\n", time, "", "", ION_ELECTRON), false).field_solve)
      << "use_NCCL = false: nbar in pinned host memory";
  const Capability callbacks =
      capability(make_deck(2, 8, " beta = 0.0\n", time, "", " use_fft_callbacks = true\n", ION_ELECTRON), true);
  EXPECT_FALSE(callbacks.rhs) << "use_fft_callbacks: cuFFT callbacks";
  EXPECT_TRUE(callbacks.field_solve);
  EXPECT_FALSE(capability(NTFT_DECK, true).rhs) << "NTFT (nonTwist): GradParallelNTFT takes no stream";
}

// ---------- 5. Part 2a: RungeKutta3, and a nonlinear term with fixed dt, captured against uncaptured ----------

// A linked s-alpha deck with fixed dt and the cyc and w7x decks' dissipation (hypercollisions, hyper); nonlinear or
// linear. nxy (Nx = Ny) chooses the nonlinear term's path: 32 is one of FusedNL's lengths, 16 is not (the real-space
// path). time: the [Time] lines after the scheme and nstep (kinetic electrons at beta = 0: ES_KINETIC_ELECTRON_DT).
std::string make_step_deck(const std::string& scheme, bool nonlinear, int nxy, int nspecies, const std::string& physics,
                           const std::string& expert, const std::string& species,
                           const std::string& time = " dt = 0.005\n fixed_dt = true\n")
{
  return "[Dimensions]\n ntheta = 8\n nperiod = 1\n ny = " + std::to_string(nxy) + "\n nx = " + std::to_string(nxy) +
         "\n nhermite = 4\n nlaguerre = 2\n nspecies = " + std::to_string(nspecies) + "\n"
         "[Domain]\n y0 = 10.0\n x0 = 10.0\n boundary = \"linked\"\n"
         "[Physics]\n nonlinear_mode = " + (nonlinear ? "true" : "false") + "\n" + physics +
         "[Time]\n scheme = \"" + scheme + "\"\n nstep = 6\n" + time +
         "[Initialization]\n ikpar_init = 0\n init_field = \"density\"\n init_amp = 1.0e-3\n"
         "[Dissipation]\n hypercollisions = true\n hyper = true\n D_hyper = 0.05\n"
         "[Expert]\n" + expert +
         "[Geometry]\n geo_option = \"s-alpha\"\n qinp = 1.4\n shat = 0.8\n" + species;
}

constexpr float kNonlinearSeedScale = 30.0f;

// The run of `run` with the deck's scheme (rk3 or rk4) and, on a nonlinear deck, Nonlinear_GK (without it when
// drop_nonlinear: the same grids, seeds and steps with no nonlinear term)
RunResult run_stepper(const std::string& deck, bool captured, int nsteps, bool drop_nonlinear = false)
{
  RunResult r;
  DeckFile file(deck);
  Parameters pars(0, 1, MPI_COMM_WORLD);
  pars.get_nml_vars(file.name());
  Grids grids(&pars);
  S_alpha_geo geo(&pars, &grids);
  Linear_GK linear(&pars, &grids, &geo);
  std::unique_ptr<Nonlinear_GK> nonlinear;
  if (!pars.linear && !drop_nonlinear) nonlinear = std::make_unique<Nonlinear_GK>(&pars, &grids, &geo);
  Solver_GK solver_gk(&pars, &grids, &geo);
  UncapturedSolver uncaptured(solver_gk);
  Solver& solver = captured ? static_cast<Solver&>(solver_gk) : static_cast<Solver&>(uncaptured);
  Fields fields(&pars, &grids);
  r.rhs_capturable = linear.rhs_capturable();
  r.field_solve_capturable = solver_gk.field_solve_capturable();
  r.nlps_capturable = nonlinear && nonlinear->nlps_capturable();
  r.fused = nonlinear && FusedNL::supported(&pars, &grids);

  std::vector<MomentsG*> G;
  for (int is = 0; is < grids.Nspecies; ++is) {
    G.push_back(new MomentsG(&pars, &grids, is));
    seed_species_state(G.back(), &grids, is, pars.linear ? 1.0f : kNonlinearSeedScale);
  }
  const size_t ng = static_cast<size_t>(grids.NakyNakxNz) * grids.Nmoms;
  for (MomentsG* m : G) r.g_seed.push_back(copy_back(m->G(), ng));
  solver_gk.fieldSolve(G.data(), &fields);
  const auto steps = [&](auto& stepper) {
    for (int step = 0; step < nsteps; ++step) {
      EXPECT_TRUE(stepper.advance(&r.t, G.data(), &fields));
      r.dts.push_back(stepper.get_dt());
    }
    EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    r.captures = stepper.step_captures();
  };
  if (pars.scheme_opt == Tmethod::rk3) {
    RungeKutta3 rk3(&linear, nonlinear.get(), &solver, &pars, &grids, nullptr, nullptr, pars.dt);
    steps(rk3);
  } else {
    RungeKutta4 rk4(&linear, nonlinear.get(), &solver, &pars, &grids, nullptr, nullptr, pars.dt);
    steps(rk4);
  }
  for (MomentsG* m : G) r.g.push_back(copy_back(m->G(), ng));
  r.phi = copy_back(fields.phi, grids.NakyNakxNz);
  r.apar = copy_back(fields.apar, grids.NakyNakxNz);
  r.bpar = copy_back(fields.bpar, grids.NakyNakxNz);
  for (MomentsG* m : G) delete m;
  EXPECT_EQ(cudaGetLastError(), cudaSuccess);
  return r;
}

enum class NlPath { none, fused, real_space };

void expect_captured_step_equals_uncaptured(const char* what, const std::string& deck, NlPath path, bool em)
{
  constexpr int kSteps = 6;
  const RunResult cap = run_stepper(deck, true, kSteps);
  const RunResult ref = run_stepper(deck, false, kSteps);
  ASSERT_TRUE(cap.rhs_capturable) << what;
  ASSERT_TRUE(cap.field_solve_capturable) << what;
  if (path != NlPath::none) ASSERT_TRUE(cap.nlps_capturable) << what;
  ASSERT_EQ(cap.fused, path == NlPath::fused) << what << ": the nonlinear term's path";
  EXPECT_EQ(cap.captures, 1) << what << ": the step is recorded once (fixed dt, the same arrays)";
  EXPECT_EQ(ref.captures, 0) << what << ": the reference steps uncaptured";
  expect_same_finite_run(what, cap, ref, em);
}

const std::string EM_PHYSICS = " beta = 0.01\n fapar = 1.0\n fbpar = 1.0\n";
const std::string ES_PHYSICS = " beta = 0.0\n";

TEST(B6StepGraph, CapturedFixedDtStepWithANonlinearTermIsBitwiseTheUncapturedOne) {
#if defined(__HIPCC__)
  GTEST_SKIP() << "the steppers take the uncaptured step under HIP until a ROCm receipt exists (timestepper.h)";
#endif
  expect_captured_step_equals_uncaptured("rk3, FusedNL, electrostatic, Boltzmann electrons",
                                         make_step_deck("rk3", true, 32, 1, ES_PHYSICS, "", ION_BOLTZMANN_ELECTRONS),
                                         NlPath::fused, false);
  expect_captured_step_equals_uncaptured("rk3, FusedNL, electromagnetic, collisions",
                                         make_step_deck("rk3", true, 32, 2, EM_PHYSICS, "", ION_ELECTRON_COLLISIONS),
                                         NlPath::fused, true);
  expect_captured_step_equals_uncaptured("rk4, FusedNL, electrostatic, two kinetic species",
                                         make_step_deck("rk4", true, 32, 2, ES_PHYSICS, "", ION_ELECTRON,
                                                        ES_KINETIC_ELECTRON_DT),
                                         NlPath::fused, false);
  expect_captured_step_equals_uncaptured("rk3, real-space path, electrostatic, Boltzmann electrons",
                                         make_step_deck("rk3", true, 16, 1, ES_PHYSICS, "", ION_BOLTZMANN_ELECTRONS),
                                         NlPath::real_space, false);
  expect_captured_step_equals_uncaptured("rk3, real-space path, electromagnetic",
                                         make_step_deck("rk3", true, 16, 2, EM_PHYSICS, "", ION_ELECTRON), NlPath::real_space,
                                         true);
  expect_captured_step_equals_uncaptured("rk4, real-space path, electromagnetic",
                                         make_step_deck("rk4", true, 16, 2, EM_PHYSICS, "", ION_ELECTRON), NlPath::real_space,
                                         true);
  expect_captured_step_equals_uncaptured("rk3, no nonlinear term",
                                         make_step_deck("rk3", false, 8, 2, EM_PHYSICS, "", ION_ELECTRON), NlPath::none, true);
}

TEST(B6StepGraph, TheNonlinearTermIsActiveInTheComparedRuns) {
  // the fused electrostatic deck above with and without its nonlinear term (the same grids, seeds and steps): if the
  // term added nothing, the captured-against-uncaptured comparison would not test its capture
  const std::string deck = make_step_deck("rk3", true, 32, 1, ES_PHYSICS, "", ION_BOLTZMANN_ELECTRONS);
  const RunResult nl = run_stepper(deck, false, 6);
  const RunResult lin = run_stepper(deck, false, 6, true);
  ASSERT_EQ(nl.g.size(), 1u);
  ASSERT_EQ(lin.g.size(), 1u);
  ASSERT_TRUE(all_finite(nl.g[0]));
  ASSERT_TRUE(all_finite(lin.g[0]));
  double diff = 0.;
  for (size_t i = 0; i < nl.g[0].size(); ++i) {
    const double dx = static_cast<double>(nl.g[0][i].x) - lin.g[0][i].x;
    const double dy = static_cast<double>(nl.g[0][i].y) - lin.g[0][i].y;
    diff += dx * dx + dy * dy;
  }
  EXPECT_GT(diff, 1e-10 * norm(nl.g[0]))
      << "the nonlinear term changes the state by less than 1e-5 of its norm (fp32 round-off is about 6e-8)";
}

// ---------- 7. Part 2b: adaptive dt on the device, captured against the host's dt uncaptured ----------

// make_step_deck with adaptive dt and weak linear drifts (s-alpha, Rmaj 100: the curvature and parallel frequencies
// fall below the nonlinear term's, so the nonlinear CFL frequency sets dt and changes it at every step); dt_max (the
// input dt) is far above the CFL dt. dissipation: lines added to [Dissipation].
std::string make_adaptive_deck(const std::string& scheme, bool nonlinear, int nxy, int nspecies,
                               const std::string& physics, const std::string& species,
                               const std::string& dissipation = "")
{
  return "[Dimensions]\n ntheta = 8\n nperiod = 1\n ny = " + std::to_string(nxy) + "\n nx = " + std::to_string(nxy) +
         "\n nhermite = 4\n nlaguerre = 2\n nspecies = " + std::to_string(nspecies) + "\n"
         "[Domain]\n y0 = 10.0\n x0 = 10.0\n boundary = \"linked\"\n"
         "[Physics]\n nonlinear_mode = " + (nonlinear ? "true" : "false") + "\n" + physics +
         "[Time]\n scheme = \"" + scheme + "\"\n nstep = 6\n dt = 10.0\n fixed_dt = false\n cfl = 0.9\n"
         "[Initialization]\n ikpar_init = 0\n init_field = \"density\"\n init_amp = 1.0e-3\n"
         "[Dissipation]\n hypercollisions = true\n hyper = true\n D_hyper = 0.05\n" + dissipation +
         "[Geometry]\n geo_option = \"s-alpha\"\n qinp = 1.4\n shat = 0.8\n Rmaj = 100.0\n eps = 0.01\n" + species;
}

// The const hypercollisions with a nonzero nu_hyper_lm (its default is 0), so that each species' coefficient
// vt/vtmax nu_hyper_lm/dt is nonzero
const std::string CONST_HYPERCOLLISIONS = " hypercollisions_const = true\n nu_hyper_lm = 0.1\n";

void expect_captured_adaptive_step_equals_uncaptured(const char* what, const std::string& deck, NlPath path, bool em)
{
  constexpr int kSteps = 6;
  const RunResult cap = run_stepper(deck, true, kSteps);
  const RunResult ref = run_stepper(deck, false, kSteps);
  ASSERT_TRUE(cap.rhs_capturable) << what;
  ASSERT_TRUE(cap.field_solve_capturable) << what;
  if (path != NlPath::none) ASSERT_TRUE(cap.nlps_capturable) << what;
  ASSERT_EQ(cap.fused, path == NlPath::fused) << what << ": the nonlinear term's path";
  EXPECT_EQ(cap.captures, 1) << what << ": the step is recorded once although dt changes (the key holds 0 for dt)";
  EXPECT_EQ(ref.captures, 0) << what << ": the reference steps uncaptured, dt from the host";
  ASSERT_EQ(cap.dts.size(), static_cast<size_t>(kSteps)) << what;
  ASSERT_EQ(ref.dts.size(), cap.dts.size()) << what;
  for (int i = 0; i < kSteps; ++i)
    EXPECT_EQ(std::memcmp(&cap.dts[i], &ref.dts[i], sizeof(double)), 0)
        << what << ": dt of step " << i << ": captured " << cap.dts[i] << ", uncaptured " << ref.dts[i];
  if (path != NlPath::none) {
    // the captured steps (1 records, 2-5 replay the graph) must run with different dts, so that a replay that kept
    // the recorded step's dt would show
    std::vector<double> distinct(cap.dts.begin() + 1, cap.dts.end());
    std::sort(distinct.begin(), distinct.end());
    distinct.erase(std::unique(distinct.begin(), distinct.end()), distinct.end());
    std::string dts;
    for (double dt : cap.dts) dts += " " + std::to_string(dt);
    EXPECT_GE(distinct.size(), 3u) << what << ": dt must change over the captured steps (dts" << dts << ")";
    EXPECT_LT(cap.dts.back(), 10.0) << what << ": dt below dt_max (set by the CFL condition)";
  }
  expect_same_finite_run(what, cap, ref, em);
}

TEST(B6StepGraph, CapturedAdaptiveDtStepIsBitwiseTheUncapturedOne) {
#if defined(__HIPCC__)
  GTEST_SKIP() << "the steppers take the uncaptured step under HIP until a ROCm receipt exists (timestepper.h)";
#endif
  expect_captured_adaptive_step_equals_uncaptured(
      "rk3, FusedNL, electrostatic, Boltzmann electrons",
      make_adaptive_deck("rk3", true, 32, 1, ES_PHYSICS, ION_BOLTZMANN_ELECTRONS), NlPath::fused, false);
  expect_captured_adaptive_step_equals_uncaptured(
      "rk3, FusedNL, electromagnetic, collisions",
      make_adaptive_deck("rk3", true, 32, 2, EM_PHYSICS, ION_ELECTRON_COLLISIONS), NlPath::fused, true);
  expect_captured_adaptive_step_equals_uncaptured(
      "rk4, FusedNL, electrostatic, Boltzmann electrons",
      make_adaptive_deck("rk4", true, 32, 1, ES_PHYSICS, ION_BOLTZMANN_ELECTRONS), NlPath::fused, false);
  expect_captured_adaptive_step_equals_uncaptured(
      "rk3, real-space path, electrostatic, Boltzmann electrons",
      make_adaptive_deck("rk3", true, 16, 1, ES_PHYSICS, ION_BOLTZMANN_ELECTRONS), NlPath::real_space, false);
  expect_captured_adaptive_step_equals_uncaptured(
      "rk3, real-space path, electromagnetic",
      make_adaptive_deck("rk3", true, 16, 2, EM_PHYSICS, ION_ELECTRON), NlPath::real_space, true);
  expect_captured_adaptive_step_equals_uncaptured(
      "rk4, real-space path, electromagnetic",
      make_adaptive_deck("rk4", true, 16, 2, EM_PHYSICS, ION_ELECTRON), NlPath::real_space, true);
  expect_captured_adaptive_step_equals_uncaptured(
      "rk3, FusedNL, electrostatic, const hypercollisions",
      make_adaptive_deck("rk3", true, 32, 1, ES_PHYSICS, ION_BOLTZMANN_ELECTRONS, CONST_HYPERCOLLISIONS),
      NlPath::fused, false);
  // two kinetic species: rhs computes each species' own const hypercollision coefficient vt/vtmax nu_hyper_lm/dt
  // (vtmax 60.9: 0.1/60.9/dt for the ions, vt 1; 0.1/dt for the electrons, vt 60.9) into dt_terms_ before that
  // species' hypercollisions launch, on the step's stream. The coefficients differ, so a captured step whose electrons
  // read the ions' coefficient differs from the uncaptured one (gx-notes ab/B6P2B/test_job_r3.sbatch's mutation)
  expect_captured_adaptive_step_equals_uncaptured(
      "rk3, FusedNL, electromagnetic, two kinetic species, const hypercollisions",
      make_adaptive_deck("rk3", true, 32, 2, EM_PHYSICS, ION_ELECTRON, CONST_HYPERCOLLISIONS), NlPath::fused, true);
  expect_captured_adaptive_step_equals_uncaptured(
      "rk3, no nonlinear term", make_adaptive_deck("rk3", false, 8, 2, EM_PHYSICS, ION_ELECTRON), NlPath::none, true);
}

// ---------- 6. Nonlinear_GK::nlps_capturable ----------

bool nonlinear_capturable(const std::string& deck)
{
  DeckFile file(deck);
  Parameters pars(0, 1, MPI_COMM_WORLD);
  pars.get_nml_vars(file.name());
  Grids grids(&pars);
  S_alpha_geo geo(&pars, &grids);
  Nonlinear_GK nonlinear(&pars, &grids, &geo);
  return nonlinear.nlps_capturable();
}

// Whether a deck's nonlinear term takes the fused path: FusedNL::supported, which is false under HIP (nl_fused.cu),
// where a deck at one of FusedNL's lengths takes the real-space path. Part 5's comparisons assert the fused path
// under CUDA.
bool fused_path(const std::string& deck)
{
  DeckFile file(deck);
  Parameters pars(0, 1, MPI_COMM_WORLD);
  pars.get_nml_vars(file.name());
  Grids grids(&pars);
  return FusedNL::supported(&pars, &grids);
}

TEST(B6StepGraph, NonlinearCapabilityExcludesPhaseMultAndCallbacks) {
  const std::string nx32 = make_step_deck("rk3", true, 32, 1, ES_PHYSICS, "", ION_BOLTZMANN_ELECTRONS);
  EXPECT_TRUE(nonlinear_capturable(nx32)) << (fused_path(nx32) ? "fused" : "Nx = 32 on the real-space path (HIP)");
  EXPECT_TRUE(nonlinear_capturable(make_step_deck("rk3", true, 16, 1, ES_PHYSICS, "", ION_BOLTZMANN_ELECTRONS)))
      << "real-space path";
  EXPECT_FALSE(nonlinear_capturable(make_step_deck("rk3", true, 16, 1, ES_PHYSICS, " use_fft_callbacks = true\n",
                                                   ION_BOLTZMANN_ELECTRONS)))
      << "real-space path with use_fft_callbacks: load callbacks on out-of-place transforms";
  const std::string nx32_callbacks =
      make_step_deck("rk3", true, 32, 1, ES_PHYSICS, " use_fft_callbacks = true\n", ION_BOLTZMANN_ELECTRONS);
  EXPECT_EQ(nonlinear_capturable(nx32_callbacks), fused_path(nx32_callbacks))
      << "Nx = 32 with use_fft_callbacks: capturable on the fused path (no cuFFT in the term), not on the real-space "
         "path (HIP: load callbacks on out-of-place transforms)";
  // NTFT_DECK made nonlinear, on Nx = 16: the real-space path with phase_mult
  std::string ntft = NTFT_DECK;
  const std::string off = "nonlinear_mode = false", on = "nonlinear_mode = true";
  ntft.replace(ntft.find(off), off.size(), on);
  EXPECT_FALSE(nonlinear_capturable(ntft)) << "real-space path with NTFT (nonTwist): phase_mult's plans have no stream";
}

}  // namespace

int main(int argc, char* argv[]) {
  ::testing::InitGoogleTest(&argc, argv);
  MPI_Init(&argc, &argv);
  const int status = RUN_ALL_TESTS();
  MPI_Finalize();
  return status;
}
