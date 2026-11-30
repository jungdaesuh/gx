// GPU test for B2e (gx-notes ab/B2E): the RK3 stage end finished in FusedNL's store, after the linear term, against
// the base's order (nonlinear term, linear term, stage-end pass), bit for bit.
//   1. Stage by stage (B2eStageEnd.EachStageStoresTheBaseOrdersBytes): from the same seeded state, the three RK3 stages
//      in the base's order (RungeKutta3::partial without stage_end_in_nl(): Nonlinear::nlps_add, Rhs zeroed,
//      Linear::rhs, then add_scaled_rebuild / add_scaled / add_scaled_final) and in B2e's (Rhs zeroed, Linear::rhs,
//      StageEndFuser::nlps_stage_end), each followed by the field solve. After every stage every species' G, G_q1,
//      G_q2, GRhs1 and the Rhs scratch, and phi, apar and bpar, are compared byte for byte (memcmp); after stage 3 all
//      but G_q1, which B2e does not write in stage 3 (ts_rk3.cu: the stage-1 state stays there, unread until the next
//      step's stage 1 overwrites it). Coefficients and dt by value and in device memory (StepArg / StepArgSet: the
//      kernels with the coefficient pointers, as a step whose dt is on the device). Decks: FusedNL electrostatic with
//      Boltzmann electrons, at nx = ny = 32 and at 48 (two of kx_forward_kernel's NX instantiations); FusedNL
//      electromagnetic (fapar, fbpar), two kinetic species with collisions; FusedNL with NTFT (nonTwist: the PHASED
//      kx_forward_kernel), at 32 and at 48. So the GPU runs the stage-end instantiations NX 32 and 48, PHASED or not,
//      every kind and coefficient form; the larger NX rest on the SASS gate (gx-notes ab/B2E, check_b2e_sass.py).
//   2. Whole steps (B2eStageEnd.RungeKutta3StepsAreTheBaseOrdersSteps): RungeKutta3::advance, which takes B2e's order
//      (stage_end_in_nl() is asserted), captured and uncaptured, against the same steps written in the base's order
//      with the base's host dt (fixed, or adaptive from Linear/Nonlinear::get_max_frequency and cfl_dt, as partial
//      computes it without a StepDt): after 6 steps every species' state, the fields, t and every step's dt bit for
//      bit. Decks: fixed dt electrostatic and electromagnetic; adaptive dt electrostatic and electromagnetic (dt on the
//      device in the captured run, StepDt); adaptive dt with NTFT (uncaptured: the host dt of partial). Each B2e run
//      once with standalone buffers and once as run_gx builds it: Linear_GK, Nonlinear_GK and Solver_GK sliced from
//      one ScratchArena whose phases (nlps, rhs, cfl_write) share the slab, filled with 0xff (quiet NaN) before every
//      step (GX_ARENA_POISON), so that B2e's order (each stage's linear term, rhs, before its nonlinear term, nlps)
//      reading another phase's bytes, or two phases overlapping, cannot match the standalone base.
//   3. The predicate (B2eStageEnd.OtherConfigurationsKeepTheBaseOrder): stage_end_in_nl() is true on a FusedNL deck
//      with one GPU, no ExB shear and no forcing (false under HIP, which has no FusedNL), and false on that deck with
//      ExB shear (pars.ExBshear) or with a forcing term, on the real-space path (Nx = 16) and without a nonlinear
//      term. Its one-GPU clause (grids_->nprocs == 1) needs a multi-rank run and is checked by reading only.
// Every compared run is finite everywhere and moved from its seed, so a comparison of NaNs or of untouched arrays
// cannot pass. Run on one GPU: ./test_b2e_stage_end
#include <unistd.h>
#include <cerrno>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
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
#include "step_dt.h"
#include "scratch_arena.h"

namespace {

class DeckFile {
 public:
  explicit DeckFile(const std::string& body) {
    std::string dir_template = (std::filesystem::temp_directory_path() / "gx_test_b2e_XXXXXX").string();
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

const std::string ION_ELECTRON_COLLISIONS =
    "[species]\n z = [1.0, -1.0]\n mass = [1.0, 2.7e-4]\n dens = [1.0, 1.0]\n temp = [1.0, 1.0]\n"
    " tprim = [2.49, 2.49]\n fprim = [0.8, 0.8]\n vnewk = [0.01, 0.01]\n type = [\"ion\", \"electron\"]\n"
    "[Boltzmann]\n add_Boltzmann_species = false\n";
const std::string ION_BOLTZMANN_ELECTRONS =
    "[species]\n z = [1.0]\n mass = [1.0]\n dens = [1.0]\n temp = [1.0]\n tprim = [2.49]\n fprim = [0.8]\n"
    " vnewk = [0.0]\n type = [\"ion\"]\n"
    "[Boltzmann]\n add_Boltzmann_species = true\n Boltzmann_type = \"electrons\"\n tau_fac = 1.0\n";
const std::string EM_PHYSICS = " beta = 0.01\n fapar = 1.0\n fbpar = 1.0\n";
const std::string ES_PHYSICS = " beta = 0.0\n";
const std::string FIXED_DT = " dt = 0.005\n fixed_dt = true\n";
// adaptive: the decks' weak linear drifts (Rmaj 100) let the nonlinear CFL frequency set dt at every step
const std::string ADAPTIVE_DT = " dt = 10.0\n fixed_dt = false\n cfl = 0.9\n";

// test_b6_step_graph.cu's nonlinear RK3 decks: linked s-alpha, hypercollisions and hyper; nxy = Nx = Ny (32: FusedNL,
// 16: the real-space path); domain: lines added to [Domain]
std::string make_deck(bool nonlinear, int nxy, int nspecies, const std::string& physics, const std::string& species,
                      const std::string& time, const std::string& domain = "", const std::string& rmaj = "")
{
  return "[Dimensions]\n ntheta = 8\n nperiod = 1\n ny = " + std::to_string(nxy) + "\n nx = " + std::to_string(nxy) +
         "\n nhermite = 4\n nlaguerre = 2\n nspecies = " + std::to_string(nspecies) + "\n"
         "[Domain]\n y0 = 10.0\n x0 = 10.0\n boundary = \"linked\"\n" + domain +
         "[Physics]\n nonlinear_mode = " + (nonlinear ? "true" : "false") + "\n" + physics +
         "[Time]\n scheme = \"rk3\"\n nstep = 6\n" + time +
         "[Initialization]\n ikpar_init = 0\n init_field = \"density\"\n init_amp = 1.0e-3\n"
         "[Dissipation]\n hypercollisions = true\n hyper = true\n D_hyper = 0.05\n"
         "[Geometry]\n geo_option = \"s-alpha\"\n qinp = 1.4\n shat = 0.8\n" + rmaj + species;
}
const std::string WEAK_DRIFTS = " Rmaj = 100.0\n eps = 0.01\n";
const std::string NTFT_DOMAIN = " jtwist = 1\n nonTwist = true\n";

// the seeded state of test_b6_step_graph.cu (the nonlinear runs' scale 30: the term well above the state's round-off)
void seed_species_state(MomentsG* G, Grids* grids, int species_tag, float scale = 30.0f)
{
  const size_t n = static_cast<size_t>(grids->NakyNakxNz) * grids->Nmoms;
  std::vector<cuComplex> host(n, make_cuComplex(0.0f, 0.0f));
  for (int m = 0; m < grids->Nm; ++m)
    for (int l = 0; l < grids->Nl; ++l)
      for (int iz = 0; iz < grids->Nz; ++iz)
        for (int ikx = 0; ikx < grids->Nakx / 2 + 1; ++ikx)
          for (int iky = 1; iky < grids->Naky; ++iky) {
            const size_t idx = static_cast<size_t>(iky) + grids->Naky * (ikx + grids->Nakx *
                               (iz + grids->Nz * (l + grids->Nl * m)));
            const float phase = 0.13f * (iky + 1) + 0.07f * (ikx + 1) + 0.19f * iz +
                                0.31f * l + 0.23f * m + 1.1f * species_tag;
            const float amp = scale * (species_tag == 0 ? 1.0e-3f : 2.3e-3f) / static_cast<float>(1 + l + m);
            host[idx] = make_cuComplex(amp * std::cos(phase), amp * std::sin(phase));
          }
  ASSERT_EQ(cudaMemcpy(G->G(), host.data(), sizeof(cuComplex) * n, cudaMemcpyHostToDevice), cudaSuccess);
}

std::vector<cuComplex> copy_back(const cuComplex* d, size_t n)
{
  std::vector<cuComplex> h(n);
  EXPECT_EQ(cudaMemcpy(h.data(), d, sizeof(cuComplex) * n, cudaMemcpyDeviceToHost), cudaSuccess);
  return h;
}

bool same_bits(const std::vector<cuComplex>& a, const std::vector<cuComplex>& b)
{
  return a.size() == b.size() && std::memcmp(a.data(), b.data(), sizeof(cuComplex) * a.size()) == 0;
}

// the first differing element and both values, for a failure message
std::string first_difference(const std::vector<cuComplex>& a, const std::vector<cuComplex>& b)
{
  for (size_t i = 0; i < a.size() && i < b.size(); ++i)
    if (std::memcmp(&a[i], &b[i], sizeof(cuComplex)) != 0)
      return "element " + std::to_string(i) + ": B2e (" + std::to_string(a[i].x) + ", " + std::to_string(a[i].y) +
             "), base (" + std::to_string(b[i].x) + ", " + std::to_string(b[i].y) + ")";
  return "sizes " + std::to_string(a.size()) + " and " + std::to_string(b.size());
}

// by the exponent bits (a -ffast-math build may fold std::isfinite)
bool all_finite(const std::vector<cuComplex>& a)
{
  for (const cuComplex& c : a)
    for (float x : {c.x, c.y}) {
      uint32_t u;
      std::memcpy(&u, &x, sizeof u);
      if ((u & 0x7f800000u) == 0x7f800000u) return false;
    }
  return true;
}

// One deck's objects: parameters, grids, geometry, Linear_GK, Nonlinear_GK (nonlinear decks), Solver_GK. With
// poisoned_arena, the three slice their phase scratch from one ScratchArena as in run_gx (Pass 1 reserve, allocate,
// Pass 2 construct, seal), with poisoning on (ScratchArena(true): 0xff at allocate() and at each poison_async); the
// arena is declared before the modules, so it outlives them
struct DeckRun {
  DeckFile file;
  Parameters pars;
  std::unique_ptr<Grids> grids;
  std::unique_ptr<S_alpha_geo> geo;
  std::unique_ptr<ScratchArena> arena;
  std::unique_ptr<Linear_GK> linear;
  std::unique_ptr<Nonlinear_GK> nonlinear;
  std::unique_ptr<Solver_GK> solver;

  explicit DeckRun(const std::string& deck, bool poisoned_arena = false) : file(deck), pars(0, 1, MPI_COMM_WORLD)
  {
    pars.get_nml_vars(file.name());
    grids = std::make_unique<Grids>(&pars);
    geo = std::make_unique<S_alpha_geo>(&pars, grids.get());
    if (poisoned_arena) {
      arena = std::make_unique<ScratchArena>(/*poison_override=*/true);
      Linear_GK::reserve_scratch(&pars, grids.get(), arena->cursor(ScratchPhase::rhs));
      if (!pars.linear) Nonlinear_GK::reserve_scratch(&pars, grids.get(), arena.get());
      Solver_GK::reserve_scratch(&pars, grids.get(), arena->cursor(ScratchPhase::rhs));
      arena->allocate();
    }
    PhaseCursor* rhs_scratch = arena ? &arena->cursor(ScratchPhase::rhs) : nullptr;
    linear = std::make_unique<Linear_GK>(&pars, grids.get(), geo.get(), rhs_scratch);
    if (!pars.linear) nonlinear = std::make_unique<Nonlinear_GK>(&pars, grids.get(), geo.get(), arena.get());
    solver = std::make_unique<Solver_GK>(&pars, grids.get(), geo.get(), rhs_scratch);
    if (arena) arena->seal();
  }
  size_t ng() const { return static_cast<size_t>(grids->NakyNakxNz) * grids->Nmoms; }
};

// The state of one RK3 stage sequence: per species G, G_q1, G_q2, GRhs1, one Rhs scratch shared by the species (as
// RungeKutta3's RhsScratch), and the fields
struct StageState {
  std::vector<std::unique_ptr<MomentsG>> G, q1, q2, rhs1;
  std::unique_ptr<MomentsG> scratch;
  std::unique_ptr<Fields> f;
  std::vector<MomentsG*> ptr(const std::vector<std::unique_ptr<MomentsG>>& v) const
  {
    std::vector<MomentsG*> p;
    for (const auto& m : v) p.push_back(m.get());
    return p;
  }
  StageState(DeckRun& r)
  {
    for (int is = 0; is < r.grids->Nspecies; ++is) {
      G.push_back(std::make_unique<MomentsG>(&r.pars, r.grids.get(), is));
      q1.push_back(std::make_unique<MomentsG>(&r.pars, r.grids.get(), is));
      q2.push_back(std::make_unique<MomentsG>(&r.pars, r.grids.get(), is));
      rhs1.push_back(std::make_unique<MomentsG>(&r.pars, r.grids.get(), is));
      seed_species_state(G.back().get(), r.grids.get(), is);
    }
    scratch = std::make_unique<MomentsG>(&r.pars, r.grids.get());
    f = std::make_unique<Fields>(&r.pars, r.grids.get());
    std::vector<MomentsG*> g = ptr(G);
    r.solver->fieldSolve(g.data(), f.get());
  }
};

enum class Stage { first, second, last };

// The step's coefficients and dt as a stage takes them: their values, or their addresses in device memory (a copy of
// StepDt's Values made here)
struct StepArgs {
  double dt;
  bool on_device;
  StepDt<Rk3Coefs>::Values* dev = nullptr;
  StepArgs(double dt_, bool on_device_) : dt(dt_), on_device(on_device_)
  {
    if (!on_device) return;
    const StepDt<Rk3Coefs>::Values v{dt, Rk3Coefs::of(dt)};
    EXPECT_EQ(cudaMalloc(&dev, sizeof v), cudaSuccess);
    EXPECT_EQ(cudaMemcpy(dev, &v, sizeof v, cudaMemcpyHostToDevice), cudaSuccess);
  }
  ~StepArgs() { if (dev) cudaFree(dev); }
  StepArgs(const StepArgs&) = delete;
  StepArgs& operator=(const StepArgs&) = delete;
  const rk_arith::Scaled2* at(rk_arith::Scaled2 Rk3Coefs::*c) const
  {
    const Rk3Coefs probe{};
    const std::ptrdiff_t off = reinterpret_cast<const char*>(&(probe.*c)) - reinterpret_cast<const char*>(&probe);
    return reinterpret_cast<const rk_arith::Scaled2*>(reinterpret_cast<const char*>(dev) +
                                                      offsetof(StepDt<Rk3Coefs>::Values, coefs) + off);
  }
  StepArg<double> dt_arg() const
  {
    return on_device ? StepArg<double>::in_device(reinterpret_cast<const double*>(
                           reinterpret_cast<const char*>(dev) + offsetof(StepDt<Rk3Coefs>::Values, dt)))
                     : StepArg<double>(dt);
  }
  StepArg<rk_arith::Scaled2> coef(rk_arith::Scaled2 Rk3Coefs::*c) const
  {
    return on_device ? StepArg<rk_arith::Scaled2>::in_device(at(c)) : StepArg<rk_arith::Scaled2>(Rk3Coefs::of(dt).*c);
  }
  StepArgSet<rk_arith::Scaled2, 2> coefs(rk_arith::Scaled2 Rk3Coefs::*a, rk_arith::Scaled2 Rk3Coefs::*b) const
  {
    using Set = StepArgSet<rk_arith::Scaled2, 2>;
    const Rk3Coefs k = Rk3Coefs::of(dt);
    return on_device ? Set::in_device({at(a), at(b)}) : Set::values({k.*a, k.*b});
  }
};

// One RK3 stage over the species on stream 0. base: RungeKutta3::partial without stage_end_in_nl() (nonlinear term,
// linear term, stage-end pass); otherwise B2e's (ts_rk3.cu with stage_end_in_nl()). G == Gt allowed; Rhs is GRhs1 in
// stage 1.
void stage(DeckRun& r, bool base, Stage st, const StepArgs& a, std::vector<MomentsG*> G, std::vector<MomentsG*> Gt,
           std::vector<MomentsG*> Rhs, std::vector<MomentsG*> Gnew, std::vector<MomentsG*> GRhs1, Fields* f)
{
  rk_arith::Scaled2 Rk3Coefs::* const add_c = st == Stage::first ? &Rk3Coefs::add1
                                              : st == Stage::second ? &Rk3Coefs::add2 : &Rk3Coefs::add3;
  for (int is = 0; is < r.grids->Nspecies; ++is) {
    Gt[is]->sync();
    if (base) {
      r.nonlinear->nlps_add(Gt[is], f, Rhs[is], a.coef(add_c), G[is], Gnew[is], 0);
      Rhs[is]->set_zero(0);
      Gt[is]->wait_sync();
      r.linear->rhs(Gt[is], f, Rhs[is], a.dt_arg(), 0);
      switch (st) {
        case Stage::first:
          Gnew[is]->add_scaled_rebuild(MomentsG::StageX::self, a.coefs(add_c, &Rk3Coefs::rebuild1), Rhs[is], G[is],
                                       GRhs1[is], 0);
          break;
        case Stage::second:
          Gnew[is]->add_scaled(a.coef(add_c), Gnew[is], Rhs[is], 0);
          break;
        case Stage::last:
          G[is]->add_scaled_final(a.coefs(add_c, &Rk3Coefs::fin), Gnew[is], Rhs[is], GRhs1[is], 0);
          break;
      }
    } else {
      using Kind = FusedNL::StageEnd::Kind;
      Rhs[is]->set_zero(0);
      Gt[is]->wait_sync();
      r.linear->rhs(Gt[is], f, Rhs[is], a.dt_arg(), 0);
      const FusedNL::StageEnd end =
        st == Stage::first  ? FusedNL::StageEnd{Kind::rebuild, Rhs[is]->G(), Gnew[is]->G(), GRhs1[is]->G(), nullptr}
        : st == Stage::second ? FusedNL::StageEnd{Kind::add, Rhs[is]->G(), Gnew[is]->G(), nullptr, nullptr}
                              : FusedNL::StageEnd{Kind::final, Rhs[is]->G(), G[is]->G(), nullptr, GRhs1[is]->G()};
      rk_arith::Scaled2 Rk3Coefs::* const k_c = st == Stage::first ? &Rk3Coefs::rebuild1
                                              : st == Stage::last  ? &Rk3Coefs::fin : add_c;
      r.nonlinear->stage_end_fuser()->nlps_stage_end(Gt[is], f, a.coefs(add_c, k_c), G[is], end, 0);
    }
  }
}

// one RK3 step's three stages and field solves (RungeKutta3::step without ExB and dt kernel)
void three_stages(DeckRun& r, bool base, const StepArgs& a, StageState& s,
                  const std::function<void(const char*)>& after_stage)
{
  std::vector<MomentsG*> G = s.ptr(s.G), q1 = s.ptr(s.q1), q2 = s.ptr(s.q2), rhs1 = s.ptr(s.rhs1);
  std::vector<MomentsG*> scratch(G.size(), s.scratch.get());
  stage(r, base, Stage::first, a, G, G, rhs1, q1, rhs1, s.f.get());
  r.solver->fieldSolve(q1.data(), s.f.get());
  after_stage("stage 1");
  stage(r, base, Stage::second, a, G, q1, scratch, q2, rhs1, s.f.get());
  r.solver->fieldSolve(q2.data(), s.f.get());
  after_stage("stage 2");
  stage(r, base, Stage::last, a, G, q2, scratch, q1, rhs1, s.f.get());
  r.solver->fieldSolve(G.data(), s.f.get());
  after_stage("stage 3");
}

struct Snapshot {
  std::vector<std::vector<cuComplex>> G, q1, q2, rhs1;
  std::vector<cuComplex> scratch, phi, apar, bpar;
};

Snapshot snapshot(DeckRun& r, const StageState& s)
{
  EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  Snapshot o;
  for (int is = 0; is < r.grids->Nspecies; ++is) {
    o.G.push_back(copy_back(s.G[is]->G(), r.ng()));
    o.q1.push_back(copy_back(s.q1[is]->G(), r.ng()));
    o.q2.push_back(copy_back(s.q2[is]->G(), r.ng()));
    o.rhs1.push_back(copy_back(s.rhs1[is]->G(), r.ng()));
  }
  o.scratch = copy_back(s.scratch->G(), r.ng());
  o.phi = copy_back(s.f->phi, r.grids->NakyNakxNz);
  o.apar = copy_back(s.f->apar, r.grids->NakyNakxNz);
  o.bpar = copy_back(s.f->bpar, r.grids->NakyNakxNz);
  return o;
}

void expect_same(const std::string& what, const std::vector<cuComplex>& b2e, const std::vector<cuComplex>& base)
{
  ASSERT_TRUE(all_finite(base)) << what << ": the base's array is not finite";
  EXPECT_TRUE(same_bits(b2e, base)) << what << " differs: " << first_difference(b2e, base);
}

void expect_stages_match(const char* deck_what, const std::string& deck, bool on_device)
{
  DeckRun r(deck);
  ASSERT_TRUE(r.nonlinear && r.nonlinear->stage_end_fuser()) << deck_what << ": not on FusedNL's path";
  const StepArgs a(r.pars.dt, on_device);
  StageState base_s(r), b2e_s(r);
  const Snapshot seed = snapshot(r, base_s);
  std::vector<Snapshot> base, b2e;
  three_stages(r, true, a, base_s, [&](const char*) { base.push_back(snapshot(r, base_s)); });
  three_stages(r, false, a, b2e_s, [&](const char*) { b2e.push_back(snapshot(r, b2e_s)); });
  ASSERT_EQ(base.size(), 3u);
  ASSERT_EQ(b2e.size(), 3u);
  const std::string form = on_device ? "coefficients in device memory" : "coefficients by value";
  for (int k = 0; k < 3; ++k) {
    const std::string at = std::string(deck_what) + ", " + form + ", after stage " + std::to_string(k + 1);
    for (size_t is = 0; is < base[k].G.size(); ++is) {
      const std::string sp = ", species " + std::to_string(is);
      expect_same(at + ": G" + sp, b2e[k].G[is], base[k].G[is]);
      if (k < 2) expect_same(at + ": G_q1" + sp, b2e[k].q1[is], base[k].q1[is]);
      expect_same(at + ": G_q2" + sp, b2e[k].q2[is], base[k].q2[is]);
      expect_same(at + ": GRhs1" + sp, b2e[k].rhs1[is], base[k].rhs1[is]);
    }
    expect_same(at + ": Rhs scratch", b2e[k].scratch, base[k].scratch);
    expect_same(at + ": phi", b2e[k].phi, base[k].phi);
    expect_same(at + ": apar", b2e[k].apar, base[k].apar);
    expect_same(at + ": bpar", b2e[k].bpar, base[k].bpar);
  }
  // not vacuous: the stages moved every species (stage 1's Gnew and stage 3's G away from the seed)
  for (size_t is = 0; is < seed.G.size(); ++is) {
    EXPECT_FALSE(same_bits(base[0].q1[is], seed.G[is])) << deck_what << ": stage 1 left G_q1 at G";
    EXPECT_FALSE(same_bits(base[2].G[is], seed.G[is])) << deck_what << ": the step left G at its seed";
  }
  EXPECT_EQ(cudaGetLastError(), cudaSuccess);
}

TEST(B2eStageEnd, EachStageStoresTheBaseOrdersBytes) {
#if defined(__HIPCC__)
  GTEST_SKIP() << "FusedNL is CUDA only (FusedNL::supported)";
#endif
  for (bool on_device : {false, true}) {
    expect_stages_match("FusedNL, electrostatic, Boltzmann electrons",
                        make_deck(true, 32, 1, ES_PHYSICS, ION_BOLTZMANN_ELECTRONS, FIXED_DT), on_device);
    expect_stages_match("FusedNL, electrostatic, Boltzmann electrons, nx = ny = 48",
                        make_deck(true, 48, 1, ES_PHYSICS, ION_BOLTZMANN_ELECTRONS, FIXED_DT), on_device);
    expect_stages_match("FusedNL, electromagnetic, two kinetic species, collisions",
                        make_deck(true, 32, 2, EM_PHYSICS, ION_ELECTRON_COLLISIONS, FIXED_DT), on_device);
    expect_stages_match("FusedNL, NTFT (PHASED), electrostatic",
                        make_deck(true, 32, 1, ES_PHYSICS, ION_BOLTZMANN_ELECTRONS, FIXED_DT, NTFT_DOMAIN), on_device);
    expect_stages_match("FusedNL, NTFT (PHASED), electrostatic, nx = ny = 48",
                        make_deck(true, 48, 1, ES_PHYSICS, ION_BOLTZMANN_ELECTRONS, FIXED_DT, NTFT_DOMAIN), on_device);
  }
}

// ---------- 2. RungeKutta3::advance against the base order's steps ----------

// Solver_GK's field solve behind the default capability (false): RungeKutta3 then steps uncaptured, with the same work
class UncapturedSolver : public Solver {
 public:
  explicit UncapturedSolver(Solver& solver) : solver_(solver) {}
  void fieldSolve(MomentsG** G, Fields* f, cudaStream_t stream) override { solver_.fieldSolve(G, f, stream); }

 private:
  Solver& solver_;
};

struct StepsResult {
  std::vector<std::vector<cuComplex>> g, g_seed;
  std::vector<cuComplex> phi, apar, bpar;
  std::vector<double> dts;
  double t = 0.;
  int captures = -1;
  bool stage_end_in_nl = false;
};

void finish(DeckRun& r, StageState& s, StepsResult& o)
{
  EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  for (const auto& m : s.G) o.g.push_back(copy_back(m->G(), r.ng()));
  o.phi = copy_back(s.f->phi, r.grids->NakyNakxNz);
  o.apar = copy_back(s.f->apar, r.grids->NakyNakxNz);
  o.bpar = copy_back(s.f->bpar, r.grids->NakyNakxNz);
  EXPECT_EQ(cudaGetLastError(), cudaSuccess);
}

// nsteps of RungeKutta3::advance (captured: Solver_GK; else behind UncapturedSolver); with poisoned_arena, on DeckRun's
// poisoned ScratchArena, which run_gx's GX_ARENA_POISON=1 refills before every step
StepsResult rk3_steps(const std::string& deck, bool captured, bool poisoned_arena, int nsteps)
{
  StepsResult o;
  DeckRun r(deck, poisoned_arena);
  StageState s(r);
  for (const auto& m : s.G) o.g_seed.push_back(copy_back(m->G(), r.ng()));
  UncapturedSolver uncaptured(*r.solver);
  Solver* solver = captured ? static_cast<Solver*>(r.solver.get()) : &uncaptured;
  {
    RungeKutta3 rk3(r.linear.get(), r.nonlinear.get(), solver, &r.pars, r.grids.get(), nullptr, nullptr, r.pars.dt);
    o.stage_end_in_nl = rk3.stage_end_in_nl();
    std::vector<MomentsG*> G = s.ptr(s.G);
    for (int k = 0; k < nsteps; ++k) {
      if (r.arena) r.arena->poison_async(0);
      EXPECT_TRUE(rk3.advance(&o.t, G.data(), s.f.get()));
      o.dts.push_back(rk3.get_dt());
    }
    EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    o.captures = rk3.step_captures();
  }
  finish(r, s, o);
  return o;
}

// nsteps in the base's order with the base's host dt (partial without a StepDt, stage 1: Linear and Nonlinear
// get_max_frequency, then cfl_dt with RungeKutta3::cfl_fac; fixed dt: the input dt), standalone buffers
StepsResult base_steps(const std::string& deck, int nsteps)
{
  StepsResult o;
  DeckRun r(deck);
  StageState s(r);
  for (const auto& m : s.G) o.g_seed.push_back(copy_back(m->G(), r.ng()));
  double dt = r.pars.dt;
  for (int k = 0; k < nsteps; ++k) {
    if (!r.pars.fixed_dt) {
      double omega[3];
      r.linear->get_max_frequency(omega);
      r.nonlinear->get_max_frequency(s.f.get(), omega);
      dt = cfl_dt(omega, RungeKutta3::cfl_fac, r.pars.cfl, r.pars.dt_min, r.pars.dt_max);
    }
    const StepArgs a(dt, false);
    three_stages(r, true, a, s, [](const char*) {});
    o.t += dt;
    o.dts.push_back(dt);
  }
  finish(r, s, o);
  return o;
}

void expect_steps_match(const char* what, const std::string& deck, bool captured, bool poisoned_arena)
{
  constexpr int kSteps = 6;
  const StepsResult b2e = rk3_steps(deck, captured, poisoned_arena, kSteps);
  const StepsResult base = base_steps(deck, kSteps);
  const std::string w = std::string(what) + (captured ? ", captured" : ", uncaptured") +
                        (poisoned_arena ? ", poisoned ScratchArena" : ", standalone buffers");
  ASSERT_TRUE(b2e.stage_end_in_nl) << w << ": RungeKutta3 does not take B2e's order";
  if (captured) EXPECT_EQ(b2e.captures, 1) << w << ": the step is recorded once";
  else          EXPECT_EQ(b2e.captures, 0) << w;
  ASSERT_EQ(b2e.dts.size(), base.dts.size()) << w;
  for (int k = 0; k < kSteps; ++k)
    EXPECT_EQ(std::memcmp(&b2e.dts[k], &base.dts[k], sizeof(double)), 0)
        << w << ": dt of step " << k << ": B2e " << b2e.dts[k] << ", base " << base.dts[k];
  EXPECT_EQ(std::memcmp(&b2e.t, &base.t, sizeof(double)), 0) << w << ": t";
  for (size_t is = 0; is < base.g.size(); ++is) {
    EXPECT_FALSE(same_bits(base.g[is], base.g_seed[is])) << w << ": species " << is << " did not move";
    expect_same(w + ": G, species " + std::to_string(is), b2e.g[is], base.g[is]);
  }
  expect_same(w + ": phi", b2e.phi, base.phi);
  expect_same(w + ": apar", b2e.apar, base.apar);
  expect_same(w + ": bpar", b2e.bpar, base.bpar);
}

TEST(B2eStageEnd, RungeKutta3StepsAreTheBaseOrdersSteps) {
#if defined(__HIPCC__)
  GTEST_SKIP() << "FusedNL is CUDA only (FusedNL::supported)";
#endif
  for (bool poisoned_arena : {false, true}) {
    for (bool captured : {true, false}) {
      expect_steps_match("fixed dt, FusedNL, electrostatic",
                         make_deck(true, 32, 1, ES_PHYSICS, ION_BOLTZMANN_ELECTRONS, FIXED_DT), captured,
                         poisoned_arena);
      expect_steps_match("fixed dt, FusedNL, electromagnetic, two kinetic species, collisions",
                         make_deck(true, 32, 2, EM_PHYSICS, ION_ELECTRON_COLLISIONS, FIXED_DT), captured,
                         poisoned_arena);
      expect_steps_match("adaptive dt, FusedNL, electrostatic",
                         make_deck(true, 32, 1, ES_PHYSICS, ION_BOLTZMANN_ELECTRONS, ADAPTIVE_DT, "", WEAK_DRIFTS),
                         captured, poisoned_arena);
      expect_steps_match("adaptive dt, FusedNL, electromagnetic, two kinetic species, collisions",
                         make_deck(true, 32, 2, EM_PHYSICS, ION_ELECTRON_COLLISIONS, ADAPTIVE_DT, "", WEAK_DRIFTS),
                         captured, poisoned_arena);
    }
    // NTFT: Linear_GK's parallel term is not capturable (GradParallelNTFT), so RungeKutta3 steps uncaptured with the
    // host dt of partial
    expect_steps_match("adaptive dt, FusedNL, NTFT (PHASED), electrostatic",
                       make_deck(true, 32, 1, ES_PHYSICS, ION_BOLTZMANN_ELECTRONS, ADAPTIVE_DT, NTFT_DOMAIN,
                                 WEAK_DRIFTS),
                       /*captured=*/false, poisoned_arena);
  }
}

// A forcing term that stirs nothing: the predicate reads only whether RungeKutta3 has one
class NoStir : public Forcing {
 public:
  void stir(MomentsG*, double) override {}
};

TEST(B2eStageEnd, OtherConfigurationsKeepTheBaseOrder) {
  // exb_shear: pars.ExBshear, the only ExB input the predicate reads (set after the deck, so that FusedNL's path stays)
  const auto in_nl = [](const std::string& deck, bool exb_shear, Forcing* forcing) {
    DeckRun r(deck);
    r.pars.ExBshear = exb_shear;
    RungeKutta3 rk3(r.linear.get(), r.nonlinear.get(), r.solver.get(), &r.pars, r.grids.get(), forcing, nullptr,
                    r.pars.dt);
    return rk3.stage_end_in_nl();
  };
  const std::string fused = make_deck(true, 32, 1, ES_PHYSICS, ION_BOLTZMANN_ELECTRONS, FIXED_DT);
  NoStir no_stir;
#if defined(__HIPCC__)
  // FusedNL::supported() is false under HIP: the deck takes the real-space path, and the base order runs
  EXPECT_FALSE(in_nl(fused, false, nullptr)) << "under HIP (no FusedNL), one GPU, no ExB shear, no forcing";
#else
  EXPECT_TRUE(in_nl(fused, false, nullptr)) << "FusedNL, one GPU, no ExB shear, no forcing (the cases below' control)";
#endif
  EXPECT_FALSE(in_nl(fused, true, nullptr)) << "FusedNL with ExB shear";
  EXPECT_FALSE(in_nl(fused, false, &no_stir)) << "FusedNL with a forcing term";
  EXPECT_FALSE(in_nl(make_deck(true, 16, 1, ES_PHYSICS, ION_BOLTZMANN_ELECTRONS, FIXED_DT), false, nullptr))
      << "the real-space path (Nx = 16)";
  EXPECT_FALSE(in_nl(make_deck(false, 8, 1, ES_PHYSICS, ION_BOLTZMANN_ELECTRONS, FIXED_DT), false, nullptr))
      << "no nonlinear term";
}

}  // namespace

int main(int argc, char* argv[]) {
  ::testing::InitGoogleTest(&argc, argv);
  MPI_Init(&argc, &argv);
  const int status = RUN_ALL_TESTS();
  MPI_Finalize();
  return status;
}
