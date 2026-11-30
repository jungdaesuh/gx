#pragma once
// The checks of test_fs69_exb_tie (FS-69) on one remap call's results, plain C++ so that a host dry run
// (gx-notes ab/FS-69/scripts/fs69_test_dryrun_r2.cpp) runs the same checks on host transcriptions of the kernel's
// revisions and mutants. Elem is any type with float members x and y (cuComplex on the GPU).
//   tables:  kxbar_ikx_old is the slot's own kx and kxbar_ikx_new that or the next kx along the shear (ikx - sign
//            g_exb), on every (ky > 0, FFT kx) slot; every slot of a ky row crosses on the same call (row coherence,
//            the masked rows and aliased kx included); an active slot's kxstar/dkx lies within tolerance() of its
//            closed cell [ikx - 1/2, ikx + 1/2] (the masked rows are not held to it: their tables are never read and
//            their step may exceed a cell);
//   field:   the guards are intact; no row holds a value of another row; all rows of one ky hold the same slots (an
//            out-of-row write lands in another z or (l, m) plane, or in a guard); the ky = 0 rows are unchanged;
//   content: the exact integer row model on every case: with n the crossings of a ky row so far (from the tables),
//            slot k holds the mode that started in slot k + sign(g_exb) n, zero when that lies outside the grid;
//   timing:  n is the number of half-way points the continuous shear t = t0 + sum ky |g_exb| dt / dkx has passed,
//            ties kept: n = ceil(t - 1/2) (t0 the seed's offset, t in long double). On an exact deck (all numbers
//            dyadic) always; otherwise wherever t is not within 1e-9 of a half-integer;
//   witness: on the decks named for it, the per-slot crossing rule of perf/fs69 round 1 (b2aedeef), applied on the host
//            to the kernel's own kxstar before the call, splits an active row at the call and row the case names, so
//            the case reaches the defect this test is for.
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <string>
#include <vector>

namespace fs69 {

constexpr int kNz = 3;            // z planes
constexpr int kNlm = 5;           // (l, m) planes
constexpr int kRowsPerBlock = 2;  // kx_shift rows per block (blockDim.y)
constexpr int kGuard = 256;       // sentinel elements before and after the array
constexpr float kSentinel = -7.f;
constexpr long double kNearTie = 1e-9L;  // cells: a non-exact deck's t this close to a half-integer is not decisive

enum class Seed { none, far_edge, near_edge };  // kxstar at (ikx + sign g_exb / 2) dkx, or (ikx - sign g_exb / 2) dkx

struct Case {
  const char* name;
  int nx, ny;
  float x0, y0, g;
  double dt;
  int calls;
  bool exact;         // dyadic deck: the timing holds at every call, ties included
  Seed seed;
  int witness_call;   // > 0: the call at which round 1's per-slot rule first splits an active row ...
  int witness_row;    // ... and that row's ky index
};

// the cases of the test, at g_exb > 0 (the test runs each at -g_exb too)
inline std::vector<Case> cases()
{
  return {
      // round 1's: exact ties
      {"Nakx1Tie", 3, 4, 1.f, 1.f, 1.f, 0.5, 8, true, Seed::none, 0, 0},
      {"Kx0Tie", 16, 4, 1.f, 1.f, 1.f, 0.25, 48, true, Seed::none, 0, 0},
      {"EdgeTie", 4, 4, 1.f, 1.f, 1.f, 0.5 + std::ldexp(1., -53), 8, false, Seed::none, 1, 1},
      {"CellEdgeSeed", 4, 4, 1.f, 1.f, 1.f, std::ldexp(1., -60), 4, true, Seed::far_edge, 0, 0},
      // round 2's: row splits of the per-slot rule
      {"CodexSplit", 4, 4, 10.f, 1.f, 1.f, static_cast<double>(0.05f), 40, false, Seed::none, 1, 1},
      {"MaskedRowStep", 4, 4, 1.f, 1.f, 1.f, static_cast<double>(0.8f), 40, false, Seed::none, 0, 0},
      {"NearEdgeFullStep", 16, 4, 1.f, 1.f, 1.f, std::nextafter(1., 0.), 6, false, Seed::near_edge, 1, 1},
      {"CycExbLong", 192, 64, 28.051058f, 28.200001f, 0.1f, 2.424e-2, 700, false, Seed::none, 654, 13},
  };
}

inline int get_ikx(int idx, int nx) { return idx < nx/2 + 1 ? idx : idx - nx; }
// compact slot <-> signed kx and FFT index, written out here (not compact_modes.h)
inline int slot_of_signed(int k, int nakx) { return k >= 0 ? k : k + nakx; }
inline int signed_of_slot(int s, int nakx) { return s <= nakx/2 ? s : s - nakx; }
inline int fft_of_slot(int s, int nx, int nakx) { return s <= nakx/2 ? s : s + (nx - nakx); }

// the cell tolerance in cells (gx-notes ab/FS-69/IMPLEMENTATION.md section 11): the row follows its kx = 0 slot,
// whose kxstar starts at 0 exactly; another slot starts at the float kx (relative error 2^-24) and its double
// updates round at its own magnitude
inline double tolerance(int ikx, int call)
{
  return std::ldexp(1., -23)*(std::abs(ikx) + 1) + call*std::ldexp(1., -50)*(std::abs(ikx) + 3);
}

struct Failures {
  int tables = 0, coherence = 0, cell = 0, guard = 0, foreign = 0, siblings = 0, zonal = 0, content = 0, timing = 0,
      witness = 0;
  std::string first;
  void note(int& counter, const std::string& what)
  {
    if (first.empty()) first = what;
    counter++;
  }
  int total() const { return tables + coherence + cell + guard + foreign + siblings + zonal + content + timing + witness; }
  std::string summary() const
  {
    return "tables " + std::to_string(tables) + ", coherence " + std::to_string(coherence) + ", cell " +
           std::to_string(cell) + ", guard " + std::to_string(guard) + ", foreign " + std::to_string(foreign) +
           ", siblings " + std::to_string(siblings) + ", zonal " + std::to_string(zonal) + ", content " +
           std::to_string(content) + ", timing " + std::to_string(timing) + ", witness " + std::to_string(witness) +
           (first.empty() ? "" : "; first: " + first);
  }
};

// The grid, the initial tables and kxstar, and the initial guarded array of a case
template <typename Elem>
struct Setup {
  int nx, ny, nyc, kxmax, nakx, naky, sg;
  double dkx;
  std::vector<float> ky, x;
  std::vector<double> kxstar;
  std::vector<int> table;
  std::size_t total, n_buf;
  std::vector<Elem> init;  // guard, array, guard

  explicit Setup(const Case& c)
      : nx(c.nx), ny(c.ny), nyc(c.ny/2 + 1), kxmax((c.nx - 1)/3), nakx(2*((c.nx - 1)/3) + 1), naky(1 + (c.ny - 1)/3),
        sg(c.g > 0 ? 1 : -1), dkx(1./static_cast<double>(c.x0))
  {
    ky.resize(nyc);
    x.assign(nx, 0.f);
    for (int idy = 0; idy < nyc; idy++) ky[idy] = static_cast<float>(idy)/c.y0;  // kInit
    kxstar.resize(static_cast<std::size_t>(nx)*nyc);
    table.resize(kxstar.size());
    for (int idx = 0; idx < nx; idx++)
      for (int idy = 0; idy < nyc; idy++) {
        const int ikx = get_ikx(idx, nx);
        kxstar[idy + nyc*idx] = c.seed == Seed::none ? static_cast<double>(static_cast<float>(ikx)/c.x0)
                                : (ikx + (c.seed == Seed::far_edge ? 0.5 : -0.5)*sg)*dkx;
        table[idy + nyc*idx] = ikx;
      }
    total = static_cast<std::size_t>(naky)*nakx*kNz*kNlm;
    n_buf = total + 2*kGuard;
    init.assign(n_buf, Elem{kSentinel, kSentinel});
    for (int lm = 0; lm < kNlm; lm++)
      for (int z = 0; z < kNz; z++)
        for (int idy = 0; idy < naky; idy++)
          for (int s = 0; s < nakx; s++) init[kGuard + elem(idy, z, lm, s)] = Elem{row_id(idy, z, lm) + 1.f, s + 1.f};
  }
  int row_id(int idy, int z, int lm) const { return idy + naky*(z + kNz*lm); }
  // kx_shift's layout: slot s of row (idy, z, lm) at row0 + naky s, row0 = idy + naky nakx (z + Nz lm)
  std::size_t elem(int idy, int z, int lm, int s) const
  {
    return idy + static_cast<std::size_t>(naky)*nakx*(z + kNz*lm) + static_cast<std::size_t>(naky)*s;
  }
};

// The row model's state across calls: crossings so far and the continuous shear per ky row, and the witness
struct Tracker {
  std::vector<int> n;
  std::vector<long double> t;
  int witness_call = -1, witness_row = -1;
  template <typename Elem>
  Tracker(const Case& c, const Setup<Elem>& u)
      : n(u.nyc, 0), t(u.nyc, c.seed == Seed::far_edge ? -0.5L : c.seed == Seed::near_edge ? 0.5L : 0.L) {}
};

// Before a call (call counts from 1), from the kernel's kxstar after the previous call: round 1's per-slot rule on
// each active row, recording the first call and row it splits
template <typename Elem>
void before_call(const Case& c, const Setup<Elem>& u, int call, const std::vector<double>& kxstar, Tracker& k)
{
  for (int idy = 1; idy < u.naky && k.witness_call < 0; idy++) {
    int crossing = 0;
    for (int s = 0; s < u.nakx; s++) {
      const int ikx = signed_of_slot(s, u.nakx);
      const double v = kxstar[idy + u.nyc*fft_of_slot(s, u.nx, u.nakx)] -
                       static_cast<double>(u.ky[idy])*static_cast<double>(c.g)*c.dt;
      const double q = v/u.dkx, nearest = std::round(q);
      crossing += nearest == ikx - u.sg && std::fabs(q - nearest) != 0.5;
    }
    if (crossing != 0 && crossing != u.nakx) {
      k.witness_call = call;
      k.witness_row = idy;
    }
  }
}

// One call's checks; call counts from 1
template <typename Elem>
void check_call(const Case& c, const Setup<Elem>& u, int call, const std::vector<double>& kxstar,
                const std::vector<int>& knew, const std::vector<int>& kold, const std::vector<Elem>& buf, Tracker& k,
                Failures& f)
{
  const std::string at = std::string(c.name) + " g " + std::to_string(c.g) + " call " + std::to_string(call) + ": ";
  for (int idy = 1; idy < u.nyc; idy++) {
    const int row_move = knew[idy] - kold[idy];  // the kx = 0 slot's
    for (int idx = 0; idx < u.nx; idx++) {
      const int i = idy + u.nyc*idx, ikx = get_ikx(idx, u.nx);
      if (kold[i] != ikx || (knew[i] != ikx && knew[i] != ikx - u.sg))
        f.note(f.tables, at + "tables at (ky " + std::to_string(idy) + ", kx " + std::to_string(ikx) + "): old " +
                         std::to_string(kold[i]) + ", new " + std::to_string(knew[i]));
      if (knew[i] - kold[i] != row_move)
        f.note(f.coherence, at + "ky row " + std::to_string(idy) + " split: kx " + std::to_string(ikx) +
                            (row_move ? " stays while kx 0 crosses" : " crosses while kx 0 stays"));
      if (idy < u.naky && std::abs(ikx) <= u.kxmax &&
          std::fabs(kxstar[i]/u.dkx - ikx) > 0.5 + tolerance(ikx, call))
        f.note(f.cell, at + "kxstar/dkx " + std::to_string(kxstar[i]/u.dkx) + " outside the cell of kx " +
                       std::to_string(ikx));
    }
    k.n[idy] += row_move != 0;
    k.t[idy] += static_cast<long double>(u.ky[idy])*std::fabs(static_cast<long double>(c.g))*
                static_cast<long double>(c.dt)/static_cast<long double>(u.dkx);
  }
  for (std::size_t i = 0; i < static_cast<std::size_t>(kGuard); i++) {
    const Elem& lo = buf[i];
    const Elem& hi = buf[kGuard + u.total + i];
    if (lo.x != kSentinel || lo.y != kSentinel || hi.x != kSentinel || hi.y != kSentinel)
      f.note(f.guard, at + "a guard element written");
  }
  for (int idy = 0; idy < u.naky; idy++) {
    if (idy > 0) {
      const long double t = k.t[idy];
      const bool decisive = c.exact || std::fabs(t - std::floor(t) - 0.5L) >= kNearTie;
      const int want = static_cast<int>(std::ceil(t - 0.5L));
      if (decisive && k.n[idy] != want)
        f.note(f.timing, at + "ky row " + std::to_string(idy) + " has crossed " + std::to_string(k.n[idy]) +
                         " times, the continuous shear " + std::to_string(want));
    }
    for (int lm = 0; lm < kNlm; lm++)
      for (int z = 0; z < kNz; z++) {
        const int row = u.row_id(idy, z, lm);
        for (int s = 0; s < u.nakx; s++) {
          const Elem& v = buf[kGuard + u.elem(idy, z, lm, s)];
          const Elem& r = buf[kGuard + u.elem(idy, 0, 0, s)];
          const Elem& v0 = u.init[kGuard + u.elem(idy, z, lm, s)];
          const bool zero = v.x == 0.f && v.y == 0.f;
          if (!zero && v.x != row + 1.f)
            f.note(f.foreign, at + "row " + std::to_string(row) + " slot " + std::to_string(s) + " holds row " +
                              std::to_string(static_cast<int>(v.x) - 1) + "'s value");
          if (v.y != r.y || zero != (r.x == 0.f && r.y == 0.f))
            f.note(f.siblings, at + "row " + std::to_string(row) + " differs from its ky's first row at slot " +
                               std::to_string(s));
          if (idy == 0) {
            if (v.x != v0.x || v.y != v0.y) f.note(f.zonal, at + "a ky = 0 row changed");
            continue;
          }
          const int m = signed_of_slot(s, u.nakx) + u.sg*k.n[idy];
          const bool want_zero = std::abs(m) > u.kxmax;
          const float want_y = want_zero ? 0.f : slot_of_signed(m, u.nakx) + 1.f;
          if (want_zero != zero || (!zero && v.y != want_y))
            f.note(f.content, at + "row " + std::to_string(row) + " slot " + std::to_string(s) + " holds slot " +
                              std::to_string(static_cast<int>(v.y) - 1) +
                              (want_zero ? ", want zero" : ", want slot " + std::to_string(slot_of_signed(m, u.nakx))));
        }
      }
  }
  if (call == c.calls && c.witness_call > 0 && (k.witness_call != c.witness_call || k.witness_row != c.witness_row))
    f.note(f.witness, at + "round 1's rule first splits an active row at call " + std::to_string(k.witness_call) +
                      ", ky row " + std::to_string(k.witness_row) + ", not at call " + std::to_string(c.witness_call) +
                      ", ky row " + std::to_string(c.witness_row));
}

}  // namespace fs69
