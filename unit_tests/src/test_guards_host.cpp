// CPU unit test of the host predicates of the GUARDS package (gx-notes ab/GUARDS), no GPU:
//   hermite_planes_m0.h (FS-55, FS-56): which Hermite planes the diagnostics' summands read on the rank holding m = 0,
//     and the setup refusal of the flux diagnostics (flux_moment_missing). Over every Hermite decomposition Grids makes
//     (nspecies 1-3, nprocs 1-32, nhermite 1-32, the divisibility Grids asserts), A_par zero or not and fluxes on or
//     off: a plane m <= 3 that a flux summand reads with a nonzero coefficient (m < nhermite; m = 3 only with A_par) is
//     held by that rank, unless setup refuses; and setup refuses exactly when the A_par term's m = 3 is such a plane.
//     So the refusal is needed only for m = 3, never refuses a run it need not, and the summands' zero for a plane
//     that is not held is exact. Named cases: FS-55's np4 nhermite 4 (ES runs, EM refused), FS-56's nhermite 1.
//     Which runs have a nonzero A_par (field_solve_writes_apar, apar_can_be_nonzero): fieldSolve's branches (A_par with
//     every species kinetic or Boltzmann ions, never with Boltzmann electrons or no_fields) and beta != 0 (either sign);
//     and a nonzero heat-flux A_par term (heat_flux_apar_term_nonzero): also a ky > 0 mode (ny = 1 has none); the
//     lane's decks by name. The rank count the refusal suggests (hermite_ranks_holding_reach): the most that divide nhermite
//     and run, for nhermite 4-64 and nspecies 1-3.
//   linked_chains::class_dims (FS-69-b): GradParallelLinked's class dimensions with the refusal of 32-bit chain words
//     that its setup stops on: equal to chain_word_violations over the largest class from the chain construction, and
//     the k_z operator's ghost slabs counted (nhermite 1 with Nl 8: 8 moments fit, 24 do not). The grid of the GPU test
//     Fs69b (guards_fs69b_grid.h) passes Grids' limits and is refused by class_dims with the ghost slabs only.
// Exit status 0 when every check passes; each failure prints one line.
#include "hermite_planes_m0.h"
#include "linked_chains.h"
#include "kernel_limits.h"
#include "kperp_min.h"
#include "guards_fs69b_grid.h"

#include <algorithm>
#include <iostream>
#include <string>
#include <vector>

namespace {

int checks = 0;
int failures = 0;

void check(bool ok, const std::string& what) {
  ++checks;
  if (!ok) {
    ++failures;
    std::cout << "FAIL: " << what << "\n";
  }
}

// Grids' decomposition of one species' Hermite moments (grids.cu): species first; beyond nspecies ranks the
// moments split over nprocs/nspecies ranks with two ghost planes
struct Decomposition {
  bool valid;
  int nm;
  int m_ghost;
};

Decomposition decompose(int nprocs, int nspecies, int nhermite)
{
  if (nprocs <= 1) return {true, nhermite, 0};
  if (nprocs <= nspecies) return {nspecies % nprocs == 0, nhermite, 0};
  if (nprocs % nspecies != 0) return {false, 0, 0};
  const int nprocs_m = nprocs / nspecies;
  if (nhermite % nprocs_m != 0) return {false, 0, 0};
  return {true, nhermite / nprocs_m, 2};
}

std::string config(int nprocs, int nspecies, int nhermite, bool apar, bool fluxes)
{
  return "nprocs " + std::to_string(nprocs) + " nspecies " + std::to_string(nspecies) + " nhermite " +
         std::to_string(nhermite) + (apar ? " A_par" : " ES") + (fluxes ? " fluxes" : " no fluxes");
}

void hermite_planes()
{
  int decompositions = 0, refused = 0;
  for (int nspecies = 1; nspecies <= 3; ++nspecies)
    for (int nprocs = 1; nprocs <= 32; ++nprocs)
      for (int nhermite = 1; nhermite <= 32; ++nhermite) {
        const Decomposition d = decompose(nprocs, nspecies, nhermite);
        if (!d.valid) continue;
        ++decompositions;
        for (const bool apar : {false, true})
          for (const bool fluxes : {false, true}) {
            const bool missing = flux_moment_missing(fluxes, apar, nhermite, d.nm, d.m_ghost);
            refused += missing;
            bool needed_not_held = false;
            for (int m = 0; m <= kDiagnosticHermiteReach; ++m) {
              const bool needed = fluxes && m < nhermite && (m < kDiagnosticHermiteReach || apar);
              const bool held = hermite_plane_held_m0(m, nhermite, d.nm, d.m_ghost);
              if (needed && !held) {
                needed_not_held = true;
                check(m == kDiagnosticHermiteReach, config(nprocs, nspecies, nhermite, apar, fluxes) + ": moment " +
                                                        std::to_string(m) + " is needed and not held");
              }
              check(!held || m < nhermite, config(nprocs, nspecies, nhermite, apar, fluxes) + ": moment " +
                                               std::to_string(m) + " past nhermite is read");
            }
            check(missing == needed_not_held, config(nprocs, nspecies, nhermite, apar, fluxes) +
                                                  ": the refusal disagrees with the planes the summands need");
          }
      }
  check(decompositions > 100, "the sweep covers " + std::to_string(decompositions) + " decompositions");
  check(refused > 0, "the sweep has refused inputs (" + std::to_string(refused) + ")");
  std::cout << "hermite planes: " << decompositions << " decompositions x fapar x fluxes, " << refused << " refused\n";

  // FS-55: np4, one species, nhermite 4: one owned moment and two ghost planes on each rank
  const Decomposition np4 = decompose(4, 1, 4);
  check(np4.nm == 1 && np4.m_ghost == 2, "np4 nhermite 4 is one moment per rank with two ghost planes");
  check(!flux_moment_missing(true, false, 4, np4.nm, np4.m_ghost), "np4 nhermite 4 ES fluxes run");
  check(flux_moment_missing(true, true, 4, np4.nm, np4.m_ghost), "np4 nhermite 4 A_par fluxes are refused");
  check(!flux_moment_missing(false, true, 4, np4.nm, np4.m_ghost), "np4 nhermite 4 A_par without fluxes runs");
  check(hermite_plane_held_m0(2, 4, np4.nm, np4.m_ghost) && !hermite_plane_held_m0(3, 4, np4.nm, np4.m_ghost),
        "np4 nhermite 4: m = 2 held (ghost), m = 3 not held");
  const Decomposition np2 = decompose(2, 1, 4);
  check(!flux_moment_missing(true, true, 4, np2.nm, np2.m_ghost), "np2 nhermite 4 A_par fluxes run (m = 3 a ghost)");
  const Decomposition np8 = decompose(8, 2, 8);
  check(!flux_moment_missing(true, true, 8, np8.nm, np8.m_ghost), "np8 nspecies 2 nhermite 8 A_par fluxes run");
  check(flux_moment_missing(true, true, 8, 1, 2), "np8 nspecies 1 nhermite 8 A_par fluxes are refused");
  // FS-56: nhermite 1 unsplit: only m = 0 is read
  check(hermite_plane_held_m0(0, 1, 1, 0) && !hermite_plane_held_m0(1, 1, 1, 0), "nhermite 1: m = 1 not read");
  check(!flux_moment_missing(true, true, 1, 1, 0), "nhermite 1 A_par fluxes run");
  check(!hermite_plane_held_m0(2, 2, 2, 0) && !hermite_plane_held_m0(3, 3, 3, 0), "nhermite 2, 3: m = 2, 3 not read");
}

// Species closures of Solver_GK::fieldSolve (solver.cu) and whether its branch for them solves Ampere's law for A_par
// (read from the base's branches: ampere_apar in the all_kinetic and BOLTZMANN_IONS branches, not BOLTZMANN_ELECTRONS)
struct Closure {
  const char* name;
  bool all_kinetic;
  bool boltzmann_ions;
  bool branch_solves_apar;
};
const Closure KINETIC{"all kinetic", true, false, true}, BOLTZMANN_E{"Boltzmann electrons", false, false, false},
    BOLTZMANN_I{"Boltzmann ions", false, true, true};

bool apar_nonzero(bool no_fields, bool fapar_on, const Closure& c, double beta)
{
  return apar_can_be_nonzero(field_solve_writes_apar(no_fields, fapar_on, c.all_kinetic, c.boltzmann_ions), beta);
}

// the refusal's A_par condition as grids.cu passes it: the heat flux's A_par term on a grid of ny points in y
bool apar_term(bool no_fields, bool fapar_on, const Closure& c, double beta, int ny = 16)
{
  return heat_flux_apar_term_nonzero(apar_nonzero(no_fields, fapar_on, c, beta), evolved_ky_count(ny));
}

void apar_predicates()
{
  // fieldSolve writes A_par in the all-kinetic and Boltzmann-ion branches with fapar > 0, never otherwise
  for (const Closure& c : {KINETIC, BOLTZMANN_E, BOLTZMANN_I})
    for (const bool no_fields : {false, true})
      for (const bool fapar_on : {false, true}) {
        const bool want = !no_fields && fapar_on && c.branch_solves_apar;
        check(field_solve_writes_apar(no_fields, fapar_on, c.all_kinetic, c.boltzmann_ions) == want,
              std::string(c.name) + (no_fields ? " no_fields" : "") + (fapar_on ? " fapar 1" : " fapar 0") +
                  ": fieldSolve writes A_par " + (want ? "" : "not ") + "expected");
        for (const double beta : {-0.01, 0.0, 0.01}) {
          const std::string tag = std::string(c.name) + " beta " + std::to_string(beta);
          check(apar_nonzero(no_fields, fapar_on, c, beta) == (want && beta != 0.0),
                tag + ": A_par can be nonzero only where written and beta != 0");
          for (const int ny : {1, 2, 3, 4, 16})
            check(apar_term(no_fields, fapar_on, c, beta, ny) == (want && beta != 0.0 && ny >= 4),
                  tag + " ny " + std::to_string(ny) + ": the heat-flux A_par term needs a ky > 0 mode (ny >= 4)");
        }
      }
  // the lane's decks at np4, nhermite 4, one species per run: one moment per rank
  const Decomposition np4 = decompose(4, 1, 4);
  check(flux_moment_missing(true, apar_term(false, true, BOLTZMANN_I, 0.01), 4, np4.nm, np4.m_ghost),
        "cyc_nm4_em_s3 (kinetic electrons, Boltzmann ions, beta 0.01) is refused");
  check(!flux_moment_missing(true, apar_term(false, true, BOLTZMANN_E, 0.0), 4, np4.nm, np4.m_ghost),
        "cyc_nm4_apar0_s3 (Boltzmann electrons, fapar 1, beta 0) runs");
  check(!flux_moment_missing(true, apar_term(false, true, BOLTZMANN_E, 0.0), 4, np4.nm, np4.m_ghost) &&
            !flux_moment_missing(true, apar_term(false, false, BOLTZMANN_E, 0.0), 4, np4.nm, np4.m_ghost),
        "cyc_nm4_s3 and cyc_nm4_apar0_s3 take the same flux path");
  check(!flux_moment_missing(true, apar_term(true, true, KINETIC, 0.01), 4, np4.nm, np4.m_ghost),
        "no_fields with fapar 1 and beta > 0 runs");
  check(!flux_moment_missing(true, apar_term(false, true, KINETIC, 0.0), 4, np4.nm, np4.m_ghost),
        "all kinetic with fapar 1 at beta 0 runs");
  check(flux_moment_missing(true, apar_term(false, true, KINETIC, 0.01), 4, np4.nm, np4.m_ghost),
        "all kinetic with beta > 0 is refused");
  check(flux_moment_missing(true, apar_term(false, true, KINETIC, -0.01), 4, np4.nm, np4.m_ghost),
        "all kinetic with beta < 0 and an explicit fapar 1 is refused");
  check(!flux_moment_missing(true, apar_term(false, true, KINETIC, 0.01, 1), 4, np4.nm, np4.m_ghost),
        "ky = 0 only (ny 1), all kinetic, beta 0.01, fapar 1 at np4 nhermite 4 runs");

  // the rank count the refusal suggests: the most ranks in m that divide nhermite and are not refused
  int suggestions = 0;
  for (int nspecies = 1; nspecies <= 3; ++nspecies)
    for (int nhermite = 4; nhermite <= 64; ++nhermite) {
      const int r = hermite_ranks_holding_reach(nhermite);
      const Decomposition d = decompose(r * nspecies, nspecies, nhermite);
      const std::string tag = "nspecies " + std::to_string(nspecies) + " nhermite " + std::to_string(nhermite) +
                              ": suggested " + std::to_string(r) + " ranks in m";
      check(d.valid && nhermite % r == 0, tag + " is a decomposition Grids accepts");
      check(!flux_moment_missing(true, true, nhermite, d.nm, d.m_ghost), tag + " is not refused");
      for (int more = r + 1; more <= nhermite; ++more) {
        const Decomposition dm = decompose(more * nspecies, nspecies, nhermite);
        if (dm.valid)
          check(flux_moment_missing(true, true, nhermite, dm.nm, dm.m_ghost),
                tag + ": " + std::to_string(more) + " ranks in m divide it and run, so the suggestion is not the most");
      }
      ++suggestions;
    }
  check(hermite_ranks_holding_reach(5) == 1 && hermite_ranks_holding_reach(4) == 2 &&
            hermite_ranks_holding_reach(6) == 3 && hermite_ranks_holding_reach(8) == 4,
        "suggestions for nhermite 5, 4, 6, 8: 1, 2, 3, 4 ranks in m");
  std::cout << "A_par predicates: 12 closures, " << suggestions << " rank suggestions\n";
}

void class_dims()
{
  // nx 190, ny 4, jtwist 1: Nakx 127, Naky 2; the ky = 0 modes are chains of one link, the ky > 0 row one chain of 127
  const int naky = evolved_ky_count(4), nakx = evolved_kx_count(190), jtwist = 1;
  std::vector<int> right(naky * nakx), left(naky * nakx), linksR(naky * nakx), linksL(naky * nakx), n_k(naky * nakx);
  const int classes = linked_chains::get_nClasses(right.data(), left.data(), linksR.data(), linksL.data(), n_k.data(),
                                                  naky, nakx, jtwist);
  std::vector<int> links(classes), chains(classes);
  linked_chains::get_nLinks_nChains(links.data(), chains.data(), n_k.data(), classes, naky, nakx);
  int class_points = 0;
  for (int c = 0; c < classes; ++c) class_points = std::max(class_points, links[c] * chains[c]);
  check(class_points == 127, "the largest class has 127 points (" + std::to_string(class_points) + ")");

  // nhermite 1, Nl 8: 8 moments without ghost slabs, 24 with the k_z operator's one slab on each side; Nz 2,000,000
  // makes the largest word 1.78e9 (fits) or 5.84e9 (past 2^32)
  const int nz = 2000000, nl = 8, nm = 1;
  for (const int ghost : {0, 1}) {
    const linked_chains::ClassDims d = linked_chains::class_dims(naky, nakx, jtwist, nz, nl, nm, ghost);
    const std::vector<KernelLimit> want = chain_word_violations(nz, class_points, nl * (nm + 2 * ghost));
    const std::string tag = "class_dims with " + std::to_string(ghost) + " ghost slab(s)";
    check(d.classes == classes && d.links == links && d.chains == chains, tag + ": the chain construction's classes");
    check(d.ghost_slabs == ghost, tag + ": ghost_slabs recorded");
    check(d.chain_word_limits.size() == want.size(), tag + ": the refusal is chain_word_violations over the largest class");
    for (size_t i = 0; i < std::min(want.size(), d.chain_word_limits.size()); ++i)
      check(d.chain_word_limits[i].value == want[i].value && d.chain_word_limits[i].limit == want[i].limit,
            tag + ": the refusal's value and limit");
    check(d.chain_word_limits.empty() == (ghost == 0), tag + (ghost == 0 ? ": runs" : ": stops"));
    bool elems = d.class_elems.size() == static_cast<size_t>(classes);
    for (int c = 0; elems && c < classes; ++c)
      elems = d.class_elems[c] == chain_moment_offset(nz, links[c], chains[c], nl * (nm + 2 * ghost));
    check(elems, tag + ": class array elements");
  }

  // the GPU test Fs69b's grid: Grids' limits pass, class_dims refuses it with the k_z operator's ghost slabs only
  const int f_nz = 2 * (kFs69bNtheta / 2), f_naky = evolved_ky_count(kFs69bNy), f_nakx = evolved_kx_count(kFs69bNx);
  check(state_index_violations(kFs69bNx, kFs69bNy, f_nz, kFs69bNlaguerre, kFs69bNhermite, 0).empty(),
        "Fs69b's grid passes Grids' state and real-space limits");
  check(kz_operator_ghost_slabs(0, kFs69bNhermite) == 1, "Fs69b's grid: one ghost slab on each side (nhermite 1)");
  const linked_chains::ClassDims f_kz = linked_chains::class_dims(f_naky, f_nakx, kFs69bJtwist, f_nz, kFs69bNlaguerre,
                                                                  kFs69bNhermite, 1);
  const linked_chains::ClassDims f_plain = linked_chains::class_dims(f_naky, f_nakx, kFs69bJtwist, f_nz,
                                                                     kFs69bNlaguerre, kFs69bNhermite, 0);
  check(!f_kz.chain_word_limits.empty() && f_plain.chain_word_limits.empty(),
        "Fs69b's grid: refused with the ghost slabs, not without");
  std::cout << "Fs69b grid: Nz " << f_nz << ", " << f_kz.classes << " class(es), largest chain word "
            << (f_kz.chain_word_limits.empty() ? 0ull : static_cast<unsigned long long>(f_kz.chain_word_limits[0].value))
            << "\n";
}

}  // namespace

int main() {
  hermite_planes();
  apar_predicates();
  class_dims();
  std::cout << checks - failures << " of " << checks << " checks passed\n";
  return failures == 0 ? 0 : 1;
}
