// CPU unit test of chain_fft_plans (include/chain_fft_plans.h): which cuFFT plan of a twist-shift class runs each
// chain transform of GradParallelLinked and GradParallelNTFT is a pure function of the set of transforms that carry a
// store callback and of the moment counts, so no GPU is needed.
//   Contract, for every callback set and several moment counts: each plan runs at least one transform and only
//     transforms of its own batch; a transform with a callback is the only user of its plan (cuFFT attaches callbacks
//     to plans); transforms without one share a single plan per batch, so n_plans = |callbacks| + batches left
//     without one; a transform over no moment has no plan.
//   The batch of each transform, written out from the cufftExecC2C calls in grad_parallel_linked.cu.
//   The local moments abs_dz's MomentsG overload skips on a rank of a Hermite split (hermite_moments_below), and the
//     production layout of the moments it runs over (abs_dz_moment_range, chain_moment_offset): the offsets into G and
//     into a class's chains, against the kernels' index expressions written out here.
//   The k_z operator's ghost slabs (kz_operator_ghost_slabs, kz_operator_moments) for each m_ghost GX sets, and the
//     layout GradParallelLinked gives them: G_linked[c] after the leading ghost slab, the trailing one ending the array.
//   The configurations GX builds: the role sets the classes read (linked_callback_roles, ntft_callback_roles) and their
//     plan counts against an oracle written out by hand in this file, independent of the header; and the order in which
//     GradParallelNTFT creates its plans.
//   The per-species dispatch (parallel_flows.h): the criterion kz_operator_species around its threshold and against
//     the main ion (every mass renormalised, an impurity after or before the main ion, no kinetic ion), the flows a
//     rank's species list gives (the gate decks' species, a vt 2 minority, either order, without each parallel term),
//     and what each flow builds: the k_z operator's plan exactly with a species that takes it, abs_dz's batch of the
//     moments m >= 3 exactly with a species on the base's path with the kz term; with only the base's path the base's
//     plan map, with only the operator round 4's less its unused abs_dz callback plan; and abs_dz's chain view with
//     every species on the base's path with the kz term, also on a rank without a moment m >= 3, where the
//     producer's launch is not empty.
// Exit status 0 when every check passes; each failure prints one line.
#include "chain_fft_plans.h"
#include "linked_chains.h"
#include "parallel_flows.h"

#include <cmath>
#include <cstddef>
#include <iostream>
#include <iterator>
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

// Moments of each transform as the execution sites use them: the cuComplex* (single moment) overloads of zft, dz, dz2
// and abs_dz run the singlemom transforms; abs_dz's MomentsG overload in GradParallelLinked runs abs_dz_forward and
// abs_dz_inverse over the moments m >= abs_dz_m_min; the other MomentsG overloads run the rest over all moments. No
// default: a new transform is a -Wswitch warning here until its batch is written down.
ChainMoments moments_at_exec_site(ChainFFT t) {
  switch (t) {
  case ChainFFT::zft_forward:              return ChainMoments::all;
  case ChainFFT::zft_inverse:              return ChainMoments::all;
  case ChainFFT::zft_forward_singlemom:    return ChainMoments::one;
  case ChainFFT::dz_forward:               return ChainMoments::all;
  case ChainFFT::dz_inverse:               return ChainMoments::all;
  case ChainFFT::dz_forward_singlemom:     return ChainMoments::one;
  case ChainFFT::dz_inverse_singlemom:     return ChainMoments::one;
  case ChainFFT::hyperz_forward:           return ChainMoments::all;
  case ChainFFT::hyperz_inverse:           return ChainMoments::all;
  case ChainFFT::abs_dz_forward:           return ChainMoments::abs_dz;
  case ChainFFT::abs_dz_inverse:           return ChainMoments::abs_dz;
  case ChainFFT::abs_dz_forward_singlemom: return ChainMoments::one;
  case ChainFFT::dz2_forward:              return ChainMoments::all;
  case ChainFFT::dz2_forward_singlemom:    return ChainMoments::one;
  case ChainFFT::kz_operator_forward:      return ChainMoments::kz_operator;
  case ChainFFT::count:                    break;
  }
  check(false, "transform " + std::to_string(static_cast<int>(t)) + " has no batch written down in moments_at_exec_site");
  return ChainMoments::all;
}

// The moment count of a transform, from the oracle above
int moments_expected(ChainFFT t, ChainMomentCounts n) {
  switch (moments_at_exec_site(t)) {
  case ChainMoments::one:    return 1;
  case ChainMoments::all:    return n.all;
  case ChainMoments::abs_dz: return n.abs_dz;
  case ChainMoments::kz_operator: return n.kz_operator;
  }
  return n.all;
}

// The test oracle. The roles with a store callback, written out from the cufftXtSetCallback calls in set_callbacks of
// grad_parallel_linked.cu and grad_parallel_NTFT.cu before the plan map existed, and the plans per class they imply
// (one per callback role plus one shared plan per batch). These literals deliberately restate what the header's
// linked_callback_roles and ntft_callback_roles hold, so that an edit of a header array fails here; production code
// reads only the header arrays.
const std::vector<ChainFFT> expected_linked_callback_roles = {
  ChainFFT::dz_forward, ChainFFT::dz_forward_singlemom, ChainFFT::hyperz_forward, ChainFFT::abs_dz_forward,
  ChainFFT::dz2_forward, ChainFFT::dz2_forward_singlemom, ChainFFT::abs_dz_forward_singlemom};
const std::vector<ChainFFT> expected_ntft_callback_roles = {
  ChainFFT::zft_forward, ChainFFT::dz_forward, ChainFFT::dz_forward_singlemom, ChainFFT::hyperz_forward,
  ChainFFT::abs_dz_forward, ChainFFT::dz2_forward, ChainFFT::dz2_forward_singlemom, ChainFFT::abs_dz_forward_singlemom};
// 24 (l, m) moments, of which abs_dz runs over 21 (Nl = 1, Nm = 24, m_lo = 0: m = 3 to 23; at Nl = 3, Nm = 8 and
// m_lo = 0 it would be 15); a rank holding only m >= 3 (abs_dz over all 24), and one holding only m < 3 (abs_dz over
// none). On one rank the k_z operator's forward transform runs over all the moments (no ghost slabs); on a rank of a
// Hermite split (Nl = 3, Nm = 8, m_lo = 0: 24 moments, abs_dz over 15) over Nl (Nm + 2) = 30.
constexpr ChainMomentCounts counts_split = {24, 21, 24};
constexpr ChainMomentCounts counts_all_abs_dz = {24, 24, 24};
constexpr ChainMomentCounts counts_no_abs_dz = {24, 0, 24};
constexpr ChainMomentCounts counts_hermite_split = {24, 15, 30};
constexpr int expected_plans_linked_without_callbacks = 3;            // all, one, abs_dz
constexpr int expected_plans_linked_with_callbacks = 10;              // 7 callbacks; all, one, abs_dz_inverse
constexpr int expected_plans_linked_without_callbacks_hermite_split = 4; // all, one, abs_dz, the k_z operator's
constexpr int expected_plans_linked_with_callbacks_hermite_split = 11;   // 7 callbacks; all, one, abs_dz_inverse, k_z
constexpr int expected_plans_linked_without_callbacks_all_abs_dz = 2; // abs_dz with the all-moment transforms
constexpr int expected_plans_linked_with_callbacks_all_abs_dz = 9;
constexpr int expected_plans_linked_without_callbacks_no_abs_dz = 2;  // no abs_dz plan, no abs_dz_forward callback
constexpr int expected_plans_linked_with_callbacks_no_abs_dz = 8;
constexpr int expected_plans_ntft = 10;                               // 8 callbacks; all (abs_dz_inverse too), one
constexpr int expected_plans_ntft_one_moment = 9;                     // 8 callbacks; one = all

// The order in which GradParallelNTFT creates its plans (the order at 48c3e082, before abs_dz had a batch of its own),
// each with its moment count: every transform with a callback, and the first transform of each shared batch. With one
// (l, m) moment the single- and all-moment batches coincide, so zft_forward_singlemom shares zft_inverse's plan.
struct PlanSpec {
  ChainFFT built_for;
  ChainMoments moments;
};
const std::vector<PlanSpec> expected_ntft_plan_order = {
  {ChainFFT::zft_forward, ChainMoments::all},           {ChainFFT::zft_inverse, ChainMoments::all},
  {ChainFFT::zft_forward_singlemom, ChainMoments::one}, {ChainFFT::dz_forward, ChainMoments::all},
  {ChainFFT::dz_forward_singlemom, ChainMoments::one},  {ChainFFT::hyperz_forward, ChainMoments::all},
  {ChainFFT::abs_dz_forward, ChainMoments::all},        {ChainFFT::abs_dz_forward_singlemom, ChainMoments::one},
  {ChainFFT::dz2_forward, ChainMoments::all},           {ChainFFT::dz2_forward_singlemom, ChainMoments::one}};

bool contains(const ChainFFT* roles, int n, ChainFFT t) {
  for (int k = 0; k < n; k++) if (roles[k] == t) return true;
  return false;
}

// The header's role set equals the expected one as a set: same size, every expected role present, no other role
void check_role_set(const char* name, const ChainFFT* roles, int n, const std::vector<ChainFFT>& expected) {
  const std::string tag = std::string(name) + ": ";
  check(n == static_cast<int>(expected.size()),
        tag + std::to_string(n) + " callback roles, expected " + std::to_string(expected.size()));
  for (ChainFFT t : expected)
    check(contains(roles, n, t), tag + "transform " + std::to_string(static_cast<int>(t)) + " carries a callback");
  for (int k = 0; k < n; k++)
    check(contains(expected.data(), static_cast<int>(expected.size()), roles[k]),
          tag + "transform " + std::to_string(static_cast<int>(roles[k])) + " carries no callback in the oracle");
}

std::vector<bool> callback_flags(const ChainFFT* roles, int n) {
  std::vector<bool> flags(n_chain_ffts, false);
  for (int k = 0; k < n; k++) flags[static_cast<int>(roles[k])] = true;
  return flags;
}

ChainFFTPlans plans_for(const std::vector<bool>& callback, ChainMomentCounts counts) {
  std::vector<ChainFFT> with_callback;
  for (int i = 0; i < n_chain_ffts; i++) if (callback[i]) with_callback.push_back(static_cast<ChainFFT>(i));
  return chain_fft_plans(with_callback.data(), static_cast<int>(with_callback.size()), counts);
}

void check_contract(const std::vector<bool>& callback, ChainMomentCounts counts, const std::string& tag) {
  const ChainFFTPlans p = plans_for(callback, counts);
  std::vector<int> users(n_chain_ffts, 0);
  bool plans_in_range = true, plan_iff_moments = true;
  for (int i = 0; i < n_chain_ffts; i++) {
    const ChainFFT t = static_cast<ChainFFT>(i);
    const bool runs = moments_expected(t, counts) > 0;
    plan_iff_moments = plan_iff_moments && p.has_plan(t) == runs;
    if (!runs) continue;
    const int plan = p.plan_of[i];
    if (plan < 0 || plan >= p.n_plans) { plans_in_range = false; continue; }
    users[plan]++;
  }
  check(plan_iff_moments, tag + "a transform has a plan exactly when it runs over a moment");
  check(plans_in_range, tag + "every transform over a moment runs on a plan in [0, n_plans)");
  if (!plans_in_range || !plan_iff_moments) return;

  bool every_plan_used = true;
  for (int plan = 0; plan < p.n_plans; plan++) every_plan_used = every_plan_used && users[plan] > 0;
  check(every_plan_used, tag + "no plan is built that no transform runs");

  int n_callbacks = 0;
  bool batches_match = true, callbacks_alone = true, shared_per_batch = true;
  std::vector<int> shared_moments, shared_plan; // the shared plan of each batch (moment count) met so far
  for (int i = 0; i < n_chain_ffts; i++) {
    const int moments = moments_expected(static_cast<ChainFFT>(i), counts);
    if (moments == 0) continue;
    const int plan = p.plan_of[i];
    batches_match = batches_match && p.moments[plan] == moments && moments_expected(p.built_for[plan], counts) == moments;
    if (callback[i]) {
      n_callbacks++;
      callbacks_alone = callbacks_alone && users[plan] == 1;
    } else {
      std::size_t k = 0;
      while (k < shared_moments.size() && shared_moments[k] != moments) k++;
      if (k == shared_moments.size()) {
        shared_moments.push_back(moments);
        shared_plan.push_back(plan);
      }
      shared_per_batch = shared_per_batch && plan == shared_plan[k];
    }
  }
  check(batches_match, tag + "each plan is built with the batch of every transform it runs");
  check(callbacks_alone, tag + "a transform with a callback has a plan of its own");
  check(shared_per_batch, tag + "transforms without a callback share one plan per batch");
  const int batches_shared = static_cast<int>(shared_moments.size());
  check(p.n_plans == n_callbacks + batches_shared,
        tag + "n_plans = callbacks + batches without one (" + std::to_string(p.n_plans) + ")");
}

// The contract for one role set, and its plan count against the oracle's literal (not the count derived from the set)
void check_configuration(const char* name, const ChainFFT* roles, int n, ChainMomentCounts counts, int expected_plans) {
  const std::string tag = std::string(name) + ": ";
  check_contract(callback_flags(roles, n), counts, tag);
  const ChainFFTPlans p = chain_fft_plans(roles, n, counts);
  check(p.n_plans == expected_plans,
        tag + std::to_string(p.n_plans) + " plans per class, expected " + std::to_string(expected_plans));
  std::cout << name << ": " << p.n_plans << " plans per class\n";
}

std::string counts_tag(ChainMomentCounts n) {
  return "moments {" + std::to_string(n.all) + ", " + std::to_string(n.abs_dz) + ", " + std::to_string(n.kz_operator) + "}";
}

// GradParallelNTFT's plans (chain_fft_plans(ntft_callback_roles, {nmoms, nmoms, 0})) in creation order against
// expected_ntft_plan_order, without the single-moment zft plan when nmoms = 1
void check_ntft_plan_order(int nmoms) {
  const std::string tag = "NTFT plan order, " + std::to_string(nmoms) + " moments: ";
  std::vector<PlanSpec> expected;
  for (const PlanSpec& spec : expected_ntft_plan_order)
    if (nmoms > 1 || spec.built_for != ChainFFT::zft_forward_singlemom) expected.push_back(spec);
  const ChainFFTPlans p = chain_fft_plans(ntft_callback_roles, {nmoms, nmoms, 0});
  check(p.n_plans == static_cast<int>(expected.size()),
        tag + std::to_string(p.n_plans) + " plans, expected " + std::to_string(expected.size()));
  for (int k = 0; k < p.n_plans && k < static_cast<int>(expected.size()); k++) {
    const int moments = expected[k].moments == ChainMoments::one ? 1 : nmoms;
    check(p.built_for[k] == expected[k].built_for && p.moments[k] == moments,
          tag + "plan " + std::to_string(k) + " is built for transform " +
          std::to_string(static_cast<int>(p.built_for[k])) + " over " + std::to_string(p.moments[k]) + " moments");
  }
}

// The production layout of abs_dz's moments on a rank holding the global Hermite moments [m_lo, m_lo + nm) of nl
// Laguerre moments each. The oracle counts the moments below abs_dz_m_min one by one, and the offsets are the kernels'
// index expressions: G(idlm) = &G[NxNycNz idlm] (MomentsG::G; linkedCopy's globalIdx = ky + Nyc (kx + Nx (z + Nz
// idlm))) and the chains' idlink = z + nz (idk + nLinks nChains idlm) (linkedCopy, abskzLinked_kernel,
// linkedAccumulateBackAll).
void check_abs_dz_layout(int nl, int m_lo, int nm) {
  const std::string tag = "abs_dz layout nl " + std::to_string(nl) + ", m_lo " + std::to_string(m_lo) + ", nm " +
                          std::to_string(nm) + ": ";
  int skip = 0;
  for (int m = m_lo; m < m_lo + nm; m++) skip += m < abs_dz_m_min ? 1 : 0;
  const AbsDzMoments r = abs_dz_moment_range(nl, m_lo, nm);
  check(r.first == nl*skip && r.count == nl*(nm - skip),
        tag + "moments from " + std::to_string(r.first) + ", " + std::to_string(r.count) + " of them");

  const int nxnycnz = 7*4*16; // Nyc = 7, Nx = 4, Nz = 16
  check(element_count(nxnycnz, r.first) == static_cast<std::size_t>(nxnycnz*nl*skip),
        tag + "G offset NxNycNz Nl skip");
  for (const int nz : {1, 16}) {
    for (const int n_links : {1, 3}) {
      for (const int n_chains : {1, 5}) {
        const auto idlink = [&](int z, int idk, int idlm) {
          return static_cast<std::size_t>(z + nz*(idk + n_links*n_chains*idlm));
        };
        const std::size_t first = chain_moment_offset(nz, n_links, n_chains, r.first);
        const std::string chain_tag = tag + "nz " + std::to_string(nz) + ", nLinks " + std::to_string(n_links) +
                                      ", nChains " + std::to_string(n_chains) + ": ";
        check(first == static_cast<std::size_t>(nz*n_links*n_chains*nl*skip),
              chain_tag + "chain offset Nz nLinks nChains Nl skip");
        check(first == idlink(0, 0, r.first), chain_tag + "chain offset is the idlink of (l, m) moment first");
        // the moments run over are the trailing slabs: they end at the end of G_linked[c] (nLC Nl Nm Nz elements)
        const std::size_t end = idlink(nz - 1, n_links*n_chains - 1, nl*nm - 1) + 1;
        check(first + chain_moment_offset(nz, n_links, n_chains, r.count) == end,
              chain_tag + "the abs_dz slabs end at the end of the chains");
      }
    }
  }
}

// The k_z operator's slabs on a rank of nl Laguerre and nm local Hermite moments with m_ghost ghost planes (grids.cu:
// 0 on one rank, 1 or 2 on a Hermite split) of a run of nm_glob Hermite moments, against the oracle "one slab each side
// exactly on a split or with one Hermite moment in all", and the layout GradParallelLinked gives a class array
// (constructor): G_linked[c] = allocation + the offset of nl ghost moments, the local moments then span
// idlink(0, 0, 0) .. idlink(nz - 1, last point, nl nm - 1) from G_linked[c], and the trailing ghost slab ends at the
// end of the allocation of kz_operator_moments moments.
void check_kz_operator_layout(int nl, int nm, int m_ghost, int nm_glob) {
  const std::string tag = "k_z operator nl " + std::to_string(nl) + ", nm " + std::to_string(nm) + ", m_ghost " +
                          std::to_string(m_ghost) + ", nm_glob " + std::to_string(nm_glob) + ": ";
  const int slabs = m_ghost > 0 || nm_glob == 1 ? 1 : 0;
  check(kz_operator_ghost_slabs(m_ghost, nm_glob) == slabs,
        tag + "one ghost slab each side exactly on a Hermite split or with one Hermite moment");
  check(kz_operator_moments(nl, nm, m_ghost, nm_glob) == nl*nm + 2*nl*slabs, tag + "the forward transform's moments");
  for (const int nz : {1, 16}) {
    for (const int n_links : {1, 3}) {
      for (const int n_chains : {1, 5}) {
        const std::size_t alloc = chain_moment_offset(nz, n_links, n_chains, kz_operator_moments(nl, nm, m_ghost, nm_glob));
        const std::size_t local0 = chain_moment_offset(nz, n_links, n_chains, nl*kz_operator_ghost_slabs(m_ghost, nm_glob));
        const auto idlink = [&](int z, int idk, int idlm) {  // linkedCopy's word, from G_linked[c]
          return static_cast<std::ptrdiff_t>(z + nz*(idk + n_links*n_chains*idlm));
        };
        const std::string chain_tag = tag + "nz " + std::to_string(nz) + ", nLinks " + std::to_string(n_links) +
                                      ", nChains " + std::to_string(n_chains) + ": ";
        // the lower ghost slab (local moments -nl .. -1) starts the allocation, the upper one ends it
        check(static_cast<std::ptrdiff_t>(local0) + idlink(0, 0, -nl*slabs) == 0,
              chain_tag + "the leading ghost slab starts the allocation");
        check(static_cast<std::ptrdiff_t>(local0) + idlink(nz - 1, n_links*n_chains - 1, nl*(nm + slabs) - 1) + 1 ==
              static_cast<std::ptrdiff_t>(alloc), chain_tag + "the trailing ghost slab ends the allocation");
      }
    }
  }
}

// The criterion and the flows of a rank (parallel_flows.h), against values written out here: vt = sqrt(T/m) of the gate
// decks' species (ions 1; kinetic electrons sqrt(1/2.7e-4) = 60.8581, light ions 5), of claim 4's minorities (1.5 on
// the operator, 2 on the base's path) and of hydrogen in deuterium units (sqrt(2) = 1.41421, on the operator), all
// with the main ion at vt 1; then the second clause, against the main ion: lin_ke with every mass x 4096 (ions 1/64,
// electrons sqrt(1/(2.7e-4 x 4096)) = 0.950907), an impurity after and before the main ion, a hot main ion, no
// kinetic ion, and NaN speeds (the base's path)
void check_parallel_flows() {
  check(kz_operator_vt_max == 1.5f, "the threshold is vt = 1.5");
  const float e_vt = 60.8581f, renorm_i = 1.f/64.f, renorm_e = 0.950907f, nan = std::nanf("");
  const MainIon ion1 = {true, 1.f}, renorm_ion = {true, renorm_i}, impurity_first = {true, 0.1f}, no_ion = {false, 0.f};
  const struct { float vt; bool kz; } at[] = {{0.25f, true}, {1.f, true}, {1.41421f, true}, {1.5f, true},
                                              {std::nextafter(1.5f, 2.f), false}, {2.f, false}, {2.5f, false},
                                              {3.f, false}, {5.f, false}, {e_vt, false}};
  for (const auto& a : at)
    check(kz_operator_species(a.vt, ion1) == a.kz, "main ion at vt 1: vt " + std::to_string(a.vt) + " takes " +
                                                   (a.kz ? "the k_z operator" : "the base's path"));
  const struct { const char* name; float vt; MainIon main_ion; bool kz; } relative[] = {
    {"masses x 4096: the ions (vt 1/64), the main ion", renorm_i, renorm_ion, true},
    {"masses x 4096: the electrons (vt 0.951)", renorm_e, renorm_ion, false},
    {"masses x 4096: a species at 1.5 x the main ion's speed", 1.5f*renorm_i, renorm_ion, true},
    {"masses x 4096: the next float above 1.5 x the main ion's speed", std::nextafter(1.5f*renorm_i, 1.f), renorm_ion,
     false},
    {"a heavy impurity (vt 0.1) after the main ion (vt 1)", 0.1f, ion1, true},
    {"an impurity (vt 0.1) listed first: the impurity", 0.1f, impurity_first, true},
    {"an impurity (vt 0.1) listed first: the ions at vt 1", 1.f, impurity_first, false},
    {"a hot main ion (vt 2): the main ion", 2.f, {true, 2.f}, false},
    {"a hot main ion (vt 2): a species at vt 1.5", 1.5f, {true, 2.f}, true},
    {"no kinetic ion: electrons renormalised to vt 0.951", renorm_e, no_ion, true},
    {"no kinetic ion: vt 1.5", 1.5f, no_ion, true},
    {"no kinetic ion: electrons at vt 60.86 (lin_kbm_fast)", e_vt, no_ion, false},
    {"a NaN thermal speed", nan, ion1, false},
    {"a NaN main ion speed", 1.f, {true, nan}, false},
  };
  for (const auto& r : relative)
    check(kz_operator_species(r.vt, r.main_ion) == r.kz,
          std::string(r.name) + " takes " + (r.kz ? "the k_z operator" : "the base's path"));
  const struct {
    const char* name;
    std::vector<float> vt;
    MainIon main_ion;
    bool streaming, hyper;
    ParallelFlows want;
  } cases[] = {
    {"ions only (cyc, lin_ma)", {1.f}, ion1, true, true, {true, false, false, false}},
    {"ions and kinetic electrons (w7x, lin_ke, lin_kbm)", {1.f, e_vt}, ion1, true, true, {true, true, true, true}},
    {"kinetic electrons and ions", {e_vt, 1.f}, ion1, true, true, {true, true, true, true}},
    {"kinetic electrons only (a species-split rank)", {e_vt}, ion1, true, true, {false, true, true, true}},
    {"ions, a vt 2 minority, electrons", {1.f, 2.f, e_vt}, ion1, true, true, {true, true, true, true}},
    {"a vt 1.5 minority and a vt 2 minority", {1.5f, 2.f}, ion1, true, true, {true, true, true, true}},
    {"ions and a vt 1.5 minority", {1.f, 1.5f}, ion1, true, true, {true, false, false, false}},
    {"a vt 2 minority alone", {2.f}, ion1, true, true, {false, true, true, true}},
    {"light ions (vt 5) and electrons", {5.f, e_vt}, {true, 5.f}, true, true, {false, true, true, true}},
    {"kinetic electrons, Boltzmann ions (lin_kbm_fast)", {e_vt}, no_ion, true, true, {false, true, true, true}},
    {"masses x 4096: ions and electrons", {renorm_i, renorm_e}, renorm_ion, true, true, {true, true, true, true}},
    {"masses x 4096: the electrons' rank of a species split", {renorm_e}, renorm_ion, true, true, {false, true, true, true}},
    {"masses x 4096: the ions' rank of a species split", {renorm_i}, renorm_ion, true, true, {true, false, false, false}},
    {"no kinetic ion: electrons at vt 0.951", {renorm_e}, no_ion, true, true, {true, false, false, false}},
    {"mixed, no kz hypercollisions", {1.f, e_vt}, ion1, true, false, {true, true, false, true}},
    {"mixed, Nz = 1 with kz hypercollisions", {1.f, e_vt}, ion1, false, true, {true, false, true, true}},
    {"mixed, no parallel term", {1.f, e_vt}, ion1, false, false, {false, false, false, true}},
    {"ions only, no parallel term", {1.f}, ion1, false, false, {false, false, false, true}},
  };
  for (const auto& c : cases) {
    const ParallelFlows f = parallel_flows(c.vt.data(), static_cast<int>(c.vt.size()), c.main_ion, c.streaming,
                                           c.hyper);
    check(f.kz_operator == c.want.kz_operator && f.base_streaming == c.want.base_streaming &&
          f.base_hyper_kz == c.want.base_hyper_kz && f.tail == c.want.tail,
          std::string("flows of ") + c.name + ": kz_operator " + std::to_string(f.kz_operator) + ", base_streaming " +
          std::to_string(f.base_streaming) + ", base_hyper_kz " + std::to_string(f.base_hyper_kz) + ", tail " +
          std::to_string(f.tail));
    // the tail flag against Linear_GK::rhs's dispatch, species by species: a species runs the tail exactly when it is
    // not on the k_z operator (kz_species = flows.kz_operator && kz_operator_species), and the grid view is built
    // (flows.tail) exactly when one species of the rank does
    bool any_tail = false;
    for (const float vt : c.vt) any_tail = any_tail || !(f.kz_operator && kz_operator_species(vt, c.main_ion));
    check(f.tail == any_tail, std::string("flows of ") + c.name + ": tail exactly when a species is off the k_z operator");
  }
}

// What each flow builds (GradParallelLinked's plans, linked_abs_dz_moments, linked_moment_counts): the k_z operator's
// forward plan exactly when a species takes it, over Nl (Nm + 2 ghost slabs) moments; abs_dz's batch of the moments
// m >= abs_dz_m_min exactly with flows.base_hyper_kz, empty otherwise. With only the base's path the plan map of the
// base (the oracle's plan counts of the linked class at 51baad82: 3 plans without callbacks, 10 with); with only the
// operator, round 4's (2 plans without callbacks; 8 with, round 4's 9 less abs_dz_forward's callback plan, which
// nothing runs without the base's path)
void check_flow_plans() {
  const struct { int nl, m_lo, nm, m_ghost, nm_glob; } layouts[] = {
    {1, 0, 24, 0, 24}, {4, 0, 8, 0, 8}, {3, 0, 8, 2, 16}, {3, 8, 8, 2, 16}, {2, 0, 1, 0, 1}, {2, 0, 2, 2, 8},
    {2, 0, 2, 0, 2}};
  for (const auto& y : layouts) {
    for (unsigned bits = 0; bits < 8; bits++) {
      const ParallelFlows f = {(bits & 1u) != 0, (bits & 2u) != 0, (bits & 4u) != 0, false};
      const std::string tag = "flows {" + std::to_string(f.kz_operator) + ", " + std::to_string(f.base_streaming) +
                              ", " + std::to_string(f.base_hyper_kz) + "} on nl " + std::to_string(y.nl) + ", m_lo " +
                              std::to_string(y.m_lo) + ", nm " + std::to_string(y.nm) + ", m_ghost " +
                              std::to_string(y.m_ghost) + ", nm_glob " + std::to_string(y.nm_glob) + ": ";
      const ChainMomentCounts n = linked_moment_counts(y.nl, y.m_lo, y.nm, y.m_ghost, y.nm_glob, f);
      const AbsDzMoments r = linked_abs_dz_moments(y.nl, y.m_lo, y.nm, f);
      const AbsDzMoments full = abs_dz_moment_range(y.nl, y.m_lo, y.nm);
      check(n.all == y.nl*y.nm, tag + "every moment");
      check(f.base_hyper_kz ? r.first == full.first && r.count == full.count : r.first == y.nl*y.nm && r.count == 0,
            tag + "abs_dz's moments m >= 3 exactly with the base's kz term, none (from the end) otherwise");
      check(n.abs_dz == r.count, tag + "abs_dz's batch is its moments");
      check(linked_abs_dz_chain_view(f) == f.base_hyper_kz,
            tag + "abs_dz's chain view exactly with the base's kz term");
      check(n.kz_operator == (f.kz_operator ? kz_operator_moments(y.nl, y.nm, y.m_ghost, y.nm_glob) : 0),
            tag + "the k_z operator's batch exactly with its flow");
      for (const bool cb : {false, true}) {
        const ChainFFTPlans p = cb ? chain_fft_plans(linked_callback_roles, n) : chain_fft_plans(nullptr, 0, n);
        check(p.has_plan(ChainFFT::kz_operator_forward) == f.kz_operator,
              tag + (cb ? "callbacks: " : "") + "a k_z operator plan exactly with its flow");
        check(p.has_plan(ChainFFT::abs_dz_forward) == (f.base_hyper_kz && full.count > 0) &&
              p.has_plan(ChainFFT::abs_dz_inverse) == (f.base_hyper_kz && full.count > 0),
              tag + (cb ? "callbacks: " : "") + "abs_dz's plans exactly with the base's kz term over a moment m >= 3");
      }
    }
  }
  const ParallelFlows base_only = {false, true, true, true};
  const ChainMomentCounts n = linked_moment_counts(1, 0, 24, 0, 24, base_only);
  check(chain_fft_plans(nullptr, 0, n).n_plans == expected_plans_linked_without_callbacks &&
        chain_fft_plans(linked_callback_roles, n).n_plans == expected_plans_linked_with_callbacks,
        "no species on the k_z operator: the base's plans (3 without callbacks, 10 with)");
  const ParallelFlows operator_only = {true, false, false, false};
  const ChainMomentCounts m = linked_moment_counts(1, 0, 24, 0, 24, operator_only);
  check(chain_fft_plans(nullptr, 0, m).n_plans == 2 && chain_fft_plans(linked_callback_roles, m).n_plans == 8,
        "only the k_z operator: 2 plans without callbacks, 8 with");

  // A species on the base's path with the kz term on a rank without a Hermite moment m >= abs_dz_m_min (a Hermite
  // split's rank of m = 0, 1; nhermite 2; nhermite 1), alone or beside a species on the operator: abs_dz's batch is
  // empty and has no plan, but hypercollisions_kz_linked's launch is not empty (a 16 x 16 x 8 grid's 6 x 11 modes on
  // the A100's 108 x 2048 resident threads) and its kernel loads the chain view's class pointer before its moment
  // loop, so the view is built, as at 51baad82
  const struct { int nl, m_lo, nm, m_ghost, nm_glob; } low[] = {{2, 0, 2, 2, 8}, {2, 0, 2, 0, 2}, {2, 0, 1, 0, 1}};
  for (const auto& y : low) {
    for (const ParallelFlows f : {ParallelFlows{false, true, true, true}, ParallelFlows{true, true, true, true}}) {
      const std::string tag = "a rank of nl " + std::to_string(y.nl) + ", m " + std::to_string(y.m_lo) + " to " +
                              std::to_string(y.m_lo + y.nm - 1) + " of " + std::to_string(y.nm_glob) +
                              (f.kz_operator ? ", both paths: " : ", the base's path: ");
      const AbsDzMoments r = linked_abs_dz_moments(y.nl, y.m_lo, y.nm, f);
      const ChainMomentCounts n = linked_moment_counts(y.nl, y.m_lo, y.nm, y.m_ghost, y.nm_glob, f);
      const ChainProducerLaunch launch = chain_producer_launch(6*11, 8, r.count,
        hypercollisions_kz_linked_moments_per_thread, 108*2048, 65535);
      check(r.count == 0 && r.first == y.nl*y.nm, tag + "abs_dz's range holds no moment and starts past the last");
      check(!chain_fft_plans(nullptr, 0, n).has_plan(ChainFFT::abs_dz_forward) &&
            !chain_fft_plans(linked_callback_roles, n).has_plan(ChainFFT::abs_dz_inverse), tag + "no abs_dz plan");
      check(launch.grid_x*launch.grid_y*launch.grid_z >= 1 && launch.block_x*launch.block_y*launch.block_z >= 1,
            tag + "the kz producer's launch over no moment is not empty");
      check(linked_abs_dz_chain_view(f), tag + "abs_dz's chain view is built");
    }
  }
  check(!linked_abs_dz_chain_view({true, false, false, false}) && !linked_abs_dz_chain_view({true, true, false, true}) &&
        !linked_abs_dz_chain_view({}), "no chain view without a species on the base's path with the kz term");
}

}  // namespace

int main() {
  // The batch rule of the header against the execution sites
  for (int i = 0; i < n_chain_ffts; i++) {
    const ChainFFT t = static_cast<ChainFFT>(i);
    check(chain_fft_moments(t) == moments_at_exec_site(t),
          "moments of transform " + std::to_string(i) + " as its execution site uses them");
    check(chain_fft_moment_count(t, counts_split) == moments_expected(t, counts_split),
          "moment count of transform " + std::to_string(i) + ": one, all, or abs_dz's");
  }

  // The local moments below abs_dz_m_min on a rank holding the global moments [m_lo, m_lo + nm)
  const int below[][4] = {  // m_min, m_lo, nm, expected
    {3, 0, 8, 3}, {3, 0, 3, 3}, {3, 0, 2, 2}, {3, 0, 1, 1}, {3, 2, 2, 1}, {3, 2, 4, 1}, {3, 3, 1, 0}, {3, 4, 4, 0}};
  for (const auto& b : below)
    check(hermite_moments_below(b[0], b[1], b[2]) == b[3],
          "hermite_moments_below(" + std::to_string(b[0]) + ", " + std::to_string(b[1]) + ", " + std::to_string(b[2]) +
          ") = " + std::to_string(b[3]));
  for (int nl = 1; nl <= 4; nl++)
    for (int m_lo = 0; m_lo <= 9; m_lo++)
      for (int nm = 1; nm <= 8; nm++) check_abs_dz_layout(nl, m_lo, nm);
  const AbsDzMoments split = abs_dz_moment_range(1, 0, 24);
  check(split.first + split.count == counts_split.all && split.count == counts_split.abs_dz,
        "counts_split is the layout Nl = 1, Nm = 24, m_lo = 0");

  for (int nl = 1; nl <= 4; nl++)
    for (int nm = 1; nm <= 8; nm++)
      for (const int m_ghost : {0, 1, 2})
        for (const int nm_glob : {1, 2, 8, 24})
          if (nm <= nm_glob && (m_ghost > 0 || nm == nm_glob)) check_kz_operator_layout(nl, nm, m_ghost, nm_glob);
  // the moments that hold H: every global moment, and m = 1 too when it is not one (its H_1 = -zt vt J A_par)
  const int h_moments[][2] = {{1, 2}, {2, 2}, {3, 3}, {8, 8}, {48, 48}};  // nm_glob, expected
  for (const auto& h : h_moments)
    check(kz_operator_h_moments(h[0]) == h[1], "kz_operator_h_moments(" + std::to_string(h[0]) + ") = " +
          std::to_string(h[1]));
  check(kz_operator_moments(3, 8, 2, 16) == counts_hermite_split.kz_operator &&
        abs_dz_moment_range(3, 0, 8).count == counts_hermite_split.abs_dz && 3*8 == counts_hermite_split.all,
        "counts_hermite_split is the layout Nl = 3, Nm = 8, m_lo = 0, m_ghost = 2");

  // The contract for every callback set: abs_dz over some, all and none of the moments; one moment in all (the one-
  // and all-moment batches coincide); abs_dz over one moment of many (it shares the single-moment batch); the k_z
  // operator over the moments with ghost slabs (a batch of its own), and with none (GradParallelNTFT)
  const ChainMomentCounts contract_counts[] = {counts_split, counts_all_abs_dz, counts_no_abs_dz, {1, 1, 1}, {24, 1, 24},
                                               counts_hermite_split, {24, 24, 0}};
  for (const ChainMomentCounts counts : contract_counts) {
    for (unsigned mask = 0; mask < (1u << n_chain_ffts); mask++) {
      std::vector<bool> callback(n_chain_ffts);
      for (int i = 0; i < n_chain_ffts; i++) callback[i] = (mask >> i) & 1u;
      check_contract(callback, counts, counts_tag(counts) + ", callback mask " + std::to_string(mask) + ": ");
    }
  }

  // The configurations GX builds: the header's role sets and their plan counts against the oracle
  const int n_linked = static_cast<int>(std::size(linked_callback_roles));
  const int n_ntft = static_cast<int>(std::size(ntft_callback_roles));
  check_role_set("linked_callback_roles", linked_callback_roles, n_linked, expected_linked_callback_roles);
  check_role_set("ntft_callback_roles", ntft_callback_roles, n_ntft, expected_ntft_callback_roles);
  check_configuration("linked, use_fft_callbacks = false", nullptr, 0, counts_split,
                      expected_plans_linked_without_callbacks);
  check_configuration("linked, use_fft_callbacks = true", linked_callback_roles, n_linked, counts_split,
                      expected_plans_linked_with_callbacks);
  check_configuration("linked, use_fft_callbacks = false, every moment m >= 3", nullptr, 0, counts_all_abs_dz,
                      expected_plans_linked_without_callbacks_all_abs_dz);
  check_configuration("linked, use_fft_callbacks = true, every moment m >= 3", linked_callback_roles, n_linked,
                      counts_all_abs_dz, expected_plans_linked_with_callbacks_all_abs_dz);
  check_configuration("linked, use_fft_callbacks = false, no moment m >= 3", nullptr, 0, counts_no_abs_dz,
                      expected_plans_linked_without_callbacks_no_abs_dz);
  check_configuration("linked, use_fft_callbacks = true, no moment m >= 3", linked_callback_roles, n_linked,
                      counts_no_abs_dz, expected_plans_linked_with_callbacks_no_abs_dz);
  check_configuration("linked, use_fft_callbacks = false, Hermite split", nullptr, 0, counts_hermite_split,
                      expected_plans_linked_without_callbacks_hermite_split);
  check_configuration("linked, use_fft_callbacks = true, Hermite split", linked_callback_roles, n_linked,
                      counts_hermite_split, expected_plans_linked_with_callbacks_hermite_split);
  check_configuration("NTFT", ntft_callback_roles, n_ntft, {24, 24, 0}, expected_plans_ntft);
  check_configuration("NTFT, one (l, m) moment", ntft_callback_roles, n_ntft, {1, 1, 0}, expected_plans_ntft_one_moment);
  for (const int nmoms : {24, 2, 1}) check_ntft_plan_order(nmoms);

  const ChainFFTPlans none = chain_fft_plans(nullptr, 0, counts_split);
  const auto plan_of = [](const ChainFFTPlans& p, ChainFFT t) { return p.plan_of[static_cast<int>(t)]; };
  check(plan_of(none, ChainFFT::zft_forward) == plan_of(none, ChainFFT::dz_inverse),
        "no callbacks: zft_forward and dz_inverse share the all-moment plan");
  check(plan_of(none, ChainFFT::zft_forward) != plan_of(none, ChainFFT::zft_forward_singlemom),
        "no callbacks: the all-moment and single-moment batches have different plans");
  check(plan_of(none, ChainFFT::abs_dz_forward) == plan_of(none, ChainFFT::abs_dz_inverse) &&
        plan_of(none, ChainFFT::abs_dz_forward) != plan_of(none, ChainFFT::zft_forward) &&
        none.moments[plan_of(none, ChainFFT::abs_dz_forward)] == counts_split.abs_dz,
        "no callbacks: abs_dz runs on a plan of its own over its moments");
  check(plan_of(none, ChainFFT::kz_operator_forward) == plan_of(none, ChainFFT::dz_inverse),
        "no callbacks, one rank: the k_z operator's forward transform runs on the all-moment plan");
  const ChainFFTPlans with_cb = chain_fft_plans(linked_callback_roles, counts_split);
  check(plan_of(with_cb, ChainFFT::kz_operator_forward) == plan_of(with_cb, ChainFFT::dz_inverse) &&
        plan_of(with_cb, ChainFFT::kz_operator_forward) != plan_of(with_cb, ChainFFT::dz_forward),
        "callbacks, one rank: the k_z operator's forward transform runs on the shared all-moment plan, without i kz");
  const ChainFFTPlans split_plans = chain_fft_plans(nullptr, 0, counts_hermite_split);
  check(split_plans.moments[plan_of(split_plans, ChainFFT::kz_operator_forward)] == counts_hermite_split.kz_operator &&
        plan_of(split_plans, ChainFFT::kz_operator_forward) != plan_of(split_plans, ChainFFT::dz_inverse),
        "Hermite split: the k_z operator's forward transform has a plan over Nl (Nm + 2) moments");
  const ChainFFTPlans ntft = chain_fft_plans(ntft_callback_roles, {24, 24, 0});
  check(plan_of(ntft, ChainFFT::abs_dz_inverse) == plan_of(ntft, ChainFFT::dz_inverse),
        "NTFT: abs_dz_inverse runs on dz_inverse's plan");
  check(!ntft.has_plan(ChainFFT::kz_operator_forward), "NTFT: no plan for the k_z operator");
  std::vector<ChainFFT> all;
  for (int i = 0; i < n_chain_ffts; i++) all.push_back(static_cast<ChainFFT>(i));
  check(chain_fft_plans(all.data(), n_chain_ffts, counts_split).n_plans == n_chain_ffts,
        "every transform with a callback: one plan per transform");

  check_parallel_flows();
  check_flow_plans();

  std::cout << (failures == 0 ? "PASS" : "FAIL") << ": " << checks - failures << "/" << checks << " checks\n";
  return failures == 0 ? 0 : 1;
}
