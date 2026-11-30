#pragma once
// Which code path of Linear_GK::rhs computes a species' parallel terms (the streaming term, the kz hypercollision term
// and the end damping of the linked boundary) with GradParallelLinked, and what each path needs built.
// Plain C++ (no CUDA types) so that the choice is testable without a GPU (unit_tests/src/test_chain_fft_plans.cpp).
#include "chain_fft_plans.h"

// The k_z operator (GradParallelLinked::parallel_terms) transforms each Hermite moment's H on its own and sums the
// Hermite coupling sqrt(m+1) H_{m+1} + sqrt(m) H_{m-1} after the transform; the base's path (streaming_rhs_linked and
// hypercollisions_kz_linked into the chains, dz_from_chains, abs_dz_transform, the dissipation tail of Linear_GK::rhs)
// sums it in real space and transforms the sum. Where the sum cancels (kappa_m, the rms of its parts over the rms of the sum, large), the
// operator's fp32 transform error relative to the term grows with kappa_m, and kappa_m grows with the species'
// thermal speed. Measured against FP64 on the gate decks' own states on the A100 (C1 step 3, IMPLEMENTATION.md
// "High-m accuracy" and "Per-species option"): kappa 0.9 to 4.2 at vt = 1 (ions: the operator within 2x the base's
// error on every Hermite moment), 2.5 to 20 at vt = 60.9 (kinetic electrons: 2.5 to 12.5 times the base's error on the
// moments m >= 4). In between, a hot light minority (lin_ke with hydrogen at 5% density, mass 0.5; A100 jobs 61105749,
// 61105954 and 61106456; C1 step 3 checks/r5/claim4/headroom_table.md), by its headroom under the rule "within 2x the
// base's error or under 2^-20", max(2 x base rms, 2^-20) / operator rms, smallest over the Hermite moments: 1.37 at
// vt = 1.5 (no moment under 1.25; worst error ratio above the floor 1.29, the ions beside it 1.39), inside the ions'
// own range (1.34 to 2.00 at vt = 1 over the gate decks' and the minority decks' states); 1.21 at vt = 2 (three
// moments under 1.25, worst ratio 1.59); 1.02 and 0.97 at vt = 2.5 on two states and 0.87 at vt = 3 (under 1: the rule
// fails). The loss grows smoothly with vt, and a species over the threshold loses only speed while one under it that
// the rule would not cover loses accuracy without a message, so the operator is taken only up to the thermal speed at
// which it is measured to be as accurate as for the ions, 1.5 (hydrogen in deuterium units and T = 2 T_ref are both
// vt = 1.41); a faster species keeps the base's path, bit for bit.
// The criterion has two clauses, and a species takes the operator only under both.
// (a) vt <= kz_operator_vt_max, vt = sqrt(T/m) in GX's reference units (Parameters::init_species). It stands for
//     k_par vt / omega when the reference species sets the time scale of the modes of interest (omega L_ref / vt_ref
//     of order one, GX's usual normalisation).
// (b) With a kinetic ion species, vt <= kz_operator_vt_max x the thermal speed of the main ion (Parameters::main_ion,
//     the first ion species of the input, which GX also takes for e-i collisions). The input chooses the reference
//     species: with every mass multiplied by 4096, lin_ke's electrons have vt 0.951 and the cancellation they had at
//     vt 60.9, and (a) alone would give them the operator. (b) assumes that the main ion sets the time scale of the
//     modes. It can only move a species to the base's path.
// Not covered: a run without a kinetic ion (only (a) applies) normalised so that its only kinetic species has
// vt <= kz_operator_vt_max, on a box far from that species' own scale. An input that lists an impurity before the main
// ion makes the impurity the main ion and sends the ions faster than 1.5 x it to the base's path, which costs speed
// and nothing else. Not measured: any deck family other than the one linear one (lin_ke) the minority was calibrated
// on.
constexpr float kz_operator_vt_max = 1.5f;

// The main ion as the criterion reads it: whether an ion species is kinetic (Parameters::main_ion >= 0) and, then,
// its thermal speed. Taken from the input's species list (Parameters::species_h), so every rank has the same values
// whichever species it holds.
struct MainIon {
  bool kinetic;
  float vt;
};

// The criterion: a species of thermal speed vt takes the k_z operator (true) or the base's path (false).
inline bool kz_operator_species(float vt, MainIon main_ion)
{
  return vt <= kz_operator_vt_max && (!main_ion.kinetic || vt <= kz_operator_vt_max*main_ion.vt);
}

// What the species held by a rank need built with GradParallelLinked; each part only when one of them takes the path
// that runs it.
struct ParallelFlows {
  bool kz_operator;    // a species takes the k_z operator, and rhs has a parallel term (Nz > 1 or the kz term): its
                       // ghost slabs, forward plan and launches (GradParallelLinked), a closure's flags (Linear_GK)
  bool base_streaming; // a species takes the base's path with Nz > 1: streaming_rhs_linked's launch (Linear_GK)
  bool base_hyper_kz;  // a species takes the base's path with the kz hypercollision term: hypercollisions_kz_linked's
                       // launch (Linear_GK) and abs_dz's batch of the moments m >= abs_dz_m_min (GradParallelLinked)
  bool tail;           // a species is not on the k_z operator, so Linear_GK::rhs ends its terms with the dissipation
                       // tail on GradParallelLinked's chain grid (ChainGrid, grad_parallel.h): its construction
};

// The flows of a rank holding n_species species of thermal speeds vt[0, n_species) in a run whose main ion is
// main_ion; streaming: Nz > 1; hyper_kz: the kz hypercollision term is on. Without a parallel term (neither) no
// species runs the k_z operator, so every species takes the tail. KREHM's and K10's GradParallelLinked run neither
// path nor the tail and take ParallelFlows{}.
inline ParallelFlows parallel_flows(const float* vt, int n_species, MainIon main_ion, bool streaming, bool hyper_kz)
{
  bool kz_operator = false, base = false;
  for (int s = 0; s < n_species; s++) {
    if (kz_operator_species(vt[s], main_ion)) kz_operator = true;
    else base = true;
  }
  const bool parallel_term = streaming || hyper_kz;
  return {kz_operator && parallel_term, base && streaming, base && hyper_kz,
          base || (n_species > 0 && !parallel_term)};
}

// The moments of abs_dz's MomentsG overload in GradParallelLinked on a rank holding the global Hermite moments
// [m_lo, m_lo + nm) of nl Laguerre moments each: those m >= abs_dz_m_min (abs_dz_moment_range) with
// flows.base_hyper_kz, its one caller; none otherwise (count 0, first past the last moment: abs_dz then does nothing).
inline AbsDzMoments linked_abs_dz_moments(int nl, int m_lo, int nm, ParallelFlows flows)
{
  return flows.base_hyper_kz ? abs_dz_moment_range(nl, m_lo, nm) : AbsDzMoments{nl*nm, 0};
}

// Whether GradParallelLinked builds abs_dz's chain view (the class pointers G_linked_abs_dz and their device copy,
// which abs_dz_chains hands to hypercollisions_kz_linked): with flows.base_hyper_kz, whatever the rank's moments.
// Linear_GK::rhs launches that kernel for every species on the base's path with the kz term, its launch is not empty
// for a range of no moment (chain_producer_launch) and the kernel loads its class pointer before its moment loop; on a
// rank holding only moments m < abs_dz_m_min (a Hermite split's rank of m = 0, 1; nhermite < 3) it then writes
// nothing, as at 51baad82, which always built the view.
inline bool linked_abs_dz_chain_view(ParallelFlows flows) { return flows.base_hyper_kz; }

// The (l, m) moment counts of GradParallelLinked's transforms on a rank holding the global Hermite moments
// [m_lo, m_lo + nm) of nl Laguerre moments each (m_ghost, nm_glob as Grids sets them), for its flows: every moment,
// abs_dz's batch only with flows.base_hyper_kz and the k_z operator's forward batch only with flows.kz_operator (a
// count of 0 builds no plan, chain_fft_plans).
inline ChainMomentCounts linked_moment_counts(int nl, int m_lo, int nm, int m_ghost, int nm_glob, ParallelFlows flows)
{
  return {nl*nm, linked_abs_dz_moments(nl, m_lo, nm, flows).count,
          flows.kz_operator ? kz_operator_moments(nl, nm, m_ghost, nm_glob) : 0};
}
