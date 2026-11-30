#pragma once
// The Hermite planes that the diagnostics' summands (device_funcs.cu: heat_flux_summand, turbulent_heating_summand and
// the other flux and moment summands) read on the rank holding m = 0 (m_lo == 0): the global moments m = 0 .. 3.
// That rank holds m < nm_local + m_ghost (its owned block and the ghost planes above it). A moment m >= nm_glob is zero
// by the Hermite truncation and is read as zero (FS-56: nhermite = 1 has no m = 1). A moment nm_glob > m >= nm_local +
// m_ghost exists but lies on another rank; only the heat flux's m = 3 term can need one (one owned moment per rank,
// FS-55). That term is -vts conj(i ky A_par) Jflr sqrt(3/2) g_3 (heat_flux_summand, heat_flux_Apar_summand), so its
// coefficient is zero wherever A_par or ky is zero, and setup refuses the runs where it can be nonzero
// (flux_moment_missing). Plain C++ with host-device predicates for the CPU test (unit_tests/src/test_guards_host.cpp).

#if defined(__CUDACC__) || defined(__HIPCC__)
#define GX_HERMITE_PLANES_HD __host__ __device__
#else
#define GX_HERMITE_PLANES_HD
#endif

// The highest Hermite moment the diagnostics read on the rank holding m = 0 (the heat flux's m = 3)
constexpr int kDiagnosticHermiteReach = 3;

// Whether global Hermite plane m >= 0 is read from G on the rank holding m = 0: it exists and that rank holds it
GX_HERMITE_PLANES_HD constexpr bool hermite_plane_held_m0(int m, int nm_glob, int nm_local, int m_ghost)
{
  return m < nm_glob && m < nm_local + m_ghost;
}

// Whether Solver_GK::fieldSolve writes A_par (ampere_apar): the fields are solved (no_fields = false), fapar > 0, and
// Ampere's law closes over the kinetic species, which it does with every species kinetic or with Boltzmann ions; with
// Boltzmann electrons fieldSolve never writes A_par, which keeps the Fields constructor's zero (fields.cu).
constexpr bool field_solve_writes_apar(bool no_fields, bool fapar_on, bool all_kinetic, bool boltzmann_ions)
{
  return !no_fields && fapar_on && (all_kinetic || boltzmann_ions);
}

// Whether a gyrokinetic run's A_par can be nonzero: fieldSolve writes it and beta != 0. ampere_apar writes fapar jpar
// / (kperp2 bmag^2 + beta/2 sum_s ...), and jpar carries each species' jparfac = nz vt beta/2
// (Parameters::init_species), so at beta = 0 it writes exactly zero wherever kperp2 > 0 (every unmasked mode); a
// negative beta with an explicit fapar > 0 is solved as a positive one is.
constexpr bool apar_can_be_nonzero(bool writes_apar, double beta)
{
  return writes_apar && beta != 0.0;
}

// Whether the heat flux's A_par term can be nonzero: A_par can be nonzero and the grid has a ky > 0 mode. The term's
// coefficient carries i ky A_par (heat_flux_summand; heat_flux_Apar_summand skips ky = 0), and ky = 0 exactly
// (kInit), so a grid with only ky = 0 (naky = 1, ny = 1) has a zero coefficient on every mode.
constexpr bool heat_flux_apar_term_nonzero(bool apar_nonzero, int naky)
{
  return apar_nonzero && naky > 1;
}

// Whether the flux diagnostics (fluxes = true) of a run whose heat-flux A_par term can be nonzero need a moment that the
// rank holding m = 0 does not hold: that term reads m = 3, which exists for nm_glob > 3
constexpr bool flux_moment_missing(bool write_fluxes, bool apar_nonzero, int nm_glob, int nm_local, int m_ghost)
{
  return write_fluxes && apar_nonzero && kDiagnosticHermiteReach < nm_glob &&
         !hermite_plane_held_m0(kDiagnosticHermiteReach, nm_glob, nm_local, m_ghost);
}

// The most ranks in m (nprocs/nspecies) that split nm_glob moments with the rank holding m = 0 holding m = 3: a
// divisor of nm_glob (Grids asserts it) that leaves at least two owned moments per rank, which with the two ghost
// planes of a split hold m = 0 .. 3; 1 (no split in m) when nm_glob has no such divisor above 1
constexpr int hermite_ranks_holding_reach(int nm_glob)
{
  for (int r = nm_glob / 2; r > 1; --r) {
    if (nm_glob % r == 0) return r;
  }
  return 1;
}
