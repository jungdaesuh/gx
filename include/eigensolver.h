#pragma once

#include <cstdint>
#include <vector>

#include "eigensolver_core.h"
#include "fields.h"
#include "geometry.h"
#include "grids.h"
#include "linear.h"
#include "moments.h"
#include "parameters.h"
#include "solver.h"

// Per-ky summary produced by LinearEigensolver::solve for diagnostics and stdout reporting.
struct EigenModeSummary {
  int iky = 0;
  float ky = 0.0f;
  bool active = false;
  gx_eig::EigenModeStatus status = gx_eig::EigenModeStatus::INACTIVE;
  bool converged = false;         // Strictly true iff finite nonzero candidate meets direct residual <= tol
  bool roundoff_limited = false;  // True iff propagator converged at FP32 operator floor without meeting direct tol
  bool prop_converged = false;    // True iff propagator Ritz residual converged (<= tol) or direct converged
  bool failed = false;            // True iff numerical/validation/Schur failure aborted this ky mode
  double omega = 0.0;             // -Im(lambda) (GX real frequency convention, units of v_ref / L_ref)
  double gamma = 0.0;             //  Re(lambda) (GX growth rate convention, units of v_ref / L_ref)
  double abs_residual = 0.0;      // ||L g - lambda g||_2 / ||g||_2 (dimensional: operator/frequency units)
  double rel_residual = 0.0;      // ||L g - lambda g||_2 / (||L g||_2 + |lambda| ||g||_2) (dimensionless in [0, 1])
  double ritz_residual = 0.0;     // ||Phi_tau g - mu g||_2 / |mu| (dimensionless propagator residual)
  std::int64_t rhs_evals = 0;     // Total linear RHS evaluations performed when this mode finished
  int restarts = 0;
  int eval_dim = 0;               // Krylov subspace dimension d at the winning direct evaluation
  int eval_candidates = 0;        // Number of generated Schur Ritz candidates examined at the winning check
};

struct EigensolverReport {
  std::vector<EigenModeSummary> modes;
  double dt_op = 0.0;            // Reference RK4 dt used inside linear_->rhs and propagator substeps
  double tau = 0.0;              // Actual exponential propagation window tau = n_sub * dt_op
  int n_sub = 0;                 // RK4 substeps per Arnoldi matvec
  int krylov_dim = 0;
  int keep_dim = 0;
  std::int64_t total_matvecs = 0;
  std::int64_t total_rk4_steps = 0;
  std::int64_t total_rhs_evals = 0;
  int total_restarts = 0;
  int active_modes = 0;
  int converged_modes = 0;
  int roundoff_limited_modes = 0;
  int max_restarts_modes = 0;
  int failed_modes = 0;
  bool empty_active_set = false;
  bool all_converged = false;    // True iff active_modes > 0 && converged_modes == active_modes && failed_modes == 0
};

// Direct matrix-free batched per-ky Krylov-Schur linear eigensolver for GX.
// Operates on the discrete RK4 exponential propagator Phi_tau(g) = (P_4(dt_op * L))^{n_sub} g.
// Spectral selection contract:
//   - Krylov-Schur restarts retain the largest-|P_4| invariant subspace. Note that |P_4(dt_op * lambda)|
//     is not globally monotone in Re(lambda) even for small or zero imaginary frequency (e.g., for purely
//     real damped modes at dt_op = 1, |P_4(-2.7)| = 0.8788 > |P_4(-0.5)| = 0.6068) or for high-frequency
//     modes where |dt_op * Im(lambda)| ~ O(1).
//   - Candidate selection evaluates direct physical Rayleigh quotients Re(<g, L g> / <g, g>) across
//     ALL d Schur Ritz vectors in the active Krylov basis (identical policy on host and GPU) and
//     selects the well-approximated in-subspace candidate with largest physical Re(lambda).
//   - Output eigenpairs are certified in-subspace candidates (global dominance over modes outside
//     the active/restarted Krylov subspace is unverified without independent targeting or dt refinement).
//   - CONVERGED is strictly reserved for finite, nonzero candidates whose certified upper bound
//     (measured residual + provable DF/FTZ uncertainty
//      sqrt(N_slice) * 1e-12 * max(max|Lg|, |lam|*max|g|) + sqrt(2*N_slice) * FLT_MIN * (1 + |lam|)
//     normalized by ||g||_2 or (||Lg||_2 + |lam|*||g||_2)) satisfies <= tol. This covers both
//     double-float rounding and FTZ flushing of any finite normal or subnormal binary32 input.
//     Candidates whose raw residual falls below tol while the certification bound exceeds tol are
//     classified ROUNDOFF_LIMITED rather than CONVERGED.
class LinearEigensolver {
 public:
  LinearEigensolver(Linear* linear, Solver* solver, Parameters* pars, Grids* grids, Geometry* geo = nullptr);
  ~LinearEigensolver();

  LinearEigensolver(const LinearEigensolver&) = delete;
  LinearEigensolver& operator=(const LinearEigensolver&) = delete;

  // Solves for the largest-Re(lambda) in-subspace eigenpair candidate on every active ky mode,
  // overwrites G with unit-normalized finite candidates (inactive/failed ky zeroed), updates fields
  // via solver_->fieldSolve, and returns per-ky eigenvalues, statuses, residuals, and evaluation counts.
  EigensolverReport solve(MomentsG** G, Fields* fields);

  // Evaluates the GPU double-float Rayleigh quotient and direct operator residual ||Lg - lam*g||
  // on a single stored FP32 vector pair (g_d, Lg_d) using the production eig_kernels path.
  static gx_eig::RayleighValidation evaluate_rayleigh_gpu(const cuComplex* g_d, const cuComplex* Lg_d,
                                                          std::size_t n_elems);

 private:
  Linear* linear_ = nullptr;
  Solver* solver_ = nullptr;
  Parameters* pars_ = nullptr;
  Grids* grids_ = nullptr;
  Geometry* geo_ = nullptr;
};
