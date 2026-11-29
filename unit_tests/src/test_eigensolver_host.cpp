// Host-only ASan+UBSan unit test for include/eigensolver_core.h:
//   1. Exact 3x3 uniform electrostatic slab benchmark (oscillatory + unstable regimes)
//      checked against the analytic characteristic cubic and dense Schur factorization.
//   2. Stiff non-normal 40x40 operator (|Im(lambda)| = 200 >> Re(lambda_1) = 0.25) with
//      forced Krylov-Schur restarts.
//   3. Seeded-defect negative check confirming residual detects perturbed eigenpairs.

#include "eigensolver_core.h"

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace {

using gx_eig::c64;
using gx_eig::ComplexMatrix;

int g_failures = 0;

void check_true(bool cond, const char* msg) {
  if (!cond) {
    std::fprintf(stderr, "FAIL: %s\n", msg);
    ++g_failures;
  }
}

void check_near(double got, double expected, double tol, const char* msg) {
  const double err = std::abs(got - expected);
  if (!(err <= tol)) {
    std::fprintf(stderr, "FAIL: %s (got %.12e, expected %.12e, err %.3e > tol %.3e)\n", msg, got, expected, err, tol);
    ++g_failures;
  }
}

// Evaluates analytic characteristic cubic of uniform_es_slab_3x3(alpha, D, nu):
//   det(lambda I - A) = lambda^3 + alpha^2 * (3 + 1/D) * lambda + i * sqrt(2) * alpha^2 * nu.
c64 slab_char_poly(c64 lam, double alpha, double D, double nu) {
  const double p = alpha * alpha * (3.0 + 1.0 / D);
  const c64 q(0.0, std::sqrt(2.0) * alpha * alpha * nu);
  return lam * lam * lam + p * lam + q;
}

double matrix_frobenius_norm(const ComplexMatrix& M) {
  double s = 0.0;
  for (const c64& v : M.data) s += std::norm(v);
  return std::sqrt(s);
}

ComplexMatrix matmul(const ComplexMatrix& A, const ComplexMatrix& B) {
  ComplexMatrix C(A.rows, B.cols, c64(0.0, 0.0));
  for (int j = 0; j < B.cols; ++j) {
    for (int k = 0; k < A.cols; ++k) {
      const c64 bkj = B(k, j);
      for (int i = 0; i < A.rows; ++i) C(i, j) += A(i, k) * bkj;
    }
  }
  return C;
}

ComplexMatrix conjugate_transpose(const ComplexMatrix& A) {
  ComplexMatrix AH(A.cols, A.rows, c64(0.0, 0.0));
  for (int j = 0; j < A.cols; ++j)
    for (int i = 0; i < A.rows; ++i) AH(j, i) = std::conj(A(i, j));
  return AH;
}

void verify_schur_identity(const ComplexMatrix& A0, const ComplexMatrix& T, const ComplexMatrix& Z, const char* tag) {
  const int n = A0.rows;
  // Unitarity: ||Z^H Z - I||_F
  ComplexMatrix ZH = conjugate_transpose(Z);
  ComplexMatrix ZHZ = matmul(ZH, Z);
  for (int i = 0; i < n; ++i) ZHZ(i, i) -= c64(1.0, 0.0);
  check_near(matrix_frobenius_norm(ZHZ), 0.0, 1e-12, tag);

  // Similarity: ||Z T Z^H - A0||_F / ||A0||_F
  ComplexMatrix ZT = matmul(Z, T);
  ComplexMatrix rec = matmul(ZT, ZH);
  for (std::size_t i = 0; i < rec.data.size(); ++i) rec.data[i] -= A0.data[i];
  const double rel = matrix_frobenius_norm(rec) / std::max(1.0, matrix_frobenius_norm(A0));
  check_near(rel, 0.0, 1e-12, tag);

  // Strict upper triangularity of T.
  double sub_norm = 0.0;
  for (int j = 0; j < n; ++j)
    for (int i = j + 1; i < n; ++i) sub_norm += std::norm(T(i, j));
  check_near(std::sqrt(sub_norm), 0.0, 1e-13, tag);
}

void test_slab_3x3_benchmark() {
  struct Case {
    const char* name;
    double alpha;
    double D;
    double nu;
    bool expect_unstable;
  };
  const Case cases[] = {
      {"unstable_moderate", 1.0, 1.0, 5.0, true},
      {"unstable_stiff_alpha", 4.0, 0.5, 20.0, true},
      {"unstable_small_D", 0.7, 0.25, 6.0, true},
      {"oscillatory_marginal", 1.0, 1.0, 2.0, false},
  };

  for (const Case& tc : cases) {
    const ComplexMatrix A = gx_eig::uniform_es_slab_3x3(tc.alpha, tc.D, tc.nu);
    ComplexMatrix T = A;
    ComplexMatrix Z;
    check_true(gx_eig::complex_schur(T, Z), tc.name);
    verify_schur_identity(A, T, Z, tc.name);

    // Every Schur diagonal must satisfy the exact analytic characteristic cubic.
    std::vector<c64> dense_eigs(3);
    for (int i = 0; i < 3; ++i) {
      dense_eigs[i] = T(i, i);
      const double poly_err = std::abs(slab_char_poly(dense_eigs[i], tc.alpha, tc.D, tc.nu));
      check_near(poly_err, 0.0, 1e-11, tc.name);
    }
    std::sort(dense_eigs.begin(), dense_eigs.end(), [](c64 a, c64 b) {
      if (std::abs(a.real() - b.real()) > 1e-12) return a.real() > b.real();
      return a.imag() > b.imag();
    });
    if (tc.expect_unstable) {
      check_true(dense_eigs[0].real() > 0.1, "expected genuinely unstable slab mode");
    }

    // Run Krylov-Schur with RK4 exponential propagator for all 3 eigenpairs.
    auto apply_A = [&A](const std::vector<c64>& x, std::vector<c64>& y) {
      y.assign(3, c64(0.0, 0.0));
      for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) y[i] += A(i, j) * x[j];
    };
    gx_eig::HostKrylovOptions opts;
    opts.nev = 3;
    opts.krylov_dim = 3;
    opts.max_restarts = 5;
    opts.tol = 1e-11;
    opts.tau = 0.05;
    opts.n_sub = 8;

    const std::vector<c64> v0 = {c64(1.0, 0.3), c64(-0.4, 0.7), c64(0.5, -0.2)};
    const gx_eig::HostKrylovResult kr = gx_eig::krylov_schur_rk4_host(3, apply_A, v0, opts);
    check_true(kr.all_converged, tc.name);
    check_true(kr.pairs.size() == 3, tc.name);

    std::vector<c64> kr_eigs;
    for (const auto& p : kr.pairs) {
      kr_eigs.push_back(p.lambda);
      check_near(p.abs_residual, 0.0, 1e-11, tc.name);
      check_near(p.rel_residual, 0.0, 1e-11, tc.name);
      check_near(p.gamma, p.lambda.real(), 1e-15, tc.name);
      check_near(p.omega, -p.lambda.imag(), 1e-15, tc.name);
    }
    std::sort(kr_eigs.begin(), kr_eigs.end(), [](c64 a, c64 b) {
      if (std::abs(a.real() - b.real()) > 1e-12) return a.real() > b.real();
      return a.imag() > b.imag();
    });
    for (int i = 0; i < 3; ++i) {
      check_near(std::abs(kr_eigs[i] - dense_eigs[i]), 0.0, 1e-10, tc.name);
    }

    // Also test nev = 1 directly extracts the rightmost (most unstable) eigenvalue for unstable cases.
    if (tc.expect_unstable) {
      opts.nev = 1;
      const gx_eig::HostKrylovResult kr1 = gx_eig::krylov_schur_rk4_host(3, apply_A, v0, opts);
      check_true(kr1.all_converged, tc.name);
      check_near(std::abs(kr1.pairs[0].lambda - dense_eigs[0]), 0.0, 1e-10, tc.name);
    }
  }
}

void test_stiff_nonnormal_restarted_krylov_schur() {
  // Construct 40x40 non-normal matrix L = S * diag(eigs) * S^{-1} where |Im(lambda_bulk)| = 200 >> gamma_1 = 0.25.
  const int n = 40;
  std::vector<c64> eigs(n);
  eigs[0] = c64(0.25, -0.40);   // Dominant unstable mode (GX: gamma=+0.25, omega=+0.40)
  eigs[1] = c64(0.08, -0.22);   // Subdominant unstable mode
  eigs[2] = c64(-0.02, 0.65);   // Weakly damped drift mode
  for (int k = 3; k < n; ++k) {
    const double sign = (k % 2 == 0) ? 1.0 : -1.0;
    const double freq = 5.0 + 195.0 * static_cast<double>(k - 2) / static_cast<double>(n - 3);
    const double damp = -0.05 - 0.03 * static_cast<double>(k - 2);
    eigs[k] = c64(damp, sign * freq);
  }

  // Upper-triangular shear S = I + 0.35 * shift_up (exact inverse by Neumann series) makes L non-normal.
  ComplexMatrix S = ComplexMatrix::identity(n);
  for (int i = 0; i < n - 1; ++i) S(i, i + 1) = c64(0.35, -0.15);
  // Exact inverse of bidiagonal (I + U): S^{-1}_{i, j} = (-u)^{j-i} for j >= i.
  ComplexMatrix Sinv = ComplexMatrix::identity(n);
  const c64 u(0.35, -0.15);
  for (int i = 0; i < n; ++i) {
    c64 pow_mu(1.0, 0.0);
    for (int j = i + 1; j < n; ++j) {
      pow_mu *= -u;
      Sinv(i, j) = pow_mu;
    }
  }

  ComplexMatrix D(n, n, c64(0.0, 0.0));
  for (int i = 0; i < n; ++i) D(i, i) = eigs[i];
  const ComplexMatrix L = matmul(matmul(S, D), Sinv);

  auto apply_L = [&L, n](const std::vector<c64>& x, std::vector<c64>& y) {
    y.assign(n, c64(0.0, 0.0));
    for (int j = 0; j < n; ++j) {
      const c64 xj = x[j];
      for (int i = 0; i < n; ++i) y[i] += L(i, j) * xj;
    }
  };

  std::vector<c64> v0(n);
  for (int i = 0; i < n; ++i) {
    v0[i] = c64(std::cos(0.7 * i + 0.3), std::sin(1.1 * i - 0.5));
  }

  gx_eig::HostKrylovOptions opts;
  opts.nev = 2;
  opts.krylov_dim = 10;   // Force Krylov-Schur restarts (10 << 40)!
  opts.keep_dim = 5;
  opts.max_restarts = 40;
  opts.tol = 1e-10;
  // Max |lambda| ~ 200 => RK4 stability requires dt_sub <= 2.8/200 = 0.014; choose dt_sub = 0.008, n_sub = 50 => tau = 0.4.
  opts.tau = 0.4;
  opts.n_sub = 50;

  const gx_eig::HostKrylovResult kr = gx_eig::krylov_schur_rk4_host(n, apply_L, v0, opts);
  check_true(kr.all_converged, "stiff_40x40 all_converged");
  check_true(kr.restarts >= 1, "stiff_40x40 exercised Krylov-Schur restarts");
  check_near(kr.pairs[0].gamma, 0.25, 1e-10, "stiff_40x40 dominant gamma");
  check_near(kr.pairs[0].omega, 0.40, 1e-10, "stiff_40x40 dominant omega");
  check_near(kr.pairs[0].rel_residual, 0.0, 1e-10, "stiff_40x40 dominant rel_residual");
  check_near(kr.pairs[1].gamma, 0.08, 1e-10, "stiff_40x40 subdominant gamma");
  check_near(kr.pairs[1].omega, 0.22, 1e-10, "stiff_40x40 subdominant omega");

  // Seeded-defect negative check: perturb eigenvector and confirm direct residual detects it loudly.
  std::vector<c64> bad_g = kr.pairs[0].vector;
  bad_g[n - 1] += c64(0.1, -0.05);
  std::vector<c64> Lbad;
  apply_L(bad_g, Lbad);
  double diff2 = 0.0, g2 = 0.0;
  for (int i = 0; i < n; ++i) {
    diff2 += std::norm(Lbad[i] - kr.pairs[0].lambda * bad_g[i]);
    g2 += std::norm(bad_g[i]);
  }
  const double bad_res = std::sqrt(diff2 / g2);
  check_true(bad_res > 1.0, "seeded eigenvector perturbation must produce large residual");
}

void test_schur_reorder_invariance() {
  // Verify unitary Givens swaps preserve Z T Z^H and sort both by |mu| and by Re(mu).
  const int n = 8;
  ComplexMatrix A(n, n, c64(0.0, 0.0));
  for (int i = 0; i < n; ++i) {
    for (int j = 0; j < n; ++j) {
      A(i, j) = c64(std::sin(0.9 * (i + 1) + 1.3 * (j + 1)), std::cos(0.6 * (i + 1) - 0.7 * (j + 1)));
    }
  }
  ComplexMatrix T = A, Z;
  check_true(gx_eig::complex_schur(T, Z), "schur_8x8");
  verify_schur_identity(A, T, Z, "schur_8x8_raw");

  gx_eig::reorder_schur(T, Z, 4, true);
  verify_schur_identity(A, T, Z, "schur_8x8_abs");
  for (int i = 0; i < 3; ++i) {
    check_true(std::abs(T(i, i)) >= std::abs(T(i + 1, i + 1)) - 1e-12, "abs order monotone");
  }
  for (int i = 4; i < n; ++i) {
    check_true(std::abs(T(3, 3)) >= std::abs(T(i, i)) - 1e-12, "abs top-k dominates tail");
  }

  gx_eig::reorder_schur(T, Z, 3, false);
  verify_schur_identity(A, T, Z, "schur_8x8_real");
  for (int i = 0; i < 2; ++i) {
    check_true(T(i, i).real() >= T(i + 1, i + 1).real() - 1e-12, "real order monotone");
  }
  for (int i = 3; i < n; ++i) {
    check_true(T(2, 2).real() >= T(i, i).real() - 1e-12, "real top-k dominates tail");
  }
}

void test_rk4_damped_high_freq_dominant_selection() {
  // 2-mode RK4-damped high-frequency leader counterexample:
  //   lambda_1 = 0.25 - 200i, lambda_2 = 0.08 - 0.22i, dt = 0.01 (n_sub = 1).
  //   |P_4(dt * lambda_1)| = 0.747973 < |P_4(dt * lambda_2)| = 1.000800,
  //   so naive |mu| ranking picks lambda_2. Physical Rayleigh ranking across the Krylov
  //   subspace must select lambda_1 (gamma = 0.25, omega = 200.0).
  const c64 lam1(0.25, -200.0);
  const c64 lam2(0.08, -0.22);
  const double dt = 0.01;
  auto p4 = [](c64 z) { return c64(1.0, 0.0) + z + 0.5 * z * z + (z * z * z) / 6.0 + (z * z * z * z) / 24.0; };
  check_true(std::abs(p4(dt * lam1)) < std::abs(p4(dt * lam2)), "counterexample precondition: |P4(dt*lam1)| < |P4(dt*lam2)|");

  auto apply_L = [lam1, lam2](const std::vector<c64>& x, std::vector<c64>& y) {
    y.resize(2);
    y[0] = lam1 * x[0];
    y[1] = lam2 * x[1];
  };
  gx_eig::HostKrylovOptions opts;
  opts.nev = 1;
  opts.krylov_dim = 2;
  opts.max_restarts = 3;
  opts.tol = 1e-11;
  opts.tau = dt;
  opts.n_sub = 1;
  const std::vector<c64> v0 = {c64(1.0, 0.0), c64(1.0, 0.0)};
  const gx_eig::HostKrylovResult kr = gx_eig::krylov_schur_rk4_host(2, apply_L, v0, opts);
  check_true(!kr.failed, "rk4_damped_2x2 not failed");
  check_true(kr.all_converged, "rk4_damped_2x2 converged");
  check_true(kr.pairs.size() == 1, "rk4_damped_2x2 returned 1 pair");
  check_near(kr.pairs[0].gamma, 0.25, 1e-10, "rk4_damped_2x2 selected highest physical gamma");
  check_near(kr.pairs[0].omega, 200.0, 1e-10, "rk4_damped_2x2 selected matching omega");
  check_near(kr.pairs[0].rel_residual, 0.0, 1e-11, "rk4_damped_2x2 direct residual");

  // 9-mode RK4-damped high-frequency leader counterexample:
  //   lambda_0 = 0.25 - 200i, lambda_{j+1} = (0.080 - 0.001*j) - 0.22i for j = 0..7, dt = 0.01 (n_sub = 1).
  //   In the complete 9D basis, all 8 slower modes have larger |P_4(dt*lam)| than lambda_0,
  //   so any top-4 cutoff fails; evaluating all 9 Ritz vectors must select 0.25 - 200i.
  std::vector<c64> eigs9(9);
  eigs9[0] = c64(0.25, -200.0);
  for (int j = 0; j < 8; ++j) {
    eigs9[1 + j] = c64(0.080 - 0.001 * static_cast<double>(j), -0.22);
    check_true(std::abs(p4(dt * eigs9[0])) < std::abs(p4(dt * eigs9[1 + j])),
               "9-mode counterexample precondition: |P4(dt*lam0)| < |P4(dt*lam_j)|");
  }
  auto apply_L9 = [&eigs9](const std::vector<c64>& x, std::vector<c64>& y) {
    y.resize(9);
    for (int i = 0; i < 9; ++i) y[i] = eigs9[i] * x[i];
  };
  gx_eig::HostKrylovOptions opts9;
  opts9.nev = 1;
  opts9.krylov_dim = 9;
  opts9.max_restarts = 3;
  opts9.tol = 1e-11;
  opts9.tau = dt;
  opts9.n_sub = 1;
  const std::vector<c64> v0_9(9, c64(1.0, 0.0));
  const gx_eig::HostKrylovResult kr9 = gx_eig::krylov_schur_rk4_host(9, apply_L9, v0_9, opts9);
  check_true(!kr9.failed, "rk4_damped_9x9 not failed");
  check_true(kr9.all_converged, "rk4_damped_9x9 converged");
  check_true(kr9.pairs.size() == 1, "rk4_damped_9x9 returned 1 pair");
  check_near(kr9.pairs[0].gamma, 0.25, 1e-10, "rk4_damped_9x9 selected highest physical gamma");
  check_near(kr9.pairs[0].omega, 200.0, 1e-10, "rk4_damped_9x9 selected matching omega");
  check_near(kr9.pairs[0].rel_residual, 0.0, 1e-11, "rk4_damped_9x9 direct residual");
}

void test_eval_counter_int64_boundary() {
  // int64 evaluation-count boundary: dt = 1/1024, tau = 524288 => n_sub = 2^29 = 536870912.
  // 4 * n_sub = 2^31 = 2147483648 exceeds signed 32-bit INT_MAX and must accumulate cleanly in int64_t.
  const double dt = 1.0 / 1024.0;
  const double tau = 524288.0;
  const std::int64_t steps = static_cast<std::int64_t>(std::llround(tau / dt));
  check_true(steps == (1LL << 29), "boundary steps == 2^29");

  gx_eig::EvalCounterState st;
  check_true(gx_eig::record_rk4_propagation(st, steps), "2^29 step propagation succeeds in int64");
  check_true(st.total_matvecs == 1, "matvecs == 1");
  check_true(st.total_rk4_steps == (1LL << 29), "rk4_steps == 2^29");
  check_true(st.total_rhs_evals == (1LL << 31), "rhs_evals == 2^31 (no 32-bit overflow)");
  check_true(gx_eig::record_rk4_propagation(st, steps), "second 2^29 propagation succeeds");
  check_true(st.total_rhs_evals == (1LL << 32), "rhs_evals == 2^32");
  check_true(gx_eig::record_direct_rhs(st, 9), "direct rhs increment succeeds");
  check_true(st.total_rhs_evals == (1LL << 32) + 9, "rhs_evals == 2^32 + 9");

  // Overflow guard near INT64_MAX must fail cleanly without mutating state.
  gx_eig::EvalCounterState near_max;
  near_max.total_rhs_evals = std::numeric_limits<std::int64_t>::max() - 3;
  check_true(!gx_eig::record_rk4_propagation(near_max, 1), "int64 overflow rejected");
  check_true(near_max.total_rhs_evals == std::numeric_limits<std::int64_t>::max() - 3,
             "state preserved on overflow rejection");
}

void test_rayleigh_validation_rejects_degenerate() {
  const double nan = std::numeric_limits<double>::quiet_NaN();
  const double inf = std::numeric_limits<double>::infinity();

  // Zero candidate vector (gg = 0).
  check_true(!gx_eig::validate_rayleigh_reductions(0.0, 0.0, 0.0, 0.0, 0.0).valid, "reject zero gg");
  // Underflowed candidate vector (||g|| = 1e-35 => gg = 1e-70).
  check_true(!gx_eig::validate_rayleigh_reductions(0.0, 0.0, 1e-70, 0.0, 0.0).valid, "reject underflowed gg");
  // NaN residual (res2 = NaN) must NEVER be coerced to 0.
  check_true(!gx_eig::validate_rayleigh_reductions(0.25, -0.4, 1.0, 0.5, nan).valid, "reject NaN res2");
  // Negative residual (res2 < 0) must NEVER be coerced to 0.
  check_true(!gx_eig::validate_rayleigh_reductions(0.25, -0.4, 1.0, 0.5, -1e-6).valid, "reject negative res2");
  // Negative ||Lg||^2 or NaN/Inf dot products.
  check_true(!gx_eig::validate_rayleigh_reductions(0.25, -0.4, 1.0, -1.0, 0.0).valid, "reject negative ll");
  check_true(!gx_eig::validate_rayleigh_reductions(nan, 0.0, 1.0, 1.0, 0.0).valid, "reject NaN re");
  check_true(!gx_eig::validate_rayleigh_reductions(0.0, inf, 1.0, 1.0, 0.0).valid, "reject Inf im");

  // Valid eigenpair passes.
  const gx_eig::RayleighValidation ok = gx_eig::validate_rayleigh_reductions(0.25, -0.4, 1.0, 0.2225, 1e-12);
  check_true(ok.valid, "valid rayleigh passes");
  check_near(ok.lambda.real(), 0.25, 1e-14, "valid lambda real");
  check_near(ok.lambda.imag(), -0.4, 1e-14, "valid lambda imag");
  check_near(ok.abs_residual, 1e-6, 1e-12, "valid abs_residual");

  // Zero-denominator (Lg == 0, lam == 0) must yield infinite rel_err_bound on GPU path.
  const gx_eig::RayleighValidation zden =
      gx_eig::validate_rayleigh_reductions(0.0, 0.0, 1.0, 0.0, 0.0, 1.0e-30, 0.0, 17, 1);
  check_true(zden.valid, "zero-denom valid");
  check_true(std::isinf(zden.rel_err_bound), "zero-denom rel_err_bound must be +inf");
  check_true(!zden.certifies_tolerance(std::ldexp(1.0, -126)), "zero-denom declines tol=2^-126");

  // Out-of-domain vector length (> 2^48) fails closed with infinite error bounds.
  const gx_eig::RayleighValidation ood =
      gx_eig::validate_rayleigh_reductions(1.0, 0.0, 1.0, 1.0, 0.0, 1.0e-30, 1.0, (std::size_t{1} << 49), 1);
  check_true(ood.valid, "out-of-domain still valid structurally");
  check_true(std::isinf(ood.abs_err_bound) && std::isinf(ood.rel_err_bound), "out-of-domain bounds must be +inf");
  check_true(!ood.certifies_tolerance(1.0), "out-of-domain must never strictly certify");

  // Large-slice reduction-depth replay: N = 2^30 real slice with g[i] = 2^-15 (unit norm),
  // x = 0x1.99999ap-24f, x' = nextafterf(x, +inf), alternating signs of Lg[i] with |Lg[i]| = x'
  // on the first 256 indices of each of 64 chunks and x elsewhere, tol = 0x1.99999ap-9f.
  // Exact residual^2 exceeds tol^2 by 16384*(x'^2 - x^2) > 0, while 65,536 sequential per-thread
  // df_add steps underestimate the residual below tol. The reduction-depth-aware bound MUST decline certification!
  {
    struct HostDf { float hi; float lo; };
    auto two_sum_h = [](float a, float b) -> HostDf {
      volatile float s_v = a + b;
      const float s = s_v;
      volatile float v_v = s - a;
      const float v = v_v;
      volatile float a_sv = a - (s - v);
      volatile float b_v = b - v;
      volatile float e_v = a_sv + b_v;
      return {s, e_v};
    };
    auto two_prod_h = [](float a, float b) -> HostDf {
      volatile float p_v = a * b;
      const float p = p_v;
      const float e = std::fmaf(a, b, -p);
      return {p, e};
    };
    auto df_add_h = [&](HostDf x, HostDf y) -> HostDf {
      HostDf s = two_sum_h(x.hi, y.hi);
      const HostDf t = two_sum_h(x.lo, y.lo);
      volatile float slo1 = s.lo + t.hi;
      s = two_sum_h(s.hi, slo1);
      volatile float slo2 = s.lo + t.lo;
      return two_sum_h(s.hi, slo2);
    };
    auto df_sqr_h = [&](HostDf a) -> HostDf {
      HostDf p = two_prod_h(a.hi, a.hi);
      volatile float t1 = 2.0f * (a.hi * a.lo);
      volatile float t2 = a.lo * a.lo;
      volatile float plo1 = p.lo + t1;
      volatile float plo2 = plo1 + t2;
      return two_sum_h(p.hi, plo2);
    };

    const std::size_t N = std::size_t{1} << 30;
    const float x = 0x1.99999ap-24f;
    const float xp = std::nextafterf(x, std::numeric_limits<float>::infinity());
    const float tol_f = 0x1.99999ap-9f;
    int exp_x = 0;
    (void)std::frexp(static_cast<double>(xp), &exp_x);
    const int sh_pre = std::max(-125, std::min(125, -exp_x));
    const float sp = std::ldexp(1.0f, sh_pre);
    const float xp_s = xp * sp;
    const float x_s = x * sp;
    // All 256 threads in every chunk perform identical magnitude work: 1 term of xp_s^2 + 65,535 terms of x_s^2.
    HostDf acc{0.0f, 0.0f};
    acc = df_add_h(acc, df_sqr_h(HostDf{xp_s, 0.0f}));
    const HostDf x_sq = df_sqr_h(HostDf{x_s, 0.0f});
    for (int k = 1; k < 65536; ++k) {
      acc = df_add_h(acc, x_sq);
    }
    // 256-thread balanced binary reduction tree (8 levels of doubling identical thread accumulators).
    HostDf chunk_sum = acc;
    for (int lvl = 0; lvl < 8; ++lvl) {
      chunk_sum = df_add_h(chunk_sum, chunk_sum);
    }
    // Host sum of 64 identical chunks in FP64 and rescaling by 2^(-2*sh_pre).
    double res2_s = 0.0;
    for (int c = 0; c < 64; ++c) {
      res2_s += static_cast<double>(chunk_sum.hi) + static_cast<double>(chunk_sum.lo);
    }
    const double res2 = std::ldexp(res2_s, -2 * sh_pre);
    const gx_eig::RayleighValidation rv = gx_eig::validate_rayleigh_reductions(
        0.0, 0.0, 1.0, res2, res2, 1.0e-30, static_cast<double>(xp), N, 1);
    check_true(rv.valid, "large-slice N=2^30 replay valid");
    check_true(rv.abs_residual < static_cast<double>(tol_f),
               "large-slice N=2^30 measured residual underestimates below tol");
    check_true(!rv.certifies_tolerance(static_cast<double>(tol_f)),
               "large-slice N=2^30 reduction-depth counterexample MUST NOT certify tol");
  }
}

void test_schur_failure_returns_false_and_publishes_nothing() {
  // Force QR budget exhaustion (max_qr_iters = 1) on a non-triangular 4x4 companion-like matrix.
  ComplexMatrix A(4, 4, c64(0.0, 0.0));
  A(0, 3) = c64(-1.0, 0.5);
  A(1, 0) = c64(1.0, 0.0);
  A(2, 1) = c64(1.0, 0.0);
  A(3, 2) = c64(1.0, 0.0);
  ComplexMatrix T = A, Z;
  check_true(!gx_eig::complex_schur(T, Z, /*max_qr_iters=*/1), "complex_schur must return false when QR budget exhausted");

  auto apply_A = [&A](const std::vector<c64>& x, std::vector<c64>& y) {
    y.assign(4, c64(0.0, 0.0));
    for (int i = 0; i < 4; ++i)
      for (int j = 0; j < 4; ++j) y[i] += A(i, j) * x[j];
  };
  gx_eig::HostKrylovOptions opts;
  opts.nev = 1;
  opts.krylov_dim = 4;
  opts.max_restarts = 2;
  opts.max_qr_iters = 1;
  opts.tau = 0.05;
  opts.n_sub = 2;
  const std::vector<c64> v0 = {c64(1.0, 0.0), c64(0.2, -0.3), c64(-0.4, 0.5), c64(0.6, 0.1)};
  const gx_eig::HostKrylovResult kr = gx_eig::krylov_schur_rk4_host(4, apply_A, v0, opts);
  check_true(kr.failed, "krylov_schur_rk4_host must flag failed on Schur QR failure");
  check_true(!kr.all_converged, "krylov_schur_rk4_host must not claim converged on Schur QR failure");
  check_true(kr.pairs.empty(), "krylov_schur_rk4_host must publish no eigenpairs on Schur QR failure");
}

}  // namespace

int main() {
  test_slab_3x3_benchmark();
  test_stiff_nonnormal_restarted_krylov_schur();
  test_schur_reorder_invariance();
  test_rk4_damped_high_freq_dominant_selection();
  test_eval_counter_int64_boundary();
  test_rayleigh_validation_rejects_degenerate();
  test_schur_failure_returns_false_and_publishes_nothing();
  if (g_failures == 0) {
    std::printf("test_eigensolver_host: ALL PASSED\n");
    return 0;
  }
  std::fprintf(stderr, "test_eigensolver_host: %d FAILURE(S)\n", g_failures);
  return 1;
}
