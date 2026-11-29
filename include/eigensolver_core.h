#pragma once

// Pure C++17 FP64 complex dense Schur and Krylov-Schur algebra (zero CUDA/MPI dependencies).
// Shared by LinearEigensolver (src/eigensolver.cu) and host ASan+UBSan unit tests.

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <vector>

namespace gx_eig {

using c64 = std::complex<double>;

// Dense column-major complex matrix of size rows x cols stored in FP64.
struct ComplexMatrix {
  int rows = 0;
  int cols = 0;
  std::vector<c64> data;

  ComplexMatrix() = default;
  ComplexMatrix(int r, int c, c64 fill = c64(0.0, 0.0))
      : rows(r), cols(c), data(static_cast<std::size_t>(r) * static_cast<std::size_t>(c), fill) {}

  c64& operator()(int i, int j) { return data[static_cast<std::size_t>(i) + static_cast<std::size_t>(rows) * j]; }
  const c64& operator()(int i, int j) const {
    return data[static_cast<std::size_t>(i) + static_cast<std::size_t>(rows) * j];
  }

  static ComplexMatrix identity(int n) {
    ComplexMatrix I(n, n, c64(0.0, 0.0));
    for (int i = 0; i < n; ++i) I(i, i) = c64(1.0, 0.0);
    return I;
  }
};

// Unitary 2x2 Givens rotation G = [[c, s], [-conj(s), c]] (c >= 0, c^2 + |s|^2 = 1)
// mapping (x, y)^T -> (r, 0)^T.
struct ComplexGivens {
  double c = 1.0;
  c64 s = c64(0.0, 0.0);
};

inline ComplexGivens make_givens(c64 x, c64 y) {
  const double ay = std::abs(y);
  if (ay == 0.0) return {1.0, c64(0.0, 0.0)};
  const double ax = std::abs(x);
  if (ax == 0.0) return {0.0, std::conj(y) / ay};
  const double scale = ax + ay;
  const double sx = ax / scale;
  const double sy = ay / scale;
  const double norm = scale * std::sqrt(sx * sx + sy * sy);
  const double c = ax / norm;
  const c64 phase_x = x / ax;
  const c64 s = phase_x * (std::conj(y) / norm);
  return {c, s};
}

// Applies G from the left to rows (r1, r2) of A for columns [col_start, col_end).
inline void apply_givens_left(ComplexMatrix& A, int r1, int r2, int col_start, int col_end, const ComplexGivens& g) {
  const double c = g.c;
  const c64 s = g.s;
  const c64 ns_conj = -std::conj(s);
  for (int j = col_start; j < col_end; ++j) {
    const c64 a = A(r1, j);
    const c64 b = A(r2, j);
    A(r1, j) = c * a + s * b;
    A(r2, j) = ns_conj * a + c * b;
  }
}

// Applies G^H = [[c, -s], [conj(s), c]] from the right to columns (c1, c2) of A for rows [row_start, row_end).
inline void apply_givens_right_adj(ComplexMatrix& A, int c1, int c2, int row_start, int row_end,
                                   const ComplexGivens& g) {
  const double c = g.c;
  const c64 s = g.s;
  const c64 s_conj = std::conj(s);
  for (int i = row_start; i < row_end; ++i) {
    const c64 a = A(i, c1);
    const c64 b = A(i, c2);
    A(i, c1) = c * a + s_conj * b;
    A(i, c2) = -s * a + c * b;
  }
}

// Reduces square A in-place to upper Hessenberg H = Q^H A Q and writes unitary Q.
inline void hessenberg_reduce(ComplexMatrix& A, ComplexMatrix& Q) {
  const int n = A.rows;
  Q = ComplexMatrix::identity(n);
  if (n <= 2) return;

  std::vector<c64> v(static_cast<std::size_t>(n));
  for (int k = 0; k < n - 2; ++k) {
    const int len = n - k - 1;
    double norm2 = 0.0;
    for (int i = 0; i < len; ++i) {
      const c64 val = A(k + 1 + i, k);
      v[i] = val;
      norm2 += std::norm(val);
    }
    const double sigma = std::sqrt(norm2);
    if (sigma == 0.0) continue;

    const c64 alpha = v[0];
    const double abs_alpha = std::abs(alpha);
    const c64 s = (abs_alpha > 0.0) ? (-(alpha / abs_alpha) * sigma) : c64(-sigma, 0.0);
    v[0] = alpha - s;

    double vnorm2 = 0.0;
    for (int i = 0; i < len; ++i) vnorm2 += std::norm(v[i]);
    const double vnorm = std::sqrt(vnorm2);
    if (vnorm == 0.0) continue;
    const double inv_vnorm = 1.0 / vnorm;
    for (int i = 0; i < len; ++i) v[i] *= inv_vnorm;

    // A <- P A on rows [k+1, n), cols [k, n)
    for (int j = k; j < n; ++j) {
      c64 dot(0.0, 0.0);
      for (int i = 0; i < len; ++i) dot += std::conj(v[i]) * A(k + 1 + i, j);
      const c64 tau = 2.0 * dot;
      for (int i = 0; i < len; ++i) A(k + 1 + i, j) -= tau * v[i];
    }
    A(k + 1, k) = s;
    for (int i = k + 2; i < n; ++i) A(i, k) = c64(0.0, 0.0);

    // A <- A P on rows [0, n), cols [k+1, n)
    for (int i = 0; i < n; ++i) {
      c64 dot(0.0, 0.0);
      for (int j = 0; j < len; ++j) dot += A(i, k + 1 + j) * v[j];
      const c64 tau = 2.0 * dot;
      for (int j = 0; j < len; ++j) A(i, k + 1 + j) -= tau * std::conj(v[j]);
    }

    // Q <- Q P on rows [0, n), cols [k+1, n)
    for (int i = 0; i < n; ++i) {
      c64 dot(0.0, 0.0);
      for (int j = 0; j < len; ++j) dot += Q(i, k + 1 + j) * v[j];
      const c64 tau = 2.0 * dot;
      for (int j = 0; j < len; ++j) Q(i, k + 1 + j) -= tau * std::conj(v[j]);
    }
  }
}

// Computes complex Schur decomposition A = Z T Z^H (T stored in-place in A, Z unitary)
// via Householder Hessenberg reduction and Francis single-shift QR with Wilkinson shifts.
// Returns true iff all subdiagonal blocks deflated within max_qr_iters (default max(60, 40*n)).
inline bool complex_schur(ComplexMatrix& A, ComplexMatrix& Z, int max_qr_iters = 0) {
  const int n = A.rows;
  if (n == 0) {
    Z = ComplexMatrix(0, 0);
    return true;
  }
  if (n == 1) {
    Z = ComplexMatrix::identity(1);
    return std::isfinite(A(0, 0).real()) && std::isfinite(A(0, 0).imag());
  }

  for (const c64& v : A.data) {
    if (!std::isfinite(v.real()) || !std::isfinite(v.imag())) {
      Z = ComplexMatrix();
      return false;
    }
  }

  hessenberg_reduce(A, Z);

  const double eps = std::numeric_limits<double>::epsilon();
  const double small_floor = std::numeric_limits<double>::min() * static_cast<double>(n) / eps;

  int hi = n - 1;
  int iter = 0;
  int total_iter = 0;
  const int max_total_iter = (max_qr_iters > 0) ? max_qr_iters : std::max(60, 40 * n);

  while (hi > 0 && total_iter < max_total_iter) {
    // Deflate negligible subdiagonal entries from bottom up.
    int lo = hi;
    while (lo > 0) {
      const double diag_sum = std::abs(A(lo - 1, lo - 1)) + std::abs(A(lo, lo));
      const double thresh = std::max(eps * diag_sum, small_floor);
      if (std::abs(A(lo, lo - 1)) <= thresh) {
        A(lo, lo - 1) = c64(0.0, 0.0);
        break;
      }
      --lo;
    }

    if (lo == hi) {
      --hi;
      iter = 0;
      continue;
    }

    ++iter;
    ++total_iter;

    // Choose Wilkinson shift from trailing 2x2 block, or exceptional shift every 10 iters.
    c64 shift;
    if (iter % 10 == 0) {
      const double s_mag = std::abs(A(hi, hi - 1)) + (hi >= 2 ? std::abs(A(hi - 1, hi - 2)) : 0.0);
      shift = A(hi, hi) + c64(0.75 * s_mag, 0.4375 * s_mag);
    } else {
      const c64 a = A(hi - 1, hi - 1);
      const c64 b = A(hi - 1, hi);
      const c64 c = A(hi, hi - 1);
      const c64 d = A(hi, hi);
      const c64 tr_half = 0.5 * (a + d);
      const c64 delta = 0.5 * (a - d);
      const c64 disc = std::sqrt(delta * delta + b * c);
      const c64 mu1 = tr_half + disc;
      const c64 mu2 = tr_half - disc;
      shift = (std::abs(mu1 - d) <= std::abs(mu2 - d)) ? mu1 : mu2;
    }

    // Single-shift implicit QR step on A[lo..hi, lo..hi] via unitary Givens bulge chase.
    ComplexGivens g = make_givens(A(lo, lo) - shift, A(lo + 1, lo));
    apply_givens_left(A, lo, lo + 1, lo, n, g);
    apply_givens_right_adj(A, lo, lo + 1, 0, std::min(lo + 3, hi + 1), g);
    apply_givens_right_adj(Z, lo, lo + 1, 0, n, g);

    for (int k = lo; k < hi - 1; ++k) {
      g = make_givens(A(k + 1, k), A(k + 2, k));
      apply_givens_left(A, k + 1, k + 2, k, n, g);
      A(k + 2, k) = c64(0.0, 0.0);
      apply_givens_right_adj(A, k + 1, k + 2, 0, std::min(k + 4, hi + 1), g);
      apply_givens_right_adj(Z, k + 1, k + 2, 0, n, g);
    }
  }

  // Zero strictly below diagonal for exact upper-triangular Schur form.
  for (int j = 0; j < n; ++j) {
    for (int i = j + 1; i < n; ++i) {
      if (i > j + 1 || hi == 0) A(i, j) = c64(0.0, 0.0);
    }
  }
  if (hi != 0) return false;
  for (const c64& v : A.data) {
    if (!std::isfinite(v.real()) || !std::isfinite(v.imag())) return false;
  }
  for (const c64& v : Z.data) {
    if (!std::isfinite(v.real()) || !std::isfinite(v.imag())) return false;
  }
  return true;
}

// Swaps adjacent diagonal eigenvalues T(p, p) and T(p+1, p+1) in upper-triangular T
// via an exact unitary 2x2 Givens similarity, updating Z <- Z G^H.
inline void schur_swap_adjacent(ComplexMatrix& T, ComplexMatrix& Z, int p) {
  const int n = T.rows;
  const c64 t11 = T(p, p);
  const c64 t12 = T(p, p + 1);
  const c64 t22 = T(p + 1, p + 1);
  const ComplexGivens g = make_givens(t12, t22 - t11);
  apply_givens_left(T, p, p + 1, p, n, g);
  apply_givens_right_adj(T, p, p + 1, 0, p + 2, g);
  T(p + 1, p) = c64(0.0, 0.0);
  apply_givens_right_adj(Z, p, p + 1, 0, n, g);
}

// Reorders upper-triangular Schur pair (T, Z) so the k eigenvalues with largest |mu|
// (largest_abs = true) or largest Re(mu) (false) occupy T(0..k-1, 0..k-1).
inline void reorder_schur(ComplexMatrix& T, ComplexMatrix& Z, int k, bool largest_abs = true) {
  const int n = T.rows;
  if (n <= 1 || k <= 0) return;
  const int target = std::min(k, n);

  auto score = [largest_abs](c64 z) -> double { return largest_abs ? std::abs(z) : z.real(); };

  for (int pos = 0; pos < target; ++pos) {
    int best = pos;
    double best_score = score(T(pos, pos));
    for (int j = pos + 1; j < n; ++j) {
      const double sc = score(T(j, j));
      if (sc > best_score) {
        best_score = sc;
        best = j;
      }
    }
    for (int p = best - 1; p >= pos; --p) {
      schur_swap_adjacent(T, Z, p);
    }
  }
}

// Computes a unit-norm right eigenvector y of upper-triangular T for eigenvalue T(p, p).
inline std::vector<c64> upper_triangular_eigenvector(const ComplexMatrix& T, int p) {
  const int n = T.rows;
  std::vector<c64> y(static_cast<std::size_t>(n), c64(0.0, 0.0));
  y[p] = c64(1.0, 0.0);

  double t_norm = 0.0;
  for (int j = 0; j < n; ++j)
    for (int i = 0; i <= j; ++i) t_norm += std::norm(T(i, j));
  const double tiny = std::max(1e-30, std::sqrt(t_norm) * std::numeric_limits<double>::epsilon());
  const c64 mu = T(p, p);

  for (int i = p - 1; i >= 0; --i) {
    c64 rhs(0.0, 0.0);
    for (int j = i + 1; j <= p; ++j) rhs -= T(i, j) * y[j];
    c64 diag = T(i, i) - mu;
    if (std::abs(diag) < tiny) diag = c64(tiny, 0.0);
    y[i] = rhs / diag;
  }

  double norm2 = 0.0;
  for (int i = 0; i <= p; ++i) norm2 += std::norm(y[i]);
  const double inv_norm = (norm2 > 0.0) ? (1.0 / std::sqrt(norm2)) : 1.0;
  for (int i = 0; i <= p; ++i) y[i] *= inv_norm;
  return y;
}

// Per-mode terminal status for LinearEigensolver (and NetCDF eig_status encoding).
enum class EigenModeStatus : int {
  INACTIVE = 0,
  CONVERGED = 1,
  ROUNDOFF_LIMITED = 2,
  MAX_RESTARTS = 3,
  FAILED = 4
};

inline const char* eigen_mode_status_name(EigenModeStatus s) {
  switch (s) {
    case EigenModeStatus::INACTIVE: return "INACTIVE";
    case EigenModeStatus::CONVERGED: return "CONVERGED";
    case EigenModeStatus::ROUNDOFF_LIMITED: return "ROUNDOFF_LIMITED";
    case EigenModeStatus::MAX_RESTARTS: return "MAX_RESTARTS";
    case EigenModeStatus::FAILED: return "FAILED";
  }
  return "UNKNOWN";
}

// Validated direct operator Rayleigh quotient and residual evaluation.
struct RayleighValidation {
  bool valid = false;
  c64 lambda = c64(0.0, 0.0);
  double g_norm = 0.0;
  double Lg_norm = 0.0;
  double abs_residual = std::numeric_limits<double>::infinity();
  double rel_residual = std::numeric_limits<double>::infinity();
  double abs_err_bound = 0.0;  // Provable upper bound on DF+FTZ residual uncertainty / ||g||_2
  double rel_err_bound = 0.0;  // Provable upper bound on DF+FTZ residual uncertainty / (||Lg||_2 + |lam|||g||_2)
  double metric = std::numeric_limits<double>::infinity();

  // Strictly certifies tolerance tol only when measured residual + provable DF/FTZ uncertainty <= tol.
  bool certifies_tolerance(double tol) const {
    if (!valid || !std::isfinite(tol) || !(tol > 0.0)) return false;
    const bool abs_ok =
        std::isfinite(abs_residual) && std::isfinite(abs_err_bound) && (abs_residual + abs_err_bound <= tol);
    const bool rel_ok =
        std::isfinite(rel_residual) && std::isfinite(rel_err_bound) && (rel_residual + rel_err_bound <= tol);
    return abs_ok || rel_ok;
  }
};

// Validates raw reductions <g, Lg> = (re, im), ||g||^2 = gg, ||Lg||^2 = ll, and ||Lg - lam*g||^2 = res2
// strictly before any clamping or sqrt. Rejects NaN/Inf, zero/underflowed candidate norms (||g|| <= min_norm),
// or negative ll/res2 so degenerate candidates can never report zero residual.
// When n_elems > 0 (GPU double-float + FTZ path), computes a provable a posteriori upper bound on the
// true absolute and relative residual error covering:
//   (1) input-subnormal and power-of-two pre-scaling FTZ flush errors on g and Lg,
//   (2) host FP64->DF lambda split and per-element DF multiply/subtract rounding,
//   (3) post-scaling FTZ, DF squaring, and exact implemented GPU reduction depth (per-thread sequential
//       df_add up to 2*ceil(max_chunk_len/256) + 8 shared-memory tree levels + host/MPI FP64 summation)
//       for BOTH numerator ||Lg - lam*g||_2 and denominator lower bounds on ||g||_2 and ||Lg||_2,
// failing closed (infinite error bound => uncertified / ROUNDOFF_LIMITED) outside the justified domain.
inline RayleighValidation validate_rayleigh_reductions(
    double re, double im, double gg, double ll, double res2, double min_norm = 1.0e-30,
    double op_scale = 0.0, std::size_t n_elems = 0, int nprocs = 1) {
  RayleighValidation out;
  if (!std::isfinite(re) || !std::isfinite(im) || !std::isfinite(gg) || !std::isfinite(ll) || !std::isfinite(res2)) {
    return out;
  }
  if (!(gg > 0.0) || ll < 0.0 || res2 < 0.0) {
    return out;
  }
  const double g_norm = std::sqrt(gg);
  if (!std::isfinite(g_norm) || !(g_norm > min_norm)) {
    return out;
  }
  const double Lg_norm = std::sqrt(ll);
  const double diff_norm = std::sqrt(res2);
  const c64 lam(re / gg, im / gg);
  if (!std::isfinite(Lg_norm) || !std::isfinite(diff_norm) ||
      !std::isfinite(lam.real()) || !std::isfinite(lam.imag())) {
    return out;
  }
  const double abs_res = diff_norm / g_norm;
  const double denom = Lg_norm + std::abs(lam) * g_norm;
  const double rel_res = (denom > 0.0) ? (diff_norm / denom) : abs_res;
  if (!std::isfinite(abs_res) || !std::isfinite(rel_res)) {
    return out;
  }

  double abs_eb = 0.0;
  double rel_eb = 0.0;
  if (n_elems > 0) {
    const double inf = std::numeric_limits<double>::infinity();
    const double u_df = std::ldexp(1.0, -48);   // binary32 double-float unit roundoff u_s^2 = 2^-48
    const double u_d = std::ldexp(1.0, -53);    // binary64 unit roundoff 2^-53
    const double flt_min = static_cast<double>(std::numeric_limits<float>::min());  // 2^-126
    // Exact upper bound on chunk length over all 1 <= N_local <= n_elems for
    // choose_n_chunks(N_local) = clamp(ceil(N_local / 4096), 1, 64) and kBlockThreads = 256.
    constexpr std::size_t kMaxCertElems = (std::size_t{1} << 48);
    if (!std::isfinite(op_scale) || op_scale < 0.0 || n_elems > kMaxCertElems || nprocs < 1) {
      abs_eb = inf;
      rel_eb = inf;
    } else {
      const std::size_t max_chunk_len =
          std::max<std::size_t>(std::min<std::size_t>(n_elems, std::size_t{4096}), (n_elems + std::size_t{63}) / 64);
      const std::size_t k_thread = (max_chunk_len + std::size_t{255}) / 256;
      const std::size_t l_df = std::size_t{2} * k_thread + std::size_t{8};
      const std::size_t l_host = std::size_t{128} + static_cast<std::size_t>(nprocs) + std::size_t{4};
      const double theta_norm = 4.0 * static_cast<double>(l_df) * u_df + static_cast<double>(l_host) * u_d;
      const double theta_res =
          8.0 * u_df + 4.0 * static_cast<double>(l_df) * u_df + static_cast<double>(l_host) * u_d;
      if (!std::isfinite(theta_norm) || !std::isfinite(theta_res) || !(theta_norm < 0.25) || !(theta_res < 0.25)) {
        abs_eb = inf;
        rel_eb = inf;
      } else {
        const double n_d = static_cast<double>(n_elems);
        const double sqrt_2n = std::sqrt(2.0 * n_d);
        const double gamma_norm = theta_norm / (1.0 - theta_norm);
        const double gamma_res = theta_res / (1.0 - theta_res);
        const double abs_lam = std::abs(lam);

        // (1) Per-component input + pre-scale FTZ flush + DF subtraction/split error on r = Lg - lam * g.
        const double inv_sp_ub = 1.0 + 2.0 * op_scale;
        const double inv_sg_ub = 1.0 + 4.0 * g_norm;
        const double inv_sl_ub = 1.0 + 4.0 * Lg_norm;
        const double eta_input = flt_min * inv_sp_ub + 1.5 * abs_lam * flt_min * inv_sg_ub;
        const double eta_sub = 64.0 * u_df * op_scale + 64.0 * flt_min * inv_sp_ub;
        const double e_vec = sqrt_2n * (eta_input + eta_sub);

        // (2) Upper bound on true ||Lg - lam * g||_2 covering post-scale FTZ, df_sqr, and reduction depth.
        const double inv_res_ub = 7.0 * op_scale + 2.0 * flt_min;
        const double e_res2_ftz = 130.0 * n_d * flt_min * inv_res_ub * inv_res_ub;
        const double res2_hi = (res2 + (1.0 + gamma_res) * e_res2_ftz) / (1.0 - gamma_res);
        const double r_true_hi = std::sqrt(res2_hi) * (1.0 + 8.0 * u_d) + e_vec;

        // (3) Lower bounds on true ||g||_2 and ||Lg||_2 covering reduction overestimation and FTZ input flush.
        const double e_gg_ftz = 34.0 * n_d * flt_min * inv_sg_ub * inv_sg_ub;
        const double gg_lo = std::max(0.0, (gg / (1.0 + gamma_norm)) - e_gg_ftz);
        const double g_true_lo = std::max(0.0, std::sqrt(gg_lo) * (1.0 - 8.0 * u_d) - sqrt_2n * flt_min * inv_sg_ub);

        const double e_ll_ftz = 34.0 * n_d * flt_min * inv_sl_ub * inv_sl_ub;
        const double ll_lo = std::max(0.0, (ll / (1.0 + gamma_norm)) - e_ll_ftz);
        const double l_true_lo = std::max(0.0, std::sqrt(ll_lo) * (1.0 - 8.0 * u_d) - sqrt_2n * flt_min * inv_sl_ub);
        const double denom_true_lo = l_true_lo + abs_lam * g_true_lo;

        // (4) Rigorous upper bounds on true abs and rel residuals (fail closed to +inf if denominator lower bound <= 0).
        if (std::isfinite(r_true_hi) && g_true_lo > 0.0) {
          const double abs_upper = (r_true_hi / g_true_lo) * (1.0 + 16.0 * u_d);
          abs_eb = std::isfinite(abs_upper) ? std::max(0.0, abs_upper - abs_res) : inf;
        } else {
          abs_eb = inf;
        }
        if (std::isfinite(r_true_hi) && denom_true_lo > 0.0) {
          const double rel_upper = (r_true_hi / denom_true_lo) * (1.0 + 16.0 * u_d);
          rel_eb = std::isfinite(rel_upper) ? std::max(0.0, rel_upper - rel_res) : inf;
        } else {
          rel_eb = inf;
        }
      }
    }
  }

  out.valid = true;
  out.lambda = lam;
  out.g_norm = g_norm;
  out.Lg_norm = Lg_norm;
  out.abs_residual = abs_res;
  out.rel_residual = rel_res;
  out.abs_err_bound = abs_eb;
  out.rel_err_bound = rel_eb;
  out.metric = std::min(abs_res, rel_res);
  return out;
}

// Checked 64-bit evaluation counter accounting (prevents 32-bit overflow in 4*steps and cumulative totals).
struct EvalCounterState {
  std::int64_t total_matvecs = 0;
  std::int64_t total_rk4_steps = 0;
  std::int64_t total_rhs_evals = 0;
};

inline bool checked_add_i64(std::int64_t a, std::int64_t b, std::int64_t& out) {
  if (b > 0 && a > std::numeric_limits<std::int64_t>::max() - b) return false;
  if (b < 0 && a < std::numeric_limits<std::int64_t>::min() - b) return false;
  out = a + b;
  return true;
}

inline bool checked_mul_i64(std::int64_t a, std::int64_t b, std::int64_t& out) {
  if (a == 0 || b == 0) {
    out = 0;
    return true;
  }
  if (a > 0 && b > 0 && a > std::numeric_limits<std::int64_t>::max() / b) return false;
  if (a < 0 && b < 0 && a < std::numeric_limits<std::int64_t>::max() / b) return false;
  if (a > 0 && b < 0 && b < std::numeric_limits<std::int64_t>::min() / a) return false;
  if (a < 0 && b > 0 && a < std::numeric_limits<std::int64_t>::min() / b) return false;
  out = a * b;
  return true;
}

inline bool record_rk4_propagation(EvalCounterState& st, std::int64_t steps) {
  if (steps < 0) return false;
  std::int64_t rhs_inc = 0;
  std::int64_t next_matvecs = 0;
  std::int64_t next_steps = 0;
  std::int64_t next_rhs = 0;
  if (!checked_mul_i64(4, steps, rhs_inc)) return false;
  if (!checked_add_i64(st.total_matvecs, 1, next_matvecs)) return false;
  if (!checked_add_i64(st.total_rk4_steps, steps, next_steps)) return false;
  if (!checked_add_i64(st.total_rhs_evals, rhs_inc, next_rhs)) return false;
  st.total_matvecs = next_matvecs;
  st.total_rk4_steps = next_steps;
  st.total_rhs_evals = next_rhs;
  return true;
}

inline bool record_direct_rhs(EvalCounterState& st, std::int64_t count = 1) {
  if (count < 0) return false;
  std::int64_t next_rhs = 0;
  if (!checked_add_i64(st.total_rhs_evals, count, next_rhs)) return false;
  st.total_rhs_evals = next_rhs;
  return true;
}

// Per-eigenpair result returned by host Krylov-Schur.
struct EigenPair {
  c64 lambda = c64(0.0, 0.0);    // Direct Rayleigh quotient <g, L g> / <g, g> = gamma - i*omega
  double omega = 0.0;            // Real frequency in GX convention: omega = -Im(lambda)
  double gamma = 0.0;            // Growth rate in GX convention:    gamma =  Re(lambda)
  double abs_residual = 0.0;     // ||L g - lambda g||_2 / ||g||_2
  double rel_residual = 0.0;     // ||L g - lambda g||_2 / (||L g||_2 + |lambda| ||g||_2)
  double ritz_residual = 0.0;    // Propagator Krylov-Schur residual ||Phi g - mu g||_2 / |mu|
  bool converged = false;
  std::vector<c64> vector;       // Unit-norm eigenvector
};

struct HostKrylovOptions {
  int nev = 1;
  int krylov_dim = 16;
  int keep_dim = 0;        // 0 => auto
  int max_restarts = 30;
  int max_qr_iters = 0;    // 0 => default Schur QR budget max(60, 40*n)
  double tol = 1e-10;
  double tau = 0.25;       // RK4 propagation time tau = n_sub * dt_sub
  int n_sub = 8;           // RK4 substeps per propagator matvec
};

struct HostKrylovResult {
  std::vector<EigenPair> pairs;
  int matvecs = 0;
  int restarts = 0;
  bool all_converged = false;
  bool failed = false;     // True on Schur QR failure or non-finite breakdown
};

// Computes the exact 3x3 uniform electrostatic slab gyrokinetic matrix:
//   A01 = -i*alpha, A10 = -i*alpha*(1 + 1/D), A12 = A21 = -i*alpha*sqrt(2), A20 = i*nu.
inline ComplexMatrix uniform_es_slab_3x3(double alpha, double D, double nu) {
  ComplexMatrix A(3, 3, c64(0.0, 0.0));
  const c64 mi(0.0, -1.0);
  const double s2 = std::sqrt(2.0);
  A(0, 1) = mi * alpha;
  A(1, 0) = mi * alpha * (1.0 + 1.0 / D);
  A(1, 2) = mi * alpha * s2;
  A(2, 0) = c64(0.0, nu);
  A(2, 1) = mi * alpha * s2;
  return A;
}

// Evaluates Phi_tau(v) = (RK4(dt_sub, L))^n_sub v in FP64 on host.
inline void apply_rk4_propagator_host(
    int n,
    const std::function<void(const std::vector<c64>&, std::vector<c64>&)>& apply_L,
    const std::vector<c64>& v_in,
    std::vector<c64>& v_out,
    double tau,
    int n_sub) {
  const double dt = tau / static_cast<double>(n_sub);
  v_out = v_in;
  std::vector<c64> k1(n), k2(n), k3(n), k4(n), tmp(n);
  for (int s = 0; s < n_sub; ++s) {
    apply_L(v_out, k1);
    for (int i = 0; i < n; ++i) tmp[i] = v_out[i] + 0.5 * dt * k1[i];
    apply_L(tmp, k2);
    for (int i = 0; i < n; ++i) tmp[i] = v_out[i] + 0.5 * dt * k2[i];
    apply_L(tmp, k3);
    for (int i = 0; i < n; ++i) tmp[i] = v_out[i] + dt * k3[i];
    apply_L(tmp, k4);
    const double dt6 = dt / 6.0;
    for (int i = 0; i < n; ++i) v_out[i] += dt6 * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i]);
  }
}

// Runs FP64 Krylov-Schur on the RK4 exponential propagator Phi_tau = (P_4(dt_sub * L))^n_sub
// for an arbitrary n x n operator L, extracting the nev rightmost eigenvalues via Rayleigh quotients.
inline HostKrylovResult krylov_schur_rk4_host(
    int n,
    const std::function<void(const std::vector<c64>&, std::vector<c64>&)>& apply_L,
    const std::vector<c64>& initial_v,
    const HostKrylovOptions& opts) {
  HostKrylovResult res;
  if (n <= 0) return res;

  const int nev = std::max(1, std::min(opts.nev, n));
  const int m = std::max(nev, std::min(opts.krylov_dim, n));
  const int k_keep = (m == n)
                         ? nev
                         : std::max(nev, std::min(m - 1, opts.keep_dim > 0 ? opts.keep_dim : std::max(nev + 2, m / 2)));

  auto dot_c64 = [n](const std::vector<c64>& a, const std::vector<c64>& b) -> c64 {
    c64 acc(0.0, 0.0);
    for (int i = 0; i < n; ++i) acc += std::conj(a[i]) * b[i];
    return acc;
  };
  auto norm_c64 = [n](const std::vector<c64>& a) -> double {
    double s = 0.0;
    for (int i = 0; i < n; ++i) s += std::norm(a[i]);
    return std::sqrt(s);
  };

  std::vector<std::vector<c64>> V(static_cast<std::size_t>(m + 1), std::vector<c64>(n, c64(0.0, 0.0)));
  V[0] = initial_v;
  double v0_norm = norm_c64(V[0]);
  if (v0_norm == 0.0) {
    for (int i = 0; i < n; ++i) V[0][i] = c64(1.0, 0.0);
    v0_norm = norm_c64(V[0]);
  }
  for (int i = 0; i < n; ++i) V[0][i] /= v0_norm;

  ComplexMatrix B(m, m, c64(0.0, 0.0));
  std::vector<c64> w(n), Lg(n);
  double beta_last = 0.0;
  int start_j = 0;

  auto evaluate_pairs = [&](int dim, const ComplexMatrix& T_ord, const ComplexMatrix& Z_ord, double tail_beta) {
    // Evaluate physical Rayleigh quotients across all Schur Ritz vectors in the active Krylov subspace
    // and select the nev pairs with largest physical Re(lambda) (preventing RK4 high-frequency damping
    // |P_4(dt*lambda)| < 1 from masking a higher-gamma mode present in the subspace).
    struct CandidatePair {
      EigenPair pair;
      bool valid = false;
      bool well_approx = false;
    };
    std::vector<CandidatePair> candidates;
    candidates.reserve(static_cast<std::size_t>(dim));

    for (int p = 0; p < dim; ++p) {
      const std::vector<c64> y_T = upper_triangular_eigenvector(T_ord, p);
      std::vector<c64> y_B(static_cast<std::size_t>(dim), c64(0.0, 0.0));
      for (int i = 0; i < dim; ++i) {
        c64 acc(0.0, 0.0);
        for (int c = 0; c <= p; ++c) acc += Z_ord(i, c) * y_T[c];
        y_B[i] = acc;
      }
      double y_norm2 = 0.0;
      for (int i = 0; i < dim; ++i) y_norm2 += std::norm(y_B[i]);
      if (!std::isfinite(y_norm2) || !(y_norm2 > 0.0)) continue;
      const double y_norm = std::sqrt(y_norm2);
      if (!(y_norm > 1.0e-30)) continue;
      for (int i = 0; i < dim; ++i) y_B[i] /= y_norm;

      std::vector<c64> g(n, c64(0.0, 0.0));
      for (int i = 0; i < dim; ++i) {
        const c64 coeff = y_B[i];
        for (int idx = 0; idx < n; ++idx) g[idx] += coeff * V[i][idx];
      }
      const double g_norm = norm_c64(g);
      if (!std::isfinite(g_norm) || !(g_norm > 1.0e-30)) continue;
      for (int idx = 0; idx < n; ++idx) g[idx] /= g_norm;

      apply_L(g, Lg);
      const c64 gLg = dot_c64(g, Lg);
      const double gg = dot_c64(g, g).real();
      const double ll = dot_c64(Lg, Lg).real();
      if (!std::isfinite(gg) || !(gg > 0.0)) continue;
      const c64 lam_try = gLg / gg;
      double diff2 = 0.0;
      for (int idx = 0; idx < n; ++idx) diff2 += std::norm(Lg[idx] - lam_try * g[idx]);

      const RayleighValidation rv = validate_rayleigh_reductions(gLg.real(), gLg.imag(), gg, ll, diff2);
      if (!rv.valid) continue;

      const double mu_abs = std::abs(T_ord(p, p));
      const double ritz_res =
          (dim == n) ? 0.0
                     : ((std::isfinite(mu_abs) && mu_abs > 1.0e-30)
                            ? (tail_beta * std::abs(y_B[dim - 1]) / mu_abs)
                            : std::numeric_limits<double>::infinity());

      CandidatePair cand;
      cand.valid = true;
      cand.pair.lambda = rv.lambda;
      cand.pair.gamma = rv.lambda.real();
      cand.pair.omega = -rv.lambda.imag();
      cand.pair.abs_residual = rv.abs_residual;
      cand.pair.rel_residual = rv.rel_residual;
      cand.pair.ritz_residual = ritz_res;
      cand.pair.converged = (rv.rel_residual <= opts.tol || rv.abs_residual <= opts.tol);
      cand.pair.vector = std::move(g);
      cand.well_approx = cand.pair.converged || (ritz_res <= std::max(5.0e-2, 100.0 * opts.tol));
      candidates.push_back(std::move(cand));
    }

    std::stable_sort(candidates.begin(), candidates.end(), [](const CandidatePair& a, const CandidatePair& b) {
      if (a.well_approx != b.well_approx) return a.well_approx > b.well_approx;
      if (std::abs(a.pair.gamma - b.pair.gamma) > 1e-12) return a.pair.gamma > b.pair.gamma;
      return std::min(a.pair.rel_residual, a.pair.abs_residual) <
             std::min(b.pair.rel_residual, b.pair.abs_residual);
    });

    const int n_eval = std::min(nev, static_cast<int>(candidates.size()));
    std::vector<EigenPair> pairs;
    pairs.reserve(static_cast<std::size_t>(n_eval));
    bool all_ok = (n_eval == nev && nev > 0);
    for (int p = 0; p < n_eval; ++p) {
      if (!candidates[p].pair.converged) all_ok = false;
      pairs.push_back(std::move(candidates[p].pair));
    }
    return std::make_pair(std::move(pairs), all_ok);
  };

  for (int restart = 0; restart < opts.max_restarts; ++restart) {
    res.restarts = restart;
    int cur_dim = m;
    for (int j = start_j; j < m; ++j) {
      apply_rk4_propagator_host(n, apply_L, V[j], w, opts.tau, opts.n_sub);
      ++res.matvecs;

      // CGS2 reorthogonalization against V[0..j].
      for (int i = 0; i <= j; ++i) B(i, j) = c64(0.0, 0.0);
      for (int pass = 0; pass < 2; ++pass) {
        std::vector<c64> h(static_cast<std::size_t>(j + 1));
        for (int i = 0; i <= j; ++i) h[i] = dot_c64(V[i], w);
        for (int i = 0; i <= j; ++i) {
          if (!std::isfinite(h[i].real()) || !std::isfinite(h[i].imag())) {
            res.pairs.clear();
            res.all_converged = false;
            res.failed = true;
            return res;
          }
          B(i, j) += h[i];
          const c64 hij = h[i];
          for (int idx = 0; idx < n; ++idx) w[idx] -= hij * V[i][idx];
        }
      }

      const double h_next = norm_c64(w);
      if (!std::isfinite(h_next)) {
        res.pairs.clear();
        res.all_converged = false;
        res.failed = true;
        return res;
      }
      if (j + 1 < m) {
        if (h_next <= 1e-14) {
          // Exact invariant subspace reached of dimension j + 1.
          B(j + 1, j) = c64(0.0, 0.0);
          beta_last = 0.0;
          cur_dim = j + 1;
          break;
        }
        B(j + 1, j) = c64(h_next, 0.0);
        for (int idx = 0; idx < n; ++idx) V[j + 1][idx] = w[idx] / h_next;
      } else {
        beta_last = h_next;
        if (h_next > 0.0) {
          for (int idx = 0; idx < n; ++idx) V[m][idx] = w[idx] / h_next;
        }
      }
    }

    ComplexMatrix T(cur_dim, cur_dim, c64(0.0, 0.0));
    for (int j = 0; j < cur_dim; ++j)
      for (int i = 0; i < cur_dim; ++i) T(i, j) = B(i, j);
    ComplexMatrix Z;
    if (!complex_schur(T, Z, opts.max_qr_iters)) {
      res.pairs.clear();
      res.all_converged = false;
      res.failed = true;
      return res;
    }
    const int k_ord = std::min(k_keep, cur_dim);
    reorder_schur(T, Z, std::max(k_ord, std::min(nev, cur_dim)), true);

    auto [pairs, all_ok] = evaluate_pairs(cur_dim, T, Z, beta_last);
    if (pairs.empty()) {
      res.pairs.clear();
      res.all_converged = false;
      res.failed = true;
      return res;
    }
    res.pairs = std::move(pairs);
    res.all_converged = all_ok;
    if (all_ok || cur_dim == n || beta_last <= 1e-14 || restart + 1 == opts.max_restarts) {
      return res;
    }

    // Krylov-Schur truncation to k_ord vectors:
    //   Phi V_new = V_new T_{0:k,0:k} + beta_last v_m (e_{m-1}^T Z_{:,0:k}).
    std::vector<std::vector<c64>> V_new(static_cast<std::size_t>(k_ord), std::vector<c64>(n, c64(0.0, 0.0)));
    for (int col = 0; col < k_ord; ++col) {
      for (int row = 0; row < cur_dim; ++row) {
        const c64 z = Z(row, col);
        for (int idx = 0; idx < n; ++idx) V_new[col][idx] += z * V[row][idx];
      }
    }
    for (int col = 0; col < k_ord; ++col) V[col] = std::move(V_new[col]);
    V[k_ord] = V[cur_dim];

    B = ComplexMatrix(m, m, c64(0.0, 0.0));
    for (int j = 0; j < k_ord; ++j) {
      for (int i = 0; i <= j; ++i) B(i, j) = T(i, j);
      B(k_ord, j) = beta_last * Z(cur_dim - 1, j);
    }
    start_j = k_ord;
  }

  return res;
}

}  // namespace gx_eig
