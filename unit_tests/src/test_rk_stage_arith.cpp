// CPU unit test of rk_stage_arith.h (B2): the fused stage recipes the time steppers' kernels compute must give, bit for
// bit, what the base's sequence of add_scaled calls, memsets and NL epilogue stores gave.
//   Primitives: ax2, ax3, onto_zero and flutter against the expressions read from the base's sm_80 SASS
//     (add_scaled_kernel: fma(c1, m1, c2*m2), then fma(c3, m3, .); kx_forward_kernel's onto_zero: (+0) + v;
//     nl_flutter: fma(-fma(sqrt(m+1), p, sqrt(m)*q), vt, r)), all with -use_fast_math's flush to zero, written out
//     here independently of the header.
//   Recipes: each fused recipe against the base's calls on arrays, element by element, with the stepper's double
//     coefficient expressions converted to float per call as the base's launches did: rk4 partial (linear and
//     nonlinear X, the derivative stored or accumulated), rk4's final update in a linear run, rk3's stages 1 and 3,
//     and the NL add folded into FusedNL's epilogue (kx_forward_kernel's stage store, both fields).
// Inputs: every pair drawn from a list of special values (+-0, subnormals, the smallest normals, +-1, large values,
// +-inf, NaN) and random floats over the whole exponent range. Equality is of the bit patterns, so a signed zero,
// a flush or a NaN that differs is a failure.
// NaN results are compared bit for bit as the host computes them: x86's NaN propagation (the first operand's payload,
// quieted) is not the GPU's (a canonical NaN), so the NaN bit patterns here are the host's; the recipe and the base
// sequence still give the same NaN when they compute the same operations in the same order.
// Exit status 0 when every check passes; each failing check prints its first counterexample.
#include "rk_stage_arith.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <limits>
#include <random>
#include <string>
#include <vector>

namespace {

int checks = 0;
int failures = 0;

std::uint32_t bits(float x)
{
  std::uint32_t u;
  std::memcpy(&u, &x, sizeof u);
  return u;
}

// ---- the base's arithmetic, written from its SASS (independent of the header)
float ftz(float x) { return std::fpclassify(x) == FP_SUBNORMAL ? std::copysign(0.f, x) : x; }
float ref_mul(float a, float b) { return ftz(ftz(a)*ftz(b)); }
float ref_fma(float a, float b, float c) { return ftz(std::fma(ftz(a), ftz(b), ftz(c))); }
float ref_add(float a, float b) { return ftz(ftz(a) + ftz(b)); }

// add_scaled_kernel on arrays: the launch converts its double coefficients to float
using Array = std::vector<float>;
Array add_scaled(double c1, const Array& m1, double c2, const Array& m2)
{
  Array r(m1.size());
  const float f1 = static_cast<float>(c1), f2 = static_cast<float>(c2);
  for (size_t i = 0; i < r.size(); i++) r[i] = ref_fma(f1, m1[i], ref_mul(f2, m2[i]));
  return r;
}
Array add_scaled(double c1, const Array& m1, double c2, const Array& m2, double c3, const Array& m3)
{
  Array r(m1.size());
  const float f1 = static_cast<float>(c1), f2 = static_cast<float>(c2), f3 = static_cast<float>(c3);
  for (size_t i = 0; i < r.size(); i++) r[i] = ref_fma(f3, m3[i], ref_fma(f1, m1[i], ref_mul(f2, m2[i])));
  return r;
}
Array zeros(size_t n) { return Array(n, 0.f); }  // cudaMemset 0: +0

void check_equal(const Array& expected, const Array& got, const std::string& what)
{
  ++checks;
  for (size_t i = 0; i < expected.size(); i++) {
    if (bits(expected[i]) != bits(got[i])) {
      ++failures;
      std::printf("FAIL: %s: element %zu expected %a (0x%08x) got %a (0x%08x)\n", what.c_str(), i, expected[i],
                  bits(expected[i]), got[i], bits(got[i]));
      return;
    }
  }
}

// ---- inputs
std::vector<float> specials()
{
  const float inf = std::numeric_limits<float>::infinity();
  const float dmin = std::numeric_limits<float>::denorm_min(), nmin = std::numeric_limits<float>::min();
  std::vector<float> v = {0.f, 1.f, 3.f, 0.1f, 1e30f, 3e38f, dmin, 0x1.fffffcp-127f, nmin, 0x1.000002p-126f,
                          0x1.8p-126f, inf, std::numeric_limits<float>::quiet_NaN()};
  const size_t n = v.size();
  for (size_t i = 0; i < n; i++) v.push_back(-v[i]);
  return v;
}

// n values: the specials, then random floats (random bit patterns, so every exponent and both signs)
Array values(size_t n, std::mt19937& rng)
{
  Array a = specials();
  std::uniform_int_distribution<std::uint32_t> u;
  while (a.size() < n) {
    std::uint32_t b = u(rng);
    float x;
    std::memcpy(&x, &b, sizeof x);
    a.push_back(x);
  }
  a.resize(n);
  return a;
}

// k arrays whose elements together run over every combination of the first `special` entries of `values` for the
// first two arrays (so +-0, subnormal and NaN pairs occur), then random values
std::vector<Array> inputs(int k, size_t n, std::mt19937& rng)
{
  std::vector<Array> a(k);
  const std::vector<float> s = specials();
  for (float x : s)
    for (float y : s)
      for (int j = 0; j < k; j++) a[j].push_back(j == 0 ? x : j == 1 ? y : s[(a[j].size()*7 + j) % s.size()]);
  for (int j = 0; j < k; j++) {
    Array r = values(n, rng);
    a[j].insert(a[j].end(), r.begin() + static_cast<long>(s.size()), r.end());
  }
  return a;
}

template <class F>
Array map_n(size_t n, F f)
{
  Array r(n);
  for (size_t i = 0; i < n; i++) r[i] = f(i);
  return r;
}

// ---- primitives
void check_primitives(std::mt19937& rng)
{
  const std::vector<Array> in = inputs(3, 20000, rng);
  const Array &a = in[0], &b = in[1], &c = in[2];
  const size_t n = a.size();
  for (float c1 : {1.f, 0.25f, -1.f/3.f, 3.f, 1e-30f, 0.f, -0.f}) {
    for (float c2 : {1.f, 0.0123f, -2.5f, 1e20f, 0.f, -0.f}) {
      const rk_arith::Scaled2 s{c1, c2};
      check_equal(map_n(n, [&](size_t i) { return ref_fma(c1, a[i], ref_mul(c2, b[i])); }),
                  map_n(n, [&](size_t i) { return rk_arith::ax2(s, a[i], b[i]); }), "ax2 = fma(c1, a, c2*b)");
      check_equal(map_n(n, [&](size_t i) { return ref_fma(0.7f, c[i], ref_fma(c1, a[i], ref_mul(c2, b[i]))); }),
                  map_n(n, [&](size_t i) { return rk_arith::ax3(s, a[i], b[i], 0.7f, c[i]); }),
                  "ax3 = fma(c3, c, fma(c1, a, c2*b))");
    }
  }
  check_equal(map_n(n, [&](size_t i) { return ref_add(0.f, a[i]); }),
              map_n(n, [&](size_t i) { return rk_arith::onto_zero(a[i]); }), "onto_zero = (+0) + v");
  for (int m : {0, 1, 2, 7}) {
    const float sp = std::sqrt(static_cast<float>(m + 1)), sq = std::sqrt(static_cast<float>(m));
    for (float vt : {1.f, 0.0234f, 3.5f}) {
      check_equal(map_n(n, [&](size_t i) { return ref_fma(-ref_fma(sp, b[i], ref_mul(sq, c[i])), vt, a[i]); }),
                  map_n(n, [&](size_t i) { return rk_arith::flutter(a[i], b[i], sp, c[i], sq, vt); }),
                  "flutter = fma(-fma(sqrt(m+1), p, sqrt(m)*q), vt, r), m " + std::to_string(m));
    }
  }
  // the inputs tell the contraction variants apart, so ax2 is pinned to the base's, not only to a polynomial
  const Array other = map_n(n, [&](size_t i) { return ref_fma(0.0123f, b[i], ref_mul(0.25f, a[i])); });
  const Array pinned = map_n(n, [&](size_t i) { return rk_arith::ax2(rk_arith::Scaled2{0.25f, 0.0123f}, a[i], b[i]); });
  bool differ = false;
  for (size_t i = 0; i < n; i++) differ = differ || bits(other[i]) != bits(pinned[i]);
  ++checks;
  if (!differ) {
    ++failures;
    std::printf("FAIL: the inputs do not distinguish fma(c1, a, c2*b) from fma(c2, b, c1*a)\n");
  }
}

// ---- recipes against the base's calls
void check_rk4_partial(std::mt19937& rng, double dt, double adt)
{
  // G, Gnew after the NL add (nonlinear runs), L = linear_->rhs into Rhs, GRhs
  const std::vector<Array> in = inputs(4, 20000, rng);
  const Array &G = in[0], &L = in[1], &GnewNL = in[2], &GRhs = in[3];
  const size_t n = G.size();
  const double c = adt*dt;
  for (bool linear : {false, true}) {
    const std::string run = linear ? "linear" : "nonlinear";
    // base, ts_rk4.cu partial at f22faf31: [linear: Rhs = 0; Gnew = add_scaled(1, G, c, Rhs)]; Rhs = 0; Rhs = L;
    // Gnew = add_scaled(1, Gnew, c, Rhs); Rhs = add_scaled(1/c, Gnew, -1/c, G); stage 2: GRhs = add_scaled(dt/6, GRhs,
    // dt/3, Rhs) (advance:112); stage 3: GRhs = add_scaled(1, GRhs, dt/3, Rhs) (:134)
    const Array X = linear ? add_scaled(1., G, adt*dt, zeros(n)) : GnewNL;
    const Array Gnew = add_scaled(1., X, adt*dt, L);
    const Array R = add_scaled(1./(adt*dt), Gnew, -1./(adt*dt), G);
    const Array A_first = add_scaled(dt/6., GRhs, dt/3., R);
    const Array A = add_scaled(1., GRhs, dt/3., R);
    // fused (MomentsG::add_scaled_rebuild, add_scaled_rebuild_acc; ts_rk4.cu partial)
    const rk_arith::Scaled2 add = rk_arith::scaled2(1., c), rebuild = rk_arith::scaled2(1./c, -1./c);
    const auto x = [&](size_t i) { return linear ? rk_arith::copy_through_zero(add, G[i]) : GnewNL[i]; };
    check_equal(Gnew, map_n(n, [&](size_t i) { return rk_arith::stage_rebuild(add, x(i), L[i], rebuild, G[i]).q; }),
                "rk4 partial Gnew, " + run);
    check_equal(R, map_n(n, [&](size_t i) { return rk_arith::stage_rebuild(add, x(i), L[i], rebuild, G[i]).r; }),
                "rk4 partial stored derivative, " + run);
    for (bool first : {true, false}) {
      const rk_arith::Scaled2 acc = first ? rk_arith::scaled2(dt/6., dt/3.) : rk_arith::scaled2(1., dt/3.);
      check_equal(first ? A_first : A, map_n(n, [&](size_t i) {
                    return rk_arith::stage_rebuild_acc(add, x(i), L[i], rebuild, G[i], acc, GRhs[i]).r; }),
                  "rk4 partial accumulated derivative (" + std::string(first ? "stage 2" : "stage 3") + "), " + run);
      check_equal(Gnew, map_n(n, [&](size_t i) {
                    return rk_arith::stage_rebuild_acc(add, x(i), L[i], rebuild, G[i], acc, GRhs[i]).q; }),
                  "rk4 partial Gnew with the accumulation, " + run);
    }
  }
}

void check_rk4_final_linear(std::mt19937& rng, double dt)
{
  const std::vector<Array> in = inputs(3, 20000, rng);
  const Array &G = in[0], &GRhs = in[1], &L = in[2];
  const size_t n = G.size();
  // base, ts_rk4.cu advance at f22faf31, linear run: GStar = 0; G = add_scaled(1, G, 1, GRhs, dt/6, GStar); GStar = 0;
  // GStar = L; G = add_scaled(1, G, dt/6, GStar)
  const Array base = add_scaled(1., add_scaled(1., G, 1., GRhs, dt/6., zeros(n)), dt/6., L);
  const rk_arith::Scaled2 sum = rk_arith::scaled2(1., 1.), add = rk_arith::scaled2(1., dt/6.);
  const float c3 = static_cast<float>(dt/6.);
  check_equal(base, map_n(n, [&](size_t i) { return rk_arith::final_through_zero(sum, G[i], GRhs[i], c3, add, L[i]); }),
              "rk4 final update, linear");
}

void check_rk3(std::mt19937& rng, double dt)
{
  const std::vector<Array> in = inputs(4, 20000, rng);
  const Array &G = in[0], &Gq = in[1], &L = in[2], &GRhs1 = in[3];
  const size_t n = G.size();
  // stage 1, ts_rk3.cu at f22faf31: Gq1 = add_scaled(1, Gq1, dt/3, L) (partial:80); GRhs1 = add_scaled(1/(dt/3),
  // Gq1, -1/(dt/3), G) (advance:107)
  const double adt1 = 1./3.;
  const Array q1 = add_scaled(1., Gq, adt1*dt, L);
  const Array r1 = add_scaled(1./(adt1*dt), q1, -1./(adt1*dt), G);
  const rk_arith::Scaled2 add1 = rk_arith::scaled2(1., adt1*dt);
  const rk_arith::Scaled2 rebuild = rk_arith::scaled2(1./(adt1*dt), -1./(adt1*dt));
  check_equal(q1, map_n(n, [&](size_t i) { return rk_arith::stage_rebuild(add1, Gq[i], L[i], rebuild, G[i]).q; }),
              "rk3 stage 1 G_q1");
  check_equal(r1, map_n(n, [&](size_t i) { return rk_arith::stage_rebuild(add1, Gq[i], L[i], rebuild, G[i]).r; }),
              "rk3 stage 1 GRhs1");
  // stage 3: Gq1 = add_scaled(1, Gq1, 0.75 dt, L) (partial:80); G = add_scaled(1, Gq1, 0.25 dt, GRhs1) (advance:120)
  const Array g = add_scaled(1., add_scaled(1., Gq, 0.75*dt, L), 0.25*dt, GRhs1);
  const rk_arith::Scaled2 add3 = rk_arith::scaled2(1., 0.75*dt), fin = rk_arith::scaled2(1., 0.25*dt);
  check_equal(g, map_n(n, [&](size_t i) { return rk_arith::stage_final(add3, Gq[i], L[i], fin, GRhs1[i]); }),
              "rk3 stage 3 G");
}

void check_nl_fold(std::mt19937& rng, double dt)
{
  const std::vector<Array> in = inputs(2, 20000, rng);
  const Array &G0 = in[0], &v = in[1];
  const size_t n = G0.size();
  // rk3, rk4, k10 (dt/6), SSPx2 (1/sqrt(2)) and SSPx3 (pow(1/6, 1/3)) stage coefficients (timestepper.h), and 0
  for (double adt : {1./3., 2./3., 0.75, 0.5, 1., 1./6., 1./sqrt(2.), pow(1./6., 1./3.), 0.}) {
    const rk_arith::Scaled2 add = rk_arith::scaled2(1., adt*dt);
    // kx_forward_kernel stores Rhs = (+0) + v (R2CStore::onto_zero); Gnew = add_scaled(1, G, c, Rhs). FusedNL's stage
    // store, electrostatic and electromagnetic (C3 forms the A_par flutter in real space, inside v)
    const Array rhs = map_n(n, [&](size_t i) { return ref_add(0.f, v[i]); });
    check_equal(add_scaled(1., G0, adt*dt, rhs),
                map_n(n, [&](size_t i) { return rk_arith::nl_add_onto_zero(add, G0[i], v[i]); }),
                "NL add folded into kx_forward_kernel, adt " + std::to_string(adt));
  }
}

}  // namespace

int main()
{
  std::mt19937 rng(20261109);
  check_primitives(rng);
  for (double dt : {0.05, 0.0123456789, 1.7e-3, 0.5}) {
    for (double adt : {0.5, 1.}) check_rk4_partial(rng, dt, adt);
    check_rk4_final_linear(rng, dt);
    check_rk3(rng, dt);
    check_nl_fold(rng, dt);
  }
  std::printf("%s %d/%d\n", failures ? "FAIL" : "PASS", checks - failures, checks);
  return failures ? 1 : 0;
}
