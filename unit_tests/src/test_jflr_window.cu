// JflrWindow (perf item KER-07): rhs_linear reads its Laguerre coefficients from jflr_window instead of calling Jflr,
// JflrB and JflrA per term, which is correct only if the window's members are Jflr's values bit for bit.
//   WindowEqualsJflr: every l in [0, 32) at b in {0} and 1e-6 .. 1e4 (100 points per decade), plus the rescale fixtures
//     below: Jm2, Jm1, J, Jp1, JBm1, JB, JBp1 equal Jflr(l-2 .. l+1), JflrB(l-1 .. l+1) word for word. (The device
//     constant nl does not enter: it is read only under enforce_JL_0, which Jflr and JflrB leave false here.) JA is
//     JflrA's expression over the same words, but the two are compiled in different contexts and may contract the
//     three-term sum differently: JA must equal JflrA bitwise or within 2 gamma_3 sum|t_i| (+ 3 FLT_MIN for flushed
//     terms). Two seeded mutants must fail the same comparison: Jm1 and Jp1 swapped in the stored words (bitwise path),
//     and JA rebuilt on the host from the swapped words (tolerance path).
//   RescaleBranchFires: two fixture sets of large b, where Jflr carries J_scaled = J * 2^S with S > 0:
//     - l 56 .. 64, b 400 .. 430 pass the in-loop 2^64 rescale (host replay of log2 J_scaled = -125 + r +
//       sum_k log2(b/(2k))) but peak near 2^76, so their words do not depend on it;
//     - l 92, 96, 100 at b 480, 500, 520 depend on it: without the rescale J_scaled passes 2^128 and every J_l is
//       non-finite (fp32 emulation, ab/KER-07/review/emulation/rescale_overflow_fixture.out); with it, J_l is a normal
//       float within 3e-6 of the exact value (emulated worst 1.5e-6).
//     Every J_l of both sets must be a normal float within 3e-6 of the long-double J_l.
// Needs a GPU. CI builds it without running it (no GPU on the runner).
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <utility>
#include <vector>
#include "gtest/gtest.h"
#include "device_funcs.h"

namespace {

constexpr int kValues = 16; // per (l, b): 8 window values, then Jflr(l-2 .. l+1), JflrB(l-1 .. l+1), JflrA(l)
const char* const kNames[8] = {"Jm2", "Jm1", "J", "Jp1", "JBm1", "JB", "JBp1", "JA"};

__global__ void window_and_helpers(const int* ls, const float* bs, int n, float* out)
{
  const int i = blockIdx.x*blockDim.x + threadIdx.x;
  if (i >= n) return;
  const int l = ls[i];
  const float b = bs[i];
  const JflrWindow w = jflr_window(l, b);
  float* o = out + kValues*i;
  o[0] = w.Jm2; o[1] = w.Jm1; o[2] = w.J; o[3] = w.Jp1; o[4] = w.JBm1(); o[5] = w.JB(); o[6] = w.JBp1(); o[7] = w.JA();
  o[8] = Jflr(l-2, b); o[9] = Jflr(l-1, b); o[10] = Jflr(l, b); o[11] = Jflr(l+1, b);
  o[12] = JflrB(l-1, b); o[13] = JflrB(l, b); o[14] = JflrB(l+1, b); o[15] = JflrA(l, b);
}

struct Fixtures { std::vector<int> l; std::vector<float> b; };

Fixtures grid_fixtures()
{
  std::vector<float> bs = {0.f};
  for (int i = -600; i <= 400; i++) bs.push_back(static_cast<float>(std::pow(10.0, i/100.0)));
  Fixtures f;
  for (int l = 0; l < 32; l++)
    for (const float b : bs) { f.l.push_back(l); f.b.push_back(b); }
  return f;
}

// large-b fixtures: rescale_dependent selects the set whose J_l is non-finite without the in-loop rescale
Fixtures rescale_fixtures(const bool rescale_dependent)
{
  Fixtures f;
  if (rescale_dependent) {
    for (const int l : {92, 96, 100})
      for (const float b : {480.f, 500.f, 520.f}) { f.l.push_back(l); f.b.push_back(b); }
  } else {
    for (int l = 56; l <= 64; l++)
      for (const float b : {400.f, 410.f, 420.f, 430.f}) { f.l.push_back(l); f.b.push_back(b); }
  }
  return f;
}

std::vector<float> run(const Fixtures& f)
{
  const int n = static_cast<int>(f.l.size());
  int* d_l;
  float *d_b, *d_out;
  EXPECT_EQ(cudaMalloc(&d_l, n*sizeof(int)), cudaSuccess);
  EXPECT_EQ(cudaMalloc(&d_b, n*sizeof(float)), cudaSuccess);
  EXPECT_EQ(cudaMalloc(&d_out, static_cast<size_t>(n)*kValues*sizeof(float)), cudaSuccess);
  cudaMemcpy(d_l, f.l.data(), n*sizeof(int), cudaMemcpyHostToDevice);
  cudaMemcpy(d_b, f.b.data(), n*sizeof(float), cudaMemcpyHostToDevice);
  window_and_helpers<<<(n + 127)/128, 128>>>(d_l, d_b, n, d_out);
  EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  std::vector<float> out(static_cast<size_t>(n)*kValues);
  cudaMemcpy(out.data(), d_out, out.size()*sizeof(float), cudaMemcpyDeviceToHost);
  cudaFree(d_l); cudaFree(d_b); cudaFree(d_out);
  return out;
}

uint32_t bits(float x) { uint32_t u; std::memcpy(&u, &x, sizeof u); return u; }

// Mismatches of the window (out[16 i + q], q < 8) against the helpers (out[16 i + 8 + q]): bitwise for q < 7, and for
// JA bitwise or within the contraction bound of JflrA's three terms. report holds the first few.
struct Mismatches { long bitwise = 0, ja_bound = 0, ja_not_bitwise = 0; std::string report; };

Mismatches compare(const Fixtures& f, const std::vector<float>& out)
{
  const double gamma3 = 3*0x1p-24/(1 - 3*0x1p-24);
  Mismatches m;
  char line[200];
  for (size_t i = 0; i < f.l.size(); i++) {
    const float* o = &out[kValues*i];
    for (int q = 0; q < 7; q++)
      if (bits(o[q]) != bits(o[8 + q]) && m.bitwise++ < 5) {
        std::snprintf(line, sizeof line, "%s at l = %d, b = %g: window %a, helper %a\n", kNames[q], f.l[i], f.b[i],
                      o[q], o[8 + q]);
        m.report += line;
      }
    if (bits(o[7]) != bits(o[15])) {
      m.ja_not_bitwise++;
      const int l = f.l[i];
      const double terms = std::fabs(static_cast<double>(l)*o[9]) + std::fabs(2.0*l*o[10]) + std::fabs((l + 1.0)*o[11]);
      if (!(std::fabs(static_cast<double>(o[7]) - o[15]) <= 2*gamma3*terms + 3*FLT_MIN) && m.ja_bound++ < 5) {
        std::snprintf(line, sizeof line, "JA at l = %d, b = %g: window %a, JflrA %a, bound %g\n", l, f.b[i], o[7],
                      o[15], 2*gamma3*terms);
        m.report += line;
      }
    }
  }
  return m;
}

TEST(JflrWindow, WindowEqualsJflr)
{
  for (const Fixtures& f : {grid_fixtures(), rescale_fixtures(false), rescale_fixtures(true)}) {
    const std::vector<float> out = run(f);
    const Mismatches m = compare(f, out);
    EXPECT_EQ(m.bitwise, 0) << "window members that are not Jflr's/JflrB's words:\n" << m.report;
    EXPECT_EQ(m.ja_bound, 0) << "JA outside the contraction bound of JflrA:\n" << m.report;
    std::printf("%zu (l, b) fixtures: %ld bitwise mismatches; JA not bitwise at %ld, outside the bound at %ld\n",
                f.l.size(), m.bitwise, m.ja_not_bitwise, m.ja_bound);

    // seeded mutants: Jm1 and Jp1 swapped in the window's stored words (bitwise path), and JA rebuilt from the
    // swapped words, l J_{l+1} + 2l J_l + (l+1) J_{l-1} (tolerance path)
    std::vector<float> swapped = out, ja_swapped = out;
    for (size_t i = 0; i < f.l.size(); i++) {
      float* o = &swapped[kValues*i];
      std::swap(o[1], o[3]);
      const int l = f.l[i];
      ja_swapped[kValues*i + 7] = static_cast<float>(l*static_cast<double>(o[1]) + 2.0*l*o[2] + (l + 1.0)*o[3]);
    }
    EXPECT_GT(compare(f, swapped).bitwise, 0) << "the comparison does not detect Jm1 and Jp1 swapped";
    EXPECT_GT(compare(f, ja_swapped).ja_bound, 0) << "the JA tolerance does not detect JA over swapped words";
  }
}

TEST(JflrWindow, RescaleBranchFires)
{
  const Fixtures passing = rescale_fixtures(false);
  long fired = 0;
  for (size_t i = 0; i < passing.l.size(); i++) {
    // host replay of the scaled recurrence's exponent: J_scaled(0) = 2^(-125 + r), |r| <= 0.5 (S > 0 for b > ~173)
    const double mhb = -0.5*passing.b[i], t = mhb*1.4426950408889634, r = t - std::rint(t);
    ASSERT_GT(-125 - std::rint(t), 0) << "S = 0 at b = " << passing.b[i];
    double log2_j = -125 + r;
    bool crossed = false;
    for (int k = 1; k <= passing.l[i] + 1; k++) {
      log2_j += std::log2(-mhb/k);
      if (log2_j > 64 + 0.5) { crossed = true; break; } // half a bit clear of the threshold in fp32
    }
    fired += crossed;
  }
  EXPECT_GE(fired, 8) << "too few fixtures reach the 2^64 rescale";

  for (const bool rescale_dependent : {false, true}) {
    const Fixtures f = rescale_fixtures(rescale_dependent);
    const std::vector<float> out = run(f);
    for (size_t i = 0; i < f.l.size(); i++) {
      const int l = f.l[i];
      long double exact = std::exp(-0.5L*f.b[i]);
      for (int k = 1; k <= l; k++) exact *= -0.5L*f.b[i]/k;
      const float got = out[kValues*i + 2];
      EXPECT_TRUE(std::isfinite(got) && std::fabs(got) >= FLT_MIN) << "J_l = " << got << " at l = " << l << ", b = "
                                                                    << f.b[i];
      EXPECT_LE(std::fabs(static_cast<double>((got - exact)/exact)), 3e-6) << "l = " << l << ", b = " << f.b[i];
    }
  }
}

}
