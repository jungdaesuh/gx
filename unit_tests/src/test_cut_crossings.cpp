// CPU test of Geometric_coefficients::get_cut_crossings (vmec_c module, patch 16, review K59): a cut level that the
// sampled function reaches exactly on a sample is counted once, at the end of the piece arriving at it, whether that
// piece rises or falls. Samples f = 4 - theta and f = theta on theta = -4..4 (step 1): the falling side reaches 3, 2, 1
// on the samples at theta = 1, 2, 3 (4 at theta = 0 is the centre and is left out), the rising side 1, 2, 3, 4 at
// theta = 1, 2, 3, 4. The rule before K59, levels in (lo, hi], dropped the falling ones. Built by unit_tests/Makefile
// against the module objects of `make geometry_modules/vmec/convert_VMEC_to_GX`. Exit status 0 when every check passes.
#include <cmath>
#include <cstdio>
#include <vector>
#include "geometric_coefficients.h"

namespace {

int check(const char* name, const std::vector<Geometric_coefficients::Cut_crossing>& got,
          const std::vector<double>& theta_expected, const std::vector<double>& level_expected)
{
  bool ok = got.size() == theta_expected.size();
  for (size_t i = 0; ok && i < got.size(); i++)
    ok = std::abs(got[i].theta - theta_expected[i]) < 1e-12 && got[i].level == level_expected[i];
  std::printf("%-26s %s: got", name, ok ? "PASS" : "FAIL");
  for (const auto& c : got) std::printf(" (%g, %g)", c.theta, c.level);
  std::printf("\n");
  return ok ? 0 : 1;
}

}  // namespace

int main()
{
  std::vector<double> theta, falling, rising;
  for (int i = -4; i <= 4; i++) { theta.push_back(i); falling.push_back(4. - i); rising.push_back(i); }
  int failures = 0;
  failures += check("falling, theta > 0", Geometric_coefficients::get_cut_crossings(theta, falling, true, +1),
                    {1., 2., 3.}, {3., 2., 1.});
  failures += check("rising, theta > 0", Geometric_coefficients::get_cut_crossings(theta, rising, true, +1),
                    {1., 2., 3., 4.}, {1., 2., 3., 4.});
  // theta < 0 is searched on the mirrored line: f(-theta) = 4 + theta' rises there, theta' = -theta
  failures += check("falling line, theta < 0", Geometric_coefficients::get_cut_crossings(theta, falling, true, -1),
                    {-1., -2., -3., -4.}, {5., 6., 7., 8.});
  failures += check("rising line, theta < 0", Geometric_coefficients::get_cut_crossings(theta, rising, true, -1),
                    {-1., -2., -3., -4.}, {-1., -2., -3., -4.});
  return failures;
}
