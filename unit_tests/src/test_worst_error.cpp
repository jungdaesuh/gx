// CPU unit test of keep_worst (worst_error.h), the reduction of test_exb_phase's kx_star and phase-factor errors:
//   a NaN first, in the middle or last leaves the worst error NaN (std::fmax, or !(err <= worst), returns a finite
//   value for some of these, so a NaN-writing kernel would pass); finite errors give their maximum, exactly.
// Exit status 0 when every check passes; each failure prints one line.
#include "worst_error.h"

#include <cmath>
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

double reduce(const std::vector<double>& errs) {
  double worst = 0.;
  for (const double e : errs) keep_worst(worst, e);
  return worst;
}

}  // namespace

int main() {
  const double nan = std::nan("");
  check(std::isnan(reduce({nan, 1e-15, 2e-15})), "NaN first is kept");
  check(std::isnan(reduce({1e-15, nan, 2e-15})), "NaN in the middle is kept");
  check(std::isnan(reduce({1e-15, 2e-15, nan})), "NaN last is kept");
  check(!(reduce({1e-15, nan, 2e-15}) < 1e-12), "a NaN fails the bound worst < 1e-12");
  check(reduce({1e-15, 3e-13, 2e-15}) == 3e-13, "finite errors give their maximum");
  check(reduce({}) == 0., "no error gives 0");
  std::cout << (failures ? "FAIL: " : "PASS: ") << checks - failures << "/" << checks << " checks\n";
  return failures ? 1 : 0;
}
