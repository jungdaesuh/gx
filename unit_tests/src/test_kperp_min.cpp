// CPU unit test of evolved_kperp_min and the evolved-mode counts (include/kperp_min.h, FS-43): the kperp_min that
// Grids::init_ks_and_coords passes to the omega_H term of the linear dt bound (linear.cu), from Grids::Nakx and Naky,
// which Grids forms with the same evolved_kx_count and evolved_ky_count. Oracle: the smallest |k| over the evolved
// modes, enumerated independently of the helpers with the dealiasing of unmasked() (device_funcs.cu):
// |ikx| <= (Nx-1)/3, 0 <= iky <= (Ny-1)/3, (0, 0) excluded; 0 when no mode is evolved. The wavenumber arrays have
// exactly Grids' sizes (Nx and 1 + Ny/2 entries) and the test is built with AddressSanitizer and UBSan, not recovering,
// so a read past either array fails. Grids: Nx and Ny in {1, 2, 3, 4} and a cyclone-sized grid, with dkx < dky,
// dkx > dky, and negative spacings (negative box lengths, invalid input: the bound is the smaller magnitude).
// Exit status 0 when every check passes; each failure prints one line.
#include "kperp_min.h"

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

// kx_h and ky_h as kInit fills them: kx = i dkx for i <= Nx/2, then negative; ky = j dky
std::vector<float> kx_grid(int nx, float dkx) {
  std::vector<float> k(nx);
  for (int i = 0; i < nx; i++) k[i] = (i <= nx/2 ? i : i - nx) * dkx;
  return k;
}
std::vector<float> ky_grid(int ny, float dky) {
  std::vector<float> k(1 + ny/2);
  for (int j = 0; j < 1 + ny/2; j++) k[j] = j * dky;
  return k;
}

double oracle(int nx, int ny, double dkx, double dky) {
  dkx = std::fabs(dkx);
  dky = std::fabs(dky);
  double best = 0.;
  for (int ikx = -(nx-1)/3; ikx <= (nx-1)/3; ikx++)
    for (int iky = 0; iky <= (ny-1)/3; iky++) {
      if (ikx == 0 && iky == 0) continue;
      const double k = std::sqrt((ikx*dkx)*(ikx*dkx) + (iky*dky)*(iky*dky));
      if (best == 0. || k < best) best = k;
    }
  return best;
}

}  // namespace

int main() {
  const float spacings[][2] = {{0.05f, 0.1f}, {0.2f, 0.1f}, {-0.05f, 0.1f}, {0.2f, -0.1f}, {-0.2f, 0.1f}};  // (dkx, dky)
  const int sizes[][2] = {{1,1},{1,2},{1,3},{1,4},{2,1},{2,2},{2,3},{2,4},{3,1},{3,2},{3,3},{3,4},
                          {4,1},{4,2},{4,3},{4,4},{1,22},{192,64}};
  for (const auto& d : spacings)
    for (const auto& s : sizes) {
      const int nx = s[0], ny = s[1];
      const int nakx = evolved_kx_count(nx);  // Grids::Nakx
      const int naky = evolved_ky_count(ny);  // Grids::Naky
      const std::vector<float> kx = kx_grid(nx, d[0]);
      const std::vector<float> ky = ky_grid(ny, d[1]);
      const float got = evolved_kperp_min(nakx, naky, kx.data(), ky.data());
      const double want = oracle(nx, ny, d[0], d[1]);
      check(static_cast<double>(got) == want,
            "Nx " + std::to_string(nx) + ", Ny " + std::to_string(ny) + ", dkx " + std::to_string(d[0]) +
            ": kperp_min " + std::to_string(got) + ", want " + std::to_string(want));
    }
  std::cout << checks - failures << " of " << checks << " checks passed\n";
  return failures == 0 ? 0 : 1;
}
