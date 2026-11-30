// kxstar_phase_shift: the ExB phase factor must be exp(i (kx_star - kx_slot) x) after every step, including steps on
// which kx_star crosses to a new grid point and the slot is remapped (the factor was stale on those steps before).
// CrossingStep: from t = 0, ky gamma_E dt shifts ky index 1 by 0.6 dkx and ky index 2 by 1.2 dkx, so every slot of
// both crosses to the neighbouring grid point. StillStep (dt/6 after it): shifts of 0.1 and 0.2 dkx, no crossing.
// The oracle is independent of the kernel's kx_star. The kernel moves a slot by at most one grid point per step, so
// it holds while kx_star ends every step within 1.5 dkx of its slot: |shift| < 1.5 dkx for a step that starts on the
// grid (here the crossing step, 1.2 dkx at most); the step after it starts within 0.4 dkx and shifts by 0.2 at most.
// Then the stored kx_star is kx(0) - ky gamma_E t moved back onto the slot, ikx dkx + dkx w(-ky gamma_E t/dkx),
// w(a) = a - round(a).
// Tolerances: 1e-12 dkx on kx_star (double arithmetic over two steps); 1e-5 on |phasefac - exp(i phase)| (the kernel
// forms the phase in float, |phase| <= pi).
#include <cmath>
#include <vector>
#include "gtest/gtest.h"
#include "device_funcs.h"
#include "worst_error.h"

namespace {

constexpr int Nx = 16, Ny = 16, Nyc = Ny/2 + 1;
constexpr float x0 = 10.f, y0 = 10.f, g_exb = 0.2f;

struct PhaseStep { cudaError_t err; int crossings; double worst_kxstar; double worst_phase; };

class ExBPhase : public ::testing::Test {
protected:
  void SetUp() override {
    setdev_constants(Nx, Ny, Nyc, 1, 1, 1, 1, 1, 1, 0, 1, 0, 1, 0, 1);
    for (int idy = 0; idy < Nyc; idy++) ky[idy] = idy/y0;
    for (int idx = 0; idx < Nx; idx++) x[idx] = 2.f*static_cast<float>(M_PI)*x0*idx/Nx;
    for (int idx = 0; idx < Nx; idx++) {
      const int ikx = idx < Nx/2 + 1 ? idx : idx - Nx;
      for (int idy = 0; idy < Nyc; idy++) { kxstar0[idy + Nyc*idx] = ikx*dkx; ikx_slot[idy + Nyc*idx] = ikx; }
    }
    cudaMalloc(&kxstar_d, sizeof(double)*Nx*Nyc); cudaMalloc(&new_d, sizeof(int)*Nx*Nyc); cudaMalloc(&old_d, sizeof(int)*Nx*Nyc);
    cudaMalloc(&ky_d, sizeof(float)*Nyc); cudaMalloc(&x_d, sizeof(float)*Nx);
    cudaMalloc(&pf_d, sizeof(cuComplex)*Nx*Nyc); cudaMalloc(&pfm_d, sizeof(cuComplex)*Nx*Nyc);
    cudaMemcpy(kxstar_d, kxstar0.data(), sizeof(double)*Nx*Nyc, cudaMemcpyHostToDevice);
    cudaMemcpy(new_d, ikx_slot.data(), sizeof(int)*Nx*Nyc, cudaMemcpyHostToDevice);
    cudaMemcpy(old_d, ikx_slot.data(), sizeof(int)*Nx*Nyc, cudaMemcpyHostToDevice);
    cudaMemcpy(ky_d, ky.data(), sizeof(float)*Nyc, cudaMemcpyHostToDevice);
    cudaMemcpy(x_d, x.data(), sizeof(float)*Nx, cudaMemcpyHostToDevice);
  }

  void TearDown() override {
    cudaFree(kxstar_d); cudaFree(new_d); cudaFree(old_d); cudaFree(ky_d); cudaFree(x_d); cudaFree(pf_d); cudaFree(pfm_d);
  }

  // One kernel step of length step_dt ending at time t; the worst kx_star and phase-factor errors and the number of
  // crossings over ky indices 1 and 2.
  PhaseStep step(double step_dt, double t) {
    kxstar_phase_shift<<<kxstar_phase_shift_grid(Nx, Nyc), kxstar_phase_shift_block(Nx, Nyc)>>>(kxstar_d, new_d, old_d, ky_d, x_d, pf_d, pfm_d, g_exb, step_dt, x0, true);
    PhaseStep s = {cudaDeviceSynchronize(), 0, 0., 0.};
    std::vector<double> kxstar(Nx*Nyc);
    std::vector<int> kxbar_new(Nx*Nyc), kxbar_old(Nx*Nyc);
    std::vector<cuComplex> pf(Nx*Nyc);
    cudaMemcpy(kxstar.data(), kxstar_d, sizeof(double)*Nx*Nyc, cudaMemcpyDeviceToHost);
    cudaMemcpy(kxbar_new.data(), new_d, sizeof(int)*Nx*Nyc, cudaMemcpyDeviceToHost);
    cudaMemcpy(kxbar_old.data(), old_d, sizeof(int)*Nx*Nyc, cudaMemcpyDeviceToHost);
    cudaMemcpy(pf.data(), pf_d, sizeof(cuComplex)*Nx*Nyc, cudaMemcpyDeviceToHost);
    for (int idy = 1; idy <= 2; idy++) {
      for (int idx = 0; idx < Nx; idx++) {
        const int i = idy + Nyc*idx;
        // the slot is fixed: on a crossing the fields shift by one grid point and kx_star moves back by one dkx
        const double shift = -static_cast<double>(ky[idy])*static_cast<double>(g_exb)*t/dkx;
        const double kxstar_expected = (ikx_slot[i] + shift - std::round(shift))*dkx;
        keep_worst(s.worst_kxstar, std::fabs(kxstar[i] - kxstar_expected)/dkx);
        const double phase = (kxstar_expected - ikx_slot[i]*dkx)*x[idx];
        keep_worst(s.worst_phase, std::hypot(pf[i].x - std::cos(phase), pf[i].y - std::sin(phase)));
        s.crossings += kxbar_new[i] != kxbar_old[i];
      }
    }
    return s;
  }

  const double dkx = 1./static_cast<double>(x0);
  std::vector<float> ky = std::vector<float>(Nyc), x = std::vector<float>(Nx);
  std::vector<double> kxstar0 = std::vector<double>(Nx*Nyc);
  std::vector<int> ikx_slot = std::vector<int>(Nx*Nyc);
  double* kxstar_d; int *new_d, *old_d; float *ky_d, *x_d; cuComplex *pf_d, *pfm_d;
};

}  // namespace

TEST_F(ExBPhase, CrossingThenStillStep) {
  const double dt = 0.6*dkx/(ky[1]*static_cast<double>(g_exb));  // ky index 1 moves by 0.6 dkx in one step
  const PhaseStep crossing = step(dt, dt);
  ASSERT_EQ(crossing.err, cudaSuccess) << cudaGetErrorString(crossing.err);
  EXPECT_EQ(crossing.crossings, 2*Nx);
  EXPECT_LT(crossing.worst_kxstar, 1e-12) << "kx_star on the crossing step, in units of dkx";
  EXPECT_LT(crossing.worst_phase, 1e-5) << "phase factor on the crossing step";
  const PhaseStep still = step(dt/6, dt + dt/6);
  ASSERT_EQ(still.err, cudaSuccess) << cudaGetErrorString(still.err);
  EXPECT_EQ(still.crossings, 0);
  EXPECT_LT(still.worst_kxstar, 1e-12) << "kx_star on the step after the crossing, in units of dkx";
  EXPECT_LT(still.worst_phase, 1e-5) << "phase factor on the step after the crossing";
}
