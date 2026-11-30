#pragma once
// Limit of the ExB kx remap (FS-26). Each call of ExB_GK::flow_shear_shift advances kxstar by -ky*g_exb*dt
// (kxstar_phase_shift) and moves a mode by at most one kx slot (kx_shift). A row sheared by a full cell dkx = 1/x0 or
// more in one call can round across two cells: kxstar then drifts from its slot and the remap leaves the row.
// Plain C++ (no CUDA types) so that the limit is testable without a GPU.
#include <cmath>

// kx distance by which one call shears the fastest de-aliased ky row; the magnitude of kxstar_phase_shift's double product
inline double exb_kx_shear_per_call(float ky_max, float g_exb, double dt)
{
  return static_cast<double>(ky_max) * std::fabs(static_cast<double>(g_exb)) * dt;
}

// kx cell of the remap, as kxstar_phase_shift computes it
inline double exb_dkx(float x0) { return 1. / static_cast<double>(x0); }

// True when one call may move a mode by more than one kx cell. Equality fails too: kxstar = dkx/2 sheared by exactly dkx
// lands on -dkx/2, which rounds (half away from zero) two cells down.
inline bool exb_shear_exceeds_one_cell(float ky_max, float g_exb, double dt, float x0)
{
  return exb_kx_shear_per_call(ky_max, g_exb, dt) >= exb_dkx(x0);
}
