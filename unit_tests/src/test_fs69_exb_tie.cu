// GPU test for FS-69 (gx-notes ab/FS-69): the ExB kx remap (kxstar_phase_shift, then kx_shift) moves each ky row as a
// whole, by one slot on the call its shear passes a half-way point, keeps every access in its compact row, and loses
// or duplicates no mode.
// Each case runs remap calls on one GPU as ExB_GK::flow_shear_shift does (kxstar_phase_shift on the (Nyc, Nx) tables
// with its launch helpers, then kx_shift of a compact Naky x Nakx x Nz x nlm array: Nz = 3 z planes, nlm = 5 (l, m)
// planes, two rows per block staged in shared memory, or read from a pre-launch copy), from kxstar = kx (kInit's float
// kx = ikx/x0, here divided on the host) unless seeded. Every element holds (row id + 1, its compact slot + 1), and
// guards of sentinels lie before and after the array. After every call the checks of fs69_exb_tie_checks.h: the
// tables (old the slot's kx, new that or the next along the shear, every slot of a ky row alike, active kxstar within
// tolerance of its cell), the field (guards intact, no foreign value, the rows of one ky alike, ky = 0 untouched), the
// content against the exact integer row model, the crossing count against the continuous shear, and on the split
// decks the witness that round 1's per-slot rule splits a row there.
// Cases (each at g_exb and -g_exb, both kx_shift paths):
//   Nakx1Tie        nx 3, ny 4, x0 = y0 = g_exb = 1, dt 0.5 (gx-a2's deck, Nakx = 1): the kx = 0 slot is also the
//                   edge; a5e416cc reads compact slot 1 and writes slot 2 of its one-slot row (exact deck);
//   Kx0Tie          nx 16, ny 4, dt 0.25 (Nakx 11): every slot of the row lands on a half-way point every other call;
//                   a5e416cc moves the slots on one side of kx = 0 a call early (exact deck);
//   EdgeTie         nx 4, ny 4, dt 0.5 + 2^-53 (Nakx 3): kx = -1 lands on -3/2 by rounding while 0 and +1 cross:
//                   round 1 splits the row (Grok's deck); a5e416cc relabels the edge slot kxmax + 1;
//   CellEdgeSeed    nx 4, ny 4, kxstar seeded at (ikx + sign(g_exb)/2) dkx, the state a tie correction leaves, and a
//                   step of 2^-60 that does not change it: no crossing; a5e416cc relabels every slot one up;
//   CodexSplit      nx 4, ny 4, x0 10, y0 = g_exb = 1, dt float(0.05) (Codex's deck): on call 1 the slots
//                   (-1, 0, +1) cross (yes, yes, no) under the per-slot rule, contents (A, B, C) -> (B, B, 0);
//   MaskedRowStep   nx 4, ny 4, x0 = y0 = g_exb = 1, dt float(0.8): the masked ky = 2 row moves 1.6 cells a call
//                   (Codex's masked row); the active row's content and timing hold;
//   NearEdgeFullStep nx 16, kxstar seeded at (ikx - sign(g_exb)/2) dkx (a kept tie), steps of nextafter(1, 0) cells:
//                   round 1 leaves slots a cell and more outside their cell and splits the row (Claude's A2, Grok's);
//   CycExbLong      the cyc_exb grid (nx 192, ny 64, x0 28.051058, y0 28.200001, g_exb 0.1), fixed dt 2.424e-2, 700
//                   calls: round 1's per-slot rule splits ky row 13 at call 654 (Claude's A1).
// The predictions for the unfixed remap, round 1 and every mutant are the host dry run's
// (ab/FS-69/checks/test_dryrun_r2.out). Own main; one GPU.
#include <mpi.h>

#include <vector>

#include "gtest/gtest.h"
#include "device_funcs.h"
#include "fs69_exb_tie_checks.h"

namespace {

void run_case(const fs69::Case& c, bool staged)
{
  const fs69::Setup<cuComplex> u(c);
  setdev_constants(u.nx, u.ny, u.nyc, fs69::kNz, 1, 1, 1, 1, 1, 0, 1, 0, 1, 0, 1);

  double* kxstar_d = nullptr;
  int *new_d = nullptr, *old_d = nullptr;
  float *ky_d = nullptr, *x_d = nullptr;
  cuComplex *pf_d = nullptr, *pfm_d = nullptr, *buf_d = nullptr, *copy_d = nullptr;
  ASSERT_EQ(cudaMalloc(&kxstar_d, sizeof(double)*u.kxstar.size()), cudaSuccess);
  ASSERT_EQ(cudaMalloc(&new_d, sizeof(int)*u.table.size()), cudaSuccess);
  ASSERT_EQ(cudaMalloc(&old_d, sizeof(int)*u.table.size()), cudaSuccess);
  ASSERT_EQ(cudaMalloc(&ky_d, sizeof(float)*u.nyc), cudaSuccess);
  ASSERT_EQ(cudaMalloc(&x_d, sizeof(float)*u.nx), cudaSuccess);
  ASSERT_EQ(cudaMalloc(&pf_d, sizeof(cuComplex)*u.kxstar.size()), cudaSuccess);
  ASSERT_EQ(cudaMalloc(&pfm_d, sizeof(cuComplex)*u.kxstar.size()), cudaSuccess);
  ASSERT_EQ(cudaMalloc(&buf_d, sizeof(cuComplex)*u.n_buf), cudaSuccess);
  ASSERT_EQ(cudaMalloc(&copy_d, sizeof(cuComplex)*u.total), cudaSuccess);
  cudaMemcpy(kxstar_d, u.kxstar.data(), sizeof(double)*u.kxstar.size(), cudaMemcpyHostToDevice);
  cudaMemcpy(new_d, u.table.data(), sizeof(int)*u.table.size(), cudaMemcpyHostToDevice);
  cudaMemcpy(old_d, u.table.data(), sizeof(int)*u.table.size(), cudaMemcpyHostToDevice);
  cudaMemcpy(ky_d, u.ky.data(), sizeof(float)*u.nyc, cudaMemcpyHostToDevice);
  cudaMemcpy(x_d, u.x.data(), sizeof(float)*u.nx, cudaMemcpyHostToDevice);
  cudaMemcpy(buf_d, u.init.data(), sizeof(cuComplex)*u.n_buf, cudaMemcpyHostToDevice);
  cuComplex* a_d = buf_d + fs69::kGuard;

  // the launches of ExB_GK (exb.cu): kxstar_phase_shift's helpers; shift_grid(nlm), here with blocks of
  // (32, kRowsPerBlock) rows, staged or read from the copy
  const dim3 block_xy = kxstar_phase_shift_block(u.nx, u.nyc), grid_xy = kxstar_phase_shift_grid(u.nx, u.nyc);
  const dim3 block_shift(32, fs69::kRowsPerBlock), grid_shift(u.naky, fs69::kNz, 1 + (fs69::kNlm - 1)/fs69::kRowsPerBlock);
  const size_t smem = staged ? sizeof(cuComplex)*fs69::kRowsPerBlock*u.nakx : 0;

  fs69::Failures f;
  fs69::Tracker k(c, u);
  std::vector<double> kxstar = u.kxstar;
  std::vector<int> knew(u.table.size()), kold(u.table.size());
  std::vector<cuComplex> buf(u.n_buf);
  for (int call = 1; call <= c.calls; call++) {
    fs69::before_call(c, u, call, kxstar, k);
    if (!staged) cudaMemcpy(copy_d, a_d, sizeof(cuComplex)*u.total, cudaMemcpyDeviceToDevice);
    kxstar_phase_shift<<<grid_xy, block_xy>>>(kxstar_d, new_d, old_d, ky_d, x_d, pf_d, pfm_d, c.g, c.dt, c.x0, true);
    kx_shift<<<grid_shift, block_shift, smem>>>(a_d, staged ? nullptr : copy_d, fs69::kNlm, new_d, old_d, c.g);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess) << c.name << " call " << call;
    cudaMemcpy(kxstar.data(), kxstar_d, sizeof(double)*kxstar.size(), cudaMemcpyDeviceToHost);
    cudaMemcpy(knew.data(), new_d, sizeof(int)*knew.size(), cudaMemcpyDeviceToHost);
    cudaMemcpy(kold.data(), old_d, sizeof(int)*kold.size(), cudaMemcpyDeviceToHost);
    cudaMemcpy(buf.data(), buf_d, sizeof(cuComplex)*u.n_buf, cudaMemcpyDeviceToHost);
    fs69::check_call(c, u, call, kxstar, knew, kold, buf, k, f);
  }
  EXPECT_EQ(f.total(), 0) << c.name << " g " << c.g << (staged ? " (staged)" : " (copy)") << ": " << f.summary();
  cudaFree(kxstar_d); cudaFree(new_d); cudaFree(old_d); cudaFree(ky_d); cudaFree(x_d); cudaFree(pf_d);
  cudaFree(pfm_d); cudaFree(buf_d); cudaFree(copy_d);
}

void run_case_named(const char* name)
{
  for (fs69::Case c : fs69::cases()) {
    if (std::string(c.name) != name) continue;
    for (const float g : {c.g, -c.g}) {
      c.g = g;
      for (const bool staged : {true, false}) run_case(c, staged);
    }
  }
}

}  // namespace

TEST(Fs69ExbTie, Nakx1Tie) { run_case_named("Nakx1Tie"); }
TEST(Fs69ExbTie, Kx0Tie) { run_case_named("Kx0Tie"); }
TEST(Fs69ExbTie, EdgeTie) { run_case_named("EdgeTie"); }
TEST(Fs69ExbTie, CellEdgeSeed) { run_case_named("CellEdgeSeed"); }
TEST(Fs69ExbTie, CodexSplit) { run_case_named("CodexSplit"); }
TEST(Fs69ExbTie, MaskedRowStep) { run_case_named("MaskedRowStep"); }
TEST(Fs69ExbTie, NearEdgeFullStep) { run_case_named("NearEdgeFullStep"); }
TEST(Fs69ExbTie, CycExbLong) { run_case_named("CycExbLong"); }

int main(int argc, char* argv[])
{
  ::testing::InitGoogleTest(&argc, argv);
  MPI_Init(&argc, &argv);
  const int status = RUN_ALL_TESTS();
  MPI_Finalize();
  return status;
}
