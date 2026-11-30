// GPU 0-ULP bitwise oracle test for perf item M4 (U7-05, narrow GOldMoments m = 0, 1 snapshot):
//   1. Two-species kinetic electromagnetic GK (Nm = 8, Nl = 4, fapar = 1, fbpar = 1, beta = 0.01):
//      compares TurbulentHeatingDiagnostic + GOldMoments across multiple Diagnostics_GK::loop steps bit-for-bit (0 ULP)
//      against a reference turbulent_heating_summand oracle backed by full MomentsG snapshots (G_old_ref[is]->copyFrom)
//      whose m < 0 and m >= 2 Hermite planes are poisoned with quiet_NaN().
//   2. Multi-rank Hermite split with nhermite = 4, nprocs = 2 (iproc = 0 => m_lo = 0, Nm = 2, m_ghost = 2, 4 in-bounds
//      planes from g0.G() so HeatFluxDiagnostic's M = 0..3 reads stay strictly in-bounds): verifies end-to-end
//      Diagnostics_GK::loop NetCDF TurbulentHeating_st and per-mode summands at 0 ULP on rank 0, and verifies rank 1
//      (m_lo = 2) is inactive (0 GOldMoments bytes) and completes Diagnostics_GK::loop with zero CUDA errors.
//   3. Multi-rank Hermite split with nhermite = 2, nprocs = 2 (iproc = 0 => m_lo = 0, Nm = 1, m_ghost = 2, 3 in-bounds
//      planes from g0.G() with global m = 1 in upper ghost Gm(1)): verifies Diagnostics_GK::loop snapshot capture at
//      counter = 0 (nwrite = 2) and exercises TurbulentHeatingDiagnostic directly (without launching 4-plane
//      HeatFluxDiagnostic) for 0-ULP NetCDF TurbulentHeating_st and per-mode parity against MomentsG::copyFrom, plus
//      rank 1 (m_lo = 1) inactive Diagnostics_GK::loop coverage.
//
// Interposes NCCL communicator setup so 1-GPU mpirun -n 1 exercises both nprocs = 1 and Hermite-split nprocs = 2.
#include <unistd.h>
#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <system_error>
#include <vector>
#include "gtest/gtest.h"
#include "mpi.h"
#include "netcdf.h"
#include "parameters.h"
#include "grids.h"
#include "geometry.h"
#include "fields.h"
#include "moments.h"
#include "../../include/diagnostics.h"
#include "ncdf.h"
#include "reductions.h"
#include "device_funcs.h"

#if !defined(__CUDA_ARCH__) && !defined(__HIP_DEVICE_COMPILE__)
namespace {

uintptr_t g_fake_nccl_comm = 0x40000;

size_t nccl_elem_bytes(ncclDataType_t datatype)
{
  switch (datatype) {
  case ncclInt8:
  case ncclUint8:
    return 1;
  case ncclFloat16:
#if defined(NCCL_VERSION_CODE) && NCCL_VERSION_CODE >= 21000
  case ncclBfloat16:
#endif
    return 2;
  case ncclInt32:
  case ncclUint32:
  case ncclFloat32:
    return 4;
  case ncclInt64:
  case ncclUint64:
  case ncclFloat64:
    return 8;
  default:
    return 4;
  }
}

}  // namespace

extern "C" {

ncclResult_t ncclGetUniqueId(ncclUniqueId* uniqueId)
{
  if (uniqueId) *uniqueId = ncclUniqueId{};
  return ncclSuccess;
}

ncclResult_t ncclCommInitRank(ncclComm_t* comm, int, ncclUniqueId, int)
{
  g_fake_nccl_comm += 8;
  *comm = reinterpret_cast<ncclComm_t>(g_fake_nccl_comm);
  return ncclSuccess;
}

#ifdef NCCL_CONFIG_INITIALIZER
ncclResult_t ncclCommInitRankConfig(ncclComm_t* comm, int, ncclUniqueId, int, ncclConfig_t*)
{
  g_fake_nccl_comm += 8;
  *comm = reinterpret_cast<ncclComm_t>(g_fake_nccl_comm);
  return ncclSuccess;
}
#endif

#ifdef NCCL_SPLIT_NOCOLOR
ncclResult_t ncclCommSplit(ncclComm_t, int color, int, ncclComm_t* newcomm, ncclConfig_t*)
{
  if (color == NCCL_SPLIT_NOCOLOR) {
    *newcomm = nullptr;
    return ncclSuccess;
  }
  g_fake_nccl_comm += 8;
  *newcomm = reinterpret_cast<ncclComm_t>(g_fake_nccl_comm);
  return ncclSuccess;
}
#endif

ncclResult_t ncclCommDestroy(ncclComm_t) { return ncclSuccess; }
ncclResult_t ncclGroupStart() { return ncclSuccess; }
ncclResult_t ncclGroupEnd() { return ncclSuccess; }
ncclResult_t ncclSend(const void*, size_t, ncclDataType_t, int, ncclComm_t, cudaStream_t) { return ncclSuccess; }
ncclResult_t ncclRecv(void*, size_t, ncclDataType_t, int, ncclComm_t, cudaStream_t) { return ncclSuccess; }

ncclResult_t ncclAllReduce(const void* sendbuff, void* recvbuff, size_t count, ncclDataType_t datatype, ncclRedOp_t,
                           ncclComm_t, cudaStream_t stream)
{
  if (sendbuff != recvbuff && sendbuff != nullptr && recvbuff != nullptr && count > 0) {
    checkCuda(cudaMemcpyAsync(recvbuff, sendbuff, count * nccl_elem_bytes(datatype), cudaMemcpyDeviceToDevice, stream));
  }
  return ncclSuccess;
}

ncclResult_t ncclBroadcast(const void* sendbuff, void* recvbuff, size_t count, ncclDataType_t datatype, int,
                           ncclComm_t, cudaStream_t stream)
{
  if (sendbuff != recvbuff && sendbuff != nullptr && recvbuff != nullptr && count > 0) {
    checkCuda(cudaMemcpyAsync(recvbuff, sendbuff, count * nccl_elem_bytes(datatype), cudaMemcpyDeviceToDevice, stream));
  }
  return ncclSuccess;
}

}  // extern "C"
#endif  // !__CUDA_ARCH__ && !__HIP_DEVICE_COMPILE__

namespace {

class DeckFile {
 public:
  explicit DeckFile(const std::string& body)
  {
    std::string dir_template = (std::filesystem::temp_directory_path() / "gx_test_m4g_XXXXXX").string();
    if (mkdtemp(dir_template.data()) == nullptr)
      throw std::system_error(errno, std::generic_category(), "mkdtemp " + dir_template);
    dir_ = dir_template;
    stem_ = (dir_ / "deck").string();
    std::ofstream deck(stem_ + ".in");
    deck << body;
    deck.close();
    if (deck.fail()) {
      std::filesystem::remove_all(dir_);
      throw std::runtime_error("could not write deck " + stem_ + ".in");
    }
  }
  ~DeckFile() { std::filesystem::remove_all(dir_); }
  char* name() { return stem_.data(); }
  std::string out_nc_path() const { return stem_ + ".out.nc"; }

 private:
  std::filesystem::path dir_;
  std::string stem_;
};

std::string make_gpu_deck(int nx, int ny, int nz, int nl, int nm, int nspecies, int nwrite)
{
  std::string sp_block;
  if (nspecies == 1) {
    sp_block =
        "[species]\n z = [1.0]\n mass = [1.0]\n dens = [1.0]\n temp = [1.0]\n"
        " tprim = [2.5]\n fprim = [0.9]\n vnewk = [0.01]\n type = [\"ion\"]\n"
        "[Boltzmann]\n add_Boltzmann_species = true\n Boltzmann_type = \"electrons\"\n tau_fac = 1.0\n";
  } else {
    sp_block =
        "[species]\n z = [1.0, -1.0]\n mass = [1.0, 2.7e-4]\n dens = [1.0, 1.0]\n temp = [1.0, 1.0]\n"
        " tprim = [2.5, 2.2]\n fprim = [0.9, 0.9]\n vnewk = [0.01, 0.01]\n type = [\"ion\", \"electron\"]\n"
        "[Boltzmann]\n add_Boltzmann_species = false\n"
        "[Physics]\n beta = 0.01\n fapar = 1.0\n fbpar = 1.0\n";
  }
  return std::string("[Dimensions]\n") +
         " ntheta = " + std::to_string(nz) + "\n nperiod = 1\n" +
         " ny = " + std::to_string(ny) + "\n nx = " + std::to_string(nx) + "\n" +
         " nhermite = " + std::to_string(nm) + "\n nlaguerre = " + std::to_string(nl) +
         "\n nspecies = " + std::to_string(nspecies) + "\n"
         "[Domain]\n y0 = 10.0\n x0 = 10.0\n boundary = \"linked\"\n"
         "[Time]\n dt = 0.04\n nstep = 10\n t_max = 10.0\n"
         "[Initialization]\n"
         "[Forcing]\n"
         "[Geometry]\n geo_option = \"s-alpha\"\n qinp = 1.4\n shat = 0.8\n" +
         sp_block +
         "[Diagnostics]\n nwrite = " + std::to_string(nwrite) +
         "\n fluxes = true\n omega = false\n fields = false\n moments = false\n free_energy = false\n";
}

// Fills lower ghost planes (m_local < 0) with quiet_NaN() and m_local >= 0 planes with deterministic finite values
// (keeping m >= 2 finite on active G so HeatFluxDiagnostic inside Diagnostics_GK::loop stays finite).
void fill_deterministic_state(MomentsG* g, const Grids& grids, int step_seed, int is_seed)
{
  const size_t plane_elems = element_count(grids.NakyNakxNz, grids.Nl);
  const int total_planes = grids.Nm + 2 * grids.m_ghost;
  const size_t total = plane_elems * static_cast<size_t>(total_planes);
  const float qnan = std::numeric_limits<float>::quiet_NaN();
  std::vector<cuComplex> h(total);
  for (int p = 0; p < total_planes; ++p) {
    const int m_local = p - grids.m_ghost;
    for (size_t k = 0; k < plane_elems; ++k) {
      const size_t i = static_cast<size_t>(p) * plane_elems + k;
      if (m_local < 0) {
        h[i] = make_cuComplex(qnan, qnan);
      } else {
        const float a = 0.13f * std::sin(0.017f * static_cast<float>(i + 31 * step_seed + 97 * is_seed));
        const float b = 0.11f * std::cos(0.023f * static_cast<float>(i + 19 * step_seed + 53 * is_seed));
        h[i] = make_cuComplex(a, b);
      }
    }
  }
  checkCuda(cudaMemcpy(g->Gghost(), h.data(), total * sizeof(cuComplex), cudaMemcpyHostToDevice));
}

// Poisons every plane outside global m in {0, 1} in the full MomentsG reference snapshot with quiet_NaN(), proving
// turbulent_heating_summand never reads g_old at m < 0 or m >= 2.
void poison_g_old_ref_outside_m01(MomentsG* g_old_ref, const Grids& grids)
{
  const size_t plane_elems = element_count(grids.NakyNakxNz, grids.Nl);
  const int total_planes = grids.Nm + 2 * grids.m_ghost;
  const float qnan = std::numeric_limits<float>::quiet_NaN();
  const std::vector<cuComplex> nan_plane(plane_elems, make_cuComplex(qnan, qnan));
  for (int p = 0; p < total_planes; ++p) {
    const int m_global = grids.m_lo + (p - grids.m_ghost);
    if (m_global < 0 || m_global >= 2) {
      checkCuda(cudaMemcpy(g_old_ref->Gghost() + static_cast<size_t>(p) * plane_elems, nan_plane.data(),
                           plane_elems * sizeof(cuComplex), cudaMemcpyHostToDevice));
    }
  }
}

void fill_deterministic_fields(Fields* f, const Grids& grids, int step_seed)
{
  const size_t n = static_cast<size_t>(grids.NakyNakxNz);
  std::vector<cuComplex> h_phi(n), h_apar(n), h_bpar(n);
  for (size_t i = 0; i < n; ++i) {
    h_phi[i] = make_cuComplex(0.07f * std::cos(0.03f * (i + 7 * step_seed)),
                              0.05f * std::sin(0.02f * (i + 11 * step_seed)));
    h_apar[i] = make_cuComplex(0.04f * std::sin(0.04f * (i + 13 * step_seed)),
                               -0.03f * std::cos(0.05f * (i + 17 * step_seed)));
    h_bpar[i] = make_cuComplex(-0.02f * std::cos(0.06f * (i + 23 * step_seed)),
                               0.06f * std::sin(0.01f * (i + 29 * step_seed)));
  }
  checkCuda(cudaMemcpy(f->phi, h_phi.data(), n * sizeof(cuComplex), cudaMemcpyHostToDevice));
  checkCuda(cudaMemcpy(f->apar, h_apar.data(), n * sizeof(cuComplex), cudaMemcpyHostToDevice));
  checkCuda(cudaMemcpy(f->bpar, h_bpar.data(), n * sizeof(cuComplex), cudaMemcpyHostToDevice));
}

struct NcFileGuard {
  int ncid = -1;
  ~NcFileGuard()
  {
    if (ncid >= 0) nc_close(ncid);
  }
};

std::vector<uint32_t> read_turbulent_heating_st_bits(const std::string& path, size_t expected_len)
{
  NcFileGuard guard;
  int grp = -1, varid = -1, ndims = 0;
  if (nc_open(path.c_str(), NC_NOWRITE, &guard.ncid) != NC_NOERR)
    throw std::runtime_error("nc_open failed: " + path);
  if (nc_inq_ncid(guard.ncid, "Diagnostics", &grp) != NC_NOERR)
    throw std::runtime_error("nc_inq_ncid Diagnostics failed");
  if (nc_inq_varid(grp, "TurbulentHeating_st", &varid) != NC_NOERR)
    throw std::runtime_error("TurbulentHeating_st missing");
  if (nc_inq_varndims(grp, varid, &ndims) != NC_NOERR || ndims <= 0)
    throw std::runtime_error("nc_inq_varndims failed");
  std::vector<int> dimids(static_cast<size_t>(ndims), 0);
  if (nc_inq_vardimid(grp, varid, dimids.data()) != NC_NOERR)
    throw std::runtime_error("nc_inq_vardimid failed");
  size_t total_elems = 1;
  for (int id : dimids) {
    size_t dlen = 0;
    if (nc_inq_dimlen(grp, id, &dlen) != NC_NOERR)
      throw std::runtime_error("nc_inq_dimlen failed");
    total_elems *= dlen;
  }
  if (total_elems != expected_len) {
    throw std::runtime_error("TurbulentHeating_st element count mismatch: got " + std::to_string(total_elems) +
                             ", expected " + std::to_string(expected_len));
  }
  std::vector<float> out(expected_len, 0.0f);
  if (nc_get_var_float(grp, varid, out.data()) != NC_NOERR)
    throw std::runtime_error("nc_get_var_float failed");
  for (size_t i = 0; i < expected_len; ++i) {
    EXPECT_TRUE(std::isfinite(out[i]) && out[i] != 0.0f)
        << "Non-finite or zero TurbulentHeating_st[" << i << "] = " << out[i];
  }
  std::vector<uint32_t> bits(expected_len, 0u);
  std::memcpy(bits.data(), out.data(), expected_len * sizeof(float));
  return bits;
}

TEST(M4GOldGpu, BitwiseZeroUlpMatchAgainstFullMomentsGAcrossSpeciesAndHermiteSplits)
{
  // 1. Two-species kinetic EM GK (Nm = 8, Nl = 4): compare both per-mode summands and end-to-end Diagnostics_GK::loop
  //    NetCDF TurbulentHeating_st output bit-for-bit (0 ULP) against a full MomentsG::copyFrom reference oracle.
  {
    DeckFile file(make_gpu_deck(16, 16, 8, 4, 8, 2, /*nwrite=*/2));
    Parameters pars(0, 1, MPI_COMM_WORLD);
    pars.parallel_io = false;
    pars.get_nml_vars(file.name());
    Grids grids(&pars);
    S_alpha_geo geo(&pars, &grids);

    MomentsG g0(&pars, &grids, 0), g1(&pars, &grids, 1);
    MomentsG g0_old_ref(&pars, &grids, 0), g1_old_ref(&pars, &grids, 1);
    MomentsG* G_arr[2] = {&g0, &g1};
    MomentsG* G_old_ref[2] = {&g0_old_ref, &g1_old_ref};
    Fields fields(&pars, &grids, false);
    Fields fields_old_ref(&pars, &grids, false);
    GOldMoments g_old_narrow(&grids);

    const size_t s = static_cast<size_t>(grids.NakyNakxNz);
    float *heat_cand_d = nullptr, *heat_ref_d = nullptr, *st_ref_d = nullptr;
    checkCuda(cudaMalloc(reinterpret_cast<void**>(&heat_cand_d), 2 * s * sizeof(float)));
    checkCuda(cudaMalloc(reinterpret_cast<void**>(&heat_ref_d), 2 * s * sizeof(float)));
    checkCuda(cudaMalloc(reinterpret_cast<void**>(&st_ref_d), 2 * sizeof(float)));
    Reduction<float> st_reduce(&grids, {'y', 'x', 'z', 's'}, {'s'});
    std::vector<uint32_t> expected_st_bits;

    const dim3 dB(std::min(8, grids.Naky), std::min(8, grids.Nakx), std::min(8, grids.Nz));
    const dim3 dG(1 + (grids.Naky - 1) / dB.x, 1 + (grids.Nakx - 1) / dB.y, 1 + (grids.Nz - 1) / dB.z);

    {
      Diagnostics_GK diag(&pars, &grids, &geo, nullptr, nullptr);
      const float dt = 0.04f;
      for (int step = 0; step <= 4; ++step) {
        fill_deterministic_state(&g0, grids, step + 1, 1);
        fill_deterministic_state(&g1, grids, step + 1, 2);
        fill_deterministic_fields(&fields, grids, step + 1);

        if (step > 0 && step % 2 == 1) {
          checkCuda(cudaMemset(heat_cand_d, 0, 2 * s * sizeof(float)));
          checkCuda(cudaMemset(heat_ref_d, 0, 2 * s * sizeof(float)));
          for (int is = 0; is < 2; ++is) {
            turbulent_heating_summand<<<dG, dB>>>(&heat_cand_d[s * is], fields.phi, fields.apar, fields.bpar,
                                                  fields_old_ref.phi, fields_old_ref.apar, fields_old_ref.bpar,
                                                  G_arr[is]->G(), g_old_narrow.species_data(is), geo.vol_fac,
                                                  geo.kperp2, *(G_arr[is]->species), dt);
            turbulent_heating_summand<<<dG, dB>>>(&heat_ref_d[s * is], fields.phi, fields.apar, fields.bpar,
                                                  fields_old_ref.phi, fields_old_ref.apar, fields_old_ref.bpar,
                                                  G_arr[is]->G(), G_old_ref[is]->G(), geo.vol_fac, geo.kperp2,
                                                  *(G_arr[is]->species), dt);
          }
          st_reduce.Sum(heat_ref_d, st_ref_d);
          checkCuda(cudaDeviceSynchronize());
          std::vector<uint32_t> h_cand(2 * s), h_ref(2 * s), h_st_ref(2);
          std::vector<float> h_st_ref_f(2, 0.0f);
          checkCuda(cudaMemcpy(h_cand.data(), heat_cand_d, 2 * s * sizeof(float), cudaMemcpyDeviceToHost));
          checkCuda(cudaMemcpy(h_ref.data(), heat_ref_d, 2 * s * sizeof(float), cudaMemcpyDeviceToHost));
          checkCuda(cudaMemcpy(h_st_ref_f.data(), st_ref_d, 2 * sizeof(float), cudaMemcpyDeviceToHost));
          std::memcpy(h_st_ref.data(), h_st_ref_f.data(), 2 * sizeof(float));
          EXPECT_EQ(h_cand, h_ref) << "0-ULP per-mode mismatch at step " << step;
          EXPECT_TRUE(std::isfinite(h_st_ref_f[0]) && h_st_ref_f[0] != 0.0f);
          EXPECT_TRUE(std::isfinite(h_st_ref_f[1]) && h_st_ref_f[1] != 0.0f);
          EXPECT_NE(h_st_ref[0], h_st_ref[1]);
          expected_st_bits.insert(expected_st_bits.end(), h_st_ref.begin(), h_st_ref.end());
        }

        diag.loop(G_arr, &fields, dt, step, step * dt);
        if (step % 2 == 0) {
          fields_old_ref.copyPhiFrom(&fields);
          fields_old_ref.copyAparFrom(&fields);
          fields_old_ref.copyBparFrom(&fields);
          g_old_narrow.capture(G_arr);
          G_old_ref[0]->copyFrom(&g0);
          G_old_ref[1]->copyFrom(&g1);
          poison_g_old_ref_outside_m01(G_old_ref[0], grids);
          poison_g_old_ref_outside_m01(G_old_ref[1], grids);
        }
      }
    }
    const std::vector<uint32_t> written_bits = read_turbulent_heating_st_bits(file.out_nc_path(), 4);
    EXPECT_EQ(written_bits, expected_st_bits)
        << "End-to-end Diagnostics_GK::loop NetCDF TurbulentHeating_st must match full MomentsG oracle at 0 ULP";
    checkCuda(cudaFree(st_ref_d));
    checkCuda(cudaFree(heat_cand_d));
    checkCuda(cudaFree(heat_ref_d));
  }

  // 2. Hermite-split Nm = 2, m_ghost = 2 (nhermite = 4, nprocs = 2):
  //    rank 0 (m_lo = 0) has Nm + m_ghost = 4 planes (M = 0..3) from g0.G(), so full Diagnostics_GK::loop write steps
  //    (including HeatFluxDiagnostic / HeatFluxAparDiagnostic M = 3 reads) are completely in-bounds and match full
  //    MomentsG::copyFrom at 0 ULP; rank 1 (m_lo = 2) is inactive and completes Diagnostics_GK::loop cleanly.
  {
    DeckFile file0(make_gpu_deck(16, 16, 8, 3, 4, 1, /*nwrite=*/1));
    Parameters pars0(0, 2, MPI_COMM_WORLD);
    pars0.parallel_io = false;
    pars0.get_nml_vars(file0.name());
    Grids grids0(&pars0);
    ASSERT_EQ(grids0.m_lo, 0);
    ASSERT_EQ(grids0.Nm, 2);
    ASSERT_GE(grids0.m_ghost, 2);
    S_alpha_geo geo0(&pars0, &grids0);

    MomentsG g0(&pars0, &grids0, 0), g0_old_ref(&pars0, &grids0, 0);
    MomentsG* G_arr[1] = {&g0};
    Fields fields(&pars0, &grids0, false), fields_old_ref(&pars0, &grids0, false);
    GOldMoments g_old_narrow(&grids0);

    const size_t s = static_cast<size_t>(grids0.NakyNakxNz);
    float *heat_cand_d = nullptr, *heat_ref_d = nullptr, *st_ref0_d = nullptr;
    checkCuda(cudaMalloc(reinterpret_cast<void**>(&heat_cand_d), s * sizeof(float)));
    checkCuda(cudaMalloc(reinterpret_cast<void**>(&heat_ref_d), s * sizeof(float)));
    checkCuda(cudaMalloc(reinterpret_cast<void**>(&st_ref0_d), sizeof(float)));
    Reduction<float> st_reduce0(&grids0, {'y', 'x', 'z', 's'}, {'s'});
    uint32_t expected_st0_bits = 0u;

    {
      Diagnostics_GK diag0(&pars0, &grids0, &geo0, nullptr, nullptr);

      fill_deterministic_state(&g0, grids0, 1, 1);
      fill_deterministic_fields(&fields, grids0, 1);
      diag0.loop(G_arr, &fields, 0.04, 0, 0.0);
      fields_old_ref.copyPhiFrom(&fields);
      fields_old_ref.copyAparFrom(&fields);
      fields_old_ref.copyBparFrom(&fields);
      g_old_narrow.capture(G_arr);
      g0_old_ref.copyFrom(&g0);
      poison_g_old_ref_outside_m01(&g0_old_ref, grids0);

      fill_deterministic_state(&g0, grids0, 2, 1);
      fill_deterministic_fields(&fields, grids0, 2);

      checkCuda(cudaMemset(heat_cand_d, 0, s * sizeof(float)));
      checkCuda(cudaMemset(heat_ref_d, 0, s * sizeof(float)));

      const dim3 dB(std::min(8, grids0.Naky), std::min(8, grids0.Nakx), std::min(8, grids0.Nz));
      const dim3 dG(1 + (grids0.Naky - 1) / dB.x, 1 + (grids0.Nakx - 1) / dB.y, 1 + (grids0.Nz - 1) / dB.z);
      turbulent_heating_summand<<<dG, dB>>>(heat_cand_d, fields.phi, fields.apar, fields.bpar, fields_old_ref.phi,
                                            fields_old_ref.apar, fields_old_ref.bpar, g0.G(),
                                            g_old_narrow.species_data(0), geo0.vol_fac, geo0.kperp2, *(g0.species),
                                            0.04f);
      turbulent_heating_summand<<<dG, dB>>>(heat_ref_d, fields.phi, fields.apar, fields.bpar, fields_old_ref.phi,
                                            fields_old_ref.apar, fields_old_ref.bpar, g0.G(), g0_old_ref.G(),
                                            geo0.vol_fac, geo0.kperp2, *(g0.species), 0.04f);
      st_reduce0.Sum(heat_ref_d, st_ref0_d);
      checkCuda(cudaDeviceSynchronize());
      std::vector<uint32_t> h_cand(s), h_ref(s);
      float expected_st0_f = 0.0f;
      checkCuda(cudaMemcpy(h_cand.data(), heat_cand_d, s * sizeof(float), cudaMemcpyDeviceToHost));
      checkCuda(cudaMemcpy(h_ref.data(), heat_ref_d, s * sizeof(float), cudaMemcpyDeviceToHost));
      checkCuda(cudaMemcpy(&expected_st0_f, st_ref0_d, sizeof(float), cudaMemcpyDeviceToHost));
      std::memcpy(&expected_st0_bits, &expected_st0_f, sizeof(float));
      EXPECT_EQ(h_cand, h_ref) << "0-ULP mismatch on nhermite = 4, nprocs = 2 Hermite split";
      EXPECT_TRUE(std::isfinite(expected_st0_f) && expected_st0_f != 0.0f);

      diag0.loop(G_arr, &fields, 0.04, 1, 0.04);
    }
    const std::vector<uint32_t> written0_bits = read_turbulent_heating_st_bits(file0.out_nc_path(), 1);
    EXPECT_EQ(written0_bits[0], expected_st0_bits)
        << "End-to-end nhermite = 4 Hermite-split rank 0 NetCDF TurbulentHeating_st must match full MomentsG at 0 ULP";
    checkCuda(cudaFree(st_ref0_d));
    checkCuda(cudaFree(heat_cand_d));
    checkCuda(cudaFree(heat_ref_d));

    // Rank 1 (m_lo = 2): GOldMoments inactive (0 bytes), Diagnostics_GK::loop runs cleanly.
    DeckFile file1(make_gpu_deck(16, 16, 8, 3, 4, 1, /*nwrite=*/1));
    Parameters pars1(1, 2, MPI_COMM_WORLD);
    pars1.parallel_io = false;
    pars1.get_nml_vars(file1.name());
    Grids grids1(&pars1);
    ASSERT_EQ(grids1.m_lo, 2);
    S_alpha_geo geo1(&pars1, &grids1);
    GOldMoments g_old_r1(&grids1);
    EXPECT_FALSE(g_old_r1.active());
    MomentsG g1_r1(&pars1, &grids1, 0);
    MomentsG* G_r1[1] = {&g1_r1};
    Fields f_r1(&pars1, &grids1, false);
    Diagnostics_GK diag1(&pars1, &grids1, &geo1, nullptr, nullptr);
    diag1.loop(G_r1, &f_r1, 0.04, 0, 0.0);
    diag1.loop(G_r1, &f_r1, 0.04, 1, 0.04);
    checkCuda(cudaDeviceSynchronize());
  }

  // 3. Hermite-split Nm = 1, m_ghost = 2 (nhermite = 2, nprocs = 2):
  //    rank 0 (m_lo = 0) has Nm + m_ghost = 3 planes (M = 0, 1, 2) from g0.G() with global m = 1 in upper ghost Gm(1).
  //    Test Diagnostics_GK::loop snapshot capture at counter = 0 (nwrite = 2) and invoke TurbulentHeatingDiagnostic
  //    directly (avoiding HeatFluxDiagnostic's M = 3 read on a 3-plane MomentsG) to prove 0-ULP NetCDF and per-mode
  //    parity including Gm(1); rank 1 (m_lo = 1) is inactive and completes Diagnostics_GK::loop cleanly.
  {
    DeckFile file0(make_gpu_deck(16, 16, 8, 3, 2, 1, /*nwrite=*/2));
    Parameters pars0(0, 2, MPI_COMM_WORLD);
    pars0.parallel_io = false;
    pars0.get_nml_vars(file0.name());
    Grids grids0(&pars0);
    ASSERT_EQ(grids0.m_lo, 0);
    ASSERT_EQ(grids0.Nm, 1);
    ASSERT_GE(grids0.m_ghost, 1);
    S_alpha_geo geo0(&pars0, &grids0);

    MomentsG g0(&pars0, &grids0, 0), g0_old_ref(&pars0, &grids0, 0);
    MomentsG* G_arr[1] = {&g0};
    Fields fields(&pars0, &grids0, false), fields_old_ref(&pars0, &grids0, false);
    GOldMoments g_old_narrow(&grids0);

    const size_t s = static_cast<size_t>(grids0.NakyNakxNz);
    float *heat_cand_d = nullptr, *heat_ref_d = nullptr, *tmpf_d = nullptr, *st_ref0_d = nullptr;
    checkCuda(cudaMalloc(reinterpret_cast<void**>(&heat_cand_d), s * sizeof(float)));
    checkCuda(cudaMalloc(reinterpret_cast<void**>(&heat_ref_d), s * sizeof(float)));
    checkCuda(cudaMalloc(reinterpret_cast<void**>(&tmpf_d), s * sizeof(float)));
    checkCuda(cudaMalloc(reinterpret_cast<void**>(&st_ref0_d), sizeof(float)));
    Reduction<float> st_reduce0(&grids0, {'y', 'x', 'z', 's'}, {'s'});
    uint32_t expected_st0_bits = 0u;
    const std::string th_nc_path = std::string(pars0.run_name) + ".th.nc";

    {
      Diagnostics_GK diag0(&pars0, &grids0, &geo0, nullptr, nullptr);
      NetCDF ncdf_th(&pars0, &grids0, &geo0, ".th.nc");
      AllSpectraCalcs all_spectra_th(&grids0, ncdf_th.nc_dims);
      TurbulentHeatingDiagnostic th_diag(&pars0, &grids0, &geo0, nullptr, &ncdf_th, &all_spectra_th);
      ncdf_th.sync_defined();

      fill_deterministic_state(&g0, grids0, 1, 1);
      fill_deterministic_fields(&fields, grids0, 1);
      // Snapshot-only step (counter = 0, nwrite = 2): captures G_old without launching 4-plane HeatFluxDiagnostic.
      diag0.loop(G_arr, &fields, 0.04, 0, 0.0);
      fields_old_ref.copyPhiFrom(&fields);
      fields_old_ref.copyAparFrom(&fields);
      fields_old_ref.copyBparFrom(&fields);
      g_old_narrow.capture(G_arr);
      g0_old_ref.copyFrom(&g0);
      poison_g_old_ref_outside_m01(&g0_old_ref, grids0);

      fill_deterministic_state(&g0, grids0, 2, 1);
      fill_deterministic_fields(&fields, grids0, 2);

      checkCuda(cudaMemset(heat_cand_d, 0, s * sizeof(float)));
      checkCuda(cudaMemset(heat_ref_d, 0, s * sizeof(float)));
      checkCuda(cudaMemset(tmpf_d, 0, s * sizeof(float)));

      const dim3 dB(std::min(8, grids0.Naky), std::min(8, grids0.Nakx), std::min(8, grids0.Nz));
      const dim3 dG(1 + (grids0.Naky - 1) / dB.x, 1 + (grids0.Nakx - 1) / dB.y, 1 + (grids0.Nz - 1) / dB.z);
      turbulent_heating_summand<<<dG, dB>>>(heat_cand_d, fields.phi, fields.apar, fields.bpar, fields_old_ref.phi,
                                            fields_old_ref.apar, fields_old_ref.bpar, g0.G(),
                                            g_old_narrow.species_data(0), geo0.vol_fac, geo0.kperp2, *(g0.species),
                                            0.04f);
      turbulent_heating_summand<<<dG, dB>>>(heat_ref_d, fields.phi, fields.apar, fields.bpar, fields_old_ref.phi,
                                            fields_old_ref.apar, fields_old_ref.bpar, g0.G(), g0_old_ref.G(),
                                            geo0.vol_fac, geo0.kperp2, *(g0.species), 0.04f);
      st_reduce0.Sum(heat_ref_d, st_ref0_d);
      checkCuda(cudaDeviceSynchronize());
      std::vector<uint32_t> h_cand(s), h_ref(s);
      float expected_st0_f = 0.0f;
      checkCuda(cudaMemcpy(h_cand.data(), heat_cand_d, s * sizeof(float), cudaMemcpyDeviceToHost));
      checkCuda(cudaMemcpy(h_ref.data(), heat_ref_d, s * sizeof(float), cudaMemcpyDeviceToHost));
      checkCuda(cudaMemcpy(&expected_st0_f, st_ref0_d, sizeof(float), cudaMemcpyDeviceToHost));
      std::memcpy(&expected_st0_bits, &expected_st0_f, sizeof(float));
      EXPECT_EQ(h_cand, h_ref) << "0-ULP mismatch on Nm = 1, m_ghost >= 1 Hermite split";
      EXPECT_TRUE(std::isfinite(expected_st0_f) && expected_st0_f != 0.0f);

      th_diag.set_dt_data(&g_old_narrow, &fields_old_ref, 0.04f);
      th_diag.calculate_and_write(G_arr, &fields, nullptr, tmpf_d);
      ncdf_th.nc_grids->write_time(0.04);
      ncdf_th.sync();
    }
    const std::vector<uint32_t> written0_bits = read_turbulent_heating_st_bits(th_nc_path, 1);
    EXPECT_EQ(written0_bits[0], expected_st0_bits)
        << "Standalone TurbulentHeatingDiagnostic NetCDF TurbulentHeating_st on Nm = 1, m_ghost >= 1 must match at 0 ULP";
    checkCuda(cudaFree(st_ref0_d));
    checkCuda(cudaFree(tmpf_d));
    checkCuda(cudaFree(heat_cand_d));
    checkCuda(cudaFree(heat_ref_d));

    // Rank 1 (m_lo = 1): GOldMoments inactive (0 bytes), Diagnostics_GK::loop runs cleanly.
    DeckFile file1(make_gpu_deck(16, 16, 8, 3, 2, 1, /*nwrite=*/1));
    Parameters pars1(1, 2, MPI_COMM_WORLD);
    pars1.parallel_io = false;
    pars1.get_nml_vars(file1.name());
    Grids grids1(&pars1);
    ASSERT_EQ(grids1.m_lo, 1);
    S_alpha_geo geo1(&pars1, &grids1);
    GOldMoments g_old_r1(&grids1);
    EXPECT_FALSE(g_old_r1.active());
    MomentsG g1_r1(&pars1, &grids1, 0);
    MomentsG* G_r1[1] = {&g1_r1};
    Fields f_r1(&pars1, &grids1, false);
    Diagnostics_GK diag1(&pars1, &grids1, &geo1, nullptr, nullptr);
    diag1.loop(G_r1, &f_r1, 0.04, 0, 0.0);
    diag1.loop(G_r1, &f_r1, 0.04, 1, 0.04);
    checkCuda(cudaDeviceSynchronize());
  }
}

}  // namespace

int main(int argc, char* argv[])
{
  ::testing::InitGoogleTest(&argc, argv);
  MPI_Init(&argc, &argv);
  gx_init_file_io();
  const int status = RUN_ALL_TESTS();
  MPI_Finalize();
  return status;
}
