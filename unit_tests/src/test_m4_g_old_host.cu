// Host-runnable allocation, D2D snapshot, Hermite-split, and kernel-dispatch contract tests for perf item M4 (U7-05):
//   1. Diagnostics_GK allocates zero GOldMoments bytes when write_fluxes == false, and exactly ONE contiguous zeroed
//      device slab of 2 * Nspecies * Nl * NakyNakxNz * sizeof(cuComplex) bytes (with zero extra CUDA streams/events,
//      verified against non-zero 0x5A heap poison) when write_fluxes == true on m_lo == 0 ranks.
//   2. Diagnostics_GK::loop captures exact m = 0, 1 Hermite planes from G[is]->G() (not Gghost(), not m >= 2) into
//      per-species slices of GOldMoments on snapshot steps (counter % nwrite == 0 and time + dt > t_max), and
//      TurbulentHeatingDiagnostic launches turbulent_heating_summand with exact per-species g_old pointers on write
//      steps (write_due and time > t_max), computing multi-species turbulent heating summands across all Laguerre
//      planes on simulated device memory.
//   3. On multi-rank Hermite splits (nprocs_m == 2) and degenerate single-Hermite grids:
//      - iproc_m == 1 (m_lo > 0) allocates 0 bytes for GOldMoments, performs 0 D2D copies into GOldMoments, launches
//        0 turbulent_heating_summand kernels, and still executes collective write_spectra(tmpf) cleanly;
//      - iproc_m == 0 on nhermite = 4 (Nm = 2, m_ghost = 2 => 4 planes from G()) completes full Diagnostics_GK::loop
//        write steps with all flux and heating summand kernels strictly in-bounds;
//      - iproc_m == 0 on nhermite = 2 (Nm = 1, m_ghost = 2 => 3 planes from G()) copies BOTH Gm(0) and upper ghost
//        Gm(1) (2 planes) and evaluates TurbulentHeatingDiagnostic cleanly without reading M = 3;
//      - unsplit nhermite = 1 (Nm = 1, m_ghost = 0) allocates 2 zeroed planes (proven against 0x5A heap poison) and
//        copies only 1 plane from G[0]->G() without out-of-bounds device reads.
//
// Interposes cudart/HIP runtime, cuBLAS/hipBLAS, cuFFT/hipFFT, and NCCL/RCCL entry points so real
// production Parameters, Grids, S_alpha_geo, MomentsG, Fields, and Diagnostics_GK run on CPU with CUDA_VISIBLE_DEVICES="".
#include <unistd.h>
#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <system_error>
#include <vector>
#include "gtest/gtest.h"
#include "mpi.h"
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

enum class MemSpace { Device, PinnedHost };

struct AllocRecord {
  size_t bytes = 0;
  MemSpace space = MemSpace::Device;
};

struct D2DCopyRecord {
  void* dst = nullptr;
  const void* src = nullptr;
  size_t bytes = 0;
};

struct HeatingLaunchRecord {
  float* heat = nullptr;
  const cuComplex* g = nullptr;
  const cuComplex* g_old = nullptr;
  float dt = 0.0f;
};

struct RuntimeTracker {
  size_t device_mallocs = 0;
  size_t pinned_mallocs = 0;
  size_t device_bytes_allocated = 0;
  size_t live_device_bytes = 0;
  size_t space_mismatch_frees = 0;
  size_t unknown_frees = 0;
  size_t invalid_stream_destroys = 0;
  size_t invalid_event_destroys = 0;
  size_t invalid_blas_destroys = 0;
  size_t memset_space_errors = 0;
  size_t memset_async_space_errors = 0;
  size_t memcpy_space_errors = 0;
  size_t nccl_space_errors = 0;
  int sym_nakx = 0;
  int sym_naky = 0;
  int sym_nz = 0;
  int sym_nl = 0;
  int sym_m_lo = 0;
  std::map<void*, AllocRecord> live_allocs;
  std::vector<D2DCopyRecord> d2d_copies;
  std::vector<HeatingLaunchRecord> heating_launches;
  std::set<cudaStream_t> live_streams;
  std::set<cudaEvent_t> live_events;
  std::set<ncclComm_t> live_comms;
  std::set<cublasHandle_t> live_blas_handles;
  std::set<cufftHandle> live_fft_plans;
  uintptr_t next_handle = 0x30000;
#if defined(__HIPCC__)
  uintptr_t next_fft_plan = 200;  // hipfftHandle is a pointer type on AMD
#else
  cufftHandle next_fft_plan = 200;
#endif
};

RuntimeTracker g_rt;

struct RuntimeBaseline {
  size_t device_mallocs;
  size_t live_device_bytes;
  size_t live_allocs_count;
  size_t live_streams_count;
  size_t live_events_count;
  size_t live_comms_count;
  size_t live_fft_plans_count;
  size_t live_blas_handles_count;
};

RuntimeBaseline snapshot_rt()
{
  return RuntimeBaseline{
      g_rt.device_mallocs,
      g_rt.live_device_bytes,
      g_rt.live_allocs.size(),
      g_rt.live_streams.size(),
      g_rt.live_events.size(),
      g_rt.live_comms.size(),
      g_rt.live_fft_plans.size(),
      g_rt.live_blas_handles.size(),
  };
}

void sync_grid_symbols(const Grids& grids)
{
  g_rt.sym_nakx = grids.Nakx;
  g_rt.sym_naky = grids.Naky;
  g_rt.sym_nz = grids.Nz;
  g_rt.sym_nl = grids.Nl;
  g_rt.sym_m_lo = grids.m_lo;
}

// Poison device allocations with 0x5A (+1.5364958e+16f in IEEE-754 binary32) so GOldMoments must explicitly zero its
// slab via cudaMemset rather than inheriting zeroed host pages from calloc.
void* record_alloc(size_t size, MemSpace space)
{
  const size_t alloc_bytes = size > 0 ? size : 1;
  void* p = std::malloc(alloc_bytes);
  if (!p) return nullptr;
  std::memset(p, (space == MemSpace::Device) ? 0x5A : 0x00, alloc_bytes);
  g_rt.live_allocs[p] = AllocRecord{size, space};
  if (space == MemSpace::Device) {
    g_rt.device_mallocs++;
    g_rt.device_bytes_allocated += size;
    g_rt.live_device_bytes += size;
  } else {
    g_rt.pinned_mallocs++;
  }
  return p;
}

bool record_free(void* ptr, MemSpace expected_space)
{
  if (ptr == nullptr) return true;
  auto it = g_rt.live_allocs.find(ptr);
  if (it == g_rt.live_allocs.end()) {
    g_rt.unknown_frees++;
    return false;
  }
  if (it->second.space != expected_space) {
    g_rt.space_mismatch_frees++;
    return false;
  }
  if (it->second.space == MemSpace::Device) {
    g_rt.live_device_bytes -= it->second.bytes;
  }
  g_rt.live_allocs.erase(it);
  std::free(ptr);
  return true;
}

// Verifies [ptr, ptr + bytes) lies strictly within a live MemSpace::Device allocation.
bool check_device_slice(const void* ptr, size_t bytes)
{
  if (!ptr) return false;
  auto it = g_rt.live_allocs.upper_bound(const_cast<void*>(ptr));
  if (it == g_rt.live_allocs.begin()) return false;
  --it;
  if (it->second.space != MemSpace::Device) return false;
  const uintptr_t base = reinterpret_cast<uintptr_t>(it->first);
  const uintptr_t cur = reinterpret_cast<uintptr_t>(ptr);
  if (cur < base) return false;
  const size_t offset = static_cast<size_t>(cur - base);
  return offset <= it->second.bytes && bytes <= (it->second.bytes - offset);
}

bool check_memset_target(const void* ptr, size_t count)
{
  if (!check_device_slice(ptr, count)) {
    g_rt.memset_space_errors++;
    return false;
  }
  return true;
}

bool check_memset_async_target(const void* ptr, size_t count)
{
  if (!check_device_slice(ptr, count)) {
    g_rt.memset_async_space_errors++;
    return false;
  }
  return true;
}

bool check_memcpy_bounds(const void* dst, const void* src, size_t count, bool dst_dev, bool src_dev)
{
  if (dst_dev && !check_device_slice(dst, count)) {
    g_rt.memcpy_space_errors++;
    return false;
  }
  if (src_dev && !check_device_slice(src, count)) {
    g_rt.memcpy_space_errors++;
    return false;
  }
  return true;
}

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

void run_host_setval_complex(void** args)
{
  cuComplex* f = *static_cast<cuComplex* const*>(args[0]);
  const cuComplex val = *static_cast<const cuComplex*>(args[1]);
  const int n = *static_cast<const int*>(args[2]);
  if (n <= 0) return;
  if (!check_device_slice(f, static_cast<size_t>(n) * sizeof(cuComplex))) {
    g_rt.memcpy_space_errors++;
    return;
  }
  for (int i = 0; i < n; ++i) f[i] = val;
}

void run_host_setval_float(void** args)
{
  float* f = *static_cast<float* const*>(args[0]);
  const float val = *static_cast<const float*>(args[1]);
  const int n = *static_cast<const int*>(args[2]);
  if (n <= 0) return;
  if (!check_device_slice(f, static_cast<size_t>(n) * sizeof(float))) {
    g_rt.memcpy_space_errors++;
    return;
  }
  for (int i = 0; i < n; ++i) f[i] = val;
}

// Host evaluation of turbulent_heating_summand (matching src/device_funcs.cu:197-224, 2398-2459) across all
// il = 0 .. nl-1 Laguerre planes so host tests verify device bounds on both g and g_old (2 full Hermite planes each),
// heat, fields, volJac, and kperp2, plus multi-Laguerre numerical output written into tmpf.
void run_host_turbulent_heating_kernel(void** args)
{
  float* heat = *static_cast<float* const*>(args[0]);
  const cuComplex* phi = *static_cast<const cuComplex* const*>(args[1]);
  const cuComplex* apar = *static_cast<const cuComplex* const*>(args[2]);
  const cuComplex* bpar = *static_cast<const cuComplex* const*>(args[3]);
  const cuComplex* phi_old = *static_cast<const cuComplex* const*>(args[4]);
  const cuComplex* apar_old = *static_cast<const cuComplex* const*>(args[5]);
  const cuComplex* bpar_old = *static_cast<const cuComplex* const*>(args[6]);
  const cuComplex* g = *static_cast<const cuComplex* const*>(args[7]);
  const cuComplex* g_old = *static_cast<const cuComplex* const*>(args[8]);
  const float* volJac = *static_cast<const float* const*>(args[9]);
  const float* kperp2 = *static_cast<const float* const*>(args[10]);
  const specie sp = *static_cast<const specie*>(args[11]);
  const float dt = *static_cast<const float*>(args[12]);

  g_rt.heating_launches.push_back(HeatingLaunchRecord{heat, g, g_old, dt});

  const int nakx = g_rt.sym_nakx;
  const int naky = g_rt.sym_naky;
  const int nz = g_rt.sym_nz;
  const int nl = g_rt.sym_nl;
  const int m_lo = g_rt.sym_m_lo;
  if (m_lo != 0 || nakx <= 0 || naky <= 0 || nz <= 0 || nl <= 0) return;

  const size_t s_elems = static_cast<size_t>(nakx) * static_cast<size_t>(naky) * static_cast<size_t>(nz);
  // Real turbulent_heating_summand (src/device_funcs.cu:2433-2439) unconditionally reads m = 0 and m = 1 from BOTH
  // g and g_old whenever m_lo == 0.
  const size_t need_two_planes_bytes = s_elems * static_cast<size_t>(nl) * 2u * sizeof(cuComplex);
  if (!check_device_slice(g, need_two_planes_bytes) || !check_device_slice(g_old, need_two_planes_bytes) ||
      !check_device_slice(heat, s_elems * sizeof(float)) ||
      !check_device_slice(phi, s_elems * sizeof(cuComplex)) ||
      !check_device_slice(apar, s_elems * sizeof(cuComplex)) ||
      !check_device_slice(bpar, s_elems * sizeof(cuComplex)) ||
      !check_device_slice(phi_old, s_elems * sizeof(cuComplex)) ||
      !check_device_slice(apar_old, s_elems * sizeof(cuComplex)) ||
      !check_device_slice(bpar_old, s_elems * sizeof(cuComplex)) ||
      !check_device_slice(volJac, static_cast<size_t>(nz) * sizeof(float)) ||
      !check_device_slice(kperp2, s_elems * sizeof(float))) {
    g_rt.memcpy_space_errors++;
    return;
  }

  std::memset(heat, 0, s_elems * sizeof(float));

  // Evaluate mode (idy=1, iakx=0, idz=0) across all il = 0 .. nl-1 Laguerre planes using GX's Jflr/JflrB recurrence
  // J_l(b_s) = (-b_s/2)^l * exp(-b_s/2) / l! and JflrB(l, b_s) = J_l(b_s) + J_{l-1}(b_s) (src/device_funcs.cu:197-224,
  // 2422-2457), reading every il plane in both g and g_old (m = 0 and m = 1).
  if (naky > 1) {
    const size_t idxyz = 1u;
    const float b_s = kperp2[idxyz] * sp.rho2;
    const cuComplex phi_ = phi[idxyz];
    const cuComplex apar_ = apar[idxyz];
    const cuComplex bpar_ = bpar[idxyz];
    const cuComplex phi_old_ = phi_old[idxyz];
    const cuComplex apar_old_ = apar_old[idxyz];
    const cuComplex bpar_old_ = bpar_old[idxyz];
    const cuComplex dPhidt = make_cuComplex((phi_.x - phi_old_.x) / dt, (phi_.y - phi_old_.y) / dt);
    const cuComplex dAdt = make_cuComplex((apar_.x - apar_old_.x) / dt, (apar_.y - apar_old_.y) / dt);
    const cuComplex dBdt = make_cuComplex((bpar_.x - bpar_old_.x) / dt, (bpar_.y - bpar_old_.y) / dt);

    cuComplex n_bar_old = make_cuComplex(0.0f, 0.0f);
    cuComplex u_bar_old = make_cuComplex(0.0f, 0.0f);
    cuComplex uB_bar_old = make_cuComplex(0.0f, 0.0f);
    cuComplex n_bar = make_cuComplex(0.0f, 0.0f);
    cuComplex u_bar = make_cuComplex(0.0f, 0.0f);
    cuComplex uB_bar = make_cuComplex(0.0f, 0.0f);

    float j_prev = 0.0f;
    float j_curr = std::exp(-0.5f * b_s);
    for (int il = 0; il < nl; ++il) {
      if (il > 0) {
        j_prev = j_curr;
        j_curr *= (-0.5f * b_s) / static_cast<float>(il);
      }
      const float jflr = j_curr;
      const float jflrB = j_curr + j_prev;
      const size_t idxyz_l0 = idxyz + s_elems * static_cast<size_t>(il);
      const size_t idxyz_l1 = idxyz + s_elems * static_cast<size_t>(il + nl);

      const cuComplex H_l0_old = make_cuComplex(
          g_old[idxyz_l0].x + sp.zt * jflr * phi_old_.x + jflrB * bpar_old_.x,
          g_old[idxyz_l0].y + sp.zt * jflr * phi_old_.y + jflrB * bpar_old_.y);
      const cuComplex H_l1_old = make_cuComplex(
          g_old[idxyz_l1].x - sp.zt * sp.vt * jflr * apar_old_.x,
          g_old[idxyz_l1].y - sp.zt * sp.vt * jflr * apar_old_.y);
      const cuComplex H_l0 = make_cuComplex(
          g[idxyz_l0].x + sp.zt * jflr * phi_.x + jflrB * bpar_.x,
          g[idxyz_l0].y + sp.zt * jflr * phi_.y + jflrB * bpar_.y);
      const cuComplex H_l1 = make_cuComplex(
          g[idxyz_l1].x - sp.zt * sp.vt * jflr * apar_.x,
          g[idxyz_l1].y - sp.zt * sp.vt * jflr * apar_.y);

      n_bar_old.x += jflr * H_l0_old.x;
      n_bar_old.y += jflr * H_l0_old.y;
      u_bar_old.x += jflr * H_l1_old.x;
      u_bar_old.y += jflr * H_l1_old.y;
      uB_bar_old.x += jflrB * H_l0_old.x;
      uB_bar_old.y += jflrB * H_l0_old.y;
      n_bar.x += jflr * H_l0.x;
      n_bar.y += jflr * H_l0.y;
      u_bar.x += jflr * H_l1.x;
      u_bar.y += jflr * H_l1.y;
      uB_bar.x += jflrB * H_l0.x;
      uB_bar.y += jflrB * H_l0.y;
    }

    const cuComplex dn_dt = make_cuComplex((n_bar.x - n_bar_old.x) / dt, (n_bar.y - n_bar_old.y) / dt);
    const cuComplex du_dt = make_cuComplex((u_bar.x - u_bar_old.x) / dt, (u_bar.y - u_bar_old.y) / dt);
    const cuComplex duB_dt = make_cuComplex((uB_bar.x - uB_bar_old.x) / dt, (uB_bar.y - uB_bar_old.y) / dt);
    const float vj = volJac[0];
    const float h_dchidt_re =
        2.0f * vj * ((dPhidt.x * n_bar_old.x + dPhidt.y * n_bar_old.y) -
                     sp.vt * (dAdt.x * u_bar_old.x + dAdt.y * u_bar_old.y) +
                     sp.tz * (dBdt.x * uB_bar_old.x + dBdt.y * uB_bar_old.y));
    const float chi_dhdt_re =
        2.0f * vj * ((phi_old_.x * dn_dt.x + phi_old_.y * dn_dt.y) -
                     sp.vt * (apar_old_.x * du_dt.x + apar_old_.y * du_dt.y) +
                     sp.tz * (bpar_old_.x * duB_dt.x + bpar_old_.y * duB_dt.y));
    heat[idxyz] = 0.5f * (h_dchidt_re - chi_dhdt_re) * sp.nz;
  }
}

// Bounds-checks sibling write_fluxes summand kernels (src/device_funcs.cu:2098-2396) so host Diagnostics_GK::loop runs
// detect any out-of-bounds Hermite-plane read on G[is]->G() (4 planes for heat_flux/heat_flux_Apar, 3 for ES/Bpar,
// 2 for particle_flux/particle_flux_Apar, 1 for particle_flux_ES/Bpar).
void check_flux_summand_launch(void** args, size_t g_arg_idx, size_t min_m0_planes)
{
  const int nakx = g_rt.sym_nakx;
  const int naky = g_rt.sym_naky;
  const int nz = g_rt.sym_nz;
  const int nl = g_rt.sym_nl;
  if (nakx <= 0 || naky <= 0 || nz <= 0) return;
  const size_t s_elems = static_cast<size_t>(nakx) * static_cast<size_t>(naky) * static_cast<size_t>(nz);
  float* out = *static_cast<float* const*>(args[0]);
  if (!check_device_slice(out, s_elems * sizeof(float))) {
    g_rt.memcpy_space_errors++;
    return;
  }
  if (g_rt.sym_m_lo == 0 && nl > 0) {
    const cuComplex* g = *static_cast<const cuComplex* const*>(args[g_arg_idx]);
    if (!check_device_slice(g, s_elems * static_cast<size_t>(nl) * min_m0_planes * sizeof(cuComplex))) {
      g_rt.memcpy_space_errors++;
    }
  }
}

void record_launch(const void* func, void** args)
{
  if (args == nullptr) return;
  if (func == reinterpret_cast<const void*>(static_cast<void (*)(cuComplex*, cuComplex, int)>(&setval))) {
    run_host_setval_complex(args);
  } else if (func == reinterpret_cast<const void*>(static_cast<void (*)(float*, float, int)>(&setval))) {
    run_host_setval_float(args);
  } else if (func == reinterpret_cast<const void*>(&turbulent_heating_summand)) {
    run_host_turbulent_heating_kernel(args);
  } else if (func == reinterpret_cast<const void*>(&heat_flux_summand)) {
    check_flux_summand_launch(args, /*g_arg_idx=*/4, /*min_m0_planes=*/4);
  } else if (func == reinterpret_cast<const void*>(&heat_flux_ES_summand) ||
             func == reinterpret_cast<const void*>(&heat_flux_Bpar_summand)) {
    check_flux_summand_launch(args, /*g_arg_idx=*/2, /*min_m0_planes=*/3);
  } else if (func == reinterpret_cast<const void*>(&heat_flux_Apar_summand)) {
    check_flux_summand_launch(args, /*g_arg_idx=*/2, /*min_m0_planes=*/4);
  } else if (func == reinterpret_cast<const void*>(&particle_flux_summand)) {
    check_flux_summand_launch(args, /*g_arg_idx=*/4, /*min_m0_planes=*/2);
  } else if (func == reinterpret_cast<const void*>(&particle_flux_Apar_summand)) {
    check_flux_summand_launch(args, /*g_arg_idx=*/2, /*min_m0_planes=*/2);
  } else if (func == reinterpret_cast<const void*>(&particle_flux_ES_summand) ||
             func == reinterpret_cast<const void*>(&particle_flux_Bpar_summand)) {
    check_flux_summand_launch(args, /*g_arg_idx=*/2, /*min_m0_planes=*/1);
  }
}

class DeckFile {
 public:
  explicit DeckFile(const std::string& body)
  {
    std::string dir_template = (std::filesystem::temp_directory_path() / "gx_test_m4h_XXXXXX").string();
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

 private:
  std::filesystem::path dir_;
  std::string stem_;
};

std::string make_host_deck(int nx, int ny, int nz, int nl, int nm, int nspecies, bool fluxes, int nwrite = 2)
{
  std::string sp_block;
  if (nspecies == 1) {
    sp_block =
        "[species]\n z = [1.0]\n mass = [1.0]\n dens = [1.0]\n temp = [1.0]\n"
        " tprim = [2.0]\n fprim = [0.8]\n vnewk = [0.0]\n type = [\"ion\"]\n"
        "[Boltzmann]\n add_Boltzmann_species = true\n Boltzmann_type = \"electrons\"\n tau_fac = 1.0\n";
  } else {
    sp_block =
        "[species]\n z = [1.0, -1.0]\n mass = [1.0, 2.7e-4]\n dens = [1.0, 1.0]\n temp = [1.0, 1.0]\n"
        " tprim = [2.0, 2.0]\n fprim = [0.8, 0.8]\n vnewk = [0.0, 0.0]\n type = [\"ion\", \"electron\"]\n"
        "[Boltzmann]\n add_Boltzmann_species = false\n"
        "[Physics]\n beta = 0.01\n fapar = 1.0\n fbpar = 1.0\n";
  }
  return std::string("[Dimensions]\n") +
         " ntheta = " + std::to_string(nz) + "\n nperiod = 1\n" +
         " ny = " + std::to_string(ny) + "\n nx = " + std::to_string(nx) + "\n" +
         " nhermite = " + std::to_string(nm) + "\n nlaguerre = " + std::to_string(nl) +
         "\n nspecies = " + std::to_string(nspecies) + "\n"
         "[Domain]\n y0 = 10.0\n x0 = 10.0\n boundary = \"linked\"\n"
         "[Time]\n dt = 0.05\n nstep = 10\n t_max = 10.0\n"
         "[Initialization]\n"
         "[Forcing]\n"
         "[Geometry]\n geo_option = \"s-alpha\"\n qinp = 1.4\n shat = 0.8\n" +
         sp_block +
         "[Diagnostics]\n nwrite = " + std::to_string(nwrite) +
         "\n fluxes = " + (fluxes ? "true" : "false") +
         "\n omega = false\n fields = false\n moments = false\n free_energy = false\n";
}

void expect_restored_to_baseline(const RuntimeBaseline& base)
{
  EXPECT_EQ(g_rt.space_mismatch_frees, 0u);
  EXPECT_EQ(g_rt.unknown_frees, 0u);
  EXPECT_EQ(g_rt.invalid_stream_destroys, 0u);
  EXPECT_EQ(g_rt.invalid_event_destroys, 0u);
  EXPECT_EQ(g_rt.invalid_blas_destroys, 0u);
  EXPECT_EQ(g_rt.memset_space_errors, 0u) << "out-of-bounds or wrong-space cudaMemset";
  EXPECT_EQ(g_rt.memset_async_space_errors, 0u);
  EXPECT_EQ(g_rt.memcpy_space_errors, 0u) << "out-of-bounds or wrong-space CUDA memcpy/kernel access";
  EXPECT_EQ(g_rt.nccl_space_errors, 0u);
  EXPECT_EQ(g_rt.live_device_bytes, base.live_device_bytes) << "leaked device bytes";
  EXPECT_EQ(g_rt.live_allocs.size(), base.live_allocs_count) << "leaked device/pinned allocation(s)";
  EXPECT_EQ(g_rt.live_streams.size(), base.live_streams_count) << "leaked CUDA stream(s)";
  EXPECT_EQ(g_rt.live_events.size(), base.live_events_count) << "leaked CUDA event(s)";
  EXPECT_EQ(g_rt.live_comms.size(), base.live_comms_count) << "leaked NCCL communicator(s)";
  EXPECT_EQ(g_rt.live_fft_plans.size(), base.live_fft_plans_count) << "leaked cuFFT plan(s)";
  EXPECT_EQ(g_rt.live_blas_handles.size(), base.live_blas_handles_count) << "leaked cuBLAS handle(s)";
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
  ncclComm_t c = reinterpret_cast<ncclComm_t>(g_rt.next_handle += 8);
  *comm = c;
  g_rt.live_comms.insert(c);
  return ncclSuccess;
}

#ifdef NCCL_CONFIG_INITIALIZER
ncclResult_t ncclCommInitRankConfig(ncclComm_t* comm, int, ncclUniqueId, int, ncclConfig_t*)
{
  ncclComm_t c = reinterpret_cast<ncclComm_t>(g_rt.next_handle += 8);
  *comm = c;
  g_rt.live_comms.insert(c);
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
  ncclComm_t c = reinterpret_cast<ncclComm_t>(g_rt.next_handle += 8);
  *newcomm = c;
  g_rt.live_comms.insert(c);
  return ncclSuccess;
}
#endif

ncclResult_t ncclCommDestroy(ncclComm_t comm)
{
  if (comm != nullptr) g_rt.live_comms.erase(comm);
  return ncclSuccess;
}

ncclResult_t ncclGroupStart() { return ncclSuccess; }
ncclResult_t ncclGroupEnd() { return ncclSuccess; }

ncclResult_t ncclSend(const void* sendbuff, size_t count, ncclDataType_t datatype, int, ncclComm_t, cudaStream_t)
{
  if (!check_device_slice(sendbuff, count * nccl_elem_bytes(datatype))) {
    g_rt.nccl_space_errors++;
    return ncclInvalidArgument;
  }
  return ncclSuccess;
}

ncclResult_t ncclRecv(void* recvbuff, size_t count, ncclDataType_t datatype, int, ncclComm_t, cudaStream_t)
{
  if (!check_device_slice(recvbuff, count * nccl_elem_bytes(datatype))) {
    g_rt.nccl_space_errors++;
    return ncclInvalidArgument;
  }
  return ncclSuccess;
}

ncclResult_t ncclAllReduce(const void* sendbuff, void* recvbuff, size_t count, ncclDataType_t datatype, ncclRedOp_t,
                           ncclComm_t, cudaStream_t)
{
  const size_t bytes = count * nccl_elem_bytes(datatype);
  if (!check_device_slice(sendbuff, bytes) || !check_device_slice(recvbuff, bytes)) {
    g_rt.nccl_space_errors++;
    return ncclInvalidArgument;
  }
  return ncclSuccess;
}

ncclResult_t ncclBroadcast(const void* sendbuff, void* recvbuff, size_t count, ncclDataType_t datatype, int,
                           ncclComm_t, cudaStream_t)
{
  const size_t bytes = count * nccl_elem_bytes(datatype);
  if (!check_device_slice(sendbuff, bytes) || !check_device_slice(recvbuff, bytes)) {
    g_rt.nccl_space_errors++;
    return ncclInvalidArgument;
  }
  return ncclSuccess;
}

}  // extern "C"

#if defined(__HIPCC__)
namespace {
struct HipCallCfg { dim3 grid{1, 1, 1}; dim3 block{1, 1, 1}; size_t shmem = 0; hipStream_t stream = nullptr; };
thread_local std::vector<HipCallCfg> g_hip_cfg_stack;
}  // namespace

extern "C" {

hipError_t hipGetDevice(int* device) { if (device) *device = 0; return hipSuccess; }
hipError_t hipMalloc(void** ptr, size_t size) { *ptr = record_alloc(size, MemSpace::Device); return *ptr ? hipSuccess : hipErrorMemoryAllocation; }
hipError_t hipFree(void* ptr) { return record_free(ptr, MemSpace::Device) ? hipSuccess : hipErrorInvalidValue; }
hipError_t hipHostMalloc(void** ptr, size_t size, unsigned int) { *ptr = record_alloc(size, MemSpace::PinnedHost); return *ptr ? hipSuccess : hipErrorMemoryAllocation; }
hipError_t hipHostFree(void* ptr) { return record_free(ptr, MemSpace::PinnedHost) ? hipSuccess : hipErrorInvalidValue; }

hipError_t hipMemcpy(void* dst, const void* src, size_t count, hipMemcpyKind kind)
{
  if (kind == hipMemcpyHostToDevice && !check_memcpy_bounds(dst, src, count, true, false)) return hipErrorInvalidValue;
  if (kind == hipMemcpyDeviceToHost && !check_memcpy_bounds(dst, src, count, false, true)) return hipErrorInvalidValue;
  if (kind == hipMemcpyDeviceToDevice) {
    if (!check_memcpy_bounds(dst, src, count, true, true)) return hipErrorInvalidValue;
    g_rt.d2d_copies.push_back(D2DCopyRecord{dst, src, count});
  }
  if (dst && src && count > 0) std::memcpy(dst, src, count);
  return hipSuccess;
}

hipError_t hipMemcpyAsync(void* dst, const void* src, size_t count, hipMemcpyKind kind, hipStream_t)
{
  if (kind == hipMemcpyHostToDevice && !check_memcpy_bounds(dst, src, count, true, false)) return hipErrorInvalidValue;
  if (kind == hipMemcpyDeviceToHost && !check_memcpy_bounds(dst, src, count, false, true)) return hipErrorInvalidValue;
  if (kind == hipMemcpyDeviceToDevice) {
    if (!check_memcpy_bounds(dst, src, count, true, true)) return hipErrorInvalidValue;
    g_rt.d2d_copies.push_back(D2DCopyRecord{dst, src, count});
  }
  if (dst && src && count > 0) std::memcpy(dst, src, count);
  return hipSuccess;
}

hipError_t hipMemcpyToSymbol(const void*, const void*, size_t, size_t, hipMemcpyKind) { return hipSuccess; }
hipError_t hipMemcpyFromSymbol(void* dst, const void*, size_t count, size_t, hipMemcpyKind)
{
  if (dst && count > 0) std::memset(dst, 0, count);
  return hipSuccess;
}
hipError_t hipMemset(void* dst, int value, size_t count)
{
  if (!check_memset_target(dst, count)) return hipErrorInvalidValue;
  if (dst && count > 0) std::memset(dst, value, count);
  return hipSuccess;
}
hipError_t hipMemsetAsync(void* dst, int value, size_t count, hipStream_t)
{
  if (!check_memset_async_target(dst, count)) return hipErrorInvalidValue;
  if (dst && count > 0) std::memset(dst, value, count);
  return hipSuccess;
}

hipError_t hipStreamCreateWithFlags(hipStream_t* pStream, unsigned int)
{
  hipStream_t s = reinterpret_cast<hipStream_t>(g_rt.next_handle += 8);
  *pStream = s;
  g_rt.live_streams.insert(s);
  return hipSuccess;
}
hipError_t hipStreamCreate(hipStream_t* pStream) { return hipStreamCreateWithFlags(pStream, 0); }
hipError_t hipStreamDestroy(hipStream_t stream)
{
  auto it = g_rt.live_streams.find(stream);
  if (it == g_rt.live_streams.end()) { g_rt.invalid_stream_destroys++; return hipErrorInvalidValue; }
  g_rt.live_streams.erase(it);
  return hipSuccess;
}
hipError_t hipEventCreateWithFlags(hipEvent_t* event, unsigned int)
{
  hipEvent_t e = reinterpret_cast<hipEvent_t>(g_rt.next_handle += 8);
  *event = e;
  g_rt.live_events.insert(e);
  return hipSuccess;
}
hipError_t hipEventCreate(hipEvent_t* event) { return hipEventCreateWithFlags(event, 0); }
hipError_t hipEventDestroy(hipEvent_t event)
{
  auto it = g_rt.live_events.find(event);
  if (it == g_rt.live_events.end()) { g_rt.invalid_event_destroys++; return hipErrorInvalidValue; }
  g_rt.live_events.erase(it);
  return hipSuccess;
}
hipError_t hipEventRecord(hipEvent_t event, hipStream_t)
{
  if (g_rt.live_events.find(event) == g_rt.live_events.end()) return hipErrorInvalidValue;
  return hipSuccess;
}
hipError_t hipStreamWaitEvent(hipStream_t, hipEvent_t event, unsigned int)
{
  if (g_rt.live_events.find(event) == g_rt.live_events.end()) return hipErrorInvalidValue;
  return hipSuccess;
}
hipError_t hipStreamSynchronize(hipStream_t) { return hipSuccess; }
hipError_t hipDeviceSynchronize(void) { return hipSuccess; }
hipError_t hipGetLastError(void) { return hipSuccess; }
const char* hipGetErrorString(hipError_t) { return "hipSuccess"; }
const char* hipGetErrorName(hipError_t) { return "hipSuccess"; }
hipError_t __hipPushCallConfiguration(dim3 grid, dim3 block, size_t shmem, hipStream_t stream)
{
  g_hip_cfg_stack.push_back(HipCallCfg{grid, block, shmem, stream});
  return hipSuccess;
}
hipError_t __hipPopCallConfiguration(dim3* grid, dim3* block, size_t* shmem, hipStream_t* stream)
{
  HipCallCfg cfg;
  if (!g_hip_cfg_stack.empty()) {
    cfg = g_hip_cfg_stack.back();
    g_hip_cfg_stack.pop_back();
  }
  if (grid) *grid = cfg.grid;
  if (block) *block = cfg.block;
  if (shmem) *shmem = cfg.shmem;
  if (stream) *stream = cfg.stream;
  return hipSuccess;
}
hipError_t hipLaunchKernel(const void* func, dim3, dim3, void** args, size_t, hipStream_t)
{
  record_launch(func, args);
  return hipSuccess;
}

hipblasStatus_t hipblasCreate(hipblasHandle_t* handle)
{
  *handle = reinterpret_cast<hipblasHandle_t>(g_rt.next_handle += 8);
  g_rt.live_blas_handles.insert(*handle);
  return HIPBLAS_STATUS_SUCCESS;
}
hipblasStatus_t hipblasDestroy(hipblasHandle_t handle)
{
  auto it = g_rt.live_blas_handles.find(handle);
  if (it == g_rt.live_blas_handles.end()) { g_rt.invalid_blas_destroys++; return HIPBLAS_STATUS_NOT_INITIALIZED; }
  g_rt.live_blas_handles.erase(it);
  return HIPBLAS_STATUS_SUCCESS;
}
hipblasStatus_t hipblasSetStream(hipblasHandle_t, hipStream_t) { return HIPBLAS_STATUS_SUCCESS; }
hipblasStatus_t hipblasSgemmStridedBatched(
    hipblasHandle_t, hipblasOperation_t, hipblasOperation_t,
    int, int, int, const float*, const float*, int, long long,  // hipBLAS 3 (ROCm 7): long long strides
    const float*, int, long long, const float*, float*, int, long long, int)
{
  return HIPBLAS_STATUS_SUCCESS;
}

hipfftResult hipfftCreate(hipfftHandle* plan) { *plan = reinterpret_cast<hipfftHandle>(++g_rt.next_fft_plan); g_rt.live_fft_plans.insert(*plan); return HIPFFT_SUCCESS; }
hipfftResult hipfftDestroy(hipfftHandle plan) { g_rt.live_fft_plans.erase(plan); return HIPFFT_SUCCESS; }
hipfftResult hipfftMakePlanMany(hipfftHandle, int, int*, int*, int, int, int*, int, int, hipfftType, int, size_t* ws) { if (ws) *ws = 0; return HIPFFT_SUCCESS; }
hipfftResult hipfftSetStream(hipfftHandle, hipStream_t) { return HIPFFT_SUCCESS; }
hipfftResult hipfftPlan1d(hipfftHandle* plan, int, hipfftType, int) { *plan = reinterpret_cast<hipfftHandle>(++g_rt.next_fft_plan); g_rt.live_fft_plans.insert(*plan); return HIPFFT_SUCCESS; }
hipfftResult hipfftXtSetCallback(hipfftHandle, void**, hipfftXtCallbackType, void**) { return HIPFFT_SUCCESS; }
hipfftResult hipfftXtClearCallback(hipfftHandle, hipfftXtCallbackType) { return HIPFFT_SUCCESS; }
hipfftResult hipfftExecC2C(hipfftHandle, hipfftComplex*, hipfftComplex*, int) { return HIPFFT_SUCCESS; }
hipfftResult hipfftExecR2C(hipfftHandle, hipfftReal*, hipfftComplex*) { return HIPFFT_SUCCESS; }
hipfftResult hipfftExecC2R(hipfftHandle, hipfftComplex*, hipfftReal*) { return HIPFFT_SUCCESS; }

}  // extern "C"
#else
extern "C" {

cudaError_t CUDARTAPI cudaGetDevice(int* device) { if (device) *device = 0; return cudaSuccess; }
cudaError_t CUDARTAPI cudaMalloc(void** devPtr, size_t size) { *devPtr = record_alloc(size, MemSpace::Device); return *devPtr ? cudaSuccess : cudaErrorMemoryAllocation; }
cudaError_t CUDARTAPI cudaFree(void* devPtr) { return record_free(devPtr, MemSpace::Device) ? cudaSuccess : cudaErrorInvalidDevicePointer; }
cudaError_t CUDARTAPI cudaMallocHost(void** ptr, size_t size) { *ptr = record_alloc(size, MemSpace::PinnedHost); return *ptr ? cudaSuccess : cudaErrorMemoryAllocation; }
cudaError_t CUDARTAPI cudaFreeHost(void* ptr) { return record_free(ptr, MemSpace::PinnedHost) ? cudaSuccess : cudaErrorInvalidValue; }

cudaError_t CUDARTAPI cudaMemcpy(void* dst, const void* src, size_t count, cudaMemcpyKind kind)
{
  if (kind == cudaMemcpyHostToDevice && !check_memcpy_bounds(dst, src, count, true, false)) return cudaErrorInvalidValue;
  if (kind == cudaMemcpyDeviceToHost && !check_memcpy_bounds(dst, src, count, false, true)) return cudaErrorInvalidValue;
  if (kind == cudaMemcpyDeviceToDevice) {
    if (!check_memcpy_bounds(dst, src, count, true, true)) return cudaErrorInvalidValue;
    g_rt.d2d_copies.push_back(D2DCopyRecord{dst, src, count});
  }
  if (dst && src && count > 0) std::memcpy(dst, src, count);
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaMemcpyAsync(void* dst, const void* src, size_t count, cudaMemcpyKind kind, cudaStream_t)
{
  if (kind == cudaMemcpyHostToDevice && !check_memcpy_bounds(dst, src, count, true, false)) return cudaErrorInvalidValue;
  if (kind == cudaMemcpyDeviceToHost && !check_memcpy_bounds(dst, src, count, false, true)) return cudaErrorInvalidValue;
  if (kind == cudaMemcpyDeviceToDevice) {
    if (!check_memcpy_bounds(dst, src, count, true, true)) return cudaErrorInvalidValue;
    g_rt.d2d_copies.push_back(D2DCopyRecord{dst, src, count});
  }
  if (dst && src && count > 0) std::memcpy(dst, src, count);
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaMemcpyToSymbol(const void*, const void*, size_t, size_t, enum cudaMemcpyKind) { return cudaSuccess; }
cudaError_t CUDARTAPI cudaMemcpyFromSymbol(void* dst, const void*, size_t count, size_t, cudaMemcpyKind)
{
  if (dst && count > 0) std::memset(dst, 0, count);
  return cudaSuccess;
}
cudaError_t CUDARTAPI cudaMemset(void* devPtr, int value, size_t count)
{
  if (!check_memset_target(devPtr, count)) return cudaErrorInvalidValue;
  if (devPtr && count > 0) std::memset(devPtr, value, count);
  return cudaSuccess;
}
cudaError_t CUDARTAPI cudaMemsetAsync(void* devPtr, int value, size_t count, cudaStream_t)
{
  if (!check_memset_async_target(devPtr, count)) return cudaErrorInvalidValue;
  if (devPtr && count > 0) std::memset(devPtr, value, count);
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaStreamCreateWithFlags(cudaStream_t* pStream, unsigned int)
{
  cudaStream_t s = reinterpret_cast<cudaStream_t>(g_rt.next_handle += 8);
  *pStream = s;
  g_rt.live_streams.insert(s);
  return cudaSuccess;
}
cudaError_t CUDARTAPI cudaStreamCreate(cudaStream_t* pStream) { return cudaStreamCreateWithFlags(pStream, 0); }
cudaError_t CUDARTAPI cudaStreamDestroy(cudaStream_t stream)
{
  auto it = g_rt.live_streams.find(stream);
  if (it == g_rt.live_streams.end()) { g_rt.invalid_stream_destroys++; return cudaErrorInvalidResourceHandle; }
  g_rt.live_streams.erase(it);
  return cudaSuccess;
}
cudaError_t CUDARTAPI cudaEventCreateWithFlags(cudaEvent_t* event, unsigned int)
{
  cudaEvent_t e = reinterpret_cast<cudaEvent_t>(g_rt.next_handle += 8);
  *event = e;
  g_rt.live_events.insert(e);
  return cudaSuccess;
}
cudaError_t CUDARTAPI cudaEventCreate(cudaEvent_t* event) { return cudaEventCreateWithFlags(event, 0); }
cudaError_t CUDARTAPI cudaEventDestroy(cudaEvent_t event)
{
  auto it = g_rt.live_events.find(event);
  if (it == g_rt.live_events.end()) { g_rt.invalid_event_destroys++; return cudaErrorInvalidResourceHandle; }
  g_rt.live_events.erase(it);
  return cudaSuccess;
}
cudaError_t CUDARTAPI cudaEventRecord(cudaEvent_t event, cudaStream_t)
{
  if (g_rt.live_events.find(event) == g_rt.live_events.end()) return cudaErrorInvalidResourceHandle;
  return cudaSuccess;
}
cudaError_t CUDARTAPI cudaStreamWaitEvent(cudaStream_t, cudaEvent_t event, unsigned int)
{
  if (g_rt.live_events.find(event) == g_rt.live_events.end()) return cudaErrorInvalidResourceHandle;
  return cudaSuccess;
}
cudaError_t CUDARTAPI cudaStreamSynchronize(cudaStream_t) { return cudaSuccess; }
cudaError_t CUDARTAPI cudaDeviceSynchronize(void) { return cudaSuccess; }
cudaError_t CUDARTAPI cudaGetLastError(void) { return cudaSuccess; }
cudaError_t CUDARTAPI cudaLaunchKernel(const void* func, dim3, dim3, void** args, size_t, cudaStream_t)
{
  record_launch(func, args);
  return cudaSuccess;
}

CUBLASAPI cublasStatus_t CUBLASWINAPI cublasCreate_v2(cublasHandle_t* handle)
{
  *handle = reinterpret_cast<cublasHandle_t>(g_rt.next_handle += 8);
  g_rt.live_blas_handles.insert(*handle);
  return CUBLAS_STATUS_SUCCESS;
}
CUBLASAPI cublasStatus_t CUBLASWINAPI cublasDestroy_v2(cublasHandle_t handle)
{
  auto it = g_rt.live_blas_handles.find(handle);
  if (it == g_rt.live_blas_handles.end()) { g_rt.invalid_blas_destroys++; return CUBLAS_STATUS_NOT_INITIALIZED; }
  g_rt.live_blas_handles.erase(it);
  return CUBLAS_STATUS_SUCCESS;
}
CUBLASAPI cublasStatus_t CUBLASWINAPI cublasSetStream_v2(cublasHandle_t, cudaStream_t) { return CUBLAS_STATUS_SUCCESS; }
CUBLASAPI cublasStatus_t CUBLASWINAPI cublasSgemmStridedBatched(
    cublasHandle_t, cublasOperation_t, cublasOperation_t,
    int, int, int, const float*, const float*, int, long long int,
    const float*, int, long long int, const float*, float*, int, long long int, int)
{
  return CUBLAS_STATUS_SUCCESS;
}

cufftResult CUFFTAPI cufftCreate(cufftHandle* plan) { *plan = ++g_rt.next_fft_plan; g_rt.live_fft_plans.insert(*plan); return CUFFT_SUCCESS; }
cufftResult CUFFTAPI cufftDestroy(cufftHandle plan) { g_rt.live_fft_plans.erase(plan); return CUFFT_SUCCESS; }
cufftResult CUFFTAPI cufftMakePlanMany(cufftHandle, int, int*, int*, int, int, int*, int, int, cufftType, int, size_t* ws) { if (ws) *ws = 0; return CUFFT_SUCCESS; }
cufftResult CUFFTAPI cufftSetStream(cufftHandle, cudaStream_t) { return CUFFT_SUCCESS; }
cufftResult CUFFTAPI cufftPlan1d(cufftHandle* plan, int, cufftType, int) { *plan = ++g_rt.next_fft_plan; g_rt.live_fft_plans.insert(*plan); return CUFFT_SUCCESS; }
cufftResult CUFFTAPI cufftXtSetCallback(cufftHandle, void**, cufftXtCallbackType, void**) { return CUFFT_SUCCESS; }
cufftResult CUFFTAPI cufftXtClearCallback(cufftHandle, cufftXtCallbackType) { return CUFFT_SUCCESS; }
cufftResult CUFFTAPI cufftExecC2C(cufftHandle, cufftComplex*, cufftComplex*, int) { return CUFFT_SUCCESS; }
cufftResult CUFFTAPI cufftExecR2C(cufftHandle, cufftReal*, cufftComplex*) { return CUFFT_SUCCESS; }
cufftResult CUFFTAPI cufftExecC2R(cufftHandle, cufftComplex*, cufftReal*) { return CUFFT_SUCCESS; }

}  // extern "C"
#endif

namespace {

TEST(M4GOldHost, NarrowSlabAllocationD2DSnapshotAndPerSpeciesKernelDispatch)
{
  // Compare Diagnostics_GK with write_fluxes = false vs write_fluxes = true on Nm = 8, Nl = 3, Nspecies = 2.
  size_t no_flux_mallocs = 0;
  size_t no_flux_bytes = 0;
  size_t no_flux_streams = 0;
  size_t no_flux_events = 0;

  {
    DeckFile file(make_host_deck(8, 8, 4, 3, 8, 2, /*fluxes=*/false));
    Parameters pars(0, 1, MPI_COMM_WORLD);
    pars.parallel_io = false;
    pars.get_nml_vars(file.name());
    Grids grids(&pars);
    S_alpha_geo geo(&pars, &grids);
    sync_grid_symbols(grids);

    const RuntimeBaseline base = snapshot_rt();
    {
      Diagnostics_GK diag(&pars, &grids, &geo, nullptr, nullptr);
      no_flux_mallocs = g_rt.device_mallocs - base.device_mallocs;
      no_flux_bytes = g_rt.live_device_bytes - base.live_device_bytes;
      no_flux_streams = g_rt.live_streams.size() - base.live_streams_count;
      no_flux_events = g_rt.live_events.size() - base.live_events_count;
    }
    expect_restored_to_baseline(base);
  }

  {
    DeckFile file(make_host_deck(8, 8, 4, 3, 8, 2, /*fluxes=*/true, /*nwrite=*/2));
    Parameters pars(0, 1, MPI_COMM_WORLD);
    pars.parallel_io = false;
    pars.get_nml_vars(file.name());
    Grids grids(&pars);
    ASSERT_EQ(grids.m_lo, 0);
    ASSERT_EQ(grids.Nm, 8);
    ASSERT_EQ(grids.Nl, 3);
    ASSERT_EQ(grids.Nspecies, 2);
    S_alpha_geo geo(&pars, &grids);
    geo.vol_fac[0] = 1.5f;
    geo.kperp2[1] = 0.4f;
    sync_grid_symbols(grids);

    MomentsG g0(&pars, &grids, 0);
    MomentsG g1(&pars, &grids, 1);
    MomentsG* G_arr[2] = {&g0, &g1};
    Fields fields(&pars, &grids, false);

    const size_t s_elems = static_cast<size_t>(grids.NakyNakxNz);
    const size_t plane_elems = s_elems * static_cast<size_t>(grids.Nl);
    const size_t species_elems = 2u * plane_elems;
    const size_t expected_slab_bytes = 2u * species_elems * sizeof(cuComplex);

    // Populate step-0 state across all m = 0 .. Nm-1 and all il = 0 .. Nl-1, making m = 0, m = 1, and m >= 2
    // distinguishable per species and per Laguerre index.
    for (int is = 0; is < 2; ++is) {
      for (int m = 0; m < grids.Nm; ++m) {
        cuComplex* gm = G_arr[is]->Gm(m);
        for (size_t idx = 0; idx < plane_elems; ++idx) {
          gm[idx] = make_cuComplex(static_cast<float>(10 * (is + 1) + m) + 0.125f * static_cast<float>(idx / s_elems),
                                   static_cast<float>(idx % 7));
        }
      }
    }
    fields.phi[1] = make_cuComplex(0.4f, -0.2f);
    fields.apar[1] = make_cuComplex(-0.3f, 0.1f);
    fields.bpar[1] = make_cuComplex(0.2f, 0.5f);

    const RuntimeBaseline base = snapshot_rt();
    {
      Diagnostics_GK diag(&pars, &grids, &geo, nullptr, nullptr);
      EXPECT_EQ(g_rt.device_mallocs - base.device_mallocs, no_flux_mallocs + 1u)
          << "GOldMoments must allocate exactly one contiguous device slab across all species";
      EXPECT_EQ(g_rt.live_device_bytes - base.live_device_bytes, no_flux_bytes + expected_slab_bytes)
          << "GOldMoments must allocate 2 * Nspecies * Nl * NakyNakxNz * sizeof(cuComplex) bytes (not full Nm)";
      EXPECT_EQ(g_rt.live_streams.size() - base.live_streams_count, no_flux_streams)
          << "GOldMoments must create zero extra CUDA streams";
      EXPECT_EQ(g_rt.live_events.size() - base.live_events_count, no_flux_events)
          << "GOldMoments must create zero extra CUDA events";

      // Step 0 (counter = 0): write_due(0, 2) is false, counter % 2 == 0 is true => captures fields_old and G_old.
      g_rt.d2d_copies.clear();
      g_rt.heating_launches.clear();
      diag.loop(G_arr, &fields, /*dt=*/0.05, /*counter=*/0, /*time=*/0.0);

      EXPECT_EQ(g_rt.heating_launches.size(), 0u);
      ASSERT_EQ(g_rt.d2d_copies.size(), 5u);
      const D2DCopyRecord c0 = g_rt.d2d_copies[3];
      const D2DCopyRecord c1 = g_rt.d2d_copies[4];
      EXPECT_EQ(c0.src, g0.G());
      EXPECT_EQ(c1.src, g1.G());
      EXPECT_EQ(c0.bytes, species_elems * sizeof(cuComplex));
      EXPECT_EQ(c1.bytes, species_elems * sizeof(cuComplex));
      EXPECT_EQ(static_cast<const cuComplex*>(c1.dst), static_cast<const cuComplex*>(c0.dst) + species_elems)
          << "Species 1 slice must be contiguous at +species_elems from species 0";

      // Mutate G (including higher Laguerre planes il = 1, 2) and fields to step-1 values before write_due(1, 2) fires.
      for (int is = 0; is < 2; ++is) {
        for (int il = 0; il < grids.Nl; ++il) {
          G_arr[is]->Gm(0)[1 + s_elems * il] = make_cuComplex((is == 0 ? 3.5f : -7.25f) + il, 0.6f);
          G_arr[is]->Gm(1)[1 + s_elems * il] = make_cuComplex((is == 0 ? -1.75f : 5.5f) - il, -0.4f);
        }
      }
      fields.phi[1] = make_cuComplex(0.9f, 0.1f);
      fields.apar[1] = make_cuComplex(0.2f, -0.4f);
      fields.bpar[1] = make_cuComplex(-0.1f, 0.3f);

      g_rt.d2d_copies.clear();
      g_rt.heating_launches.clear();
      diag.loop(G_arr, &fields, /*dt=*/0.05, /*counter=*/1, /*time=*/0.05);

      ASSERT_EQ(g_rt.heating_launches.size(), 2u);
      EXPECT_EQ(g_rt.heating_launches[0].g, g0.G());
      EXPECT_EQ(g_rt.heating_launches[0].g_old, static_cast<const cuComplex*>(c0.dst));
      EXPECT_EQ(g_rt.heating_launches[1].g, g1.G());
      EXPECT_EQ(g_rt.heating_launches[1].g_old, static_cast<const cuComplex*>(c1.dst));
      EXPECT_EQ(g_rt.heating_launches[1].heat, g_rt.heating_launches[0].heat + s_elems)
          << "Species 1 scratch slice must sit at exact +NakyNakxNz stride from species 0";
      const float s0_heat_step1 = g_rt.heating_launches[0].heat[1];
      EXPECT_TRUE(std::isfinite(s0_heat_step1) && s0_heat_step1 != 0.0f);
      EXPECT_TRUE(std::isfinite(g_rt.heating_launches[1].heat[1]) && g_rt.heating_launches[1].heat[1] != 0.0f);
      EXPECT_NE(s0_heat_step1, g_rt.heating_launches[1].heat[1])
          << "Species 0 and 1 heating summands must reflect distinct species snapshots";
      // counter = 1, nwrite = 2, time + dt < t_max => no snapshot overwrite at end of step 1.
      EXPECT_EQ(g_rt.d2d_copies.size(), 0u);

      // Verify non-zero FLR sensitivity on highest Laguerre plane il = 2 (Jflr(2, b_s) != 0 when kperp2[1] > 0) before
      // triggering the t_max snapshot boundary at counter = 3 (time = 9.98, dt = 0.05 => time + dt = 10.03 > t_max).
      g0.Gm(0)[1 + s_elems * 2] = make_cuComplex(125.0f, -64.0f);
      g_rt.d2d_copies.clear();
      g_rt.heating_launches.clear();
      diag.loop(G_arr, &fields, /*dt=*/0.05, /*counter=*/3, /*time=*/9.98);
      ASSERT_EQ(g_rt.heating_launches.size(), 2u);
      EXPECT_EQ(g_rt.heating_launches[1].heat, g_rt.heating_launches[0].heat + s_elems);
      EXPECT_NE(g_rt.heating_launches[0].heat[1], s0_heat_step1)
          << "Highest Laguerre plane il = 2 must contribute with non-zero Jflr/JflrB weight when kperp2 > 0";
      ASSERT_EQ(g_rt.d2d_copies.size(), 5u)
          << "time + dt > t_max must trigger fields_old + G_old snapshot even when counter % nwrite != 0";

      // Subsequent final step at counter = 4, time = 10.03 > t_max writes turbulent heating using that snapshot.
      for (int is = 0; is < 2; ++is) {
        G_arr[is]->Gm(0)[1] = make_cuComplex(is == 0 ? -2.0f : 4.0f, -0.5f);
      }
      g_rt.heating_launches.clear();
      diag.loop(G_arr, &fields, /*dt=*/0.05, /*counter=*/4, /*time=*/10.03);
      ASSERT_EQ(g_rt.heating_launches.size(), 2u)
          << "time > t_max must write turbulent heating even when write_due(4, 2) is false";
      EXPECT_EQ(g_rt.heating_launches[1].heat, g_rt.heating_launches[0].heat + s_elems);
      EXPECT_NE(g_rt.heating_launches[0].heat[1], 0.0f);
    }
    expect_restored_to_baseline(base);
  }
}

TEST(M4GOldHost, HermiteSplitRanksAndSingleHermiteGhostEdgeCases)
{
  // 1. Multi-rank Hermite split (nhermite = 8, nspecies = 1, nprocs = 2 => nprocs_m = 2):
  //    iproc = 1 has m_lo = 4 > 0 => 0 bytes allocated for GOldMoments, 0 D2D copies into GOldMoments,
  //    and 0 turbulent_heating_summand launches, while write_spectra runs cleanly.
  {
    DeckFile file_no_flux(make_host_deck(8, 8, 4, 2, 8, 1, /*fluxes=*/false));
    Parameters pars_nf(1, 2, MPI_COMM_WORLD);
    pars_nf.parallel_io = false;
    pars_nf.get_nml_vars(file_no_flux.name());
    Grids grids_nf(&pars_nf);
    ASSERT_EQ(grids_nf.m_lo, 4);
    S_alpha_geo geo_nf(&pars_nf, &grids_nf);
    sync_grid_symbols(grids_nf);

    size_t nf_mallocs = 0;
    size_t nf_bytes = 0;
    const RuntimeBaseline base_nf = snapshot_rt();
    {
      Diagnostics_GK diag_nf(&pars_nf, &grids_nf, &geo_nf, nullptr, nullptr);
      nf_mallocs = g_rt.device_mallocs - base_nf.device_mallocs;
      nf_bytes = g_rt.live_device_bytes - base_nf.live_device_bytes;
    }
    expect_restored_to_baseline(base_nf);

    DeckFile file_flux(make_host_deck(8, 8, 4, 2, 8, 1, /*fluxes=*/true, /*nwrite=*/1));
    Parameters pars(1, 2, MPI_COMM_WORLD);
    pars.parallel_io = false;
    pars.get_nml_vars(file_flux.name());
    Grids grids(&pars);
    ASSERT_EQ(grids.m_lo, 4);
    ASSERT_EQ(grids.Nm, 4);
    ASSERT_EQ(grids.m_ghost, 2);
    S_alpha_geo geo(&pars, &grids);
    sync_grid_symbols(grids);
    MomentsG g0(&pars, &grids, 0);
    MomentsG* G_arr[1] = {&g0};
    Fields fields(&pars, &grids, false);

    const RuntimeBaseline base = snapshot_rt();
    {
      Diagnostics_GK diag(&pars, &grids, &geo, nullptr, nullptr);
      EXPECT_EQ(g_rt.device_mallocs - base.device_mallocs, nf_mallocs)
          << "m_lo > 0 rank must make zero GOldMoments cudaMalloc calls";
      EXPECT_EQ(g_rt.live_device_bytes - base.live_device_bytes, nf_bytes)
          << "m_lo > 0 rank must allocate zero GOldMoments bytes";

      g_rt.d2d_copies.clear();
      g_rt.heating_launches.clear();
      diag.loop(G_arr, &fields, /*dt=*/0.05, /*counter=*/0, /*time=*/0.0);
      EXPECT_EQ(g_rt.d2d_copies.size(), 3u);

      g_rt.d2d_copies.clear();
      g_rt.heating_launches.clear();
      diag.loop(G_arr, &fields, /*dt=*/0.05, /*counter=*/1, /*time=*/0.05);
      EXPECT_EQ(g_rt.heating_launches.size(), 0u)
          << "m_lo > 0 rank must skip turbulent_heating_summand launch";
      EXPECT_EQ(g_rt.d2d_copies.size(), 3u);
    }
    expect_restored_to_baseline(base);
  }

  // 2. Multi-rank Hermite split with nhermite = 4, nprocs = 2 on iproc = 0:
  //    m_lo = 0, Nm = 2, m_ghost = 2 => 4 Hermite planes (M = 0..3) are in-bounds from G[0]->G(), so full
  //    Diagnostics_GK::loop write steps (including 4-plane HeatFluxDiagnostic / HeatFluxAparDiagnostic) execute with
  //    zero device-slice bounds errors.
  {
    DeckFile file(make_host_deck(8, 8, 4, 2, 4, 1, /*fluxes=*/true, /*nwrite=*/2));
    Parameters pars(0, 2, MPI_COMM_WORLD);
    pars.parallel_io = false;
    pars.get_nml_vars(file.name());
    Grids grids(&pars);
    ASSERT_EQ(grids.m_lo, 0);
    ASSERT_EQ(grids.Nm, 2);
    ASSERT_GE(grids.m_ghost, 2);
    S_alpha_geo geo(&pars, &grids);
    geo.vol_fac[0] = 1.25f;
    geo.kperp2[1] = 0.3f;
    sync_grid_symbols(grids);
    MomentsG g0(&pars, &grids, 0);
    MomentsG* G_arr[1] = {&g0};
    Fields fields(&pars, &grids, false);

    const size_t plane_elems = static_cast<size_t>(grids.NakyNakxNz) * static_cast<size_t>(grids.Nl);
    for (int m = -grids.m_ghost; m < grids.Nm + grids.m_ghost; ++m) {
      for (size_t k = 0; k < plane_elems; ++k) {
        g0.Gm(m)[k] = make_cuComplex(static_cast<float>(m + 3), 0.25f);
      }
    }
    fields.phi[1] = make_cuComplex(0.6f, -0.1f);
    fields.apar[1] = make_cuComplex(0.5f, 0.2f);

    const RuntimeBaseline base = snapshot_rt();
    {
      Diagnostics_GK diag(&pars, &grids, &geo, nullptr, nullptr);
      g_rt.d2d_copies.clear();
      diag.loop(G_arr, &fields, /*dt=*/0.05, /*counter=*/0, /*time=*/0.0);
      ASSERT_EQ(g_rt.d2d_copies.size(), 4u);
      EXPECT_EQ(g_rt.d2d_copies[3].bytes, 2u * plane_elems * sizeof(cuComplex));

      g0.Gm(0)[1] = make_cuComplex(-4.0f, 0.5f);
      fields.phi[1] = make_cuComplex(-0.2f, 0.7f);
      g_rt.heating_launches.clear();
      diag.loop(G_arr, &fields, /*dt=*/0.05, /*counter=*/1, /*time=*/0.05);
      ASSERT_EQ(g_rt.heating_launches.size(), 1u);
      EXPECT_TRUE(std::isfinite(g_rt.heating_launches[0].heat[1]) && g_rt.heating_launches[0].heat[1] != 0.0f);
    }
    expect_restored_to_baseline(base);
  }

  // 3. Multi-rank Hermite split with nhermite = 2, nprocs = 2 on iproc = 0:
  //    m_lo = 0, Nm = 1, m_ghost = 2 => G[0]->G() has 3 planes (M = 0, 1, 2) with global m = 1 in upper ghost Gm(1).
  //    Verify Diagnostics_GK::loop snapshot capture at counter = 0 copies 2 planes (including Gm(1)) and exercise
  //    TurbulentHeatingDiagnostic directly (avoiding 4-plane HeatFluxDiagnostic on a 3-plane MomentsG).
  {
    DeckFile file(make_host_deck(8, 8, 4, 2, 2, 1, /*fluxes=*/true, /*nwrite=*/2));
    Parameters pars(0, 2, MPI_COMM_WORLD);
    pars.parallel_io = false;
    pars.get_nml_vars(file.name());
    Grids grids(&pars);
    ASSERT_EQ(grids.m_lo, 0);
    ASSERT_EQ(grids.Nm, 1);
    ASSERT_GE(grids.m_ghost, 1);
    S_alpha_geo geo(&pars, &grids);
    geo.vol_fac[0] = 1.25f;
    geo.kperp2[1] = 0.35f;
    sync_grid_symbols(grids);
    MomentsG g0(&pars, &grids, 0);
    MomentsG* G_arr[1] = {&g0};
    Fields fields(&pars, &grids, false);
    Fields fields_old(&pars, &grids, false);

    const size_t s_elems = static_cast<size_t>(grids.NakyNakxNz);
    const size_t plane_elems = s_elems * static_cast<size_t>(grids.Nl);
    for (int m = -grids.m_ghost; m < grids.Nm + grids.m_ghost; ++m) {
      std::memset(g0.Gm(m), 0, plane_elems * sizeof(cuComplex));
    }
    g0.Gm(-1)[1] = make_cuComplex(-999.0f, 0.0f);
    g0.Gm(0)[1] = make_cuComplex(11.0f, 1.0f);
    g0.Gm(1)[1] = make_cuComplex(22.0f, 0.0f);
    fields.apar[1] = make_cuComplex(0.5f, 0.0f);

    const RuntimeBaseline base = snapshot_rt();
    {
      Diagnostics_GK diag(&pars, &grids, &geo, nullptr, nullptr);
      GOldMoments g_old_narrow(&grids);
      NetCDF ncdf_th(&pars, &grids, &geo, ".th.nc");
      AllSpectraCalcs all_spectra_th(&grids, ncdf_th.nc_dims);
      TurbulentHeatingDiagnostic th_diag(&pars, &grids, &geo, nullptr, &ncdf_th, &all_spectra_th);
      ncdf_th.sync_defined();
      float* tmpf_d = nullptr;
      checkCuda(cudaMalloc(reinterpret_cast<void**>(&tmpf_d), s_elems * sizeof(float)));

      g_rt.d2d_copies.clear();
      diag.loop(G_arr, &fields, /*dt=*/0.05, /*counter=*/0, /*time=*/0.0);
      ASSERT_EQ(g_rt.d2d_copies.size(), 4u);
      const D2DCopyRecord c = g_rt.d2d_copies[3];
      EXPECT_EQ(c.src, g0.G());
      EXPECT_EQ(c.bytes, 2u * plane_elems * sizeof(cuComplex))
          << "Nm = 1 with m_ghost >= 1 must copy both Gm(0) and upper ghost Gm(1)";
      const auto* dst = static_cast<const cuComplex*>(c.dst);
      EXPECT_FLOAT_EQ(dst[1].x, 11.0f);
      EXPECT_FLOAT_EQ(dst[plane_elems + 1].x, 22.0f)
          << "Upper ghost Gm(1) must be captured into plane 1 of GOldMoments";

      fields_old.copyPhiFrom(&fields);
      fields_old.copyAparFrom(&fields);
      fields_old.copyBparFrom(&fields);
      g_old_narrow.capture(G_arr);

      g0.Gm(1)[1] = make_cuComplex(0.0f, 0.0f);
      g_rt.heating_launches.clear();
      th_diag.set_dt_data(&g_old_narrow, &fields_old, 0.05f);
      th_diag.calculate_and_write(G_arr, &fields, nullptr, tmpf_d);
      ncdf_th.nc_grids->write_time(0.05);
      ncdf_th.sync();
      ASSERT_EQ(g_rt.heating_launches.size(), 1u);
      EXPECT_NE(g_rt.heating_launches[0].heat[1], 0.0f)
          << "Heating summand must reflect upper ghost Gm(1) change on Nm = 1, m_ghost >= 1";
      checkCuda(cudaFree(tmpf_d));
    }
    expect_restored_to_baseline(base);
  }

  // 4. Unsplit single-Hermite deck (nhermite = 1, nprocs = 1 => Nm = 1, m_ghost = 0):
  //    G[0] has only 1 plane allocated; GOldMoments allocates 2 zeroed planes (despite 0x5A heap poison!) and copies
  //    exactly 1 plane (never reading past G[0]), and TurbulentHeatingDiagnostic consumes that 2-plane GOldMoments
  //    snapshot cleanly against a 2-plane current MomentsG.
  {
    DeckFile file(make_host_deck(8, 8, 4, 2, 1, 1, /*fluxes=*/true, /*nwrite=*/2));
    Parameters pars(0, 1, MPI_COMM_WORLD);
    pars.parallel_io = false;
    pars.get_nml_vars(file.name());
    Grids grids(&pars);
    ASSERT_EQ(grids.m_lo, 0);
    ASSERT_EQ(grids.Nm, 1);
    ASSERT_EQ(grids.m_ghost, 0);
    S_alpha_geo geo(&pars, &grids);
    geo.vol_fac[0] = 1.25f;
    geo.kperp2[1] = 0.25f;
    sync_grid_symbols(grids);
    MomentsG g0(&pars, &grids, 0);
    MomentsG* G_arr[1] = {&g0};
    Fields fields(&pars, &grids, false);
    Fields fields_old(&pars, &grids, false);

    DeckFile file_cur(make_host_deck(8, 8, 4, 2, 2, 1, /*fluxes=*/false, /*nwrite=*/2));
    Parameters pars_cur(0, 1, MPI_COMM_WORLD);
    pars_cur.parallel_io = false;
    pars_cur.get_nml_vars(file_cur.name());
    Grids grids_cur(&pars_cur);
    MomentsG g_cur2(&pars_cur, &grids_cur, 0);
    MomentsG* G_cur2_arr[1] = {&g_cur2};

    const size_t s_elems = static_cast<size_t>(grids.NakyNakxNz);
    const size_t plane_elems = s_elems * static_cast<size_t>(grids.Nl);
    std::memset(g0.Gm(0), 0, plane_elems * sizeof(cuComplex));
    std::memset(g_cur2.Gm(0), 0, 2u * plane_elems * sizeof(cuComplex));
    g0.Gm(0)[1] = make_cuComplex(7.5f, -2.5f);
    fields.phi[1] = make_cuComplex(0.3f, 0.1f);

    const RuntimeBaseline base = snapshot_rt();
    {
      Diagnostics_GK diag(&pars, &grids, &geo, nullptr, nullptr);
      GOldMoments g_old_nm1(&grids);
      NetCDF ncdf_th(&pars, &grids, &geo, ".th.nc");
      AllSpectraCalcs all_spectra_th(&grids, ncdf_th.nc_dims);
      TurbulentHeatingDiagnostic th_diag(&pars, &grids, &geo, nullptr, &ncdf_th, &all_spectra_th);
      ncdf_th.sync_defined();
      float* tmpf_d = nullptr;
      checkCuda(cudaMalloc(reinterpret_cast<void**>(&tmpf_d), s_elems * sizeof(float)));

      g_rt.d2d_copies.clear();
      diag.loop(G_arr, &fields, /*dt=*/0.05, /*counter=*/0, /*time=*/0.0);
      ASSERT_EQ(g_rt.d2d_copies.size(), 4u);
      const D2DCopyRecord c = g_rt.d2d_copies[3];
      EXPECT_EQ(c.src, g0.G());
      EXPECT_EQ(c.bytes, 1u * plane_elems * sizeof(cuComplex))
          << "Unsplit Nm = 1, m_ghost = 0 must copy only 1 plane to stay within G[0] bounds";
      const auto* dst = static_cast<const cuComplex*>(c.dst);
      EXPECT_FLOAT_EQ(dst[1].x, 7.5f);
      for (size_t k = 0; k < plane_elems; ++k) {
        EXPECT_EQ(dst[plane_elems + k].x, 0.0f) << "Plane 1 real part must be zero-initialized at k=" << k;
        EXPECT_EQ(dst[plane_elems + k].y, 0.0f) << "Plane 1 imag part must be zero-initialized at k=" << k;
      }

      fields_old.copyPhiFrom(&fields);
      fields_old.copyAparFrom(&fields);
      fields_old.copyBparFrom(&fields);
      g_old_nm1.capture(G_arr);

      g_cur2.Gm(0)[1] = make_cuComplex(-3.0f, 1.5f);
      fields.phi[1] = make_cuComplex(-0.2f, 0.4f);
      g_rt.heating_launches.clear();
      th_diag.set_dt_data(&g_old_nm1, &fields_old, 0.05f);
      th_diag.calculate_and_write(G_cur2_arr, &fields, nullptr, tmpf_d);
      ncdf_th.nc_grids->write_time(0.05);
      ncdf_th.sync();
      ASSERT_EQ(g_rt.heating_launches.size(), 1u);
      EXPECT_TRUE(std::isfinite(g_rt.heating_launches[0].heat[1]) && g_rt.heating_launches[0].heat[1] != 0.0f);
      checkCuda(cudaFree(tmpf_d));
    }
    expect_restored_to_baseline(base);
  }
}

}  // namespace

int main(int argc, char* argv[])
{
  setenv("CUDA_VISIBLE_DEVICES", "", 1);
  setenv("ROCR_VISIBLE_DEVICES", "", 1);
  ::testing::InitGoogleTest(&argc, argv);
  MPI_Init(&argc, &argv);
  gx_init_file_io();
  const int status = RUN_ALL_TESTS();
  MPI_Finalize();
  return status;
}
#endif  // !__CUDA_ARCH__ && !__HIP_DEVICE_COMPILE__
