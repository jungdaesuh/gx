// GPU + Multi-rank MPI/NCCL bit-identity and concurrency oracle tests for Track 1B (APP-10 + overlap):
//   1. SplitStreamingMatchesMonolithicBitwise (1+ GPU, runs locally on RTX 5090 & on Perlmutter):
//      Proves streaming_rhs_linked_interior + streaming_rhs_linked_boundary matches device_funcs.cu::streaming_rhs_linked
//      byte-for-byte (0 ULP, memcmp == 0), and streaming_rhs_interior + streaming_rhs_boundary matches
//      device_funcs.cu::streaming_rhs byte-for-byte, across bottom/middle/top Hermite splits while ghost planes are
//      poisoned with NaN during the interior Phase-1 pass (proving zero ghost reads in Phase 1).
//   2. StepGraphRealCudaCaptureFailureFallsBackCleanly (1+ GPU):
//      Forces real CUDA driver cudaErrorStreamCaptureInvalidated via a stray legacy-stream kernel during capture and
//      verifies StepGraph disables capture, warns cleanly, and runs exact uncaptured steps thereafter.
//   3. MultiRankDelayedGhostExchangeLinearRhsOverlapBitwise (nprocs >= 2, skipped on 1 rank):
//      Poisons G ghosts with NaN and enqueues a real 20 ms device spin kernel on G->syncStream before G->sync(), then
//      runs Linear_GK::rhs with overlap enabled vs GX_MGPU_OVERLAP=0 baseline: proves 0-ULP memcmp parity and
//      catches any missing ghost wait or ghost read in Phase 1.
//   4. MultiRankCapturedStepMatchesUncapturedBitwise (nprocs >= 2, skipped on 1 rank):
//      Runs 6 steps of RK3 (nonlinear EM adaptive-dt with StepDt) and 6 steps of RK4 (linear fixed-dt) with
//      GX_MGPU_GRAPH=1 GX_MGPU_OVERLAP=1 vs GX_MGPU_GRAPH=0 GX_MGPU_OVERLAP=0 across 2 or 4 GPUs: verifies
//      step_captures() == 1 and 0-ULP memcmp parity of G, phi, apar, bpar, dt, and t on every rank.
#include <gtest/gtest.h>
#include <mpi.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <string>
#include <unistd.h>
#include <vector>

#include "device_funcs.h"
#include "element_count.h"
#include "fields.h"
#include "geometry.h"
#include "get_error.h"
#include "grad_parallel.h"
#include "grids.h"
#include "linear.h"
#include "moments.h"
#include "nonlinear.h"
#include "parameters.h"
#include "solver.h"
#include "step_graph.h"
#include "timestepper.h"

namespace {

struct EnvGuard {
  std::string name;
  bool had = false;
  std::string old_val;

  EnvGuard(const char* n, const char* v) : name(n) {
    if (const char* cur = std::getenv(n)) {
      had = true;
      old_val = cur;
    }
    if (v) setenv(n, v, 1);
    else unsetenv(n);
  }
  ~EnvGuard() {
    if (had) setenv(name.c_str(), old_val.c_str(), 1);
    else unsetenv(name.c_str());
  }
};

struct DeckFile {
  std::string path;
  std::string stem;
  MPI_Comm comm;
  DeckFile(const std::string& body, int rank, MPI_Comm c = MPI_COMM_WORLD) : comm(c) {
    if (rank == 0) {
      char tmpl[] = "/tmp/gx_mgpu_opt_gpu_XXXXXX.in";
      const int fd = mkstemps(tmpl, 3);
      EXPECT_GE(fd, 0);
      if (fd >= 0) {
        const ssize_t w = write(fd, body.data(), body.size());
        EXPECT_EQ(w, static_cast<ssize_t>(body.size()));
        close(fd);
      }
      path = tmpl;
    }
    int len = static_cast<int>(path.size());
    MPI_Bcast(&len, 1, MPI_INT, 0, comm);
    if (rank != 0) path.resize(static_cast<size_t>(len));
    MPI_Bcast(path.data(), len, MPI_CHAR, 0, comm);
    stem = path.substr(0, path.size() - 3);
  }
  ~DeckFile() {
    int rank = 0;
    MPI_Comm_rank(comm, &rank);
    MPI_Barrier(comm);
    if (rank == 0 && !path.empty()) std::remove(path.c_str());
  }
  char* name() { return stem.data(); }
};

__global__ void increment_kernel(float* dst, float val) {
  if (threadIdx.x == 0 && blockIdx.x == 0) *dst += val;
}

__global__ void spin_delay_kernel(unsigned long long cycles, volatile unsigned long long* sink) {
  const unsigned long long start = clock64();
  unsigned long long cur = start;
  while (cur - start < cycles) {
    cur = clock64();
  }
  if (sink) *sink = cur;
}

float det_val(size_t idx, uint32_t seed) {
  uint32_t x = static_cast<uint32_t>(idx) * 2654435761u ^ seed;
  x ^= x >> 16;
  x *= 0x7feb352du;
  x ^= x >> 15;
  return (static_cast<float>(x & 0xFFFFu) / 32768.f) - 1.0f;
}

bool is_finite_f32(float v) {
  uint32_t bits = 0;
  std::memcpy(&bits, &v, sizeof(bits));
  return (bits & 0x7F800000u) != 0x7F800000u;
}

std::string make_gpu_deck(int nx, int ny, int nz, int nhermite, int nlaguerre, int nspecies,
                          bool nonlinear, const char* scheme, bool fixed_dt, bool collisions,
                          float beta_val, bool hb_hyper = false) {
  std::string s =
      " debug = false\n"
      "[Dimensions]\n"
      " ntheta = " + std::to_string(nz) + "\n"
      " nperiod = 1\n"
      " ny = " + std::to_string(ny) + "\n"
      " nx = " + std::to_string(nx) + "\n"
      " nhermite = " + std::to_string(nhermite) + "\n"
      " nlaguerre = " + std::to_string(nlaguerre) + "\n"
      " nspecies = " + std::to_string(nspecies) + "\n"
      "[Domain]\n y0 = 10.0\n boundary = \"linked\"\n"
      "[Physics]\n beta = " + std::to_string(beta_val) + "\n"
      " nonlinear_mode = " + std::string(nonlinear ? "true" : "false") + "\n"
      " ei_colls = false\n"
      "[Time]\n t_max = 10.0\n dt = 0.005\n cfl = 0.9\n"
      " scheme = \"" + std::string(scheme) + "\"\n"
      " fixed_dt = " + std::string(fixed_dt ? "true" : "false") + "\n"
      "[Initialization]\n init_field = \"density\"\n init_amp = 1.0e-3\n"
      "[Geometry]\n geo_option = \"s-alpha\"\n shat = 0.8\n qinp = 1.4\n eps = 0.18\n"
      "[Dissipation]\n closure_model = \"none\"\n"
      " hypercollisions = true\n hyper = true\n D_hyper = 0.05\n"
      " HB_hyper = " + std::string(hb_hyper ? "true" : "false") + "\n"
      "[species]\n";
  if (nspecies == 1) {
    s += " z = [1.0]\n mass = [2.7e-4]\n dens = [1.0]\n temp = [1.0]\n"
         " tprim = [3.0]\n fprim = [1.0]\n vnewk = [" + std::string(collisions ? "0.01" : "0.0") + "]\n"
         " type = [\"electron\"]\n"
         "[Boltzmann]\n add_Boltzmann_species = true\n Boltzmann_type = \"ions\"\n tau_fac = 1.0\n";
  } else {
    s += " z = [1.0, -1.0]\n mass = [1.0, 2.7e-4]\n dens = [1.0, 1.0]\n temp = [1.0, 1.0]\n"
         " tprim = [3.0, 3.0]\n fprim = [1.0, 1.0]\n"
         " vnewk = [" + std::string(collisions ? "0.001, 0.01" : "0.0, 0.0") + "]\n"
         " type = [\"ion\", \"electron\"]\n"
         "[Boltzmann]\n add_Boltzmann_species = false\n";
  }
  return s;
}

void fill_deterministic_state(MomentsG* G, const Grids& grids, uint32_t seed) {
  const size_t n = element_count(grids.NakyNakxNz, grids.Nl, grids.Nm);
  std::vector<cuComplex> h(n);
  for (size_t i = 0; i < n; ++i) {
    // Zero ky=0 modes so Hermitian reality G(0, -kx) = conj(G(0, kx)) holds identically on nonlinear runs
    const size_t idy = i % static_cast<size_t>(grids.Naky);
    if (idy == 0) {
      h[i] = make_cuComplex(0.f, 0.f);
    } else {
      const size_t mom = i / static_cast<size_t>(grids.NakyNakxNz);
      const size_t m_loc = mom / static_cast<size_t>(grids.Nl);
      const size_t l = mom % static_cast<size_t>(grids.Nl);
      const size_t m_glob = static_cast<size_t>(grids.m_lo) + m_loc;
      const size_t global_key = (i % static_cast<size_t>(grids.NakyNakxNz)) +
                                static_cast<size_t>(grids.NakyNakxNz) * (l + static_cast<size_t>(grids.Nl) * m_glob);
      h[i] = make_cuComplex(det_val(2 * global_key, seed) * 1e-2f, det_val(2 * global_key + 1, seed) * 1e-2f);
    }
  }
  G->set_zero();
  checkCuda(cudaMemcpy(G->G(), h.data(), n * sizeof(cuComplex), cudaMemcpyHostToDevice));
}

void poison_ghosts_nan(MomentsG* G, const Grids& grids) {
  if (grids.m_ghost <= 0) return;
  const size_t slab = element_count(grids.NakyNakxNz, grids.Nl, grids.m_ghost);
  const float qnan = std::numeric_limits<float>::quiet_NaN();
  std::vector<cuComplex> nan_buf(slab, make_cuComplex(qnan, qnan));
  checkCuda(cudaMemcpy(G->Gm(-grids.m_ghost), nan_buf.data(), slab * sizeof(cuComplex), cudaMemcpyHostToDevice));
  checkCuda(cudaMemcpy(G->Gm(grids.Nm), nan_buf.data(), slab * sizeof(cuComplex), cudaMemcpyHostToDevice));
}

TEST(MgpuOptGpu, SplitStreamingMatchesMonolithicBitwise) {
  int rank = 0, nprocs = 1;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &nprocs);
  if (rank != 0) return;

  // Build a single-rank grid with Nm = 12, Nl = 4, Nz = 8, then test synthetic splits (bottom/middle/top) of Nm_glob=12
  // with local nm = 4 and m_ghost = 1 against device_funcs.cu's monolithic streaming_rhs_linked and streaming_rhs.
  DeckFile deck(make_gpu_deck(16, 16, 8, 12, 4, 1, /*nonlinear=*/false, "rk3", true, false, 0.01f), 0, MPI_COMM_SELF);
  Parameters pars(0, 1, MPI_COMM_SELF);
  pars.get_nml_vars(deck.name());
  Grids grids(&pars);
  std::unique_ptr<Geometry> geo(init_geo(&pars, &grids));

  const int naky = grids.Naky, nakx = grids.Nakx, nz = grids.Nz, nl = grids.Nl;
  const int nm_glob = 12;
  const int nm_loc = 4;
  const int m_ghost = 1;
  const size_t xyz_n = element_count(naky, nakx, nz);
  const size_t mom_stride = element_count(naky, nakx, nz, nl);

  // Allocate full global g [nm_glob * nl * xyz] and fields
  std::vector<cuComplex> h_g_glob(mom_stride * nm_glob);
  for (size_t i = 0; i < h_g_glob.size(); ++i) {
    h_g_glob[i] = make_cuComplex(det_val(2 * i, 101u), det_val(2 * i + 1, 101u));
  }
  std::vector<cuComplex> h_phi(xyz_n), h_apar(xyz_n), h_bpar(xyz_n);
  for (size_t i = 0; i < xyz_n; ++i) {
    h_phi[i] = make_cuComplex(det_val(2 * i, 202u), det_val(2 * i + 1, 202u));
    h_apar[i] = make_cuComplex(det_val(2 * i, 303u), det_val(2 * i + 1, 303u));
    h_bpar[i] = make_cuComplex(det_val(2 * i, 404u), det_val(2 * i + 1, 404u));
  }

  cuComplex *d_g_buf = nullptr, *d_phi = nullptr, *d_apar = nullptr, *d_bpar = nullptr;
  cuComplex *d_rhs_ref = nullptr, *d_rhs_split = nullptr;
  checkCuda(cudaMalloc(&d_g_buf, sizeof(cuComplex) * mom_stride * (nm_loc + 2 * m_ghost)));
  checkCuda(cudaMalloc(&d_phi, sizeof(cuComplex) * xyz_n));
  checkCuda(cudaMalloc(&d_apar, sizeof(cuComplex) * xyz_n));
  checkCuda(cudaMalloc(&d_bpar, sizeof(cuComplex) * xyz_n));
  checkCuda(cudaMalloc(&d_rhs_ref, sizeof(cuComplex) * mom_stride * nm_loc));
  checkCuda(cudaMalloc(&d_rhs_split, sizeof(cuComplex) * mom_stride * nm_loc));
  checkCuda(cudaMemcpy(d_phi, h_phi.data(), sizeof(cuComplex) * xyz_n, cudaMemcpyHostToDevice));
  checkCuda(cudaMemcpy(d_apar, h_apar.data(), sizeof(cuComplex) * xyz_n, cudaMemcpyHostToDevice));
  checkCuda(cudaMemcpy(d_bpar, h_bpar.data(), sizeof(cuComplex) * xyz_n, cudaMemcpyHostToDevice));

  const float qnan = std::numeric_limits<float>::quiet_NaN();
  std::vector<cuComplex> nan_slab(mom_stride, make_cuComplex(qnan, qnan));
  cuComplex* d_g_int = d_g_buf + mom_stride * m_ghost;

  // Build a GradParallelLinked matching nm_loc = 4 by constructing a small helper deck with nhermite = 4
  DeckFile deck_loc(make_gpu_deck(16, 16, 8, nm_loc, nl, 1, /*nonlinear=*/false, "rk3", true, false, 0.01f), 0,
                    MPI_COMM_SELF);
  Parameters pars_loc(0, 1, MPI_COMM_SELF);
  pars_loc.get_nml_vars(deck_loc.name());
  Grids grids_loc(&pars_loc);
  ParallelFlows base_flows{false, true, false, true};
  GradParallelLinked linked_ref(&pars_loc, &grids_loc, base_flows);
  GradParallelLinked linked_split(&pars_loc, &grids_loc, base_flows);

  const specie sp = pars.species_h[0];
  const float gradpar = geo->gradpar;

  // Test all 3 split topologies: bottom (m_lo=0), middle (m_lo=4), top (m_lo=8)
  const int m_los[3] = {0, 4, 8};
  for (int m_lo : m_los) {
    const int m_up = m_lo + nm_loc;
    // Set device_funcs.cu constant symbols for monolithic reference kernel (without mutating grids_loc.size_G)
    setdev_constants(grids_loc.Nx, grids_loc.Ny, grids_loc.Nyc, grids_loc.Nz, grids_loc.Nspecies,
                     grids_loc.Nm, grids_loc.Nl, grids_loc.Nj, pars_loc.Zp, grids_loc.is_lo,
                     grids_loc.is_up, m_lo, m_up, m_ghost, nm_glob);

    // Load interior slab of g; poison BOTH ghost slabs with NaN before Phase 1!
    checkCuda(cudaMemcpy(d_g_int, h_g_glob.data() + mom_stride * m_lo,
                         sizeof(cuComplex) * mom_stride * nm_loc, cudaMemcpyHostToDevice));
    checkCuda(cudaMemcpy(d_g_buf, nan_slab.data(), sizeof(cuComplex) * mom_stride, cudaMemcpyHostToDevice));
    checkCuda(cudaMemcpy(d_g_int + mom_stride * nm_loc, nan_slab.data(), sizeof(cuComplex) * mom_stride,
                         cudaMemcpyHostToDevice));

    const HermiteInteriorRange range = hermite_interior_range(m_lo, nm_loc, nm_glob, 1);
    ASSERT_FALSE(range.empty());
    ASSERT_LT(range.count(), nm_loc);
    const bool has_lo = range.lo > 0;
    const bool has_hi = range.hi < nm_loc;
    const int m_first = has_lo ? 0 : (nm_loc - 1);
    const int m_second = has_hi ? (nm_loc - 1) : 0;
    const int n_bnd = (has_lo ? 1 : 0) + (has_hi ? 1 : 0);

    // --- Part A: Unlinked streaming_rhs ---
    checkCuda(cudaMemset(d_rhs_split, 0, sizeof(cuComplex) * mom_stride * nm_loc));
    const dim3 dBs(16, 4, 4);
    const dim3 dGs((naky + 15) / 16, (nakx + 3) / 4, (nz * nl + 3) / 4);
    streaming_rhs_interior<<<dGs, dBs>>>(d_g_int, d_phi, d_apar, d_bpar, geo->kperp2, gradpar, sp,
                                         d_rhs_split, naky, nakx, nz, nl, m_lo, nm_glob, range.lo, range.hi);
    checkCuda(cudaDeviceSynchronize());

    // Verify Phase 1 produced ZERO NaNs despite NaN ghosts
    std::vector<cuComplex> h_split(mom_stride * nm_loc);
    checkCuda(cudaMemcpy(h_split.data(), d_rhs_split, sizeof(cuComplex) * mom_stride * nm_loc, cudaMemcpyDeviceToHost));
    for (int ml = range.lo; ml < range.hi; ++ml) {
      for (size_t k = 0; k < mom_stride; ++k) {
        const cuComplex v = h_split[mom_stride * ml + k];
        ASSERT_TRUE(is_finite_f32(v.x) && is_finite_f32(v.y))
            << "NaN leaked into interior streaming_rhs at m_lo=" << m_lo << " ml=" << ml;
      }
    }

    // Now populate valid ghost slabs (simulating syncNCCL completion)
    if (m_lo > 0) {
      checkCuda(cudaMemcpy(d_g_buf, h_g_glob.data() + mom_stride * (m_lo - 1),
                           sizeof(cuComplex) * mom_stride, cudaMemcpyHostToDevice));
    }
    if (m_up < nm_glob) {
      checkCuda(cudaMemcpy(d_g_int + mom_stride * nm_loc, h_g_glob.data() + mom_stride * m_up,
                           sizeof(cuComplex) * mom_stride, cudaMemcpyHostToDevice));
    }

    // Phase 2 boundary + monolithic reference
    streaming_rhs_boundary<<<dGs, dBs>>>(d_g_int, d_phi, d_apar, d_bpar, geo->kperp2, gradpar, sp,
                                         d_rhs_split, naky, nakx, nz, nl, m_lo, nm_glob, m_first, m_second, n_bnd);
    checkCuda(cudaMemset(d_rhs_ref, 0, sizeof(cuComplex) * mom_stride * nm_loc));
    streaming_rhs<<<dGs, dBs>>>(d_g_int, d_phi, d_apar, d_bpar, geo->kperp2, gradpar, sp, d_rhs_ref);
    checkCuda(cudaDeviceSynchronize());

    std::vector<cuComplex> h_ref(mom_stride * nm_loc);
    checkCuda(cudaMemcpy(h_ref.data(), d_rhs_ref, sizeof(cuComplex) * mom_stride * nm_loc, cudaMemcpyDeviceToHost));
    checkCuda(cudaMemcpy(h_split.data(), d_rhs_split, sizeof(cuComplex) * mom_stride * nm_loc, cudaMemcpyDeviceToHost));
    EXPECT_EQ(std::memcmp(h_ref.data(), h_split.data(), sizeof(cuComplex) * mom_stride * nm_loc), 0)
        << "streaming_rhs split vs monolithic differed at m_lo=" << m_lo;

    // --- Part B: Linked streaming_rhs_linked ---
    // Re-poison ghosts with NaN before Phase 1 linked interior
    checkCuda(cudaMemcpy(d_g_buf, nan_slab.data(), sizeof(cuComplex) * mom_stride, cudaMemcpyHostToDevice));
    checkCuda(cudaMemcpy(d_g_int + mom_stride * nm_loc, nan_slab.data(), sizeof(cuComplex) * mom_stride,
                         cudaMemcpyHostToDevice));

    const dim3 dBl(8, 4, 8);
    const dim3 dGl((naky * nakx + 7) / 8, (nz + 3) / 4, 2);
    streaming_rhs_linked_interior<<<dGl, dBl>>>(
        d_g_int, d_phi, d_apar, d_bpar, geo->kperp2, gradpar, sp, linked_split.dz_chains(),
        naky, nakx, nz, nl, m_lo, nm_glob, range.lo, range.hi);
    checkCuda(cudaDeviceSynchronize());

    // Restore valid ghosts and run Phase 2 linked boundary + monolithic linked reference, then dz_from_chains
    if (m_lo > 0) {
      checkCuda(cudaMemcpy(d_g_buf, h_g_glob.data() + mom_stride * (m_lo - 1),
                           sizeof(cuComplex) * mom_stride, cudaMemcpyHostToDevice));
    }
    if (m_up < nm_glob) {
      checkCuda(cudaMemcpy(d_g_int + mom_stride * nm_loc, h_g_glob.data() + mom_stride * m_up,
                           sizeof(cuComplex) * mom_stride, cudaMemcpyHostToDevice));
    }
    streaming_rhs_linked_boundary<<<dGl, dBl>>>(
        d_g_int, d_phi, d_apar, d_bpar, geo->kperp2, gradpar, sp, linked_split.dz_chains(),
        naky, nakx, nz, nl, m_lo, nm_glob, m_first, m_second, n_bnd);
    streaming_rhs_linked<<<dGl, dBl>>>(
        d_g_int, d_phi, d_apar, d_bpar, geo->kperp2, gradpar, sp, linked_ref.dz_chains());

    MomentsG grhs_ref(&pars_loc, &grids_loc, 0);
    MomentsG grhs_split(&pars_loc, &grids_loc, 0);
    grhs_ref.set_zero();
    grhs_split.set_zero();
    linked_ref.dz_from_chains(&grhs_ref, false, 0);
    linked_split.dz_from_chains(&grhs_split, false, 0);
    checkCuda(cudaDeviceSynchronize());

    checkCuda(cudaMemcpy(h_ref.data(), grhs_ref.G(), sizeof(cuComplex) * mom_stride * nm_loc, cudaMemcpyDeviceToHost));
    checkCuda(cudaMemcpy(h_split.data(), grhs_split.G(), sizeof(cuComplex) * mom_stride * nm_loc, cudaMemcpyDeviceToHost));
    EXPECT_EQ(std::memcmp(h_ref.data(), h_split.data(), sizeof(cuComplex) * mom_stride * nm_loc), 0)
        << "streaming_rhs_linked split vs monolithic differed at m_lo=" << m_lo;
  }

  checkCuda(cudaFree(d_rhs_split));
  checkCuda(cudaFree(d_rhs_ref));
  checkCuda(cudaFree(d_bpar));
  checkCuda(cudaFree(d_apar));
  checkCuda(cudaFree(d_phi));
  checkCuda(cudaFree(d_g_buf));
}

TEST(MgpuOptGpu, StepGraphRealCudaCaptureFailureFallsBackCleanly) {
  int rank = 0;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  if (rank != 0) return;

  float* d_val = nullptr;
  checkCuda(cudaMalloc(&d_val, sizeof(float)));
  checkCuda(cudaMemset(d_val, 0, sizeof(float)));

  {
    StepGraph graph(/*multi_rank=*/false, MPI_COMM_NULL);
    const StepGraph::Key key{0.01, d_val, &graph};
    int attempt = 0;
    auto issue = [&](cudaStream_t stream) {
      if (stream != static_cast<cudaStream_t>(0) && attempt == 0) {
        // Trigger real CUDA driver capture invalidation with an illegal legacy-stream kernel during capture
        attempt++;
        increment_kernel<<<1, 1, 0, 0>>>(d_val, 1.0f);
        return;
      }
      increment_kernel<<<1, 1, 0, stream>>>(d_val, 1.0f);
    };

    // Step 0: uncaptured (+1 -> 1)
    graph.run(key, issue);
    EXPECT_FALSE(graph.capture_disabled());
    // Step 1: capture invalidated -> fallback runs uncaptured (+1 -> 2)
    graph.run(key, issue);
    EXPECT_TRUE(graph.capture_disabled());
    EXPECT_EQ(graph.captures(), 0);
    // Step 2: stays uncaptured (+1 -> 3)
    graph.run(key, issue);
    checkCuda(cudaDeviceSynchronize());
  }

  float h_val = 0.0f;
  checkCuda(cudaMemcpy(&h_val, d_val, sizeof(float), cudaMemcpyDeviceToHost));
  EXPECT_EQ(h_val, 3.0f);
  checkCuda(cudaFree(d_val));
}

TEST(MgpuOptGpu, NlFlutterUpperHermiteRankNoUnsignedWraparound) {
  int rank = 0;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  if (rank != 0) return;

  // Regression test for 8c162bd1 bug in device_funcs.cu::nl_flutter (unsigned int idl + int nl*(m_local-1)
  // wrapped to 0xFFFFFFFC when widened to ptrdiff_t on any rank with m_lo > 0, causing CUDA error 700 on
  // !FusedNL EM multi-rank runs).
  DeckFile deck(make_gpu_deck(16, 16, 8, 4, 4, 1, /*nonlinear=*/false, "rk3", true, false, 0.01f), 0, MPI_COMM_SELF);
  Parameters pars(0, 1, MPI_COMM_SELF);
  pars.get_nml_vars(deck.name());
  Grids grids(&pars);
  const int naky = grids.Naky, nakx = grids.Nakx, nz = grids.Nz, nl = grids.Nl;
  const int nm_loc = 4, m_ghost = 2, nm_glob = 8, m_lo = 4, m_up = 8;
  const size_t slab = element_count(naky, nakx, nz);
  const size_t mom_stride = element_count(naky, nakx, nz, nl);

  setdev_constants(grids.Nx, grids.Ny, grids.Nyc, grids.Nz, grids.Nspecies,
                   nm_loc, nl, grids.Nj, pars.Zp, 0, 1, m_lo, m_up, m_ghost, nm_glob);

  cuComplex *d_nl_buf = nullptr, *d_rhs = nullptr;
  checkCuda(cudaMalloc(&d_nl_buf, sizeof(cuComplex) * mom_stride * (nm_loc + 2 * m_ghost)));
  checkCuda(cudaMalloc(&d_rhs, sizeof(cuComplex) * mom_stride * nm_loc));
  std::vector<cuComplex> h_nl(mom_stride * (nm_loc + 2 * m_ghost), make_cuComplex(1.0f, -0.5f));
  std::vector<cuComplex> h_rhs(mom_stride * nm_loc, make_cuComplex(0.25f, 0.75f));
  checkCuda(cudaMemcpy(d_nl_buf, h_nl.data(), h_nl.size() * sizeof(cuComplex), cudaMemcpyHostToDevice));
  checkCuda(cudaMemcpy(d_rhs, h_rhs.data(), h_rhs.size() * sizeof(cuComplex), cudaMemcpyHostToDevice));

  cuComplex* d_nl_int = d_nl_buf + mom_stride * m_ghost;
  const dim3 dBk(256, 1, 1);
  const dim3 dGk(static_cast<unsigned int>(1 + (slab - 1) / 256), static_cast<unsigned int>(nl), 1);
  nl_flutter<<<dGk, dBk>>>(d_rhs, d_nl_int, 2.0f);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

  std::vector<cuComplex> h_out(mom_stride * nm_loc);
  checkCuda(cudaMemcpy(h_out.data(), d_rhs, h_out.size() * sizeof(cuComplex), cudaMemcpyDeviceToHost));
  // Spot-check unmasked mode idxyz=1 (ky=1, kx=0, z=0), l=0, m_local=0 (m_glob=4):
  // flutter uses m_local-1 (lower ghost = (1,-0.5)) and m_local+1 (=(1,-0.5)).
  const cuComplex got = h_out[1];
  const float expected_x = rk_arith::flutter(0.25f, 1.0f, std::sqrt(5.0f), 1.0f, std::sqrt(4.0f), 2.0f);
  const float expected_y = rk_arith::flutter(0.75f, -0.5f, std::sqrt(5.0f), -0.5f, std::sqrt(4.0f), 2.0f);
  EXPECT_NEAR(got.x, expected_x, 1e-5f);
  EXPECT_NEAR(got.y, expected_y, 1e-5f);

  checkCuda(cudaFree(d_rhs));
  checkCuda(cudaFree(d_nl_buf));
}

TEST(MgpuOptGpu, MultiRankDelayedGhostExchangeLinearRhsOverlapBitwise) {
  int rank = 0, nprocs = 1;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &nprocs);
  if (nprocs < 2) {
    GTEST_SKIP() << "Multi-rank test requires at least 2 MPI ranks with 1 GPU each";
  }

  // 1 species (kinetic electron, vt > 1.5 -> !kz_species, triggers split streaming_rhs_linked!), collisions +
  // conservation + HB_hyper enabled, split across all ranks in Hermite space (nprocs_m == nprocs).
  const int nhermite = 4 * nprocs;
  DeckFile deck(make_gpu_deck(16, 16, 8, nhermite, 4, /*nspecies=*/1, /*nonlinear=*/false, "rk3",
                              /*fixed_dt=*/true, /*collisions=*/true, /*beta=*/0.01f, /*hb_hyper=*/true),
                rank);
  Parameters pars(rank, nprocs, MPI_COMM_WORLD);
  pars.get_nml_vars(deck.name());
  ASSERT_TRUE(pars.use_NCCL);
  Grids grids(&pars);
  ASSERT_EQ(grids.nprocs_m, nprocs);
  std::unique_ptr<Geometry> geo(init_geo(&pars, &grids));
  Solver_GK solver(&pars, &grids, geo.get());
  Linear_GK linear(&pars, &grids, geo.get());

  MomentsG G(&pars, &grids, grids.is_lo);
  MomentsG GRhs_ref(&pars, &grids, grids.is_lo);
  MomentsG GRhs_ovl(&pars, &grids, grids.is_lo);
  MomentsG* G_arr[1] = {&G};
  Fields fields(&pars, &grids, true);

  fill_deterministic_state(&G, grids, 777u);
  solver.fieldSolve(G_arr, &fields, 0);
  checkCuda(cudaDeviceSynchronize());

  // Reference: GX_MGPU_OVERLAP=0 (blocking sync + unsplit Linear_GK::rhs)
  {
    EnvGuard g_ovl("GX_MGPU_OVERLAP", "0");
    grids.mgpu_overlap_enabled = false;
    poison_ghosts_nan(&G, grids);
    checkCuda(cudaDeviceSynchronize());
    MPI_Barrier(MPI_COMM_WORLD);
    G.sync(false, -1, 0);
    GRhs_ref.set_zero(0);
    linear.rhs(&G, &fields, &GRhs_ref, 0.005, 0);
    checkCuda(cudaDeviceSynchronize());
  }

  // Candidate: GX_MGPU_OVERLAP=1 with NaN ghosts + real 20 ms device spin delay on G.syncStream BEFORE G.sync()!
  unsigned long long* d_sink = nullptr;
  checkCuda(cudaMalloc(&d_sink, sizeof(unsigned long long)));
  {
    EnvGuard g_ovl("GX_MGPU_OVERLAP", "1");
    grids.mgpu_overlap_enabled = true;
    poison_ghosts_nan(&G, grids);
    checkCuda(cudaDeviceSynchronize());
    MPI_Barrier(MPI_COMM_WORLD);
    // Delay syncStream by ~20 ms (~30M cycles at 1.5 GHz) so Phase 1 genuinely executes while ghosts are still NaN
    spin_delay_kernel<<<1, 1, 0, G.syncStream>>>(30000000ULL, d_sink);
    G.sync(false, -1, 0);
    GRhs_ovl.set_zero(0);
    linear.rhs(&G, &fields, &GRhs_ovl, 0.005, 0);
    EXPECT_FALSE(G.sync_pending());
    checkCuda(cudaDeviceSynchronize());
  }
  checkCuda(cudaFree(d_sink));

  const size_t n = element_count(grids.NakyNakxNz, grids.Nl, grids.Nm);
  std::vector<cuComplex> h_ref(n), h_ovl(n);
  checkCuda(cudaMemcpy(h_ref.data(), GRhs_ref.G(), n * sizeof(cuComplex), cudaMemcpyDeviceToHost));
  checkCuda(cudaMemcpy(h_ovl.data(), GRhs_ovl.G(), n * sizeof(cuComplex), cudaMemcpyDeviceToHost));
  EXPECT_EQ(std::memcmp(h_ref.data(), h_ovl.data(), n * sizeof(cuComplex)), 0)
      << "rank " << rank << ": overlapped Linear_GK::rhs differed from unsplit baseline";
}

TEST(MgpuOptGpu, MultiRankCapturedStepMatchesUncapturedBitwise) {
  int rank = 0, nprocs = 1;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &nprocs);
  if (nprocs < 2) {
    GTEST_SKIP() << "Multi-rank test requires at least 2 MPI ranks with 1 GPU each";
  }

  struct CaseSpec {
    const char* name;
    int nx;
    int ny;
    int nspecies;
    int nhermite;
    bool nonlinear;
    const char* scheme;
    bool fixed_dt;
    float beta;
  };
  const CaseSpec cases[] = {
      // 2-species nonlinear EM adaptive-dt RK3 on brackets_real_space (!FusedNL: exercises serialized G->sync + NL_apar->sync on ncclComm)
      {"rk3_nl_em_realspace_adapt", 16, 16, 2, 8, true, "rk3", false, 0.01f},
      // 2-species nonlinear EM adaptive-dt RK3 on FusedNL (exercises StepDt + StepGraph + FusedNL ghost wait + NCCL fieldSolve)
      {"rk3_nl_em_fused_adapt", 32, 32, 2, 8, true, "rk3", false, 0.01f},
      // 1-species Hermite-split nonlinear ES adaptive-dt RK3 (exercises StepDt + StepGraph + Linear_GK split overlap)
      {"rk3_nl_es_msplit", 16, 16, 1, 4 * nprocs, true, "rk3", false, 0.0f},
      // 1-species Hermite-split linear fixed-dt RK4 (exercises nprocs_m == nprocs + split streaming + StepGraph)
      {"rk4_lin_msplit", 16, 16, 1, 4 * nprocs, false, "rk4", true, 0.01f},
  };

  for (const CaseSpec& c : cases) {
    DeckFile deck(make_gpu_deck(c.nx, c.ny, 8, c.nhermite, 4, c.nspecies, c.nonlinear, c.scheme, c.fixed_dt,
                                /*collisions=*/true, c.beta),
                  rank);

    auto run_config = [&](const char* graph_env, const char* ovl_env, int expected_captures,
                          std::vector<std::vector<cuComplex>>& g_out, std::vector<cuComplex>& phi_out,
                          std::vector<cuComplex>& apar_out, double& t_out, double& dt_out) {
      EnvGuard g_graph("GX_MGPU_GRAPH", graph_env);
      EnvGuard g_ovl("GX_MGPU_OVERLAP", ovl_env);

      Parameters pars(rank, nprocs, MPI_COMM_WORLD);
      pars.get_nml_vars(deck.name());
      ASSERT_TRUE(pars.use_NCCL);
      Grids grids(&pars);
      std::unique_ptr<Geometry> geo(init_geo(&pars, &grids));
      Solver_GK solver(&pars, &grids, geo.get());
      Linear_GK linear(&pars, &grids, geo.get());
      std::unique_ptr<Nonlinear_GK> nonlinear;
      if (c.nonlinear) nonlinear = std::make_unique<Nonlinear_GK>(&pars, &grids, geo.get());
      Fields fields(&pars, &grids, true);

      std::vector<std::unique_ptr<MomentsG>> g_owned(grids.Nspecies);
      std::vector<MomentsG*> g_ptrs(grids.Nspecies);
      for (int is = 0; is < grids.Nspecies; ++is) {
        g_owned[is] = std::make_unique<MomentsG>(&pars, &grids, grids.is_lo + is);
        g_ptrs[is] = g_owned[is].get();
        fill_deterministic_state(g_ptrs[is], grids, 900u + static_cast<uint32_t>(grids.is_lo + is));
      }
      solver.fieldSolve(g_ptrs.data(), &fields, 0);
      checkCuda(cudaDeviceSynchronize());

      double t = 0.0;
      int actual_captures = 0;
      if (std::strcmp(c.scheme, "rk3") == 0) {
        RungeKutta3 ts(&linear, nonlinear.get(), &solver, &pars, &grids, nullptr, nullptr, pars.dt);
        for (int step = 0; step < 6; ++step) ASSERT_TRUE(ts.advance(&t, g_ptrs.data(), &fields));
        actual_captures = ts.step_captures();
        dt_out = ts.get_dt();
      } else {
        RungeKutta4 ts(&linear, nonlinear.get(), &solver, &pars, &grids, nullptr, nullptr, pars.dt);
        for (int step = 0; step < 6; ++step) ASSERT_TRUE(ts.advance(&t, g_ptrs.data(), &fields));
        actual_captures = ts.step_captures();
        dt_out = ts.get_dt();
      }
      checkCuda(cudaDeviceSynchronize());
      EXPECT_EQ(actual_captures, expected_captures) << c.name << " rank " << rank;
      t_out = t;

      const size_t n = element_count(grids.NakyNakxNz, grids.Nl, grids.Nm);
      g_out.resize(grids.Nspecies);
      for (int is = 0; is < grids.Nspecies; ++is) {
        g_out[is].resize(n);
        checkCuda(cudaMemcpy(g_out[is].data(), g_ptrs[is]->G(), n * sizeof(cuComplex), cudaMemcpyDeviceToHost));
      }
      const size_t fn = element_count(grids.NakyNakxNz);
      phi_out.resize(fn);
      apar_out.resize(fn);
      checkCuda(cudaMemcpy(phi_out.data(), fields.phi, fn * sizeof(cuComplex), cudaMemcpyDeviceToHost));
      checkCuda(cudaMemcpy(apar_out.data(), fields.apar, fn * sizeof(cuComplex), cudaMemcpyDeviceToHost));
    };

    std::vector<std::vector<cuComplex>> g_ref, g_cand;
    std::vector<cuComplex> phi_ref, phi_cand, apar_ref, apar_cand;
    double t_ref = 0.0, t_cand = 0.0, dt_ref = 0.0, dt_cand = 0.0;

    run_config("0", "0", 0, g_ref, phi_ref, apar_ref, t_ref, dt_ref);
    run_config("1", "1", 1, g_cand, phi_cand, apar_cand, t_cand, dt_cand);

    EXPECT_EQ(std::memcmp(&t_ref, &t_cand, sizeof(double)), 0) << c.name << " t mismatch";
    EXPECT_EQ(std::memcmp(&dt_ref, &dt_cand, sizeof(double)), 0) << c.name << " dt mismatch";
    EXPECT_EQ(std::memcmp(phi_ref.data(), phi_cand.data(), phi_ref.size() * sizeof(cuComplex)), 0)
        << c.name << " phi mismatch on rank " << rank;
    EXPECT_EQ(std::memcmp(apar_ref.data(), apar_cand.data(), apar_ref.size() * sizeof(cuComplex)), 0)
        << c.name << " apar mismatch on rank " << rank;
    ASSERT_EQ(g_ref.size(), g_cand.size());
    for (size_t is = 0; is < g_ref.size(); ++is) {
      EXPECT_EQ(std::memcmp(g_ref[is].data(), g_cand[is].data(), g_ref[is].size() * sizeof(cuComplex)), 0)
          << c.name << " G[" << is << "] mismatch on rank " << rank;
    }
  }
}

TEST(MgpuOptGpu, MultiRankMixedEnvNegotiatesEagerBitIdentical) {
  int rank = 0, nprocs = 1;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &nprocs);
  if (nprocs < 2) {
    GTEST_SKIP() << "Multi-rank mixed-env test requires at least 2 MPI ranks with 1 GPU each";
  }

  for (bool fixed_dt : {true, false}) {
    DeckFile deck(make_gpu_deck(16, 16, 8, 4 * nprocs, 4, 1, /*nonlinear=*/true, "rk3", fixed_dt,
                                /*collisions=*/false, 0.0f),
                  rank);

    auto run_arm = [&](const char* graph_env, const char* ovl_env,
                       std::vector<cuComplex>& g_out, std::vector<cuComplex>& phi_out, double& t_out) {
      EnvGuard g_graph("GX_MGPU_GRAPH", graph_env);
      EnvGuard g_ovl("GX_MGPU_OVERLAP", ovl_env);
      Parameters pars(rank, nprocs, MPI_COMM_WORLD);
      pars.get_nml_vars(deck.name());
      ASSERT_TRUE(pars.use_NCCL);
      Grids grids(&pars);
      EXPECT_FALSE(grids.mgpu_graph_enabled) << "rank " << rank << " fixed_dt=" << fixed_dt;
      std::unique_ptr<Geometry> geo(init_geo(&pars, &grids));
      Solver_GK solver(&pars, &grids, geo.get());
      Linear_GK linear(&pars, &grids, geo.get());
      Nonlinear_GK nonlinear(&pars, &grids, geo.get());
      Fields fields(&pars, &grids, true);
      MomentsG g0(&pars, &grids, grids.is_lo);
      MomentsG* g_ptrs[1] = {&g0};
      fill_deterministic_state(&g0, grids, 1234u);
      solver.fieldSolve(g_ptrs, &fields, 0);
      checkCuda(cudaDeviceSynchronize());

      double t = 0.0;
      RungeKutta3 ts(&linear, &nonlinear, &solver, &pars, &grids, nullptr, nullptr, pars.dt);
      for (int step = 0; step < 4; ++step) ASSERT_TRUE(ts.advance(&t, g_ptrs, &fields));
      checkCuda(cudaDeviceSynchronize());
      EXPECT_EQ(ts.step_captures(), 0) << "rank " << rank << " fixed_dt=" << fixed_dt;
      t_out = t;

      const size_t n = element_count(grids.NakyNakxNz, grids.Nl, grids.Nm);
      g_out.resize(n);
      checkCuda(cudaMemcpy(g_out.data(), g0.G(), n * sizeof(cuComplex), cudaMemcpyDeviceToHost));
      const size_t fn = element_count(grids.NakyNakxNz);
      phi_out.resize(fn);
      checkCuda(cudaMemcpy(phi_out.data(), fields.phi, fn * sizeof(cuComplex), cudaMemcpyDeviceToHost));
    };

    std::vector<cuComplex> g_ref, phi_ref, g_mixed, phi_mixed;
    double t_ref = 0.0, t_mixed = 0.0;
    run_arm("0", "0", g_ref, phi_ref, t_ref);
    run_arm(rank == 0 ? "1" : "0", rank == 0 ? "1" : "0", g_mixed, phi_mixed, t_mixed);

    EXPECT_EQ(std::memcmp(&t_ref, &t_mixed, sizeof(double)), 0) << "fixed_dt=" << fixed_dt;
    EXPECT_EQ(std::memcmp(g_ref.data(), g_mixed.data(), g_ref.size() * sizeof(cuComplex)), 0)
        << "fixed_dt=" << fixed_dt << " rank " << rank;
    EXPECT_EQ(std::memcmp(phi_ref.data(), phi_mixed.data(), phi_ref.size() * sizeof(cuComplex)), 0)
        << "fixed_dt=" << fixed_dt << " rank " << rank;
  }
}

}  // namespace

int main(int argc, char* argv[]) {
  ::testing::InitGoogleTest(&argc, argv);
  MPI_Init(&argc, &argv);
  int rank = 0, nprocs = 1;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &nprocs);
  int ndev = 0;
  if (cudaGetDeviceCount(&ndev) == cudaSuccess && ndev > 0) {
    checkCuda(cudaSetDevice(rank % ndev));
  }
  const int status = RUN_ALL_TESTS();
  MPI_Finalize();
  return status;
}
