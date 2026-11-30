#include "fields.h"
#include "get_error.h"
#include "grad_perp.h"
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <vector>

Fields::Fields(Parameters* pars, Grids* grids, bool allocate_apar_ext) :
  phi(nullptr), phi_h(nullptr), apar(nullptr), apar_h(nullptr),
  apar_ext(nullptr), apar_ext_h(nullptr), bpar(nullptr), bpar_h(nullptr),
  size_(sizeof(cuComplex)*grids->NakyNakxNz), N(grids->NakyNakxNz), pars_(pars), grids_(grids)
{
  const bool with_apar_ext = allocate_apar_ext && needs_apar_ext(pars_);

  checkCuda(cudaMalloc((void**) &phi, size_));

  int nn = grids->NakyNakxNz; int nt = min(nn, 512); int nb = 1 + (nn-1)/nt;  cuComplex zero = make_cuComplex(0.,0.);
  setval <<< nb, nt >>> (phi, zero, nn); // should replace this with cudaMemset

  //  cudaMemset(phi, 0., size_);
  bool debug = pars->debug;

  phi_h = (cuComplex*) malloc(size_);
  DEBUGPRINT("Allocated a field array of size %.2f MB\n", size_/1024./1024.);
  
  checkCuda(cudaMalloc((void**) &apar, size_));
  DEBUGPRINT("Allocated a field array of size %.2f MB\n", size_/1024./1024.);
  
  setval <<< nb, nt >>> (apar, zero, nn);
  apar_h = (cuComplex*) malloc(size_);

  if (with_apar_ext) {
    checkCuda(cudaMalloc((void**) &apar_ext, size_));
    if(debug) printf("Allocated a field array of size %.2f MB\n", size_/1024./1024.);
    setval <<< nb, nt >>> (apar_ext, zero, nn);
    apar_ext_h = (cuComplex*) calloc(static_cast<size_t>(N), sizeof(cuComplex));
  }
    
  checkCuda(cudaMalloc((void**) &bpar, size_));
  if(debug) printf("Allocated a field array of size %.2f MB\n", size_/1024./1024.);
  
  setval <<< nb, nt >>> (bpar, zero, nn);
  
  bpar_h = (cuComplex*) malloc(size_);

  if (!pars_->restart) {
    if (with_apar_ext) {
      init_apar_ext();
    } else if (pars_->random_gaussian) {
      // Snapshot Fields skip allocating apar_ext, but construct before the step loop's rand() consumers; keep exact base RNG state.
      init_random_gaussian(false);
    }
  }
}

void Fields::init_random_gaussian(bool populate_apar_ext)
{
  std::cout << "Random Gaussian being placed" << std::endl;
  const int Nx = grids_->Nx;
  const int NKX = Nx / 2;
  const int Nyc = grids_->Nyc;
  const int Nz = grids_->Nz;
  const float A0 = 0.025;
  for (int ikx = 0; ikx <= Nx; ikx++) {
    const int kx = (ikx > NKX ? ikx - Nx : ikx);
    for (int iky = 0; iky < Nyc; iky++) {
      const int raw_draw = rand();
      if (populate_apar_ext && abs(kx) == 10 && abs(iky) == 10 &&
          fft_mode_is_active(ikx, iky, Nx, grids_->Ny)) {
        const int iakx = fft_kx_to_compact_kx(ikx, Nx, grids_->Nakx);
        const float phase = M_PI * (2.0 * static_cast<float>(raw_draw) / (static_cast<float>(RAND_MAX)) - 1.0);
        for (int idz = 0; idz < Nz; idz++) {
          const size_t idxyz = iky + static_cast<size_t>(grids_->Naky) * (iakx + static_cast<size_t>(grids_->Nakx) * idz);
          apar_ext_h[idxyz].x = A0 * cos(phase);
          apar_ext_h[idxyz].y = A0 * sin(phase);
        }
      }
    }
  }
  if (populate_apar_ext) {
    CP_TO_GPU(apar_ext, apar_ext_h, size_);
  }
}

void Fields::accumulate_realspace_apar_ext(const float* realspace_h)
{
  const size_t sizeReal = sizeof(float) * grids_->NxNyNz;
  float* apar_ext_realspace = nullptr;
  checkCuda(cudaMalloc((void**) &apar_ext_realspace, sizeReal));
  {
    GradPerp grad_perp(pars_, grids_, grids_->Nz, grids_->NxNycNz);
    CP_TO_GPU(apar_ext_realspace, realspace_h, sizeReal);
    grad_perp.R2C(apar_ext_realspace, apar_ext, R2CStore::accumulate);
  }
  checkCuda(cudaFree(apar_ext_realspace));
}

void Fields::init_apar_ext()
{
  if (pars_->harris_sheet) {
    assert((pars_->fapar > 0.) && "Harris sheet equilibrium requires setting fapar = 1.0");
    std::vector<float> realspace_h(grids_->NxNyNz);
    for(int idz = 0; idz < grids_->Nz; idz++) {
      for(int idx = 0; idx < grids_->Nx; idx++) {
        for(int idy = 0; idy < grids_->Ny; idy++) {
          float x = grids_->x_h[idx];
          float xn = x/pars_->x0;
          float pi = M_PI;
          int index = idy + idx * grids_->Ny + idz * grids_->NxNy;
          float A0 = 1.29904; // this value makes B_ext_max = 1
          realspace_h[index] = A0 / pow(cosh(xn - pi), 2)
            * (
               ( pow( tanh(xn), 2) + pow( tanh(xn - 2*pi), 2) -  pow(tanh(2*pi), 2) )
               /
               ( 2*pow( tanh(pi), 2) - pow(tanh( 2*pi), 2) )
               );
        }
      }
    }
    accumulate_realspace_apar_ext(realspace_h.data());
  }

  if (pars_->periodic_equilibrium) {
    std::vector<float> realspace_h(grids_->NxNyNz);
    for(int idz = 0; idz < grids_->Nz; idz++) {
      for(int idx = 0; idx < grids_->Nx; idx++) {
        for(int idy = 0; idy < grids_->Ny; idy++) {
          float x = grids_->x_h[idx];
          float y = grids_->y_h[idy];
          int index = idy + idx * grids_->Ny + idz * grids_->NxNy;
          float A0 = 0.25; // this was recommended by Lucio
          realspace_h[index] = A0*cos(pars_->k0 * (x - M_PI*pars_->x0))*cos(pars_->k0 * (y-M_PI*pars_->y0));
        }
      }
    }
    accumulate_realspace_apar_ext(realspace_h.data());
  }

  if (pars_->island_coalesce) {
    std::vector<float> realspace_h(grids_->NxNyNz);
    for(int idz = 0; idz < grids_->Nz; idz++) {
      for(int idx = 0; idx < grids_->Nx; idx++) {
        for(int idy = 0; idy < grids_->Ny; idy++) {
          float x = grids_->x_h[idx];
          float y = grids_->y_h[idy];
          int index = idy + idx * grids_->Ny + idz * grids_->NxNy;
          float A0 = 0.7772;
          float Lx = 2*M_PI*pars_->x0;
          float Ly = 2*M_PI*pars_->y0;
          realspace_h[index] = A0*exp(-pow((2.0*M_PI*1.5/Lx*(x-0.27*Lx)),2) - pow((2.0*M_PI*1.5/Ly*(y-0.5*Ly)),2))
                             + A0*exp(-pow((2.0*M_PI*1.5/Lx*(x-0.73*Lx)),2) - pow((2.0*M_PI*1.5/Ly*(y-0.5*Ly)),2));
        }
      }
    }
    accumulate_realspace_apar_ext(realspace_h.data());
  }

  if (pars_->random_gaussian) {
    init_random_gaussian(true);
  }

  if (pars_->gaussian_tube) {
    std::vector<float> realspace_h(grids_->NxNyNz);
    for(int idz = 0; idz < grids_->Nz; idz++) {
      for(int idx = 0; idx < grids_->Nx; idx++) {
        for(int idy = 0; idy < grids_->Ny; idy++) {
          float x = grids_->x_h[idx];
          float y = grids_->y_h[idy];
          int index = idy + idx * grids_->Ny + idz * grids_->NxNy;
          float A0 = 0.5829; // this value makes B_eq_max = 1
          realspace_h[index] = A0*exp(-pow((x - M_PI*pars_->x0)/(M_PI*pars_->x0),2)-pow((y - M_PI*pars_->y0)/(M_PI*pars_->y0),2));
        }
      }
    }
    accumulate_realspace_apar_ext(realspace_h.data());
  }
}


Fields::~Fields() {
  if (phi)        cudaFree(phi);
  if (apar)       cudaFree(apar);
  if (apar_ext)   cudaFree(apar_ext);
  if (bpar)       cudaFree(bpar);

  if (phi_h)      free(phi_h);
  if (apar_h)     free(apar_h);
  if (apar_ext_h) free(apar_ext_h);
  if (bpar_h)     free(bpar_h);
}

