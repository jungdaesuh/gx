#include "ncdf.h"
#include "moments.h"
#include "kernel_limits_stop.h"
#include <algorithm>
#include <cstdlib>
#include <cstring>
#define GALL <<< dG_all, dB_all >>>
#define GALL_ON(stream) <<< dG_all, dB_all, 0, stream >>>

bool MomentsG::overlap_enabled()
{
  const char* val = std::getenv("GX_MGPU_OVERLAP");
  if (!val || val[0] == '\0') return true;
  if (std::strcmp(val, "0") == 0 || std::strcmp(val, "false") == 0 || std::strcmp(val, "FALSE") == 0 ||
      std::strcmp(val, "off") == 0 || std::strcmp(val, "OFF") == 0) {
    return false;
  }
  return true;
}

MomentsG::MomentsG(Parameters* pars, Grids* grids, int is_glob) : 
  species(is_glob>=0? &(pars->species_h[is_glob]) : nullptr), grids_(grids), pars_(pars), is_glob_(is_glob)
{
  G_lm       = nullptr;  dens_ptr   = nullptr;  upar_ptr   = nullptr;  tpar_ptr   = nullptr;
  tprp_ptr   = nullptr;  qpar_ptr   = nullptr;  qprp_ptr   = nullptr;

  size_t lhsize = grids_->size_G;
  checkCuda(cudaMalloc((void**) &G_lm, lhsize)); 
  checkCuda(cudaMemset(G_lm, 0., lhsize));
  
  DEBUGPRINT("Allocated a G_lm array of size %.2f MB\n", lhsize/1024./1024.);

  int Nl = grids_->Nl;

  // set up pointers for named moments that point to parts of G_lm
  int l,m,m_local;
  l = 0, m = 0; // density
  m_local = m - grids_->m_lo;
  if(l<Nl && m>=grids_->m_lo && m<grids_->m_up) dens_ptr = G(l,m_local);

  l = 0, m = 1; // u_parallel
  m_local = m - grids_->m_lo;
  if(l<Nl && m>=grids_->m_lo && m<grids_->m_up) upar_ptr = G(l,m_local);

  l = 0, m = 2; // T_parallel / sqrt(2)
  m_local = m - grids_->m_lo;
  if(l<Nl && m>=grids_->m_lo && m<grids_->m_up) tpar_ptr = G(l,m_local);

  l = 0, m = 3; // q_parallel / sqrt(6)
  m_local = m - grids_->m_lo;
  if(l<Nl && m>=grids_->m_lo && m<grids_->m_up) qpar_ptr = G(l,m_local);

  l = 1, m = 0; // T_perp
  m_local = m - grids_->m_lo;
  if(l<Nl && m>=grids_->m_lo && m<grids_->m_up) tprp_ptr = G(l,m_local);

  l = 1, m = 1; // q_perp
  m_local = m - grids_->m_lo;
  if(l<Nl && m>=grids_->m_lo && m<grids_->m_up) qprp_ptr = G(l,m_local);

  int nn1, nn2, nn3, nt1, nt2, nt3, nb1, nb2, nb3;
  
  nn1 = grids_->NakyNakx;          nt1 = min(nn1, WARPSIZE);              nb1 = (nn1-1)/nt1 + 1;
  nn2 = grids_->Nz;                nt2 = min(nn2, (int) 512/WARPSIZE);    nb2 = (nn2-1)/nt2 + 1;
  nn3 = grids_->Nm*grids_->Nl;     nt3 = min(nn3,  1);                    nb3 = (nn3-1)/nt3 + 1;
  
  dB_all = dim3(nt1, nt2, nt3);
  dG_all = dim3(nb1, nb2, nb3);	 
  check_launch_grid(dG_all, "MomentsG dG_all (moments.cu): scale, add_scaled, mask, stage_rebuild_kernel, "
                    "stage_rebuild_acc_kernel, stage_final_kernel, final_through_zero_kernel", pars_->iproc, pars_->mpcom);

  cudaStreamCreateWithFlags(&syncStream, cudaStreamNonBlocking);
  cudaEventCreateWithFlags(&finished_sync, cudaEventDisableTiming);
  cudaEventCreateWithFlags(&exchange_ready, cudaEventDisableTiming);
  checkCuda(cudaGetLastError());
}

MomentsG::~MomentsG() {
  if ( G_lm     ) cudaFree ( G_lm );
  cudaEventDestroy(exchange_ready);
  cudaEventDestroy(finished_sync);
  cudaStreamDestroy(syncStream);
}

// By default stream 0: ordered with the kernels that write and read G by the default stream, as copyFrom.
void MomentsG::set_zero(cudaStream_t stream) {
  cudaMemsetAsync(G_lm, 0, grids_->size_G, stream);
}

void MomentsG::initialConditions(double* time) {
 
  checkCuda(cudaGetLastError());
  cudaDeviceSynchronize(); // to make sure its safe to operate on host memory

  float *z_h = grids_->z_h;

  size_t momsize = sizeof(cuComplex)*grids_->NakyNakxNz;
  cuComplex *init_h = nullptr;
  init_h = (cuComplex*) malloc(momsize);

  for (int idx=0; idx<grids_->NakyNakxNz; idx++) {
    init_h[idx].x = 0.;
    init_h[idx].y = 0.;
  }
  
  {
  
    if(pars_->init_single) {
      //initialize single mode (ikx_single, iky_single specified in FFT index space)
      int iky = pars_->iky_single;
      int ikx = pars_->ikx_single;
      int ikz = pars_->ikpar_init;
      if (!fft_mode_is_active(ikx, iky, grids_->Nx, grids_->Ny)) {
        printf("Error: init_single mode (ikx_single = %d, iky_single = %d) is outside the active dealiased spectral grid (Nx = %d, Ny = %d, Nakx = %d, Naky = %d).\n",
               ikx, iky, grids_->Nx, grids_->Ny, grids_->Nakx, grids_->Naky);
        exit(1);
      }
      int iakx = fft_kx_to_compact_kx(ikx, grids_->Nx, grids_->Nakx);
      int NKX = (iky == 0 && iakx > 0 && iakx <= grids_->Nakx / 2) ? 2 : 1; // reality condition for tertiary tests
      for (int n = 0; n < NKX; n++) {
        int iakx_cur = (n == 0) ? iakx : (grids_->Nakx - iakx);
        DEBUG_PRINT("iakx, iky: %d \t %d \n", iakx_cur, iky);
        for (int k = 0; k < grids_->Nz; k++) {
          size_t index = compact_idx(iky, iakx_cur, k, grids_->Naky, grids_->Nakx);

          init_h[index].x = pars_->init_amp;
          init_h[index].y = 0.0;

          // Negative ikpar init means k_|| & k_|| + 1, where k_|| = |kpar_init|
          if (ikz < 0) {
            int ikpar = -ikz;
            init_h[index].x *= ( cos(ikpar*z_h[k]/pars_->Zp) + cos((ikpar + 1)*z_h[k]/pars_->Zp) );
            init_h[index].y *= ( cos(ikpar*z_h[k]/pars_->Zp) + cos((ikpar + 1)*z_h[k]/pars_->Zp) );
          } else {
            init_h[index].x *= cos(ikz*z_h[k]/pars_->Zp);
            init_h[index].y *= cos(ikz*z_h[k]/pars_->Zp);
          }
        }
      }
    } else if(pars_->gaussian_init) {
      for(int ikx=0; ikx <= grids_->Nakx / 2; ikx++) {
        // No perturbation inserted for ky=0 mode because loop starts with j=1
        for(int jky=1; jky < grids_->Naky; jky++) {
          for (int js=0; js < 2; js++) {
            int idx = (js == 0 || ikx == 0) ? ikx : (grids_->Nakx - ikx);

            float theta0 = grids_->kx_h[ikx]/(pars_->shat*grids_->ky_h[jky]);
            for (int k=0; k<grids_->Nz; k++) {
              float envelope = pars_->gauss_env_const_coeff + pars_->gauss_env_sin_coeff * sin( z_h[k] - theta0 );

              size_t index = compact_idx(jky, idx, k, grids_->Naky, grids_->Nakx);

              init_h[index].x = envelope * pars_->init_amp * exp(-pow((z_h[k] - theta0)/pars_->gaussian_width,2));
              init_h[index].y = envelope * pars_->init_amp * exp(-pow((z_h[k] - theta0)/pars_->gaussian_width,2));
            }
          }
        }
      }
    } else {
      srand( pars_->random_seed );
      float samp;
      int idx;
      //
      //
      // Loop over the kx>=0 modes. Below, the kx<=0 modes are handled explicitly, to help with
      // specific phase relationships
      for(int i=0; i <= grids_->Nakx / 2; i++) {
	// No perturbation inserted for ky=0 mode because loop starts with j=1
	for(int j=1; j < grids_->Naky; j++) {
	  samp = pars_->init_amp;
	  float ra = (float) (samp * (rand()-RAND_MAX/2) / RAND_MAX);
	  float rb = (float) (samp * (rand()-RAND_MAX/2) / RAND_MAX);
	  // js used to find positive and negative kx indices, primarily
	  for (int js=0; js < 2; js++) {
	    idx = (js == 0 || i == 0) ? i : (grids_->Nakx - i);
	    for(int k=0; k<grids_->Nz; k++) {
	      size_t index = compact_idx(j, idx, k, grids_->Naky, grids_->Nakx);
	      if (js == 0) {
		init_h[index].x = ra;		init_h[index].y = rb;
	      } else {
		init_h[index].x = rb;		init_h[index].y = ra;
	      }
	      // Choosing ikpar_init < 0 triggers a superposition of two kz modes
	      // which is useful for some particular tests
	      if (pars_->ikpar_init < 0) {		
		init_h[index].x *= (cos( -pars_->ikpar_init    *z_h[k]/pars_->Zp)
				  + cos((-pars_->ikpar_init+1.)*z_h[k]/pars_->Zp));
		init_h[index].y *= (cos( -pars_->ikpar_init    *z_h[k]/pars_->Zp)
				  + cos((-pars_->ikpar_init+1.)*z_h[k]/pars_->Zp));
	      }
	      // This is a common option for debugging. We choose perturbations which are
	      // monochromatic in z. 
	      else {
		init_h[index].x *= cos(pars_->ikpar_init*z_h[k]/pars_->Zp);
		init_h[index].y *= cos(pars_->ikpar_init*z_h[k]/pars_->Zp);
	      }
	    }
	    if (pars_->random_init) {
	      for (int k=0; k<grids_->Nz; k++) {
		size_t index = compact_idx(j, idx, k, grids_->Naky, grids_->Nakx);
		init_h[index].x = 0.;
		init_h[index].y = 0.;
	      }
	      // Starting with jj=1 avoids choosing an initial perturbation with kz=0
	      for (int jj=1; jj<1+(grids_->Nz-1)/3; jj++) {
		float ka = (float) (samp * (float) rand() / RAND_MAX);
		float pa = (float) (M_PI * ((float) rand()-RAND_MAX/2) / RAND_MAX);
		float kb = (float) (samp * (float) rand() / RAND_MAX);
		float pb = (float) (M_PI * ((float) rand()-RAND_MAX/2) / RAND_MAX);
		for (int k=0; k<grids_->Nz; k++) {
		  size_t index = compact_idx(j, idx, k, grids_->Naky, grids_->Nakx);
		  
		  init_h[index].x += ka*sin(static_cast<float>(jj)*z_h[k] + pa);
		  init_h[index].y += kb*sin(static_cast<float>(jj)*z_h[k] + pb);
		}
	      }
	    }
	  }
	}
      }
    }
  }
  
  // copy initial condition into device memory
  switch (pars_->initf)
    {
    case inits::density : if(dens_ptr) CP_TO_GPU(dens_ptr, init_h, momsize); break;
    case inits::upar    : if(upar_ptr) CP_TO_GPU(upar_ptr, init_h, momsize); break;
    case inits::tpar    : if(tpar_ptr) CP_TO_GPU(tpar_ptr, init_h, momsize); break;
    case inits::tperp   : if(tprp_ptr) CP_TO_GPU(tprp_ptr, init_h, momsize); break; 
    case inits::qpar    : if(qpar_ptr) CP_TO_GPU(qpar_ptr, init_h, momsize); break;
    case inits::qperp   : if(qprp_ptr) CP_TO_GPU(qprp_ptr, init_h, momsize); break;
    case inits::all     :
      {
        const int nblocks = (grids_->NakyNakxNz - 1)/256 + 1;
        if(dens_ptr) {
          CP_TO_GPU(dens_ptr, init_h, momsize);
          scale_singlemom_kernel <<< nblocks, 256 >>> (dens_ptr, dens_ptr, pars_->densfac);
        }
        if(upar_ptr) {
          CP_TO_GPU(upar_ptr, init_h, momsize);
          scale_singlemom_kernel <<< nblocks, 256 >>> (upar_ptr, upar_ptr, pars_->uparfac);
        }
        if(tpar_ptr) {
          CP_TO_GPU(tpar_ptr, init_h, momsize);
          scale_singlemom_kernel <<< nblocks, 256 >>> (tpar_ptr, tpar_ptr, 1/sqrtf(2.)*pars_->tparfac);
        }
        if(tprp_ptr) {
          CP_TO_GPU(tprp_ptr, init_h, momsize);
          scale_singlemom_kernel <<< nblocks, 256 >>> (tprp_ptr, tprp_ptr, pars_->tprpfac);
        }
        if(qpar_ptr) {
          CP_TO_GPU(qpar_ptr, init_h, momsize);
          scale_singlemom_kernel <<< nblocks, 256 >>> (qpar_ptr, qpar_ptr, 1/sqrtf(6.)*pars_->qparfac);
        }
        if(qprp_ptr) {
          CP_TO_GPU(qprp_ptr, init_h, momsize);
          scale_singlemom_kernel <<< nblocks, 256 >>> (qprp_ptr, qprp_ptr, pars_->qprpfac);
        }
      }
      break;
    }
  checkCuda(cudaGetLastError());    
  free(init_h);     
  // restart_read goes here, if restart == T
  if(pars_->restart) {
    // if restart_with_perturb == T then the restart values will be *added* to the initial conditions above. 
    // this is required for kh01a test, and also mimicks what gs2 does, but it is not the default behavior in GX.
    // otherwise (default), only use restart data, regardless of init conditions specified in input file.
    if(!pars_->restart_with_perturb) set_zero();
    DEBUG_PRINT("reading restart file \n");
    restart_read(time);
    if(pars_->t_add > 0.0) pars_->t_max = *time + pars_->t_add;
    if(pars_->nstep_restart > 0) pars_->nstep = pars_->nstep_restart;
  }
  cudaDeviceSynchronize();  checkCuda(cudaGetLastError());
  DEBUG_PRINT("initial conditions set \n");  
}

void MomentsG::scale(double    scalar) {scale_kernel GALL (G(), scalar);}
void MomentsG::scale(cuComplex scalar) {scale_kernel GALL (G(), scalar);}
void MomentsG::mask(void) {maskG GALL (G());}

void MomentsG::add_scaled(double c1, MomentsG* G1,
			  double c2, MomentsG* G2, cudaStream_t stream) {
  add_scaled(StepArg<rk_arith::Scaled2>(rk_arith::scaled2(c1, c2)), G1, G2, stream);
}

void MomentsG::add_scaled(double c1, MomentsG* G1,
			  double c2, MomentsG* G2,
			  double c3, MomentsG* G3, cudaStream_t stream) {
  add_scaled(StepArg<rk_arith::Scaled3>(rk_arith::Scaled3{static_cast<float>(c1), static_cast<float>(c2),
                                                          static_cast<float>(c3)}), G1, G2, G3, stream);
}

void MomentsG::add_scaled(StepArg<rk_arith::Scaled2> c, MomentsG* G1, MomentsG* G2, cudaStream_t stream)
{
  if (c.on_device()) add_scaled_kernel GALL_ON(stream) (G(), c.at, G1->G(), G2->G());
  else               add_scaled_kernel GALL_ON(stream) (G(), c.value.c1, G1->G(), c.value.c2, G2->G());
}

void MomentsG::add_scaled(StepArg<rk_arith::Scaled3> c, MomentsG* G1, MomentsG* G2, MomentsG* G3, cudaStream_t stream)
{
  if (c.on_device()) add_scaled_kernel GALL_ON(stream) (G(), c.at, G1->G(), G2->G(), G3->G());
  else add_scaled_kernel GALL_ON(stream) (G(), c.value.c1, G1->G(), c.value.c2, G2->G(), c.value.c3, G3->G());
}

void MomentsG::add_scaled(double c1, MomentsG* G1,
			  double c2, MomentsG* G2,
			  double c3, MomentsG* G3,
			  double c4, MomentsG* G4) {
  add_scaled_kernel GALL (G(), c1, G1->G(), c2, G2->G(), c3, G3->G(), c4, G4->G());
}

void MomentsG::add_scaled(double c1, MomentsG* G1,
			  double c2, MomentsG* G2, 
			  double c3, MomentsG* G3,
			  double c4, MomentsG* G4,
			  double c5, MomentsG* G5)
{
  add_scaled_kernel GALL (G(), c1, G1->G(), c2, G2->G(), c3, G3->G(), c4, G4->G(), c5, G5->G());
}

void MomentsG::add_scaled_rebuild(StageX x, const StepArgSet<rk_arith::Scaled2, 2>& ck, MomentsG* L, MomentsG* G0,
                                  MomentsG* R, cudaStream_t stream)
{
  const bool copy = x == StageX::copy_of_G;
  if (ck.on_device()) {
    if (copy) stage_rebuild_kernel<true>  GALL_ON(stream) (G(), G0->G(), L->G(), R->G(), ck.at(0), ck.at(1));
    else      stage_rebuild_kernel<false> GALL_ON(stream) (G(), G0->G(), L->G(), R->G(), ck.at(0), ck.at(1));
  } else {
    if (copy) stage_rebuild_kernel<true>  GALL_ON(stream) (G(), G0->G(), L->G(), R->G(), ck.value(0), ck.value(1));
    else      stage_rebuild_kernel<false> GALL_ON(stream) (G(), G0->G(), L->G(), R->G(), ck.value(0), ck.value(1));
  }
}

void MomentsG::add_scaled_rebuild_acc(StageX x, const StepArgSet<rk_arith::Scaled2, 3>& cka, MomentsG* L, MomentsG* G0,
                                      MomentsG* A, cudaStream_t stream)
{
  const bool copy = x == StageX::copy_of_G;
  if (cka.on_device()) {
    if (copy) stage_rebuild_acc_kernel<true>  GALL_ON(stream) (G(), G0->G(), L->G(), A->G(), cka.at(0), cka.at(1),
                                                                cka.at(2));
    else      stage_rebuild_acc_kernel<false> GALL_ON(stream) (G(), G0->G(), L->G(), A->G(), cka.at(0), cka.at(1),
                                                                cka.at(2));
  } else {
    if (copy) stage_rebuild_acc_kernel<true>  GALL_ON(stream) (G(), G0->G(), L->G(), A->G(), cka.value(0),
                                                                cka.value(1), cka.value(2));
    else      stage_rebuild_acc_kernel<false> GALL_ON(stream) (G(), G0->G(), L->G(), A->G(), cka.value(0),
                                                                cka.value(1), cka.value(2));
  }
}

void MomentsG::add_scaled_final(const StepArgSet<rk_arith::Scaled2, 2>& cd, MomentsG* X, MomentsG* L, MomentsG* D,
                                cudaStream_t stream)
{
  if (cd.on_device())
    stage_final_kernel GALL_ON(stream) (G(), X->G(), L->G(), D->G(), cd.at(0), cd.at(1));
  else
    stage_final_kernel GALL_ON(stream) (G(), X->G(), L->G(), D->G(), cd.value(0), cd.value(1));
}

void MomentsG::add_scaled_final_through_zero(rk_arith::Scaled3 s, MomentsG* H, rk_arith::Scaled2 e, MomentsG* L,
                                             cudaStream_t stream)
{
  final_through_zero_kernel GALL_ON(stream) (G(), H->G(), L->G(), rk_arith::Scaled2{s.c1, s.c2}, s.c3, e);
}

void MomentsG::reality()
{
  dim3 dB;
  dim3 dG;

  int ngx = (grids_->Nakx-1)/2 + 1;
  
  dB.x = 32;
  dG.x = (ngx-1)/dB.x + 1;
  
  int ngy = grids_->Nz;

  dB.y = 8;
  dG.y = (ngy-1)/dB.y + 1;
  
  int ngz = grids_->Nmoms;

  dB.z = 4;
  dG.z = (ngz-1)/dB.z + 1;

  reality_kernel <<< dG, dB >>> (G(), ngz);
}

void MomentsG::sync(bool blocking, int m_ghost, cudaStream_t stream)
{
  if (m_ghost < 0) m_ghost = grids_->m_ghost; // default
  if(pars_->use_NCCL) syncNCCL(blocking, m_ghost, stream);
  else syncMPI(m_ghost, stream);
}

namespace {

// MPI-3.1 §3.2.1 takes a signed 32-bit `int count`; slice large ghost slabs into <= 1 GiB MPI_BYTE transfers so
// compact-admitted multi-rank Hermite-split grids with > 2 GiB ghost slabs never narrow `size_t` to 32-bit `int`.
constexpr size_t kMaxMpiChunkBytes = size_t{1} << 30;

void mpi_send_bytes(const void* buf, size_t total_bytes, int dest, int tag, MPI_Comm comm)
{
  const char* p = static_cast<const char*>(buf);
  size_t offset = 0;
  do {
    const size_t chunk = std::min(total_bytes - offset, kMaxMpiChunkBytes);
    MPI_Send(p + offset, static_cast<int>(chunk), MPI_BYTE, dest, tag, comm);
    offset += chunk;
  } while (offset < total_bytes);
}

void mpi_recv_bytes(void* buf, size_t total_bytes, int source, int tag, MPI_Comm comm)
{
  char* p = static_cast<char*>(buf);
  size_t offset = 0;
  do {
    const size_t chunk = std::min(total_bytes - offset, kMaxMpiChunkBytes);
    MPI_Status stat{};
    MPI_Recv(p + offset, static_cast<int>(chunk), MPI_BYTE, source, tag, comm, &stat);
    offset += chunk;
  } while (offset < total_bytes);
}

}  // namespace

void MomentsG::syncMPI(int m_ghost, cudaStream_t stream)
{
  sync_pending_ = false;
  if(!exchanges_ghosts()) return;

  // MPI_Send and MPI_Recv below run on the host over G's device memory, so the host first waits for all earlier work
  // on G; MPI's own calls are not stream-ordered, so this wait is their only ordering after the writes and reads of G.
  // On CUDA the record on the legacy stream also covers the blocking streams' earlier work (G_stream, f_stream: e.g.
  // NL_apar's R2C), as in syncNCCL. On HIP that null-stream record semantics is stated only in hipEventElapsedTime's
  // documentation and is not verified at run time (FOLLOWUPS HIP-a). KREHM's work before this sync (the stage updates
  // of G, the broadcast, the field kernels) is all on stream 0 and does not rely on it.
  checkCuda(cudaEventRecord(exchange_ready, stream));
  checkCuda(cudaEventSynchronize(exchange_ready));

  // handle special case of nprocs_m == Nm_glob && m_ghost == 2
  if(grids_->Nm_glob == grids_->nprocs_m && m_ghost == 2) {
    size_t size = sizeof(cuComplex)*element_count(grids_->NakyNakxNz, grids_->Nl);

    // send one to right
    if(grids_->iproc_m+1 < grids_->nprocs_m) {
      mpi_send_bytes(Gm(0), size, grids_->procRight(), 1, MPI_COMM_WORLD);
    }
    // receive from one to left
    if(grids_->iproc_m-1 >= 0) {
      mpi_recv_bytes(Gm(-1), size, grids_->procLeft(), 1, MPI_COMM_WORLD);
    }

    // send one to left
    if(grids_->iproc_m-1 >= 0) {
      mpi_send_bytes(Gm(0), size, grids_->procLeft(), 2, MPI_COMM_WORLD);
    }
    // receive from one to right
    if(grids_->iproc_m+1 < grids_->nprocs_m) {
      mpi_recv_bytes(Gm(1), size, grids_->procRight(), 2, MPI_COMM_WORLD);
    }

    // send two to right
    if(grids_->iproc_m+2 < grids_->nprocs_m) {
      mpi_send_bytes(Gm(0), size, grids_->procRight2(), 1, MPI_COMM_WORLD);
    }
    // receive from two to left
    if(grids_->iproc_m-2 >= 0) {
      mpi_recv_bytes(Gm(-2), size, grids_->procLeft2(), 1, MPI_COMM_WORLD);
    }

    // send two to left
    if(grids_->iproc_m-2 >= 0) {
      mpi_send_bytes(Gm(0), size, grids_->procLeft2(), 2, MPI_COMM_WORLD);
    }
    // receive from two to right
    if(grids_->iproc_m+2 < grids_->nprocs_m) {
      mpi_recv_bytes(Gm(2), size, grids_->procRight2(), 2, MPI_COMM_WORLD);
    }
  } else {
    size_t size = sizeof(cuComplex)*element_count(grids_->NakyNakxNz, grids_->Nl, m_ghost);

    // send to right
    if(grids_->iproc_m+1 < grids_->nprocs_m) {
      mpi_send_bytes(Gm(grids_->Nm-m_ghost), size, grids_->procRight(), 1, MPI_COMM_WORLD);
    }
    // receive from left
    if(grids_->iproc_m-1 >= 0) {
      mpi_recv_bytes(Gm(-m_ghost), size, grids_->procLeft(), 1, MPI_COMM_WORLD);
    }

    // send to left
    if(grids_->iproc_m-1 >= 0) {
      mpi_send_bytes(Gm(0), size, grids_->procLeft(), 2, MPI_COMM_WORLD);
    }
    // receive from right
    if(grids_->iproc_m+1 < grids_->nprocs_m) {
      mpi_recv_bytes(Gm(grids_->Nm), size, grids_->procRight(), 2, MPI_COMM_WORLD);
    }
  }
  cudaDeviceSynchronize();
}

void MomentsG::syncNCCL(bool blocking, int m_ghost, cudaStream_t stream)
{
  sync_pending_ = false;
  if(!exchanges_ghosts()) {
    return;
  }

  // Ensures ncclGroupEnd() always balances ncclGroupStart() if a capture-time checkCuda() unwinds early.
  struct NcclGroupGuard {
    bool active = false;
    void start() {
      checkCuda(ncclGroupStart());
      active = true;
    }
    void end() {
      if (!active) return;
      active = false;
      checkCuda(ncclGroupEnd());
    }
    ~NcclGroupGuard() {
      if (active) {
        const ncclResult_t err = ncclGroupEnd();
        if (err != ncclSuccess) {
          gx_capture_detail::mark_unwind_nccl_failure(err);
        }
      }
    }
  };

  // syncStream is non-blocking, so order the exchange after all earlier work on G on `stream`: the
  // ncclSend reads after the last writes, the ncclRecv writes to the ghost planes after earlier reads.
  // When stream == 0, recording on the legacy stream also covers writes on G_stream/f_stream (blocking streams);
  // when capturing on a non-null stream, recording on `stream` forks syncStream into the CUDA Graph capture, and
  // wait_sync(stream) joins syncStream back before capture ends.
  checkCuda(cudaEventRecord(exchange_ready, stream));
  checkCuda(cudaStreamWaitEvent(syncStream, exchange_ready, 0));

  // handle special case of nprocs_m == Nm_glob && m_ghost == 2
  if(grids_->Nm_glob == grids_->nprocs_m && m_ghost == 2) {
    // since nccl does not support cuComplex directly, we will use float type
    // factor of 2 here is for real and imag part of cuComplex
    size_t count = element_count(2, grids_->NakyNakxNz, grids_->Nl);

    {
      NcclGroupGuard group;
      group.start();
      // send one to right
      if(grids_->iproc_m+1 < grids_->nprocs_m) {
        checkCuda(ncclSend(Gm(0), count, ncclFloat, grids_->procRight(), grids_->ncclComm, syncStream));
      }
      // receive from one to left
      if(grids_->iproc_m-1 >= 0) {
        checkCuda(ncclRecv(Gm(-1),           count, ncclFloat, grids_->procLeft(), grids_->ncclComm, syncStream));
      }

      // send one to left
      if(grids_->iproc_m-1 >= 0) {
        checkCuda(ncclSend(Gm(0),          count, ncclFloat, grids_->procLeft(), grids_->ncclComm, syncStream));
      }
      // receive from one to right
      if(grids_->iproc_m+1 < grids_->nprocs_m) {
        checkCuda(ncclRecv(Gm(1), count, ncclFloat, grids_->procRight(), grids_->ncclComm, syncStream));
      }
      group.end();
    }

    {
      NcclGroupGuard group;
      group.start();
      // send two to right
      if(grids_->iproc_m+2 < grids_->nprocs_m) {
        checkCuda(ncclSend(Gm(0), count, ncclFloat, grids_->procRight2(), grids_->ncclComm, syncStream));
      }
      // receive from two to left
      if(grids_->iproc_m-2 >= 0) {
        checkCuda(ncclRecv(Gm(-2),           count, ncclFloat, grids_->procLeft2(), grids_->ncclComm, syncStream));
      }

      // send two to left
      if(grids_->iproc_m-2 >= 0) {
        checkCuda(ncclSend(Gm(0),          count, ncclFloat, grids_->procLeft2(), grids_->ncclComm, syncStream));
      }
      // receive from two to right
      if(grids_->iproc_m+2 < grids_->nprocs_m) {
        checkCuda(ncclRecv(Gm(2), count, ncclFloat, grids_->procRight2(), grids_->ncclComm, syncStream));
      }
      group.end();
    }
    
  } else {
    // since nccl does not support cuComplex directly, we will use float type
    // factor of 2 here is for real and imag part of cuComplex
    size_t count = element_count(2, grids_->NakyNakxNz, grids_->Nl, m_ghost);

    NcclGroupGuard group;
    group.start();
    // send to right
    if(grids_->iproc_m+1 < grids_->nprocs_m) {
      checkCuda(ncclSend(Gm(grids_->Nm-m_ghost), count, ncclFloat, grids_->procRight(), grids_->ncclComm, syncStream));
    }
    // receive from left
    if(grids_->iproc_m-1 >= 0) {
      checkCuda(ncclRecv(Gm(-m_ghost),           count, ncclFloat, grids_->procLeft(), grids_->ncclComm, syncStream));
    }

    // send to left
    if(grids_->iproc_m-1 >= 0) {
      checkCuda(ncclSend(Gm(0),          count, ncclFloat, grids_->procLeft(), grids_->ncclComm, syncStream));
    }
    // receive from right
    if(grids_->iproc_m+1 < grids_->nprocs_m) {
      checkCuda(ncclRecv(Gm(grids_->Nm), count, ncclFloat, grids_->procRight(), grids_->ncclComm, syncStream));
    }
    group.end();
  }
  checkCuda(cudaEventRecord(finished_sync, syncStream));

  if(blocking) {
    checkCuda(cudaStreamSynchronize(syncStream));
    sync_pending_ = false;
  } else {
    sync_pending_ = true;
  }
}

void MomentsG::restart_write(int ncres, int id_G)
{
  int retval;

  int Nakx = grids_->Nakx;
  int Naky = grids_->Naky;
  int Nz   = grids_->Nz;
  int Nm   = grids_->Nm;
  int Nl   = grids_->Nl;

  size_t start[7];
  size_t count[7];
  int ri = 2;
  count[0] = 1;
  count[1] = Nm;
  count[2] = Nl;
  count[3] = Nz;
  count[4] = Nakx;
  count[5] = Naky;
  count[6] = ri;

  start[0] = is_glob_;
  start[1] = grids_->m_lo;
  start[2] = 0;
  start[3] = 0;
  start[4] = 0;
  start[5] = 0;
  start[6] = 0;

  // Compact interior G() already has layout [Nm, Nl, Nz, Nakx, Naky] matching NetCDF's [Ns, Nm, Nl, Nz, Nakx, Naky, 2].
  const size_t itot = element_count(grids_->NakyNakxNz, Nm, Nl);
  cuComplex* G_h = (cuComplex*) malloc(sizeof(cuComplex) * itot);
  float* G_out   = (float*) malloc(sizeof(float) * itot * 2);

  CP_TO_CPU(G_h, G(), sizeof(cuComplex) * itot);

  for (size_t index = 0; index < itot; index++) {
    G_out[2 * index]     = G_h[index].x;
    G_out[2 * index + 1] = G_h[index].y;
  }

  if (retval = nc_put_vara(ncres, id_G, start, count, G_out)) ERR(retval);

  free(G_out);
  free(G_h);
}

void MomentsG::restart_read(double* time)
{
  int retval;
  int ncres;
  size_t start[7];
  size_t count[7];

  size_t ldum;
  int Nx   = grids_->Nx;
  int Nakx = grids_->Nakx;
  int Naky = grids_->Naky;
  int Ny   = grids_->Ny;
  int Nz   = grids_->Nz;
  int Nm   = grids_->Nm;
  int Nm_glob = grids_->Nm_glob;
  int Nl   = grids_->Nl;
  
  // handles
  int id_nz, id_Nkx, id_Nky;
  int id_nh, id_nl;
  int id_G, id_time;

  char stra[NC_MAX_NAME+1];
  char strb[1512];
  strcpy(strb, pars_->restart_from_file.c_str());

  if (retval = nc_open(strb, NC_NOWRITE, &ncres)) { printf("file: %s \n",strb); ERR(retval);}
  
  if (retval = nc_inq_dimid(ncres, "Nkx",  &id_Nkx))  ERR(retval);
  if (retval = nc_inq_dimid(ncres, "Nky",  &id_Nky))  ERR(retval);    
  
  if (retval = nc_inq_dimid(ncres, "Nz",   &id_nz))   ERR(retval);
  if (retval = nc_inq_dimid(ncres, "Nl",   &id_nl))   ERR(retval);
  if (retval = nc_inq_dimid(ncres, "Nm",   &id_nh))   ERR(retval);
  if (retval = nc_inq_varid(ncres, "G",    &id_G))    ERR(retval);
  if (retval = nc_inq_varid(ncres, "time", &id_time)) ERR(retval);
  
  if (retval = nc_inq_dim(ncres, id_nh, stra, &ldum))  ERR(retval);
  if (Nm_glob-pars_->nm_add != (int) ldum) {
    printf("Cannot restart because of Nm mismatch: %d \t %zu \n", Nm_glob, ldum);
    exit (1);
  }

  if (retval = nc_inq_dim(ncres, id_nl, stra, &ldum))  ERR(retval);
  if (Nl-pars_->nl_add != (int) ldum) {
    printf("Cannot restart because of Nl mismatch: %d \t %zu \n", Nl, ldum);
    exit (1);
  }

  if (retval = nc_inq_dim(ncres, id_nz, stra, &ldum))  ERR(retval);
  if (Nz != (int) ldum*pars_->ntheta_mult) {
    printf("Cannot restart because of nz mismatch: %d \t %zu \n", Nz, ldum*pars_->ntheta_mult);
    exit (1);
  }
  if (pars_->domain_change && pars_->ntheta_mult != 1) {
    printf("Cannot restart with nz_mult = %d: resampling the restart state in z is not implemented.\n",
           pars_->ntheta_mult);
    exit (1);
  }
  
  if (retval = nc_inq_dim(ncres, id_Nkx, stra, &ldum))  ERR(retval);
  if (evolved_kx_count(Nx / pars_->nx_mult) != (int) ldum) {
    printf("Cannot restart because of Nkx mismatch: %d \t %zu \n", Nakx, ldum);
    exit (1);
  }
  
  if (retval = nc_inq_dim(ncres, id_Nky, stra, &ldum))  ERR(retval);
  if (evolved_ky_count(Ny / pars_->ny_mult) != (int) ldum) {
    printf("Cannot restart because of Nky mismatch: %d \t %zu \n", Naky, ldum);
    exit (1);
  }

  const size_t itot = element_count(grids_->NakyNakxNz, Nm, Nl);
  int old_Nakx = Nakx;
  int old_Naky = Naky;
  int old_Nz   = Nz;
  int old_Nl   = Nl;
  int read_Nm  = Nm;
  if (pars_->domain_change) {
    old_Nakx = evolved_kx_count(Nx / pars_->nx_mult);
    old_Naky = evolved_ky_count(Ny / pars_->ny_mult);
    old_Nz   = Nz / pars_->ntheta_mult;
    old_Nl   = Nl - pars_->nl_add;
    read_Nm  = std::max(0, std::min(Nm, (Nm_glob - pars_->nm_add) - grids_->m_lo));
  }
  const size_t iitot = element_count(read_Nm, old_Nl, old_Nz, old_Nakx, old_Naky);

  cuComplex* G_hold = (cuComplex*) malloc(sizeof(cuComplex) * itot);
  cuComplex* G_h    = (cuComplex*) malloc(sizeof(cuComplex) * itot);
  float* G_in       = iitot > 0 ? (float*) malloc(sizeof(float) * iitot * 2) : nullptr;

  CP_TO_CPU(G_hold, G(), sizeof(cuComplex) * itot);
  for (size_t index = 0; index < itot; index++) G_h[index] = G_hold[index];
  for (size_t index = 0; index < 2 * iitot; index++) G_in[index] = 0.;

  start[0] = is_glob_;
  start[1] = grids_->m_lo;
  start[2] = 0;
  start[3] = 0;
  start[4] = 0;
  start[5] = 0;
  start[6] = 0;
  count[0] = 1;
  count[1] = static_cast<size_t>(read_Nm);
  count[2] = static_cast<size_t>(old_Nl);
  count[3] = static_cast<size_t>(old_Nz);
  count[4] = static_cast<size_t>(old_Nakx);
  count[5] = static_cast<size_t>(old_Naky);
  count[6] = 2;

  if (iitot > 0) {
    if (retval = nc_get_vara(ncres, id_G, start, count, G_in)) ERR(retval);
  }
  if (retval = nc_get_var(ncres, id_time, time)) ERR(retval);
  if (retval = nc_close(ncres)) ERR(retval);

  if (isnan(time[0]) || isinf(time[0]) || fabs(time[0]) >= 1e10) {
    fprintf(stderr, "RESTART ERROR: time variable contains invalid or uninitialized value: %e\n", time[0]);
    exit(1);
  }
  DEBUG_PRINT("Restart time = %f\n", time[0]);

  const float scale = pars_->scale;

  if (!pars_->domain_change) {
    for (size_t index = 0; index < itot; index++) {
      G_h[index].x = scale * G_in[2 * index]     + G_hold[index].x;
      G_h[index].y = scale * G_in[2 * index + 1] + G_hold[index].y;
    }
  } else {
    // TODO: rescaling from an old Nz (Nz/ntheta_mult) is not yet implemented.
    for (int m = 0; m < read_Nm; m++) {
      for (int l = 0; l < std::min(old_Nl, Nl); l++) {
        for (int k = 0; k < std::min(old_Nz, Nz); k++) {
          for (int iakx_old = 0; iakx_old < old_Nakx; iakx_old++) {
            const int ikx_signed_new = compact_kx_to_signed_kx(iakx_old, old_Nakx) * pars_->x0_mult;
            if (std::abs(ikx_signed_new) <= Nakx / 2) {
              const int iakx_new = signed_kx_to_compact_kx(ikx_signed_new, Nakx);
              for (int j = 0; j < old_Naky; j++) {
                const int jj = j * pars_->y0_mult;
                if (jj < Naky) {
                  const size_t index = compact_idx(jj, iakx_new,
                                                   k + static_cast<size_t>(Nz) * (l + static_cast<size_t>(Nl) * m),
                                                   Naky, Nakx);
                  const size_t index_in = compact_idx(j, iakx_old,
                                                      k + static_cast<size_t>(old_Nz) * (l + static_cast<size_t>(old_Nl) * m),
                                                      old_Naky, old_Nakx);
                  G_h[index].x = scale * G_in[2 * index_in]     + G_hold[index].x;
                  G_h[index].y = scale * G_in[2 * index_in + 1] + G_hold[index].y;
                }
              }
            }
          }
        }
      }
    }
  }
  free(G_in);
  free(G_hold);

  CP_TO_GPU(G(), G_h, sizeof(cuComplex) * itot);
  mask();

  free(G_h);
}
