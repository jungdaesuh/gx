// rhs_linear of GX 8d3f196b, the series base of perf item B5, compiled under its own name: the reference that
// test_rhs_linear_bits compares libgx's rhs_linear with, bit for bit, on whatever GPU runs the test.
// Generated, not edited by hand. Regenerate from gx-notes with
//   python3 evidence/perf_plan_2026-10-29/ab/B5/tools/make_rhs_linear_reference.py <gx-perf worktree> <out .cu>
// which reads `git show 8d3f196b:` of src/device_funcs.cu and include/device_funcs.h in the worktree's repository.
// Copied verbatim from them: the kernel and every device function it compiles with (the float cuComplex operators
// it selects, get_id1, get_ikx, unmasked, exp_mantissa, JflrRecurrence, JflrWindow and its JFLR_B/JFLR_A macros,
// jflr_window). Edits: the kernel's name, exp_mantissa's `static` (redundant here) and trailing blanks. Added
// scaffolding: the includes, the extern declaration of libgx's __constant__ grid sizes, the anonymous namespace
// around the copies, and the host launcher launch_rhs_linear_8d3f196b (rhs_linear_reference_8d3f196b.h).
// Regenerate it when specie (include/species.h), include/thread_index.h or libgx's __constant__ list
// (src/device_funcs.cu:11) changes, as it takes them from the tree it is built in.
// After an intentional numerical change to rhs_linear, rebaseline deliberately: move the generator's reference
// revision (and the kernel's name) to the new base, regenerate this file, and record that revision's sm_80 digests
// in test_rhs_linear_bits.cu (kBaseDigestSm80), together in one change.
// Its SASS is the base rhs_linear's on sm_80 and sm_120 but for symbol names and addresses (gx-notes
// ab/B5/checks/reference_sass/).
#if defined(__HIPCC__)
#include "gpu_defs.h"  // cuComplex as hipComplex
#else
#include <cuComplex.h>
#endif
#include "species.h"
#include "thread_index.h"
#include "rhs_linear_reference_8d3f196b.h"

// libgx's grid sizes (device_funcs.cu, set by setdev_constants)
extern __constant__ int nx, ny, nyc, nz, nspecies, nm, nl, nj, zp, is_lo, is_up, m_lo, m_up, m_ghost, nm_glob;

namespace {

#define JFLR_B(J, Jm1) ((J) + (Jm1))
#define JFLR_A(l, Jm1, J, Jp1) ((l)*(Jm1) + 2*(l)*(J) + ((l)+1)*(Jp1))

struct JflrWindow {
  int l;                                                              // >= 0
  float Jm2, Jm1, J, Jp1;                                             // J_{l-2}, J_{l-1}, J_l, J_{l+1}
  __device__ float JBm1() const { return JFLR_B(Jm1, Jm2); }         // JflrB(l-1)
  __device__ float JB() const { return JFLR_B(J, Jm1); }              // JflrB(l)
  __device__ float JBp1() const { return JFLR_B(Jp1, J); }            // JflrB(l+1)
  __device__ float JA() const { return JFLR_A(l, Jm1, J, Jp1); }      // JflrA(l)
};

__host__ __device__ cuComplex operator+(cuComplex f, cuComplex g) { return cuCaddf(f,g); }
__host__ __device__ cuComplex operator-(cuComplex f, cuComplex g) { return cuCsubf(f,g); }
__host__ __device__ cuComplex operator*(float scale, cuComplex f)
{
  cuComplex result;
  result.x = scale*f.x;
  result.y = scale*f.y;
  return result;
}

__host__ __device__ cuComplex operator*(cuComplex f, float scale)
{
  cuComplex result;
  result.x = scale*f.x;
  result.y = scale*f.y;
  return result;
}

__host__ __device__ cuComplex operator*(int scale, cuComplex f)
{
  return make_cuComplex(scale*f.x, scale*f.y);
}

#ifndef __HIPCC__  // as src/device_funcs.cu: on HIP, gpu_defs_hip.h makes ROCm's hipComplex operator* complex
__host__ __device__ cuComplex operator*(cuComplex f, cuComplex g) { return cuCmulf(f,g); }
#endif
__host__ __device__ cuComplex operator/(cuComplex f, float scale)
{
  cuComplex result;
  result.x = f.x / scale;
  result.y = f.y / scale;
  return result;
}

__device__ unsigned int get_id1(void) {return flat_index(blockIdx.x, blockDim.x, threadIdx.x);}

__device__ int get_ikx(int idx) {
  if (idx < nx/2+1)
    return idx;
  else
    return idx-nx;
}

__device__ bool unmasked(int idx, int idy) {
  int ikx = get_ikx(idx);
  if ( !(idx==0 && idy==0)
       && idy <  (ny-1)/3 + 1
       && idx <   nx                 // both indices must be in range
       && ikx <  (nx-1)/3 + 1
       && ikx > -(nx-1)/3 - 1)
    return true;
  else
    return false;
}

__device__ __forceinline__ float exp_mantissa(const float x, int* E)
{
  const float L2E_HI = 1.44269502162933349609375f; // float nearest log2(e)
  const float L2E_LO = 1.925963033500011079e-08f;  // log2(e) - L2E_HI
  const float t = x * L2E_HI;
  const float e = fmaf(x, L2E_HI, -t) + x * L2E_LO;  // x*log2(e) = t + e, with fmaf recovering t's rounding error
  const float n = rintf(t);
  *E = (int) n;
  return exp2f((t - n) + e);
}

struct JflrRecurrence {
  const float mhb; // -b/2
  int S;
  float J_scaled;  // J_k * 2^S
  __device__ explicit JflrRecurrence(const float b) : mhb(-0.5f*b) {
    int E;
    const float m0 = exp_mantissa(mhb, &E);
    S = max(0, -125 - E);             // J_0 = m0 * 2^(E+S) >= 0.550 * 2^-125 > FLT_MIN
    J_scaled = ldexpf(m0, E + S);
  }
  __device__ void step(const int k) {
    J_scaled *= mhb * __frcp_rn((float) k);
    if (S > 0 && fabsf(J_scaled) > 0x1p64f) { J_scaled *= 0x1p-64f; S -= 64; } // J_true <= 1, so S > 64 here
  }
  __device__ float value() const { return ldexpf(J_scaled, -S); }
};

__device__ JflrWindow jflr_window(const int l, const float b)
{
  JflrWindow w = {l, 0.f, 0.f, 0.f, 0.f};
  JflrRecurrence r(b);
  for (int k = 0; ; r.step(++k)) {
    if (k >= l-2) { w.Jm2 = w.Jm1; w.Jm1 = w.J; w.J = w.Jp1; w.Jp1 = r.value(); }
    if (k == l+1) return w;
  }
}

# define S_H(L, M) s_h[sidxyz + (sDimx)*(L) + (sDimx)*(sDimy)*(M)]
__global__ void __launch_bounds__(256) rhs_linear_8d3f196b(const cuComplex* __restrict__ g,
                           const cuComplex* __restrict__ phi,
                           const cuComplex* __restrict__ apar,
                           const cuComplex* __restrict__ bpar,
                           const cuComplex* __restrict__ upar_bar,
                           const cuComplex* __restrict__ uperp_bar,
                           const cuComplex* __restrict__ t_bar,
                           const float* __restrict__ kperp2,
                           const float* __restrict__ cv_d,
                           const float* __restrict__ gb_d,
                           const float* __restrict__ bmag,
                           const float* __restrict__ bgrad,
                           const float* __restrict__ ky,
                           const specie sp,
                           const specie sp_i,
                           const bool has_main_ion,
                           cuComplex* __restrict__ rhs,
                           bool ei_colls,
                           float rhoc,
                           float g_pvg,
                           float RBzeta,
                           float qsf)
{
  extern __shared__ cuComplex s_h[]; // aliased below by macro S_H, defined above

  const unsigned int idxyz = get_id1();
  const unsigned int idy = idxyz % nyc;
  const unsigned int idx = idxyz / nyc % nx;
  const unsigned int idz = idxyz / (nx*nyc);
  if (unmasked(idx, idy) && idz < nz) {
    const unsigned int sidxyz = threadIdx.x;

    // shared memory blocks of size blockDim.x * (nl+2) * (nm+4)
    const int sDimx = blockDim.x;
    const int sDimy = nl+2;

    // read these values into (hopefully) register memory.
    // local to each thread (i.e. each idxyz).
    // since idxyz is linear, these accesses are coalesced.
    const cuComplex phi_  = phi[idxyz];
    const cuComplex apar_ = apar[idxyz];
    const cuComplex bpar_ = bpar[idxyz];

    // all threads in a block will likely have same value of idz, so they will be reading same value of bgrad[idz].
    // if bgrad were in shared memory, would have bank conflicts.
    // no bank conflicts for reading from global memory though.
    const float bmag_ = bmag[idz];
    const float bgrad_ = bgrad[idz];

    // this is coalesced
    const cuComplex iky_ = make_cuComplex(0., ky[idy]);

    unsigned int nR = nyc * nx * nz;

    // species-specific constants
    const float vt_ = sp.vt;
    const float zt_ = sp.zt;
    const float tz_ = sp.tz;
    const float nz_ = sp.nz;
    const float nu_ = sp.nu_ss;
    const float tprim_ = sp.tprim;
    const float fprim_ = sp.fprim;
    const float kperp2_ = kperp2[idxyz];
    const float b_s = kperp2_ * sp.rho2;
    float nuei_ = 0.0;
    float as_i = 1.0;
    float vt_i = 1.0;
    float nzvt_i = 1.0;
    // for electrons, account for e-i collisions with the main ion species sp_i
    // (first kinetic ion species in input order, chosen on the host; see Parameters::init_species).
    // Without a kinetic ion species (e.g. Boltzmann ions), the ions are immobile with Z = 1.
    if(sp.type == 1 && ei_colls) {
      if( has_main_ion ) {
        nuei_ = sp_i.z * nu_;
        // as = z*n*vt*beta/2 of the main ions
        as_i = sp_i.jparfac;
        vt_i = sp_i.vt;
        nzvt_i = sp_i.nz*sp_i.vt;
      } else {
        nuei_ = nu_;
      }
    }

    const cuComplex icv_d_s = tz_ * make_cuComplex(0., cv_d[idxyz]);
    const cuComplex igb_d_s = tz_ * make_cuComplex(0., gb_d[idxyz]);

    // conservation terms (species-specific)
    cuComplex upar_bar_  =  upar_bar[idxyz];
    cuComplex uperp_bar_ = uperp_bar[idxyz];
    cuComplex t_bar_     =     t_bar[idxyz];

    // read tile of g into shared mem
    // each thread in the block reads in multiple values of l and m
    // blockIdx for y and z and both of size unity in the kernel invocation
    int nm_shared = nm+2*m_ghost;
    if(m_ghost==0) nm_shared+=4;
    int nl_shared = nl+2;
    int ghost = m_ghost==0 ? 2 : m_ghost;
    for (int sm = threadIdx.z; sm < nm_shared; sm += blockDim.z) {
      for (int sl = threadIdx.y; sl < nl_shared; sl += blockDim.y) {
        int globalIdx = idxyz + nR*((sl-1) + nl*(sm-ghost));
        int l = sl-1;
        int m = sm-ghost+m_lo;
        if(m<0 || m>=nm_glob || l<0 || l>=nl) {
          S_H(sl, sm) = make_cuComplex(0., 0.);
        } else {
          S_H(sl, sm) = g[globalIdx];
          const JflrWindow Jw = (m <= 1) ? jflr_window(l, b_s) : JflrWindow{}; // read by the field terms of m <= 1 only
          // add phi term for m=0 to change g into h
          if (m==0) S_H(sl, sm) = S_H(sl, sm) + zt_*Jw.J*phi_ + Jw.JB()*bpar_;
          // add apar term for m=1 (this is only needed in the formulation without dA/dt)
          if (m==1) S_H(sl, sm) = S_H(sl, sm) - zt_*vt_*Jw.J*apar_;
        }
      }
    }

    __syncthreads();

    // stencil (on non-ghost cells)
    // blockIdx for y and z are unity in the kernel invocation
    for (int m = threadIdx.z + m_lo; m < m_up; m += blockDim.z) {
      for (int l = threadIdx.y; l < nl; l += blockDim.y) {
        int m_local = m - m_lo;
        int globalIdx = idxyz + nR*(l + nl*m_local);
        int sl = l + 1;             // offset to get past ghosts
        int sm = m_local + m_ghost; // offset to get past ghosts
	if(m_ghost==0) sm+=2;

        rhs[globalIdx] = rhs[globalIdx]
          - vt_ * bgrad_ * ( - sqrtf(m+1)*(l+1)*S_H(sl,sm+1) - sqrtf(m+1)* l   *S_H(sl-1,sm+1)
                             + sqrtf(m  )* l   *S_H(sl,sm-1) + sqrtf(m  )*(l+1)*S_H(sl+1,sm-1) )
	  - icv_d_s * ( sqrtf((m+1)*(m+2))*S_H(sl,sm+2) + (2*m+1)*S_H(sl,sm) + sqrtf(m*(m-1))*S_H(sl,sm-2) )
	  - igb_d_s * (              (l+1)*S_H(sl+1,sm) + (2*l+1)*S_H(sl,sm)              + l*S_H(sl-1,sm) )
	  - (nu_ + nuei_) * ( b_s + 2*l + m ) * ( S_H(sl,sm) );

	// J terms of rows m <= 3 from one window: with shared J words, NVVM contracts four three-term sums (m = 0 phi and
	// bpar drives and JflrA, m = 1 apar drive) differently than over separate Jflr calls. Per changed contraction
	// |delta| <= 2 gamma_3 sum|t_i| (t_i the terms, gamma_3 = 3u/(1-3u)); relative to the sum that is 2 gamma_3 kappa,
	// kappa = sum|t_i| / |sum t_i|, unbounded near cancellation; FTZ/underflow of a term is a separate case.
	const JflrWindow Jw = (m <= 3) ? jflr_window(l, b_s) : JflrWindow{}; // read by the terms of m <= 3 only

	// add drive and conservation terms in low hermite moments
	if (m==0) {
	  rhs[globalIdx] = rhs[globalIdx]
           + iky_ * phi_ * (
              Jw.Jm1*l*tprim_
	    + Jw.J*(fprim_ + 2*l*tprim_)
	    + Jw.Jp1*(l+1)*tprim_
	   )
           + iky_/zt_ * bpar_ * (
              Jw.JBm1()*l*tprim_
	    + Jw.JB()*(fprim_ + 2*l*tprim_)
	    + Jw.JBp1()*(l+1)*tprim_
	   )
	   + nu_ * sqrtf(b_s) * Jw.JB() * uperp_bar_
	   + ( nu_ + nuei_ ) * 2.f * Jw.JA() * t_bar_;
	}

	if (m==1) {
	  cuComplex upar_bar_i = (has_main_ion && as_i>0.f) ? kperp2_*bmag_*bmag_*apar_/as_i - nz_*vt_*upar_bar_/(nzvt_i) : make_cuComplex(0.f,0.f);

	  rhs[globalIdx] = rhs[globalIdx]
           - vt_ * iky_ * apar_ * (
              Jw.Jm1*l*tprim_
	    + Jw.J*(fprim_ + (2*l+1)*tprim_)
	    + Jw.Jp1*(l+1)*tprim_
	   )
	   + Jw.J * (nu_*upar_bar_ + nuei_*vt_i/vt_*upar_bar_i);

	}
	if (m==2) {
	  rhs[globalIdx] = rhs[globalIdx] + iky_*phi_*Jw.J/sqrtf(2.)*tprim_
	     + iky_/zt_*bpar_*Jw.JB()/sqrtf(2.)*tprim_
	     + ( nu_ + nuei_ ) * sqrtf(2.) * Jw.J * t_bar_;
	}

	if (m==3) {
	  rhs[globalIdx] = rhs[globalIdx]
           - vt_ * iky_ * apar_ * sqrtf(3./2.) * tprim_ * Jw.J;
        }

	// Parallel-velocity-gradient (PVG) drive of a sheared toroidal flow: -i ky P x <chi> F0, the companion of the
	// fprim drive with fprim -> -P x, where P = I |q| g_pvg / (rhoc vt B), g_pvg = pvg_factor*g_exb, and I = R B_zeta
	// signed as the geometry writes it: its sign carries the orientation of GX's x relative to the field (Miller,
	// s-alpha: I > 0; vmec_c/pyvmec write I < 0 in their x-mirrored frame), so P keeps its sign relative to the ExB
	// shift (g_exb = (rhoc/|q|) d omega/d rho, GS2 convention). x <chi> = x (J phi + JB bpar/zt) - vt x^2 J apar
	// with x = psi_1, x^2 = psi_0 + sqrt(2) psi_2 (psi_m = He_m/sqrt(m!)), so the term enters m = 0, 1, 2 only.
	// Origin: the rotating-frame source -<v_E>.grad psi (m I w_par/(T B)) (d omega/d psi) F0 (Barnes et al., PRL 106,
	// 175004 (2011), eq. 1). In GS2 units this is -2 vpa g_exb itor_over_B/stm (GS2 dist_fn.fpp); with GX's
	// vt = sqrt(T/m) the factor 2 cancels against vpa = x/sqrt(2) and g_exb(GS2) = g_exb(GX)/sqrt(2).
	if (g_pvg != 0.f && m <= 2) {
	  const cuComplex iky_P = iky_ * (RBzeta * fabsf(qsf) * g_pvg / (rhoc * vt_ * bmag_));
	  if (m==0) rhs[globalIdx] = rhs[globalIdx] + iky_P * vt_ * Jw.J * apar_;
	  if (m==1) rhs[globalIdx] = rhs[globalIdx] - iky_P * ( Jw.J * phi_ + Jw.JB() / zt_ * bpar_ );
	  if (m==2) rhs[globalIdx] = rhs[globalIdx] + iky_P * sqrtf(2.f) * vt_ * Jw.J * apar_;
	}
      } // l loop
    } // m loop
  } // idxyz < NxNycNz
}

}  // namespace

cudaError_t launch_rhs_linear_8d3f196b(dim3 grid, dim3 block, size_t shared_bytes, const cuComplex* g,
                                       const cuComplex* phi, const cuComplex* apar, const cuComplex* bpar,
                                       const cuComplex* upar_bar, const cuComplex* uperp_bar, const cuComplex* t_bar,
                                       const float* kperp2, const float* cv_d, const float* gb_d, const float* bmag,
                                       const float* bgrad, const float* ky, specie sp, specie sp_i, bool has_main_ion,
                                       cuComplex* rhs, bool ei_colls, float rhoc, float g_pvg, float RBzeta, float qsf)
{
  const cudaError_t e = cudaFuncSetAttribute(reinterpret_cast<const void*>(rhs_linear_8d3f196b),
                                             cudaFuncAttributeMaxDynamicSharedMemorySize,
                                             static_cast<int>(shared_bytes));
  if (e != cudaSuccess) return e;
  rhs_linear_8d3f196b<<<grid, block, shared_bytes>>>(g, phi, apar, bpar, upar_bar, uperp_bar, t_bar, kperp2, cv_d,
    gb_d, bmag, bgrad, ky, sp, sp_i, has_main_ion, rhs, ei_colls, rhoc, g_pvg, RBzeta, qsf);
  return cudaGetLastError();
}
