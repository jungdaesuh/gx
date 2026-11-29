#include <stdio.h>
#include "device_funcs.h"
#include "compact_modes.h"
#include "get_error.h"
#include "thread_index.h"
#include "laguerre_bracket_point.cuh"
#include "chain_fft_plans.h" // abs_dz_m_min
#include "linked_chains.h"   // chain_line, chain_word, moment_lm, hermite_moment
#include "rhs_linear_shape.h" // rhs_linear_elements_in_flight
#include "hermite_planes_m0.h" // hermite_plane_held_m0
#include <cmath>

__device__ __constant__ int nx, ny, nyc, nakx, naky, nz, nspecies, nm, nl, nj, zp, is_lo, is_up, m_lo, m_up, m_ghost, nm_glob;

void setdev_constants(int Nx,
		      int Ny,
		      int Nyc,
		      int Nz,
		      int Nspecies,
		      int Nm,
		      int Nl,
		      int Nj,
		      int Zp,
		      int is_lo_in,
		      int is_up_in,
		      int m_lo_in,
		      int m_up_in,
		      int m_ghost_in,
		      int Nm_glob)
{
  const int Nakx = evolved_kx_count(Nx);
  const int Naky = evolved_ky_count(Ny);
  checkCuda(cudaMemcpyToSymbol(GPU_SYMBOL( nx),        &Nx,         sizeof(int)));
  checkCuda(cudaMemcpyToSymbol(GPU_SYMBOL( ny),        &Ny,         sizeof(int)));
  checkCuda(cudaMemcpyToSymbol(GPU_SYMBOL( nyc),       &Nyc,        sizeof(int)));
  checkCuda(cudaMemcpyToSymbol(GPU_SYMBOL( nakx),      &Nakx,       sizeof(int)));
  checkCuda(cudaMemcpyToSymbol(GPU_SYMBOL( naky),      &Naky,       sizeof(int)));
  checkCuda(cudaMemcpyToSymbol(GPU_SYMBOL( nz),        &Nz,         sizeof(int)));
  checkCuda(cudaMemcpyToSymbol(GPU_SYMBOL( nspecies),  &Nspecies,   sizeof(int)));
  checkCuda(cudaMemcpyToSymbol(GPU_SYMBOL( nm),        &Nm,         sizeof(int)));
  checkCuda(cudaMemcpyToSymbol(GPU_SYMBOL( nm_glob),   &Nm_glob,    sizeof(int)));
  checkCuda(cudaMemcpyToSymbol(GPU_SYMBOL( nl),        &Nl,         sizeof(int)));
  checkCuda(cudaMemcpyToSymbol(GPU_SYMBOL( nj),        &Nj,         sizeof(int)));
  checkCuda(cudaMemcpyToSymbol(GPU_SYMBOL( zp),        &Zp,         sizeof(int)));
  checkCuda(cudaMemcpyToSymbol(GPU_SYMBOL( is_lo),     &is_lo_in,   sizeof(int)));
  checkCuda(cudaMemcpyToSymbol(GPU_SYMBOL( is_up),     &is_up_in,   sizeof(int)));
  checkCuda(cudaMemcpyToSymbol(GPU_SYMBOL( m_lo),      &m_lo_in,    sizeof(int)));
  checkCuda(cudaMemcpyToSymbol(GPU_SYMBOL( m_up),      &m_up_in,    sizeof(int)));
  checkCuda(cudaMemcpyToSymbol(GPU_SYMBOL( m_ghost),   &m_ghost_in, sizeof(int)));
}

// threadIdx == ithread
// blockDim == nthread
// blockIdx == iblock
//
// dimGrid == nblock
// dimBlock == nthread
// 
// loops are therefore executed in parallel (for each dimension) and can
// be thought of as something like 
// for (int iblock = 0; iblock < nblock; iblock++) {
//   for (int ithread = 0; ithread < nthread; ithread++) {
//     int idx = ithread + iblock * nthread ;
//     f[idx] = ...
//   }
//  }
// as long as one keeps track of memory correctly -- meaning,
// each idx is assumed to control its own memory.
// If you want to couple idx's you want to use shared memory
// which is shared for each iblock of nthreads in the straightforward case
// and can be updated safely only with explicit synchronization.
//
// This way of thinking only works correctly with the understanding that
// block.x, block.y, block.z are one block from the point of view of what
// can be synchronized inside of a kernel. This is probably why Nvidia
// made the semantics of cuda the way they did, but it is confusing
// if one is accustomed to thinking of ithread, nthread as going together
// and iblock, nblock going together, since in the cuda semantics, one
// should naturally think of a grid of blocks, with coding that provides
// ithread and iblock as built ins. 
//
// To make things easier,
// define get_id1, get_id2, get_id3, which return
// idx1 (for the .x loops)
// idx2 (for the .y loops)
// idx3 (for the .z loops)
// 

__device__ unsigned int get_id1(void) {return flat_index(blockIdx.x, blockDim.x, threadIdx.x);}
__device__ unsigned int get_id2(void) {return flat_index(blockIdx.y, blockDim.y, threadIdx.y);}
__device__ unsigned int get_id3(void) {return flat_index(blockIdx.z, blockDim.z, threadIdx.z);}
// This thread's indices of a grid-stride loop over [0, n) on the y or z dimension of the launch (thread_index.h), for
// grids whose y or z extent is clamped at MAX_BLOCK_DIM_YZ (grid_stride_blocks, kxky_stride_shape.h).
__device__ GridStrideRange<unsigned int> grid_stride_range_y(unsigned int n)
{
  return grid_stride_range_yz(blockIdx.y, blockDim.y, threadIdx.y, gridDim.y, n);
}
__device__ GridStrideRange<unsigned int> grid_stride_range_z(unsigned int n)
{
  return grid_stride_range_yz(blockIdx.z, blockDim.z, threadIdx.z, gridDim.z, n);
}
// i is the compact x-index (iakx in [0, nakx))
// j is the compact y-index (iky in [0, naky))
// k is the z-index
// Compact spectral slabs store ky fastest, followed by compact kx and then z
__device__ unsigned int get_idxyz(unsigned int i, unsigned int j, unsigned int k)
{
  return compact_idx_as<unsigned int>(j, i, k, naky, nakx);
}


__host__ __device__ double inv_factorial(int m) {
  static const double inv_factorials[] = {
      1.0,                    // 1/0!
      1.0,                    // 1/1!
      0.5,                    // 1/2!
      0.166666666666666667,   // 1/3!
      0.041666666666666667,   // 1/4!
      0.008333333333333333,   // 1/5!
      0.001388888888888889,   // 1/6!
      1.984126984126984e-4,   // 1/7!
      2.480158730158730e-5,   // 1/8!
      2.755731922398589e-6,   // 1/9!
      2.755731922398589e-7,   // 1/10!
      2.505210838544172e-8,   // 1/11!
      2.087675698786810e-9,   // 1/12!
      1.605904383682931e-10,  // 1/13!
      1.147074559773522e-11,  // 1/14!
      7.647163731823481e-13,  // 1/15!
      4.779477332389676e-14,  // 1/16!
      2.811457254347456e-15,  // 1/17!
      1.561920696859698e-16,  // 1/18!
      8.220635246629989e-18,  // 1/19!
      4.110317623314995e-19,  // 1/20!
      1.957294106340474e-20,  // 1/21!
      8.896791392456700e-22,  // 1/22!
      3.868170170633348e-23,  // 1/23!
      1.611737571097228e-24,  // 1/24!
      6.446950284388913e-26,  // 1/25!
      2.479596263226505e-27,  // 1/26!
      9.183689863801870e-29,  // 1/27!
      3.279889237072096e-30,  // 1/28!
      1.130996288645550e-31,  // 1/29!
      3.769987628818500e-33   // 1/30!
  };
  if(m<=30) return inv_factorials[m];
  else return 0.0;
}

// Device code is fp32, except the FP64 that is there by design and allowlisted in tools/fp64_sass_guard.py (the ExB
// kx* kernels, init_m0, castDoubleToFloat, CUDA's j0f/j1f large-argument path): on GeForce/RTX PRO/B300 parts FP64
// runs at 1/53-1/64 of the FP32 rate, so a double literal, a double parameter or pow(float, int) (which resolves to
// the double pow) in a kernel makes it FP64-bound. Use float literals (2.f), the helpers below, and the guard (run in
// CI on the built gx).

// e^x = exp_mantissa(x, &E) * 2^E in fp32 to a few ulp, without FP64 and independent of -use_fast_math (which turns
// expf into __expf, whose error grows with |x|): x*log2(e) is split with an FMA (Cody-Waite) into E + r and only r
// goes through exp2f, so nothing under- or overflows. Valid for |x| <= 8e6 (b <= 1.6e7 in Jflr): there |r| <= 0.862,
// the mantissa 2^r is in [0.550, 1.818] and E + r is within 5e-8 of x*log2(e). Beyond, r grows (|r| > 1 by
// |x| ~ 1.6e7) and E overflows an int for |x| > ~1.49e9 (fp32 emulation: evidence k22_exp_mantissa_domain.py).
static __device__ __forceinline__ float exp_mantissa(const float x, int* E)
{
  const float L2E_HI = 1.44269502162933349609375f; // float nearest log2(e)
  const float L2E_LO = 1.925963033500011079e-08f;  // log2(e) - L2E_HI
  const float t = x * L2E_HI;
  const float e = fmaf(x, L2E_HI, -t) + x * L2E_LO;  // x*log2(e) = t + e, with fmaf recovering t's rounding error
  const float n = rintf(t);
  *E = (int) n;
  return exp2f((t - n) + e);
}

// x^n for an integer n by binary powering in fp32 (pow(float, int) would promote to the double pow).
// Error <= ~2 log2|n| ulp; ipowf(x, 0) = 1 for every x, as pow.
static __device__ __forceinline__ float ipowf(const float x, const int n)
{
  float result = 1.f;
  float base = x;
  for (unsigned int k = (n < 0) ? 0u - (unsigned int) n : (unsigned int) n; k > 0; k >>= 1) {
    if (k & 1u) result *= base;
    base *= base;
  }
  return (n < 0) ? 1.f / result : result;
}

// Jflr's recurrence as a cursor at one b: constructed at k = 0, step(k) advances from J_{k-1} to J_k (k = 1, 2, ...
// in order), and value() is then the float Jflr(k, b) returns, so a caller that reads several J_j on the way to k pays
// for one walk of k steps. Scaling by 2^S as described at Jflr. The caller's loop owns k: a member counter compiles
// Jflr's loop (inlined into ~25 kernels) with a different induction variable than its former form.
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

// J_l(b) = <J_0> Laguerre coefficient = (-b/2)^l exp(-b/2) / l!, in fp32 by the recurrence
// J_k = J_{k-1} * (-b/2) / k from J_0 = exp(-b/2), exact in the sense of the plain recurrence for any l >= 0 and
// 0 <= b <= 1.6e7 (the domain of exp_mantissa; physical b = kperp^2 rho^2 stays far below):
// J is carried as J_true * 2^S with S = 0 while exp(-b/2) is a normal float (b <~ 173), so there it is the plain
// recurrence bit for bit (|J_k| <= 1 cannot overflow; once |J_k| < FLT_MIN every later term is smaller, so a flush
// to 0 is the correct FTZ result). For larger b, S lifts J_0 to a normal float and is paid back in steps of 2^64
// (exact) as J grows, so J_0's underflow is not final; the scaled J stays below 2^64 * b/2 and cannot overflow.
// Relative error <= 1.5e-6 for l <= 30 and <= 3e-6 for l <= 64 against a long-double reference (GX's former double
// version: 0.5 ulp, and 0 for every l > 30). enforce_JL_0 is an optional argument, false by default.
__device__ float Jflr(const int l, const float b, bool enforce_JL_0) {
  if (l<0) return 0.f;
  else if (l>=nl && enforce_JL_0) return 0.f;
  else {
    JflrRecurrence r(b);
    for (int k = 1; k <= l; k++) r.step(k);
    return r.value();
  }
}

__device__ float JflrA(const int l, const float b)
{
  return JFLR_A(l, Jflr(l-1, b), Jflr(l, b), Jflr(l+1, b));
}

__device__ float JflrB(const int l, const float b, bool enforce_JL_0) {
  if (l>=nl && enforce_JL_0) return 0;
  else return JFLR_B(Jflr(l, b), Jflr(l-1, b));
}

__device__ float Jfac(const int l, const float b)
{
  return 1.5f*Jflr(l, b) + JflrA(l, b);
}

__device__ JflrWindow jflr_window(const int l, const float b)
{
  JflrWindow w = {l, 0.f, 0.f, 0.f, 0.f};
  JflrRecurrence r(b);
  for (int k = 0; ; r.step(++k)) {
    if (k >= l-2) { w.Jm2 = w.Jm1; w.Jm1 = w.J; w.J = w.Jp1; w.Jp1 = r.value(); }
    if (k == l+1) return w;
  }
}

// Calls f(w) for l = 0 .. n-1 in that order, where w holds jflr_window(l, b)'s values, from one walk of
// JflrRecurrence (n steps, where n jflr_window calls walk n(n+1)/2), for a kernel that sums over l at one point.
// Separate from for_each_jflr_g (the field-solve moments, KER-12): that walk passes J_l only, with g's load issued
// before each step, and its kernels' SASS is verified as it is; this one runs a step ahead for J_{l+1}.
template <typename F>
static __device__ __forceinline__ void for_each_jflr_window(const float b, const int n, F f)
{
  JflrRecurrence r(b);
  float Jm2 = 0.f, Jm1 = 0.f, J = r.value();
  for (int l = 0; l < n; l++) {
    r.step(l + 1);
    const float Jp1 = r.value();
    f(JflrWindow{l, Jm2, Jm1, J, Jp1});
    Jm2 = Jm1; Jm1 = J; J = Jp1;
  }
}

// H of one (ky, kx, z, l, m) point: g + zt J_l phi + JB_l B_par at m = 0, g - zt vt J_l A_par at m = 1, g otherwise
// (b = rho2 kperp2 of the point, idxyz its index in the fields, m the global Hermite moment): the one definition of
// H's field parts for the k_z operator's kernels (h_gather_linked, scatter_damp_linked) and the end damping of
// chain_grid_tail. m = 0 reads J_l and J_{l-1} from one walk (jflr_window); the expressions are those of the former
// Jflr and JflrB calls, and the values are the same floats.
__device__ __forceinline__ cuComplex h_moment(cuComplex g, int m, int l, float b, unsigned int idxyz,
                                              const cuComplex* phi, const cuComplex* apar, const cuComplex* bpar,
                                              float zt, float vt)
{
  if (m == 0) {
    const JflrWindow Jw = jflr_window(l, b);
    g = g + zt*Jw.J*phi[idxyz] + Jw.JB()*bpar[idxyz];
  }
  if (m == 1) g = g - zt*vt*Jflr(l, b)*apar[idxyz];
  return g;
}

__host__ __device__ float g0(float b) {
  const float tol = 1e-7f;

  if (b < tol) return 1.0f;

  // For small b: use the stable power series expansion of I0
  if (b < 15.0f) {
      float x = 0.5f * b;
      float t = 1.0f;
      float sum = 1.0f;
      float k = 1.0f;

      float xsq = x * x;

      // Series for I0(b) = sum (x^(2k) / (k!)^2)
      // We compute terms via recurrence to avoid factorials.
      do {
          t *= xsq / (k * k);   // multiply previous term by (x^2 / k^2)
          sum += t;
          k += 1.0f;
      } while (fabsf(t) > tol * sum);

      return expf(-b) * sum;
  }

  // For large b: use asymptotic expansion I0(b) ~ exp(b)/sqrt(2*pi*b)
  // so g0(b) = I0(b)/exp(b) ~ 1/sqrt(2*pi*b)
  float invsqrt = 1.0f / sqrtf(2.0f * 3.14159265358979f * b);

  // Add two correction terms of uniform asymptotic expansion
  float t1 = 1.0f + 1.0f / (8.0f * b) + 9.0f / (128.0f * b * b);

  return invsqrt * t1;
}


// 1 - Gamma_0(b) = 1 - I0(b) exp(-b) without the cancellation of 1 - g0(b) at small b (finding K14; the analogue of
// 14d's polarization): for b < 15 it is (1 - e^-b) - e^-b (I0(b) - 1), with -expm1f and the I0 series without its
// k = 0 term, so both parts keep full relative precision as b -> 0; for b >= 15, g0(b) < 0.11 and 1 - g0(b) is exact
// enough. The series repeats g0's on purpose: summing it from 0 instead of 1 is what removes the cancellation.
__host__ __device__ float one_minus_g0(float b) {
  if (b < 15.0f) {
    const float xsq = 0.25f * b * b;       // (b/2)^2
    float t = xsq;                         // k = 1 term of I0(b) - 1 = sum_{k>=1} (b/2)^(2k) / (k!)^2
    float tail = t;
    for (float k = 2.0f; fabsf(t) > 1e-7f * tail; k += 1.0f) {
      t *= xsq / (k * k);
      tail += t;
    }
    return -expm1f(-b) - expf(-b) * tail;
  }
  return 1.0f - g0(b);
}

__host__ __device__ float g1(float b) {

  float tol = 1.e-7;
  float tk, b2, b2sq;
  float g, x, xi, xp1i, err;

  if (b < tol) {return 0.0;}

  b2 = 0.5 * b;
  b2sq = b2 * b2;
  tk = expf(-b) * b2;
  g = tk;

  x = 1.;
  err = 1.;
  
  while (err > tol) {
    xi = 1./x;
    xp1i=1./(1.+x);
    tk  = tk * b2sq * xi * xp1i;
    g += tk;
    x += 1.;
    err = fabsf(tk/g);
  }
  
  if (g<tol) g=tol; 
  return g;

}

__host__ __device__ float sgam0 (float b) {return sqrtf(g0(b));}
__host__ __device__ bool operator>(cuComplex f, cuComplex g) { return f.x*f.x+f.y*f.y > g.x*g.x+g.y*g.y; }
__host__ __device__ bool operator<(cuComplex f, cuComplex g) { return f.x*f.x+f.y*f.y < g.x*g.x+g.y*g.y; }
__host__ __device__ cuComplex operator+(cuComplex f, cuComplex g) { return cuCaddf(f,g); }
__host__ __device__ cuComplex operator-(cuComplex f, cuComplex g) { return cuCsubf(f,g); }

__host__ __device__ cuComplex operator+(float f, cuComplex g)
{
  cuComplex result;
  result.x = f + g.x;
  result.y = g.y;
  return result;
}

__host__ __device__ cuComplex operator+(cuComplex g, float f)
{
  cuComplex result;
  result.x = f + g.x;
  result.y = g.y;
  return result;
}

__host__ __device__ cuComplex operator-(cuComplex f)
{
  cuComplex zero;
  zero.x = 0.; zero.y = 0.;
  return cuCsubf(zero,f);
}  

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

__host__ __device__ cuComplex operator*(double scale, cuComplex f)
{
  return make_cuComplex(scale*f.x, scale*f.y);
}

__host__ __device__ cuComplex operator*(cuComplex f, double scale)
{
  return scale*f;
}

__host__ __device__ cuComplex operator*(int scale, cuComplex f)
{
  return make_cuComplex(scale*f.x, scale*f.y);
}

__host__ __device__ cuComplex operator*(cuComplex f, int scale)
{
  return scale*f;
}

__host__ __device__ cuDoubleComplex operator*(float scale, cuDoubleComplex f)
{
  return make_cuDoubleComplex(scale*f.x, scale*f.y);
}

__host__ __device__ cuDoubleComplex operator*(cuDoubleComplex f, float scale)
{
  return scale*f;
}

__host__ __device__ cuDoubleComplex operator*(double scale, cuDoubleComplex f)
{
  return make_cuDoubleComplex(scale*f.x, scale*f.y);
}

__host__ __device__ cuDoubleComplex operator*(cuDoubleComplex f, double scale)
{
  return scale*f;
}

__host__ __device__ cuDoubleComplex operator*(int scale, cuDoubleComplex f)
{
  return make_cuDoubleComplex(scale*f.x, scale*f.y);
}

__host__ __device__ cuDoubleComplex operator*(cuDoubleComplex f, int scale)
{
  return scale*f;
}

#ifndef __HIPCC__
__host__ __device__ cuComplex operator*(cuComplex f, cuComplex g) { return cuCmulf(f,g); }
__host__ __device__ cuDoubleComplex operator*(cuDoubleComplex f, cuDoubleComplex g) { return cuCmul(f,g); }
#endif

__host__ __device__ cuComplex operator/(cuComplex f, float scale)
{
  cuComplex result;
  result.x = f.x / scale;
  result.y = f.y / scale;
  return result;
}

__host__ __device__ cuComplex operator/(cuComplex f, double scale)
{
  return make_cuComplex(f.x/scale, f.y/scale);
}

__host__ __device__ cuComplex operator/(cuComplex f, int scale)
{
  return make_cuComplex(f.x/scale, f.y/scale);
}

__host__ __device__ cuDoubleComplex operator/(cuDoubleComplex f, float scale)
{
  return make_cuDoubleComplex(f.x/scale, f.y/scale);
}

__host__ __device__ cuDoubleComplex operator/(cuDoubleComplex f, double scale)
{
  return make_cuDoubleComplex(f.x/scale, f.y/scale);
}

__host__ __device__ cuDoubleComplex operator/(cuDoubleComplex f, int scale)
{
  return make_cuDoubleComplex(f.x/scale, f.y/scale);
}

#ifndef __HIPCC__
__host__ __device__ cuComplex operator/(cuComplex f, cuComplex g) { return cuCdivf(f,g); }
__host__ __device__ cuDoubleComplex operator/(cuDoubleComplex f, cuDoubleComplex g) { return cuCdiv(f,g); }
#endif

__device__ int get_ikx(int idx) {
  if (idx < nx/2+1)
    return idx;
  else
    return idx-nx;
}

// JFP Jul 14 2024 Assumes that nx is always even and maximum absolute wavenumber is nx/2, not -nx/2, which doesn't exist
// printing out kx, seems like we actually keep nx/2 but throw away -nx/2. So this is the correct function.
__device__ int get_idx(int ikx) {
  if (ikx < 0)
    return ikx + nx;
  else
    return ikx;
}
// notes about idx and ikx
// both idx and ikx arrays have length nx, which if even, satisfies,
// ikx is the grid ordered as [-nx/2 +1, ..., -1, 0, 1, ..., nx/2]
// idx is the grid ordered as [0,1,.. nx/2, -nx/2 +1, ..., -1], FFT order


__global__ void phiSolve_krehm (cuComplex *phi, cuComplex *G0, float* kx, float* ky, float rho_i)
{
  idXYZ;
    
  if ( unmasked(idx, idy) && idz < nz ) { 
    unsigned int idxyz = get_idxyz(idx, idy, idz);
    const float kx_val = kx[compact_kx_to_fft_kx(idx, nx, nakx)];
    float kperp2 = kx_val*kx_val + ky[idy]*ky[idy];

    // Gamma_0 - 1 = -(1 - Gamma_0) without the cancellation of g0(b) - 1 at small b (bitwise as before for b >= 15)
    phi[idxyz] = G0[idxyz]*rho_i*rho_i/2.f/(-one_minus_g0(kperp2*rho_i*rho_i/2.f));
  }
}

__global__ void aparSolve_krehm (cuComplex *apar, cuComplex *G1, float* kx, float* ky, float rho_s, float d_e)
{
  idXYZ;
    
  if ( unmasked(idx, idy) && idz < nz ) { 
    unsigned int idxyz = get_idxyz(idx, idy, idz);
    const float kx_val = kx[compact_kx_to_fft_kx(idx, nx, nakx)];
    float kperp2 = kx_val*kx_val + ky[idy]*ky[idy];

    apar[idxyz] = -G1[idxyz]*rho_s*d_e/(1.f + d_e*d_e*kperp2);
  }
}

__global__ void equilibrium_current_krehm (cuComplex *G1, float* kx, float* ky, float rho_s, float d_e, cuComplex* apar_ext)
{
  idXYZ;
  
  if ( unmasked(idx, idy) && idz < nz ) { 
    unsigned int idxyz = get_idxyz(idx, idy, idz);
    const float kx_val = kx[compact_kx_to_fft_kx(idx, nx, nakx)];
    float kperp2 = kx_val*kx_val + ky[idy]*ky[idy];
    G1[idxyz] = G1[idxyz] - (1.f + d_e*d_e*kperp2)*apar_ext[idxyz]/(rho_s*d_e);
  }
}

__global__ void abs(float *f, int N)
{
  unsigned int i = get_id1();
  if (i < N) f[i] = fabsf(f[i]);
}

__global__ void add_scaled_singlemom_kernel(float* res,
					    float c1, const float* m1,
					    float c2, const float* m2)
{
  unsigned int idxyz = get_id1();
  if (idxyz < nx*ny*nz) res[idxyz] = c1*m1[idxyz] + c2*m2[idxyz];
}

__global__ void add_scaled_singlemom_kernel(cuComplex* res,
					    float c1, const cuComplex* m1,
					    float c2, const cuComplex* m2)
{
  unsigned int idxyz = get_id1();
  if (idxyz < nakx*naky*nz) res[idxyz] = c1*m1[idxyz] + c2*m2[idxyz];
}

__global__ void add_scaled_singlemom_kernel(cuComplex* res,
					    float c1, const cuComplex* m1,
					    float c2, const cuComplex* m2,
					    float c3, const cuComplex* m3)
{
  unsigned int idxyz = get_id1();
  if (idxyz < nakx*naky*nz) res[idxyz] = c1*m1[idxyz] + c2*m2[idxyz] + c3*m3[idxyz];
}

__global__ void add_scaled_singlemom_kernel(cuComplex* res,
					    cuComplex c1, const cuComplex* m1,
					    cuComplex c2, const cuComplex* m2)
{
  unsigned int idxyz = get_id1();
  if (idxyz < nakx*naky*nz) res[idxyz] = c1*m1[idxyz] + c2*m2[idxyz];
}

// The interior state element (MomentsG::G()) of this thread of a MomentsG dG_all launch, add_scaled_kernel's index
__device__ __forceinline__ bool state_element(unsigned int& ig)
{
  const unsigned int idxy = get_id1();
  const unsigned int idz  = get_id2();
  const unsigned int idlm = get_id3();
  ig = idxy + nakx*naky*(idz + nz*idlm);
  return idxy < nakx*naky && idz < nz && idlm < nl*nm;
}

// res = s.c1*m1 + s.c2*m2 (rk_arith::ax2: fma(c1, m1, c2*m2), the contraction nvcc chose for the operator form). The
// by-value kernel and the pointer form (coefficients in device memory, StepDt) share the bodies of this section.
__device__ __forceinline__ void add_scaled2(cuComplex* res, rk_arith::Scaled2 s, const cuComplex* m1,
                                            const cuComplex* m2)
{
  unsigned int ig;
  if (state_element(ig)) {
    const cuComplex a = m1[ig], b = m2[ig];
    res[ig] = make_cuComplex(rk_arith::ax2(s, a.x, b.x), rk_arith::ax2(s, a.y, b.y));
  }
}

__global__ void add_scaled_kernel(cuComplex* res,
				  float c1, const cuComplex* m1,
				  float c2, const cuComplex* m2)
{
  add_scaled2(res, rk_arith::Scaled2{c1, c2}, m1, m2);
}

__global__ void add_scaled_kernel(cuComplex* res, const rk_arith::Scaled2* c, const cuComplex* m1, const cuComplex* m2)
{
  add_scaled2(res, *c, m1, m2);
}

// res = s.c1*m1 + s.c2*m2 + c3*m3 (rk_arith::ax3)
__device__ __forceinline__ void add_scaled3(cuComplex* res, rk_arith::Scaled2 s, float c3, const cuComplex* m1,
                                            const cuComplex* m2, const cuComplex* m3)
{
  unsigned int ig;
  if (state_element(ig)) {
    const cuComplex a = m1[ig], b = m2[ig], c = m3[ig];
    res[ig] = make_cuComplex(rk_arith::ax3(s, a.x, b.x, c3, c.x), rk_arith::ax3(s, a.y, b.y, c3, c.y));
  }
}

__global__ void add_scaled_kernel(cuComplex* res,
				  float c1, const cuComplex* m1,
				  float c2, const cuComplex* m2,
				  float c3, const cuComplex* m3)
{
  add_scaled3(res, rk_arith::Scaled2{c1, c2}, c3, m1, m2, m3);
}

__global__ void add_scaled_kernel(cuComplex* res, const rk_arith::Scaled3* c, const cuComplex* m1, const cuComplex* m2,
                                  const cuComplex* m3)
{
  const rk_arith::Scaled3 v = *c;
  add_scaled3(res, rk_arith::Scaled2{v.c1, v.c2}, v.c3, m1, m2, m3);
}

// ---- RK stage ends (device_funcs.h; the recipes are rk_stage_arith.h's)

// The stage state X of a stage end: with COPY the base's copy add.c1*G + add.c2*(+0) of gv (the G element), otherwise
// gnew's element ig, read before the kernel overwrites it
template <bool COPY>
__device__ __forceinline__ cuComplex stage_x(const cuComplex* gnew, unsigned int ig, cuComplex gv,
                                             rk_arith::Scaled2 add)
{
  return COPY ? make_cuComplex(rk_arith::copy_through_zero(add, gv.x), rk_arith::copy_through_zero(add, gv.y))
              : gnew[ig];
}

template <bool COPY>
__device__ __forceinline__ void stage_rebuild(cuComplex* gnew, const cuComplex* g, const cuComplex* l, cuComplex* r,
                                              rk_arith::Scaled2 add, rk_arith::Scaled2 rebuild)
{
  unsigned int ig;
  if (state_element(ig)) {
    const cuComplex gv = g[ig], lv = l[ig];
    const cuComplex x = stage_x<COPY>(gnew, ig, gv, add);
    const rk_arith::StageRebuild re = rk_arith::stage_rebuild(add, x.x, lv.x, rebuild, gv.x);
    const rk_arith::StageRebuild im = rk_arith::stage_rebuild(add, x.y, lv.y, rebuild, gv.y);
    gnew[ig] = make_cuComplex(re.q, im.q);
    r[ig] = make_cuComplex(re.r, im.r);
  }
}

template <bool COPY>
__global__ void stage_rebuild_kernel(cuComplex* gnew, const cuComplex* g, const cuComplex* l, cuComplex* r,
                                     rk_arith::Scaled2 add, rk_arith::Scaled2 rebuild)
{
  stage_rebuild<COPY>(gnew, g, l, r, add, rebuild);
}
template __global__ void stage_rebuild_kernel<false>(cuComplex*, const cuComplex*, const cuComplex*, cuComplex*,
                                                     rk_arith::Scaled2, rk_arith::Scaled2);
template __global__ void stage_rebuild_kernel<true>(cuComplex*, const cuComplex*, const cuComplex*, cuComplex*,
                                                    rk_arith::Scaled2, rk_arith::Scaled2);

template <bool COPY>
__global__ void stage_rebuild_kernel(cuComplex* gnew, const cuComplex* g, const cuComplex* l, cuComplex* r,
                                     const rk_arith::Scaled2* add, const rk_arith::Scaled2* rebuild)
{
  stage_rebuild<COPY>(gnew, g, l, r, *add, *rebuild);
}
template __global__ void stage_rebuild_kernel<false>(cuComplex*, const cuComplex*, const cuComplex*, cuComplex*,
                                                     const rk_arith::Scaled2*, const rk_arith::Scaled2*);
template __global__ void stage_rebuild_kernel<true>(cuComplex*, const cuComplex*, const cuComplex*, cuComplex*,
                                                    const rk_arith::Scaled2*, const rk_arith::Scaled2*);

template <bool COPY>
__device__ __forceinline__ void stage_rebuild_acc(cuComplex* gnew, const cuComplex* g, const cuComplex* l,
                                                  cuComplex* a, rk_arith::Scaled2 add, rk_arith::Scaled2 rebuild,
                                                  rk_arith::Scaled2 acc)
{
  unsigned int ig;
  if (state_element(ig)) {
    const cuComplex gv = g[ig], lv = l[ig], av = a[ig];
    const cuComplex x = stage_x<COPY>(gnew, ig, gv, add);
    const rk_arith::StageRebuild re = rk_arith::stage_rebuild_acc(add, x.x, lv.x, rebuild, gv.x, acc, av.x);
    const rk_arith::StageRebuild im = rk_arith::stage_rebuild_acc(add, x.y, lv.y, rebuild, gv.y, acc, av.y);
    gnew[ig] = make_cuComplex(re.q, im.q);
    a[ig] = make_cuComplex(re.r, im.r);
  }
}

template <bool COPY>
__global__ void stage_rebuild_acc_kernel(cuComplex* gnew, const cuComplex* g, const cuComplex* l, cuComplex* a,
                                         rk_arith::Scaled2 add, rk_arith::Scaled2 rebuild, rk_arith::Scaled2 acc)
{
  stage_rebuild_acc<COPY>(gnew, g, l, a, add, rebuild, acc);
}
template __global__ void stage_rebuild_acc_kernel<false>(cuComplex*, const cuComplex*, const cuComplex*, cuComplex*,
                                                         rk_arith::Scaled2, rk_arith::Scaled2, rk_arith::Scaled2);
template __global__ void stage_rebuild_acc_kernel<true>(cuComplex*, const cuComplex*, const cuComplex*, cuComplex*,
                                                        rk_arith::Scaled2, rk_arith::Scaled2, rk_arith::Scaled2);

template <bool COPY>
__global__ void stage_rebuild_acc_kernel(cuComplex* gnew, const cuComplex* g, const cuComplex* l, cuComplex* a,
                                         const rk_arith::Scaled2* add, const rk_arith::Scaled2* rebuild,
                                         const rk_arith::Scaled2* acc)
{
  stage_rebuild_acc<COPY>(gnew, g, l, a, *add, *rebuild, *acc);
}
template __global__ void stage_rebuild_acc_kernel<false>(cuComplex*, const cuComplex*, const cuComplex*, cuComplex*,
                                                         const rk_arith::Scaled2*, const rk_arith::Scaled2*,
                                                         const rk_arith::Scaled2*);
template __global__ void stage_rebuild_acc_kernel<true>(cuComplex*, const cuComplex*, const cuComplex*, cuComplex*,
                                                        const rk_arith::Scaled2*, const rk_arith::Scaled2*,
                                                        const rk_arith::Scaled2*);

__device__ __forceinline__ void stage_final(cuComplex* out, const cuComplex* x, const cuComplex* l, const cuComplex* d,
                                            rk_arith::Scaled2 add, rk_arith::Scaled2 fin)
{
  unsigned int ig;
  if (state_element(ig)) {
    const cuComplex xv = x[ig], lv = l[ig], dv = d[ig];
    out[ig] = make_cuComplex(rk_arith::stage_final(add, xv.x, lv.x, fin, dv.x),
                             rk_arith::stage_final(add, xv.y, lv.y, fin, dv.y));
  }
}

__global__ void stage_final_kernel(cuComplex* out, const cuComplex* x, const cuComplex* l, const cuComplex* d,
                                   rk_arith::Scaled2 add, rk_arith::Scaled2 fin)
{
  stage_final(out, x, l, d, add, fin);
}

__global__ void stage_final_kernel(cuComplex* out, const cuComplex* x, const cuComplex* l, const cuComplex* d,
                                   const rk_arith::Scaled2* add, const rk_arith::Scaled2* fin)
{
  stage_final(out, x, l, d, *add, *fin);
}

__global__ void final_through_zero_kernel(cuComplex* g, const cuComplex* grhs, const cuComplex* l,
                                          rk_arith::Scaled2 sum, float c3, rk_arith::Scaled2 add)
{
  unsigned int ig;
  if (state_element(ig)) {
    const cuComplex gv = g[ig], hv = grhs[ig], lv = l[ig];
    g[ig] = make_cuComplex(rk_arith::final_through_zero(sum, gv.x, hv.x, c3, add, lv.x),
                           rk_arith::final_through_zero(sum, gv.y, hv.y, c3, add, lv.y));
  }
}

__global__ void add_scaled_kernel(cuComplex* res, 
				  float c1, const cuComplex* m1,
				  float c2, const cuComplex* m2,
				  float c3, const cuComplex* m3,
				  float c4, const cuComplex* m4)
{
  unsigned int idxy = get_id1(); 
  unsigned int idz  = get_id2();
  unsigned int idlm = get_id3(); 
  if (idxy < nakx*naky && idz < nz && idlm < nl*nm) {
    
    unsigned int ig = idxy + nakx*naky*(idz + nz*idlm);
    
    res[ig] = c1 * m1[ig] + c2 * m2[ig] + c3 * m3[ig] + c4 * m4[ig];
  }
}

__global__ void add_scaled_kernel(cuComplex* res, 
				  float c1, const cuComplex* m1,
				  float c2, const cuComplex* m2,
				  float c3, const cuComplex* m3,
				  float c4, const cuComplex* m4,
				  float c5, const cuComplex* m5)
{
  unsigned int idxy = get_id1(); 
  unsigned int idz  = get_id2();
  unsigned int idlm = get_id3(); 
  if (idxy < nakx*naky && idz < nz && idlm < nl*nm) {
    
    unsigned int ig = idxy + nakx*naky*(idz + nz*idlm);
	
    res[ig] = c1 * m1[ig] + c2 * m2[ig] + c3 * m3[ig] + c4 * m4[ig] + c5 * m5[ig];
  }
}

__global__ void setval(float* f, float val, int N)
{
  unsigned int n = get_id1();
  if (n<N) f[n] = val;
}

__global__ void setval(double* f, double val, int N)
{
  unsigned int n = get_id1();
  if (n<N) f[n] = val;
}

__global__ void setval(cuComplex* f, cuComplex val, int N)
{
  unsigned int n = get_id1();
  if (n<N) f[n] = val;
}

__global__ void scale_kernel(cuComplex* res, float scalar)
{
  unsigned int idxy = get_id1(); 
  unsigned int idz  = get_id2();
  unsigned int idlm = get_id3(); 
  if (idxy < nakx*naky && idz < nz && idlm < nl*nm) {
    unsigned int ig = idxy + nakx*naky*(idz + nz*idlm);
    
    res[ig] = scalar*res[ig];
  }
}

__global__ void scale_kernel(cuComplex* res, const cuComplex scalar)
{
  unsigned int idxy = get_id1(); 
  unsigned int idz  = get_id2();
  unsigned int idlm = get_id3(); 
  if (idxy < nakx*naky && idz < nz && idlm < nl*nm) {
    unsigned int ig = idxy + nakx*naky*(idz + nz*idlm);
    
    res[ig] = scalar*res[ig];
  }
}

__global__ void scale_singlemom_kernel(cuComplex* res, cuComplex* mom, cuComplex scalar)
{
  unsigned int idxyz = get_id1();
  if (idxyz < nakx*naky*nz) res[idxyz] = scalar*mom[idxyz];
}

__global__ void scale_singlemom_kernel(cuComplex* res, cuComplex* mom, float scalar)
{
  unsigned int idxyz = get_id1();
  if (idxyz < nakx*naky*nz) res[idxyz] = scalar*mom[idxyz];
}

__global__ void reality_kernel(cuComplex* g, int N) 
{
  unsigned int idx = get_id1();
  unsigned int idz = get_id2();
  unsigned int idlms = get_id3();
  
  if (idx <= static_cast<unsigned int>(nakx / 2) && idz < nz && idlms < N) {

    unsigned int ig  = naky*(   idx + nakx*(idz + nz*idlms));
    unsigned int ig2 = naky*((nakx - idx) + nakx*(idz + nz*idlms));

    if (idx==0) {
      g[ig].x = 0.f;
      g[ig].y = 0.f;
    } else {
      g[ig2].x =  g[ig].x;
      g[ig2].y = -g[ig].y;
    }
  }
}

__device__ bool unmasked(int idx, int idy) {
  return idx >= 0 && idx < nakx && idy >= 0 && idy < naky && !(idx == 0 && idy == 0);
}

__device__ bool masked(int idx, int idy) {
  return idx >= 0 && idx < nakx && idy >= 0 && idy < naky && (idx == 0 && idy == 0);
}

__global__ void maskG(cuComplex* g)
{
  unsigned int idxy = get_id1();
  unsigned int idz  = get_id2();
  unsigned int idlm = get_id3();

  if (idxy < nakx*naky) {
    unsigned int idy = idxy % naky;
    unsigned int idx = idxy / naky;
    if (masked(idx, idy) && idz < nz && idlm < nl*nm) {
      unsigned int globalIdx = idxy + naky*nakx*(idz + nz*idlm);
      g[globalIdx] = make_cuComplex(0.f, 0.f);
    }  
  }  
}

// Sets *flag when a real or imaginary part of f[0, n) is NaN or Inf. Tests the exponent bits, so no fast-math
// setting can fold the check away.
__global__ void flag_nonfinite(const cuComplex* __restrict__ f, size_t n, unsigned int* flag)
{
  for (size_t i = blockIdx.x * (size_t) blockDim.x + threadIdx.x; i < n; i += (size_t) blockDim.x * gridDim.x) {
    const unsigned int re = __float_as_uint(f[i].x), im = __float_as_uint(f[i].y);
    if ((re & 0x7f800000u) == 0x7f800000u || (im & 0x7f800000u) == 0x7f800000u) atomicOr(flag, 1u);
  }
}

__global__ void calc_bgrad(float* bgrad, const float* bgrad_temp, const float* bmag, float scale)
{
  unsigned int idz = get_id1();
  if (idz < nz) bgrad[idz] = ( bgrad_temp[idz] / bmag[idz] ) * scale;
}

__global__ void init_ftwist(float* ftwist, const float* gds21, const float* gds22, float shat)
{
  unsigned int idz = get_id1();
  if (idz < nz) {
    ftwist[idz] = shat * gds21[idz] / gds22[idz]; //this can be changed depending on how you want to account for twist
  }
}
// m0(ky, z): the kx-slot label of NTFT point (ky, z), the nearest slot to the twist, -round(x0 ky f(z + delta dz)) with
// f = ftwist = shat*gds21/gds22 interpolated towards the next point along the tube. Past the last grid point the next
// point is the tube's right end, f_right_end = shat*gds21/gds22 there; Ball 2020 (B.10) continued f with the global
// shear, f[0] - 2*pi*zp*kxfac*shat, which equals the right end only for up-down symmetric tubes with kxfac = 1. The
// last term makes m0 = 0 at mid-tube. The linkage itself holds for any integer labels (chains shift by jtwist*ky at
// the tube ends); the nearest slot keeps |deltaKx| <= dkx/2 up to the delta offset.
__global__ void init_m0(int* m0, const float x0, const float* ky, const float* ftwist, const float f_right_end)
{
  unsigned int idy = get_id1();
  unsigned int idz = get_id2();
  float delta = 0.01313; //arbitrary constant to make sure it never has to round(0.5)
  if (idy < nyc && idz < nz) {
    unsigned int idyz = idy + nyc*idz;
    double f_next = idz + 1 < nz ? (double) ftwist[idz+1] : (double) f_right_end;
    m0[idyz] = -round(x0 * ky[idy] * ( (1 - delta) * (double) ftwist[idz] + delta * f_next )) + round(x0 * ky[idy] * ( (1 - delta) * ftwist[(nz/2)] + delta * ftwist[nz/2+1]));
  }
}
__global__ void init_deltaKx(float* deltaKx, const int* m0, const float x0, const float* ky, const float* ftwist)
{
  unsigned int idy = get_id1();
  unsigned int idz = get_id2();
  if (idy < nyc && idz < nz) {
    unsigned int idyz = idy + nyc*idz;
    deltaKx[idyz] = ky[idy] * ftwist[idz] + m0[idyz] / x0;
  }
}
// k_perp^2 / B^2 of mode (ky, kx) from the field-line metric: (ky^2 gds2 + 2 ky kx gds21 + kx^2 gds22) / B^2.
// kx is the radial wavenumber in the theta_0 convention, i.e. already divided by shat when shat != 0.
static __device__ __forceinline__ float kperp2_metric(const float ky, const float kx, const float gds2,
                                                      const float gds21, const float gds22, const float bmagInv)
{
  return ( ky * ( ky * gds2 + 2.f * kx * gds21 ) + kx * kx * gds22 ) * ( bmagInv * bmagInv );
}

// Non-twisting flux tube: k_perp^2 / B^2 with the twist ftwist taken out of the y-part and kx = kx + deltaKx.
static __device__ __forceinline__ float kperp2_metric_ntft(const float ky, const float kx, const float ftwist,
                                                           const float shatInv, const float gds2, const float gds21,
                                                           const float gds22, const float bmagInv)
{
  const float shatInv2 = shatInv * shatInv;
  return ( ky * ky * ( gds2 - 2.f * ftwist * gds21 * shatInv + ftwist * ftwist * gds22 * shatInv2 )
           + kx * kx * gds22 * shatInv2 ) * ( bmagInv * bmagInv );
}

__global__ void init_kperp2_ntft(float* kperp2, const float* kx, const float* ky, const float* gds2, const float* gds21, const float* gds22, const float* ftwist, const float* bmagInv, float shat, const float* deltaKx)
{
  unsigned int idy = get_id1();
  unsigned int idx = get_id2();
  unsigned int idz = get_id3();
  float shatInv = __frcp_rn(shat);
  if (unmasked(idx,idy) && idz<nz) {
    unsigned int idxyz = get_idxyz(idx, idy, idz);
    unsigned int idyz = idy + nyc*idz;
    const float kx_val = kx[compact_kx_to_fft_kx(idx, nx, nakx)];
    kperp2[idxyz] = kperp2_metric_ntft(ky[idy], kx_val + deltaKx[idyz], ftwist[idz], shatInv,
                                       gds2[idz], gds21[idz], gds22[idz], bmagInv[idz]);
  }
}
__global__ void init_omegad_ntft(float* omegad, float* cv_d, float* gb_d, const float* kx, const float* ky, const float* cv, const float* gb, const float* cv0, const float* gb0, float shat, const int* m0, const float x0)
{
  unsigned int idy = get_id1();
  unsigned int idx = get_id2();
  unsigned int idz = get_id3();

  float shatInv = __frcp_rn(shat);
  if (unmasked(idx, idy) && idz < nz) {
    unsigned int idxyz = get_idxyz(idx, idy, idz);
    unsigned int idyz = idy + nyc*idz;
    const float kx_val = kx[compact_kx_to_fft_kx(idx, nx, nakx)];
    cv_d[idxyz] = ky[idy] * cv[idz] + shatInv * (kx_val + m0[idyz] / x0) * cv0[idz] ;     
    gb_d[idxyz] = ky[idy] * gb[idz] + shatInv * (kx_val + m0[idyz] / x0) * gb0[idz] ;
    omegad[idxyz] = cv_d[idxyz] + gb_d[idxyz];
  }
}

__global__ void init_iKx(cuComplex* iKx, const float* kx, const float* deltaKx)
{
  unsigned int idy = get_id1();
  unsigned int idx = get_id2();
  unsigned int idz = get_id3();

  if (idx < nx && idy < nyc && idz<nz) {
    unsigned int idxyz = idy + nyc * (idx + nx * idz);
    unsigned int idyz = idy + nyc * idz;

    iKx[idxyz] = make_cuComplex(0., kx[idx] + deltaKx[idyz]);
  }
}

__global__ void init_phasefac_ntft(cuComplex* phasefac, const float* x, const float* deltaKx, bool sign)
{
  unsigned int idy = get_id1();
  unsigned int idx = get_id2();
  unsigned int idz = get_id3();

  if (idx < nx && idy < nyc && idz<nz) {
    unsigned int idxyz = idy + nyc * (idx + nx * idz);
    unsigned int idyz = idy + nyc * idz;
    if (sign) {
      float exp = x[idx] * deltaKx[idyz];
      sincosf(exp, &phasefac[idxyz].y, &phasefac[idxyz].x);
    } else {
      float exp = -x[idx] * deltaKx[idyz];
      sincosf(exp, &phasefac[idxyz].y, &phasefac[idxyz].x);
    }
  }
}

// note: kperp2 = kperp**2 / B**2   (because it is kperp**2 rho**2)
__global__ void init_kperp2(float* kperp2,
			    const float* kx,
			    const float* ky,
			    const float* gds2,
			    const float* gds21,
			    const float* gds22,
			    const float* bmagInv,
			    const float  shat) 
{
  idXYZ;
  
  if (unmasked(idx, idy) && idz < nz) { 
    unsigned int idxyz = get_idxyz(idx, idy, idz);
    const float kx_val = kx[compact_kx_to_fft_kx(idx, nx, nakx)];

    if (shat == 0.0f) {
      kperp2[idxyz] = kperp2_metric(ky[idy], kx_val, gds2[idz], gds21[idz], gds22[idz], bmagInv[idz]);
    } else {	      
      float shatInv = __frcp_rn(shat);

      kperp2[idxyz] = kperp2_metric(ky[idy], kx_val * shatInv, gds2[idz], gds21[idz], gds22[idz], bmagInv[idz]);
    }
  }
}

__global__ void init_omegad(float* omegad,
			    float* cv_d,
			    float* gb_d,
			    const float* kx,
			    const float* ky,
			    const float* cv,
			    const float* gb,
			    const float* cv0,
			    const float* gb0,
			    const float  shat) 
{
  idXYZ;
  
  // cv/gb is the y-directed part of the curvature / grad-B drift
  // cv0/gb0 is the part proportional to the theta_0, aka the x-directed component

  if ( unmasked(idx, idy) && idz < nz) {
    unsigned int idxyz = get_idxyz(idx, idy, idz);
    const float kx_val = kx[compact_kx_to_fft_kx(idx, nx, nakx)];

    if (shat == 0.0f) {

      cv_d[idxyz] = ky[idy] * cv[idz] + kx_val * cv0[idz] ;     
      gb_d[idxyz] = ky[idy] * gb[idz] + kx_val * gb0[idz] ;
      omegad[idxyz] = cv_d[idxyz] + gb_d[idxyz];
    } else {
      float shatInv = __frcp_rn(shat);
      cv_d[idxyz] = ky[idy] * cv[idz] + kx_val * shatInv * cv0[idz] ;     
      gb_d[idxyz] = ky[idy] * gb[idz] + kx_val * shatInv * gb0[idz] ;
      omegad[idxyz] = cv_d[idxyz] + gb_d[idxyz];
    }
  }
}

# define H_(XYZ, L, M, S) (g[(int) (XYZ) + nakx*naky*nz*((L) + nl*((M) + nm*(S)))] + Jflr(L,b_s)*phi_)
# define G_(XYZ, L, M, S)  g[(int) (XYZ) + nakx*naky*nz*((L) + nl*((M) + nm*(S)))]
// H = G, except for m = 0
// C = C(H) but H and G are the same function for all m!=0. Our main array defines g so the correction to produce
// H is only appropriate for m=0. In other words, the usage here is basically handling the delta_{m0} terms
// in a clumsy way
__global__ void growthRates(const cuComplex *phi, const cuComplex *phiOld, const float inv_dt, cuComplex *omega)
{
  unsigned int idxy = get_id1();
  cuComplex i_dt = make_cuComplex(0.f, inv_dt);
  unsigned int J = nakx*naky;

  if (idxy < J) {
    int IG;
    if (nz > 1) IG = ((int) nz/2) + 1;
    else IG = 0;
    int id = idxy + J*IG;
    
    int idy = idxy % naky;
    int idx = idxy / naky;
    
    if (unmasked(idx, idy)) {
      if (abs(phi[id].x)!=0 && abs(phi[id].y)!=0) {
	cuComplex ratio = phi[id] / phiOld[id];
	
	cuComplex logr;
	logr.x = (float) log(cuCabsf(ratio));
	logr.y = (float) atan2(ratio.y,ratio.x);
	omega[idxy] = logr*i_dt;
      } else {
	omega[idxy].x = 0.f;
	omega[idxy].y = 0.f;
      }
    } else {
      omega[idxy].x = 0.f;
      omega[idxy].y = 0.f;
    }
  }
}

__global__ void __launch_bounds__(256) J0fToGrid(cuComplex* J0f,
			  const cuComplex* f,
			  const float* kperp2,
			  const float* muB,
			  const float rho2_s,
			  const float fac)
{
  unsigned int idxyz = get_id1();
  unsigned int idy = idxyz % naky;
  unsigned int idx = (idxyz / naky) % nakx;
  unsigned int idj = get_id2();
  if (unmasked(idx, idy) && idxyz < nakx*naky*nz && idj < nj) {
    const size_t ig = idxyz + static_cast<size_t>(nakx)*naky*nz*idj;
    J0f[ig] = j0f(sqrtf(2.f * muB[idj] * kperp2[idxyz]*rho2_s)) * f[idxyz] * fac;
  }
}

__global__ void __launch_bounds__(256) J0phiAndBparToGrid(cuComplex* J0phiB,
				   const cuComplex* phi,
				   const cuComplex* bpar,
				   const float* kperp2,
				   const float* muB,
				   const float rho2_s,
				   const float tz,
				   const float fphi,
				   const float fbpar)
{
  unsigned int idxyz = get_id1();
  unsigned int idy = idxyz % naky;
  unsigned int idx = (idxyz / naky) % nakx;
  unsigned int idj = get_id2();
  if (unmasked(idx, idy) && idxyz < nakx*naky*nz && idj < nj) {
    const size_t ig = idxyz + static_cast<size_t>(nakx)*naky*nz*idj;
    float alpha = sqrtf(2.f * muB[idj] * kperp2[idxyz]*rho2_s);
    float j1_over_alpha = alpha < 1e-8f ? 0.5f : j1f(alpha)/alpha;
    J0phiB[ig] = j0f(alpha) * phi[idxyz] * fphi + tz*2.f*muB[idj]*j1_over_alpha * bpar[idxyz] * fbpar;
  }
}

// NTFT radial derivative in spectral space: res = iKx * f into padded FFT slabs from nslabs consecutive compact
// (ky, kx, z) slabs of f, with iKx = i*(kx + deltaKx(ky, z)) (+ the ExB shift) and 0 outside active modes;
// no normalisation (the 2-D C2R that follows is unnormalised, as for dxC2R).
__global__ void iKx_mult_ntft(cuComplex* res, const cuComplex* f, const cuComplex* iKx, int nslabs)
{
  unsigned int idxyz = get_id1();
  if (idxyz < static_cast<unsigned int>(nx * nyc * nz)) {
    const int idy = idxyz % nyc;
    const int idx = (idxyz / nyc) % nx;
    const int idz = idxyz / (nyc * nx);
    const bool active = fft_mode_is_active(idx, idy, nx, ny);
    const int iakx = active ? fft_kx_to_compact_kx(idx, nx, nakx) : 0;
    const cuComplex ikx = active ? iKx[idxyz] : make_cuComplex(0.f, 0.f);
    for (unsigned int islab = blockIdx.y; islab < static_cast<unsigned int>(nslabs); islab += gridDim.y) {
      const size_t pad_ig = idxyz + static_cast<size_t>(nx)*nyc*nz*islab;
      if (active) {
        const size_t compact_ig = compact_idx(idy, iakx, idz + static_cast<size_t>(nz)*islab, naky, nakx);
        res[pad_ig] = ikx * f[compact_ig];
      } else {
        res[pad_ig] = make_cuComplex(0.f, 0.f);
      }
    }
  }
}

// The iKx*toGrid kernels below multiply y-Fourier data by a phase factor per (x, ky[, z]) and, when normalise is set,
// by 1/ny, the normalisation of the unnormalised y R2C/C2R pair in GradPerp::phase_mult, their only user. phase_mult
// applies one or two phase factors between one R2C and one C2R, so it sets normalise on the first kernel only. They
// are not derivatives.
// When project is set (phase_mult sets it on the last kernel) the store also zeroes the imaginary part at ky = 0 and,
// for even ny, ky = ny/2: the y C2R needs a Hermitian half-spectrum, and the phase factors make the ky = ny/2 entry
// complex. cuFFT's C2R for ny 128 and 256 from 4096 rows (ny 1024 from 2048) leaks that imaginary part into ky = 0
// (FS-50); the other plans tested drop it, and the projection gives every plan the dropping result.
__device__ inline cuComplex y_pair_out(cuComplex p, bool normalise, bool project, unsigned int idy)
{
  cuComplex q = normalise ? p / ny : p;
  if (project && (idy == 0 || (ny % 2 == 0 && idy == nyc - 1))) q.y = 0.f;
  return q;
}

__global__ void iKxJ0ftoGrid(cuComplex * iKxf, const cuComplex* f, const cuComplex* iKx, bool exb_flag, bool normalise,
                             bool project)
{
  unsigned int idxyz = get_id1();
  unsigned int idj = get_id2();
  if (idxyz < nx*nyc*nz && idj < nj) {
    unsigned int idxy = idxyz % (nx * nyc);
    const size_t ig = idxyz + static_cast<size_t>(nx)*nyc*nz*idj;
    if (exb_flag) {
      iKxf[ig] = y_pair_out(f[ig] * iKx[idxy], normalise, project, idxyz % nyc);
    }
    else {
      iKxf[ig] = y_pair_out(f[ig] * iKx[idxyz], normalise, project, idxyz % nyc);
    }
  }
}

__global__ void iKxgtoGrid(cuComplex * iKxg, const cuComplex* g, const cuComplex* iKx, bool exb_flag, bool normalise,
                           bool project)
{
  unsigned int idxyz = get_id1();
  unsigned int idl = get_id2();
  unsigned int idm = get_id3();

  if (idxyz < nx*nyc*nz && idl < nl && idm < nm) {
    unsigned int idxy = idxyz % (nx * nyc);
    const size_t ig = idxyz + static_cast<size_t>(nx)*nyc*nz*(idl + static_cast<size_t>(nl)*idm);
    if (exb_flag) {
      iKxg[ig] = y_pair_out(g[ig] * iKx[idxy], normalise, project, idxyz % nyc);
    }
    else {
      iKxg[ig] = y_pair_out(g[ig] * iKx[idxyz], normalise, project, idxyz % nyc);
    }
  }
}

__global__ void iKxgsingletoGrid(cuComplex * iKxg_single, const cuComplex* g_single, const cuComplex* iKx,
                                 bool exb_flag, bool normalise, bool project)
{
  unsigned int idxyz = get_id1();
  unsigned int idl = get_id2();

  if (idxyz < nx*nyc*nz && idl < nl) {
    unsigned int idxy = idxyz % (nx * nyc);
    const size_t ig = idxyz + static_cast<size_t>(nx)*nyc*nz*idl;
    if (exb_flag) {
      iKxg_single[ig] = y_pair_out(g_single[ig] * iKx[idxy], normalise, project, idxyz % nyc);
    }
    else {
      iKxg_single[ig] = y_pair_out(g_single[ig] * iKx[idxyz], normalise, project, idxyz % nyc);
    }
  }
}

__global__ void iKxphitoGrid(cuComplex * iKxphi, const cuComplex* phi, const cuComplex* iKx,
                             bool exb_flag, bool normalise, bool project)
{
  unsigned int idxyz = get_id1();

  if (idxyz < nx*nyc*nz) {
    unsigned int idxy = idxyz % (nx * nyc);
    if (exb_flag) {
      iKxphi[idxyz] = y_pair_out(phi[idxyz] * iKx[idxy], normalise, project, idxyz % nyc);
    }
    else {
     iKxphi[idxyz] = y_pair_out(phi[idxyz] * iKx[idxyz], normalise, project, idxyz % nyc);
    }
  }
}

__global__ void castDoubleToFloat (const cuDoubleComplex *array_d, cuComplex *array_f, int size) {
  for (unsigned int i = 0; i < size; i++) array_f[i] = cuComplexDoubleToFloat(array_d[i]);
}

__global__ void grad_perp_pad_c2r(cuComplex* __restrict__ tmp, const cuComplex* __restrict__ f, int batchsize)
{
  const unsigned int idy = get_id1();
  const unsigned int idx = get_id2();
  if (idx >= static_cast<unsigned int>(nx) || idy >= static_cast<unsigned int>(nyc)) return;

  const bool active = fft_mode_is_active(static_cast<int>(idx), static_cast<int>(idy), nx, ny);
  const int iakx = active ? fft_kx_to_compact_kx(static_cast<int>(idx), nx, nakx) : 0;
  for (unsigned int idz = get_id3(); idz < static_cast<unsigned int>(batchsize); idz += gridDim.z * blockDim.z) {
    const size_t pad_idxyz = idy + static_cast<size_t>(nyc)*(idx + static_cast<size_t>(nx)*idz);
    if (active) {
      const size_t compact_idxyz = compact_idx(idy, iakx, idz, naky, nakx);
      tmp[pad_idxyz] = f[compact_idxyz];
    } else {
      tmp[pad_idxyz] = make_cuComplex(0.f, 0.f);
    }
  }
}

__global__ void grad_perp_pack_r2c(cuComplex* __restrict__ res, const cuComplex* __restrict__ tmp, int batchsize, R2CStore store)
{
  const unsigned int idy  = get_id1();
  const unsigned int iakx = get_id2();
  if (iakx >= static_cast<unsigned int>(nakx) || idy >= static_cast<unsigned int>(naky)) return;

  const int idx = compact_kx_to_fft_kx(static_cast<int>(iakx), nx, nakx);
  for (unsigned int idz = get_id3(); idz < static_cast<unsigned int>(batchsize); idz += gridDim.z * blockDim.z) {
    const size_t pad_idxyz = idy + static_cast<size_t>(nyc)*(idx + static_cast<size_t>(nx)*idz);
    const size_t compact_idxyz = compact_idx(idy, iakx, idz, naky, nakx);
    const cuComplex val = tmp[pad_idxyz];
    if (store == R2CStore::assign) {
      res[compact_idxyz] = val;
    } else {
      const cuComplex base = store == R2CStore::accumulate ? res[compact_idxyz] : make_cuComplex(0.f, 0.f);
      res[compact_idxyz] = base + val;
    }
  }
}

__global__ void iky_kernel(cuComplex *res, const cuComplex *f, const float *ky, const int batchsize)
{
  const unsigned int idy = get_id1();
  const unsigned int idx = get_id2();
  if (idx >= static_cast<unsigned int>(nx) || idy >= static_cast<unsigned int>(nyc)) return;

  const bool active = fft_mode_is_active(static_cast<int>(idx), static_cast<int>(idy), nx, ny);
  const int iakx = active ? fft_kx_to_compact_kx(static_cast<int>(idx), nx, nakx) : 0;
  const cuComplex Iky = active ? make_cuComplex(0.f, ky[idy]) : make_cuComplex(0.f, 0.f);
  for (unsigned int idz = get_id3(); idz < static_cast<unsigned int>(batchsize); idz += gridDim.z * blockDim.z) {
    const size_t pad_idxyz = idy + static_cast<size_t>(nyc)*(idx + static_cast<size_t>(nx)*idz);
    if (active) {
      const size_t compact_idxyz = compact_idx(idy, iakx, idz, naky, nakx);
      res[pad_idxyz] = Iky * f[compact_idxyz];
    } else {
      res[pad_idxyz] = make_cuComplex(0.f, 0.f);
    }
  }
}

__global__ void ikx_kernel(cuComplex *res, const cuComplex *f, const float *kx, const int batchsize)
{
  const unsigned int idy = get_id1();
  const unsigned int idx = get_id2();
  if (idx >= static_cast<unsigned int>(nx) || idy >= static_cast<unsigned int>(nyc)) return;

  const bool active = fft_mode_is_active(static_cast<int>(idx), static_cast<int>(idy), nx, ny);
  const int iakx = active ? fft_kx_to_compact_kx(static_cast<int>(idx), nx, nakx) : 0;
  const cuComplex Ikx = active ? make_cuComplex(0.f, kx[idx]) : make_cuComplex(0.f, 0.f);
  for (unsigned int idz = get_id3(); idz < static_cast<unsigned int>(batchsize); idz += gridDim.z * blockDim.z) {
    const size_t pad_idxyz = idy + static_cast<size_t>(nyc)*(idx + static_cast<size_t>(nx)*idz);
    if (active) {
      const size_t compact_idxyz = compact_idx(idy, iakx, idz, naky, nakx);
      res[pad_idxyz] = Ikx * f[compact_idxyz];
    } else {
      res[pad_idxyz] = make_cuComplex(0.f, 0.f);
    }
  }
}

// One thread per (batch b, kx pair {i, (nx - i) % nx}), i = 0 .. nx/2: the threads of one half-spectrum touch
// disjoint entries
__global__ void ky0_hermitian_project(cuComplex* f, size_t batch)
{
  const unsigned int npair = nx/2 + 1;
  const size_t id = blockIdx.x*static_cast<size_t>(blockDim.x) + threadIdx.x;
  if (id < batch*npair) {
    const size_t b = id / npair;
    const unsigned int i = static_cast<unsigned int>(id % npair);
    const unsigned int j = (nx - i) % nx;
    cuComplex* fi = f + (b*nx + i)*nyc;
    cuComplex* fj = f + (b*nx + j)*nyc;
    const cuComplex h = make_cuComplex(0.5f*(fi->x + fj->x), 0.5f*(fi->y - fj->y));
    *fi = h;
    *fj = make_cuComplex(h.x, -h.y);
  }
}

__global__ void ikxstar_kernel(cuComplex *res, const cuComplex *f, const double *kxstar, const int batchsize)
{
  const unsigned int idy = get_id1();
  const unsigned int idx = get_id2();
  if (idx >= static_cast<unsigned int>(nx) || idy >= static_cast<unsigned int>(nyc)) return;

  const bool active = fft_mode_is_active(static_cast<int>(idx), static_cast<int>(idy), nx, ny);
  const int iakx = active ? fft_kx_to_compact_kx(static_cast<int>(idx), nx, nakx) : 0;
  const cuComplex Ikxstar = active ? make_cuComplex(0.f, static_cast<float>(kxstar[idy + static_cast<size_t>(nyc)*idx]))
                                   : make_cuComplex(0.f, 0.f);
  for (unsigned int idz = get_id3(); idz < static_cast<unsigned int>(batchsize); idz += gridDim.z * blockDim.z) {
    const size_t pad_idxyz = idy + static_cast<size_t>(nyc)*(idx + static_cast<size_t>(nx)*idz);
    if (active) {
      const size_t compact_idxyz = compact_idx(idy, iakx, idz, naky, nakx);
      res[pad_idxyz] = Ikxstar * f[compact_idxyz];
    } else {
      res[pad_idxyz] = make_cuComplex(0.f, 0.f);
    }
  }
}

__global__ void mask_and_scale_kernel(cuComplex *res, const cuComplex *f, const int batchsize, R2CStore store)
{
  const unsigned int idy = get_id1();
  const unsigned int idx = get_id2();
  if (idx >= static_cast<unsigned int>(nakx) || idy >= static_cast<unsigned int>(naky)) return;

  const int fft_idx = compact_kx_to_fft_kx(static_cast<int>(idx), nx, nakx);
  const float scale = (idx == 0 && idy == 0) ? 0.f : __frcp_rn((float) (nx*ny)); // == 1./(nx*ny) rounded to float, as nx*ny < 2^24 is exact in float
  for (unsigned int idz = get_id3(); idz < static_cast<unsigned int>(batchsize); idz += gridDim.z * blockDim.z) {
    const size_t pad_idxyz = idy + static_cast<size_t>(nyc)*(fft_idx + static_cast<size_t>(nx)*idz);
    const size_t compact_idxyz = compact_idx(idy, idx, idz, naky, nakx);
    const cuComplex f_val = f[pad_idxyz];
    if (store == R2CStore::assign) {
      res[compact_idxyz] = scale*f_val;
    } else {
      // onto_zero takes the accumulate expression with a +0 register for res: the same bits as accumulating into
      // a zeroed res (FFMA.FTZ: an exact -0 product stores +0, a negative subnormal result flushes to -0, as at base)
      const cuComplex base = store == R2CStore::accumulate ? res[compact_idxyz] : make_cuComplex(0.f, 0.f);
      res[compact_idxyz] = base + scale*f_val;
    }
  }
}

__device__ cuComplex i_kx(void *dataIn, size_t offset, void *kxData, void *sharedPtr)
{
  unsigned int idx = offset / nyc % nx;

  float *kx = (float*) kxData;

  cuComplex Ikx = make_cuComplex(0., kx[idx]);

  return Ikx * ((cuComplex*)dataIn)[offset];
}

__device__ cuComplex i_kxstar(void *dataIn, size_t offset, void *kxstarData, void *sharedPtr)
{
  double *kxstar = (double*) kxstarData;
  unsigned int idx = offset / nyc % nx;
  unsigned int idy = offset % nyc;
  unsigned int idxy = idy+nyc*idx;
  //unsigned int idxy = offset % (nyc*nx);
  cuComplex Ikxstar = make_cuComplex(0., kxstar[idxy]);
  return Ikxstar*((cuComplex*)dataIn)[offset];
}

__device__ cuComplex i_ky(void *dataIn, size_t offset, void *kyData, void *sharedPtr)
{
  unsigned int idy = offset % nyc; 

  float *ky = (float*) kyData;

  cuComplex Iky = make_cuComplex(0., ky[idy]);

  return Iky * ((cuComplex*)dataIn)[offset];
}
__device__ cuComplex phase_fac_exb(void *dataIn, size_t offset, void *phaseData, void *sharedPtr)
{
  float *phase = (float*) phaseData;
  //unsigned int idx = offset / nyc % nx;
  //unsigned int idy = offset / nx  % nyc;
  unsigned int idx = offset / nyc % nx;
  unsigned int idy = offset % nyc; 
  // Complex exponetial calculation.
  // exp(phase) = exp(phase.x)*(cos(phase.y) + 1i*sin(phase.y))) = cos(phase.y) + 1i*sin(phase.y), since phase.x = 0.
  cuComplex compexp;
  sincosf(phase[idy+nyc*idx], &compexp.y, &compexp.x); // Read sin(phase) and cos(phase) into real and imaginary parts of complex exponential.
  return compexp*((cuComplex*)dataIn)[offset];
}

__device__ cuComplex phase_fac_minus_exb(void *dataIn, size_t offset, void *phaseData, void *sharedPtr)
{
  float *phase = (float*) phaseData;
  //unsigned int idx = offset / nyc % nx;
  //unsigned int idy = offset / nx  % nyc;
  unsigned int idx = offset / nyc % nx;
  unsigned int idy = offset % nyc; 
  // Complex exponential calculation.
  // exp(-phase) = exp(-phase.x)*(cos(-phase.y) + 1i*sin(-phase.y))) = cos(-phase.y) + 1i*sin(-phase.y), since phase.x = 0.
  cuComplex compexp;
  sincosf(phase[idy+nyc*idx], &compexp.y, &compexp.x); // Read sin(phase) and cos(phase) into real and imaginary parts of complex exponential.
  compexp.y = -1*compexp.y; // sine is odd function
  return compexp*((cuComplex*)dataIn)[offset];
}

// for ExB shear, still need to take care of the phase factors associated with kx grid misses
__device__ void mask_and_scale(void *dataOut, size_t offset, cufftComplex element, void *data, void * sharedPtr)
{
  //  unsigned int idz = offset / (nyc*nx) % nz;
  unsigned int idx = offset / nyc % nx;
  unsigned int idy = offset % nyc; 
  if (!fft_mode_is_active(static_cast<int>(idx), static_cast<int>(idy), nx, ny) || (idx == 0 && idy == 0)) {
    ((cuComplex*)dataOut)[offset].x = 0.f;
    ((cuComplex*)dataOut)[offset].y = 0.f;
  } else {
    // scale
    ((cuComplex*)dataOut)[offset] = element/(nx*ny);
  }
}

__device__ void scale_ky(void *dataOut, size_t offset, cufftComplex element, void *data, void * sharedPtr)
{
  ((cuComplex*)dataOut)[offset] = element/(ny);
}

// callbacks for loads
__device__ cufftCallbackLoadC i_kxstar_callbackPtr = i_kxstar;
__device__ cufftCallbackLoadC i_kx_callbackPtr = i_kx;
__device__ cufftCallbackLoadC i_ky_callbackPtr = i_ky;

// callback for stores
__device__ cufftCallbackStoreC mask_and_scale_callbackPtr = mask_and_scale;
__device__ cufftCallbackStoreC scale_ky_callbackPtr = scale_ky;
__device__ cufftCallbackLoadC phasefac_exb_callbackPtr = phase_fac_exb;
__device__ cufftCallbackLoadC phasefacminus_exb_callbackPtr = phase_fac_minus_exb;

// Multiplies by i kz / Nz 
__device__ void i_kz(void *dataOut, size_t offset, cufftComplex element, void *kzData, void *sharedPtr)
{
  unsigned int idz = offset / (nakx*naky);

  float *kz = (float*) kzData;

  cuComplex Ikz = make_cuComplex(0.f, kz[idz]);

  ((cuComplex*)dataOut)[offset] = Ikz * element/nz;    
}

// Multiplies by - kz**2 / Nz 
__device__ void mkz2(void *dataOut, size_t offset, cufftComplex element, void *kzData, void *sharedPtr)
{
  unsigned int idz = offset / (nakx*naky);

  float *kz = (float*) kzData;

  cuComplex Ikz = make_cuComplex(0.f, kz[idz]);

  ((cuComplex*)dataOut)[offset] = Ikz * Ikz * element/nz;    
}

// Multiplies by 1 / Nz
__device__ void zfts(void *dataOut, size_t offset, cufftComplex element, void *data, void *sharedPtr)
{
  ((cuComplex*)dataOut)[offset] = element/nz;    
}

// Multiplies by |kz| / Nz
__device__ void abs_kz(void *dataOut, size_t offset, cufftComplex element, void *kzData, void *sharedPtr)
{
  unsigned int idz = offset / (nakx*naky);

  float *kz = (float*) kzData;

  ((cuComplex*)dataOut)[offset] = abs(kz[idz]) * element/nz;
}

// Multiplies by ikz / Nz
__device__ void i_kz_1d(void *dataOut, size_t offset, cufftComplex element, void *kzData, void *sharedPtr)
{
  unsigned int idz = offset;

  float *kz = (float*) kzData;

  cuComplex Ikz = make_cuComplex(0., kz[idz]);

  ((cuComplex*)dataOut)[offset] = Ikz * element/nz;
}

// Multiplies by -kz**2 / Nz
__device__ void mkz2_1d(void *dataOut, size_t offset, cufftComplex element, void *kzData, void *sharedPtr)
{
  unsigned int idz = offset;

  float *kz = (float*) kzData;

  cuComplex Ikz = make_cuComplex(0., kz[idz]);

  ((cuComplex*)dataOut)[offset] = Ikz * Ikz * element/nz;
}

// callbacks for stores
__device__ cufftCallbackStoreC zfts_callbackPtr    = zfts;
__device__ cufftCallbackStoreC i_kz_callbackPtr    = i_kz;
__device__ cufftCallbackStoreC mkz2_callbackPtr    = mkz2;
__device__ cufftCallbackStoreC i_kz_1d_callbackPtr = i_kz_1d;
__device__ cufftCallbackStoreC mkz2_1d_callbackPtr = mkz2_1d;
__device__ cufftCallbackStoreC abs_kz_callbackPtr  = abs_kz;

//__global__ void acc(float *a, const float *b)
//{a[0] = a[0] + b[0];}

// Nonlinear term in the vlasov-poisson model
// Nonlinear term in the KS model
__global__ void kz_dealias (cuComplex *G, int *kzm, int LM)
{
  unsigned int idxy = get_id1();
  unsigned int idz  = get_id2();
  unsigned int idlm = get_id3();
  if (idxy < nakx*naky) {
    int idy = idxy % naky;
    int idx = idxy / naky;
    if (unmasked(idx, idy) && idz < nz && idlm < LM) {
      unsigned int ig = idxy + nakx*naky*(idz + nz*idlm);
      if (kzm[idz] == 0) {
	G[ig].x = 0.f; 
	G[ig].y = 0.f;
      }
    }
  }
}

__global__ void bracket(      float* __restrict__ g_res,
			const float* __restrict__ dg_dx,
			const float* __restrict__ dJ0phi_dy,
			const float* __restrict__ dg_dy,
			const float* __restrict__ dJ0phi_dx,
			float kxfac)
{
  // counter, bound and index in size_t: the one-pass grid's stride is about n_points, so an int counter wraps from
  // 2^30 points on (round-3 audit F1), and ig reaches n_points*nm
  const size_t n_points = static_cast<size_t>(nx)*ny*nz*nj;
  for (const size_t idxyzj : grid_stride_range_x(blockIdx.x, blockDim.x, threadIdx.x, gridDim.x, n_points)) {
    float dJ0phi_dx_ = dJ0phi_dx[idxyzj];
    float dJ0phi_dy_ = dJ0phi_dy[idxyzj];
    for (int idm = 0; idm < nm; idm ++) {
      const size_t ig = idxyzj + n_points*idm;
      g_res[ig] = ( dg_dx[ig] * dJ0phi_dy_ - dg_dy[ig] * dJ0phi_dx_ ) * kxfac;
    }
  }
}

// ---- Fused Laguerre bracket (laguerre_bracket in device_funcs.h) ----
// Every product and sum is an explicit round-to-nearest intrinsic, so the order of the arithmetic is fixed by the
// source (no compiler contraction) and both kernels below give the same bits. The per-(point, m) arithmetic of the
// register kernel is lag_bracket_moment (laguerre_bracket_point.cuh), which the fused nonlinear path shares.

constexpr int LAG_BRACKET_THREADS = 128;                          // threads per block of the register kernels
constexpr int LAG_BRACKET_M_PER_THREAD = 4;                       // Hermite m per thread when the J0 gradients fit
constexpr int LAG_BRACKET_J0_REGS = 40;                           // most J0-gradient floats a thread holds
constexpr int LAG_BRACKET_M_PER_BLOCK = 4;                        // MB = 1: Hermite m per block, sharing J0 in L1

// Hermite m per thread of laguerre_bracket_reg<NL, NJ, EM>: a thread loads the J0 gradients of its point once (2 NJ
// floats, 4 NJ with A_par) and reuses them for that many moments; 1 (the gradients read where used) when they exceed
// the fixed budget LAG_BRACKET_J0_REGS (a register-pressure heuristic, not a test of what fits beside the NL-sized
// arrays at a given NL).
template <int NJ, bool EM>
constexpr int lag_bracket_m_per_thread() { return (EM ? 4 : 2)*NJ <= LAG_BRACKET_J0_REGS ? LAG_BRACKET_M_PER_THREAD : 1; }

// Threads the GPU holds resident (SMs x threads per SM; setdev_laguerre_bracket). A launch with MB > 1 has MB times
// fewer threads than one m per thread; below this count it would be less than one wave of resident threads, so the
// launcher uses MB = 1 there.
static size_t lag_bracket_resident_threads = 0;

// Quadrature matrices of the register kernels (declared in laguerre_bracket_point.cuh)
__constant__ float c_lag_toGrid[LAG_BRACKET_NL_REG*LAG_BRACKET_NJ_REG];
__constant__ float c_lag_toSpectral[LAG_BRACKET_NL_REG*LAG_BRACKET_NJ_REG];

// One thread per (point, chunk of MB local Hermite m), Nl and Nj compile-time: g on the l grid, the accumulators of the
// brackets on the l grid, the point's J0 gradients (MB > 1) and the matrices (constant bank) need no indexed memory.
// With EM, also {g, J0 Apar} into g_dy. MB > 1: flat grid, block b = point block b / m_chunks, m chunk b % m_chunks, so
// the chunks of one point block run together and read the same J0 lines. MB = 1: block (points, m rows), the Hermite
// rows of a block sharing the J0 lines in L1 (m_chunks unused). The arithmetic of each (point, m) does not depend on MB.
template <int NL, int NJ, bool EM, int MB>
__global__ void __launch_bounds__(LAG_BRACKET_THREADS)
laguerre_bracket_reg(float* g_dx, float* g_dy,
		     const float* __restrict__ dJ0phi_dx, const float* __restrict__ dJ0phi_dy,
		     const float* __restrict__ dJ0apar_dx, const float* __restrict__ dJ0apar_dy, float kxfac,
		     unsigned int m_chunks)
{
  const unsigned int nxyz = nx*ny*nz;
  const unsigned int idxyz = MB > 1 ? (blockIdx.x/m_chunks)*blockDim.x + threadIdx.x : blockIdx.x*blockDim.x + threadIdx.x;
  const unsigned int m_begin = MB > 1 ? (blockIdx.x % m_chunks)*MB : blockIdx.y*blockDim.y + threadIdx.y;
  if (idxyz >= nxyz) return;
  const size_t s = nxyz;

  constexpr int NJR = MB > 1 ? NJ : 1;            // J0 gradients held in registers
  constexpr int NJRA = MB > 1 && EM ? NJ : 1;
  float phx[NJR], phy[NJR], apx[NJRA], apy[NJRA];
  if constexpr (MB > 1) {
#pragma unroll
    for (int j = 0; j < NJ; j++) {
      phx[j] = dJ0phi_dx[idxyz + s*j];  phy[j] = dJ0phi_dy[idxyz + s*j];
      if constexpr (EM) { apx[j] = dJ0apar_dx[idxyz + s*j];  apy[j] = dJ0apar_dy[idxyz + s*j]; }
    }
  }

#pragma unroll 1
  for (int k = 0; k < MB; k++) {
    const unsigned int idm = m_begin + k;
    if (idm >= nm) break;
    float* gx = g_dx + idxyz + s*NL*idm;
    float* gy = g_dy + idxyz + s*NL*idm;

    float ax[NL], ay[NL], out_phi[NL], out_apar[EM ? NL : 1];
#pragma unroll
    for (int l = 0; l < NL; l++) { ax[l] = gx[s*l]; ay[l] = gy[s*l]; }

    if constexpr (MB > 1)
      lag_bracket_moment<NL, NJ, EM>(ax, ay, [&](int j) { return make_float2(phx[j], phy[j]); },
				     [&](int j) { return make_float2(apx[j], apy[j]); }, kxfac, out_phi, out_apar);
    else
      lag_bracket_moment<NL, NJ, EM>(ax, ay, [&](int j) { return make_float2(dJ0phi_dx[idxyz + s*j], dJ0phi_dy[idxyz + s*j]); },
				     [&](int j) { return make_float2(dJ0apar_dx[idxyz + s*j], dJ0apar_dy[idxyz + s*j]); },
				     kxfac, out_phi, out_apar);
#pragma unroll
    for (int l = 0; l < NL; l++) {
      gx[s*l] = out_phi[l];
      if constexpr (EM) gy[s*l] = out_apar[l];
    }
  }
}

// Any Nl (one warp per block, (point, m) per thread): the brackets on the j grid in dynamic shared memory,
// lag_b[k*blockDim.x + threadIdx.x] with k = j ({g, J0 phi}) and, with A_par, k = nj + j ({g, J0 Apar}); g and the
// matrices are read from global memory. Same operations in the same order as laguerre_bracket_reg.
__global__ void laguerre_bracket_smem(float* g_dx, float* g_dy,
				      const float* __restrict__ dJ0phi_dx, const float* __restrict__ dJ0phi_dy,
				      const float* __restrict__ dJ0apar_dx, const float* __restrict__ dJ0apar_dy,
				      const float* __restrict__ toGrid, const float* __restrict__ toSpectral, float kxfac)
{
  extern __shared__ float lag_b[];
  const bool em = dJ0apar_dx != nullptr;
  const unsigned int nxyz = nx*ny*nz;
  const unsigned int idxyz = blockIdx.x*blockDim.x + threadIdx.x;
  const unsigned int idm = blockIdx.y;
  if (idxyz >= nxyz || idm >= nm) return;
  const size_t s = nxyz;
  float* gx = g_dx + idxyz + s*nl*idm;
  float* gy = g_dy + idxyz + s*nl*idm;
  float* b_phi = lag_b + threadIdx.x;
  float* b_apar = lag_b + nj*blockDim.x + threadIdx.x;

  for (int j = 0; j < nj; j++) {
    float vx = __fmul_rn(toGrid[nl*j], gx[0]);
    float vy = __fmul_rn(toGrid[nl*j], gy[0]);
    for (int l = 1; l < nl; l++) {
      vx = __fmaf_rn(toGrid[l + nl*j], gx[s*l], vx);
      vy = __fmaf_rn(toGrid[l + nl*j], gy[s*l], vy);
    }
    b_phi[j*blockDim.x] = lag_bracket_point(vx, vy, dJ0phi_dx[idxyz + s*j], dJ0phi_dy[idxyz + s*j], kxfac);
    if (em) b_apar[j*blockDim.x] = lag_bracket_point(vx, vy, dJ0apar_dx[idxyz + s*j], dJ0apar_dy[idxyz + s*j], kxfac);
  }
  // every read of g is above: from here on g_dx (and g_dy) are overwritten in place
  for (int l = 0; l < nl; l++) {
    float o = __fmul_rn(toSpectral[nj*l], b_phi[0]);
    for (int j = 1; j < nj; j++) o = __fmaf_rn(toSpectral[j + nj*l], b_phi[j*blockDim.x], o);
    gx[s*l] = o;
    if (em) {
      float p = __fmul_rn(toSpectral[nj*l], b_apar[0]);
      for (int j = 1; j < nj; j++) p = __fmaf_rn(toSpectral[j + nj*l], b_apar[j*blockDim.x], p);
      gy[s*l] = p;
    }
  }
}

size_t laguerre_bracket_smem_bytes(int Nj, bool em) { return sizeof(float)*(em ? 2 : 1)*Nj*WARPSIZE; }

void setdev_laguerre_bracket(const float* toGrid, const float* toSpectral, int Nl, int Nj)
{
  int dev;
  cudaDeviceProp prop;
  checkCuda(cudaGetDevice(&dev));
  checkCuda(cudaGetDeviceProperties(&prop, dev));
  lag_bracket_resident_threads = (size_t) prop.multiProcessorCount*prop.maxThreadsPerMultiProcessor;
  if (Nl <= LAG_BRACKET_NL_REG) {
    if (Nj != (3*Nl - 1)/2) {
      printf("Error: laguerre_bracket's register kernels assume Nj = (3 Nl - 1)/2; Nl = %d, Nj = %d.\n", Nl, Nj);
      exit(1);
    }
    checkCuda(cudaMemcpyToSymbol(GPU_SYMBOL(c_lag_toGrid), toGrid, sizeof(float)*Nl*Nj, 0, cudaMemcpyDeviceToDevice));
    checkCuda(cudaMemcpyToSymbol(GPU_SYMBOL(c_lag_toSpectral), toSpectral, sizeof(float)*Nl*Nj, 0, cudaMemcpyDeviceToDevice));
    return;
  }
  const size_t bytes = laguerre_bracket_smem_bytes(Nj, true);
  // the block limit: the opt-in maximum on CUDA, the default per-block size elsewhere (as in exb.cu)
  size_t smem_max = prop.sharedMemPerBlock;
#ifdef __CUDACC__
  smem_max = prop.sharedMemPerBlockOptin;
#endif
  if (bytes > smem_max) {
    printf("Error: the nonlinear term with nlaguerre = %d needs %zu bytes of shared memory per block (2 x %d j-grid "
	   "values x %d threads), more than the %zu bytes of a block on this GPU.\n", Nl, bytes, Nj, WARPSIZE, smem_max);
    exit(1);
  }
#ifdef __CUDACC__
  checkCuda(cudaFuncSetAttribute(laguerre_bracket_smem, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) bytes));
#endif
}

template <int NL, bool EM>
static void launch_laguerre_bracket_reg(float* g_dx, float* g_dy, const float* dJ0phi_dx, const float* dJ0phi_dy,
					const float* dJ0apar_dx, const float* dJ0apar_dy, float kxfac,
					int Nxyz, int Nm, cudaStream_t stream)
{
  constexpr int NJ = (3*NL - 1)/2;
  constexpr int MB = lag_bracket_m_per_thread<NJ, EM>();
  // one m per thread: block (points, Hermite rows), the rows of a block sharing the J0 lines in L1
  const auto launch_m_rows = [&]() {
    const int by = Nm < LAG_BRACKET_M_PER_BLOCK ? Nm : LAG_BRACKET_M_PER_BLOCK;
    const int bx = 32*(LAG_BRACKET_THREADS/32/by);  // whole 128-byte lines of points per Hermite row
    const dim3 block(bx, by), grid((Nxyz + bx - 1)/bx, (Nm + by - 1)/by);
    laguerre_bracket_reg<NL, NJ, EM, 1> <<< grid, block, 0, stream >>>
      (g_dx, g_dy, dJ0phi_dx, dJ0phi_dy, dJ0apar_dx, dJ0apar_dy, kxfac, 1u);
  };
  if constexpr (MB == 1) {
    launch_m_rows();
  } else {
    const unsigned int m_chunks = (Nm + MB - 1)/MB;
    if ((size_t) Nxyz*m_chunks < lag_bracket_resident_threads) {
      launch_m_rows();
    } else {
      const unsigned int point_blocks = (Nxyz + LAG_BRACKET_THREADS - 1)/LAG_BRACKET_THREADS;
      laguerre_bracket_reg<NL, NJ, EM, MB> <<< point_blocks*m_chunks, LAG_BRACKET_THREADS, 0, stream >>>
	(g_dx, g_dy, dJ0phi_dx, dJ0phi_dy, dJ0apar_dx, dJ0apar_dy, kxfac, m_chunks);
    }
  }
}

template <bool EM>
static void dispatch_laguerre_bracket_reg(float* g_dx, float* g_dy, const float* dJ0phi_dx, const float* dJ0phi_dy,
					  const float* dJ0apar_dx, const float* dJ0apar_dy, float kxfac,
					  int Nl, int Nxyz, int Nm, cudaStream_t stream)
{
#define LAG_BRACKET_CASE(n) case n: launch_laguerre_bracket_reg<n, EM>(g_dx, g_dy, dJ0phi_dx, dJ0phi_dy, \
					      dJ0apar_dx, dJ0apar_dy, kxfac, Nxyz, Nm, stream); break;
  static_assert(LAG_BRACKET_NL_REG == 16, "one case per Nl = 1 .. LAG_BRACKET_NL_REG");
  switch (Nl) {
    LAG_BRACKET_CASE(1)  LAG_BRACKET_CASE(2)  LAG_BRACKET_CASE(3)  LAG_BRACKET_CASE(4)  LAG_BRACKET_CASE(5)
    LAG_BRACKET_CASE(6)  LAG_BRACKET_CASE(7)  LAG_BRACKET_CASE(8)  LAG_BRACKET_CASE(9)  LAG_BRACKET_CASE(10)
    LAG_BRACKET_CASE(11) LAG_BRACKET_CASE(12) LAG_BRACKET_CASE(13) LAG_BRACKET_CASE(14) LAG_BRACKET_CASE(15)
    LAG_BRACKET_CASE(16)
  }
#undef LAG_BRACKET_CASE
}

void laguerre_bracket(float* g_dx, float* g_dy, const float* dJ0phi_dx, const float* dJ0phi_dy,
		      const float* dJ0apar_dx, const float* dJ0apar_dy, const float* toGrid, const float* toSpectral,
		      float kxfac, int Nl, int Nj, int Nxyz, int Nm, cudaStream_t stream)
{
  if (Nl <= LAG_BRACKET_NL_REG) {
    if (dJ0apar_dx) dispatch_laguerre_bracket_reg<true> (g_dx, g_dy, dJ0phi_dx, dJ0phi_dy, dJ0apar_dx, dJ0apar_dy,
							  kxfac, Nl, Nxyz, Nm, stream);
    else            dispatch_laguerre_bracket_reg<false>(g_dx, g_dy, dJ0phi_dx, dJ0phi_dy, dJ0apar_dx, dJ0apar_dy,
							  kxfac, Nl, Nxyz, Nm, stream);
  } else {
    const dim3 block(WARPSIZE), grid((Nxyz + WARPSIZE - 1)/WARPSIZE, Nm);
    laguerre_bracket_smem <<< grid, block, laguerre_bracket_smem_bytes(Nj, dJ0apar_dx != nullptr), stream >>>
      (g_dx, g_dy, dJ0phi_dx, dJ0phi_dy, dJ0apar_dx, dJ0apar_dy, toGrid, toSpectral, kxfac);
  }
}

// rhs(m) -= vt (sqrt(m+1) NL(m+1) + sqrt(m) NL(m-1)) on the unmasked (kx, ky) (rk_arith::flutter): the A_par flutter
// of Nonlinear_GK's real-space fallback (the fused path forms it in real space, FusedNL)
__global__ void nl_flutter(cuComplex* __restrict__ rhs, const cuComplex* __restrict__ NL, const float vt_)
{
  unsigned int idxyz = get_id1();
  unsigned int idy = idxyz % naky;
  unsigned int idx = (idxyz / naky) % nakx;
  unsigned int idl = get_id2();
  if (unmasked(idx, idy) && (idxyz < nakx*naky*nz) && idl<nl) {
    const ptrdiff_t slab = static_cast<ptrdiff_t>(nakx)*naky*nz;
    for (int m = m_lo; m < m_up; m++) {
      int m_local = m - m_lo;
      ptrdiff_t globalIdx = static_cast<ptrdiff_t>(idxyz) + slab*(static_cast<ptrdiff_t>(idl) + static_cast<ptrdiff_t>(nl)*(m_local));
      ptrdiff_t mp1 = static_cast<ptrdiff_t>(idxyz) + slab*(static_cast<ptrdiff_t>(idl) + static_cast<ptrdiff_t>(nl)*(m_local+1));
      ptrdiff_t mm1 = static_cast<ptrdiff_t>(idxyz) + slab*(static_cast<ptrdiff_t>(idl) + static_cast<ptrdiff_t>(nl)*(m_local-1));
      cuComplex NLmp1 = make_cuComplex(0.f,0.f);
      cuComplex NLmm1 = make_cuComplex(0.f,0.f);
      if(m>0) NLmm1 = NL[mm1];
      if(m<nm_glob-1) NLmp1 = NL[mp1];
      
      const cuComplex r = rhs[globalIdx];
      rhs[globalIdx] = make_cuComplex(rk_arith::flutter(r.x, NLmp1.x, sqrtf(m+1), NLmm1.x, sqrtf(m), vt_),
                                      rk_arith::flutter(r.y, NLmp1.y, sqrtf(m+1), NLmm1.y, sqrtf(m), vt_));
    }
  }
}


# define LM(L, M) idxyz + nakx*naky*nz*((L) + nl*(M))
__global__ void beer_toroidal_closures(const cuComplex* g, cuComplex* gRhs,
				       const float* omegad,
				       const cuComplex* nu,
				       const float tz_)
{
  unsigned int idxyz = get_id1();

  if (idxyz < nakx*naky*nz) {
    const cuComplex iomegad = make_cuComplex(0.f, omegad[idxyz]);
    const float abs_omegad = abs(omegad[idxyz]);

    const cuComplex iwd_s = iomegad * tz_;
    const float awd_s = abs_omegad * tz_;

    gRhs[LM(0,2)] = gRhs[LM(0,2)]
      - sqrtf(2) * awd_s * ( nu[1].x*sqrtf(2)*g[LM(0,2)] + nu[2].x*g[LM(1,0)] )
      - sqrtf(2) * iwd_s * ( nu[1].y*sqrtf(2)*g[LM(0,2)] + nu[2].y*g[LM(1,0)] );
    
    gRhs[LM(1,0)] = gRhs[LM(1,0)]
      - 2.f * awd_s * ( nu[3].x*sqrtf(2)*g[LM(0,2)] + nu[4].x*g[LM(1,0)] )
      - 2.f * iwd_s * ( nu[3].y*sqrtf(2)*g[LM(0,2)] + nu[4].y*g[LM(1,0)] );
    
    gRhs[LM(0,3)] = gRhs[LM(0,3)]
      - 1.f/sqrtf(6.f) * awd_s * ( nu[5].x*g[LM(0,1)] + nu[6].x*sqrtf(6)*g[LM(0,3)] + nu[7].x*g[LM(1,1)] )
      - 1.f/sqrtf(6.f) * iwd_s * ( nu[5].y*g[LM(0,1)] + nu[6].y*sqrtf(6)*g[LM(0,3)] + nu[7].y*g[LM(1,1)] );
    
    gRhs[LM(1,1)] = gRhs[LM(1,1)]
      - awd_s * ( nu[8].x*g[LM(0,1)] + nu[9].x*sqrtf(6)*g[LM(0,3)] + nu[10].x*g[LM(1,1)] )
      - iwd_s * ( nu[8].y*g[LM(0,1)] + nu[9].y*sqrtf(6)*g[LM(0,3)] + nu[10].y*g[LM(1,1)] );
  }
}

__global__ void smith_perp_toroidal_closures(const cuComplex* g, cuComplex* gRhs,
					     const float* omegad, const cuComplex* Aclos, int q, const float tz_)
{
  unsigned int idxyz = get_id1();
  
  if (idxyz < nakx*naky*nz) {

    const cuComplex    iomegad = make_cuComplex(0.f, omegad[idxyz]);
    const float     abs_omegad = abs(omegad[idxyz]);
    
    const cuComplex iwd_s =    iomegad * tz_;
    const float     awd_s = abs_omegad * tz_;

    int L = nl - 1;
    
    // apply closure to Lth laguerre equation for all hermite moments
    for (int m=0; m < nm; m++) {

      // calculate closure expression as sum of lower laguerre moments
      cuComplex clos = make_cuComplex(0.f,0.f);
      for (int l=L; l>=nl-q; l--) clos = clos + (awd_s * Aclos[L-l].y + iwd_s * Aclos[L-l].x)*g[LM(l,m)];

      gRhs[LM(L,m)] = gRhs[LM(L,m)] - (L+1)*clos;
    }
  }
}
 
__global__ void stirring_kernel(const cuComplex force, cuComplex *moments, int forcing_index)
{
  const int iky = forcing_index % nyc;
  const int ikx = (forcing_index / nyc) % nx;
  const int idz = forcing_index / (nyc * nx);
  const size_t compact_index = compact_idx(iky, fft_kx_to_compact_kx(ikx, nx, nakx), idz, naky, nakx);
  moments[compact_index] = moments[compact_index] + force;
}

__global__ void kz_stirring_kernel(const cuComplex force, cuComplex *moments, int kx, int ky, int kz)
{
  unsigned int idz = get_id1();
  // z of grid point idz, as Grids::z_h: 2 pi zp (idz - nz/2) / nz, in [-pi zp, pi zp)
  float z = (float) (2*M_PI) * zp * ((int) idz - nz/2) / nz;
  const size_t forcing_index = compact_idx(ky, kx, idz, naky, nakx);
  moments[forcing_index] = moments[forcing_index] + force*cosf(kz*z); 
}


__global__ void fieldlineaverage(cuComplex *favg, cuComplex *df, const cuComplex *f, const float *volJac)
{
  unsigned int idxy = get_id1();
  if (idxy < nakx*naky) {
    unsigned int idy = idxy % naky;
    unsigned int idx = idxy / naky;

    // calculate <<f>> on zonal (ky = 0) modes without racing non-zonal warps on favg[idx]
    if (idy == 0) {
      cuComplex avg = make_cuComplex(0.f, 0.f);
      if (unmasked(idx, idy)) {
        for (int idz = 0; idz<nz; idz++) {
          avg = avg + f[idxy + nakx*naky*idz] * volJac[idz];
        }
        for (int idz = 0; idz<nz; idz++) {
          df[idxy + nakx*naky*idz] = f[idxy + nakx*naky*idz] - avg;
        }
      } else {
        for (int idz = 0; idz<nz; idz++) {
          df[idxy + nakx*naky*idz] = make_cuComplex(0.f, 0.f);
        }
      }
      favg[idx] = avg;
    } else if (unmasked(idx, idy)) {
      for (int idz = 0; idz<nz; idz++) df[idxy + nakx*naky*idz] = f[idxy + nakx*naky*idz];
    } else {
      for (int idz = 0; idz<nz; idz++) df[idxy + nakx*naky*idz] = make_cuComplex(0.f, 0.f);
    }
  }
}

__global__ void Wg_summand(float *G2, const cuComplex* g, const float* volJac, const float nt_) 
{
  unsigned int idxy = get_id1(); 
  unsigned int idz  = get_id2();
  unsigned int idlm = get_id3();
  if (idxy < nakx*naky && idz < nz && idlm < nm*nl) {
    unsigned int ig = idxy + nakx*naky*(idz + nz*idlm);

    unsigned int idy = idxy % naky;
    unsigned int idx = idxy / naky;
    if (unmasked(idx, idy)) {

      float fac = 2.0f;
      if (idy==0) fac = 1.0f;
      cuComplex fg = cuConjf(g[ig]) * g[ig] * volJac[idz] * fac;
      G2[ig] = 0.5f * fg.x * nt_;
    } else {
      G2[ig] = 0.f;
    }
  }
}

// the following is only used for some linear runs
__global__ void Phi2_summand(float *p2, const cuComplex *phi, const float *volJac)
{
  idXYZ;  

  if (idy < naky && idx < nakx && idz < nz) { 
    unsigned int idxyz = get_idxyz(idx, idy, idz);
    if (unmasked(idx, idy)) {    
      float fac=2.f;
      if (idy==0) fac = 1.0f;

      cuComplex tmp = cuConjf( phi[idxyz] ) * phi[idxyz] *fac * volJac[idz] ;
      p2[idxyz] = 0.5f * tmp.x;

    } else {
      p2[idxyz] = 0.f;
    }
  }
}

__global__ void Phi2_zonal_summand(float *p2, const cuComplex *phi, const float *volJac)
{
  idXYZ; 

  if (idy < naky && idx < nakx && idz < nz) { 
    unsigned int idxyz = get_idxyz(idx, idy, idz);
    if (unmasked(idx, idy)) {    
      cuComplex tmp;
      float fac;
      if (idy==0) fac = 1.0f;
      else fac = 0.0f;  // zero out non-zonal modes

      tmp = cuConjf( phi[idxyz] ) * phi[idxyz] *fac * volJac[idz] ;
      p2[idxyz] = 0.5f * tmp.x;

    } else {
      p2[idxyz] = 0.f;
    }
  }
}

__global__ void Wphi_summand(float* p2, const cuComplex* phi, const float* volJac, const float* kperp2, float rho2_s)
{
  idXYZ;
  
  if (idy < naky && idx < nakx && idz < nz) { 
    unsigned int idxyz = get_idxyz(idx, idy, idz);
    if (unmasked(idx, idy)) {    
      float fac=2.f;
      if (idy==0) fac = 1.0f;

      float b_s = kperp2[idxyz]*rho2_s;
      // 1 - Gamma_0(b) with the exact Gamma_0. Using sum_l Jflr(l,b)^2 instead would make this term
      // consistent with the truncated Laguerre basis; the two differ at finite nl.
      cuComplex tmp = cuConjf( phi[idxyz] ) * one_minus_g0(b_s) * phi[idxyz] * fac * volJac[idz];
      p2[idxyz] = 0.5f * tmp.x;

    } else {
      p2[idxyz] = 0.f;
    }
  }
}

__global__ void Wapar_summand(float* p2, const cuComplex* apar, const float* volJac, const float* kperp2, const float* bmag)
{
  unsigned int idy = get_id1();
  unsigned int idx = get_id2();
  unsigned int idz = get_id3();

  if (idy < naky && idx < nakx && idz < nz) { 
    unsigned int idxyz = get_idxyz(idx, idy, idz);
    if (unmasked(idx, idy)) {    
      cuComplex tmp;
      float fac=2.f;
      if (idy==0) fac = 1.0f;

      float kp2 = kperp2[idxyz]*bmag[idz]*bmag[idz];

      tmp = cuConjf( apar[idxyz] ) * kp2 * apar[idxyz] * fac * volJac[idz];
      p2[idxyz] = 0.5f * tmp.x;

    } else {
      p2[idxyz] = 0.f;
    }
  }
}

__global__ void Wphi_summand_krehm(float* p2,
                                   const cuComplex* phi,
                                   const float* volJac,
                                   const float* kx,
                                   const float* ky,
                                   float rho_i)
{
  idXYZ;
  
  if (idy < naky && idx < nakx && idz < nz) { 
    unsigned int idxyz = get_idxyz(idx, idy, idz);
    if (unmasked(idx, idy)) {    
      float fac=2.f;
      if (idy==0) fac = 1.0f;

      const float kx_val = kx[compact_kx_to_fft_kx(idx, nx, nakx)];
      float kperp2 = kx_val*kx_val + ky[idy]*ky[idy];
      cuComplex tmp = cuConjf( phi[idxyz] ) * one_minus_g0(kperp2*rho_i*rho_i/2.f) * phi[idxyz] * fac * volJac[idz];
      p2[idxyz] = 0.5f * tmp.x * 2.f / (rho_i * rho_i);

    } else {
      p2[idxyz] = 0.f;
    }
  }
}

// WApar_summand_krehm
__global__ void Wapar_summand_krehm(float* p2,
				    const cuComplex* apar,
				    const cuComplex* apar_ext,
				    const float* volJac,
				    const float* kx,
				    const float* ky,
				    float rho_i)
{
  idXYZ;
  
  if (idy < naky && idx < nakx && idz<nz) {
    unsigned int idxyz = get_idxyz(idx, idy, idz);
    if(unmasked(idx, idy)) {
      float fac=2.f;
      if (idy==0) fac = 1.0f;

      const float kx_val = kx[compact_kx_to_fft_kx(idx, nx, nakx)];
      float kperp2 = kx_val*kx_val + ky[idy]*ky[idy];
      cuComplex apar_perturb = apar[idxyz]; // - apar_ext[idxyz];
      cuComplex tmp = kperp2 * cuConjf( apar_perturb ) * apar_perturb * fac;
      p2[idxyz] = 0.5f * tmp.x;
    } else {
      p2[idxyz] = 0.f;
    }
  }
}

// Plane M of g at (XYZ, L) on the rank holding m = 0; zero where that plane does not exist or is not held there
// (hermite_planes_m0.h: FS-55, FS-56)
# define Gh_(XYZ, L, M) (hermite_plane_held_m0((M), nm_glob, nm, m_ghost) ? \
                         g[(int) (XYZ) + nakx*naky*nz*((L) + nl*(M-m_lo))] : make_cuComplex(0.f, 0.f))
__global__ void heat_flux_summand(float* qflux,
                                  const cuComplex* phi,
                                  const cuComplex* apar,
                                  const cuComplex* bpar,
                                  const cuComplex* g,
                                  const float* ky,
				  const float* flxJac,
                                  const float *kperp2,
                                  float rho2_s,
                                  float pres,
                                  float vts,
                                  float tzs)
{
  idXYZ;
  
  if (idy < naky && idx < nakx && idz < nz) { 
    unsigned int idxyz = get_idxyz(idx, idy, idz);
    if (unmasked(idx, idy) && m_lo == 0) {    
      
      cuComplex vPhi_r = make_cuComplex(0.f, ky[idy]) * phi[idxyz];
      cuComplex vA_r   = make_cuComplex(0.f, ky[idy]) * apar[idxyz];
      cuComplex vB_r   = make_cuComplex(0.f, ky[idy]) * bpar[idxyz];
    
      float b_s = kperp2[idxyz]*rho2_s;
    
      // sum over l
      cuComplex p_bar = make_cuComplex(0.f,0.f);
      cuComplex q_bar = make_cuComplex(0.f,0.f);
      cuComplex qB_bar = make_cuComplex(0.f,0.f);

      for (int il=0; il < nl; il++) {
	p_bar = p_bar + Jfac(il, b_s)*Gh_(idxyz, il, 0) + rsqrtf(2.f)*Jflr(il, b_s)*Gh_(idxyz, il, 2);
	q_bar = q_bar + Jfac(il, b_s)*Gh_(idxyz, il, 1) + Jflr(il, b_s)*(sqrtf(1.5f)*Gh_(idxyz, il, 3)+ Gh_(idxyz, il, 1));
	qB_bar = qB_bar + (Jfac(il, b_s)+Jfac(il-1,b_s))*Gh_(idxyz, il, 0) + rsqrtf(2.f)*JflrB(il, b_s)*Gh_(idxyz, il, 2);
      }
    
      cuComplex fg = (cuConjf(vPhi_r) * p_bar - vts * cuConjf(vA_r) * q_bar + tzs * cuConjf(vB_r) * qB_bar) * 2.f * flxJac[idz];
      qflux[idxyz] = fg.x * pres;

    } else {
      qflux[idxyz] = 0.f;
    }
  }
}

__global__ void heat_flux_ES_summand(float* qflux, const cuComplex* phi, const cuComplex* g, const float* ky, 
				  const float* flxJac, const float *kperp2, float rho2_s, float pres, float vts)
{
  unsigned int idy = get_id1();
  unsigned int idx = get_id2();
  unsigned int idz = get_id3();

  cuComplex fg;

  if (idy < naky && idx < nakx && idz < nz) { 
    unsigned int idxyz = get_idxyz(idx, idy, idz);
    if (unmasked(idx, idy) && idy > 0 && m_lo == 0) {    
      
      cuComplex vPhi_r = make_cuComplex(0.f, ky[idy]) * phi[idxyz];
    
      float b_s = kperp2[idxyz]*rho2_s;
    
      // sum over l
      cuComplex p_bar = make_cuComplex(0.f,0.f);

      for (int il=0; il < nl; il++) {
	p_bar = p_bar + Jfac(il, b_s)*Gh_(idxyz, il, 0) + rsqrtf(2.f)*Jflr(il, b_s)*Gh_(idxyz, il, 2);
      }
    
      fg = (cuConjf(vPhi_r) * p_bar) * 2.f * flxJac[idz];
      qflux[idxyz] = fg.x * pres;

    } else {
      qflux[idxyz] = 0.f;
    }
  }
}

__global__ void heat_flux_Apar_summand(float* qflux, const cuComplex* apar, const cuComplex* g, const float* ky, 
				  const float* flxJac, const float *kperp2, float rho2_s, float pres, float vts)
{
  unsigned int idy = get_id1();
  unsigned int idx = get_id2();
  unsigned int idz = get_id3();

  cuComplex fg;

  if (idy < naky && idx < nakx && idz < nz) { 
    unsigned int idxyz = get_idxyz(idx, idy, idz);
    if (unmasked(idx, idy) && idy > 0 && m_lo == 0) {    
      
      cuComplex vA_r = make_cuComplex(0.f, ky[idy]) * apar[idxyz];
    
      float b_s = kperp2[idxyz]*rho2_s;
    
      // sum over l
      cuComplex q_bar = make_cuComplex(0.f,0.f);

      for (int il=0; il < nl; il++) {
	q_bar = q_bar + Jfac(il, b_s)*Gh_(idxyz, il, 1) + Jflr(il, b_s)*(sqrtf(1.5f)*Gh_(idxyz, il, 3)+ Gh_(idxyz, il, 1));
      }
    
      fg = (- vts * cuConjf(vA_r) * q_bar) * 2.f * flxJac[idz];
      qflux[idxyz] = fg.x * pres;

    } else {
      qflux[idxyz] = 0.f;
    }
  }
}

__global__ void heat_flux_Bpar_summand(float* qflux, const cuComplex* bpar, const cuComplex* g, const float* ky, 
				  const float* flxJac, const float *kperp2, float rho2_s, float pres, float tzs)
{
  unsigned int idy = get_id1();
  unsigned int idx = get_id2();
  unsigned int idz = get_id3();

  cuComplex fg;

  if (idy < naky && idx < nakx && idz < nz) { 
    unsigned int idxyz = get_idxyz(idx, idy, idz);
    if (unmasked(idx, idy) && idy > 0 && m_lo == 0) {    
      
      cuComplex vB_r = make_cuComplex(0.f, ky[idy]) * bpar[idxyz];
    
      float b_s = kperp2[idxyz]*rho2_s;
    
      // sum over l
      cuComplex qB_bar = make_cuComplex(0.f,0.f);

      for (int il=0; il < nl; il++) {
	qB_bar = qB_bar + (Jfac(il, b_s)+Jfac(il-1,b_s))*Gh_(idxyz, il, 0) + rsqrtf(2.f)*JflrB(il, b_s)*Gh_(idxyz, il, 2);
      }
    
      fg = (tzs * cuConjf(vB_r) * qB_bar) * 2.f * flxJac[idz];
      qflux[idxyz] = fg.x * pres;

    } else {
      qflux[idxyz] = 0.f;
    }
  }
}

__global__ void particle_flux_summand(float* pflux,
                                      const cuComplex* phi,
                                      const cuComplex* apar,
                                      const cuComplex* bpar,
                                      const cuComplex* g,
                                      const float* ky,
				      const float* flxJac,
                                      const float *kperp2,
                                      float rho2_s,
                                      float n_s,
                                      float vts,
                                      float tzs)
{
  idXYZ; 
  
  if (idy < naky && idx < nakx && idz < nz) { 
    unsigned int idxyz = get_idxyz(idx, idy, idz);
    if (m_lo == 0 && unmasked(idx, idy) && idy > 0) {    
      
      cuComplex vPhi_r = make_cuComplex(0.f, ky[idy]) * phi[idxyz];
      cuComplex vA_r = make_cuComplex(0.f, ky[idy]) * apar[idxyz];
      cuComplex vB_r = make_cuComplex(0.f, ky[idy]) * bpar[idxyz];
    
      float b_s = kperp2[idxyz]*rho2_s;
    
      // sum over l
      cuComplex n_bar = make_cuComplex(0.f,0.f);
      cuComplex u_bar = make_cuComplex(0.f,0.f);
      cuComplex uB_bar = make_cuComplex(0.f,0.f);

      for (int il=0; il < nl; il++) {
	n_bar = n_bar + Jflr(il, b_s)*Gh_(idxyz, il, 0);
	u_bar = u_bar + Jflr(il, b_s)*Gh_(idxyz, il, 1);
	uB_bar = uB_bar + JflrB(il, b_s)*Gh_(idxyz, il, 0);
      }
    
      cuComplex fg = (cuConjf(vPhi_r) * n_bar - vts*cuConjf(vA_r)*u_bar + tzs*cuConjf(vB_r)*uB_bar) * 2.f * flxJac[idz];
      pflux[idxyz] = fg.x * n_s;

    } else {
      pflux[idxyz] = 0.f;
    }
  }
}

__global__ void particle_flux_ES_summand(float* pflux,
                                      const cuComplex* phi,
                                      const cuComplex* g,
                                      const float* ky,
				      const float* flxJac,
                                      const float *kperp2,
                                      float rho2_s,
                                      float n_s,
                                      float vts,
                                      float tzs)
{
  idXYZ; 
  
  if (idy < naky && idx < nakx && idz < nz) { 
    unsigned int idxyz = get_idxyz(idx, idy, idz);
    if (m_lo == 0 && unmasked(idx, idy) && idy > 0) {    
      
      cuComplex vPhi_r = make_cuComplex(0.f, ky[idy]) * phi[idxyz];
    
      float b_s = kperp2[idxyz]*rho2_s;
    
      // sum over l
      cuComplex n_bar = make_cuComplex(0.f,0.f);

      for (int il=0; il < nl; il++) {
	n_bar = n_bar + Jflr(il, b_s)*Gh_(idxyz, il, 0);
      }
    
      cuComplex fg = (cuConjf(vPhi_r) * n_bar) * 2.f * flxJac[idz];
      pflux[idxyz] = fg.x * n_s;

    } else {
      pflux[idxyz] = 0.f;
    }
  }
}

__global__ void particle_flux_Apar_summand(float* pflux,
                                      const cuComplex* apar,
                                      const cuComplex* g,
                                      const float* ky,
				      const float* flxJac,
                                      const float *kperp2,
                                      float rho2_s,
                                      float n_s,
                                      float vts,
                                      float tzs)
{
  idXYZ; 
  
  if (idy < naky && idx < nakx && idz < nz) { 
    unsigned int idxyz = get_idxyz(idx, idy, idz);
    if (m_lo == 0 && unmasked(idx, idy) && idy > 0) {    
      
      cuComplex vA_r = make_cuComplex(0.f, ky[idy]) * apar[idxyz];
    
      float b_s = kperp2[idxyz]*rho2_s;
    
      // sum over l
      cuComplex u_bar = make_cuComplex(0.f,0.f);

      for (int il=0; il < nl; il++) {
	u_bar = u_bar + Jflr(il, b_s)*Gh_(idxyz, il, 1);
      }
    
      cuComplex fg = (- vts*cuConjf(vA_r)*u_bar) * 2.f * flxJac[idz];
      pflux[idxyz] = fg.x * n_s;

    } else {
      pflux[idxyz] = 0.f;
    }
  }
}

__global__ void particle_flux_Bpar_summand(float* pflux,
                                      const cuComplex* bpar,
                                      const cuComplex* g,
                                      const float* ky,
				      const float* flxJac,
                                      const float *kperp2,
                                      float rho2_s,
                                      float n_s,
                                      float vts,
                                      float tzs)
{
  idXYZ; 
  
  if (idy < naky && idx < nakx && idz < nz) { 
    unsigned int idxyz = get_idxyz(idx, idy, idz);
    if (m_lo == 0 && unmasked(idx, idy) && idy > 0) {    
      
      cuComplex vB_r = make_cuComplex(0.f, ky[idy]) * bpar[idxyz];
    
      float b_s = kperp2[idxyz]*rho2_s;
    
      // sum over l
      cuComplex uB_bar = make_cuComplex(0.f,0.f);

      for (int il=0; il < nl; il++) {
	uB_bar = uB_bar + JflrB(il, b_s)*Gh_(idxyz, il, 0);
      }
    
      cuComplex fg = (tzs*cuConjf(vB_r)*uB_bar) * 2.f * flxJac[idz];
      pflux[idxyz] = fg.x * n_s;

    } else {
      pflux[idxyz] = 0.f;
    }
  }
}

__global__ void turbulent_heating_summand(float* heat, const cuComplex* phi, const cuComplex* apar, const cuComplex* bpar, 
                                          const cuComplex* phi_old, const cuComplex* apar_old, const cuComplex* bpar_old, 
                                          const cuComplex* g, const cuComplex* g_old, const float* volJac, const float* kperp2, const specie sp, float dt)
{
  idXYZ; 
  
  if (idy < naky && idx < nakx && idz < nz) { 
    unsigned int idxyz = get_idxyz(idx, idy, idz);
    if (m_lo == 0 && unmasked(idx, idy)) {

      const cuComplex phi_ = phi[idxyz];
      const cuComplex apar_ = apar[idxyz];
      const cuComplex bpar_ = bpar[idxyz];
      const cuComplex phi_old_ = phi_old[idxyz];
      const cuComplex apar_old_ = apar_old[idxyz];
      const cuComplex bpar_old_ = bpar_old[idxyz];
      const cuComplex dPhidt = (phi_ - phi_old_)/dt;
      const cuComplex dAdt = (apar_ - apar_old_)/dt;
      const cuComplex dBdt = (bpar_ - bpar_old_)/dt;

      const float rho2_ = sp.rho2;
      const float vt_ = sp.vt;
      const float zt_ = sp.zt;
      const float tz_ = sp.tz;
      const float nz_ = sp.nz;
      const float b_s = kperp2[idxyz]*rho2_;
      
      // sum over l
      cuComplex n_bar = make_cuComplex(0.f,0.f);
      cuComplex u_bar = make_cuComplex(0.f,0.f);
      cuComplex uB_bar = make_cuComplex(0.f,0.f);
      cuComplex n_bar_old = make_cuComplex(0.f,0.f);
      cuComplex u_bar_old = make_cuComplex(0.f,0.f);
      cuComplex uB_bar_old = make_cuComplex(0.f,0.f);

      for (int il=0; il < nl; il++) { 
        unsigned int idxyz_l0 = idxyz + nakx*naky*nz*(il + nl*(0 - m_lo));
        unsigned int idxyz_l1 = idxyz + nakx*naky*nz*(il + nl*(1 - m_lo));
        // plane m = 1 is zero for nhermite = 1 (hermite_planes_m0.h, FS-56)
        const bool m1_held = hermite_plane_held_m0(1, nm_glob, nm, m_ghost);
        const cuComplex g_l1_old = m1_held ? g_old[idxyz_l1] : make_cuComplex(0.f, 0.f);
        const cuComplex g_l1 = m1_held ? g[idxyz_l1] : make_cuComplex(0.f, 0.f);
        cuComplex H_l0_old = g_old[idxyz_l0] + zt_*Jflr(il, b_s)*phi_old_ + JflrB(il, b_s)*bpar_old_;
        cuComplex H_l1_old = g_l1_old - zt_*vt_*Jflr(il, b_s)*apar_old_;
        
        cuComplex H_l0 = g[idxyz_l0] + zt_*Jflr(il, b_s)*phi_ + JflrB(il, b_s)*bpar_;
        cuComplex H_l1 = g_l1 - zt_*vt_*Jflr(il, b_s)*apar_;
        
        n_bar_old = n_bar_old + Jflr(il, b_s)*H_l0_old;
        u_bar_old = u_bar_old + Jflr(il, b_s)*H_l1_old;
        uB_bar_old = uB_bar_old + JflrB(il, b_s)*H_l0_old;
        
        n_bar = n_bar + Jflr(il, b_s)*H_l0;
        u_bar = u_bar + Jflr(il, b_s)*H_l1;
        uB_bar = uB_bar + JflrB(il, b_s)*H_l0;
      }
      cuComplex dn_bardt = (n_bar - n_bar_old)/dt;
      cuComplex du_bardt = (u_bar - u_bar_old)/dt;
      cuComplex duB_bardt = (uB_bar - uB_bar_old)/dt;
      
      float fac = 2.0f;
      if (idy==0) fac = 1.0f;
      cuComplex h_dchidt = (cuConjf(dPhidt) * n_bar_old - vt_*cuConjf(dAdt)*u_bar_old + tz_*cuConjf(dBdt)*uB_bar_old) * fac * volJac[idz];
      cuComplex chi_dhdt = (cuConjf(phi_old_) * dn_bardt - vt_*cuConjf(apar_old_)*du_bardt + tz_*cuConjf(bpar_old_)*duB_bardt) * fac * volJac[idz];
      heat[idxyz] = 0.5f * (h_dchidt.x - chi_dhdt.x) * nz_;
    } else {
      heat[idxyz] = 0.f;
    }
  }
}

__global__ void calc_n_bar(cuComplex* n_bar, cuComplex* g, const cuComplex* phi, const cuComplex* bpar, const float *kperp2, const specie sp)
{
  unsigned int idy = get_id1();
  unsigned int idx = get_id2();
  unsigned int idz = get_id3();

  if (idy < naky && idx < nakx && idz < nz) {
    unsigned int idxyz = get_idxyz(idx, idy, idz);
    if (m_lo==0 && unmasked(idx,idy) && idy>0) { 
      const float b_ = kperp2[idxyz]*sp.rho2;
      const float zt_ = sp.zt;
      cuComplex sum = make_cuComplex(0.f,0.f);
      cuComplex phi_ = phi[idxyz];
      cuComplex bpar_ = bpar[idxyz];
      for (int il=0; il < nl; il++) {
        cuComplex H0 = Gh_(idxyz, il, 0) + zt_*Jflr(il, b_)*phi_ + JflrB(il, b_)*bpar_;
        sum = sum + Jflr(il, b_)*H0;
      }
      n_bar[idxyz] = sum;
    } else {
      n_bar[idxyz] = make_cuComplex(0.f, 0.f);
    }
  }
}

__global__ void calc_upar_bar(cuComplex* upar_bar, cuComplex* g, const cuComplex* apar, const float *kperp2, const specie sp)
{
  unsigned int idy = get_id1();
  unsigned int idx = get_id2();
  unsigned int idz = get_id3();

  if (idy < naky && idx < nakx && idz < nz) {
    unsigned int idxyz = get_idxyz(idx, idy, idz);
    if (m_lo==0 && unmasked(idx,idy) && idy>0) { 
      const float b_ = kperp2[idxyz]*sp.rho2;
      const float zt_ = sp.zt;
      const float vt_ = sp.vt;
      cuComplex sum = make_cuComplex(0.f,0.f);
      cuComplex apar_ = apar[idxyz];
      for (int il=0; il < nl; il++) {
        cuComplex H1 = Gh_(idxyz, il, 1) - zt_*vt_*Jflr(il, b_)*apar_;
        sum = sum + Jflr(il, b_)*H1;
      }
      upar_bar[idxyz] = sum;
    } else {
      upar_bar[idxyz] = make_cuComplex(0.f, 0.f);
    }
  }
}

__global__ void calc_uperp_bar(cuComplex* uperp_bar, cuComplex* g, const cuComplex* phi, const cuComplex* bpar, const float *kperp2, const specie sp)
{
  unsigned int idy = get_id1();
  unsigned int idx = get_id2();
  unsigned int idz = get_id3();

  if (idy < naky && idx < nakx && idz < nz) {
    unsigned int idxyz = get_idxyz(idx, idy, idz);
    if (m_lo==0 && unmasked(idx,idy) && idy>0) { 
      const float b_ = kperp2[idxyz]*sp.rho2;
      const float zt_ = sp.zt;
      cuComplex sum = make_cuComplex(0.f,0.f);
      cuComplex phi_ = phi[idxyz];
      cuComplex bpar_ = bpar[idxyz];
      for (int il=0; il < nl; il++) {
        cuComplex H0 = Gh_(idxyz, il, 0) + zt_*Jflr(il, b_)*phi_ + JflrB(il, b_)*bpar_;
        sum = sum + JflrB(il, b_)*H0;
      }
      uperp_bar[idxyz] = sum*sqrtf(b_);
    } else {
      uperp_bar[idxyz] = make_cuComplex(0.f, 0.f);
    }
  }
}

__global__ void calc_T_bar(cuComplex* T_bar, cuComplex* g, const cuComplex* phi, const cuComplex* bpar, const float *kperp2, const specie sp)
{
  unsigned int idy = get_id1();
  unsigned int idx = get_id2();
  unsigned int idz = get_id3();

  if (idy < naky && idx < nakx && idz < nz) {
    unsigned int idxyz = get_idxyz(idx, idy, idz);
    if (m_lo==0 && unmasked(idx,idy) && idy>0) { 
      const float b_ = kperp2[idxyz]*sp.rho2;
      const float zt_ = sp.zt;
      cuComplex sum = make_cuComplex(0.f,0.f);
      cuComplex phi_ = phi[idxyz];
      cuComplex bpar_ = bpar[idxyz];
      for (int l=0; l < nl; l++) {
        cuComplex H0 = Gh_(idxyz, l, 0) + zt_*Jflr(l, b_)*phi_ + JflrB(l, b_)*bpar_;
        cuComplex H2 = Gh_(idxyz, l, 2);
        sum = sum + JflrA(l, b_)*H0 + rsqrtf(2.f)*Jflr(l, b_)*H2;
      }
      T_bar[idxyz] = sum*(2.f/3.f);
    } else {
      T_bar[idxyz] = make_cuComplex(0.f, 0.f);
    }
  }
}

__global__ void kInit(float* kx,
                      float* ky,
                      float* kz,
                      int* kzm,
                      float* kzp,
                      const float X0,
                      const float Y0,
                      const int Zp,
                      bool dealias_kz) 
{
  int id = threadIdx.x + blockIdx.x*blockDim.x;

  if (id < nyc) ky[id] = (float) id/Y0;
  
  if (id < nx/2+1) {
    kx[id] = (float) id/X0; 
  } else if (id < nx) {
    kx[id] = (float) (id - nx)/X0; 
  }
  
  if (id < (nz/2+1)) {
    kz[id] = (float) id/Zp; 
  } else if (id < nz) {
    kz[id] = (float) (id - nz)/Zp; 
  }

  if (id < (nz-1)/3+1) {
    kzm[id] = 1;
    kzp[id] = kz[id];
  }

  if (dealias_kz) {
    if (id > (nz-1)/3 && id < nz - (nz-1)/3) {
      kzm[id] = 0;
      kzp[id] = 0.;
    }
  } else {
    if (id > (nz-1)/3 && id < nz - (nz-1)/3) {
      kzm[id] = 0;
      kzp[id] = kz[id];
    }
  }

  if (id-nz > -(1 + (nz-1)/3) && id < nz) {
    kzm[id] = 1;
    kzp[id] = kz[id];
  }
  
  if (false) {
    if (id < nyc) printf("ky[%d] = %f \n ",id, ky[id]);
    if (id < nx) printf("kx[%d] = %f \n ",id, kx[id]);
    if (id < nz) printf("kz[%d] = %f \n ",id, kz[id]);
    printf("\n");
  }
}

// Calls f(J_l, g[ig0 + stride*l]) for l = 0 .. n-1 in that order, with J_l = Jflr(l, b) from one walk of
// JflrRecurrence (n - 1 steps, where n calls of Jflr walk n(n-1)/2) and the load of g issued before each step.
template <typename F>
static __device__ __forceinline__ void for_each_jflr_g(const float b, const unsigned int n, const cuComplex* g,
                                                       const unsigned int ig0, const unsigned int stride, F f)
{
  JflrRecurrence r(b);
  for (unsigned int l = 0; l < n; l++) {
    const cuComplex gl = g[ig0 + stride*l];
    if (l > 0) r.step(l);
    f(r.value(), gl);
  }
}

// The three field-solve moments below add sum_l (J factor)_l g_{l,m} to the moment in increasing l, in a register,
// with one load and one store of the moment per point. g's (l, m) plane starts at nakx*naky*nz*(l + nl*m_local).
__global__ void real_space_density(cuComplex* nbar, const cuComplex* g, const float *kperp2, const specie sp)
{
  idXYZ;
  
  if (unmasked(idx, idy) && idz < nz) {
    unsigned int idxyz = get_idxyz(idx, idy, idz);

    const float b_s = kperp2[idxyz] * sp.rho2;
    unsigned int m = 0; // only m=0 components needed here
    unsigned int m_local = m - m_lo;
    const unsigned int slab = nakx*naky*nz;
    cuComplex acc = nbar[idxyz];
    for_each_jflr_g(b_s, nl, g, idxyz + slab*nl*m_local, slab, [&](const float J, const cuComplex gl) {
      acc = acc + J * gl * sp.nz;
    });
    nbar[idxyz] = acc;
  }
}

__global__ void real_space_par_current(cuComplex* jbar, const cuComplex* g, const float *kperp2, const specie sp)
{
  idXYZ;
  
  if (unmasked(idx, idy) && idz < nz) {
    unsigned int idxyz = get_idxyz(idx, idy, idz);
    const float b_s = kperp2[idxyz] * sp.rho2;
    unsigned int m = 1; // only m=1 components needed here
    unsigned int m_local = m - m_lo;
    const unsigned int slab = nakx*naky*nz;
    cuComplex acc = jbar[idxyz];
    for_each_jflr_g(b_s, nl, g, idxyz + slab*nl*m_local, slab, [&](const float J, const cuComplex gl) {
      // jparfac = beta_ref/2*Z_s*n_s*v_ts
      acc = acc + J * gl * sp.jparfac;
    });
    jbar[idxyz] = acc;
  }
}

__global__ void real_space_perp_current(cuComplex* jbar, const cuComplex* g,
					const float *kperp2, const float *bmagInv, const specie sp)
{
  idXYZ; 
  
  if (unmasked(idx, idy) && idz < nz) {
    unsigned int idxyz = get_idxyz(idx, idy, idz);
    const float b_s = kperp2[idxyz] * sp.rho2;
    const float bI = bmagInv[idz];
    unsigned int m = 0; // only m=0 components needed here
    unsigned int m_local = m - m_lo;
    const unsigned int slab = nakx*naky*nz;
    cuComplex acc = jbar[idxyz];
    float Jm1 = 0.f; // Jflr(-1, b)
    for_each_jflr_g(b_s, nl, g, idxyz + slab*nl*m_local, slab, [&](const float J, const cuComplex gl) {
      // jperpfac = -beta_ref/2*n_s*T_s; JFLR_B(J_l, J_{l-1}) is JflrB(l, b)
      acc = acc + JFLR_B(J, Jm1) * bI*bI * gl * sp.jperpfac;
      Jm1 = J;
    });
    jbar[idxyz] = acc;
  }
}

__global__ void real_space_field_moments(cuComplex* nbar, cuComplex* jparbar, cuComplex* jperpbar,
                                       const cuComplex* g, const float* kperp2, const float* bmagInv, const specie sp)
{
  idXYZ;

  if (unmasked(idx, idy) && idz < nz) {
    const unsigned int idxyz = get_idxyz(idx, idy, idz);
    const unsigned int slab = nakx*naky*nz;
    const unsigned int m0_local = 0 - m_lo;
    const unsigned int m1_local = 1 - m_lo;
    const unsigned int ig0 = idxyz + slab*nl*m0_local;
    const unsigned int ig1 = idxyz + slab*nl*m1_local;
    const float b_s = kperp2[idxyz] * sp.rho2;
    const float bI = jperpbar ? bmagInv[idz] : 0.f;
    cuComplex density = nbar[idxyz];
    cuComplex perpendicular = jperpbar ? jperpbar[idxyz] : make_cuComplex(0.f, 0.f);
    cuComplex parallel = jparbar ? jparbar[idxyz] : make_cuComplex(0.f, 0.f);
    float Jm1 = 0.f;
    JflrRecurrence r(b_s);
    for (unsigned int l = 0; l < nl; l++) {
      const cuComplex g0 = g[ig0 + slab*l];
      if (l > 0) r.step(l);
      const float J = r.value();
      density = density + J * g0 * sp.nz;
      if (jperpbar) perpendicular = perpendicular + JFLR_B(J, Jm1) * bI*bI * g0 * sp.jperpfac;
      if (jparbar) parallel = parallel + J * g[ig1 + slab*l] * sp.jparfac;
      Jm1 = J;
    }
    nbar[idxyz] = density;
    if (jperpbar) jperpbar[idxyz] = perpendicular;
    if (jparbar) jparbar[idxyz] = parallel;
  }
}

__global__ void qneut(cuComplex* Phi, const cuComplex* nbar, const float* denom, float fphi)
{
  idXYZ; 
  
  if ( unmasked(idx, idy) && idz < nz) {
    unsigned int idxyz = get_idxyz(idx, idy, idz);
    
    Phi[idxyz] = fphi * nbar[idxyz] / denom[idxyz];    
  }
}

__global__ void ampere_apar(cuComplex* apar, cuComplex* jbar, float* denom, float fapar)
{
  idXYZ; 
  
  if ( unmasked(idx, idy) && idz < nz) {
    unsigned int idxyz = get_idxyz(idx, idy, idz);
    
    apar[idxyz] = fapar * jbar[idxyz] / denom[idxyz];
  }
}

__global__ void qneut_and_ampere_perp(cuComplex* Phi,
				      cuComplex* Bpar,
				      const cuComplex* SQ,
				      const cuComplex* SA, 
				      const float* QPhi,
				      const float* QB,
				      const float* APhi,
				      const float* AB,
				      const float fphi,
				      const float fbpar)
{
  idXYZ; 
  
  if ( unmasked(idx, idy) && idz < nz) {
    unsigned int idxyz = get_idxyz(idx, idy, idz);

    float denom = QPhi[idxyz]*AB[idxyz] - QB[idxyz]*APhi[idxyz]; 
    Phi[idxyz]  = fphi * (AB[idxyz]*SQ[idxyz] - QB[idxyz]*SA[idxyz])/denom;
    Bpar[idxyz]  = fbpar * (-APhi[idxyz]*SQ[idxyz] + QPhi[idxyz]*SA[idxyz])/denom;
  }
}

// compute qneutFacPhi  = sum_s z_s^2*n_s/tau_s*(1- sum_l J_l^2)
//         qneutFacBpar = -sum_s z_s*n_s*sum_l J_l*(J_l + J_{l-1})
//         ampereParFac = kperp2 + beta/2*sum_s z_s^2*n_s/m_s*sum_l J_l^2
//         amperePerpFacPhi  = beta/(2*B^2)*sum_s z_s*n_s*sum_l J_l*(J_l + J_{l-1})
//         amperePerpFacBpar = 1 + beta/(2*B^2)*sum_s n_s*t_s*sum_l (J_l + J_{l-1})^2
__global__ void sum_solverFacs(float* qneutFacPhi,
			       float* qneutFacBpar,
			       float* ampereParFac,
			       float* amperePerpFacPhi,
			       float* amperePerpFacBpar,
                               const float* kperp2,
			       const float* bmag,
			       const float* bmagInv,
			       const specie sp,
			       const float beta,
			       const bool first,
			       const float fapar,
			       const float fbpar,
			       bool long_wavelength_GK)
{
  idXYZ; 
  
  if ( unmasked(idx, idy) && idz < nz) {
    unsigned int idxyz = get_idxyz(idx, idy, idz);
        
    const float kperp2_ = kperp2[idxyz];
    float b_s;
    if (long_wavelength_GK) b_s = kperp2_ * sp.rho2_long_wavelength_GK;
    else b_s = kperp2_ * sp.rho2;

    float g0_s = 0.f;
    float g0_tail = 0.f; // sum_{l>=1} J_l^2
    float g01_s = 0.f;
    float g11_s = 0.f;
    for (int l=0; l < nl; l++) {
      const float Jl = Jflr(l, b_s);
      const float JlB = JflrB(l, b_s);
      g0_s += Jl*Jl;
      if (l > 0) g0_tail += Jl*Jl;
      g01_s += Jl*JlB;
      g11_s += JlB*JlB;
    }

    if (long_wavelength_GK) {
      qneutFacPhi[idxyz] += sp.nz*sp.zt * b_s;
    } else {
      // 1 - sum_l J_l^2 = (1 - J_0^2) - sum_{l>=1} J_l^2 with J_0^2 = exp(-b): -expm1f(-b) keeps full relative
      // precision as b -> 0, where 1 - g0_s cancels (relative error 4.6e-2 at b = 1e-6 in fp32; finding D25).
      qneutFacPhi[idxyz] += sp.nz*sp.zt * ( -expm1f(-b_s) - g0_tail );
    }

    if(fapar>0.) {
      // since kperp2 == kperp**2/B**2, need to multiply by bmag**2 to get kperp**2 for Ampere's law
      if (first) ampereParFac[idxyz] = kperp2_*bmag[idz]*bmag[idz]; 
      ampereParFac[idxyz] += sp.nz*sp.z/sp.mass*beta/2.f * g0_s ;
    }

    if(fbpar>0.) {
      qneutFacBpar[idxyz] += -sp.nz * g01_s;
      amperePerpFacPhi[idxyz] += sp.nz*beta/2.f * bmagInv[idz]*bmagInv[idz] * g01_s;
      if(first) amperePerpFacBpar[idxyz] = 1.;
      amperePerpFacBpar[idxyz] += sp.nt*beta/2.f * bmagInv[idz]*bmagInv[idz] * g11_s;
    }
  }
}


__global__ void qneutAdiab_part1(cuComplex* PhiAvgNum_tmp, const cuComplex* nbar,
				 const float* jacobian, const float* qneutDenom, float tau_fac)
{
  idXYZ; 
  
  if ( unmasked(idx, idy) && idz < nz) {
  
    unsigned int idxyz = get_idxyz(idx, idy, idz);
    float pfilter2 = qneutDenom[idxyz];
    
    PhiAvgNum_tmp[idxyz] = ( nbar[idxyz] / (tau_fac + pfilter2 ) ) * jacobian[idz];
  }
}


__global__ void qneutAdiab_part2(cuComplex* Phi,
				 const cuComplex* PhiAvgNum_tmp,
				 const cuComplex* nbar,
				 const float* PhiAvgDenom,
				 const float* qneutDenom,
				 float tau_fac,
				 float fphi)
{
  idXYZ; 
  
  if ( unmasked(idx, idy) && idz < nz) {

    unsigned int idxyz = get_idxyz(idx, idy, idz);
    unsigned int idxy  = idy + naky*idx;

    float pfilter2 = qneutDenom[idxyz];

    // flux-surface average <Phi>, nonzero only for zonal modes (ky = 0, kx != 0)
    cuComplex PhiAvg = make_cuComplex(0.f, 0.f);
    if (idy == 0 && idx != 0) {
      cuComplex PhiAvgNum_zSum = make_cuComplex(0.f, 0.f); // numerator of Eq. 3
      for (int i=0; i < nz; i++) PhiAvgNum_zSum = PhiAvgNum_zSum + PhiAvgNum_tmp[idxy + i*nakx*naky];
      PhiAvg = PhiAvgNum_zSum / PhiAvgDenom[idx]; // Eq. 3
    }

    Phi[idxyz].x = fphi * ( nbar[idxyz].x + tau_fac * PhiAvg.x ) / (tau_fac + pfilter2); // Eq 4
    Phi[idxyz].y = fphi * ( nbar[idxyz].y + tau_fac * PhiAvg.y ) / (tau_fac + pfilter2);
  }
}

__global__ void calc_phiavgdenom(float* PhiAvgDenom, const float* jacobian,
				 const float* qneutDenom, float tau_fac)
{   
  unsigned int idx = get_id1();
  unsigned int idy = 0;

  if ( unmasked(idx, idy)) {
  
    PhiAvgDenom[idx] = 0.;  
    
    for (unsigned int idz=0; idz < nz; idz++) {
      
      unsigned int idxyz = get_idxyz(idx, idy, idz);
      float pfilter2 = qneutDenom[idxyz];
      PhiAvgDenom[idx] = PhiAvgDenom[idx] + jacobian[idz] * pfilter2 / (tau_fac + pfilter2);
    }
  }
}

__global__ void add_source(cuComplex* f, const float source)
{
  idXYZ; 
  
  if ( unmasked(idx, idy) && idz < nz) {
    unsigned int idxyz = get_idxyz(idx, idy, idz);
    f[idxyz].x = f[idxyz].x + source;
  }
}

__global__ void qneutAdiab(cuComplex* Phi, const cuComplex* nbar,
			   const float* qneutDenom, float tau_fac, float fphi)
{
  idXYZ; 
  
  if ( unmasked(idx, idy) && idz < nz) {
    
    unsigned int idxyz = get_idxyz(idx, idy, idz);

    Phi[idxyz].x = fphi * ( nbar[idxyz].x / (tau_fac + qneutDenom[idxyz] ) );  
    Phi[idxyz].y = fphi * ( nbar[idxyz].y / (tau_fac + qneutDenom[idxyz] ) );  
  }
}

// i kz at point j = offset % n of the chain FFTs of a class (IkzChains); offset is the element's offset in the batch
// of chains
__device__ inline cuComplex i_kz_chain(const IkzChains* d, size_t offset)
{
  return make_cuComplex(0., d->kz[offset % d->n]);
}

// data: the class's IkzChains
__device__ void i_kzLinked(void *dataOut, size_t offset, cufftComplex element, void *data, void *sharedPtr)
{
  const IkzChains* d = (const IkzChains*) data;
  cuComplex Ikz = i_kz_chain(d, offset);
  float normalization = 1.f/d->n;
  ((cuComplex*)dataOut)[offset] = Ikz*element*normalization;
}

// JMH // note: to make NTFT version of functions related to grad_parallel, almost always just need to replace nLinks w nLinks/nz
// since NTFT treats nLinks as number of grid points in a chain, not number of nz segments in a chain

// data: the class's IkzChains (n = nLinks, the grid points of an NTFT chain)
__device__ void i_kzLinkedNTFT(void *dataOut, size_t offset, cufftComplex element, void *data, void *sharedPtr) // JMH
{
  const IkzChains* d = (const IkzChains*) data;
  cuComplex Ikz = i_kz_chain(d, offset);
  float normalization = 1.f/d->n;
  ((cuComplex*)dataOut)[offset] = Ikz*element*normalization;
}

__device__ void mkz2_Linked(void *dataOut, size_t offset, cufftComplex element, void *kzData, void *sharedPtr)
{
  // kz could instead be derived from offset/nLinks arithmetic rather than indexing kzData,
  // but that would require passing nLinks into the callback.
  float *kz = (float*) kzData;
  int nLinks = (int) lrintf(1.f/(zp*kz[1]));
  unsigned int idz = offset % (nz*nLinks);
  cuComplex Ikz = make_cuComplex(0., kz[idz]);
  float normalization = 1.f/(nz*nLinks);
  ((cuComplex*)dataOut)[offset] = Ikz*Ikz*element*normalization;
}

__device__ void mkz2_LinkedNTFT(void *dataOut, size_t offset, cufftComplex element, void *kzData, void *sharedPtr)
{
  float *kz = (float*) kzData;
  int nLinks = (int) lrintf(nz/(zp*kz[1]));
  unsigned int idz = offset % (nLinks);
  cuComplex Ikz = make_cuComplex(0., kz[idz]);
  float normalization = 1.f/nLinks;
  ((cuComplex*)dataOut)[offset] = Ikz*Ikz*element*normalization;
}

__device__ void zfts_Linked(void *dataOut, size_t offset, cufftComplex element, void *kzData, void *sharedPtr)
{
  float *kz  = (float*) kzData;
  int nLinks = (int) lrintf(1.f/(zp*kz[1]));
  float normalization = 1.f/(nz*nLinks);
  ((cuComplex*)dataOut)[offset] = element*normalization;
}

__device__ void zfts_LinkedNTFT(void *dataOut, size_t offset, cufftComplex element, void *kzData, void *sharedPtr)
{
  float *kz  = (float*) kzData;
  int nLinks = (int) lrintf(nz/(zp*kz[1]));
  float normalization = 1.f/nLinks;
  ((cuComplex*)dataOut)[offset] = element*normalization;
}

// hyperData of the two hyperz callbacks: the {nLinks, p_hyper_z} pair of the plan's own class (one pair per class).
__device__ void hyperkzLinked(void *dataOut, size_t offset, cufftComplex element, void *hyperData, void *sharedPtr)
{
  const int *data = (const int*) hyperData;
  int nLinks = data[0];
  int p_hyper_z = data[1];
  int nzL = nz*nLinks;
  unsigned int idz = offset % (nzL);
  float zpnLinv = 1.f/(zp*nLinks);

  float kz;
  if (idz < nzL/2+1) {
    kz = (float) idz * zpnLinv;
  } else {
    int idzs = idz-nzL;
    kz = (float) -idzs * zpnLinv;
  }
  float kzmax = (nzL/2 *zpnLinv);
  float hypkz = powf( fabsf(kz/kzmax), (float) p_hyper_z);

  float normalization = 1.f/nzL;
  ((cuComplex*)dataOut)[offset] = -hypkz*element*normalization;
}

// NTFT chain of nLinks grid points: wavenumber index j in (-nLinks/2, nLinks/2], kz = j*nz/(zp*nLinks), and
// |kz|/kz_max = 2|j|/nLinks with kz_max = nz/(2*zp), the z-grid Nyquist wavenumber (as in hyperkzLinked).
__device__ void hyperkzLinkedNTFT(void *dataOut, size_t offset, cufftComplex element, void *hyperData, void *sharedPtr)
{
  const int *data = (const int*) hyperData;
  int nLinks = data[0];
  int p_hyper_z = data[1];
  int idz = offset % nLinks;
  int j = (idz < nLinks/2+1) ? idz : idz - nLinks;
  float hypkz = powf(2.f*fabsf((float) j)/nLinks, (float) p_hyper_z);
  float normalization = 1.f/nLinks;
  ((cuComplex*)dataOut)[offset] = -hypkz*element*normalization;
}


__device__ void abs_kzLinked(void *dataOut, size_t offset, cufftComplex element, void *kzData, void *sharedPtr)
{
  float *kz = (float*) kzData;
  int nLinks = (int) lrintf(1.f/(zp*kz[1]));
  unsigned int idz = offset % (nz*nLinks);
  float normalization = 1.f/(nz*nLinks);
  ((cuComplex*)dataOut)[offset] = abs(kz[idz])*element*normalization;
}

__device__ void abs_kzLinkedNTFT(void *dataOut, size_t offset, cufftComplex element, void *kzData, void *sharedPtr)
{
  float *kz = (float*) kzData;
  int nLinks = (int) lrintf(nz/(zp*kz[1]));
  unsigned int idz = offset % (nLinks);
  float normalization = 1.f/nLinks;
  ((cuComplex*)dataOut)[offset] = abs(kz[idz])*element*normalization;
}

__global__ void init_kzLinked(float* kz, int nLinks, bool dealias_kz)
{
  int nzL = nz*nLinks;
  for (int i=0; i < nzL; i++) {
    if (i < nzL/2+1) {
      kz[i] = (float) i/(zp*nLinks);
    } else {
      kz[i] = (float) (i-nzL)/(zp*nLinks);
    }
    if (dealias_kz) {
      if (i > (nzL-1)/3 && i < nzL - (nzL-1)/3) {kz[i] = 0.0;}
    }
  }
}

__global__ void init_kzLinkedNTFT(float* kz, int nLinks, bool dealias_kz)
{
  int nzL = nLinks;
  for (int i=0; i < nzL; i++) {
    if (i < nzL/2+1) {
      kz[i] = (float) i*nz/(zp*nLinks);
    } else {
      kz[i] = (float) nz*(i-nzL)/(zp*nLinks);
    }
    if (dealias_kz) {
      if (i > (nzL-1)/3 && i < nzL - (nzL-1)/3) {kz[i] = 0.0;}
    }
  }
}

__device__ cufftCallbackStoreC  zfts_Linked_callbackPtr = zfts_Linked;
__device__ cufftCallbackStoreC  zfts_LinkedNTFT_callbackPtr = zfts_LinkedNTFT;
__device__ cufftCallbackStoreC   i_kzLinked_callbackPtr = i_kzLinked;
__device__ cufftCallbackStoreC   i_kzLinkedNTFT_callbackPtr = i_kzLinkedNTFT;
__device__ cufftCallbackStoreC   hyperkzLinked_callbackPtr = hyperkzLinked;
__device__ cufftCallbackStoreC   hyperkzLinkedNTFT_callbackPtr = hyperkzLinkedNTFT;
__device__ cufftCallbackStoreC  mkz2_Linked_callbackPtr = mkz2_Linked;
__device__ cufftCallbackStoreC  mkz2_LinkedNTFT_callbackPtr = mkz2_LinkedNTFT;
__device__ cufftCallbackStoreC abs_kzLinked_callbackPtr = abs_kzLinked;
__device__ cufftCallbackStoreC abs_kzLinkedNTFT_callbackPtr = abs_kzLinkedNTFT;

__global__ void ikzLinked_kernel(cuComplex* __restrict__ G_linked, 
		          const float* __restrict__ kzLinked,
			  const int nLinks, const int nChains, const int nMoms, const float norm)
{
  unsigned int idz  = get_id1();
  unsigned int idlm = get_id3();
  if (idz < nz && idlm < nMoms) {
    for (const unsigned int idk : grid_stride_range_y(nLinks*nChains)) {
      unsigned int idlink = idz + nz*(idk + nLinks*nChains*idlm);
      unsigned int idp = idk % nLinks;
      float kz = kzLinked[idz + nz*idp];
      cuComplex ikz = make_cuComplex(0, kz);
      G_linked[idlink] = G_linked[idlink]*ikz*norm;
    }
  }
}

__global__ void abskzLinked_kernel(cuComplex* __restrict__ G_linked, 
		          const float* __restrict__ kzLinked,
			  const int nLinks, const int nChains, const int nMoms, const float norm)
{
  unsigned int idz  = get_id1();
  unsigned int idlm = get_id3();
  if (idz < nz && idlm < nMoms) {
    for (const unsigned int idk : grid_stride_range_y(nLinks*nChains)) {
      unsigned int idlink = idz + nz*(idk + nLinks*nChains*idlm);
      unsigned int idp = idk % nLinks;
      float kz = abs(kzLinked[idz + nz*idp]);
      G_linked[idlink] = G_linked[idlink]*kz*norm;
    }
  }
}

__global__ void mkz2Linked_kernel(cuComplex* __restrict__ G_linked, 
		          const float* __restrict__ kzLinked,
			  const int nLinks, const int nChains, const int nMoms, const float norm)
{
  unsigned int idz  = get_id1();
  unsigned int idlm = get_id3();
  if (idz < nz && idlm < nMoms) {
    for (const unsigned int idk : grid_stride_range_y(nLinks*nChains)) {
      unsigned int idlink = idz + nz*(idk + nLinks*nChains*idlm);
      unsigned int idp = idk % nLinks;
      float kz = kzLinked[idz + nz*idp];
      G_linked[idlink] = -G_linked[idlink]*kz*kz*norm;
    }
  }
}

__global__ void hyperkzLinked_kernel(cuComplex* __restrict__ G_linked, 
		          const float* __restrict__ kzLinked,
			  const int nLinks, const int nChains, const int nMoms, const float norm, const int p_hyper_z)
{
  unsigned int idz  = get_id1();
  unsigned int idlm = get_id3();
  if (idz < nz && idlm < nMoms) {
    for (const unsigned int idk : grid_stride_range_y(nLinks*nChains)) {
      unsigned int idlink = idz + nz*(idk + nLinks*nChains*idlm);
      unsigned int idp = idk % nLinks;
      float kz = kzLinked[idz + nz*idp];
      float kzmax = nz/(2.f*zp); // z-grid Nyquist wavenumber; nz/zp/2 truncated when zp does not divide nz
      float hypkz = powf( fabsf(kz/kzmax), p_hyper_z);
      G_linked[idlink] = -G_linked[idlink]*hypkz*norm;
    }
  }
}

__global__ void linkedCopy(const cuComplex* __restrict__ G,
			   cuComplex* __restrict__ G_linked,
			   int nLinks,
			   int nChains,
			   const int* __restrict__ ikx,
			   const int* __restrict__ iky,
			   int nMoms, float scalar)
{
  unsigned int idz  = get_id1();
  unsigned int idlm = get_id3();

  // idk = p + nLinks*n
  if (idz < nz && idlm < nMoms) {
    for (const unsigned int idk : grid_stride_range_y(nLinks*nChains)) {
      unsigned int idlink = idz + nz*(idk + nLinks*nChains*idlm);
      const int iakx = fft_kx_to_compact_kx(ikx[idk], nx, nakx);
      unsigned int globalIdx = iky[idk] + naky*(iakx + nakx*(idz + nz*idlm));
      // NRM: seems hopeless to make these accesses coalesced. how bad is it?
      G_linked[idlink] = G[globalIdx]*scalar;
    }
  }
}

__global__ void __launch_bounds__(512) linkedCopyBackAll(cuComplex* G_linked[],
			       cuComplex* __restrict__ G,
			       const int* __restrict__ p_map,
			       const int* __restrict__ n_map,
			       const int* __restrict__ c_map,
			       const int* __restrict__ nLinks_map,
			       const int* __restrict__ nChains_map,
			       int nMoms)
{

  unsigned int idy = get_id1();
  unsigned int idx = get_id2();
  if (unmasked(idx, idy)) {
    unsigned int idxy = idy + naky*idx;
    for (const unsigned int idzlm : grid_stride_range_z(nz*nMoms)) {
      unsigned int idz = idzlm % nz;
      unsigned int idlm = idzlm / nz;
      unsigned int globalIdx = idy + naky*(idx + nakx*idzlm);

      int idlink = idz + nz*(p_map[idxy] + nLinks_map[idxy]*(n_map[idxy] + nChains_map[idxy]*idlm));
      unsigned int c = c_map[idxy];
      G[globalIdx] = G_linked[c][idlink];
    }
  }
}

// The end-damping profile of a twist-and-shift chain at point idzp = z + nz p of a chain of n_links links, for
// scatter_damp_linked and damp_ends_nu_linked (the profile cached in ChainGridPoint::damp_nu): the statements of
// dampEnds_linked, which computed it per element and per stage until B3.
// width = width of damping region in number of grid points.
// The original default was to damp over 1/8 of the extended domain on either side;
// it is now set from the damp_ends_widthfrac input.
// A short chain would otherwise divide 0/0 below. The guard is the one in damp_ends_profile_ntft, but the profile
// stays the stock linked one, which unlike NTFT's is not symmetric: the last point of a chain has x = 1/width,
// so with width 1 only the first point is damped.
// Historically the damping rate was a physical rate 5*vmax/L with
// L = 2*pi*zp*nLinks*widthfrac; it is now set from damp_ends_amp/dt instead.
__device__ __forceinline__ float damp_ends_profile(unsigned int idzp, unsigned int nLinks, float widthfrac)
{
  float nu = 0.;
  int width = (int) (nz*nLinks*widthfrac);
  if (width == 0) width = 1;
  if (idzp <= width ) {
    float x = ((float) idzp)/width;
    nu = 1 - 2*x*x/(1+x*x*x*x);
  } else if (idzp >= nz*nLinks-width) {
    float x = ((float) nz*nLinks-idzp)/width;
    nu = 1 - 2*x*x/(1+x*x*x*x);
  }
  return nu;
}

// Amp: float, the amplitude itself, or const float*, where it is in device memory (the template keeps the by-value
// kernel's code as it was: the body stays in the kernel, with its parameters' __restrict__)
template <class Amp>
__global__ void __launch_bounds__(512) scatter_damp_linked(cuComplex* const* G_linked,
                                                          cuComplex* __restrict__ GRhs,
                                                          const cuComplex* __restrict__ G,
                                                          const cuComplex* __restrict__ phi,
                                                          const cuComplex* __restrict__ apar,
                                                          const cuComplex* __restrict__ bpar,
                                                          const float* __restrict__ kperp2,
                                                          const specie sp,
                                                          const int* __restrict__ p_map,
                                                          const int* __restrict__ n_map,
                                                          const int* __restrict__ c_map,
                                                          const int* __restrict__ nLinks_map,
                                                          const int* __restrict__ nChains_map,
                                                          int nMoms, bool accumulate, float widthfrac, Amp amp_arg)
{
  const float amp = coef_value(amp_arg);
  unsigned int idy = get_id1();
  unsigned int idx = get_id2();
  if (unmasked(idx, idy)) {
    unsigned int idxy = idy + naky*idx;
    for (const unsigned int idzlm : grid_stride_range_z(nz*nMoms)) {
      unsigned int idz = idzlm % nz;
      unsigned int idlm = idzlm / nz;
      unsigned int globalIdx = idy + naky*(idx + nakx*idzlm);

      int idlink = idz + nz*(p_map[idxy] + nLinks_map[idxy]*(n_map[idxy] + nChains_map[idxy]*idlm));
      cuComplex v = G_linked[c_map[idxy]][idlink];
      if (accumulate) v = GRhs[globalIdx] + v;
      // only the ends of non-zonal (ky > 0) chains are damped, and G and the fields are read only where nu != 0
      const float nu = idy > 0 ? damp_ends_profile(idz + nz*p_map[idxy], nLinks_map[idxy], widthfrac) : 0.f;
      if (nu != 0.f) {
        unsigned int idl = idlm % nl;
        unsigned int idm = idlm / nl;
        unsigned int idxyz = idy + naky*(idx + nakx*idz);
        const float b_ = kperp2[idxyz] * sp.rho2;
        // h = g' + phi*FM - vpar*Apar*FM, as chain_grid_tail
        const cuComplex H_ = h_moment(G[globalIdx], idm + m_lo, idl, b_, idxyz, phi, apar, bpar, sp.zt, sp.vt);
        v = v - nu*amp*H_;
      }
      GRhs[globalIdx] = v;
    }
  }
}

template __global__ void scatter_damp_linked<float>(cuComplex* const*, cuComplex*, const cuComplex*, const cuComplex*,
                                                    const cuComplex*, const cuComplex*, const float*, const specie,
                                                    const int*, const int*, const int*, const int*, const int*, int,
                                                    bool, float, float);
template __global__ void scatter_damp_linked<const float*>(cuComplex* const*, cuComplex*, const cuComplex*,
                                                           const cuComplex*, const cuComplex*, const cuComplex*,
                                                           const float*, const specie, const int*, const int*,
                                                           const int*, const int*, const int*, int, bool, float,
                                                           const float*);

__global__ void __launch_bounds__(256) linkedCopyBackAll_coalesced(cuComplex* const* G_linked,
                                                                   cuComplex* __restrict__ G,
                                                                   const int* __restrict__ p_map,
                                                                   const int* __restrict__ n_map,
                                                                   const int* __restrict__ c_map,
                                                                   const int* __restrict__ nLinks_map,
                                                                   const int* __restrict__ nChains_map,
                                                                   int nMoms)
{
  const unsigned int k   = get_id1();
  const unsigned int idz = get_id2();
  const unsigned int nk  = static_cast<unsigned int>(naky * nakx);
  if (k > 0u && k < nk && idz < static_cast<unsigned int>(nz)) {
    const ChainLine line = chain_line(nz, p_map[k], nLinks_map[k], n_map[k], nChains_map[k]);
    const cuComplex* __restrict__ chain = G_linked[c_map[k]] + line.offset;
    const size_t idxyz = static_cast<size_t>(k) + static_cast<size_t>(nk) * idz;
    const size_t grid_stride = static_cast<size_t>(nk) * nz;
    for (const unsigned int idlm : grid_stride_range_z(nMoms)) {
      G[idxyz + grid_stride * idlm] = chain[chain_word(line, idz, idlm)];
    }
  }
}

template <class Amp>
__global__ void __launch_bounds__(256) scatter_damp_linked_coalesced(cuComplex* const* G_linked,
                                                                     cuComplex* __restrict__ GRhs,
                                                                     const cuComplex* __restrict__ G,
                                                                     const cuComplex* __restrict__ phi,
                                                                     const cuComplex* __restrict__ apar,
                                                                     const cuComplex* __restrict__ bpar,
                                                                     const float* __restrict__ kperp2,
                                                                     const specie sp,
                                                                     const int* __restrict__ p_map,
                                                                     const int* __restrict__ n_map,
                                                                     const int* __restrict__ c_map,
                                                                     const int* __restrict__ nLinks_map,
                                                                     const int* __restrict__ nChains_map,
                                                                     int nMoms, bool accumulate, float widthfrac,
                                                                     Amp amp_arg)
{
  const float amp = coef_value(amp_arg);
  const unsigned int k   = get_id1();
  const unsigned int idz = get_id2();
  const unsigned int nk  = static_cast<unsigned int>(naky * nakx);
  if (k > 0u && k < nk && idz < static_cast<unsigned int>(nz)) {
    const unsigned int idy = k % naky;
    const int p = p_map[k];
    const int nLinks = nLinks_map[k];
    const ChainLine line = chain_line(nz, p, nLinks, n_map[k], nChains_map[k]);
    const cuComplex* __restrict__ chain = G_linked[c_map[k]] + line.offset;
    const unsigned int idxyz = k + nk * idz;
    const size_t grid_stride = static_cast<size_t>(nk) * nz;
    // only the ends of non-zonal (ky > 0) chains are damped, and G and the fields are read only where nu != 0
    const float nu = idy > 0u ? damp_ends_profile(idz + static_cast<unsigned int>(nz * p), nLinks, widthfrac) : 0.f;
    const float nu_amp = nu * amp;
    const bool has_damp = (nu != 0.f);
    const int m0_end = m_lo == 0 ? nl : 0;
    const int m1_end = m_lo <= 1 ? (2 - m_lo) * nl : 0;
    for (const unsigned int idlm : grid_stride_range_z(nMoms)) {
      const size_t globalIdx = static_cast<size_t>(idxyz) + grid_stride * idlm;
      cuComplex v = chain[chain_word(line, idz, idlm)];
      if (accumulate) v = GRhs[globalIdx] + v;
      if (has_damp) {
        cuComplex H_ = G[globalIdx];
        if (static_cast<int>(idlm) < m1_end) {
          const int m = static_cast<int>(idlm) < m0_end ? 0 : 1;
          const int l = static_cast<int>(idlm) - (m - m_lo) * nl;
          const float b_ = kperp2[idxyz] * sp.rho2;
          // h = g' + phi*FM - vpar*Apar*FM, as chain_grid_tail
          H_ = h_moment(H_, m, l, b_, idxyz, phi, apar, bpar, sp.zt, sp.vt);
        }
        v = v - nu_amp * H_;
      }
      GRhs[globalIdx] = v;
    }
  }
}

template __global__ void scatter_damp_linked_coalesced<float>(cuComplex* const*, cuComplex*, const cuComplex*,
                                                              const cuComplex*, const cuComplex*, const cuComplex*,
                                                              const float*, const specie, const int*, const int*,
                                                              const int*, const int*, const int*, int, bool, float,
                                                              float);
template __global__ void scatter_damp_linked_coalesced<const float*>(cuComplex* const*, cuComplex*, const cuComplex*,
                                                                     const cuComplex*, const cuComplex*,
                                                                     const cuComplex*, const float*, const specie,
                                                                     const int*, const int*, const int*, const int*,
                                                                     const int*, int, bool, float, const float*);

__global__ void __launch_bounds__(256) linkedAccumulateBackAll_coalesced(cuComplex* const* G_linked,
                                                                         cuComplex* __restrict__ G,
                                                                         const int* __restrict__ p_map,
                                                                         const int* __restrict__ n_map,
                                                                         const int* __restrict__ c_map,
                                                                         const int* __restrict__ nLinks_map,
                                                                         const int* __restrict__ nChains_map,
                                                                         int nMoms,
                                                                         float scale)
{
  const unsigned int k   = get_id1();
  const unsigned int idz = get_id2();
  const unsigned int nk  = static_cast<unsigned int>(naky * nakx);
  if (k > 0u && k < nk && idz < static_cast<unsigned int>(nz)) {
    const ChainLine line = chain_line(nz, p_map[k], nLinks_map[k], n_map[k], nChains_map[k]);
    const cuComplex* __restrict__ chain = G_linked[c_map[k]] + line.offset;
    const size_t idxyz = static_cast<size_t>(k) + static_cast<size_t>(nk) * idz;
    const size_t grid_stride = static_cast<size_t>(nk) * nz;
    for (const unsigned int idlm : grid_stride_range_z(nMoms)) {
      const size_t globalIdx = idxyz + grid_stride * idlm;
      G[globalIdx] = G[globalIdx] + scale * chain[chain_word(line, idz, idlm)];
    }
  }
}

__global__ void __launch_bounds__(512) linkedAccumulateBackAll(cuComplex* G_linked[],
                                     cuComplex* __restrict__ G,
                                     const int* __restrict__ p_map,
                                     const int* __restrict__ n_map,
                                     const int* __restrict__ c_map,
                                     const int* __restrict__ nLinks_map,
                                     const int* __restrict__ nChains_map,
                                     int nMoms,
                                     float scale)
{

  unsigned int idy = get_id1();
  unsigned int idx = get_id2();
  if (unmasked(idx, idy)) {
    unsigned int idxy = idy + naky*idx;
    for (const unsigned int idzlm : grid_stride_range_z(nz*nMoms)) {
      unsigned int idz = idzlm % nz;
      unsigned int idlm = idzlm / nz;
      unsigned int globalIdx = idy + naky*(idx + nakx*idzlm);

      unsigned int idlink = idz + nz*(p_map[idxy] + nLinks_map[idxy]*(n_map[idxy] + nChains_map[idxy]*idlm));
      unsigned int c = c_map[idxy];
      G[globalIdx] = G[globalIdx] + scale*G_linked[c][idlink];
    }
  }
}

__global__ void linkedCopyNTFT(const cuComplex* __restrict__ G, cuComplex* __restrict__ G_linked,
			   int nLinks, int nChains, const int* __restrict__ ikx, const int* __restrict__ iky, int nMoms)
{

    unsigned int idp  = get_id1(); // NTFT grid point number in chain
    unsigned int idn  = get_id2(); // NTFT chain number in class
    unsigned int idlm = get_id3();
   
    // changed nLinks -> 1 for different nns
    if (idp < nLinks && idn < nChains && idlm < nMoms) {
      
      int idpn = idp + nLinks * idn;
      // pull out compact iakx and idz indices
      int iakx = ikx[idpn] % nakx;
      int idz = ikx[idpn] / nakx;
      unsigned int idlink = idp + nLinks * (idn + nChains * idlm);
      unsigned int globalIdx = iky[idpn] + naky*(iakx + nakx * (idz + nz * idlm));
      
     
      G_linked[idlink] = G[globalIdx];
    }
  }

__global__ void linkedCopyBackNTFT(const cuComplex* __restrict__ G_linked, cuComplex* __restrict__ G,
			       int nLinks, int nChains, const int* __restrict__ ikx, const int* __restrict__ iky, int nMoms)
{
  
  unsigned int idp  = get_id1(); // NTFT grid point number in chain
  unsigned int idn  = get_id2(); // NTFT chain number in class
  unsigned int idlm = get_id3();
  
  if (idp < nLinks && idn < nChains && idlm < nMoms) {
      
      int idpn = idp + nLinks * idn;
      
      // pull out compact iakx and idz indices
      int iakx = ikx[idpn] % nakx;
      int idz = ikx[idpn] / nakx;
      
      unsigned int idlink = idp + nLinks * (idn + nChains * idlm);
      unsigned int globalIdx = iky[idpn] + naky*(iakx + nakx * (idz + nz * idlm));
      
      G[globalIdx] = G_linked[idlink];
  }
}

__global__ void linkedAccumulateBackNTFT(const cuComplex* __restrict__ G_linked,
                                     cuComplex* __restrict__ G,
                                     int nLinks,
                                     int nChains,
                                     const int* __restrict__ ikx,
                                     const int* __restrict__ iky,
                                     int nMoms,
                                     float scale)
{
  unsigned int idp  = get_id1(); // NTFT grid point number in chain
  unsigned int idn  = get_id2(); // NTFT chain number in class
  unsigned int idlm = get_id3();
  
  if (idp < nLinks && idn < nChains && idlm < nMoms) {
      
      int idpn = idp + nLinks * idn;
      
      // pull out compact iakx and idz indices
      int iakx = ikx[idpn] % nakx;
      int idz = ikx[idpn] / nakx;
      
      unsigned int idlink = idp + nLinks * (idn + nChains * idlm);
      unsigned int globalIdx = iky[idpn] + naky*(iakx + nakx * (idz + nz * idlm));
      
      G[globalIdx] = G[globalIdx] + scale*G_linked[idlink];
  }
}

// The end-damping profile of an NTFT chain at point idzl of a chain of nLinks grid points: dampEnds_linkedNTFT's
// statements, which ran per element and per stage before the profile was cached in ChainGridPoint::damp_nu (B3).
// width = width of damping region in number of grid points; set to widthfrac of the chain on either side.
__device__ __forceinline__ float damp_ends_profile_ntft(unsigned int idzl, int nLinks, float widthfrac)
{
    float nu = 0.;
    int width = (int) nLinks * widthfrac;  
    if (width == 0) width = 1; //sometimes links are less than 1/widthfrac long in NTFT, this makes sure we don't get divide by zero errors
    
    if (idzl < width ) {
      float x = ((float) idzl)/width;
      nu = 1 - 2*x*x/(1+x*x*x*x);
    } else if (idzl > nLinks-width-1) {
      float x = ((float) nLinks-idzl-1)/width;
      nu = 1 - 2*x*x/(1+x*x*x*x);
    }
    return nu;
}

// hyperdiff's coefficient D_hyper ((kx^2 + ky^2)/(kx_max^2 + ky_max^2))^nu_hyper at the compact (kx, ky) grid point
// (idx, idy): the one text of it for hyperdiff and chain_grid_tail
__device__ __forceinline__ float hyperdiff_coefficient(const float* kx, const float* ky, unsigned int idx,
                                                       unsigned int idy, float nu_hyper, float D_hyper)
{
  float kxmax = kx[(nx-1)/3];
  float kymax = ky[(ny-1)/3];
  const float kx_val = kx[compact_kx_to_fft_kx(static_cast<int>(idx), nx, nakx)];
  return D_hyper*powf((kx_val*kx_val + ky[idy]*ky[idy])/(kxmax*kxmax + kymax*kymax), nu_hyper);
}

__global__ void damp_ends_nu_linked(ChainGridPoint* points, const int* __restrict__ p_map,
                                    const int* __restrict__ nLinks_map, float widthfrac, unsigned int z0)
{
  unsigned int idy = get_id1();
  unsigned int idx = get_id2();
  unsigned int idz = get_id3() + z0;
  // only damp ends of non-zonal (ky>0) modes, since ky=0 modes should be periodic
  if (unmasked(idx, idy) && idy > 0 && idz < nz) {
    unsigned int idxy = idy + naky*idx;
    points[get_idxyz(idx, idy, idz)].damp_nu = damp_ends_profile(idz + nz*p_map[idxy], nLinks_map[idxy], widthfrac);
  }
}

// NOTE: in the linked/NTFT chain arrays, ikxLinked/ikyLinked hold grid *indices*, not k values,
// despite the names. (grad_parallel_linked reuses the kx/ky arrays to carry index values.)
__global__ void damp_ends_nu_ntft(ChainGridPoint* points, int nLinks, int nChains, const int* __restrict__ ikx,
                                  const int* __restrict__ iky, float widthfrac)
{
  unsigned int idp = get_id1();
  unsigned int idn = get_id2();
  if (idp < nLinks && idn < nChains) {
    int idpn = idp + nLinks * idn;
    // pull out compact iakx and idz indices
    int iakx = ikx[idpn] % nakx;
    int idz = ikx[idpn] / nakx;
    points[compact_idx(iky[idpn], iakx, idz, naky, nakx)].damp_nu = damp_ends_profile_ntft(idp, nLinks, widthfrac);
  }
}

// Tail: ChainGridTail, or ChainGridTailAt (its amp in device memory); the template keeps the by-value kernel's code as
// it was (the body stays in the kernel)
__device__ __forceinline__ ChainGridTail tail_value(const ChainGridTail& t) { return t; }
__device__ __forceinline__ ChainGridTail tail_value(const ChainGridTailAt& t)
{
  ChainGridTail v = t.tail;
  v.amp = *t.amp;
  return v;
}

template <class Tail>
__global__ void __launch_bounds__(512) chain_grid_tail(const ChainGridPoint* __restrict__ points, const Tail tail,
                                                      const cuComplex* __restrict__ g,
                                                      const cuComplex* __restrict__ phi,
                                                      const cuComplex* __restrict__ apar,
                                                      const cuComplex* __restrict__ bpar,
                                                      const float* __restrict__ kperp2, const specie sp, int nMoms,
                                                      cuComplex* __restrict__ rhs)
{
  const ChainGridTail t = tail_value(tail);
  unsigned int idy = get_id1();
  unsigned int idx = get_id2();
  // the chain points: the unmasked (ky, kx) and (0, 0)
  const bool unmasked_xy = unmasked(idx, idy);
  if (!unmasked_xy && !(idx == 0 && idy == 0)) return;

  // hyperdiff's coefficient, which depends on (kx, ky) only
  const bool hyper = t.hyper && unmasked_xy;
  float Dfac = 0.f;
  if (hyper) Dfac = hyperdiff_coefficient(t.kx, t.ky, idx, idy, t.p_hyper, t.D_hyper);
  // note: only damp ends of non-zonal (ky>0) modes, since ky=0 modes should be periodic
  const bool damp = t.damp && idy > 0;

  for (const unsigned int idzlm : grid_stride_range_z(nz*nMoms)) {
    unsigned int idz = idzlm % nz;
    unsigned int idlm = idzlm / nz;
    unsigned int globalIdx = get_idxyz(idx, idy, idzlm);
    unsigned int idxyz = get_idxyz(idx, idy, idz);
    const ChainGridPoint point = points[idxyz];
    const bool chains = point.line != nullptr && static_cast<int>(idlm) >= t.chains_first;
    if (!chains && !hyper && !damp) continue;

    cuComplex v;
    if (chains) {
      if (t.accumulate) {
        v = rhs[globalIdx] + t.scale*point.line[point.stride*idlm];
      } else {
        v = point.line[point.stride*idlm];
      }
    } else {
      v = rhs[globalIdx];
    }
    if (hyper) v = v - Dfac * g[globalIdx];
    if (damp) {
      unsigned int idl = idlm % nl;
      unsigned int idm = idlm / nl;
      const float b_ = kperp2[idxyz] * sp.rho2;
      // the quantity we want to damp is h = g' + phi*FM - vpar*Apar*FM, so we need to adjust m=0 and m=1 with fields
      const cuComplex H_ = h_moment(g[globalIdx], idm + m_lo, idl, b_, idxyz, phi, apar, bpar, sp.zt, sp.vt);
      v = v - point.damp_nu*t.amp*H_;
    }
    rhs[globalIdx] = v;
  }
}

template __global__ void chain_grid_tail<ChainGridTail>(const ChainGridPoint*, const ChainGridTail, const cuComplex*,
                                                        const cuComplex*, const cuComplex*, const cuComplex*,
                                                        const float*, const specie, int, cuComplex*);
template __global__ void chain_grid_tail<ChainGridTailAt>(const ChainGridPoint*, const ChainGridTailAt, const cuComplex*,
                                                          const cuComplex*, const cuComplex*, const cuComplex*,
                                                          const float*, const specie, int, cuComplex*);

template <class Tail>
__global__ void __launch_bounds__(256) chain_grid_tail_coalesced(const ChainGridPoint* __restrict__ points,
                                                                 const Tail tail,
                                                                 const cuComplex* __restrict__ g,
                                                                 const cuComplex* __restrict__ phi,
                                                                 const cuComplex* __restrict__ apar,
                                                                 const cuComplex* __restrict__ bpar,
                                                                 const float* __restrict__ kperp2, const specie sp,
                                                                 int nMoms, cuComplex* __restrict__ rhs)
{
  const ChainGridTail t = tail_value(tail);
  const unsigned int k   = get_id1();
  const unsigned int idz = get_id2();
  const unsigned int nk  = static_cast<unsigned int>(naky * nakx);
  if (k >= nk || idz >= static_cast<unsigned int>(nz)) return;
  const unsigned int idy = k % naky;
  const unsigned int idx = k / naky;
  // the chain points: the unmasked (ky, kx) and (0, 0)
  const bool unmasked_xy = (k > 0u);

  // hyperdiff's coefficient, which depends on (kx, ky) only
  const bool hyper = t.hyper && unmasked_xy;
  float Dfac = 0.f;
  if (hyper) Dfac = hyperdiff_coefficient(t.kx, t.ky, idx, idy, t.p_hyper, t.D_hyper);
  // note: only damp ends of non-zonal (ky>0) modes, since ky=0 modes should be periodic
  const bool damp = t.damp && idy > 0u;

  const unsigned int idxyz = k + nk * idz;
  const ChainGridPoint point = points[idxyz];
  const bool has_line = point.line != nullptr;
  if (!has_line && !hyper && !damp) return;

  const float nu_amp = damp ? (point.damp_nu * t.amp) : 0.f;
  const size_t grid_stride = static_cast<size_t>(nk) * nz;
  const int m0_end = m_lo == 0 ? nl : 0;
  const int m1_end = m_lo <= 1 ? (2 - m_lo) * nl : 0;

  for (const unsigned int idlm : grid_stride_range_z(nMoms)) {
    const bool chains = has_line && static_cast<int>(idlm) >= t.chains_first;
    if (!chains && !hyper && !damp) continue;
    const size_t globalIdx = static_cast<size_t>(idxyz) + grid_stride * idlm;

    cuComplex v;
    if (chains) {
      if (t.accumulate) {
        v = rhs[globalIdx] + t.scale * point.line[static_cast<size_t>(point.stride) * idlm];
      } else {
        v = point.line[static_cast<size_t>(point.stride) * idlm];
      }
    } else {
      v = rhs[globalIdx];
    }
    if (hyper) v = v - Dfac * g[globalIdx];
    if (damp) {
      cuComplex H_ = g[globalIdx];
      if (static_cast<int>(idlm) < m1_end) {
        const int m = static_cast<int>(idlm) < m0_end ? 0 : 1;
        const int l = static_cast<int>(idlm) - (m - m_lo) * nl;
        const float b_ = kperp2[idxyz] * sp.rho2;
        // the quantity we want to damp is h = g' + phi*FM - vpar*Apar*FM, so we need to adjust m=0 and m=1 with fields
        H_ = h_moment(H_, m, l, b_, idxyz, phi, apar, bpar, sp.zt, sp.vt);
      }
      v = v - nu_amp * H_;
    }
    rhs[globalIdx] = v;
  }
}

template __global__ void chain_grid_tail_coalesced<ChainGridTail>(const ChainGridPoint*, const ChainGridTail,
                                                                  const cuComplex*, const cuComplex*,
                                                                  const cuComplex*, const cuComplex*,
                                                                  const float*, const specie, int, cuComplex*);
template __global__ void chain_grid_tail_coalesced<ChainGridTailAt>(const ChainGridPoint*, const ChainGridTailAt,
                                                                    const cuComplex*, const cuComplex*,
                                                                    const cuComplex*, const cuComplex*,
                                                                    const float*, const specie, int, cuComplex*);

// rhs plus the parallel streaming term of global Hermite moment m at one (ky, kx, z, l): g_{m+1} and g_{m-1} at element
// indices mp1 and mm1 of g (G() of the species; zero beyond the global moments), and the fields there for the m = 0, 1,
// 2 terms. streaming_rhs and streaming_rhs_linked both evaluate the term here.
__device__ __forceinline__ cuComplex streaming_term(cuComplex rhs, const cuComplex* __restrict__ g, int m, int mp1,
                                                    int mm1, unsigned int l, cuComplex phi_, cuComplex apar_,
                                                    cuComplex bpar_, float b_s, float zt_, float vt_, float gradpar)
{
  cuComplex gmp1 = make_cuComplex(0.,0.);
  cuComplex gmm1 = make_cuComplex(0.,0.);
  if(m>0) gmm1 = g[mm1];
  if(m<nm_glob-1) gmp1 = g[mp1];

  rhs = rhs -vt_ * (sqrtf(m+1)*gmp1 + sqrtf(m)*gmm1) * gradpar;

  // field terms
  if(m == 1) rhs = rhs - Jflr(l, b_s) * phi_ * zt_ * vt_ * gradpar
               - JflrB(l, b_s) * bpar_ * vt_ * gradpar; // m = 1 has Phi & Bpar terms
  // the following Apar terms are only needed in the formulation without dA/dt
  if(m == 0) rhs = rhs + Jflr(l, b_s) * apar_ * zt_ * vt_ * vt_ * gradpar; // m = 0 has Apar term
  if(m == 2) rhs = rhs + sqrtf(2.) * Jflr(l, b_s) * apar_ * zt_ * vt_ * vt_ * gradpar; // m = 2 has Apar term
  return rhs;
}

__global__ void __launch_bounds__(512) streaming_rhs(const cuComplex* __restrict__ g,
			      const cuComplex* __restrict__ phi,
			      const cuComplex* __restrict__ apar,
			      const cuComplex* __restrict bpar,
			      const float* __restrict__ kperp2, 
			      const float gradpar,
			      const specie sp,
			      cuComplex* __restrict__ rhs_par)
{
  unsigned int idy  = get_id1();
  unsigned int idx  = get_id2();
  if (unmasked(idx, idy)) {
    for (const unsigned int idzl : grid_stride_range_z(nz*nl)) {
      unsigned int idz = idzl % nz;     
      unsigned int l   = idzl / nz;
      unsigned int idxyz = get_idxyz(idx, idy, idz);

      const cuComplex phi_  = phi[idxyz];
      const cuComplex apar_ = apar[idxyz];
      const cuComplex bpar_ = bpar[idxyz];

      const float b_s = sp.rho2 * kperp2[idxyz];
      const float zt_ = sp.zt;
      const float vt_ = sp.vt;
      int globalIdx;

      for (int m = m_lo; m < m_up; m++) {
        int m_local = m - m_lo;
        globalIdx = idy + naky*( idx + nakx*(idzl + nz*nl*(m_local)));	
        int mp1 = idy + naky*( idx + nakx*(idzl + nz*nl*(m_local+1)));
        int mm1 = idy + naky*( idx + nakx*(idzl + nz*nl*(m_local-1)));
        rhs_par[globalIdx] = streaming_term(rhs_par[globalIdx], g, m, mp1, mm1, l, phi_, apar_, bpar_, b_s, zt_, vt_, gradpar);
      }
    }
  }
}

__global__ void __launch_bounds__(256) streaming_rhs_linked(const cuComplex* __restrict__ g,
			      const cuComplex* __restrict__ phi,
			      const cuComplex* __restrict__ apar,
			      const cuComplex* __restrict__ bpar,
			      const float* __restrict__ kperp2,
			      const float gradpar,
			      const specie sp,
			      LinkedChainsOut out)
{
  const unsigned int k   = get_id1(); // chain point (map index)
  const unsigned int idz = get_id2();
  if (k < static_cast<unsigned int>(naky * nakx) && idz < static_cast<unsigned int>(nz)) {
    const unsigned int idy = k % naky, idx = k / naky;
    const ChainLine line = chain_line(nz, out.p_map[k], out.nLinks_map[k], out.n_map[k], out.nChains_map[k]);
    cuComplex* __restrict__ chain = out.G_linked[out.c_map[k]] + line.offset;
    // the term at the unmasked points; (0, 0) keeps the zero the caller gave GRhs, which linkedCopy gathered
    const bool streams = unmasked(idx, idy);
    const unsigned int idxyz = get_idxyz(idx, idy, idz);
    const cuComplex phi_  = phi[idxyz];
    const cuComplex apar_ = apar[idxyz];
    const cuComplex bpar_ = bpar[idxyz];
    const float b_s = sp.rho2 * kperp2[idxyz];
    const float zt_ = sp.zt;
    const float vt_ = sp.vt;

    for (const unsigned int idlm : grid_stride_range_z(nl*nm)) {
      const MomentLM lm = moment_lm(idlm, nl);
      const unsigned int l = lm.l;
      const int m_local = lm.m_local;
      const int m = m_local + m_lo;
      const unsigned int idzl = idz + nz*l;
      int mp1 = idy + naky*( idx + nakx*(idzl + nz*nl*(m_local+1)));
      int mm1 = idy + naky*( idx + nakx*(idzl + nz*nl*(m_local-1)));
      cuComplex rhs = make_cuComplex(0.f, 0.f);
      if (streams) rhs = streaming_term(rhs, g, m, mp1, mm1, l, phi_, apar_, bpar_, b_s, zt_, vt_, gradpar);
      chain[chain_word(line, idz, idlm)] = rhs;
    }
  }
}

// main kernel function for calculating RHS: shared body parameterized only by ElementsInFlight so both
// instantiations execute the exact same floating-point statements in one copy (0-ULP identical).
//   rhs_linear:      __launch_bounds__(256, 3), 3 elements in flight -> 79/80 registers, 0 spills (24 warps/SM; kept
//                    for one-wave linear grids and SMEM-limited shapes where 64 registers adds no resident warps).
//   rhs_linear_occ4: __launch_bounds__(256, 4), 2 elements in flight -> 64 registers (32 warps/SM on multi-wave
//                    nonlinear grids; B5 part 2 measured -8.4% on cyc and -12.3% on w7x on A100).
# define S_H(L, M) s_h[sidxyz + (sDimx)*(L) + (sDimx)*(sDimy)*(M)]
template <int ElementsInFlight, bool LazyBars, bool FuseHyper>
__device__ __forceinline__ void rhs_linear_body(const cuComplex* __restrict__ g,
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
                                                float qsf,
                                                const float* __restrict__ kx,
                                                float nu_hyper,
                                                float D_hyper)
{
  extern __shared__ cuComplex s_h[]; // aliased below by macro S_H, defined above
  
  const unsigned int idxyz = get_id1();
  const unsigned int idy = idxyz % naky; 
  const unsigned int idx = idxyz / naky % nakx;
  const unsigned int idz = idxyz / (nakx*naky);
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
    const cuComplex bpar_ = LazyBars ? make_cuComplex(0.f, 0.f) : bpar[idxyz];
  
    // all threads in a block will likely have same value of idz, so they will be reading same value of bgrad[idz].
    // if bgrad were in shared memory, would have bank conflicts.
    // no bank conflicts for reading from global memory though. 
    const float bmag_ = bmag[idz];
    const float bgrad_ = bgrad[idz];  
  
    // this is coalesced
    const cuComplex iky_ = make_cuComplex(0.f, ky[idy]); 

    unsigned int nR = naky * nakx * nz;
    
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

    // conservation terms (species-specific): with LazyBars (rhs_linear_occ4), defer uperp_bar (m == 0 only) and
    // t_bar (m == 0, 2 only) to their branches so they do not hold 4 registers live across the fill and stencil loops;
    // upar_bar stays hoisted to preserve exact m == 1 FMA contraction on sm_120.
    cuComplex upar_bar_  =  upar_bar[idxyz];
    cuComplex uperp_bar_ = LazyBars ? make_cuComplex(0.f, 0.f) : uperp_bar[idxyz];
    cuComplex t_bar_     = LazyBars ? make_cuComplex(0.f, 0.f) :     t_bar[idxyz];
    
    // read tile of g into shared mem: this thread's elements (sl, sm) = (threadIdx.y + i blockDim.y,
    // threadIdx.z + j blockDim.z), sl fastest, are filled one at a time in that order, while the g loads of the next
    // rhs_linear_elements_in_flight - 1 are already issued (g_ahead; the fill is bound by the latency of these loads)
    int nm_shared = nm+2*m_ghost;
    if(m_ghost==0) nm_shared+=4;
    int nl_shared = nl+2;
    int ghost = m_ghost==0 ? 2 : m_ghost;
    {
      const auto in_moments = [&](int sl, int sm) { const int l = sl-1, m = sm-ghost+m_lo; return !(m<0 || m>=nm_glob || l<0 || l>=nl); };
      int sl = threadIdx.y;
      int sm = threadIdx.y < nl_shared ? threadIdx.z : nm_shared; // the element filled next (none past the tile)
      int sl_ahead = sl, sm_ahead = sm;                           // the next element whose g is loaded
      cuComplex g_ahead[ElementsInFlight];                        // g of the element filled next and of those after it
      const auto load_ahead = [&](cuComplex& g_lm) {
        if (in_moments(sl_ahead, sm_ahead)) {
          int globalIdx = idxyz + nR*((sl_ahead-1) + nl*(sm_ahead-ghost));
          g_lm = g[globalIdx];
        }
        sl_ahead += blockDim.y;
        if (sl_ahead >= nl_shared) { sl_ahead = threadIdx.y; sm_ahead += blockDim.z; }
      };
#pragma unroll
      for (int e = 0; e < ElementsInFlight - 1; e++) if (sm_ahead < nm_shared) load_ahead(g_ahead[e]);
      while (sm < nm_shared) {
        if (sm_ahead < nm_shared) load_ahead(g_ahead[ElementsInFlight - 1]);
        const cuComplex g_lm = g_ahead[0];
#pragma unroll
        for (int e = 0; e < ElementsInFlight - 1; e++) g_ahead[e] = g_ahead[e+1];
        int l = sl-1;
        int m = sm-ghost+m_lo;
        if (!in_moments(sl, sm)) {
          S_H(sl, sm) = make_cuComplex(0., 0.);
        } else {
          S_H(sl, sm) = g_lm;
          const JflrWindow Jw = (m <= 1) ? jflr_window(l, b_s) : JflrWindow{}; // read by the field terms of m <= 1 only
          // add phi term for m=0 to change g into h
          if (m==0) S_H(sl, sm) = S_H(sl, sm) + zt_*Jw.J*phi_ + Jw.JB()*(LazyBars ? bpar[idxyz] : bpar_);
          // add apar term for m=1 (this is only needed in the formulation without dA/dt)
          if (m==1) S_H(sl, sm) = S_H(sl, sm) - zt_*vt_*Jw.J*apar_;
        }
        sl += blockDim.y;
        if (sl >= nl_shared) { sl = threadIdx.y; sm += blockDim.z; }
      }
    }
     
    __syncthreads();

    float Dfac = 0.f;
    if constexpr (FuseHyper) {
      Dfac = hyperdiff_coefficient(kx, ky, idx, idy, nu_hyper, D_hyper);
    }
    
    // stencil (on non-ghost cells): this thread's elements (l, m) = (threadIdx.y + i blockDim.y,
    // m_lo + threadIdx.z + j blockDim.z), l fastest, are computed one at a time in that order, while the rhs loads of
    // the next rhs_linear_elements_in_flight - 1 are already issued (rhs_ahead; one read-modify-write per element, so
    // the stencil is bound by the latency of these loads). The element's statements stay one copy in the loop: copies
    // of them unrolled into a batch let ptxas contract their products into the sums differently (perf item B5), which
    // moves rhs by an ulp.
    int l = threadIdx.y;
    int m = threadIdx.y < nl ? threadIdx.z + m_lo : m_up; // the element computed next (none past the moments)
    int l_ahead = l, m_ahead = m;                         // the next element whose rhs is loaded
    cuComplex rhs_ahead[ElementsInFlight];                // rhs of the element computed next and of those after it
    const auto load_ahead = [&](cuComplex& rhs_lm) {
      int globalIdx = idxyz + nR*(l_ahead + nl*(m_ahead - m_lo));
      rhs_lm = rhs[globalIdx];
      l_ahead += blockDim.y;
      if (l_ahead >= nl) { l_ahead = threadIdx.y; m_ahead += blockDim.z; }
    };
#pragma unroll
    for (int e = 0; e < ElementsInFlight - 1; e++) if (m_ahead < m_up) load_ahead(rhs_ahead[e]);
    while (m < m_up) {
      if (m_ahead < m_up) load_ahead(rhs_ahead[ElementsInFlight - 1]);
      const cuComplex rhs_lm = rhs_ahead[0];
#pragma unroll
      for (int e = 0; e < ElementsInFlight - 1; e++) rhs_ahead[e] = rhs_ahead[e+1];
        int m_local = m - m_lo;
        int globalIdx = idxyz + nR*(l + nl*m_local);
        int sl = l + 1;             // offset to get past ghosts
        int sm = m_local + m_ghost; // offset to get past ghosts
	if(m_ghost==0) sm+=2;
  
        rhs[globalIdx] = rhs_lm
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
           + iky_/zt_ * (LazyBars ? bpar[idxyz] : bpar_) * (
              Jw.JBm1()*l*tprim_
	    + Jw.JB()*(fprim_ + 2*l*tprim_)
	    + Jw.JBp1()*(l+1)*tprim_
	   )
	   + nu_ * sqrtf(b_s) * Jw.JB() * (LazyBars ? uperp_bar[idxyz] : uperp_bar_)
	   + ( nu_ + nuei_ ) * 2.f * Jw.JA() * (LazyBars ? t_bar[idxyz] : t_bar_);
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
	     + iky_/zt_*(LazyBars ? bpar[idxyz] : bpar_)*Jw.JB()/sqrtf(2.)*tprim_
	     + ( nu_ + nuei_ ) * sqrtf(2.) * Jw.J * (LazyBars ? t_bar[idxyz] : t_bar_);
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
	  if (m==1) rhs[globalIdx] = rhs[globalIdx] - iky_P * ( Jw.J * phi_ + Jw.JB() / zt_ * (LazyBars ? bpar[idxyz] : bpar_) );
	  if (m==2) rhs[globalIdx] = rhs[globalIdx] + iky_P * sqrtf(2.f) * vt_ * Jw.J * apar_;
	}
	if constexpr (FuseHyper) {
	  // For m >= 2, S_H(sl, sm) holds unmodified g[globalIdx] from the tile fill (only m == 0, 1 add field terms).
	  const cuComplex g_val = (m <= 1) ? g[globalIdx] : S_H(sl, sm);
	  rhs[globalIdx] = rhs[globalIdx] - Dfac * g_val;
	}
      l += blockDim.y;
      if (l >= nl) { l = threadIdx.y; m += blockDim.z; }
    }
  } // idxyz < NakyNakxNz
}

__global__ void __launch_bounds__(256, 3) rhs_linear(const cuComplex* __restrict__ g,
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
  rhs_linear_body<rhs_linear_elements_in_flight, false, false>(g, phi, apar, bpar, upar_bar, uperp_bar, t_bar, kperp2,
                                                               cv_d, gb_d, bmag, bgrad, ky, sp, sp_i, has_main_ion, rhs,
                                                               ei_colls, rhoc, g_pvg, RBzeta, qsf, nullptr, 0.f, 0.f);
}

__global__ void __launch_bounds__(256, 4) rhs_linear_occ4(const cuComplex* __restrict__ g,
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
  rhs_linear_body<rhs_linear_occ4_elements_in_flight, true, false>(g, phi, apar, bpar, upar_bar, uperp_bar, t_bar,
                                                                   kperp2, cv_d, gb_d, bmag, bgrad, ky, sp, sp_i,
                                                                   has_main_ion, rhs, ei_colls, rhoc, g_pvg, RBzeta,
                                                                   qsf, nullptr, 0.f, 0.f);
}

__global__ void __launch_bounds__(256, 3) rhs_linear_hyper(const cuComplex* __restrict__ g,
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
                                 float qsf,
                                 const float* __restrict__ kx,
                                 float nu_hyper,
                                 float D_hyper)
{
  rhs_linear_body<rhs_linear_elements_in_flight, false, true>(g, phi, apar, bpar, upar_bar, uperp_bar, t_bar, kperp2,
                                                              cv_d, gb_d, bmag, bgrad, ky, sp, sp_i, has_main_ion, rhs,
                                                              ei_colls, rhoc, g_pvg, RBzeta, qsf, kx, nu_hyper,
                                                              D_hyper);
}

__global__ void __launch_bounds__(256, 4) rhs_linear_occ4_hyper(const cuComplex* __restrict__ g,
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
                                      float qsf,
                                      const float* __restrict__ kx,
                                      float nu_hyper,
                                      float D_hyper)
{
  rhs_linear_body<rhs_linear_occ4_elements_in_flight, true, true>(g, phi, apar, bpar, upar_bar, uperp_bar, t_bar,
                                                                  kperp2, cv_d, gb_d, bmag, bgrad, ky, sp, sp_i,
                                                                  has_main_ion, rhs, ei_colls, rhoc, g_pvg, RBzeta, qsf,
                                                                  kx, nu_hyper, D_hyper);
}

__global__ void rhs_linear_krehm(const cuComplex* g,
				 const cuComplex* phi,
				 const cuComplex* apar,
				 const cuComplex* apar_ext, 
				 const float nu_ei,
				 const float rhos,
				 const float de,
				 const float gradpar,
				 cuComplex* rhs_par)
{
  idXYZ; 

  if (unmasked(idx, idy) && (idz < nz)) {
    unsigned int idxyz = get_idxyz(idx, idy, idz);
    unsigned int globalIdx;
    
    const float rhos_ov_de = rhos/de;
    const cuComplex phi_ = phi[idxyz];
    const cuComplex apar_ = apar[idxyz];

    for (int m = m_lo; m < m_up; m++) {
      int m_local = m - m_lo;
      globalIdx = idxyz + naky*nakx*nz * (m_local  );
      int mp1   = idxyz + naky*nakx*nz * (m_local+1);
      int mm1   = idxyz + naky*nakx*nz * (m_local-1);
      cuComplex gmp1 = make_cuComplex(0.f,0.f);
      cuComplex gmm1 = make_cuComplex(0.f,0.f);
      if(m>0) gmm1 = g[mm1];
      if(m<nm_glob-1) gmp1 = g[mp1];
      
      rhs_par[globalIdx] = rhs_par[globalIdx] -rhos_ov_de * (sqrtf(m+1)*gmp1 + sqrtf(m)*gmm1) * gradpar;
      
      // These field terms should be included only when the global value of m = 0, 1, 2.  Bug?
      // field terms
      if(m == 0) rhs_par[globalIdx] = rhs_par[globalIdx] - apar_/(de*de) * gradpar;  // m = 0 has Apar term      
      if(m == 1) rhs_par[globalIdx] = rhs_par[globalIdx] + phi_/(rhos*de) * gradpar; // m = 1 has Phi term      
      if(m == 2) rhs_par[globalIdx] = rhs_par[globalIdx] - sqrtf(2.f) * apar_/(de*de) * gradpar; // m = 2 has Apar term
    }
  }
}

__global__ void krehm_collisions(const cuComplex* g,
				 const cuComplex* apar,
				 const cuComplex* apar_ext,
				 const float* kx,
				 const float* ky,
				 const float nu_ei,
				 const float rhos,
				 const float de,
				 cuComplex* rhs)
{
  idXYZ; 

  if (unmasked(idx, idy) && (idz < nz)) {
    const unsigned int idxyz = get_idxyz(idx, idy, idz);

    const cuComplex apar_     = apar[idxyz];
    const cuComplex apar_ext_ = apar_ext[idxyz];

    const float kx_val = kx[compact_kx_to_fft_kx(idx, nx, nakx)];
    const float kperp2 = kx_val*kx_val + ky[idy]*ky[idy];

    for (unsigned int m = m_lo; m < m_up; m++) {
       unsigned int m_local = m - m_lo;
       unsigned int globalIdx = idxyz + naky*nakx*nz*m_local;
       
       // collision term
       if(m!=2) rhs[globalIdx] = rhs[globalIdx] - nu_ei*m*g[globalIdx];
       // for m=1, there are additional terms that add to the above
       if(m==1) rhs[globalIdx] = rhs[globalIdx] - nu_ei*apar_/(rhos*de) - nu_ei*de/rhos*kperp2*apar_ext_;
    }
  }
}

//
// Calculate terms proportional to kz**2
//
//
// omega_star term appears in the temperature equation
//
__global__ void hyperdiff(const cuComplex* g,
			  const float* kx,
			  const float* ky,
			  float nu_hyper,
			  float D_hyper,
			  cuComplex* rhs) 
{
  unsigned int idxyz   = get_id1();
  unsigned int l       = get_id2();
  unsigned int m_local = get_id3();
  
  if (idxyz < nakx*naky*nz && l<nl && m_local<nm) {
    unsigned int idy = idxyz % naky;
    unsigned int idx = (idxyz / naky) % nakx;
    if (unmasked(idx, idy)) {	
      float Dfac = hyperdiff_coefficient(kx, ky, idx, idy, nu_hyper, D_hyper);
      
      unsigned int ig = idxyz + nakx*naky*nz*(l + nl*m_local);
      rhs[ig] = rhs[ig] - Dfac * g[ig];
    }
  }
}

// hypercollisions' body, shared by the by-value kernel and its pointer form (nu_hyper_lm in device memory)
__device__ __forceinline__ void hypercollisions_const(const cuComplex* g, const float nu_hyper_l,
                                                      const float nu_hyper_m, const float nu_hyper_lm,
                                                      const int p_hyper_l, const int p_hyper_m, const int p_hyper_lm,
                                                      cuComplex* rhs, const float vt)
{
  unsigned int idxyz = get_id1();
  
  unsigned int idy = idxyz % naky;
  unsigned int idx = (idxyz / naky) % nakx;

  // I thought there was now a factor of |kz| in the Hermite hypercollisions?
  
  if ( unmasked(idx, idy) && idxyz < nakx*naky*nz) {
    float scaled_nu_hyp_l = (float) nl * nu_hyper_l;
    float scaled_nu_hyp_m = (float) nm_glob * nu_hyper_m; // scaling appropriate for curvature. Too big for slab

    unsigned int l = get_id2();                                                                
    if (l<nl) {
      unsigned int m = get_id3() + m_lo;
      if (m>=m_lo && m<m_up) {                                                                 
        int m_local = m - m_lo;
        int globalIdx = idxyz + nakx*naky*nz*(l + nl*m_local);                                    
        if (m>2 || l>1) { 
          rhs[globalIdx] = rhs[globalIdx] -
	    nu_hyper_lm*ipowf((float) (2*l + m)/(2*nl + nm_glob), p_hyper_lm)*g[globalIdx]
             - vt*(scaled_nu_hyp_l*pow((float) l/nl, (float) p_hyper_l)                              
             + scaled_nu_hyp_m*pow((float) m/nm_glob, (float) p_hyper_m))*g[globalIdx];                 
        }   
      }      
    }   
  }
}

__global__ void hypercollisions(const cuComplex* g,
                                const float nu_hyper_l,
                                const float nu_hyper_m,
                                const float nu_hyper_lm,
                                const int p_hyper_l,
                                const int p_hyper_m,
                                const int p_hyper_lm,
                                cuComplex* rhs,
                                const float vt)
{
  hypercollisions_const(g, nu_hyper_l, nu_hyper_m, nu_hyper_lm, p_hyper_l, p_hyper_m, p_hyper_lm, rhs, vt);
}

__global__ void hypercollisions(const cuComplex* g, const float nu_hyper_l, const float nu_hyper_m,
                                const float* nu_hyper_lm, const int p_hyper_l, const int p_hyper_m,
                                const int p_hyper_lm, cuComplex* rhs, const float vt)
{
  hypercollisions_const(g, nu_hyper_l, nu_hyper_m, *nu_hyper_lm, p_hyper_l, p_hyper_m, p_hyper_lm, rhs, vt);
}

// -nu m^p g, the kz hypercollision source of global Hermite moment m (hypercollisions_kz and hypercollisions_kz_linked)
__device__ __forceinline__ cuComplex hypercollision_kz_term(float nu, int p, unsigned int m, cuComplex g)
{
  return -nu*powf((float) m, p)*g;
}

__global__ void hypercollisions_kz(const cuComplex* g, const float nu, const int p, cuComplex* res) {
  unsigned int idxyz = get_id1();
  
  if (idxyz < nakx*naky*nz) {
    // blockIdx for y and z are unity in the kernel invocation      
    unsigned int l = get_id2();                                                                
    if (l<nl) {
      unsigned int m = get_id3() + m_lo;
      if (m>=m_lo && m<m_up) {                                                                 
        int m_local = m - m_lo;
        int globalIdx = idxyz + nakx*naky*nz*(l + nl*m_local);                                    
        // only m >= abs_dz_m_min (chain_fft_plans.h): below it res (tmpG) keeps its zeros, which GradParallelNTFT's abs_dz reads
        if (m >= abs_dz_m_min) { 
          res[globalIdx] = hypercollision_kz_term(nu, p, m, g[globalIdx]);
        }   
      }      
    }   
  }
}

__global__ void __launch_bounds__(256) hypercollisions_kz_linked(const cuComplex* g, const float nu, const int p,
                                                                 LinkedChainsOut out)
{
  const unsigned int k   = get_id1(); // chain point (map index)
  const unsigned int idz = get_id2();
  if (k < static_cast<unsigned int>(naky * nakx) && idz < static_cast<unsigned int>(nz)) {
    const unsigned int idy = k % naky, idx = k / naky;
    const ChainLine line = chain_line(nz, out.p_map[k], out.nLinks_map[k], out.n_map[k], out.nChains_map[k]);
    cuComplex* chain = out.G_linked[out.c_map[k]] + line.offset;
    for (const unsigned int j : grid_stride_range_z(out.count)) { // the chains' moment, (l, m) moment first + j of G
      unsigned int idlm = out.first + j;
      unsigned int m = hermite_moment(idlm, nl, m_lo);
      unsigned int globalIdx = idy + naky*(idx + nakx*(idz + nz*idlm));
      chain[chain_word(line, idz, j)] = hypercollision_kz_term(nu, p, m, g[globalIdx]);
    }
  }
}

__global__ void __launch_bounds__(256) h_gather_linked(const cuComplex* __restrict__ g,
                                                       const cuComplex* __restrict__ phi,
                                                       const cuComplex* __restrict__ apar,
                                                       const cuComplex* __restrict__ bpar,
                                                       const float* __restrict__ kperp2,
                                                       const specie sp,
                                                       LinkedChainsOut out)
{
  const unsigned int k   = get_id1(); // chain point (map index)
  const unsigned int idz = get_id2();
  if (k < static_cast<unsigned int>(naky * nakx) && idz < static_cast<unsigned int>(nz)) {
    const unsigned int idy = k % naky, idx = k / naky;
    const ChainLine line = chain_line(nz, out.p_map[k], out.nLinks_map[k], out.n_map[k], out.nChains_map[k]);
    cuComplex* __restrict__ chain = out.G_linked[out.c_map[k]] + line.offset;
    const unsigned int idxyz = get_idxyz(idx, idy, idz);
    const float b_s = sp.rho2 * kperp2[idxyz];
    for (const unsigned int j : grid_stride_range_z(out.count)) { // the chains' moment j, (l, m) moment first + j of G
      const int idlm = out.first + static_cast<int>(j);           // out.first is a multiple of nl (a ghost slab or 0)
      const unsigned int l = j % nl;
      const int m = (idlm - static_cast<int>(l))/nl + m_lo;      // global Hermite moment
      cuComplex H = make_cuComplex(0.f, 0.f);
      if (m >= 0 && m < kz_operator_h_moments(nm_glob)) {
        const cuComplex g_ = m < nm_glob ? g[static_cast<ptrdiff_t>(idxyz) + static_cast<ptrdiff_t>(nakx)*naky*nz*idlm] : make_cuComplex(0.f, 0.f);
        H = h_moment(g_, m, l, b_s, idxyz, phi, apar, bpar, sp.zt, sp.vt);
      }
      chain[chain_word(line, idz, j)] = H;
    }
  }
}

__device__ __forceinline__ unsigned int fast_mod_u32(unsigned int x, unsigned int d, FastDivU32 fd)
{
  const unsigned int t = __umulhi(x, fd.mul);
  const unsigned int q = (t + ((x - t) >> fd.sh1)) >> fd.sh2;
  return x - q * d;
}

__device__ __forceinline__ float kz_shfl_32(float v, int lane)
{
#if defined(__HIPCC__)
  return __shfl(v, lane, 32);
#else
  return __shfl_sync(0xffffffffu, v, lane, 32);
#endif
}

template <bool SingleRow>
__device__ __forceinline__ void kz_combine_body(cuComplex* __restrict__ chains, IkzChains q, FastDivU32 div_n,
                                                int ghost_slabs, KzParallelTerms t, float norm)
{
  const unsigned int pos = blockIdx.x * blockDim.x + threadIdx.x;
  const unsigned int l = blockIdx.y;
  const unsigned int n_pos = q.n * q.nChains;
  const bool in = pos < n_pos;
  const long long moment_stride = static_cast<long long>(n_pos) * nl; // one Hermite moment of the class array
  const auto held = [&](int m_local) { return in && ((m_local >= 0 && m_local < nm) || ghost_slabs > 0); };

  const unsigned int j = fast_mod_u32(pos, q.n, div_n);
  const float kz = in ? q.kz[j] : 0.f;
  const int m_h = kz_operator_h_moments(nm_glob); // the moments that hold H: H_{m+1} = 0 from m = m_h - 1 on
  const cuComplex zero = make_cuComplex(0.f, 0.f);

  int m_start, m_end;
  if constexpr (SingleRow) {
    m_start = 0;
    m_end = nm;
  } else {
    const int per_row = (nm + static_cast<int>(blockDim.y) - 1) / static_cast<int>(blockDim.y);
    m_start = static_cast<int>(threadIdx.y) * per_row;
    m_end = min(nm, m_start + per_row);
  }
  const bool active_row = m_start < m_end;

  cuComplex* __restrict__ p_out = chains + pos + static_cast<long long>(n_pos) * l
                                  + static_cast<long long>(m_start) * moment_stride;
  cuComplex hm1 = (active_row && held(m_start - 1)) ? p_out[-moment_stride] : zero;
  cuComplex h0  = (active_row && held(m_start))     ? p_out[0]              : zero;
  cuComplex h_end = zero;
  cuComplex hp1 = zero;
  if constexpr (SingleRow) {
    hp1 = (active_row && held(m_start + 1)) ? p_out[moment_stride] : zero;
  } else {
    // Preload this chunk's upper halo H[m_end] (which neighbor threadIdx.y + 1 will overwrite) into a register
    // before the single barrier; interior elements [m_start + 1, m_end - 1] belong exclusively to this thread.
    h_end = (active_row && held(m_end)) ? p_out[static_cast<long long>(m_end - m_start) * moment_stride] : zero;
    hp1 = !active_row ? zero
          : (m_start + 1 < m_end) ? (in ? p_out[moment_stride] : zero)
                                  : h_end;
    __syncthreads();
  }

  const int lane = static_cast<int>(threadIdx.x & 31u);
  for (int m_base = m_start; m_base < m_end; m_base += 31) {
    const int chunk = min(31, m_end - m_base);
    const int m_lane = m_base + m_lo + lane;
    // Warp-uniform SFU precompute: lane k in [0..chunk] computes sqrtf(m_base + m_lo + k), serving both sqrtf(m)
    // and sqrtf(m+1); lane k in [0..chunk-1] computes powf((float)m, t.p) for hypercollision_kz_term.
    const float warp_sqrt = (lane <= chunk) ? sqrtf(static_cast<float>(m_lane)) : 0.f;
    const float warp_pow = (t.hyper && lane < chunk && m_lane >= abs_dz_m_min)
                             ? powf(static_cast<float>(m_lane), t.p)
                             : 0.f;
#pragma unroll 1
    for (int off = 0; off < chunk; ++off) {
      const int mi = m_base + off;
      const int m = mi + m_lo;
      cuComplex hp2 = zero;
      if constexpr (SingleRow) {
        if (mi + 1 < m_end && held(mi + 2)) hp2 = p_out[moment_stride * 2LL];
      } else {
        if (mi + 2 < m_end) {
          if (in) hp2 = p_out[moment_stride * 2LL];
        } else if (mi + 2 == m_end) {
          hp2 = h_end;
        }
      }
      const float sqrt_m = kz_shfl_32(warp_sqrt, off);
      const float sqrt_mp1 = kz_shfl_32(warp_sqrt, off + 1);
      const float pow_m = t.hyper ? kz_shfl_32(warp_pow, off) : 0.f;
      if (in) {
        cuComplex res = zero;
        if (t.streaming && !(t.no_streaming && t.no_streaming[l + nl * mi])) {
          const cuComplex hp1_use = (m < m_h - 1) ? hp1 : zero;
          const cuComplex hm1_use = (m > 0) ? hm1 : zero;
          // Preserve baseline's exact FMA contraction on sm_80 & sm_120: fma(sqrt(m+1), hp1, sqrt(m)*hm1).
          const cuComplex sum = make_cuComplex(fmaf(sqrt_mp1, hp1_use.x, sqrt_m * hm1_use.x),
                                               fmaf(sqrt_mp1, hp1_use.y, sqrt_m * hm1_use.y));
          const cuComplex s = make_cuComplex(0.f, 0.f) - t.vt * sum * t.gradpar;
          res = s * make_cuComplex(0.f, kz) * norm;
        }
        if (t.hyper && m >= abs_dz_m_min)
          res = res + (-t.nu * pow_m * h0) * abs(kz) * norm;
        *p_out = res;
      }
      hm1 = h0;
      h0 = hp1;
      hp1 = hp2;
      p_out += moment_stride;
    }
  }
}

__global__ void __launch_bounds__(kz_combine_regwin_threads, 20)
kz_combine(cuComplex* __restrict__ chains, IkzChains q, FastDivU32 div_n, int ghost_slabs, KzParallelTerms t, float norm)
{
  kz_combine_body<true>(chains, q, div_n, ghost_slabs, t, norm);
}

__global__ void __launch_bounds__(kz_combine_chunk_positions * kz_combine_max_rows, 4)
kz_combine_chunked(cuComplex* __restrict__ chains, IkzChains q, FastDivU32 div_n, int ghost_slabs, KzParallelTerms t,
                   float norm)
{
  kz_combine_body<false>(chains, q, div_n, ghost_slabs, t, norm);
}

__global__ void get_s1 (float* s10, float* s11, const float* kx, const float* ky, const cuComplex* df, float w_osc)
{
  // non-zonal shearing zonal:    
  // S10(z) = { << sum_(kx, ky!=0) 2 ky**4 |phi_1|**2 >> }          (sums ky!=0, so * 2)
  //                            
  // non-zonal shearing non-zonal:
  // S11(z) = { sum_(kx, ky!=0) 2 [(kx**2 + ky**2)**2 |phi_1|**2] } (sums ky!=0, so * 2)
  //
  unsigned int idz = get_id1();
  if (idz < nz) {
    s10[idz] = 0.f;
    s11[idz] = 0.f;
    for (int idy = 1; idy < naky; idy++) {
      for (int idx = 0; idx < nakx; idx++) {
	if (unmasked(idx, idy)) {
	  unsigned int idxyz = get_idxyz(idx, idy, idz); 
	  const float kx_val = kx[compact_kx_to_fft_kx(idx, nx, nakx)];
	  float kp2 = kx_val*kx_val + ky[idy]*ky[idy];
	  float df2 = df[idxyz].x*df[idxyz].x + df[idxyz].y*df[idxyz].y;

	  s10[idz] += 2.f * ipowf(ky[idy], 4) * df2;
	  s11[idz] += 2.f * kp2 * kp2 * df2;
	}
      }      
    }
    s10[idz] = 0.5f * (-w_osc + sqrtf(w_osc * w_osc + 2.f * s10[idz]));
    s11[idz] = 0.5f * (-w_osc + sqrtf(w_osc * w_osc + 2.f * s11[idz]));
  }
}

__global__ void get_s01 (float* s01, const cuComplex* favg, const float* kx, const float w_osc) {

  s01[0] = 0.f;
  for (int idx = 0; idx < nakx; idx++) {
    const float kx_val = kx[compact_kx_to_fft_kx(idx, nx, nakx)];
    s01[0] += powf(fabsf(kx_val), 4) * (favg[idx].x*favg[idx].x + favg[idx].y*favg[idx].y);
  }
  s01[0] = 0.5f * (-w_osc + sqrtf(w_osc * w_osc + 2.f * s01[0]));
}

// This hyperdiffusivity is not applied to Hermite ghost cells
 __global__ void HB_hyper (const cuComplex* G,
			  const float* s01,
			  const float* s10,
			  const float* s11,
			  const float* kx,
			  const float* ky,
			  const float D_HB,
			  const int p_HB,
			  cuComplex* RHS)
{
  unsigned int idy  = get_id1();
  unsigned int idxz = get_id2();
  unsigned int idlm = get_id3();
  if ( idy < naky && idxz < nakx*nz && idlm < nl*nm ) {
    unsigned int idx = idxz % nakx;
    unsigned int idz = idxz / nakx;
    if (unmasked(idx, idy)) {
      
      unsigned int ig = idy + naky*(idxz + nakx*nz*idlm);
      
      float kxmax = kx[(nx-1)/3];
      float kymax = ky[(ny-1)/3];
      const float kx_val = kx[compact_kx_to_fft_kx(static_cast<int>(idx), nx, nakx)];
      float kpmax2 = kxmax*kxmax + kymax*kymax;
      float kp2 = (kx_val*kx_val + ky[idy]*ky[idy])/kpmax2;
	  
      float D10 = D_HB * ipowf(kx_val/kxmax, 4);
      float D01 = D_HB * ipowf(kx_val/kxmax, 4) * ky[idy]/kymax;
      float D11 = D_HB * ipowf(kp2, p_HB);
      
      float sfac = (idy == 0) ? s10[idz] * D10 : s11[idz] * D11 + s01[0] * D01;
      RHS[ig] = RHS[ig] - sfac * G[ig];
    }
  }
}
 
# define Hc_(XYZ, L, M, W) (g[(int) (XYZ) + nakx*naky*nz*((L) + nl*(M))] + (W).J*phi_*zt_ + (W).JB()*bpar_)
# define H1c_(XYZ, L, M, W) (g[(int) (XYZ) + nakx*naky*nz*((L) + nl*(M))] - (W).J*apar_*zt_*vt_)
# define Gc_(XYZ, L, M)  g[(int) (XYZ) + nakx*naky*nz*((L) + nl*(M))]
// H = G, except for m = 0, 1, 2
// The three moments are summed over l in increasing order in registers and stored once per point; J_{l-1}, J_l and
// J_{l+1} come from one walk of the recurrence (for_each_jflr_window), with the values and the expressions of the
// former Jflr, JflrB and JflrA calls (Hc_ and H1c_ read the window W of the row). A Hermite rank on which no term
// below contributes (m_lo > 0 and not t_bar's ghost condition) stores the zeros without walking J.
__global__ void conservation_terms(cuComplex* upar_bar,
				   cuComplex* uperp_bar,
				   cuComplex* t_bar,
				   const cuComplex* g,
				   const cuComplex* phi,
				   const cuComplex* apar,
				   const cuComplex* bpar,
				   const float *kperp2,
				   const specie sp)
{
  unsigned int idxyz = get_id1();
  if (idxyz < nakx*naky*nz) {
    unsigned int idy = idxyz % naky;
    unsigned int idx = (idxyz / naky) % nakx;
    
    if ( unmasked(idx, idy) ) {
      cuComplex phi_  = phi[idxyz];
      cuComplex apar_ = apar[idxyz];
      cuComplex bpar_ = bpar[idxyz];
      const float zt_ = sp.zt;
      const float vt_ = sp.vt;      
      
      cuComplex upar  = make_cuComplex(0.f, 0.f);
      cuComplex uperp = make_cuComplex(0.f, 0.f);
      cuComplex tbar  = make_cuComplex(0.f, 0.f);
    
      float b_s = kperp2[idxyz] * sp.rho2;

      int m_glob;
      int m2 = 2 - m_lo; // local index corresponding to global m = 2
      int m0 = 0 - m_lo; // local index corresponding to global m = 0

      // any_term: whether a term below contributes on this rank (uperp and upar at m_lo == 0, which covers t_bar's
      // nl == 1 case; t_bar's ghost condition for nl > 1); the same on every thread. It repeats the loop's gates:
      // named bools shared by both change this kernel's SASS (KER-07b merge, D1-01), so the duplication stays.
      const bool any_term = m_lo == 0 || (nl > 1 && m0 >= -m_ghost && m2 < nm + m_ghost);

      // sum over l
      if (any_term) for_each_jflr_window(b_s, nl, [&](const JflrWindow& Jw) {
	const int l = Jw.l;
	
	// Hc_(...) is defined by macro above. Only use here for m=0. 
	m_glob = 0 + m_lo;
	if(m_glob == 0) uperp = uperp + (Jw.J + Jw.Jm1)*Hc_(idxyz, l, 0, Jw);
	
	// H1c_(...) is defined by macro above. Only use here for m=1.
	m_glob = 1 + m_lo;
	if(m_glob == 1) upar = upar + Jw.J*H1c_(idxyz, l, 1, Jw);
	
	// energy conservation correction for nlaguerre = 1
	m_glob = 2 + m_lo;
	if (nl == 1 && m_glob == 2) {
	  tbar = tbar + sqrtf(2.)*Jw.J*Gc_(idxyz, l, 2);
	} else if (nl > 1 && m0 >= -m_ghost && m2 < nm + m_ghost ) {
	  // t_bar needs to be correct on procs containing m=0 and m=2. 
	  // note: if nm = 1 (one Hermite per GPU), this will only work if m_ghost = 2, which is now enforced in grids.
	  // for m_ghost = 1 multi-gpu comms would be required for nm = 1...
	  tbar = tbar + sqrtf(2.f)/3.f*Jw.J*Gc_(idxyz, l, m2)
	    + 2.f/3.f*Jw.JA()*Hc_(idxyz, l, m0, Jw);
	}
      });
      upar_bar[idxyz]  = upar;
      uperp_bar[idxyz] = uperp*sqrtf(b_s);
      t_bar[idxyz]     = tbar;
    }
  }
}

// kxbar_ikx_new and kxbar_ikx_old are arrays of ikx in idx ordering.

__global__ void init_kxstar_kxbar_phasefac(double* kxstar, int* kxbar_ikx_new, int* kxbar_ikx_old, cuComplex* phasefac, cuComplex* phasefac_minus, const float* kx)
{
  unsigned int idy = get_id1();
  unsigned int idx = get_id2();

  if (idx < nx && idy < nyc) {
    unsigned int idxy = idy + nyc * idx;
    kxstar[idxy] = kx[idx]; // should read this from a file if this is a restarted case
    kxbar_ikx_new[idxy] = get_ikx(idx); // should read this from a file if this is a restarted case
    kxbar_ikx_old[idxy] = get_ikx(idx); // should read this from a file if this is a restarted case
    phasefac[idxy] = make_cuComplex(1.0, 0.); // should read this from a file if this is a restarted case
    phasefac_minus[idxy] = make_cuComplex(1.0, 0.); // should read this from a file if this is a restarted case
  }
  // JFP: note: to normalize kxstar, theta0, and ky*g_exb*dt correctly for stellarators with different connection lengths.
  // JFP: note: add read-in kxstar option.
}
__global__ void geo_shift(const double* kxstar, const float* ky, float* cv_d, float* gb_d, float* kperp2,
                           const float* cv, const float* cv0, const float* gb, const float* gb0, float* omegad,
                           const float* gds2, const float* gds21, const float* gds22, const float* bmagInv, const float shat)
{
  unsigned int idy = get_id1();
  unsigned int idx = get_id2();
  unsigned int idz = get_id3();
  if (unmasked(idx, idy) && idz < nz) { 
    const int ikx_fft  = compact_kx_to_fft_kx(static_cast<int>(idx), nx, nakx);
    unsigned int idxy  = idy + nyc * ikx_fft;
    unsigned int idxyz = get_idxyz(idx, idy, idz);
    const float kxs = (float) kxstar[idxy];

    if (shat == 0.0f) {
      kperp2[idxyz] = kperp2_metric(ky[idy], kxs, gds2[idz], gds21[idz], gds22[idz], bmagInv[idz]);

      cv_d[idxyz] = ky[idy] * cv[idz] + kxs * cv0[idz] ;
      gb_d[idxyz] = ky[idy] * gb[idz] + kxs * gb0[idz] ;
      omegad[idxyz] = cv_d[idxyz] + gb_d[idxyz];

    } else {
      float shatInv = __frcp_rn(shat);
    
      kperp2[idxyz] = kperp2_metric(ky[idy], kxs * shatInv, gds2[idz], gds21[idz], gds22[idz], bmagInv[idz]);

      cv_d[idxyz] = ky[idy] * cv[idz] + kxs * shatInv * cv0[idz]; // JFP: worth updating only radial component of drifts?
      gb_d[idxyz] = ky[idy] * gb[idz] + kxs * shatInv * gb0[idz] ;
      omegad[idxyz] = cv_d[idxyz] + gb_d[idxyz];
    }
  }
}

__global__ void geo_shift_ntft(const double* kxstar, const float* ky, float* cv_d, float* gb_d, float* kperp2,
                           const float* cv, const float* cv0, const float* gb, const float* gb0, float* omegad,
                           const float* gds2, const float* gds21, const float* gds22, const float* bmagInv, const float shat,
			   const float * ftwist, float* deltaKx, const int* m0, const float x0)
{
  unsigned int idy = get_id1();
  unsigned int idx = get_id2();
  unsigned int idz = get_id3();
  float shatInv = __frcp_rn(shat); // note: no point in putting shat = 0 condition for NTFT so we don't check for it
  // for NTFT: Kxstar = scriptKxstar (existing kx grid) + deltaKx = scriptKx - ky*g_exb*t + deltaKx
  // do same NTFT equations but replace kx with kxstar (this is scriptKx -> scriptKxstar)
  if (unmasked(idx, idy) && idz < nz) { 
    const int ikx_fft  = compact_kx_to_fft_kx(static_cast<int>(idx), nx, nakx);
    unsigned int idyz  = idy + nyc * idz;
    unsigned int idxy  = idy + nyc * ikx_fft;
    unsigned int idxyz = get_idxyz(idx, idy, idz);

    if (idy > 0 && unmasked(idx, idy)) {
      const float kxs = (float) kxstar[idxy];
      kperp2[idxyz] = kperp2_metric_ntft(ky[idy], kxs + deltaKx[idyz], ftwist[idz], shatInv,
                                         gds2[idz], gds21[idz], gds22[idz], bmagInv[idz]);
      cv_d[idxyz] = ky[idy] * cv[idz] + (kxs + m0[idyz] / x0) * shatInv * cv0[idz]; // m0 not time dependent
      gb_d[idxyz] = ky[idy] * gb[idz] + (kxs + m0[idyz] / x0) * shatInv * gb0[idz];
      omegad[idxyz] = cv_d[idxyz] + gb_d[idxyz];
    }
  }
}

// NTFT + ExB: d/dx in the nonlinear term is iKx = i*(kxstar + deltaKx) for the mode held in slot (kx, ky, z), taken
// from the same kxstar as geo_shift_ntft. kxstar carries the shear (-ky*g_exb*t) and the +-dkx relabelling applied
// when the slot is remapped, so iKx must be rebuilt from it after every kxstar_phase_shift, not accumulated.
__global__ void iKx_ntft_exb(cuComplex* iKx, const double* kxstar, const float* deltaKx)
{
  unsigned int idy = get_id1();
  unsigned int idx = get_id2();
  unsigned int idz = get_id3();

  if (idx < nx && idy < nyc && idz < nz) {
    unsigned int idxy  = idy + nyc * idx;
    unsigned int idyz  = idy + nyc * idz;
    unsigned int idxyz = idy + nyc * (idx + nx * idz);
    iKx[idxyz] = make_cuComplex(0.f, (float) kxstar[idxy] + deltaKx[idyz]);
  }
}


/*

JFP: flow shear algorithm description.

Continuous in time flow shear algorithm with continuoue exact geometric coefficients and nonlinear phase factor in the FFT.

Implementation is described in Halpern et al, 2024, in prep. Code implementation philosophy is to mirror the symmetry between flow shear and non twisting flux tube (NTFT), making both implementations similar.

At each code timestep, the geometric coefficents are exact. Shifting in kx occurs when 1) the nearest neighbour kx moves to a different grid point and 2) the kx is beyond the unmasked grid.

The three most important quantities are kxstar, kxbar_ikx_new, and kxbar_ikx_old.

a) kx_star = kx(t=0) - ky gamma_E time
b) kxbar_ikx_new is the nearest kx on grid at the new timestep
c) kxbar_ikx_old is the nearest kx on grid at the previous timestep: the slot's own kx (FS-69)

All of these arrays have idx ordering (FFT ordering).

kxbar = roundf(kx star / Delta kx), nearest neighbour.
dealiased kx grid \in [-Kx, Kx] BUT with idx ordering (FFT ordering).
When |kx star| > Kx, we shift by nx to take index back to dealiased grid.
We only shift kx star values onto dealiased grids. We leave the kx grids that are aliased away.

Geometric coefficients update: in geo_shift, kxstar is used to calculate the geometric coefficients at each timestep. They are updated in init_kxstar_kxbar_phasefac.

Nonlinear phase shift: we track the difference between kx_star = kx(t=0) - ky gamma_E time and kx_bar = the nearest kx on grid. We need this for the phase factor in the FFT. This is done in kxstar_phase_shift.

Field and distribution function shift: when kx_star rounds to a new kx gridpoint, we shift the fields and g. This is done in kx_shift.

---------------------

*/

// Launch: kxstar_phase_shift_grid(nx, nyc) blocks of kxstar_phase_shift_block(nx, nyc) threads (device_funcs.h), block idy
// advancing ky row idy. Every slot of the row follows the row's decision, the aliased kx and the masked rows (naky <= idy
// < nyc) included: kx_shift reads only the active slots' tables, but phase_mult reads the phase factor of slot idx at x
// index idx, so kxstar - kx dkx is the row's one shear offset on every slot.
__global__ void kxstar_phase_shift(double* kxstar, int* kxbar_ikx_new, int* kxbar_ikx_old, const float* ky, const float* x, cuComplex* phasefac, cuComplex* phasefac_minus, const float g_exb, const double dt, const float x0, const bool ExBshear_phase)
{
  __shared__ bool row_crossed;
  const unsigned int idy = blockIdx.x;
  if (idy == 0 || idy >= nyc) return;  // the whole block: before the barrier
  const double dkx = 1./static_cast<double>(x0);
  const int sign_of_exb = ( g_exb > 0 ) ? 1 : -1;

  // We track the difference between kx_star = kx(t=0) - ky gamma_E time and kx_bar = the nearest kx on grid. We need this for the phase factor in the FFT. Additionally, kxbar_ikx tells us how to shift ikx in the function kx_shift.
  // The shear moves every mode of a ky row by the same ky g_exb dt, so the row crosses into the next kx along the
  // shear as a whole (kx_shift then shifts the row by one slot, a zero entering at the edge). Deciding per slot from
  // each slot's own kxstar split a row near a half-way point, rounding spreading kxstar/dkx - kx across it (FS-69
  // round 2): a mode was held twice, another lost, and kxstar labelled the wrong mode from then on. The decision is
  // the row's kx = 0 slot's (FFT index 0, kxstar = 0 exactly at t = 0): crossed when its kxstar/dkx is strictly past
  // the half-way point toward the next kx along the shear. A half-way point keeps the row. With every step under
  // one cell (the guard of flow_shear_shift) the remap keeps that slot's kxstar/dkx within one rounding of [-1/2, 1/2],
  // and every other slot's within rounding of its own cell (gx-notes ab/FS-69/IMPLEMENTATION.md section 11).
  for (unsigned int idx = threadIdx.x; idx < nx; idx += blockDim.x) {
    const unsigned int idxy = idy + nyc * idx;
    // IGA Added explicit casts in case ( ky * g_exb ) is done in single precision before type promotion ( a_float * b_double or a_double * b_float will promote both to double, a * b * c will parse as ( a * b ) * c
    kxstar[idxy]        = kxstar[idxy] - static_cast<double>( ky[idy] ) * static_cast<double>( g_exb ) * dt;
    if (idx == 0) row_crossed = sign_of_exb * (kxstar[idxy]/dkx) < -0.5;  // IGA: the division in double
  }
  __syncthreads();

  for (unsigned int idx = threadIdx.x; idx < nx; idx += blockDim.x) {
    const unsigned int idxy = idy + nyc * idx;
    // The slot's own kx labels the mode it holds (round() of kxstar/dkx cannot tell which slot a value on a cell's
    // edge belongs to; FS-69); kxbar_ikx_new is that kx or, on a crossing, the next kx along the shear.
    const int ikx = get_ikx(idx);
    kxbar_ikx_old[idxy] = ikx;
    kxbar_ikx_new[idxy] = row_crossed ? ikx - sign_of_exb : ikx;

    if (row_crossed) {
      kxstar[idxy] = kxstar[idxy] + sign_of_exb * dkx; // this functions the same as the kx_shift mechanism of copying from the above/below to new nearest grid point
    }

    if (ExBshear_phase) { // only update if including factor
      // kx_star - kx_bar, which multiplied by x, is the phase. kx_bar is this slot's grid kx: after the remap above,
      // kx_star again labels the mode now stored in this slot, while kxbar_ikx_new still holds the neighbour's
      // index on a crossing step (it tells kx_shift where to copy from).
      float phase = (kxstar[idxy] - get_ikx(idx)*dkx)*x[idx];
      sincosf(phase, &phasefac[idxy].y, &phasefac[idxy].x); // Read sin(phase) and cos(phase) into real and imaginary parts of complex exponential.
      sincosf(-phase, &phasefac_minus[idxy].y, &phasefac_minus[idxy].x);
    }
  }
}


// JMH // the shift functions are only called if kx* rounds to a new kxbar value and we need to shift phi and g with it
// there might be a better way of doing this if we let a mode trek across the entire kx grid before we remap (if it is > nakx/2) instead of across a single mode
// would need to change how we track kxstar above, could be good future project to improve efficiency

// In-place ExB remap of nlm planes of NakyNakxNz (nlm = 1: a field): each slot whose kxbar changed puts the pre-remap value of
// slot kxbar_ikx_old into slot kxbar_ikx_new; a mode sheared beyond the grid zeroes the incoming edge slot kxbar_ikx_new +- nakx.
// Pre-remap values: `copy` (made before the launch) or, if null, the block's (ky > 0, z, lm) rows staged in shared memory
// before a barrier. Needs every move in its row: at most one crossing per remap call (ky*|g_exb|*dt < dkx; flow_shear_shift
// refuses the call otherwise), and the tables of kxstar_phase_shift: kxbar_ikx_old the slot's own kx, kxbar_ikx_new
// that or the next kx along the shear, so that every index lies in the row and |kxbar_ikx_new| > nakx/2 only at the
// edge slot a mode leaves the grid from, whose zero goes to the opposite edge. The tables decide a whole ky row at once,
// so a call moves a row by one slot or leaves it: no mode is written twice or lost before it reaches the edge.
// Grid (Naky, Nz, ceil(nlm/blockDim.y)); shared memory blockDim.y*Nakx cuComplex when staging, 0 with a copy.
__global__ void kx_shift(cuComplex* a, const cuComplex* copy, const int nlm, const int* kxbar_ikx_new, const int* kxbar_ikx_old,
                         const float g_exb)
{
  extern __shared__ cuComplex staged[];
  const int idy  = blockIdx.x;
  const int idz  = blockIdx.y;
  const int idlm = blockIdx.z * blockDim.y + threadIdx.y;
  const size_t row0 = idy + static_cast<size_t>(naky) * nakx * (idz + static_cast<size_t>(nz) * idlm);  // slot iakx of this row is at row0 + naky*iakx

  // the crossing state is per ky, so all threads of the block decide together and an idle ky costs one pass over its table row
  bool shifts = false;
  for (int iakx = threadIdx.x + blockDim.x * threadIdx.y; iakx < nakx; iakx += blockDim.x * blockDim.y) {
    const int ikx_fft = compact_kx_to_fft_kx(iakx, nx, nakx);
    const int idxy = idy + nyc * ikx_fft;
    shifts |= idy > 0 && unmasked(iakx, idy)
              && (abs(kxbar_ikx_new[idxy]) > nakx/2 || kxbar_ikx_old[idxy] != kxbar_ikx_new[idxy]);
  }
  if (!__syncthreads_or(shifts)) return;

  // the source of slot s is src[stride*s]: the staged row, or this row of the copy
  const cuComplex* src = copy ? copy + row0 : staged + threadIdx.y * nakx;
  const int stride = copy ? naky : 1;
  if (!copy && idlm < nlm) {
    for (int iakx = threadIdx.x; iakx < nakx; iakx += blockDim.x) staged[threadIdx.y * nakx + iakx] = a[row0 + naky * iakx];
  }
  __syncthreads();
  if (idlm < nlm) {
    for (int iakx = threadIdx.x; iakx < nakx; iakx += blockDim.x) {
      if (!unmasked(iakx, idy)) continue;
      const int ikx_fft = compact_kx_to_fft_kx(iakx, nx, nakx);
      const int idxy = idy + nyc * ikx_fft;
      if (abs(kxbar_ikx_new[idxy]) > nakx/2) { // sheared beyond the grid: the slot it would enter gets zero
        const int sign_of_exb = ( g_exb > 0 ) ? 1 : -1;
        a[row0 + naky * signed_kx_to_compact_kx(kxbar_ikx_new[idxy] + sign_of_exb * nakx, nakx)] = make_cuComplex(0.f, 0.f);
      } else if (kxbar_ikx_old[idxy] != kxbar_ikx_new[idxy]) {
        a[row0 + naky * signed_kx_to_compact_kx(kxbar_ikx_new[idxy], nakx)] = src[stride * signed_kx_to_compact_kx(kxbar_ikx_old[idxy], nakx)];
      }
    }
  }
}

// uperp_bar(ky, kx, z, s) = sqrt(b(s)) * sum_l [Jflr(ky, kx, z, l,  b(s)) + Jflr(ky, kx, z, l-1, b(s))] *
//                                                 [g(ky, kx, z, l, 0, is) + Jflr(ky, kx, z, l, b(s)) phi(ky, kx, z, s)) 
// Could form H (ky, kx, z, l, 0, s)
// and        J (ky, kx, z, l, s)
// and        J'(ky, kx, z, l, s)   (where l == l-1 and J'(-1) == 0)
// and then this is a reduction over l.
// Ah, actually we should define J'' == J + J' and build and store that
// J'' has size: Nyc Nx Nz Nl Nspecies
//
// We should define the summands: One kernel to calculate H. One kernel to build J'' (at the beginning of the run only)
// and then this would be a multiplication element-wise
//
// or should we just recalculate J'' on the fly every time? There are factorials and exponentials. Probably not?
// Let's store it. So there should be a kernel to build J'' in the constructor of Linear.
// Then the job for a given timestep would be to build the summand sqrt(b(s)) J'' H
// and then perform a tensor reduction
//
// upar_bar(ky, kx, z, s) = sum Jflr(ky, kx, z, l, b(s)) * g(ky, kx, z, l, 1, s)
// which is again a reduction over l. Build the summand, do a tensor reduction.
// 
// tpar_bar works exactly like upar_bar.
// tperp_bar works like uperp, except now we work with
// J''' == l J(l-1) * 2l J(l) + (l+1) J(l+1)
// We should keep H around for both uperp and tperp
// finally, we take t_bar to be a weighted sum of tpar_bar and tperp_bar.
