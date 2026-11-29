#include "eigensolver.h"

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <vector>

#include "element_count.h"
#include "get_error.h"
#include "timestepper.h"

// All device kernels live in a named namespace so tools/fp64_sass_guard.py demangles every symbol cleanly.
// Every device helper and kernel uses strictly FP32 arithmetic (Dekker/Knuth double-float via FP32 round-to-nearest
// intrinsics for inner products) to guarantee 0 FP64 SASS instructions and deterministic tree reductions.
namespace eig_kernels {

constexpr int kBlockThreads = 256;

struct Df {
  float hi;
  float lo;
};

#if defined(__HIPCC__)
__device__ __forceinline__ float add_rn(float a, float b) {
#pragma clang fp reassociate(off) contract(off)
  return a + b;
}
__device__ __forceinline__ float sub_rn(float a, float b) {
#pragma clang fp reassociate(off) contract(off)
  return a - b;
}
__device__ __forceinline__ float mul_rn(float a, float b) {
#pragma clang fp reassociate(off) contract(off)
  return a * b;
}
__device__ __forceinline__ float fma_rn(float a, float b, float c) { return fmaf(a, b, c); }
#else
__device__ __forceinline__ float add_rn(float a, float b) { return __fadd_rn(a, b); }
__device__ __forceinline__ float sub_rn(float a, float b) { return __fsub_rn(a, b); }
__device__ __forceinline__ float mul_rn(float a, float b) { return __fmul_rn(a, b); }
__device__ __forceinline__ float fma_rn(float a, float b, float c) { return __fmaf_rn(a, b, c); }
#endif

__device__ __forceinline__ Df two_sum(float a, float b) {
  const float s = add_rn(a, b);
  const float v = sub_rn(s, a);
  const float e = add_rn(sub_rn(a, sub_rn(s, v)), sub_rn(b, v));
  return {s, e};
}

__device__ __forceinline__ Df two_prod(float a, float b) {
  const float p = mul_rn(a, b);
  const float e = fma_rn(a, b, -p);
  return {p, e};
}

__device__ __forceinline__ Df df_add(Df x, Df y) {
  Df s = two_sum(x.hi, y.hi);
  const Df t = two_sum(x.lo, y.lo);
  s.lo = add_rn(s.lo, t.hi);
  s = two_sum(s.hi, s.lo);
  s.lo = add_rn(s.lo, t.lo);
  return two_sum(s.hi, s.lo);
}

__device__ __forceinline__ Df df_neg(Df x) { return {-x.hi, -x.lo}; }

__device__ __forceinline__ Df df_sub(Df x, Df y) { return df_add(x, df_neg(y)); }

__device__ __forceinline__ Df df_mul_f(Df a, float b) {
  Df p = two_prod(a.hi, b);
  p.lo = add_rn(p.lo, mul_rn(a.lo, b));
  return two_sum(p.hi, p.lo);
}

__device__ __forceinline__ Df df_sqr(Df a) {
  Df p = two_prod(a.hi, a.hi);
  p.lo = add_rn(p.lo, mul_rn(2.0f, mul_rn(a.hi, a.lo)));
  p.lo = add_rn(p.lo, mul_rn(a.lo, a.lo));
  return two_sum(p.hi, p.lo);
}

// Nonfinite-preserving max of non-negative magnitudes (NaN/Inf always wins so corrupt values are never masked).
__device__ __forceinline__ float max_mag_propagate_nonfinite(float a, float b) {
  if (!isfinite(a)) return a;
  if (!isfinite(b)) return b;
  return (a >= b) ? a : b;
}

// Packs one species' compact spectral slab G_sp[iky + Naky * p] into ky-major contiguous slices
// slices[iky * N_slice + is * P + p]. Masked (iky=0, iakx=0) and inactive ky slices are zeroed.
__global__ void pack_species_to_ky_slices(const cuComplex* __restrict__ G_sp,
                                          cuComplex* __restrict__ slices,
                                          const unsigned char* __restrict__ active_ky,
                                          int is,
                                          std::size_t P,
                                          std::size_t N_slice,
                                          int Naky,
                                          int Nakx) {
  const int iky = static_cast<int>(blockIdx.y);
  if (iky >= Naky) return;
  const bool active = active_ky[iky] != 0;
  const std::size_t slice_base = static_cast<std::size_t>(iky) * N_slice + static_cast<std::size_t>(is) * P;
  const std::size_t stride = static_cast<std::size_t>(gridDim.x) * static_cast<std::size_t>(blockDim.x);
  for (std::size_t p = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x; p < P; p += stride) {
    const bool masked = (iky == 0) && ((p % static_cast<std::size_t>(Nakx)) == 0);
    slices[slice_base + p] =
        (active && !masked) ? G_sp[static_cast<std::size_t>(iky) + static_cast<std::size_t>(Naky) * p]
                            : make_cuComplex(0.0f, 0.0f);
  }
}

// Unpacks ky-major contiguous slices back into one species' compact spectral slab G_sp[iky + Naky * p].
__global__ void unpack_ky_slices_to_species(const cuComplex* __restrict__ slices,
                                            cuComplex* __restrict__ G_sp,
                                            const unsigned char* __restrict__ active_ky,
                                            int is,
                                            std::size_t P,
                                            std::size_t N_slice,
                                            int Naky,
                                            int Nakx) {
  const int iky = static_cast<int>(blockIdx.y);
  if (iky >= Naky) return;
  const bool active = active_ky[iky] != 0;
  const std::size_t slice_base = static_cast<std::size_t>(iky) * N_slice + static_cast<std::size_t>(is) * P;
  const std::size_t stride = static_cast<std::size_t>(gridDim.x) * static_cast<std::size_t>(blockDim.x);
  for (std::size_t p = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x; p < P; p += stride) {
    const bool masked = (iky == 0) && ((p % static_cast<std::size_t>(Nakx)) == 0);
    G_sp[static_cast<std::size_t>(iky) + static_cast<std::size_t>(Naky) * p] =
        (active && !masked) ? slices[slice_base + p] : make_cuComplex(0.0f, 0.0f);
  }
}

// Deterministic double-float tree reduction for <V[iky, iv], w[iky]> across all active ky and iv in [0, k_vecs).
__global__ void batched_multi_dot_dd(const cuComplex* __restrict__ V_basis,
                                     const cuComplex* __restrict__ w_slices,
                                     const unsigned char* __restrict__ active_ky,
                                     float4* __restrict__ partials,
                                     int k_vecs,
                                     int max_vecs_stride,
                                     std::size_t N_slice,
                                     int n_chunks) {
  const int chunk = static_cast<int>(blockIdx.x);
  const int iv = static_cast<int>(blockIdx.y);
  const int iky = static_cast<int>(blockIdx.z);
  const std::size_t out_idx =
      (static_cast<std::size_t>(iky) * static_cast<std::size_t>(k_vecs) + static_cast<std::size_t>(iv)) *
          static_cast<std::size_t>(n_chunks) +
      static_cast<std::size_t>(chunk);

  if (active_ky[iky] == 0) {
    if (threadIdx.x == 0) partials[out_idx] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    return;
  }

  const std::size_t chunk_len =
      (N_slice + static_cast<std::size_t>(n_chunks) - 1) / static_cast<std::size_t>(n_chunks);
  const std::size_t start = static_cast<std::size_t>(chunk) * chunk_len;
  const std::size_t end = (start + chunk_len < N_slice) ? (start + chunk_len) : N_slice;

  const cuComplex* v_ptr =
      V_basis +
      (static_cast<std::size_t>(iky) * static_cast<std::size_t>(max_vecs_stride) + static_cast<std::size_t>(iv)) *
          N_slice;
  const cuComplex* w_ptr = w_slices + static_cast<std::size_t>(iky) * N_slice;

  Df re_acc{0.0f, 0.0f};
  Df im_acc{0.0f, 0.0f};
  for (std::size_t i = start + threadIdx.x; i < end; i += kBlockThreads) {
    const cuComplex u = v_ptr[i];
    const cuComplex v = w_ptr[i];
    re_acc = df_add(re_acc, two_prod(u.x, v.x));
    re_acc = df_add(re_acc, two_prod(u.y, v.y));
    im_acc = df_add(im_acc, two_prod(u.x, v.y));
    im_acc = df_add(im_acc, two_prod(-u.y, v.x));
  }

  __shared__ Df s_re[kBlockThreads];
  __shared__ Df s_im[kBlockThreads];
  s_re[threadIdx.x] = re_acc;
  s_im[threadIdx.x] = im_acc;
  __syncthreads();

  for (int offset = kBlockThreads / 2; offset > 0; offset >>= 1) {
    if (static_cast<int>(threadIdx.x) < offset) {
      s_re[threadIdx.x] = df_add(s_re[threadIdx.x], s_re[threadIdx.x + offset]);
      s_im[threadIdx.x] = df_add(s_im[threadIdx.x], s_im[threadIdx.x + offset]);
    }
    __syncthreads();
  }

  if (threadIdx.x == 0) {
    partials[out_idx] = make_float4(s_re[0].hi, s_re[0].lo, s_im[0].hi, s_im[0].lo);
  }
}

// Deterministic double-float tree reduction for ||w[iky]||_2^2 across all active ky.
__global__ void batched_norm2_dd(const cuComplex* __restrict__ w_slices,
                                 const unsigned char* __restrict__ active_ky,
                                 float2* __restrict__ partials,
                                 std::size_t N_slice,
                                 int n_chunks) {
  const int chunk = static_cast<int>(blockIdx.x);
  const int iky = static_cast<int>(blockIdx.y);
  const std::size_t out_idx =
      static_cast<std::size_t>(iky) * static_cast<std::size_t>(n_chunks) + static_cast<std::size_t>(chunk);

  if (active_ky[iky] == 0) {
    if (threadIdx.x == 0) partials[out_idx] = make_float2(0.0f, 0.0f);
    return;
  }

  const std::size_t chunk_len =
      (N_slice + static_cast<std::size_t>(n_chunks) - 1) / static_cast<std::size_t>(n_chunks);
  const std::size_t start = static_cast<std::size_t>(chunk) * chunk_len;
  const std::size_t end = (start + chunk_len < N_slice) ? (start + chunk_len) : N_slice;
  const cuComplex* w_ptr = w_slices + static_cast<std::size_t>(iky) * N_slice;

  Df acc{0.0f, 0.0f};
  for (std::size_t i = start + threadIdx.x; i < end; i += kBlockThreads) {
    const cuComplex w = w_ptr[i];
    acc = df_add(acc, two_prod(w.x, w.x));
    acc = df_add(acc, two_prod(w.y, w.y));
  }

  __shared__ Df s_acc[kBlockThreads];
  s_acc[threadIdx.x] = acc;
  __syncthreads();

  for (int offset = kBlockThreads / 2; offset > 0; offset >>= 1) {
    if (static_cast<int>(threadIdx.x) < offset) {
      s_acc[threadIdx.x] = df_add(s_acc[threadIdx.x], s_acc[threadIdx.x + offset]);
    }
    __syncthreads();
  }

  if (threadIdx.x == 0) partials[out_idx] = make_float2(s_acc[0].hi, s_acc[0].lo);
}

// Computes w[iky] -= sum_{iv=0}^{k_vecs-1} coeffs[iky * k_vecs + iv] * V_basis[iky, iv] in one pass over w.
__global__ void batched_cgs_axpy(cuComplex* __restrict__ w_slices,
                                 const cuComplex* __restrict__ V_basis,
                                 const cuComplex* __restrict__ coeffs,
                                 const unsigned char* __restrict__ active_ky,
                                 int k_vecs,
                                 int max_vecs_stride,
                                 std::size_t N_slice) {
  const int iky = static_cast<int>(blockIdx.y);
  if (active_ky[iky] == 0) return;

  cuComplex* w_ptr = w_slices + static_cast<std::size_t>(iky) * N_slice;
  const cuComplex* v_base =
      V_basis + static_cast<std::size_t>(iky) * static_cast<std::size_t>(max_vecs_stride) * N_slice;
  const cuComplex* c_ptr = coeffs + static_cast<std::size_t>(iky) * static_cast<std::size_t>(k_vecs);

  const std::size_t stride = static_cast<std::size_t>(gridDim.x) * static_cast<std::size_t>(blockDim.x);
  for (std::size_t elem = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x; elem < N_slice;
       elem += stride) {
    float wx = w_ptr[elem].x;
    float wy = w_ptr[elem].y;
    for (int iv = 0; iv < k_vecs; ++iv) {
      const cuComplex c = c_ptr[iv];
      const cuComplex v = v_base[static_cast<std::size_t>(iv) * N_slice + elem];
      const float prod_x = sub_rn(mul_rn(c.x, v.x), mul_rn(c.y, v.y));
      const float prod_y = add_rn(mul_rn(c.x, v.y), mul_rn(c.y, v.x));
      wx = sub_rn(wx, prod_x);
      wy = sub_rn(wy, prod_y);
    }
    w_ptr[elem] = make_cuComplex(wx, wy);
  }
}

// Writes V_basis[iky, dst_vec] = inv_norms[iky] * src_slices[iky] for active ky.
__global__ void batched_scale_to_basis(const cuComplex* __restrict__ src_slices,
                                       cuComplex* __restrict__ V_basis,
                                       const float* __restrict__ inv_norms,
                                       const unsigned char* __restrict__ active_ky,
                                       int dst_vec,
                                       int max_vecs_stride,
                                       std::size_t N_slice) {
  const int iky = static_cast<int>(blockIdx.y);
  if (active_ky[iky] == 0) return;

  const float alpha = inv_norms[iky];
  const cuComplex* src = src_slices + static_cast<std::size_t>(iky) * N_slice;
  cuComplex* dst = V_basis + (static_cast<std::size_t>(iky) * static_cast<std::size_t>(max_vecs_stride) +
                              static_cast<std::size_t>(dst_vec)) *
                                 N_slice;

  const std::size_t stride = static_cast<std::size_t>(gridDim.x) * static_cast<std::size_t>(blockDim.x);
  for (std::size_t elem = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x; elem < N_slice;
       elem += stride) {
    const cuComplex s = src[elem];
    dst[elem] = make_cuComplex(mul_rn(alpha, s.x), mul_rn(alpha, s.y));
  }
}

// Scales contiguous slices in place: slices[iky] *= scales[iky] for selected ky.
__global__ void batched_scale_slices_inplace(cuComplex* __restrict__ slices,
                                             const float* __restrict__ scales,
                                             const unsigned char* __restrict__ select_ky,
                                             std::size_t N_slice) {
  const int iky = static_cast<int>(blockIdx.y);
  if (select_ky[iky] == 0) return;

  const float alpha = scales[iky];
  cuComplex* ptr = slices + static_cast<std::size_t>(iky) * N_slice;
  const std::size_t stride = static_cast<std::size_t>(gridDim.x) * static_cast<std::size_t>(blockDim.x);
  for (std::size_t elem = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x; elem < N_slice;
       elem += stride) {
    const cuComplex s = ptr[elem];
    ptr[elem] = make_cuComplex(mul_rn(alpha, s.x), mul_rn(alpha, s.y));
  }
}

// Computes V_dst[iky, out_col] = sum_{row=0}^{n_src-1} Z_mat[(iky * n_dst + out_col) * n_src + row] * V_src[iky, row].
__global__ void batched_basis_combine(const cuComplex* __restrict__ V_src,
                                      cuComplex* __restrict__ V_dst,
                                      const cuComplex* __restrict__ Z_mat,
                                      const unsigned char* __restrict__ select_ky,
                                      int n_src,
                                      int n_dst,
                                      int src_vec_stride,
                                      int dst_vec_stride,
                                      std::size_t N_slice) {
  const int out_col = static_cast<int>(blockIdx.y);
  const int iky = static_cast<int>(blockIdx.z);
  if (select_ky[iky] == 0) return;

  const cuComplex* src_base =
      V_src + static_cast<std::size_t>(iky) * static_cast<std::size_t>(src_vec_stride) * N_slice;
  cuComplex* dst_ptr = V_dst + (static_cast<std::size_t>(iky) * static_cast<std::size_t>(dst_vec_stride) +
                                static_cast<std::size_t>(out_col)) *
                                   N_slice;
  const cuComplex* z_col =
      Z_mat + (static_cast<std::size_t>(iky) * static_cast<std::size_t>(n_dst) + static_cast<std::size_t>(out_col)) *
                  static_cast<std::size_t>(n_src);

  const std::size_t stride = static_cast<std::size_t>(gridDim.x) * static_cast<std::size_t>(blockDim.x);
  for (std::size_t elem = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x; elem < N_slice;
       elem += stride) {
    float rx = 0.0f;
    float ry = 0.0f;
    for (int row = 0; row < n_src; ++row) {
      const cuComplex z = z_col[row];
      if (z.x == 0.0f && z.y == 0.0f) continue;
      const cuComplex v = src_base[static_cast<std::size_t>(row) * N_slice + elem];
      rx = add_rn(rx, sub_rn(mul_rn(z.x, v.x), mul_rn(z.y, v.y)));
      ry = add_rn(ry, add_rn(mul_rn(z.x, v.y), mul_rn(z.y, v.x)));
    }
    dst_ptr[elem] = make_cuComplex(rx, ry);
  }
}

// Copies V_tmp[iky, 0..n_keep-1] into V_basis[iky, 0..n_keep-1] and V_basis[iky, src_tail_vec] into V_basis[iky, n_keep].
__global__ void batched_commit_restart_basis(const cuComplex* __restrict__ V_tmp,
                                             cuComplex* __restrict__ V_basis,
                                             const unsigned char* __restrict__ active_ky,
                                             int n_keep,
                                             int src_tail_vec,
                                             int tmp_vec_stride,
                                             int basis_vec_stride,
                                             std::size_t N_slice) {
  const int col = static_cast<int>(blockIdx.y);
  const int iky = static_cast<int>(blockIdx.z);
  if (active_ky[iky] == 0) return;

  const cuComplex* src =
      (col < n_keep)
          ? (V_tmp + (static_cast<std::size_t>(iky) * static_cast<std::size_t>(tmp_vec_stride) +
                      static_cast<std::size_t>(col)) *
                         N_slice)
          : (V_basis + (static_cast<std::size_t>(iky) * static_cast<std::size_t>(basis_vec_stride) +
                        static_cast<std::size_t>(src_tail_vec)) *
                           N_slice);
  cuComplex* dst =
      V_basis +
      (static_cast<std::size_t>(iky) * static_cast<std::size_t>(basis_vec_stride) + static_cast<std::size_t>(col)) *
          N_slice;

  if (src == dst) return;
  const std::size_t stride = static_cast<std::size_t>(gridDim.x) * static_cast<std::size_t>(blockDim.x);
  for (std::size_t elem = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x; elem < N_slice;
       elem += stride) {
    dst[elem] = src[elem];
  }
}

// Pass 1 for scale-invariant Rayleigh reductions: per-ky max(|g.x|,|g.y|) and max(|Lg.x|,|Lg.y|),
// propagating any NaN/Inf. Used to select exact power-of-two scaling before squaring so neither
// FTZ underflow (e.g. 2^-70 -> 2^-140 -> 0) nor FP32 overflow (e.g. 2^70 -> 2^140 -> Inf) occurs.
__global__ void batched_rayleigh_maxabs(const cuComplex* __restrict__ g_slices,
                                        const cuComplex* __restrict__ Lg_slices,
                                        const unsigned char* __restrict__ select_ky,
                                        float2* __restrict__ max_partials,
                                        std::size_t N_slice,
                                        int n_chunks) {
  const int chunk = static_cast<int>(blockIdx.x);
  const int iky = static_cast<int>(blockIdx.y);
  const std::size_t out_idx =
      static_cast<std::size_t>(iky) * static_cast<std::size_t>(n_chunks) + static_cast<std::size_t>(chunk);

  if (select_ky[iky] == 0) {
    if (threadIdx.x == 0) max_partials[out_idx] = make_float2(0.0f, 0.0f);
    return;
  }

  const std::size_t chunk_len =
      (N_slice + static_cast<std::size_t>(n_chunks) - 1) / static_cast<std::size_t>(n_chunks);
  const std::size_t start = static_cast<std::size_t>(chunk) * chunk_len;
  const std::size_t end = (start + chunk_len < N_slice) ? (start + chunk_len) : N_slice;
  const cuComplex* g_ptr = g_slices + static_cast<std::size_t>(iky) * N_slice;
  const cuComplex* Lg_ptr = Lg_slices + static_cast<std::size_t>(iky) * N_slice;

  float mg = 0.0f;
  float ml = 0.0f;
  for (std::size_t i = start + threadIdx.x; i < end; i += kBlockThreads) {
    const cuComplex g = g_ptr[i];
    const cuComplex lg = Lg_ptr[i];
    mg = max_mag_propagate_nonfinite(mg, fabsf(g.x));
    mg = max_mag_propagate_nonfinite(mg, fabsf(g.y));
    ml = max_mag_propagate_nonfinite(ml, fabsf(lg.x));
    ml = max_mag_propagate_nonfinite(ml, fabsf(lg.y));
  }

  __shared__ float s_mg[kBlockThreads];
  __shared__ float s_ml[kBlockThreads];
  s_mg[threadIdx.x] = mg;
  s_ml[threadIdx.x] = ml;
  __syncthreads();

  for (int offset = kBlockThreads / 2; offset > 0; offset >>= 1) {
    if (static_cast<int>(threadIdx.x) < offset) {
      s_mg[threadIdx.x] = max_mag_propagate_nonfinite(s_mg[threadIdx.x], s_mg[threadIdx.x + offset]);
      s_ml[threadIdx.x] = max_mag_propagate_nonfinite(s_ml[threadIdx.x], s_ml[threadIdx.x + offset]);
    }
    __syncthreads();
  }

  if (threadIdx.x == 0) {
    max_partials[out_idx] = make_float2(s_mg[0], s_ml[0]);
  }
}

// Fused power-of-two-scaled double-float reduction of <s_g*g, s_l*Lg>, ||s_g*g||^2, and ||s_l*Lg||^2 per selected ky.
// Exact power-of-two scales (s_g, s_l) preserve all mantissa bits while keeping squared magnitudes in [0, 1].
__global__ void batched_rayleigh_dd(const cuComplex* __restrict__ g_slices,
                                    const cuComplex* __restrict__ Lg_slices,
                                    const float2* __restrict__ gl_scales,
                                    const unsigned char* __restrict__ select_ky,
                                    float4* __restrict__ gLg_partials,
                                    float2* __restrict__ gg_partials,
                                    float2* __restrict__ LgLg_partials,
                                    std::size_t N_slice,
                                    int n_chunks) {
  const int chunk = static_cast<int>(blockIdx.x);
  const int iky = static_cast<int>(blockIdx.y);
  const std::size_t out_idx =
      static_cast<std::size_t>(iky) * static_cast<std::size_t>(n_chunks) + static_cast<std::size_t>(chunk);

  if (select_ky[iky] == 0) {
    if (threadIdx.x == 0) {
      gLg_partials[out_idx] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      gg_partials[out_idx] = make_float2(0.0f, 0.0f);
      LgLg_partials[out_idx] = make_float2(0.0f, 0.0f);
    }
    return;
  }

  const std::size_t chunk_len =
      (N_slice + static_cast<std::size_t>(n_chunks) - 1) / static_cast<std::size_t>(n_chunks);
  const std::size_t start = static_cast<std::size_t>(chunk) * chunk_len;
  const std::size_t end = (start + chunk_len < N_slice) ? (start + chunk_len) : N_slice;
  const cuComplex* g_ptr = g_slices + static_cast<std::size_t>(iky) * N_slice;
  const cuComplex* Lg_ptr = Lg_slices + static_cast<std::size_t>(iky) * N_slice;
  const float sg = gl_scales[iky].x;
  const float sl = gl_scales[iky].y;

  Df re_acc{0.0f, 0.0f}, im_acc{0.0f, 0.0f}, gg_acc{0.0f, 0.0f}, ll_acc{0.0f, 0.0f};
  for (std::size_t i = start + threadIdx.x; i < end; i += kBlockThreads) {
    const cuComplex g_raw = g_ptr[i];
    const cuComplex lg_raw = Lg_ptr[i];
    const float gx = mul_rn(g_raw.x, sg);
    const float gy = mul_rn(g_raw.y, sg);
    const float lx = mul_rn(lg_raw.x, sl);
    const float ly = mul_rn(lg_raw.y, sl);
    re_acc = df_add(re_acc, two_prod(gx, lx));
    re_acc = df_add(re_acc, two_prod(gy, ly));
    im_acc = df_add(im_acc, two_prod(gx, ly));
    im_acc = df_add(im_acc, two_prod(-gy, lx));
    gg_acc = df_add(gg_acc, two_prod(gx, gx));
    gg_acc = df_add(gg_acc, two_prod(gy, gy));
    ll_acc = df_add(ll_acc, two_prod(lx, lx));
    ll_acc = df_add(ll_acc, two_prod(ly, ly));
  }

  __shared__ Df s_re[kBlockThreads], s_im[kBlockThreads], s_gg[kBlockThreads], s_ll[kBlockThreads];
  s_re[threadIdx.x] = re_acc;
  s_im[threadIdx.x] = im_acc;
  s_gg[threadIdx.x] = gg_acc;
  s_ll[threadIdx.x] = ll_acc;
  __syncthreads();

  for (int offset = kBlockThreads / 2; offset > 0; offset >>= 1) {
    if (static_cast<int>(threadIdx.x) < offset) {
      s_re[threadIdx.x] = df_add(s_re[threadIdx.x], s_re[threadIdx.x + offset]);
      s_im[threadIdx.x] = df_add(s_im[threadIdx.x], s_im[threadIdx.x + offset]);
      s_gg[threadIdx.x] = df_add(s_gg[threadIdx.x], s_gg[threadIdx.x + offset]);
      s_ll[threadIdx.x] = df_add(s_ll[threadIdx.x], s_ll[threadIdx.x + offset]);
    }
    __syncthreads();
  }

  if (threadIdx.x == 0) {
    gLg_partials[out_idx] = make_float4(s_re[0].hi, s_re[0].lo, s_im[0].hi, s_im[0].lo);
    gg_partials[out_idx] = make_float2(s_gg[0].hi, s_gg[0].lo);
    LgLg_partials[out_idx] = make_float2(s_ll[0].hi, s_ll[0].lo);
  }
}

// Pass 1 for scale-invariant direct residual: pre-scales Lg by exact power-of-two s_pre and g by s_g
// BEFORE subtraction so (Lg * s_pre) - (lam * s_pre / s_g) * (g * s_g) has O(1) operands (preventing
// FTZ subnormal flush during subtraction even at m = 2^-126), then finds per-ky max_i max(|dx|, |dy|).
__global__ void batched_residual_maxabs_dd(const cuComplex* __restrict__ g_slices,
                                           const cuComplex* __restrict__ Lg_slices,
                                           const float4* __restrict__ lambdas_df,
                                           const float2* __restrict__ pre_scales,
                                           const unsigned char* __restrict__ select_ky,
                                           float* __restrict__ max_partials,
                                           std::size_t N_slice,
                                           int n_chunks) {
  const int chunk = static_cast<int>(blockIdx.x);
  const int iky = static_cast<int>(blockIdx.y);
  const std::size_t out_idx =
      static_cast<std::size_t>(iky) * static_cast<std::size_t>(n_chunks) + static_cast<std::size_t>(chunk);

  if (select_ky[iky] == 0) {
    if (threadIdx.x == 0) max_partials[out_idx] = 0.0f;
    return;
  }

  const std::size_t chunk_len =
      (N_slice + static_cast<std::size_t>(n_chunks) - 1) / static_cast<std::size_t>(n_chunks);
  const std::size_t start = static_cast<std::size_t>(chunk) * chunk_len;
  const std::size_t end = (start + chunk_len < N_slice) ? (start + chunk_len) : N_slice;
  const cuComplex* g_ptr = g_slices + static_cast<std::size_t>(iky) * N_slice;
  const cuComplex* Lg_ptr = Lg_slices + static_cast<std::size_t>(iky) * N_slice;
  const float4 lam4 = lambdas_df[iky];
  const Df lam_re{lam4.x, lam4.y};
  const Df lam_im{lam4.z, lam4.w};
  const float sg = pre_scales[iky].x;
  const float sp = pre_scales[iky].y;

  float mr = 0.0f;
  for (std::size_t i = start + threadIdx.x; i < end; i += kBlockThreads) {
    const cuComplex g_raw = g_ptr[i];
    const cuComplex lg_raw = Lg_ptr[i];
    const float gx = mul_rn(g_raw.x, sg);
    const float gy = mul_rn(g_raw.y, sg);
    const float lx = mul_rn(lg_raw.x, sp);
    const float ly = mul_rn(lg_raw.y, sp);
    const Df lam_gx = df_sub(df_mul_f(lam_re, gx), df_mul_f(lam_im, gy));
    const Df lam_gy = df_add(df_mul_f(lam_re, gy), df_mul_f(lam_im, gx));
    const Df dx = df_sub(Df{lx, 0.0f}, lam_gx);
    const Df dy = df_sub(Df{ly, 0.0f}, lam_gy);
    mr = max_mag_propagate_nonfinite(mr, fabsf(dx.hi));
    mr = max_mag_propagate_nonfinite(mr, fabsf(dy.hi));
  }

  __shared__ float s_mr[kBlockThreads];
  s_mr[threadIdx.x] = mr;
  __syncthreads();

  for (int offset = kBlockThreads / 2; offset > 0; offset >>= 1) {
    if (static_cast<int>(threadIdx.x) < offset) {
      s_mr[threadIdx.x] = max_mag_propagate_nonfinite(s_mr[threadIdx.x], s_mr[threadIdx.x + offset]);
    }
    __syncthreads();
  }

  if (threadIdx.x == 0) {
    max_partials[out_idx] = s_mr[0];
  }
}

// Pass 2 for scale-invariant direct residual norm squared ||s_post * s_pre * (L g - lambda * g)||_2^2.
// Pre-scales operands before double-float subtraction and post-scales differences by exact power-of-two
// s_post before squaring (0 FP64 SASS, zero FTZ subnormal flush and zero FP32 overflow).
__global__ void batched_residual_norm2_dd(const cuComplex* __restrict__ g_slices,
                                          const cuComplex* __restrict__ Lg_slices,
                                          const float4* __restrict__ lambdas_df,
                                          const float2* __restrict__ pre_scales,
                                          const float* __restrict__ res_scales,
                                          const unsigned char* __restrict__ select_ky,
                                          float2* __restrict__ res2_partials,
                                          std::size_t N_slice,
                                          int n_chunks) {
  const int chunk = static_cast<int>(blockIdx.x);
  const int iky = static_cast<int>(blockIdx.y);
  const std::size_t out_idx =
      static_cast<std::size_t>(iky) * static_cast<std::size_t>(n_chunks) + static_cast<std::size_t>(chunk);

  if (select_ky[iky] == 0) {
    if (threadIdx.x == 0) res2_partials[out_idx] = make_float2(0.0f, 0.0f);
    return;
  }

  const std::size_t chunk_len =
      (N_slice + static_cast<std::size_t>(n_chunks) - 1) / static_cast<std::size_t>(n_chunks);
  const std::size_t start = static_cast<std::size_t>(chunk) * chunk_len;
  const std::size_t end = (start + chunk_len < N_slice) ? (start + chunk_len) : N_slice;
  const cuComplex* g_ptr = g_slices + static_cast<std::size_t>(iky) * N_slice;
  const cuComplex* Lg_ptr = Lg_slices + static_cast<std::size_t>(iky) * N_slice;
  const float4 lam4 = lambdas_df[iky];
  const Df lam_re{lam4.x, lam4.y};
  const Df lam_im{lam4.z, lam4.w};
  const float sg = pre_scales[iky].x;
  const float sp = pre_scales[iky].y;
  const float sr = res_scales[iky];

  Df acc{0.0f, 0.0f};
  for (std::size_t i = start + threadIdx.x; i < end; i += kBlockThreads) {
    const cuComplex g_raw = g_ptr[i];
    const cuComplex lg_raw = Lg_ptr[i];
    const float gx = mul_rn(g_raw.x, sg);
    const float gy = mul_rn(g_raw.y, sg);
    const float lx = mul_rn(lg_raw.x, sp);
    const float ly = mul_rn(lg_raw.y, sp);
    const Df lam_gx = df_sub(df_mul_f(lam_re, gx), df_mul_f(lam_im, gy));
    const Df lam_gy = df_add(df_mul_f(lam_re, gy), df_mul_f(lam_im, gx));
    const Df dx = df_sub(Df{lx, 0.0f}, lam_gx);
    const Df dy = df_sub(Df{ly, 0.0f}, lam_gy);
    const Df dx_s{mul_rn(dx.hi, sr), mul_rn(dx.lo, sr)};
    const Df dy_s{mul_rn(dy.hi, sr), mul_rn(dy.lo, sr)};
    acc = df_add(acc, df_sqr(dx_s));
    acc = df_add(acc, df_sqr(dy_s));
  }

  __shared__ Df s_acc[kBlockThreads];
  s_acc[threadIdx.x] = acc;
  __syncthreads();

  for (int offset = kBlockThreads / 2; offset > 0; offset >>= 1) {
    if (static_cast<int>(threadIdx.x) < offset) {
      s_acc[threadIdx.x] = df_add(s_acc[threadIdx.x], s_acc[threadIdx.x + offset]);
    }
    __syncthreads();
  }

  if (threadIdx.x == 0) res2_partials[out_idx] = make_float2(s_acc[0].hi, s_acc[0].lo);
}

// Copies selected ky slices from src_slices to dst_slices (used to save best/converged eigenmodes).
__global__ void batched_copy_selected_slices(const cuComplex* __restrict__ src_slices,
                                             cuComplex* __restrict__ dst_slices,
                                             const unsigned char* __restrict__ select_ky,
                                             std::size_t N_slice) {
  const int iky = static_cast<int>(blockIdx.y);
  if (select_ky[iky] == 0) return;

  const cuComplex* src = src_slices + static_cast<std::size_t>(iky) * N_slice;
  cuComplex* dst = dst_slices + static_cast<std::size_t>(iky) * N_slice;
  const std::size_t stride = static_cast<std::size_t>(gridDim.x) * static_cast<std::size_t>(blockDim.x);
  for (std::size_t elem = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x; elem < N_slice;
       elem += stride) {
    dst[elem] = src[elem];
  }
}

// Deterministic fallback seeder for any active ky slice whose initial vector or breakdown tail is identically zero.
__global__ void batched_seed_slices(cuComplex* __restrict__ slices,
                                    const unsigned char* __restrict__ select_ky,
                                    std::size_t P,
                                    std::size_t N_slice,
                                    int Nakx,
                                    unsigned int seed) {
  const int iky = static_cast<int>(blockIdx.y);
  if (select_ky[iky] == 0) return;

  cuComplex* dst = slices + static_cast<std::size_t>(iky) * N_slice;
  const std::size_t stride = static_cast<std::size_t>(gridDim.x) * static_cast<std::size_t>(blockDim.x);
  for (std::size_t elem = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x; elem < N_slice;
       elem += stride) {
    const std::size_t p = elem % P;
    const bool masked = (iky == 0) && ((p % static_cast<std::size_t>(Nakx)) == 0);
    if (masked) {
      dst[elem] = make_cuComplex(0.0f, 0.0f);
      continue;
    }
    unsigned int h = seed ^ (static_cast<unsigned int>(iky + 1) * 747796405u) ^
                     (static_cast<unsigned int>(elem + 1) * 2891336453u);
    h ^= h >> 16;
    h *= 2246822519u;
    h ^= h >> 13;
    const float rx = static_cast<float>(static_cast<int>(h & 0xFFFFu) - 32768) * (1.0f / 32768.0f);
    const float ry = static_cast<float>(static_cast<int>((h >> 16) & 0xFFFFu) - 32768) * (1.0f / 32768.0f);
    dst[elem] = make_cuComplex(rx, ry);
  }
}

}  // namespace eig_kernels

namespace {

int capped_grid_x(std::size_t n_elems) {
  const std::size_t blocks = (n_elems + eig_kernels::kBlockThreads - 1) / eig_kernels::kBlockThreads;
  return static_cast<int>(std::min<std::size_t>(std::max<std::size_t>(blocks, 1), 65535));
}

int choose_n_chunks(std::size_t N_slice) {
  const std::size_t raw = (N_slice + 4095) / 4096;
  return static_cast<int>(std::max<std::size_t>(1, std::min<std::size_t>(raw, 64)));
}

// Host helper choosing an exact power-of-two FP32 scale 2^shift mapping a positive finite max-abs
// value into [0.5, 1.0) so squaring never suffers FTZ underflow or FP32 overflow.
inline void choose_pow2_scale(double max_abs, int& shift_out, float& scale_out) {
  if (!std::isfinite(max_abs) || !(max_abs > 0.0)) {
    shift_out = 0;
    scale_out = 1.0f;
    return;
  }
  int exp_val = 0;
  (void)std::frexp(max_abs, &exp_val);
  shift_out = std::max(-125, std::min(125, -exp_val));
  scale_out = std::ldexp(1.0f, shift_out);
}

// Nonfinite-preserving host max of non-negative doubles.
inline double host_max_propagate_nonfinite(double a, double b) {
  if (!std::isfinite(a)) return a;
  if (!std::isfinite(b)) return b;
  return (a >= b) ? a : b;
}

template <typename T>
struct DevBuf {
  T* ptr = nullptr;
  std::size_t count = 0;

  void allocate(std::size_t n) {
    free_buf();
    count = n;
    if (n > 0) checkCuda(cudaMalloc(reinterpret_cast<void**>(&ptr), n * sizeof(T)));
  }
  void free_buf() {
    if (ptr) {
      cudaFree(ptr);
      ptr = nullptr;
    }
    count = 0;
  }
  ~DevBuf() { free_buf(); }
  DevBuf() = default;
  DevBuf(const DevBuf&) = delete;
  DevBuf& operator=(const DevBuf&) = delete;
};

}  // namespace

LinearEigensolver::LinearEigensolver(Linear* linear, Solver* solver, Parameters* pars, Grids* grids, Geometry* geo)
    : linear_(linear), solver_(solver), pars_(pars), grids_(grids), geo_(geo) {}

LinearEigensolver::~LinearEigensolver() = default;

gx_eig::RayleighValidation LinearEigensolver::evaluate_rayleigh_gpu(const cuComplex* g_d, const cuComplex* Lg_d,
                                                                    std::size_t n_elems) {
  if (!g_d || !Lg_d || n_elems == 0) return {};
  const int n_chunks = choose_n_chunks(n_elems);
  DevBuf<unsigned char> sel_d;
  DevBuf<float4> dot_d, lam_df_d;
  DevBuf<float2> gg_d, ll_d, res2_d, gl_max_d, gl_scale_d;
  DevBuf<float> r_max_d, r_scale_d;
  sel_d.allocate(1);
  dot_d.allocate(static_cast<std::size_t>(n_chunks));
  gg_d.allocate(static_cast<std::size_t>(n_chunks));
  ll_d.allocate(static_cast<std::size_t>(n_chunks));
  res2_d.allocate(static_cast<std::size_t>(n_chunks));
  gl_max_d.allocate(static_cast<std::size_t>(n_chunks));
  gl_scale_d.allocate(1);
  r_max_d.allocate(static_cast<std::size_t>(n_chunks));
  r_scale_d.allocate(1);
  lam_df_d.allocate(1);
  const unsigned char one = 1;
  CP_TO_GPU(sel_d.ptr, &one, 1);

  // Pass 1: scale-invariant max-abs for g and Lg.
  eig_kernels::batched_rayleigh_maxabs<<<dim3(n_chunks, 1), eig_kernels::kBlockThreads>>>(
      g_d, Lg_d, sel_d.ptr, gl_max_d.ptr, n_elems, n_chunks);
  std::vector<float2> gl_max_h(static_cast<std::size_t>(n_chunks));
  CP_TO_CPU(gl_max_h.data(), gl_max_d.ptr, gl_max_h.size() * sizeof(float2));
  double max_g = 0.0, max_l = 0.0;
  for (int c = 0; c < n_chunks; ++c) {
    max_g = host_max_propagate_nonfinite(max_g, static_cast<double>(gl_max_h[c].x));
    max_l = host_max_propagate_nonfinite(max_l, static_cast<double>(gl_max_h[c].y));
  }
  if (!std::isfinite(max_g) || !std::isfinite(max_l) || !(max_g > 0.0)) return {};

  int shift_g = 0, shift_l = 0;
  float sg = 1.0f, sl = 1.0f;
  choose_pow2_scale(max_g, shift_g, sg);
  choose_pow2_scale(max_l, shift_l, sl);
  const float2 gl_sc = make_float2(sg, sl);
  CP_TO_GPU(gl_scale_d.ptr, &gl_sc, sizeof(float2));

  // Pass 2: power-of-two-scaled Rayleigh reductions, rescaled in FP64 on host.
  eig_kernels::batched_rayleigh_dd<<<dim3(n_chunks, 1), eig_kernels::kBlockThreads>>>(
      g_d, Lg_d, gl_scale_d.ptr, sel_d.ptr, dot_d.ptr, gg_d.ptr, ll_d.ptr, n_elems, n_chunks);
  std::vector<float4> dot_h(static_cast<std::size_t>(n_chunks));
  std::vector<float2> gg_h(static_cast<std::size_t>(n_chunks)), ll_h(static_cast<std::size_t>(n_chunks)),
      res2_h(static_cast<std::size_t>(n_chunks));
  CP_TO_CPU(dot_h.data(), dot_d.ptr, dot_h.size() * sizeof(float4));
  CP_TO_CPU(gg_h.data(), gg_d.ptr, gg_h.size() * sizeof(float2));
  CP_TO_CPU(ll_h.data(), ll_d.ptr, ll_h.size() * sizeof(float2));

  double re_s = 0.0, im_s = 0.0, gg_s = 0.0, ll_s = 0.0;
  for (int c = 0; c < n_chunks; ++c) {
    re_s += static_cast<double>(dot_h[c].x) + static_cast<double>(dot_h[c].y);
    im_s += static_cast<double>(dot_h[c].z) + static_cast<double>(dot_h[c].w);
    gg_s += static_cast<double>(gg_h[c].x) + static_cast<double>(gg_h[c].y);
    ll_s += static_cast<double>(ll_h[c].x) + static_cast<double>(ll_h[c].y);
  }
  const double re = std::ldexp(re_s, -(shift_g + shift_l));
  const double im = std::ldexp(im_s, -(shift_g + shift_l));
  const double gg = std::ldexp(gg_s, -2 * shift_g);
  const double ll = std::ldexp(ll_s, -2 * shift_l);
  if (!std::isfinite(re) || !std::isfinite(im) || !std::isfinite(gg) || !(gg > 0.0) || !(std::sqrt(gg) > 1.0e-30) ||
      !std::isfinite(ll) || ll < 0.0) {
    return {};
  }
  const double lam_re = re / gg;
  const double lam_im = im / gg;
  if (!std::isfinite(lam_re) || !std::isfinite(lam_im)) return {};
  const double max_term = std::max(max_l, std::hypot(lam_re, lam_im) * max_g);
  int shift_pre = 0;
  float sp = 1.0f;
  choose_pow2_scale(max_term, shift_pre, sp);
  const float2 pre_sc = make_float2(sg, sp);
  CP_TO_GPU(gl_scale_d.ptr, &pre_sc, sizeof(float2));

  const double lam_re_s = std::ldexp(lam_re, shift_pre - shift_g);
  const double lam_im_s = std::ldexp(lam_im, shift_pre - shift_g);
  const float re_hi = static_cast<float>(lam_re_s);
  const float re_lo = static_cast<float>(lam_re_s - static_cast<double>(re_hi));
  const float im_hi = static_cast<float>(lam_im_s);
  const float im_lo = static_cast<float>(lam_im_s - static_cast<double>(im_hi));
  if (!std::isfinite(re_hi) || !std::isfinite(re_lo) || !std::isfinite(im_hi) || !std::isfinite(im_lo)) return {};
  const float4 lam4 = make_float4(re_hi, re_lo, im_hi, im_lo);
  CP_TO_GPU(lam_df_d.ptr, &lam4, sizeof(float4));

  // Residual Pass 1: max-abs of pre-scaled double-float (s_pre*Lg - lam_s*(s_g*g)).
  eig_kernels::batched_residual_maxabs_dd<<<dim3(n_chunks, 1), eig_kernels::kBlockThreads>>>(
      g_d, Lg_d, lam_df_d.ptr, gl_scale_d.ptr, sel_d.ptr, r_max_d.ptr, n_elems, n_chunks);
  std::vector<float> r_max_h(static_cast<std::size_t>(n_chunks));
  CP_TO_CPU(r_max_h.data(), r_max_d.ptr, r_max_h.size() * sizeof(float));
  double max_r = 0.0;
  for (int c = 0; c < n_chunks; ++c) {
    max_r = host_max_propagate_nonfinite(max_r, static_cast<double>(r_max_h[c]));
  }
  if (!std::isfinite(max_r)) return {};

  double res2 = 0.0;
  if (max_r > 0.0) {
    int shift_r = 0;
    float sr = 1.0f;
    choose_pow2_scale(max_r, shift_r, sr);
    CP_TO_GPU(r_scale_d.ptr, &sr, sizeof(float));
    eig_kernels::batched_residual_norm2_dd<<<dim3(n_chunks, 1), eig_kernels::kBlockThreads>>>(
        g_d, Lg_d, lam_df_d.ptr, gl_scale_d.ptr, r_scale_d.ptr, sel_d.ptr, res2_d.ptr, n_elems, n_chunks);
    CP_TO_CPU(res2_h.data(), res2_d.ptr, res2_h.size() * sizeof(float2));
    double res2_s = 0.0;
    for (int c = 0; c < n_chunks; ++c) {
      res2_s += static_cast<double>(res2_h[c].x) + static_cast<double>(res2_h[c].y);
    }
    res2 = std::ldexp(res2_s, -2 * (shift_pre + shift_r));
  }
  return gx_eig::validate_rayleigh_reductions(re, im, gg, ll, res2, 1.0e-30, max_term, n_elems);
}

EigensolverReport LinearEigensolver::solve(MomentsG** G, Fields* fields) {
  using gx_eig::c64;
  using gx_eig::ComplexMatrix;

  EigensolverReport report;
  const int Naky = grids_->Naky;
  const int Nakx = grids_->Nakx;
  const int Nspecies = grids_->Nspecies;
  const std::size_t P = element_count(grids_->Nakx, grids_->Nz, grids_->Nl, grids_->Nm);
  const std::size_t N_slice_local = static_cast<std::size_t>(Nspecies) * P;
  const std::size_t N_slice_global =
      element_count(grids_->Nakx, grids_->Nz, grids_->Nl, grids_->Nm_glob, grids_->Nspecies_glob);

  // Determine which ky slices are active.
  std::vector<unsigned char> active_ky_h(static_cast<std::size_t>(Naky), 0);
  report.modes.resize(static_cast<std::size_t>(Naky));
  for (int iky = 0; iky < Naky; ++iky) {
    report.modes[iky].iky = iky;
    report.modes[iky].ky = grids_->ky_h[iky];
    bool active = false;
    if (pars_->init_single) {
      active = (iky == pars_->iky_single) && !(iky == 0 && Nakx == 1);
    } else {
      active = (iky > 0);
    }
    active_ky_h[iky] = active ? 1 : 0;
    report.modes[iky].active = active;
    if (active) ++report.active_modes;
  }

  if (report.active_modes == 0) {
    report.empty_active_set = true;
    report.all_converged = false;
    if (pars_->iproc == 0) {
      printf("Warning: Linear Eigensolver found 0 active ky modes (check nky / init_single / iky_single).\n");
      fflush(stdout);
    }
    return report;
  }

  // Instantiate GX's linear RK4 timestepper for exact CFL dt_op and CUDA-graph-captured exponential propagation.
  RungeKutta4 rk4(linear_, nullptr, solver_, pars_, grids_, nullptr, nullptr, pars_->dt);
  if (!pars_->fixed_dt) rk4.set_timestep(fields);
  const double dt_op = rk4.get_dt();
  if (!std::isfinite(dt_op) || !(dt_op > 0.0)) {
    if (pars_->iproc == 0) {
      printf("Error: Linear Eigensolver requires finite positive dt_op (got %g).\n", dt_op);
    }
    exit(1);
  }

  if (pars_->eig_nev != 1) {
    if (pars_->iproc == 0) {
      printf("Error: [Eigensolver] nev = %d is not supported; only nev = 1 per ky is implemented.\n", pars_->eig_nev);
    }
    exit(1);
  }
  if (N_slice_global < 2) {
    if (pars_->iproc == 0) {
      printf("Error: Linear Eigensolver requires per-ky state dimension >= 2 (got %zu).\n", N_slice_global);
    }
    exit(1);
  }

  const int nev = 1;
  const int max_dim_cap = static_cast<int>(std::min<std::size_t>(N_slice_global, 128));
  if (pars_->eig_krylov_dim > 0) {
    if (pars_->eig_krylov_dim < 2 || static_cast<std::size_t>(pars_->eig_krylov_dim) > N_slice_global ||
        pars_->eig_krylov_dim > 128) {
      if (pars_->iproc == 0) {
        printf("Error: [Eigensolver] krylov_dim = %d is out of valid range [2, %d] for state dimension %zu.\n",
               pars_->eig_krylov_dim, max_dim_cap, N_slice_global);
      }
      exit(1);
    }
  }
  int krylov_dim = (pars_->eig_krylov_dim > 0) ? pars_->eig_krylov_dim : std::min(32, max_dim_cap);
  if (pars_->eig_keep_dim > 0 && (pars_->eig_keep_dim < nev || pars_->eig_keep_dim >= krylov_dim)) {
    if (pars_->iproc == 0) {
      printf("Error: [Eigensolver] keep_dim = %d is invalid for effective krylov_dim = %d (must satisfy 1 <= keep_dim < krylov_dim).\n",
             pars_->eig_keep_dim, krylov_dim);
    }
    exit(1);
  }
  int keep_dim =
      (pars_->eig_keep_dim > 0) ? pars_->eig_keep_dim : std::max(nev, std::min(krylov_dim / 2, nev + 10));
  keep_dim = std::max(nev, std::min(keep_dim, krylov_dim - 1));
  const int max_restarts = std::max(1, pars_->eig_max_restarts);
  const double tol = static_cast<double>(pars_->eig_tol);

  // Select exponential propagation window tau = n_sub * dt_op with strict overflow checking before int narrowing.
  int n_sub = 4;
  if (pars_->eig_tau > 0.0f) {
    const double ratio = static_cast<double>(pars_->eig_tau) / dt_op;
    const double max_int_d = static_cast<double>(std::numeric_limits<int>::max());
    if (!std::isfinite(ratio) || ratio < 0.0 || ratio > max_int_d) {
      if (pars_->iproc == 0) {
        printf("Error: [Eigensolver] tau / dt_op = %.6e exceeds valid 32-bit substep range [1, %d] (tau=%g, dt_op=%g).\n",
               ratio, std::numeric_limits<int>::max(), pars_->eig_tau, dt_op);
      }
      exit(1);
    }
    const long long raw_sub = std::llround(ratio);
    if (raw_sub < 1LL || raw_sub > static_cast<long long>(std::numeric_limits<int>::max())) {
      if (pars_->iproc == 0) {
        printf("Error: [Eigensolver] rounded substep count %lld is out of valid range [1, %d] (tau=%g, dt_op=%g).\n",
               raw_sub, std::numeric_limits<int>::max(), pars_->eig_tau, dt_op);
      }
      exit(1);
    }
    n_sub = static_cast<int>(raw_sub);
  } else if (N_slice_global <= 16) {
    n_sub = 4;
  } else {
    const double tau_target = (pars_->vtmax > 5.0f) ? 0.25 : 1.00;
    const double ratio = tau_target / dt_op;
    if (!std::isfinite(ratio) || ratio > 1.0e9) {
      n_sub = 420;
    } else {
      const long long raw_sub = std::llround(ratio);
      n_sub = static_cast<int>(std::max(8LL, std::min(raw_sub, 420LL)));
    }
  }
  const double tau = static_cast<double>(n_sub) * dt_op;

  // Estimate FP32 linear operator roundoff floor: ||L||_op * eps_fp32 where ||L||_op ~= 2.785 / dt_op.
  // Only engaged on large stiff grids where this floor exceeds the requested tolerance tol.
  const double op_norm_est = 2.785 / std::max(1e-12, dt_op);
  const double fp32_op_floor = op_norm_est * 1.1920929e-7;

  report.dt_op = dt_op;
  report.tau = tau;
  report.n_sub = n_sub;
  report.krylov_dim = krylov_dim;
  report.keep_dim = keep_dim;

  if (pars_->iproc == 0) {
    printf("Linear Eigensolver (Krylov-Schur / RK4 propagator): active_ky=%d, dt_op=%.6e, tau=%.4f (n_sub=%d), m=%d, k=%d, max_restarts=%d, tol=%.2e\n",
           report.active_modes, dt_op, tau, n_sub, krylov_dim, keep_dim, max_restarts, tol);
    fflush(stdout);
  }

  // Allocate working MomentsG / Fields and GPU Krylov basis storage in [iky][vec][elem] layout.
  std::vector<std::unique_ptr<MomentsG>> G_work_owned(static_cast<std::size_t>(Nspecies));
  std::vector<std::unique_ptr<MomentsG>> LG_work_owned(static_cast<std::size_t>(Nspecies));
  std::vector<MomentsG*> G_work(static_cast<std::size_t>(Nspecies));
  std::vector<MomentsG*> LG_work(static_cast<std::size_t>(Nspecies));
  for (int is = 0; is < Nspecies; ++is) {
    const int is_glob = is + grids_->is_lo;
    G_work_owned[is] = std::make_unique<MomentsG>(pars_, grids_, is_glob);
    LG_work_owned[is] = std::make_unique<MomentsG>(pars_, grids_, is_glob);
    G_work[is] = G_work_owned[is].get();
    LG_work[is] = LG_work_owned[is].get();
  }
  Fields fields_work(pars_, grids_);

  const int basis_stride = krylov_dim + 1;
  const int n_chunks = choose_n_chunks(N_slice_local);
  const std::size_t all_slices_elems = static_cast<std::size_t>(Naky) * N_slice_local;

  DevBuf<cuComplex> V_basis, V_tmp, w_slices, g_cand_slices, Lg_slices, g_win_slices, g_best_slices;
  V_basis.allocate(static_cast<std::size_t>(Naky) * static_cast<std::size_t>(basis_stride) * N_slice_local);
  V_tmp.allocate(static_cast<std::size_t>(Naky) * static_cast<std::size_t>(std::max(keep_dim, 1)) * N_slice_local);
  w_slices.allocate(all_slices_elems);
  g_cand_slices.allocate(all_slices_elems);
  Lg_slices.allocate(all_slices_elems);
  g_win_slices.allocate(all_slices_elems);
  g_best_slices.allocate(all_slices_elems);
  checkCuda(cudaMemset(V_basis.ptr, 0, V_basis.count * sizeof(cuComplex)));
  checkCuda(cudaMemset(V_tmp.ptr, 0, V_tmp.count * sizeof(cuComplex)));
  checkCuda(cudaMemset(g_win_slices.ptr, 0, all_slices_elems * sizeof(cuComplex)));
  checkCuda(cudaMemset(g_best_slices.ptr, 0, all_slices_elems * sizeof(cuComplex)));

  DevBuf<unsigned char> active_ky_d, select_ky_d;
  active_ky_d.allocate(static_cast<std::size_t>(Naky));
  select_ky_d.allocate(static_cast<std::size_t>(Naky));

  DevBuf<float4> dot_partials_d, lambdas_df_d;
  DevBuf<float2> norm_partials_d, norm_partials2_d, gl_scales_d;
  DevBuf<cuComplex> coeffs_d, z_mat_d;
  DevBuf<float> scales_d, r_max_partials_d, r_scales_d;

  dot_partials_d.allocate(static_cast<std::size_t>(Naky) * static_cast<std::size_t>(krylov_dim) *
                          static_cast<std::size_t>(n_chunks));
  norm_partials_d.allocate(static_cast<std::size_t>(Naky) * static_cast<std::size_t>(n_chunks));
  norm_partials2_d.allocate(static_cast<std::size_t>(Naky) * static_cast<std::size_t>(n_chunks));
  gl_scales_d.allocate(static_cast<std::size_t>(Naky));
  coeffs_d.allocate(static_cast<std::size_t>(Naky) * static_cast<std::size_t>(krylov_dim));
  z_mat_d.allocate(static_cast<std::size_t>(Naky) * static_cast<std::size_t>(krylov_dim) *
                   static_cast<std::size_t>(std::max(keep_dim, 1)));
  lambdas_df_d.allocate(static_cast<std::size_t>(Naky));
  scales_d.allocate(static_cast<std::size_t>(Naky));
  r_max_partials_d.allocate(static_cast<std::size_t>(Naky) * static_cast<std::size_t>(n_chunks));
  r_scales_d.allocate(static_cast<std::size_t>(Naky));

  std::vector<float4> dot_partials_h(dot_partials_d.count);
  std::vector<float2> norm_partials_h(norm_partials_d.count);
  std::vector<float2> norm_partials2_h(norm_partials2_d.count);
  std::vector<float2> gl_scales_h(static_cast<std::size_t>(Naky), make_float2(1.0f, 1.0f));
  std::vector<cuComplex> coeffs_h(coeffs_d.count);
  std::vector<cuComplex> z_mat_h(z_mat_d.count);
  std::vector<float4> lambdas_df_h(static_cast<std::size_t>(Naky));
  std::vector<float> scales_h(static_cast<std::size_t>(Naky), 0.0f);
  std::vector<float> r_max_partials_h(r_max_partials_d.count, 0.0f);
  std::vector<float> r_scales_h(static_cast<std::size_t>(Naky), 1.0f);

  const int grid_p = capped_grid_x(P);
  const int grid_slice = capped_grid_x(N_slice_local);

  auto upload_mask = [&](const std::vector<unsigned char>& mask_h, DevBuf<unsigned char>& mask_d) {
    CP_TO_GPU(mask_d.ptr, mask_h.data(), static_cast<std::size_t>(Naky));
  };

  auto pack_state = [&](MomentsG** src_G, cuComplex* dst_slices, const DevBuf<unsigned char>& mask_d) {
    for (int is = 0; is < Nspecies; ++is) {
      eig_kernels::pack_species_to_ky_slices<<<dim3(grid_p, Naky), eig_kernels::kBlockThreads>>>(
          src_G[is]->G(), dst_slices, mask_d.ptr, is, P, N_slice_local, Naky, Nakx);
    }
  };

  auto unpack_state = [&](const cuComplex* src_slices, MomentsG** dst_G, const DevBuf<unsigned char>& mask_d) {
    for (int is = 0; is < Nspecies; ++is) {
      eig_kernels::unpack_ky_slices_to_species<<<dim3(grid_p, Naky), eig_kernels::kBlockThreads>>>(
          src_slices, dst_G[is]->G(), mask_d.ptr, is, P, N_slice_local, Naky, Nakx);
    }
  };

  auto compute_norms = [&](const cuComplex* slices, const DevBuf<unsigned char>& mask_d, std::vector<double>& norms_out) {
    eig_kernels::batched_norm2_dd<<<dim3(n_chunks, Naky), eig_kernels::kBlockThreads>>>(
        slices, mask_d.ptr, norm_partials_d.ptr, N_slice_local, n_chunks);
    CP_TO_CPU(norm_partials_h.data(), norm_partials_d.ptr, norm_partials_d.count * sizeof(float2));
    norms_out.assign(static_cast<std::size_t>(Naky), 0.0);
    for (int iky = 0; iky < Naky; ++iky) {
      double s = 0.0;
      const std::size_t base = static_cast<std::size_t>(iky) * static_cast<std::size_t>(n_chunks);
      for (int c = 0; c < n_chunks; ++c) {
        s += static_cast<double>(norm_partials_h[base + c].x) + static_cast<double>(norm_partials_h[base + c].y);
      }
      norms_out[iky] = s;
    }
    if (grids_->nprocs > 1) {
      MPI_Allreduce(MPI_IN_PLACE, norms_out.data(), Naky, MPI_DOUBLE, MPI_SUM, pars_->mpcom);
    }
    for (int iky = 0; iky < Naky; ++iky) {
      const double s = norms_out[iky];
      if (!std::isfinite(s) || s < 0.0) {
        norms_out[iky] = std::numeric_limits<double>::quiet_NaN();
      } else {
        norms_out[iky] = std::sqrt(s);
      }
    }
  };

  auto compute_multi_dots = [&](const cuComplex* basis_ptr, int vec_stride, const cuComplex* w_ptr, int k_vecs,
                                const DevBuf<unsigned char>& mask_d, std::vector<c64>& dots_out) {
    eig_kernels::batched_multi_dot_dd<<<dim3(n_chunks, k_vecs, Naky), eig_kernels::kBlockThreads>>>(
        basis_ptr, w_ptr, mask_d.ptr, dot_partials_d.ptr, k_vecs, vec_stride, N_slice_local, n_chunks);
    const std::size_t n_partials =
        static_cast<std::size_t>(Naky) * static_cast<std::size_t>(k_vecs) * static_cast<std::size_t>(n_chunks);
    CP_TO_CPU(dot_partials_h.data(), dot_partials_d.ptr, n_partials * sizeof(float4));

    std::vector<double> flat_ri(static_cast<std::size_t>(Naky) * static_cast<std::size_t>(k_vecs) * 2, 0.0);
    for (int iky = 0; iky < Naky; ++iky) {
      for (int iv = 0; iv < k_vecs; ++iv) {
        double re = 0.0, im = 0.0;
        const std::size_t base =
            (static_cast<std::size_t>(iky) * static_cast<std::size_t>(k_vecs) + static_cast<std::size_t>(iv)) *
            static_cast<std::size_t>(n_chunks);
        for (int c = 0; c < n_chunks; ++c) {
          const float4 p = dot_partials_h[base + c];
          re += static_cast<double>(p.x) + static_cast<double>(p.y);
          im += static_cast<double>(p.z) + static_cast<double>(p.w);
        }
        const std::size_t idx =
            static_cast<std::size_t>(iky) * static_cast<std::size_t>(k_vecs) + static_cast<std::size_t>(iv);
        flat_ri[2 * idx] = re;
        flat_ri[2 * idx + 1] = im;
      }
    }
    if (grids_->nprocs > 1) {
      MPI_Allreduce(MPI_IN_PLACE, flat_ri.data(), Naky * k_vecs * 2, MPI_DOUBLE, MPI_SUM, pars_->mpcom);
    }
    dots_out.resize(static_cast<std::size_t>(Naky) * static_cast<std::size_t>(k_vecs));
    for (std::size_t idx = 0; idx < dots_out.size(); ++idx) {
      dots_out[idx] = c64(flat_ri[2 * idx], flat_ri[2 * idx + 1]);
    }
  };

  gx_eig::EvalCounterState eval_counters;
  auto sync_counters = [&]() {
    report.total_matvecs = eval_counters.total_matvecs;
    report.total_rk4_steps = eval_counters.total_rk4_steps;
    report.total_rhs_evals = eval_counters.total_rhs_evals;
  };

  auto apply_L = [&](MomentsG** in_G, MomentsG** out_G) {
    solver_->fieldSolve(in_G, &fields_work);
    for (int is = 0; is < Nspecies; ++is) {
      in_G[is]->sync();
      out_G[is]->set_zero();
      in_G[is]->wait_sync();
      linear_->rhs(in_G[is], &fields_work, out_G[is], StepArg<double>(dt_op));
    }
    if (!gx_eig::record_direct_rhs(eval_counters, 1)) {
      if (pars_->iproc == 0) printf("Error: Linear Eigensolver RHS evaluation counter overflowed int64.\n");
      exit(1);
    }
    sync_counters();
  };

  auto apply_Phi_tau = [&](const cuComplex* src_slices, cuComplex* dst_slices, const DevBuf<unsigned char>& mask_d,
                           int steps) {
    unpack_state(src_slices, G_work.data(), mask_d);
    solver_->fieldSolve(G_work.data(), &fields_work);
    double t_dummy = 0.0;
    for (int s = 0; s < steps; ++s) {
      rk4.advance(&t_dummy, G_work.data(), &fields_work);
    }
    pack_state(G_work.data(), dst_slices, mask_d);
    if (!gx_eig::record_rk4_propagation(eval_counters, static_cast<std::int64_t>(steps))) {
      if (pars_->iproc == 0) printf("Error: Linear Eigensolver evaluation counter overflowed int64.\n");
      exit(1);
    }
    sync_counters();
  };

  int n_active = report.active_modes;
  auto mark_mode_failed = [&](int iky, int restart_idx) {
    auto& mode = report.modes[iky];
    mode.status = gx_eig::EigenModeStatus::FAILED;
    mode.converged = false;
    mode.roundoff_limited = false;
    mode.prop_converged = false;
    mode.failed = true;
    mode.rhs_evals = report.total_rhs_evals;
    mode.restarts = restart_idx;
    if (active_ky_h[iky]) {
      active_ky_h[iky] = 0;
      --n_active;
    }
  };

  // Pack initial condition G, seed any zero active ky slice, and normalize.
  upload_mask(active_ky_h, active_ky_d);
  pack_state(G, w_slices.ptr, active_ky_d);
  std::vector<double> init_norms;
  compute_norms(w_slices.ptr, active_ky_d, init_norms);

  std::vector<unsigned char> seed_mask_h(static_cast<std::size_t>(Naky), 0);
  bool any_seed = false;
  for (int iky = 0; iky < Naky; ++iky) {
    if (!active_ky_h[iky]) continue;
    if (!std::isfinite(init_norms[iky])) {
      mark_mode_failed(iky, 0);
    } else if (init_norms[iky] <= 1.0e-30) {
      seed_mask_h[iky] = 1;
      any_seed = true;
    }
  }
  upload_mask(active_ky_h, active_ky_d);
  if (any_seed) {
    upload_mask(seed_mask_h, select_ky_d);
    eig_kernels::batched_seed_slices<<<dim3(grid_slice, Naky), eig_kernels::kBlockThreads>>>(
        w_slices.ptr, select_ky_d.ptr, P, N_slice_local, Nakx, pars_->random_seed + 1337u);
    compute_norms(w_slices.ptr, active_ky_d, init_norms);
  }
  for (int iky = 0; iky < Naky; ++iky) {
    if (active_ky_h[iky] && (!std::isfinite(init_norms[iky]) || !(init_norms[iky] > 1.0e-30))) {
      mark_mode_failed(iky, 0);
    }
    scales_h[iky] = (active_ky_h[iky] && std::isfinite(init_norms[iky]) && init_norms[iky] > 1.0e-30)
                        ? static_cast<float>(1.0 / init_norms[iky])
                        : 0.0f;
  }
  upload_mask(active_ky_h, active_ky_d);
  CP_TO_GPU(scales_d.ptr, scales_h.data(), static_cast<std::size_t>(Naky) * sizeof(float));
  eig_kernels::batched_scale_slices_inplace<<<dim3(grid_slice, Naky), eig_kernels::kBlockThreads>>>(
      w_slices.ptr, scales_d.ptr, active_ky_d.ptr, N_slice_local);

  // One smoothing application of Phi_tau on extended grids to filter high-m initial transients before building V_0.
  if (N_slice_global > 16 && n_active > 0) {
    apply_Phi_tau(w_slices.ptr, g_cand_slices.ptr, active_ky_d, n_sub);
    std::vector<double> smooth_norms;
    compute_norms(g_cand_slices.ptr, active_ky_d, smooth_norms);
    for (int iky = 0; iky < Naky; ++iky) {
      if (active_ky_h[iky] && (!std::isfinite(smooth_norms[iky]) || !(smooth_norms[iky] > 1.0e-30))) {
        mark_mode_failed(iky, 0);
      }
      scales_h[iky] = (active_ky_h[iky] && std::isfinite(smooth_norms[iky]) && smooth_norms[iky] > 1.0e-30)
                          ? static_cast<float>(1.0 / smooth_norms[iky])
                          : 0.0f;
    }
    upload_mask(active_ky_h, active_ky_d);
    CP_TO_GPU(scales_d.ptr, scales_h.data(), static_cast<std::size_t>(Naky) * sizeof(float));
    eig_kernels::batched_scale_to_basis<<<dim3(grid_slice, Naky), eig_kernels::kBlockThreads>>>(
        g_cand_slices.ptr, V_basis.ptr, scales_d.ptr, active_ky_d.ptr, 0, basis_stride, N_slice_local);
  } else if (n_active > 0) {
    for (int iky = 0; iky < Naky; ++iky) scales_h[iky] = active_ky_h[iky] ? 1.0f : 0.0f;
    CP_TO_GPU(scales_d.ptr, scales_h.data(), static_cast<std::size_t>(Naky) * sizeof(float));
    eig_kernels::batched_scale_to_basis<<<dim3(grid_slice, Naky), eig_kernels::kBlockThreads>>>(
        w_slices.ptr, V_basis.ptr, scales_d.ptr, active_ky_d.ptr, 0, basis_stride, N_slice_local);
  }

  // Per-ky Krylov-Schur state.
  std::vector<ComplexMatrix> B_ky(static_cast<std::size_t>(Naky), ComplexMatrix(krylov_dim, krylov_dim));
  std::vector<double> beta_last(static_cast<std::size_t>(Naky), 0.0);
  std::vector<double> best_res_ky(static_cast<std::size_t>(Naky), std::numeric_limits<double>::infinity());
  std::vector<unsigned char> has_saved_best(static_cast<std::size_t>(Naky), 0);
  std::vector<unsigned char> saved_well_approx(static_cast<std::size_t>(Naky), 0);
  std::vector<c64> prev_lam_ky(static_cast<std::size_t>(Naky), c64(std::numeric_limits<double>::quiet_NaN(), 0.0));
  std::vector<int> mode_dim(static_cast<std::size_t>(Naky), krylov_dim);
  std::vector<unsigned char> breakdown_ky(static_cast<std::size_t>(Naky), 0);
  std::vector<ComplexMatrix> T_ky(static_cast<std::size_t>(Naky));
  std::vector<ComplexMatrix> Z_ky(static_cast<std::size_t>(Naky));
  std::vector<std::vector<std::vector<c64>>> cand_y_B(static_cast<std::size_t>(Naky));
  std::vector<std::vector<double>> cand_ritz_res(static_cast<std::size_t>(Naky));
  std::vector<double> min_ritz_res_ky(static_cast<std::size_t>(Naky), std::numeric_limits<double>::infinity());

  int start_j = 0;

  // Verify candidate Schur Ritz modes directly against L for all ky in verify_mask_h,
  // ranking well-approximated Ritz candidates by physical growth rate Re(<g, L g>/<g, g>).
  auto verify_candidates_direct = [&](int cur_dim, int restart_idx, const std::vector<unsigned char>& verify_mask_h) {
    int max_cands = 0;
    for (int iky = 0; iky < Naky; ++iky) {
      if (verify_mask_h[iky]) {
        max_cands = std::max(max_cands, static_cast<int>(cand_y_B[iky].size()));
      }
    }
    if (max_cands == 0) return;

    std::vector<unsigned char> has_winner(static_cast<std::size_t>(Naky), 0);
    std::vector<unsigned char> winner_well_approx(static_cast<std::size_t>(Naky), 0);
    std::vector<gx_eig::RayleighValidation> winner_eval(static_cast<std::size_t>(Naky));
    std::vector<double> winner_ritz(static_cast<std::size_t>(Naky), std::numeric_limits<double>::infinity());

    for (int cand = 0; cand < max_cands; ++cand) {
      std::vector<unsigned char> cand_mask(static_cast<std::size_t>(Naky), 0);
      bool any_cand = false;
      for (int iky = 0; iky < Naky; ++iky) {
        if (!verify_mask_h[iky] || cand >= static_cast<int>(cand_y_B[iky].size())) continue;
        cand_mask[iky] = 1;
        any_cand = true;
        const auto& y_vec = cand_y_B[iky][cand];
        const int d = static_cast<int>(y_vec.size());
        for (int row = 0; row < cur_dim; ++row) {
          const c64 z = (row < d) ? y_vec[row] : c64(0.0, 0.0);
          z_mat_h[static_cast<std::size_t>(iky) * static_cast<std::size_t>(cur_dim) + static_cast<std::size_t>(row)] =
              make_cuComplex(static_cast<float>(z.real()), static_cast<float>(z.imag()));
        }
      }
      if (!any_cand) continue;

      upload_mask(cand_mask, select_ky_d);
      CP_TO_GPU(z_mat_d.ptr, z_mat_h.data(),
                static_cast<std::size_t>(Naky) * static_cast<std::size_t>(cur_dim) * sizeof(cuComplex));

      eig_kernels::batched_basis_combine<<<dim3(grid_slice, 1, Naky), eig_kernels::kBlockThreads>>>(
          V_basis.ptr, g_cand_slices.ptr, z_mat_d.ptr, select_ky_d.ptr, cur_dim, 1, basis_stride, 1, N_slice_local);

      std::vector<double> g_norms;
      compute_norms(g_cand_slices.ptr, select_ky_d, g_norms);
      std::vector<unsigned char> eval_mask(static_cast<std::size_t>(Naky), 0);
      bool any_eval = false;
      for (int iky = 0; iky < Naky; ++iky) {
        if (cand_mask[iky] && std::isfinite(g_norms[iky]) && g_norms[iky] > 1.0e-30) {
          scales_h[iky] = static_cast<float>(1.0 / g_norms[iky]);
          eval_mask[iky] = 1;
          any_eval = true;
        } else {
          scales_h[iky] = 0.0f;
        }
      }
      if (!any_eval) continue;

      upload_mask(eval_mask, select_ky_d);
      CP_TO_GPU(scales_d.ptr, scales_h.data(), static_cast<std::size_t>(Naky) * sizeof(float));
      eig_kernels::batched_scale_slices_inplace<<<dim3(grid_slice, Naky), eig_kernels::kBlockThreads>>>(
          g_cand_slices.ptr, scales_d.ptr, select_ky_d.ptr, N_slice_local);

      unpack_state(g_cand_slices.ptr, G_work.data(), select_ky_d);
      apply_L(G_work.data(), LG_work.data());
      pack_state(LG_work.data(), Lg_slices.ptr, select_ky_d);

      const std::size_t n_part = static_cast<std::size_t>(Naky) * static_cast<std::size_t>(n_chunks);
      // Pass 1: scale-invariant max-abs of g and Lg across ranks (prevents FTZ flush or FP32 overflow on squaring).
      eig_kernels::batched_rayleigh_maxabs<<<dim3(n_chunks, Naky), eig_kernels::kBlockThreads>>>(
          g_cand_slices.ptr, Lg_slices.ptr, select_ky_d.ptr, norm_partials_d.ptr, N_slice_local, n_chunks);
      CP_TO_CPU(norm_partials_h.data(), norm_partials_d.ptr, n_part * sizeof(float2));

      std::vector<double> max_gl_buf(static_cast<std::size_t>(Naky) * 2, 0.0);
      std::vector<int> nonfinite_gl(static_cast<std::size_t>(Naky), 0);
      for (int iky = 0; iky < Naky; ++iky) {
        if (!eval_mask[iky]) continue;
        const std::size_t base = static_cast<std::size_t>(iky) * static_cast<std::size_t>(n_chunks);
        double mg = 0.0, ml = 0.0;
        for (int c = 0; c < n_chunks; ++c) {
          mg = host_max_propagate_nonfinite(mg, static_cast<double>(norm_partials_h[base + c].x));
          ml = host_max_propagate_nonfinite(ml, static_cast<double>(norm_partials_h[base + c].y));
        }
        if (!std::isfinite(mg) || !std::isfinite(ml)) {
          nonfinite_gl[iky] = 1;
          max_gl_buf[2 * iky + 0] = 0.0;
          max_gl_buf[2 * iky + 1] = 0.0;
        } else {
          max_gl_buf[2 * iky + 0] = mg;
          max_gl_buf[2 * iky + 1] = ml;
        }
      }
      if (grids_->nprocs > 1) {
        MPI_Allreduce(MPI_IN_PLACE, max_gl_buf.data(), Naky * 2, MPI_DOUBLE, MPI_MAX, pars_->mpcom);
        MPI_Allreduce(MPI_IN_PLACE, nonfinite_gl.data(), Naky, MPI_INT, MPI_MAX, pars_->mpcom);
      }

      std::vector<int> shift_g_vec(static_cast<std::size_t>(Naky), 0);
      std::vector<int> shift_l_vec(static_cast<std::size_t>(Naky), 0);
      for (int iky = 0; iky < Naky; ++iky) {
        if (!eval_mask[iky] || nonfinite_gl[iky] != 0) {
          gl_scales_h[iky] = make_float2(1.0f, 1.0f);
          continue;
        }
        float sg = 1.0f, sl = 1.0f;
        choose_pow2_scale(max_gl_buf[2 * iky + 0], shift_g_vec[iky], sg);
        choose_pow2_scale(max_gl_buf[2 * iky + 1], shift_l_vec[iky], sl);
        gl_scales_h[iky] = make_float2(sg, sl);
      }
      CP_TO_GPU(gl_scales_d.ptr, gl_scales_h.data(), static_cast<std::size_t>(Naky) * sizeof(float2));

      // Pass 2: power-of-two-scaled double-float Rayleigh reductions.
      eig_kernels::batched_rayleigh_dd<<<dim3(n_chunks, Naky), eig_kernels::kBlockThreads>>>(
          g_cand_slices.ptr, Lg_slices.ptr, gl_scales_d.ptr, select_ky_d.ptr, dot_partials_d.ptr, norm_partials_d.ptr,
          norm_partials2_d.ptr, N_slice_local, n_chunks);
      CP_TO_CPU(dot_partials_h.data(), dot_partials_d.ptr, n_part * sizeof(float4));
      CP_TO_CPU(norm_partials_h.data(), norm_partials_d.ptr, n_part * sizeof(float2));
      CP_TO_CPU(norm_partials2_h.data(), norm_partials2_d.ptr, n_part * sizeof(float2));

      std::vector<double> ray_buf(static_cast<std::size_t>(Naky) * 4, 0.0);
      for (int iky = 0; iky < Naky; ++iky) {
        if (!eval_mask[iky]) continue;
        const std::size_t base = static_cast<std::size_t>(iky) * static_cast<std::size_t>(n_chunks);
        double re = 0.0, im = 0.0, gg = 0.0, ll = 0.0;
        for (int c = 0; c < n_chunks; ++c) {
          re += static_cast<double>(dot_partials_h[base + c].x) + static_cast<double>(dot_partials_h[base + c].y);
          im += static_cast<double>(dot_partials_h[base + c].z) + static_cast<double>(dot_partials_h[base + c].w);
          gg += static_cast<double>(norm_partials_h[base + c].x) + static_cast<double>(norm_partials_h[base + c].y);
          ll += static_cast<double>(norm_partials2_h[base + c].x) + static_cast<double>(norm_partials2_h[base + c].y);
        }
        ray_buf[4 * iky + 0] = re;
        ray_buf[4 * iky + 1] = im;
        ray_buf[4 * iky + 2] = gg;
        ray_buf[4 * iky + 3] = ll;
      }
      if (grids_->nprocs > 1) {
        MPI_Allreduce(MPI_IN_PLACE, ray_buf.data(), Naky * 4, MPI_DOUBLE, MPI_SUM, pars_->mpcom);
      }

      std::vector<unsigned char> res_mask(static_cast<std::size_t>(Naky), 0);
      std::vector<int> shift_pre_vec(static_cast<std::size_t>(Naky), 0);
      std::vector<double> max_term_vec(static_cast<std::size_t>(Naky), 0.0);
      bool any_res = false;
      for (int iky = 0; iky < Naky; ++iky) {
        lambdas_df_h[iky] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (!eval_mask[iky] || nonfinite_gl[iky] != 0) continue;
        ray_buf[4 * iky + 0] = std::ldexp(ray_buf[4 * iky + 0], -(shift_g_vec[iky] + shift_l_vec[iky]));
        ray_buf[4 * iky + 1] = std::ldexp(ray_buf[4 * iky + 1], -(shift_g_vec[iky] + shift_l_vec[iky]));
        ray_buf[4 * iky + 2] = std::ldexp(ray_buf[4 * iky + 2], -2 * shift_g_vec[iky]);
        ray_buf[4 * iky + 3] = std::ldexp(ray_buf[4 * iky + 3], -2 * shift_l_vec[iky]);
        const double re = ray_buf[4 * iky + 0];
        const double im = ray_buf[4 * iky + 1];
        const double gg = ray_buf[4 * iky + 2];
        const double ll = ray_buf[4 * iky + 3];
        if (!std::isfinite(re) || !std::isfinite(im) || !std::isfinite(gg) || !(gg > 0.0) ||
            !(std::sqrt(gg) > 1.0e-30) || !std::isfinite(ll) || ll < 0.0) {
          continue;
        }
        const double lam_re = re / gg;
        const double lam_im = im / gg;
        if (!std::isfinite(lam_re) || !std::isfinite(lam_im)) continue;
        const double max_term =
            std::max(max_gl_buf[2 * iky + 1], std::hypot(lam_re, lam_im) * max_gl_buf[2 * iky + 0]);
        max_term_vec[iky] = max_term;
        float sp = 1.0f;
        choose_pow2_scale(max_term, shift_pre_vec[iky], sp);
        gl_scales_h[iky] = make_float2(gl_scales_h[iky].x, sp);

        const double lam_re_s = std::ldexp(lam_re, shift_pre_vec[iky] - shift_g_vec[iky]);
        const double lam_im_s = std::ldexp(lam_im, shift_pre_vec[iky] - shift_g_vec[iky]);
        const float re_hi = static_cast<float>(lam_re_s);
        const float re_lo = static_cast<float>(lam_re_s - static_cast<double>(re_hi));
        const float im_hi = static_cast<float>(lam_im_s);
        const float im_lo = static_cast<float>(lam_im_s - static_cast<double>(im_hi));
        if (!std::isfinite(re_hi) || !std::isfinite(re_lo) || !std::isfinite(im_hi) || !std::isfinite(im_lo)) {
          continue;
        }
        lambdas_df_h[iky] = make_float4(re_hi, re_lo, im_hi, im_lo);
        res_mask[iky] = 1;
        any_res = true;
      }
      if (!any_res) continue;

      upload_mask(res_mask, select_ky_d);
      CP_TO_GPU(gl_scales_d.ptr, gl_scales_h.data(), static_cast<std::size_t>(Naky) * sizeof(float2));
      CP_TO_GPU(lambdas_df_d.ptr, lambdas_df_h.data(), static_cast<std::size_t>(Naky) * sizeof(float4));

      // Residual Pass 1: max-abs of pre-scaled double-float (s_pre*Lg - lam_s*(s_g*g)) across ranks.
      eig_kernels::batched_residual_maxabs_dd<<<dim3(n_chunks, Naky), eig_kernels::kBlockThreads>>>(
          g_cand_slices.ptr, Lg_slices.ptr, lambdas_df_d.ptr, gl_scales_d.ptr, select_ky_d.ptr, r_max_partials_d.ptr,
          N_slice_local, n_chunks);
      CP_TO_CPU(r_max_partials_h.data(), r_max_partials_d.ptr, n_part * sizeof(float));

      std::vector<double> max_r_vec(static_cast<std::size_t>(Naky), 0.0);
      std::vector<int> nonfinite_r(static_cast<std::size_t>(Naky), 0);
      for (int iky = 0; iky < Naky; ++iky) {
        if (!res_mask[iky]) continue;
        const std::size_t base = static_cast<std::size_t>(iky) * static_cast<std::size_t>(n_chunks);
        double mr = 0.0;
        for (int c = 0; c < n_chunks; ++c) {
          mr = host_max_propagate_nonfinite(mr, static_cast<double>(r_max_partials_h[base + c]));
        }
        if (!std::isfinite(mr)) {
          nonfinite_r[iky] = 1;
          max_r_vec[iky] = 0.0;
        } else {
          max_r_vec[iky] = mr;
        }
      }
      if (grids_->nprocs > 1) {
        MPI_Allreduce(MPI_IN_PLACE, max_r_vec.data(), Naky, MPI_DOUBLE, MPI_MAX, pars_->mpcom);
        MPI_Allreduce(MPI_IN_PLACE, nonfinite_r.data(), Naky, MPI_INT, MPI_MAX, pars_->mpcom);
      }

      std::vector<int> shift_r_vec(static_cast<std::size_t>(Naky), 0);
      std::vector<unsigned char> res_sq_mask(static_cast<std::size_t>(Naky), 0);
      bool any_res_sq = false;
      for (int iky = 0; iky < Naky; ++iky) {
        r_scales_h[iky] = 1.0f;
        if (!res_mask[iky] || nonfinite_r[iky] != 0) continue;
        if (max_r_vec[iky] > 0.0) {
          choose_pow2_scale(max_r_vec[iky], shift_r_vec[iky], r_scales_h[iky]);
          res_sq_mask[iky] = 1;
          any_res_sq = true;
        }
      }

      std::vector<double> res2_vec(static_cast<std::size_t>(Naky), 0.0);
      if (any_res_sq) {
        upload_mask(res_sq_mask, select_ky_d);
        CP_TO_GPU(r_scales_d.ptr, r_scales_h.data(), static_cast<std::size_t>(Naky) * sizeof(float));
        eig_kernels::batched_residual_norm2_dd<<<dim3(n_chunks, Naky), eig_kernels::kBlockThreads>>>(
            g_cand_slices.ptr, Lg_slices.ptr, lambdas_df_d.ptr, gl_scales_d.ptr, r_scales_d.ptr, select_ky_d.ptr,
            norm_partials_d.ptr, N_slice_local, n_chunks);
        CP_TO_CPU(norm_partials_h.data(), norm_partials_d.ptr, n_part * sizeof(float2));

        for (int iky = 0; iky < Naky; ++iky) {
          if (!res_sq_mask[iky]) continue;
          const std::size_t base = static_cast<std::size_t>(iky) * static_cast<std::size_t>(n_chunks);
          double s = 0.0;
          for (int c = 0; c < n_chunks; ++c) {
            s += static_cast<double>(norm_partials_h[base + c].x) + static_cast<double>(norm_partials_h[base + c].y);
          }
          res2_vec[iky] = s;
        }
        if (grids_->nprocs > 1) {
          MPI_Allreduce(MPI_IN_PLACE, res2_vec.data(), Naky, MPI_DOUBLE, MPI_SUM, pars_->mpcom);
        }
        for (int iky = 0; iky < Naky; ++iky) {
          if (res_sq_mask[iky]) {
            res2_vec[iky] = std::ldexp(res2_vec[iky], -2 * (shift_pre_vec[iky] + shift_r_vec[iky]));
          }
        }
      }
      for (int iky = 0; iky < Naky; ++iky) {
        if (res_mask[iky] && nonfinite_r[iky] != 0) {
          res2_vec[iky] = std::numeric_limits<double>::quiet_NaN();
        }
      }

      std::vector<unsigned char> copy_win_mask(static_cast<std::size_t>(Naky), 0);
      bool any_win_copy = false;
      for (int iky = 0; iky < Naky; ++iky) {
        if (!res_mask[iky]) continue;
        const gx_eig::RayleighValidation rv = gx_eig::validate_rayleigh_reductions(
            ray_buf[4 * iky + 0], ray_buf[4 * iky + 1], ray_buf[4 * iky + 2], ray_buf[4 * iky + 3], res2_vec[iky],
            1.0e-30, max_term_vec[iky], N_slice_global, grids_->nprocs);
        if (!rv.valid) continue;

        const double ritz_p = cand_ritz_res[iky][cand];
        const bool direct_conv_p = rv.certifies_tolerance(tol);
        const bool well_p = direct_conv_p || (ritz_p <= std::max(5.0e-2, 100.0 * tol));

        bool take = false;
        if (!has_winner[iky]) {
          take = true;
        } else if (well_p != (winner_well_approx[iky] != 0)) {
          take = well_p;
        } else if (rv.lambda.real() > winner_eval[iky].lambda.real() + 1.0e-12) {
          take = true;
        } else if (std::abs(rv.lambda.real() - winner_eval[iky].lambda.real()) <= 1.0e-12 &&
                   rv.metric < winner_eval[iky].metric) {
          take = true;
        }

        if (take) {
          has_winner[iky] = 1;
          winner_well_approx[iky] = well_p ? 1 : 0;
          winner_eval[iky] = rv;
          winner_ritz[iky] = ritz_p;
          copy_win_mask[iky] = 1;
          any_win_copy = true;
        }
      }

      if (any_win_copy) {
        upload_mask(copy_win_mask, select_ky_d);
        eig_kernels::batched_copy_selected_slices<<<dim3(grid_slice, Naky), eig_kernels::kBlockThreads>>>(
            g_cand_slices.ptr, g_win_slices.ptr, select_ky_d.ptr, N_slice_local);
      }
    }

    std::vector<unsigned char> save_best_mask(static_cast<std::size_t>(Naky), 0);
    bool any_save = false;
    for (int iky = 0; iky < Naky; ++iky) {
      if (!verify_mask_h[iky]) continue;
      if (!has_winner[iky]) {
        // Every Ritz candidate failed finite/nonzero/non-negative residual validation.
        mark_mode_failed(iky, restart_idx);
        continue;
      }

      const gx_eig::RayleighValidation& rv = winner_eval[iky];
      const double ritz_r = winner_ritz[iky];
      const double lam_delta =
          std::isfinite(prev_lam_ky[iky].real())
              ? (std::abs(rv.lambda - prev_lam_ky[iky]) / std::max(1.0e-3, std::abs(rv.lambda)))
              : 1.0;
      prev_lam_ky[iky] = rv.lambda;

      // CONVERGED is strictly reserved for finite, nonzero candidates whose certified upper bound
      // (measured residual + provable DF/FTZ uncertainty bound) satisfies <= tol.
      // ROUNDOFF_LIMITED records propagator convergence locked at the FP32 operator roundoff floor
      // or below the DF/FTZ certification bound without conflating it with direct operator convergence.
      const bool direct_conv = rv.certifies_tolerance(tol);
      const bool cert_bound_limited =
          !direct_conv && ((rv.rel_residual <= tol) || (rv.abs_residual <= tol)) && (ritz_r <= tol);
      const bool fp32_floor_locked =
          !direct_conv &&
          (cert_bound_limited || ((N_slice_global > 16) && (fp32_op_floor > tol) && (ritz_r <= tol) &&
                                  (lam_delta <= std::max(1.0e-5, 0.5 * tol)) && (rv.metric <= 4.0 * fp32_op_floor)));
      const bool prop_conv = direct_conv || fp32_floor_locked || (ritz_r <= tol);

      const bool well_w = (winner_well_approx[iky] != 0);
      const bool improved = !has_saved_best[iky] || (well_w && !saved_well_approx[iky]) ||
                            (well_w == (saved_well_approx[iky] != 0) && rv.metric < best_res_ky[iky]);

      if (pars_->debug && pars_->iproc == 0) {
        const char* tag = direct_conv ? "CONVERGED" : (fp32_floor_locked ? "ROUNDOFF_LIMITED" : "");
        printf("  [eig verify] r=%d dim=%2d iky=%2d (ky=%.3f): om=%+.6f gam=%+.6f rel=%.2e abs=%.2e ritz=%.2e dlam=%.2e %s\n",
               restart_idx, cur_dim, iky, grids_->ky_h[iky], -rv.lambda.imag(), rv.lambda.real(), rv.rel_residual,
               rv.abs_residual, ritz_r, lam_delta, tag);
      }

      if (direct_conv || fp32_floor_locked || improved) {
        best_res_ky[iky] = rv.metric;
        has_saved_best[iky] = 1;
        saved_well_approx[iky] = well_w ? 1 : 0;
        save_best_mask[iky] = 1;
        any_save = true;
        auto& mode = report.modes[iky];
        mode.gamma = rv.lambda.real();
        mode.omega = -rv.lambda.imag();
        mode.abs_residual = rv.abs_residual;
        mode.rel_residual = rv.rel_residual;
        mode.ritz_residual = ritz_r;
        mode.rhs_evals = report.total_rhs_evals;
        mode.restarts = restart_idx;
        mode.eval_dim = mode_dim[iky];
        mode.eval_candidates = static_cast<int>(cand_y_B[iky].size());
        mode.converged = direct_conv;
        mode.roundoff_limited = fp32_floor_locked;
        mode.prop_converged = prop_conv;
        mode.failed = false;
        if (direct_conv) {
          mode.status = gx_eig::EigenModeStatus::CONVERGED;
        } else if (fp32_floor_locked) {
          mode.status = gx_eig::EigenModeStatus::ROUNDOFF_LIMITED;
        }
      }

      if ((direct_conv || fp32_floor_locked) && active_ky_h[iky]) {
        active_ky_h[iky] = 0;
        --n_active;
      }
    }

    if (any_save) {
      upload_mask(save_best_mask, select_ky_d);
      eig_kernels::batched_copy_selected_slices<<<dim3(grid_slice, Naky), eig_kernels::kBlockThreads>>>(
          g_win_slices.ptr, g_best_slices.ptr, select_ky_d.ptr, N_slice_local);
    }
    upload_mask(active_ky_h, active_ky_d);
  };

  // Main batched per-ky Krylov-Schur loop on Phi_tau = RK4_steps(tau).
  std::vector<c64> dots_h;
  std::vector<double> w_norms_h;

  for (int restart = 0; restart < max_restarts && n_active > 0; ++restart) {
    report.total_restarts = restart;
    std::fill(breakdown_ky.begin(), breakdown_ky.end(), 0);
    std::fill(mode_dim.begin(), mode_dim.end(), krylov_dim);

    for (int j = start_j; j < krylov_dim && n_active > 0; ++j) {
      std::vector<unsigned char> step_mask = active_ky_h;
      for (int iky = 0; iky < Naky; ++iky) {
        if (breakdown_ky[iky]) step_mask[iky] = 0;
      }
      upload_mask(step_mask, select_ky_d);

      for (int iky = 0; iky < Naky; ++iky) z_mat_h[iky] = make_cuComplex(1.0f, 0.0f);
      CP_TO_GPU(z_mat_d.ptr, z_mat_h.data(), static_cast<std::size_t>(Naky) * sizeof(cuComplex));
      eig_kernels::batched_basis_combine<<<dim3(grid_slice, 1, Naky), eig_kernels::kBlockThreads>>>(
          V_basis.ptr + static_cast<std::size_t>(j) * N_slice_local, g_cand_slices.ptr, z_mat_d.ptr, select_ky_d.ptr, 1,
          1, basis_stride, 1, N_slice_local);

      apply_Phi_tau(g_cand_slices.ptr, w_slices.ptr, select_ky_d, n_sub);

      // CGS2 orthogonalization against V[0..j].
      const int k_vecs = j + 1;
      for (int iky = 0; iky < Naky; ++iky) {
        if (!step_mask[iky]) continue;
        for (int i = 0; i <= j; ++i) B_ky[iky](i, j) = c64(0.0, 0.0);
      }

      for (int pass = 0; pass < 2; ++pass) {
        compute_multi_dots(V_basis.ptr, basis_stride, w_slices.ptr, k_vecs, select_ky_d, dots_h);
        bool any_dot_fail = false;
        for (int iky = 0; iky < Naky; ++iky) {
          if (!step_mask[iky]) continue;
          bool bad_dot = false;
          for (int i = 0; i < k_vecs; ++i) {
            const c64 h_ij = dots_h[static_cast<std::size_t>(iky) * static_cast<std::size_t>(k_vecs) + i];
            if (!std::isfinite(h_ij.real()) || !std::isfinite(h_ij.imag())) {
              bad_dot = true;
              break;
            }
          }
          if (bad_dot) {
            mark_mode_failed(iky, restart);
            step_mask[iky] = 0;
            any_dot_fail = true;
            for (int i = 0; i < k_vecs; ++i) {
              coeffs_h[static_cast<std::size_t>(iky) * static_cast<std::size_t>(k_vecs) + i] =
                  make_cuComplex(0.0f, 0.0f);
            }
            continue;
          }
          for (int i = 0; i < k_vecs; ++i) {
            const c64 h_ij = dots_h[static_cast<std::size_t>(iky) * static_cast<std::size_t>(k_vecs) + i];
            B_ky[iky](i, j) += h_ij;
            coeffs_h[static_cast<std::size_t>(iky) * static_cast<std::size_t>(k_vecs) + i] =
                make_cuComplex(static_cast<float>(h_ij.real()), static_cast<float>(h_ij.imag()));
          }
        }
        if (any_dot_fail) {
          upload_mask(step_mask, select_ky_d);
          upload_mask(active_ky_h, active_ky_d);
        }
        CP_TO_GPU(coeffs_d.ptr, coeffs_h.data(),
                  static_cast<std::size_t>(Naky) * static_cast<std::size_t>(k_vecs) * sizeof(cuComplex));
        eig_kernels::batched_cgs_axpy<<<dim3(grid_slice, Naky), eig_kernels::kBlockThreads>>>(
            w_slices.ptr, V_basis.ptr, coeffs_d.ptr, select_ky_d.ptr, k_vecs, basis_stride, N_slice_local);
      }

      compute_norms(w_slices.ptr, select_ky_d, w_norms_h);

      bool any_breakdown = false;
      bool any_norm_fail = false;
      std::vector<unsigned char> norm_mask(static_cast<std::size_t>(Naky), 0);
      for (int iky = 0; iky < Naky; ++iky) {
        if (!step_mask[iky]) {
          scales_h[iky] = 0.0f;
          continue;
        }
        const double h_next = w_norms_h[iky];
        if (!std::isfinite(h_next)) {
          mark_mode_failed(iky, restart);
          scales_h[iky] = 0.0f;
          any_norm_fail = true;
          continue;
        }
        if (j + 1 < krylov_dim) {
          if (h_next <= 1e-11) {
            B_ky[iky](j + 1, j) = c64(0.0, 0.0);
            beta_last[iky] = 0.0;
            mode_dim[iky] = j + 1;
            breakdown_ky[iky] = 1;
            any_breakdown = true;
            scales_h[iky] = 0.0f;
          } else {
            B_ky[iky](j + 1, j) = c64(h_next, 0.0);
            beta_last[iky] = h_next;
            scales_h[iky] = static_cast<float>(1.0 / h_next);
            norm_mask[iky] = 1;
          }
        } else {
          beta_last[iky] = h_next;
          mode_dim[iky] = krylov_dim;
          if (h_next > 1e-12) {
            scales_h[iky] = static_cast<float>(1.0 / h_next);
            norm_mask[iky] = 1;
          } else {
            scales_h[iky] = 0.0f;
          }
        }
      }
      if (any_norm_fail) upload_mask(active_ky_h, active_ky_d);

      upload_mask(norm_mask, select_ky_d);
      CP_TO_GPU(scales_d.ptr, scales_h.data(), static_cast<std::size_t>(Naky) * sizeof(float));
      eig_kernels::batched_scale_to_basis<<<dim3(grid_slice, Naky), eig_kernels::kBlockThreads>>>(
          w_slices.ptr, V_basis.ptr, scales_d.ptr, select_ky_d.ptr, j + 1, basis_stride, N_slice_local);

      // Schur + Ritz check every 2 steps (tiny CPU Schur cost, catches converged modes immediately).
      const int cur_dim = j + 1;
      const bool end_of_cycle = (j + 1 == krylov_dim);
      const bool mid_check = (!end_of_cycle) && (cur_dim >= std::max(6, nev + 4)) && (cur_dim % 2 == 0);

      if (end_of_cycle || mid_check || any_breakdown) {
        std::vector<unsigned char> verify_mask(static_cast<std::size_t>(Naky), 0);
        const double ritz_trigger = std::max(5e-4, 50.0 * tol);
        bool any_mid_trigger = false;
        bool any_schur_fail = false;

        for (int iky = 0; iky < Naky; ++iky) {
          if (!active_ky_h[iky]) continue;
          const int d = breakdown_ky[iky] ? mode_dim[iky] : cur_dim;
          mode_dim[iky] = d;
          ComplexMatrix T(d, d, c64(0.0, 0.0));
          for (int c = 0; c < d; ++c)
            for (int r = 0; r < d; ++r) T(r, c) = B_ky[iky](r, c);
          ComplexMatrix Z;
          if (!gx_eig::complex_schur(T, Z)) {
            mark_mode_failed(iky, restart);
            any_schur_fail = true;
            continue;
          }
          const int k_ord = std::min(keep_dim, d);
          gx_eig::reorder_schur(T, Z, std::max(k_ord, std::min(nev, d)), true);

          // Evaluate ALL d Schur Ritz vectors in the active Krylov basis (matching the host
          // candidate policy identically) so physical Rayleigh-Ritz ranking never discards a
          // higher-gamma mode already present in the basis due to RK4 frequency damping.
          const int n_cand_ky = d;
          std::vector<std::vector<c64>> y_cands;
          std::vector<double> ritz_cands;
          y_cands.reserve(static_cast<std::size_t>(n_cand_ky));
          ritz_cands.reserve(static_cast<std::size_t>(n_cand_ky));

          const double tail_b = (static_cast<std::size_t>(d) == N_slice_global) ? 0.0 : beta_last[iky];
          double min_ritz_ky = std::numeric_limits<double>::infinity();
          for (int p = 0; p < n_cand_ky; ++p) {
            std::vector<c64> y_B(static_cast<std::size_t>(d), c64(0.0, 0.0));
            if (p == 0) {
              for (int r = 0; r < d; ++r) y_B[r] = Z(r, 0);
            } else {
              const std::vector<c64> y_T = gx_eig::upper_triangular_eigenvector(T, p);
              for (int r = 0; r < d; ++r) {
                c64 acc(0.0, 0.0);
                for (int c = 0; c <= p; ++c) acc += Z(r, c) * y_T[c];
                y_B[r] = acc;
              }
              double yn2 = 0.0;
              for (int r = 0; r < d; ++r) yn2 += std::norm(y_B[r]);
              if (!std::isfinite(yn2) || !(yn2 > 0.0)) continue;
              const double yn = std::sqrt(yn2);
              if (!(yn > 1.0e-30)) continue;
              for (int r = 0; r < d; ++r) y_B[r] /= yn;
            }
            const double mu_abs = std::abs(T(p, p));
            const double ritz_r =
                (std::isfinite(mu_abs) && mu_abs > 1.0e-30)
                    ? (tail_b * std::abs(y_B[d - 1]) / mu_abs)
                    : std::numeric_limits<double>::infinity();
            min_ritz_ky = std::min(min_ritz_ky, ritz_r);
            y_cands.push_back(std::move(y_B));
            ritz_cands.push_back(ritz_r);
          }

          if (y_cands.empty()) {
            mark_mode_failed(iky, restart);
            any_schur_fail = true;
            continue;
          }

          T_ky[iky] = std::move(T);
          Z_ky[iky] = std::move(Z);
          cand_y_B[iky] = std::move(y_cands);
          cand_ritz_res[iky] = std::move(ritz_cands);
          min_ritz_res_ky[iky] = min_ritz_ky;

          if (end_of_cycle || breakdown_ky[iky] || min_ritz_ky <= ritz_trigger) {
            verify_mask[iky] = 1;
            any_mid_trigger = true;
          }
        }
        if (any_schur_fail) upload_mask(active_ky_h, active_ky_d);

        if (any_mid_trigger && !end_of_cycle) {
          for (int iky = 0; iky < Naky; ++iky) {
            if (active_ky_h[iky] && min_ritz_res_ky[iky] <= 5e-2) verify_mask[iky] = 1;
          }
        }

        if (any_mid_trigger) {
          verify_candidates_direct(cur_dim, restart, verify_mask);
        }
      }
    }

    if (n_active == 0 || restart + 1 == max_restarts || static_cast<std::size_t>(krylov_dim) == N_slice_global) {
      break;
    }

    // Krylov-Schur restart: compress active ky bases to keep_dim Schur vectors + tail residual vector.
    const int k_ord = std::min(keep_dim, krylov_dim - 1);
    std::vector<unsigned char> restart_mask(static_cast<std::size_t>(Naky), 0);
    std::vector<unsigned char> reseed_tail_mask(static_cast<std::size_t>(Naky), 0);
    bool any_reseed_tail = false;

    for (int iky = 0; iky < Naky; ++iky) {
      if (!active_ky_h[iky]) continue;
      restart_mask[iky] = 1;
      const int d = mode_dim[iky];
      for (int col = 0; col < k_ord; ++col) {
        for (int row = 0; row < krylov_dim; ++row) {
          const c64 z = (row < d && col < d) ? Z_ky[iky](row, col) : c64(0.0, 0.0);
          const std::size_t idx =
              (static_cast<std::size_t>(iky) * static_cast<std::size_t>(k_ord) + static_cast<std::size_t>(col)) *
                  static_cast<std::size_t>(krylov_dim) +
              static_cast<std::size_t>(row);
          z_mat_h[idx] = make_cuComplex(static_cast<float>(z.real()), static_cast<float>(z.imag()));
        }
      }

      B_ky[iky] = ComplexMatrix(krylov_dim, krylov_dim, c64(0.0, 0.0));
      for (int col = 0; col < std::min(k_ord, d); ++col) {
        for (int row = 0; row <= col; ++row) B_ky[iky](row, col) = T_ky[iky](row, col);
        B_ky[iky](k_ord, col) = beta_last[iky] * Z_ky[iky](d - 1, col);
      }
      if (beta_last[iky] <= 1e-12) {
        reseed_tail_mask[iky] = 1;
        any_reseed_tail = true;
      }
    }

    upload_mask(restart_mask, active_ky_d);
    CP_TO_GPU(z_mat_d.ptr, z_mat_h.data(),
              static_cast<std::size_t>(Naky) * static_cast<std::size_t>(k_ord) *
                  static_cast<std::size_t>(krylov_dim) * sizeof(cuComplex));

    eig_kernels::batched_basis_combine<<<dim3(grid_slice, k_ord, Naky), eig_kernels::kBlockThreads>>>(
        V_basis.ptr, V_tmp.ptr, z_mat_d.ptr, active_ky_d.ptr, krylov_dim, k_ord, basis_stride, keep_dim, N_slice_local);

    eig_kernels::batched_commit_restart_basis<<<dim3(grid_slice, k_ord + 1, Naky), eig_kernels::kBlockThreads>>>(
        V_tmp.ptr, V_basis.ptr, active_ky_d.ptr, k_ord, krylov_dim, keep_dim, basis_stride, N_slice_local);

    if (any_reseed_tail) {
      upload_mask(reseed_tail_mask, select_ky_d);
      eig_kernels::batched_seed_slices<<<dim3(grid_slice, Naky), eig_kernels::kBlockThreads>>>(
          w_slices.ptr, select_ky_d.ptr, P, N_slice_local, Nakx,
          pars_->random_seed + 4099u + static_cast<unsigned int>(restart * 97));
      for (int pass = 0; pass < 2; ++pass) {
        compute_multi_dots(V_basis.ptr, basis_stride, w_slices.ptr, k_ord, select_ky_d, dots_h);
        for (int iky = 0; iky < Naky; ++iky) {
          if (!reseed_tail_mask[iky]) continue;
          for (int i = 0; i < k_ord; ++i) {
            const c64 h_i = dots_h[static_cast<std::size_t>(iky) * static_cast<std::size_t>(k_ord) + i];
            coeffs_h[static_cast<std::size_t>(iky) * static_cast<std::size_t>(k_ord) + i] =
                make_cuComplex(static_cast<float>(h_i.real()), static_cast<float>(h_i.imag()));
          }
        }
        CP_TO_GPU(coeffs_d.ptr, coeffs_h.data(),
                  static_cast<std::size_t>(Naky) * static_cast<std::size_t>(k_ord) * sizeof(cuComplex));
        eig_kernels::batched_cgs_axpy<<<dim3(grid_slice, Naky), eig_kernels::kBlockThreads>>>(
            w_slices.ptr, V_basis.ptr, coeffs_d.ptr, select_ky_d.ptr, k_ord, basis_stride, N_slice_local);
      }
      compute_norms(w_slices.ptr, select_ky_d, w_norms_h);
      for (int iky = 0; iky < Naky; ++iky) {
        scales_h[iky] = (reseed_tail_mask[iky] && w_norms_h[iky] > 0.0) ? static_cast<float>(1.0 / w_norms_h[iky]) : 0.0f;
      }
      CP_TO_GPU(scales_d.ptr, scales_h.data(), static_cast<std::size_t>(Naky) * sizeof(float));
      eig_kernels::batched_scale_to_basis<<<dim3(grid_slice, Naky), eig_kernels::kBlockThreads>>>(
          w_slices.ptr, V_basis.ptr, scales_d.ptr, select_ky_d.ptr, k_ord, basis_stride, N_slice_local);
    }

    start_j = k_ord;
  }

  // Write final unit-normalized eigenmodes into G, sync Hermite ghosts, and solve fields.
  std::vector<unsigned char> final_mask(static_cast<std::size_t>(Naky), 0);
  report.converged_modes = 0;
  report.roundoff_limited_modes = 0;
  report.max_restarts_modes = 0;
  report.failed_modes = 0;
  for (int iky = 0; iky < Naky; ++iky) {
    auto& mode = report.modes[iky];
    if (!mode.active) {
      mode.status = gx_eig::EigenModeStatus::INACTIVE;
      continue;
    }
    if (mode.status == gx_eig::EigenModeStatus::INACTIVE) {
      mode.status = gx_eig::EigenModeStatus::MAX_RESTARTS;
    }
    switch (mode.status) {
      case gx_eig::EigenModeStatus::CONVERGED:
        ++report.converged_modes;
        break;
      case gx_eig::EigenModeStatus::ROUNDOFF_LIMITED:
        ++report.roundoff_limited_modes;
        break;
      case gx_eig::EigenModeStatus::MAX_RESTARTS:
        ++report.max_restarts_modes;
        break;
      case gx_eig::EigenModeStatus::FAILED:
        ++report.failed_modes;
        break;
      case gx_eig::EigenModeStatus::INACTIVE:
        break;
    }
    if (!mode.failed && has_saved_best[iky]) {
      final_mask[iky] = 1;
    }
  }
  report.all_converged =
      (report.active_modes > 0) && (report.converged_modes == report.active_modes) && (report.failed_modes == 0);

  upload_mask(final_mask, select_ky_d);
  unpack_state(g_best_slices.ptr, G, select_ky_d);
  for (int is = 0; is < Nspecies; ++is) G[is]->sync(true);
  solver_->fieldSolve(G, fields);
  checkCuda(cudaDeviceSynchronize());

  if (pars_->iproc == 0) {
    printf("\n=== Linear Eigensolver Results ===\n");
    printf("Converged: %d / %d active ky modes (roundoff_limited=%d, max_restarts=%d, failed=%d) | "
           "matvecs=%lld, rk4_steps=%lld, rhs_evals=%lld, restarts=%d\n",
           report.converged_modes, report.active_modes, report.roundoff_limited_modes, report.max_restarts_modes,
           report.failed_modes, static_cast<long long>(report.total_matvecs),
           static_cast<long long>(report.total_rk4_steps), static_cast<long long>(report.total_rhs_evals),
           report.total_restarts);
    printf("%-8s  %12s  %12s  %11s  %11s  %11s  %9s  %s\n",
           "ky", "omega", "gamma", "rel_res", "abs_res", "ritz_res", "rhs_evals", "status");
    for (int iky = 0; iky < Naky; ++iky) {
      const auto& m = report.modes[iky];
      if (!m.active) continue;
      printf("%-8.4f  %+12.6f  %+12.6f  %11.3e  %11.3e  %11.3e  %9lld  %s\n",
             m.ky, m.omega, m.gamma, m.rel_residual, m.abs_residual, m.ritz_residual,
             static_cast<long long>(m.rhs_evals), gx_eig::eigen_mode_status_name(m.status));
    }
    printf("\n");
    fflush(stdout);
  }

  return report;
}
