#pragma once
// The floating-point recipe of the time steppers' state updates, in one place (B2, gx-notes ab/B2/IMPLEMENTATION.md).
//
// Primitives, pinned to the contraction nvcc chose at the base (f22faf31, sm_80 SASS of add_scaled_kernel and
// nl_flutter, -use_fast_math):
//   ax2(s, a, b)         = fma(s.c1, a, s.c2*b)                      add_scaled_kernel's c1*m1 + c2*m2
//   ax3(s, a, b, c3, c)  = fma(c3, c, fma(s.c1, a, s.c2*b))          its 3-term form
//   onto_zero(v)         = (+0) + v                                  R2CStore::onto_zero (kx_forward_kernel)
//   flutter(r, ...)      = fma(-fma(sqrt(m+1), NL[m+1], sqrt(m)*NL[m-1]), vt, r)   nl_flutter's update
// On the device each operation is an IEEE intrinsic (__fmul_rn, __fmaf_rn, __fadd_rn), which nvcc never contracts
// or reassociates. GX links with -rdc and no -dlto, so a kernel outside device_funcs.cu cannot inline its cuComplex
// operators and may contract them differently; with these helpers every translation unit computes the same bits.
// -use_fast_math makes the intrinsics .ftz: a subnormal operand or result is a zero of the same sign. The host path
// (the CPU test unit_tests/src/test_rk_stage_arith.cpp) computes the same operations with that flush.
//
// The fused stage recipes below are what the stage kernels (device_funcs.cu, nl_fused.cu) compute per real component.
// Each is the composition of the add_scaled calls it replaces, with a value those calls stored and re-read held in a
// register, and the zero a replaced memset stored as a +0 operand: the same operations on the same operands, so the
// same bits, signed zeros, NaN and flushes included.
#include <cmath>

#if defined(__CUDACC__) || defined(__HIPCC__)
#define GX_RK_HD __host__ __device__
#else
#define GX_RK_HD
#endif

#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
#define GX_RK_DEVICE_PASS 1
#else
#define GX_RK_DEVICE_PASS 0
#endif

namespace rk_arith {

#if !GX_RK_DEVICE_PASS
// -use_fast_math's flush: a subnormal is a zero of the same sign
inline float flush(float x) { return std::fpclassify(x) == FP_SUBNORMAL ? std::copysign(0.f, x) : x; }
#endif

GX_RK_HD inline float fmul(float a, float b)
{
#if GX_RK_DEVICE_PASS
  return __fmul_rn(a, b);
#else
  return flush(flush(a)*flush(b));
#endif
}

GX_RK_HD inline float ffma(float a, float b, float c)
{
#if GX_RK_DEVICE_PASS
  return __fmaf_rn(a, b, c);
#else
  return flush(std::fma(flush(a), flush(b), flush(c)));
#endif
}

GX_RK_HD inline float fadd(float a, float b)
{
#if GX_RK_DEVICE_PASS
  return __fadd_rn(a, b);
#else
  return flush(flush(a) + flush(b));
#endif
}

// The float coefficients of one 2-term add_scaled call, c1*a + c2*b (scaled2 below)
struct Scaled2 {
  float c1, c2;
};

// The coefficients of one 3-term add_scaled call, c1*a + c2*b + c3*c (ax3)
struct Scaled3 {
  float c1, c2, c3;
};

// ---- the host's IEEE semantics on host and device (B6 part 2b: dt computed on the device, step_dt.h)
// The host computes a step's dt and its coefficients in plain double and float operations, which do not flush
// subnormals (no -ffast-math on the host). On the device each double operation below is an intrinsic nvcc never
// contracts, and each float operation or conversion is a PTX instruction without .ftz: -use_fast_math flushes
// subnormals in mul.f32, cvt.f64.f32 and cvt.rn.f32.f64 (gx-notes ab/B6P2B/checks/probe/). max and min are fmax and
// fmin, spelled as the base spells them (unqualified: libm on the host, max.f64/min.f64 on the device). Both follow
// C's fmax/fmin: a NaN operand gives the other one. Where C leaves the result unspecified (two zeros of opposite sign,
// two NaNs) they may differ, and so may the host from itself: glibc's fmax returns its second argument for two zeros,
// and GCC, to which fmax is commutative, passes the base fold's operands swapped (the probes above).
// The PTX is CUDA's device pass only (__CUDA_ARCH__). hipcc's device pass compiles these helpers (step_dt_kernel,
// linear_dt_terms_kernel, and test_b6_step_dt's device_results kernel) with spellings it accepts (__fmul_rn, which
// clang's HIP math header declares, and plain conversions to double and to float), but HIP never runs them on the
// device: step_parts_capturable is false under __HIPCC__ (timestepper.h), so no StepDt is built,
// linear_dt_terms_kernel is never launched and dt is the host's. Their host instances do run under HIP: the host dt
// path (fold_cfl_nonlinear, cfl_dt, Rk3Coefs::of, Rk4Coefs::of, linear_dt_terms). No bitwise claim is made for ROCm.
namespace ieee {

GX_RK_HD inline double add(double a, double b)
{
#if GX_RK_DEVICE_PASS
  return __dadd_rn(a, b);
#else
  return a + b;
#endif
}

GX_RK_HD inline double mul(double a, double b)
{
#if GX_RK_DEVICE_PASS
  return __dmul_rn(a, b);
#else
  return a*b;
#endif
}

GX_RK_HD inline double div(double a, double b)
{
#if GX_RK_DEVICE_PASS
  return __ddiv_rn(a, b);
#else
  return a/b;
#endif
}

GX_RK_HD inline float mul(float a, float b)
{
#if defined(__CUDA_ARCH__)
  float r;
  asm("mul.rn.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
  return r;
#elif GX_RK_DEVICE_PASS
  return __fmul_rn(a, b);
#else
  return a*b;
#endif
}

GX_RK_HD inline double to_double(float x)
{
#if defined(__CUDA_ARCH__)
  double r;
  asm("cvt.f64.f32 %0, %1;" : "=d"(r) : "f"(x));
  return r;
#else
  return static_cast<double>(x);
#endif
}

// round to nearest, as the host's static_cast and the implicit conversion of a launch argument
GX_RK_HD inline float to_float(double x)
{
#if defined(__CUDA_ARCH__)
  float r;
  asm("cvt.rn.f32.f64 %0, %1;" : "=f"(r) : "d"(x));
  return r;
#else
  return static_cast<float>(x);
#endif
}

GX_RK_HD inline double max(double a, double b) { return fmax(a, b); }

GX_RK_HD inline double min(double a, double b) { return fmin(a, b); }

}  // namespace ieee

// The Scaled2 of the caller's double expressions c1 and c2, converted as the launch of add_scaled_kernel converts them
// (round to nearest; on the device as on the host: ieee::to_float)
GX_RK_HD inline Scaled2 scaled2(double c1, double c2) { return Scaled2{ieee::to_float(c1), ieee::to_float(c2)}; }

GX_RK_HD inline float ax2(Scaled2 s, float a, float b) { return ffma(s.c1, a, fmul(s.c2, b)); }

GX_RK_HD inline float ax3(Scaled2 s, float a, float b, float c3, float c) { return ffma(c3, c, ax2(s, a, b)); }

// kx_forward_kernel's non-STAGE store (nl_fused.cu, put) keeps a second, unpinned spelling of this, base + value, so
// that the path B2 does not change keeps the base's compiled code; ab/B2/tools/check_stage_sass.py ties the two (the
// STAGE store's (+0) + v against the base's onto_zero select, and the non-STAGE SASS against the base's)
GX_RK_HD inline float onto_zero(float v) { return fadd(0.f, v); }

// nl_flutter's update of r with NL[m+1] = p (sp = sqrt(m+1)) and NL[m-1] = q (sq = sqrt(m))
GX_RK_HD inline float flutter(float r, float p, float sp, float q, float sq, float vt)
{
  return ffma(-ffma(sp, p, fmul(sq, q)), vt, r);
}

// ---- fused stage recipes (per real component)

// The stage's linear add on a state X that the base first copied from G through a zeroed Rhs: the copy
// X = add.c1*G + add.c2*(+0), then the add
GX_RK_HD inline float copy_through_zero(Scaled2 add, float g) { return ax2(add, g, 0.f); }

// q = add(X, L), stored as the stage state; r = rebuild(q, G), the stage derivative (q - G)/(c dt)
struct StageRebuild {
  float q, r;
};
GX_RK_HD inline StageRebuild stage_rebuild(Scaled2 add, float x, float l, Scaled2 rebuild, float g)
{
  const float q = ax2(add, x, l);
  return StageRebuild{q, ax2(rebuild, q, g)};
}

// as stage_rebuild, with the derivative accumulated into A instead of stored: A = acc(A, r)
GX_RK_HD inline StageRebuild stage_rebuild_acc(Scaled2 add, float x, float l, Scaled2 rebuild, float g, Scaled2 acc,
                                               float a)
{
  const StageRebuild s = stage_rebuild(add, x, l, rebuild, g);
  return StageRebuild{s.q, ax2(acc, a, s.r)};
}

// the stage's linear add, then the step's update from it without storing it: out = fin(add(X, L), D)
GX_RK_HD inline float stage_final(Scaled2 add, float x, float l, Scaled2 fin, float d)
{
  return ax2(fin, ax2(add, x, l), d);
}

// rk4's final update of a linear run: G = add(ax3(sum, G, GRhs, c3, +0), L), the base's 3-term add through a zeroed
// GStar followed by the linear add
GX_RK_HD inline float final_through_zero(Scaled2 sum, float g, float grhs, float c3, Scaled2 add, float l)
{
  return ax2(add, ax3(sum, g, grhs, c3, 0.f), l);
}

// The nonlinear stage add folded into the NL epilogue: Gnew = add(G0, R) with R = onto_zero(v), the value
// kx_forward_kernel would store into Rhs (R2CStore::onto_zero). The stage store of FusedNL (nl_fused.cu), electrostatic
// and electromagnetic alike: with A_par the flutter term is formed in real space before the forward transform (C3), so
// v already holds it. The real-space fallback (Nonlinear_GK::brackets_real_space) has no stage store: it applies
// nl_flutter (flutter above) to the stored Rhs, and the stepper's add_scaled follows.
GX_RK_HD inline float nl_add_onto_zero(Scaled2 add, float g0, float v) { return ax2(add, g0, onto_zero(v)); }

}  // namespace rk_arith
