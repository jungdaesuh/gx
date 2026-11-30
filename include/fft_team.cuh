// A complex FFT of length N done by a team of T threads of one block, in shared memory (the engine of the fused
// nonlinear path, nl_fused.cu; ALG-SPACE-09).
//
// Algorithm: Stockham autosort, decimation in time, mixed radix (passes R_0, R_1, ...; product N). Pass p with radix
// R and Ns = R_0 ... R_{p-1}: butterfly b in [0, N/R) reads x[b + r N/R] (r < R), multiplies by
// W_{Ns R}^{(b mod Ns) r}, does a length-R DFT and writes y[(b / Ns) Ns R + (b mod Ns) + r Ns]. The output is in
// natural order.
// Team thread t (0 <= t < T) does the butterflies b = t + T i, i < E/R, E = N/T; every R_p divides E.
// Values between passes live in the team's scratch (position p at buf[p STRIDE], N positions of shared memory); a pass
// reads its inputs into registers, the team synchronises, then the pass writes. SYNCW = false: every barrier is a
// block-wide __syncthreads(); SYNCW = true (a team is T consecutive lanes of one warp, its scratch private): the
// barriers inside run() are __syncwarp() and only the first one may be block-wide (block_first). Every thread of the
// block calls run() the same number of times (inactive teams pass active = false). Cross-team readers of buf after
// run() need their own __syncthreads() when SYNCW.
// Twiddles: tw[k] = W_N^k = exp(-2 pi i k / N), rounded from double on the host (one rounding, as cuFFT's tables).
// Direction: INV = false gives X_k = sum_n x_n exp(-2 pi i n k / N), INV = true the + sign. Neither is normalised.
// The radix kernels and the per-thread pass bodies are __host__ __device__, so a CPU selftest runs the same code
// (host_passes).
#pragma once
#if defined(__HIPCC__)
#include <hip/hip_runtime.h>
#else
#include <cuda_runtime.h>
#endif

#if defined(__CUDACC__) || defined(__HIPCC__)
#define FT_HD __host__ __device__ __forceinline__
#define FT_HDC __host__ __device__
#else
#define FT_HD inline
#define FT_HDC
#endif
// unrolled in device code; the host pass of these __host__ __device__ bodies does not know the pragma
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
#define FT_UNROLL _Pragma("unroll")
#else
#define FT_UNROLL
#endif

FT_HD float2 c_add(float2 a, float2 b) { return make_float2(a.x + b.x, a.y + b.y); }
FT_HD float2 c_sub(float2 a, float2 b) { return make_float2(a.x - b.x, a.y - b.y); }
FT_HD float2 c_mul(float2 a, float2 b) { return make_float2(a.x*b.x - a.y*b.y, a.x*b.y + a.y*b.x); }
FT_HD float2 c_conj(float2 a) { return make_float2(a.x, -a.y); }
FT_HD float2 c_scale(float2 a, float s) { return make_float2(a.x*s, a.y*s); }
// a * (-i) for the forward direction, a * (+i) for the inverse
template <bool INV> FT_HD float2 c_rot(float2 a) { return INV ? make_float2(-a.y, a.x) : make_float2(a.y, -a.x); }

constexpr float FT_SIN60 = 0.866025403784438646763723170752936183f;   // sin(2 pi / 3)
constexpr float FT_RSQRT2 = 0.707106781186547524400844362104849039f;  // cos(pi / 4)

template <bool INV> FT_HD void dft2(float2& a, float2& b) { const float2 t = a; a = c_add(t, b); b = c_sub(t, b); }

template <bool INV> FT_HD void dft3(float2& a, float2& b, float2& c)
{
  const float2 s = c_add(b, c);
  const float2 m = c_sub(a, c_scale(s, 0.5f));
  const float2 d = c_scale(c_rot<INV>(c_sub(b, c)), FT_SIN60);
  a = c_add(a, s); b = c_add(m, d); c = c_sub(m, d);
}

template <bool INV> FT_HD void dft4(float2& a, float2& b, float2& c, float2& d)
{
  const float2 t0 = c_add(a, c), t1 = c_sub(a, c), t2 = c_add(b, d), t3 = c_rot<INV>(c_sub(b, d));
  a = c_add(t0, t2); b = c_add(t1, t3); c = c_sub(t0, t2); d = c_sub(t1, t3);
}

// w[0..R) in, the length-R DFT of w out, in natural order
template <int R, bool INV> FT_HD void dft(float2* w)
{
  if constexpr (R == 1) {
  } else if constexpr (R == 2) {
    dft2<INV>(w[0], w[1]);
  } else if constexpr (R == 3) {
    dft3<INV>(w[0], w[1], w[2]);
  } else if constexpr (R == 4) {
    dft4<INV>(w[0], w[1], w[2], w[3]);
  } else if constexpr (R == 6) {
    // prime-factor 2 x 3 (no twiddles): input n = (3 n1 + 2 n2) mod 6, output k = (3 k1 + 4 k2) mod 6
    float2 a0 = w[0], a1 = w[3], b0 = w[2], b1 = w[5], e0 = w[4], e1 = w[1];
    dft2<INV>(a0, a1); dft2<INV>(b0, b1); dft2<INV>(e0, e1);
    dft3<INV>(a0, b0, e0); dft3<INV>(a1, b1, e1);
    // (k1, k2) -> k: (0,0)0 (0,1)4 (0,2)2 (1,0)3 (1,1)1 (1,2)5
    w[0] = a0; w[4] = b0; w[2] = e0; w[3] = a1; w[1] = b1; w[5] = e1;
  } else if constexpr (R == 8) {
    // radix 2 x 4, decimation in time: E = DFT4(even), O = DFT4(odd), X_k = E_k + W8^k O_k, X_{k+4} = E_k - W8^k O_k
    float2 e0 = w[0], e1 = w[2], e2 = w[4], e3 = w[6], o0 = w[1], o1 = w[3], o2 = w[5], o3 = w[7];
    dft4<INV>(e0, e1, e2, e3); dft4<INV>(o0, o1, o2, o3);
    const float2 r = c_rot<INV>(o2);                                  // W8^2 = -i (forward)
    const float2 q1 = c_scale(c_add(o1, c_rot<INV>(o1)), FT_RSQRT2);  // W8^1 o1 = (1 - i)/sqrt2 o1 (forward)
    const float2 q3 = c_scale(c_sub(c_rot<INV>(o3), o3), FT_RSQRT2);  // W8^3 o3 = (-1 - i)/sqrt2 o3 (forward)
    w[0] = c_add(e0, o0); w[4] = c_sub(e0, o0);
    w[1] = c_add(e1, q1); w[5] = c_sub(e1, q1);
    w[2] = c_add(e2, r);  w[6] = c_sub(e2, r);
    w[3] = c_add(e3, q3); w[7] = c_sub(e3, q3);
  } else if constexpr (R == 12) {
    // prime-factor 4 x 3: input n = (3 n1 + 4 n2) mod 12, output k = (9 k1 + 4 k2) mod 12
    float2 u[3][4];
    for (int n2 = 0; n2 < 3; n2++)
      for (int n1 = 0; n1 < 4; n1++) u[n2][n1] = w[(3*n1 + 4*n2) % 12];
    for (int n2 = 0; n2 < 3; n2++) dft4<INV>(u[n2][0], u[n2][1], u[n2][2], u[n2][3]);
    for (int k1 = 0; k1 < 4; k1++) dft3<INV>(u[0][k1], u[1][k1], u[2][k1]);
    for (int k1 = 0; k1 < 4; k1++)
      for (int k2 = 0; k2 < 3; k2++) w[(9*k1 + 4*k2) % 12] = u[k2][k1];
  } else {
    static_assert(R == 0, "radix not implemented");
  }
}

template <int... Rs> struct Radices {
  static constexpr int count = sizeof...(Rs);
  static constexpr int r[count] = {Rs...};
  static FT_HDC constexpr int ns(int p) { int s = 1; for (int q = 0; q < p; q++) s *= r[q]; return s; }
  static FT_HDC constexpr int product() { return ns(count); }
};

// SKEW8 (first radix 8, T <= 8): the values exchanged between pass 0 and pass 1 sit at pos + pos/8 of the scratch
// instead of pos, so that the lanes of a warp, which pass 0 writes 8 positions apart, fall on different shared-memory
// banks; the scratch must hold N + N/8 - 1 positions. Addresses only: every butterfly reads and writes the same values.
template <int N, int T, bool INV, class Rad, int STRIDE = 1, bool SYNCW = false, bool SKEW8 = false, bool LAYOUT96 = false>
struct TeamFFT {
  static constexpr int E = N/T;
  static_assert(!LAYOUT96 || (!SKEW8 && N == 96 && T == 8 && Rad::count == 3 &&
                             Rad::r[0] == 4 && Rad::r[1] == 4 && Rad::r[2] == 6),
                "LAYOUT96 requires the 96-point, 8-thread 4.4.6 plan");
  static constexpr int scratch_positions = LAYOUT96 ? N + 4 : (SKEW8 ? N + N/8 - 1 : N);
  static_assert(!SKEW8 || (Rad::count >= 2 && Rad::r[0] == 8 && T <= 8 && 8 % T == 0 && (N/Rad::r[1]) % 8 == 0),
                "SKEW8: first radix 8, T in {1, 2, 4, 8}, and pass 1's input stride a multiple of 8");
  static_assert(N % T == 0, "T must divide N");
  static_assert(!SYNCW || 32 % T == 0, "a warp-synchronous team lies inside one warp");
  static_assert(Rad::product() == N, "the radices must multiply to N");

  template <int P> static FT_HDC constexpr bool radix_divides() { return E % Rad::r[P] == 0; }

  // pass-0 input position of this thread's value v[i R_0 + r]
  static FT_HD int in_pos(int t, int e) { constexpr int R = Rad::r[0]; return (t + T*(e/R)) + (e % R)*(N/R); }

  // Physical position after pass P. LAYOUT96 rotates each group of four after pass 0 and offsets both
  // intermediate exchanges by 4*((team/2)%2); the final pass always restores natural order at offset zero.
  template <int P> static FT_HD int scratch_pos(int pos, int team = 0)
  {
    if constexpr (LAYOUT96 && P < Rad::count - 1) {
      const unsigned p = static_cast<unsigned>(pos);
      const unsigned mapped = P == 0 ? (p & ~3u) + ((p + (p >> 2)) & 3u) : p;
      return mapped + (static_cast<unsigned>(team) & 2u)*2u;
    } else {
      return pos;
    }
  }

  // reads this thread's inputs of pass P (P > 0) from buf
  template <int P> static FT_HD void load(float2 (&v)[E], const float2* buf, int t, int team = 0)
  {
    constexpr int R = Rad::r[P];
    const unsigned lane = static_cast<unsigned>(t);
    const unsigned offset = (static_cast<unsigned>(team) & 2u)*2u;
FT_UNROLL
    for (int i = 0; i < E/R; i++) {
      const int b = t + T*i;
FT_UNROLL
      for (int r = 0; r < R; r++) {
        if constexpr (LAYOUT96) {
          if constexpr (P == 1) {
            // The pass-0 rotation at pos=t+8*i+24*r; i and r are compile-time constants when unrolled.
            const unsigned pos = 8*i + 24*r + (lane & 4u) +
                                 (((lane + (lane >> 2)) & 3u) ^ (((i+r) & 1)*2u));
            v[i*R + r] = buf[(pos + offset)*STRIDE];
          } else {
            v[i*R + r] = buf[(b + r*(N/R) + offset)*STRIDE];
          }
        } else {
          // SKEW8, pass 1: t < T, T divides 8, and 8 divides N/R; the skew is independent of t.
          const int skew = (SKEW8 && P == 1) ? (T*i + r*(N/R))/8 : 0;
          v[i*R + r] = buf[(b + r*(N/R) + skew)*STRIDE];
        }
      }
    }
  }

  // twiddles, DFTs and the writes of pass P
  template <int P> static FT_HD void compute_store(float2 (&v)[E], float2* buf, const float2* tw, int t, int team = 0)
  {
    static_assert(radix_divides<P>(), "every radix must divide N/T");
    constexpr int R = Rad::r[P];
    constexpr int NS = Rad::ns(P);
FT_UNROLL
    for (int i = 0; i < E/R; i++) {
      const int b = t + T*i;
      const int k = LAYOUT96 ? (static_cast<unsigned>(b) & (NS - 1)) : b % NS;
      float2* w = v + i*R;
      if constexpr (NS > 1) {
FT_UNROLL
        for (int r = 1; r < R; r++) {
          const float2 tf = tw[k*r*(N/(NS*R))];
          w[r] = c_mul(w[r], INV ? c_conj(tf) : tf);
        }
      }
      dft<R, INV>(w);
      const int base = LAYOUT96 ? (static_cast<unsigned>(b)/NS)*NS*R + k : (b/NS)*NS*R + k;
      if constexpr (LAYOUT96) {
        const unsigned offset = P < Rad::count - 1 ? (static_cast<unsigned>(team) & 2u)*2u : 0u;
FT_UNROLL
        for (int r = 0; r < R; r++) {
          const unsigned pos = P == 0 ? 4*b + ((static_cast<unsigned>(t) + r) & 3u) : base + r*NS;
          buf[(pos + offset)*STRIDE] = w[r];
        }
      } else {
        const int skew = (SKEW8 && P == 0) ? b : 0;  // pass 0: pos = 8 b + r, so pos/8 = b
FT_UNROLL
        for (int r = 0; r < R; r++) buf[(base + r*NS + skew)*STRIDE] = w[r];
      }
    }
  }

#if defined(__CUDACC__) || defined(__HIPCC__)
  static __device__ __forceinline__ void team_sync()
  {
#if defined(__HIPCC__)
    __syncthreads();
#else
    if constexpr (SYNCW) __syncwarp(); else __syncthreads();
#endif
  }
  template <int P> static __device__ __forceinline__ void passes(float2 (&v)[E], float2* buf, const float2* tw, int t,
                                                                 bool active, bool block_first, int team)
  {
    if constexpr (P < Rad::count) {
      if constexpr (P > 0) {
        team_sync();
        if (active) load<P>(v, buf, t, team);
        team_sync();
      } else {
        if (!SYNCW || block_first) __syncthreads(); else team_sync();
      }
      if (active) compute_store<P>(v, buf, tw, t, team);
      passes<P + 1>(v, buf, tw, t, active, block_first, team);
    }
  }
  // v: this thread's inputs at in_pos(t, e); buf: the team's scratch. Every thread of the block must call it.
  // block_first: the first barrier is block-wide (others may still read buf). On return (after a final team barrier)
  // buf holds the transform in natural order. LAYOUT96 uses the executing block team index for its intermediate offset.
  static __device__ __forceinline__ void run(float2 (&v)[E], float2* buf, const float2* tw, int t, bool active,
                                             bool block_first = true, int team = 0)
  {
    passes<0>(v, buf, tw, t, active, block_first, team);
    team_sync();
  }
#endif

  // CPU emulation of run() for one team (the selftest)
  template <int P> static void host_passes(float2 (*v)[E], float2* buf, const float2* tw, int team = 0)
  {
    if constexpr (P < Rad::count) {
      if constexpr (P > 0) for (int t = 0; t < T; t++) load<P>(v[t], buf, t, team);
      for (int t = 0; t < T; t++) compute_store<P>(v[t], buf, tw, t, team);
      host_passes<P + 1>(v, buf, tw, team);
    }
  }
};
