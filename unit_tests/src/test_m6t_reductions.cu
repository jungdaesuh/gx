// GPU test of Reduction<T> (perf item M6-T: cuTENSOR replaced by a fixed-order tree, src/reductions.cu), one GPU:
//   1. every mode list GX builds (the 27 spectra reductions of src/spectra_calc.cu and Nonlinear_KREHM's CFL max,
//      src/nonlinear.cu) on a cyclone-sized and a two-species odd-sized grid: Sum bitwise equal to the canonical tree
//      of include/reductions.h evaluated on the host (leaves gathered by this file's own index map, not the
//      production one), within the tree's fp32 round-off bound of an fp64 sum, bitwise the same on a second call,
//      and independent of what the output buffer held;
//   2. mode subsets GX does not use yet: kept modes in another order than the full tensor's, the 'a' mode, a copy (no
//      reduced mode) and a full reduction, in float and double;
//   3. Max: bitwise equal to the largest element on every caller list, every NaN (any sign, payload or position,
//      one-leaf results included) giving the quiet NaN 0x7fff...f, +0 over -0, all-negative and infinite data, in
//      float and double;
//   4. the documented refusals (unknown, repeated or missing modes, an extent below 1) stop the program;
//   5. with -DGX_M6T_CUTENSOR_ORACLE (the M6-T lane only; links -lcutensor): the base's cuTENSOR 2.x path, kept here
//      and nowhere else: on every caller list Sum within the bound of two fp32 sums of unknown order,
//      |cand - cuTENSOR| <= (gamma(ceil log2 n) + gamma(n - 1)) * sum|x|, each case's max |cand - cuTENSOR| /
//      (u * sum|x|) printed as information; on the KREHM list Max bitwise on what KREHM can produce (non-negative
//      finite values, +0, +inf, NaNs made by GPU arithmetic; at the first, a middle, the last and several elements);
//      both builds' bits printed as information for inputs KREHM cannot produce (negative values, -0, -inf, NaN
//      payloads, a one-leaf Max).
// Test data are fp32 values with exponents in [-10, 10]: every partial sum is a multiple of 2^-33, so no subnormal
// arises and -use_fast_math's flush cannot make the device differ from the host's IEEE arithmetic. NaN and infinity
// exist here only as bit patterns (Bits<T>), never as floating-point values: hipcc builds this file with -ffast-math.
#include <unistd.h>
#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <system_error>
#include <type_traits>
#include <vector>
#include "gtest/gtest.h"
#include "mpi.h"
#include "parameters.h"
#include "grids.h"
#include "reductions.h"
#ifdef GX_M6T_CUTENSOR_ORACLE
#include <cutensor.h>
#endif

namespace {

using Modes = std::vector<int32_t>;

class DeckFile {
 public:
  explicit DeckFile(const std::string& body)
  {
    std::string dir_template = (std::filesystem::temp_directory_path() / "gx_test_m6t_XXXXXX").string();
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

struct Shape {
  const char* name;
  int nx, ny, ntheta, nlaguerre, nhermite, nspecies;
};

// cyc's grid (ab decks: Nx 192, Ny 64, Nakx 129, Naky 22, Nz 24, Nl 4, Nm 8, one species) and an odd-sized two-species grid
const Shape kShapes[] = {{"cyc", 192, 64, 24, 4, 8, 1}, {"odd2s", 48, 36, 12, 3, 6, 2}};

std::string make_deck(const Shape& s)
{
  std::string species =
      s.nspecies == 1
          ? "[species]\n z = [1.0]\n mass = [1.0]\n dens = [1.0]\n temp = [1.0]\n tprim = [2.5]\n fprim = [0.9]\n"
            " vnewk = [0.0]\n type = [\"ion\"]\n[Boltzmann]\n add_Boltzmann_species = true\n"
            " Boltzmann_type = \"electrons\"\n tau_fac = 1.0\n"
          : "[species]\n z = [1.0, -1.0]\n mass = [1.0, 2.7e-4]\n dens = [1.0, 1.0]\n temp = [1.0, 1.0]\n"
            " tprim = [2.5, 2.2]\n fprim = [0.9, 0.9]\n vnewk = [0.0, 0.0]\n type = [\"ion\", \"electron\"]\n"
            "[Boltzmann]\n add_Boltzmann_species = false\n";
  return "[Dimensions]\n ntheta = " + std::to_string(s.ntheta) + "\n nperiod = 1\n ny = " + std::to_string(s.ny) +
         "\n nx = " + std::to_string(s.nx) + "\n nhermite = " + std::to_string(s.nhermite) +
         "\n nlaguerre = " + std::to_string(s.nlaguerre) + "\n nspecies = " + std::to_string(s.nspecies) +
         "\n[Domain]\n y0 = 10.0\n x0 = 10.0\n boundary = \"linked\"\n"
         "[Time]\n dt = 0.04\n nstep = 10\n t_max = 10.0\n"
         "[Initialization]\n"
         "[Forcing]\n"
         "[Geometry]\n geo_option = \"s-alpha\"\n qinp = 1.4\n shat = 0.8\n" +
         species + "[Diagnostics]\n nwrite = 10\n fluxes = false\n omega = false\n fields = false\n moments = false\n"
         " free_energy = false\n";
}

// Every Reduction GX builds: (full modes, kept modes, Max?) as src/spectra_calc.cu and src/nonlinear.cu construct them
struct CallerList {
  Modes full, kept;
  bool max;
};

std::vector<CallerList> caller_lists()
{
  const Modes field_s{'y', 'x', 'z', 's'}, moments_s{'y', 'x', 'z', 'l', 'm', 's'};
  const Modes field{'y', 'x', 'z'}, moments{'y', 'x', 'z', 'l', 'm'};
  std::vector<CallerList> lists;
  for (const Modes& kept : {Modes{'s'}, Modes{'x', 's'}, Modes{'y', 's'}, Modes{'y', 'x', 's'},
                            Modes{'y', 'x', 'z', 's'}, Modes{'z', 's'}}) {
    lists.push_back({field_s, kept, false});
    lists.push_back({moments_s, kept, false});
  }
  for (const Modes& kept : {Modes{'l', 's'}, Modes{'m', 's'}, Modes{'l', 'm', 's'}}) lists.push_back({moments_s, kept, false});
  for (const Modes& kept : {Modes{}, Modes{'x'}, Modes{'y'}, Modes{'y', 'x'}, Modes{'z'}, Modes{'y', 'x', 'z'}}) {
    lists.push_back({field, kept, false});
    lists.push_back({moments, kept, false});
  }
  lists.push_back({{'r', 'X', 'z'}, {}, true});  // Nonlinear_KREHM::get_max_frequency
  return lists;
}

std::string modes_str(const Modes& m)
{
  std::string s;
  for (int32_t c : m) s += (char) c;
  return s.empty() ? "-" : s;
}

int64_t extent_of(const Grids& g, int32_t mode, int N)
{
  switch (mode) {
    case 'y': return g.Naky;
    case 'r': return g.Ny;
    case 'x': return g.Nakx;
    case 'X': return g.Nx;
    case 'z': return g.Nz;
    case 'l': return g.Nl;
    case 'm': return g.Nm;
    case 's': return g.Nspecies;
    case 'a': return N;
  }
  throw std::invalid_argument("unknown mode");
}

// The test's own map from (result element, leaf) to the full tensor: kept modes in kept order, reduced modes in full
// order, first fastest, every mode with its packed stride in the full tensor
struct Layout {
  std::vector<int64_t> keep_ext, keep_stride, red_ext, red_stride;
  int64_t n_full = 1, n_out = 1, n = 1;
};

Layout layout_of(const Grids& g, const Modes& full, const Modes& kept, int N)
{
  Layout L;
  std::vector<int64_t> stride;
  for (int32_t m : full) {
    stride.push_back(L.n_full);
    L.n_full *= extent_of(g, m, N);
  }
  for (int32_t m : kept) {
    const size_t i = std::find(full.begin(), full.end(), m) - full.begin();
    L.keep_ext.push_back(extent_of(g, m, N));
    L.keep_stride.push_back(stride[i]);
    L.n_out *= L.keep_ext.back();
  }
  for (size_t i = 0; i < full.size(); i++) {
    if (std::find(kept.begin(), kept.end(), full[i]) != kept.end()) continue;
    L.red_ext.push_back(extent_of(g, full[i], N));
    L.red_stride.push_back(stride[i]);
    L.n *= L.red_ext.back();
  }
  return L;
}

int64_t digits_offset(int64_t v, const std::vector<int64_t>& ext, const std::vector<int64_t>& stride)
{
  int64_t off = 0;
  for (size_t i = 0; i < ext.size(); i++) {
    off += (v % ext[i]) * stride[i];
    v /= ext[i];
  }
  return off;
}

template <class T> std::vector<T> leaves_of(const std::vector<T>& x, const Layout& L, int64_t o)
{
  std::vector<T> leaves(L.n);
  const int64_t base = digits_offset(o, L.keep_ext, L.keep_stride);
  for (int64_t r = 0; r < L.n; r++) leaves[r] = x[base + digits_offset(r, L.red_ext, L.red_stride)];
  return leaves;
}

// one IEEE addition the optimizer cannot reassociate with its neighbours (hipcc builds this file with -ffast-math)
template <class T> [[gnu::noinline]] T ieee_add(T a, T b) { return a + b; }

// The canonical tree of include/reductions.h: node(a, size) over leaves [a, a + size), padded with +0
template <class T> T tree_node(const std::vector<T>& v, int64_t a, int64_t size)
{
  if (size == 1) return a < (int64_t) v.size() ? v[a] : T(0);
  return ieee_add(tree_node(v, a, size / 2), tree_node(v, a + size / 2, size / 2));
}

template <class T> T canonical_sum(const std::vector<T>& v)
{
  int64_t p = 1;
  while (p < (int64_t) v.size()) p *= 2;
  return tree_node(v, 0, p);
}

// IEEE bit patterns: NaN and infinity exist in this file only as these (see the top)
template <class T> using Bits = std::conditional_t<sizeof(T) == 4, uint32_t, uint64_t>;
template <class T> constexpr Bits<T> kSignBit = Bits<T>(1) << (8 * sizeof(T) - 1);
template <class T> constexpr Bits<T> kInfBits = sizeof(T) == 4 ? Bits<T>(0x7f800000u) : Bits<T>(0x7ff0000000000000ull);
template <class T> constexpr Bits<T> kQuietNaNAllBits = ~kSignBit<T>;  // Max's NaN
template <class T> constexpr Bits<T> kMinusInfBits = kSignBit<T> | kInfBits<T>;
template <class T> constexpr Bits<T> kMinusZeroBits = kSignBit<T>;

// the bits of a finite value, and the finite value of bits
template <class T> Bits<T> bits_of(T x)
{
  Bits<T> u;
  std::memcpy(&u, &x, sizeof(T));
  return u;
}

template <class T> T finite_of(Bits<T> u)
{
  T x;
  std::memcpy(&x, &u, sizeof(T));
  return x;
}

template <class T> std::vector<Bits<T>> bits_vector(const std::vector<T>& v)
{
  std::vector<Bits<T>> u(v.size());
  std::memcpy(u.data(), v.data(), sizeof(T) * v.size());
  return u;
}

template <class T> bool is_nan_bits(Bits<T> u) { return (u & ~kSignBit<T>) > kInfBits<T>; }

// largest element in IEEE total order (-inf < ... < -0 < +0 < ... < +inf), the quiet NaN 0x7fff..f if any is a NaN:
// the larger of two non-NaN values is the one with the larger sign-magnitude key
template <class T> Bits<T> expected_max(const std::vector<Bits<T>>& v)
{
  for (Bits<T> u : v)
    if (is_nan_bits<T>(u)) return kQuietNaNAllBits<T>;
  const auto key = [](Bits<T> u) { return (u & kSignBit<T>) ? Bits<T>(~u) : Bits<T>(u | kSignBit<T>); };
  Bits<T> m = kMinusInfBits<T>;
  for (Bits<T> u : v)
    if (key(u) > key(m)) m = u;
  return m;
}

std::string bits_hex(uint64_t u, int bytes)
{
  char buf[32];
  std::snprintf(buf, sizeof buf, "0x%0*llx", 2 * bytes, (unsigned long long) u);
  return buf;
}

template <class U> std::string bits_hex(U u) { return bits_hex((uint64_t) u, (int) sizeof(U)); }

uint64_t splitmix(uint64_t& s)
{
  uint64_t z = (s += 0x9e3779b97f4a7c15ull);
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
  return z ^ (z >> 31);
}

// fp32-representable values 1.m * 2^e, e in [-10, 10], with random sign unless nonneg
template <class T> std::vector<T> make_data(int64_t n, uint64_t seed, bool nonneg)
{
  std::vector<T> v(n);
  for (int64_t i = 0; i < n; i++) {
    const uint64_t r = splitmix(seed);
    const float mant = 1.0f + (float) (r & 0x7fffff) / 8388608.0f;
    const float x = std::ldexp(mant, (int) ((r >> 23) % 21) - 10);
    v[i] = (T) ((!nonneg && ((r >> 40) & 1)) ? -x : x);
  }
  return v;
}

template <class T> double unit_roundoff() { return std::ldexp(1.0, -std::numeric_limits<T>::digits); }

// gamma(k) = k u / (1 - k u): the round-off of k chained IEEE operations, relative to sum|x|
template <class T> double gamma_k(int64_t k)
{
  const double ku = (double) k * unit_roundoff<T>();
  return ku < 1 ? ku / (1 - ku) : std::numeric_limits<double>::max();  // unbounded
}

int ceil_log2(int64_t n)
{
  int d = 0;
  while ((int64_t(1) << d) < n) d++;
  return d;
}

class Grid {
 public:
  explicit Grid(const Shape& s) : deck_(make_deck(s)), pars_(0, 1, MPI_COMM_WORLD)
  {
    pars_.parallel_io = false;
    pars_.get_nml_vars(deck_.name());
    grids_ = std::make_unique<Grids>(&pars_);
  }
  Grids* grids() { return grids_.get(); }

 private:
  DeckFile deck_;
  Parameters pars_;
  std::unique_ptr<Grids> grids_;
};

// checkCuda on a runtime call, its result used (HIP declares hipError_t [[nodiscard]])
template <class E> void ok(E code) { static_cast<void>(checkCuda(code)); }

template <class T> class DeviceBuffer {
 public:
  explicit DeviceBuffer(int64_t n) : n_(n) { ok(cudaMalloc((void**) &p_, sizeof(T) * std::max<int64_t>(n, 1))); }
  ~DeviceBuffer() { static_cast<void>(cudaFree(p_)); }
  T* get() { return p_; }
  // the elements as bit patterns (what Max may see: NaN and infinity included)
  void upload(const std::vector<Bits<T>>& v) { ok(cudaMemcpy(p_, v.data(), sizeof(T) * n_, cudaMemcpyHostToDevice)); }
  void poison() { ok(cudaMemset(p_, 0xff, sizeof(T) * n_)); }
  std::vector<Bits<T>> download() const
  {
    std::vector<Bits<T>> v(n_);
    ok(cudaMemcpy(v.data(), p_, sizeof(T) * n_, cudaMemcpyDeviceToHost));
    return v;
  }

 private:
  T* p_ = nullptr;
  int64_t n_;
};

// Runs Reduction<T>::Sum (or Max) on the device array `in` twice, the output poisoned with 0xff bytes before each
// call; checks the two results are bitwise equal and returns the first's bits.
template <class T>
std::vector<Bits<T>> run_reduction(Grids* g, const Modes& full, const Modes& kept, int N, bool max, DeviceBuffer<T>& in)
{
  const Layout L = layout_of(*g, full, kept, N);
  DeviceBuffer<T> out(L.n_out);
  Reduction<T> red(g, full, kept, N);
  std::vector<Bits<T>> first;
  for (int call = 0; call < 2; call++) {
    out.poison();
    if (max) red.Max(in.get(), out.get());
    else red.Sum(in.get(), out.get());
    ok(cudaDeviceSynchronize());
    std::vector<Bits<T>> got = out.download();
    if (call == 0) {
      first = got;
    } else {
      for (int64_t o = 0; o < L.n_out; o++)
        EXPECT_EQ(first[o], got[o]) << "second call differs at " << o;
    }
  }
  return first;
}

// the same on host data x (bit patterns)
template <class T>
std::vector<Bits<T>> run_reduction(Grids* g, const Modes& full, const Modes& kept, int N, bool max,
                                   const std::vector<Bits<T>>& x)
{
  DeviceBuffer<T> in(layout_of(*g, full, kept, N).n_full);
  in.upload(x);
  return run_reduction<T>(g, full, kept, N, max, in);
}

// Sum against the host canonical tree (bitwise) and an fp64 / long double sum (the tree's round-off bound)
template <class T>
void check_sum(Grids* g, const Modes& full, const Modes& kept, int N, const std::vector<T>& x, const std::string& what)
{
  const Layout L = layout_of(*g, full, kept, N);
  const std::vector<Bits<T>> got = run_reduction<T>(g, full, kept, N, false, bits_vector(x));
  const double tree_bound = gamma_k<T>(ceil_log2(L.n));
  int64_t mismatches = 0;
  double worst = 0;
  for (int64_t o = 0; o < L.n_out; o++) {
    const std::vector<T> leaves = leaves_of(x, L, o);
    const Bits<T> want = bits_of(canonical_sum(leaves));
    if (got[o] != want && mismatches++ < 5)
      ADD_FAILURE() << what << ": element " << o << " " << bits_hex(got[o]) << " != canonical tree " << bits_hex(want);
    long double ref = 0, mag = 0;
    for (T v : leaves) { ref += v; mag += std::fabs((long double) v); }
    const double err = (double) std::fabs((long double) finite_of<T>(got[o]) - ref);
    const double allowed = tree_bound * (double) mag + (double) L.n * std::ldexp((double) mag, -63);
    EXPECT_LE(err, allowed) << what << ": element " << o << " outside the tree's round-off bound";
    if (mag > 0) worst = std::max(worst, err / ((double) mag * unit_roundoff<T>()));
  }
  EXPECT_EQ(mismatches, 0) << what << ": elements not bitwise equal to the canonical tree";
  ::testing::Test::RecordProperty(("sum_" + what).c_str(), std::to_string(worst));
}

// Max of x (bit patterns) against the largest element, bitwise
template <class T>
void check_max(Grids* g, const Modes& full, const Modes& kept, int N, const std::vector<Bits<T>>& x,
               const std::string& what)
{
  const Layout L = layout_of(*g, full, kept, N);
  const std::vector<Bits<T>> got = run_reduction<T>(g, full, kept, N, true, x);
  int64_t mismatches = 0;
  for (int64_t o = 0; o < L.n_out; o++) {
    const Bits<T> want = expected_max<T>(leaves_of(x, L, o));
    if (got[o] != want && mismatches++ < 5)
      ADD_FAILURE() << what << ": element " << o << " " << bits_hex(got[o]) << " != " << bits_hex(want);
  }
  EXPECT_EQ(mismatches, 0) << what;
}

std::string case_name(const Shape& s, const CallerList& c, const char* data)
{
  return std::string(s.name) + "_" + modes_str(c.full) + "_to_" + modes_str(c.kept) + "_" + data;
}

TEST(M6TReductions, EveryCallerModeListIsTheCanonicalTree)
{
  for (const Shape& s : kShapes) {
    Grid grid(s);
    Grids* g = grid.grids();
    uint64_t seed = 1;
    for (const CallerList& c : caller_lists()) {
      const int64_t n_full = layout_of(*g, c.full, c.kept, 0).n_full;
      for (bool nonneg : {true, false}) {
        const std::vector<float> x = make_data<float>(n_full, seed++, nonneg);
        const std::string what = case_name(s, c, nonneg ? "nonneg" : "signed");
        if (c.max) check_max<float>(g, c.full, c.kept, 0, bits_vector(x), what);
        else check_sum(g, c.full, c.kept, 0, x, what);
      }
    }
  }
}

TEST(M6TReductions, OtherModeSubsetsAndDouble)
{
  Grid grid(kShapes[1]);
  Grids* g = grid.grids();
  const Modes moments_s{'y', 'x', 'z', 'l', 'm', 's'};
  const std::vector<std::pair<Modes, Modes>> lists = {
      {moments_s, {'s', 'y'}},           // kept modes in another order than the full tensor's
      {moments_s, {'m', 'x'}},
      {moments_s, {'z', 'y', 'l'}},
      {moments_s, {'s', 'm', 'l', 'z', 'x', 'y'}},  // a transposing copy
      {moments_s, {}},                    // everything
      {{'a', 'y', 'x'}, {'a'}},           // the 'a' mode (N = 5)
      {{'x', 'a', 'z'}, {'z', 'x'}},
  };
  uint64_t seed = 1000;
  for (const auto& [full, kept] : lists) {
    const int64_t n_full = layout_of(*g, full, kept, 5).n_full;
    const std::string what = modes_str(full) + "_to_" + modes_str(kept);
    check_sum(g, full, kept, 5, make_data<float>(n_full, seed++, false), what + "_float");
    check_sum(g, full, kept, 5, make_data<double>(n_full, seed++, false), what + "_double");
    check_max<float>(g, full, kept, 5, bits_vector(make_data<float>(n_full, seed++, false)), what + "_float_max");
    check_max<double>(g, full, kept, 5, bits_vector(make_data<double>(n_full, seed++, false)), what + "_double_max");
  }
}

// NaN payloads of T: quiet, negative quiet with a payload, signalling
template <class T> std::vector<Bits<T>> nan_payloads()
{
  if constexpr (sizeof(T) == 4) return {0x7fc00000u, 0xffc01234u, 0x7f800001u};
  else return {0x7ff8000000000000ull, 0xfff8000000001234ull, 0x7ff0000000000001ull};
}

// A Max of one leaf per result element (a transposing copy) canonicalises NaN like any other
template <class T> void one_leaf_max_nan(Grids* g, const std::string& type)
{
  const Modes full{'y', 'x', 'z', 'l', 'm', 's'}, kept{'s', 'm', 'l', 'z', 'x', 'y'};
  const int64_t n = layout_of(*g, full, kept, 0).n_full;
  std::vector<Bits<T>> x = bits_vector(make_data<T>(n, 2000, false));
  const std::vector<Bits<T>> nans = nan_payloads<T>();
  for (size_t i = 0; i < nans.size(); i++) x[(int64_t) i * (n / 3)] = nans[i];
  x[n - 1] = kMinusInfBits<T>;
  check_max<T>(g, full, kept, 0, x, "one_leaf_copy_nan_" + type);
}

TEST(M6TReductions, OneLeafMaxCanonicalisesNaN)
{
  Grid grid(kShapes[1]);
  one_leaf_max_nan<float>(grid.grids(), "float");
  one_leaf_max_nan<double>(grid.grids(), "double");
}

// Max with NaN (every payload, at the first, a middle and the last element), signed zeros and infinities, on the KREHM
// list (one result over every element) and a list keeping the fastest mode (strided leaves)
template <class T> void max_special_values(Grids* g, const std::string& type)
{
  const std::vector<std::pair<Modes, Modes>> lists = {{{'r', 'X', 'z'}, {}}, {{'y', 'x', 'z', 's'}, {'y', 's'}}};
  for (const auto& [full, kept] : lists) {
    const int64_t n = layout_of(*g, full, kept, 0).n_full;
    const std::string tag = modes_str(full) + "_to_" + modes_str(kept) + "_" + type;
    const std::vector<Bits<T>> base = bits_vector(make_data<T>(n, 77, true));
    for (int64_t pos : {int64_t(0), n / 3, n - 1}) {
      for (Bits<T> nan : nan_payloads<T>()) {
        std::vector<Bits<T>> x = base;
        x[pos] = nan;
        check_max<T>(g, full, kept, 0, x, tag + "_nan_at_" + std::to_string(pos) + "_" + bits_hex(nan));
      }
    }
    std::vector<T> negative = make_data<T>(n, 78, true);
    for (T& v : negative) v = -v;
    check_max<T>(g, full, kept, 0, bits_vector(negative), tag + "_all_negative");
    std::vector<Bits<T>> zeros(n, kMinusZeroBits<T>);
    check_max<T>(g, full, kept, 0, zeros, tag + "_all_minus_zero");
    zeros[n / 2] = 0;
    check_max<T>(g, full, kept, 0, zeros, tag + "_plus_zero_among_minus_zeros");
    std::vector<Bits<T>> infs(n, kMinusInfBits<T>);
    check_max<T>(g, full, kept, 0, infs, tag + "_all_minus_inf");
    infs[n - 1] = kInfBits<T>;
    check_max<T>(g, full, kept, 0, infs, tag + "_plus_inf");
  }
}

TEST(M6TReductions, MaxNaNSignedZerosAndInfinities)
{
  Grid grid(kShapes[0]);
  max_special_values<float>(grid.grids(), "float");
  max_special_values<double>(grid.grids(), "double");
}

// The documented refusals: Reduction's constructor stops the program with a message. Each construction runs in a
// child process (gtest's death tests fork) and refuses before it touches the GPU.
void construct_reduction(Grids* g, const Modes& full, const Modes& kept, int N)
{
  Reduction<float> red(g, full, kept, N);
  std::exit(0);  // a refused construction never gets here
}

TEST(M6TReductionsDeathTest, RefusesInconsistentModes)
{
  Grid grid(kShapes[1]);
  Grids* g = grid.grids();
  const auto refused = ::testing::ExitedWithCode(EXIT_FAILURE);
  EXPECT_EXIT(construct_reduction(g, {'y', 'x', 'z'}, {'s'}, 0), refused,
              "Reduction: kept mode not in the full tensor \\(mode 's'\\)");
  EXPECT_EXIT(construct_reduction(g, {'y', 'x', 'y'}, {}, 0), refused, "Reduction: repeated mode \\(mode 'y'\\)");
  EXPECT_EXIT(construct_reduction(g, {'y', 'x', 'z'}, {'x', 'x'}, 0), refused,
              "Reduction: repeated kept mode \\(mode 'x'\\)");
  EXPECT_EXIT(construct_reduction(g, {'y', 'q', 'z'}, {}, 0), refused, "Reduction: unknown mode \\(mode 'q'\\)");
  EXPECT_EXIT(construct_reduction(g, {'a', 'x'}, {'x'}, 0), refused, "Reduction: mode extent below 1 \\(mode 'a'\\)");
  // the control: a consistent list (one stage, nothing allocated) constructs and the child exits 0
  EXPECT_EXIT(construct_reduction(g, {'a', 'x'}, {'x'}, 3), ::testing::ExitedWithCode(0), "");
}

#ifdef GX_M6T_CUTENSOR_ORACLE
// ---- the base's cuTENSOR 2.x path (src/reductions.cu at 40dcec52), for this comparison only
#define CT_CHECK(x)                                                                                   \
  do {                                                                                                \
    const cutensorStatus_t e_ = (x);                                                                  \
    if (e_ != CUTENSOR_STATUS_SUCCESS) throw std::runtime_error(std::string(#x) + ": " + cutensorGetErrorString(e_)); \
  } while (0)

template <class T>
void cutensor_reduce(cutensorHandle_t h, const Grids& g, const Modes& full, const Modes& kept, bool max, const T* in,
                     T* out)
{
  std::vector<int64_t> ext_full, ext_kept;
  for (int32_t m : full) ext_full.push_back(extent_of(g, m, 0));
  for (int32_t m : kept) ext_kept.push_back(extent_of(g, m, 0));
  const cutensorDataType_t dtype = sizeof(T) == 4 ? CUTENSOR_R_32F : CUTENSOR_R_64F;
  const cutensorComputeDescriptor_t ctype = sizeof(T) == 4 ? CUTENSOR_COMPUTE_DESC_32F : CUTENSOR_COMPUTE_DESC_64F;
  cutensorTensorDescriptor_t desc_full, desc_kept;
  CT_CHECK(cutensorCreateTensorDescriptor(h, &desc_full, full.size(), ext_full.data(), NULL, dtype, 256));
  CT_CHECK(cutensorCreateTensorDescriptor(h, &desc_kept, kept.size(), ext_kept.data(), NULL, dtype, 256));
  cutensorPlanPreference_t pref;
  CT_CHECK(cutensorCreatePlanPreference(h, &pref, CUTENSOR_ALGO_DEFAULT, CUTENSOR_JIT_MODE_DEFAULT));
  cutensorOperationDescriptor_t op;
  CT_CHECK(cutensorCreateReduction(h, &op, desc_full, full.data(), CUTENSOR_OP_IDENTITY, desc_kept, kept.data(),
                                   CUTENSOR_OP_IDENTITY, desc_kept, kept.data(),
                                   max ? CUTENSOR_OP_MAX : CUTENSOR_OP_ADD, ctype));
  uint64_t ws = 0;
  CT_CHECK(cutensorEstimateWorkspaceSize(h, op, pref, CUTENSOR_WORKSPACE_DEFAULT, &ws));
  cutensorPlan_t plan;
  CT_CHECK(cutensorCreatePlan(h, &plan, op, pref, ws));
  void* work = nullptr;
  if (ws > 0) ok(cudaMalloc(&work, ws));
  const T alpha = 1, beta = 0;
  CT_CHECK(cutensorReduce(h, plan, &alpha, in, &beta, out, out, work, ws, 0));
  ok(cudaDeviceSynchronize());
  if (work) ok(cudaFree(work));
  CT_CHECK(cutensorDestroyPlan(plan));
  CT_CHECK(cutensorDestroyOperationDescriptor(op));
  CT_CHECK(cutensorDestroyPlanPreference(pref));
  CT_CHECK(cutensorDestroyTensorDescriptor(desc_kept));
  CT_CHECK(cutensorDestroyTensorDescriptor(desc_full));
}

// KREHM's CFL Max input on the device (src/nonlinear.cu: abs, then add_scaled_singlemom_kernel, |dphi| + vpar |dchi|),
// here |x| + 0.5 |x| in place: a NaN element becomes the NaN GPU arithmetic makes, +inf stays +inf, +0 stays +0
__global__ void krehm_like_input(float* x, int64_t n)
{
  const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) x[i] = 1.f * fabsf(x[i]) + 0.5f * fabsf(x[i]);
}

// One oracle line: M6T_ORACLE <case> n <leaves> outputs <results> <kind> <value>
void oracle_line(const std::string& what, const Layout& L, const char* kind, const std::string& value)
{
  std::printf("M6T_ORACLE %s n %lld outputs %lld %s %s\n", what.c_str(), (long long) L.n, (long long) L.n_out, kind,
              value.c_str());
  std::fflush(stdout);
}

// GX's and cuTENSOR's Max of the device array x: asserted bitwise equal (assert) or printed as information
void max_vs_cutensor(cutensorHandle_t h, Grids* g, const Modes& full, const Modes& kept, DeviceBuffer<float>& x,
                     const std::string& what, bool assert)
{
  const Layout L = layout_of(*g, full, kept, 0);
  const std::vector<uint32_t> got = run_reduction<float>(g, full, kept, 0, true, x);
  DeviceBuffer<float> out(L.n_out);
  out.poison();
  cutensor_reduce(h, *g, full, kept, true, x.get(), out.get());
  const std::vector<uint32_t> ct = out.download();
  int64_t differ = 0, first = -1;
  for (int64_t o = 0; o < L.n_out; o++) {
    if (got[o] == ct[o]) continue;
    if (differ++ == 0) first = o;
    if (assert && differ <= 5)
      ADD_FAILURE() << what << ": element " << o << " " << bits_hex(got[o]) << " != cuTENSOR " << bits_hex(ct[o]);
  }
  const int64_t shown = first < 0 ? 0 : first;
  const std::string bits = "gx=" + bits_hex(got[shown]) + ",cutensor=" + bits_hex(ct[shown]);
  if (assert) oracle_line(what, L, "max_bitwise", differ == 0 ? "true" : "false");
  else oracle_line(what, L, "max_info", (differ == 0 ? "equal:" : "differ_at_" + std::to_string(differ) + "_elements:") + bits);
}

TEST(M6TReductions, AgainstTheBaseCuTensorPath)
{
  cutensorHandle_t h;
  CT_CHECK(cutensorCreate(&h));
  for (const Shape& s : kShapes) {
    Grid grid(s);
    Grids* g = grid.grids();

    // Sum on every caller list: within the bound of two fp32 sums of unknown order
    uint64_t seed = 500;
    for (const CallerList& c : caller_lists()) {
      if (c.max) continue;
      const Layout L = layout_of(*g, c.full, c.kept, 0);
      for (bool nonneg : {true, false}) {
        const std::vector<float> x = make_data<float>(L.n_full, seed++, nonneg);
        const std::string what = case_name(s, c, nonneg ? "nonneg" : "signed");
        DeviceBuffer<float> in(L.n_full), out(L.n_out);
        in.upload(bits_vector(x));
        const std::vector<uint32_t> got = run_reduction<float>(g, c.full, c.kept, 0, false, in);
        out.poison();
        cutensor_reduce(h, *g, c.full, c.kept, false, in.get(), out.get());
        const std::vector<uint32_t> ct = out.download();
        double worst = 0;
        int64_t bad = 0;
        for (int64_t o = 0; o < L.n_out; o++) {
          long double mag = 0;
          for (float v : leaves_of(x, L, o)) mag += std::fabs((long double) v);
          const double diff = std::fabs((double) finite_of<float>(got[o]) - (double) finite_of<float>(ct[o]));
          const double allowed = (gamma_k<float>(ceil_log2(L.n)) + gamma_k<float>(L.n - 1)) * (double) mag;
          if (!(diff <= allowed) && bad++ < 5)
            ADD_FAILURE() << what << ": element " << o << " |cand - cuTENSOR| " << diff << " > " << allowed;
          if (mag > 0) worst = std::max(worst, diff / ((double) mag * unit_roundoff<float>()));
        }
        EXPECT_EQ(bad, 0) << what;
        oracle_line(what, L, "sum_max_diff_over_u_sumabs", std::to_string(worst));
      }
    }

    // Max on the KREHM list. Asserted: what KREHM can produce, non-negative finite values with +0, +inf and NaNs made
    // by GPU arithmetic (krehm_like_input) at the first, a middle, the last and several elements.
    const Modes krehm_full{'r', 'X', 'z'}, krehm_kept{};
    const Layout K = layout_of(*g, krehm_full, krehm_kept, 0);
    const int64_t n = K.n_full;
    const std::string kname = std::string(s.name) + "_rXz_to_-_max_";
    const std::vector<uint32_t> nonneg = bits_vector(make_data<float>(n, 900, true));
    const auto krehm_case = [&](const std::string& label, const std::vector<std::pair<int64_t, uint32_t>>& set) {
      std::vector<uint32_t> x = nonneg;
      for (const auto& [i, u] : set) x[i] = u;
      DeviceBuffer<float> in(n);
      in.upload(x);
      krehm_like_input<<<(unsigned int) ((n + 255) / 256), 256>>>(in.get(), n);
      ok(cudaGetLastError());
      max_vs_cutensor(h, g, krehm_full, krehm_kept, in, kname + label, true);
    };
    const uint32_t kInf = kInfBits<float>, kNaN = 0x7fc00000u;  // the NaN input; the kernel makes the device's NaN
    const int64_t m = n / 3, last = n - 1;
    krehm_case("nonneg", {});
    krehm_case("plus_zeros", {{0, 0u}, {m, 0u}, {last, 0u}});
    krehm_case("all_plus_zero", [&] {
      std::vector<std::pair<int64_t, uint32_t>> all;
      for (int64_t i = 0; i < n; i++) all.push_back({i, 0u});
      return all;
    }());
    krehm_case("plus_inf_at_first", {{0, kInf}});
    krehm_case("plus_inf_at_middle", {{m, kInf}});
    krehm_case("plus_inf_at_last", {{last, kInf}});
    krehm_case("plus_inf_several", {{0, kInf}, {m, kInf}, {last, kInf}, {n / 2, kInf}});
    krehm_case("arith_nan_at_first", {{0, kNaN}});
    krehm_case("arith_nan_at_middle", {{m, kNaN}});
    krehm_case("arith_nan_at_last", {{last, kNaN}});
    krehm_case("arith_nan_several", {{0, kNaN}, {m, kNaN}, {last, kNaN}, {n / 2, kNaN}});
    krehm_case("arith_nan_and_plus_inf", {{0, kInf}, {m, kNaN}, {last, kInf}});

    // Information: inputs KREHM cannot produce, uploaded as they are (no arithmetic)
    const auto info_case = [&](const Modes& full, const Modes& kept, const std::string& label,
                               const std::vector<uint32_t>& x) {
      DeviceBuffer<float> in((int64_t) x.size());
      in.upload(x);
      max_vs_cutensor(h, g, full, kept, in, std::string(s.name) + "_" + modes_str(full) + "_to_" + modes_str(kept) +
                                                "_max_" + label, false);
    };
    info_case(krehm_full, krehm_kept, "signed", bits_vector(make_data<float>(n, 901, false)));
    std::vector<float> negative = make_data<float>(n, 902, true);
    for (float& v : negative) v = -v;
    info_case(krehm_full, krehm_kept, "all_negative", bits_vector(negative));
    std::vector<uint32_t> zeros(n, kMinusZeroBits<float>);
    info_case(krehm_full, krehm_kept, "all_minus_zero", zeros);
    zeros[m] = 0u;
    info_case(krehm_full, krehm_kept, "plus_zero_among_minus_zeros", zeros);
    info_case(krehm_full, krehm_kept, "all_minus_inf", std::vector<uint32_t>(n, kMinusInfBits<float>));
    for (uint32_t payload : {0x7fc00000u, 0xffc00000u, 0x7f800001u}) {
      for (int64_t pos : {int64_t(0), m, last}) {
        std::vector<uint32_t> x = nonneg;
        x[pos] = payload;
        info_case(krehm_full, krehm_kept, "nan_" + bits_hex(payload) + "_at_" + std::to_string(pos), x);
      }
    }
    // a one-leaf Max (a copy: no reduced mode) with every payload
    const Modes copy_full{'y', 'x', 'z', 's'}, copy_kept{'y', 'x', 'z', 's'};
    std::vector<uint32_t> copy = bits_vector(make_data<float>(layout_of(*g, copy_full, copy_kept, 0).n_full, 903, true));
    copy[0] = 0x7fc00000u;
    copy[copy.size() / 3] = 0xffc00000u;
    copy[copy.size() - 1] = 0x7f800001u;
    info_case(copy_full, copy_kept, "one_leaf_nan_payloads", copy);
  }
  CT_CHECK(cutensorDestroy(h));
}
#endif  // GX_M6T_CUTENSOR_ORACLE

}  // namespace

int main(int argc, char* argv[])
{
  ::testing::InitGoogleTest(&argc, argv);
  MPI_Init(&argc, &argv);
  const int status = RUN_ALL_TESTS();
  MPI_Finalize();
  return status;
}
