// Standalone GPU contract test for [Geometry] bgrad_option ("spectral" default vs "analytic" opt-in):
//   1. NetCDF (geo_nc / init_geo geo_option = "nc"): default ("spectral") computes stock GX's periodic FFT
//      calculate_bgrad even when the file provides a distinct bgrad array or BgradFallback::Spline is passed.
//   2. NetCDF with bgrad_option = "analytic": uses the file's bgrad when present, and respects
//      BgradFallback::Spline vs BgradFallback::Spectral when the file omits bgrad.
//   3. Eik text (Eik_geo / init_geo geo_option = "eik"): same default ("spectral"), opt-in ("analytic")
//      "bgrad tgrid" block, and per-source fallback contracts.
//   4. S_alpha_geo: unaffected by default bgrad_option = "spectral" (keeps its analytic formula).
//   5. Parameters::store_ncdf: records /Inputs/bgrad_option_dum:value ("spectral" or "analytic").
// Run on one GPU: ./test_bgrad_option
#include <unistd.h>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <memory>
#include <string>
#include <vector>

#include <gsl/gsl_spline.h>
#include <mpi.h>
#include <netcdf.h>
#include "gtest/gtest.h"

#include "geometry.h"
#include "grids.h"
#include "ncdf.h"
#include "parameters.h"

namespace {

constexpr int kNz = 32;
constexpr double kGradpar = 0.5;
constexpr double kDrhodpsi = 1.0;
constexpr double kRmaj = 3.0;
constexpr double kShat = 0.8;
constexpr double kKxfac = 1.0;
constexpr double kQsf = 1.4;

// Non-periodic B(z) on [-pi, pi] whose seam jump separates spectral FFT from spline, plus a distinct file bgrad
// separated from both spectral FFT and spline so every branch produces a measurably distinct output.
struct SyntheticGeo {
  std::vector<double> z;
  std::vector<double> bmag;
  std::vector<double> file_bgrad;
  std::vector<double> gradpar;
  std::vector<double> grho;
  std::vector<double> gds2;
  std::vector<double> gds21;
  std::vector<double> gds22;
  std::vector<double> gbdrift;
  std::vector<double> gbdrift0;
  std::vector<double> cvdrift;
  std::vector<double> cvdrift0;

  explicit SyntheticGeo(int nz) {
    const int n = nz + 1;
    z.resize(n);
    bmag.resize(n);
    file_bgrad.resize(n);
    gradpar.assign(n, kGradpar);
    grho.assign(n, 1.0);
    gds2.resize(n);
    gds21.resize(n);
    gds22.assign(n, kShat * kShat);
    gbdrift.resize(n);
    gbdrift0.resize(n);
    cvdrift.resize(n);
    cvdrift0.resize(n);
    for (int k = 0; k < n; k++) {
      const double th = -M_PI + 2.0 * M_PI * static_cast<double>(k) / static_cast<double>(nz);
      z[k] = th;
      bmag[k] = 1.0 + 0.15 * std::cos(th) + 0.08 * std::sin(0.5 * th);
      const double db_dz = -0.15 * std::sin(th) + 0.04 * std::cos(0.5 * th);
      // Distinct from both periodic FFT and cubic spline derivatives of bmag.
      file_bgrad[k] = kGradpar * db_dz / bmag[k] + 0.05 * std::cos(2.0 * th);
      gds2[k] = 1.0 + (kShat * th) * (kShat * th);
      gds21[k] = -kShat * kShat * th;
      gbdrift[k] = (std::cos(th) + kShat * th * std::sin(th)) / kRmaj;
      cvdrift[k] = gbdrift[k];
      gbdrift0[k] = -kShat * std::sin(th) / kRmaj;
      cvdrift0[k] = gbdrift0[k];
    }
  }
};

class TempDir {
 public:
  TempDir() {
    std::string tmpl = (std::filesystem::temp_directory_path() / "gx_test_bgrad_XXXXXX").string();
    dir_ = mkdtemp(tmpl.data());
  }
  ~TempDir() { std::filesystem::remove_all(dir_); }
  std::filesystem::path path(const std::string& name) const { return dir_ / name; }

 private:
  std::filesystem::path dir_;
};

void write_nc_geo(const std::filesystem::path& filepath, const SyntheticGeo& g, bool include_bgrad) {
  int ncid = -1;
  ASSERT_EQ(nc_create(filepath.c_str(), NC_CLOBBER | NC_NETCDF4, &ncid), NC_NOERR);
  int dim_z = -1;
  ASSERT_EQ(nc_def_dim(ncid, "z", g.z.size(), &dim_z), NC_NOERR);

  auto write_1d = [&](const char* name, const std::vector<double>& v) {
    int varid = -1;
    ASSERT_EQ(nc_def_var(ncid, name, NC_DOUBLE, 1, &dim_z, &varid), NC_NOERR);
    ASSERT_EQ(nc_put_var_double(ncid, varid, v.data()), NC_NOERR);
  };
  auto write_scalar = [&](const char* name, double val) {
    int varid = -1;
    ASSERT_EQ(nc_def_var(ncid, name, NC_DOUBLE, 0, nullptr, &varid), NC_NOERR);
    ASSERT_EQ(nc_put_var_double(ncid, varid, &val), NC_NOERR);
  };

  write_1d("theta", g.z);
  write_1d("bmag", g.bmag);
  write_1d("gradpar", g.gradpar);
  write_1d("grho", g.grho);
  write_1d("gds2", g.gds2);
  write_1d("gds21", g.gds21);
  write_1d("gds22", g.gds22);
  write_1d("gbdrift", g.gbdrift);
  write_1d("gbdrift0", g.gbdrift0);
  write_1d("cvdrift", g.cvdrift);
  write_1d("cvdrift0", g.cvdrift0);
  if (include_bgrad) write_1d("bgrad", g.file_bgrad);

  write_scalar("drhodpsi", kDrhodpsi);
  write_scalar("kxfac", kKxfac);
  write_scalar("shat", kShat);
  write_scalar("Rmaj", kRmaj);
  write_scalar("q", kQsf);

  ASSERT_EQ(nc_close(ncid), NC_NOERR);
}

void write_eik_geo(const std::filesystem::path& filepath, const SyntheticGeo& g, bool include_bgrad) {
  const int nz = static_cast<int>(g.z.size()) - 1;
  std::ofstream out(filepath);
  ASSERT_TRUE(out.is_open());
  out << std::setprecision(15);
  out << "ntgrid nperiod ntheta drhodpsi rmaj shat kxfac q\n";
  out << (nz / 2) << " 1 " << nz << " " << kDrhodpsi << " " << kRmaj << " " << kShat << " " << kKxfac << " " << kQsf << "\n";

  out << "gbdrift gradpar grho tgrid\n";
  for (int k = 0; k <= nz; k++) {
    out << g.gbdrift[k] << " " << g.gradpar[k] << " " << g.grho[k] << " " << g.z[k] << "\n";
  }
  out << "cvdrift gds2 bmag tgrid\n";
  for (int k = 0; k <= nz; k++) {
    out << g.cvdrift[k] << " " << g.gds2[k] << " " << g.bmag[k] << " " << g.z[k] << "\n";
  }
  out << "gds21 gds22 tgrid\n";
  for (int k = 0; k <= nz; k++) {
    out << g.gds21[k] << " " << g.gds22[k] << " " << g.z[k] << "\n";
  }
  out << "cvdrift0 gbdrift0 tgrid\n";
  for (int k = 0; k <= nz; k++) {
    out << g.cvdrift0[k] << " " << g.gbdrift0[k] << " " << g.z[k] << "\n";
  }
  if (include_bgrad) {
    out << "bgrad tgrid\n";
    for (int k = 0; k <= nz; k++) {
      out << g.file_bgrad[k] << " " << g.z[k] << "\n";
    }
  }
}

std::string make_deck(const std::string& geo_option, const std::string& geo_file,
                      const std::string& bgrad_option_line) {
  std::string text =
      "[Dimensions]\n"
      " ntheta = " + std::to_string(kNz) + "\n"
      " nperiod = 1\n ny = 8\n nx = 8\n nhermite = 4\n nlaguerre = 2\n nspecies = 1\n"
      "[Domain]\n y0 = 10.0\n boundary = \"linked\"\n"
      "[Time]\n dt = 0.05\n nstep = 1\n"
      "[Geometry]\n geo_option = \"" + geo_option + "\"\n";
  if (!geo_file.empty()) text += " geo_file = \"" + geo_file + "\"\n";
  if (!bgrad_option_line.empty()) text += " " + bgrad_option_line + "\n";
  text +=
      "[species]\n z = [1.0]\n mass = [1.0]\n dens = [1.0]\n temp = [1.0]\n"
      " tprim = [2.0]\n fprim = [0.8]\n vnewk = [0.0]\n type = [\"ion\"]\n"
      "[Boltzmann]\n add_Boltzmann_species = true\n"
      "[Physics]\n";
  return text;
}

void load_pars(const TempDir& dir, const std::string& stem, const std::string& deck_text, Parameters& pars) {
  const std::string base = dir.path(stem).string();
  std::ofstream(base + ".in") << deck_text;
  std::string mutable_base = base;
  pars.get_nml_vars(mutable_base.data());
}

// Independent host FP64 periodic DFT derivative of bmag on the Nz uniform grid (stock GX formula).
std::vector<double> host_spectral_bgrad(const SyntheticGeo& g) {
  const int nz = kNz;
  std::vector<double> re(nz, 0.0), im(nz, 0.0);
  for (int m = 0; m < nz; m++) {
    for (int j = 0; j < nz; j++) {
      const double ang = -2.0 * M_PI * static_cast<double>(m * j) / static_cast<double>(nz);
      re[m] += g.bmag[j] * std::cos(ang);
      im[m] += g.bmag[j] * std::sin(ang);
    }
  }
  std::vector<double> out(nz, 0.0);
  for (int j = 0; j < nz; j++) {
    double deriv = 0.0;
    for (int m = 0; m < nz; m++) {
      // GradParallel1D::dz1D zeroes the Nyquist mode m = nz/2.
      if (m == nz / 2) continue;
      const double kz = (m < nz / 2) ? static_cast<double>(m) : static_cast<double>(m - nz);
      // i * kz * (re + i im) = (-kz * im) + i * (kz * re)
      const double dre = -kz * im[m];
      const double dim = kz * re[m];
      const double ang = 2.0 * M_PI * static_cast<double>(m * j) / static_cast<double>(nz);
      deriv += (dre * std::cos(ang) - dim * std::sin(ang)) / static_cast<double>(nz);
    }
    out[j] = kGradpar * deriv / g.bmag[j];
  }
  return out;
}

// Independent GSL natural cubic spline derivative of bmag at the Nz grid points.
std::vector<double> host_spline_bgrad(const SyntheticGeo& g) {
  const int n = static_cast<int>(g.z.size());
  gsl_interp_accel* acc = gsl_interp_accel_alloc();
  gsl_spline* spline = gsl_spline_alloc(gsl_interp_cspline, n);
  gsl_spline_init(spline, g.z.data(), g.bmag.data(), n);
  std::vector<double> out(kNz, 0.0);
  for (int k = 0; k < kNz; k++) {
    out[k] = kGradpar * gsl_spline_eval_deriv(spline, g.z[k], acc) / g.bmag[k];
  }
  gsl_spline_free(spline);
  gsl_interp_accel_free(acc);
  return out;
}

std::vector<float> device_bgrad(const Geometry& geo, int nz) {
  std::vector<float> d(nz, 0.0f);
  checkCuda(cudaMemcpy(d.data(), geo.bgrad, sizeof(float) * nz, cudaMemcpyDeviceToHost));
  return d;
}

uint32_t float_bits(float v) {
  uint32_t bits = 0;
  std::memcpy(&bits, &v, sizeof(bits));
  return bits;
}

void expect_bitwise_eq(const float* got, const std::vector<float>& ref, int nz, const char* label) {
  for (int k = 0; k < nz; k++) {
    EXPECT_EQ(float_bits(got[k]), float_bits(ref[k]))
        << label << " mismatch at k=" << k << ": got=" << got[k] << " ref=" << ref[k];
  }
}

void expect_host_and_device_match(const Geometry& geo, const std::vector<double>& ref,
                                  double tol, const char* label) {
  const std::vector<float> dev = device_bgrad(geo, kNz);
  for (int k = 0; k < kNz; k++) {
    EXPECT_EQ(float_bits(geo.bgrad_h[k]), float_bits(dev[k]))
        << label << ": host bgrad_h and device bgrad differ at k=" << k;
    EXPECT_NEAR(static_cast<double>(geo.bgrad_h[k]), ref[k], tol)
        << label << " at k=" << k;
  }
}

double max_abs_diff(const float* got, const std::vector<double>& other, int nz) {
  double worst = 0.0;
  for (int k = 0; k < nz; k++) {
    worst = std::max(worst, std::abs(static_cast<double>(got[k]) - other[k]));
  }
  return worst;
}

TEST(BgradOptionGpu, NetcdfDefaultMatchesStockSpectralAndIgnoresFileBgrad) {
  TempDir dir;
  const SyntheticGeo syn(kNz);
  const std::vector<double> ref_spectral = host_spectral_bgrad(syn);
  const std::vector<double> ref_spline = host_spline_bgrad(syn);
  const auto nc_with = dir.path("with_bgrad.nc");
  const auto nc_without = dir.path("without_bgrad.nc");
  write_nc_geo(nc_with, syn, true);
  write_nc_geo(nc_without, syn, false);

  // Reference stock spectral output from a file with no bgrad variable.
  Parameters pars_ref(0, 1, MPI_COMM_WORLD);
  load_pars(dir, "ref", make_deck("nc", nc_without.string(), ""), pars_ref);
  Grids grids_ref(&pars_ref);
  std::unique_ptr<Geometry> geo_ref(init_geo(&pars_ref, &grids_ref));
  const std::vector<float> stock_bits(geo_ref->bgrad_h, geo_ref->bgrad_h + kNz);
  expect_host_and_device_match(*geo_ref, ref_spectral, 1e-5, "stock spectral reference");

  // Default (bgrad_option omitted) on a file WITH bgrad must match stock spectral bitwise.
  Parameters pars_def(0, 1, MPI_COMM_WORLD);
  load_pars(dir, "def", make_deck("nc", nc_with.string(), ""), pars_def);
  ASSERT_EQ(pars_def.bgrad_opt, BgradOption::spectral);
  Grids grids_def(&pars_def);
  std::unique_ptr<Geometry> geo_def(init_geo(&pars_def, &grids_def));
  expect_bitwise_eq(geo_def->bgrad_h, stock_bits, kNz, "nc default host vs stock");
  expect_bitwise_eq(device_bgrad(*geo_def, kNz).data(), stock_bits, kNz, "nc default device vs stock");
  EXPECT_GT(max_abs_diff(geo_def->bgrad_h, syn.file_bgrad, kNz), 0.04)
      << "test precondition: spectral and file bgrad must be well separated";
  EXPECT_GT(max_abs_diff(geo_def->bgrad_h, ref_spline, kNz), 0.04)
      << "test precondition: spectral and spline bgrad must be well separated";

  // Under default spectral mode, even BgradFallback::Spline (VMEC/DESC sources) must still use calculate_bgrad.
  for (const auto& path : {nc_with, nc_without}) {
    Parameters pars_sp(0, 1, MPI_COMM_WORLD);
    load_pars(dir, "sp_spline_fb", make_deck("nc", path.string(), "bgrad_option = \"spectral\""), pars_sp);
    Grids grids_sp(&pars_sp);
    geo_nc geo_sp(&pars_sp, &grids_sp, BgradFallback::Spline);
    expect_bitwise_eq(geo_sp.bgrad_h, stock_bits, kNz, "nc spectral with Spline fallback");
    expect_bitwise_eq(device_bgrad(geo_sp, kNz).data(), stock_bits, kNz, "nc spectral device with Spline fallback");
  }
}

TEST(BgradOptionGpu, NetcdfAnalyticUsesFileBgradAndRespectsFallback) {
  TempDir dir;
  const SyntheticGeo syn(kNz);
  const std::vector<double> ref_spectral = host_spectral_bgrad(syn);
  const std::vector<double> ref_spline = host_spline_bgrad(syn);
  const auto nc_with = dir.path("with_bgrad.nc");
  const auto nc_without = dir.path("without_bgrad.nc");
  write_nc_geo(nc_with, syn, true);
  write_nc_geo(nc_without, syn, false);

  // bgrad_option = "analytic" with file bgrad present -> uses file bgrad.
  {
    Parameters pars(0, 1, MPI_COMM_WORLD);
    load_pars(dir, "an_with", make_deck("nc", nc_with.string(), "bgrad_option = \"analytic\""), pars);
    ASSERT_EQ(pars.bgrad_opt, BgradOption::analytic);
    Grids grids(&pars);
    std::unique_ptr<Geometry> geo(init_geo(&pars, &grids));
    expect_host_and_device_match(*geo, syn.file_bgrad, 1e-6, "nc analytic with file bgrad");
    EXPECT_GT(max_abs_diff(geo->bgrad_h, ref_spectral, kNz), 0.04);
    EXPECT_GT(max_abs_diff(geo->bgrad_h, ref_spline, kNz), 0.04);
  }

  // bgrad_option = "analytic" without file bgrad + Spline fallback -> spline derivative.
  {
    Parameters pars(0, 1, MPI_COMM_WORLD);
    load_pars(dir, "an_spline", make_deck("nc", nc_without.string(), "bgrad_option = \"analytic\""), pars);
    Grids grids(&pars);
    geo_nc geo(&pars, &grids, BgradFallback::Spline);
    expect_host_and_device_match(geo, ref_spline, 1e-6, "nc analytic Spline fallback");
    EXPECT_GT(max_abs_diff(geo.bgrad_h, ref_spectral, kNz), 0.04);
  }

  // bgrad_option = "analytic" without file bgrad + Spectral fallback (init_geo "nc") -> spectral derivative.
  {
    Parameters pars(0, 1, MPI_COMM_WORLD);
    load_pars(dir, "an_spec", make_deck("nc", nc_without.string(), "bgrad_option = \"analytic\""), pars);
    Grids grids(&pars);
    std::unique_ptr<Geometry> geo(init_geo(&pars, &grids));
    expect_host_and_device_match(*geo, ref_spectral, 1e-5, "nc analytic Spectral fallback");
  }
}

TEST(BgradOptionGpu, EikDefaultMatchesStockSpectralAndAnalyticUsesBlockAndFallback) {
  TempDir dir;
  const SyntheticGeo syn(kNz);
  const std::vector<double> ref_spectral = host_spectral_bgrad(syn);
  const std::vector<double> ref_spline = host_spline_bgrad(syn);
  const auto eik_with = dir.path("with_bgrad.eik.out");
  const auto eik_without = dir.path("without_bgrad.eik.out");
  write_eik_geo(eik_with, syn, true);
  write_eik_geo(eik_without, syn, false);

  // Reference stock spectral from eik without bgrad block.
  Parameters pars_ref(0, 1, MPI_COMM_WORLD);
  load_pars(dir, "eik_ref", make_deck("eik", eik_without.string(), ""), pars_ref);
  Grids grids_ref(&pars_ref);
  std::unique_ptr<Geometry> geo_ref(init_geo(&pars_ref, &grids_ref));
  const std::vector<float> stock_bits(geo_ref->bgrad_h, geo_ref->bgrad_h + kNz);
  expect_host_and_device_match(*geo_ref, ref_spectral, 1e-5, "eik stock spectral reference");

  // Default (omitted) on eik WITH bgrad block -> bitwise stock spectral.
  {
    Parameters pars(0, 1, MPI_COMM_WORLD);
    load_pars(dir, "eik_def", make_deck("eik", eik_with.string(), ""), pars);
    Grids grids(&pars);
    std::unique_ptr<Geometry> geo(init_geo(&pars, &grids));
    expect_bitwise_eq(geo->bgrad_h, stock_bits, kNz, "eik default host vs stock");
    expect_bitwise_eq(device_bgrad(*geo, kNz).data(), stock_bits, kNz, "eik default device vs stock");
    EXPECT_GT(max_abs_diff(geo->bgrad_h, syn.file_bgrad, kNz), 0.04);
  }

  // Spectral mode with Spline fallback (vmec_c/desc eik path) -> still bitwise stock spectral.
  {
    Parameters pars(0, 1, MPI_COMM_WORLD);
    load_pars(dir, "eik_sp", make_deck("eik", eik_without.string(), "bgrad_option = \"spectral\""), pars);
    Grids grids(&pars);
    Eik_geo geo(&pars, &grids, BgradFallback::Spline);
    expect_bitwise_eq(geo.bgrad_h, stock_bits, kNz, "eik spectral with Spline fallback");
  }

  // Analytic mode with bgrad block -> matches file block.
  {
    Parameters pars(0, 1, MPI_COMM_WORLD);
    load_pars(dir, "eik_an_with", make_deck("eik", eik_with.string(), "bgrad_option = \"analytic\""), pars);
    Grids grids(&pars);
    std::unique_ptr<Geometry> geo(init_geo(&pars, &grids));
    expect_host_and_device_match(*geo, syn.file_bgrad, 1e-6, "eik analytic with block");
  }

  // Analytic mode without bgrad block + Spline fallback -> spline derivative.
  {
    Parameters pars(0, 1, MPI_COMM_WORLD);
    load_pars(dir, "eik_an_spline", make_deck("eik", eik_without.string(), "bgrad_option = \"analytic\""), pars);
    Grids grids(&pars);
    Eik_geo geo(&pars, &grids, BgradFallback::Spline);
    expect_host_and_device_match(geo, ref_spline, 1e-6, "eik analytic Spline fallback");
  }

  // Analytic mode without bgrad block + Spectral fallback -> bitwise stock spectral.
  {
    Parameters pars(0, 1, MPI_COMM_WORLD);
    load_pars(dir, "eik_an_spec", make_deck("eik", eik_without.string(), "bgrad_option = \"analytic\""), pars);
    Grids grids(&pars);
    std::unique_ptr<Geometry> geo(init_geo(&pars, &grids));
    expect_bitwise_eq(geo->bgrad_h, stock_bits, kNz, "eik analytic Spectral fallback");
  }
}

TEST(BgradOptionGpu, SAlphaRemainsAnalyticUnderDefault) {
  TempDir dir;
  Parameters pars(0, 1, MPI_COMM_WORLD);
  load_pars(dir, "salpha", make_deck("s-alpha", "", ""), pars);
  ASSERT_EQ(pars.bgrad_opt, BgradOption::spectral);
  Grids grids(&pars);
  std::unique_ptr<Geometry> geo(init_geo(&pars, &grids));
  std::vector<double> expected(kNz, 0.0);
  for (int k = 0; k < kNz; k++) {
    expected[k] = static_cast<double>(geo->gradpar) * static_cast<double>(pars.eps) *
                  std::sin(static_cast<double>(geo->z_h[k])) * static_cast<double>(geo->bmag_h[k]);
  }
  expect_host_and_device_match(*geo, expected, 1e-6, "s-alpha analytic bgrad");
}

TEST(BgradOptionGpu, StoreNcdfRecordsBgradOption) {
  TempDir dir;
  for (const auto& [opt_line, expected_val] : std::vector<std::pair<std::string, std::string>>{
           {"", "spectral"},
           {"bgrad_option = \"analytic\"", "analytic"},
       }) {
    Parameters pars(0, 1, MPI_COMM_WORLD);
    load_pars(dir, "ncdf_" + expected_val, make_deck("s-alpha", "", opt_line), pars);
    Grids grids(&pars);
    std::unique_ptr<Geometry> geo(init_geo(&pars, &grids));

    const auto out_nc = dir.path("out_" + expected_val + ".nc");
    int ncid = -1;
    ASSERT_EQ(nc_create(out_nc.c_str(), NC_CLOBBER | NC_NETCDF4, &ncid), NC_NOERR);
    NcDims dims(&pars, &grids, ncid, false);
    pars.store_ncdf(ncid, &dims);
    ASSERT_EQ(nc_close(ncid), NC_NOERR);

    int read_nc = -1;
    int inputs_grp = -1;
    int varid = -1;
    size_t attlen = 0;
    ASSERT_EQ(nc_open(out_nc.c_str(), NC_NOWRITE, &read_nc), NC_NOERR);
    ASSERT_EQ(nc_inq_ncid(read_nc, "Inputs", &inputs_grp), NC_NOERR);
    ASSERT_EQ(nc_inq_varid(inputs_grp, "bgrad_option_dum", &varid), NC_NOERR);
    ASSERT_EQ(nc_inq_attlen(inputs_grp, varid, "value", &attlen), NC_NOERR);
    std::string got(attlen, '\0');
    ASSERT_EQ(nc_get_att_text(inputs_grp, varid, "value", got.data()), NC_NOERR);
    ASSERT_EQ(nc_close(read_nc), NC_NOERR);
    EXPECT_EQ(got, expected_val);
  }
}

}  // namespace

int main(int argc, char* argv[]) {
  ::testing::InitGoogleTest(&argc, argv);
  MPI_Init(&argc, &argv);
  const int status = RUN_ALL_TESTS();
  MPI_Finalize();
  return status;
}
