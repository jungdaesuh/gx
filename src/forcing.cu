#include "forcing.h"
#include "compact_modes.h"
#include "element_count.h"
#include <algorithm>
#define GSINGLE <<< 1, 1 >>>

void generate_random_numbers(float *random_real, float *random_imag, float forcing_amp_, float dt);
void heli_generate_random_numbers(float *random_real, float *random_imag, float pos_forcing_amp_, float neg_forcing_amp_, float dt);

namespace {
void validate_forcing_index(int forcing_index, const Grids *grids)
{
  const size_t slab_elems = element_count(grids->Nyc, grids->Nx, grids->Nz);
  // Negative indices convert above slab_elems ([conv.integral]).
  if (static_cast<size_t>(forcing_index) >= slab_elems) {
    printf("Error: forcing_index = %d is outside the padded 3D slab [0, %zu) (Nx = %d, Nyc = %d, Nz = %d).\n",
           forcing_index, slab_elems, grids->Nx, grids->Nyc, grids->Nz);
    exit(1);
  }
  const int iky = forcing_index % grids->Nyc;
  const int ikx = (forcing_index / grids->Nyc) % grids->Nx;
  const int idz = forcing_index / (grids->Nyc * grids->Nx);
  if (!fft_mode_is_active(ikx, iky, grids->Nx, grids->Ny)) {
    printf("Error: forcing_index = %d (FFT mode ikx = %d, iky = %d, idz = %d) is outside the active dealiased spectral grid (Nx = %d, Ny = %d, Nakx = %d, Naky = %d).\n",
           forcing_index, ikx, iky, idz, grids->Nx, grids->Ny, grids->Nakx, grids->Naky);
    exit(1);
  }
}

// Refuse at setup when [Forcing] stir_field names a (Laguerre, Hermite) moment the run does not evolve.
// Checks Nm_glob so Hermite-split runs (nprocs_m > 1, local Nm = Nm_glob / nprocs_m) validate the global evolved grid.
void validate_stir_field_moments(stirs stirf, const Grids *grids)
{
  const char *field_name = "";
  int min_nl = 1;
  int min_nm = 1;
  switch (stirf) {
    case stirs::density: field_name = "density"; min_nl = 1; min_nm = 1; break;
    case stirs::upar:    field_name = "upar";    min_nl = 1; min_nm = 2; break;
    case stirs::tpar:    field_name = "tpar";    min_nl = 1; min_nm = 3; break;
    case stirs::tperp:   field_name = "tperp";   min_nl = 2; min_nm = 1; break;
    case stirs::qpar:    field_name = "qpar";    min_nl = 1; min_nm = 4; break;
    case stirs::qperp:   field_name = "qperp";   min_nl = 2; min_nm = 2; break;
    case stirs::ppar:    field_name = "ppar";    min_nl = 1; min_nm = 3; break;
    case stirs::pperp:   field_name = "pperp";   min_nl = 2; min_nm = 1; break;
  }
  if (grids->Nl < min_nl || grids->Nm_glob < min_nm) {
    printf("Error: stir_field = \"%s\" requires nlaguerre >= %d and nhermite >= %d, but run has nlaguerre = %d, nhermite = %d.\n",
           field_name, min_nl, min_nm, grids->Nl, grids->Nm_glob);
    exit(1);
  }
}

// Under a Hermite split (nprocs_m > 1), each (l, m) moment lives on one rank per species; non-owning ranks skip both
// the stir launch and its host rand() draw(s) so Hermite-split trajectories match unsplit runs bitwise when nprocs_s == 1.
// For pperp ((0, 0) + (1, 0)), validate_stir_field_moments enforces Nl >= 2 and Laguerre is unsplit, so dens_ptr and
// tprp_ptr are co-owned; for ppar ((0, 0) + (0, 2)), m = 0 and m = 2 can live on separate ranks when local Nm <= 2,
// and both owning ranks draw the same shared rand() sequence and stir their owned slice.
bool owns_stir_moment(const MomentsG *G, stirs stirf)
{
  switch (stirf) {
    case stirs::density: return G->dens_ptr != nullptr;
    case stirs::upar:    return G->upar_ptr != nullptr;
    case stirs::tpar:    return G->tpar_ptr != nullptr;
    case stirs::tperp:   return G->tprp_ptr != nullptr;
    case stirs::qpar:    return G->qpar_ptr != nullptr;
    case stirs::qperp:   return G->qprp_ptr != nullptr;
    case stirs::ppar:    return G->dens_ptr != nullptr || G->tpar_ptr != nullptr;
    case stirs::pperp:   return G->tprp_ptr != nullptr;
  }
  return false;
}

struct SingleModeLauncher {
  int forcing_index;
  void operator()(cuComplex scaled_rf, cuComplex *moment) const
  {
    stirring_kernel GSINGLE (scaled_rf, moment, forcing_index);
  }
};

struct KzModeLauncher {
  int Nz, kx, ky, kz;
  void operator()(cuComplex scaled_rf, cuComplex *moment) const
  {
    kz_stirring_kernel <<<Nz, 1>>> (scaled_rf, moment, kx, ky, kz);
  }
};

template <class Launch>
void launch_owned_stir_moments(MomentsG *G, stirs stirf, cuComplex rf, const Launch &launch)
{
  switch (stirf) {
    case stirs::density: launch(rf,             G->dens_ptr); break;
    case stirs::upar:    launch(rf,             G->upar_ptr); break;
    case stirs::tpar:    launch(rf * sqrt(2.0), G->tpar_ptr); break;
    case stirs::tperp:   launch(rf,             G->tprp_ptr); break;
    case stirs::qpar:    launch(rf * sqrt(6.0), G->qpar_ptr); break;
    case stirs::qperp:   launch(rf * sqrt(2.0), G->qprp_ptr); break;
    case stirs::ppar:
      if (G->dens_ptr != nullptr) launch(rf,             G->dens_ptr);
      if (G->tpar_ptr != nullptr) launch(rf * sqrt(2.0), G->tpar_ptr);
      break;
    case stirs::pperp:
      launch(rf, G->dens_ptr);
      launch(rf, G->tprp_ptr);
      break;
  }
}
} // namespace

/* The following knobs in forcing_knobs need to be set to turn on forcing:
forcing_init = T
forcing_amp = 1
forcing_type = "Kz" or "KzImpulse"
*/

// Set forcing_type to "Kz"

KzForcing::KzForcing(Parameters *pars, Grids *grids) : pars_(pars), grids_(grids)
{
  validate_forcing_index(pars_->forcing_index, grids_);
  validate_stir_field_moments(pars_->stirf, grids_);
  forcing_amp_ = pars_->forcing_amp;
  printf("forcing_amp = %f \n", forcing_amp_);
}

KzForcing::~KzForcing()
{
}

// Langevin forcing done at the end of each timestep in timestepper's advance method
void KzForcing::stir(MomentsG *G, double dt) {
  if (!owns_stir_moment(G, pars_->stirf)) return;

  float random_real, random_imag;
  generate_random_numbers(&random_real, &random_imag, forcing_amp_, static_cast<float>(dt));

  rf.x = random_real;
  // Forcing is deliberately real-only: rf.y is zeroed rather than set to random_imag.
  rf.y = 0.;

  launch_owned_stir_moments(G, pars_->stirf, rf, SingleModeLauncher{pars_->forcing_index});
}

HeliInjForcing::HeliInjForcing(Parameters *pars, Grids *grids) : pars_(pars), grids_(grids)
{
  pos_forcing_amp_ = pars_->pos_forcing_amp;
  neg_forcing_amp_ = pars_->neg_forcing_amp;
  k2min = pars_->forcing_k2min;
  k2max = pars_->forcing_k2max;
  kz = pars_->forcing_kz;
  Nz = grids_->Nz;
  const int max_active_k2 = std::min(grids_->Nakx / 2, grids_->Naky - 1);
  if (k2max < 0 || k2max > max_active_k2) {
    printf("Error: HeliInj forcing_k2max = %d is outside the active spectral range [0, %d] (Nakx = %d, Naky = %d).\n",
           k2max, max_active_k2, grids_->Nakx, grids_->Naky);
    exit(1);
  }
  validate_stir_field_moments(pars_->stirf, grids_);
}

HeliInjForcing::~HeliInjForcing()
{
}

void HeliInjForcing::stir(MomentsG *G, double dt) {
  if (!owns_stir_moment(G, pars_->stirf)) return;

  float random_real, random_imag;
  kx = rand() % (k2max + 1);
  ky = rand() % (k2max + 1);
  heli_generate_random_numbers(&random_real, &random_imag, pos_forcing_amp_, neg_forcing_amp_, static_cast<float>(dt));
  rf.x = random_real;
  rf.y = random_imag;
  launch_owned_stir_moments(G, pars_->stirf, rf, KzModeLauncher{Nz, kx, ky, kz});
}

genForcing::genForcing(Parameters *pars, Grids *grids) : pars_(pars), grids_(grids)
{
  validate_forcing_index(pars_->forcing_index, grids_);
  validate_stir_field_moments(pars_->stirf, grids_);
  forcing_amp_ = pars_->forcing_amp;
}

genForcing::~genForcing()
{
}

void genForcing::stir(MomentsG *G, double dt) {
  if (!owns_stir_moment(G, pars_->stirf)) return;

  float random_real, random_imag;
  generate_random_numbers(&random_real, &random_imag, forcing_amp_, static_cast<float>(dt));

  rf.x = random_real;
  rf.y = random_imag;

  launch_owned_stir_moments(G, pars_->stirf, rf, SingleModeLauncher{pars_->forcing_index});
}

// Set forcing_type to "KzImpulse"
KzForcingImpulse::KzForcingImpulse(Parameters *pars, Grids *grids) : KzForcing(pars, grids)
{
  stirring_done = false;
}

// Langevin forcing done once at the first timestep
void KzForcingImpulse::stir(MomentsG *G, double dt) {
  if (stirring_done) {
    return;
  }
  stirring_done = true;
  if (!owns_stir_moment(G, pars_->stirf)) {
    return;
  }

  float random_real, random_imag;
  generate_random_numbers(&random_real, &random_imag, forcing_amp_, static_cast<float>(dt));

  rf.x = random_real;
  rf.y = random_imag;

  launch_owned_stir_moments(G, pars_->stirf, rf, SingleModeLauncher{pars_->forcing_index});
}

void generate_random_numbers(float *random_real, float *random_imag, float forcing_amp_, float dt) {

  // Box-Muller transform to generate random normal variables (redraw 0 to avoid log(0) = -inf while keeping
  // every nonzero draw stream bit-for-bit identical)
  int raw_amp = rand();
  while (raw_amp == 0) {
    raw_amp = rand();
  }
  float ran_amp = ((float) raw_amp) / ((float) RAND_MAX + 1.0);

  // dt term in timestepper scheme accounted for in amp
  float amp = sqrt(abs(forcing_amp_*dt*log(ran_amp)));
  float phase = M_PI*(2.0*( (float) rand()) / ((float) RAND_MAX + 1.0 ) -1.0);

  *random_real = amp*cos(phase);
  *random_imag = amp*sin(phase);
}

void heli_generate_random_numbers(float *random_real, float *random_imag, float pos_forcing_amp_, float neg_forcing_amp_, float dt)
{ 
  // dt term in timestepper scheme accounted for in amp
  float phase = M_PI * (2.0 * static_cast<float>(rand()) / (static_cast<float>(RAND_MAX) + 1.0) - 1.0);
  
  float amp;  // Variable to hold the amplitude

  float ran_amp;

  if (phase <= M_PI / 2.0 && phase >= -M_PI / 2.0) {
    ran_amp = pos_forcing_amp_;
  } else {
    ran_amp = neg_forcing_amp_;
  }
  amp = sqrt(abs(ran_amp*dt));
  *random_real = amp*cos(phase);
  *random_imag = amp*sin(phase);
}
