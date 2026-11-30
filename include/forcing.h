#pragma once
#include "gpu_defs.h"
#include "moments.h"
#include "parameters.h"
#include "device_funcs.h"

class Forcing {
 public:
  virtual ~Forcing() {};
  // Apply end-of-step stochastic or impulse forcing for a completed step of duration dt.
  // Under a Hermite split (nprocs_m > 1), ranks that do not own the forced moment skip both the launch and RNG draw.
  virtual void stir(MomentsG *G, double dt) = 0;
};

class KzForcing : public Forcing {
 public:
  KzForcing(Parameters *pars, Grids *grids);
  ~KzForcing();
  void stir(MomentsG *G, double dt) override;

 protected:
  float forcing_amp_;
  cuComplex rf;
  Parameters * pars_ ;
  Grids * grids_ ;

};
class HeliInjForcing : public Forcing {
 public:
  HeliInjForcing(Parameters *pars, Grids *grids);
  ~HeliInjForcing();
  void stir(MomentsG *G, double dt) override;
 protected:
  float pos_forcing_amp_;
  float neg_forcing_amp_;
  int k2min;
  int k2max;
  int kx;
  int ky;
  int kz;
  int Nz;
  cuComplex rf;
  Parameters * pars_ ;
  Grids * grids_;
};
class KzForcingImpulse : public KzForcing {
 public:
  KzForcingImpulse(Parameters *pars, Grids *grids);
  void stir(MomentsG *G, double dt) override;

 private:
  bool stirring_done;
};

class genForcing : public Forcing {
 public:
  genForcing(Parameters *pars, Grids *grids);
  ~genForcing();
  void stir(MomentsG *G, double dt) override;

 protected:
  float forcing_amp_;
  cuComplex rf;
  Parameters * pars_ ;
  Grids * grids_ ;
};


