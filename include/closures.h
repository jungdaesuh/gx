#pragma once

#include <vector>

#include "grids.h"
#include "parameters.h"
#include "moments.h"
#include "grad_parallel.h"
#include "geometry.h"
#include "device_funcs.h"
#include "get_error.h"
#include "smith_par_closure.h"

class Closures {
 public:
  virtual ~Closures() {};
  virtual void apply_closures(MomentsG* G, MomentsG* GRhs) = 0;
  // Contract: a closure whose apply_closures assigns or zeroes moments of GRhs (rather than adding to them) declares
  // here exactly the interior moments it so overwrites on this rank, and only those: their local (l, m) moment indices
  // l + Nl m with 0 <= l < Nl and 0 <= m < Nm, where m is the rank's local Hermite index (global m - m_lo) and the
  // interior is the rank's own moments, MomentsG::G(idlm) for idlm < Nmoms, not its ghost planes. A write that lands in
  // a ghost plane is not declared: nothing reads GRhs's ghost planes. Linear_GK::rhs, where it runs the k_z operator,
  // then applies the parallel terms after the closure (order B), so that the terms the base added after the closure
  // (kz hypercollisions, end damping) survive the zero, and drops the declared moments' streaming term, which the
  // base's zero erased. A closure that only adds declares nothing.
  virtual std::vector<int> replaced_moments() const { return {}; }
};

class Beer42 : public Closures {
 public:
  Beer42(Parameters* pars, Grids* grids, Geometry* geo, GradParallel* grad_par);
  ~Beer42();
  void apply_closures(MomentsG* G, MomentsG* GRhs);
  std::vector<int> replaced_moments() const; // the interior ones of (l, m) = (1, 2), (1, 3): see apply_closures

 private:
  float gpar_;
  Grids        * grids_   ;
  Parameters   * pars_    ;
  GradParallel * grad_par_;
  float        * omegad_  ;
  cuComplex    * tmp      ;

  // closure coefficients
  float Beta_par;
  float D_par;
  float D_perp;
  cuComplex * nu ;

  dim3 dimGrid, dimBlock;

  // the moments apply_closures zeroes: GRhs->G(zeroed_l, m) for m in zeroed_m, local Hermite indices
  static constexpr int zeroed_l = 1;
  static constexpr int zeroed_m[] = {2, 3};
};

class SmithPerp : public Closures {
 public: 
  SmithPerp(Parameters* pars, Grids* grids, Geometry* geo);
  ~SmithPerp();
  void apply_closures(MomentsG* G, MomentsG* GRhs);

 private:
  Grids      * grids_  ;
  Parameters * pars_   ;
  float      * omegad_ ;
  
  // closure coefficent array, to be allocated
  cuComplex * Aclos_   ;
  int q_;

  dim3 dimGrid, dimBlock; 
};

class SmithPar : public Closures {
 public: 
  SmithPar(Parameters* pars, Grids* grids, Geometry* geo, GradParallel* grad_par);
  ~SmithPar();
  void apply_closures(MomentsG* G, MomentsG* GRhs);

 private:
  dim3 dimGrid, dimBlock;  
  int q_;
  float gpar_;
  Grids        * grids_   ;
  Parameters   * pars_    ;
  GradParallel * grad_par_;
  cuComplex    * tmp      ;
  cuComplex    * tmp_abs  ;

  // closure coefficent array
  cuComplex * a_coefficients_ ;

  // closure array
  cuComplex * clos ;
};
