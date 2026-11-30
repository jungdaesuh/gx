#include "laguerre_transform.h"
#include "gtest/gtest.h"
#include "device_test.h"
#include "parameters.h"
#include "grids.h"
#include "geometry.h"
#include "get_error.h"

class TestLaguerreTransform : public ::testing::Test {
protected:
  virtual void SetUp() {
    pars = new Parameters;
    pars->nx_in = 4;
    pars->ny_in = 4;
    pars->nz_in = 4;
    pars->nspec_in = 1;
    pars->nm_in = 4;
    pars->nl_in = 9; // leave this value
    pars->Zp = 1.;
    pars->x0 = 10.;
    pars->y0 = 10.;

    grids = new Grids(pars);
    laguerre = new LaguerreTransform(grids,1);
    L = grids->Nl - 1;
    // the transform's node count, Nj = 13 for nl_in = 9; the tables below are the 13-point Gauss-Laguerre nodes x_j and
    // normalised weights w_j (numpy laggauss), with toGrid = (-1)^l L_l(x_j) and toSpectral = toGrid * w_j
    J = grids->Nj - 1;
  }

  virtual void TearDown() {
    delete grids;
    delete laguerre;
    delete pars;
  }

  Parameters *pars;
  Grids *grids;
  LaguerreTransform *laguerre;
  int L, J;
};

TEST_F(TestLaguerreTransform, toGrid) {
  float toGrid_correct[117] = {
    1.00000000e+00, -8.92857612e-01, 7.91454969e-01, -6.95587082e-01, 6.05054451e-01, -5.19662951e-01, 4.39223712e-01, -3.63553011e-01, 2.92472155e-01,
    1.00000000e+00, -4.33868101e-01, 2.79888655e-02, 2.47879088e-01, -4.19696988e-01, 5.09630538e-01, -5.36488812e-01, 5.16121129e-01, -4.61775326e-01,
    1.00000000e+00, 3.98564336e-01, -8.19137571e-01, 7.17647530e-01, -3.90610939e-01, 1.97227598e-02, 2.93947981e-01, -5.04079306e-01, 5.99820799e-01,
    1.00000000e+00, 1.61659711e+00, -8.09904003e-01, -4.34288891e-01, 1.08334380e+00, -1.03565287e+00, 5.44262717e-01, 8.03740241e-02, -6.00642868e-01,
    1.00000000e+00, 3.23884593e+00, 1.50621555e+00, -2.54138465e+00, 6.24626984e-01, 1.43831866e+00, -2.14130483e+00, 1.44719851e+00, -7.30490409e-02,
    1.00000000e+00, 5.29225627e+00, 8.21173195e+00, 9.04985506e-03, -6.16040021e+00, 3.32891712e+00, 2.52171872e+00, -5.26979224e+00, 3.52949616e+00,
    1.00000000e+00, 7.81500194e+00, 2.22221257e+01, 2.30491496e+01, -6.20803146e+00, -1.82096250e+01, 1.18046921e+01, 8.55073375e+00, -1.69398895e+01,
    1.00000000e+00, 1.08614036e+01, 4.76236404e+01, 1.01680737e+02, 8.78600442e+01, -3.10639801e+01, -7.76764741e+01, 3.92608622e+01, 5.25639147e+01,
    1.00000000e+00, 1.45107620e+01, 9.02703454e+01, 3.06596199e+02, 5.84639063e+02, 5.16012204e+02, -9.92645086e+01, -4.77900398e+02, 5.63447724e+01,
    1.00000000e+00, 1.88846357e+01, 1.58930096e+02, 7.75949103e+02, 2.38025780e+03, 4.56088851e+03, 4.77009061e+03, 7.82143560e+02, -3.69626850e+03,
    1.00000000e+00, 2.41852639e+01, 2.67778230e+02, 1.78560124e+03, 7.91707373e+03, 2.41995045e+04, 5.06151647e+04, 6.73660157e+04, 4.14793116e+04,
    1.00000000e+00, 3.08003863e+01, 4.43031512e+02, 3.93727163e+03, 2.40791907e+04, 1.06653153e+05, 3.49671804e+05, 8.47720868e+05, 1.47429193e+06,
    1.00000000e+00, 3.97230087e+01, 7.48735700e+02, 8.88921530e+03, 7.43812194e+04, 4.64807841e+05, 2.24059690e+06, 8.47532003e+06, 2.52908190e+07
  };

  for(int j = 0; j<(J+1); j++) {
    for(int l = 0; l<(L+1); l++) {
      EXPECT_FLOAT_EQ_REL_D(&laguerre->get_toGrid()[l+(L+1)*j], toGrid_correct[l+(L+1)*j], 1.e-4);
    }
  }
}

TEST_F(TestLaguerreTransform, toSpectral) {
  float toSpectral_correct[117] = {
    2.47188708e-01, 3.65688823e-01, 2.52562420e-01, 1.03470758e-01, 2.64327544e-02, 4.22039604e-03, 4.11881770e-04, 2.35154740e-05, 7.31731162e-07, 1.10884163e-08, 6.77082669e-11, 1.15997996e-13, 2.24509320e-17,
    -2.20704320e-01, -1.58660715e-01, 1.00662373e-01, 1.67270528e-01, 8.56116190e-02, 2.23354174e-02, 3.21885684e-03, 2.55411053e-04, 1.06179768e-05, 2.09400701e-07, 1.63754230e-09, 3.57278309e-12, 8.91818568e-16,
    1.95638732e-01, 1.02352153e-02, -2.06883367e-01, -8.38013811e-02, 3.98134256e-02, 3.46567610e-02, 9.15288849e-03, 1.11989248e-03, 6.60536248e-05, 1.76228306e-06, 1.81307999e-08, 5.13907675e-11, 1.68098143e-14,
    -1.71941272e-01, 9.06466119e-02, 1.81250797e-01, -4.49362008e-02, -6.71757964e-02, 3.81939725e-05, 9.49352456e-03, 2.39107072e-03, 2.24345993e-04, 8.60404665e-06, 1.20899965e-07, 4.56715619e-10, 1.99571169e-13,
    1.49562628e-01, -1.53478498e-01, -9.86536439e-02, 1.12094404e-01, 1.65106117e-02, -2.59993286e-02, -2.55697499e-03, 2.06607058e-03, 4.27798621e-04, 2.63932893e-05, 5.36051342e-07, 2.79313787e-09, 1.66992770e-12,
    -1.28454814e-01, 1.86366192e-01, 4.98122794e-03, -1.07159788e-01, 3.80187239e-02, 1.40493486e-02, -7.50021257e-03, -7.30484217e-04, 3.77582210e-04, 5.05730302e-05, 1.63850651e-06, 1.23715520e-08, 1.04353693e-11,
    1.08571142e-01, -1.96187962e-01, 7.42402133e-02, 5.63152759e-02, -5.66005847e-02, 1.06426517e-02, 4.86213747e-03, -1.82659911e-03, -7.26349342e-05, 5.28927503e-05, 3.42706508e-06, 4.05612285e-08, 5.03034887e-11,
    -8.98661992e-02, 1.88739728e-01, -1.27311489e-01, 8.31636120e-03, 3.82534428e-02, -2.22406103e-02, 3.52189136e-03, 9.23237784e-04, -3.49694614e-04, 8.67273336e-06, 4.56123617e-06, 9.83339218e-08, 1.90278834e-10,
    7.22958142e-02, -1.68866075e-01, 1.51492193e-01, -6.21489728e-02, -1.93088736e-03, 1.48958716e-02, -6.97723169e-03, 1.23606537e-03, 4.12292258e-05, -4.09857637e-05, 2.80849230e-06, 1.71014909e-07, 5.67802459e-10
  };

  for(int j = 0; j<(J+1); j++) {
    for(int l = 0; l<(L+1); l++) {
      EXPECT_FLOAT_EQ_REL_D(&laguerre->get_toSpectral()[j+(J+1)*l], toSpectral_correct[j+(J+1)*l], 1.e-4);
    }
  }
}

TEST_F(TestLaguerreTransform, roots) {
  float roots_correct[13] = {
    1.07142388e-01, 5.66131899e-01, 1.39856434e+00, 2.61659711e+00, 4.23884593e+00, 6.29225627e+00, 8.81500194e+00,
    1.18614036e+01, 1.55107620e+01, 1.98846357e+01, 2.51852639e+01, 3.18003863e+01, 4.07230087e+01
  };

  for(int j = 0; j<(J+1); j++) {
    EXPECT_FLOAT_EQ_REL_D(&laguerre->get_roots()[j], roots_correct[j], 1.e-4);
  }
}

TEST_F(TestLaguerreTransform, identity) {
  
  float *G, *g, *Gres, *init_h;
  Geometry *geo = new S_alpha_geo(pars,grids);

  cudaMallocHost((void**) &init_h, sizeof(float)*grids->NxNyNz*grids->Nl);
  cudaMalloc((void**) &G, sizeof(float)*grids->NxNyNz*grids->Nl);
  cudaMalloc((void**) &Gres, sizeof(float)*grids->NxNyNz*grids->Nl);
  cudaMalloc((void**) &g, sizeof(float)*grids->NxNyNz*(laguerre->J+1));

  srand(22);
  float samp = 1.;
  for(int l=0; l<grids->Nl; l++) {
    for(int i=0; i<grids->Ny; i++) {
      for(int j=0; j<grids->Nx; j++) {
          float ra = (float) (samp * (rand()-RAND_MAX/2) / RAND_MAX);
          for(int k=0; k<grids->Nz; k++) {
            int index = i + grids->Ny*j + grids->NxNy*k + grids->NxNyNz*l;
    	    init_h[index] = ra*cos(1.*geo->z_h[k]/pars->Zp);
          }
      }
    }
  }
  cudaMemcpy(G, init_h, sizeof(float)*grids->NxNyNz*grids->Nl, cudaMemcpyHostToDevice);

  laguerre->transformToGrid(G, g);
  laguerre->transformToSpectral(g, Gres);
  
  for(int i=0; i<grids->NxNyNz*grids->Nl; i++) {
    EXPECT_FLOAT_EQ_D(&Gres[i], init_h[i], 1.e-7);
  }

  delete geo;

}

__global__ void scale(float* res, float* g, float scaler, int size) {
  for(int i=0; i<size; i++) {
    res[i] = g[i]*scaler;
  }
}

TEST_F(TestLaguerreTransform, identity2) {
  
  float *G, *g, *Gres, *init_h;
  Geometry *geo = new S_alpha_geo(pars,grids);

  cudaMallocHost((void**) &init_h, sizeof(float)*grids->NxNyNz*grids->Nl);
  cudaMalloc((void**) &G, sizeof(float)*grids->NxNyNz*grids->Nl);
  cudaMalloc((void**) &Gres, sizeof(float)*grids->NxNyNz*grids->Nl);
  cudaMalloc((void**) &g, sizeof(float)*grids->NxNyNz*(laguerre->J+1));

  srand(22);
  float samp = 1.;
  for(int l=0; l<grids->Nl; l++) {
    for(int i=0; i<grids->Ny; i++) {
      for(int j=0; j<grids->Nx; j++) {
          float ra = (float) (samp * (rand()-RAND_MAX/2) / RAND_MAX);
          for(int k=0; k<grids->Nz; k++) {
            int index = i + grids->Ny*j + grids->NxNy*k + grids->NxNyNz*l;
    	    init_h[index] = ra*cos(1.*geo->z_h[k]/pars->Zp);
          }
      }
    }
  }
  cudaMemcpy(G, init_h, sizeof(float)*grids->NxNyNz*grids->Nl, cudaMemcpyHostToDevice);

  laguerre->transformToGrid(G, g);
  scale<<<1,1>>>(g,g,2.,grids->NxNyNz*(laguerre->J+1));
  laguerre->transformToSpectral(g, Gres);
  
  for(int i=0; i<grids->NxNyNz*grids->Nl; i++) {
    EXPECT_FLOAT_EQ_D(&Gres[i], 2.*init_h[i], 1.e-6);
  }

  delete geo;

}
