#include <filesystem>
#include <string>

#include "gtest/gtest.h"
#include "parameters.h"
#include "grids.h"
#include "moments.h"
#include "fields.h"
#include "geometry.h"
#include "linear.h"

int main(int argc, char* argv[]) {
  ::testing::InitGoogleTest(&argc, argv);
  MPI_Init(&argc, &argv);
  const int rc = RUN_ALL_TESTS();
  MPI_Finalize();
  return rc;
}

class TestLinear : public ::testing::Test {

protected:
  virtual void SetUp() {
    MPI_Comm mpcom = MPI_COMM_WORLD;
    MPI_Comm_rank(mpcom, &iproc);
    MPI_Comm_size(mpcom, &nprocs);

    int nGPUs = 0;
    cudaGetDeviceCount(&nGPUs);
    checkCuda(cudaSetDevice(iproc%nGPUs));
    cudaDeviceSynchronize();
    pars = new Parameters(iproc, nprocs, mpcom);
    std::string deck = std::filesystem::exists("inputs/cyc_nl.in") ? "inputs/cyc_nl" : "unit_tests/inputs/cyc_nl";
    pars->get_nml_vars(deck.data());

    grids = new Grids(pars);
    geo = new S_alpha_geo(pars, grids);
    linear = new Linear_GK(pars, grids, geo);
  }

  virtual void TearDown() {
    delete linear;
    delete geo;
    delete grids;
    delete pars;
  }

  Parameters* pars;
  Grids *grids;
  Geometry* geo;
  Linear* linear;
  int iproc, nprocs;
};


TEST_F(TestLinear, rhs) {
  MomentsG *G, *GRes;
  Fields* fields;
  G = new MomentsG(pars, grids, 0);
  GRes = new MomentsG(pars, grids, 0);
  fields = new Fields(pars, grids);

  // set initial conditions
  G->initialConditions();

  // set phi = n
  CP_ON_GPU(fields->phi, G->Gm(0), sizeof(cuComplex)*grids->NakyNakxNz);

  // evaluate linear term; Linear_GK::rhs needs a zero GRes on entry, as the time steppers give it
  int NLOOP = 100;
  float timer = 0;          cudaEvent_t start, stop;
  cudaEventCreate(&start);   cudaEventCreate(&stop);   cudaEventRecord(start,0);
  for(int i=0; i<NLOOP; i++) {
    GRes->set_zero();
    linear->rhs(G, fields, GRes, 0.1);
  }
  cudaEventRecord(stop,0);    cudaEventSynchronize(stop);    cudaEventElapsedTime(&timer,start,stop);
  printf("Avg time for linear rhs = %e s\n", timer/1000./NLOOP);

  delete G;
  delete GRes;
  delete fields;
}

