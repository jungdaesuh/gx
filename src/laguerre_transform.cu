#include "laguerre_transform.h"
#include "get_error.h"
#include "grid_sizes.h"

LaguerreTransform::LaguerreTransform(Grids* grids, int batch_size, cudaStream_t stream) :
  L(grids->Nl), J(grids->Nj), grids_(grids),
  toGrid(nullptr), toSpectral(nullptr), roots(nullptr),
  handle(nullptr), stream_(stream), handle_created_(false), batch_size_(batch_size)
{
  const int table_elements = grid_laguerre_table_elements(L, J);
  positive_grid_size(batch_size, "Laguerre batch size");
  const std::size_t table_bytes = grid_size_bytes(sizeof(float), table_elements, "Laguerre transform table");
  grid_size_bytes(sizeof(double), grid_size_product(J, J), "Laguerre Jacobi matrix");
  float * toGrid_h     = (float*) malloc(table_bytes);
  float * toSpectral_h = (float*) malloc(table_bytes);
  float * roots_h      = (float*) malloc(sizeof(float)*J);

  checkCuda(cudaMalloc((void**) &toGrid,     table_bytes));
  checkCuda(cudaMalloc((void**) &toSpectral, table_bytes));
  checkCuda(cudaMalloc((void**) &roots,      sizeof(float)*J));

  initTransforms(toGrid_h, toSpectral_h, roots_h);

  CP_TO_GPU (toGrid,     toGrid_h,     table_bytes);
  CP_TO_GPU (toSpectral, toSpectral_h, table_bytes);
  CP_TO_GPU (roots,      roots_h,      sizeof(float)*J);
  // Pageable host-to-device cudaMemcpy <= 64 KiB can return after host staging while the stream-0 DMA is still in
  // flight; drain stream 0 so callers reading the tables on a cudaStreamNonBlocking stream observe completed writes.
  checkCuda(cudaStreamSynchronize(0));

  free(toGrid_h);
  free(toSpectral_h);
  free(roots_h);
}

LaguerreTransform::~LaguerreTransform()
{
  if (toGrid)     cudaFree(toGrid);
  if (toSpectral) cudaFree(toSpectral);
  if (roots)      cudaFree(roots);
  if (handle_created_) cublasDestroy(handle);
}

void LaguerreTransform::ensure_handle()
{
  if (handle_created_) return;
  cublasStatus_t status = cublasCreate(&handle);
  if (status != CUBLAS_STATUS_SUCCESS) {
    fprintf(stderr, "ERROR in LaguerreTransform cublasCreate (%d: %s)\n", status, cublasGetStatusName(status));
    exit(EXIT_FAILURE);
  }
  status = cublasSetStream(handle, stream_);
  if (status != CUBLAS_STATUS_SUCCESS) {
    fprintf(stderr, "ERROR in LaguerreTransform cublasSetStream (%d: %s)\n", status, cublasGetStatusName(status));
    cublasDestroy(handle);
    handle = nullptr;
    exit(EXIT_FAILURE);
  }
  handle_created_ = true;
}

void LaguerreTransform::initTransforms(float* toGrid_h, float* toSpectral_h, float* roots_h)
{
  int i, j;
  gsl_matrix *Jacobi = gsl_matrix_alloc(J,J);
  gsl_matrix_set_zero (Jacobi);
  
  for (i = 0; i < J-1; i++) {
    gsl_matrix_set(Jacobi, i, i, 2.*i+1.);
    gsl_matrix_set(Jacobi, i, i+1, i+1.);
    gsl_matrix_set(Jacobi, i+1, i, i+1.);
  }
  gsl_matrix_set(Jacobi, J-1, J-1, 2.*J-1.);
    
  gsl_vector *eval = gsl_vector_alloc (J);
  gsl_matrix *evec = gsl_matrix_alloc (J, J);
  gsl_eigen_symmv_workspace *wrk = gsl_eigen_symmv_alloc (J);
  gsl_eigen_symmv (Jacobi, eval, evec, wrk);                 
  gsl_eigen_symmv_free (wrk);
  gsl_eigen_symmv_sort (eval, evec, GSL_EIGEN_SORT_ABS_ASC);

  // eval: eigenvalues of Jacobi matrix; roots of the (J)th Laguerre
  // evec: Laguerre cardinal polynomials; use these to get the weights 

  gsl_matrix *poly = gsl_matrix_alloc (J, J);               // pointer to defined type gsl_matrix
  gsl_matrix_set_zero (poly);
  for (i=0; i<J; i++) {      
    for (j=0; j<i+1; j++) {
      // i-th polynomial, j-th coefficient
      double tmp = gsl_sf_choose (i, j);      
      //      printf("tmp = %d\n",tmp);
      tmp *= gsl_pow_int(-1.0, j) / gsl_sf_fact(j) * gsl_pow_int(-1.0, i);
      //      printf("i, j, tmp = %d, %d, %e \n", i, j, tmp);
      gsl_matrix_set(poly, i, j, tmp);
    }
  }
  int ell;
  double x_i, wgt, Lmat;
  gsl_vector_view polyvec;

  float x_L = gsl_vector_get(eval, L-1);
  vmax = x_L;
  vmax_J = gsl_vector_get(eval, J-1);

  for (j=0; j<J; j++) {
    x_i = gsl_vector_get (eval, j); 
    roots_h[j] = (float) x_i; // Used in argument of J0
    //    printf("roots_h[%d] =  %f \n",j,roots_h[j]);
    wgt = pow (gsl_matrix_get (evec, 0, j), 2); // square first element of j_th eigenvector
    //    printf("wgt = %e \n",wgt);
    // evaluate the ell-th polynomial at x(j) = x_j and multiply by weight(j) as needed
    for (ell=0; ell<L; ell++) {
      polyvec = gsl_matrix_row (poly, ell);
      Lmat = gsl_poly_eval(polyvec.vector.data, ell+1, x_i);
      //printf("j, l, L(j,l) = %d, %d, %e \n",j,ell,(float) Lmat);
      toGrid_h[ell + L*j] = (float) Lmat;
      Lmat = Lmat * wgt;
      toSpectral_h[j + J*ell] = (float) Lmat;
    }	
  }
  gsl_matrix_free(Jacobi);
  gsl_matrix_free(poly);
  gsl_vector_free(eval);
  gsl_matrix_free(evec);
}

void LaguerreTransform::transformToGrid(float* G_in, float* g_res)
{
  ensure_handle();
  int m = grids_->NxNyNz;
  int n = J;
  int k = L;
  float alpha = 1.;
  int lda = grids_->NxNyNz;
  const long long strideA = grid_blas_stride(grids_->NxNyNz, L);
  int ldb = L;
  int strideB = 0;
  float beta = 0.;
  int ldc = grids_->NxNyNz;
  const long long strideC = grid_blas_stride(grids_->NxNyNz, J);
  //  printf("J = %d \n",J);
  cublasStatus_t status = cublasSgemmStridedBatched(handle, CUBLAS_OP_N, CUBLAS_OP_N,
     m, n, k, &alpha,
     G_in, lda, strideA,
     toGrid, ldb, strideB,
     &beta, g_res, ldc, strideC,
     batch_size_);
  if( status != CUBLAS_STATUS_SUCCESS )
    fprintf( stderr, "ERROR in transformToGrid in cublasSgemmStridedBatched (%d: %s)", status, cublasGetStatusName(status) );
}

void LaguerreTransform::transformToSpectral(float* g_in, float* G_res)
{
  ensure_handle();
  int m = grids_->NxNyNz;
  int n = L;
  int k = J;
  float alpha = 1.;
  int lda = grids_->NxNyNz;
  const long long strideA = grid_blas_stride(grids_->NxNyNz, J);
  int ldb = J;
  int strideB = 0;
  float beta = 0.;
  int ldc = grids_->NxNyNz;
  const long long strideC = grid_blas_stride(grids_->NxNyNz, L);

  // column-major order, according to the manuals. WTF?
  // So I should transpose everything? 

  // COLUMN MAJOR
  // G(l) = T(l, j) g(j)   (for every k)
  // G(k, l) = g(k, j) T(j, l)  <<<<<< Note that T is transposed...
  // G has leading dimension K and a new block starts K*L away 
  // g has leading dimension K and a new block starts K*J away 
  // T has leading dimension J and a stride of zero 

  // T has to be T[j + J*l] for this to hold together. 
  // ... and it does; the Python numpy flatten trick does that. 

  // C = A B ==> lda=K, strideA = K*J;  ldc=K, strideC=K*L; ldb=J and strideB=0
  // A has K rows so ::::::::: m = K   ////////////// yes
  // B has L columns so :::::: n = L-1   ////////////// yes
  // A has J columns so :::::: k = J-1   ////////////// yes

  // lda=K  ///////////////////////// yes
  // strideA=K*J    /////////////// yes
  // ldb=J          //////////////// yes
  // strideB=0 ////////////////////// yes
  // ldc=K  ///////////////////////// yes
  // strideC=K*L    //////////////  yes

  cublasStatus_t status = cublasSgemmStridedBatched(handle, CUBLAS_OP_N, CUBLAS_OP_N,
     m, n, k, &alpha,
     g_in, lda, strideA,
     toSpectral, ldb, strideB,
     &beta, G_res, ldc, strideC,
     batch_size_);
  if( status != CUBLAS_STATUS_SUCCESS )
    fprintf( stderr, "ERROR in transformToSpectral in cublasSgemmStridedBatched (%d: %s)", status, cublasGetStatusName(status) );
}



