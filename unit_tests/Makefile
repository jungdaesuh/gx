# Points to the root of Google Test, relative to where this file is.
# Remember to tweak this if you move this file.
GTEST_DIR = googletest/googletest
GX_DIR = ..
GX_LIB = ${GX_DIR}/libgx.a

#######################################
# Include system-dependent make variables
#######################################

ifndef GK_SYSTEM
	ifdef SYSTEM
$(warning SYSTEM environment variable is obsolete)
$(warning use GK_SYSTEM instead)
	GK_SYSTEM = $(SYSTEM)
	else
$(error GK_SYSTEM is not set)
	endif
endif
include $(GX_DIR)/Makefiles/Makefile.$(GK_SYSTEM)

SYS_CFLAGS := $(CFLAGS)
SYS_LDFLAGS := $(LDFLAGS)
HIP_CFLAGS = $(if $(findstring hipcc,$(NVCC)),$(SYS_CFLAGS),)
HIP_LINK_FLAGS = $(if $(findstring hipcc,$(NVCC)),$(SYS_LDFLAGS),)

############################
## Setup Compiler Flags
###########################

# Flags passed to nvcc compiler.
CFLAGS= ${CUDA_INC} ${MPI_INC} ${NETCDF_INC} ${GSL_INC}
LDFLAGS= $(CUDA_LIB) ${MPI_LIB} ${NETCDF_LIB} ${GSL_LIB} ${C_LIB}

# Flags passed to the preprocessor.
# Set Google Test's header directory as a system directory, such that
# the compiler doesn't generate warnings in Google Test headers.
GTEST_FLAGS += -isystem $(GTEST_DIR)/include

# All tests produced by this Makefile.  Remember to add new tests you
# created to the list.
UNIT_TESTS = test_main test_gpu_defs test_grids test_moments test_laguerre_transform test_grad_perp test_grad_parallel_linked test_nonlinear  test_linear test_solver # test_geometry test_trinity_interface test_grad_parallel_periodic test_grad_parallel_linked test_moments test_laguerre_transform test_grad_perp
# regression tests of the fix series; build each alone (make test_parameters_input), as some older UNIT_TESTS fail
UNIT_TESTS += test_dampends_linked test_exb_phase test_parameters_input test_nl_fused_supported
REGRESSION_TESTS = #test_cyclone_linear_beer
# host-only tests (own main, no GPU, no libgx.a); CI builds and runs them
CPU_TESTS = test_toml_input_gx test_toml_input_vmec test_rhs_linear_shape test_chain_fft_plans test_linked_chains \
            test_kxky_stride_shape \
            test_worst_error test_kperp_min test_restart_schedule test_restart_probe test_element_count \
            test_thread_index test_kernel_limits test_grid_sizes test_rk_stage_arith test_g_old_moments test_scratch_arena \
            test_compact_modes test_diagnostic_schedule test_guards_host
# GPU and contract tests built as binaries of their own (make test_jflr_window, make test_nccl_gate,
# make test_real_space_moments, make test_rhs_linear_bits, make test_jflr_walk_kernels, make test_m3_rk_scratch,
# make test_m3_rk_scratch_host, make test_m5_alloc_gates, make test_m5_alloc_gates_host, make test_m4_g_old,
# make test_fs62_field_factors,
# make test_m4_g_old_host, make test_b6_step_graph, make test_b6_step_graph_host, make test_b6_step_dt,
# make test_m2_scratch_arena, make test_m2_scratch_arena_host, make test_b2e_stage_end,
# make test_m6t_reductions, make test_m1_compact, make test_m1_compact_host,
# make test_fs51r_ky0, make test_fs61_forcing, make test_fs61_forcing_dt_host,
# make test_fs63_fixed_dt, make test_fs63_fixed_dt_host, make test_fs69_exb_tie, make test_stop_file,
# make test_fs59_g_old_ghost, make test_fs27_mpi_field_solve, make test_guards, make test_guards_leaks), never linked
# into unit_tests;
# test_guards_leaks wraps cudaMalloc, cudaFree, cudaStreamCreateWithFlags and cudaStreamDestroy at link time (CUDA only);
# test_nccl_gate and test_m4_g_old replace NCCL entry points; test_m5_alloc_gates replaces both the cuBLAS and the NCCL entry points;
# test_m3_rk_scratch_host, test_b6_step_graph_host and test_fs63_fixed_dt_host replace runtime entry points
# (test_b6_step_graph_host and test_fs63_fixed_dt_host: CUDA only);
# test_fs61_forcing_dt_host replaces runtime and NCCL entry points (CUDA only);
# and test_m5_alloc_gates_host, test_m4_g_old_host, test_m2_scratch_arena_host and test_m1_compact_host replace
# runtime/cuBLAS/cuFFT/NCCL entry points, to run on host; test_nlps_split, test_m2_scratch_arena, test_m1_compact
# and test_fs61_forcing run their split tests on two or four ranks with one GPU each (e.g. srun -n2 --gpus=2), while a
# single-process run executes their unsplit tests and skips the multi-rank split test; test_stop_file (CPU, MPI) runs on
# 1, 2 and 4 ranks, test_fs59_g_old_ghost on exactly 2 ranks and test_fs27_mpi_field_solve on 2 and on 4 ranks, one GPU
# each
STANDALONE_TESTS = test_nccl_gate test_jflr_window test_real_space_moments test_chain_grid_tail test_rhs_linear_bits \
                   test_moments_mpi test_beer_decomposition test_slab_hermite_ghosts test_nlps_split \
                   test_jflr_walk_kernels test_m3_rk_scratch test_m3_rk_scratch_host test_m5_alloc_gates \
                   test_fs62_field_factors \
                   test_m5_alloc_gates_host test_m4_g_old test_m4_g_old_host test_b6_step_graph test_b6_step_graph_host \
                   test_b6_step_dt test_m2_scratch_arena test_m2_scratch_arena_host test_b2e_stage_end \
                   test_m6t_reductions test_m1_compact test_m1_compact_host \
                   test_fs51r_ky0 test_fs61_forcing test_fs61_forcing_dt_host \
                   test_fs63_fixed_dt test_fs63_fixed_dt_host test_fs69_exb_tie \
                   test_stop_file test_fs59_g_old_ghost test_fs27_mpi_field_solve test_guards test_guards_leaks \
                   test_bgrad_option test_mgpu_opt test_mgpu_opt_host
SHARED_RT_FLAG = $(if $(findstring hipcc,$(NVCC)),,-cudart shared)
WRAP_RAND_FLAG = $(if $(findstring hipcc,$(NVCC)),,-Xlinker --wrap=rand)
TESTS = $(UNIT_TESTS) $(REGRESSION_TESTS) $(CPU_TESTS) $(STANDALONE_TESTS)
STANDALONE_TESTS += test_mem_opt test_mem_opt_host

# All Google Test headers.  Usually you shouldn't change this
# definition.
GTEST_HEADERS = $(GTEST_DIR)/include/gtest/*.h \
                $(GTEST_DIR)/include/gtest/internal/*.h

GX_HEADERS = $(wildcard $(GX_DIR)/include/*.h $(GX_DIR)/include/*.cuh)

CPU_TESTS += test_eigensolver_host
STANDALONE_TESTS += test_eigensolver

VPATH=.:src

# House-keeping build targets.

all : unit_tests

clean :
	rm -f test_* obj/*.a obj/*.o

# Builds gtest.a and gtest_main.a.

# Usually you shouldn't tweak such internal variables, indicated by a
# trailing _.
GTEST_SRCS_ = $(GTEST_DIR)/src/*.cc $(GTEST_DIR)/src/*.h $(GTEST_HEADERS)

# For simplicity and to avoid depending on Google Test's
# implementation details, the dependencies specified below are
# conservative and not optimized.  This is fine as Google Test
# compiles fast and for ordinary users its source rarely changes.
obj/gtest-all.o : $(GTEST_SRCS_)
	$(CXX) $(GTEST_FLAGS) -I$(GTEST_DIR) $(CXXFLAGS) -c \
	            $(GTEST_DIR)/src/gtest-all.cc -o $@

obj/gtest_main.o : $(GTEST_SRCS_)
	$(CXX) $(GTEST_FLAGS) -I$(GTEST_DIR) $(CXXFLAGS) -c \
	            $(GTEST_DIR)/src/gtest_main.cc -o $@

obj/gtest.a : obj/gtest-all.o
	$(AR) $(ARFLAGS) $@ $^

obj/gtest_main.a : obj/gtest-all.o obj/gtest_main.o
	$(AR) $(ARFLAGS) $@ $^

$(GX_LIB): $(GX_DIR)/src/*.cu $(GX_HEADERS) $(GX_DIR)/geometry_modules/vmec/src/*.cpp $(GX_DIR)/geometry_modules/vmec/include/*.h
	cd $(GX_DIR) && $(MAKE) libgx.a

# Build tests
obj/test_%.o: test_%.cu $(GX_HEADERS)
	$(NVCC) -c -o $@ $< -I $(GX_DIR)/include $(CFLAGS) $(NVCCFLAGS) $(GTEST_FLAGS)

obj/device_test.o: device_test.cu
	$(NVCC) -c -o $@ $< $(CFLAGS) $(NVCCFLAGS) -I $(GX_DIR)/include $(GTEST_FLAGS)

# GPU test of B3's dissipation tail against the base's passes, bitwise (own main, no googletest)
# (compiled and linked in two steps: hipcc's "-x hip" before the .cu would also make clang read libgx.a as HIP source)
obj/test_chain_grid_tail.o: src/test_chain_grid_tail.cu $(GX_HEADERS)
	$(NVCC) -c -o $@ $< $(CFLAGS) $(NVCCFLAGS) -I $(GX_DIR)/include -I $(GX_DIR)/geometry_modules/vmec/include
test_chain_grid_tail: obj/test_chain_grid_tail.o $(GX_LIB)
	$(NVCC) -o $@ $^ $(CFLAGS) $(NVCCFLAGS) $(LDFLAGS)

# B5: test_rhs_linear_bits also links its reference kernel, 8d3f196b's rhs_linear compiled under its own name with
# GX's device flags (rhs_linear_reference_8d3f196b.cu)
obj/rhs_linear_reference_8d3f196b.o: rhs_linear_reference_8d3f196b.cu rhs_linear_reference_8d3f196b.h
	$(NVCC) -c -o $@ $< $(CFLAGS) $(NVCCFLAGS) -I $(GX_DIR)/include

test_rhs_linear_bits: obj/test_rhs_linear_bits.o obj/rhs_linear_reference_8d3f196b.o obj/gtest_main.a $(GX_LIB) obj/device_test.o
	$(NVCC) -o $@ $^ $(CFLAGS) $(NVCCFLAGS) $(LDFLAGS)

# MPI setup driver with its own main; run supported and rejected Beer 4+2 decompositions separately.
test_beer_decomposition: obj/test_beer_decomposition.o $(GX_LIB)
	$(NVCC) -o $@ $^ $(CFLAGS) $(NVCCFLAGS) $(LDFLAGS)

test_%: obj/test_%.o obj/gtest_main.a $(GX_LIB) obj/device_test.o
	$(NVCC) -o $@ $^ $(CFLAGS) $(NVCCFLAGS) $(LDFLAGS) 

unit_tests: $(addprefix obj/, $(UNIT_TESTS:=.o)) obj/gtest_main.a $(GX_LIB) obj/device_test.o
	$(NVCC) -o $@ $^ $(CFLAGS) $(NVCCFLAGS) $(LDFLAGS) 

regression_tests: $(addprefix obj/, $(REGRESSION_TESTS:=.o)) obj/gtest_main.a $(GX_LIB) obj/device_test.o
	$(NVCC) -o $@ $^ $(CFLAGS) $(NVCCFLAGS) $(LDFLAGS) 

test_each: $(TESTS)

run_tests: unit_tests
	./unit_tests;

# CPU test of the typed TOML reads (geometry_modules/vmec/include/toml_input.h), built against both bundled toml11
# copies with the include order of each user: GX (its include/ first, toml11 3.8.1) and the VMEC module (3.6.0)
TOML_TEST_FLAGS = -std=c++17 -O2 -Wall -Wextra -Wno-unused-local-typedefs
test_toml_input_gx: src/test_toml_input.cpp $(GX_DIR)/geometry_modules/vmec/include/toml_input.h
	$(CXX) $(TOML_TEST_FLAGS) -I $(GX_DIR)/include -I $(GX_DIR)/geometry_modules/vmec/include -o $@ $<

test_toml_input_vmec: src/test_toml_input.cpp $(GX_DIR)/geometry_modules/vmec/include/toml_input.h
	$(CXX) $(TOML_TEST_FLAGS) -I $(GX_DIR)/geometry_modules/vmec/include -o $@ $<

# CPU test of the vmec_c module's cut-crossing search, linked against the module objects of the top-level build
VMEC_GEO = $(GX_DIR)/geometry_modules/vmec/convert_VMEC_to_GX
VMEC_GEO_OBJS = $(addprefix $(GX_DIR)/obj/geo/, solver.o vmec_variables.o geometric_coefficients.o)
$(VMEC_GEO): $(GX_DIR)/geometry_modules/vmec/src/*.cpp $(GX_DIR)/geometry_modules/vmec/include/*.h
	cd $(GX_DIR) && $(MAKE) geometry_modules/vmec/convert_VMEC_to_GX

test_cut_crossings: src/test_cut_crossings.cpp $(VMEC_GEO)
	$(CXX) $(TOML_TEST_FLAGS) $(CFLAGS) -I $(GX_DIR)/geometry_modules/vmec/include -o $@ $< $(VMEC_GEO_OBJS) \
	  $(MPI_LIB) $(NETCDF_LIB) $(GSL_LIB) $(C_LIB)

# CPU test of rhs_linear's launch-shape chooser (include/rhs_linear_shape.h): device limits are arguments, no GPU
test_rhs_linear_shape: src/test_rhs_linear_shape.cpp $(GX_DIR)/include/rhs_linear_shape.h
	$(CXX) -std=c++17 -O2 -Wall -Wextra -I $(GX_DIR)/include -o $@ $<

# CPU test of the map from the linked/NTFT chain transforms onto cuFFT plans (include/chain_fft_plans.h), no GPU
test_chain_fft_plans: src/test_chain_fft_plans.cpp $(GX_DIR)/include/chain_fft_plans.h $(GX_DIR)/include/element_count.h
	$(CXX) -std=c++17 -O2 -Wall -Wextra -I $(GX_DIR)/include -o $@ $<

# CPU test of the linked chain layout (include/linked_chains.h): the chain producers' scatter index against linkedCopy's
# gather, on the production chain construction, no GPU
test_linked_chains: src/test_linked_chains.cpp $(GX_DIR)/include/linked_chains.h $(GX_DIR)/include/chain_fft_plans.h \
                    $(GX_DIR)/include/compact_modes.h $(GX_DIR)/include/kperp_min.h $(GX_DIR)/include/element_count.h
	$(CXX) -std=c++17 -O2 -Wall -Wextra -I $(GX_DIR)/include -o $@ $<

# CPU test of the launch-shape chooser of streaming_rhs and the linked copy-back/damping kernels
# (include/kxky_stride_shape.h), no GPU
test_kxky_stride_shape: src/test_kxky_stride_shape.cpp $(GX_DIR)/include/kxky_stride_shape.h
	$(CXX) -std=c++17 -O2 -Wall -Wextra -I $(GX_DIR)/include -o $@ $<

# CPU test of keep_worst (src/worst_error.h), the NaN-keeping worst-error reduction of the GPU tests' oracles
test_worst_error: src/test_worst_error.cpp src/worst_error.h
	$(CXX) -std=c++17 -O2 -Wall -Wextra -o $@ $<

# CPU test of evolved_kperp_min (include/kperp_min.h), the kperp_min of the linear dt bound (FS-43); with
# AddressSanitizer and UBSan, not recovering, so that a read past the wavenumber arrays or undefined behaviour fails
test_kperp_min: src/test_kperp_min.cpp $(GX_DIR)/include/kperp_min.h
	$(CXX) -std=c++17 -O1 -g -Wall -Wextra -fsanitize=address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer -I $(GX_DIR)/include -o $@ $<

# CPU test of checkpoint_after_step and final_checkpoint_due (include/restart_schedule.h), run_gx's checkpoint schedule
# (FS-44); AddressSanitizer and UBSan, not recovering
test_restart_schedule: src/test_restart_schedule.cpp $(GX_DIR)/include/restart_schedule.h
	$(CXX) -std=c++17 -O1 -g -Wall -Wextra -fsanitize=address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer -I $(GX_DIR)/include -o $@ $<

# CPU test of the time-trace diagnostics' write and previous-state schedule (include/diagnostic_schedule.h, FS-30),
# replaying run_gx's loop with fixed and adaptive dt; AddressSanitizer and UBSan, not recovering
test_diagnostic_schedule: src/test_diagnostic_schedule.cpp $(GX_DIR)/include/diagnostic_schedule.h \
                          $(GX_DIR)/include/restart_schedule.h
	$(CXX) -std=c++17 -O1 -g -Wall -Wextra -fsanitize=address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer -I $(GX_DIR)/include -o $@ $<

# CPU test of the stop-file decision (include/stop_file.h, E15) on 1, 2 and 4 MPI ranks (mpirun -n N); no sanitizer:
# AddressSanitizer aborts inside Open MPI's start-up
test_stop_file: src/test_stop_file.cpp $(GX_DIR)/include/stop_file.h
	$(CXX) -std=c++17 -O2 -Wall -Wextra $(MPI_INC) -I $(GX_DIR)/include -o $@ $< $(MPI_LIB)

# CPU test of the restart-file probe's rules (include/restart_probe.h), Diagnostics::restart_check_writable (FS-44),
# including create and rename(2) on a scratch directory; AddressSanitizer and UBSan, not recovering
test_restart_probe: src/test_restart_probe.cpp $(GX_DIR)/include/restart_probe.h
	$(CXX) -std=c++17 -O1 -g -Wall -Wextra -fsanitize=address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer -I $(GX_DIR)/include -o $@ $<

# CPU test of element_count and blocks_covering (include/element_count.h), the 64-bit element counts and launch sizes
# of the nonlinear term (FS-45)
test_element_count: src/test_element_count.cpp $(GX_DIR)/include/element_count.h
	$(CXX) -std=c++17 -O2 -Wall -Wextra -I $(GX_DIR)/include -o $@ $<

# CPU test of flat_index, grid_stride and the grid-stride loop ranges (include/thread_index.h), the kernels' 32-bit
# thread-index arithmetic
test_thread_index: src/test_thread_index.cpp $(GX_DIR)/include/thread_index.h
	$(CXX) -std=c++17 -O2 -Wall -Wextra -I $(GX_DIR)/include -o $@ $<

# CPU test of the setup checks of the kernels' launch grids and int indices (include/kernel_limits.h; FS-45, FS-46)
test_kernel_limits: src/test_kernel_limits.cpp $(GX_DIR)/include/kernel_limits.h $(GX_DIR)/include/kperp_min.h \
                    $(GX_DIR)/include/compact_modes.h $(GX_DIR)/include/element_count.h $(GX_DIR)/include/grid_sizes.h
	$(CXX) -std=c++17 -O2 -Wall -Wextra -I $(GX_DIR)/include -o $@ $<

# CPU setup-size regression: Parameters-derived dimensions, Grids products and allocation bytes.
test_grid_sizes: src/test_grid_sizes.cpp $(GX_DIR)/include/grid_sizes.h $(GX_DIR)/include/kernel_limits.h \
                 $(GX_DIR)/include/kperp_min.h $(GX_DIR)/include/element_count.h
	$(CXX) -std=c++17 -O2 -Wall -Wextra -I $(GX_DIR)/include -o $@ $<

# CPU test of the diagnostics' Hermite planes and flux refusal (include/hermite_planes_m0.h; FS-55, FS-56) and of
# GradParallelLinked's class dimensions with their chain-word refusal (linked_chains::class_dims; FS-69-b)
test_guards_host: src/test_guards_host.cpp src/guards_fs69b_grid.h $(GX_DIR)/include/hermite_planes_m0.h \
                  $(GX_DIR)/include/linked_chains.h $(GX_DIR)/include/kernel_limits.h \
                  $(GX_DIR)/include/chain_fft_plans.h $(GX_DIR)/include/kperp_min.h
	$(CXX) -std=c++17 -O2 -Wall -Wextra -I $(GX_DIR)/include -o $@ $<

# CPU test of the time steppers' fused stage recipes (include/rk_stage_arith.h) against the base's add_scaled sequences,
# bit for bit (B2). -ffp-contract=off: the host path must not contract the multiplies it emulates.
test_rk_stage_arith: src/test_rk_stage_arith.cpp $(GX_DIR)/include/rk_stage_arith.h
	$(CXX) -std=c++17 -O2 -ffp-contract=off -Wall -Wextra -I $(GX_DIR)/include -o $@ $<

# Host-only ASan+UBSan test of Krylov-Schur / complex Schur algebra and the exact 3x3 electrostatic slab benchmark
test_eigensolver_host: src/test_eigensolver_host.cpp $(GX_DIR)/include/eigensolver_core.h
	$(CXX) -std=c++17 -O1 -g -Wall -Wextra -fsanitize=address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer -I $(GX_DIR)/include -o $@ $<

# Standalone GPU test for LinearEigensolver (3x3 uniform ES slab batched per ky + linear s-alpha ITG vs RK4)
obj/test_eigensolver.o: src/test_eigensolver.cu $(GX_HEADERS)
	$(NVCC) -c -o $@ $< -I $(GX_DIR)/include $(HIP_CFLAGS) $(CFLAGS) $(NVCCFLAGS) $(GTEST_FLAGS)
test_eigensolver: obj/test_eigensolver.o obj/gtest.a $(GX_LIB)
	$(NVCC) $(HIP_LINK_FLAGS) -o $@ $^ $(HIP_CFLAGS) $(CFLAGS) $(NVCCFLAGS) $(LDFLAGS)

# Host-runnable M3 scratch-sharing contract test (links shared cudart on CUDA and preserves --hip-link/-fgpu-rdc on HIP
# so runtime entry points are interposed and the real production RungeKutta3/RungeKutta4/MomentsG constructors and
# destructors run without a GPU)
obj/test_m3_rk_scratch_host.o: src/test_m3_rk_scratch_host.cu $(GX_HEADERS)
	$(NVCC) $(SHARED_RT_FLAG) -c -o $@ $< -I $(GX_DIR)/include $(HIP_CFLAGS) $(CFLAGS) $(NVCCFLAGS) $(GTEST_FLAGS)
test_m3_rk_scratch_host: obj/test_m3_rk_scratch_host.o obj/gtest.a $(GX_LIB)
	$(NVCC) $(SHARED_RT_FLAG) $(HIP_LINK_FLAGS) -o $@ $^ $(HIP_CFLAGS) $(CFLAGS) $(NVCCFLAGS) $(LDFLAGS)

# CPU test of GOldMoments Hermite-plane selection and 64-bit byte sizing (include/g_old_moments.h, M4 / U7-05);
# AddressSanitizer and UBSan, not recovering
test_g_old_moments: src/test_g_old_moments.cpp $(GX_DIR)/include/g_old_moments.h $(GX_DIR)/include/compact_modes.h \
                    $(GX_DIR)/include/element_count.h $(GX_DIR)/include/kperp_min.h
	$(CXX) -std=c++17 -O1 -g -Wall -Wextra -fsanitize=address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer -I $(GX_DIR)/include -o $@ $<

# Host-runnable M5 allocation, deallocation, stream-sync, and lazy-cuBLAS contract test (links shared cudart on CUDA,
# preserves --hip-link/-fgpu-rdc on HIP, and omits static libcufft_static / libhipfft so runtime/cuBLAS/cuFFT/NCCL
# entry points are interposed and the real production constructors and destructors run without a GPU)
obj/test_m5_alloc_gates_host.o: src/test_m5_alloc_gates_host.cu $(GX_HEADERS)
	$(NVCC) $(SHARED_RT_FLAG) -c -o $@ $< -I $(GX_DIR)/include $(HIP_CFLAGS) $(CFLAGS) $(NVCCFLAGS) $(GTEST_FLAGS)
test_m5_alloc_gates_host: obj/test_m5_alloc_gates_host.o obj/gtest.a $(GX_LIB)
	$(NVCC) $(SHARED_RT_FLAG) $(HIP_LINK_FLAGS) -o $@ $^ $(HIP_CFLAGS) $(CFLAGS) $(NVCCFLAGS) $(filter-out -lhipfft,$(filter-out -lcufft_static,$(LDFLAGS)))

# Host-runnable M4 GOldMoments allocation, D2D snapshot, Hermite-split, and kernel-dispatch contract test (no GPU)
obj/test_m4_g_old_host.o: src/test_m4_g_old_host.cu $(GX_HEADERS)
	$(NVCC) $(SHARED_RT_FLAG) -c -o $@ $< -I $(GX_DIR)/include $(HIP_CFLAGS) $(CFLAGS) $(NVCCFLAGS) $(GTEST_FLAGS)
test_m4_g_old_host: obj/test_m4_g_old_host.o obj/gtest.a $(GX_LIB)
	$(NVCC) $(SHARED_RT_FLAG) $(HIP_LINK_FLAGS) -o $@ $^ $(HIP_CFLAGS) $(CFLAGS) $(NVCCFLAGS) $(filter-out -lhipfft,$(filter-out -lcufft_static,$(LDFLAGS)))

# Host-runnable B6 contract test: RungeKutta4's and RungeKutta3's choice between the captured and the uncaptured step
# (with a nonlinear term when dt is fixed: part 2a) and the re-capture on a changed dt, state array or field array
# (links shared cudart so the runtime and graph entry points are interposed; no GPU)
obj/test_b6_step_graph_host.o: src/test_b6_step_graph_host.cu $(GX_HEADERS)
	$(NVCC) $(SHARED_RT_FLAG) -c -o $@ $< -I $(GX_DIR)/include $(HIP_CFLAGS) $(CFLAGS) $(NVCCFLAGS) $(GTEST_FLAGS)
test_b6_step_graph_host: obj/test_b6_step_graph_host.o obj/gtest.a $(GX_LIB)
	$(NVCC) $(SHARED_RT_FLAG) $(HIP_LINK_FLAGS) -o $@ $^ $(HIP_CFLAGS) $(CFLAGS) $(NVCCFLAGS) $(LDFLAGS)

# Standalone GPU test for B6: StepGraph on device kernels, the captured linear RK4 step and the captured fixed-dt
# RK3/RK4 step with Nonlinear_GK against the uncaptured ones bit for bit, the capability queries (one GPU)
obj/test_b6_step_graph.o: src/test_b6_step_graph.cu $(GX_HEADERS)
	$(NVCC) -c -o $@ $< -I $(GX_DIR)/include $(HIP_CFLAGS) $(CFLAGS) $(NVCCFLAGS) $(GTEST_FLAGS)
test_b6_step_graph: obj/test_b6_step_graph.o obj/gtest.a $(GX_LIB)
	$(NVCC) $(HIP_LINK_FLAGS) -o $@ $^ $(HIP_CFLAGS) $(CFLAGS) $(NVCCFLAGS) $(LDFLAGS)

# Standalone test for B6 part 2b: the adaptive dt's shared formulas against the base's expressions (host, B6StepDtHost:
# runs without a GPU), their device evaluation and StepDt (step_dt_kernel) against the host bit for bit, and each graph
# replay's read-back dt (one GPU)
obj/test_b6_step_dt.o: src/test_b6_step_dt.cu $(GX_HEADERS)
	$(NVCC) -c -o $@ $< -I $(GX_DIR)/include $(HIP_CFLAGS) $(CFLAGS) $(NVCCFLAGS) $(GTEST_FLAGS)
test_b6_step_dt: obj/test_b6_step_dt.o obj/gtest.a $(GX_LIB)
	$(NVCC) $(HIP_LINK_FLAGS) -o $@ $^ $(HIP_CFLAGS) $(CFLAGS) $(NVCCFLAGS) $(LDFLAGS)

# Standalone GPU test for B2e: RK3's stage end in FusedNL's store after the linear term, stage by stage and over whole
# RungeKutta3 steps, against the base order bit for bit (one GPU)
obj/test_b2e_stage_end.o: src/test_b2e_stage_end.cu $(GX_HEADERS)
	$(NVCC) -c -o $@ $< -I $(GX_DIR)/include $(HIP_CFLAGS) $(CFLAGS) $(NVCCFLAGS) $(GTEST_FLAGS)
test_b2e_stage_end: obj/test_b2e_stage_end.o obj/gtest.a $(GX_LIB)
	$(NVCC) $(HIP_LINK_FLAGS) -o $@ $^ $(HIP_CFLAGS) $(CFLAGS) $(NVCCFLAGS) $(LDFLAGS)

# Standalone GPU test for FS-62: under ExB flow shear the field-solve factors follow kperp2 (Solver_GK against a fresh
# Solver_GK bit for bit after every shear call and stepper step, against the derivation at the current kperp2) (one GPU)
obj/test_fs62_field_factors.o: src/test_fs62_field_factors.cu $(GX_HEADERS)
	$(NVCC) -c -o $@ $< -I $(GX_DIR)/include $(HIP_CFLAGS) $(CFLAGS) $(NVCCFLAGS) $(GTEST_FLAGS)
test_fs62_field_factors: obj/test_fs62_field_factors.o obj/gtest.a $(GX_LIB)
	$(NVCC) $(HIP_LINK_FLAGS) -o $@ $^ $(HIP_CFLAGS) $(CFLAGS) $(NVCCFLAGS) $(LDFLAGS)

# Standalone GPU 0-ULP oracle test for M4 (preserves HIP flags when built under hipcc)
obj/test_m4_g_old.o: src/test_m4_g_old.cu $(GX_HEADERS)
	$(NVCC) -c -o $@ $< -I $(GX_DIR)/include $(HIP_CFLAGS) $(CFLAGS) $(NVCCFLAGS) $(GTEST_FLAGS)
test_m4_g_old: obj/test_m4_g_old.o obj/gtest.a $(GX_LIB)
	$(NVCC) $(HIP_LINK_FLAGS) -o $@ $^ $(HIP_CFLAGS) $(CFLAGS) $(NVCCFLAGS) $(LDFLAGS)

# CPU test of ScratchArena 256-byte alignment, overflow/bounds integrity guards, quiet-NaN poison byte, and phase slice
# layout (include/scratch_arena.h, M2 / U7-03); AddressSanitizer and UBSan, not recovering
test_scratch_arena: src/test_scratch_arena.cpp $(GX_DIR)/include/scratch_arena.h $(GX_DIR)/include/compact_modes.h \
                    $(GX_DIR)/include/element_count.h $(GX_DIR)/include/linked_chains.h \
                    $(GX_DIR)/include/chain_fft_plans.h $(GX_DIR)/include/kperp_min.h
	$(CXX) -std=c++17 -O1 -g -Wall -Wextra -fsanitize=address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer -I $(GX_DIR)/include -o $@ $<

# Host-runnable M2 ScratchArena two-pass sizing/slicing, masked-mode zeroing, pinned-host exclusion, and teardown test (no GPU)
obj/test_m2_scratch_arena_host.o: src/test_m2_scratch_arena_host.cu $(GX_HEADERS)
	$(NVCC) $(SHARED_RT_FLAG) -c -o $@ $< -I $(GX_DIR)/include $(HIP_CFLAGS) $(CFLAGS) $(NVCCFLAGS) $(GTEST_FLAGS)
test_m2_scratch_arena_host: obj/test_m2_scratch_arena_host.o obj/gtest.a $(GX_LIB)
	$(NVCC) $(SHARED_RT_FLAG) $(HIP_LINK_FLAGS) -o $@ $^ $(HIP_CFLAGS) $(CFLAGS) $(NVCCFLAGS) $(filter-out -lhipfft,$(filter-out -lcufft_static,$(LDFLAGS)))

# Standalone GPU 0-ULP + 0xff NaN-poison oracle test for M2 (preserves HIP flags when built under hipcc)
obj/test_m2_scratch_arena.o: src/test_m2_scratch_arena.cu $(GX_HEADERS)
	$(NVCC) -c -o $@ $< -I $(GX_DIR)/include $(HIP_CFLAGS) $(CFLAGS) $(NVCCFLAGS) $(GTEST_FLAGS)
test_m2_scratch_arena: obj/test_m2_scratch_arena.o obj/gtest.a $(GX_LIB)
	$(NVCC) $(HIP_LINK_FLAGS) -o $@ $^ $(HIP_CFLAGS) $(CFLAGS) $(NVCCFLAGS) $(LDFLAGS)

# Standalone GPU test for M6-T: Reduction<T>'s fixed-order tree on every caller's mode list against the host's
# canonical tree (bitwise) and an fp64 sum, Max with NaN, signed zeros and infinities (one GPU). The M6-T lane also
# builds it with -DGX_M6T_CUTENSOR_ORACLE and -lcutensor (the base's cuTENSOR path inside the test); this Makefile
# never does.
obj/test_m6t_reductions.o: src/test_m6t_reductions.cu $(GX_HEADERS)
	$(NVCC) -c -o $@ $< -I $(GX_DIR)/include $(HIP_CFLAGS) $(CFLAGS) $(NVCCFLAGS) $(GTEST_FLAGS)
test_m6t_reductions: obj/test_m6t_reductions.o obj/gtest.a $(GX_LIB)
	$(NVCC) $(HIP_LINK_FLAGS) -o $@ $^ $(HIP_CFLAGS) $(CFLAGS) $(NVCCFLAGS) $(LDFLAGS)

# CPU test of compact Nakx x Naky spectral mode bijections, restart/spectra index parity, 64-bit slab counts, and
# compact chain/limit invariants (include/compact_modes.h, M1 / ALG-SPACE-06 + B7); AddressSanitizer and UBSan
test_compact_modes: src/test_compact_modes.cpp $(GX_DIR)/include/compact_modes.h $(GX_DIR)/include/kperp_min.h \
                    $(GX_DIR)/include/linked_chains.h $(GX_DIR)/include/chain_fft_plans.h \
                    $(GX_DIR)/include/kernel_limits.h $(GX_DIR)/include/element_count.h
	$(CXX) -std=c++17 -O1 -g -Wall -Wextra -fsanitize=address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer -I $(GX_DIR)/include -o $@ $<

# Host-runnable M1 compact Nakx x Naky allocation, restart_write/restart_read, initialConditions, init_random_gaussian,
# Reductions, and GradPerp pad/pack launch contract test (no GPU)
obj/test_m1_compact_host.o: src/test_m1_compact_host.cu $(GX_HEADERS)
	$(NVCC) $(SHARED_RT_FLAG) -c -o $@ $< -I $(GX_DIR)/include $(HIP_CFLAGS) $(CFLAGS) $(NVCCFLAGS) $(GTEST_FLAGS)
test_m1_compact_host: obj/test_m1_compact_host.o obj/gtest.a $(GX_LIB)
	$(NVCC) $(SHARED_RT_FLAG) $(HIP_LINK_FLAGS) -o $@ $^ $(HIP_CFLAGS) $(CFLAGS) $(NVCCFLAGS) $(filter-out -lhipfft,$(filter-out -lcufft_static,$(LDFLAGS)))

# Standalone GPU 0-ULP + multi-rank MPI/NCCL compact spectral storage oracle test for M1 (preserves HIP flags under hipcc)
obj/test_m1_compact.o: src/test_m1_compact.cu $(GX_HEADERS)
	$(NVCC) -c -o $@ $< -I $(GX_DIR)/include $(HIP_CFLAGS) $(CFLAGS) $(NVCCFLAGS) $(GTEST_FLAGS)
test_m1_compact: obj/test_m1_compact.o obj/gtest.a $(GX_LIB)
	$(NVCC) $(HIP_LINK_FLAGS) -o $@ $^ $(HIP_CFLAGS) $(CFLAGS) $(NVCCFLAGS) $(LDFLAGS)

# Standalone GPU test for FS-51R: zonal z-Nyquist streaming, GradPerp's Hermitian ky = 0 C2R input (one GPU)
obj/test_fs51r_ky0.o: src/test_fs51r_ky0.cu $(GX_HEADERS)
	$(NVCC) -c -o $@ $< -I $(GX_DIR)/include $(HIP_CFLAGS) $(CFLAGS) $(NVCCFLAGS) $(GTEST_FLAGS)
test_fs51r_ky0: obj/test_fs51r_ky0.o obj/gtest.a $(GX_LIB)
	$(NVCC) $(HIP_LINK_FLAGS) -o $@ $^ $(HIP_CFLAGS) $(CFLAGS) $(NVCCFLAGS) $(LDFLAGS)

# Host-runnable FS-61 forcing step-dt SSOT, log(0) redraw (--wrap=rand), Hermite-split ownership, and setup refusal test (no GPU)
obj/test_fs61_forcing_dt_host.o: src/test_fs61_forcing_dt_host.cu $(GX_HEADERS)
	$(NVCC) $(SHARED_RT_FLAG) -c -o $@ $< -I $(GX_DIR)/include $(HIP_CFLAGS) $(CFLAGS) $(NVCCFLAGS) $(GTEST_FLAGS)
test_fs61_forcing_dt_host: obj/test_fs61_forcing_dt_host.o obj/gtest.a $(GX_LIB)
	$(NVCC) $(SHARED_RT_FLAG) $(WRAP_RAND_FLAG) $(HIP_LINK_FLAGS) -o $@ $^ $(HIP_CFLAGS) $(CFLAGS) $(NVCCFLAGS) $(LDFLAGS)

# Standalone GPU + MPI 0-ULP oracle test for FS-61 (adaptive step-dt independence of pars->dt and np2 vs np1 Hermite split)
obj/test_fs61_forcing.o: src/test_fs61_forcing.cu $(GX_HEADERS)
	$(NVCC) -c -o $@ $< -I $(GX_DIR)/include $(HIP_CFLAGS) $(CFLAGS) $(NVCCFLAGS) $(GTEST_FLAGS)
test_fs61_forcing: obj/test_fs61_forcing.o obj/gtest.a $(GX_LIB)
	$(NVCC) $(HIP_LINK_FLAGS) -o $@ $^ $(HIP_CFLAGS) $(CFLAGS) $(NVCCFLAGS) $(LDFLAGS)

# Host-runnable FS-63 fixed_dt contract test for SSPx2 and Ketcheson10 (no GPU)
obj/test_fs63_fixed_dt_host.o: src/test_fs63_fixed_dt_host.cu $(GX_HEADERS)
	$(NVCC) $(SHARED_RT_FLAG) -c -o $@ $< -I $(GX_DIR)/include $(HIP_CFLAGS) $(CFLAGS) $(NVCCFLAGS) $(GTEST_FLAGS)
test_fs63_fixed_dt_host: obj/test_fs63_fixed_dt_host.o obj/gtest.a $(GX_LIB)
	$(NVCC) $(SHARED_RT_FLAG) $(HIP_LINK_FLAGS) -o $@ $^ $(HIP_CFLAGS) $(CFLAGS) $(NVCCFLAGS) $(LDFLAGS)

# Standalone GPU trajectory test for FS-63 (SSPx2 and Ketcheson10 fixed_dt = true vs adaptive)
obj/test_fs63_fixed_dt.o: src/test_fs63_fixed_dt.cu $(GX_HEADERS)
	$(NVCC) -c -o $@ $< -I $(GX_DIR)/include $(HIP_CFLAGS) $(CFLAGS) $(NVCCFLAGS) $(GTEST_FLAGS)
test_fs63_fixed_dt: obj/test_fs63_fixed_dt.o obj/gtest.a $(GX_LIB)
	$(NVCC) $(HIP_LINK_FLAGS) -o $@ $^ $(HIP_CFLAGS) $(CFLAGS) $(NVCCFLAGS) $(LDFLAGS)

# Standalone GPU tests of the GUARDS package (FS-55/56 summand reads, FS-57 no_fields, FS-72 fphi = 0, FS-32 uuid_print,
# FS-28 the callback fallback on every rank: run that one on two ranks with one GPU each; FS-69-b the chain-word
# refusal through GradParallelLinked's setup, which ends the process)
obj/test_guards.o: src/test_guards.cu src/guards_fs69b_grid.h $(GX_HEADERS)
	$(NVCC) -c -o $@ $< -I $(GX_DIR)/include $(HIP_CFLAGS) $(CFLAGS) $(NVCCFLAGS) $(GTEST_FLAGS)
test_guards: obj/test_guards.o obj/gtest.a $(GX_LIB)
	$(NVCC) $(HIP_LINK_FLAGS) -o $@ $^ $(HIP_CFLAGS) $(CFLAGS) $(NVCCFLAGS) $(LDFLAGS)

# Standalone GPU leak tests of the GUARDS package (FS-31 class streams, FS-60 HB_hyper allocations; one GPU, CUDA only):
# libgx.a's calls of the four wrapped runtime functions go through the test's counters
GUARDS_WRAP = -Xlinker --wrap=cudaMalloc -Xlinker --wrap=cudaFree -Xlinker --wrap=cudaStreamCreateWithFlags \
              -Xlinker --wrap=cudaStreamDestroy
obj/test_guards_leaks.o: src/test_guards_leaks.cu $(GX_HEADERS)
	$(NVCC) -c -o $@ $< -I $(GX_DIR)/include $(CFLAGS) $(NVCCFLAGS) $(GTEST_FLAGS)
test_guards_leaks: obj/test_guards_leaks.o obj/gtest.a $(GX_LIB)
	$(NVCC) -o $@ $^ $(CFLAGS) $(NVCCFLAGS) $(LDFLAGS) $(GUARDS_WRAP)

# Standalone GPU test for FS-69: the ExB kx remap at an exact tie keeps every access in its row (one GPU); its checks
# are in src/fs69_exb_tie_checks.h, which gx-notes ab/FS-69's host dry run also runs
obj/test_fs69_exb_tie.o: src/test_fs69_exb_tie.cu src/fs69_exb_tie_checks.h $(GX_HEADERS)
	$(NVCC) -c -o $@ $< -I $(GX_DIR)/include $(HIP_CFLAGS) $(CFLAGS) $(NVCCFLAGS) $(GTEST_FLAGS)
test_fs69_exb_tie: obj/test_fs69_exb_tie.o obj/gtest.a $(GX_LIB)
	$(NVCC) $(HIP_LINK_FLAGS) -o $@ $^ $(HIP_CFLAGS) $(CFLAGS) $(NVCCFLAGS) $(LDFLAGS)

# Host-runnable contract test for Track 1A memory optimization (RK3 B2e G_q2 elimination + FusedNL Hermite-chunk tiling)
obj/test_mem_opt_host.o: src/test_mem_opt_host.cu $(GX_HEADERS)
	$(NVCC) $(SHARED_RT_FLAG) -c -o $@ $< -I $(GX_DIR)/include $(HIP_CFLAGS) $(CFLAGS) $(NVCCFLAGS) $(GTEST_FLAGS)
test_mem_opt_host: obj/test_mem_opt_host.o obj/gtest.a $(GX_LIB)
	$(NVCC) $(SHARED_RT_FLAG) $(HIP_LINK_FLAGS) -o $@ $^ $(HIP_CFLAGS) $(CFLAGS) $(NVCCFLAGS) $(LDFLAGS)

# Standalone GPU 0-ULP oracle test for Track 1A memory optimization (RK3 B2e G_q2 elimination + FusedNL ES/EM tiling)
obj/test_mem_opt.o: src/test_mem_opt.cu $(GX_HEADERS)
	$(NVCC) -c -o $@ $< -I $(GX_DIR)/include $(HIP_CFLAGS) $(CFLAGS) $(NVCCFLAGS) $(GTEST_FLAGS)
test_mem_opt: obj/test_mem_opt.o obj/gtest.a $(GX_LIB)
	$(NVCC) $(HIP_LINK_FLAGS) -o $@ $^ $(HIP_CFLAGS) $(CFLAGS) $(NVCCFLAGS) $(LDFLAGS)

# Standalone GPU contract test for [Geometry] bgrad_option ("spectral" stock default vs "analytic" opt-in)
obj/test_bgrad_option.o: src/test_bgrad_option.cu $(GX_HEADERS)
	$(NVCC) -c -o $@ $< -I $(GX_DIR)/include $(HIP_CFLAGS) $(CFLAGS) $(NVCCFLAGS) $(GTEST_FLAGS)
test_bgrad_option: obj/test_bgrad_option.o obj/gtest.a $(GX_LIB)
	$(NVCC) $(HIP_LINK_FLAGS) -o $@ $^ $(HIP_CFLAGS) $(CFLAGS) $(NVCCFLAGS) $(LDFLAGS)

# Standalone host contract test for Track 1B (multi-GPU overlap + NCCL CUDA Graph capture, APP-10): interposes
# CUDA runtime and NCCL entry points to verify ThreadLocal capture, syncStream fork/join, collective fallback,
# opt-out gates, and exhaustive Hermite interior / conservation ghost predicates without a GPU.
obj/test_mgpu_opt_host.o: src/test_mgpu_opt_host.cu $(GX_HEADERS)
	$(NVCC) $(SHARED_RT_FLAG) -c -o $@ $< -I $(GX_DIR)/include $(HIP_CFLAGS) $(CFLAGS) $(NVCCFLAGS) $(GTEST_FLAGS)
test_mgpu_opt_host: obj/test_mgpu_opt_host.o obj/gtest.a $(GX_LIB)
	$(NVCC) $(SHARED_RT_FLAG) $(HIP_LINK_FLAGS) -o $@ $^ $(HIP_CFLAGS) $(CFLAGS) $(NVCCFLAGS) $(LDFLAGS)

# Standalone GPU + multi-rank MPI/NCCL bit-identity test for Track 1B: 1-GPU split-streaming 0-ULP + real CUDA
# capture-failure fallback tests run everywhere; 2/4-GPU delayed-sync overlap and captured vs uncaptured RK3/RK4
# tests run under srun/mpirun -np 2 or -np 4.
obj/test_mgpu_opt.o: src/test_mgpu_opt.cu $(GX_HEADERS)
	$(NVCC) -c -o $@ $< -I $(GX_DIR)/include $(HIP_CFLAGS) $(CFLAGS) $(NVCCFLAGS) $(GTEST_FLAGS)
test_mgpu_opt: obj/test_mgpu_opt.o obj/gtest.a $(GX_LIB)
	$(NVCC) $(HIP_LINK_FLAGS) -o $@ $^ $(HIP_CFLAGS) $(CFLAGS) $(NVCCFLAGS) $(LDFLAGS)
