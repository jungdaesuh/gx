#include "run_gx.h"
#include "eigensolver.h"
#include "restart_schedule.h"
#include "scratch_arena.h"

// True when every local species' distribution function is finite, on every rank. Checked every nwrite steps, before
// each restart write and at the end of the run, so that a diverging run stops, exits with status 1 and never
// overwrites the last good restart file.
static bool solution_is_finite(MomentsG** G, Grids* grids, Parameters* pars, unsigned int* flag_d)
{
  checkCuda(cudaDeviceSynchronize());
  checkCuda(cudaMemset(flag_d, 0, sizeof(unsigned int)));
  size_t n = element_count(grids->NakyNakxNz, grids->Nmoms);
  for(int is=0; is<grids->Nspecies; is++) {
    flag_nonfinite <<< 1024, 256 >>> (G[is]->G(), n, flag_d);
  }
  unsigned int flag_h;
  CP_TO_CPU(&flag_h, flag_d, sizeof(unsigned int));
  int finite = flag_h == 0;
  MPI_Allreduce(MPI_IN_PLACE, &finite, 1, MPI_INT, MPI_MIN, pars->mpcom);
  return finite == 1;
}

int run_gx(Parameters *pars, Grids *grids, Geometry *geo)
{
  double time = 0;

  ScratchArena scratch_arena;
  Fields    * fields    = nullptr;
  Solver    * solver    = nullptr;
  Linear    * linear    = nullptr;
  Nonlinear * nonlinear = nullptr;
  ExB       * exb       = nullptr;
  Diagnostics * diagnostics = nullptr;
  MomentsG  ** G = (MomentsG**) malloc(sizeof(void*)*grids->Nspecies);
  for(int is=0; is<grids->Nspecies; is++) {
    G[is] = nullptr;
  }
  Forcing   * forcing   = nullptr;
  
  // set up moments and fields objects
  for(int is=0; is<grids->Nspecies; is++) {
    int is_glob = is+grids->is_lo;
    G[is] = new MomentsG (pars, grids, is_glob);
  }
  fields = new Fields(pars, grids);               
  
  /////////////////////////////////
  //                             //
  // Initialize eqs              // 
  //                             //
  /////////////////////////////////
  // GX is set up to solve a handful of different equation sets.
  // Some have a geometry associated with them, some do not.
  // Presently the options are "gx" and "krehm"
  // Most equation sets are undocumented, as they are exploratory or pedagogical in nature
  // 
  if (pars->gx) {
    Linear_GK::reserve_scratch(pars, grids, scratch_arena.cursor(ScratchPhase::rhs));
    if (!pars->linear) Nonlinear_GK::reserve_scratch(pars, grids, &scratch_arena);
    Solver_GK::reserve_scratch(pars, grids, scratch_arena.cursor(ScratchPhase::rhs));
    Diagnostics_GK::reserve_scratch(pars, grids, scratch_arena.cursor(ScratchPhase::cfl_write));
    scratch_arena.allocate();

    linear = new Linear_GK(pars, grids, geo, &scratch_arena.cursor(ScratchPhase::rhs));
    if (!pars->linear) nonlinear = new Nonlinear_GK(pars, grids, geo, &scratch_arena);
    solver = new Solver_GK(pars, grids, geo, &scratch_arena.cursor(ScratchPhase::rhs));
    checkCuda(cudaGetLastError());

    if (pars->ExBshear)   exb       = new ExB_GK(pars, grids, geo, solver);
    checkCuda(cudaGetLastError());

    if (pars->forcing_init) {
      std::cout << "Forcing being ran: " << pars->forcing_type << std::endl;
      if (pars->forcing_type == "Kz")        forcing = new KzForcing(pars, grids);        
      if (pars->forcing_type == "KzImpulse") forcing = new KzForcingImpulse(pars, grids); 
      if (pars->forcing_type == "general")   forcing = new genForcing(pars, grids);       
      if (pars->forcing_type == "HeliInj")   forcing = new HeliInjForcing(pars, grids); 
   }

    // set up initial conditions
    for(int is=0; is<grids->Nspecies; is++) {
      int is_glob = is+grids->is_lo;
      G[is] -> set_zero();
      if(!pars->restart && pars->init_electrons_only && pars->species_h[is_glob].type!=1) continue;
      G[is] -> initialConditions(&time);   
      G[is] -> sync(true);
    }
    solver -> fieldSolve(G, fields);                

    // set up diagnostics
    if(grids->iproc==0) DEBUGPRINT("Initializing diagnostics...\n");
    diagnostics = new Diagnostics_GK(pars, grids, geo, linear, nonlinear, &scratch_arena.cursor(ScratchPhase::cfl_write));
    scratch_arena.seal();
    if(grids->iproc==0) CUDA_DEBUG("Initializing diagnostics: %s \n");    
    checkCuda(cudaGetLastError());    
  }

  //////////////////////////////
  //                          //
  //     KREHM eq             // 
  //                          //
  //////////////////////////////  
  if (pars->krehm) {
    linear = new Linear_KREHM(pars, grids, geo);          
    if (!pars->linear) nonlinear = new Nonlinear_KREHM(pars, grids);    
    if (pars->forcing_init) {
      std::cout << "Forcing being ran: " << pars->forcing_type << std::endl;
      if (pars->forcing_type == "Kz")        forcing = new KzForcing(pars, grids);
      if (pars->forcing_type == "KzImpulse") forcing = new KzForcingImpulse(pars, grids);
      if (pars->forcing_type == "general")   forcing = new genForcing(pars, grids);
      if (pars->forcing_type == "HeliInj")   forcing = new HeliInjForcing(pars, grids);
   }
    solver = new Solver_KREHM(pars, grids);

    // set up initial conditions
    G[0] -> set_zero();
    G[0] -> initialConditions(&time);   
    if(pars->harris_sheet or pars->periodic_equilibrium or pars->island_coalesce or pars->gaussian_tube or pars-> random_gaussian) solver -> set_equilibrium_current(G[0], fields);
    G[0] -> sync(true);
    solver -> fieldSolve(G, fields);                

    // set up diagnostics
    diagnostics = new Diagnostics_KREHM(pars, grids, geo, linear, nonlinear);
  }
  checkCuda(cudaGetLastError());
  
  checkCuda(cudaGetLastError());

  if (pars->scheme_opt == Tmethod::eigensolver) {
    fflush(stdout);
    MPI_Barrier(pars->mpcom);
    printDeviceMemoryUsage(pars->iproc);
    MPI_Barrier(pars->mpcom);
    fflush(stdout);

    if (pars->save_for_restart) diagnostics->restart_check_writable();

    float timer = 0;
    cudaEvent_t start, stop;
    unsigned int* nonfinite_flag = nullptr;
    checkCuda(cudaMalloc(reinterpret_cast<void**>(&nonfinite_flag), sizeof(unsigned int)));
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    cudaEventRecord(start, 0);

    cudaDeviceSynchronize();
    checkCuda(cudaGetLastError());

    LinearEigensolver eigensolver(linear, solver, pars, grids, geo);
    scratch_arena.poison_async(0);
    const EigensolverReport report = eigensolver.solve(G, fields);
    checkCuda(cudaGetLastError());

    const bool diverged = !solution_is_finite(G, grids, pars, nonfinite_flag);
    int exit_code = 0;
    if (diverged) {
      exit_code = 1;
      if (pars->iproc == 0) {
        printf(ANSI_COLOR_RED "Error: eigensolver produced a non-finite distribution function (NaN or Inf).\n" ANSI_COLOR_RESET);
        fflush(stdout);
      }
    } else {
      scratch_arena.poison_async(0);
      diagnostics->write_eigenvalues(G, fields, report, time);
      if (report.empty_active_set || report.failed_modes > 0) {
        exit_code = 3;
      } else if (!report.all_converged) {
        exit_code = 2;
      }
      if (pars->save_for_restart) {
        if (report.all_converged) {
          diagnostics->restart_write(G, &time);
        } else if (pars->eig_allow_partial_restart && !report.empty_active_set && report.failed_modes == 0) {
          if (!diagnostics->restart_write_partial(G, &time)) {
            exit_code = 1;
          }
        } else if (pars->iproc == 0) {
          printf("Warning: eigensolver did not fully converge (%d/%d converged, %d roundoff-limited, %d failed); "
                 "skipping restart write to avoid overwriting checkpoint "
                 "(set [Eigensolver] allow_partial_restart = true to write <run_name>.partial.restart.nc).\n",
                 report.converged_modes, report.active_modes, report.roundoff_limited_modes, report.failed_modes);
          fflush(stdout);
        }
      }
    }

    checkCuda(cudaFree(nonfinite_flag));
    cudaEventRecord(stop, 0);
    cudaEventSynchronize(stop);
    cudaEventElapsedTime(&timer, start, stop);
    checkCuda(cudaEventDestroy(start));
    checkCuda(cudaEventDestroy(stop));

    if (pars->iproc == 0) {
      printf("Total runtime = %f min (eigensolver: %lld matvecs, %lld RK4 steps, %lld RHS evals, exit_code=%d)\n",
             timer / 1000. / 60., static_cast<long long>(report.total_matvecs),
             static_cast<long long>(report.total_rk4_steps), static_cast<long long>(report.total_rhs_evals), exit_code);
    }

    diagnostics->finish(G, fields, time);
    for (int is = 0; is < grids->Nspecies; is++) {
      if (G[is]) delete G[is];
    }
    free(G);
    if (diagnostics) delete diagnostics;
    if (linear) delete linear;
    if (nonlinear) delete nonlinear;
    if (exb) delete exb;
    if (solver) delete solver;
    if (fields) delete fields;
    if (forcing) delete forcing;
    return exit_code;
  }

  Timestepper * timestep = nullptr;
  switch (pars->scheme_opt)
    {
    case Tmethod::k10   : timestep = new Ketcheson10 (linear, nonlinear, solver, pars, grids, forcing, exb, pars->dt); break;
    case Tmethod::rk4   : timestep = new RungeKutta4 (linear, nonlinear, solver, pars, grids, forcing, exb, pars->dt); break;
    case Tmethod::rk3   : timestep = new RungeKutta3 (linear, nonlinear, solver, pars, grids, forcing, exb, pars->dt); break;
    case Tmethod::sspx2 : timestep = new SSPx2       (linear, nonlinear, solver, pars, grids, forcing, exb, pars->dt); break;
    case Tmethod::sspx3 : timestep = new SSPx3       (linear, nonlinear, solver, pars, grids, forcing, exb, pars->dt); break;
    default:
      printf("Unknown timestepper id (%u). Aborting.",static_cast<unsigned int>(pars->scheme_opt) );
      exit(1);
    }

  fflush(stdout);
  MPI_Barrier(pars->mpcom);
  printDeviceMemoryUsage(pars->iproc);
  MPI_Barrier(pars->mpcom);
  fflush(stdout);


  // the first checkpoint may come only at the end of the run: find out now if it cannot be written
  if (pars->save_for_restart) diagnostics -> restart_check_writable();

  // TIMESTEP LOOP
  int counter = 0;           float timer = 0;          cudaEvent_t start, stop;    bool checkstop = false;
  bool diverged = false;     unsigned int* nonfinite_flag;  int nsteps_taken = 0;
  bool step_refused = false; // a timestep refused to advance (ExB shear above the kx remap limit); it reported why
  checkCuda(cudaMalloc((void**) &nonfinite_flag, sizeof(unsigned int)));
  cudaEventCreate(&start);   cudaEventCreate(&stop);   cudaEventRecord(start,0);

  cudaDeviceSynchronize();
  checkCuda(cudaGetLastError());

  while(counter<pars->nstep && time<pars->t_max) {

    scratch_arena.poison_async(0);
    checkstop = diagnostics -> loop(G, fields, timestep->get_dt(), counter, time);

    checkCuda(cudaGetLastError());

    scratch_arena.poison_async(0);
    if (!timestep -> advance(&time, G, fields)) {
      step_refused = true;
      break;
    }
    nsteps_taken++;

    checkCuda(cudaGetLastError());

    if (checkstop) break;

    const StepCheckpoint step = checkpoint_after_step(pars->save_for_restart, counter, pars->nstep, pars->nsave,
                                                      time >= pars->t_max);
    if ((counter % pars->nwrite == 0 || step.write) && !solution_is_finite(G, grids, pars, nonfinite_flag)) {
      diverged = true;
      break;
    }
    if (step.write) diagnostics -> restart_write(G, &time);

    // this will catch any error in the timestep loop, but it won't be able to identify where the error occurred.
    checkCuda(cudaGetLastError());
    counter++;
    if (step.last_step) {
      scratch_arena.poison_async(0);
      [[maybe_unused]] auto unused = diagnostics -> loop(G, fields, timestep->get_dt(), counter, time);
    }
  }

  // the final state, which the in-loop checks may not have seen (last steps, checkstop, t_max)
  bool stopped_early = diverged;
  if (!diverged && !step_refused && !solution_is_finite(G, grids, pars, nonfinite_flag)) diverged = true;
  if (final_checkpoint_due(pars->save_for_restart, diverged, step_refused)) diagnostics -> restart_write(G, &time);
  if (diverged && pars->iproc==0) {
    printf(ANSI_COLOR_RED "Error: the distribution function became non-finite (NaN or Inf) within the first %d steps (t = %f); %s.%s\n" ANSI_COLOR_RESET,
           nsteps_taken, time, stopped_early ? "the run was stopped there" : "found at the end of the run",
           pars->save_for_restart ? " The restart file was not overwritten with the non-finite state." : "");
    fflush(stdout);
  }
  if (step_refused && pars->iproc==0) {
    fprintf(stderr, "Error: the run was stopped after %d steps (t = %f), before the step that could not be taken.%s\n",
            nsteps_taken, time, pars->save_for_restart ? " The restart file was not overwritten." : "");
  }
  checkCuda(cudaFree(nonfinite_flag));

  cudaEventRecord(stop,0);    cudaEventSynchronize(stop);    cudaEventElapsedTime(&timer,start,stop);

  checkCuda(cudaEventDestroy(start));
  checkCuda(cudaEventDestroy(stop));

  // counter is zero if the loop never ran (nstep = 0, or t_max already reached), in which case
  // there is no per-timestep figure to report -- dividing by it would print inf.
  if(pars->iproc==0) {
    if (counter > 0)
      printf("Total runtime = %f min (%f s / timestep)\n", timer/1000./60., timer/1000./counter);
    else
      printf("Total runtime = %f min (no timesteps taken)\n", timer/1000./60.);
  }

  diagnostics->finish(G, fields, time);

  for(int is=0; is<grids->Nspecies; is++) {
    if (G[is])         delete G[is];
  }
  free(G);
  if (diagnostics) delete diagnostics;
  if (linear)    delete linear;
  if (nonlinear) delete nonlinear;
  if (timestep)  delete timestep;
  if (exb)       delete exb;

  if (solver)    delete solver;
  if (fields)    delete fields;
  if (forcing)   delete forcing;     

  return diverged ? 1 : step_refused ? 2 : 0;
}    

void uuid_print(cudaUUID_t a){
  // std::hex is sticky: restore std::cout's format after the hex digits (FS-32)
  const std::ios_base::fmtflags cout_flags = std::cout.flags();
  std::cout << "GPU ID: ";
  std::vector<std::tuple<int, int> > r = {{0,4}, {4,6}, {6,8}, {8,10}, {10,16}};
  bool first = true;
  for (auto t : r){
    if(!first) std::cout << "-";
    first = false;
    for (int i = std::get<0>(t); i < std::get<1>(t); i++)
      std::cout << std::hex << (unsigned)(unsigned char)a.bytes[i];
  }
  std::cout.flags(cout_flags);
}

void printDeviceMemoryUsage(int iproc)
{
  cudaDeviceSynchronize();
  // show memory usage of GPU
  size_t free_byte;  size_t total_byte;  cudaError_t cuda_status = cudaMemGetInfo(&free_byte, &total_byte) ;

  if ( cudaSuccess != cuda_status ){
      printf("Error: cudaMemGetInfo fails, %s \n", cudaGetErrorString(cuda_status) );
      exit(1);
  }
  // for some reason, total_byte returned by above call is not correct. 

  int dev;
  cudaDeviceProp prop;
  checkCuda( cudaGetDevice(&dev) );
  checkCuda( cudaGetDeviceProperties(&prop, dev) );
  double free_db = (double) free_byte;
  double total_db = (double) prop.totalGlobalMem;
  double used_db = total_db - free_db ;
  printf(ANSI_COLOR_GREEN);
  printf("Device %d: ", iproc);
  uuid_print(prop.uuid);
  printf(", GPU type: %s, ", prop.name);
  printf("GPU memory usage: used = %f MB (%f %%), free = %f MB (%f %%)\n",
	 used_db /1024.0/1024.0, used_db/total_db*100.,
	 free_db /1024.0/1024.0, free_db/total_db*100.);
  printf(ANSI_COLOR_RESET);
}
