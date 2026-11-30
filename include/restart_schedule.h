#pragma once
// When run_gx's time loop writes a checkpoint (FS-44): after every nsave completed steps, except after the last step,
// whose checkpoint is the final write after the loop. run_gx calls both functions; the CPU test
// unit_tests/src/test_restart_schedule.cpp replays the loop with them.

// The decision after one step. counter is the loop's counter before its increment, so counter + 1 steps are complete;
// t_max_reached is time >= t_max after the step.
struct StepCheckpoint {
  int completed;   // steps complete
  bool last_step;  // the loop ends after this step
  bool write;      // write the restart file now
};

constexpr StepCheckpoint checkpoint_after_step(bool save_for_restart, int counter, int nstep, int nsave,
                                               bool t_max_reached)
{
  const int completed = counter + 1;
  const bool last_step = completed == nstep || t_max_reached;
  return {completed, last_step, save_for_restart && completed % nsave == 0 && !last_step};
}

// The final write after the loop: the last state, unless the run diverged or a step was refused.
constexpr bool final_checkpoint_due(bool save_for_restart, bool diverged, bool step_refused)
{
  return save_for_restart && !diverged && !step_refused;
}
